// Synthetic tests: stage reflection sidecar, user-data -> root parameter rule, and the joins that
// build vertex attributes and pipeline layouts for pack-resolved stages (G62, #651).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gpu/cube_array_heap.h"
#include "gpu/dxbc_input_signature.h"
#include "gpu/pso_cache.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/stage_reflection.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_stage_reflection.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;
namespace d3d = playgta6::gpu::d3d12_state;

// Root signature: [0] table {SRV t2 space1, CBV b0 space1}, [1] 2 root constants b500,
// [2] root CBV b7; static sampler s3 (comparison).
d3d::RootSignatureDesc ui_root_signature() {
    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc table;
    table.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv;
    srv.range_type = d3d::DescriptorRangeType::Srv;
    srv.base_shader_register = 2;
    srv.register_space = 1;
    d3d::DescriptorRangeDesc cbv;
    cbv.range_type = d3d::DescriptorRangeType::Cbv;
    cbv.base_shader_register = 0;
    cbv.register_space = 1;
    table.ranges = {srv, cbv};
    d3d::RootParameterDesc constants;
    constants.parameter_type = d3d::RootParameterType::Constants32Bit;
    constants.shader_register = 500;
    constants.num_32bit_values = 2;
    d3d::RootParameterDesc root_cbv;
    root_cbv.parameter_type = d3d::RootParameterType::Cbv;
    root_cbv.shader_register = 7;
    rs.parameters = {table, constants, root_cbv};
    d3d::StaticSamplerDesc s;
    s.filter = 0x94;
    s.comparison_func = 4;
    s.shader_register = 3;
    rs.static_samplers = {s};
    return rs;
}

const char* kSidecar = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x00000000000000a1": {
      "stage": "vertex",
      "vertex_inputs": [
        {"location": 0, "vb_slot": 0, "byte_offset": 8, "components": 2, "component_type": "f32"},
        {"location": 1, "vb_slot": 0, "byte_offset": 0, "components": 4, "component_type": "f32"},
        {"location": 2, "vb_slot": 0, "byte_offset": 6, "components": 2, "component_type": "f32",
         "fetch_format": "unorm8x2"}
      ],
      "bindings": [
        {"group": 0, "binding": 0, "kind": "read_only_storage", "min_binding_size_bytes": 64,
         "source": {"user_sgpr": 8, "table_byte_offset": 0}}
      ]
    },
    "0x00000000000000b2": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "read_only_storage", "min_binding_size_bytes": 128,
         "source": {"user_sgpr": 8, "table_byte_offset": 0}},
        {"group": 0, "binding": 1, "kind": "uniform", "min_binding_size_bytes": 16,
         "source": {"user_sgpr": 9, "root_constants": true}},
        {"group": 0, "binding": 2, "kind": "uniform", "min_binding_size_bytes": 48,
         "source": {"user_sgpr": 8, "table_byte_offset": 32}},
        {"group": 0, "binding": 3, "kind": "uniform", "source": {"user_sgpr": 11, "root_descriptor": true}},
        {"group": 1, "binding": 0, "kind": "comparison_sampler", "source": {"static_sampler": 0}},
        {"group": 1, "binding": 1, "kind": "texture", "view_dimension": "2d-array", "sample_type": "depth",
         "source": {"user_sgpr": 8, "table_byte_offset": 0}}
      ]
    }
  }
})";

void test_parse() {
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(kSidecar, &index, &error));
    CHECK(error.empty());
    CHECK(index.size() == 2);
    const StageReflection& vs = index.at(0xa1);
    CHECK(vs.stage == ReflectedStage::Vertex);
    CHECK(vs.vertex_inputs.size() == 3 && vs.vertex_inputs[2].fetch_format == pso::WgpuVertexFormat::Unorm8x2);
    CHECK(vs.bindings.size() == 1 && vs.bindings[0].kind == ReflectedBindingKind::ReadOnlyStorage &&
          vs.bindings[0].min_binding_size == 64 && vs.bindings[0].user_sgpr() == 8);
    const StageReflection& ps = index.at(0xb2);
    CHECK(ps.stage == ReflectedStage::Fragment && ps.bindings.size() == 6);
    CHECK(ps.bindings[1].source == ReflectedSource::RootConstants);
    CHECK(ps.bindings[3].source == ReflectedSource::RootDescriptor && ps.bindings[3].user_sgpr() == 11);
    CHECK(ps.bindings[4].source == ReflectedSource::StaticSampler);
    CHECK(ps.bindings[5].view_dimension == GpuTextureViewDimension::Dim2DArray &&
          ps.bindings[5].sample_type == GpuTextureSampleType::Depth);

    // Malformed documents are rejected with a message.
    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json("{\"schema\": \"x\", \"version\": 1, \"stages\": {}}", &bad, &error));
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "vertex",
           "bindings": [{"group": 0, "binding": 0, "kind": "uniform"}]}}})",
        &bad, &error));
    CHECK(error.find("no source") != std::string::npos);
    CHECK(!parse_stage_reflection_json("{\"schema\": ", &bad, &error));
}

void test_user_data_rule() {
    const d3d::RootSignatureDesc rs = ui_root_signature();
    // Graphics: table at s8, 2 constants at s9..s10, root CBV at s11..s12.
    CHECK(root_parameter_for_user_sgpr(rs, false, 8) == 0);
    CHECK(root_parameter_for_user_sgpr(rs, false, 9) == 1);
    CHECK(root_parameter_for_user_sgpr(rs, false, 10) == -1);
    CHECK(root_parameter_for_user_sgpr(rs, false, 11) == 2);
    CHECK(root_parameter_for_user_sgpr(rs, false, 4) == -1);
    // Compute: from s4.
    CHECK(root_parameter_for_user_sgpr(rs, true, 4) == 0);
    CHECK(root_parameter_for_user_sgpr(rs, true, 5) == 1);
    CHECK(root_parameter_for_user_sgpr(rs, true, 7) == 2);
    // Containing lookup: s10 is dword 1 of the constants (parameter 1); s12 is the high half of the root CBV.
    uint32_t dw = 99;
    CHECK(root_parameter_containing_user_sgpr(rs, false, 10, &dw) == 1 && dw == 1);
    CHECK(root_parameter_containing_user_sgpr(rs, false, 12, &dw) == 2 && dw == 1);
    CHECK(root_parameter_containing_user_sgpr(rs, false, 13, &dw) == -1);
    // Mesh stage: the first root parameter's table is at s16.
    CHECK(root_parameter_for_user_sgpr(rs, false, 16, kMeshUserDataBase) == 0);
    CHECK(root_parameter_for_user_sgpr(rs, false, 17, kMeshUserDataBase) == 1);
    CHECK(root_parameter_for_user_sgpr(rs, false, 8, kMeshUserDataBase) == -1);
    CHECK(root_parameter_containing_user_sgpr(rs, false, 18, &dw, kMeshUserDataBase) == 1 && dw == 1);
}

void test_contained_sgpr_and_bitcast_vertex() {
    const d3d::RootSignatureDesc rs = ui_root_signature();
    StageReflection fs;
    ReflectedBinding b;
    b.group = 0;
    b.binding = 0;
    b.kind = ReflectedBindingKind::Uniform;
    b.source = ReflectedSource::RootConstants;
    b.set_user_sgpr(10);  // second dword of the 2-constant parameter
    fs.bindings = {b};
    ReflectedStageRef ref;
    ref.reflection = &fs;
    bridge::PipelineLayoutDesc out;
    std::string report;
    CHECK(join_pipeline_layout(rs, false, {ref}, &out, &report, nullptr, JoinOptions{}));
    // A table read through the middle of a root CBV is refused with a precise reason.
    fs.bindings[0].source = ReflectedSource::Table;
    fs.bindings[0].set_user_sgpr(12);
    fs.bindings[0].set_table_byte_offset(1056);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {ref}, &out, &report, nullptr, JoinOptions{}));
    CHECK(report.find("dword 1 of root parameter 2") != std::string::npos);

    // f32 attribute over a u32 stage input: reinterpreted, not refused.
    std::vector<pso::D3D12InputElementDesc> e(1);
    e[0].SemanticName = "POSITION";
    e[0].Format = pso::DxgiFormat::R32G32_FLOAT;
    StageReflection vs;
    vs.vertex_inputs = {{0, 0, 0, 2, ReflectedComponentType::U32, pso::WgpuVertexFormat::Undefined}};
    std::vector<pso::VertexInputFetch> fetches;
    report.clear();
    CHECK(join_vertex_inputs(vs, e.data(), 1, &fetches, &report));
    CHECK(fetches.size() == 1 && fetches[0].format == pso::WgpuVertexFormat::Uint32x2);
}

std::vector<pso::D3D12InputElementDesc> ui_input_layout() {
    // COLOR0 unorm8x4 @0, COLOR1 unorm8x4 @4 (appended), POSITION float2 @8 (appended).
    std::vector<pso::D3D12InputElementDesc> e(3);
    e[0].SemanticName = "COLOR";
    e[0].Format = pso::DxgiFormat::R8G8B8A8_UNORM;
    e[0].AlignedByteOffset = 0;
    e[1].SemanticName = "COLOR";
    e[1].SemanticIndex = 1;
    e[1].Format = pso::DxgiFormat::R8G8B8A8_UNORM;
    e[2].SemanticName = "POSITION";
    e[2].Format = pso::DxgiFormat::R32G32_FLOAT;
    return e;
}

void test_vertex_join() {
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(kSidecar, &index, &error));
    const std::vector<pso::D3D12InputElementDesc> layout = ui_input_layout();
    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    CHECK(join_vertex_inputs(index.at(0xa1), layout.data(), 3, &fetches, &report));
    CHECK(report.empty());
    CHECK(fetches.size() == 3);
    if (fetches.size() == 3) {
        // POSITION feeds @location(0), COLOR0 @location(1); COLOR1 is read inside (bytes 6..7).
        CHECK(fetches[0].location == 0 && fetches[0].offset == 8 && fetches[0].format == pso::WgpuVertexFormat::Float32x2);
        CHECK(fetches[1].location == 1 && fetches[1].offset == 0 && fetches[1].format == pso::WgpuVertexFormat::Unorm8x4);
        CHECK(fetches[2].location == 2 && fetches[2].offset == 6 && fetches[2].format == pso::WgpuVertexFormat::Unorm8x2);
    }

    // Failures: a read inside an element without fetch format and a component class mismatch. Each is
    // reported with its key. (Offsets no element covers are defaulted, see test_vertex_default_inputs.)
    StageReflection bad;
    bad.vertex_inputs = {{0, 0, 40, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
                         {1, 0, 5, 1, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
                         {2, 0, 0, 4, ReflectedComponentType::U32, pso::WgpuVertexFormat::Undefined},
                         {3, 1, 0, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined}};
    report.clear();
    CHECK(!join_vertex_inputs(bad, layout.data(), 3, &fetches, &report));
    CHECK(report.find("@location(1) <- slot 0 + 5: reads inside element COLOR1") != std::string::npos);
    CHECK(report.find("@location(2) <- slot 0 + 0: the stage expects u32, the attribute gives f32") !=
          std::string::npos);
    CHECK(report.find("@location(3)") == std::string::npos);

    // The pipeline key takes the fetches: locations, offsets and formats from the stage; COLOR1 dropped.
    pso::D3D12GraphicsPsoDesc desc{};
    desc.vs = 1;
    desc.ps = 2;
    desc.pInputElementDescs = layout.data();
    desc.NumInputElements = 3;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    desc.vs_input_fetches = fetches.data();
    desc.vs_input_fetch_count = 0;
    std::vector<pso::VertexInputFetch> good;
    report.clear();
    CHECK(join_vertex_inputs(index.at(0xa1), layout.data(), 3, &good, &report));
    desc.vs_input_fetches = good.data();
    desc.vs_input_fetch_count = static_cast<uint32_t>(good.size());
    const pso::GraphicsPsoTranslation t = pso::translate_graphics_pso(desc, pso::PipelineKeyOptions{});
    CHECK(t.base.vertex_attribute_count == 3 && t.base.vertex_buffer_count == 1);
    CHECK(t.base.vertex_buffers[0].array_stride == 16 && t.base.vertex_buffers[0].attribute_count == 3);
    bool saw_position = false, saw_inside = false;
    for (uint32_t i = 0; i < t.base.vertex_attribute_count; ++i) {
        const auto& a = t.base.vertex_attributes[i];
        saw_position |= a.shader_location == 0 && a.offset == 8 && a.format == pso::WgpuVertexFormat::Float32x2;
        saw_inside |= a.shader_location == 2 && a.offset == 6 && a.format == pso::WgpuVertexFormat::Unorm8x2;
    }
    CHECK(saw_position && saw_inside);
    CHECK((t.diagnostics & (pso::PipelineDiag::VertexLayoutInvalid | pso::PipelineDiag::MissingVertexInput)) == 0);
}

// An input no layout element covers reads D3D12's (0, 0, 0, 1): a constant-default fetch placed at a
// spare instance slot with stride 0, counted in JoinStats.
void test_vertex_default_inputs() {
    const std::vector<pso::D3D12InputElementDesc> layout = ui_input_layout();
    StageReflection vs;
    vs.vertex_inputs = {{0, 0, 8, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
                        {1, 3, 0, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
                        {2, 3, 4, 4, ReflectedComponentType::U32, pso::WgpuVertexFormat::Undefined}};
    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    JoinStats stats;
    CHECK(join_vertex_inputs(vs, layout.data(), 3, &fetches, &report, &stats));
    CHECK(report.empty() && fetches.size() == 3 && stats.vertex_inputs_defaulted == 2);
    CHECK(fetches[1].constant_default && fetches[1].format == pso::WgpuVertexFormat::Float32x4 && fetches[1].offset == 0);
    CHECK(fetches[2].constant_default && fetches[2].format == pso::WgpuVertexFormat::Uint32x4 &&
          fetches[2].offset == pso::kDefaultVertexIntOffset);

    pso::D3D12GraphicsPsoDesc desc{};
    desc.vs = 1;
    desc.ps = 2;
    desc.pInputElementDescs = layout.data();
    desc.NumInputElements = 3;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    desc.vs_input_fetches = fetches.data();
    desc.vs_input_fetch_count = static_cast<uint32_t>(fetches.size());
    const pso::GraphicsPsoTranslation t = pso::translate_graphics_pso(desc, pso::PipelineKeyOptions{});
    CHECK(t.default_vertex_slot_mask == 2u);  // slot 0 carries POSITION, slot 1 is the first spare
    CHECK(t.base.vertex_buffer_count == 2 && t.base.vertex_buffers[1].array_stride == 0 &&
          t.base.vertex_buffers[1].step_mode == pso::WgpuVertexStepMode::Instance &&
          t.base.vertex_buffers[1].attribute_count == 2);
    CHECK((t.diagnostics & (pso::PipelineDiag::VertexLayoutInvalid | pso::PipelineDiag::VertexSlotOutOfRange)) == 0);
}

// #691: menu glyph quads (COLOR unorm8x4 @0, TEXCOORD float2 @4, POSITION float2 @12, stride 20)
// whose stage reads UV and position as one 4-dword fetch at +4. The attribute must be float32x4,
// not TEXCOORD's float32x2 (position would read the (0, 1) defaults and every quad collapse).
void test_vertex_join_wide_fetch() {
    std::vector<pso::D3D12InputElementDesc> e(3);
    e[0].SemanticName = "COLOR";
    e[0].Format = pso::DxgiFormat::R8G8B8A8_UNORM;
    e[1].SemanticName = "TEXCOORD";
    e[1].Format = pso::DxgiFormat::R32G32_FLOAT;
    e[1].AlignedByteOffset = 4;
    e[2].SemanticName = "POSITION";
    e[2].Format = pso::DxgiFormat::R32G32_FLOAT;
    e[2].AlignedByteOffset = 12;
    StageReflection vs;
    vs.vertex_inputs = {{0, 0, 0, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
                        {1, 0, 4, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined}};
    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    CHECK(join_vertex_inputs(vs, e.data(), 3, &fetches, &report));
    CHECK(fetches.size() == 2);
    if (fetches.size() == 2) {
        CHECK(fetches[0].format == pso::WgpuVertexFormat::Unorm8x4);
        CHECK(fetches[1].offset == 4 && fetches[1].format == pso::WgpuVertexFormat::Float32x4);
    }
    // Without a following element the fetch keeps the element's own format.
    report.clear();
    CHECK(join_vertex_inputs(vs, e.data(), 2, &fetches, &report));
    CHECK(fetches.size() == 2 && fetches[1].format == pso::WgpuVertexFormat::Float32x2);
}

const bridge::LayoutBinding* find(const bridge::PipelineLayoutDesc& l, uint32_t group, uint32_t binding) {
    if (group >= l.groups.size()) {
        return nullptr;
    }
    for (const bridge::LayoutBinding& b : l.groups[group].bindings) {
        if (b.entry.binding == binding) {
            return &b;
        }
    }
    return nullptr;
}

void test_layout_join() {
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(kSidecar, &index, &error));
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    // The fragment stage's texture at slot 0 conflicts with the vertex stage's storage buffer at
    // group 0 binding 0? No: different (group, binding). Join both stages.
    StageReflection ps = index.at(0xb2);
    ps.bindings.pop_back();  // texture <- slot 0 (an SRV): valid, but kept for the failure test below
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &index.at(0xa1)},
                                           {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report));
    CHECK(report.empty());
    CHECK(layout.groups.size() == 2);
    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    CHECK(b0 != nullptr);
    if (b0 != nullptr) {
        // Shared by both stages: visibility merged, the larger minimum wins, joined to SRV t2 space 1.
        CHECK(b0->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));
        CHECK(b0->entry.min_binding_size == 128);
        CHECK(b0->entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
              b0->entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
        CHECK(b0->join.register_class == d3d::DescriptorRangeType::Srv && b0->join.shader_register == 2 &&
              b0->join.register_space == 1 && !b0->join.root_constants);
    }
    const bridge::LayoutBinding* b1 = find(layout, 0, 1);
    CHECK(b1 != nullptr && b1->join.root_constants && b1->join.shader_register == 500 &&
          b1->entry.min_binding_size == 16 && b1->entry.visibility == GpuShaderStageBits::Fragment);
    const bridge::LayoutBinding* b2 = find(layout, 0, 2);
    CHECK(b2 != nullptr && b2->join.register_class == d3d::DescriptorRangeType::Cbv && b2->join.shader_register == 0 &&
          b2->join.register_space == 1 && b2->entry.min_binding_size == 48);
    const bridge::LayoutBinding* b3 = find(layout, 0, 3);
    CHECK(b3 != nullptr && b3->join.register_class == d3d::DescriptorRangeType::Cbv && b3->join.shader_register == 7);
    const bridge::LayoutBinding* s0 = find(layout, 1, 0);
    CHECK(s0 != nullptr && s0->join.register_class == d3d::DescriptorRangeType::Sampler && s0->join.shader_register == 3 &&
          s0->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Comparison));
    // Unused root-signature entries are omitted: no binding for anything else.
    CHECK(layout.groups[0].bindings.size() == 4 && layout.groups[1].bindings.size() == 1);

    // Compute: the same table at s4.
    StageReflection cs;
    cs.stage = ReflectedStage::Compute;
    ReflectedBinding cb;
    cb.kind = ReflectedBindingKind::Uniform;
    cb.set_user_sgpr(4);
    cb.set_table_byte_offset(32);
    cs.bindings = {cb};
    report.clear();
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &cs}}, &layout, &report));
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 1 &&
          layout.groups[0].bindings[0].join.register_class == d3d::DescriptorRangeType::Cbv);

    // Failures, one line each with the key that failed; no layout is produced.
    StageReflection bad;
    ReflectedBinding nb;
    nb.set_user_sgpr(12);  // inside the root CBV, not at a parameter start
    ReflectedBinding off;
    off.binding = 1;
    off.set_user_sgpr(8);
    off.set_table_byte_offset(64);  // slot 2: the table has 2 slots
    ReflectedBinding tex;
    tex.binding = 2;
    tex.kind = ReflectedBindingKind::Texture;
    tex.set_user_sgpr(8);
    tex.set_table_byte_offset(32);  // slot 1 is CBV b0
    ReflectedBinding odd;
    odd.binding = 3;
    odd.set_user_sgpr(8);
    odd.set_table_byte_offset(16);  // not a slot boundary
    ReflectedBinding sampler;
    sampler.binding = 4;
    sampler.kind = ReflectedBindingKind::Sampler;
    sampler.source = ReflectedSource::StaticSampler;
    sampler.set_static_sampler(5);
    bad.bindings = {nb, off, tex, odd, sampler};
    report.clear();
    bridge::PipelineLayoutDesc untouched;
    JoinStats failed_stats;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &bad}}, &untouched, &report, &failed_stats));
    CHECK(untouched.groups.empty());
    CHECK(failed_stats.table_slots_outside_rs == 0);  // counted only when the join succeeds
    CHECK(report.find("@group(0) @binding(0) <- table at s12 + 0: s12 is dword 1 of root parameter 2") != std::string::npos);
    // A slot declared as another class joins the slot itself (no failure).
    CHECK(report.find("@binding(2)") == std::string::npos);
    CHECK(report.find("byte offset 16") != std::string::npos);
    // Undeclared slots and samplers the root signature lacks are not failures (below).
    CHECK(report.find("@binding(1)") == std::string::npos && report.find("@binding(4)") == std::string::npos);

    // G62: a slot past the table's declared ranges joins the slot itself (console stages read their
    // tables as memory); a static sampler the root signature lacks binds the default sampler.
    StageReflection extra;
    extra.bindings = {off, sampler};
    extra.bindings[0].kind = ReflectedBindingKind::Texture;
    report.clear();
    bridge::PipelineLayoutDesc slots;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &extra}}, &slots, &report, &stats));
    CHECK(report.empty() && slots.groups.size() == 1 && slots.groups[0].bindings.size() == 2);
    CHECK(stats.table_slots_outside_rs == 1);  // the slot past the ranges; the sampler is not a table slot
    if (slots.groups.size() == 1 && slots.groups[0].bindings.size() == 2) {
        const auto& t = slots.groups[0].bindings[0].join;
        CHECK(t.table_parameter == 0 && t.table_slot == 2 && t.register_class == d3d::DescriptorRangeType::Srv);
        const auto& s = slots.groups[0].bindings[1].join;
        CHECK(s.register_class == d3d::DescriptorRangeType::Sampler && s.shader_register == d3d::kNoIndex &&
              s.table_parameter == d3d::kNoIndex);
    }
    // A sampler cannot come from an undeclared slot of a resource table.
    StageReflection wrong;
    ReflectedBinding smp_slot = off;
    smp_slot.kind = ReflectedBindingKind::Sampler;
    wrong.bindings = {smp_slot};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &wrong}}, &slots, &report));
    CHECK(report.find("is a resource table") != std::string::npos);

    // A writable binding over a declared CBV joins the slot as a UAV (#482: shared root signatures
    // list a CBV where the stage's own space-1 layout has a UAV; the stage stores through it).
    StageReflection writable;
    ReflectedBinding st = tex;  // slot 1 = CBV b0 space 1
    st.kind = ReflectedBindingKind::StorageTexture;
    st.storage_format = 18;
    ReflectedBinding sb = tex;
    sb.binding = 5;
    sb.kind = ReflectedBindingKind::Storage;
    sb.min_binding_size = 16;
    writable.bindings = {st, sb};
    report.clear();
    JoinStats cbv_stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &writable}}, &slots, &report, &cbv_stats));
    CHECK(report.empty() && cbv_stats.table_slots_outside_rs == 2);
    if (slots.groups.size() == 1 && slots.groups[0].bindings.size() == 2) {
        const bridge::LayoutBinding& w = slots.groups[0].bindings[0];
        CHECK(w.entry.binding == 2 && w.join.table_parameter == 0 && w.join.table_slot == 1 &&
              w.join.register_class == d3d::DescriptorRangeType::Uav &&
              w.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture) &&
              w.entry.storage_format == 18);
        const bridge::LayoutBinding& s = slots.groups[0].bindings[1];
        CHECK(s.entry.binding == 5 && s.join.table_parameter == 0 && s.join.table_slot == 1 &&
              s.join.register_class == d3d::DescriptorRangeType::Uav &&
              s.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Buffer) &&
              s.entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage));
    } else {
        CHECK(false);
    }
    // Over a declared SRV it joins the slot as a UAV (the stage writes through the descriptor, #482:
    // compute stages image_store through s5 + 32 where the root signature declares an SRV).
    StageReflection over_srv;
    ReflectedBinding st_srv = st;
    st_srv.set_table_byte_offset(0);  // slot 0 = SRV t2 space 1
    over_srv.bindings = {st_srv};
    report.clear();
    JoinStats srv_stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &over_srv}}, &slots, &report, &srv_stats));
    CHECK(report.empty() && srv_stats.table_slots_outside_rs == 1);
    if (slots.groups.size() == 1 && slots.groups[0].bindings.size() == 1) {
        const bridge::LayoutBinding& w = slots.groups[0].bindings[0];
        CHECK(w.join.table_parameter == 0 && w.join.table_slot == 0 &&
              w.join.register_class == d3d::DescriptorRangeType::Uav &&
              w.entry.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture) && w.entry.storage_format == 18 &&
              w.entry.binding_type == static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly));
    } else {
        CHECK(false);
    }

    // Two stages that disagree on one binding.
    StageReflection a, b;
    ReflectedBinding x;
    x.kind = ReflectedBindingKind::Uniform;
    x.set_user_sgpr(8);
    x.set_table_byte_offset(32);
    a.bindings = {x};
    x.kind = ReflectedBindingKind::ReadOnlyStorage;
    x.set_table_byte_offset(0);
    b.bindings = {x};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &a}, {GpuShaderStageBits::Fragment, &b}},
                                &untouched, &report));
    CHECK(report.find("the stages disagree") != std::string::npos);
}

// S34 heap sources: parsed, and joined to a root-constants parameter for the index.
void test_heap_sources() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x00000000000000c3": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d-array",
         "source": {"resource_heap": {"base_user_sgpr": 11, "stride": 32, "index": {"user_sgpr": 10, "shift": 5}}}},
        {"group": 0, "binding": 1, "kind": "sampler",
         "source": {"sampler_heap": {"base_user_sgpr": 11, "stride": 16, "index": {"user_sgpr": 9, "shift": 4}}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    const StageReflection& ps = index.at(0xc3);
    CHECK(ps.bindings.size() == 2);
    CHECK(ps.bindings[0].source == ReflectedSource::ResourceHeap && ps.bindings[0].heap_base_sgpr() == 11 &&
          ps.bindings[0].heap_stride() == 32 && ps.bindings[0].heap_index_sgpr() == 10 && ps.bindings[0].heap_shift() == 5);
    CHECK(ps.bindings[1].source == ReflectedSource::SamplerHeap && ps.bindings[1].heap_stride() == 16 &&
          ps.bindings[1].heap_index_sgpr() == 9 && ps.bindings[1].heap_shift() == 4);

    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "fragment",
           "bindings": [{"group": 0, "binding": 0, "kind": "sampler",
                         "source": {"sampler_heap": {"base_user_sgpr": 11, "stride": 16}}}]}}})",
        &bad, &error));
    CHECK(error.find("sampler_heap needs") != std::string::npos);

    // ui_root_signature: [1] = 2 root constants at s9..s10.
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report));
    CHECK(report.empty());
    const bridge::LayoutBinding* tex = find(layout, 0, 0);
    CHECK(tex != nullptr && tex->join.heap == d3d::HeapAccess::Resource &&
          tex->join.register_class == d3d::DescriptorRangeType::Srv && tex->join.heap_index_parameter == 1 &&
          tex->join.heap_index_dword == 1 && tex->join.heap_shift == 5 &&
          tex->entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray));
    const bridge::LayoutBinding* smp = find(layout, 0, 1);
    CHECK(smp != nullptr && smp->join.heap == d3d::HeapAccess::Sampler &&
          smp->join.register_class == d3d::DescriptorRangeType::Sampler && smp->join.heap_index_parameter == 1 &&
          smp->join.heap_index_dword == 0 && smp->join.heap_shift == 4);

    // The index outside a constants parameter, and a texture from the sampler heap, are reported.
    StageReflection wrong = ps;
    wrong.bindings[0].set_heap_index_sgpr(8);  // the table
    wrong.bindings[1].kind = ReflectedBindingKind::Texture;
    report.clear();
    bridge::PipelineLayoutDesc untouched;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &wrong}}, &untouched, &report));
    CHECK(report.find("s8 is not inside a root-constants parameter") != std::string::npos);
    CHECK(report.find("cannot come from the sampler heap") != std::string::npos);
}

// G62: a direct table-slot join compiles to that table offset, past the declared ranges; a slot
// of a table of the other heap type stays unresolved.
void test_plan_direct_slot() {
    const d3d::RootSignatureDesc desc = ui_root_signature();
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    d3d::ShaderBinding tex;
    tex.binding = 1;
    tex.register_class = d3d::DescriptorRangeType::Srv;
    tex.table_parameter = 0;
    tex.table_slot = 5;
    d3d::ShaderBinding smp = tex;
    smp.binding = 2;
    smp.register_class = d3d::DescriptorRangeType::Sampler;
    const d3d::ShaderBinding bindings[] = {tex, smp};
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, bindings, d3d::WebGpuStage::Fragment);
    CHECK(plan.entries().size() == 2 && plan.unresolved_count() == 1);
    if (plan.entries().size() == 2) {
        CHECK(plan.entries()[0].source == d3d::PlanSource::DescriptorTable && plan.entries()[0].root_parameter_index == 0 &&
              plan.entries()[0].table_offset == 5);
        CHECK(plan.entries()[1].source == d3d::PlanSource::Unresolved);
    }
    CHECK(plan.table_windows().size() == 1 && plan.table_windows()[0].first_offset == 5);
}

// A pack translated before #1868 numbers the pixel stage's @group(0) from 0, like the vertex stage:
// the pair below (bindings trimmed from a real std-pack pipeline) reads a different descriptor of the
// same s8 table at @binding(0) in each stage, which no single layout can bind. Renumbering the legacy
// fragment stage from @binding(128) makes the pair join; current-numbered stages are left alone.
void test_legacy_fragment_binding_shift() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x9e9ed8a186a9c572": {
      "stage": "vertex",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "table_byte_offset": 5696},
         "min_binding_size_bytes": 64},
        {"group": 0, "binding": 1, "kind": "texture", "source": {"user_sgpr": 9, "table_byte_offset": 192},
         "view_dimension": "2d"}
      ]
    },
    "0xa5459e8d5891ed3b": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "table_byte_offset": 320},
         "min_binding_size_bytes": 256},
        {"group": 0, "binding": 1, "kind": "texture", "source": {"user_sgpr": 8, "table_byte_offset": 1600},
         "view_dimension": "2d"},
        {"group": 0, "binding": 2, "kind": "sampler",
         "source": {"inline_sampler": {"sdwords": [0, 12582912, 407896064, 0]}}}
      ]
    },
    "0x00000000000000f1": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 128, "kind": "uniform", "source": {"user_sgpr": 8, "table_byte_offset": 320},
         "min_binding_size_bytes": 16}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    // Two resource tables (s8, s9) with one unbounded SRV range each.
    d3d::RootSignatureDesc rs;
    for (uint32_t space = 0; space < 2; ++space) {
        d3d::DescriptorRangeDesc r;
        r.range_type = d3d::DescriptorRangeType::Srv;
        r.num_descriptors = d3d::kUnboundedDescriptorCount;
        r.register_space = space;
        d3d::RootParameterDesc t;
        t.parameter_type = d3d::RootParameterType::DescriptorTable;
        t.ranges = {r};
        rs.parameters.push_back(t);
    }
    const uint64_t vs = 0x9e9ed8a186a9c572ull, ps = 0xa5459e8d5891ed3bull;
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &index.at(vs)},
                                            {GpuShaderStageBits::Fragment, &index.at(ps)}},
                                &layout, &report));
    CHECK(report.find("@group(0) @binding(0) <- table at s8 + 320: the stages disagree") != std::string::npos);

    CHECK(shift_legacy_fragment_bindings(&index) == 1);  // the legacy pixel stage only
    CHECK(index.at(ps).group0_binding_shift == kLegacyFragmentBindingShift);
    CHECK(index.at(ps).bindings[0].binding == 128 && index.at(ps).bindings[2].binding == 130);
    CHECK(index.at(vs).group0_binding_shift == 0 && index.at(vs).bindings[1].binding == 1);
    CHECK(index.at(0xf1).group0_binding_shift == 0 && index.at(0xf1).bindings[0].binding == 128);
    CHECK(shift_legacy_fragment_bindings(&index) == 0);  // idempotent

    report.clear();
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &index.at(vs)},
                                           {GpuShaderStageBits::Fragment, &index.at(ps)}},
                               &layout, &report));
    CHECK(report.empty());
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 5);
    const bridge::LayoutBinding* v0 = find(layout, 0, 0);
    const bridge::LayoutBinding* p0 = find(layout, 0, 128);
    const bridge::LayoutBinding* p1 = find(layout, 0, 129);
    const bridge::LayoutBinding* p2 = find(layout, 0, 130);
    CHECK(v0 != nullptr && v0->entry.visibility == GpuShaderStageBits::Vertex && v0->entry.min_binding_size == 64);
    CHECK(p0 != nullptr && p0->entry.visibility == GpuShaderStageBits::Fragment && p0->entry.min_binding_size == 256);
    CHECK(p1 != nullptr && p1->entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Texture));
    CHECK(p2 != nullptr && p2->join.inline_sampler);

    // No room under maxBindingsPerBindGroup: left as it is.
    StageReflectionIndex wide;
    StageReflection big;
    big.stage = ReflectedStage::Fragment;
    ReflectedBinding hb;
    hb.binding = 0;
    big.bindings.push_back(hb);
    hb.binding = 127;
    big.bindings.push_back(hb);
    wide.emplace(1, big);
    CHECK(shift_legacy_fragment_bindings(&wide, 900) == 0 && wide.at(1).bindings[1].binding == 127);
    CHECK(shift_legacy_fragment_bindings(&wide) == 1 && wide.at(1).bindings[1].binding == 255);

    // With the pack: its stage decides (a fragment key whose sidecar reflection says "compute" is
    // still the pixel stage; a reflected fragment the pack holds as compute is not).
    StageReflectionIndex mixed;
    StageReflection as_compute;
    as_compute.stage = ReflectedStage::Compute;
    as_compute.bindings.push_back(ReflectedBinding{});
    mixed.emplace(2, as_compute);
    StageReflection as_fragment = as_compute;
    as_fragment.stage = ReflectedStage::Fragment;
    mixed.emplace(3, as_fragment);
    const ShaderPackIndex pack{{2, PackStage::Fragment}, {3, PackStage::Compute}};
    CHECK(shift_legacy_fragment_bindings(&mixed, kLegacyFragmentBindingShift, &pack) == 1);
    CHECK(mixed.at(2).bindings[0].binding == 128 && mixed.at(3).bindings[0].binding == 0);
}

// #482 contract: a sampler the stage builds from constants in its code comes as its four S# dwords
// ("inline_sampler": {"sdwords": [...]}) and is bound as the decoded sampler, whatever the root
// signature declares. Hand-made GFX10 S# words: clamp-to-edge bilinear with linear mips (filter 0x15),
// and a LESS_EQUAL comparison sampler with point filtering (filter 0x80).
void test_inline_sampler() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x00000000000000d4": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 34, "kind": "sampler",
         "source": {"inline_sampler": {"sdwords": [146, 15728640, 139460608, 0]}}},
        {"group": 0, "binding": 36, "kind": "comparison_sampler",
         "source": {"inline_sampler": {"sdwords": [12288, 15728640, 67108864, 0]}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    const StageReflection& ps = index.at(0xd4);
    CHECK(ps.bindings.size() == 2 && ps.bindings[0].source == ReflectedSource::InlineSampler);
    CHECK(ps.bindings[0].sampler_words()[0] == 0x92 && ps.bindings[0].sampler_words()[1] == 0x00F00000 &&
          ps.bindings[0].sampler_words()[2] == 0x08500000 && ps.bindings[0].sampler_words()[3] == 0);

    // A root signature without static samplers: the inline samplers join anyway.
    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc constants;
    constants.parameter_type = d3d::RootParameterType::Constants32Bit;
    constants.num_32bit_values = 1;
    rs.parameters = {constants};
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report));
    CHECK(report.empty());
    const bridge::LayoutBinding* lin = find(layout, 0, 34);
    CHECK(lin != nullptr && lin->join.inline_sampler && lin->join.register_class == d3d::DescriptorRangeType::Sampler);
    if (lin != nullptr) {
        CHECK(lin->join.sampler.filter == 0x15 && lin->join.sampler.address_u == 3 && lin->join.sampler.address_v == 3 &&
              lin->join.sampler.max_lod == 15.0f && lin->join.sampler.comparison_func == 0);
        CHECK(lin->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Filtering));
    }
    const bridge::LayoutBinding* cmp = find(layout, 0, 36);
    CHECK(cmp != nullptr && cmp->join.inline_sampler);
    if (cmp != nullptr) {
        CHECK(cmp->join.sampler.filter == 0x80 && cmp->join.sampler.comparison_func == 4 &&
              cmp->join.sampler.address_u == 1);
        CHECK(cmp->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Comparison));
    }

    // Words that are not a sampler (dword 3 bits 12..29 are zero in every S#) and a texture binding
    // with an inline sampler source fail the join, with the words in the key.
    StageReflection bad = ps;
    bad.bindings[0].set_sampler_word(3, 0x1000);
    bad.bindings[1].kind = ReflectedBindingKind::Texture;
    report.clear();
    bridge::PipelineLayoutDesc untouched;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad}}, &untouched, &report));
    CHECK(report.find("@group(0) @binding(34) <- inline sampler 00000092 00f00000 08500000 00001000: the inline "
                      "sampler words do not decode") != std::string::npos);
    CHECK(report.find("a texture binding cannot take an inline sampler") != std::string::npos);

    // Malformed sdwords are rejected by the parser.
    for (const char* words : {"[1, 2, 3]", "[1, 2, 3, -1]", "[1, 2, 3, 4294967296]", "[1, 2, 3, 0.5]", "7"}) {
        const std::string bad_doc = std::string(R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {
            "0x1": {"stage": "fragment", "bindings": [{"group": 0, "binding": 0, "kind": "sampler",
            "source": {"inline_sampler": {"sdwords": )") + words + "}}}]}}}";
        StageReflectionIndex rejected;
        CHECK(!parse_stage_reflection_json(bad_doc, &rejected, &error));
        CHECK(error.find("inline_sampler needs sdwords") != std::string::npos);
    }
}

}  // namespace

// G62 (#482): CB-indexed heap sources (SM 6.6 ResourceDescriptorHeap[cb.index]) parse and join to
// the root parameter holding the CB: a root CBV, a table slot's CBV or root constants.
void test_cbv_indexed_heap_sources() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x00000000000000c4": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 11, "root_descriptor": true},
                                                  "byte_offset": 16, "shift": 5, "stride": 32}}},
        {"group": 0, "binding": 1, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 8, "table_byte_offset": 32},
                                                  "byte_offset": 4, "shift": 5, "bit_offset": 16, "mask": 65535}}},
        {"group": 0, "binding": 2, "kind": "sampler",
         "source": {"cbv_indexed_sampler_heap": {"cbv": {"user_sgpr": 9, "root_constants": true},
                                                 "byte_offset": 4, "shift": 4}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    const StageReflection& ps = index.at(0xc4);
    CHECK(ps.bindings.size() == 3);
    const ReflectedBinding& b0 = ps.bindings[0];
    CHECK(b0.source == ReflectedSource::CbvIndexedResourceHeap && b0.cbv() == ReflectedCbv::RootDescriptor &&
          b0.user_sgpr() == 11 && b0.cb_byte_offset() == 16 && b0.heap_shift() == 5 && b0.heap_stride() == 32 &&
          b0.cb_bit_offset() == 0 && b0.cb_mask() == 0xffffffffu);
    const ReflectedBinding& b1 = ps.bindings[1];
    CHECK(b1.source == ReflectedSource::CbvIndexedResourceHeap && b1.cbv() == ReflectedCbv::Table &&
          b1.table_byte_offset() == 32 && b1.cb_bit_offset() == 16 && b1.cb_mask() == 0xffff);
    const ReflectedBinding& b2 = ps.bindings[2];
    CHECK(b2.source == ReflectedSource::CbvIndexedSamplerHeap && b2.cbv() == ReflectedCbv::RootConstants &&
          b2.user_sgpr() == 9 && b2.cb_byte_offset() == 4 && b2.heap_shift() == 4);

    // Malformed: no cbv, unaligned byte offset, shift out of range.
    for (const char* src : {R"({"cbv_indexed_resource_heap": {"byte_offset": 0, "shift": 5}})",
                            R"({"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 11, "root_descriptor": true}, "byte_offset": 2, "shift": 5}})",
                            R"({"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 11, "root_descriptor": true}, "byte_offset": 0, "shift": 32}})",
                            R"({"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 8}, "byte_offset": 0, "shift": 5}})"}) {
        const std::string bad_doc = std::string(R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "fragment", "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": )") +
                                    src + "}]}}}";
        StageReflectionIndex bad;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &error));
        CHECK(error.find("cbv_indexed_resource_heap needs") != std::string::npos);
    }

    // ui_root_signature: table at s8 (p0), 2 constants at s9..s10 (p1), root CBV at s11 (p2).
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report));
    CHECK(report.empty());
    const bridge::LayoutBinding* t0 = find(layout, 0, 0);
    CHECK(t0 != nullptr && t0->join.heap == d3d::HeapAccess::Resource &&
          t0->join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor &&
          t0->join.register_class == d3d::DescriptorRangeType::Srv && t0->join.heap_index_parameter == 2 &&
          t0->join.cb_byte_offset == 16 && t0->join.heap_shift == 5);
    const bridge::LayoutBinding* t1 = find(layout, 0, 1);
    CHECK(t1 != nullptr && t1->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
          t1->join.heap_index_parameter == 0 && t1->join.cb_table_slot == 1 && t1->join.cb_byte_offset == 4 &&
          t1->join.cb_bit_offset == 16 && t1->join.cb_mask == 0xffff);
    const bridge::LayoutBinding* s2 = find(layout, 0, 2);
    CHECK(s2 != nullptr && s2->join.heap == d3d::HeapAccess::Sampler &&
          s2->join.heap_index_source == d3d::HeapIndexSource::CbRootConstants &&
          s2->join.register_class == d3d::DescriptorRangeType::Sampler && s2->join.heap_index_parameter == 1 &&
          s2->join.cb_byte_offset == 4 && s2->join.heap_shift == 4);

    // The plan the bridge builds from these joins resolves all three as heap-indexed entries.
    d3d::RootSignature built;
    CHECK(d3d::RootSignature::build(rs, &built).ok());
    const d3d::ShaderBinding joins[] = {t0->join, t1->join, s2->join};
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(built, joins, d3d::WebGpuStage::Fragment);
    CHECK(plan.unresolved_count() == 0 && plan.parameter_mask() == 7);

    // Wrong parameter types, a constants offset past the parameter, a sampler from the resource heap.
    StageReflection wrong = ps;
    wrong.bindings[0].set_user_sgpr(9);   // constants, not a root CBV
    wrong.bindings[1].set_user_sgpr(11);  // root CBV, not a table
    wrong.bindings[2].set_cb_byte_offset(8);
    report.clear();
    bridge::PipelineLayoutDesc untouched;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &wrong}}, &untouched, &report));
    CHECK(report.find("is not a root CBV") != std::string::npos);
    CHECK(report.find("is not a CBV_SRV_UAV descriptor table") != std::string::npos);
    CHECK(report.find("is not root constants covering byte 8") != std::string::npos);
    StageReflection wrong_heap = ps;
    wrong_heap.bindings[2].source = ReflectedSource::CbvIndexedResourceHeap;
    wrong_heap.bindings[1].set_user_sgpr(12);  // no parameter starts there
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &wrong_heap}}, &untouched, &report));
    CHECK(report.find("cannot come from the resource heap") != std::string::npos);
    CHECK(report.find("no root parameter starts at s12") != std::string::npos);
}

// G62 (#482): lane-indexed heap windows (VGPR / waterfall bindless) parse and validate, and the
// join refuses them with their own, counted reason until the bridge can bind descriptor arrays.
void test_lane_indexed_heap_sources() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x00000000000000c5": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "texture",
         "source": {"lane_indexed_resource_heap": {"max_count": 64, "shift": 5, "stride": 32}}},
        {"group": 0, "binding": 1, "kind": "sampler",
         "source": {"lane_indexed_sampler_heap": {"max_count": 16, "shift": 4,
                    "window_base": {"cbv": {"user_sgpr": 11, "root_descriptor": true}, "byte_offset": 8,
                                    "bit_offset": 8, "mask": 255}}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    const StageReflection& ps = index.at(0xc5);
    CHECK(ps.bindings.size() == 2);
    const ReflectedBinding& b0 = ps.bindings[0];
    CHECK(b0.source == ReflectedSource::LaneIndexedResourceHeap && b0.lane_max_count() == 64 && b0.heap_shift() == 5 &&
          b0.heap_stride() == 32 && !b0.lane_has_window_base());
    const ReflectedBinding& b1 = ps.bindings[1];
    CHECK(b1.source == ReflectedSource::LaneIndexedSamplerHeap && b1.lane_max_count() == 16 && b1.heap_shift() == 4 &&
          b1.lane_has_window_base() && b1.cbv() == ReflectedCbv::RootDescriptor && b1.user_sgpr() == 11 &&
          b1.cb_byte_offset() == 8 && b1.cb_bit_offset() == 8 && b1.cb_mask() == 255);

    // Malformed: no max_count, zero or oversized window, shift out of range, bad window base.
    for (const char* src :
         {R"({"lane_indexed_resource_heap": {"shift": 5}})",
          R"({"lane_indexed_resource_heap": {"max_count": 0, "shift": 5}})",
          R"({"lane_indexed_resource_heap": {"max_count": 257, "shift": 5}})",
          R"({"lane_indexed_resource_heap": {"max_count": 8, "shift": 32}})",
          R"({"lane_indexed_resource_heap": {"max_count": 8, "shift": 5, "window_base": {"byte_offset": 0}}})",
          R"({"lane_indexed_resource_heap": {"max_count": 8, "shift": 5, "window_base": {"cbv": {"user_sgpr": 11, "root_descriptor": true}, "byte_offset": 6}}})",
          R"({"lane_indexed_resource_heap": 3})"}) {
        const std::string bad_doc = std::string(R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "fragment", "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": )") +
                                    src + "}]}}}";
        StageReflectionIndex bad;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &error));
        CHECK(error.find("lane_indexed_resource_heap needs") != std::string::npos);
    }

    // Well formed without binding_arrays: degrades to scalar heap bindings at the window base
    // (window_base + 0, or constant slot 0 without window_base), counted in lane_indexed_bindings.
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats));
    CHECK(report.empty());
    CHECK(stats.lane_indexed_bindings == 2 && stats.lane_indexed_arrays == 0 && stats.table_slots_outside_rs == 0);
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 2);
    if (layout.groups.size() == 1 && layout.groups[0].bindings.size() == 2) {
        const bridge::LayoutBinding& tex = layout.groups[0].bindings[0];
        CHECK(tex.entry.binding_array_size == 0 && tex.join.array_size == 0 && tex.join.array_index == 0);
        CHECK(tex.join.heap == d3d::HeapAccess::Resource && tex.join.heap_shift == 5 &&
              tex.join.heap_index_source == d3d::HeapIndexSource::Constant &&
              tex.join.register_class == d3d::DescriptorRangeType::Srv);
        const bridge::LayoutBinding& smp = layout.groups[0].bindings[1];
        CHECK(smp.entry.binding_array_size == 0 && smp.join.array_size == 0 && smp.join.array_index == 0);
        CHECK(smp.join.heap == d3d::HeapAccess::Sampler && smp.join.heap_shift == 4 &&
              smp.join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor &&
              smp.join.heap_index_parameter == 2 && smp.join.cb_byte_offset == 8 && smp.join.cb_bit_offset == 8 &&
              smp.join.cb_mask == 255 && smp.join.register_class == d3d::DescriptorRangeType::Sampler);
        d3d::RootSignature built;
        CHECK(d3d::RootSignature::build(rs, &built).ok());
        d3d::ShaderBinding joins[2] = {tex.join, smp.join};
        joins[0].binding = 0;
        joins[1].binding = 1;
        const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(built, joins, d3d::WebGpuStage::Fragment);
        CHECK(plan.unresolved_count() == 0 && plan.entries().size() == 2);
    }

    // A consumer that binds binding arrays: both windows join as arrays of max_count heap descriptors.
    bridge::PipelineLayoutDesc arrays;
    report.clear();
    JoinStats array_stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &arrays, &report, &array_stats,
                               JoinOptions{true}));
    CHECK(report.empty());
    CHECK(array_stats.lane_indexed_bindings == 0 && array_stats.lane_indexed_arrays == 2);
    CHECK(arrays.groups.size() == 1 && arrays.groups[0].bindings.size() == 2);
    if (arrays.groups.size() == 1 && arrays.groups[0].bindings.size() == 2) {
        const bridge::LayoutBinding& tex = arrays.groups[0].bindings[0];
        CHECK(tex.entry.binding_array_size == 64 && tex.join.array_size == 64 && tex.join.array_index == 0);
        CHECK(tex.join.heap == d3d::HeapAccess::Resource && tex.join.heap_shift == 5 &&
              tex.join.heap_index_source == d3d::HeapIndexSource::Constant);
        CHECK(tex.join.register_class == d3d::DescriptorRangeType::Srv);
        const bridge::LayoutBinding& smp = arrays.groups[0].bindings[1];
        CHECK(smp.entry.binding_array_size == 16 && smp.join.array_size == 16);
        CHECK(smp.join.heap == d3d::HeapAccess::Sampler && smp.join.heap_shift == 4 &&
              smp.join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor && smp.join.cb_byte_offset == 8 &&
              smp.join.cb_bit_offset == 8 && smp.join.cb_mask == 255);
        CHECK(smp.join.register_class == d3d::DescriptorRangeType::Sampler);
    }

    // Malformed joins are not counted as lane-indexed: wrong heap for the kind, a window base that is
    // not a root CBV.
    StageReflection wrong = ps;
    wrong.bindings[0].source = ReflectedSource::LaneIndexedSamplerHeap;
    wrong.bindings[1].set_user_sgpr(9);  // root constants, not a root CBV
    report.clear();
    JoinStats wrong_stats;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &wrong}}, &layout, &report, &wrong_stats));
    CHECK(wrong_stats.lane_indexed_bindings == 0);
    CHECK(report.find("cannot come from the sampler heap") != std::string::npos);
    CHECK(report.find("window base: root parameter 1 is not a root CBV") != std::string::npos);

    // A stage without lane-indexed bindings joined next to one with them succeeds via scalar fallback.
    StageReflection vs;
    vs.stage = ReflectedStage::Vertex;
    report.clear();
    JoinStats mixed;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &vs}, {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report, &mixed));
    CHECK(report.empty() && mixed.lane_indexed_bindings == 2 && mixed.lane_indexed_arrays == 0);
}

// S63 (#482, #1394): the translator's exact lane-indexed sidecar sources (rdna2_to_wgsl.rs tests)
// parse at every sidecar version, and join as binding arrays; a non-power-of-two scale (shift 0,
// stride 24 from s_mul_i32) joins with that stride, a power-of-two stride as the shift.
void test_s63_lane_indexed_sidecar() {
    for (int version : {1, 2, 3}) {
        const std::string doc =
            std::string(R"({"schema": "playgta6-stage-reflection", "version": )") + std::to_string(version) + R"(,
  "stages": {"0x00000000000000d1": {"stage": "fragment", "bindings": [
    {"group": 0, "binding": 0, "kind": "texture",
     "source": {"lane_indexed_resource_heap": {"max_count": 64, "shift": 5, "stride": 32}}},
    {"group": 0, "binding": 1, "kind": "sampler",
     "source": {"lane_indexed_sampler_heap": {"max_count": 16, "shift": 4, "stride": 16}}},
    {"group": 0, "binding": 2, "kind": "texture",
     "source": {"lane_indexed_resource_heap": {"max_count": 64, "shift": 0, "stride": 24}}}]},
  "0x00000000000000d2": {"stage": "fragment", "bindings": [
    {"group": 0, "binding": 0, "kind": "texture",
     "source": {"lane_indexed_resource_heap": {"max_count": 32, "shift": 5, "stride": 32, "window_base": {"cbv": {"user_sgpr": 10, "root_descriptor": true}, "byte_offset": 8}}}},
    {"group": 0, "binding": 1, "kind": "texture",
     "source": {"lane_indexed_resource_heap": {"max_count": 8, "shift": 5, "stride": 32, "window_base": {"cbv": {"user_sgpr": 8, "table_byte_offset": 64}, "byte_offset": 4, "bit_offset": 8, "mask": 255}}}}]}}})";
        StageReflectionIndex index;
        std::string error;
        CHECK(parse_stage_reflection_json(doc, &index, &error));
        if (index.size() != 2) {
            continue;
        }
        const StageReflection& ps = index.at(0xd1);
        CHECK(ps.bindings.size() == 3);
        CHECK(ps.bindings[2].source == ReflectedSource::LaneIndexedResourceHeap && ps.bindings[2].heap_shift() == 0 &&
              ps.bindings[2].heap_stride() == 24 && ps.bindings[2].lane_max_count() == 64);
        const StageReflection& based = index.at(0xd2);
        CHECK(based.bindings.size() == 2);
        const ReflectedBinding& root = based.bindings[0];
        CHECK(root.lane_has_window_base() && root.cbv() == ReflectedCbv::RootDescriptor && root.user_sgpr() == 10 &&
              root.cb_byte_offset() == 8 && root.cb_bit_offset() == 0 && root.cb_mask() == 0xffffffffu &&
              root.lane_max_count() == 32);
        const ReflectedBinding& table = based.bindings[1];
        CHECK(table.lane_has_window_base() && table.cbv() == ReflectedCbv::Table && table.user_sgpr() == 8 &&
              table.table_byte_offset() == 64 && table.cb_byte_offset() == 4 && table.cb_bit_offset() == 8 &&
              table.cb_mask() == 255 && table.lane_max_count() == 8);

        const d3d::RootSignatureDesc rs = ui_root_signature();
        bridge::PipelineLayoutDesc layout;
        std::string report;
        JoinStats stats;
        CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats,
                                   JoinOptions{true}));
        CHECK(report.empty() && stats.lane_indexed_arrays == 3 && stats.lane_indexed_bindings == 0);
        CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 3);
        if (layout.groups.size() == 1 && layout.groups[0].bindings.size() == 3) {
            const auto& b = layout.groups[0].bindings;
            CHECK(b[0].entry.binding_array_size == 64 && b[0].join.heap_shift == 5 && b[0].join.heap_stride == 0);
            CHECK(b[1].entry.binding_array_size == 16 && b[1].join.heap == d3d::HeapAccess::Sampler &&
                  b[1].join.heap_shift == 4 && b[1].join.heap_stride == 0);
            CHECK(b[2].entry.binding_array_size == 64 && b[2].join.heap_shift == 0 && b[2].join.heap_stride == 24 &&
                  b[2].join.array_size == 64);
        }
        // Without binding arrays the same stage degrades to scalar heap bindings at slot 0,
        // preserving non-power-of-two stride and counting all three in lane_indexed_bindings.
        report.clear();
        JoinStats off;
        CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &off));
        CHECK(report.empty() && off.lane_indexed_bindings == 3 && off.lane_indexed_arrays == 0);
        if (layout.groups.size() == 1 && layout.groups[0].bindings.size() == 3) {
            const auto& b = layout.groups[0].bindings;
            CHECK(b[0].entry.binding_array_size == 0 && b[0].join.array_size == 0 &&
                  b[0].join.heap_index_source == d3d::HeapIndexSource::Constant && b[0].join.heap_shift == 5);
            CHECK(b[1].entry.binding_array_size == 0 && b[1].join.array_size == 0 &&
                  b[1].join.heap == d3d::HeapAccess::Sampler && b[1].join.heap_shift == 4);
            CHECK(b[2].entry.binding_array_size == 0 && b[2].join.array_size == 0 &&
                  b[2].join.heap_shift == 0 && b[2].join.heap_stride == 24);
        }
    }
}

// Root-descriptor sources over a descriptor table (G62, #482): the user SGPR starts a table, so
// the binding joins as a table slot: slot 0 by default, the sidecar's table_byte_offset from
// version 2 (ignored in version 1).
std::string root_table_sidecar(int version) {
    return std::string(R"({"schema": "playgta6-stage-reflection", "version": )") + std::to_string(version) +
           R"(, "stages": {"0xc3": {"stage": "fragment", "bindings": [
             {"group": 0, "binding": 0, "kind": "read_only_storage", "source": {"user_sgpr": 8, "root_descriptor": true}},
             {"group": 0, "binding": 1, "kind": "uniform",
              "source": {"user_sgpr": 8, "root_descriptor": true, "table_byte_offset": 32}},
             {"group": 0, "binding": 2, "kind": "uniform", "source": {"user_sgpr": 11, "root_descriptor": true}}]}}})";
}

void test_root_descriptor_over_table() {
    const d3d::RootSignatureDesc rs = ui_root_signature();
    std::string error;

    // Version 1: the offset is not part of the format; both table bindings join at slot 0 (SRV t2).
    StageReflectionIndex v1;
    CHECK(parse_stage_reflection_json(root_table_sidecar(1), &v1, &error));
    const StageReflection& ps1 = v1.at(0xc3);
    CHECK(ps1.bindings.size() == 3 && ps1.bindings[1].source == ReflectedSource::RootDescriptor &&
          !ps1.bindings[1].root_table_offset_given && ps1.bindings[1].table_byte_offset() == 0);
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    StageReflection only_srv = ps1;
    only_srv.bindings.erase(only_srv.bindings.begin() + 1);
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &only_srv}}, &layout, &report, &stats));
    CHECK(report.empty());
    CHECK(stats.root_descriptor_tables == 1 && stats.table_slots_outside_rs == 0);
    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    CHECK(b0 != nullptr && b0->join.register_class == d3d::DescriptorRangeType::Srv && b0->join.shader_register == 2 &&
          b0->join.register_space == 1 && b0->join.table_parameter == d3d::kNoIndex);
    // A real root CBV keeps its root-descriptor join and is not counted.
    const bridge::LayoutBinding* b2 = find(layout, 0, 2);
    CHECK(b2 != nullptr && b2->join.register_class == d3d::DescriptorRangeType::Cbv && b2->join.shader_register == 7);
    // v1 ignores the offset: the uniform binding also joins slot 0 (SRV t2, a buffer view).
    stats = JoinStats{};
    report.clear();
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps1}}, &layout, &report, &stats));
    CHECK(stats.root_descriptor_tables == 2 && stats.table_slots_outside_rs == 0);
    const bridge::LayoutBinding* u1 = find(layout, 0, 1);
    CHECK(u1 != nullptr && u1->join.register_class == d3d::DescriptorRangeType::Srv && u1->join.shader_register == 2 &&
          u1->join.register_space == 1);
    // A slot past the declared ranges joins by slot.
    StageReflection past = ps1;
    past.bindings = {ps1.bindings[0]};
    past.bindings[0].root_table_offset_given = true;
    past.bindings[0].set_table_byte_offset(64);
    stats = JoinStats{};
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &past}}, &layout, &report, &stats));
    CHECK(stats.root_descriptor_tables == 1 && stats.table_slots_outside_rs == 1);
    const bridge::LayoutBinding* p0 = find(layout, 0, 0);
    CHECK(p0 != nullptr && p0->join.table_parameter == 0 && p0->join.table_slot == 2);

    // Version 2: the given table_byte_offset picks slot 1 (CBV b0 space 1).
    StageReflectionIndex v2;
    CHECK(parse_stage_reflection_json(root_table_sidecar(2), &v2, &error));
    const StageReflection& ps2 = v2.at(0xc3);
    CHECK(ps2.bindings[1].root_table_offset_given && ps2.bindings[1].table_byte_offset() == 32);
    CHECK(!ps2.bindings[0].root_table_offset_given);
    stats = JoinStats{};
    report.clear();
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps2}}, &layout, &report, &stats));
    CHECK(report.empty());
    CHECK(stats.root_descriptor_tables == 2 && stats.table_slots_outside_rs == 0);
    u1 = find(layout, 0, 1);
    CHECK(u1 != nullptr && u1->join.register_class == d3d::DescriptorRangeType::Cbv && u1->join.shader_register == 0 &&
          u1->join.register_space == 1 && u1->join.table_parameter == d3d::kNoIndex);

    // A misaligned offset fails the join like a table source; an unknown version is rejected.
    StageReflection bad = ps2;
    bad.bindings[1].set_table_byte_offset(36);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad}}, &layout, &report));
    CHECK(report.find("not a descriptor boundary") != std::string::npos);
    StageReflectionIndex v4;
    CHECK(!parse_stage_reflection_json(root_table_sidecar(4), &v4, &error));
    CHECK(error.find("version") != std::string::npos);
    // Root constants are still not a root descriptor.
    StageReflection consts = ps1;
    consts.bindings = {ps1.bindings[0]};
    consts.bindings[0].set_user_sgpr(9);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &consts}}, &layout, &report));
    CHECK(report.find("is not a root descriptor") != std::string::npos);
}

// G66: a mesh stage's compute translation carries its output record layout.
void test_mesh_output() {
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x4d535343000000d7": {"stage": "compute",
            "mesh_output": {"max_vertices": 64, "max_primitives": 126, "vertex_words": 12}}}})",
        &index, &error));
    const auto it = index.find(0x4d535343000000d7ull);
    CHECK(it != index.end() && it->second.has_mesh_output && it->second.mesh_output.max_vertices == 64 &&
          it->second.mesh_output.max_primitives == 126 && it->second.mesh_output.vertex_words == 12);
    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "compute",
            "mesh_output": {"max_vertices": 64, "max_primitives": 126, "vertex_words": 10}}}})",
        &bad, &error));
}

// G62 / #482 (sidecar version 3): a binding whose descriptor origin the translator could not trace
// comes with an "unresolved" source. The stage still joins: the binding is bound as the worker's
// default for its kind (no register), counted in JoinStats::unresolved_bindings.
void test_unresolved_source() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x00000000000000e1": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "root_constants": true}},
        {"group": 0, "binding": 1, "kind": "texture", "view_dimension": "2d", "source": {"unresolved": true}},
        {"group": 0, "binding": 2, "kind": "sampler", "source": {"unresolved": "cb_dynamic_offset"}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    const StageReflection& ps = index.at(0xe1);
    CHECK(ps.bindings.size() == 3 && ps.bindings[1].source == ReflectedSource::Unresolved &&
          ps.bindings[2].source == ReflectedSource::Unresolved);
    CHECK(ps.bindings[1].unresolved_reason_kind == UnresolvedReasonKind::Unspecified &&
          ps.bindings[1].unresolved_reason().empty() && ps.bindings[1].unresolved_reason_id() == 0);
    CHECK(ps.bindings[2].unresolved_reason_kind == UnresolvedReasonKind::Other &&
          ps.bindings[2].unresolved_reason() == "cb_dynamic_offset");

    d3d::RootSignatureDesc desc;
    d3d::RootParameterDesc constants;
    constants.parameter_type = d3d::RootParameterType::Constants32Bit;
    constants.num_32bit_values = 4;
    desc.parameters = {constants};
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(desc, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats));
    CHECK(report.empty() && stats.unresolved_bindings == 2);
    const bridge::LayoutBinding* tex = find(layout, 0, 1);
    CHECK(tex != nullptr && tex->join.register_class == d3d::DescriptorRangeType::Srv &&
          tex->join.shader_register == d3d::kNoIndex && tex->join.register_space == d3d::kNoIndex &&
          tex->join.heap == d3d::HeapAccess::None && tex->join.table_parameter == d3d::kNoIndex &&
          tex->entry.type == static_cast<uint8_t>(GpuBindingLayoutType::Texture));
    const bridge::LayoutBinding* samp = find(layout, 0, 2);
    CHECK(samp != nullptr && samp->join.register_class == d3d::DescriptorRangeType::Sampler &&
          samp->join.shader_register == d3d::kNoIndex);
    // The planner finds no slot for them (bound as the worker's default); the root constants resolve.
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    std::vector<d3d::ShaderBinding> bindings;
    for (const auto& g : layout.groups) {
        for (const auto& lb : g.bindings) {
            d3d::ShaderBinding sb = lb.join;
            sb.binding = lb.entry.binding;
            bindings.push_back(sb);
        }
    }
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, bindings, d3d::WebGpuStage::Fragment);
    CHECK(plan.entries().size() == 3 && plan.unresolved_count() == 2);

    // Before version 3, not literally true, or on a writable kind: malformed.
    const char* bad_docs[] = {
        R"({"schema": "playgta6-stage-reflection", "version": 2, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": {"unresolved": true}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": {"unresolved": false}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": {"unresolved": ""}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 0, "binding": 0, "kind": "storage", "source": {"unresolved": true}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 0, "binding": 0, "kind": "storage_texture", "storage_format": 18,
                          "source": {"unresolved": true}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 4, "stages": {}})",
    };
    for (const char* bad_doc : bad_docs) {
        StageReflectionIndex bad;
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &error));
    }
}

// docs/RAYTRACING_DESIGN.md C3: a stage that reflects the arena bindings (group 3, 16..21) gets the
// runtime-owned group appended; the arena bindings are not joined to the root signature.
void test_rt_arena_bindings() {
    const char* doc = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0x7a": {"stage": "compute", "bindings": [
        {"group": 3, "binding": 16, "kind": "storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 20, "kind": "read_only_storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 21, "kind": "storage", "source": {"rt_arena": true}},
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 4, "root_constants": true}}]},
      "0x7b": {"stage": "compute", "rt_arena": true, "bindings": [], "address_sources": [{"kind": "root_param", "index": 3, "extent": 4096}, {"kind": "root_constants", "index": 0, "dword": 2, "bvh_root": true}]},
      "0x7c": {"stage": "compute", "bindings": []}}})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(index.at(0x7a).rt_arena_mask == ((1u << 0) | (1u << 4) | (1u << 5)));
    CHECK(index.at(0x7a).bindings.size() == 1);  // the arena bindings are runtime-owned
    CHECK(index.at(0x7b).rt_arena_mask == 0x3f && index.at(0x7c).rt_arena_mask == 0);
    {
        const auto& a = index.at(0x7b).address_sources;
        CHECK(a.size() == 2 && a[0].index == 3 && a[0].extent == 4096 && !a[0].bvh_root);
        CHECK(a[1].dword == 2 && a[1].bvh_root && index.at(0x7a).address_sources.empty());
    }

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc rc;
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.num_32bit_values = 4;
    rs.parameters.push_back(rc);
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &index.at(0x7a)}}, &layout, &report));
    CHECK(layout.rt_arena && layout.groups.size() == 1);  // the runtime appends group 3 itself
    bridge::PipelineLayoutDesc plain;
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &index.at(0x7c)}}, &plain, &report));
    CHECK(!plain.rt_arena);

    // Only group 3, bindings 16..21 may be arena bindings.
    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 3, "binding": 22, "kind": "storage", "source": {"rt_arena": true}}]}}})",
        &bad, &error));
    CHECK(error.find("rt_arena binding") != std::string::npos);
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 2, "binding": 16, "kind": "storage", "source": {"rt_arena": true}}]}}})",
        &bad, &error));
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 3, "binding": 15, "kind": "storage", "source": {"rt_arena": true}}]}}})",
        &bad, &error));
}

// G83 (#1748 / #651): comprehensive v3 unresolved read-only vs writable rejection, v1/v2 rejection,
// and multi-stage sharing agreement (unresolved + unresolved, resolved + unresolved, mismatches).
void test_g83_unresolved_and_multistage() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x0000000000000e10": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "min_binding_size_bytes": 64, "source": {"unresolved": true}},
        {"group": 0, "binding": 1, "kind": "read_only_storage", "source": {"unresolved": "dynamic_cb_index"}},
        {"group": 0, "binding": 2, "kind": "texture", "view_dimension": "cube", "source": {"unresolved": true}},
        {"group": 0, "binding": 3, "kind": "sampler", "source": {"unresolved": "inline_dynamic"}},
        {"group": 0, "binding": 4, "kind": "comparison_sampler", "source": {"unresolved": true}}
      ]
    }
  }
})";
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &idx, &error));
    CHECK(error.empty() && idx.size() == 1);
    const StageReflection& ps = idx.at(0xe10);
    CHECK(ps.bindings.size() == 5);

    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats));
    CHECK(report.empty() && stats.unresolved_bindings == 5);
    const bridge::LayoutBinding* u0 = find(layout, 0, 0);
    const bridge::LayoutBinding* ro1 = find(layout, 0, 1);
    const bridge::LayoutBinding* t2 = find(layout, 0, 2);
    const bridge::LayoutBinding* s3 = find(layout, 0, 3);
    const bridge::LayoutBinding* cs4 = find(layout, 0, 4);
    CHECK(u0 != nullptr && u0->join.register_class == d3d::DescriptorRangeType::Cbv &&
          u0->join.shader_register == d3d::kNoIndex && u0->entry.min_binding_size == 64);
    CHECK(ro1 != nullptr && ro1->join.register_class == d3d::DescriptorRangeType::Srv &&
          ro1->join.shader_register == d3d::kNoIndex);
    CHECK(t2 != nullptr && t2->join.register_class == d3d::DescriptorRangeType::Srv &&
          t2->entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Cube));
    CHECK(s3 != nullptr && s3->join.register_class == d3d::DescriptorRangeType::Sampler &&
          s3->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Filtering));
    CHECK(cs4 != nullptr && cs4->join.register_class == d3d::DescriptorRangeType::Sampler &&
          cs4->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Comparison));

    // Reject v1, v2, mixed-key unresolved source, and writable kinds in JSON.
    const char* bad_json[] = {
        R"({"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "uniform", "source": {"unresolved": true}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 2, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture", "source": {"unresolved": "reason"}}]}}})",
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture",
                          "source": {"unresolved": true, "user_sgpr": 8}}]}}})",
    };
    for (const char* bdoc : bad_json) {
        StageReflectionIndex rejected;
        error.clear();
        CHECK(!parse_stage_reflection_json(bdoc, &rejected, &error));
        CHECK(!error.empty());
    }

    // Programmatic writable unresolved bindings are rejected cleanly in join_pipeline_layout too.
    for (const ReflectedBindingKind wk : {ReflectedBindingKind::Storage, ReflectedBindingKind::StorageTexture}) {
        StageReflection st;
        ReflectedBinding wb;
        wb.group = 0;
        wb.binding = 0;
        wb.kind = wk;
        wb.storage_format = 18;
        wb.source = ReflectedSource::Unresolved;
        st.bindings = {wb};
        bridge::PipelineLayoutDesc untouched;
        JoinStats wstats;
        report.clear();
        CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &st}}, &untouched, &report, &wstats));
        CHECK(wstats.unresolved_bindings == 0);
        CHECK(report.find("<- unresolved") != std::string::npos);
        CHECK(report.find("cannot have an unresolved source") != std::string::npos);
    }

    // Multi-stage: two stages sharing the same unresolved binding merge visibility and count ONCE.
    StageReflection vs_u, ps_u;
    vs_u.stage = ReflectedStage::Vertex;
    ps_u.stage = ReflectedStage::Fragment;
    ReflectedBinding ub;
    ub.group = 0;
    ub.binding = 0;
    ub.kind = ReflectedBindingKind::Uniform;
    ub.min_binding_size = 64;
    ub.source = ReflectedSource::Unresolved;
    vs_u.bindings = {ub};
    ub.min_binding_size = 128;
    ps_u.bindings = {ub};
    stats = JoinStats{};
    report.clear();
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &vs_u}, {GpuShaderStageBits::Fragment, &ps_u}},
                               &layout, &report, &stats));
    CHECK(report.empty() && stats.unresolved_bindings == 1);
    const bridge::LayoutBinding* shared_u = find(layout, 0, 0);
    CHECK(shared_u != nullptr &&
          shared_u->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment) &&
          shared_u->entry.min_binding_size == 128 && shared_u->join.shader_register == d3d::kNoIndex);

    // Multi-stage: resolved + unresolved on the same read-only WebGPU entry adopts the resolved
    // source symmetrically (both orders) and does not count as unresolved.
    StageReflection vs_res;
    vs_res.stage = ReflectedStage::Vertex;
    ReflectedBinding rb;
    rb.group = 0;
    rb.binding = 0;
    rb.kind = ReflectedBindingKind::Uniform;
    rb.min_binding_size = 96;
    rb.source = ReflectedSource::Table;
    rb.set_user_sgpr(8);
    rb.set_table_byte_offset(32);  // CBV b0 space 1
    vs_res.bindings = {rb};
    for (int order = 0; order < 2; ++order) {
        std::vector<ReflectedStageRef> pair =
            order == 0
                ? std::vector<ReflectedStageRef>{{GpuShaderStageBits::Vertex, &vs_res},
                                                 {GpuShaderStageBits::Fragment, &ps_u}}
                : std::vector<ReflectedStageRef>{{GpuShaderStageBits::Fragment, &ps_u},
                                                 {GpuShaderStageBits::Vertex, &vs_res}};
        stats = JoinStats{};
        report.clear();
        CHECK(join_pipeline_layout(rs, false, pair, &layout, &report, &stats));
        CHECK(report.empty() && stats.unresolved_bindings == 0);
        const bridge::LayoutBinding* m = find(layout, 0, 0);
        CHECK(m != nullptr && m->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment) &&
              m->entry.min_binding_size == 128 && m->join.register_class == d3d::DescriptorRangeType::Cbv &&
              m->join.shader_register == 0 && m->join.register_space == 1);
    }

    // Multi-stage: resolved + unresolved with mismatched entry kind fails cleanly.
    StageReflection ps_wrong_u;
    ps_wrong_u.stage = ReflectedStage::Fragment;
    ReflectedBinding wrong_u;
    wrong_u.group = 0;
    wrong_u.binding = 0;
    wrong_u.kind = ReflectedBindingKind::Texture;
    wrong_u.source = ReflectedSource::Unresolved;
    ps_wrong_u.bindings = {wrong_u};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &vs_res}, {GpuShaderStageBits::Fragment, &ps_wrong_u}},
                                &layout, &report));
    CHECK(report.find("the stages disagree") != std::string::npos);

    // Multi-stage: differing multisampled flag or storage format on the same (group, binding) fails.
    StageReflection tex_a, tex_b;
    ReflectedBinding ta;
    ta.group = 0;
    ta.binding = 0;
    ta.kind = ReflectedBindingKind::Texture;
    ta.source = ReflectedSource::Table;
    ta.set_user_sgpr(8);
    ta.set_table_byte_offset(0);
    ta.multisampled = true;
    tex_a.bindings = {ta};
    ta.multisampled = false;
    tex_b.bindings = {ta};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &tex_a}, {GpuShaderStageBits::Fragment, &tex_b}},
                                &layout, &report));
    CHECK(report.find("the stages disagree") != std::string::npos);

    StageReflection st_a, st_b;
    ReflectedBinding sfa;
    sfa.group = 0;
    sfa.binding = 0;
    sfa.kind = ReflectedBindingKind::StorageTexture;
    sfa.storage_format = 18;
    sfa.source = ReflectedSource::Table;
    sfa.set_user_sgpr(8);
    sfa.set_table_byte_offset(0);
    st_a.bindings = {sfa};
    sfa.storage_format = 24;
    st_b.bindings = {sfa};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &st_a}, {GpuShaderStageBits::Fragment, &st_b}},
                                &layout, &report));
    CHECK(report.find("the stages disagree") != std::string::npos);
}

// G83 (#1748 / #651): cbv_indexed_*_heap + lane_indexed_*_heap stride propagation, multi-stage
// sharing agreement, window_base variants, and validation boundaries.
void test_g83_heap_strides_and_arrays() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x0000000000000e20": {
      "stage": "vertex",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 11, "root_descriptor": true},
                                                  "byte_offset": 12, "shift": 0, "stride": 24,
                                                  "bit_offset": 4, "mask": 4095}}},
        {"group": 0, "binding": 1, "kind": "sampler",
         "source": {"cbv_indexed_sampler_heap": {"cbv": {"user_sgpr": 9, "root_constants": true},
                                                 "byte_offset": 4, "shift": 0, "stride": 48}}},
        {"group": 0, "binding": 2, "kind": "texture",
         "source": {"lane_indexed_resource_heap": {"max_count": 256, "shift": 0, "stride": 24,
                    "window_base": {"cbv": {"user_sgpr": 8, "table_byte_offset": 32},
                                    "byte_offset": 8, "bit_offset": 8, "mask": 255}}}}
      ]
    },
    "0x0000000000000e21": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 2, "kind": "texture",
         "source": {"lane_indexed_resource_heap": {"max_count": 256, "shift": 0, "stride": 24,
                    "window_base": {"cbv": {"user_sgpr": 8, "table_byte_offset": 32},
                                    "byte_offset": 8, "bit_offset": 8, "mask": 255}}}},
        {"group": 0, "binding": 3, "kind": "sampler",
         "source": {"lane_indexed_sampler_heap": {"max_count": 1, "shift": 4, "stride": 16,
                    "window_base": {"cbv": {"user_sgpr": 9, "root_constants": true}, "byte_offset": 0}}}}
      ]
    }
  }
})";
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &idx, &error));
    CHECK(error.empty() && idx.size() == 2);

    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &idx.at(0xe20)},
                                {GpuShaderStageBits::Fragment, &idx.at(0xe21)}},
                               &layout, &report, &stats, JoinOptions{true}));
    CHECK(report.empty() && stats.lane_indexed_arrays == 2 && stats.lane_indexed_bindings == 0);

    // Non-power-of-two stride propagates to ShaderBinding::heap_stride for cbv_indexed_*_heap too!
    const bridge::LayoutBinding* cb_res = find(layout, 0, 0);
    CHECK(cb_res != nullptr && cb_res->join.heap == d3d::HeapAccess::Resource &&
          cb_res->join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor &&
          cb_res->join.heap_shift == 0 && cb_res->join.heap_stride == 24 &&
          cb_res->join.cb_byte_offset == 12 && cb_res->join.cb_bit_offset == 4 && cb_res->join.cb_mask == 4095);
    const bridge::LayoutBinding* cb_smp = find(layout, 0, 1);
    CHECK(cb_smp != nullptr && cb_smp->join.heap == d3d::HeapAccess::Sampler &&
          cb_smp->join.heap_index_source == d3d::HeapIndexSource::CbRootConstants &&
          cb_smp->join.heap_shift == 0 && cb_smp->join.heap_stride == 48 && cb_smp->join.cb_byte_offset == 4);
    // Shared lane-indexed binding merges visibility and counts once in lane_indexed_arrays.
    const bridge::LayoutBinding* lane_res = find(layout, 0, 2);
    CHECK(lane_res != nullptr &&
          lane_res->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment) &&
          lane_res->entry.binding_array_size == 256 && lane_res->join.array_size == 256 &&
          lane_res->join.heap_stride == 24 && lane_res->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
          lane_res->join.cb_table_slot == 1 && lane_res->join.cb_byte_offset == 8 &&
          lane_res->join.cb_bit_offset == 8 && lane_res->join.cb_mask == 255);
    const bridge::LayoutBinding* lane_smp = find(layout, 0, 3);
    CHECK(lane_smp != nullptr && lane_smp->entry.binding_array_size == 1 && lane_smp->join.array_size == 1 &&
          lane_smp->join.heap_shift == 4 && lane_smp->join.heap_stride == 0 &&
          lane_smp->join.heap_index_source == d3d::HeapIndexSource::CbRootConstants);

    // BindGroupPlan preserves cbv_indexed and lane_indexed heap_stride cleanly.
    d3d::RootSignature built;
    CHECK(d3d::RootSignature::build(rs, &built).ok());
    std::vector<d3d::ShaderBinding> sbs = {cb_res->join, cb_smp->join, lane_res->join, lane_smp->join};
    for (uint32_t i = 0; i < sbs.size(); ++i) {
        sbs[i].binding = i;
    }
    const d3d::BindGroupPlan plan =
        d3d::BindGroupPlan::build(built, sbs, d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
    CHECK(plan.unresolved_count() == 0 && plan.entries().size() == 4);
    CHECK(plan.entries()[0].heap_stride == 24 && plan.entries()[1].heap_stride == 48 &&
          plan.entries()[2].heap_stride == 24 && plan.entries()[3].heap_stride == 0);

    // Multi-stage disagreement on stride fails cleanly.
    StageReflection bad_ps = idx.at(0xe21);
    bad_ps.bindings[0].set_heap_stride(48);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false,
                                {{GpuShaderStageBits::Vertex, &idx.at(0xe20)}, {GpuShaderStageBits::Fragment, &bad_ps}},
                                &layout, &report, nullptr, JoinOptions{true}));
    CHECK(report.find("the stages disagree") != std::string::npos);

    // Ambiguous multi-key cbv and fractional integers are rejected at parse time.
    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "texture",
                          "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 11, "root_descriptor": true,
                                                                           "root_constants": true},
                                                                   "byte_offset": 0, "shift": 5}}}]}}})",
        &bad, &error));
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 2, "stages": {"0x1": {"stage": "fragment",
            "bindings": [{"group": 0, "binding": 0, "kind": "uniform",
                          "source": {"user_sgpr": 8, "root_descriptor": true, "table_byte_offset": 32.5}}]}}})",
        &bad, &error));

    // Programmatic validation of out-of-range shift / lane_max_count / cb_mask / alignment.
    StageReflection prog;
    ReflectedBinding pb;
    pb.group = 0;
    pb.binding = 0;
    pb.kind = ReflectedBindingKind::Texture;
    pb.source = ReflectedSource::LaneIndexedResourceHeap;
    pb.set_lane_max_count(kMaxLaneIndexedWindow + 1);
    prog.bindings = {pb};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &prog}}, &layout, &report, nullptr,
                                JoinOptions{true}));
    CHECK(report.find("max_count") != std::string::npos);

    pb.source = ReflectedSource::CbvIndexedResourceHeap;
    pb.set_user_sgpr(11);
    pb.set_cbv(ReflectedCbv::RootDescriptor);
    pb.set_heap_shift(32);
    prog.bindings = {pb};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &prog}}, &layout, &report));
    CHECK(report.find("heap shift 32") != std::string::npos);
}

// G83 (#1748 / #651): mesh_output boundaries, kMeshUserDataBase (s16) full layout joins,
// and RT group-3 conflict + multi-stage merging.
void test_g83_mesh_and_rt_group3_joins() {
    // mesh_output boundary acceptance and rejection.
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
            "0x1": {"stage": "compute", "mesh_output": {"max_vertices": 1, "max_primitives": 1, "vertex_words": 4}},
            "0x2": {"stage": "compute", "mesh_output": {"max_vertices": 256, "max_primitives": 256, "vertex_words": 64}}}})",
        &idx, &error));
    CHECK(idx.at(1).has_mesh_output && idx.at(2).has_mesh_output && idx.at(2).mesh_output.vertex_words == 64);
    for (const char* bad_mesh : {
             R"({"max_vertices": 0, "max_primitives": 1, "vertex_words": 4})",
             R"({"max_vertices": 257, "max_primitives": 1, "vertex_words": 4})",
             R"({"max_vertices": 1, "max_primitives": 0, "vertex_words": 4})",
             R"({"max_vertices": 1, "max_primitives": 257, "vertex_words": 4})",
             R"({"max_vertices": 1, "max_primitives": 1, "vertex_words": 0})",
             R"({"max_vertices": 1, "max_primitives": 1, "vertex_words": 68})",
         }) {
        StageReflectionIndex bad;
        CHECK(!parse_stage_reflection_json(
            std::string(R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute", "mesh_output": )") +
                bad_mesh + "}}}",
            &bad, &error));
    }

    // Mesh stage lowered to compute with kMeshUserDataBase = s16:
    // ui_root_signature parameters sit at s16 (table), s17..s18 (2 root constants), s19..s20 (root CBV).
    const char* mesh_doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x4d53435300000010": {
      "stage": "compute",
      "mesh_output": {"max_vertices": 64, "max_primitives": 126, "vertex_words": 16},
      "bindings": [
        {"group": 0, "binding": 0, "kind": "read_only_storage", "source": {"user_sgpr": 16, "table_byte_offset": 0}},
        {"group": 0, "binding": 1, "kind": "uniform", "source": {"user_sgpr": 17, "root_constants": true}},
        {"group": 0, "binding": 2, "kind": "uniform",
         "source": {"user_sgpr": 16, "root_descriptor": true, "table_byte_offset": 32}},
        {"group": 0, "binding": 3, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 19, "root_descriptor": true},
                                                  "byte_offset": 0, "shift": 5}}},
        {"group": 0, "binding": 4, "kind": "texture",
         "source": {"lane_indexed_resource_heap": {"max_count": 16, "shift": 5,
                    "window_base": {"cbv": {"user_sgpr": 17, "root_constants": true}, "byte_offset": 4}}}}
      ]
    }
  }
})";
    StageReflectionIndex mesh_idx;
    CHECK(parse_stage_reflection_json(mesh_doc, &mesh_idx, &error));
    const StageReflection& ms = mesh_idx.at(0x4d53435300000010ull);
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    JoinOptions mesh_opts;
    mesh_opts.binding_arrays = true;
    mesh_opts.user_data_base = kMeshUserDataBase;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Compute, &ms}}, &layout, &report, &stats, mesh_opts));
    CHECK(report.empty() && stats.root_descriptor_tables == 1 && stats.lane_indexed_arrays == 1);
    CHECK(find(layout, 0, 0) != nullptr && find(layout, 0, 0)->join.shader_register == 2);
    CHECK(find(layout, 0, 1) != nullptr && find(layout, 0, 1)->join.root_constants);
    CHECK(find(layout, 0, 2) != nullptr && find(layout, 0, 2)->join.register_class == d3d::DescriptorRangeType::Cbv &&
          find(layout, 0, 2)->join.shader_register == 0);
    CHECK(find(layout, 0, 3) != nullptr && find(layout, 0, 3)->join.heap_index_parameter == 2);
    CHECK(find(layout, 0, 4) != nullptr && find(layout, 0, 4)->join.heap_index_parameter == 1 &&
          find(layout, 0, 4)->entry.binding_array_size == 16);

    // Without kMeshUserDataBase, s16..s19 fail cleanly.
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Compute, &ms}}, &layout, &report, nullptr,
                                JoinOptions{true, 0}));
    CHECK(!report.empty());

    // RT group-3: multi-stage merge succeeds when user bindings stay in groups 0..2,
    // and fails when any stage joins a regular binding into group 3 or has invalid rt_arena_mask bits.
    const char* rt_doc = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0x90": {"stage": "vertex", "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 9, "root_constants": true}},
        {"group": 3, "binding": 16, "kind": "storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 17, "kind": "storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 18, "kind": "storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 19, "kind": "storage", "source": {"rt_arena": true}}]},
      "0x91": {"stage": "fragment", "bindings": [
        {"group": 2, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 11, "root_descriptor": true}},
        {"group": 3, "binding": 20, "kind": "read_only_storage", "source": {"rt_arena": true}},
        {"group": 3, "binding": 21, "kind": "storage", "source": {"rt_arena": true}}]},
      "0x92": {"stage": "fragment", "rt_arena": true, "bindings": [
        {"group": 3, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 11, "root_descriptor": true}}]}}})";
    StageReflectionIndex rt_idx;
    CHECK(parse_stage_reflection_json(rt_doc, &rt_idx, &error));
    CHECK(rt_idx.at(0x90).rt_arena_mask == 0x0fu && rt_idx.at(0x91).rt_arena_mask == 0x30u);
    report.clear();
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &rt_idx.at(0x90)},
                                {GpuShaderStageBits::Fragment, &rt_idx.at(0x91)}},
                               &layout, &report));
    CHECK(report.empty() && layout.rt_arena && layout.groups.size() == 3);

    // Conflict: stage with rt_arena: true also has a non-RT binding in group 3.
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &rt_idx.at(0x92)}}, &layout, &report));
    CHECK(report.find("the runtime owns group 3") != std::string::npos);

    // Programmatic invalid rt_arena_mask bits outside 16..21.
    StageReflection bad_rt;
    bad_rt.rt_arena_mask = 0x40u;
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad_rt}}, &layout, &report));
    CHECK(report.find("rt_arena_mask") != std::string::npos);
}

// #663 / #482: sub-element vertex fetch inference (32-bit dword sub-reads like NORMAL0 + 24 and
// TANGENT0 + 40, adjacent element spanning, and 2-byte aligned 16-bit element sub-reads).
void test_vertex_sub_element_inference() {
    // 32-bit dword sub-reads: POSITION0 float3 @0 (12B), NORMAL0 float4 @16 (16B: 16..32),
    // TANGENT0 float4 @32 (16B: 32..48).
    std::vector<pso::D3D12InputElementDesc> layout(3);
    layout[0].SemanticName = "POSITION";
    layout[0].Format = pso::DxgiFormat::R32G32B32_FLOAT;
    layout[0].AlignedByteOffset = 0;
    layout[1].SemanticName = "NORMAL";
    layout[1].Format = pso::DxgiFormat::R32G32B32A32_FLOAT;
    layout[1].AlignedByteOffset = 16;
    layout[2].SemanticName = "TANGENT";
    layout[2].Format = pso::DxgiFormat::R32G32B32A32_FLOAT;
    layout[2].AlignedByteOffset = 32;

    StageReflection vs;
    vs.stage = ReflectedStage::Vertex;
    vs.vertex_inputs = {
        {0, 0, 0, 3, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
        // Reads inside NORMAL0 at +24 (2 floats inside NORMAL0).
        {1, 0, 24, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
        // Reads inside TANGENT0 at +40 (2 floats left at tail, even if stage asks for 4 components).
        {2, 0, 40, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
    };
    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    CHECK(join_vertex_inputs(vs, layout.data(), static_cast<uint32_t>(layout.size()), &fetches, &report));
    CHECK(report.empty() && fetches.size() == 3);
    if (fetches.size() == 3) {
        CHECK(fetches[0].offset == 0 && fetches[0].format == pso::WgpuVertexFormat::Float32x3);
        CHECK(fetches[1].offset == 24 && fetches[1].format == pso::WgpuVertexFormat::Float32x2);
        CHECK(fetches[2].offset == 40 && fetches[2].format == pso::WgpuVertexFormat::Float32x2);
    }

    // Verify translate_graphics_pso accepts the inferred sub-element fetches with zero validation diags.
    pso::D3D12GraphicsPsoDesc pso_desc{};
    pso_desc.vs = 1;
    pso_desc.ps = 2;
    pso_desc.pInputElementDescs = layout.data();
    pso_desc.NumInputElements = static_cast<uint32_t>(layout.size());
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    pso_desc.vs_input_fetches = fetches.data();
    pso_desc.vs_input_fetch_count = static_cast<uint32_t>(fetches.size());
    const pso::GraphicsPsoTranslation t = pso::translate_graphics_pso(pso_desc, pso::PipelineKeyOptions{});
    CHECK((t.diagnostics & (pso::PipelineDiag::VertexLayoutInvalid | pso::PipelineDiag::MissingVertexInput)) == 0);

    // Sub-element dword read spanning NORMAL0 + 24 (2 floats) into TANGENT0 + 32 (2 floats) -> Float32x4.
    StageReflection span_vs;
    span_vs.vertex_inputs = {{1, 0, 24, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined}};
    fetches.clear();
    report.clear();
    CHECK(join_vertex_inputs(span_vs, layout.data(), static_cast<uint32_t>(layout.size()), &fetches, &report));
    CHECK(report.empty() && fetches.size() == 1 && fetches[0].format == pso::WgpuVertexFormat::Float32x4);

    // 32-bit bitcast sub-read: Uint32x4 read as F32 at +8 -> Float32x2.
    std::vector<pso::D3D12InputElementDesc> u32_el(1);
    u32_el[0].SemanticName = "TEXCOORD";
    u32_el[0].Format = pso::DxgiFormat::R32G32B32A32_UINT;
    u32_el[0].AlignedByteOffset = 0;
    StageReflection bitcast_vs;
    bitcast_vs.vertex_inputs = {{0, 0, 8, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined}};
    fetches.clear();
    report.clear();
    CHECK(join_vertex_inputs(bitcast_vs, u32_el.data(), 1, &fetches, &report));
    CHECK(report.empty() && fetches.size() == 1 && fetches[0].format == pso::WgpuVertexFormat::Float32x2);

    // 16-bit sub-element reads: Float16x4, Unorm16x4, Snorm16x4, Uint16x4, Sint16x2.
    std::vector<pso::D3D12InputElementDesc> half_layout(5);
    half_layout[0].SemanticName = "NORMAL";
    half_layout[0].Format = pso::DxgiFormat::R16G16B16A16_FLOAT;
    half_layout[0].AlignedByteOffset = 0;   // 0..8
    half_layout[1].SemanticName = "TANGENT";
    half_layout[1].Format = pso::DxgiFormat::R16G16B16A16_UNORM;
    half_layout[1].AlignedByteOffset = 8;   // 8..16
    half_layout[2].SemanticName = "BINORMAL";
    half_layout[2].Format = pso::DxgiFormat::R16G16B16A16_SNORM;
    half_layout[2].AlignedByteOffset = 16;  // 16..24
    half_layout[3].SemanticName = "BLENDINDICES";
    half_layout[3].Format = pso::DxgiFormat::R16G16B16A16_UINT;
    half_layout[3].AlignedByteOffset = 24;  // 24..32
    half_layout[4].SemanticName = "TEXCOORD";
    half_layout[4].Format = pso::DxgiFormat::R16G16_SINT;
    half_layout[4].AlignedByteOffset = 32;  // 32..36

    StageReflection half_vs;
    half_vs.vertex_inputs = {
        {0, 0, 4, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},   // Float16x2
        {1, 0, 12, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},  // Unorm16x2
        {2, 0, 22, 1, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},  // Snorm16 (2-byte aligned)
        {3, 0, 28, 2, ReflectedComponentType::U32, pso::WgpuVertexFormat::Undefined},  // Uint16x2
        {4, 0, 34, 1, ReflectedComponentType::I32, pso::WgpuVertexFormat::Undefined},  // Sint16 (2-byte aligned)
    };
    fetches.clear();
    report.clear();
    CHECK(join_vertex_inputs(half_vs, half_layout.data(), static_cast<uint32_t>(half_layout.size()), &fetches, &report));
    CHECK(report.empty() && fetches.size() == 5);
    if (fetches.size() == 5) {
        CHECK(fetches[0].format == pso::WgpuVertexFormat::Float16x2);
        CHECK(fetches[1].format == pso::WgpuVertexFormat::Unorm16x2);
        CHECK(fetches[2].format == pso::WgpuVertexFormat::Snorm16);
        CHECK(fetches[3].format == pso::WgpuVertexFormat::Uint16x2);
        CHECK(fetches[4].format == pso::WgpuVertexFormat::Sint16);
    }

    // Rejections: unaligned dword read (+2 in Float32x4), 2-comp half read at 2-byte-only offset (+2 in Float16x4),
    // odd offset in 16-bit element (+1 in Float16x4), and class mismatch on 16-bit sub-read (Uint16x4 as f32).
    StageReflection bad_dw;
    bad_dw.vertex_inputs = {{0, 0, 18, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined}};
    report.clear();
    CHECK(!join_vertex_inputs(bad_dw, layout.data(), static_cast<uint32_t>(layout.size()), &fetches, &report));
    CHECK(report.find("reads inside element NORMAL0 and has no fetch_format") != std::string::npos);

    StageReflection bad_half_align;
    bad_half_align.vertex_inputs = {
        {0, 0, 2, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
        {1, 0, 1, 1, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
        {2, 0, 28, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},
    };
    report.clear();
    CHECK(!join_vertex_inputs(bad_half_align, half_layout.data(), static_cast<uint32_t>(half_layout.size()), &fetches,
                              &report));
    CHECK(report.find("@location(0) <- slot 0 + 2: reads inside element NORMAL0") != std::string::npos);
    CHECK(report.find("@location(1) <- slot 0 + 1: reads inside element NORMAL0") != std::string::npos);
    CHECK(report.find("@location(2) <- slot 0 + 28: the stage expects f32, the attribute gives u32") !=
          std::string::npos);
}

// #663 / #482: per-stage user_data_base override on ReflectedStageRef and automatic GFX10.3
// shifted-base fallback (s16 NGG/merged VS, s12 4-SGPR-shifted VS, s14) paired with PS at s8.
void test_per_stage_user_data_base_and_shifted_fallback() {
    // Root signature (4 dwords total):
    //   [0] table {SRV t2 space1, CBV b0 space1} (offset +0)
    //   [1] 2 root constants b500                (offset +1..+2)
    //   [2] table {SRV t5 space0}                (offset +3)
    // At base 8 (PS):     param 0 = s8,  param 1 = s9..s10,  param 2 = s11
    // At base 16 (NGG):   param 0 = s16, param 1 = s17..s18, param 2 = s19
    // At base 12 (shift): param 0 = s12, param 1 = s13..s14, param 2 = s15
    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc t0;
    t0.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv0;
    srv0.range_type = d3d::DescriptorRangeType::Srv;
    srv0.base_shader_register = 2;
    srv0.register_space = 1;
    d3d::DescriptorRangeDesc cbv0;
    cbv0.range_type = d3d::DescriptorRangeType::Cbv;
    cbv0.base_shader_register = 0;
    cbv0.register_space = 1;
    t0.ranges = {srv0, cbv0};
    d3d::RootParameterDesc rc;
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.shader_register = 500;
    rc.num_32bit_values = 2;
    d3d::RootParameterDesc t2;
    t2.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv2;
    srv2.range_type = d3d::DescriptorRangeType::Srv;
    srv2.base_shader_register = 5;
    srv2.register_space = 0;
    t2.ranges = {srv2};
    rs.parameters = {t0, rc, t2};

    // VS at NGG base s16: table at s16 + 0 (shared with PS), table at s19 + 1312 (live log pattern!).
    StageReflection vs_ngg;
    vs_ngg.stage = ReflectedStage::Vertex;
    ReflectedBinding v0;
    v0.group = 0;
    v0.binding = 0;
    v0.kind = ReflectedBindingKind::ReadOnlyStorage;
    v0.source = ReflectedSource::Table;
    v0.set_user_sgpr(16);
    v0.set_table_byte_offset(0);
    ReflectedBinding v2;
    v2.group = 0;
    v2.binding = 2;
    v2.kind = ReflectedBindingKind::Texture;
    v2.source = ReflectedSource::Table;
    v2.set_user_sgpr(19);
    v2.set_table_byte_offset(1312);  // slot 41, past declared ranges -> outside_rs on param 2
    vs_ngg.bindings = {v0, v2};

    // PS at default base s8: shares @group(0) @binding(0) via s8 + 0, plus root constants at s9.
    StageReflection ps;
    ps.stage = ReflectedStage::Fragment;
    ReflectedBinding p0 = v0;
    p0.set_user_sgpr(8);
    ReflectedBinding p1;
    p1.group = 0;
    p1.binding = 1;
    p1.kind = ReflectedBindingKind::Uniform;
    p1.source = ReflectedSource::RootConstants;
    p1.set_user_sgpr(9);
    ps.bindings = {p0, p1};

    // 1. Auto GFX10.3 shifted-base fallback: VS resolves at s16 while PS stays at s8.
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &vs_ngg}, {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report, &stats));
    CHECK(report.empty());
    CHECK(stats.shifted_user_data_base_stages == 1 && stats.table_slots_outside_rs == 1);
    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    CHECK(b0 != nullptr && b0->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment) &&
          b0->join.register_class == d3d::DescriptorRangeType::Srv && b0->join.shader_register == 2 &&
          b0->join.register_space == 1);
    const bridge::LayoutBinding* b1 = find(layout, 0, 1);
    CHECK(b1 != nullptr && b1->join.root_constants && b1->join.shader_register == 500);
    const bridge::LayoutBinding* b2 = find(layout, 0, 2);
    CHECK(b2 != nullptr && b2->join.table_parameter == 2 && b2->join.table_slot == 41 &&
          b2->join.register_class == d3d::DescriptorRangeType::Srv);

    // 2. Explicit per-stage ReflectedStageRef::user_data_base: does not count as auto-shifted.
    report.clear();
    JoinStats explicit_stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &vs_ngg, kMeshUserDataBase},
                                {GpuShaderStageBits::Fragment, &ps, 0}},
                               &layout, &report, &explicit_stats));
    CHECK(report.empty() && explicit_stats.shifted_user_data_base_stages == 0);

    // 3. Auto 4-SGPR-shifted VS (base s12: s12 table, s13 constants, s15 table) paired with PS at s8.
    StageReflection vs_s12;
    vs_s12.stage = ReflectedStage::Vertex;
    ReflectedBinding s12_t = v0;
    s12_t.set_user_sgpr(12);
    ReflectedBinding s12_c = p1;
    s12_c.set_user_sgpr(13);
    ReflectedBinding s12_t2 = v2;
    s12_t2.set_user_sgpr(15);
    s12_t2.set_table_byte_offset(0);  // SRV t5 space 0
    vs_s12.bindings = {s12_t, s12_c, s12_t2};
    report.clear();
    JoinStats s12_stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &vs_s12}, {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report, &s12_stats));
    CHECK(report.empty() && s12_stats.shifted_user_data_base_stages == 1);
    const bridge::LayoutBinding* s12_b2 = find(layout, 0, 2);
    CHECK(s12_b2 != nullptr && s12_b2->join.shader_register == 5 && s12_b2->join.register_space == 0);

    // 4. Derived shifted base (s14: table at s14, constants at s15, table at s17).
    StageReflection vs_s14 = vs_s12;
    vs_s14.bindings[0].set_user_sgpr(14);
    vs_s14.bindings[1].set_user_sgpr(15);
    vs_s14.bindings[2].set_user_sgpr(17);
    report.clear();
    JoinStats s14_stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &vs_s14}, {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report, &s14_stats));
    CHECK(report.empty() && s14_stats.shifted_user_data_base_stages == 1);

    // 5. Negative: inconsistent stage mixing s8 and s19 fails (no single base covers both).
    StageReflection bad_mix;
    bad_mix.stage = ReflectedStage::Vertex;
    bad_mix.bindings = {p0, v2};  // s8 + s19 in one stage
    report.clear();
    JoinStats bad_stats;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &bad_mix}}, &layout, &report, &bad_stats));
    CHECK(bad_stats.shifted_user_data_base_stages == 0);
    CHECK(report.find("no root parameter covers s19") != std::string::npos);

    // 6. Negative: wrong parameter kind under every shifted base (two adjacent tables at s16 & s17,
    // while rs only has tables at offsets +0 and +3, never adjacent).
    StageReflection bad_kind;
    bad_kind.stage = ReflectedStage::Vertex;
    ReflectedBinding bk0 = v0;
    bk0.binding = 0;
    bk0.set_user_sgpr(16);
    ReflectedBinding bk1 = v0;
    bk1.binding = 1;
    bk1.set_user_sgpr(17);
    bad_kind.bindings = {bk0, bk1};
    report.clear();
    bad_stats = JoinStats{};
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &bad_kind}}, &layout, &report, &bad_stats));
    CHECK(bad_stats.shifted_user_data_base_stages == 0);

    // 7. Negative: out-of-bounds base (> 24, s30 on 4-dword RS) fails cleanly.
    StageReflection bad_hi;
    bad_hi.stage = ReflectedStage::Vertex;
    ReflectedBinding hi = v0;
    hi.set_user_sgpr(30);
    bad_hi.bindings = {hi};
    report.clear();
    bad_stats = JoinStats{};
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &bad_hi}}, &layout, &report, &bad_stats));
    CHECK(report.find("no root parameter covers s30") != std::string::npos);

    // 8. Negative: compute pipeline does NOT auto-shift.
    StageReflection cs_shifted = vs_ngg;
    cs_shifted.stage = ReflectedStage::Compute;
    report.clear();
    bad_stats = JoinStats{};
    CHECK(!join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &cs_shifted}}, &layout, &report, &bad_stats));
    CHECK(bad_stats.shifted_user_data_base_stages == 0);
}

// PR #1868 regression (#663, #651): disjoint fragment @group(0) @binding(64..127) joining,
// ShaderBinding::binding invariant, BindGroupPlan + BindGroupCache null/resource emission, and
// StateBridgeDevice layout interning with high binding numbers.
void test_fragment_high_bindings_64_to_95() {
    // Root signature with CBV_SRV_UAV table at s8 (param 0), Sampler table at s9 (param 1),
    // 2 root constants at s10..s11 (param 2), root CBV at s12..s13 (param 3).
    d3d::RootSignatureDesc rs_desc;
    d3d::RootParameterDesc res_tbl;
    res_tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv_r;
    srv_r.range_type = d3d::DescriptorRangeType::Srv;
    srv_r.num_descriptors = 4;
    srv_r.base_shader_register = 0;
    d3d::DescriptorRangeDesc cbv_r;
    cbv_r.range_type = d3d::DescriptorRangeType::Cbv;
    cbv_r.num_descriptors = 2;
    cbv_r.base_shader_register = 0;
    res_tbl.ranges = {srv_r, cbv_r};

    d3d::RootParameterDesc smp_tbl;
    smp_tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc smp_r;
    smp_r.range_type = d3d::DescriptorRangeType::Sampler;
    smp_r.num_descriptors = 4;
    smp_r.base_shader_register = 0;
    smp_tbl.ranges = {smp_r};

    d3d::RootParameterDesc rc;
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.shader_register = 10;
    rc.num_32bit_values = 2;

    d3d::RootParameterDesc rcbv;
    rcbv.parameter_type = d3d::RootParameterType::Cbv;
    rcbv.shader_register = 11;

    rs_desc.parameters = {res_tbl, smp_tbl, rc, rcbv};

    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x0000000000006401": {
      "stage": "vertex",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "min_binding_size_bytes": 64,
         "source": {"user_sgpr": 8, "table_byte_offset": 128}},
        {"group": 0, "binding": 1, "kind": "uniform", "min_binding_size_bytes": 8,
         "source": {"user_sgpr": 10, "root_constants": true}}
      ]
    },
    "0x0000000000006402": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 64, "kind": "texture", "view_dimension": "2d",
         "source": {"user_sgpr": 8, "table_byte_offset": 0}},
        {"group": 0, "binding": 65, "kind": "sampler",
         "source": {"user_sgpr": 9, "table_byte_offset": 16}},
        {"group": 0, "binding": 72, "kind": "uniform", "min_binding_size_bytes": 32,
         "source": {"user_sgpr": 12, "root_descriptor": true}},
        {"group": 0, "binding": 80, "kind": "texture", "view_dimension": "2d",
         "source": {"cbv_indexed_resource_heap": {"cbv": {"user_sgpr": 12, "root_descriptor": true},
                                                  "byte_offset": 0, "shift": 5}}},
        {"group": 0, "binding": 88, "kind": "texture", "view_dimension": "2d",
         "source": {"lane_indexed_resource_heap": {"max_count": 16, "shift": 5}}},
        {"group": 0, "binding": 95, "kind": "sampler",
         "source": {"inline_sampler": {"sdwords": [146, 15728640, 139460608, 0]}}},
        {"group": 0, "binding": 127, "kind": "texture", "view_dimension": "2d",
         "source": {"unresolved": "cb_dynamic_offset"}}
      ]
    }
  }
})";
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &idx, &error));
    CHECK(error.empty() && idx.size() == 2);

    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs_desc, false,
                               {{GpuShaderStageBits::Vertex, &idx.at(0x6401)},
                                {GpuShaderStageBits::Fragment, &idx.at(0x6402)}},
                               &layout, &report, &stats));
    CHECK(report.empty() && layout.groups.size() == 1 && layout.groups[0].bindings.size() == 9);
    CHECK(stats.unresolved_bindings == 1 && stats.lane_indexed_bindings == 1 && stats.lane_indexed_arrays == 0);

    // Every LayoutBinding preserves exact binding number in BOTH entry.binding and join.binding.
    for (const uint32_t bn : {0u, 1u, 64u, 65u, 72u, 80u, 88u, 95u, 127u}) {
        const bridge::LayoutBinding* lb = find(layout, 0, bn);
        CHECK(lb != nullptr);
        if (lb != nullptr) {
            CHECK(lb->entry.binding == bn && lb->join.binding == bn);
        }
    }
    const bridge::LayoutBinding* ps_smp = find(layout, 0, 65);
    CHECK(ps_smp != nullptr && ps_smp->join.register_class == d3d::DescriptorRangeType::Sampler &&
          ps_smp->join.shader_register == 1 && ps_smp->join.table_parameter == d3d::kNoIndex);
    const bridge::LayoutBinding* ps_unres = find(layout, 0, 127);
    CHECK(ps_unres != nullptr && ps_unres->join.shader_register == d3d::kNoIndex &&
          ps_unres->join.register_space == d3d::kNoIndex && ps_unres->join.table_parameter == d3d::kNoIndex);

    // Build a real BindGroupPlan directly from lb.join (without manually overwriting sb.binding!)
    // and verify BindGroupCache produces resource_id == 0 (Null) for @binding(127) and preserves
    // all binding numbers 64..127.
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());
    std::vector<d3d::ShaderBinding> sbs;
    for (const bridge::LayoutBinding& lb : layout.groups[0].bindings) {
        sbs.push_back(lb.join);
    }
    const d3d::BindGroupPlan plan =
        d3d::BindGroupPlan::build(rs, sbs, d3d::WebGpuStage::Vertex | d3d::WebGpuStage::Fragment);
    CHECK(plan.entries().size() == 9 && plan.unresolved_count() == 1);
    bool saw_64 = false, saw_65 = false, saw_95 = false, saw_127_unres = false;
    for (const d3d::PlanEntry& e : plan.entries()) {
        if (e.binding == 64) {
            saw_64 = e.source == d3d::PlanSource::DescriptorTable && e.root_parameter_index == 0 && e.table_offset == 0;
        } else if (e.binding == 65) {
            saw_65 = e.source == d3d::PlanSource::DescriptorTable && e.root_parameter_index == 1 && e.table_offset == 1;
        } else if (e.binding == 95) {
            saw_95 = e.source == d3d::PlanSource::InlineSampler;
        } else if (e.binding == 127) {
            saw_127_unres = e.source == d3d::PlanSource::Unresolved;
        }
    }
    CHECK(saw_64 && saw_65 && saw_95 && saw_127_unres);

    // Also verify StateBridgeDevice accepts the joined @binding(64..127) layout & creates a usable graphics PSO.
    d3d::DescriptorHeapRegistry heaps;
    bridge::StateBridgeDevice dev(heaps);
    dev.register_shader_module(0x6401, 101);
    dev.register_shader_module(0x6402, 102);
    dev.register_pipeline_layout(0x6401, 0x6402, layout);
    pso::D3D12GraphicsPsoDesc pdesc{};
    pdesc.vs = 0x6401;
    pdesc.ps = 0x6402;
    pdesc.NumRenderTargets = 1;
    pdesc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    auto gpso = dev.create_graphics_pipeline_state(pdesc, &rs);
    CHECK(gpso != nullptr && !pso::is_fatal(gpso->pso().diagnostics()));
}

// Sampler descriptor tables use 16-byte S# slots (matching descriptor_handle_increment_size(Sampler) == 16),
// while CBV_SRV_UAV tables remain 32-byte slots.
void test_sampler_table_16_byte_slots() {
    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc smp_tbl;
    smp_tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc smp_r;
    smp_r.range_type = d3d::DescriptorRangeType::Sampler;
    smp_r.num_descriptors = 6;
    smp_r.base_shader_register = 0;
    smp_r.register_space = 2;
    smp_tbl.ranges = {smp_r};

    d3d::RootParameterDesc res_tbl;
    res_tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv_r;
    srv_r.range_type = d3d::DescriptorRangeType::Srv;
    srv_r.num_descriptors = 4;
    srv_r.base_shader_register = 0;
    res_tbl.ranges = {srv_r};
    rs.parameters = {smp_tbl, res_tbl};

    StageReflection ps;
    ps.stage = ReflectedStage::Fragment;
    auto make_smp = [](uint32_t binding, uint32_t byte_off) {
        ReflectedBinding b;
        b.group = 0;
        b.binding = static_cast<uint16_t>(binding);
        b.kind = ReflectedBindingKind::Sampler;
        b.source = ReflectedSource::Table;
        b.set_user_sgpr(8);
        b.set_table_byte_offset(byte_off);
        return b;
    };
    ps.bindings = {
        make_smp(64, 0),    // slot 0 -> s0
        make_smp(65, 16),   // slot 1 -> s1 (odd 16-byte slot!)
        make_smp(66, 32),   // slot 2 -> s2 (NOT slot 1!)
        make_smp(67, 48),   // slot 3 -> s3
        make_smp(68, 80),   // slot 5 -> s5
        make_smp(69, 144),  // slot 9 -> past declared 6 slots -> outside_rs slot 9
    };

    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats));
    CHECK(report.empty() && stats.table_slots_outside_rs == 1);
    const std::pair<uint32_t, uint32_t> expected_regs[] = {{64, 0}, {65, 1}, {66, 2}, {67, 3}, {68, 5}};
    for (const auto& [bn, reg] : expected_regs) {
        const bridge::LayoutBinding* lb = find(layout, 0, bn);
        CHECK(lb != nullptr && lb->join.register_class == d3d::DescriptorRangeType::Sampler &&
              lb->join.shader_register == reg && lb->join.register_space == 2 &&
              lb->join.table_parameter == d3d::kNoIndex);
    }
    const bridge::LayoutBinding* oob = find(layout, 0, 69);
    CHECK(oob != nullptr && oob->join.register_class == d3d::DescriptorRangeType::Sampler &&
          oob->join.table_parameter == 0 && oob->join.table_slot == 9);

    // Non-16-byte sampler offset (8) and non-32-byte resource offset (16) still fail cleanly.
    StageReflection bad;
    bad.stage = ReflectedStage::Fragment;
    ReflectedBinding bad_smp = make_smp(64, 8);
    ReflectedBinding bad_res;
    bad_res.group = 0;
    bad_res.binding = 65;
    bad_res.kind = ReflectedBindingKind::Texture;
    bad_res.source = ReflectedSource::Table;
    bad_res.set_user_sgpr(9);
    bad_res.set_table_byte_offset(16);
    bad.bindings = {bad_smp, bad_res};
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad}}, &layout, &report));
    CHECK(report.find("byte offset 8 is not a descriptor boundary") != std::string::npos);
    CHECK(report.find("byte offset 16 is not a descriptor boundary") != std::string::npos);
}

// Wide graphics root signature where an NGG/merged VS at s16 has all its user SGPRs still covered
// by the default s8 range (so had_uncovered_user_sgpr == false), failing on parameter type at s8.
void test_wide_rs_covered_shifted_user_data_base() {
    // 14 dwords total:
    //   [0] table {SRV t0}        (+0)   -> s8 at base 8,  s16 at base 16
    //   [1] 4 root constants b0   (+1..4)-> s9..s12,       s17..s20
    //   [2] root CBV b1           (+5..6)-> s13..s14,      s21..s22
    //   [3] 7 root constants b2   (+7..13)-> s15..s21,     s23..s29
    // At base 8, s16 and s17 both fall INSIDE param 3 (root constants)!
    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc t0;
    t0.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc srv0;
    srv0.range_type = d3d::DescriptorRangeType::Srv;
    srv0.base_shader_register = 0;
    t0.ranges = {srv0};

    d3d::RootParameterDesc rc1;
    rc1.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc1.shader_register = 0;
    rc1.num_32bit_values = 4;

    d3d::RootParameterDesc cbv2;
    cbv2.parameter_type = d3d::RootParameterType::Cbv;
    cbv2.shader_register = 1;

    d3d::RootParameterDesc rc3;
    rc3.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc3.shader_register = 2;
    rc3.num_32bit_values = 7;
    rs.parameters = {t0, rc1, cbv2, rc3};

    // NGG VS reads table at s16 + 0 and root constants at s17 (both covered by s8..s21!).
    StageReflection vs;
    vs.stage = ReflectedStage::Vertex;
    ReflectedBinding vt;
    vt.group = 0;
    vt.binding = 0;
    vt.kind = ReflectedBindingKind::ReadOnlyStorage;
    vt.source = ReflectedSource::Table;
    vt.set_user_sgpr(16);
    vt.set_table_byte_offset(0);
    ReflectedBinding vc;
    vc.group = 0;
    vc.binding = 1;
    vc.kind = ReflectedBindingKind::Uniform;
    vc.source = ReflectedSource::RootConstants;
    vc.set_user_sgpr(17);
    vs.bindings = {vt, vc};

    // PS at s8 uses disjoint @binding(64).
    StageReflection ps;
    ps.stage = ReflectedStage::Fragment;
    ReflectedBinding pt = vt;
    pt.binding = 64;
    pt.set_user_sgpr(8);
    ps.bindings = {pt};

    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false,
                               {{GpuShaderStageBits::Vertex, &vs}, {GpuShaderStageBits::Fragment, &ps}},
                               &layout, &report, &stats));
    CHECK(report.empty() && stats.shifted_user_data_base_stages == 1);
    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    const bridge::LayoutBinding* b1 = find(layout, 0, 1);
    const bridge::LayoutBinding* b64 = find(layout, 0, 64);
    CHECK(b0 != nullptr && b0->join.register_class == d3d::DescriptorRangeType::Srv && b0->join.shader_register == 0);
    CHECK(b1 != nullptr && b1->join.root_constants && b1->join.shader_register == 0);
    CHECK(b64 != nullptr && b64->join.register_class == d3d::DescriptorRangeType::Srv && b64->join.shader_register == 0);

    // Fragment stage with covered s16 table mismatch must NOT auto-shift.
    StageReflection bad_ps = vs;
    bad_ps.stage = ReflectedStage::Fragment;
    report.clear();
    JoinStats ps_stats;
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad_ps}}, &layout, &report, &ps_stats));
    CHECK(ps_stats.shifted_user_data_base_stages == 0);
}

// CB-indexed and lane-indexed window_base CBV completeness: contained root-constants user_sgpr
// folds dword offset into cb_byte_offset, and root_descriptor CBV over a descriptor table coerces
// to CbTable (slot 0 or v2/v3 table_byte_offset / 32).
void test_cbv_indexed_root_constants_and_table_coercion() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x000000000000cb01": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 64, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 10, "root_constants": true},
             "byte_offset": 0, "shift": 5}}},
        {"group": 0, "binding": 65, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 8, "root_descriptor": true},
             "byte_offset": 12, "shift": 5}}},
        {"group": 0, "binding": 66, "kind": "sampler",
         "source": {"lane_indexed_sampler_heap": {
             "max_count": 8, "shift": 4,
             "window_base": {"cbv": {"user_sgpr": 8, "root_descriptor": true, "table_byte_offset": 32},
                             "byte_offset": 4}}}}
      ]
    }
  }
})";
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &idx, &error));
    CHECK(error.empty() && idx.size() == 1);

    // ui_root_signature: [0] table at s8 (slot 0 SRV, slot 1 CBV), [1] 2 constants at s9..s10, [2] root CBV at s11.
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &idx.at(0xcb01)}}, &layout, &report, &stats,
                               JoinOptions{true}));
    CHECK(report.empty() && stats.root_descriptor_tables == 2 && stats.lane_indexed_arrays == 1);

    const bridge::LayoutBinding* b64 = find(layout, 0, 64);
    CHECK(b64 != nullptr && b64->join.heap_index_source == d3d::HeapIndexSource::CbRootConstants &&
          b64->join.heap_index_parameter == 1 && b64->join.cb_byte_offset == 4);
    const bridge::LayoutBinding* b65 = find(layout, 0, 65);
    CHECK(b65 != nullptr && b65->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
          b65->join.heap_index_parameter == 0 && b65->join.cb_table_slot == 0 && b65->join.cb_byte_offset == 12);
    const bridge::LayoutBinding* b66 = find(layout, 0, 66);
    CHECK(b66 != nullptr && b66->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
          b66->join.heap_index_parameter == 0 && b66->join.cb_table_slot == 1 && b66->join.cb_byte_offset == 4 &&
          b66->entry.binding_array_size == 8);

    // Out-of-bounds contained root constant (s10 + byte_offset 4 -> effective byte 8 >= 2 * 4) fails cleanly.
    StageReflection oob = idx.at(0xcb01);
    oob.bindings = {oob.bindings[0]};
    oob.bindings[0].set_cb_byte_offset(4);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &oob}}, &layout, &report));
    CHECK(report.find("covering byte 8") != std::string::npos);
}

// Vertex join + PSO completeness regressions: unorm8x4-bgra parse, exact-offset priority,
// 16-bit widening & single-tail sub-read, integer signedness reinterpret, APPEND_ALIGNED past
// unsupported formats, constant_default spare-slot collision avoidance, tight_strides from fetches,
// ReadOnlyDepth/Stencil variant propagation, AlphaToCoverage with null PS, 2x->4x SampleMask,
// Xbox formats 116/117, +/-Inf depth bias, and parser storage_format/group validation.
void test_vertex_join_and_pso_completeness() {
    // 1. unorm8x4-bgra parses in fetch_format; storage_format > 255 and group >= 16 rejected.
    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "vertex",
            "vertex_inputs": [{"location": 0, "vb_slot": 0, "byte_offset": 0, "components": 4,
                               "component_type": "f32", "fetch_format": "unorm8x4-bgra"}]}}})",
        &idx, &error));
    CHECK(idx.at(1).vertex_inputs[0].fetch_format == pso::WgpuVertexFormat::Unorm8x4Bgra);
    StageReflectionIndex bad;
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 0, "binding": 0, "kind": "storage_texture", "storage_format": 256,
                          "source": {"user_sgpr": 4, "table_byte_offset": 0}}]}}})",
        &bad, &error));
    CHECK(!parse_stage_reflection_json(
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0x1": {"stage": "compute",
            "bindings": [{"group": 16, "binding": 0, "kind": "uniform",
                          "source": {"user_sgpr": 4, "table_byte_offset": 0}}]}}})",
        &bad, &error));

    // 2. APPEND_ALIGNED_ELEMENT stays accurate after unsupported R11G11B10_FLOAT (4B),
    //    exact-offset match wins over earlier overlapping element, 16-bit widening (Float16x2+Float16x2 -> Float16x4),
    //    16-bit single-tail sub-read (Float16x2 @+2 with default components=4 -> Float16),
    //    and uint16x2 <-> sint16x2 signedness reinterpretation.
    std::vector<pso::D3D12InputElementDesc> el(6);
    el[0].SemanticName = "TEXCOORD";
    el[0].Format = pso::DxgiFormat::R11G11B10_FLOAT;  // 4B unsupported vertex format @0..4
    el[0].AlignedByteOffset = 0;
    el[1].SemanticName = "POSITION";
    el[1].Format = pso::DxgiFormat::R32G32_FLOAT;     // appended -> MUST be @4..12, not @0!
    el[2].SemanticName = "NORMAL";
    el[2].Format = pso::DxgiFormat::R16G16_FLOAT;     // appended -> @12..16
    el[3].SemanticName = "TANGENT";
    el[3].Format = pso::DxgiFormat::R16G16_FLOAT;     // appended -> @16..20
    el[4].SemanticName = "BLENDINDICES";
    el[4].Format = pso::DxgiFormat::R16G16_UINT;      // appended -> @20..24
    el[5].SemanticName = "COLOR";
    el[5].Format = pso::DxgiFormat::R16G16_FLOAT;     // appended -> @24..28

    StageReflection vs;
    vs.stage = ReflectedStage::Vertex;
    vs.vertex_inputs = {
        {0, 0, 4, 2, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},   // POSITION @4
        {1, 0, 12, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},  // widens NORMAL+TANGENT -> Float16x4
        {2, 0, 20, 2, ReflectedComponentType::I32, pso::WgpuVertexFormat::Undefined},  // Uint16x2 -> Sint16x2
        {3, 0, 26, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined},  // tail half of COLOR @26 -> Float16
    };
    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    CHECK(join_vertex_inputs(vs, el.data(), static_cast<uint32_t>(el.size()), &fetches, &report));
    CHECK(report.empty() && fetches.size() == 4);
    if (fetches.size() == 4) {
        CHECK(fetches[0].offset == 4 && fetches[0].format == pso::WgpuVertexFormat::Float32x2);
        CHECK(fetches[1].offset == 12 && fetches[1].format == pso::WgpuVertexFormat::Float16x4);
        CHECK(fetches[2].offset == 20 && fetches[2].format == pso::WgpuVertexFormat::Sint16x2);
        CHECK(fetches[3].offset == 26 && fetches[3].format == pso::WgpuVertexFormat::Float16);
    }

    // 3. constant_default avoids declared slot 0 when reflected VS only reads slot 1 + default,
    //    and tight_strides incorporates vs_input_fetches extent without spurious MissingVertexInput.
    pso::D3D12InputElementDesc two_slots[2]{};
    two_slots[0].SemanticName = "POSITION";
    two_slots[0].Format = pso::DxgiFormat::R32G32B32_FLOAT;
    two_slots[0].InputSlot = 0;
    two_slots[0].AlignedByteOffset = 0;
    two_slots[1].SemanticName = "TEXCOORD";
    two_slots[1].Format = pso::DxgiFormat::R32G32_FLOAT;
    two_slots[1].InputSlot = 1;
    two_slots[1].AlignedByteOffset = 0;

    pso::VertexInputFetch f_slot1[2]{};
    f_slot1[0] = {1, 0, 0, pso::WgpuVertexFormat::Float32x4, false};  // wider (16B) than slot 1 element (8B)
    f_slot1[1] = {0, 0, 1, pso::WgpuVertexFormat::Float32x4, true};   // constant default
    const pso::VertexInputSignatureElement dummy_sig = {"POSITION", 0, 0};

    pso::D3D12GraphicsPsoDesc pso_desc{};
    pso_desc.vs = 1;
    pso_desc.ps = 2;
    pso_desc.pInputElementDescs = two_slots;
    pso_desc.NumInputElements = 2;
    pso_desc.vs_input_signature = &dummy_sig;
    pso_desc.vs_input_signature_count = 1;
    pso_desc.vs_input_fetches = f_slot1;
    pso_desc.vs_input_fetch_count = 2;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    const pso::GraphicsPsoTranslation tr = pso::translate_graphics_pso(pso_desc, pso::PipelineKeyOptions{});
    CHECK(tr.default_vertex_slot_mask == (1u << 2));  // avoids BOTH declared slot 0 and fetched slot 1!
    CHECK(tr.tight_strides[1] == 16u);                // reflects Float32x4 extent, not just 8B element!
    CHECK((tr.diagnostics & (pso::PipelineDiag::VertexLayoutInvalid | pso::PipelineDiag::MissingVertexInput)) == 0);

    // 4. ReadOnlyDepth & ReadOnlyStencil propagate into GraphicsPipelineKey and preserve pending clears.
    pso::D3D12GraphicsPsoDesc ds_pso{};
    ds_pso.vs = 1;
    ds_pso.ps = 2;
    ds_pso.NumRenderTargets = 1;
    ds_pso.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    ds_pso.DSVFormat = pso::DxgiFormat::D24_UNORM_S8_UINT;
    ds_pso.DepthStencilState.DepthEnable = true;
    ds_pso.DepthStencilState.DepthWriteMask = pso::D3D12DepthWriteMask::All;
    ds_pso.DepthStencilState.StencilEnable = true;
    ds_pso.DepthStencilState.FrontFace.StencilPassOp = pso::D3D12StencilOp::Replace;
    pso::GraphicsPso gpu_pso(ds_pso);
    pso::PipelineCache cache;
    pso::CommandListStateTracker tracker;
    const pso::RenderTargetViewInfo rt_info{1, pso::DxgiFormat::R8G8B8A8_UNORM, 128, 128, 1};
    const pso::DepthStencilViewInfo dsv_rw{2, pso::DxgiFormat::D24_UNORM_S8_UINT, 128, 128, 1, 0};
    const pso::DepthStencilViewInfo dsv_ro{
        2, pso::DxgiFormat::D24_UNORM_S8_UINT, 128, 128, 1,
        pso::D3D12DsvFlags::ReadOnlyDepth | pso::D3D12DsvFlags::ReadOnlyStencil};
    tracker.ClearDepthStencilView(dsv_rw, pso::D3D12ClearFlags::Depth | pso::D3D12ClearFlags::Stencil, 0.5f, 3);
    tracker.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rt_info, 1), &dsv_ro);
    tracker.SetPipelineState(&gpu_pso);
    const pso::D3D12Viewport vp{0.0f, 0.0f, 128.0f, 128.0f, 0.0f, 1.0f};
    const pso::D3D12Rect sc{0, 0, 128, 128};
    tracker.RSSetViewports(1, &vp);
    tracker.RSSetScissorRects(1, &sc);
    CHECK(tracker.prepare_draw(&cache));
    const pso::GraphicsPipelineKey* ro_key = nullptr;
    for (const pso::StateEvent& ev : tracker.events()) {
        if (ev.type == pso::StateEventType::SetPipeline) {
            ro_key = ev.pipeline_key;
        }
    }
    CHECK(ro_key != nullptr && ro_key->depth_stencil.depth_write_enabled == 0 &&
          ro_key->depth_stencil.stencil_write_mask == 0 &&
          ro_key->depth_stencil.stencil_front.pass_op == pso::WgpuStencilOperation::Keep);
    // Pending clear was NOT silently discarded by the read-only pass: switching to writable DSV folds it!
    tracker.set_render_targets(std::span<const pso::RenderTargetViewInfo>(&rt_info, 1), &dsv_rw);
    CHECK(tracker.prepare_draw(&cache));
    CHECK(tracker.passes().size() == 2 &&
          tracker.passes()[1].depth_stencil.depth_load_op == pso::WgpuLoadOp::Clear &&
          tracker.passes()[1].depth_stencil.stencil_load_op == pso::WgpuLoadOp::Clear);

    // 5. AlphaToCoverage dropped with null PS, 2x->4x MSAA full mask expansion, Xbox 116/117 HDR formats, +/-Inf bias.
    pso::D3D12GraphicsPsoDesc edge{};
    edge.vs = 1;
    edge.ps = 0;
    edge.NumRenderTargets = 1;
    edge.RTVFormats[0] = pso::DxgiFormat::R10G10B10_7E3_A2_FLOAT;
    edge.SampleDesc.Count = 2;
    edge.SampleMask = 0x3u;
    edge.BlendState.AlphaToCoverageEnable = true;
    edge.RasterizerState.SlopeScaledDepthBias = std::numeric_limits<float>::infinity();
    edge.RasterizerState.DepthBiasClamp = -std::numeric_limits<float>::infinity();
    const pso::GraphicsKeyResult er = pso::make_graphics_pipeline_key(edge);
    CHECK(!pso::is_fatal(er.diagnostics));
    CHECK(er.key.color_targets[0].format == pso::WgpuTextureFormat::Rgba16Float);
    CHECK(er.key.multisample.count == 4u && er.key.multisample.mask == 0xFu);
    CHECK(er.key.multisample.alpha_to_coverage_enabled == 0 &&
          (er.diagnostics & pso::PipelineDiag::AlphaToCoverageDropped) != 0);
    CHECK(er.key.depth_stencil.depth_bias_slope_scale_bits == 0u &&
          er.key.depth_stencil.depth_bias_clamp_bits == 0u);
    CHECK(pso::map_texture_format(pso::DxgiFormat::R10G10B10_6E4_A2_FLOAT, pso::FormatUsage::RenderTarget, 0).format ==
          pso::WgpuTextureFormat::Rgba16Float);
}

// SM 6.6 directly-indexed descriptor heap implicit SGPRs:
// When CbvSrvUavHeapDirectlyIndexed (0x400) and/or SamplerHeapDirectlyIndexed (0x800) are set,
// trailing 1-SGPR heap pointers sit immediately after the explicit root parameters:
//   s_res = base + total_root_dwords(rs)
//   s_smp = base + total_root_dwords(rs) + (has_res ? 1 : 0)
void test_sm66_implicit_heap_sgprs() {
    class FakeCbMemory final : public d3d::DescriptorSlotSource {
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
    auto fake_va_resolver = [](void*, uint64_t va, d3d::GpuVaResolution* out) -> bool {
        if (va == 0x9000) {
            *out = {500, 0, 256};
            return true;
        }
        return false;
    };

    // 1. RS #9-like compute RS: flags=0x400, 2 root dwords at s4..s5 -> implicit s_res = s6.
    {
        d3d::RootSignatureDesc rs9;
        rs9.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed;
        d3d::RootParameterDesc rc;
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 0;
        rc.num_32bit_values = 2;  // s4..s5
        rs9.parameters = {rc};

        const char* doc = R"({
          "schema": "playgta6-stage-reflection", "version": 3,
          "stages": {
            "0x0000000000009009": {
              "stage": "compute",
              "bindings": [
                {"group": 0, "binding": 0, "kind": "uniform",
                 "source": {"user_sgpr": 4, "root_constants": true}},
                {"group": 0, "binding": 1, "kind": "read_only_storage",
                 "source": {"user_sgpr": 6, "root_descriptor": true}},
                {"group": 0, "binding": 2, "kind": "uniform",
                 "source": {"user_sgpr": 6, "root_descriptor": true, "table_byte_offset": 96}},
                {"group": 0, "binding": 3, "kind": "texture",
                 "source": {"user_sgpr": 6, "table_byte_offset": 32}},
                {"group": 0, "binding": 4, "kind": "storage",
                 "source": {"user_sgpr": 6, "table_byte_offset": 128}},
                {"group": 0, "binding": 5, "kind": "storage_texture", "storage_format": 18,
                 "source": {"user_sgpr": 6, "table_byte_offset": 160}}
              ]
            }
          }
        })";
        StageReflectionIndex idx;
        std::string err;
        CHECK(parse_stage_reflection_json(doc, &idx, &err));
        CHECK(err.empty() && idx.size() == 1);

        bridge::PipelineLayoutDesc layout;
        std::string report;
        JoinStats stats;
        CHECK(join_pipeline_layout(rs9, true, {{GpuShaderStageBits::Compute, &idx.at(0x9009)}}, &layout, &report,
                                   &stats));
        CHECK(report.empty() && stats.implicit_heap_bindings == 5 && stats.root_descriptor_tables == 0);

        const bridge::LayoutBinding* b0 = find(layout, 0, 0);
        CHECK(b0 != nullptr && b0->join.root_constants && b0->join.heap == d3d::HeapAccess::None);
        const bridge::LayoutBinding* b1 = find(layout, 0, 1);
        CHECK(b1 != nullptr && b1->join.heap == d3d::HeapAccess::Resource &&
              b1->join.heap_index_source == d3d::HeapIndexSource::Constant &&
              b1->join.heap_index_parameter == d3d::kNoIndex && b1->join.heap_index_dword == 0 &&
              b1->join.heap_shift == 5 && b1->join.register_class == d3d::DescriptorRangeType::Srv);
        const bridge::LayoutBinding* b2 = find(layout, 0, 2);
        CHECK(b2 != nullptr && b2->join.heap == d3d::HeapAccess::Resource &&
              b2->join.heap_index_source == d3d::HeapIndexSource::Constant && b2->join.heap_index_dword == 3 &&
              b2->join.heap_shift == 5 && b2->join.register_class == d3d::DescriptorRangeType::Cbv);
        const bridge::LayoutBinding* b3 = find(layout, 0, 3);
        CHECK(b3 != nullptr && b3->join.heap == d3d::HeapAccess::Resource &&
              b3->join.heap_index_source == d3d::HeapIndexSource::Constant && b3->join.heap_index_dword == 1 &&
              b3->join.heap_shift == 5 && b3->join.register_class == d3d::DescriptorRangeType::Srv);
        const bridge::LayoutBinding* b4 = find(layout, 0, 4);
        CHECK(b4 != nullptr && b4->join.heap == d3d::HeapAccess::Resource &&
              b4->join.heap_index_source == d3d::HeapIndexSource::Constant && b4->join.heap_index_dword == 4 &&
              b4->join.heap_shift == 5 && b4->join.register_class == d3d::DescriptorRangeType::Uav);
        const bridge::LayoutBinding* b5 = find(layout, 0, 5);
        CHECK(b5 != nullptr && b5->join.heap == d3d::HeapAccess::Resource &&
              b5->join.heap_index_source == d3d::HeapIndexSource::Constant && b5->join.heap_index_dword == 5 &&
              b5->join.heap_shift == 5 && b5->join.register_class == d3d::DescriptorRangeType::Uav);

        // s7 is uncovered on RS #9 (SamplerHeapDirectlyIndexed is NOT set).
        StageReflection s7_stage;
        s7_stage.stage = ReflectedStage::Compute;
        ReflectedBinding s7_b;
        s7_b.group = 0;
        s7_b.binding = 0;
        s7_b.kind = ReflectedBindingKind::Sampler;
        s7_b.source = ReflectedSource::Table;
        s7_b.set_user_sgpr(7);
        s7_b.set_table_byte_offset(0);
        s7_stage.bindings = {s7_b};
        bridge::PipelineLayoutDesc untouched;
        report.clear();
        CHECK(!join_pipeline_layout(rs9, true, {{GpuShaderStageBits::Compute, &s7_stage}}, &untouched, &report));
        CHECK(untouched.groups.empty() && report.find("no root parameter covers s7") != std::string::npos);
    }

    // 2. RS #10-like compute RS: flags=0xc00, 6 root dwords at s4..s9 -> s_res=s10, s_smp=s11.
    // Includes end-to-end BindGroupPlan + BindGroupCache + StateBridgeDevice verification that
    // non-zero constant slots (e.g. sampler slots 64, 65, 67, 84 and resource slot 2) bind their
    // exact slots rather than slot 0.
    {
        d3d::RootSignatureDesc rs10;
        rs10.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
                     d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
        d3d::RootParameterDesc cbv0;
        cbv0.parameter_type = d3d::RootParameterType::Cbv;
        cbv0.shader_register = 0;  // s4..s5 (2 dw)
        d3d::RootParameterDesc cbv1;
        cbv1.parameter_type = d3d::RootParameterType::Cbv;
        cbv1.shader_register = 1;  // s6..s7 (2 dw)
        d3d::RootParameterDesc rc2;
        rc2.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc2.shader_register = 2;
        rc2.num_32bit_values = 2;  // s8..s9 (2 dw)
        rs10.parameters = {cbv0, cbv1, rc2};

        StageReflection cs;
        cs.stage = ReflectedStage::Compute;
        auto mk_res = [](uint32_t binding, ReflectedBindingKind kind, ReflectedSource src, uint32_t sgpr,
                         uint32_t off) {
            ReflectedBinding b;
            b.group = 0;
            b.binding = static_cast<uint16_t>(binding);
            b.kind = kind;
            b.source = src;
            b.set_user_sgpr(sgpr);
            b.set_table_byte_offset(off);
            return b;
        };
        // Explicit root CBV at s4, implicit resource heap at s10 (RootDescriptor -> slot 0, Table +64 -> slot 2),
        // implicit sampler heap at s11 (+1024 -> slot 64, +1040 -> 65, +1072 -> 67, +1344 -> 84 comparison),
        // plus CBV-indexed resource heap reading its CBV from s10 + 96 (slot 3 of ResourceDescriptorHeap)
        // and ResourceHeap / SamplerHeap with base_user_sgpr = s10 / s11.
        ReflectedBinding cb_idx;
        cb_idx.group = 0;
        cb_idx.binding = 7;
        cb_idx.kind = ReflectedBindingKind::Texture;
        cb_idx.source = ReflectedSource::CbvIndexedResourceHeap;
        cb_idx.set_cbv(ReflectedCbv::Table);
        cb_idx.set_user_sgpr(10);
        cb_idx.set_table_byte_offset(96);  // CBV in ResourceDescriptorHeap[3]
        cb_idx.set_cb_byte_offset(8);
        cb_idx.set_heap_shift(5);

        ReflectedBinding lane_idx;
        lane_idx.group = 0;
        lane_idx.binding = 8;
        lane_idx.kind = ReflectedBindingKind::Sampler;
        lane_idx.source = ReflectedSource::LaneIndexedSamplerHeap;
        lane_idx.set_lane_max_count(4);
        lane_idx.set_lane_has_window_base(true);
        lane_idx.set_cbv(ReflectedCbv::RootDescriptor);
        lane_idx.set_user_sgpr(10);  // CBV in ResourceDescriptorHeap[0]
        lane_idx.set_cb_byte_offset(4);
        lane_idx.set_heap_shift(4);

        ReflectedBinding direct_res_heap;
        direct_res_heap.group = 0;
        direct_res_heap.binding = 9;
        direct_res_heap.kind = ReflectedBindingKind::Texture;
        direct_res_heap.source = ReflectedSource::ResourceHeap;
        direct_res_heap.set_heap_base_sgpr(10);
        direct_res_heap.set_heap_stride(32);
        direct_res_heap.set_heap_index_sgpr(8);
        direct_res_heap.set_heap_shift(5);

        cs.bindings = {
            mk_res(0, ReflectedBindingKind::Uniform, ReflectedSource::RootDescriptor, 4, 0),
            mk_res(1, ReflectedBindingKind::ReadOnlyStorage, ReflectedSource::RootDescriptor, 10, 0),
            mk_res(2, ReflectedBindingKind::Texture, ReflectedSource::Table, 10, 64),
            mk_res(3, ReflectedBindingKind::Sampler, ReflectedSource::Table, 11, 1024),
            mk_res(4, ReflectedBindingKind::Sampler, ReflectedSource::Table, 11, 1040),
            mk_res(5, ReflectedBindingKind::Sampler, ReflectedSource::Table, 11, 1072),
            mk_res(6, ReflectedBindingKind::ComparisonSampler, ReflectedSource::Table, 11, 1344),
            cb_idx,
            lane_idx,
            direct_res_heap,
        };

        bridge::PipelineLayoutDesc layout;
        std::string report;
        JoinStats stats;
        CHECK(join_pipeline_layout(rs10, true, {{GpuShaderStageBits::Compute, &cs}}, &layout, &report, &stats));
        CHECK(report.empty() && stats.implicit_heap_bindings == 9 && stats.lane_indexed_bindings == 1);

        const bridge::LayoutBinding* s64 = find(layout, 0, 3);
        const bridge::LayoutBinding* s65 = find(layout, 0, 4);
        const bridge::LayoutBinding* s67 = find(layout, 0, 5);
        const bridge::LayoutBinding* s84 = find(layout, 0, 6);
        const bridge::LayoutBinding* b7 = find(layout, 0, 7);
        const bridge::LayoutBinding* b8 = find(layout, 0, 8);
        CHECK(s64 != nullptr && s64->join.heap == d3d::HeapAccess::Sampler &&
              s64->join.heap_index_source == d3d::HeapIndexSource::Constant && s64->join.heap_index_dword == 64 &&
              s64->join.heap_shift == 4);
        CHECK(s65 != nullptr && s65->join.heap_index_dword == 65 && s65->join.heap_shift == 4);
        CHECK(s67 != nullptr && s67->join.heap_index_dword == 67 && s67->join.heap_shift == 4);
        CHECK(s84 != nullptr && s84->join.heap_index_dword == 84 && s84->join.heap_shift == 4 &&
              s84->entry.binding_type == static_cast<uint8_t>(GpuSamplerBindingType::Comparison));
        CHECK(b7 != nullptr && b7->join.heap == d3d::HeapAccess::Resource &&
              b7->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
              b7->join.heap_index_parameter == d3d::kNoIndex && b7->join.cb_table_slot == 3 &&
              b7->join.cb_byte_offset == 8);
        CHECK(b8 != nullptr && b8->join.heap == d3d::HeapAccess::Sampler &&
              b8->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
              b8->join.heap_index_parameter == d3d::kNoIndex && b8->join.cb_table_slot == 0 &&
              b8->join.cb_byte_offset == 4);

        // End-to-end BindGroupPlan + BindGroupCache verification against real heaps.
        d3d::RootSignature built_rs;
        CHECK(d3d::RootSignature::build(rs10, &built_rs).ok());
        std::vector<d3d::ShaderBinding> joins;
        for (const bridge::LayoutBinding& lb : layout.groups[0].bindings) {
            joins.push_back(lb.join);
        }
        const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(built_rs, joins, d3d::WebGpuStage::Compute);
        CHECK(plan.unresolved_count() == 0 && plan.has_heap_indexed());
        // Only explicit param 0 (root CBV) and param 2 (root constants for binding 9) are in parameter_mask!
        CHECK(plan.parameter_mask() == ((1ull << 0) | (1ull << 2)));

        d3d::DescriptorHeapRegistry reg;
        d3d::DescriptorHeap* res_heap = nullptr;
        d3d::DescriptorHeap* smp_heap = nullptr;
        CHECK(reg.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 32, d3d::DescriptorHeapFlags::ShaderVisible, 0, 0},
                              &res_heap) == d3d::Status::Ok);
        CHECK(reg.create_heap({d3d::DescriptorHeapType::Sampler, 128, d3d::DescriptorHeapFlags::ShaderVisible, 0, 0},
                              &smp_heap) == d3d::Status::Ok);
        d3d::ViewDesc srv_desc;
        srv_desc.format = static_cast<uint32_t>(pso::DxgiFormat::R8G8B8A8_UNORM);
        srv_desc.dimension = d3d::ViewDimension::Texture2D;
        srv_desc.mip_levels = 1;
        // Resource slot 0: CBV at 0xA000 (also read as SRV if bound; keep distinct slots for clear checks).
        // Put SRVs at slots 0, 2, 5, 7 and CBV at slot 3 (0xB000).
        CHECK(reg.create_shader_resource_view(1000, &srv_desc, res_heap->cpu_handle(0)) == d3d::Status::Ok);
        CHECK(reg.create_shader_resource_view(1002, &srv_desc, res_heap->cpu_handle(2)) == d3d::Status::Ok);
        CHECK(reg.create_shader_resource_view(1005, &srv_desc, res_heap->cpu_handle(5)) == d3d::Status::Ok);
        CHECK(reg.create_shader_resource_view(1007, &srv_desc, res_heap->cpu_handle(7)) == d3d::Status::Ok);
        d3d::ConstantBufferViewDesc cb3{0xB000, 256};
        CHECK(reg.create_constant_buffer_view(&cb3, res_heap->cpu_handle(3)) == d3d::Status::Ok);
        // Distinct sampler anisotropy per slot so slot 0 can never pass for slots 64/65/67/84!
        auto write_smp = [&](uint32_t slot, uint32_t aniso) {
            d3d::SamplerDesc sd;
            sd.max_anisotropy = aniso;
            CHECK(reg.create_sampler(sd, smp_heap->cpu_handle(slot)) == d3d::Status::Ok);
        };
        write_smp(0, 1);
        write_smp(64, 4);
        write_smp(65, 6);
        write_smp(67, 8);
        write_smp(84, 12);

        FakeCbMemory mem;
        mem.dwords[0xB008] = 5;  // binding 7: CBV at ResourceDescriptorHeap[3] + 8 -> resource slot 5 (id 1005)

        d3d::RootArgumentState args;
        d3d::DescriptorHeap* heaps[2] = {res_heap, smp_heap};
        CHECK(args.set_descriptor_heaps(2, heaps) == d3d::Status::Ok);
        CHECK(args.set_root_signature(d3d::BindPoint::Compute, &built_rs) == d3d::Status::Ok);
        CHECK(args.set_root_view(d3d::BindPoint::Compute, 0, d3d::RootParameterType::Cbv, 0x9000) == d3d::Status::Ok);
        CHECK(args.set_root_constant(d3d::BindPoint::Compute, 2, 7, 0) == d3d::Status::Ok);  // binding 9 -> slot 7

        d3d::BindGroupCache cache;
        cache.set_slot_source(&mem);
        const d3d::BindGroupLookup bg =
            cache.get_or_build(args, d3d::BindPoint::Compute, plan, 1, fake_va_resolver, nullptr);
        CHECK(bg.status == d3d::Status::Ok && bg.bind_group != nullptr && bg.bind_group->entries.size() == 10);
        if (bg.bind_group != nullptr && bg.bind_group->entries.size() == 10) {
            const auto& e = bg.bind_group->entries;
            CHECK(e[0].kind == d3d::BindResourceKind::Buffer && e[0].resource_id == 500);
            CHECK(e[1].kind == d3d::BindResourceKind::TextureView && e[1].resource_id == 1000);
            CHECK(e[2].kind == d3d::BindResourceKind::TextureView && e[2].resource_id == 1002);
            CHECK(e[3].kind == d3d::BindResourceKind::Sampler && e[3].sampler.max_anisotropy == 4);
            CHECK(e[4].kind == d3d::BindResourceKind::Sampler && e[4].sampler.max_anisotropy == 6);
            CHECK(e[5].kind == d3d::BindResourceKind::Sampler && e[5].sampler.max_anisotropy == 8);
            CHECK(e[6].kind == d3d::BindResourceKind::Sampler && e[6].sampler.max_anisotropy == 12);
            CHECK(e[7].kind == d3d::BindResourceKind::TextureView && e[7].resource_id == 1005);
            CHECK(e[9].kind == d3d::BindResourceKind::TextureView && e[9].resource_id == 1007);
        }

        // Verify StateBridgeDevice compute pipeline creation preserves constant heap slots cleanly.
        bridge::StateBridgeDevice dev(reg);
        dev.register_shader_module(0x1010, 1);
        dev.register_pipeline_layout(0x1010, 0, layout);
        pso::D3D12ComputePsoDesc cpso_desc{};
        cpso_desc.cs = 0x1010;
        auto cpso = dev.create_compute_pipeline_state(cpso_desc, &built_rs);
        CHECK(cpso != nullptr && cpso->diagnostics() == 0);
    }

    // 3. Sampler-only directly indexed (flags=0x800 without 0x400): s_smp = base + total_root_dwords.
    {
        d3d::RootSignatureDesc rs_smp;
        rs_smp.flags = d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
        d3d::RootParameterDesc rc;
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.num_32bit_values = 2;  // s4..s5
        rs_smp.parameters = {rc};

        StageReflection cs;
        cs.stage = ReflectedStage::Compute;
        ReflectedBinding b;
        b.group = 0;
        b.binding = 0;
        b.kind = ReflectedBindingKind::Sampler;
        b.source = ReflectedSource::Table;
        b.set_user_sgpr(6);  // s4 + 2 + 0 (no s_res gap!)
        b.set_table_byte_offset(32);
        cs.bindings = {b};

        bridge::PipelineLayoutDesc layout;
        std::string report;
        JoinStats stats;
        CHECK(join_pipeline_layout(rs_smp, true, {{GpuShaderStageBits::Compute, &cs}}, &layout, &report, &stats));
        CHECK(report.empty() && stats.implicit_heap_bindings == 1);
        const bridge::LayoutBinding* lb = find(layout, 0, 0);
        CHECK(lb != nullptr && lb->join.heap == d3d::HeapAccess::Sampler && lb->join.heap_index_dword == 2 &&
              lb->join.heap_shift == 4);
    }

    // 4. Negative tests:
    //    (a) flags=0x0 rejects uncovered s6/s10/s11;
    //    (b) kind mismatch: sampler on s_res, resource on s_smp;
    //    (c) misaligned byte offset: s_res+16, s_smp+8;
    //    (d) RootConstants on s_res/s_smp;
    //    (e) CBV-indexed CBV on s_smp; ResourceHeap base_user_sgpr == s_smp.
    {
        d3d::RootSignatureDesc rs_no_flags;
        rs_no_flags.flags = d3d::RootSignatureFlags::None;
        d3d::RootParameterDesc rc;
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.num_32bit_values = 2;  // s4..s5
        rs_no_flags.parameters = {rc};

        StageReflection unflagged;
        unflagged.stage = ReflectedStage::Compute;
        ReflectedBinding s6;
        s6.group = 0;
        s6.binding = 0;
        s6.kind = ReflectedBindingKind::ReadOnlyStorage;
        s6.source = ReflectedSource::RootDescriptor;
        s6.set_user_sgpr(6);
        ReflectedBinding s7;
        s7.group = 0;
        s7.binding = 1;
        s7.kind = ReflectedBindingKind::Sampler;
        s7.source = ReflectedSource::Table;
        s7.set_user_sgpr(7);
        s7.set_table_byte_offset(1024);
        unflagged.bindings = {s6, s7};

        bridge::PipelineLayoutDesc untouched;
        std::string report;
        JoinStats stats;
        CHECK(!join_pipeline_layout(rs_no_flags, true, {{GpuShaderStageBits::Compute, &unflagged}}, &untouched,
                                    &report, &stats));
        CHECK(untouched.groups.empty() && stats.implicit_heap_bindings == 0);
        CHECK(report.find("no root parameter covers s6") != std::string::npos);
        CHECK(report.find("no root parameter covers s7") != std::string::npos);

        d3d::RootSignatureDesc rs_both = rs_no_flags;
        rs_both.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
                        d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;  // s_res=s6, s_smp=s7

        StageReflection bad_kinds;
        bad_kinds.stage = ReflectedStage::Compute;
        ReflectedBinding smp_on_res = s6;
        smp_on_res.binding = 0;
        smp_on_res.kind = ReflectedBindingKind::Sampler;
        smp_on_res.source = ReflectedSource::Table;
        smp_on_res.set_user_sgpr(6);
        ReflectedBinding res_on_smp = s7;
        res_on_smp.binding = 1;
        res_on_smp.kind = ReflectedBindingKind::Texture;
        res_on_smp.source = ReflectedSource::Table;
        res_on_smp.set_user_sgpr(7);
        res_on_smp.set_table_byte_offset(0);
        ReflectedBinding misalign_res = s6;
        misalign_res.binding = 2;
        misalign_res.source = ReflectedSource::Table;
        misalign_res.set_user_sgpr(6);
        misalign_res.set_table_byte_offset(16);
        ReflectedBinding misalign_smp = s7;
        misalign_smp.binding = 3;
        misalign_smp.source = ReflectedSource::Table;
        misalign_smp.set_user_sgpr(7);
        misalign_smp.set_table_byte_offset(8);
        ReflectedBinding rc_on_res = s6;
        rc_on_res.binding = 4;
        rc_on_res.kind = ReflectedBindingKind::Uniform;
        rc_on_res.source = ReflectedSource::RootConstants;
        rc_on_res.set_user_sgpr(6);
        ReflectedBinding cb_on_smp;
        cb_on_smp.group = 0;
        cb_on_smp.binding = 5;
        cb_on_smp.kind = ReflectedBindingKind::Texture;
        cb_on_smp.source = ReflectedSource::CbvIndexedResourceHeap;
        cb_on_smp.set_cbv(ReflectedCbv::Table);
        cb_on_smp.set_user_sgpr(7);
        cb_on_smp.set_table_byte_offset(0);
        cb_on_smp.set_cb_byte_offset(0);
        cb_on_smp.set_heap_shift(5);
        ReflectedBinding wrong_heap_base;
        wrong_heap_base.group = 0;
        wrong_heap_base.binding = 6;
        wrong_heap_base.kind = ReflectedBindingKind::Texture;
        wrong_heap_base.source = ReflectedSource::ResourceHeap;
        wrong_heap_base.set_heap_base_sgpr(7);  // s_smp, not s_res!
        wrong_heap_base.set_heap_stride(32);
        wrong_heap_base.set_heap_index_sgpr(4);
        wrong_heap_base.set_heap_shift(5);
        bad_kinds.bindings = {smp_on_res, res_on_smp, misalign_res, misalign_smp, rc_on_res, cb_on_smp,
                              wrong_heap_base};

        report.clear();
        CHECK(!join_pipeline_layout(rs_both, true, {{GpuShaderStageBits::Compute, &bad_kinds}}, &untouched, &report,
                                    &stats));
        CHECK(untouched.groups.empty() && stats.implicit_heap_bindings == 0);
        CHECK(report.find("cannot come from the implicit resource heap at s6") != std::string::npos);
        CHECK(report.find("cannot come from the implicit sampler heap at s7") != std::string::npos);
        CHECK(report.find("byte offset 16 is not a descriptor boundary") != std::string::npos);
        CHECK(report.find("byte offset 8 is not a descriptor boundary") != std::string::npos);
        CHECK(report.find("not root constants") != std::string::npos);
        CHECK(report.find("implicit sampler heap, not a CBV_SRV_UAV descriptor heap") != std::string::npos);
        CHECK(report.find("s7 is the implicit sampler heap, not the resource heap") != std::string::npos);
    }

    // 5. Graphics VS/PS (default base s8 + shifted NGG VS at s16) and Mesh stage (explicit base 16)
    //    with flags=0xc00, plus a 0-parameter pure bindless RS.
    {
        d3d::RootSignatureDesc rs_gfx;
        rs_gfx.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
                       d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
        d3d::RootParameterDesc cbv0;
        cbv0.parameter_type = d3d::RootParameterType::Cbv;
        cbv0.shader_register = 0;  // +0..1
        d3d::RootParameterDesc rc1;
        rc1.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc1.shader_register = 1;
        rc1.num_32bit_values = 2;  // +2..3 -> total 4 dw
        rs_gfx.parameters = {cbv0, rc1};

        // Default base s8: explicit s8..s11, s_res=s12, s_smp=s13.
        // Shifted NGG VS at s16: explicit s16..s19, s_res=s20, s_smp=s21.
        StageReflection vs;
        vs.stage = ReflectedStage::Vertex;
        ReflectedBinding vs_cbv;
        vs_cbv.group = 0;
        vs_cbv.binding = 0;
        vs_cbv.kind = ReflectedBindingKind::Uniform;
        vs_cbv.source = ReflectedSource::RootDescriptor;
        vs_cbv.set_user_sgpr(16);  // forces shifted base s16
        ReflectedBinding vs_shared;
        vs_shared.group = 0;
        vs_shared.binding = 1;
        vs_shared.kind = ReflectedBindingKind::ReadOnlyStorage;
        vs_shared.source = ReflectedSource::Table;
        vs_shared.set_user_sgpr(20);  // s_res at base 16
        vs_shared.set_table_byte_offset(64);  // slot 2
        vs.bindings = {vs_cbv, vs_shared};

        StageReflection ps;
        ps.stage = ReflectedStage::Fragment;
        ReflectedBinding ps_shared = vs_shared;
        ps_shared.set_user_sgpr(12);  // s_res at base 8 -> same slot 2, must merge cleanly!
        ReflectedBinding ps_smp;
        ps_smp.group = 0;
        ps_smp.binding = 2;
        ps_smp.kind = ReflectedBindingKind::Sampler;
        ps_smp.source = ReflectedSource::Table;
        ps_smp.set_user_sgpr(13);  // s_smp at base 8
        ps_smp.set_table_byte_offset(48);  // slot 3
        ps.bindings = {ps_shared, ps_smp};

        bridge::PipelineLayoutDesc layout;
        std::string report;
        JoinStats stats;
        CHECK(join_pipeline_layout(rs_gfx, false,
                                   {{GpuShaderStageBits::Vertex, &vs}, {GpuShaderStageBits::Fragment, &ps}}, &layout,
                                   &report, &stats));
        CHECK(report.empty() && stats.shifted_user_data_base_stages == 1 && stats.implicit_heap_bindings == 2);
        const bridge::LayoutBinding* shared = find(layout, 0, 1);
        CHECK(shared != nullptr &&
              shared->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment) &&
              shared->join.heap == d3d::HeapAccess::Resource && shared->join.heap_index_dword == 2 &&
              shared->join.heap_shift == 5);
        const bridge::LayoutBinding* ps_s = find(layout, 0, 2);
        CHECK(ps_s != nullptr && ps_s->join.heap == d3d::HeapAccess::Sampler && ps_s->join.heap_index_dword == 3 &&
              ps_s->join.heap_shift == 4);

        // Mesh stage with explicit user_data_base = kMeshUserDataBase (16): s_res=s20, s_smp=s21.
        StageReflection mesh;
        mesh.stage = ReflectedStage::Compute;
        ReflectedBinding m_res = vs_shared;
        ReflectedBinding m_smp = ps_smp;
        m_smp.set_user_sgpr(21);
        mesh.bindings = {m_res, m_smp};
        report.clear();
        JoinStats mesh_stats;
        CHECK(join_pipeline_layout(rs_gfx, false, {{GpuShaderStageBits::Compute, &mesh}}, &layout, &report,
                                   &mesh_stats, JoinOptions{false, kMeshUserDataBase}));
        CHECK(report.empty() && mesh_stats.shifted_user_data_base_stages == 0 &&
              mesh_stats.implicit_heap_bindings == 2);

        // #2214: a mesh stage that also reads raw S# words through s_smp (the translator's uniform
        // "root descriptor" over the sampler heap pointer, e.g. mesh 0x43a369bef212cc54) joins: the
        // uniform binds the worker's default buffer (unresolved), the samplers still join from the
        // heap. A texture or storage buffer over s_smp still fails.
        ReflectedBinding m_raw;
        m_raw.group = 0;
        m_raw.binding = 12;
        m_raw.kind = ReflectedBindingKind::Uniform;
        m_raw.source = ReflectedSource::RootDescriptor;
        m_raw.set_user_sgpr(21);
        m_raw.min_binding_size = 1088;
        mesh.bindings = {m_res, m_smp, m_raw};
        report.clear();
        JoinStats raw_stats;
        bridge::PipelineLayoutDesc raw_layout;
        CHECK(join_pipeline_layout(rs_gfx, false, {{GpuShaderStageBits::Compute, &mesh}}, &raw_layout, &report,
                                   &raw_stats, JoinOptions{false, kMeshUserDataBase}));
        CHECK(report.empty() && raw_stats.unresolved_bindings == 1 && raw_stats.implicit_heap_bindings == 2);
        const bridge::LayoutBinding* raw = find(raw_layout, 0, 12);
        CHECK(raw != nullptr && raw->join.heap == d3d::HeapAccess::None &&
              raw->join.register_class == d3d::DescriptorRangeType::Cbv &&
              raw->join.shader_register == d3d::kNoIndex && raw->entry.min_binding_size == 1088);
        const bridge::LayoutBinding* raw_smp = find(raw_layout, 0, 2);
        CHECK(raw_smp != nullptr && raw_smp->join.heap == d3d::HeapAccess::Sampler &&
              raw_smp->join.heap_index_dword == 3);
        ReflectedBinding m_raw_storage = m_raw;
        m_raw_storage.kind = ReflectedBindingKind::ReadOnlyStorage;
        mesh.bindings = {m_res, m_smp, m_raw_storage};
        report.clear();
        CHECK(!join_pipeline_layout(rs_gfx, false, {{GpuShaderStageBits::Compute, &mesh}}, &raw_layout, &report,
                                    nullptr, JoinOptions{false, kMeshUserDataBase}));
        CHECK(report.find("cannot come from the implicit sampler heap at s21") != std::string::npos);

        // Pure 0-parameter SM 6.6 bindless RS (parameters empty, flags=0xc00):
        // compute uses s_res=s4, s_smp=s5; shifted VS uses s_res=s16, s_smp=s17.
        d3d::RootSignatureDesc rs_empty;
        rs_empty.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
                         d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
        StageReflection empty_cs;
        empty_cs.stage = ReflectedStage::Compute;
        ReflectedBinding ecs_r = vs_shared;
        ecs_r.set_user_sgpr(4);
        ecs_r.set_table_byte_offset(0);
        ReflectedBinding ecs_s = ps_smp;
        ecs_s.set_user_sgpr(5);
        ecs_s.set_table_byte_offset(16);
        empty_cs.bindings = {ecs_r, ecs_s};
        report.clear();
        JoinStats empty_stats;
        CHECK(join_pipeline_layout(rs_empty, true, {{GpuShaderStageBits::Compute, &empty_cs}}, &layout, &report,
                                   &empty_stats));
        CHECK(report.empty() && empty_stats.implicit_heap_bindings == 2);

        StageReflection empty_vs;
        empty_vs.stage = ReflectedStage::Vertex;
        ReflectedBinding evs_r = ecs_r;
        evs_r.set_user_sgpr(16);
        ReflectedBinding evs_s = ecs_s;
        evs_s.set_user_sgpr(17);
        empty_vs.bindings = {evs_r, evs_s};
        report.clear();
        JoinStats empty_vs_stats;
        CHECK(join_pipeline_layout(rs_empty, false, {{GpuShaderStageBits::Vertex, &empty_vs}}, &layout, &report,
                                   &empty_vs_stats));
        CHECK(report.empty() && empty_vs_stats.shifted_user_data_base_stages == 1 &&
              empty_vs_stats.implicit_heap_bindings == 2);
    }
}

// #2085: Parse optional FSSM vs_outputs / ps_inputs semantic maps and compute non-identity
// SPI_PS_INPUT_CNTL @location remaps (Brightness Calibration PIPE 55065, swaps, identity, unused mask=0).
void test_interstage_location_remaps() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 1,
  "stages": {
    "0x5fe7a88d9cb680b3": {
      "stage": "vertex",
      "vs_outputs": [
        {"semantic_reg": 1, "location": 0},
        {"semantic_reg": 2, "location": 1}
      ],
      "bindings": []
    },
    "0x56214b8d3b10a108": {
      "stage": "fragment",
      "ps_inputs": [
        {"semantic_reg": 1, "location": 0, "mask": 0},
        {"semantic_reg": 2, "location": 0, "mask": 3}
      ],
      "bindings": []
    },
    "0x0000000000007701": {
      "stage": "fragment",
      "ps_inputs": [
        {"semantic_reg": 1, "location": 0, "mask": 15},
        {"semantic_reg": 2, "location": 1, "mask": 3}
      ],
      "bindings": []
    },
    "0x0000000000007702": {
      "stage": "fragment",
      "ps_inputs": [
        {"semantic_reg": 2, "location": 0, "mask": 3},
        {"semantic_reg": 1, "location": 1, "mask": 15}
      ],
      "bindings": []
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(error.empty());

    const StageReflection& vs = index.at(0x5fe7a88d9cb680b3ull);
    const StageReflection& ps_calib = index.at(0x56214b8d3b10a108ull);
    const StageReflection& ps_ident = index.at(0x7701ull);
    const StageReflection& ps_swap = index.at(0x7702ull);

    CHECK(vs.vs_outputs.size() == 2);
    CHECK(vs.vs_outputs[0].semantic_reg == 1 && vs.vs_outputs[0].location == 0 && !vs.vs_outputs[0].has_mask);
    CHECK(vs.vs_outputs[1].semantic_reg == 2 && vs.vs_outputs[1].location == 1 && !vs.vs_outputs[1].has_mask);
    CHECK(ps_calib.ps_inputs.size() == 2);
    CHECK(ps_calib.ps_inputs[0].has_mask && ps_calib.ps_inputs[0].mask == 0);
    CHECK(ps_calib.ps_inputs[1].semantic_reg == 2 && ps_calib.ps_inputs[1].location == 0 &&
          ps_calib.ps_inputs[1].has_mask && ps_calib.ps_inputs[1].mask == 3);

    // 1. Brightness Calibration: unused mask=0 entry skipped; TEXCOORD0 remaps @location(0) -> @location(1).
    const std::vector<InterstageLocationRemap> calib_remaps = compute_interstage_location_remaps(vs, ps_calib);
    CHECK(calib_remaps.size() == 1);
    if (calib_remaps.size() == 1) {
        CHECK(calib_remaps[0].semantic_reg == 2 && calib_remaps[0].ps_location == 0 &&
              calib_remaps[0].vs_location == 1);
    }

    // 2. Identity mapping produces zero remaps.
    CHECK(compute_interstage_location_remaps(vs, ps_ident).empty());

    // 3. Swap/cycle (0->1, 1->0) produces both remaps sorted by ascending ps_location.
    const std::vector<InterstageLocationRemap> swap_remaps = compute_interstage_location_remaps(vs, ps_swap);
    CHECK(swap_remaps.size() == 2);
    if (swap_remaps.size() == 2) {
        CHECK(swap_remaps[0].semantic_reg == 2 && swap_remaps[0].ps_location == 0 && swap_remaps[0].vs_location == 1);
        CHECK(swap_remaps[1].semantic_reg == 1 && swap_remaps[1].ps_location == 1 && swap_remaps[1].vs_location == 0);
    }

    // 4. Missing metadata on either stage produces zero remaps.
    StageReflection empty_stage;
    CHECK(compute_interstage_location_remaps(empty_stage, ps_calib).empty());
    CHECK(compute_interstage_location_remaps(vs, empty_stage).empty());

    // 5. Malformed vs_outputs / ps_inputs rejected cleanly.
    const char* bad_docs[] = {
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","vs_outputs":"bad","bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","vs_outputs":[{"semantic_reg":256,"location":0}],"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"fragment","vs_outputs":[{"semantic_reg":1,"location":0}],"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"fragment","ps_inputs":[{"semantic_reg":2,"location":0,"mask":16}],"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","ps_inputs":[{"semantic_reg":2,"location":0,"mask":3}],"bindings":[]}}})",
    };
    for (const char* bad_doc : bad_docs) {
        StageReflectionIndex rejected;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &rejected, &error));
        CHECK(!error.empty());
    }
}

void test_large_sidecar_streaming_and_edge_cases() {
    // 1. Large multi-thousand-stage synthetic sidecar (4,000 stages) covering all stage kinds,
    //    binding sources, interstage params, mesh_output, rt_arena, address_sources, and unknown fields.
    std::string big;
    big.reserve(4 * 1024 * 1024);
    big += R"({"schema":"playgta6-stage-reflection","version":3,"extra_meta":{"ignored":[1,2,{"k":"v"}]},"stages":{)";
    constexpr uint32_t kNumStages = 4000;
    for (uint32_t i = 0; i < kNumStages; ++i) {
        if (i != 0) big += ',';
        char key[32];
        std::snprintf(key, sizeof(key), "\"0x%016llx\":", static_cast<unsigned long long>(0x100000000ull + i));
        big += key;
        const uint32_t kind = i % 4;
        if (kind == 0) {
            big += R"({"stage":"vertex","vertex_inputs":[)"
                   R"({"location":0,"vb_slot":0,"byte_offset":0,"components":3,"component_type":"f32"},)"
                   R"({"location":1,"vb_slot":0,"byte_offset":12,"components":4,"component_type":"f32","fetch_format":"unorm8x4-bgra"}],)"
                   R"("vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":2,"location":1}],)"
                   R"("bindings":[)"
                   R"({"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":256,"source":{"user_sgpr":8,"table_byte_offset":0}},)"
                   R"({"group":0,"binding":1,"kind":"read_only_storage","source":{"user_sgpr":11,"root_descriptor":true,"table_byte_offset":64}}]})";
        } else if (kind == 1) {
            big += R"({"stage":"fragment","ps_inputs":[{"semantic_reg":2,"location":0,"mask":15},{"semantic_reg":1,"location":1,"mask":3}],)"
                   R"("bindings":[)"
                   R"({"group":0,"binding":128,"kind":"texture","view_dimension":"2d-array","sample_type":"float","multisampled":false,"source":{"user_sgpr":8,"table_byte_offset":32}},)"
                   R"({"group":0,"binding":129,"kind":"sampler","source":{"inline_sampler":{"sdwords":[146,15728640,0,0]}}},)"
                   R"({"group":1,"binding":0,"kind":"texture","view_dimension":"cube","sample_type":"depth","source":{"unresolved":"dynamic_cb_index"}}]})";
        } else if (kind == 2) {
            big += R"({"stage":"compute","rt_arena":true,"address_sources":[{"kind":"root_param","index":0,"dword":0,"extent":4096,"bvh_root":true}],)"
                   R"("bindings":[)"
                   R"({"group":0,"binding":0,"kind":"storage","source":{"user_sgpr":4,"table_byte_offset":0}},)"
                   R"({"group":0,"binding":1,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":6,"root_descriptor":true},"byte_offset":16,"shift":5,"bit_offset":0,"mask":65535,"stride":32}}},)"
                   R"({"group":0,"binding":2,"kind":"texture","source":{"lane_indexed_resource_heap":{"max_count":16,"shift":5,"window_base":{"cbv":{"user_sgpr":5,"root_constants":true},"byte_offset":0}}}}]})";
        } else {
            big += R"({"stage":"compute","mesh_output":{"max_vertices":64,"max_primitives":128,"vertex_words":12},)"
                   R"("bindings":[)"
                   R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":16,"root_constants":true}},)"
                   R"({"group":0,"binding":1,"kind":"sampler","source":{"sampler_heap":{"base_user_sgpr":18,"stride":16,"index":{"user_sgpr":17,"shift":4}}}}]})";
        }
    }
    big += "}}";

    StageReflectionIndex idx;
    std::string error;
    CHECK(parse_stage_reflection_json(big, &idx, &error));
    CHECK(error.empty());
    CHECK(idx.size() == kNumStages);
    if (idx.size() == kNumStages) {
        const StageReflection& s0 = idx.at(0x100000000ull);
        CHECK(s0.stage == ReflectedStage::Vertex && s0.vertex_inputs.size() == 2 && s0.vs_outputs.size() == 2 &&
              s0.bindings.size() == 2 && s0.bindings[1].root_table_offset_given &&
              s0.bindings[1].table_byte_offset() == 64);
        const StageReflection& s1 = idx.at(0x100000001ull);
        CHECK(s1.stage == ReflectedStage::Fragment && s1.ps_inputs.size() == 2 && s1.bindings.size() == 3 &&
              s1.bindings[1].source == ReflectedSource::InlineSampler &&
              s1.bindings[1].sampler_words()[0] == 146u &&
              s1.bindings[2].source == ReflectedSource::Unresolved);
        const StageReflection& s2 = idx.at(0x100000002ull);
        CHECK(s2.stage == ReflectedStage::Compute && s2.rt_arena_mask == 0x3fu && s2.address_sources.size() == 1 &&
              s2.address_sources[0].bvh_root && s2.address_sources[0].extent == 4096 &&
              s2.bindings.size() == 3 && s2.bindings[1].source == ReflectedSource::CbvIndexedResourceHeap &&
              s2.bindings[2].source == ReflectedSource::LaneIndexedResourceHeap &&
              s2.bindings[2].lane_has_window_base() && s2.bindings[2].lane_max_count() == 16);
        const StageReflection& s3 = idx.at(0x100000003ull);
        CHECK(s3.stage == ReflectedStage::Compute && s3.has_mesh_output && s3.mesh_output.max_vertices == 64 &&
              s3.mesh_output.max_primitives == 128 && s3.mesh_output.vertex_words == 12 &&
              s3.bindings.size() == 2 && s3.bindings[1].source == ReflectedSource::SamplerHeap);
    }

    // 2. Reordered root keys ("stages" BEFORE "version" and "schema") + escaped strings + scientific int.
    {
        const char* reordered = R"({
            "stages": {
                "0x000000000000beef": {
                    "bindings": [{"source": {"user_sgpr": 8, "table_byte_offset": 1e2},
                                  "kind": "uniform", "binding": 0, "group": 0}],
                    "stage": "ver\u0074ex"
                },
                "0x000000000000cafe": {
                    "bindings": [{"source": {"unresolved": "esc\"quote"},
                                  "kind": "texture", "binding": 1, "group": 0}],
                    "stage": "fragment"
                }
            },
            "version": 3,
            "schema": "playgta6-stage-reflection"
        })";
        // Note: \uXXXX maps to '?' (same as original Reader), so "ver\u0074ex" is rejected as unknown stage.
        StageReflectionIndex re_idx;
        error.clear();
        CHECK(!parse_stage_reflection_json(reordered, &re_idx, &error));
        CHECK(error.find("unknown stage") != std::string::npos);

        const char* reordered_ok = R"({
            "stages": {
                "0x000000000000beef": {
                    "bindings": [{"source": {"user_sgpr": 8, "table_byte_offset": 1e2},
                                  "kind": "uniform", "binding": 0, "group": 0}],
                    "stage": "vertex"
                },
                "0x000000000000cafe": {
                    "bindings": [{"source": {"unresolved": "esc\"quote"},
                                  "kind": "texture", "binding": 1, "group": 0}],
                    "stage": "fragment"
                }
            },
            "version": 3,
            "schema": "playgta6-stage-reflection"
        })";
        re_idx.clear();
        error.clear();
        CHECK(parse_stage_reflection_json(reordered_ok, &re_idx, &error));
        CHECK(re_idx.size() == 2);
        CHECK(re_idx.at(0xbeefull).bindings[0].table_byte_offset() == 100u);
        CHECK(re_idx.at(0xcafeull).bindings[0].source == ReflectedSource::Unresolved);
        CHECK(re_idx.at(0xcafeull).bindings[0].unresolved_reason_kind == UnresolvedReasonKind::Other);
        CHECK(re_idx.at(0xcafeull).bindings[0].unresolved_reason() == "esc\"quote");
    }

    // 3. Malformed JSON, depth > 32, bad stage keys, trailing data, and non-object root rejection.
    {
        std::string deep(40, '[');
        deep.append(40, ']');
        const char* bad_inputs[] = {
            "",
            "   ",
            "[]",
            "123",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{}} trailing)",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x0":{"stage":"vertex"}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x":{"stage":"vertex"}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0xzzzz":{"stage":"vertex"}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x10000000000000000":{"stage":"vertex"}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","bindings":[{"group":0,"binding":4294967296,"kind":"uniform","source":{"user_sgpr":8,"table_byte_offset":0}}]}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","bindings":[{"group":0,"binding":-1,"kind":"uniform","source":{"user_sgpr":8,"table_byte_offset":0}}]}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","vs_outputs":[{"semantic_reg":256,"location":0},{"semantic_reg":1,"location":1}]}}})",
            R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","extra":"\u12"}}})",
        };
        for (const char* bad : bad_inputs) {
            StageReflectionIndex rejected;
            error.clear();
            CHECK(!parse_stage_reflection_json(bad, &rejected, &error));
            CHECK(!error.empty());
        }
        StageReflectionIndex deep_rej;
        error.clear();
        CHECK(!parse_stage_reflection_json(deep, &deep_rej, &error));
        CHECK(error.find("malformed JSON") != std::string::npos);
    }

    // 4. Interstage location remap with location >= 256 (bitset overflow path) and dedup.
    {
        StageReflection vs, ps;
        vs.stage = ReflectedStage::Vertex;
        ps.stage = ReflectedStage::Fragment;
        vs.vs_outputs = {{1, 300, 0xf, true}, {2, 5, 0xf, true}};
        ps.ps_inputs = {{1, 301, 0xf, true}, {1, 301, 0xf, true}, {2, 302, 0xf, true}};
        const auto remaps = compute_interstage_location_remaps(vs, ps);
        CHECK(remaps.size() == 2);
        if (remaps.size() == 2) {
            CHECK(remaps[0].ps_location == 301 && remaps[0].vs_location == 300);
            CHECK(remaps[1].ps_location == 302 && remaps[1].vs_location == 5);
        }
    }
}

void test_fssm_positional_vertex_inputs() {
    const char* doc = R"({
      "schema": "playgta6-stage-reflection",
      "version": 1,
      "stages": {
        "0xf550": {
          "stage": "vertex",
          "vertex_inputs": [
            {"location": 0, "vb_slot": 0, "byte_offset": 0, "components": 4, "component_type": "f32", "positional": true},
            {"location": 1, "vb_slot": 0, "byte_offset": 4, "components": 4, "component_type": "f32", "positional": true},
            {"location": 2, "vb_slot": 0, "byte_offset": 8, "components": 2, "component_type": "f32", "positional": true},
            {"location": 3, "vb_slot": 0, "byte_offset": 16, "components": 1, "component_type": "u32", "positional": true}
          ],
          "bindings": []
        }
      }
    })";

    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(error.empty());
    CHECK(index.contains(0xf550ull));
    const StageReflection& vs = index.at(0xf550ull);
    CHECK(vs.vertex_inputs.size() == 4);
    for (const ReflectedVertexInput& v : vs.vertex_inputs) {
        CHECK(v.positional);
    }

    // Actual PSO layout has float4 POSITION @0 (16B) in slot 0, unorm8x4 COLOR0 @16 (4B) in slot 0,
    // and float2 TEXCOORD0 @0 (8B) in slot 1 (multi-VB + different offsets than placeholder byte_offset!).
    // Element 3 is absent -> must produce a constant default without failing the join.
    std::vector<pso::D3D12InputElementDesc> layout(3);
    layout[0].SemanticName = "POSITION";
    layout[0].Format = pso::DxgiFormat::R32G32B32A32_FLOAT;
    layout[0].InputSlot = 0;
    layout[0].AlignedByteOffset = 0;
    layout[1].SemanticName = "COLOR";
    layout[1].Format = pso::DxgiFormat::R8G8B8A8_UNORM;
    layout[1].InputSlot = 0;
    layout[1].AlignedByteOffset = 16;
    layout[2].SemanticName = "TEXCOORD";
    layout[2].Format = pso::DxgiFormat::R32G32_FLOAT;
    layout[2].InputSlot = 1;
    layout[2].AlignedByteOffset = 0;

    std::vector<pso::VertexInputFetch> fetches;
    std::string report;
    JoinStats stats;
    CHECK(join_vertex_inputs(vs, layout.data(), static_cast<uint32_t>(layout.size()), &fetches, &report, &stats));
    CHECK(report.empty());
    CHECK(fetches.size() == 4);
    CHECK(stats.vertex_inputs_defaulted == 1);
    if (fetches.size() == 4) {
        CHECK(!fetches[0].constant_default && fetches[0].location == 0 && fetches[0].slot == 0 &&
              fetches[0].offset == 0 && fetches[0].format == pso::WgpuVertexFormat::Float32x4);
        CHECK(!fetches[1].constant_default && fetches[1].location == 1 && fetches[1].slot == 0 &&
              fetches[1].offset == 16 && fetches[1].format == pso::WgpuVertexFormat::Unorm8x4);
        CHECK(!fetches[2].constant_default && fetches[2].location == 2 && fetches[2].slot == 1 &&
              fetches[2].offset == 0 && fetches[2].format == pso::WgpuVertexFormat::Float32x2);
        CHECK(fetches[3].constant_default && fetches[3].location == 3 &&
              fetches[3].format == pso::WgpuVertexFormat::Uint32);
    }

    // Unsupported element at index 0 must NOT shift positional indices for index 1!
    std::vector<pso::D3D12InputElementDesc> skipped_el(2);
    skipped_el[0].SemanticName = "TEXCOORD";
    skipped_el[0].Format = pso::DxgiFormat::R11G11B10_FLOAT;  // unsupported vertex format
    skipped_el[0].InputSlot = 0;
    skipped_el[0].AlignedByteOffset = 0;
    skipped_el[1].SemanticName = "COLOR";
    skipped_el[1].Format = pso::DxgiFormat::R8G8B8A8_UNORM;
    skipped_el[1].InputSlot = 0;
    skipped_el[1].AlignedByteOffset = 4;

    StageReflection vs_two;
    vs_two.stage = ReflectedStage::Vertex;
    vs_two.vertex_inputs = {
        {0, 0, 0, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined, true},
        {1, 0, 4, 4, ReflectedComponentType::F32, pso::WgpuVertexFormat::Undefined, true},
    };
    fetches.clear();
    report.clear();
    stats = {};
    CHECK(join_vertex_inputs(vs_two, skipped_el.data(), static_cast<uint32_t>(skipped_el.size()), &fetches, &report,
                             &stats));
    CHECK(fetches.size() == 2 && stats.vertex_inputs_defaulted == 1);
    if (fetches.size() == 2) {
        CHECK(fetches[0].constant_default && fetches[0].location == 0);
        CHECK(!fetches[1].constant_default && fetches[1].location == 1 && fetches[1].offset == 4 &&
              fetches[1].format == pso::WgpuVertexFormat::Unorm8x4);
    }
}

// PR #2565 (#663, #651, #482): sanitized per-binding unresolved reason strings, preservation across
// input buffer lifetime, malformed/escaped JSON hardening, JoinStats::unresolved_by_reason, and
// StageReflectionIndex unresolved summaries.
void test_unresolved_reason_preservation_and_tracking() {
    struct CanonicalCase {
        const char* tag;
        UnresolvedReasonKind kind;
    };
    const CanonicalCase canonical[] = {
        {"unwritten_sgpr", UnresolvedReasonKind::UnwrittenSgpr},
        {"unknown_origin", UnresolvedReasonKind::UnknownOrigin},
        {"system_or_unmapped_sgpr", UnresolvedReasonKind::SystemOrUnmappedSgpr},
        {"unsupported_salu_op", UnresolvedReasonKind::UnsupportedSaluOp},
        {"vgpr_spill_untracked", UnresolvedReasonKind::VgprSpillUntracked},
        {"dynamic_offset_unbounded", UnresolvedReasonKind::DynamicOffsetUnbounded},
        {"loaded_from_unknown_ptr", UnresolvedReasonKind::LoadedFromUnknownPtr},
        {"cfg_join_conflict", UnresolvedReasonKind::CfgJoinConflict},
        {"partial_descriptor_overwrite", UnresolvedReasonKind::PartialDescriptorOverwrite},
        {"shader_call_clobber", UnresolvedReasonKind::ShaderCallClobber},
        {"descriptor_loaded_from_cbv_or_buffer", UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer},
    };

    // 1. Parse all 11 canonical PR #2565 tags, legacy boolean true, custom strings, and escaped
    //    strings from a temporary buffer that is immediately overwritten to verify owned interning.
    StageReflectionIndex idx;
    std::string error;
    {
        std::string doc = R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)";
        doc += R"("0x0000000000002565":{"stage":"fragment","bindings":[)";
        uint32_t bnum = 0;
        for (const CanonicalCase& c : canonical) {
            if (bnum != 0) doc += ',';
            doc += R"({"group":0,"binding":)" + std::to_string(bnum) +
                   R"(,"kind":"texture","view_dimension":"2d","sample_type":"unfilterable-float","source":{"unresolved":")" +
                   c.tag + R"("}})";
            ++bnum;
        }
        // Legacy boolean true
        doc += R"(,{"group":0,"binding":)" + std::to_string(bnum++) +
               R"(,"kind":"sampler","source":{"unresolved":true}})";
        // Custom tag + escaped JSON string + repeated custom tag (dedup)
        doc += R"(,{"group":0,"binding":)" + std::to_string(bnum++) +
               R"(,"kind":"uniform","min_binding_size_bytes":32,"source":{"unresolved":"custom_tag_2565"}})";
        doc += R"(,{"group":0,"binding":)" + std::to_string(bnum++) +
               R"(,"kind":"read_only_storage","source":{"unresolved":"esc\"q\\b\/s\ttab"}})";
        doc += R"(,{"group":0,"binding":)" + std::to_string(bnum++) +
               R"(,"kind":"comparison_sampler","source":{"unresolved":"custom_tag_2565"}})";
        // Overlong custom tag (> kMaxUnresolvedReasonBytes): safely clamped
        const std::string long_tag(kMaxUnresolvedReasonBytes + 40, 'x');
        doc += R"(,{"group":0,"binding":)" + std::to_string(bnum++) +
               R"(,"kind":"texture","source":{"unresolved":")" + long_tag + R"("}})";
        doc += R"(]},)";
        // Second stage with zero unresolved bindings + third stage with 1 unresolved binding
        doc += R"("0x0000000000002566":{"stage":"vertex","bindings":[)";
        doc += R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"root_constants":true}}]},)";
        doc += R"("0x0000000000002567":{"stage":"compute","bindings":[)";
        doc += R"({"group":0,"binding":0,"kind":"texture","source":{"unresolved":"shader_call_clobber"}}]})";
        doc += R"(}})";

        CHECK(parse_stage_reflection_json(doc, &idx, &error));
        CHECK(error.empty());
        // Overwrite and destroy the input JSON buffer to prove zero dangling string_views.
        std::fill(doc.begin(), doc.end(), 'Z');
    }

    CHECK(idx.size() == 3);
    const StageReflection& ps = idx.at(0x2565ull);
    CHECK(ps.bindings.size() == 16);
    if (ps.bindings.size() == 16) {
        for (size_t i = 0; i < 11; ++i) {
            const ReflectedBinding& b = ps.bindings[i];
            CHECK(b.source == ReflectedSource::Unresolved);
            CHECK(b.sample_type == GpuTextureSampleType::UnfilterableFloat);
            CHECK(b.unresolved_reason_kind == canonical[i].kind);
            CHECK(b.unresolved_reason() == canonical[i].tag);
            CHECK(std::string_view(unresolved_reason_kind_name(b.unresolved_reason_kind)) == canonical[i].tag);
            CHECK(b.unresolved_reason_id() == static_cast<uint16_t>(canonical[i].kind));
        }
        // Legacy boolean true
        CHECK(ps.bindings[11].source == ReflectedSource::Unresolved);
        CHECK(ps.bindings[11].unresolved_reason_kind == UnresolvedReasonKind::Unspecified);
        CHECK(ps.bindings[11].unresolved_reason_id() == 0);
        CHECK(ps.bindings[11].unresolved_reason().empty());
        // Custom & escaped tags
        CHECK(ps.bindings[12].unresolved_reason_kind == UnresolvedReasonKind::Other);
        CHECK(ps.bindings[12].unresolved_reason() == "custom_tag_2565");
        CHECK(ps.bindings[13].unresolved_reason_kind == UnresolvedReasonKind::Other);
        CHECK(ps.bindings[13].unresolved_reason() == "esc\"q\\b/s\ttab");
        // Deduplicated custom tag ID
        CHECK(ps.bindings[14].unresolved_reason_kind == UnresolvedReasonKind::Other);
        CHECK(ps.bindings[14].unresolved_reason_id() == ps.bindings[12].unresolved_reason_id());
        // Clamped overlong custom tag
        CHECK(ps.bindings[15].unresolved_reason_kind == UnresolvedReasonKind::Other);
        CHECK(ps.bindings[15].unresolved_reason().size() == kMaxUnresolvedReasonBytes);
        CHECK(ps.bindings[15].unresolved_reason() == std::string(kMaxUnresolvedReasonBytes, 'x'));
    }

    // 2. StageReflectionIndex summary helper matches parsed bindings exactly.
    const UnresolvedReasonSummary summary = summarize_unresolved_reasons(idx);
    CHECK(summary.total_unresolved_bindings == 17);
    CHECK(summary.stages_with_unresolved == 2);
    CHECK(summary.by_reason[static_cast<size_t>(UnresolvedReasonKind::Unspecified)] == 1);
    CHECK(summary.by_reason[static_cast<size_t>(UnresolvedReasonKind::ShaderCallClobber)] == 2);
    CHECK(summary.by_reason[static_cast<size_t>(UnresolvedReasonKind::CfgJoinConflict)] == 1);
    CHECK(summary.by_reason[static_cast<size_t>(UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer)] == 1);
    CHECK(summary.by_reason[static_cast<size_t>(UnresolvedReasonKind::Other)] == 4);
    uint64_t summary_sum = 0;
    for (uint64_t c : summary.by_reason) summary_sum += c;
    CHECK(summary_sum == summary.total_unresolved_bindings);

    // 3. JoinStats::unresolved_by_reason on single-stage join.
    const d3d::RootSignatureDesc rs = ui_root_signature();
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, &stats));
    CHECK(report.empty() && stats.unresolved_bindings == 16);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::Unspecified)] == 1);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::ShaderCallClobber)] == 1);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer)] == 1);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::Other)] == 4);
    uint64_t join_sum = 0;
    for (uint64_t c : stats.unresolved_by_reason) join_sum += c;
    CHECK(join_sum == stats.unresolved_bindings);

    // 4. Multi-stage merging of unresolved reasons:
    //    - binding 0: VS Unspecified + PS ShaderCallClobber -> ShaderCallClobber (counted once)
    //    - binding 1: VS UnwrittenSgpr + PS DescriptorLoadedFromCbvOrBuffer -> DescriptorLoadedFromCbvOrBuffer
    //    - binding 2: VS resolved table + PS CfgJoinConflict -> resolved (0 unresolved)
    StageReflection vs_m, ps_m;
    vs_m.stage = ReflectedStage::Vertex;
    ps_m.stage = ReflectedStage::Fragment;
    {
        ReflectedBinding v0, p0;
        v0.group = p0.group = 0;
        v0.binding = p0.binding = 0;
        v0.kind = p0.kind = ReflectedBindingKind::Uniform;
        v0.source = p0.source = ReflectedSource::Unresolved;
        v0.unresolved_reason_kind = UnresolvedReasonKind::Unspecified;
        p0.set_unresolved_reason("shader_call_clobber");

        ReflectedBinding v1, p1;
        v1.group = p1.group = 0;
        v1.binding = p1.binding = 1;
        v1.kind = p1.kind = ReflectedBindingKind::Texture;
        v1.source = p1.source = ReflectedSource::Unresolved;
        v1.set_unresolved_reason("unwritten_sgpr");
        p1.set_unresolved_reason("descriptor_loaded_from_cbv_or_buffer");

        ReflectedBinding v2, p2;
        v2.group = p2.group = 0;
        v2.binding = p2.binding = 2;
        v2.kind = p2.kind = ReflectedBindingKind::Uniform;
        v2.source = ReflectedSource::Table;
        v2.set_user_sgpr(8);
        v2.set_table_byte_offset(32);
        p2.source = ReflectedSource::Unresolved;
        p2.set_unresolved_reason("cfg_join_conflict");

        vs_m.bindings = {v0, v1, v2};
        ps_m.bindings = {p0, p1, p2};
    }
    stats = {};
    report.clear();
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &vs_m}, {GpuShaderStageBits::Fragment, &ps_m}},
                               &layout, &report, &stats));
    CHECK(report.empty() && stats.unresolved_bindings == 2);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::Unspecified)] == 0);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::UnwrittenSgpr)] == 0);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::CfgJoinConflict)] == 0);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::ShaderCallClobber)] == 1);
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer)] == 1);

    // 5. Writable unresolved with reason string: rejected in join_pipeline_layout with reason in report,
    //    and stats->unresolved_by_reason remains untouched.
    {
        StageReflection bad_w;
        ReflectedBinding wb;
        wb.group = 0;
        wb.binding = 0;
        wb.kind = ReflectedBindingKind::Storage;
        wb.source = ReflectedSource::Unresolved;
        wb.set_unresolved_reason("shader_call_clobber");
        bad_w.bindings = {wb};
        JoinStats fail_stats;
        bridge::PipelineLayoutDesc untouched;
        report.clear();
        CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad_w}}, &untouched, &report,
                                    &fail_stats));
        CHECK(report.find("<- unresolved (shader_call_clobber)") != std::string::npos);
        CHECK(fail_stats.unresolved_bindings == 0);
        for (uint64_t c : fail_stats.unresolved_by_reason) {
            CHECK(c == 0);
        }
    }

    // 6. Reject malformed JSON strings, false/empty/non-string unresolved values, writable string
    //    reasons, duplicate unresolved keys, and mixed source combinations.
    const char* bad_docs[] = {
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":false}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":""}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":null}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":42}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":{}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"storage","source":{"unresolved":"shader_call_clobber"}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"storage_texture","storage_format":18,"source":{"unresolved":"cfg_join_conflict"}}]}}})",
        // Unterminated string
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":"unterminated}}}]}}})",
        // Invalid escape sequence (\x)
        "{\"schema\":\"playgta6-stage-reflection\",\"version\":3,\"stages\":{\"0x1\":{\"stage\":\"fragment\",\"bindings\":[{\"group\":0,\"binding\":0,\"kind\":\"texture\",\"source\":{\"unresolved\":\"bad\\xescape\"}}]}}}",
        // Unescaped control character (raw newline) inside string
        "{\"schema\":\"playgta6-stage-reflection\",\"version\":3,\"stages\":{\"0x1\":{\"stage\":\"fragment\",\"bindings\":[{\"group\":0,\"binding\":0,\"kind\":\"texture\",\"source\":{\"unresolved\":\"raw\nnewline\"}}]}}}",
        // Non-hex \uXXXX escape
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":"\uZZZZ"}}]}}})",
        // Duplicate unresolved key
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"unresolved":"shader_call_clobber","unresolved":"cfg_join_conflict"}}]}}})",
        // Mixed unresolved with higher-priority source keys
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"sampler","source":{"inline_sampler":{"sdwords":[146,15728640,139460608,0]},"unresolved":"shader_call_clobber"}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"resource_heap":{"base_user_sgpr":11,"stride":32,"index":{"user_sgpr":9,"shift":5}},"unresolved":"cfg_join_conflict"}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":3,"binding":16,"kind":"read_only_storage","source":{"rt_arena":true,"unresolved":"shader_call_clobber"}}]}}})",
        // Mixed root_constants + root_descriptor / table_byte_offset
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"root_constants":true,"root_descriptor":true}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"root_constants":true,"table_byte_offset":0}}]}}})",
    };
    for (const char* bad_doc : bad_docs) {
        StageReflectionIndex rejected;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &rejected, &error));
        CHECK(!error.empty());
    }
}

// PR #2638 (#663, #2419): optional "index_offset": {"user_sgpr": U, "stride": S} inside
// cbv_indexed_*_heap and lane_indexed_*_heap.window_base for root-constant-indexed 336-byte CBV
// struct-array bindings.
void test_cbv_root_index_offset() {
    // 1. Parse valid index_offset across cbv_indexed_resource_heap (Table + RootDescriptor),
    // cbv_indexed_sampler_heap (RootConstants), lane_indexed_resource_heap.window_base, and
    // lane_indexed_sampler_heap.window_base, plus backward-compatible omitted index_offset.
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x000000000000b601": {
      "stage": "compute",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "storage",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 4, "table_byte_offset": 672},
             "byte_offset": 48, "shift": 5, "stride": 32,
             "index_offset": {"user_sgpr": 8, "stride": 336}}}},
        {"group": 0, "binding": 1, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 5, "root_descriptor": true},
             "byte_offset": 16, "shift": 5, "bit_offset": 8, "mask": 65535,
             "index_offset": {"user_sgpr": 9, "stride": 336}}}},
        {"group": 0, "binding": 2, "kind": "sampler",
         "source": {"cbv_indexed_sampler_heap": {
             "cbv": {"user_sgpr": 7, "root_constants": true},
             "byte_offset": 0, "shift": 4,
             "index_offset": {"user_sgpr": 10, "stride": 8}}}},
        {"group": 0, "binding": 3, "kind": "texture",
         "source": {"lane_indexed_resource_heap": {
             "max_count": 4, "shift": 5, "stride": 32,
             "window_base": {
                 "cbv": {"user_sgpr": 4, "table_byte_offset": 672},
                 "byte_offset": 52, "bit_offset": 0, "mask": 255,
                 "index_offset": {"user_sgpr": 8, "stride": 336}}}}},
        {"group": 0, "binding": 4, "kind": "sampler",
         "source": {"lane_indexed_sampler_heap": {
             "max_count": 2, "shift": 4,
             "window_base": {
                 "cbv": {"user_sgpr": 5, "root_descriptor": true},
                 "byte_offset": 20,
                 "index_offset": {"user_sgpr": 9, "stride": 16}}}}},
        {"group": 0, "binding": 5, "kind": "texture",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 5, "root_descriptor": true},
             "byte_offset": 8, "shift": 5}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(error.empty());
    const StageReflection& cs = index.at(0xb601);
    CHECK(cs.bindings.size() == 6);
    CHECK(cs.bindings[0].source == ReflectedSource::CbvIndexedResourceHeap &&
          cs.bindings[0].cbv() == ReflectedCbv::Table && cs.bindings[0].table_byte_offset() == 672 &&
          cs.bindings[0].cb_byte_offset() == 48 && cs.bindings[0].cb_index_user_sgpr() == 8 &&
          cs.bindings[0].cb_index_stride() == 336);
    CHECK(cs.bindings[1].source == ReflectedSource::CbvIndexedResourceHeap &&
          cs.bindings[1].cbv() == ReflectedCbv::RootDescriptor && cs.bindings[1].cb_byte_offset() == 16 &&
          cs.bindings[1].cb_bit_offset() == 8 && cs.bindings[1].cb_mask() == 65535u &&
          cs.bindings[1].cb_index_user_sgpr() == 9 && cs.bindings[1].cb_index_stride() == 336);
    CHECK(cs.bindings[2].source == ReflectedSource::CbvIndexedSamplerHeap &&
          cs.bindings[2].cbv() == ReflectedCbv::RootConstants && cs.bindings[2].cb_byte_offset() == 0 &&
          cs.bindings[2].cb_index_user_sgpr() == 10 && cs.bindings[2].cb_index_stride() == 8);
    CHECK(cs.bindings[3].source == ReflectedSource::LaneIndexedResourceHeap &&
          cs.bindings[3].lane_has_window_base() && cs.bindings[3].lane_max_count() == 4 &&
          cs.bindings[3].cb_byte_offset() == 52 && cs.bindings[3].cb_index_user_sgpr() == 8 &&
          cs.bindings[3].cb_index_stride() == 336);
    CHECK(cs.bindings[4].source == ReflectedSource::LaneIndexedSamplerHeap &&
          cs.bindings[4].lane_has_window_base() && cs.bindings[4].lane_max_count() == 2 &&
          cs.bindings[4].cb_byte_offset() == 20 && cs.bindings[4].cb_index_user_sgpr() == 9 &&
          cs.bindings[4].cb_index_stride() == 16);
    // Omitted index_offset preserves zero defaults.
    CHECK(cs.bindings[5].cb_index_user_sgpr() == 0 && cs.bindings[5].cb_index_stride() == 0);

    // 2. Reject invalid index_offset on both cbv_indexed_*_heap and lane_indexed_*_heap.window_base.
    const char* bad_cbv_sources[] = {
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":8,"stride":0}}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":8,"stride":338}}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":8,"stride":2}}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"stride":336}}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":8}}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":null}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":336}})",
        R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":"8","stride":336}}})",
        R"({"cbv_indexed_sampler_heap":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"shift":4,"index_offset":{"user_sgpr":8,"stride":6}}})",
        R"({"lane_indexed_resource_heap":{"max_count":4,"shift":5,"window_base":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"index_offset":{"user_sgpr":8,"stride":0}}}})",
        R"({"lane_indexed_resource_heap":{"max_count":4,"shift":5,"window_base":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"index_offset":{"user_sgpr":8,"stride":10}}}})",
        R"({"lane_indexed_sampler_heap":{"max_count":4,"shift":4,"window_base":{"cbv":{"user_sgpr":4,"root_descriptor":true},"byte_offset":0,"index_offset":{"stride":336}}}})",
    };
    for (const char* src : bad_cbv_sources) {
        const std::string bad_doc =
            std::string(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":)") +
            src + "}]}}}";
        StageReflectionIndex rejected;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &rejected, &error));
        CHECK(!error.empty());
    }

    // 3. Join against a compute root signature (base s4):
    //   p0: DescriptorTable at s4 (1 dword) -> CBV table
    //   p1: Root Cbv at s5..s6 (2 dwords)
    //   p2: Constants32Bit (8 dwords) at s7..s14 (dword 0=s7, 1=s8, 2=s9, 3=s10, ...)
    //   implicit s15 = ResourceDescriptorHeap (0x400), s16 = SamplerDescriptorHeap (0x800)
    d3d::RootSignatureDesc rs;
    rs.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
               d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
    {
        d3d::RootParameterDesc p0;
        p0.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r;
        r.range_type = d3d::DescriptorRangeType::Cbv;
        r.num_descriptors = 32;
        p0.ranges.push_back(r);
        rs.parameters.push_back(p0);

        d3d::RootParameterDesc p1;
        p1.parameter_type = d3d::RootParameterType::Cbv;
        p1.shader_register = 0;
        p1.register_space = 1;
        rs.parameters.push_back(p1);

        d3d::RootParameterDesc p2;
        p2.parameter_type = d3d::RootParameterType::Constants32Bit;
        p2.shader_register = 1;
        p2.register_space = 1;
        p2.num_32bit_values = 8;
        rs.parameters.push_back(p2);
    }

    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinOptions opts;
    opts.binding_arrays = true;
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &cs}}, &layout, &report, nullptr, opts));
    CHECK(report.empty());

    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    CHECK(b0 != nullptr && b0->join.heap == d3d::HeapAccess::Resource &&
          b0->join.heap_index_source == d3d::HeapIndexSource::CbTable && b0->join.heap_index_parameter == 0 &&
          b0->join.cb_table_slot == 21 && b0->join.cb_byte_offset == 48 && b0->join.cb_index_parameter == 2 &&
          b0->join.cb_index_dword == 1 && b0->join.cb_index_stride == 336);
    const bridge::LayoutBinding* b1 = find(layout, 0, 1);
    CHECK(b1 != nullptr && b1->join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor &&
          b1->join.heap_index_parameter == 1 && b1->join.cb_byte_offset == 16 && b1->join.cb_index_parameter == 2 &&
          b1->join.cb_index_dword == 2 && b1->join.cb_index_stride == 336);
    const bridge::LayoutBinding* b2 = find(layout, 0, 2);
    CHECK(b2 != nullptr && b2->join.heap == d3d::HeapAccess::Sampler &&
          b2->join.heap_index_source == d3d::HeapIndexSource::CbRootConstants && b2->join.heap_index_parameter == 2 &&
          b2->join.cb_byte_offset == 0 && b2->join.cb_index_parameter == 2 && b2->join.cb_index_dword == 3 &&
          b2->join.cb_index_stride == 8);
    const bridge::LayoutBinding* b3 = find(layout, 0, 3);
    CHECK(b3 != nullptr && b3->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
          b3->join.cb_table_slot == 21 && b3->join.cb_byte_offset == 52 && b3->join.cb_index_parameter == 2 &&
          b3->join.cb_index_dword == 1 && b3->join.cb_index_stride == 336 && b3->join.array_size == 4);
    const bridge::LayoutBinding* b4 = find(layout, 0, 4);
    CHECK(b4 != nullptr && b4->join.heap == d3d::HeapAccess::Sampler &&
          b4->join.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor && b4->join.cb_byte_offset == 20 &&
          b4->join.cb_index_parameter == 2 && b4->join.cb_index_dword == 2 && b4->join.cb_index_stride == 16 &&
          b4->join.array_size == 2);
    const bridge::LayoutBinding* b5 = find(layout, 0, 5);
    CHECK(b5 != nullptr && b5->join.cb_index_parameter == d3d::kNoIndex && b5->join.cb_index_dword == 0 &&
          b5->join.cb_index_stride == 0);

    // 4. Implicit SM 6.6 resource heap CBV (s15) with index_offset also joins cleanly.
    {
        StageReflection imp;
        imp.stage = ReflectedStage::Compute;
        ReflectedBinding rb = cs.bindings[0];
        rb.set_user_sgpr(15);  // implicit s_res
        imp.bindings.push_back(rb);
        bridge::PipelineLayoutDesc imp_layout;
        std::string imp_report;
        JoinStats imp_stats;
        CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &imp}}, &imp_layout, &imp_report,
                                   &imp_stats));
        const bridge::LayoutBinding* ib = find(imp_layout, 0, 0);
        CHECK(ib != nullptr && ib->join.heap_index_source == d3d::HeapIndexSource::CbTable &&
              ib->join.heap_index_parameter == d3d::kNoIndex && ib->join.cb_table_slot == 21 &&
              ib->join.cb_index_parameter == 2 && ib->join.cb_index_dword == 1 && ib->join.cb_index_stride == 336 &&
              imp_stats.implicit_heap_bindings == 1);
    }

    // 5. Reject join when index_offset user_sgpr is not inside root constants, and verify
    // binding_key includes the index_offset expression.
    {
        StageReflection bad_sgpr;
        bad_sgpr.stage = ReflectedStage::Compute;
        ReflectedBinding rb = cs.bindings[0];
        rb.set_cb_index_user_sgpr(5);  // root CBV, not root constants
        bad_sgpr.bindings.push_back(rb);
        bridge::PipelineLayoutDesc unused;
        std::string bad_report;
        CHECK(!join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &bad_sgpr}}, &unused, &bad_report));
        CHECK(bad_report.find("[48 + s5 * 336]") != std::string::npos);
        CHECK(bad_report.find("index_offset s5 is not inside a root-constants parameter") != std::string::npos);
    }

    // 6. Multi-stage join: two stages sharing @group(0) @binding(0) with different index_offset
    // must be rejected (no collision!), whereas identical index_offset merges cleanly.
    {
        d3d::RootSignatureDesc grs = rs;  // graphics base s8: p0=s8, p1=s9..s10, p2=s11..s18
        StageReflection vs;
        vs.stage = ReflectedStage::Vertex;
        ReflectedBinding vb = cs.bindings[0];
        vb.set_user_sgpr(8);
        vb.set_cb_index_user_sgpr(12);  // p2 dword 1
        vs.bindings.push_back(vb);

        StageReflection ps_diff;
        ps_diff.stage = ReflectedStage::Fragment;
        ReflectedBinding pb = vb;
        pb.set_cb_index_stride(352);  // different stride
        ps_diff.bindings.push_back(pb);

        bridge::PipelineLayoutDesc unused;
        std::string diff_report;
        CHECK(!join_pipeline_layout(
            grs, false, {{GpuShaderStageBits::Vertex, &vs}, {GpuShaderStageBits::Fragment, &ps_diff}}, &unused,
            &diff_report));
        CHECK(diff_report.find("disagree on this binding") != std::string::npos);
        CHECK(diff_report.find("[48 + s12 * 352]") != std::string::npos);

        StageReflection ps_same = ps_diff;
        ps_same.bindings[0].set_cb_index_stride(336);
        bridge::PipelineLayoutDesc merged;
        std::string merged_report;
        CHECK(join_pipeline_layout(
            grs, false, {{GpuShaderStageBits::Vertex, &vs}, {GpuShaderStageBits::Fragment, &ps_same}}, &merged,
            &merged_report));
        const bridge::LayoutBinding* mb = find(merged, 0, 0);
        CHECK(mb != nullptr && mb->join.cb_index_stride == 336 &&
              mb->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));
    }

    // 7. End-to-end runtime resolution with stride = 336 and root-constant indices 0, 1, 2,
    // plus OOB index, u32::MAX overflow guard, unbound root constants, and lane_indexed window_base!
    struct TestCbMemory final : d3d::DescriptorSlotSource {
        std::map<uint64_t, uint32_t> dwords;
        bool reads(const d3d::DescriptorHeap&) const noexcept override { return false; }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
            return {};
        }
        bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
        bool snapshot(const d3d::DescriptorHeap&, uint32_t, uint32_t, std::vector<uint8_t>*) const override {
            return false;
        }
        bool read_gpu_memory(uint64_t gpu_va, void* dst, size_t size) const override {
            if (size != 4) return false;
            const auto it = dwords.find(gpu_va);
            if (it == dwords.end()) return false;
            std::memcpy(dst, &it->second, 4);
            return true;
        }
    };
    auto test_va_resolver = [](void*, uint64_t va, d3d::GpuVaResolution* out) -> bool {
        if (va == 0) return false;
        out->resource_id = static_cast<uint32_t>(va >> 16);
        out->offset = va & 0xffffu;
        out->resource_size = 0x10000u;
        return true;
    };

    d3d::RootSignature built_rs;
    CHECK(d3d::RootSignature::build(rs, &built_rs).ok());

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* res_heap = nullptr;
    d3d::DescriptorHeap* smp_heap = nullptr;
    CHECK(reg.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 128, true, 0}, &res_heap) == d3d::Status::Ok);
    CHECK(reg.create_heap({d3d::DescriptorHeapType::Sampler, 32, true, 0}, &smp_heap) == d3d::Status::Ok);

    // Populate UAV descriptors in the resource heap at slots 10, 20, 30 (representing distinct b6 buffers)
    // and SRV texture descriptors at slots 40..47 (for lane_indexed window_base tests).
    for (uint32_t idx = 0; idx < 3; ++idx) {
        d3d::ViewDesc uav;
        uav.dimension = d3d::ViewDimension::Buffer;
        uav.first_element = 0;
        uav.num_elements = 256;
        uav.structure_byte_stride = 4;
        const uint32_t heap_slot = (idx + 1u) * 10u;  // slots 10, 20, 30
        const uint32_t res_id = 500u + idx;           // resource ids 500, 501, 502
        CHECK(reg.create_unordered_access_view(res_id, 0, &uav, res_heap->cpu_handle(heap_slot)) == d3d::Status::Ok);
    }
    for (uint32_t s = 40; s < 48; ++s) {
        d3d::ViewDesc srv;
        srv.format = 28;
        srv.dimension = d3d::ViewDimension::Texture2D;
        CHECK(reg.create_shader_resource_view(800u + s, &srv, res_heap->cpu_handle(s)) == d3d::Status::Ok);
    }
    // Table CBV at slot 60 + 21 = 81: base 0x10000, size = 1024 bytes (256-byte aligned;
    // covers idx 0, 1, 2 since 48 + 2*336 + 4 = 724 <= 1024; idx 3 -> 48 + 3*336 + 4 = 1060 > 1024 OOB).
    constexpr uint64_t kTableCbvVa = 0x10000ull;
    constexpr uint32_t kTableCbvSize = 1024u;
    d3d::ConstantBufferViewDesc cbv_desc{kTableCbvVa, kTableCbvSize};
    CHECK(reg.create_constant_buffer_view(&cbv_desc, res_heap->cpu_handle(60 + 21)) == d3d::Status::Ok);

    TestCbMemory mem;
    // b0 reads at byte_offset 48 + idx * 336:
    mem.dwords[kTableCbvVa + 48u + 0u * 336u] = 10u;  // idx 0 -> heap slot 10 -> res 500
    mem.dwords[kTableCbvVa + 48u + 1u * 336u] = 20u;  // idx 1 -> heap slot 20 -> res 501
    mem.dwords[kTableCbvVa + 48u + 2u * 336u] = 30u;  // idx 2 -> heap slot 30 -> res 502
    // Even if memory exists at idx 3, the CBV size (1008 bytes) MUST bounds-check it out!
    mem.dwords[kTableCbvVa + 48u + 3u * 336u] = 10u;
    // b3 (lane_indexed window_base) reads at byte_offset 52 + idx * 336:
    mem.dwords[kTableCbvVa + 52u + 0u * 336u] = 40u;  // idx 0 -> window slots 40..43
    mem.dwords[kTableCbvVa + 52u + 1u * 336u] = 44u;  // idx 1 -> window slots 44..47

    // Expand binding 0 (scalar CbvIndexedResourceHeap) and binding 3 (2 elements of lane_indexed window).
    d3d::ShaderBinding lane0 = b3->join;
    lane0.binding = 30;
    lane0.array_index = 0;
    d3d::ShaderBinding lane1 = b3->join;
    lane1.binding = 31;
    lane1.array_index = 1;
    const d3d::ShaderBinding joins[] = {b0->join, lane0, lane1};
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(built_rs, joins, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0);

    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&mem);
    d3d::DescriptorHeap* visible[2] = {res_heap, smp_heap};
    CHECK(st.set_descriptor_heaps(2, visible) == d3d::Status::Ok);
    CHECK(st.set_root_signature(d3d::BindPoint::Compute, &built_rs) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(d3d::BindPoint::Compute, 0, res_heap->gpu_handle(60)) == d3d::Status::Ok);

    // Unbound index_offset root constants -> graceful CB miss (Status::Ok, null bindings, counted).
    {
        const d3d::BindGroupLookup miss =
            cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
        CHECK(miss.status == d3d::Status::Ok && miss.bind_group != nullptr);
        CHECK(miss.bind_group->entries[0].kind == d3d::BindResourceKind::Null);
        CHECK(miss.bind_group->entries[1].kind == d3d::BindResourceKind::Null);
        CHECK(miss.bind_group->entries[2].kind == d3d::BindResourceKind::Null);
        CHECK(cache.cb_index_misses() == 3 && cache.heap_index_misses() == 3);
    }

    // Indices 0, 1, 2 resolve to distinct buffers 500, 501, 502 (and window bases 40..41, 44..45).
    uint32_t rc[8] = {};
    rc[1] = 0;  // s8 -> p2 dword 1 = 0
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g0 =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(g0.status == d3d::Status::Ok && g0.rebuilt && g0.bind_group != nullptr);
    CHECK(g0.bind_group->entries[0].kind == d3d::BindResourceKind::Buffer &&
          g0.bind_group->entries[0].resource_id == 500u);
    CHECK(g0.bind_group->entries[1].kind == d3d::BindResourceKind::TextureView &&
          g0.bind_group->entries[1].resource_id == 840u);
    CHECK(g0.bind_group->entries[2].kind == d3d::BindResourceKind::TextureView &&
          g0.bind_group->entries[2].resource_id == 841u);
    g0.bind_group->gpu_id = 701;

    rc[1] = 1;
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g1 =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(g1.status == d3d::Status::Ok && g1.rebuilt && g1.bind_group != g0.bind_group);
    CHECK(g1.bind_group->entries[0].kind == d3d::BindResourceKind::Buffer &&
          g1.bind_group->entries[0].resource_id == 501u);
    CHECK(g1.bind_group->entries[1].kind == d3d::BindResourceKind::TextureView &&
          g1.bind_group->entries[1].resource_id == 844u);
    CHECK(g1.bind_group->entries[2].kind == d3d::BindResourceKind::TextureView &&
          g1.bind_group->entries[2].resource_id == 845u);
    g1.bind_group->gpu_id = 702;

    rc[1] = 2;
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g2 =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(g2.status == d3d::Status::Ok && g2.rebuilt && g2.bind_group != g1.bind_group);
    CHECK(g2.bind_group->entries[0].kind == d3d::BindResourceKind::Buffer &&
          g2.bind_group->entries[0].resource_id == 502u);

    // Returning to idx = 0 hits cached bind group 701.
    rc[1] = 0;
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g0_again =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(g0_again.status == d3d::Status::Ok && !g0_again.rebuilt && g0_again.bind_group->gpu_id == 701);

    // Out-of-bounds index (idx = 3 -> 48 + 1008 + 4 > 1008) gracefully resolves to null.
    rc[1] = 3;
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup oob =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(oob.status == d3d::Status::Ok && oob.bind_group != nullptr);
    CHECK(oob.bind_group->entries[0].kind == d3d::BindResourceKind::Null);

    // Huge index (0xFFFFFFFFu) uses 64-bit arithmetic, does not wrap to in-bounds, resolves to null.
    rc[1] = 0xFFFFFFFFu;
    CHECK(st.set_root_constants(d3d::BindPoint::Compute, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup huge =
        cache.get_or_build(st, d3d::BindPoint::Compute, plan, 1, test_va_resolver, nullptr);
    CHECK(huge.status == d3d::Status::Ok && huge.bind_group != nullptr);
    CHECK(huge.bind_group->entries[0].kind == d3d::BindResourceKind::Null);
}

// #663, #2419: Byte-stride (`stride: 1`) CBV root-constant index_offset across parsing, joining,
// multi-stage collision checks, and runtime `(rc & ~3u) + byte_offset` evaluation.
void test_cbv_root_index_offset_byte_stride() {
    const char* doc = R"({
  "schema": "playgta6-stage-reflection", "version": 3,
  "stages": {
    "0x000000000000b602": {
      "stage": "fragment",
      "bindings": [
        {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d",
         "source": {"cbv_indexed_resource_heap": {
             "cbv": {"user_sgpr": 8, "table_byte_offset": 64},
             "byte_offset": 16, "shift": 5, "stride": 32,
             "index_offset": {"user_sgpr": 12, "stride": 1}}}},
        {"group": 0, "binding": 1, "kind": "sampler",
         "source": {"cbv_indexed_sampler_heap": {
             "cbv": {"user_sgpr": 9, "root_descriptor": true},
             "byte_offset": 4, "shift": 4,
             "index_offset": {"user_sgpr": 13, "stride": 1}}}},
        {"group": 0, "binding": 2, "kind": "texture", "view_dimension": "2d",
         "source": {"lane_indexed_resource_heap": {
             "max_count": 4, "shift": 5, "stride": 32,
             "window_base": {
                 "cbv": {"user_sgpr": 8, "table_byte_offset": 64},
                 "byte_offset": 20, "bit_offset": 0, "mask": 255,
                 "index_offset": {"user_sgpr": 12, "stride": 1}}}}},
        {"group": 0, "binding": 3, "kind": "sampler",
         "source": {"lane_indexed_sampler_heap": {
             "max_count": 2, "shift": 4,
             "window_base": {
                 "cbv": {"user_sgpr": 9, "root_descriptor": true},
                 "byte_offset": 8,
                 "index_offset": {"user_sgpr": 13, "stride": 1}}}}}
      ]
    }
  }
})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(error.empty());
    const StageReflection& ps = index.at(0xb602);
    CHECK(ps.bindings.size() == 4);
    CHECK(ps.bindings[0].cb_index_user_sgpr() == 12 && ps.bindings[0].cb_index_stride() == 1);
    CHECK(ps.bindings[1].cb_index_user_sgpr() == 13 && ps.bindings[1].cb_index_stride() == 1);
    CHECK(ps.bindings[2].cb_index_user_sgpr() == 12 && ps.bindings[2].cb_index_stride() == 1);
    CHECK(ps.bindings[3].cb_index_user_sgpr() == 13 && ps.bindings[3].cb_index_stride() == 1);

    // Reject invalid strides (0, 2, 3, 5, 6, 7) on cbv_indexed_*_heap and lane_indexed_*_heap.
    for (uint32_t bad_stride : {0u, 2u, 3u, 5u, 6u, 7u}) {
        const std::string bad_cbv =
            std::string(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":8,"root_descriptor":true},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":12,"stride":)") +
            std::to_string(bad_stride) + "}}}]}}}";
        StageReflectionIndex rejected;
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_cbv, &rejected, &error));
        CHECK(!error.empty());

        const std::string bad_lane =
            std::string(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"lane_indexed_resource_heap":{"max_count":4,"shift":5,"window_base":{"cbv":{"user_sgpr":8,"root_descriptor":true},"byte_offset":0,"index_offset":{"user_sgpr":12,"stride":)") +
            std::to_string(bad_stride) + "}}}}]}}}";
        error.clear();
        CHECK(!parse_stage_reflection_json(bad_lane, &rejected, &error));
        CHECK(!error.empty());
    }

    // Graphics root signature (base s8):
    //   p0: DescriptorTable at s8 (1 dword)
    //   p1: Root Cbv at s9..s10 (2 dwords)
    //   p2: Constants32Bit (8 dwords) at s11..s18 (dword 0=s11, 1=s12, 2=s13, ...)
    d3d::RootSignatureDesc rs;
    rs.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
               d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
    {
        d3d::RootParameterDesc p0;
        p0.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r;
        r.range_type = d3d::DescriptorRangeType::Cbv;
        r.num_descriptors = 8;
        p0.ranges.push_back(r);
        rs.parameters.push_back(p0);

        d3d::RootParameterDesc p1;
        p1.parameter_type = d3d::RootParameterType::Cbv;
        p1.shader_register = 0;
        p1.register_space = 1;
        rs.parameters.push_back(p1);

        d3d::RootParameterDesc p2;
        p2.parameter_type = d3d::RootParameterType::Constants32Bit;
        p2.shader_register = 1;
        p2.register_space = 1;
        p2.num_32bit_values = 8;
        rs.parameters.push_back(p2);
    }

    // Join pixel stage with stride=1 cleanly and verify layout join fields.
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinOptions opts;
    opts.binding_arrays = true;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps}}, &layout, &report, nullptr, opts));
    const bridge::LayoutBinding* b0 = find(layout, 0, 0);
    const bridge::LayoutBinding* b1 = find(layout, 0, 1);
    const bridge::LayoutBinding* b2 = find(layout, 0, 2);
    CHECK(b0 != nullptr && b0->join.cb_index_parameter == 2 && b0->join.cb_index_dword == 1 &&
          b0->join.cb_index_stride == 1 && b0->join.cb_byte_offset == 16 && b0->join.cb_table_slot == 2);
    CHECK(b1 != nullptr && b1->join.cb_index_parameter == 2 && b1->join.cb_index_dword == 2 &&
          b1->join.cb_index_stride == 1 && b1->join.cb_byte_offset == 4);
    CHECK(b2 != nullptr && b2->join.cb_index_parameter == 2 && b2->join.cb_index_dword == 1 &&
          b2->join.cb_index_stride == 1 && b2->join.array_size == 4);

    // Programmatically injected invalid stride (3) is rejected by join_cb_dword with diagnostic.
    {
        StageReflection bad_join;
        bad_join.stage = ReflectedStage::Fragment;
        ReflectedBinding rb = ps.bindings[0];
        rb.set_cb_index_stride(3);
        bad_join.bindings.push_back(rb);
        bridge::PipelineLayoutDesc unused;
        std::string bad_report;
        CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad_join}}, &unused, &bad_report));
        CHECK(bad_report.find("must be 1 or dword-aligned") != std::string::npos);
    }

    // Multi-stage collision: stride=4 (VS) vs stride=1 (FS) at the same slot must disagree and format (s12 & ~3).
    {
        StageReflection vs_s4;
        vs_s4.stage = ReflectedStage::Vertex;
        ReflectedBinding vb = ps.bindings[0];
        vb.set_cb_index_stride(4);
        vs_s4.bindings.push_back(vb);

        StageReflection ps_s1;
        ps_s1.stage = ReflectedStage::Fragment;
        ps_s1.bindings.push_back(ps.bindings[0]);

        bridge::PipelineLayoutDesc unused;
        std::string diff_report;
        CHECK(!join_pipeline_layout(
            rs, false, {{GpuShaderStageBits::Vertex, &vs_s4}, {GpuShaderStageBits::Fragment, &ps_s1}}, &unused,
            &diff_report));
        CHECK(diff_report.find("disagree on this binding") != std::string::npos);
        CHECK(diff_report.find("[16 + (s12 & ~3)]") != std::string::npos);

        // Identical stride=1 merges cleanly across VS + FS.
        vs_s4.bindings[0].set_cb_index_stride(1);
        bridge::PipelineLayoutDesc merged;
        std::string merged_report;
        CHECK(join_pipeline_layout(
            rs, false, {{GpuShaderStageBits::Vertex, &vs_s4}, {GpuShaderStageBits::Fragment, &ps_s1}}, &merged,
            &merged_report));
        const bridge::LayoutBinding* mb = find(merged, 0, 0);
        CHECK(mb != nullptr && mb->join.cb_index_stride == 1 &&
              mb->entry.visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));
    }

    // End-to-end runtime evaluation: BindGroupPlan + BindGroupCache evaluates (rc & ~3u) + byte_offset.
    struct ByteStrideCbMemory final : d3d::DescriptorSlotSource {
        std::map<uint64_t, uint32_t> dwords;
        bool reads(const d3d::DescriptorHeap&) const noexcept override { return false; }
        d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
            return {};
        }
        bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
        bool snapshot(const d3d::DescriptorHeap&, uint32_t, uint32_t, std::vector<uint8_t>*) const override {
            return false;
        }
        bool read_gpu_memory(uint64_t gpu_va, void* dst, size_t size) const override {
            if (size != 4) return false;
            const auto it = dwords.find(gpu_va);
            if (it == dwords.end()) return false;
            std::memcpy(dst, &it->second, 4);
            return true;
        }
    };
    auto va_resolver = [](void*, uint64_t va, d3d::GpuVaResolution* out) -> bool {
        if (va == 0) return false;
        out->resource_id = static_cast<uint32_t>(va >> 16);
        out->offset = va & 0xffffu;
        out->resource_size = 0x10000u;
        return true;
    };

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* res_heap = nullptr;
    d3d::DescriptorHeap* smp_heap = nullptr;
    CHECK(reg.create_heap({d3d::DescriptorHeapType::CbvSrvUav, 32, true, 0}, &res_heap) == d3d::Status::Ok);
    CHECK(reg.create_heap({d3d::DescriptorHeapType::Sampler, 8, true, 0}, &smp_heap) == d3d::Status::Ok);

    d3d::RootSignature built_rs;
    CHECK(d3d::RootSignature::build(rs, &built_rs).ok());

    for (uint32_t i = 0; i < 4; ++i) {
        d3d::ViewDesc srv;
        srv.format = 28;
        srv.dimension = d3d::ViewDimension::Texture2D;
        CHECK(reg.create_shader_resource_view(900u + i, &srv, res_heap->cpu_handle(10u + i)) == d3d::Status::Ok);
    }
    constexpr uint64_t kTableCbvVa = 0x300000ull;
    // CBV size is 256-byte aligned (D3D12 rule): 256 bytes.
    d3d::ConstantBufferViewDesc cbv{kTableCbvVa, 256u};
    CHECK(reg.create_constant_buffer_view(&cbv, res_heap->cpu_handle(2)) == d3d::Status::Ok);

    ByteStrideCbMemory mem;
    mem.dwords[kTableCbvVa + 16u + 0u] = 10u;   // rc in 0..3 -> 900
    mem.dwords[kTableCbvVa + 16u + 16u] = 12u;  // rc in 16..19 -> (19 & ~3) = 16 -> 902
    mem.dwords[kTableCbvVa + 16u + 240u] = 10u; // past 256-byte CBV size (16 + 240 + 4 = 260 > 256)

    const d3d::ShaderBinding joins[] = {b0->join};
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(built_rs, joins, d3d::WebGpuStage::Fragment);
    CHECK(plan.unresolved_count() == 0);

    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&mem);
    d3d::DescriptorHeap* visible[2] = {res_heap, smp_heap};
    CHECK(st.set_descriptor_heaps(2, visible) == d3d::Status::Ok);
    CHECK(st.set_root_signature(d3d::BindPoint::Graphics, &built_rs) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(d3d::BindPoint::Graphics, 0, res_heap->gpu_handle(0)) == d3d::Status::Ok);

    uint32_t rc[8] = {};
    rc[1] = 19u;  // s12 -> (19 & ~3) = 16 -> 16 + 16 = 32 -> slot 12 -> res 902
    CHECK(st.set_root_constants(d3d::BindPoint::Graphics, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g =
        cache.get_or_build(st, d3d::BindPoint::Graphics, plan, 1, va_resolver, nullptr);
    CHECK(g.status == d3d::Status::Ok && g.bind_group != nullptr);
    CHECK(g.bind_group->entries[0].kind == d3d::BindResourceKind::TextureView &&
          g.bind_group->entries[0].resource_id == 902u);

    // rc = 3 -> (3 & ~3) = 0 -> 16 + 0 = 16 -> slot 10 -> res 900.
    rc[1] = 3u;
    CHECK(st.set_root_constants(d3d::BindPoint::Graphics, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup g0 =
        cache.get_or_build(st, d3d::BindPoint::Graphics, plan, 1, va_resolver, nullptr);
    CHECK(g0.status == d3d::Status::Ok && g0.bind_group != nullptr);
    CHECK(g0.bind_group->entries[0].kind == d3d::BindResourceKind::TextureView &&
          g0.bind_group->entries[0].resource_id == 900u);

    // Out-of-bounds byte offset (rc = 240 -> 16 + 240 + 4 = 260 > 256) resolves cleanly to Null.
    rc[1] = 240u;
    CHECK(st.set_root_constants(d3d::BindPoint::Graphics, 2, 8, rc, 0) == d3d::Status::Ok);
    const d3d::BindGroupLookup oob =
        cache.get_or_build(st, d3d::BindPoint::Graphics, plan, 1, va_resolver, nullptr);
    CHECK(oob.status == d3d::Status::Ok && oob.bind_group != nullptr &&
          oob.bind_group->entries[0].kind == d3d::BindResourceKind::Null);
}

// #2419, #663: Compact StageReflectionIndex, CompactVector, deduplicated extended-source pools,
// exact all-source equivalence, copy-on-write mutation, thread-safe concurrency, and RAM budget.
void test_compact_stage_reflection_memory_and_concurrency() {
    // 1. Verify compact struct sizes and zero-bucket flat index layout.
    CHECK(sizeof(ReflectedBinding) == 20);
    CHECK(sizeof(ReflectedVertexInput) == 12);
    CHECK(sizeof(ReflectedStageParam) == 6);
    CHECK(sizeof(StageReflection) <= 64);

    // 2. CompactVector edge cases: empty zero-alloc, exact-fit, self-aliasing push_back, erase, copy/move.
    {
        CompactVector<ReflectedBinding> cv;
        CHECK(cv.empty() && cv.size() == 0 && cv.capacity() == 0 && cv.heap_bytes() == 0);
        ReflectedBinding b0{};
        b0.binding = 7;
        b0.set_user_sgpr(8);
        b0.set_table_byte_offset(64);
        cv.push_back(b0);
        for (int i = 0; i < 12; ++i) {
            cv.push_back(cv[0]);  // self-aliasing across reallocations
        }
        CHECK(cv.size() == 13 && cv.capacity() >= 13);
        for (size_t i = 0; i < cv.size(); ++i) {
            CHECK(cv[i].binding == 7 && cv[i].user_sgpr() == 8 && cv[i].table_byte_offset() == 64);
        }
        cv.erase(cv.begin() + 1, cv.begin() + 6);
        CHECK(cv.size() == 8);
        cv.shrink_to_fit();
        CHECK(cv.capacity() == 8);
        CompactVector<ReflectedBinding> copy(cv);
        CHECK(copy.size() == 8 && copy.capacity() == 8 && copy[0].binding == 7);
        CompactVector<ReflectedBinding> moved(std::move(copy));
        CHECK(moved.size() == 8 && copy.empty() && copy.capacity() == 0);
        moved.clear();
        moved.shrink_to_fit();
        CHECK(moved.empty() && moved.capacity() == 0 && moved.heap_bytes() == 0);
    }

    // 3. All 12 ReflectedSource kinds round-trip losslessly + out-of-order setter promotion + COW isolation.
    {
        // Out-of-order setter promotion (setting user_sgpr > 65535 and extended fields before source).
        ReflectedBinding wide{};
        wide.set_user_sgpr(70000u);
        wide.set_table_byte_offset(1024u);
        CHECK(wide.user_sgpr() == 70000u && wide.table_byte_offset() == 1024u);

        ReflectedBinding rev_unres{};
        rev_unres.set_unresolved_reason("dynamic_offset_unbounded");
        rev_unres.source = ReflectedSource::Unresolved;
        CHECK(rev_unres.unresolved_reason_kind == UnresolvedReasonKind::DynamicOffsetUnbounded);
        CHECK(rev_unres.unresolved_reason() == "dynamic_offset_unbounded");

        ReflectedBinding rev_ss{};
        rev_ss.set_static_sampler(42u);
        rev_ss.source = ReflectedSource::StaticSampler;
        CHECK(rev_ss.static_sampler() == 42u);

        // Copy-on-write isolation for InlineSampler and Extended sources.
        const uint32_t words[4] = {0x92u, 0x00F00000u, 0x08500000u, 0u};
        ReflectedBinding smp_a{};
        smp_a.source = ReflectedSource::InlineSampler;
        smp_a.set_sampler_words(words);
        ReflectedBinding smp_b = smp_a;
        smp_b.set_sampler_word(3, 0x1000u);
        CHECK(smp_a.sampler_words()[3] == 0u && smp_b.sampler_words()[3] == 0x1000u);

        ReflectedBinding cb_a{};
        cb_a.source = ReflectedSource::CbvIndexedResourceHeap;
        cb_a.set_user_sgpr(8);
        cb_a.set_cbv(ReflectedCbv::Table);
        cb_a.set_table_byte_offset(32);
        cb_a.set_cb_byte_offset(48);
        cb_a.set_cb_bit_offset(8);
        cb_a.set_cb_mask(0xffffu);
        cb_a.set_cb_index_user_sgpr(12);
        cb_a.set_cb_index_stride(336);
        cb_a.set_heap_shift(5);
        cb_a.set_heap_stride(32);
        ReflectedBinding cb_b = cb_a;
        cb_b.set_cb_index_stride(352);
        CHECK(cb_a.cb_index_stride() == 336 && cb_b.cb_index_stride() == 352);
        CHECK(cb_b.user_sgpr() == 8 && cb_b.table_byte_offset() == 32 && cb_b.cb_mask() == 0xffffu);
    }

    // 4. StageReflectionIndex container semantics: unsorted keys, last-key-wins dedup, emplace, erase, at() throw.
    {
        StageReflectionIndex idx;
        CHECK(idx.empty() && idx.size() == 0 && idx.bucket_count() == 0);
        std::string err;
        const char* dup_doc = R"({
            "schema": "playgta6-stage-reflection", "version": 3,
            "stages": {
                "0x30": {"stage": "compute", "bindings": [
                    {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 4, "table_byte_offset": 0}}
                ]},
                "0x10": {"stage": "vertex", "bindings": [
                    {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "root_constants": true}}
                ]},
                "0x20": {"stage": "fragment", "bindings": [
                    {"group": 0, "binding": 1, "kind": "texture", "source": {"unresolved": "dynamic_offset_unbounded"}}
                ]},
                "0x10": {"stage": "compute", "bindings": [
                    {"group": 0, "binding": 2, "kind": "uniform", "source": {"user_sgpr": 6, "root_descriptor": true}}
                ]}
            }
        })";
        CHECK(parse_stage_reflection_json(dup_doc, &idx, &err));
        CHECK(idx.size() == 3 && idx.capacity() == 3 && idx.bucket_count() == 0);
        // Last key wins for 0x10.
        CHECK(idx.at(0x10).stage == ReflectedStage::Compute && idx.at(0x10).bindings[0].binding == 2 &&
              idx.at(0x10).bindings[0].user_sgpr() == 6);
        CHECK(idx.contains(0x20) && idx.count(0x30) == 1 && !idx.contains(0x99));
        // emplace does not overwrite existing key.
        StageReflection dummy{};
        dummy.stage = ReflectedStage::Vertex;
        auto [it_dup, inserted_dup] = idx.emplace(0x10, dummy);
        CHECK(!inserted_dup && it_dup->second.stage == ReflectedStage::Compute);
        auto [it_new, inserted_new] = idx.emplace(0x15, dummy);
        CHECK(inserted_new && it_new->first == 0x15 && idx.size() == 4);
        CHECK(idx.erase(0x15) == 1 && idx.erase(0x15) == 0 && idx.size() == 3);
        bool threw = false;
        try {
            (void)idx.at(0xdeadbeefull);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 5. Realistic Iter-11 scale benchmark (5,000 stages, ~13 bindings/stage across all source kinds)
    //    + exact-fit verification + projected 49,148-stage memory budget check (<= 20 MiB target).
    constexpr size_t kBenchStages = 5000;
    const StageReflectionPoolStats pool_before = stage_reflection_pool_stats();
    std::string doc;
    doc.reserve(kBenchStages * 1700);
    doc += R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)";
    for (size_t i = 0; i < kBenchStages; ++i) {
        if (i != 0) doc += ',';
        // Pseudo-scrambled non-monotonic 64-bit hex keys to exercise sorting + binary search.
        const uint64_t key = (static_cast<uint64_t>(i + 1u) * 0x9e3779b97f4a7c15ull) | 1ull;
        char kbuf[32];
        std::snprintf(kbuf, sizeof(kbuf), "\"0x%llx\":", static_cast<unsigned long long>(key));
        doc += kbuf;
        const size_t mod = i % 3u;
        if (mod == 0) {
            doc += R"({"stage":"vertex","vertex_inputs":[)"
                   R"({"location":0,"vb_slot":0,"byte_offset":0,"components":3,"component_type":"f32"},)"
                   R"({"location":1,"vb_slot":0,"byte_offset":12,"components":2,"component_type":"f32"},)"
                   R"({"location":2,"vb_slot":1,"byte_offset":0,"components":4,"component_type":"u32","fetch_format":"unorm8x4"}],)"
                   R"("vs_outputs":[{"semantic_reg":0,"location":0},{"semantic_reg":1,"location":1}],)";
        } else if (mod == 1) {
            doc += R"({"stage":"fragment","ps_inputs":[{"semantic_reg":0,"location":0,"mask":15}],)";
        } else {
            doc += R"({"stage":"compute",)";
        }
        const uint32_t base = (mod == 2) ? 4u : 8u;
        const uint32_t bshift = (mod == 1) ? 128u : 0u;
        char bbuf[2048];
        std::snprintf(
            bbuf, sizeof(bbuf),
            "\"bindings\":["
            "{\"group\":0,\"binding\":%u,\"kind\":\"uniform\",\"min_binding_size_bytes\":256,\"source\":{\"user_sgpr\":%u,\"table_byte_offset\":0}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"uniform\",\"min_binding_size_bytes\":64,\"source\":{\"user_sgpr\":%u,\"root_constants\":true}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"read_only_storage\",\"min_binding_size_bytes\":16,\"source\":{\"user_sgpr\":%u,\"root_descriptor\":true,\"table_byte_offset\":32}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"user_sgpr\":%u,\"table_byte_offset\":64}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"user_sgpr\":%u,\"table_byte_offset\":96}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"cube\",\"source\":{\"user_sgpr\":%u,\"table_byte_offset\":128}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"sampler\",\"source\":{\"static_sampler\":0}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"sampler\",\"source\":{\"inline_sampler\":{\"sdwords\":[146,15728640,139460608,0]}}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"resource_heap\":{\"base_user_sgpr\":15,\"stride\":32,\"index\":{\"user_sgpr\":%u,\"shift\":5}}}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"cbv_indexed_resource_heap\":{\"cbv\":{\"user_sgpr\":%u,\"table_byte_offset\":32},\"byte_offset\":%u,\"shift\":5,\"stride\":32,\"index_offset\":{\"user_sgpr\":%u,\"stride\":336}}}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"lane_indexed_resource_heap\":{\"max_count\":16,\"shift\":5,\"stride\":32,\"window_base\":{\"cbv\":{\"user_sgpr\":%u,\"root_descriptor\":true},\"byte_offset\":16}}}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"source\":{\"unresolved\":\"dynamic_offset_unbounded\"}},"
            "{\"group\":0,\"binding\":%u,\"kind\":\"uniform\",\"source\":{\"unresolved\":\"shader_call_clobber\"}}"
            "]}",
            bshift + 0u, base,
            bshift + 1u, base + 1u,
            bshift + 2u, base + 2u,
            bshift + 3u, base,
            bshift + 4u, base,
            bshift + 5u, base,
            bshift + 6u,
            bshift + 7u,
            bshift + 8u, base + 1u,
            bshift + 9u, base, static_cast<unsigned>((i % 16u) * 4u), base + 1u,
            bshift + 10u, base + 2u,
            bshift + 11u,
            bshift + 12u);
        doc += bbuf;
    }
    doc += "}}";

    StageReflectionIndex bench_idx;
    std::string err;
    CHECK(parse_stage_reflection_json(doc, &bench_idx, &err));
    CHECK(bench_idx.size() == kBenchStages);
    CHECK(bench_idx.capacity() == kBenchStages);
    CHECK(bench_idx.bucket_count() == 0);

    // Verify exact-fit capacities and compute boot_main.cpp's exact reflection_bytes formula.
    uint64_t boot_formula_bytes = uint64_t{bench_idx.bucket_count()} * 8u;
    size_t total_bindings = 0;
    size_t total_vinputs = 0;
    for (const auto& kv : bench_idx) {
        const StageReflection& s = kv.second;
        CHECK(s.bindings.capacity() == s.bindings.size());
        CHECK(s.vertex_inputs.capacity() == s.vertex_inputs.size());
        CHECK(s.vs_outputs.capacity() == s.vs_outputs.size());
        CHECK(s.ps_inputs.capacity() == s.ps_inputs.size());
        CHECK(s.address_sources.capacity() == s.address_sources.size());
        total_bindings += s.bindings.size();
        total_vinputs += s.vertex_inputs.size();
        boot_formula_bytes += 24u + sizeof(StageReflection) +
                              s.vertex_inputs.capacity() * sizeof(ReflectedVertexInput) +
                              s.bindings.capacity() * sizeof(ReflectedBinding) +
                              s.address_sources.capacity() * sizeof(s.address_sources[0]);
    }
    const size_t heap_bytes = bench_idx.memory_usage_bytes();
    const StageReflectionPoolStats pool_after = stage_reflection_pool_stats();
    const size_t bytes_per_stage = heap_bytes / kBenchStages;
    const double proj_49k_actual_mib =
        (static_cast<double>(heap_bytes) * (49148.0 / static_cast<double>(kBenchStages)) +
         static_cast<double>(pool_after.inline_sampler_bytes + pool_after.extended_source_bytes)) /
        (1024.0 * 1024.0);
    const double proj_49k_formula_mib =
        (static_cast<double>(boot_formula_bytes) * (49148.0 / static_cast<double>(kBenchStages))) / (1024.0 * 1024.0);
    std::printf(
        "  [compact stage reflection] %zu stages (%zu bindings, %zu vinputs): "
        "heap=%zu B (%zu B/stage), boot_formula=%llu B, pools=(%u inline_smp / %u ext, %zu B), "
        "projected@49148: actual=%.2f MiB, boot_formula=%.2f MiB\n",
        kBenchStages, total_bindings, total_vinputs, heap_bytes, bytes_per_stage,
        static_cast<unsigned long long>(boot_formula_bytes), pool_after.inline_sampler_entries,
        pool_after.extended_source_entries, pool_after.inline_sampler_bytes + pool_after.extended_source_bytes,
        proj_49k_actual_mib, proj_49k_formula_mib);
    // Deduplication kept extended entries tiny despite 5,000 stages * 3 extended bindings = 15,000 bindings!
    CHECK(pool_after.inline_sampler_entries <= pool_before.inline_sampler_entries + 4u);
    CHECK(pool_after.extended_source_entries <= pool_before.extended_source_entries + 128u);
    // Must stay well under the <= 20 MiB target at 49,148 stages (Iter 11 baseline was 102.9 MiB).
    CHECK(proj_49k_actual_mib <= 20.0);
    CHECK(proj_49k_formula_mib <= 20.0);

    // 6. Concurrent lock-free lookups & concurrent pool interning across 8 threads.
    {
        constexpr int kThreads = 8;
        std::atomic<int> failures{0};
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t iter = 0; iter < 500; ++iter) {
                    const size_t i = (static_cast<size_t>(t) * 613u + iter * 7u) % kBenchStages;
                    const uint64_t key = (static_cast<uint64_t>(i + 1u) * 0x9e3779b97f4a7c15ull) | 1ull;
                    const auto it = bench_idx.find(key);
                    if (it == bench_idx.end() || it->first != key || it->second.bindings.size() != 13u) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const StageReflection& s = it->second;
                    const uint32_t base = (i % 3u == 2u) ? 4u : 8u;
                    if (s.bindings[0].user_sgpr() != base || s.bindings[0].table_byte_offset() != 0u ||
                        s.bindings[1].source != ReflectedSource::RootConstants || s.bindings[1].user_sgpr() != base + 1u ||
                        s.bindings[2].source != ReflectedSource::RootDescriptor || !s.bindings[2].root_table_offset_given ||
                        s.bindings[2].table_byte_offset() != 32u ||
                        s.bindings[6].source != ReflectedSource::StaticSampler || s.bindings[6].static_sampler() != 0u ||
                        s.bindings[7].source != ReflectedSource::InlineSampler || s.bindings[7].sampler_words()[0] != 146u ||
                        s.bindings[8].source != ReflectedSource::ResourceHeap || s.bindings[8].heap_base_sgpr() != 15u ||
                        s.bindings[8].heap_stride() != 32u || s.bindings[8].heap_shift() != 5u ||
                        s.bindings[9].source != ReflectedSource::CbvIndexedResourceHeap ||
                        s.bindings[9].cb_byte_offset() != static_cast<uint32_t>((i % 16u) * 4u) ||
                        s.bindings[9].cb_index_stride() != 336u ||
                        s.bindings[10].source != ReflectedSource::LaneIndexedResourceHeap ||
                        !s.bindings[10].lane_has_window_base() || s.bindings[10].lane_max_count() != 16u ||
                        s.bindings[11].source != ReflectedSource::Unresolved ||
                        s.bindings[11].unresolved_reason() != "dynamic_offset_unbounded" ||
                        s.bindings[12].unresolved_reason() != "shader_call_clobber") {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Also exercise concurrent extended-source & inline-sampler interning.
                    ReflectedBinding tmp{};
                    tmp.source = ReflectedSource::CbvIndexedResourceHeap;
                    tmp.set_cb_byte_offset(static_cast<uint32_t>((t * 16 + (iter % 16)) * 4));
                    tmp.set_cb_index_stride(336u);
                    if (tmp.cb_byte_offset() != static_cast<uint32_t>((t * 16 + (iter % 16)) * 4) ||
                        tmp.cb_index_stride() != 336u) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                    const uint32_t sw[4] = {0x92u, static_cast<uint32_t>(t), static_cast<uint32_t>(iter & 7u), 0u};
                    ReflectedBinding tmp_s{};
                    tmp_s.source = ReflectedSource::InlineSampler;
                    tmp_s.set_sampler_words(sw);
                    const auto got_sw = tmp_s.sampler_words();
                    if (got_sw[0] != sw[0] || got_sw[1] != sw[1] || got_sw[2] != sw[2] || got_sw[3] != sw[3]) {
                        failures.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (std::thread& w : workers) {
            w.join();
        }
        CHECK(failures.load() == 0);
    }
}

void test_ro_pack_sidecar_and_layout_join() {
    static_assert(sizeof(StageReflection) <= 64, "StageReflection must remain <= 64 bytes with ro_pack");

    // 1. Parse compute stage with both @group(3) @binding(5) {"ro_pack": true} and stage-level "ro_pack".
    const char* json = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000009001": {
          "stage": "compute",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "storage", "min_binding_size_bytes": 16,
             "source": {"user_sgpr": 4, "table_byte_offset": 64}},
            {"group": 3, "binding": 5, "kind": "read_only_storage",
             "source": {"ro_pack": true}}
          ],
          "ro_pack": {
            "group": 3,
            "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 256,
               "source": {"user_sgpr": 4, "table_byte_offset": 32}},
              {"slot": 1, "kind": "read_only_storage", "min_binding_size_bytes": 64,
               "source": {"user_sgpr": 4, "table_byte_offset": 0}},
              {"slot": 2, "kind": "uniform", "min_binding_size_bytes": 16,
               "source": {"user_sgpr": 5, "root_constants": true}},
              {"slot": 3, "kind": "uniform", "min_binding_size_bytes": 128,
               "source": {"user_sgpr": 7, "root_descriptor": true}},
              {"slot": 4, "kind": "read_only_storage", "min_binding_size_bytes": 0,
               "source": null}
            ]
          }
        },
        "0x0000000000009002": {
          "stage": "compute",
          "rt_arena": true,
          "bindings": [
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}}
          ],
          "ro_pack": {
            "group": 3,
            "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"user_sgpr": 7, "root_descriptor": true}},
              {"slot": 2, "kind": "read_only_storage", "min_binding_size_bytes": 32,
               "source": {"user_sgpr": 4, "table_byte_offset": 0}}
            ]
          }
        },
        "0x0000000000009003": {
          "stage": "fragment",
          "bindings": [
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}}
          ],
          "ro_pack": {
            "group": 3,
            "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"user_sgpr": 11, "root_descriptor": true}}
            ]
          }
        },
        "0x0000000000009004": {
          "stage": "vertex",
          "bindings": [
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}}
          ],
          "ro_pack": {
            "group": 3,
            "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"user_sgpr": 8, "table_byte_offset": 32}}
            ]
          }
        }
      }
    })";
    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 4);

    const StageReflection& cs = idx.at(0x9001);
    CHECK(cs.has_ro_pack);
    CHECK(cs.rt_arena_mask == 0);
    // Runtime-owned @group(3) @binding(5) is NOT joined into groups 0..2.
    CHECK(cs.bindings.size() == 1);
    CHECK(cs.bindings[0].group == 0 && cs.bindings[0].binding == 0);
    const auto entries = cs.ro_pack_entries();
    CHECK(entries.size() == 5);
    CHECK(entries[0].binding == 0 && entries[0].kind == ReflectedBindingKind::Uniform &&
          entries[0].min_binding_size == 256 && entries[0].source == ReflectedSource::Table &&
          entries[0].user_sgpr() == 4 && entries[0].table_byte_offset() == 32);
    CHECK(entries[1].binding == 1 && entries[1].kind == ReflectedBindingKind::ReadOnlyStorage &&
          entries[1].min_binding_size == 64 && entries[1].source == ReflectedSource::Table);
    CHECK(entries[2].binding == 2 && entries[2].source == ReflectedSource::RootConstants &&
          entries[2].user_sgpr() == 5);
    CHECK(entries[3].binding == 3 && entries[3].source == ReflectedSource::RootDescriptor &&
          entries[3].user_sgpr() == 7);
    CHECK(entries[4].binding == 4 && entries[4].source == ReflectedSource::Unresolved);

    // 2. Join compute pipeline layout with ro_pack alone.
    d3d::RootSignatureDesc rs = ui_root_signature();
    // Append a UAV range at slot 2 of parameter 0 for the storage binding at table_byte_offset 64.
    d3d::DescriptorRangeDesc uav{};
    uav.range_type = d3d::DescriptorRangeType::Uav;
    uav.base_shader_register = 0;
    uav.register_space = 1;
    rs.parameters[0].ranges.push_back(uav);

    bridge::PipelineLayoutDesc pl;
    std::string report;
    JoinStats stats{};
    ReflectedStageRef cs_ref{GpuShaderStageBits::Compute, &cs, 0};
    CHECK(join_pipeline_layout(rs, true, {cs_ref}, &pl, &report, &stats));
    CHECK(report.empty());
    CHECK(pl.ro_pack);
    CHECK(!pl.rt_arena);
    CHECK(pl.ro_pack_visibility == GpuShaderStageBits::Compute);
    CHECK(pl.groups.size() == 1);
    CHECK(pl.groups[0].bindings.size() == 1);
    CHECK(pl.ro_pack_entries.size() == 5);
    CHECK(pl.ro_pack_entries[0].entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::Uniform));
    CHECK(pl.ro_pack_entries[0].entry.min_binding_size == 256);
    CHECK(pl.ro_pack_entries[0].join.register_class == d3d::DescriptorRangeType::Cbv);
    CHECK(pl.ro_pack_entries[1].entry.binding_type == static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
    CHECK(pl.ro_pack_entries[1].join.register_class == d3d::DescriptorRangeType::Srv);
    CHECK(pl.ro_pack_entries[2].join.root_constants);
    CHECK(pl.ro_pack_entries[3].join.shader_register == 7);
    CHECK(pl.ro_pack_entries[4].join.shader_register == d3d::kNoIndex);  // null/unresolved slot
    CHECK(stats.unresolved_bindings == 1);

    // 3. Join compute pipeline layout with BOTH rt_arena AND ro_pack + sparse slots (0 and 2 -> padded to 3).
    const StageReflection& rt_rp = idx.at(0x9002);
    CHECK(rt_rp.has_ro_pack && rt_rp.rt_arena_mask == 0x3fu);
    bridge::PipelineLayoutDesc pl_both;
    report.clear();
    ReflectedStageRef rt_ref{GpuShaderStageBits::Compute, &rt_rp, 0};
    CHECK(join_pipeline_layout(rs, true, {rt_ref}, &pl_both, &report));
    CHECK(pl_both.rt_arena && pl_both.ro_pack);
    CHECK(pl_both.ro_pack_visibility == GpuShaderStageBits::Compute);
    CHECK(pl_both.ro_pack_entries.size() == 3);
    CHECK(pl_both.ro_pack_entries[0].join.shader_register == 7);
    CHECK(pl_both.ro_pack_entries[1].join.shader_register == d3d::kNoIndex);  // sparse gap padded as unresolved
    CHECK(pl_both.ro_pack_entries[2].join.shader_register == 2);

    // 4. Graphics pipeline: single stage (FS only) with ro_pack -> visibility == Fragment.
    const StageReflection& fs_rp = idx.at(0x9003);
    StageReflection vs_plain;
    vs_plain.stage = ReflectedStage::Vertex;
    bridge::PipelineLayoutDesc pl_gfx;
    report.clear();
    CHECK(join_pipeline_layout(
        rs, false,
        {{GpuShaderStageBits::Vertex, &vs_plain, 0}, {GpuShaderStageBits::Fragment, &fs_rp, 0}},
        &pl_gfx, &report));
    CHECK(pl_gfx.ro_pack && !pl_gfx.rt_arena);
    CHECK(pl_gfx.ro_pack_visibility == GpuShaderStageBits::Fragment);
    CHECK(pl_gfx.ro_pack_entries.size() == 1);

    // 5. Graphics pipeline: VS and FS with identical ro_pack entries merge with Vertex | Fragment visibility.
    StageReflection vs_same = fs_rp;
    vs_same.stage = ReflectedStage::Vertex;
    bridge::PipelineLayoutDesc pl_merged;
    report.clear();
    CHECK(join_pipeline_layout(
        rs, false,
        {{GpuShaderStageBits::Vertex, &vs_same, 0}, {GpuShaderStageBits::Fragment, &fs_rp, 0}},
        &pl_merged, &report));
    CHECK(pl_merged.ro_pack);
    CHECK(pl_merged.ro_pack_visibility == (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));

    // 6. Graphics pipeline: VS and FS with conflicting ro_pack entries are rejected.
    const StageReflection& vs_conflict = idx.at(0x9004);
    bridge::PipelineLayoutDesc pl_bad;
    report.clear();
    CHECK(!join_pipeline_layout(
        rs, false,
        {{GpuShaderStageBits::Vertex, &vs_conflict, 0}, {GpuShaderStageBits::Fragment, &fs_rp, 0}},
        &pl_bad, &report));
    CHECK(report.find("disagree") != std::string::npos);

    // 7. Reject invalid group/binding, invalid entry kind, and duplicate slots.
    StageReflectionIndex bad;
    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "bindings":[{"group":2,"binding":5,"kind":"read_only_storage","source":{"ro_pack":true}}]}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 5") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "bindings":[{"group":3,"binding":4,"kind":"read_only_storage","source":{"ro_pack":true}}]}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 5") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "ro_pack":{"group":3,"binding":6,"entries":[]}}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 5") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "ro_pack":{"group":3,"binding":5,"entries":[
              {"slot":0,"kind":"storage","min_binding_size_bytes":16,"source":null}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("uniform or read_only_storage") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "ro_pack":{"group":3,"binding":5,"entries":[
              {"slot":1,"kind":"uniform","min_binding_size_bytes":16,"source":null},
              {"slot":1,"kind":"uniform","min_binding_size_bytes":16,"source":null}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("duplicate slot 1") != std::string::npos);
}

void test_rect_list_expanded_sidecar_and_layout_join() {
    static_assert(sizeof(StageReflection) <= 64, "StageReflection must remain <= 64 bytes");
    CHECK(sizeof(StageReflection) <= 64);

    // 1. Parse "rect_list_expanded": true on vertex stage, omitted / false defaults on vertex,
    //    fragment, and compute stages across v1..v3 documents.
    const char* doc = R"({
      "schema": "playgta6-stage-reflection",
      "version": 1,
      "stages": {
        "0x000000000000aa01": {
          "stage": "vertex",
          "rect_list_expanded": true,
          "vertex_inputs": [],
          "bindings": [
            {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "root_constants": true}}
          ]
        },
        "0x000000000000aa02": {
          "stage": "vertex",
          "rect_list_expanded": false,
          "vertex_inputs": [],
          "bindings": [
            {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 8, "root_constants": true}}
          ]
        },
        "0x000000000000aa03": {
          "stage": "vertex",
          "bindings": []
        },
        "0x000000000000aa04": {
          "stage": "fragment",
          "rect_list_expanded": false,
          "bindings": [
            {"group": 0, "binding": 128, "kind": "texture", "view_dimension": "2d",
             "source": {"user_sgpr": 9, "table_byte_offset": 0}}
          ]
        },
        "0x000000000000aa05": {
          "stage": "compute",
          "rect_list_expanded": false,
          "bindings": []
        }
      }
    })";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(doc, &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 5);
    if (idx.size() == 5) {
        const StageReflection& vs_exp = idx.at(0xaa01ull);
        const StageReflection& vs_false = idx.at(0xaa02ull);
        const StageReflection& vs_omit = idx.at(0xaa03ull);
        const StageReflection& ps = idx.at(0xaa04ull);
        const StageReflection& cs = idx.at(0xaa05ull);

        CHECK(vs_exp.stage == ReflectedStage::Vertex && vs_exp.rect_list_expanded);
        CHECK(vs_false.stage == ReflectedStage::Vertex && !vs_false.rect_list_expanded);
        CHECK(vs_omit.stage == ReflectedStage::Vertex && !vs_omit.rect_list_expanded);
        CHECK(ps.stage == ReflectedStage::Fragment && !ps.rect_list_expanded);
        CHECK(cs.stage == ReflectedStage::Compute && !cs.rect_list_expanded);

        // 2. join_pipeline_layout propagates rect_list_expanded from vertex stage.
        d3d::RootSignatureDesc rs;
        d3d::RootParameterDesc rc{};
        rc.parameter_type = d3d::RootParameterType::Constants32Bit;
        rc.shader_register = 0;
        rc.num_32bit_values = 1;  // s8
        d3d::RootParameterDesc tbl{};
        tbl.parameter_type = d3d::RootParameterType::DescriptorTable;
        tbl.ranges = {{d3d::DescriptorRangeType::Srv, 1, 0, 0, 0}};  // s9
        rs.parameters = {rc, tbl};

        bridge::PipelineLayoutDesc layout_exp;
        std::string report;
        CHECK(join_pipeline_layout(rs, false,
                                   {{GpuShaderStageBits::Vertex, &vs_exp}, {GpuShaderStageBits::Fragment, &ps}},
                                   &layout_exp, &report));
        CHECK(report.empty());
        CHECK(layout_exp.rect_list_expanded);

        bridge::PipelineLayoutDesc layout_plain;
        report.clear();
        CHECK(join_pipeline_layout(rs, false,
                                   {{GpuShaderStageBits::Vertex, &vs_false}, {GpuShaderStageBits::Fragment, &ps}},
                                   &layout_plain, &report));
        CHECK(report.empty());
        CHECK(!layout_plain.rect_list_expanded);

        // Programmatic non-vertex stage with rect_list_expanded == true is rejected by join_pipeline_layout.
        StageReflection bad_ps = ps;
        bad_ps.rect_list_expanded = true;
        bridge::PipelineLayoutDesc layout_bad;
        report.clear();
        CHECK(!join_pipeline_layout(rs, false,
                                    {{GpuShaderStageBits::Vertex, &vs_false}, {GpuShaderStageBits::Fragment, &bad_ps}},
                                    &layout_bad, &report));
        CHECK(report.find("rect_list_expanded is only valid on vertex stages") != std::string::npos);

        // Compute pipeline with rect_list_expanded == true is also rejected.
        report.clear();
        CHECK(!join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &vs_exp}}, &layout_bad, &report));
        CHECK(report.find("rect_list_expanded is only valid on vertex stages") != std::string::npos);
    }

    // 3. Reject "rect_list_expanded": true on non-vertex stages (fragment, pixel, compute) and
    //    reject non-boolean values (matching shaders/src/reflect/sidecar.rs).
    const char* bad_non_vertex[] = {
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"fragment","rect_list_expanded":true,"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"pixel","rect_list_expanded":true,"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","rect_list_expanded":true,"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"rect_list_expanded":true,"stage":"fragment","bindings":[]}}})",
    };
    for (const char* bad_doc : bad_non_vertex) {
        StageReflectionIndex bad;
        err.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &err));
        CHECK(err.find("rect_list_expanded is only valid on vertex stages") != std::string::npos);
    }

    const char* bad_type[] = {
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","rect_list_expanded":1,"bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","rect_list_expanded":"true","bindings":[]}}})",
        R"({"schema":"playgta6-stage-reflection","version":1,"stages":{"0x1":{"stage":"vertex","rect_list_expanded":null,"bindings":[]}}})",
    };
    for (const char* bad_doc : bad_type) {
        StageReflectionIndex bad;
        err.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &err));
        CHECK(err.find("rect_list_expanded must be a boolean") != std::string::npos);
    }
}

void test_st_spill_sidecar_and_layout_join() {
    static_assert(sizeof(StageReflection) <= 64, "StageReflection must remain <= 64 bytes");
    CHECK(sizeof(StageReflection) <= 64);

    // 1. Parse sidecar with st_spill binding (@group(3) @binding(6)), 2D + 3D + null entries,
    //    and a stage combining rt_arena + ro_pack + st_spill all together.
    const char* json = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000009101": {
          "stage": "compute",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "storage_texture", "view_dimension": "2d", "storage_format": 22,
             "source": {"user_sgpr": 4, "table_byte_offset": 64}},
            {"group": 3, "binding": 6, "kind": "storage", "source": {"st_spill": true}}
          ],
          "st_spill": {
            "group": 3,
            "binding": 6,
            "entries": [
              {"slot": 0, "view_dimension": "2d", "storage_format": 22,
               "source": {"user_sgpr": 4, "table_byte_offset": 64}},
              {"slot": 1, "view_dimension": "3d", "storage_format": 40,
               "source": {"user_sgpr": 4, "table_byte_offset": 96}},
              {"slot": 2, "view_dimension": "2d", "storage_format": 14,
               "source": null}
            ]
          }
        },
        "0x0000000000009102": {
          "stage": "compute",
          "rt_arena": true,
          "bindings": [
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}},
            {"group": 3, "binding": 6, "kind": "storage", "source": {"st_spill": true}}
          ],
          "ro_pack": {
            "group": 3,
            "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"user_sgpr": 7, "root_descriptor": true}}
            ]
          },
          "st_spill": {
            "group": 3,
            "binding": 6,
            "entries": [
              {"slot": 2, "view_dimension": "3d", "storage_format": 40,
               "source": {"user_sgpr": 4, "table_byte_offset": 96}},
              {"slot": 0, "view_dimension": "2d", "storage_format": 22,
               "source": {"user_sgpr": 4, "table_byte_offset": 64}}
            ]
          }
        }
      }
    })";
    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 2);

    const StageReflection& cs = idx.at(0x9101);
    CHECK(cs.has_st_spill);
    CHECK(!cs.has_ro_pack);
    CHECK(cs.rt_arena_mask == 0);
    // Runtime-owned @group(3) @binding(6) is NOT joined into groups 0..2.
    CHECK(cs.bindings.size() == 1);
    CHECK(cs.bindings[0].group == 0 && cs.bindings[0].binding == 0);
    const auto entries = cs.st_spill_entries();
    CHECK(entries.size() == 3);
    CHECK(entries[0].binding == 0 && entries[0].kind == ReflectedBindingKind::StorageTexture &&
          entries[0].view_dimension == GpuTextureViewDimension::Dim2D && entries[0].storage_format == 22 &&
          entries[0].source == ReflectedSource::Table && entries[0].user_sgpr() == 4 &&
          entries[0].table_byte_offset() == 64);
    CHECK(entries[1].binding == 1 && entries[1].view_dimension == GpuTextureViewDimension::Dim3D &&
          entries[1].storage_format == 40 && entries[1].table_byte_offset() == 96);
    CHECK(entries[2].binding == 2 && entries[2].view_dimension == GpuTextureViewDimension::Dim2D &&
          entries[2].storage_format == 14 && entries[2].source == ReflectedSource::Unresolved);

    // 2. Join compute pipeline layout with st_spill alone.
    d3d::RootSignatureDesc rs = ui_root_signature();
    d3d::DescriptorRangeDesc uav{};
    uav.range_type = d3d::DescriptorRangeType::Uav;
    uav.num_descriptors = 2;
    uav.base_shader_register = 0;
    uav.register_space = 1;
    rs.parameters[0].ranges.push_back(uav);  // slots 2 (offset 64) and 3 (offset 96)

    bridge::PipelineLayoutDesc pl;
    std::string report;
    JoinStats stats{};
    ReflectedStageRef cs_ref{GpuShaderStageBits::Compute, &cs, 0};
    CHECK(join_pipeline_layout(rs, true, {cs_ref}, &pl, &report, &stats));
    CHECK(report.empty());
    CHECK(pl.st_spill && !pl.ro_pack && !pl.rt_arena);
    CHECK(pl.st_spill_visibility == GpuShaderStageBits::Compute);
    CHECK(pl.groups.size() == 1);
    CHECK(pl.st_spill_entries.size() == 3);
    CHECK(pl.st_spill_entries[0].entry.type == static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture));
    CHECK(pl.st_spill_entries[0].entry.binding_type == static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly));
    CHECK(pl.st_spill_entries[0].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2D));
    CHECK(pl.st_spill_entries[0].entry.storage_format == 22);
    CHECK(pl.st_spill_entries[0].join.register_class == d3d::DescriptorRangeType::Uav &&
          pl.st_spill_entries[0].join.shader_register == 0 && pl.st_spill_entries[0].join.register_space == 1);
    CHECK(pl.st_spill_entries[1].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D));
    CHECK(pl.st_spill_entries[1].entry.storage_format == 40);
    CHECK(pl.st_spill_entries[1].join.shader_register == 1 && pl.st_spill_entries[1].join.register_space == 1);
    CHECK(pl.st_spill_entries[2].join.shader_register == d3d::kNoIndex);

    // 3. Join compute pipeline layout with ALL THREE: rt_arena + ro_pack + st_spill (and sparse slots 0, 2).
    const StageReflection& all3 = idx.at(0x9102);
    CHECK(all3.rt_arena_mask == 0x3fu && all3.has_ro_pack && all3.has_st_spill);
    CHECK(all3.ro_pack_entries().size() == 1);
    CHECK(all3.st_spill_entries().size() == 2);
    CHECK(all3.st_spill_entries()[0].binding == 0 && all3.st_spill_entries()[1].binding == 2);  // sorted ascending
    bridge::PipelineLayoutDesc pl_all3;
    report.clear();
    ReflectedStageRef all3_ref{GpuShaderStageBits::Compute, &all3, 0};
    CHECK(join_pipeline_layout(rs, true, {all3_ref}, &pl_all3, &report));
    CHECK(report.empty());
    CHECK(pl_all3.rt_arena && pl_all3.ro_pack && pl_all3.st_spill);
    CHECK(pl_all3.ro_pack_entries.size() == 1);
    CHECK(pl_all3.st_spill_entries.size() == 3);
    CHECK(pl_all3.st_spill_entries[0].join.shader_register == 0);
    CHECK(pl_all3.st_spill_entries[1].join.shader_register == d3d::kNoIndex);  // sparse gap padded as dummy
    CHECK(pl_all3.st_spill_entries[2].join.shader_register == 1);

    // 4. Programmatic set_ro_pack_entries + set_st_spill_entries in both orders preserve both spans.
    StageReflection prog{};
    prog.stage = ReflectedStage::Compute;
    prog.set_st_spill_entries(all3.st_spill_entries());
    prog.set_ro_pack_entries(all3.ro_pack_entries());
    CHECK(prog.ro_pack_entries().size() == 1 && prog.st_spill_entries().size() == 2);
    StageReflection prog2{};
    prog2.stage = ReflectedStage::Compute;
    prog2.set_ro_pack_entries(all3.ro_pack_entries());
    prog2.set_st_spill_entries(all3.st_spill_entries());
    CHECK(prog2.ro_pack_entries().size() == 1 && prog2.st_spill_entries().size() == 2);

    // 5. Reject regular group-3 binding alongside st_spill (runtime owns group 3).
    StageReflection bad_grp = cs;
    ReflectedBinding g3b{};
    g3b.group = 3;
    g3b.binding = 0;
    g3b.kind = ReflectedBindingKind::Uniform;
    g3b.source = ReflectedSource::RootDescriptor;
    g3b.set_user_sgpr(7);
    bad_grp.bindings.push_back(g3b);
    bridge::PipelineLayoutDesc pl_bad_grp;
    report.clear();
    CHECK(!join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &bad_grp, 0}}, &pl_bad_grp, &report));
    CHECK(report.find("runtime owns group 3") != std::string::npos);

    // 6. Reject invalid group/binding, invalid view_dimension, bad storage_format, duplicate slots,
    //    and unresolved object source on st_spill entries.
    StageReflectionIndex bad;
    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "bindings":[{"group":2,"binding":6,"kind":"storage","source":{"st_spill":true}}]}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 6") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "bindings":[{"group":3,"binding":5,"kind":"storage","source":{"st_spill":true}}]}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 6") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "st_spill":{"group":3,"binding":5,"entries":[]}}}})",
        &bad, &err));
    CHECK(err.find("group 3, binding 6") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "st_spill":{"group":3,"binding":6,"entries":[
              {"slot":0,"view_dimension":"cube","storage_format":22,"source":null}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("2d or 3d") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "st_spill":{"group":3,"binding":6,"entries":[
              {"slot":0,"view_dimension":"2d","storage_format":999,"source":null}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("storage_format") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "st_spill":{"group":3,"binding":6,"entries":[
              {"slot":1,"view_dimension":"2d","storage_format":22,"source":null},
              {"slot":1,"view_dimension":"3d","storage_format":40,"source":null}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("duplicate slot 1") != std::string::npos);

    err.clear();
    CHECK(!parse_stage_reflection_json(
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute",
            "st_spill":{"group":3,"binding":6,"entries":[
              {"slot":0,"view_dimension":"2d","storage_format":22,"source":{"unresolved":true}}
            ]}}}})",
        &bad, &err));
    CHECK(err.find("unresolved") != std::string::npos);
}

// #2419, #663: 3D compute shaders combining 3D/cube/cube-array/2d-array/storage_texture bindings
// with ro_pack + st_spill + stride: 1 CbvRootIndexOffset, deterministic ReflectedBinding padding,
// single-call set_pack_entries deduplication, and unresolved_reason / lane_scalar stats parity.
void test_3d_compute_ro_pack_st_spill_stride1_and_dedup_parity() {
    // 1. Default-constructed ReflectedBinding in dirty stack bytes must have deterministic zero
    //    padding bits so StagePackEntryList byte-hashing / memcmp deduplicates identically.
    {
        alignas(ReflectedBinding) unsigned char raw_a[sizeof(ReflectedBinding)];
        alignas(ReflectedBinding) unsigned char raw_b[sizeof(ReflectedBinding)];
        std::memset(raw_a, 0xAA, sizeof(raw_a));
        std::memset(raw_b, 0x55, sizeof(raw_b));
        ReflectedBinding* ba = ::new (raw_a) ReflectedBinding;
        ReflectedBinding* bb = ::new (raw_b) ReflectedBinding;
        ba->group = 3;
        ba->binding = 0;
        ba->kind = ReflectedBindingKind::Uniform;
        ba->source = ReflectedSource::Table;
        ba->set_user_sgpr(4);
        ba->set_table_byte_offset(32);
        *bb = *ba;
        // Re-construct bb from dirty memory with identical field writes (default ctor, not value-init).
        bb->~ReflectedBinding();
        std::memset(raw_b, 0x55, sizeof(raw_b));
        bb = ::new (raw_b) ReflectedBinding;
        bb->group = 3;
        bb->binding = 0;
        bb->kind = ReflectedBindingKind::Uniform;
        bb->source = ReflectedSource::Table;
        bb->set_user_sgpr(4);
        bb->set_table_byte_offset(32);
        CHECK(std::memcmp(ba, bb, sizeof(ReflectedBinding)) == 0);
        StageReflection s_a{};
        StageReflection s_b{};
        s_a.set_pack_entries(std::span<const ReflectedBinding>(ba, 1), {});
        s_b.set_pack_entries(std::span<const ReflectedBinding>(bb, 1), {});
        CHECK(s_a.pack_pool_id_ != 0 && s_a.pack_pool_id_ == s_b.pack_pool_id_);
        ba->~ReflectedBinding();
        bb->~ReflectedBinding();
    }

    // 2. Large 3D compute shader with 3d/cube/cube-array/2d-array textures, 3d/2d-array storage_texture,
    //    ro_pack (stride: 1 cbv_indexed + lane_indexed scalar + unresolved with reason) AND st_spill
    //    (2d + 3d with stride: 1 cbv_indexed + null entry), duplicated across two stage keys to verify
    //    single-slot StagePackEntriesPool deduplication.
    const char* doc = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000009301": {
          "stage": "compute",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "3d", "sample_type": "float",
             "source": {"cbv_indexed_resource_heap": {
                 "cbv": {"user_sgpr": 4, "table_byte_offset": 0},
                 "byte_offset": 16, "shift": 5,
                 "index_offset": {"user_sgpr": 5, "stride": 1}}}},
            {"group": 0, "binding": 1, "kind": "texture", "view_dimension": "cube", "sample_type": "float",
             "source": {"user_sgpr": 4, "table_byte_offset": 32}},
            {"group": 0, "binding": 2, "kind": "texture", "view_dimension": "cube-array", "sample_type": "float",
             "source": {"user_sgpr": 4, "table_byte_offset": 64}},
            {"group": 0, "binding": 3, "kind": "texture", "view_dimension": "2d-array", "sample_type": "uint",
             "source": {"user_sgpr": 4, "table_byte_offset": 96}},
            {"group": 0, "binding": 4, "kind": "storage_texture", "view_dimension": "3d", "storage_format": 40,
             "source": {"user_sgpr": 4, "table_byte_offset": 128}},
            {"group": 0, "binding": 5, "kind": "storage_texture", "view_dimension": "2d-array", "storage_format": 22,
             "source": {"user_sgpr": 4, "table_byte_offset": 160}},
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}},
            {"group": 3, "binding": 6, "kind": "storage", "source": {"st_spill": true}}
          ],
          "ro_pack": {
            "group": 3, "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"cbv_indexed_resource_heap": {
                   "cbv": {"user_sgpr": 7, "root_descriptor": true},
                   "byte_offset": 8, "shift": 5,
                   "index_offset": {"user_sgpr": 5, "stride": 1}}}},
              {"slot": 1, "kind": "read_only_storage", "min_binding_size_bytes": 16,
               "source": {"lane_indexed_resource_heap": {
                   "max_count": 8, "shift": 5,
                   "window_base": {"cbv": {"user_sgpr": 7, "root_descriptor": true},
                                   "byte_offset": 12,
                                   "index_offset": {"user_sgpr": 6, "stride": 1}}}}},
              {"slot": 2, "kind": "read_only_storage", "min_binding_size_bytes": 0,
               "source": {"unresolved": "descriptor_loaded_from_cbv_or_buffer"}}
            ]
          },
          "st_spill": {
            "group": 3, "binding": 6,
            "entries": [
              {"slot": 0, "view_dimension": "3d", "storage_format": 40,
               "source": {"cbv_indexed_resource_heap": {
                   "cbv": {"user_sgpr": 7, "root_descriptor": true},
                   "byte_offset": 16, "shift": 5,
                   "index_offset": {"user_sgpr": 5, "stride": 1}}}},
              {"slot": 1, "view_dimension": "2d", "storage_format": 22, "source": null}
            ]
          }
        },
        "0x0000000000009302": {
          "stage": "compute",
          "bindings": [
            {"group": 3, "binding": 5, "kind": "read_only_storage", "source": {"ro_pack": true}},
            {"group": 3, "binding": 6, "kind": "storage", "source": {"st_spill": true}}
          ],
          "ro_pack": {
            "group": 3, "binding": 5,
            "entries": [
              {"slot": 0, "kind": "uniform", "min_binding_size_bytes": 64,
               "source": {"cbv_indexed_resource_heap": {
                   "cbv": {"user_sgpr": 7, "root_descriptor": true},
                   "byte_offset": 8, "shift": 5,
                   "index_offset": {"user_sgpr": 5, "stride": 1}}}},
              {"slot": 1, "kind": "read_only_storage", "min_binding_size_bytes": 16,
               "source": {"lane_indexed_resource_heap": {
                   "max_count": 8, "shift": 5,
                   "window_base": {"cbv": {"user_sgpr": 7, "root_descriptor": true},
                                   "byte_offset": 12,
                                   "index_offset": {"user_sgpr": 6, "stride": 1}}}}},
              {"slot": 2, "kind": "read_only_storage", "min_binding_size_bytes": 0,
               "source": {"unresolved": "descriptor_loaded_from_cbv_or_buffer"}}
            ]
          },
          "st_spill": {
            "group": 3, "binding": 6,
            "entries": [
              {"slot": 0, "view_dimension": "3d", "storage_format": 40,
               "source": {"cbv_indexed_resource_heap": {
                   "cbv": {"user_sgpr": 7, "root_descriptor": true},
                   "byte_offset": 16, "shift": 5,
                   "index_offset": {"user_sgpr": 5, "stride": 1}}}},
              {"slot": 1, "view_dimension": "2d", "storage_format": 22, "source": null}
            ]
          }
        }
      }
    })";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(doc, &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 2);
    const StageReflection& cs1 = idx.at(0x9301);
    const StageReflection& cs2 = idx.at(0x9302);
    // Identical (ro_pack, st_spill) pairs share the exact same deduplicated pool id and backing spans.
    CHECK(cs1.pack_pool_id_ != 0 && cs1.pack_pool_id_ == cs2.pack_pool_id_);
    CHECK(cs1.ro_pack_entries().data() == cs2.ro_pack_entries().data());
    CHECK(cs1.st_spill_entries().data() == cs2.st_spill_entries().data());
    CHECK(cs1.bindings.size() == 6);
    CHECK(cs1.bindings[0].view_dimension == GpuTextureViewDimension::Dim3D);
    CHECK(cs1.bindings[1].view_dimension == GpuTextureViewDimension::Cube);
    CHECK(cs1.bindings[2].view_dimension == GpuTextureViewDimension::CubeArray);
    CHECK(cs1.bindings[3].view_dimension == GpuTextureViewDimension::Dim2DArray &&
          cs1.bindings[3].sample_type == GpuTextureSampleType::Uint);
    CHECK(cs1.bindings[4].kind == ReflectedBindingKind::StorageTexture &&
          cs1.bindings[4].view_dimension == GpuTextureViewDimension::Dim3D &&
          cs1.bindings[4].storage_format == 40);
    CHECK(cs1.bindings[5].kind == ReflectedBindingKind::StorageTexture &&
          cs1.bindings[5].view_dimension == GpuTextureViewDimension::Dim2DArray &&
          cs1.bindings[5].storage_format == 22);

    // Join against compute root signature: p0 = table (s4), p1 = 2 root constants (s5..s6), p2 = root CBV (s7..s8).
    d3d::RootSignatureDesc rs = ui_root_signature();
    rs.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed;
    // Ensure table covers slots 0..5: slot 0 CBV, slots 1..3 SRV, slots 4..5 UAV.
    rs.parameters[0].ranges.clear();
    rs.parameters[0].ranges.push_back({d3d::DescriptorRangeType::Cbv, 1, 0, 0, 0});
    rs.parameters[0].ranges.push_back({d3d::DescriptorRangeType::Srv, 3, 0, 0, 0});
    rs.parameters[0].ranges.push_back({d3d::DescriptorRangeType::Uav, 2, 0, 0, 0});

    bridge::PipelineLayoutDesc pl;
    std::string report;
    JoinStats stats{};
    JoinOptions opts{};
    opts.binding_arrays = false;  // force ro_pack slot 1 lane_indexed to degrade to scalar
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &cs1, 0}}, &pl, &report, &stats, opts));
    CHECK(report.empty());
    CHECK(pl.ro_pack && pl.st_spill);
    CHECK(pl.groups.size() == 1 && pl.groups[0].bindings.size() == 6);
    CHECK(pl.groups[0].bindings[0].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D));
    CHECK(pl.groups[0].bindings[0].join.cb_index_stride == 1 && pl.groups[0].bindings[0].join.cb_index_parameter == 1 &&
          pl.groups[0].bindings[0].join.cb_index_dword == 0);
    CHECK(pl.groups[0].bindings[1].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Cube));
    CHECK(pl.groups[0].bindings[2].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::CubeArray));
    CHECK(pl.groups[0].bindings[3].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray));
    CHECK(pl.groups[0].bindings[4].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D) &&
          pl.groups[0].bindings[4].entry.storage_format == 40);
    CHECK(pl.groups[0].bindings[5].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim2DArray) &&
          pl.groups[0].bindings[5].entry.storage_format == 22);

    // ro_pack entries: slot 0 stride=1, slot 1 lane_scalar counted in stats, slot 2 unresolved_reason propagated!
    CHECK(pl.ro_pack_entries.size() == 3);
    CHECK(pl.ro_pack_entries[0].join.cb_index_stride == 1 && pl.ro_pack_entries[0].join.cb_index_parameter == 1 &&
          pl.ro_pack_entries[0].join.cb_index_dword == 0);
    CHECK(pl.ro_pack_entries[1].join.cb_index_stride == 1 && pl.ro_pack_entries[1].join.cb_index_parameter == 1 &&
          pl.ro_pack_entries[1].join.cb_index_dword == 1);
    CHECK(pl.ro_pack_entries[2].join.unresolved_reason ==
          static_cast<uint8_t>(UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer));
    CHECK(stats.lane_indexed_bindings == 1u);
    CHECK(stats.unresolved_bindings == 2u);  // ro_pack[2] + st_spill[1]
    CHECK(stats.unresolved_by_reason[static_cast<size_t>(UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer)] == 1u);

    // st_spill entries: slot 0 3D with stride=1, slot 1 2D null/unresolved.
    CHECK(pl.st_spill_entries.size() == 2);
    CHECK(pl.st_spill_entries[0].entry.view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D) &&
          pl.st_spill_entries[0].entry.storage_format == 40 &&
          pl.st_spill_entries[0].join.cb_index_stride == 1 &&
          pl.st_spill_entries[0].join.cb_index_parameter == 1 &&
          pl.st_spill_entries[0].join.cb_index_dword == 0);
    CHECK(pl.st_spill_entries[1].join.shader_register == d3d::kNoIndex);
}

void test_cbv2_index_offset_parse_join_and_eval() {
    static_assert(sizeof(ReflectedBinding) == 20, "ReflectedBinding must stay 20 bytes with cbv_index_offset");
    static_assert(sizeof(StageReflection) <= 64, "StageReflection must stay <= 64 bytes with cbv_index_offset");

    // 1. Parse the exact 2-level CBV-to-CBV JSON schema from the ABI contract (plus sampler heap
    //    and lane_indexed window_base variants).
    const char* json = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x000000000000cb02": {
          "stage": "fragment",
          "bindings": [
            {
              "group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d", "sample_type": "float",
              "source": {
                "cbv_indexed_resource_heap": {
                  "cbv": { "user_sgpr": 9, "table_byte_offset": 0 },
                  "byte_offset": 304,
                  "shift": 5,
                  "bit_offset": 0,
                  "mask": 4294967295,
                  "stride": 32,
                  "cbv_index_offset": {
                    "cbv": { "user_sgpr": 9, "table_byte_offset": 96 },
                    "byte_offset": 120,
                    "bit_offset": 0,
                    "mask": 4294967295,
                    "stride": 304,
                    "index_offset": { "user_sgpr": 14, "stride": 1 }
                  }
                }
              }
            },
            {
              "group": 0, "binding": 1, "kind": "sampler",
              "source": {
                "cbv_indexed_sampler_heap": {
                  "cbv": { "user_sgpr": 10, "root_descriptor": true },
                  "byte_offset": 16,
                  "shift": 4,
                  "stride": 16,
                  "cbv_index_offset": {
                    "cbv": { "user_sgpr": 12, "root_constants": true },
                    "byte_offset": 4,
                    "bit_offset": 8,
                    "mask": 255,
                    "stride": 1
                  }
                }
              }
            },
            {
              "group": 0, "binding": 2, "kind": "texture", "view_dimension": "2d", "sample_type": "float",
              "source": {
                "lane_indexed_resource_heap": {
                  "max_count": 4, "shift": 5, "stride": 32,
                  "window_base": {
                    "cbv": { "user_sgpr": 9, "table_byte_offset": 0 },
                    "byte_offset": 64,
                    "cbv_index_offset": {
                      "cbv": { "user_sgpr": 10, "root_descriptor": true },
                      "byte_offset": 8,
                      "stride": 24,
                      "index_offset": { "user_sgpr": 14, "stride": 4 }
                    }
                  }
                }
              }
            }
          ]
        }
      }
    })";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    CHECK(err.empty());
    CHECK(idx.size() == 1);
    const StageReflection& ps = idx.at(0xcb02);
    CHECK(ps.bindings.size() == 3);
    CHECK(ps.bindings[0].cb_outer_cbv() == ReflectedCbv::Table);
    CHECK(ps.bindings[0].cb_outer_user_sgpr() == 9);
    CHECK(ps.bindings[0].cb_outer_table_byte_offset() == 96);
    CHECK(ps.bindings[0].cb_outer_byte_offset() == 120);
    CHECK(ps.bindings[0].cb_outer_bit_offset() == 0);
    CHECK(ps.bindings[0].cb_outer_mask() == 0xffffffffu);
    CHECK(ps.bindings[0].cb_outer_stride() == 304);
    CHECK(ps.bindings[0].cb_outer_index_user_sgpr() == 14);
    CHECK(ps.bindings[0].cb_outer_index_stride() == 1);
    CHECK(ps.bindings[1].cb_outer_cbv() == ReflectedCbv::RootConstants);
    CHECK(ps.bindings[1].cb_outer_stride() == 1);
    CHECK(ps.bindings[1].cb_outer_bit_offset() == 8 && ps.bindings[1].cb_outer_mask() == 255);
    CHECK(ps.bindings[2].cb_outer_cbv() == ReflectedCbv::RootDescriptor);
    CHECK(ps.bindings[2].cb_outer_stride() == 24 && ps.bindings[2].cb_outer_index_stride() == 4);

    // 2. Join against graphics root signature:
    //    p0: 1 root constant (s8)
    //    p1: CBV_SRV_UAV descriptor table (s9)
    //    p2: root CBV (s10..s11)
    //    p3: 4 root constants (s12..s15)
    d3d::RootSignatureDesc rs;
    rs.flags = d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
               d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed;
    {
        d3d::RootParameterDesc p0{};
        p0.parameter_type = d3d::RootParameterType::Constants32Bit;
        p0.shader_register = 0;
        p0.num_32bit_values = 1;
        rs.parameters.push_back(p0);
        d3d::RootParameterDesc p1{};
        p1.parameter_type = d3d::RootParameterType::DescriptorTable;
        p1.ranges.push_back({d3d::DescriptorRangeType::Cbv, 4, 1, 0, 0});
        rs.parameters.push_back(p1);
        d3d::RootParameterDesc p2{};
        p2.parameter_type = d3d::RootParameterType::Cbv;
        p2.shader_register = 5;
        rs.parameters.push_back(p2);
        d3d::RootParameterDesc p3{};
        p3.parameter_type = d3d::RootParameterType::Constants32Bit;
        p3.shader_register = 6;
        p3.num_32bit_values = 4;
        rs.parameters.push_back(p3);
    }

    bridge::PipelineLayoutDesc pl;
    std::string report;
    JoinStats stats{};
    JoinOptions opts{};
    opts.binding_arrays = true;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &ps, 0}}, &pl, &report, &stats, opts));
    CHECK(report.empty());
    CHECK(pl.groups.size() == 1 && pl.groups[0].bindings.size() == 3);

    const auto& j0 = pl.groups[0].bindings[0].join;
    CHECK(j0.heap == d3d::HeapAccess::Resource);
    CHECK(j0.heap_index_source == d3d::HeapIndexSource::CbTable && j0.heap_index_parameter == 1 &&
          j0.cb_table_slot == 0 && j0.cb_byte_offset == 304 && j0.cb_index_stride == 0);
    CHECK(j0.cb_outer_source == d3d::HeapIndexSource::CbTable && j0.cb_outer_parameter == 1 &&
          j0.cb_outer_table_slot == 3 && j0.cb_outer_byte_offset == 120 && j0.cb_outer_stride == 304);
    CHECK(j0.cb_outer_index_parameter == 3 && j0.cb_outer_index_dword == 2 && j0.cb_outer_index_stride == 1);

    const auto& j1 = pl.groups[0].bindings[1].join;
    CHECK(j1.heap == d3d::HeapAccess::Sampler);
    CHECK(j1.heap_index_source == d3d::HeapIndexSource::CbRootDescriptor && j1.heap_index_parameter == 2);
    CHECK(j1.cb_outer_source == d3d::HeapIndexSource::CbRootConstants && j1.cb_outer_parameter == 3 &&
          j1.cb_outer_byte_offset == 4 && j1.cb_outer_bit_offset == 8 && j1.cb_outer_mask == 255 &&
          j1.cb_outer_stride == 1 && j1.cb_outer_index_stride == 0);

    const auto& j2 = pl.groups[0].bindings[2].join;
    CHECK(j2.array_size == 4 && j2.cb_outer_source == d3d::HeapIndexSource::CbRootDescriptor &&
          j2.cb_outer_parameter == 2 && j2.cb_outer_byte_offset == 8 && j2.cb_outer_stride == 24 &&
          j2.cb_outer_index_parameter == 3 && j2.cb_outer_index_dword == 2 && j2.cb_outer_index_stride == 4);

    // 3. Build BindGroupPlan directly from the joined ShaderBindings (end-to-end verification).
    d3d::RootSignature compiled_rs;
    CHECK(d3d::RootSignature::build(rs, &compiled_rs).ok());
    std::vector<d3d::ShaderBinding> sbs{j0, j1, j2};
    d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(compiled_rs, sbs, d3d::WebGpuStage::Fragment);
    CHECK(plan.unresolved_count() == 0);

    // 4. Reject mutual exclusion, nested cbv_index_offset, invalid outer strides, and bad bounds at parse time.
    const char* bad_docs[] = {
        // Both index_offset and cbv_index_offset on inner CBV:
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"index_offset":{"user_sgpr":14,"stride":4},"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":304}}}}]}}})",
        // Nested cbv_index_offset (depth 2):
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":304,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":128},"byte_offset":0,"stride":4}}}}}]}}})",
        // Invalid outer stride = 0, 2, 306:
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":0}}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":2}}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":306}}}}]}}})",
        // Unaligned outer byte_offset, bit_offset >= 32, mask == 0, invalid outer index_offset stride:
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":2,"stride":4}}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"bit_offset":32,"stride":4}}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"mask":0,"stride":4}}}}]}}})",
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"shift":5,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":4,"index_offset":{"user_sgpr":14,"stride":3}}}}}]}}})",
        // Mutual exclusion on lane_indexed window_base:
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"lane_indexed_resource_heap":{"max_count":4,"shift":5,"window_base":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":0,"index_offset":{"user_sgpr":14,"stride":1},"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":0,"stride":4}}}}}]}}})",
    };
    for (const char* bad_doc : bad_docs) {
        StageReflectionIndex bad;
        err.clear();
        CHECK(!parse_stage_reflection_json(bad_doc, &bad, &err));
        CHECK(!err.empty());
    }

    // 5. Programmatic mutual exclusion is rejected cleanly by join_pipeline_layout.
    StageReflection bad_prog = ps;
    bad_prog.bindings[0].set_cb_index_user_sgpr(14);
    bad_prog.bindings[0].set_cb_index_stride(4);
    bridge::PipelineLayoutDesc pl_bad;
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &bad_prog, 0}}, &pl_bad, &report));
    CHECK(report.find("mutually exclusive") != std::string::npos);

    // 6. Cross-stage disagreement on cbv_index_offset is detected by join_pipeline_layout.
    StageReflection vs_other = ps;
    vs_other.stage = ReflectedStage::Vertex;
    vs_other.bindings[0].set_cb_outer_stride(16);
    report.clear();
    CHECK(!join_pipeline_layout(rs, false,
                                {{GpuShaderStageBits::Vertex, &vs_other, 0}, {GpuShaderStageBits::Fragment, &ps, 0}},
                                &pl_bad, &report));
    CHECK(report.find("disagree") != std::string::npos);
}

void test_mesh_compute_dyn_heap_layout_join() {
    d3d::RootSignatureDesc rs;

    StageReflection ms;
    ms.stage = ReflectedStage::Compute;
    ms.has_mesh_output = true;
    ms.has_dyn_heap = true;
    ms.mesh_output = {64, 64, 8};

    // Mesh-compute stages join against a graphics root signature (`compute=false`) while running
    // with Compute visibility; dyn_heap must be accepted there (#3380).
    bridge::PipelineLayoutDesc pl;
    std::string report;
    CHECK(join_pipeline_layout(rs, /*compute=*/false, {{GpuShaderStageBits::Compute, &ms, 0}}, &pl, &report));
    CHECK(pl.dyn_heap && !pl.dyn_heap_arena1);
    CHECK(pl.groups.size() <= dyn_heap::kBindGroup);
    ms.has_dyn_heap_arena1 = true;
    bridge::PipelineLayoutDesc pl2;
    CHECK(join_pipeline_layout(rs, /*compute=*/false, {{GpuShaderStageBits::Compute, &ms, 0}}, &pl2, &report));
    CHECK(pl2.dyn_heap && pl2.dyn_heap_arena1);

    // Fragment/vertex stages must still be rejected for dyn_heap.
    StageReflection fs;
    fs.stage = ReflectedStage::Fragment;
    fs.has_dyn_heap = true;
    bridge::PipelineLayoutDesc pl_bad;
    report.clear();
    CHECK(!join_pipeline_layout(rs, /*compute=*/false, {{GpuShaderStageBits::Fragment, &fs, 0}}, &pl_bad, &report));
    CHECK(report.find("dyn_heap stage: compute only") != std::string::npos);

    // Mixed compute + fragment stages must also be rejected for dyn_heap.
    fs.has_dyn_heap = false;
    report.clear();
    CHECK(!join_pipeline_layout(rs, /*compute=*/false,
                                {{GpuShaderStageBits::Compute, &ms, 0}, {GpuShaderStageBits::Fragment, &fs, 0}},
                                &pl_bad, &report));
    CHECK(report.find("dyn_heap stage: compute only") != std::string::npos);
}

void test_cube_array_heap_sidecar_join_and_registry() {
    namespace cah = playgta6::gpu::cube_array_heap;
    // 1. Parse sidecar JSON with cube-array lane_indexed_resource_heap + cube_array_lut.
    const char* doc = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0xfeed0001": {"stage": "fragment", "bindings": [
        {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "cube-array",
         "source": {"lane_indexed_resource_heap": {"max_count": 256, "shift": 5, "stride": 32}}},
        {"group": 0, "binding": 1, "kind": "read_only_storage",
         "source": {"cube_array_lut": true}},
        {"group": 0, "binding": 2, "kind": "texture", "view_dimension": "2d",
         "source": {"lane_indexed_resource_heap": {"max_count": 256, "shift": 5, "stride": 32}}}
      ]}
    }})";
    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(doc, &idx, &err));
    CHECK(err.empty());
    const StageReflection& fs = idx.at(0xfeed0001ull);
    CHECK(fs.bindings.size() == 3);
    CHECK(fs.bindings[0].source == ReflectedSource::LaneIndexedResourceHeap);
    CHECK(fs.bindings[0].view_dimension == GpuTextureViewDimension::CubeArray);
    CHECK(fs.bindings[1].source == ReflectedSource::CubeArrayLut);
    CHECK(fs.bindings[1].kind == ReflectedBindingKind::ReadOnlyStorage);

    // 2. Join with standard WebGPU 1.0 (binding_arrays = false):
    //    - cube-array texture gets kCubeArrayHeapStorageFormatTag on storage_format
    //    - cube_array_lut gets kCubeArrayLutViewDimTag on view_dimension and stays resolved
    //    - non-cube 2d lane_indexed_resource_heap stays untagged (storage_format == 0)
    d3d::RootSignatureDesc rs;
    rs.flags = 0x400u;  // D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
    bridge::PipelineLayoutDesc layout;
    std::string report;
    JoinStats stats;
    JoinOptions opts;
    opts.binding_arrays = false;
    CHECK(join_pipeline_layout(rs, false, {{GpuShaderStageBits::Fragment, &fs}}, &layout, &report, &stats, opts));
    CHECK(report.empty());
    CHECK(stats.unresolved_bindings == 0);
    CHECK(layout.groups.size() == 1);
    const bridge::LayoutBinding* b0 = nullptr;
    const bridge::LayoutBinding* b1 = nullptr;
    const bridge::LayoutBinding* b2 = nullptr;
    for (const auto& b : layout.groups[0].bindings) {
        if (b.entry.binding == 0) b0 = &b;
        if (b.entry.binding == 1) b1 = &b;
        if (b.entry.binding == 2) b2 = &b;
    }
    CHECK(b0 != nullptr && b0->entry.view_dimension == static_cast<std::uint8_t>(GpuTextureViewDimension::CubeArray) &&
          b0->entry.storage_format == cah::kCubeArrayHeapStorageFormatTag);
    CHECK(b1 != nullptr && b1->entry.type == static_cast<std::uint8_t>(GpuBindingLayoutType::Buffer) &&
          b1->entry.binding_type == static_cast<std::uint8_t>(GpuBufferBindingType::ReadOnlyStorage) &&
          b1->entry.view_dimension == cah::kCubeArrayLutViewDimTag &&
          b1->join.shader_register == UINT32_MAX);
    CHECK(b2 != nullptr && b2->entry.storage_format == 0u);

    // 3. GFX10 cube T# filter + CubeHeapRegistry dedup / generation monotonicity.
    std::uint32_t words[16] = {};
    // Slot 0: ImageType::Tex2D (9), plausible_image (w2 >> 30 == 2)
    words[2] = (2u << 30);
    words[3] = (9u << 28);
    // Slot 1: ImageType::Cube (11), plausible_image (w2 >> 30 == 2)
    words[8 + 0] = 0x100u;
    words[8 + 2] = (2u << 30);
    words[8 + 3] = (11u << 28);
    std::vector<std::uint32_t> candidates;
    const std::uint64_t h1 = cah::hash_cube_tsharp_words(
        reinterpret_cast<const std::uint8_t*>(words), 2u, 32u, &candidates);
    CHECK(h1 != 0u && candidates.size() == 1u && candidates[0] == 1u);

    cah::CubeHeapRegistry::global().reset();
    std::vector<cah::CubeHeapSlot> slots;
    slots.push_back(cah::CubeHeapSlot{7u, 1001u, 10u, 0u, 8u, 0u});
    slots.push_back(cah::CubeHeapSlot{42u, 1002u, 10u, 0u, 8u, 0u});
    const std::uint64_t gen1 = cah::CubeHeapRegistry::global().publish(1u, slots);
    auto snap1 = cah::CubeHeapRegistry::global().latest();
    CHECK(snap1 != nullptr && snap1->generation == gen1 && snap1->max_slot == 42u && snap1->slots.size() == 2u);
    // Identical publish must deduplicate and keep the same generation.
    const std::uint64_t gen2 = cah::CubeHeapRegistry::global().publish(1u, slots);
    CHECK(gen2 == gen1);
    // Changing a slot must advance generation.
    slots.push_back(cah::CubeHeapSlot{99u, 1003u, 95u, 0u, 9u, 0u});
    const std::uint64_t gen3 = cah::CubeHeapRegistry::global().publish(1u, slots);
    auto snap3 = cah::CubeHeapRegistry::global().latest();
    CHECK(gen3 == gen1 + 1u && snap3 != nullptr && snap3->max_slot == 99u && snap3->slots.size() == 3u);

    // Placed-heap T# hash cache invalidation: clears placed_hash_matches without dropping latest().
    cah::CubeHeapRegistry::global().mark_placed_scanned(1u, h1);
    CHECK(cah::CubeHeapRegistry::global().placed_hash_matches(1u, h1));
    cah::CubeHeapRegistry::global().invalidate_placed_scan();
    CHECK(!cah::CubeHeapRegistry::global().placed_hash_matches(1u, h1));
    auto snap_after_inv = cah::CubeHeapRegistry::global().latest();
    CHECK(snap_after_inv != nullptr && snap_after_inv->generation == gen3);
    cah::CubeHeapRegistry::global().reset();
}

void test_dxbc_isg1_reordered_positional_vertex_join() {
    struct Entry { const char* name; uint32_t idx, sv, reg; uint8_t rw; };
    const Entry entries[] = {
        {"POSITION", 0, 0, 0, 0x7}, {"COLOR", 0, 0, 1, 0xF}, {"NORMAL", 0, 0, 2, 0x7},
        {"TANGENT", 0, 0, 3, 0xF}, {"TEXCOORD", 0, 0, 4, 0x3}, {"BLENDWEIGHT", 0, 0, 5, 0xF},
        {"BLENDINDICES", 0, 0, 6, 0xF}, {"TEXCOORD", 1, 0, 7, 0x0}, {"SV_VertexID", 0, 6, 8, 0x1},
    };
    const uint32_t n = static_cast<uint32_t>(std::size(entries));
    std::vector<uint8_t> chunk(8u + n * 32u, 0);
    auto put32 = [](std::vector<uint8_t>& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); };
    put32(chunk, 0, n);
    put32(chunk, 4, 8u);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t name_off = static_cast<uint32_t>(chunk.size());
        chunk.insert(chunk.end(), entries[i].name, entries[i].name + std::strlen(entries[i].name) + 1);
        const size_t base = 8u + i * 32u;
        put32(chunk, base + 4, name_off); put32(chunk, base + 8, entries[i].idx);
        put32(chunk, base + 12, entries[i].sv); put32(chunk, base + 20, entries[i].reg);
        chunk[base + 24] = 0xF; chunk[base + 25] = entries[i].rw;
    }
    std::vector<uint8_t> dxbc(44u + chunk.size(), 0);
    std::memcpy(dxbc.data(), "DXBC", 4);
    put32(dxbc, 24, static_cast<uint32_t>(dxbc.size())); put32(dxbc, 28, 1u); put32(dxbc, 32, 36u);
    std::memcpy(dxbc.data() + 36, "ISG1", 4); put32(dxbc, 40, static_cast<uint32_t>(chunk.size()));
    std::memcpy(dxbc.data() + 44, chunk.data(), chunk.size());
    std::vector<ReflectedInputSemantic> sem;
    CHECK(dxbc_isg::parse_dxbc_input_signature(dxbc.data(), dxbc.size(), &sem));
    CHECK(sem.size() == 7u && sem[1].name == "COLOR" && sem[4].name == "TEXCOORD" && sem[6].name == "BLENDINDICES");
    StageReflection vs;
    for (uint16_t loc = 0; loc < 7u; ++loc) {
        ReflectedVertexInput vi{}; vi.location = loc; vi.positional = true;
        vi.component_type = (loc == 6u) ? ReflectedComponentType::U32 : ReflectedComponentType::F32;
        vi.components = static_cast<uint8_t>((loc == 4u) ? 2u : (loc == 0u || loc == 2u ? 3u : 4u));
        vs.vertex_inputs.push_back(vi);
    }
    const pso::D3D12InputElementDesc els[7] = {
        {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
        {"NORMAL", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 12, pso::D3D12InputClassification::PerVertexData, 0},
        {"TANGENT", 0, pso::DxgiFormat::R32G32B32A32_FLOAT, 0, 24, pso::D3D12InputClassification::PerVertexData, 0},
        {"BLENDWEIGHT", 0, pso::DxgiFormat::R8G8B8A8_UNORM, 0, 40, pso::D3D12InputClassification::PerVertexData, 0},
        {"BLENDINDICES", 0, pso::DxgiFormat::R8G8B8A8_UINT, 0, 44, pso::D3D12InputClassification::PerVertexData, 0},
        {"COLOR", 0, pso::DxgiFormat::R8G8B8A8_UNORM, 0, 48, pso::D3D12InputClassification::PerVertexData, 0},
        {"TEXCOORD", 0, pso::DxgiFormat::R32G32_FLOAT, 0, 52, pso::D3D12InputClassification::PerVertexData, 0},
    };
    std::vector<pso::VertexInputFetch> fetches;
    std::string err;
    CHECK(!join_vertex_inputs(vs, els, 7u, &fetches, &err));
    CHECK(join_vertex_inputs(vs, els, 7u, &fetches, &err, nullptr, sem.data(), static_cast<uint32_t>(sem.size())));
    CHECK(fetches.size() == 7u && fetches[1].offset == 48u && fetches[4].offset == 52u && fetches[6].offset == 44u);
    CHECK(fetches[4].format == pso::WgpuVertexFormat::Float32x2 && fetches[6].format == pso::WgpuVertexFormat::Uint8x4);
}

int main() {
    test_cube_array_heap_sidecar_join_and_registry();
    test_mesh_compute_dyn_heap_layout_join();
    test_cbv2_index_offset_parse_join_and_eval();
    test_3d_compute_ro_pack_st_spill_stride1_and_dedup_parity();
    test_st_spill_sidecar_and_layout_join();
    test_rect_list_expanded_sidecar_and_layout_join();
    test_ro_pack_sidecar_and_layout_join();
    test_rt_arena_bindings();
    test_mesh_output();
    test_parse();
    test_user_data_rule();
    test_contained_sgpr_and_bitcast_vertex();
    test_vertex_join();
    test_vertex_join_wide_fetch();
    test_vertex_default_inputs();
    test_vertex_sub_element_inference();
    test_layout_join();
    test_plan_direct_slot();
    test_heap_sources();
    test_cbv_indexed_heap_sources();
    test_lane_indexed_heap_sources();
    test_s63_lane_indexed_sidecar();
    test_inline_sampler();
    test_legacy_fragment_binding_shift();
    test_root_descriptor_over_table();
    test_unresolved_source();
    test_g83_unresolved_and_multistage();
    test_g83_heap_strides_and_arrays();
    test_g83_mesh_and_rt_group3_joins();
    test_per_stage_user_data_base_and_shifted_fallback();
    test_fragment_high_bindings_64_to_95();
    test_sampler_table_16_byte_slots();
    test_wide_rs_covered_shifted_user_data_base();
    test_cbv_indexed_root_constants_and_table_coercion();
    test_vertex_join_and_pso_completeness();
    test_sm66_implicit_heap_sgprs();
    test_interstage_location_remaps();
    test_large_sidecar_streaming_and_edge_cases();
    test_fssm_positional_vertex_inputs();
    test_unresolved_reason_preservation_and_tracking();
    test_cbv_root_index_offset();
    test_cbv_root_index_offset_byte_stride();
    test_compact_stage_reflection_memory_and_concurrency();
    test_dxbc_isg1_reordered_positional_vertex_join();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_stage_reflection: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_stage_reflection: all checks passed\n");
    return 0;
}
