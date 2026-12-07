// Eager PSO compile (runtime/gpu/eager_pso.h): the predicted pipeline is created at PSO creation, the first
// draw / dispatch with the same key is a cache hit, a draw with another key is a counted miss. Synthetic PSOs.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/eager_pso.h"
#include "gpu/pso_cache.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_eager_pso.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace pso = playgta6::gpu::pso;
namespace d3d = playgta6::gpu::d3d12_state;
namespace eager = playgta6::gpu::eager_pso;

std::vector<GpuOpcode> opcodes(const gpu::CommandEncoder& enc, std::vector<std::vector<uint8_t>>* payloads = nullptr) {
    std::vector<GpuOpcode> out;
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + off, sizeof(h));
        off += sizeof(h);
        out.push_back(static_cast<GpuOpcode>(h.opcode));
        if (payloads != nullptr) {
            payloads->emplace_back(enc.data() + off, enc.data() + off + h.payload_bytes);
        }
        off += h.payload_bytes;
    }
    return out;
}

size_t count_op(const gpu::CommandEncoder& enc, GpuOpcode op) {
    size_t n = 0;
    for (GpuOpcode o : opcodes(enc)) {
        n += o == op ? 1 : 0;
    }
    return n;
}

template <typename T>
bool first_payload(const gpu::CommandEncoder& enc, GpuOpcode op, T* out) {
    std::vector<std::vector<uint8_t>> payloads;
    const std::vector<GpuOpcode> ops = opcodes(enc, &payloads);
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ops[i] == op && payloads[i].size() >= sizeof(T)) {
            std::memcpy(out, payloads[i].data(), sizeof(T));
            return true;
        }
    }
    return false;
}

bridge::BridgeOptions make_options() {
    bridge::BridgeOptions o;
    auto next = std::make_shared<std::atomic<uint32_t>>(1000u);
    o.id_allocator = [next] { return next->fetch_add(1u, std::memory_order_relaxed); };
    return o;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t count,
                               bool shader_visible) {
    d3d::DescriptorHeapDesc desc;
    desc.type = type;
    desc.num_descriptors = count;
    desc.flags = shader_visible ? d3d::DescriptorHeapFlags::ShaderVisible : d3d::DescriptorHeapFlags::None;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok);
    return heap;
}

// One color + depth target, a UAV table root signature, a graphics PSO (VS + PS, one float3 attribute,
// tight stride 12) and a compute PSO.
struct Scene {
    static constexpr uint32_t kRtv = 100;
    static constexpr uint32_t kDsv = 101;
    static constexpr uint32_t kUav = 200;
    static constexpr uint32_t kVertexBuffer = 201;
    static constexpr uint64_t kVsId = 0x1001;
    static constexpr uint64_t kPsId = 0x2001;
    static constexpr uint64_t kCsId = 0x3001;

    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::StateBridgeDevice device;
    d3d::DescriptorHeap* rtv_heap = nullptr;
    d3d::DescriptorHeap* dsv_heap = nullptr;
    d3d::DescriptorHeap* uav_heap = nullptr;
    d3d::RootSignature root_signature;
    pso::D3D12GraphicsPsoDesc graphics_desc{};

    Scene() : device(heaps, make_options(), &states) {
        rtv_heap = make_heap(heaps, d3d::DescriptorHeapType::Rtv, 1, false);
        dsv_heap = make_heap(heaps, d3d::DescriptorHeapType::Dsv, 1, false);
        uav_heap = make_heap(heaps, d3d::DescriptorHeapType::CbvSrvUav, 1, true);
        device.register_texture(kRtv, {pso::DxgiFormat::B8G8R8A8_UNORM, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D,
                                       false});
        device.register_texture(kDsv, {pso::DxgiFormat::D32_FLOAT, 64, 64, 1, 1, 1, GpuTextureDimension::Dim2D, false});
        device.register_buffer(kUav, 0x10000000ull, 65536);
        device.register_shader_module(kVsId, 10);
        device.register_shader_module(kPsId, 11);
        device.register_shader_module(kCsId, 12);

        d3d::ViewDesc rtv;
        rtv.format = static_cast<uint32_t>(pso::DxgiFormat::B8G8R8A8_UNORM);
        rtv.dimension = d3d::ViewDimension::Texture2D;
        CHECK(heaps.create_render_target_view(kRtv, &rtv, rtv_heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::ViewDesc dsv;
        dsv.format = static_cast<uint32_t>(pso::DxgiFormat::D32_FLOAT);
        dsv.dimension = d3d::DsvDimension::Texture2D;
        CHECK(heaps.create_depth_stencil_view(kDsv, &dsv, dsv_heap->cpu_handle(0)) == d3d::Status::Ok);
        d3d::ViewDesc uav;
        uav.dimension = d3d::ViewDimension::Buffer;
        uav.num_elements = 1024;
        uav.structure_byte_stride = 16;
        CHECK(heaps.create_unordered_access_view(kUav, 0, &uav, uav_heap->cpu_handle(0)) == d3d::Status::Ok);

        d3d::RootSignatureDesc rs;
        d3d::RootParameterDesc param;
        param.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc range;
        range.range_type = d3d::DescriptorRangeType::Uav;
        range.num_descriptors = 1;
        param.ranges.push_back(range);
        rs.parameters.push_back(param);
        CHECK(d3d::RootSignature::build(rs, &root_signature).ok());

        bridge::PipelineLayoutDesc layout;
        layout.content_id = 0xAA01;
        bridge::GroupLayoutDesc g0;
        g0.content_id = 0xBB01;
        bridge::LayoutBinding b{};
        b.entry.binding = 0;
        b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
        b.join.binding = 0;
        b.join.register_class = d3d::DescriptorRangeType::Uav;
        b.join.shader_register = 0;
        g0.bindings.push_back(b);
        layout.groups.push_back(g0);
        device.register_pipeline_layout(kVsId, kPsId, layout);
        layout.content_id = 0xAA02;
        layout.groups[0].content_id = 0xBB02;
        layout.groups[0].bindings[0].entry.visibility = GpuShaderStageBits::Compute;
        device.register_pipeline_layout(kCsId, 0, layout);

        static const pso::D3D12InputElementDesc kElements[] = {
            {"POSITION", 0, pso::DxgiFormat::R32G32B32_FLOAT, 0, 0, pso::D3D12InputClassification::PerVertexData, 0},
        };
        graphics_desc.root_signature_id = 1;
        graphics_desc.vs = kVsId;
        graphics_desc.ps = kPsId;
        graphics_desc.pInputElementDescs = kElements;
        graphics_desc.NumInputElements = 1;
        graphics_desc.NumRenderTargets = 1;
        graphics_desc.RTVFormats[0] = pso::DxgiFormat::B8G8R8A8_UNORM;
        graphics_desc.DSVFormat = pso::DxgiFormat::D32_FLOAT;
    }

    void draw(bridge::CommandListBridge& list, bridge::GraphicsPipelineState* state, uint32_t stride,
              pso::D3DPrimitiveTopology topology = pso::D3DPrimitiveTopology::TriangleList) {
        d3d::DescriptorHeap* visible[] = {uav_heap};
        CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
        CHECK(list.SetGraphicsRootSignature(&root_signature) == d3d::Status::Ok);
        list.SetPipelineState(state);
        CHECK(list.SetGraphicsRootDescriptorTable(0, uav_heap->gpu_handle(0)) == d3d::Status::Ok);
        list.IASetPrimitiveTopology(topology);
        const gpu::d3d12_xs::D3D12VertexBufferView vb{kVertexBuffer, 0, 144, stride};
        list.IASetVertexBuffers(0, 1, &vb);
        const d3d::CpuDescriptorHandle rtv = rtv_heap->cpu_handle(0);
        const d3d::CpuDescriptorHandle dsv = dsv_heap->cpu_handle(0);
        list.OMSetRenderTargets(1, &rtv, false, &dsv);
        const pso::D3D12Viewport vp{0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
        list.RSSetViewports(1, &vp);
        list.DrawInstanced(3, 1, 0, 0);
    }
};

void submit_into(gpu::CommandEncoder* sink, gpu::CommandEncoder& enc) {
    sink->append_raw(enc.data(), enc.size());
}

// Eager request at PSO creation; a first draw with the PSO's own state reuses the pipeline (no second
// CreateRenderPipeline2, SetPipeline of the eager id) and counts one hit, once.
void test_graphics_eager_then_hit() {
    eager::reset_stats();
    Scene scene;
    auto state = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    CHECK(state != nullptr && state->diagnostics() == 0);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(count_op(submitted, GpuOpcode::CreateRenderPipeline2) == 1);
    GpuCreateRenderPipeline2Payload created{};
    CHECK(first_payload(submitted, GpuOpcode::CreateRenderPipeline2, &created));
    CHECK(created.id != 0);
    CHECK(created.key.color_target_count == 1);
    CHECK(created.key.depth_stencil.format != static_cast<uint8_t>(pso::WgpuTextureFormat::Undefined));
    CHECK(created.key.vertex_buffers[0].array_stride == 12);
    CHECK(eager::stats().emitted_graphics == 1);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.draw(list, state.get(), 12);
    scene.draw(list, state.get(), 12);
    list.Close();
    CHECK(list.stats().draws == 2);
    CHECK(count_op(enc, GpuOpcode::CreateRenderPipeline2) == 0);
    GpuSetPipelinePayload set{};
    CHECK(first_payload(enc, GpuOpcode::SetPipeline, &set));
    CHECK(set.pipeline_id == created.id);
    const eager::Stats s = eager::stats();
    CHECK(s.first_uses == 1);
    CHECK(s.hit == 1);
    CHECK(s.miss == 0);
}

// A first draw with a vertex stride other than the tight one needs another pipeline: one miss, by vertex.
void test_graphics_miss_by_vertex_stride() {
    eager::reset_stats();
    Scene scene;
    auto state = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.draw(list, state.get(), 16);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateRenderPipeline2) == 1);
    const eager::Stats s = eager::stats();
    CHECK(s.first_uses == 1);
    CHECK(s.hit == 0);
    CHECK(s.miss == 1);
    CHECK(s.miss_by[4] == 1);  // MissBits::Vertex
    CHECK(s.miss_by[0] == 0 && s.miss_by[1] == 0 && s.miss_by[2] == 0);
}

// A second PSO with the same state shares the pipeline: nothing is emitted again.
void test_graphics_shared_pipeline() {
    eager::reset_stats();
    Scene scene;
    auto a = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    auto b = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*a, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    scene.device.emit_eager_pipeline(*b, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(count_op(submitted, GpuOpcode::CreateRenderPipeline2) == 1);
    CHECK(eager::stats().emitted_graphics == 1);
    CHECK(eager::stats().shared == 1);
}

// An unknown shader cannot be predicted: skipped, nothing submitted.
void test_graphics_unknown_shader_skipped() {
    eager::reset_stats();
    Scene scene;
    pso::D3D12GraphicsPsoDesc desc = scene.graphics_desc;
    desc.ps = 0x9999;
    auto state = scene.device.create_graphics_pipeline_state(desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(submitted.size() == 0);
    CHECK(eager::stats().skipped == 1);
}

// Compute: the key is complete at creation; the first dispatch emits no CreateComputePipeline2 and hits.
void test_compute_eager_then_hit() {
    eager::reset_stats();
    Scene scene;
    pso::D3D12ComputePsoDesc desc{};
    desc.root_signature_id = 1;
    desc.cs = Scene::kCsId;
    auto state = scene.device.create_compute_pipeline_state(desc, &scene.root_signature);
    CHECK(state != nullptr && state->pipeline_id() != 0);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(count_op(submitted, GpuOpcode::CreateComputePipeline2) == 1);
    CHECK(eager::stats().emitted_compute == 1);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    d3d::DescriptorHeap* visible[] = {scene.uav_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&scene.root_signature) == d3d::Status::Ok);
    list.SetComputePipelineState(state.get());
    CHECK(list.SetComputeRootDescriptorTable(0, scene.uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Dispatch(1, 1, 1);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateComputePipeline2) == 0);
    const eager::Stats s = eager::stats();
    CHECK(s.first_uses == 1);
    CHECK(s.hit == 1);
    CHECK(s.miss == 0);
}

// Pure helpers: the predicted variant carries the PSO's targets; key_diff names the differing parts.
void test_predicted_variant_and_key_diff() {
    pso::D3D12GraphicsPsoDesc desc{};
    desc.NumRenderTargets = 2;
    desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    desc.RTVFormats[1] = pso::DxgiFormat::R16G16B16A16_FLOAT;
    desc.DSVFormat = pso::DxgiFormat::D32_FLOAT;
    const pso::GraphicsPsoTranslation t = pso::translate_graphics_pso(desc);
    const pso::PipelineVariantState v = eager::predicted_variant(t);
    CHECK((v.flags & pso::VariantFlags::BoundTargets) != 0);
    CHECK(v.num_render_targets == 2);
    CHECK(v.rtv_formats[1] == pso::DxgiFormat::R16G16B16A16_FLOAT);
    CHECK(v.dsv_format == pso::DxgiFormat::D32_FLOAT);
    CHECK(v.sample_count == 1);
    CHECK(v.bound_vertex_slots == 0);

    pso::GraphicsPipelineKey a{};
    pso::GraphicsPipelineKey b{};
    CHECK(eager::key_diff(a, b) == 0);
    b.depth_stencil.format = pso::WgpuTextureFormat::Depth32Float;
    b.vertex_buffers[0].array_stride = 16;
    CHECK(eager::key_diff(a, b) == (eager::MissBits::Depth | eager::MissBits::Vertex));
    b = a;
    b.reserved = 1;
    CHECK(eager::key_diff(a, b) == eager::MissBits::Other);
}

// At most max_outstanding requests wait for their first draw: the next PSO sends nothing (dropped) and its
// first draw creates the pipeline lazily; a first use frees a slot for the next PSO.
void test_graphics_cap_drops_and_frees() {
    eager::reset_stats();
    eager::configure({true, nullptr, 1});
    Scene scene;
    pso::D3D12GraphicsPsoDesc other = scene.graphics_desc;
    other.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    auto a = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    auto b = scene.device.create_graphics_pipeline_state(other, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*a, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    scene.device.emit_eager_pipeline(*b, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(count_op(submitted, GpuOpcode::CreateRenderPipeline2) == 1);
    eager::Stats s = eager::stats();
    CHECK(s.emitted_graphics == 1 && s.dropped == 1 && s.outstanding == 1);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.draw(list, a.get(), 12);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateRenderPipeline2) == 0);
    CHECK(eager::stats().outstanding == 0);
    auto c = scene.device.create_graphics_pipeline_state(other, &scene.root_signature);
    scene.device.emit_eager_pipeline(*c, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(count_op(submitted, GpuOpcode::CreateRenderPipeline2) == 2);
    s = eager::stats();
    CHECK(s.emitted_graphics == 2 && s.dropped == 1 && s.outstanding == 1);
    c.reset();  // destroyed before its first draw: the slot is free again
    CHECK(eager::stats().outstanding == 0);
    eager::configure({false, nullptr});
}

// A dropped PSO compiles lazily: its first draw emits the creation packet and is not counted as a use.
void test_graphics_dropped_compiles_lazily() {
    eager::reset_stats();
    eager::configure({true, nullptr, 0});
    Scene scene;
    auto state = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    CHECK(submitted.size() == 0);
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.draw(list, state.get(), 12);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateRenderPipeline2) == 1);
    const eager::Stats s = eager::stats();
    CHECK(s.dropped == 1 && s.first_uses == 0 && s.emitted_graphics == 0);
    eager::configure({false, nullptr});
}

// A device recovery after the eager request: the first draw sends the creation packet again (once), the
// first draw of a PSO already drawn before the recovery does not.
void test_graphics_rerequest_after_recovery() {
    eager::reset_stats();
    Scene scene;
    pso::D3D12GraphicsPsoDesc other = scene.graphics_desc;
    other.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    auto drawn = scene.device.create_graphics_pipeline_state(other, &scene.root_signature);
    auto state = scene.device.create_graphics_pipeline_state(scene.graphics_desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*drawn, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    GpuCreateRenderPipeline2Payload created{};
    CHECK(first_payload(submitted, GpuOpcode::CreateRenderPipeline2, &created));
    {
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(scene.device, enc);
        list.SetPipelineState(drawn.get());
        list.Close();
    }
    std::vector<std::string> lines;
    eager::configure({true, [&](const std::string& l) { lines.push_back(l); }});
    eager::note_device_recovered();
    CHECK(!lines.empty() && lines.back().find("recoveries=") != std::string::npos);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    scene.draw(list, state.get(), 12);
    scene.draw(list, state.get(), 12);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateRenderPipeline2) == 1);
    GpuCreateRenderPipeline2Payload again{};
    CHECK(first_payload(enc, GpuOpcode::CreateRenderPipeline2, &again));
    GpuSetPipelinePayload set{};
    CHECK(first_payload(enc, GpuOpcode::SetPipeline, &set));
    CHECK(again.id == set.pipeline_id && again.id != created.id);  // the eager id of `state`, not of `drawn`
    const eager::Stats s = eager::stats();
    CHECK(s.rerequested == 1 && s.hit >= 1 && s.recoveries >= 1);
    eager::configure({false, nullptr});
}

// Compute: the first dispatch after a recovery sends CreateComputePipeline2 again.
void test_compute_rerequest_after_recovery() {
    eager::reset_stats();
    Scene scene;
    pso::D3D12ComputePsoDesc desc{};
    desc.root_signature_id = 1;
    desc.cs = Scene::kCsId;
    auto state = scene.device.create_compute_pipeline_state(desc, &scene.root_signature);
    gpu::CommandEncoder submitted;
    scene.device.emit_eager_pipeline(*state, [&](gpu::CommandEncoder& e) { submit_into(&submitted, e); });
    eager::note_device_recovered();
    gpu::CommandEncoder enc;
    bridge::CommandListBridge list(scene.device, enc);
    d3d::DescriptorHeap* visible[] = {scene.uav_heap};
    CHECK(list.SetDescriptorHeaps(1, visible) == d3d::Status::Ok);
    CHECK(list.SetComputeRootSignature(&scene.root_signature) == d3d::Status::Ok);
    list.SetComputePipelineState(state.get());
    CHECK(list.SetComputeRootDescriptorTable(0, scene.uav_heap->gpu_handle(0)) == d3d::Status::Ok);
    list.Dispatch(1, 1, 1);
    list.Dispatch(1, 1, 1);
    list.Close();
    CHECK(count_op(enc, GpuOpcode::CreateComputePipeline2) == 1);
    const eager::Stats s = eager::stats();
    CHECK(s.rerequested == 1 && s.hit == 1);
}

// Window lines carry the counts since the previous line.
void test_window_line_deltas() {
    eager::reset_stats();
    eager::note_emitted(false);
    eager::note_emitted(true);
    CHECK(eager::window_line(10000) ==
          "[eager_pso] window ms=10000 sent=2 dropped=0 hit=0 miss=0 outstanding=0");
    eager::note_compute_first_use(false);
    CHECK(eager::window_line(10000) ==
          "[eager_pso] window ms=10000 sent=0 dropped=0 hit=0 miss=1 outstanding=0");
}

}  // namespace

int main() {
    test_graphics_eager_then_hit();
    test_graphics_miss_by_vertex_stride();
    test_graphics_shared_pipeline();
    test_graphics_unknown_shader_skipped();
    test_compute_eager_then_hit();
    test_predicted_variant_and_key_diff();
    test_graphics_cap_drops_and_frees();
    test_graphics_dropped_compiles_lazily();
    test_graphics_rerequest_after_recovery();
    test_compute_rerequest_after_recovery();
    test_window_line_deltas();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_eager_pso: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_eager_pso: all passed\n");
    return 0;
}
