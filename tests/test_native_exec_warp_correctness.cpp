// Executor correctness on Dawn's software (WARP) adapter, never the real GPU: synthetic workloads run end to end through
// NativeExecutor and every result is compared byte for byte against a CPU model of the same stream. The point is the
// executor's own re-cutting of what the title recorded, so each workload runs under several configurations that must
// not change a single byte:
//   - compute-pass splitting (compute_pass_max_dispatches 1-5, state carried into every restarted pass),
//   - one command buffer per pass (split_passes),
//   - early submits at pass boundaries (submit_budget_ns / submit_worst_budget_ns, driven by fake gpu_time estimates),
//   - the same stream with the limits off,
// on a chain of tiny dispatches (direct, indirect with GPU-written args, in-place storage aliasing, repeated without
// any state change, two read-only views of a buffer the dispatch writes: shared alias copies on and off) and on that chain interleaved with draws that read the buffers the compute writes. The third group
// builds the pipelines live, from a pipeline-replay file, and while the replay is still compiling (joined): the output
// must be identical. Needs no game data. Skips (exit 77) without an adapter. A few seconds on WARP.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/cube_array_heap.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/gpu_time.h"
#include "gpu/native_exec/fragment_outputs_model.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/state_bridge.h"
#include "test_scratch.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_warp_correctness.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu::native_exec;

constexpr uint32_t kW = 64, kH = 32;
constexpr uint32_t kWords = 64;  // words per ping-pong buffer

template <class T>
void append(std::vector<uint8_t>& v, const T& x) {
    const auto* b = reinterpret_cast<const uint8_t*>(&x);
    v.insert(v.end(), b, b + sizeof x);
}
template <class T>
std::vector<uint8_t> bytes_of(const T& x) {
    std::vector<uint8_t> v;
    append(v, x);
    return v;
}
void emit(gpu::CommandEncoder& enc, GpuOpcode op, const std::vector<uint8_t>& payload) {
    enc.emit_packet(op, payload.data(), static_cast<uint32_t>(payload.size()));
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, uint32_t visibility, uint8_t buffer_type) {
    GpuBindGroupLayoutEntry e;
    std::memset(&e, 0, sizeof e);
    e.binding = binding;
    e.visibility = visibility;
    e.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    e.binding_type = buffer_type;  // 1 storage, 2 read-only storage
    return e;
}
void create_layouts(gpu::CommandEncoder& enc, uint32_t bgl_id, uint32_t pl_id, const std::vector<GpuBindGroupLayoutEntry>& es) {
    std::vector<uint8_t> bgl;
    append(bgl, GpuCreateBindGroupLayoutPayload{bgl_id, static_cast<uint32_t>(es.size()), 0, 0, 0});
    for (const auto& e : es) append(bgl, e);
    emit(enc, GpuOpcode::CreateBindGroupLayout, bgl);
    std::vector<uint8_t> pl;
    append(pl, GpuCreatePipelineLayoutPayload{pl_id, 1, 0, 0, 0});
    append(pl, bgl_id);
    emit(enc, GpuOpcode::CreatePipelineLayout, pl);
}
// buffers[i] at binding i; ranges[i] (when given) = {offset, size} of that binding, else the whole buffer.
void create_bind_group(gpu::CommandEncoder& enc, uint32_t id, uint32_t layout, const std::vector<uint32_t>& buffers,
                       const std::vector<std::pair<uint64_t, uint64_t>>& ranges = {}) {
    std::vector<uint8_t> v;
    append(v, GpuCreateBindGroup2Payload{id, layout, static_cast<uint32_t>(buffers.size()), 0});
    for (uint32_t b = 0; b < buffers.size(); ++b) {
        GpuBindGroupEntry2 e;
        std::memset(&e, 0, sizeof e);
        e.binding = b;
        e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e.resource_id = buffers[b];
        if (b < ranges.size()) {
            e.offset = ranges[b].first;
            e.size = ranges[b].second;
        }
        append(v, e);
    }
    emit(enc, GpuOpcode::CreateBindGroup2, v);
}
void set_bind_group2(gpu::CommandEncoder& enc, uint32_t id) {
    emit(enc, GpuOpcode::SetBindGroup2, bytes_of(GpuSetBindGroup2Payload{0, id, 0, 0}));
}
void compute_pipeline(gpu::CommandEncoder& enc, uint32_t id, uint32_t cs, uint32_t layout) {
    GpuCreateComputePipeline2Payload cp;
    std::memset(&cp, 0, sizeof cp);
    cp.id = id;
    cp.cs_module_id = cs;
    cp.pipeline_layout_id = layout;
    emit(enc, GpuOpcode::CreateComputePipeline2, bytes_of(cp));
}
GpuBeginRenderPassPayload swapchain_pass(GpuLoadOp load) {
    GpuBeginRenderPassPayload bp;
    std::memset(&bp, 0, sizeof bp);
    bp.color_count = 1;
    bp.color[0].texture_id = kGpuSwapchainTextureId;
    bp.color[0].load_op = static_cast<uint8_t>(load);
    bp.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    bp.color[0].clear_value[3] = 1.0f;
    return bp;
}

// ---- the shaders (a WGSL pack, so each has a stable hash the fake gpu_time estimates can be keyed to) ----

// dst[i] = src[i] * K + C + src[i + 1]: order sensitive, so a lost, repeated or reordered dispatch changes the bytes.
// 32 invocations per workgroup: one workgroup updates words 0..31, two update 0..63 (the rest keep older values).
const char* kStep = R"(
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(32) fn cs_main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  dst[i] = src[i] * 1664525u + 1013904223u + src[(i + 1u) & 63u];
}
)";
// Writes the next step's indirect args from data the chain computed: 1 + (src[0] & 1) workgroups.
const char* kWriter = R"(
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  args[0] = 1u + (src[0] & 1u);
  args[1] = 1u;
  args[2] = 1u;
}
)";
// Bound with src and dst the same buffer (writable storage aliasing: the executor resolves it); touches only its own word.
const char* kInplace = R"(
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(32) fn cs_main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  dst[i] = src[i] * 5u + 7u;
}
)";
// Two read-only views of the buffer it writes: `lo` the whole 128 words, `hi` its second half (offset 256). Both read
// the buffer as it was before the dispatch (alias copies; shared into one copy with alias_share_copies), so the
// neighbour word another invocation overwrites is still the old one.
const char* kShared = R"(
@group(0) @binding(0) var<storage, read> lo: array<u32>;
@group(0) @binding(1) var<storage, read> hi: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(32) fn cs_main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  dst[i] = lo[i] * 3u + hi[(i + 7u) & 63u] + lo[(i + 1u) & 127u];
}
)";
// One 8x8 cell of the 64x32 target per draw (instance = cell), coloured by the word `colors[cell]` the compute wrote.
const char* kCellVs = R"(
struct VOut { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) cell: u32 };
@vertex fn vs_main(@builtin(vertex_index) v: u32, @builtin(instance_index) k: u32) -> VOut {
  var q = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let c = vec2f(f32(k & 7u), f32(k >> 3u)) + q[v];
  var o: VOut;
  o.pos = vec4f(-1.0 + c.x * 0.25, 1.0 - c.y * 0.5, 0.0, 1.0);
  o.cell = k;
  return o;
}
)";
const char* kCellFs = R"(
@group(0) @binding(0) var<storage, read> colors: array<u32>;
@fragment fn fs_main(@location(0) @interpolate(flat) cell: u32) -> @location(0) vec4f {
  let c = colors[cell];
  return vec4f(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u), 255.0) / 255.0;
}
)";

constexpr uint64_t kHashStep = 0x00c0de0000000001ull, kHashWriter = 0x00c0de0000000002ull,
                   kHashInplace = 0x00c0de0000000003ull, kHashVs = 0x00c0de0000000004ull, kHashFs = 0x00c0de0000000005ull,
                   kHashShared = 0x00c0de0000000006ull, kHashRgb9e5Write = 0x00c0de0000000007ull,
                   kHashRgb9e5Read = 0x00c0de0000000008ull, kHashBitcastSample = 0x00c0de0000000009ull,
                   kHashBitcastF32Write = 0x00c0de000000000aull, kHashBitcastU32Read = 0x00c0de000000000bull,
                   kHashRadvolWrite = 0x00c0de000000000cull, kHashRadvolRead = 0x00c0de000000000dull,
                   kHashBitcastS32Read = 0x00c0de000000000eull, kHashSubmitSplitCopy = 0x00c0de000000000full;

const char* kRgb9e5Write = R"(
@group(0) @binding(0) var dst: texture_storage_2d<r32uint, write>;
@compute @workgroup_size(1) fn cs_main() {
  // RGB9E5 shared-exponent bits for (1.0, 0.5, 0.25): e=16 (exp=1 -> scale=2^-8), r=256, g=128, b=64.
  textureStore(dst, vec2i(0, 0), vec4u((16u << 27u) | (64u << 18u) | (128u << 9u) | 256u, 0u, 0u, 0u));
}
)";
const char* kRgb9e5Read = R"(
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  let c = textureLoad(src, vec2i(0, 0), 0);
  out[0] = bitcast<u32>(c.x);
  out[1] = bitcast<u32>(c.y);
  out[2] = bitcast<u32>(c.z);
}
)";
const char* kBitcastSample = R"(
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  let c = textureSampleLevel(src, smp, vec2f(0.25, 0.25), 0.0);
  out[0] = u32(round(c.x * 255.0));
  out[1] = u32(round(c.y * 255.0));
  out[2] = u32(round(c.z * 255.0));
  out[3] = u32(round(c.w * 255.0));
}
)";
const char* kBitcastF32Write = R"(
@group(0) @binding(0) var dst: texture_storage_2d<r32float, write>;
@compute @workgroup_size(1) fn cs_main() {
  textureStore(dst, vec2i(0, 0), vec4f(3.5, 0.0, 0.0, 1.0));
}
)";
const char* kBitcastU32Read = R"(
@group(0) @binding(0) var src: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  out[0] = textureLoad(src, vec2i(0, 0), 0).x;
}
)";
const char* kRadvolWrite = R"(
@group(0) @binding(0) var dst: texture_storage_3d<r32uint, write>;
@compute @workgroup_size(1) fn cs_main() {
  textureStore(dst, vec3i(0, 0, 0), vec4u(1u, 0u, 0u, 0u));
  textureStore(dst, vec3i(1, 0, 0), vec4u(42u, 0u, 0u, 0u));
  textureStore(dst, vec3i(2, 0, 0), vec4u(0x0000FFFFu, 0u, 0u, 0u));
  textureStore(dst, vec3i(3, 0, 0), vec4u(0x3F800000u, 0u, 0u, 0u));
  textureStore(dst, vec3i(0, 1, 1), vec4u(0x80000000u, 0u, 0u, 0u));
  textureStore(dst, vec3i(1, 1, 2), vec4u(0x7FC01234u, 0u, 0u, 0u));
  textureStore(dst, vec3i(2, 2, 3), vec4u(0xDEADBEEFu, 0u, 0u, 0u));
  textureStore(dst, vec3i(3, 3, 3), vec4u(0xFFFFFFFFu, 0u, 0u, 0u));
}
)";
const char* kRadvolRead = R"(
@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  out[0] = bitcast<u32>(textureLoad(src, vec3i(0, 0, 0), 0).x);
  out[1] = bitcast<u32>(textureLoad(src, vec3i(1, 0, 0), 0).x);
  out[2] = bitcast<u32>(textureLoad(src, vec3i(2, 0, 0), 0).x);
  out[3] = bitcast<u32>(textureLoad(src, vec3i(3, 0, 0), 0).x);
  out[4] = bitcast<u32>(textureLoad(src, vec3i(0, 1, 1), 0).x);
  out[5] = bitcast<u32>(textureLoad(src, vec3i(1, 1, 2), 0).x);
  out[6] = bitcast<u32>(textureLoad(src, vec3i(2, 2, 3), 0).x);
  out[7] = bitcast<u32>(textureLoad(src, vec3i(3, 3, 3), 0).x);
}
)";
const char* kBitcastS32Read = R"(
@group(0) @binding(0) var src: texture_2d<i32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  out[0] = bitcast<u32>(textureLoad(src, vec2i(0, 0), 0).x);
}
)";
const char* kSubmitSplitCopy = R"(
@group(0) @binding(0) var<storage, read> ring: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  let slot = min(ring[1], 3u);
  out[slot] = ring[0];
}
)";

std::string hash_text(uint64_t h) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%016llx", static_cast<unsigned long long>(h));
    return b;
}

bool write_pack(const std::string& path) {
    struct E {
        uint64_t hash;
        uint8_t stage;  // WGPK: 1 vertex, 2 fragment, 3 compute
        const char* wgsl;
    };
    const E es[] = {{kHashStep, 3, kStep},
                    {kHashWriter, 3, kWriter},
                    {kHashInplace, 3, kInplace},
                    {kHashVs, 1, kCellVs},
                    {kHashFs, 2, kCellFs},
                    {kHashShared, 3, kShared},
                    {kHashRgb9e5Write, 3, kRgb9e5Write},
                    {kHashRgb9e5Read, 3, kRgb9e5Read},
                    {kHashBitcastSample, 3, kBitcastSample},
                    {kHashBitcastF32Write, 3, kBitcastF32Write},
                    {kHashBitcastU32Read, 3, kBitcastU32Read},
                    {kHashRadvolWrite, 3, kRadvolWrite},
                    {kHashRadvolRead, 3, kRadvolRead},
                    {kHashBitcastS32Read, 3, kBitcastS32Read},
                    {kHashSubmitSplitCopy, 3, kSubmitSplitCopy}};
    constexpr uint32_t kCount = static_cast<uint32_t>(sizeof(es) / sizeof(es[0]));
    std::vector<uint8_t> pack = {'W', 'G', 'P', 'K', 1, 0, 0, 0};
    append(pack, kCount);
    append(pack, uint32_t{0});
    uint32_t offset = 16 + 20 * kCount;
    for (const E& e : es) {
        append(pack, e.hash);
        pack.push_back(e.stage);
        pack.insert(pack.end(), 3, 0);
        append(pack, offset);
        const uint32_t len = static_cast<uint32_t>(std::strlen(e.wgsl));
        append(pack, len);
        offset += len;
    }
    for (const E& e : es) pack.insert(pack.end(), e.wgsl, e.wgsl + std::strlen(e.wgsl));
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(pack.data(), 1, pack.size(), f) == pack.size();
    std::fclose(f);
    return ok;
}

// ---- resource ids ----
constexpr uint32_t kBuf[2] = {100, 101}, kArgs = 102, kBig = 103;
constexpr uint32_t kBigWords = 128;
constexpr uint32_t kCsStep = 110, kCsWriter = 111, kCsInplace = 112, kVs = 113, kFs = 114, kCsShared = 115;
constexpr uint32_t kBglC = 120, kPlC = 121, kBglD = 122, kPlD = 123, kBglS = 124, kPlS = 125;
constexpr uint32_t kPipeStep = 130, kPipeWriter = 131, kPipeInplace = 132, kPipeDraw = 133, kPipeShared = 134;
constexpr uint32_t kBgShared = 148;
// bind groups: step (cur -> other), in-place (cur, cur), writer (cur -> args), draw (colors = buf)
constexpr uint32_t kBgStep[2] = {140, 141}, kBgInplace[2] = {142, 143}, kBgWriter[2] = {144, 145}, kBgDraw[2] = {146, 147};

GpuCreateRenderPipeline2Payload cell_pipeline() {
    GpuCreateRenderPipeline2Payload p;
    std::memset(&p, 0, sizeof p);
    p.id = kPipeDraw;
    p.vs_module_id = kVs;
    p.fs_module_id = kFs;
    p.pipeline_layout_id = kPlD;
    p.key.color_target_count = 1;
    p.key.color_targets[0].format = 27;  // bgra8unorm
    p.key.color_targets[0].write_mask = 15;
    p.key.multisample.count = 1;
    p.key.multisample.mask = 0xffffffffu;
    return p;
}

gpu::CommandEncoder setup_stream() {
    gpu::CommandEncoder s;
    uint32_t a[kWords], b[kWords];
    for (uint32_t i = 0; i < kWords; ++i) {
        a[i] = i * 2654435761u ^ 0x9e3779b9u;
        b[i] = i + 1000u;
    }
    const uint32_t usage = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
    s.create_buffer(kBuf[0], usage, kWords * 4);
    s.create_buffer(kBuf[1], usage, kWords * 4);
    s.write_buffer(kBuf[0], 0, a, sizeof a);
    s.write_buffer(kBuf[1], 0, b, sizeof b);
    uint32_t big[kBigWords];
    for (uint32_t i = 0; i < kBigWords; ++i) big[i] = i * 40503u + 17u;
    s.create_buffer(kBig, usage, kBigWords * 4);
    s.write_buffer(kBig, 0, big, sizeof big);
    s.create_buffer(kArgs, GpuBufferUsage::Storage | GpuBufferUsage::Indirect | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 12);
    s.create_shader_module(kCsStep, GpuShaderStage::Compute, hash_text(kHashStep).c_str());
    s.create_shader_module(kCsWriter, GpuShaderStage::Compute, hash_text(kHashWriter).c_str());
    s.create_shader_module(kCsInplace, GpuShaderStage::Compute, hash_text(kHashInplace).c_str());
    s.create_shader_module(kVs, GpuShaderStage::Vertex, hash_text(kHashVs).c_str());
    s.create_shader_module(kFs, GpuShaderStage::Fragment, hash_text(kHashFs).c_str());
    s.create_shader_module(kCsShared, GpuShaderStage::Compute, hash_text(kHashShared).c_str());
    create_layouts(s, kBglC, kPlC, {layout_entry(0, GpuShaderStageBits::Compute, 2), layout_entry(1, GpuShaderStageBits::Compute, 1)});
    create_layouts(s, kBglD, kPlD, {layout_entry(0, GpuShaderStageBits::Fragment, 2)});
    compute_pipeline(s, kPipeStep, kCsStep, kPlC);
    compute_pipeline(s, kPipeWriter, kCsWriter, kPlC);
    compute_pipeline(s, kPipeInplace, kCsInplace, kPlC);
    create_layouts(s, kBglS, kPlS,
                   {layout_entry(0, GpuShaderStageBits::Compute, 2), layout_entry(1, GpuShaderStageBits::Compute, 2),
                    layout_entry(2, GpuShaderStageBits::Compute, 1)});
    compute_pipeline(s, kPipeShared, kCsShared, kPlS);
    create_bind_group(s, kBgShared, kBglS, {kBig, kBig, kBig},
                      {{0, kBigWords * 4}, {kBigWords * 2, kBigWords * 2}, {0, kBigWords * 4}});
    emit(s, GpuOpcode::CreateRenderPipeline2, bytes_of(cell_pipeline()));
    for (int c = 0; c < 2; ++c) {
        create_bind_group(s, kBgStep[c], kBglC, {kBuf[c], kBuf[1 - c]});
        create_bind_group(s, kBgInplace[c], kBglC, {kBuf[c], kBuf[c]});
        create_bind_group(s, kBgWriter[c], kBglC, {kBuf[c], kArgs});
        create_bind_group(s, kBgDraw[c], kBglD, {kBuf[c]});
    }
    return s;
}

// The stream builder: emits packets and applies the same operations to the CPU model.
struct Stream {
    gpu::CommandEncoder f;
    uint32_t v[2][kWords];
    uint32_t big[kBigWords];
    int cur = 0;  // the buffer the last step wrote (the next step reads it)
    uint32_t dispatches = 0;
    uint32_t rng = 12345;
    // compute state as the title set it since the last pass boundary
    uint32_t pipe = 0, bg = 0;
    uint32_t last_step_wg = 0;  // > 0: the previous op was a step that can be repeated without setting any state
    std::vector<uint8_t> image;  // expected frame (bgra, kW x kH) when draws were issued

    Stream() {
        for (uint32_t i = 0; i < kWords; ++i) {
            v[0][i] = i * 2654435761u ^ 0x9e3779b9u;
            v[1][i] = i + 1000u;
        }
        for (uint32_t i = 0; i < kBigWords; ++i) big[i] = i * 40503u + 17u;
        image.assign(kW * kH * 4, 0);
    }
    uint32_t next() {
        rng = rng * 1664525u + 1013904223u;
        return rng >> 8;
    }
    void state(uint32_t p, uint32_t g) {
        if (pipe != p) f.set_compute_pipeline(p);
        if (pipe != p || bg != g) set_bind_group2(f, g);
        pipe = p;
        bg = g;
    }
    void model_step(int from, int to, uint32_t wg) {
        for (uint32_t i = 0; i < 32 * wg; ++i)
            v[to][i] = v[from][i] * 1664525u + 1013904223u + v[from][(i + 1) & 63];
    }
    void step(uint32_t wg) {
        state(kPipeStep, kBgStep[cur]);
        f.dispatch_compute(wg, 1, 1);
        ++dispatches;
        model_step(cur, 1 - cur, wg);
        cur = 1 - cur;
        last_step_wg = wg;
    }
    void repeat() {  // same dispatch again with the pipeline and bind group still set: idempotent (reads the same source)
        f.dispatch_compute(last_step_wg, 1, 1);
        ++dispatches;
        model_step(1 - cur, cur, last_step_wg);
    }
    void indirect_step() {
        state(kPipeWriter, kBgWriter[cur]);
        f.dispatch_compute(1, 1, 1);
        state(kPipeStep, kBgStep[cur]);
        f.indirect(GpuOpcode::DispatchIndirect, kArgs, 0);
        dispatches += 2;
        const uint32_t wg = 1 + (v[cur][0] & 1);
        model_step(cur, 1 - cur, wg);
        cur = 1 - cur;
        last_step_wg = wg;
    }
    void inplace(uint32_t wg) {
        state(kPipeInplace, kBgInplace[cur]);
        f.dispatch_compute(wg, 1, 1);
        ++dispatches;
        for (uint32_t i = 0; i < 32 * wg; ++i) v[cur][i] = v[cur][i] * 5u + 7u;
        last_step_wg = 0;
    }
    void shared(uint32_t wg) {
        state(kPipeShared, kBgShared);
        f.dispatch_compute(wg, 1, 1);
        ++dispatches;
        uint32_t old[kBigWords];
        std::memcpy(old, big, sizeof old);
        for (uint32_t i = 0; i < 32 * wg; ++i) big[i] = old[i] * 3u + old[64 + ((i + 7u) & 63u)] + old[(i + 1u) & 127u];
        last_step_wg = 0;
    }
    void random_op() {
        const uint32_t r = next();
        const uint32_t wg = 1 + ((r >> 4) & 1);
        if ((r >> 12) % 5 == 0) {  // a fifth of the ops: the shared-view dispatch, 1-4 workgroups
            shared(1 + ((r >> 5) & 3));
            return;
        }
        switch (r % 7) {
            case 0: case 1: step(wg); break;
            case 2: case 3: indirect_step(); break;
            case 4: inplace(wg); break;
            case 5: if (last_step_wg && pipe == kPipeStep) repeat(); else step(wg); break;
            default: if (last_step_wg && pipe == kPipeStep) repeat(); else indirect_step(); break;
        }
    }
    // A render pass drawing cell `k` with the colours the chain has produced so far.
    void draw_cell(uint32_t k, bool first) {
        if (first)
            for (size_t i = 0; i < image.size(); i += 4) image[i] = image[i + 1] = image[i + 2] = 0, image[i + 3] = 255;
        auto bp = swapchain_pass(first ? GpuLoadOp::Clear : GpuLoadOp::Load);
        f.emit_packet(GpuOpcode::BeginRenderPass, &bp, sizeof bp);
        f.set_pipeline(kPipeDraw);
        set_bind_group2(f, kBgDraw[cur]);
        f.draw(6, 1, 0, k);
        f.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
        pipe = bg = 0;  // a render pass ends the compute state
        last_step_wg = 0;
        const uint32_t c = v[cur][k];
        for (uint32_t y = (k >> 3) * 8; y < (k >> 3) * 8 + 8; ++y)
            for (uint32_t x = (k & 7) * 8; x < (k & 7) * 8 + 8; ++x) {
                uint8_t* p = &image[(y * kW + x) * 4];
                p[0] = (c >> 16) & 255;
                p[1] = (c >> 8) & 255;
                p[2] = c & 255;
                p[3] = 255;
            }
    }
};

// ---- running a stream under one configuration ----
struct Cfg {
    const char* name;
    uint32_t pass_max = 0;      // compute_pass_max_dispatches
    bool split_passes = false;
    uint64_t budget_ns = 0;     // submit_budget_ns
    uint64_t worst_ns = 0;      // submit_worst_budget_ns
    bool async = false;         // async pipelines + a replay file
    uint32_t replay_threads = 0;
    bool wait_replay = false;
    bool alias_share = false;  // alias_share_copies
};

struct Result {
    bool ok = false;
    std::vector<uint8_t> a, b, big, image;
    ExecutorStats stats;
    std::string json;
};

uint64_t replay_field(NativeExecutor& ex, const char* key) {
    const std::string j = ex.stats_json();
    const size_t at = j.find("\"pipeline_replay\": ");
    if (at == std::string::npos) return UINT64_MAX;
    const size_t k = j.find(std::string("\"") + key + "\": ", at);
    if (k == std::string::npos) return UINT64_MAX;
    return std::strtoull(j.c_str() + k + std::strlen(key) + 4, nullptr, 10);
}

const std::string kPackStr = pg6_test::scratch_path("test_native_exec_warp_correctness.wgsl.pack");
const char* kPack = kPackStr.c_str();
const std::string kReplayFileStr = pg6_test::scratch_path("test_native_exec_warp_correctness.pg6r");
const char* kReplayFile = kReplayFileStr.c_str();

// Runs `frames` of the stream (draws: every segment ends with a cell draw) and reads everything back. `expect_replay`
// (a replay file recorded earlier) is checked by the caller through the returned JSON.
Result run(const Cfg& cfg, bool draws, int* skip, bool print = true) {
    Result r;
    gpu::d3d12_guest::GpuTimeTable table;
    // Fake GPU-time history, 1 ms per pass: the budgets below then cut after a few passes. Real timestamps are not needed.
    for (uint64_t h : {kHashStep, kHashWriter, kHashInplace})
        for (int i = 0; i < 4; ++i) table.record(h, gpu::d3d12_guest::GpuPassKind::Compute, 1000000ull);
    for (int i = 0; i < 4; ++i) table.record(kHashFs, gpu::d3d12_guest::GpuPassKind::Render, 1000000ull);

    ExecutorOptions o;
    o.width = kW;
    o.height = kH;
    o.force_fallback_adapter = true;  // WARP only: nothing here may touch the real GPU
    o.gpu_time = &table;
    o.compute_pass_max_dispatches = cfg.pass_max;
    o.split_passes = cfg.split_passes;
    o.submit_budget_ns = cfg.budget_ns;
    o.submit_worst_budget_ns = cfg.worst_ns;
    o.alias_share_copies = cfg.alias_share;
    if (cfg.async) {
        o.async_pipelines = true;
        o.pipeline_replay = kReplayFile;
        o.pipeline_replay_threads = cfg.replay_threads;
        o.pipeline_wait_frame_ns = o.pipeline_wait_fullscreen_ns = 120ull * 1000000000ull;  // a slow compile must not drop the draws
    }
    NativeExecutor::CreateStatus status;
    std::string error;
    auto ex = NativeExecutor::create(o, &status, &error);
    if (!ex) {
        if (status == NativeExecutor::CreateStatus::NoAdapter) {
            std::printf("test_native_exec_warp_correctness: skipped (%s)\n", error.c_str());
            *skip = 1;
        } else {
            std::fprintf(stderr, "FAIL: NativeExecutor::create (%s): %s\n", cfg.name, error.c_str());
            ++g_failures;
        }
        return r;
    }
    std::string err;
    if (!ex->load_wgsl_pack(kPack, &err)) {
        std::fprintf(stderr, "FAIL: load_wgsl_pack: %s\n", err.c_str());
        ++g_failures;
        return r;
    }
    if (cfg.wait_replay) ex->wait_pipeline_replay();
    const gpu::CommandEncoder setup = setup_stream();
    ex->execute(setup.data(), setup.size());

    Stream s;
    for (int frame = 0; frame < 2; ++frame) {
        s.f = gpu::CommandEncoder();
        s.f.begin_frame();
        s.pipe = s.bg = s.last_step_wg = 0;  // a new frame (command list) starts with no compute state
        if (draws) {
            if (frame == 0) {
                for (uint32_t k = 0; k < 32; ++k) {
                    for (int n = 0; n < 2 + static_cast<int>(k % 3); ++n) s.random_op();
                    s.draw_cell(k, k == 0);
                }
            } else {
                // The second frame draws only a few cells (the clear keeps the rest black), then ends in a compute run.
                for (uint32_t k = 0; k < 32; k += 5) {
                    for (int n = 0; n < 3; ++n) s.random_op();
                    s.draw_cell(k, k == 0);
                }
                for (int n = 0; n < 9; ++n) s.random_op();
            }
        } else {
            for (int n = 0; n < (frame == 0 ? 70 : 40); ++n) s.random_op();
        }
        s.f.present();
        ex->execute(s.f.data(), s.f.size());
    }
    ex->wait_idle();
    ex->poll();
    r.stats = ex->stats();
    r.json = ex->stats_json();
    CHECK(r.stats.device_errors == 0);
    if (r.stats.device_errors) {
        std::fprintf(stderr, "[%s] device errors: %llu, last: %s\n", cfg.name, static_cast<unsigned long long>(r.stats.device_errors),
                     r.stats.last_device_error.c_str());
        for (const std::string& e : r.stats.device_error_log) std::fprintf(stderr, "  %s\n", e.c_str());
    }
    CHECK(r.stats.storage_alias_copies > 0);  // the in-place dispatches (one buffer bound read-only and writable) go through copies
    CHECK(r.stats.storage_alias_shareable > 0);  // the shared-view dispatches: two read-only views of one written buffer
    CHECK(r.stats.storage_alias_shared == (cfg.alias_share ? r.stats.storage_alias_shareable : 0));
    CHECK(r.stats.storage_alias_unfixable == 0 && r.stats.skip_usage_rw_buffer == 0 && r.stats.skip_usage_alias_buffer == 0);
    CHECK(r.stats.dispatches == s.dispatches);
    CHECK(r.stats.dispatches_skipped == 0);
    CHECK(!ex->faulted());
    r.ok = ex->read_buffer(kBuf[0], 0, kWords * 4, &r.a, &err) && ex->read_buffer(kBuf[1], 0, kWords * 4, &r.b, &err) &&
           ex->read_buffer(kBig, 0, kBigWords * 4, &r.big, &err);
    CHECK(r.ok);
    if (r.ok) {
        CHECK(std::memcmp(r.a.data(), s.v[0], kWords * 4) == 0);
        CHECK(std::memcmp(r.b.data(), s.v[1], kWords * 4) == 0);
        CHECK(std::memcmp(r.big.data(), s.big, kBigWords * 4) == 0);
    }
    if (draws) {
        FrameImage img;
        const bool got = ex->read_last_frame(&img, &err);
        CHECK(got && img.width == kW && img.height == kH && img.format == "bgra8unorm");
        if (got) {
            r.image = img.pixels;
            CHECK(img.pixels == s.image);
        }
    }
    if (print)
        std::printf("  %-28s %3u dispatches: pass splits %llu, budget cuts %llu, worst cuts %llu, command buffers %llu, submits %llu\n",
                    cfg.name, s.dispatches, static_cast<unsigned long long>(r.stats.compute_pass_splits),
                    static_cast<unsigned long long>(r.stats.submit_budget_splits),
                    static_cast<unsigned long long>(r.stats.submit_worst_splits),
                    static_cast<unsigned long long>(r.stats.command_buffers), static_cast<unsigned long long>(r.stats.submits_tracked));
    // The replay file is saved when the executor goes away (unless a later run of the same file changes it: only the
    // recording run does).
    if (cfg.async && cfg.replay_threads == 0)
        for (int i = 0; i < 1000 && replay_field(*ex, "recorded") < 4; ++i) {
            ex->poll();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    return r;
}

bool same(const Result& x, const Result& y) {
    return x.ok && y.ok && x.a == y.a && x.b == y.b && x.big == y.big && x.image == y.image;
}

// ---- 1. the dispatch chain, 2. the chain interleaved with draws: limits off vs split / cut ----
void test_splits(bool draws, int* skip) {
    std::printf("-- %s\n", draws ? "compute interleaved with draws" : "dispatch chain");
    const Cfg off{"limits off"};
    const Result base = run(off, draws, skip);
    if (*skip || !base.ok) return;
    CHECK(base.stats.compute_pass_splits == 0 && base.stats.submit_budget_splits == 0 && base.stats.submit_worst_splits == 0);
    {
        Cfg c{"4 dispatches per pass"};
        c.pass_max = 4;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.compute_pass_splits > 0);
        CHECK(same(base, r));
    }
    {
        Cfg c{"1 dispatch per pass"};
        c.pass_max = 1;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.compute_pass_splits > 0);
        CHECK(same(base, r));
    }
    {
        Cfg c{"3 per pass + split_passes"};
        c.pass_max = 3;
        c.split_passes = true;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.compute_pass_splits > 0);
        CHECK(r.stats.command_buffers > base.stats.command_buffers);
        CHECK(same(base, r));
    }
    {
        Cfg c{"4 per pass + submit budget"};  // 1 ms per pass against a 3 ms budget: a submit every three passes
        c.pass_max = 4;
        c.budget_ns = 3000000ull;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.compute_pass_splits > 0);
        CHECK(r.stats.submit_budget_splits > 0);
        CHECK(r.stats.compute_pass_split_submits > 0);  // some cuts landed inside what the title recorded as one pass
        CHECK(r.stats.submits_tracked > base.stats.submits_tracked);
        CHECK(same(base, r));
    }
    {
        Cfg c{"5 per pass + worst-case budget"};
        c.pass_max = 5;
        c.worst_ns = 2000000ull;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.submit_worst_splits > 0);
        CHECK(r.stats.submits_tracked > base.stats.submits_tracked);
        CHECK(same(base, r));
    }
    {
        Cfg c{"shared alias copies"};
        c.alias_share = true;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.storage_alias_shared > 0);
        CHECK(r.stats.storage_alias_copy_bytes < base.stats.storage_alias_copy_bytes);
        CHECK(same(base, r));
    }
    {
        Cfg c{"shared copies + 1 per pass"};
        c.alias_share = true;
        c.pass_max = 1;
        const Result r = run(c, draws, skip);
        CHECK(same(base, r));
    }
    {
        Cfg c{"budgets only (no pass split)"};
        c.budget_ns = 2000000ull;
        c.worst_ns = 4000000ull;
        const Result r = run(c, draws, skip);
        CHECK(r.stats.compute_pass_splits == 0);
        CHECK(same(base, r));
    }
}

// ---- 3. pipelines built live, replayed from the file, and joined while the replay is still compiling ----
void test_pipeline_replay(int* skip) {
    std::printf("-- pipelines: live vs replayed vs joined\n");
    std::error_code ec;
    std::filesystem::remove(kReplayFile, ec);
    Cfg live{"async, live (records)"};
    live.async = true;
    const Result base = run(live, true, skip);
    if (*skip || !base.ok) return;
    Cfg replayed{"replayed (waited)"};
    replayed.async = true;
    replayed.replay_threads = 2;
    replayed.wait_replay = true;
    const Result r1 = run(replayed, true, skip);
    CHECK(r1.json.find("\"pipeline_replay\": ") != std::string::npos);
    CHECK(same(base, r1));
    const std::string& j = r1.json;
    auto field = [&](const char* key) {
        const size_t at = j.find("\"pipeline_replay\": ");
        const size_t k = at == std::string::npos ? at : j.find(std::string("\"") + key + "\": ", at);
        return k == std::string::npos ? UINT64_MAX : std::strtoull(j.c_str() + k + std::strlen(key) + 4, nullptr, 10);
    };
    CHECK(field("loaded") > 0 && field("built") == field("loaded") && field("failed") == 0);
    CHECK(field("hits") > 0);  // the stream created exactly the replayed descriptors
    Cfg joined{"replayed (joined, no wait)"};
    joined.async = true;
    joined.replay_threads = 2;
    const Result r2 = run(joined, true, skip);
    CHECK(same(base, r2));
    // Replayed pipelines under pass splitting and submit cuts too.
    Cfg both{"replayed + splits + cuts"};
    both.async = true;
    both.replay_threads = 2;
    both.pass_max = 3;
    both.budget_ns = 3000000ull;
    const Result r3 = run(both, true, skip);
    CHECK(same(base, r3));
    std::filesystem::remove(kReplayFile, ec);
}

// ---- 4. intra-compute-pass stale rgb9e5 twin refresh ----
// Dispatch 1 writes an r32uint storage texture; dispatch 2 in the SAME compute pass samples it via
// an rgb9e5ufloat twin view. prepare_dispatch must flush the open compute pass so refresh_rgb9e5_twins
// updates the twin before dispatch 2 reads it.
void test_intra_pass_rgb9e5_twin_refresh(int* skip) {
    std::printf("-- intra-pass rgb9e5 twin refresh\n");
    ExecutorOptions opt;
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    if (!ex) {
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(kPack, &err));
    gpu::CommandEncoder f;
    f.create_buffer(200, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 16);
    GpuCreateTexture2Payload td{};
    td.id = 201;
    td.width = 2;
    td.height = 2;
    td.depth_or_layers = 1;
    td.mip_levels = 1;
    td.sample_count = 1;
    td.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::StorageBinding;
    td.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
    td.format = 14;  // r32uint
    emit(f, GpuOpcode::CreateTexture2, bytes_of(td));
    f.create_shader_module(210, GpuShaderStage::Compute, hash_text(kHashRgb9e5Write));
    f.create_shader_module(211, GpuShaderStage::Compute, hash_text(kHashRgb9e5Read));

    GpuBindGroupLayoutEntry le_w{};
    le_w.binding = 0;
    le_w.visibility = GpuShaderStageBits::Compute;
    le_w.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    le_w.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
    le_w.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    le_w.storage_format = 14;
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{220, 1, 0, 0, 0});
        append(v, le_w);
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{221, 1, 0, 0, 0});
        append(v, uint32_t{220});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    GpuBindGroupLayoutEntry le_r0{};
    le_r0.binding = 0;
    le_r0.visibility = GpuShaderStageBits::Compute;
    le_r0.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    le_r0.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
    le_r0.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{222, 2, 0, 0, 0});
        append(v, le_r0);
        append(v, layout_entry(1, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{223, 1, 0, 0, 0});
        append(v, uint32_t{222});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    compute_pipeline(f, 230, 210, 221);
    compute_pipeline(f, 231, 211, 223);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{240, 220, 1, 0});
        GpuBindGroupEntry2 e{};
        e.binding = 0;
        e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e.resource_id = 201;
        e.view.format = 14;
        e.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        append(v, e);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{241, 222, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 201;
        e0.view.format = 29;  // rgb9e5ufloat -> triggers rgb9e5_twin
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 200;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    // Two back-to-back dispatches with NO render pass or copy between them!
    f.set_compute_pipeline(230);
    set_bind_group2(f, 240);
    f.dispatch_compute(1, 1, 1);
    f.set_compute_pipeline(231);
    set_bind_group2(f, 241);
    f.dispatch_compute(1, 1, 1);
    f.present();
    ex->execute(f.data(), f.size());
    ex->wait_idle();
    ex->poll();
    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.rgb9e5_twin_binds >= 1);
    CHECK(st.rgb9e5_twin_copies >= 1);
    std::vector<uint8_t> out;
    CHECK(ex->read_buffer(200, 0, 16, &out, &err));
    if (out.size() >= 12) {
        float rgb[3] = {};
        std::memcpy(rgb, out.data(), 12);
        CHECK(rgb[0] == 1.0f && rgb[1] == 0.5f && rgb[2] == 0.25f);
    }
}

void test_stencil_rg8_twin_y_channel_and_stencil_only_pass(int* skip) {
    std::printf("-- stencil rg8uint twin (.y channel + stencil-only pass refresh)\n");
    ExecutorOptions o;
    o.width = kW;
    o.height = kH;
    o.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(o, &status, &err);
    if (!ex) {
        if (status == NativeExecutor::CreateStatus::NoAdapter) { *skip = 1; return; }
        std::fprintf(stderr, "FAIL: create: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    const std::string wgsl_read =
        "@group(0) @binding(0) var s: texture_2d<u32>;\n"
        "@group(0) @binding(1) var<storage, read_write> out: array<u32>;\n"
        "@compute @workgroup_size(1, 1, 1) fn main() {\n"
        "  let v = textureLoad(s, vec2<i32>(1, 1), 0);\n"
        "  out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;\n"
        "}\n";
    gpu::CommandEncoder f;
    f.begin_frame();
    f.create_buffer(300, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc, 16);
    {
        GpuCreateTexture2Payload t{};
        t.id = 301;
        t.width = 4;
        t.height = 4;
        t.depth_or_layers = 1;
        t.mip_levels = 1;
        t.sample_count = 1;
        t.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        t.format = 47;  // Depth24PlusStencil8
        t.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::RenderAttachment;
        emit(f, GpuOpcode::CreateTexture2, bytes_of(t));
    }
    f.create_shader_module(310, GpuShaderStage::Compute, wgsl_read);
    GpuBindGroupLayoutEntry le0{};
    le0.binding = 0;
    le0.visibility = GpuShaderStageBits::Compute;
    le0.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    le0.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
    le0.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{320, 2, 0, 0, 0});
        append(v, le0);
        append(v, layout_entry(1, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{321, 1, 0, 0, 0});
        append(v, uint32_t{320});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    compute_pipeline(f, 330, 310, 321);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{340, 320, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 301;
        e0.view.format = 47;
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        e0.view.aspect = static_cast<uint8_t>(GpuTextureAspect::StencilOnly);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 300;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    // Pass 1: write both depth and stencil = 0x5A, then sample via StencilOnly SRV.
    {
        GpuBeginRenderPassPayload rp{};
        rp.depth_stencil.texture_id = 301;
        rp.depth_stencil.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.depth_stencil.depth_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        rp.depth_stencil.depth_clear_value = 0.5f;
        rp.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.depth_stencil.stencil_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        rp.depth_stencil.stencil_clear_value = 0x5Au;
        emit(f, GpuOpcode::BeginRenderPass, bytes_of(rp));
        emit(f, GpuOpcode::EndRenderPass, {});
    }
    f.set_compute_pipeline(330);
    set_bind_group2(f, 340);
    f.dispatch_compute(1, 1, 1);
    f.present();
    ex->execute(f.data(), f.size());
    ex->wait_idle();
    ex->poll();
    CHECK(ex->stats().device_errors == 0);
    std::vector<uint8_t> out;
    CHECK(ex->read_buffer(300, 0, 16, &out, &err));
    if (out.size() >= 16) {
        uint32_t vals[4] = {};
        std::memcpy(vals, out.data(), 16);
        CHECK(vals[0] == 0x5Au && vals[1] == 0x5Au);
    }
    // Pass 2: stencil-only write pass (depth_read_only = 1, stencil clear = 0xC3) -> must refresh twin!
    gpu::CommandEncoder f2;
    f2.begin_frame();
    {
        GpuBeginRenderPassPayload rp{};
        rp.depth_stencil.texture_id = 301;
        rp.depth_stencil.depth_read_only = 1;
        rp.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.depth_stencil.stencil_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        rp.depth_stencil.stencil_clear_value = 0xC3u;
        emit(f2, GpuOpcode::BeginRenderPass, bytes_of(rp));
        emit(f2, GpuOpcode::EndRenderPass, {});
    }
    f2.set_compute_pipeline(330);
    set_bind_group2(f2, 340);
    f2.dispatch_compute(1, 1, 1);
    f2.present();
    ex->execute(f2.data(), f2.size());
    ex->wait_idle();
    ex->poll();
    CHECK(ex->stats().device_errors == 0);
    out.clear();
    CHECK(ex->read_buffer(300, 0, 16, &out, &err));
    if (out.size() >= 16) {
        uint32_t vals[4] = {};
        std::memcpy(vals, out.data(), 16);
        CHECK(vals[0] == 0xC3u && vals[1] == 0xC3u);
    }
}

void test_fragment_int_output_adaptation(int* skip) {
    // Pure model checks: struct PsOut and direct @location return.
    {
        const std::string wgsl =
            "struct FragIn { @location(0) uv: vec4<f32>, }\n"
            "struct PsOut { @location(0) mrt_0_: vec4<f32>, @location(1) mrt_1_: vec4<f32>, }\n"
            "@fragment fn fs_main(frag_in: FragIn) -> PsOut {\n"
            "  var o: PsOut; o.mrt_0_ = frag_in.uv; o.mrt_1_ = vec4<f32>(1.0); return o;\n"
            "}\n";
        CHECK(!adapt_wgsl_fragment_output_types(wgsl, "fs_main", 0, 0).has_value());
        const auto adapted = adapt_wgsl_fragment_output_types(wgsl, "fs_main", 1u << 0, 0);
        CHECK(adapted.has_value());
        if (adapted) {
            CHECK(adapted->find("@location(0) mrt_0_: vec4<u32>") != std::string::npos);
            CHECK(adapted->find("@location(1) mrt_1_: vec4<f32>") != std::string::npos);
            CHECK(adapted->find("bitcast<vec4<u32>>(pg6_r_.mrt_0_)") != std::string::npos);
        }
    }
    // End-to-end WARP GPU test: float PsOut fragment shader bound to an R32Uint color target.
    std::printf("-- fragment float PsOut -> R32Uint color target bitcast adaptation\n");
    ExecutorOptions o;
    o.width = kW;
    o.height = kH;
    o.force_fallback_adapter = true;
    o.async_pipelines = false;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(o, &status, &err);
    if (!ex) {
        if (status == NativeExecutor::CreateStatus::NoAdapter) { *skip = 1; return; }
        std::fprintf(stderr, "FAIL: create: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    const std::string vs_wgsl =
        "struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v: vec4<f32>, }\n"
        "@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {\n"
        "  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n"
        "  var o: VsOut;\n"
        "  o.pos = vec4<f32>(p[vi], 0.0, 1.0);\n"
        "  o.v = vec4<f32>(bitcast<f32>(0x12345678u), 0.0, 0.0, 1.0);\n"
        "  return o;\n"
        "}\n";
    const std::string fs_wgsl =
        "struct FragIn { @location(0) v: vec4<f32>, }\n"
        "struct PsOut { @location(0) mrt_0_: vec4<f32>, }\n"
        "@fragment fn fs_main(frag_in: FragIn) -> PsOut {\n"
        "  var o: PsOut; o.mrt_0_ = frag_in.v; return o;\n"
        "}\n";
    const std::string cs_read =
        "@group(0) @binding(0) var t: texture_2d<u32>;\n"
        "@group(0) @binding(1) var<storage, read_write> out: array<u32>;\n"
        "@compute @workgroup_size(1, 1, 1) fn main() {\n"
        "  out[0] = textureLoad(t, vec2<i32>(0, 0), 0).x;\n"
        "  out[1] = textureLoad(t, vec2<i32>(2, 2), 0).x;\n"
        "}\n";
    gpu::CommandEncoder f;
    f.begin_frame();
    {
        GpuCreateTexture2Payload t{};
        t.id = 401;
        t.width = 4;
        t.height = 4;
        t.depth_or_layers = 1;
        t.mip_levels = 1;
        t.sample_count = 1;
        t.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        t.format = 14;  // r32uint
        t.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::TextureBinding;
        emit(f, GpuOpcode::CreateTexture2, bytes_of(t));
    }
    f.create_buffer(402, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc, 16);
    f.create_shader_module(410, GpuShaderStage::Vertex, vs_wgsl);
    f.create_shader_module(411, GpuShaderStage::Fragment, fs_wgsl);
    f.create_shader_module(412, GpuShaderStage::Compute, cs_read);
    {
        GpuCreateRenderPipeline2Payload rp{};
        rp.id = 420;
        rp.vs_module_id = 410;
        rp.fs_module_id = 411;
        rp.pipeline_layout_id = 0;  // auto layout
        rp.key.color_target_count = 1;
        rp.key.color_targets[0].format = 14;  // r32uint
        rp.key.color_targets[0].write_mask = 0x0f;
        rp.key.multisample.count = 1;
        rp.key.multisample.mask = 0xffffffffu;
        emit(f, GpuOpcode::CreateRenderPipeline2, bytes_of(rp));
    }
    {
        GpuBindGroupLayoutEntry le0{};
        le0.binding = 0;
        le0.visibility = GpuShaderStageBits::Compute;
        le0.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le0.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
        le0.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{421, 2, 0, 0, 0});
        append(v, le0);
        append(v, layout_entry(1, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{422, 1, 0, 0, 0});
        append(v, uint32_t{421});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    compute_pipeline(f, 423, 412, 422);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{424, 421, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 401;
        e0.view.format = 14;
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 402;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    {
        GpuBeginRenderPassPayload rp{};
        rp.color_count = 1;
        rp.color[0].texture_id = 401;
        rp.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
        rp.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
        emit(f, GpuOpcode::BeginRenderPass, bytes_of(rp));
        f.set_pipeline(420);
        f.draw(3, 1, 0, 0);
        emit(f, GpuOpcode::EndRenderPass, {});
    }
    f.set_compute_pipeline(423);
    set_bind_group2(f, 424);
    f.dispatch_compute(1, 1, 1);
    f.present();
    ex->execute(f.data(), f.size());
    ex->wait_idle();
    ex->poll();
    CHECK(ex->stats().device_errors == 0);
    std::vector<uint8_t> out;
    CHECK(ex->read_buffer(402, 0, 16, &out, &err));
    if (out.size() >= 8) {
        uint32_t vals[2] = {};
        std::memcpy(vals, out.data(), 8);
        CHECK(vals[0] == 0x12345678u && vals[1] == 0x12345678u);
    }
}

// ---- 7. bitcast reinterpret twins (rgba8uint -> rgba8unorm + intra-pass r32float -> r32uint) ----
void test_bitcast_reinterpret_twins(int* skip) {
    std::printf("-- bitcast reinterpret twins\n");
    ExecutorOptions opt;
    CHECK(opt.blob_cache_max_bytes == (uint64_t{8} << 30));
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    if (!ex) {
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(kPack, &err));
    gpu::CommandEncoder f;
    // Part A: rgba8uint texture uploaded via WriteTexture, sampled via textureSampleLevel as rgba8unorm.
    f.create_buffer(500, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 16);
    {
        GpuCreateTexture2Payload td{};
        td.id = 501;
        td.width = 2;
        td.height = 2;
        td.depth_or_layers = 1;
        td.mip_levels = 1;
        td.sample_count = 1;
        td.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::CopyDst;
        td.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        td.format = 25;  // rgba8uint
        emit(f, GpuOpcode::CreateTexture2, bytes_of(td));
        const uint8_t px[16] = {255, 128, 64, 255, 255, 128, 64, 255, 255, 128, 64, 255, 255, 128, 64, 255};
        f.write_texture(501, 0, 0, 0, 0, 2, 2, 1, 8, 2, px, sizeof px);
    }
    {
        GpuCreateSampler2Payload sp{};
        sp.id = 502;
        sp.mag_filter = 1;
        sp.min_filter = 1;
        sp.mipmap_filter = 1;
        sp.max_anisotropy = 1;
        emit(f, GpuOpcode::CreateSampler2, bytes_of(sp));
    }
    f.create_shader_module(510, GpuShaderStage::Compute, hash_text(kHashBitcastSample));
    {
        GpuBindGroupLayoutEntry le0{};
        le0.binding = 0;
        le0.visibility = GpuShaderStageBits::Compute;
        le0.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le0.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
        le0.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupLayoutEntry le1{};
        le1.binding = 1;
        le1.visibility = GpuShaderStageBits::Compute;
        le1.type = static_cast<uint8_t>(GpuBindingLayoutType::Sampler);
        le1.binding_type = static_cast<uint8_t>(GpuSamplerBindingType::Filtering);
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{520, 3, 0, 0, 0});
        append(v, le0);
        append(v, le1);
        append(v, layout_entry(2, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{521, 1, 0, 0, 0});
        append(v, uint32_t{520});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    compute_pipeline(f, 530, 510, 521);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{540, 520, 3, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 501;
        e0.view.format = 25;
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler);
        e1.resource_id = 502;
        GpuBindGroupEntry2 e2{};
        e2.binding = 2;
        e2.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e2.resource_id = 500;
        append(v, e0);
        append(v, e1);
        append(v, e2);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    // Part B: intra-compute-pass r32float storage write -> texture_2d<u32> textureLoad.
    f.create_buffer(505, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 16);
    {
        GpuCreateTexture2Payload td{};
        td.id = 506;
        td.width = 2;
        td.height = 2;
        td.depth_or_layers = 1;
        td.mip_levels = 1;
        td.sample_count = 1;
        td.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::StorageBinding;
        td.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        td.format = 16;  // r32float
        emit(f, GpuOpcode::CreateTexture2, bytes_of(td));
    }
    f.create_shader_module(511, GpuShaderStage::Compute, hash_text(kHashBitcastF32Write));
    f.create_shader_module(512, GpuShaderStage::Compute, hash_text(kHashBitcastU32Read));
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        le.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        le.storage_format = 16;
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{522, 1, 0, 0, 0});
        append(v, le);
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{523, 1, 0, 0, 0});
        append(v, uint32_t{522});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{524, 2, 0, 0, 0});
        append(v, le);
        append(v, layout_entry(1, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreatePipelineLayoutPayload{525, 1, 0, 0, 0});
        append(v, uint32_t{524});
        emit(f, GpuOpcode::CreatePipelineLayout, v);
    }
    compute_pipeline(f, 531, 511, 523);
    compute_pipeline(f, 532, 512, 525);
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{541, 522, 1, 0});
        GpuBindGroupEntry2 e{};
        e.binding = 0;
        e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e.resource_id = 506;
        e.view.format = 16;
        e.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        append(v, e);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{542, 524, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 506;
        e0.view.format = 16;
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 505;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    f.set_compute_pipeline(530);
    set_bind_group2(f, 540);
    f.dispatch_compute(1, 1, 1);
    f.set_compute_pipeline(531);
    set_bind_group2(f, 541);
    f.dispatch_compute(1, 1, 1);
    f.set_compute_pipeline(532);
    set_bind_group2(f, 542);
    f.dispatch_compute(1, 1, 1);
    f.present();
    ex->execute(f.data(), f.size());
    ex->wait_idle();
    ex->poll();
    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.bitcast_twins_created >= 2);
    CHECK(st.bitcast_twin_binds >= 2);
    CHECK(st.bitcast_twin_copies >= 2);
    CHECK(st.bind_group_sample_type_dummies == 0);
    std::vector<uint8_t> out_a, out_b;
    CHECK(ex->read_buffer(500, 0, 16, &out_a, &err));
    if (out_a.size() >= 16) {
        uint32_t rgba[4] = {};
        std::memcpy(rgba, out_a.data(), 16);
        CHECK(rgba[0] == 255u && rgba[1] == 128u && rgba[2] == 64u && rgba[3] == 255u);
    }
    CHECK(ex->read_buffer(505, 0, 16, &out_b, &err));
    if (out_b.size() >= 4) {
        uint32_t bits = 0;
        std::memcpy(&bits, out_b.data(), 4);
        CHECK(bits == 0x40600000u);  // IEEE-754 bits of 3.5f
    }
}
// ---- 8. prewarm RT compute PSO with ro_pack + st_spill + dyn_heap + rt_arena + cube_array_lut ----
void test_prewarm_rt_ro_pack_st_spill_dyn_heap_cube_lut_compute_pso(int* skip) {
    std::printf("-- prewarm RT + ro_pack + st_spill + dyn_heap + cube_array_lut compute PSO\n");
    namespace d3d = gpu::d3d12_state;
    namespace bridge = gpu::bridge;

    const char* kRtFullWgsl = R"(
@group(0) @binding(0) var<storage, read> pg6_cube_lut: array<u32>;
@group(0) @binding(1) var pg6_cube_arr: texture_cube_array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(3) @binding(40) var<storage, read> pg6_ro_direct_0: array<u32>;
@group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<u32>;
@group(3) @binding(24) var<storage, read> pg6_dyn_meta: array<u32>;
@group(3) @binding(25) var<storage, read> pg6_dyn_arena: array<u32>;
@group(3) @binding(26) var<uniform> pg6_dyn_ctx: vec4<u32>;
@group(3) @binding(27) var<storage, read> pg6_dyn_arena1: array<u32>;
@group(3) @binding(16) var<storage, read_write> pg6_rt_arena0: array<u32>;
@group(3) @binding(17) var<storage, read_write> pg6_rt_arena1: array<u32>;
@group(3) @binding(18) var<storage, read_write> pg6_rt_arena2: array<u32>;
@group(3) @binding(19) var<storage, read_write> pg6_rt_arena3: array<u32>;
@group(3) @binding(20) var<storage, read> pg6_rt_dir: array<u32>;
@group(3) @binding(21) var<storage, read_write> pg6_rt_stats: array<u32>;
@compute @workgroup_size(1) fn cs_main() {
  let dims = textureDimensions(pg6_cube_arr);
  let v = pg6_cube_lut[0] + dims.x + pg6_ro_pack[0] + pg6_ro_direct_0[0] +
          pg6_dyn_meta[0] + pg6_dyn_arena[0] + pg6_dyn_ctx.x + pg6_dyn_arena1[0] +
          pg6_rt_dir[0];
  pg6_st_spill[0] = v;
  pg6_rt_arena0[0] = v;
  pg6_rt_arena1[0] = v;
  pg6_rt_arena2[0] = v;
  pg6_rt_arena3[0] = v;
  pg6_rt_stats[0] = v;
  out_buf[0] = v;
}
)";

    constexpr uint64_t kCsId = 0x812A0001ull;
    constexpr uint32_t kCsModule = 601;
    constexpr uint64_t kPackKey = 0x812B0001ull;

    auto make_layout = []() {
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc g0{};
        {
            bridge::LayoutBinding b{};
            b.entry.binding = 0;
            b.entry.visibility = GpuShaderStageBits::Compute;
            b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
            b.entry.view_dimension = gpu::cube_array_heap::kCubeArrayLutViewDimTag;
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
            b.entry.storage_format = gpu::cube_array_heap::kCubeArrayHeapStorageFormatTag;
            b.join.binding = 1;
            b.join.register_class = d3d::DescriptorRangeType::Srv;
            b.join.shader_register = 1;
            g0.bindings.push_back(b);
        }
        {
            bridge::LayoutBinding b{};
            b.entry.binding = 2;
            b.entry.visibility = GpuShaderStageBits::Compute;
            b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
            b.join.binding = 2;
            b.join.register_class = d3d::DescriptorRangeType::Uav;
            b.join.shader_register = 0;
            g0.bindings.push_back(b);
        }
        layout.groups.push_back(std::move(g0));
        layout.rt_arena = true;
        gpu::rt_residency::AddressSource addr{};
        addr.kind = gpu::rt_residency::SourceKind::RootConstants;
        addr.index = 0;
        addr.dword = 0;
        addr.extent = 4096;
        layout.rt_address_sources = {addr};
        layout.ro_pack = true;
        layout.ro_pack_visibility = GpuShaderStageBits::Compute;
        layout.ro_pack_direct = 1;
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
        layout.dyn_heap_extra_arenas = 1;
        layout.dyn_heap_arena1 = true;
        return layout;
    };

    d3d::RootSignatureDesc rsd{};
    {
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
    }
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());
    const auto resolver = [](uint32_t m) { return m == kCsModule ? kPackKey : 0ull; };

    // Step 1: Record the compute pipeline via StateBridgeDevice into the warm list.
    gpu::pipeline_prewarm().reset();
    {
        d3d::DescriptorHeapRegistry heaps;
        bridge::BridgeOptions opts{};
        opts.rt_enabled = true;
        bridge::StateBridgeDevice dev(heaps, opts);
        dev.set_module_pack_key_resolver(resolver);
        dev.set_prewarm_sync(false);
        dev.register_shader_module(kCsId, kCsModule);
        dev.register_pipeline_layout(kCsId, 0, make_layout());
        gpu::pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCsId;
        auto pso = dev.create_compute_pipeline_state(cdesc, &rs);
        CHECK(pso != nullptr);
        gpu::CommandEncoder enc;
        bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(pso.get());
        list.RtRequireRange(0x1000, 1);
        list.Dispatch(1, 1, 1);
    }
    CHECK(gpu::pipeline_prewarm().diagnostics().unrecorded_layout == 0);
    const std::vector<uint8_t> warm = gpu::pipeline_prewarm().save_warm_list();

    // Step 2: Replay the warm list on a fresh StateBridgeDevice and emit prewarm packets.
    gpu::pipeline_prewarm().reset();
    CHECK(gpu::pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));
    gpu::PrewarmTask tasks[2] = {};
    CHECK(gpu::pipeline_prewarm().take(tasks, 2) == 1);
    const gpu::PrewarmDetail detail = gpu::pipeline_prewarm().detail_of(tasks[0].id);
    gpu::PrewarmPipelineDesc desc;
    CHECK(detail != nullptr && gpu::decode_prewarm_pipeline_desc(detail->data(), detail->size(), &desc));
    if (detail == nullptr) return;

    d3d::DescriptorHeapRegistry heaps2;
    bridge::BridgeOptions opts2{};
    opts2.rt_enabled = true;
    bridge::StateBridgeDevice dev2(heaps2, opts2);
    dev2.set_module_pack_key_resolver(resolver);
    dev2.set_prewarm_sync(true);
    dev2.register_shader_module(kCsId, kCsModule);
    dev2.register_pipeline_layout(kCsId, 0, make_layout());

    gpu::CommandEncoder stream;
    stream.create_shader_module(kCsModule, GpuShaderStage::Compute, kRtFullWgsl);
    CHECK(dev2.prewarm_pipeline(desc, kCsModule, 0, tasks[0].id,
                                [&](gpu::CommandEncoder& enc) {
                                    stream.append_raw(enc.data(), enc.size());
                                }) == bridge::PrewarmPipelineResult::Built);
    CHECK(gpu::pipeline_prewarm().complete(tasks[0].id, true, 1));

    // Step 3: Execute the prewarm packet stream on Dawn (WARP) with a fresh BlobCache and verify 0 errors.
    const std::string cache_dir = pg6_test::scratch_path("pg6_prewarm_rt_group3_cache");
    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);
    {
        ExecutorOptions opt;
        opt.width = kW;
        opt.height = kH;
        opt.force_fallback_adapter = true;
        opt.async_pipelines = false;
        opt.blob_cache_root = cache_dir;
        NativeExecutor::CreateStatus status;
        std::string err;
        auto ex = NativeExecutor::create(opt, &status, &err);
        if (!ex) {
            *skip = 1;
            gpu::pipeline_prewarm().reset();
            return;
        }
        CHECK(ex->execute(stream.data(), stream.size()) == 0u);
        ex->wait_idle();
        ex->poll();
        const ExecutorStats st = ex->stats();
        CHECK(st.device_errors == 0);
        CHECK(st.invalid_bind_group_layouts == 0);
        CHECK(st.invalid_pipeline_layouts == 0);
        CHECK(st.invalid_pipelines == 0);
        CHECK(st.compute_pipelines >= 1);
        CHECK(st.auto_layout_pipelines == 0);
        CHECK(st.layout_fit_pipelines == 0);
    }
    std::filesystem::remove_all(cache_dir, ec);

    // Step 4: Title dispatch hits the prewarmed pipeline with 0 layout rebuilds!
    gpu::pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCsId;
    auto pso2 = dev2.create_compute_pipeline_state(cdesc, &rs);
    CHECK(pso2 != nullptr);
    gpu::CommandEncoder title_enc;
    bridge::CommandListBridge list2(dev2, title_enc);
    CHECK(list2.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list2.SetComputePipelineState(pso2.get());
    list2.RtRequireRange(0x1000, 1);
    list2.Dispatch(1, 1, 1);
    CHECK(gpu::pipeline_prewarm().diagnostics().layout_rebuilds == 0);
    CHECK(gpu::pipeline_prewarm().use_stats().pipelines_hit == 1);
    gpu::pipeline_prewarm().reset();
}

// End-to-end Dawn/WARP test: a cold >=256 KiB prewarmed compute shader MUST materialize on
// shader_workers and compile asynchronously while idle BEFORE its first dispatch, producing
// 0 pipeline_pending_skips when the first dispatch arrives.
void test_cold_heavy_prewarm_compiles_before_first_dispatch(int* skip) {
    constexpr uint64_t kHeavyHash = 0x55aa112233445566ull;
    // Build a valid >= 260 KiB WGSL compute shader (padded with harmless comments so Tint parses fast
    // while its byte size exceeds kColdDeferHugeBytes = 256 KiB).
    std::string wgsl = "@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;\n";
    wgsl.reserve(280u * 1024u);
    for (int i = 0; i < 4200; ++i) {
        wgsl += "// prewarm cold heavy compute shader padding line for >= 256 KiB test\n";
    }
    wgsl += "@compute @workgroup_size(1) fn cs_main() { out_buf[0] = 0x13572468u; }\n";
    CHECK(wgsl.size() >= 256u * 1024u);

    const std::string pack_path =
        (std::filesystem::temp_directory_path() / "pg6_test_cold_heavy_prewarm.wgsl.pack").string();
    {
        std::vector<uint8_t> blob;
        blob.insert(blob.end(), {'W', 'G', 'P', 'K'});
        auto put32 = [&](uint32_t v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            blob.insert(blob.end(), p, p + 4);
        };
        auto put64 = [&](uint64_t v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
            blob.insert(blob.end(), p, p + 8);
        };
        put32(1u);
        put32(1u);
        put32(0u);
        put64(kHeavyHash);
        blob.push_back(3u);  // Compute
        blob.push_back(0u);
        blob.push_back(0u);
        blob.push_back(0u);
        put32(16u + 20u);
        put32(static_cast<uint32_t>(wgsl.size()));
        blob.insert(blob.end(), wgsl.begin(), wgsl.end());
        std::ofstream out(pack_path, std::ios::binary | std::ios::trunc);
        CHECK(static_cast<bool>(out));
        out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }

    ExecutorOptions opt;
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    opt.async_pipelines = true;
    opt.pipeline_wait_frame_ns = 0;  // 0ms wait budget: dispatch MUST succeed immediately without skipping!
    opt.pipeline_wait_fullscreen_ns = 0;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    std::error_code ec;
    if (!ex) {
        std::filesystem::remove(pack_path, ec);
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(pack_path, &err));

    // 1) Prewarm batch: create buffer, layout, shader module, and cold >= 256 KiB compute pipeline (NO dispatch).
    gpu::CommandEncoder prewarm_enc;
    prewarm_enc.create_buffer(1u, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc, 16u);
    prewarm_enc.create_shader_module(2u, GpuShaderStage::Compute, hash_text(kHeavyHash).c_str());
    create_layouts(prewarm_enc, 3u, 4u, {layout_entry(0u, GpuShaderStageBits::Compute, 1u)});
    compute_pipeline(prewarm_enc, 5u, 2u, 4u);
    create_bind_group(prewarm_enc, 6u, 3u, {1u});

    CHECK(ex->execute(prewarm_enc.data(), prewarm_enc.size()) == 0u);
    // Pump idle during simulated loading screen (no dispatch has arrived yet!).
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
        ex->poll();
        if (ex->stats().compute_pipelines >= 1 && compile_idle()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const ExecutorStats pre_st = ex->stats();
    CHECK(pre_st.pipelines_deferred >= 1);
    CHECK(pre_st.pipelines_deferred_built >= 1);
    CHECK(pre_st.compute_pipelines >= 1);

    // 2) First dispatch arrives with 0ms wait budget: must execute immediately with 0 pending skips!
    gpu::CommandEncoder disp_enc;
    disp_enc.set_compute_pipeline(5u);
    set_bind_group2(disp_enc, 6u);
    disp_enc.dispatch_compute(1u, 1u, 1u);
    disp_enc.present();

    CHECK(ex->execute(disp_enc.data(), disp_enc.size()) == 1u);
    ex->wait_idle();
    ex->poll();
    const ExecutorStats post_st = ex->stats();
    CHECK(post_st.device_errors == 0);
    CHECK(post_st.pipeline_pending_skips == 0);
    std::vector<uint8_t> out_bytes;
    CHECK(ex->read_buffer(1u, 0u, 16u, &out_bytes, &err));
    if (out_bytes.size() >= 4u) {
        uint32_t out_word = 0;
        std::memcpy(&out_word, out_bytes.data(), 4u);
        CHECK(out_word == 0x13572468u);
    }

    ex.reset();
    std::filesystem::remove(pack_path, ec);
}

// End-to-end Dawn/WARP test: a 3D r32uint volume (matching live tex=14775 32x32x64 r32uint)
// written via texture_storage_3d<r32uint, write> and bound to a texture_3d<f32> layout entry
// (both with viewfmt=14 r32uint and explicit cross-type viewfmt=16 r32float) routes through
// bitcast_twin (0 sample_type_dummies, 0 device_errors) and preserves every 32-bit pattern
// bit-for-bit across subnormals, -0.0, qNaN, and 0xFFFFFFFF.
void test_3d_r32uint_radiance_volume_bitcast_twin(int* skip) {
    std::printf("-- 3D r32uint radiance volume bitcast twin\n");
    ExecutorOptions opt;
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    if (!ex) {
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(kPack, &err));

    gpu::CommandEncoder f;
    f.create_buffer(700, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 32);
    f.create_buffer(701, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst, 32);
    {
        GpuCreateTexture2Payload td{};
        td.id = 702;
        td.width = 4;
        td.height = 4;
        td.depth_or_layers = 4;
        td.mip_levels = 1;
        td.sample_count = 1;
        td.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::StorageBinding | GpuTextureUsage::CopySrc;
        td.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim3D);
        td.format = 14;  // r32uint
        emit(f, GpuOpcode::CreateTexture2, bytes_of(td));
    }
    f.create_shader_module(710, GpuShaderStage::Compute, hash_text(kHashRadvolWrite));
    f.create_shader_module(711, GpuShaderStage::Compute, hash_text(kHashRadvolRead));
    // Writer layout: storage_3d<r32uint, write>
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        le.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        le.storage_format = 14;  // r32uint
        create_layouts(f, 720, 721, {le});
    }
    // Reader layout: texture_3d<f32> (lsub=0 Float, matching live-40 sample_type_dummy) + storage out buf.
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        create_layouts(f, 722, 723, {le, layout_entry(1, GpuShaderStageBits::Compute, 1)});
    }
    compute_pipeline(f, 730, 710, 721);
    compute_pipeline(f, 731, 711, 723);
    // Writer bind group
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{740, 720, 1, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 702;
        e0.view.format = 14;
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        append(v, e0);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    // Reader bind group A: viewfmt = 14 (r32uint) on lsub=0 (Float)
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{741, 722, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 702;
        e0.view.format = 14;  // r32uint
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 700;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    // Reader bind group B: explicit cross-type viewfmt = 16 (r32float) on lsub=0 (Float)
    {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{742, 722, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 702;
        e0.view.format = 16;  // r32float explicit cross-type SRV view
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = 701;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    }
    f.set_compute_pipeline(730);
    set_bind_group2(f, 740);
    f.dispatch_compute(1, 1, 1);
    f.set_compute_pipeline(731);
    set_bind_group2(f, 741);
    f.dispatch_compute(1, 1, 1);
    set_bind_group2(f, 742);
    f.dispatch_compute(1, 1, 1);
    f.present();

    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle();
    ex->poll();
    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.bind_group_sample_type_dummies == 0);
    CHECK(st.bitcast_twin_binds >= 2);

    const uint32_t expected[8] = {
        1u, 42u, 0x0000FFFFu, 0x3F800000u, 0x80000000u, 0x7FC01234u, 0xDEADBEEFu, 0xFFFFFFFFu,
    };
    for (uint32_t buf_id : {700u, 701u}) {
        std::vector<uint8_t> out_bytes;
        CHECK(ex->read_buffer(buf_id, 0, sizeof(expected), &out_bytes, &err));
        CHECK(out_bytes.size() == sizeof(expected));
        if (out_bytes.size() == sizeof(expected)) {
            uint32_t got[8] = {};
            std::memcpy(got, out_bytes.data(), sizeof(got));
            for (int i = 0; i < 8; ++i) {
                if (got[i] != expected[i]) {
                    std::fprintf(stderr, "radvol buf=%u word[%d]: got=0x%08x expected=0x%08x\n",
                                 buf_id, i, got[i], expected[i]);
                }
                CHECK(got[i] == expected[i]);
            }
        }
    }
}

// kGpuOpcodeSubmitSplit (opcode 58): flushing queued work mid-frame before a wrapped ring's
// WriteBuffer overwrites the same buffer bytes must keep the pre-split dispatch reading the
// pre-wrap words and the post-split dispatch reading the post-wrap words.
void test_submit_split_prevents_ring_clobber(int* skip) {
    std::printf("-- SubmitSplit (opcode 58) prevents ring WriteBuffer clobber\n");
    ExecutorOptions opt;
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    if (!ex) {
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(kPack, &err));

    gpu::CommandEncoder f;
    f.begin_frame();
    const uint32_t rw = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
    f.create_buffer(800, rw, 16);  // simulated root-constant / indirect-clamp ring slot
    f.create_buffer(801, rw, 16);  // output slots [0..3]
    f.create_shader_module(810, GpuShaderStage::Compute, hash_text(kHashSubmitSplitCopy));
    create_layouts(f, 820, 821,
                   {layout_entry(0, GpuShaderStageBits::Compute, 2), layout_entry(1, GpuShaderStageBits::Compute, 1)});
    compute_pipeline(f, 830, 810, 821);
    create_bind_group(f, 840, 820, {800, 801});

    const uint32_t pre_wrap[2] = {0x11223344u, 0u};
    f.write_buffer(800, 0, pre_wrap, sizeof(pre_wrap));
    f.set_compute_pipeline(830);
    set_bind_group2(f, 840);
    f.dispatch_compute(1, 1, 1);

    // Ring wraps around: SubmitSplit must flush the first dispatch before the next WriteBuffer runs.
    f.emit_empty(kGpuOpcodeSubmitSplit);

    const uint32_t post_wrap[2] = {0x55667788u, 1u};
    f.write_buffer(800, 0, post_wrap, sizeof(post_wrap));
    f.set_compute_pipeline(830);
    set_bind_group2(f, 840);
    f.dispatch_compute(1, 1, 1);
    f.present();

    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle();
    ex->poll();
    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.unhandled[static_cast<size_t>(kGpuOpcodeSubmitSplit)] == 0);
    CHECK(st.handled[static_cast<size_t>(kGpuOpcodeSubmitSplit)] == 1);

    std::vector<uint8_t> out_bytes;
    CHECK(ex->read_buffer(801, 0, 8, &out_bytes, &err));
    CHECK(out_bytes.size() == 8);
    if (out_bytes.size() == 8) {
        uint32_t got[2] = {};
        std::memcpy(got, out_bytes.data(), sizeof(got));
        CHECK(got[0] == 0x11223344u);
        CHECK(got[1] == 0x55667788u);
    }
}

// One r32float 2D texture bound simultaneously as BOTH texture_2d<i32> (r32sint bitcast twin) and
// texture_2d<u32> (r32uint bitcast twin) -- matching tex=15297/15314 in live-43/44 -- must route
// both bindings through lossless bitcast twins (0 sample_type_dummies) and refresh both after writes.
void test_multi_format_bitcast_twins_same_texture(int* skip) {
    std::printf("-- multi-format bitcast twins on one r32float texture (sint + uint)\n");
    ExecutorOptions opt;
    opt.width = kW;
    opt.height = kH;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus status;
    std::string err;
    auto ex = NativeExecutor::create(opt, &status, &err);
    if (!ex) {
        *skip = 1;
        return;
    }
    CHECK(ex->load_wgsl_pack(kPack, &err));

    gpu::CommandEncoder f;
    f.begin_frame();
    const uint32_t rw = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
    f.create_buffer(850, rw, 16);  // sint reader output
    f.create_buffer(851, rw, 16);  // uint reader output
    {
        GpuCreateTexture2Payload td{};
        td.id = 852;
        td.width = 4;
        td.height = 4;
        td.depth_or_layers = 1;
        td.mip_levels = 1;
        td.sample_count = 1;
        td.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::CopyDst | GpuTextureUsage::CopySrc;
        td.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D);
        td.format = 16;  // r32float
        emit(f, GpuOpcode::CreateTexture2, bytes_of(td));
    }
    f.create_shader_module(860, GpuShaderStage::Compute, hash_text(kHashBitcastS32Read));
    f.create_shader_module(861, GpuShaderStage::Compute, hash_text(kHashBitcastU32Read));
    // Layout A: texture_2d<i32> (lsub=3 Sint)
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Sint);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        create_layouts(f, 870, 871, {le, layout_entry(1, GpuShaderStageBits::Compute, 1)});
    }
    // Layout B: texture_2d<u32> (lsub=4 Uint)
    {
        GpuBindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = GpuShaderStageBits::Compute;
        le.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Uint);
        le.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        create_layouts(f, 872, 873, {le, layout_entry(1, GpuShaderStageBits::Compute, 1)});
    }
    compute_pipeline(f, 880, 860, 871);
    compute_pipeline(f, 881, 861, 873);
    auto make_bg = [&](uint32_t bg_id, uint32_t bgl_id, uint32_t out_buf) {
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroup2Payload{bg_id, bgl_id, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0;
        e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 852;
        e0.view.format = 16;  // r32float
        e0.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        GpuBindGroupEntry2 e1{};
        e1.binding = 1;
        e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        e1.resource_id = out_buf;
        append(v, e0);
        append(v, e1);
        emit(f, GpuOpcode::CreateBindGroup2, v);
    };
    make_bg(890, 870, 850);  // sint -> creates primary r32sint twin
    make_bg(891, 872, 851);  // uint -> creates extra r32uint twin on the same TextureEntry

    auto write_texel0 = [&](gpu::CommandEncoder& enc, uint32_t bits) {
        std::vector<uint32_t> img(16, 0u);
        img[0] = bits;
        GpuWriteTexturePayload wt{};
        wt.texture_id = 852;
        wt.width = 4;
        wt.height = 4;
        wt.depth_or_layers = 1;
        wt.bytes_per_row = 16;
        wt.rows_per_image = 4;
        wt.data_len = 64;
        std::vector<uint8_t> p = bytes_of(wt);
        const auto* raw = reinterpret_cast<const uint8_t*>(img.data());
        p.insert(p.end(), raw, raw + 64);
        emit(enc, GpuOpcode::WriteTexture, p);
    };

    write_texel0(f, 0xBF800000u);  // -1.0f
    f.set_compute_pipeline(880);
    set_bind_group2(f, 890);
    f.dispatch_compute(1, 1, 1);
    f.set_compute_pipeline(881);
    set_bind_group2(f, 891);
    f.dispatch_compute(1, 1, 1);
    f.present();
    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle();
    ex->poll();

    auto check_pair = [&](uint32_t want) {
        for (uint32_t buf : {850u, 851u}) {
            std::vector<uint8_t> b;
            CHECK(ex->read_buffer(buf, 0, 4, &b, &err));
            uint32_t got = 0;
            if (b.size() == 4) std::memcpy(&got, b.data(), 4);
            CHECK(got == want);
        }
    };
    check_pair(0xBF800000u);

    // Second frame: overwrite texel 0 and verify BOTH primary and extra bitcast twins refresh.
    gpu::CommandEncoder f2;
    f2.begin_frame();
    write_texel0(f2, 0x42280000u);  // 42.0f
    f2.set_compute_pipeline(880);
    set_bind_group2(f2, 890);
    f2.dispatch_compute(1, 1, 1);
    f2.set_compute_pipeline(881);
    set_bind_group2(f2, 891);
    f2.dispatch_compute(1, 1, 1);
    f2.present();
    CHECK(ex->execute(f2.data(), f2.size()) == 1u);
    ex->wait_idle();
    ex->poll();

    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.bind_group_sample_type_dummies == 0);
    CHECK(st.bitcast_twins_created >= 2);
    CHECK(st.bitcast_twin_binds >= 2);
    CHECK(st.bitcast_twin_copies >= 4);
    check_pair(0x42280000u);
}

// End-to-end Dawn/WARP test for `// pg6_f16_interp:` pre-rasterization f16x2 -> f32 unpacking:
// verifies smooth linear interpolation across a quad (no bit-pattern interpolation explosion / NaNs)
// on both in-place channels and an allocated extra location.
void test_f16_interp_pre_rasterization_unpack(int* skip) {
    std::printf("-- pg6_f16_interp pre-rasterization f16x2 -> f32 unpack\n");
    ExecutorOptions opt;
    opt.width = 16; opt.height = 16;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus st_c;
    std::string err;
    auto ex = NativeExecutor::create(opt, &st_c, &err);
    if (!ex) { *skip = 1; return; }

    static constexpr const char kVs[] = R"(
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) a0: vec4<f32>,
}
@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>(1.0, -1.0), vec2<f32>( 1.0, 1.0));
    let x01 = pos[vi].x * 0.5 + 0.5;
    let lo_v = mix(0.2, 0.8, x01);
    let hi_v = mix(0.9, 0.1, x01);
    var o: VsOut;
    o.position = vec4<f32>(pos[vi], 0.0, 1.0);
    o.a0 = vec4<f32>(1.0,
                     bitcast<f32>(pack2x16float(vec2<f32>(lo_v, hi_v))),
                     bitcast<f32>(pack2x16float(vec2<f32>(0.0, 0.5))),
                     1.0);
    return o;
}
)";
    static constexpr const char kFs[] = R"(
// pg6_f16_interp: 0.y=0.y.lo,0.z=0.z.hi,1.x=0.y.hi
struct FragIn {
    @location(0) attr_0_: vec4<f32>,
    @location(1) attr_1_: vec4<f32>,
}
@fragment fn fs_main(in: FragIn) -> @location(0) vec4<f32> {
    return vec4<f32>(in.attr_0_.y, in.attr_1_.x, in.attr_0_.z, 1.0);
}
)";
    gpu::CommandEncoder f;
    f.begin_frame();
    GpuCreateTexture2Payload ct{};
    ct.id = 910; ct.width = 16; ct.height = 16; ct.depth_or_layers = 1; ct.mip_levels = 1; ct.sample_count = 1;
    ct.dimension = 1; ct.format = 22;  // rgba8unorm
    ct.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc;
    emit(f, GpuOpcode::CreateTexture2, bytes_of(ct));
    f.create_shader_module(911, GpuShaderStage::Vertex, kVs);
    f.create_shader_module(912, GpuShaderStage::Fragment, kFs);
    GpuCreatePipelineLayoutPayload pl{913, 0, 0, 0, 0};
    emit(f, GpuOpcode::CreatePipelineLayout, bytes_of(pl));
    GpuCreateRenderPipeline2Payload rp{};
    rp.id = 914; rp.pipeline_layout_id = 913; rp.vs_module_id = 911; rp.fs_module_id = 912;
    rp.key.color_target_count = 1; rp.key.color_targets[0].format = 22; rp.key.color_targets[0].write_mask = 0xf;
    rp.key.multisample.count = 1; rp.key.multisample.mask = 0xffffffffu;
    emit(f, GpuOpcode::CreateRenderPipeline2, bytes_of(rp));
    GpuBeginRenderPassPayload bp{};
    bp.color_count = 1; bp.color[0].texture_id = 910; bp.color[0].load_op = 2; bp.color[0].store_op = 1;
    bp.color[0].view.format = 22; bp.color[0].view.dimension = 2; bp.color[0].view.aspect = 0;
    bp.color[0].view.mip_level_count = 1; bp.color[0].view.array_layer_count = 1;
    emit(f, GpuOpcode::BeginRenderPass, bytes_of(bp));
    f.set_pipeline(914);
    f.draw(6, 1, 0, 0);
    emit(f, GpuOpcode::EndRenderPass, {});
    f.present();
    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle();
    ex->poll();

    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0);
    CHECK(st.interstage_vs_compat_patches >= 1);
    std::vector<uint8_t> px;
    uint32_t rw = 0, rh = 0;
    CHECK(ex->read_texture(910, 0, &px, &rw, &rh, &err));
    CHECK(px.size() >= 16u * 16u * 4u);
    if (px.size() >= 16u * 16u * 4u) {
        // Center pixel x=8 (x01 = 8.5/16 = 0.53125): lo ~= 0.519 (132), hi ~= 0.475 (121), z = 0.5 (128).
        const size_t off = (8u * 16u + 8u) * 4u;
        CHECK(px[off + 0] >= 120 && px[off + 0] <= 145);
        CHECK(px[off + 1] >= 110 && px[off + 1] <= 135);
        CHECK(px[off + 2] >= 125 && px[off + 2] <= 130);
    }
}

// End-to-end Dawn/WARP test for pass 6914 pattern: 16x16 color RTV paired with 8x8 depth32float-stencil8 DSV
// and a 16x16 viewport must proxy depth up to 16x16 so a bottom-bar draw (NDC y in [-1, -0.75]) lands on rows
// 12..15 across all 16 columns (NOT squished into rows 6..7, x=0..7!) while still updating the 8x8 depth buffer.
void test_depth_proxy_preserves_full_color_viewport(int* skip) {
    std::printf("-- depth proxy preserves full color viewport (color > depth)\n");
    ExecutorOptions opt;
    opt.width = 16; opt.height = 16;
    opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus st_c;
    std::string err;
    auto ex = NativeExecutor::create(opt, &st_c, &err);
    if (!ex) { *skip = 1; return; }

    static constexpr const char kVs[] = R"(
@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Two quads: top strip NDC y in [0.75, 1.0] (rows 0..1) and bottom strip NDC y in [-1.0, -0.75] (rows 14..15).
    var p = array<vec2<f32>, 12>(
        vec2<f32>(-1.0,  0.75), vec2<f32>(1.0,  0.75), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0),  vec2<f32>(1.0,  0.75), vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),  vec2<f32>(1.0, -1.0),  vec2<f32>(-1.0, -0.75),
        vec2<f32>(-1.0, -0.75), vec2<f32>(1.0, -1.0),  vec2<f32>( 1.0, -0.75));
    return vec4<f32>(p[vi], 0.5, 1.0);
}
)";
    static constexpr const char kFs[] = R"(
struct PsOut { @location(0) c: vec4<f32>, @builtin(frag_depth) d: f32 }
@fragment fn fs_main() -> PsOut { return PsOut(vec4<f32>(0.0, 0.0, 0.0, 1.0), 0.25); }
)";
    gpu::CommandEncoder f;
    f.begin_frame();
    GpuCreateTexture2Payload ct{};
    ct.id = 920; ct.width = 16; ct.height = 16; ct.depth_or_layers = 1; ct.mip_levels = 1; ct.sample_count = 1;
    ct.dimension = 1; ct.format = 22;  // rgba8unorm
    ct.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::CopySrc | GpuTextureUsage::CopyDst;
    emit(f, GpuOpcode::CreateTexture2, bytes_of(ct));
    GpuCreateTexture2Payload dt{};
    dt.id = 921; dt.width = 8; dt.height = 8; dt.depth_or_layers = 1; dt.mip_levels = 1; dt.sample_count = 1;
    dt.dimension = 1; dt.format = 49;  // depth32float-stencil8
    dt.usage_flags = GpuTextureUsage::RenderAttachment | GpuTextureUsage::TextureBinding | GpuTextureUsage::CopySrc;
    emit(f, GpuOpcode::CreateTexture2, bytes_of(dt));
    f.create_shader_module(922, GpuShaderStage::Vertex, kVs);
    f.create_shader_module(923, GpuShaderStage::Fragment, kFs);
    GpuCreatePipelineLayoutPayload pl{924, 0, 0, 0, 0};
    emit(f, GpuOpcode::CreatePipelineLayout, bytes_of(pl));
    GpuCreateRenderPipeline2Payload rp{};
    rp.id = 925; rp.pipeline_layout_id = 924; rp.vs_module_id = 922; rp.fs_module_id = 923;
    rp.key.color_target_count = 1; rp.key.color_targets[0].format = 22; rp.key.color_targets[0].write_mask = 0xf;
    rp.key.depth_stencil.format = 49; rp.key.depth_stencil.depth_write_enabled = 1; rp.key.depth_stencil.depth_compare = 8;  // Always
    rp.key.multisample.count = 1; rp.key.multisample.mask = 0xffffffffu;
    emit(f, GpuOpcode::CreateRenderPipeline2, bytes_of(rp));

    // Compute shader to read back 8x8 depth32float-stencil8 texels (row 0 and row 5) into buffer 926.
    f.create_buffer(926, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc, 16);
    f.create_shader_module(927, GpuShaderStage::Compute, R"(
@group(0) @binding(0) var dtex: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
@compute @workgroup_size(1) fn cs_main() {
    out_buf[0] = textureLoad(dtex, vec2<i32>(2, 0), 0);
    out_buf[1] = textureLoad(dtex, vec2<i32>(2, 5), 0);
}
)");
    {
        GpuBindGroupLayoutEntry le0{};
        le0.binding = 0; le0.visibility = GpuShaderStageBits::Compute;
        le0.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        le0.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Depth);
        le0.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        std::vector<uint8_t> v;
        append(v, GpuCreateBindGroupLayoutPayload{928, 2, 0, 0, 0});
        append(v, le0);
        append(v, layout_entry(1, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage)));
        emit(f, GpuOpcode::CreateBindGroupLayout, v);
        std::vector<uint8_t> plv;
        append(plv, GpuCreatePipelineLayoutPayload{929, 1, 0, 0, 0});
        append(plv, uint32_t{928});
        emit(f, GpuOpcode::CreatePipelineLayout, plv);
        compute_pipeline(f, 930, 927, 929);
        std::vector<uint8_t> bgv;
        append(bgv, GpuCreateBindGroup2Payload{931, 928, 2, 0});
        GpuBindGroupEntry2 e0{};
        e0.binding = 0; e0.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e0.resource_id = 921; e0.view.format = 49; e0.view.dimension = 2; e0.view.aspect = 1;  // DepthOnly
        GpuBindGroupEntry2 e1{};
        e1.binding = 1; e1.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer); e1.resource_id = 926;
        append(bgv, e0); append(bgv, e1);
        emit(f, GpuOpcode::CreateBindGroup2, bgv);
    }

    // Seed 8x8 depth to 0.75 first.
    GpuBeginRenderPassPayload seed_d{};
    seed_d.depth_stencil.texture_id = 921;
    seed_d.depth_stencil.depth_load_op = 2; seed_d.depth_stencil.depth_store_op = 1;
    seed_d.depth_stencil.depth_clear_value = 0.75f;
    seed_d.depth_stencil.stencil_load_op = 2; seed_d.depth_stencil.stencil_store_op = 1;
    seed_d.depth_stencil.view.format = 49; seed_d.depth_stencil.view.dimension = 2;
    seed_d.depth_stencil.view.mip_level_count = 1; seed_d.depth_stencil.view.array_layer_count = 1;
    emit(f, GpuOpcode::BeginRenderPass, bytes_of(seed_d));
    emit(f, GpuOpcode::EndRenderPass, {});

    // Now render into 16x16 color (cleared white) + 8x8 depth (Load/Store) with 16x16 viewport.
    GpuBeginRenderPassPayload bp{};
    bp.color_count = 1; bp.color[0].texture_id = 920; bp.color[0].load_op = 2; bp.color[0].store_op = 1;
    bp.color[0].clear_value[0] = 1.0f; bp.color[0].clear_value[1] = 1.0f;
    bp.color[0].clear_value[2] = 1.0f; bp.color[0].clear_value[3] = 1.0f;
    bp.color[0].view.format = 22; bp.color[0].view.dimension = 2;
    bp.color[0].view.mip_level_count = 1; bp.color[0].view.array_layer_count = 1;
    bp.depth_stencil.texture_id = 921;
    bp.depth_stencil.depth_load_op = 1; bp.depth_stencil.depth_store_op = 1;
    bp.depth_stencil.stencil_load_op = 1; bp.depth_stencil.stencil_store_op = 1;
    bp.depth_stencil.view.format = 49; bp.depth_stencil.view.dimension = 2;
    bp.depth_stencil.view.mip_level_count = 1; bp.depth_stencil.view.array_layer_count = 1;
    emit(f, GpuOpcode::BeginRenderPass, bytes_of(bp));
    GpuSetViewportPayload vp{0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f};
    emit(f, GpuOpcode::SetViewport, bytes_of(vp));
    f.set_pipeline(925);
    f.draw(12, 1, 0, 0);
    emit(f, GpuOpcode::EndRenderPass, {});
    f.set_compute_pipeline(930);
    set_bind_group2(f, 931);
    f.dispatch_compute(1, 1, 1);
    f.present();
    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle();
    ex->poll();

    CHECK(ex->stats().device_errors == 0);
    std::vector<uint8_t> px;
    uint32_t rw = 0, rh = 0;
    CHECK(ex->read_texture(920, 0, &px, &rw, &rh, &err));
    CHECK(px.size() >= 16u * 16u * 4u);
    if (px.size() >= 16u * 16u * 4u) {
        // Row 0 and row 15 across BOTH left (x=2) and right (x=14) must be black (0).
        CHECK(px[(0u * 16u + 2u) * 4u] == 0 && px[(0u * 16u + 14u) * 4u] == 0);
        CHECK(px[(15u * 16u + 2u) * 4u] == 0 && px[(15u * 16u + 14u) * 4u] == 0);
        // Row 7 (middle, where the old 8x8 squash put the bottom bar!) MUST stay white (255)!
        CHECK(px[(7u * 16u + 2u) * 4u] == 255 && px[(7u * 16u + 14u) * 4u] == 255);
    }
    // Depth 8x8: row 0 must be updated to 0.25 (top bar), while row 5 preserves seeded 0.75!
    std::vector<uint8_t> dp;
    CHECK(ex->read_buffer(926, 0, 8, &dp, &err));
    if (dp.size() == 8) {
        float d0 = 0.0f, d5 = 0.0f;
        std::memcpy(&d0, dp.data(), 4);
        std::memcpy(&d5, dp.data() + 4, 4);
        CHECK(std::abs(d0 - 0.25f) < 0.01f);
        CHECK(std::abs(d5 - 0.75f) < 0.01f);
    }
}

// End-to-end Dawn/WARP test: 2D->Cube twins, r16uint/r16unorm convert twin, r32uint->depth & stencil->float twins.
void test_zero_dummy_twins_cube_norm16_depth(int* skip) {
    std::printf("-- zero-dummy twins: 2d->cube, r16uint/r16unorm, r32uint->depth, stencil->float\n");
    ExecutorOptions opt; opt.width = 16; opt.height = 16; opt.force_fallback_adapter = true;
    NativeExecutor::CreateStatus st_c; std::string err;
    auto ex = NativeExecutor::create(opt, &st_c, &err);
    if (!ex) { *skip = 1; return; }
    gpu::CommandEncoder f; f.begin_frame();
    auto mk_tex = [&](uint32_t id, uint32_t w, uint32_t h, uint8_t fmt, uint32_t usage) {
        GpuCreateTexture2Payload ct{};
        ct.id = id; ct.width = w; ct.height = h; ct.depth_or_layers = 1; ct.mip_levels = 1; ct.sample_count = 1;
        ct.dimension = static_cast<uint8_t>(GpuTextureDimension::Dim2D); ct.format = fmt; ct.usage_flags = usage;
        emit(f, GpuOpcode::CreateTexture2, bytes_of(ct));
    };
    const uint32_t kSampDst = GpuTextureUsage::TextureBinding | GpuTextureUsage::CopyDst;
    mk_tex(940, 4, 4, 22, kSampDst); mk_tex(941, 4, 2, 22, kSampDst);
    mk_tex(942, 2, 2, 7, kSampDst); mk_tex(943, 2, 2, 14, kSampDst);
    mk_tex(944, 2, 2, 49, GpuTextureUsage::RenderAttachment | GpuTextureUsage::TextureBinding);
    std::vector<uint8_t> sq_px(64), ns_px(32);
    for (size_t i = 0; i < 64; i += 4) { sq_px[i] = 64; sq_px[i + 1] = 128; sq_px[i + 2] = 192; sq_px[i + 3] = 255; }
    for (size_t i = 0; i < 32; i += 4) { ns_px[i] = 32; ns_px[i + 1] = 96; ns_px[i + 2] = 160; ns_px[i + 3] = 255; }
    f.write_texture(940, 0, 0, 0, 0, 4, 4, 1, 16, 4, sq_px.data(), 64);
    f.write_texture(941, 0, 0, 0, 0, 4, 2, 1, 16, 2, ns_px.data(), 32);
    const uint16_t u16_px[4] = {0x8000u, 0x8000u, 0x8000u, 0x8000u};
    f.write_texture(942, 0, 0, 0, 0, 2, 2, 1, 4, 2, u16_px, sizeof u16_px);
    const uint32_t d_bits[4] = {0x3E800000u, 0x3E800000u, 0x3E800000u, 0x3E800000u};
    f.write_texture(943, 0, 0, 0, 0, 2, 2, 1, 8, 2, d_bits, sizeof d_bits);
    GpuBeginRenderPassPayload cl{};
    cl.depth_stencil.texture_id = 944; cl.depth_stencil.depth_load_op = 2; cl.depth_stencil.depth_store_op = 1;
    cl.depth_stencil.depth_clear_value = 0.5f; cl.depth_stencil.stencil_load_op = 2; cl.depth_stencil.stencil_store_op = 1;
    cl.depth_stencil.stencil_clear_value = 128u; cl.depth_stencil.view.format = 49; cl.depth_stencil.view.dimension = 2;
    cl.depth_stencil.view.mip_level_count = 1; cl.depth_stencil.view.array_layer_count = 1;
    emit(f, GpuOpcode::BeginRenderPass, bytes_of(cl)); emit(f, GpuOpcode::EndRenderPass, {});
    GpuCreateSampler2Payload sp{}; sp.id = 945; sp.mag_filter = 1; sp.min_filter = 1; sp.mipmap_filter = 1; sp.max_anisotropy = 1;
    emit(f, GpuOpcode::CreateSampler2, bytes_of(sp));
    f.create_buffer(946, GpuBufferUsage::Storage | GpuBufferUsage::CopySrc, 32);
    f.create_shader_module(947, GpuShaderStage::Compute, R"(
@group(0) @binding(0) var c_sq: texture_cube<f32>; @group(0) @binding(1) var c_ns: texture_cube<f32>;
@group(0) @binding(2) var n16: texture_2d<f32>; @group(0) @binding(3) var d_u32: texture_depth_2d;
@group(0) @binding(4) var st_f: texture_2d<f32>; @group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(1) fn cs_main() {
    let a = textureSampleLevel(c_sq, smp, vec3f(1.0, 0.0, 0.0), 0.0);
    let b = textureSampleLevel(c_ns, smp, vec3f(0.0, -1.0, 0.0), 0.0);
    let n = textureSampleLevel(n16, smp, vec2f(0.5, 0.5), 0.0);
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.z;
    out[4] = n.x; out[5] = textureLoad(d_u32, vec2i(0, 0), 0); out[6] = textureLoad(st_f, vec2i(0, 0), 0).y;
}
)");
    auto tle = [](uint32_t b, GpuTextureSampleType st, GpuTextureViewDimension vd) {
        GpuBindGroupLayoutEntry e{};
        e.binding = b; e.visibility = GpuShaderStageBits::Compute; e.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        e.binding_type = static_cast<uint8_t>(st); e.view_dimension = static_cast<uint8_t>(vd); return e;
    };
    GpuBindGroupLayoutEntry sle{};
    sle.binding = 5; sle.visibility = GpuShaderStageBits::Compute; sle.type = static_cast<uint8_t>(GpuBindingLayoutType::Sampler);
    sle.binding_type = static_cast<uint8_t>(GpuSamplerBindingType::Filtering);
    create_layouts(f, 948, 949, {
        tle(0, GpuTextureSampleType::Float, GpuTextureViewDimension::Cube),
        tle(1, GpuTextureSampleType::Float, GpuTextureViewDimension::Cube),
        tle(2, GpuTextureSampleType::Float, GpuTextureViewDimension::Dim2D),
        tle(3, GpuTextureSampleType::Depth, GpuTextureViewDimension::Dim2D),
        tle(4, GpuTextureSampleType::Float, GpuTextureViewDimension::Dim2D),
        sle, layout_entry(6, GpuShaderStageBits::Compute, static_cast<uint8_t>(GpuBufferBindingType::Storage))});
    compute_pipeline(f, 950, 947, 949);
    auto te = [](uint32_t b, uint32_t id, uint8_t fmt, uint8_t asp = 0) {
        GpuBindGroupEntry2 e{}; e.binding = b; e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e.resource_id = id; e.view.format = fmt; e.view.dimension = 2; e.view.aspect = asp; return e;
    };
    std::vector<uint8_t> bgv;
    append(bgv, GpuCreateBindGroup2Payload{951, 948, 7, 0});
    append(bgv, te(0, 940, 22)); append(bgv, te(1, 941, 22)); append(bgv, te(2, 942, 5));
    append(bgv, te(3, 943, 14)); append(bgv, te(4, 944, 49, 2));
    GpuBindGroupEntry2 se{}; se.binding = 5; se.resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler); se.resource_id = 945;
    GpuBindGroupEntry2 be{}; be.binding = 6; be.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer); be.resource_id = 946;
    append(bgv, se); append(bgv, be);
    emit(f, GpuOpcode::CreateBindGroup2, bgv);
    f.set_compute_pipeline(950); set_bind_group2(f, 951); f.dispatch_compute(1, 1, 1);
    f.present();
    CHECK(ex->execute(f.data(), f.size()) == 1u);
    ex->wait_idle(); ex->poll();
    const ExecutorStats st = ex->stats();
    CHECK(st.device_errors == 0 && st.view_dim_unfixable == 0 && st.bind_group_sample_type_dummies == 0 && st.bind_group_depth_layout_dummies == 0);
    std::vector<uint8_t> raw;
    CHECK(ex->read_buffer(946, 0, 28, &raw, &err) && raw.size() == 28);
    if (raw.size() == 28) {
        float v[7]; std::memcpy(v, raw.data(), sizeof v);
        CHECK(std::abs(v[0] - 64.0f / 255.0f) < 0.01f && std::abs(v[1] - 128.0f / 255.0f) < 0.01f);
        CHECK(std::abs(v[2] - 32.0f / 255.0f) < 0.01f && std::abs(v[3] - 160.0f / 255.0f) < 0.01f);
        CHECK(std::abs(v[4] - 32768.0f / 65535.0f) < 0.005f && std::abs(v[5] - 0.25f) < 0.005f && std::abs(v[6] - 128.0f / 255.0f) < 0.01f);
    }
}
}  // namespace

int main() {
    if (!write_pack(kPack)) {
        std::fprintf(stderr, "FAIL: cannot write %s\n", kPack);
        return 1;
    }
    int skip = 0;
    test_splits(false, &skip);
    if (!skip) test_splits(true, &skip);
    if (!skip) test_pipeline_replay(&skip);
    if (!skip) test_intra_pass_rgb9e5_twin_refresh(&skip);
    if (!skip) test_stencil_rg8_twin_y_channel_and_stencil_only_pass(&skip);
    if (!skip) test_fragment_int_output_adaptation(&skip);
    if (!skip) test_bitcast_reinterpret_twins(&skip);
    if (!skip) test_prewarm_rt_ro_pack_st_spill_dyn_heap_cube_lut_compute_pso(&skip);
    if (!skip) test_cold_heavy_prewarm_compiles_before_first_dispatch(&skip);
    if (!skip) test_3d_r32uint_radiance_volume_bitcast_twin(&skip);
    if (!skip) test_submit_split_prevents_ring_clobber(&skip);
    if (!skip) test_multi_format_bitcast_twins_same_texture(&skip);
    if (!skip) test_f16_interp_pre_rasterization_unpack(&skip);
    if (!skip) test_depth_proxy_preserves_full_color_viewport(&skip);
    if (!skip) test_zero_dummy_twins_cube_norm16_depth(&skip);
    std::error_code ec;
    std::filesystem::remove(kPack, ec);
    if (skip) return 77;
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_exec_warp_correctness: ok\n");
    return 0;
}
