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
#include "gpu/d3d12_guest_objects.h"
#include "gpu/gpu_time.h"
#include "gpu/native_exec/native_executor.h"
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
                   kHashShared = 0x00c0de0000000006ull;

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
    const E es[] = {{kHashStep, 3, kStep},     {kHashWriter, 3, kWriter}, {kHashInplace, 3, kInplace},
                    {kHashVs, 1, kCellVs},     {kHashFs, 2, kCellFs},     {kHashShared, 3, kShared}};
    std::vector<uint8_t> pack = {'W', 'G', 'P', 'K', 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0};
    uint32_t offset = 16 + 20 * 6;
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
