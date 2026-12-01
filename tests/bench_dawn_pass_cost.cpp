// Dawn's per-pass CPU cost in the title's heavy-frame shape (#663), on the host's GPU through raw Dawn (no
// executor, no game data): each step is a compute pass with one direct and one indirect dispatch followed by a
// render pass with one draw into the same attachments, every pass binding --groups bind groups. Prints the
// wall-clock time per API call (BeginRenderPass, RenderPassEncoder::End, BeginComputePass, ComputePassEncoder::End,
// DispatchWorkgroupsIndirect, ...) and per frame for Finish and Submit (Dawn's D3D12 backend records the real
// command list in Submit: barriers, lazy clears, descriptor heaps).
//
//   bench_dawn_pass_cost [--steps N] [--frames F] [--groups G (2..adapter max, default 4)] [--variants V]
//                        [--textures T] [--mips M] [--colors C] [--enable t1,t2] [--disable t3] [--implicit-sync]
//                        [--contend K] [--stress K] [--pool P] [--occlusion] [--timestamps] [--depth] [--no-share]
//                        [--no-indirect] [--indirect-slots N] [--backend d3d12|vulkan] [--retain N [--retain-mb M]]
//
// --textures: sampled textures per render bind group (each with --mips levels, from a shared pool); --colors:
// color attachments per render pass. --contend K: K threads create shader modules and compute pipelines all the time
// (live mode's shader workers; needs --implicit-sync to be legal). --stress K: K threads stream through 64 MiB each
// (a loaded host: the guest's threads evict the encoder's caches). --pool: sampled textures in the pool (default
// 512); with --variants it sets the working set (the title keeps ~40k bind groups and thousands of textures live).
// --timestamps: both passes write timestamps. --indirect-slots: the indirect dispatches cycle through N argument slots
// 256 bytes apart (default 1: always the same slot).
// --retain N: instead of the pass bench, N rounds of creating an M MiB (--retain-mb, default 4) buffer, dispatching it
// once indirectly and releasing it, then the process's DXGI video memory: the indirect dispatch validation must not
// keep the released buffers resident (patch 0003's bind group cache).
// --enable/--disable: Dawn device toggles (skip_validation, use_d3d12_render_pass, lazy_clear_resource_on_first_use,
// d3d12_create_not_zeroed_heap, ...). --implicit-sync: the ImplicitDeviceSynchronization feature (a device mutex
// around every call; live mode's executor requests it). --occlusion: every render pass carries an occlusion query
// set (the executor's passes do). --no-share: the draw does not read the buffer the dispatches write (no hazard
// between the passes). Built on request only: `cmake --build <dir> --target bench_dawn_pass_cost` with
// -DPLAYGTA6_NATIVE_EXECUTOR=ON (-DPLAYGTA6_DAWN_PATCHED=ON for the patched Dawn). Exits 77 without an adapter.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

namespace {

constexpr uint64_t kWait = 10'000'000'000ull;

std::string sv(wgpu::StringView s) { return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length) : ""; }

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= s.size()) {
        size_t e = s.find(',', b);
        if (e == std::string::npos) e = s.size();
        if (e > b) out.push_back(s.substr(b, e - b));
        b = e + 1;
    }
    return out;
}

using Clock = std::chrono::steady_clock;

struct Stat {
    const char* name;
    uint64_t ns = 0, calls = 0;
};

enum StatId {
    kBeginCompute, kComputeSetPipeline, kComputeSetBindGroups, kDispatch, kDispatchIndirect, kComputeEnd,
    kBeginRender, kRenderSetPipeline, kRenderSetBindGroups, kDraw, kRenderEnd,
    kFinish, kSubmit, kStatCount
};

Stat g_stats[kStatCount] = {{"BeginComputePass"}, {"cpass.SetPipeline"}, {"cpass.SetBindGroup (all)"}, {"DispatchWorkgroups"},
                            {"DispatchWorkgroupsIndirect"}, {"cpass.End"}, {"BeginRenderPass"}, {"rpass.SetPipeline"},
                            {"rpass.SetBindGroup (all)"}, {"Draw"}, {"rpass.End"}, {"Finish (per frame)"}, {"Submit (per frame)"}};
bool g_measure = false;

template <class F>
auto timed(StatId id, F&& f) {
    const auto t0 = Clock::now();
    if constexpr (std::is_void_v<decltype(f())>) {
        f();
        if (g_measure) g_stats[id].ns += (Clock::now() - t0).count(), ++g_stats[id].calls;
    } else {
        auto r = f();
        if (g_measure) g_stats[id].ns += (Clock::now() - t0).count(), ++g_stats[id].calls;
        return r;
    }
}

wgpu::Buffer make_buffer(const wgpu::Device& d, uint64_t size, wgpu::BufferUsage usage) {
    wgpu::BufferDescriptor bd{};
    bd.size = size;
    bd.usage = usage | wgpu::BufferUsage::CopyDst;
    return d.CreateBuffer(&bd);
}

wgpu::ShaderModule make_module(const wgpu::Device& d, const std::string& code) {
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {code.data(), code.size()};
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    return d.CreateShaderModule(&md);
}

// The process's DXGI local video memory in MiB over every adapter (0 elsewhere).
uint64_t local_video_memory_mib() {
#ifdef _WIN32
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 0;
    uint64_t bytes = 0;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; factory->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i, a.Reset()) {
        Microsoft::WRL::ComPtr<IDXGIAdapter3> a3;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(a.As(&a3)) && SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) bytes += info.CurrentUsage;
    }
    return bytes >> 20;
#else
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t retain = 0, retain_mb = 4;
    uint32_t steps = 3000, frames = 20, warmup = 3, groups = 4, variants = 64, textures = 1, mips = 1, colors = 1, contend = 0, stress = 0, pool_size = 512, indirect_slots = 1;
    bool implicit_sync = false, occlusion = false, timestamps = false, depth = false, share = true, indirect = true;
    std::string enable, disable, backend = "d3d12";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--steps") steps = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--frames") frames = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--warmup") warmup = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--groups") groups = std::max<uint32_t>(2, std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--variants") variants = std::max<uint32_t>(1, std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--textures") textures = std::max<uint32_t>(1, std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--mips") mips = std::clamp<uint32_t>(std::strtoul(next().c_str(), nullptr, 10), 1, 7);
        else if (a == "--colors") colors = std::clamp<uint32_t>(std::strtoul(next().c_str(), nullptr, 10), 1, 8);
        else if (a == "--contend") contend = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--stress") stress = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--indirect-slots") indirect_slots = std::max<uint32_t>(1, std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--pool") pool_size = std::max<uint32_t>(1, std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--timestamps") timestamps = true;
        else if (a == "--enable") enable = next();
        else if (a == "--disable") disable = next();
        else if (a == "--backend") backend = next();
        else if (a == "--implicit-sync") implicit_sync = true;
        else if (a == "--occlusion") occlusion = true;
        else if (a == "--depth") depth = true;
        else if (a == "--no-share") share = false;
        else if (a == "--no-indirect") indirect = false;
        else if (a == "--retain") retain = std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--retain-mb") retain_mb = std::max<uint32_t>(1, std::strtoul(next().c_str(), nullptr, 10));
        else {
            std::fprintf(stderr, "unknown argument %s (see the header of tests/bench_dawn_pass_cost.cpp)\n", a.c_str());
            return 2;
        }
    }

    wgpu::InstanceFeatureName ifeats[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = ifeats;
    wgpu::Instance instance = wgpu::CreateInstance(&idesc);
    wgpu::RequestAdapterOptions aopts{};
    aopts.backendType = backend == "vulkan" ? wgpu::BackendType::Vulkan : wgpu::BackendType::D3D12;
    aopts.powerPreference = wgpu::PowerPreference::HighPerformance;
    wgpu::Adapter adapter;
    if (instance)
        instance.WaitAny(instance.RequestAdapter(
                             &aopts, wgpu::CallbackMode::WaitAnyOnly,
                             [](wgpu::RequestAdapterStatus s, wgpu::Adapter a, wgpu::StringView, wgpu::Adapter* out) {
                                 if (s == wgpu::RequestAdapterStatus::Success) *out = std::move(a);
                             },
                             &adapter),
                         kWait);
    if (!adapter) {
        std::printf("bench_dawn_pass_cost: SKIP (no %s adapter)\n", backend.c_str());
        return 77;
    }
    wgpu::AdapterInfo info;
    adapter.GetInfo(&info);

    const std::vector<std::string> en = split(enable), dis = split(disable);
    std::vector<const char*> en_c, dis_c;
    for (const auto& s : en) en_c.push_back(s.c_str());
    for (const auto& s : dis) dis_c.push_back(s.c_str());
    wgpu::DawnTogglesDescriptor toggles{};
    toggles.enabledToggleCount = en_c.size();
    toggles.enabledToggles = en_c.data();
    toggles.disabledToggleCount = dis_c.size();
    toggles.disabledToggles = dis_c.data();
    std::vector<wgpu::FeatureName> feats;
    if (implicit_sync) {
        if (!adapter.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) {
            std::fprintf(stderr, "adapter lacks ImplicitDeviceSynchronization\n");
            return 1;
        }
        feats.push_back(wgpu::FeatureName::ImplicitDeviceSynchronization);
    }
    if (contend && !implicit_sync) {
        std::fprintf(stderr, "--contend needs --implicit-sync (Dawn calls from several threads)\n");
        return 2;
    }
    if (timestamps) {
        if (!adapter.HasFeature(wgpu::FeatureName::TimestampQuery)) {
            std::fprintf(stderr, "adapter lacks TimestampQuery\n");
            return 1;
        }
        feats.push_back(wgpu::FeatureName::TimestampQuery);
    }
    uint64_t errors = 0;
    std::string first_error;
    struct ErrSink {
        uint64_t* n;
        std::string* first;
    } sink{&errors, &first_error};
    // The adapter's limits (the executor negotiates most of them up to the adapter's value as well).
    wgpu::Limits adapter_limits{};
    adapter.GetLimits(&adapter_limits);
    wgpu::Limits limits = adapter_limits;
    limits.nextInChain = nullptr;
    if (groups > adapter_limits.maxBindGroups) {
        std::fprintf(stderr, "--groups %u: the adapter allows %u bind groups\n", groups, adapter_limits.maxBindGroups);
        return 2;
    }
    wgpu::DeviceDescriptor ddesc{};
    ddesc.nextInChain = &toggles;
    ddesc.requiredLimits = &limits;
    ddesc.requiredFeatureCount = feats.size();
    ddesc.requiredFeatures = feats.data();
    ddesc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView m, ErrSink* s) {
            if ((*s->n)++ == 0) *s->first = sv(m);
        },
        &sink);
    wgpu::Device device;
    instance.WaitAny(adapter.RequestDevice(
                         &ddesc, wgpu::CallbackMode::WaitAnyOnly,
                         [](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView m, wgpu::Device* out) {
                             if (s == wgpu::RequestDeviceStatus::Success) *out = std::move(d);
                             else std::fprintf(stderr, "RequestDevice: %s\n", sv(m).c_str());
                         },
                         &device),
                     kWait);
    if (!device) return 1;
    wgpu::Queue queue = device.GetQueue();

    if (retain) {
        wgpu::ComputePipelineDescriptor pd{};
        pd.compute.module = make_module(device, "@compute @workgroup_size(1) fn main() {}\n");
        const wgpu::ComputePipeline pipe = device.CreateComputePipeline(&pd);
        auto idle = [&] {
            instance.WaitAny(queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}), kWait);
            for (int t = 0; t < 4; ++t) device.Tick();
        };
        idle();
        const uint64_t before = local_video_memory_mib();
        uint64_t peak = before;
        const uint32_t one[3] = {1, 1, 1};
        for (uint32_t i = 0; i < retain; ++i) {
            wgpu::Buffer buf = make_buffer(device, uint64_t{retain_mb} << 20, wgpu::BufferUsage::Indirect | wgpu::BufferUsage::Storage);
            queue.WriteBuffer(buf, 0, one, sizeof one);
            wgpu::CommandEncoder enc = device.CreateCommandEncoder();
            wgpu::ComputePassEncoder cp = enc.BeginComputePass();
            cp.SetPipeline(pipe);
            cp.DispatchWorkgroupsIndirect(buf, 0);
            cp.End();
            const wgpu::CommandBuffer cb = enc.Finish();
            queue.Submit(1, &cb);
            buf = nullptr;  // released: nothing of the application keeps it
            if (i % 32 == 31) {
                idle();
                peak = std::max(peak, local_video_memory_mib());
            }
        }
        idle();
        const uint64_t after = local_video_memory_mib();
        std::printf("bench_dawn_pass_cost --retain: %u buffers of %u MiB created, dispatched and released; video memory %llu MiB before, "
                    "%llu MiB after (+%lld), peak %llu MiB\n",
                    retain, retain_mb, static_cast<unsigned long long>(before), static_cast<unsigned long long>(after),
                    static_cast<long long>(after) - static_cast<long long>(before), static_cast<unsigned long long>(peak));
        return 0;
    }

    // Layouts. Compute: group 0 = the read-write storage buffer the dispatches write; groups 1.. = a uniform buffer
    // each. Render: group 0 = that buffer read-only (--no-share: a buffer of its own); groups 1.. = uniform buffer +
    // --textures sampled textures + sampler.
    const wgpu::ShaderStage vf = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
    auto bgl = [&](std::vector<wgpu::BindGroupLayoutEntry> e) {
        wgpu::BindGroupLayoutDescriptor d{};
        d.entryCount = e.size();
        d.entries = e.data();
        return device.CreateBindGroupLayout(&d);
    };
    wgpu::BindGroupLayoutEntry c_rw{}, c_ub{}, r_ro{}, r_ub{}, r_smp{};
    c_rw.binding = 0, c_rw.visibility = wgpu::ShaderStage::Compute, c_rw.buffer.type = wgpu::BufferBindingType::Storage;
    c_ub.binding = 0, c_ub.visibility = wgpu::ShaderStage::Compute, c_ub.buffer.type = wgpu::BufferBindingType::Uniform;
    r_ro.binding = 0, r_ro.visibility = vf, r_ro.buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
    r_ub.binding = 0, r_ub.visibility = vf, r_ub.buffer.type = wgpu::BufferBindingType::Uniform;
    std::vector<wgpu::BindGroupLayoutEntry> r_entries{r_ub};
    for (uint32_t t = 0; t < textures; ++t) {
        wgpu::BindGroupLayoutEntry r_tex{};
        r_tex.binding = 1 + t, r_tex.visibility = wgpu::ShaderStage::Fragment, r_tex.texture.sampleType = wgpu::TextureSampleType::Float;
        r_tex.texture.viewDimension = wgpu::TextureViewDimension::e2D;
        r_entries.push_back(r_tex);
    }
    r_smp.binding = 1 + textures, r_smp.visibility = wgpu::ShaderStage::Fragment, r_smp.sampler.type = wgpu::SamplerBindingType::Filtering;
    r_entries.push_back(r_smp);
    const wgpu::BindGroupLayout c_bgl0 = bgl({c_rw}), c_bgl = bgl({c_ub}), r_bgl0 = bgl({r_ro}), r_bgl = bgl(r_entries);

    std::string cs, rs;
    cs += "@group(0) @binding(0) var<storage, read_write> outb: array<u32>;\n";
    rs += "@group(0) @binding(0) var<storage, read> inb: array<u32>;\n";
    for (uint32_t g = 1; g < groups; ++g) {
        cs += "@group(" + std::to_string(g) + ") @binding(0) var<uniform> cu" + std::to_string(g) + ": vec4u;\n";
        rs += "@group(" + std::to_string(g) + ") @binding(0) var<uniform> ru" + std::to_string(g) + ": vec4f;\n";
        for (uint32_t t = 0; t < textures; ++t)
            rs += "@group(" + std::to_string(g) + ") @binding(" + std::to_string(1 + t) + ") var rt" + std::to_string(g) + "_" +
                  std::to_string(t) + ": texture_2d<f32>;\n";
        rs += "@group(" + std::to_string(g) + ") @binding(" + std::to_string(1 + textures) + ") var rsm" + std::to_string(g) + ": sampler;\n";
    }
    cs += "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {\n  var v = id.x;\n";
    for (uint32_t g = 1; g < groups; ++g) cs += "  v += cu" + std::to_string(g) + ".x;\n";
    cs += "  outb[id.x & 255u] = v;\n}\n";
    rs += "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
          "  let p = vec2f(f32(i & 1u), f32(i >> 1u)) * 0.01;\n  return vec4f(p + vec2f(f32(inb[i & 255u] & 1u) * 0.001), 0.5, 1.0);\n}\n";
    rs += "struct Out {\n";
    for (uint32_t c = 0; c < colors; ++c) rs += "  @location(" + std::to_string(c) + ") c" + std::to_string(c) + ": vec4f,\n";
    rs += "}\n@fragment fn fs() -> Out {\n  var c = vec4f(0.0);\n";
    for (uint32_t g = 1; g < groups; ++g) {
        const std::string n = std::to_string(g);
        rs += "  c += ru" + n + ";\n";
        for (uint32_t t = 0; t < textures; ++t)
            rs += "  c += textureSampleLevel(rt" + n + "_" + std::to_string(t) + ", rsm" + n + ", vec2f(0.5), 0.0);\n";
    }
    rs += "  var o: Out;\n";
    for (uint32_t c = 0; c < colors; ++c) rs += "  o.c" + std::to_string(c) + " = c;\n";
    rs += "  return o;\n}\n";

    std::vector<wgpu::BindGroupLayout> c_layouts{c_bgl0}, r_layouts{r_bgl0};
    for (uint32_t g = 1; g < groups; ++g) c_layouts.push_back(c_bgl), r_layouts.push_back(r_bgl);
    wgpu::PipelineLayoutDescriptor cpld{}, rpld{};
    cpld.bindGroupLayoutCount = c_layouts.size();
    cpld.bindGroupLayouts = c_layouts.data();
    rpld.bindGroupLayoutCount = r_layouts.size();
    rpld.bindGroupLayouts = r_layouts.data();

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.layout = device.CreatePipelineLayout(&cpld);
    cpd.compute.module = make_module(device, cs);
    const wgpu::ComputePipeline cpipe = device.CreateComputePipeline(&cpd);

    const wgpu::TextureFormat color_fmt = wgpu::TextureFormat::RGBA8Unorm, depth_fmt = wgpu::TextureFormat::Depth32Float;
    const wgpu::ShaderModule rmod = make_module(device, rs);
    std::vector<wgpu::ColorTargetState> cts(colors);
    for (auto& t : cts) t.format = color_fmt;
    wgpu::FragmentState fst{};
    fst.module = rmod;
    fst.targetCount = cts.size();
    fst.targets = cts.data();
    wgpu::DepthStencilState dss{};
    dss.format = depth_fmt;
    dss.depthWriteEnabled = wgpu::OptionalBool::True;
    dss.depthCompare = wgpu::CompareFunction::LessEqual;
    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = device.CreatePipelineLayout(&rpld);
    rpd.vertex.module = rmod;
    rpd.fragment = &fst;
    if (depth) rpd.depthStencil = &dss;
    const wgpu::RenderPipeline rpipe = device.CreateRenderPipeline(&rpd);

    // Resources: --variants distinct bind groups per slot, cycled pass by pass (the title rebinds every pass).
    const wgpu::Buffer shared = make_buffer(device, 1024, wgpu::BufferUsage::Storage);
    const wgpu::Buffer own = make_buffer(device, 1024, wgpu::BufferUsage::Storage);
    const wgpu::Buffer ind = make_buffer(device, 256ull * indirect_slots, wgpu::BufferUsage::Indirect | wgpu::BufferUsage::Storage);
    const uint32_t one[3] = {1, 1, 1};
    for (uint32_t i = 0; i < indirect_slots; ++i) queue.WriteBuffer(ind, 256ull * i, one, sizeof one);
    wgpu::SamplerDescriptor sd{};
    sd.minFilter = sd.magFilter = wgpu::FilterMode::Linear;
    const wgpu::Sampler sampler = device.CreateSampler(&sd);
    auto group = [&](const wgpu::BindGroupLayout& l, std::vector<wgpu::BindGroupEntry> e) {
        wgpu::BindGroupDescriptor d{};
        d.layout = l;
        d.entryCount = e.size();
        d.entries = e.data();
        return device.CreateBindGroup(&d);
    };
    std::vector<std::vector<wgpu::BindGroup>> cgroups(groups), rgroups(groups);
    std::vector<wgpu::Buffer> keep_buffers;
    std::vector<uint8_t> texels(64 * 64 * 4, 128);
    std::vector<wgpu::TextureView> pool;  // sampled textures (mip 0 written, the rest lazily cleared by Dawn)
    for (uint32_t i = 0; i < pool_size; ++i) {
        wgpu::TextureDescriptor td{};
        td.size = {64, 64, 1};
        td.mipLevelCount = mips;
        td.format = wgpu::TextureFormat::RGBA8Unorm;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
        const wgpu::Texture tex = device.CreateTexture(&td);
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = tex;
        wgpu::TexelCopyBufferLayout lay{};
        lay.bytesPerRow = 64 * 4;
        lay.rowsPerImage = 64;
        queue.WriteTexture(&dst, texels.data(), texels.size(), &lay, &td.size);
        pool.push_back(tex.CreateView());
    }
    uint32_t pick = 0x12345u;
    for (uint32_t v = 0; v < variants; ++v) {
        wgpu::BindGroupEntry e{};
        e.binding = 0;
        e.buffer = shared;
        cgroups[0].push_back(group(c_bgl0, {e}));
        e.buffer = share ? shared : own;
        rgroups[0].push_back(group(r_bgl0, {e}));
        for (uint32_t g = 1; g < groups; ++g) {
            const wgpu::Buffer ub = make_buffer(device, 256, wgpu::BufferUsage::Uniform);
            keep_buffers.push_back(ub);
            wgpu::BindGroupEntry ce{};
            ce.binding = 0;
            ce.buffer = ub;
            cgroups[g].push_back(group(c_bgl, {ce}));
            std::vector<wgpu::BindGroupEntry> re(textures + 2);
            re[0].binding = 0, re[0].buffer = ub;
            for (uint32_t t = 0; t < textures; ++t) {
                pick = pick * 1664525u + 1013904223u;
                re[1 + t].binding = 1 + t, re[1 + t].textureView = pool[(pick >> 8) % pool.size()];
            }
            re[textures + 1].binding = textures + 1, re[textures + 1].sampler = sampler;
            rgroups[g].push_back(group(r_bgl, re));
        }
    }

    wgpu::TextureDescriptor ctd{};
    ctd.size = {1280, 720, 1};
    ctd.format = color_fmt;
    ctd.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
    std::vector<wgpu::RenderPassColorAttachment> ca(colors);
    for (auto& a : ca) {
        a.view = device.CreateTexture(&ctd).CreateView();
        a.loadOp = wgpu::LoadOp::Load;
        a.storeOp = wgpu::StoreOp::Store;
    }
    ctd.format = depth_fmt;
    const wgpu::TextureView depth_view = device.CreateTexture(&ctd).CreateView();
    wgpu::QuerySet occ;
    if (occlusion) {
        wgpu::QuerySetDescriptor qd{};
        qd.type = wgpu::QueryType::Occlusion;
        qd.count = 4096;
        occ = device.CreateQuerySet(&qd);
    }
    wgpu::RenderPassDepthStencilAttachment da{};
    da.view = depth_view;
    da.depthLoadOp = wgpu::LoadOp::Load;
    da.depthStoreOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = ca.size();
    rp.colorAttachments = ca.data();
    if (depth) rp.depthStencilAttachment = &da;
    rp.occlusionQuerySet = occ;
    wgpu::QuerySet ts;
    if (timestamps) {
        wgpu::QuerySetDescriptor qd{};
        qd.type = wgpu::QueryType::Timestamp;
        qd.count = 4096;
        ts = device.CreateQuerySet(&qd);
    }
    wgpu::PassTimestampWrites ctw{}, rtw{};
    wgpu::ComputePassDescriptor cpdesc{};
    if (timestamps) cpdesc.timestampWrites = &ctw, rp.timestampWrites = &rtw;
    ctw.querySet = rtw.querySet = ts;

    // Live mode's shader workers: shader modules + pipelines created on other threads under the device mutex.
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> contended_pipelines{0};
    std::vector<std::thread> workers;
    for (uint32_t k = 0; k < contend; ++k)
        workers.emplace_back([&, k] {
            for (uint32_t n = 0; !stop.load(); ++n) {
                const std::string code = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n"
                                         "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {\n"
                                         "  o[id.x] = id.x * " + std::to_string(k * 1000003u + n) + "u;\n}\n";
                wgpu::ComputePipelineDescriptor d{};
                d.compute.module = make_module(device, code);
                device.CreateComputePipeline(&d);
                ++contended_pipelines;
            }
        });
    for (uint32_t k = 0; k < stress; ++k)
        workers.emplace_back([&] {
            std::vector<uint8_t> a(64 << 20, 1), b(64 << 20);
            while (!stop.load()) std::memcpy(b.data(), a.data(), a.size()), std::memcpy(a.data(), b.data(), a.size());
        });
    double gpu_wait_ms = 0;
    for (uint32_t f = 0; f < warmup + frames; ++f) {
        g_measure = f >= warmup;
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        for (uint32_t s = 0; s < steps; ++s) {
            const uint32_t v = s % variants;
            const uint32_t q = s % 1024 * 4;
            ctw.beginningOfPassWriteIndex = q, ctw.endOfPassWriteIndex = q + 1;
            rtw.beginningOfPassWriteIndex = q + 2, rtw.endOfPassWriteIndex = q + 3;
            wgpu::ComputePassEncoder cp = timed(kBeginCompute, [&] { return enc.BeginComputePass(&cpdesc); });
            timed(kComputeSetPipeline, [&] { cp.SetPipeline(cpipe); });
            timed(kComputeSetBindGroups, [&] {
                for (uint32_t g = 0; g < groups; ++g) cp.SetBindGroup(g, cgroups[g][v]);
            });
            timed(kDispatch, [&] { cp.DispatchWorkgroups(1); });
            if (indirect) timed(kDispatchIndirect, [&] { cp.DispatchWorkgroupsIndirect(ind, 256ull * (s % indirect_slots)); });
            timed(kComputeEnd, [&] { cp.End(); });
            wgpu::RenderPassEncoder pass = timed(kBeginRender, [&] { return enc.BeginRenderPass(&rp); });
            timed(kRenderSetPipeline, [&] { pass.SetPipeline(rpipe); });
            timed(kRenderSetBindGroups, [&] {
                for (uint32_t g = 0; g < groups; ++g) pass.SetBindGroup(g, rgroups[g][v]);
            });
            if (occlusion) pass.BeginOcclusionQuery(s % 4096);
            timed(kDraw, [&] { pass.Draw(3); });
            if (occlusion) pass.EndOcclusionQuery();
            timed(kRenderEnd, [&] { pass.End(); });
        }
        wgpu::CommandBuffer cb = timed(kFinish, [&] { return enc.Finish(); });
        timed(kSubmit, [&] { queue.Submit(1, &cb); });
        const auto w0 = Clock::now();
        instance.WaitAny(queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly, [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}),
                         kWait);
        if (g_measure) gpu_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    }
    g_measure = false;
    stop = true;
    for (auto& w : workers) w.join();

    std::printf("bench_dawn_pass_cost: %s %s (%s), steps %u, frames %u, groups %u, variants %u, share %d, indirect %d (%u slots), "
                "textures %u x %u mips, colors %u, depth %d, occlusion %d, timestamps %d, implicit-sync %d, contend %u "
                "(%llu pipelines), stress %u, pool %u, enable [%s], disable [%s]\n",
                sv(info.description).c_str(), backend.c_str(), sv(info.architecture).c_str(), steps, frames, groups, variants,
                share, indirect, indirect_slots, textures, mips, colors, depth, occlusion, timestamps, implicit_sync, contend,
                static_cast<unsigned long long>(contended_pipelines.load()), stress, pool_size, enable.c_str(), disable.c_str());
    double encode_us = 0;
    for (int i = 0; i < kStatCount; ++i) {
        const Stat& s = g_stats[i];
        if (!s.calls) continue;
        const double per = s.ns / 1000.0 / s.calls;
        std::printf("  %-28s %9.2f us/call  (%llu calls)\n", s.name, per, static_cast<unsigned long long>(s.calls));
        if (i < kFinish) encode_us += s.ns / 1000.0;
    }
    const double passes = 2.0 * steps * frames;
    std::printf("  per pass pair: encode %.2f us, Finish %.2f us, Submit %.2f us; per frame: encode %.1f ms, Finish %.1f ms, "
                "Submit %.1f ms, GPU wait %.1f ms\n",
                encode_us / (passes / 2), g_stats[kFinish].ns / 1000.0 / (passes / 2), g_stats[kSubmit].ns / 1000.0 / (passes / 2),
                encode_us / 1000 / frames, g_stats[kFinish].ns / 1e6 / frames, g_stats[kSubmit].ns / 1e6 / frames, gpu_wait_ms / frames);
    if (errors) std::printf("  device errors: %llu (first: %s)\n", static_cast<unsigned long long>(errors), first_error.c_str());
    return errors ? 1 : 0;
}
