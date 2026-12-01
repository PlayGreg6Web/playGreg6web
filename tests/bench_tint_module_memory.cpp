// Tint's memory cost of a title shader module in Dawn (#2708, #2629): the peak private commit one
// CreateShaderModule (and, with --pipeline, one CreateComputePipeline) adds on top of the process, per WGSL
// byte, so the compile budget (gpu/native_exec/compile_cap_model.h) can be sized from measurements.
// Raw Dawn, no executor. Built on request only (`--target bench_tint_module_memory`).
//
//   bench_tint_module_memory [--pipeline] [--keep-indent] [--concurrent N] [--sample-ms M] <file.wgsl>...
//
// Each file is created in turn on a fresh module and measured (a sampler thread polls the process's private commit
// every --sample-ms, default 2); run one file per process for numbers that do not include earlier modules'
// retained memory. --concurrent N creates the same module on N threads at once (the process's peak over the
// baseline, per module and in total), as the shader workers do. WGSL goes through strip_wgsl_indent like the title's.
// Prints one `module` line per file: wgsl bytes handed to Dawn, wall ms, peak delta MB, retained delta MB, factor.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "gpu/native_exec/shader_text_model.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace {

constexpr uint64_t kWait = 10ull * 1000000000ull;

uint64_t private_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof pmc))
        return pmc.PrivateUsage;
#endif
    return 0;
}

double mb(uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

std::string sv(wgpu::StringView s) { return std::string(s.data ? s.data : "", s.data ? s.length : 0); }

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

struct Sampler {
    explicit Sampler(uint32_t ms) : period(ms) { peak = private_bytes(); th = std::thread([this] { run(); }); }
    ~Sampler() { stop(); }
    uint64_t stop() {
        if (th.joinable()) {
            done = true;
            th.join();
        }
        return peak;
    }
    void run() {
        while (!done) {
            peak = std::max(peak, private_bytes());
            std::this_thread::sleep_for(std::chrono::milliseconds(period));
        }
        peak = std::max(peak, private_bytes());
    }
    uint32_t period;
    std::atomic<bool> done{false};
    uint64_t peak = 0;
    std::thread th;
};

}  // namespace

int main(int argc, char** argv) {
    bool pipeline = false, keep_indent = false;
    uint32_t concurrent = 1, sample_ms = 2;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pipeline") pipeline = true;
        else if (a == "--keep-indent") keep_indent = true;
        else if (a == "--concurrent" && i + 1 < argc) concurrent = std::max<uint32_t>(1, std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--sample-ms" && i + 1 < argc) sample_ms = std::max<uint32_t>(1, std::strtoul(argv[++i], nullptr, 10));
        else files.push_back(a);
    }
    if (files.empty()) {
        std::fprintf(stderr, "usage: bench_tint_module_memory [--pipeline] [--keep-indent] [--concurrent N] [--sample-ms M] <file.wgsl>...\n");
        return 2;
    }

    wgpu::InstanceFeatureName ifeats[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = ifeats;
    wgpu::Instance instance = wgpu::CreateInstance(&idesc);
    wgpu::RequestAdapterOptions aopts{};
    aopts.backendType = wgpu::BackendType::D3D12;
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
        std::printf("bench_tint_module_memory: SKIP (no D3D12 adapter)\n");
        return 77;
    }
    wgpu::Limits limits{};
    adapter.GetLimits(&limits);
    limits.nextInChain = nullptr;
    std::vector<wgpu::FeatureName> feats;
    if (adapter.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) feats.push_back(wgpu::FeatureName::ImplicitDeviceSynchronization);
    else if (concurrent > 1) {
        std::fprintf(stderr, "--concurrent needs ImplicitDeviceSynchronization\n");
        return 1;
    }
    std::atomic<uint64_t> errors{0};
    std::string first_error;
    struct ErrSink {
        std::atomic<uint64_t>* n;
        std::string* first;
    } sink{&errors, &first_error};
    wgpu::DeviceDescriptor ddesc{};
    ddesc.requiredLimits = &limits;
    ddesc.requiredFeatureCount = feats.size();
    ddesc.requiredFeatures = feats.data();
    ddesc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView m, ErrSink* s) {
            if (s->n->fetch_add(1) == 0) *s->first = sv(m).substr(0, 300);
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
    // Warm Dawn / Tint's one-time allocations with a tiny module so the baseline is steady.
    {
        const std::string tiny = "@compute @workgroup_size(1) fn main() {}\n";
        wgpu::ShaderSourceWGSL w{};
        w.code = {tiny.data(), tiny.size()};
        wgpu::ShaderModuleDescriptor d{};
        d.nextInChain = &w;
        wgpu::ComputePipelineDescriptor pd{};
        pd.compute.module = device.CreateShaderModule(&d);
        device.CreateComputePipeline(&pd);
    }

    for (const std::string& path : files) {
        const std::string raw = read_file(path);
        if (raw.empty()) {
            std::printf("module %s: unreadable\n", path.c_str());
            continue;
        }
        const std::string text = keep_indent ? raw : playgta6::gpu::native_exec::strip_wgsl_indent(raw);
        const uint64_t base = private_bytes();
        errors = 0;
        std::vector<wgpu::ShaderModule> modules(concurrent);
        std::vector<wgpu::ComputePipeline> pipes(concurrent);
        const auto t0 = std::chrono::steady_clock::now();
        Sampler sampler(sample_ms);
        std::vector<std::thread> threads;
        for (uint32_t k = 0; k < concurrent; ++k) {
            threads.emplace_back([&, k] {
                // A distinct text per thread (a trailing comment), or Dawn's module cache would hand every thread the same module.
                const std::string mine = concurrent > 1 ? text + "\n// " + std::to_string(k) + "\n" : text;
                wgpu::ShaderSourceWGSL w{};
                w.code = {mine.data(), mine.size()};
                wgpu::ShaderModuleDescriptor d{};
                d.nextInChain = &w;
                modules[k] = device.CreateShaderModule(&d);
                if (pipeline) {
                    wgpu::ComputePipelineDescriptor pd{};
                    pd.compute.module = modules[k];
                    pipes[k] = device.CreateComputePipeline(&pd);
                }
            });
        }
        for (auto& t : threads) t.join();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t peak = sampler.stop();
        const uint64_t after = private_bytes();
        const double peak_d = mb(peak > base ? peak - base : 0), ret_d = mb(after > base ? after - base : 0);
        const double total_bytes = static_cast<double>(text.size()) * concurrent;
        std::printf("module %s: wgsl %zu bytes (raw %zu), x%u, %.0f ms, peak +%.0f MB, retained +%.0f MB, factor %.0f x (peak / wgsl)%s%s%s\n",
                    path.c_str(), text.size(), raw.size(), concurrent, ms, peak_d, ret_d, peak_d * 1024.0 * 1024.0 / total_bytes,
                    pipeline ? ", with compute pipeline" : "", errors ? ", ERROR: " : "", errors ? first_error.c_str() : "");
        std::fflush(stdout);
        modules.clear();
        pipes.clear();
    }
    return 0;
}
