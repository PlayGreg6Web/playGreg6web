// Host heap cost of Dawn pipelines (#2419: ~1.3 MiB of mimalloc per pipeline and ~60 KiB per shader module in a
// live boot), measured offline through raw Dawn on WGSL read from a shader pack (v1/v2 "WGPK"), no executor, no guest.
//
//   bench_dawn_pipeline_mem --pack <file.wgsl.pack> [--count N] [--skip S] [--min-kb A] [--max-kb B]
//                           [--mode keep|drop-module|drop-pipeline|module-only] [--every K] [--enable t1,t2] [--disable t3]
//
// Takes the pack's compute shaders (file order, after --skip, WGSL of --min-kb..--max-kb KiB), creates a module and an
// auto-layout compute pipeline for each, and every K shaders prints mimalloc's committed bytes (after a forced
// collect) and the sampled live bytes: the growth per shader and per MiB of WGSL.
//   keep           module handle and pipeline kept (a pipeline pins its module inside Dawn anyway)
//   drop-module    module handle released right after the pipeline is created (the executor's module LRU does this)
//   drop-pipeline  pipeline released right after creation, module kept (cost of the module alone + compile churn)
//   module-only    no pipelines, modules kept (cost of the Tint program per module)
// Built on request only: `cmake --build <dir> --target bench_dawn_pipeline_mem` with -DPLAYGTA6_NATIVE_EXECUTOR=ON.
// Exits 77 without an adapter.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "os/host_alloc_tags.h"
#include "os/host_memory.h"

namespace {

constexpr uint64_t kWait = 30'000'000'000ull;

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

struct PackEntry {
    uint64_t hash = 0, offset = 0;
    uint8_t stage = 0;
    uint32_t length = 0;
};

bool read_toc(std::FILE* f, std::vector<PackEntry>* out) {
    uint8_t hdr[16];
    if (std::fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || std::memcmp(hdr, "WGPK", 4) != 0) return false;
    uint32_t version = 0, count = 0;
    std::memcpy(&version, hdr + 4, 4);
    std::memcpy(&count, hdr + 8, 4);
    if (version != 1 && version != 2) return false;
    const size_t eb = version == 1 ? 20 : 24;
    std::vector<uint8_t> raw(static_cast<size_t>(count) * eb);
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) return false;
    out->reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* p = raw.data() + static_cast<size_t>(i) * eb;
        PackEntry e;
        std::memcpy(&e.hash, p, 8);
        e.stage = p[8];
        if (version == 1) {
            uint32_t off = 0;
            std::memcpy(&off, p + 12, 4);
            std::memcpy(&e.length, p + 16, 4);
            e.offset = off;
        } else {
            std::memcpy(&e.length, p + 12, 4);
            std::memcpy(&e.offset, p + 16, 8);
        }
        out->push_back(e);
    }
    return true;
}

bool read_text(std::FILE* f, const PackEntry& e, std::string* out) {
    out->resize(e.length);
#ifdef _WIN32
    if (_fseeki64(f, static_cast<long long>(e.offset), SEEK_SET) != 0) return false;
#else
    if (fseeko(f, static_cast<off_t>(e.offset), SEEK_SET) != 0) return false;
#endif
    return std::fread(out->data(), 1, out->size(), f) == out->size();
}

// "@compute ... fn name(" -> name ("" when none).
std::string compute_entry(const std::string& wgsl) {
    const size_t at = wgsl.find("@compute");
    if (at == std::string::npos) return "";
    size_t fn = wgsl.find("fn ", at);
    if (fn == std::string::npos) return "";
    fn += 3;
    size_t end = fn;
    while (end < wgsl.size() && (std::isalnum(static_cast<unsigned char>(wgsl[end])) || wgsl[end] == '_')) ++end;
    return wgsl.substr(fn, end - fn);
}

struct Mem {
    uint64_t committed = 0, live = 0, priv = 0;
};

Mem sample() {
    playgta6::os::host_alloc_collect(true);
    const playgta6::os::HostMemorySample s = playgta6::os::host_memory_sample(false);
    Mem m;
    m.committed = s.mi.committed;
    m.priv = s.private_bytes;
    if (const auto* t = playgta6::os::g_host_alloc_tracker.load()) m.live = t->total_live();
    return m;
}

double mib(uint64_t b) { return static_cast<double>(b) / 1048576.0; }

}  // namespace

int main(int argc, char** argv) {
    std::string pack, mode = "keep", enable, disable;
    uint32_t count = 200, skip = 0, every = 50, min_kb = 0, max_kb = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--pack") pack = next();
        else if (a == "--count") count = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--skip") skip = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--every") every = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--min-kb") min_kb = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--max-kb") max_kb = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--mode") mode = next();
        else if (a == "--enable") enable = next();
        else if (a == "--disable") disable = next();
        else {
            std::fprintf(stderr, "unknown argument %s (see the header of tests/bench_dawn_pipeline_mem.cpp)\n", a.c_str());
            return 2;
        }
    }
    if (pack.empty() || (mode != "keep" && mode != "drop-module" && mode != "drop-pipeline" && mode != "module-only")) {
        std::fprintf(stderr, "usage: bench_dawn_pipeline_mem --pack <file> [--count N] [--mode keep|drop-module|drop-pipeline|module-only]\n");
        return 2;
    }
    std::FILE* f = std::fopen(pack.c_str(), "rb");
    std::vector<PackEntry> toc;
    if (f == nullptr || !read_toc(f, &toc)) {
        std::fprintf(stderr, "cannot read the pack TOC of %s\n", pack.c_str());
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
        std::printf("bench_dawn_pipeline_mem: SKIP (no D3D12 adapter)\n");
        return 77;
    }
    const std::vector<std::string> en = split(enable), dis = split(disable);
    std::vector<const char*> en_c, dis_c;
    for (const auto& s : en) en_c.push_back(s.c_str());
    for (const auto& s : dis) dis_c.push_back(s.c_str());
    wgpu::DawnTogglesDescriptor toggles{};
    toggles.enabledToggleCount = en_c.size();
    toggles.enabledToggles = en_c.data();
    toggles.disabledToggleCount = dis_c.size();
    toggles.disabledToggles = dis_c.data();
    wgpu::Limits limits{};
    adapter.GetLimits(&limits);
    limits.nextInChain = nullptr;
    uint64_t errors = 0;
    std::string first_error;
    struct ErrSink {
        uint64_t* n;
        std::string* first;
    } sink{&errors, &first_error};
    wgpu::DeviceDescriptor ddesc{};
    ddesc.nextInChain = &toggles;
    ddesc.requiredLimits = &limits;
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

    // Warm up Dawn / DXC / the driver once so the first sample is not their one-time cost.
    {
        wgpu::ShaderSourceWGSL w{};
        const char* code = "@compute @workgroup_size(1) fn main() {}\n";
        w.code = {code, std::strlen(code)};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &w;
        wgpu::ComputePipelineDescriptor pd{};
        pd.compute.module = device.CreateShaderModule(&md);
        pd.compute.entryPoint = {"main", 4};
        wgpu::ComputePipeline p = device.CreateComputePipeline(&pd);
    }

    const bool keep_module = mode != "drop-module";
    const bool keep_pipeline = mode == "keep" || mode == "drop-module";
    const bool make_pipeline = mode != "module-only";

    const Mem base = sample();
    std::printf("mode=%s count=%u wgsl=%u..%u KiB  base: mimalloc %.1f MiB, live %.1f MiB, private %.1f MiB\n", mode.c_str(), count,
                min_kb, max_kb, mib(base.committed), mib(base.live), mib(base.priv));
    std::printf("%6s %9s %12s %12s %12s %14s %14s\n", "n", "wgsl_MiB", "mimalloc_MiB", "live_MiB", "private_MiB", "mi_KiB/shader", "live_KiB/shdr");

    std::vector<wgpu::ShaderModule> modules;
    std::vector<wgpu::ComputePipeline> pipelines;
    std::string text;
    uint32_t done = 0, seen = 0, pipe_fail = 0;
    uint64_t wgsl_bytes = 0;
    for (const PackEntry& e : toc) {
        if (done >= count) break;
        if (e.stage != 3 || e.length < min_kb * 1024ull || e.length > max_kb * 1024ull) continue;
        if (seen++ < skip) continue;
        if (!read_text(f, e, &text)) continue;
        const std::string ep = compute_entry(text);
        if (ep.empty()) continue;
        wgpu::ShaderSourceWGSL w{};
        w.code = {text.data(), text.size()};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &w;
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgsl_bytes += text.size();
        if (make_pipeline) {
            wgpu::ComputePipelineDescriptor pd{};
            pd.compute.module = mod;
            pd.compute.entryPoint = {ep.data(), ep.size()};
            wgpu::ComputePipeline p = device.CreateComputePipeline(&pd);
            if (!p) ++pipe_fail;
            if (keep_pipeline) pipelines.push_back(std::move(p));
        }
        if (keep_module) modules.push_back(std::move(mod));
        ++done;
        if (done % every == 0 || done == count) {
            const Mem m = sample();
            const double n = done;
            std::printf("%6u %9.1f %12.1f %12.1f %12.1f %14.1f %14.1f\n", done, mib(wgsl_bytes), mib(m.committed), mib(m.live), mib(m.priv),
                        (static_cast<double>(m.committed) - base.committed) / 1024.0 / n,
                        (static_cast<double>(m.live) - base.live) / 1024.0 / n);
            std::fflush(stdout);
        }
    }
    std::printf("done: %u shaders, %u pipeline failures, %llu device errors%s%s\n", done, pipe_fail, static_cast<unsigned long long>(errors),
                first_error.empty() ? "" : ", first: ", first_error.substr(0, 300).c_str());
    // Dropping everything shows what Dawn keeps after the handles are gone.
    pipelines.clear();
    modules.clear();
    for (int i = 0; i < 4; ++i) device.Tick();
    const Mem after = sample();
    std::printf("after releasing all handles: mimalloc %.1f MiB (base %.1f), live %.1f MiB, private %.1f MiB\n", mib(after.committed),
                mib(base.committed), mib(after.live), mib(after.priv));
    std::fclose(f);
    return 0;
}
