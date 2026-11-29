// CreateBindGroup2 cost through the native executor on the host's GPU (headless): groups shaped like the
// title's heaviest layouts (44 entries: 16 textures + 15 uniform buffers + 13 samplers; 35 entries mixing
// buffers, textures and samplers; 8 uniform buffers), each with its own resources and explicit texture views,
// created and destroyed in frame-sized batches. Prints the executor's own time per CreateBindGroup2 packet
// (stats().opcode_ns), which includes Dawn's CreateBindGroup and the validation scope around it.
//
//   bench_native_bind_groups [--groups N]   (default 100000; ~40k stay live, like the title)
//
// Exits 77 when the host has no WebGPU adapter. Built with -DPLAYGTA6_NATIVE_EXECUTOR=ON.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/native_exec/native_executor.h"

using namespace playgta6;
using namespace playgta6::gpu::native_exec;

namespace {

template <class T>
void append(std::vector<uint8_t>& v, const T& x) {
    const auto* b = reinterpret_cast<const uint8_t*>(&x);
    v.insert(v.end(), b, b + sizeof x);
}

void emit(gpu::CommandEncoder& enc, GpuOpcode op, const std::vector<uint8_t>& payload) {
    enc.emit_packet(op, payload.data(), static_cast<uint32_t>(payload.size()));
}

GpuBindGroupLayoutEntry layout_entry(uint32_t binding, GpuBindingLayoutType type, uint8_t subtype, uint8_t view_dim = 0) {
    GpuBindGroupLayoutEntry e;
    std::memset(&e, 0, sizeof e);
    e.binding = binding;
    // alternating stages: no stage goes over the per-stage limits (12 uniform buffers, 16 samplers)
    e.visibility = binding % 2 ? GpuShaderStageBits::Vertex : GpuShaderStageBits::Fragment;
    e.type = static_cast<uint8_t>(type);
    e.binding_type = subtype;
    e.view_dimension = view_dim;
    return e;
}

// 'b' uniform buffer, 't' float 2d texture, 's' filtering sampler
std::vector<GpuBindGroupLayoutEntry> layout_of(const char* kinds) {
    std::vector<GpuBindGroupLayoutEntry> v;
    for (uint32_t i = 0; kinds[i]; ++i) {
        if (kinds[i] == 'b') v.push_back(layout_entry(i, GpuBindingLayoutType::Buffer, 0));
        else if (kinds[i] == 't') v.push_back(layout_entry(i, GpuBindingLayoutType::Texture, 0, 2));
        else v.push_back(layout_entry(i, GpuBindingLayoutType::Sampler, 0));
    }
    return v;
}

// A spread of resources over the tables (no locality between consecutive entries or groups).
uint32_t pick(uint32_t k, uint32_t i) {
    uint32_t x = k * 0x9E3779B1u ^ (i + 1) * 0x85EBCA77u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    return x ^ (x >> 12);
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t groups = 100000;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--groups") groups = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    ExecutorOptions opts;
    opts.width = 64;
    opts.height = 32;
    NativeExecutor::CreateStatus status;
    std::string error;
    auto ex = NativeExecutor::create(opts, &status, &error);
    if (!ex) {
        std::fprintf(stderr, "no executor: %s\n", error.c_str());
        return status == NativeExecutor::CreateStatus::NoAdapter ? 77 : 1;
    }
    const char* kLayouts[] = {"ttttttttttttttttbbbbbbbbbbbbbbbsssssssssssss", "btsbbbbbbbbbbbtttttttttsssbbbbbbbbb",
                              "bbbbbbbb"};
    // About the title's live tables: ~7k buffers, ~4k textures (a quarter storage-capable), 24 samplers.
    constexpr uint32_t kBufs = 8192, kTexs = 4096, kSmps = 24;
    constexpr uint32_t kBuf0 = 1000000, kTex0 = 2000000, kSmp0 = 3000, kBgl0 = 10, kBg0 = 100000;
    gpu::CommandEncoder setup;
    for (uint32_t l = 0; l < 3; ++l) {
        const auto es = layout_of(kLayouts[l]);
        std::vector<uint8_t> bgl;
        append(bgl, GpuCreateBindGroupLayoutPayload{kBgl0 + l, static_cast<uint32_t>(es.size()), 0, 0, 0});
        for (const auto& e : es) append(bgl, e);
        emit(setup, GpuOpcode::CreateBindGroupLayout, bgl);
    }
    for (uint32_t i = 0; i < kBufs; ++i) setup.create_buffer(kBuf0 + i, GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst, 65536);
    for (uint32_t i = 0; i < kTexs; ++i) {
        GpuCreateTexture2Payload ct;
        std::memset(&ct, 0, sizeof ct);
        ct.id = kTex0 + i;
        ct.width = ct.height = 64;
        ct.depth_or_layers = 1;
        ct.mip_levels = 4;
        ct.sample_count = 1;
        ct.usage_flags = GpuTextureUsage::TextureBinding | GpuTextureUsage::CopyDst | (i % 4 == 0 ? GpuTextureUsage::StorageBinding : 0u);
        ct.dimension = 1;
        ct.format = 22;  // rgba8unorm
        std::vector<uint8_t> tv;
        append(tv, ct);
        emit(setup, GpuOpcode::CreateTexture2, tv);
    }
    for (uint32_t i = 0; i < kSmps; ++i) {
        GpuCreateSampler2Payload sp;
        std::memset(&sp, 0, sizeof sp);
        sp.id = kSmp0 + i;
        sp.max_anisotropy = 1;
        sp.lod_max_clamp = 1.0f + static_cast<float>(i);
        std::vector<uint8_t> sv;
        append(sv, sp);
        emit(setup, GpuOpcode::CreateSampler2, sv);
    }
    ex->execute(setup.data(), setup.size());
    const uint32_t op = static_cast<uint32_t>(GpuOpcode::CreateBindGroup2);
    constexpr uint32_t kBatch = 4000;  // about one heavy frame
    uint64_t ns = 0, count = 0;
    const uint64_t errors_before = ex->stats().device_errors, packet_errors_before = ex->stats().packet_errors;
    for (uint32_t done = 0; done < groups; done += kBatch) {
        gpu::CommandEncoder frame;
        frame.begin_frame();
        for (uint32_t k = done; k < done + kBatch && k < groups; ++k) {
            const char* kinds = kLayouts[k % 3];
            std::vector<uint8_t> v;
            const uint32_t n = static_cast<uint32_t>(std::strlen(kinds));
            append(v, GpuCreateBindGroup2Payload{kBg0 + k, kBgl0 + k % 3, n, 0});
            for (uint32_t i = 0; i < n; ++i) {
                GpuBindGroupEntry2 e;
                std::memset(&e, 0, sizeof e);
                e.binding = i;
                if (kinds[i] == 'b') {
                    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
                    e.resource_id = kBuf0 + pick(k, i) % kBufs;
                    e.offset = (k % 200) * 256;
                    e.size = 256;
                } else if (kinds[i] == 't') {
                    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
                    e.resource_id = kTex0 + pick(k, i) % kTexs;
                    e.view.format = 22;
                    e.view.dimension = 2;
                    e.view.base_mip_level = static_cast<uint16_t>((k + i) % 2);
                    e.view.mip_level_count = 2;
                    e.view.array_layer_count = 1;
                } else {
                    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler);
                    e.resource_id = kSmp0 + pick(k, i) % kSmps;
                }
                append(v, e);
            }
            emit(frame, GpuOpcode::CreateBindGroup2, v);
        }
        frame.present();
        const uint64_t ns0 = ex->stats().opcode_ns[op], c0 = ex->stats().handled[op];
        ex->execute(frame.data(), frame.size());
        ns += ex->stats().opcode_ns[op] - ns0;
        count += ex->stats().handled[op] - c0;
        constexpr uint32_t kLive = 40000;  // groups live at once
        if (done + kBatch < kLive) continue;
        gpu::CommandEncoder destroy;
        for (uint32_t k = done + kBatch - kLive; k < done + 2 * kBatch - kLive; ++k) destroy.destroy_resource(kBg0 + k);
        ex->execute(destroy.data(), destroy.size());
    }
    ex->wait_idle();
    std::printf("CreateBindGroup2 x%llu: %.2f us each (device errors %llu, packet errors %llu)\n",
                static_cast<unsigned long long>(count), count ? static_cast<double>(ns) / 1000.0 / static_cast<double>(count) : 0.0,
                static_cast<unsigned long long>(ex->stats().device_errors - errors_before),
                static_cast<unsigned long long>(ex->stats().packet_errors - packet_errors_before));
    std::printf("  of which Dawn's CreateBindGroup: %.2f us each\n",
                count ? static_cast<double>(ex->stats().bind_group_dawn_ns) / 1000.0 / static_cast<double>(count) : 0.0);
    return 0;
}
