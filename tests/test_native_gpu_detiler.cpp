// Unit checks and real Dawn GPU pixel-readback parity tests for NativeGpuDetiler (Issue #2278).
// Verifies 100% bit-for-bit equality against CPU gfx10::detile_surface_subresource across
// uncompressed (1/2/4/8/16 BPE) and block-compressed (BC1/BC7) formats, multiple GFX10 swizzle
// modes (Linear, 256B, 4KB, 64KB, XOR), NPOT dimensions, mip tails, array slices, and staging reuse.
// Exits 77 (CTest: skipped) when the host has no WebGPU adapter (falls back to WARP/CPU adapter on CI).
// Built with -DPLAYGTA6_NATIVE_EXECUTOR=ON.

#include <webgpu/webgpu_cpp.h>
#include <dawn/native/DawnNative.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu/gfx10_detile.h"
#include "gpu/native_exec/native_gpu_detiler.h"

namespace {

using namespace playgta6::gpu;
using namespace playgta6::gpu::native_exec;

static_assert(std::is_same_v<playgta6::gpu::native_exec::NativeGpuDetiler,
                             playgta6::native_exec::NativeGpuDetiler>,
              "Namespace alias must match NativeGpuDetiler");

constexpr uint64_t kWaitForever = UINT64_MAX;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_gpu_detiler.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

std::string sv_to_string(wgpu::StringView s) {
    if (!s.data) return std::string();
    return std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length);
}

std::vector<uint8_t> make_synthetic_bytes(size_t size, uint32_t seed) {
    std::vector<uint8_t> data(size);
    uint32_t x = seed ^ 0x9E3779B9u;
    for (size_t i = 0; i < size; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        data[i] = static_cast<uint8_t>((x ^ static_cast<uint32_t>(i * 131u + 17u)) & 0xFFu);
    }
    return data;
}

// ---- Pure unit tests (no GPU adapter required) ----

void test_align_bytes_per_row() {
    CHECK(NativeGpuDetiler::align_bytes_per_row(0u) == 0u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(1u) == 256u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(4u) == 256u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(255u) == 256u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(256u) == 256u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(257u) == 512u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(512u) == 512u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(1020u) == 1024u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(1024u) == 1024u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(std::numeric_limits<uint32_t>::max()) == 0u);
    CHECK(NativeGpuDetiler::align_bytes_per_row(std::numeric_limits<uint32_t>::max() - 254u) == 0u);
}

void test_supports_matrix() {
    // Swizzle mode support matrix.
    const gfx10::SwizzleMode supported_modes[] = {
        gfx10::SwizzleMode::Linear,
        gfx10::SwizzleMode::Sw256BS,
        gfx10::SwizzleMode::Sw256BD,
        gfx10::SwizzleMode::Sw4KBS,
        gfx10::SwizzleMode::Sw4KBD,
        gfx10::SwizzleMode::Sw64KBS,
        gfx10::SwizzleMode::Sw64KBD,
        gfx10::SwizzleMode::SwVarS,
        gfx10::SwizzleMode::SwVarD,
        gfx10::SwizzleMode::Sw64KBSX,
        gfx10::SwizzleMode::Sw64KBDX,
        gfx10::SwizzleMode::SwVarSX,
        gfx10::SwizzleMode::SwVarDX,
    };
    for (gfx10::SwizzleMode mode : supported_modes) {
        CHECK(NativeGpuDetiler::is_swizzle_mode_supported(mode));
    }

    const gfx10::SwizzleMode unsupported_modes[] = {
        gfx10::SwizzleMode::Sw256BR,
        gfx10::SwizzleMode::Sw4KBR,
        gfx10::SwizzleMode::Sw64KBR,
        gfx10::SwizzleMode::SwVarR,
        gfx10::SwizzleMode::Sw64KBRX,
        gfx10::SwizzleMode::SwVarRX,
        gfx10::SwizzleMode::Unsupported,
    };
    for (gfx10::SwizzleMode mode : unsupported_modes) {
        CHECK(!NativeGpuDetiler::is_swizzle_mode_supported(mode));
    }

    // Uncompressed 1, 2, 4, 8, 16 BPE accepted.
    for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u}) {
        NativeGpuDetileRequest req{};
        req.swizzle_mode = gfx10::SwizzleMode::Sw64KBD;
        req.width = 64u;
        req.height = 64u;
        req.bytes_per_block = bpe;
        CHECK(NativeGpuDetiler::supports(req));
    }

    // Block-compressed BC1-BC7 (4x4, 8B or 16B) accepted.
    for (uint32_t bpb : {8u, 16u}) {
        NativeGpuDetileRequest req{};
        req.swizzle_mode = gfx10::SwizzleMode::Sw64KBS;
        req.width = 128u;
        req.height = 64u;
        req.block_width = 4u;
        req.block_height = 4u;
        req.bytes_per_block = bpb;
        CHECK(NativeGpuDetiler::supports(req));
    }

    // Reject invalid BPE, invalid block sizes, 3D, MSAA, bad pitch, unsupported modes.
    auto base_req = []() {
        NativeGpuDetileRequest r{};
        r.swizzle_mode = gfx10::SwizzleMode::Sw64KBD;
        r.width = 64u;
        r.height = 64u;
        r.bytes_per_block = 4u;
        return r;
    };

    {
        auto r = base_req();
        r.depth = 4u;  // 3D
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.depth = 0u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.sample_count = 4u;  // MSAA
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.sample_count = 0u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.width = 0u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.height = 0u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.bytes_per_block = 3u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.bytes_per_block = 12u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.block_width = 4u;
        r.block_height = 4u;
        r.bytes_per_block = 4u;  // BC must be 8 or 16 bytes/block
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.block_width = 2u;
        r.block_height = 2u;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.pitch_in_blocks = 32u;  // < blocks_x (64)
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.swizzle_mode = gfx10::SwizzleMode::Sw64KBR;
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.swizzle_mode = gfx10::SwizzleMode::Sw256BD;
        r.in_tail = true;  // 256B has no mip tail
        CHECK(!NativeGpuDetiler::supports(r));
    }
    {
        auto r = base_req();
        r.in_tail = false;
        r.tail_x = 8u;  // tail coords require in_tail == true
        CHECK(!NativeGpuDetiler::supports(r));
    }

    // Device limits rejection checks.
    {
        auto r = base_req();
        r.width = 256u;
        r.height = 256u;  // 256 KiB tiled & linear
        NativeGpuDetileLimits tight{};
        tight.max_storage_buffer_binding_size = 131072u;  // 128 KiB
        CHECK(!NativeGpuDetiler::supports(r, tight));
    }
    {
        auto r = base_req();
        r.width = 256u;
        r.height = 256u;
        NativeGpuDetileLimits tight{};
        tight.max_buffer_size = 65536u;
        CHECK(!NativeGpuDetiler::supports(r, tight));
    }
    {
        auto r = base_req();
        r.width = 128u;
        r.height = 128u;  // 16x16 workgroups
        NativeGpuDetileLimits tight{};
        tight.max_compute_workgroups_per_dimension = 8u;
        CHECK(!NativeGpuDetiler::supports(r, tight));
    }

    // Default stats & null-device fallback behavior.
    NativeGpuDetiler empty_detiler;
    CHECK(empty_detiler.stats().gpu_dispatches == 0u);
    CHECK(empty_detiler.stats().bytes_detiled == 0u);
    CHECK(empty_detiler.stats().fallbacks == 0u);
    CHECK(empty_detiler.stats().staging_reallocs == 0u);
    CHECK(empty_detiler.src_staging_capacity() == 0u);
    CHECK(empty_detiler.dst_staging_capacity() == 0u);
    CHECK(!empty_detiler.pipeline_compiled());
    CHECK(!empty_detiler.supports_on_device(base_req()));
    CHECK(NativeGpuDetiler::wgsl_source() != nullptr);
    CHECK(std::strlen(NativeGpuDetiler::wgsl_source()) > 100u);

    // from_surface_subresource checks (valid 2D + rejected 3D / bad format).
    {
        gfx10::TextureLayoutDesc desc{};
        desc.dxgi_format = 28u;  // RGBA8_UNORM
        desc.width = 64u;
        desc.height = 64u;
        desc.depth = 1u;
        desc.mip_levels = 4u;
        desc.d3d12_layout = 0x10Au;  // Sw64KBD
        const auto req0 = NativeGpuDetileRequest::from_surface_subresource(desc, 0u, 0u);
        CHECK(NativeGpuDetiler::supports(req0));
        const auto req3 = NativeGpuDetileRequest::from_surface_subresource(desc, 3u, 0u);
        CHECK(NativeGpuDetiler::supports(req3));
        CHECK(req3.in_tail);

        desc.depth = 4u;  // 3D -> rejected
        const auto req3d = NativeGpuDetileRequest::from_surface_subresource(desc, 0u, 0u);
        CHECK(!NativeGpuDetiler::supports(req3d));
    }
}

// ---- Real Dawn GPU helpers ----

bool map_read_bytes(wgpu::Instance& instance,
                    wgpu::Buffer& buf,
                    uint64_t byte_size,
                    std::vector<uint8_t>* out) {
    wgpu::MapAsyncStatus ms = wgpu::MapAsyncStatus::Error;
    instance.WaitAny(
        buf.MapAsync(
            wgpu::MapMode::Read, 0u, byte_size, wgpu::CallbackMode::WaitAnyOnly,
            [](wgpu::MapAsyncStatus s, wgpu::StringView, wgpu::MapAsyncStatus* o) { *o = s; },
            &ms),
        kWaitForever);
    if (ms != wgpu::MapAsyncStatus::Success) {
        return false;
    }
    const auto* ptr = static_cast<const uint8_t*>(buf.GetConstMappedRange(0u, byte_size));
    if (!ptr) {
        buf.Unmap();
        return false;
    }
    out->assign(ptr, ptr + byte_size);
    buf.Unmap();
    return true;
}

std::vector<uint8_t> unpack_rows(const std::vector<uint8_t>& padded,
                                 uint32_t row_pitch,
                                 uint32_t tight_row_bytes,
                                 uint32_t rows) {
    if (rows == 0u || tight_row_bytes > row_pitch ||
        padded.size() < static_cast<size_t>(row_pitch) * rows) {
        return {};
    }
    std::vector<uint8_t> tight(static_cast<size_t>(tight_row_bytes) * rows);
    for (uint32_t y = 0u; y < rows; ++y) {
        std::memcpy(tight.data() + static_cast<size_t>(y) * tight_row_bytes,
                    padded.data() + static_cast<size_t>(y) * row_pitch,
                    tight_row_bytes);
    }
    return tight;
}

struct FormatCase {
    const char* name;
    uint32_t dxgi_format;
    wgpu::TextureFormat wgpu_format;
    bool requires_bc;
};

void verify_subresource_parity(wgpu::Instance& instance,
                               wgpu::Device& device,
                               wgpu::Queue& queue,
                               NativeGpuDetiler& detiler,
                               const FormatCase& fmt_case,
                               uint32_t d3d12_layout,
                               uint32_t width,
                               uint32_t height,
                               uint32_t pipe_bank_xor,
                               uint32_t seed,
                               bool has_bc) {
    gfx10::TextureLayoutDesc desc{};
    desc.dxgi_format = fmt_case.dxgi_format;
    desc.width = width;
    desc.height = height;
    desc.depth = 1u;
    desc.mip_levels = 1u;
    desc.d3d12_layout = d3d12_layout;
    desc.pitch_bytes = 0u;
    desc.array_size = 1u;
    desc.pipe_bank_xor = pipe_bank_xor;

    const gfx10::FormatGeometry fg = gfx10::format_geometry(desc.dxgi_format);
    CHECK(fg.supported);
    const size_t surf_size = gfx10::surface_bytes(desc);
    CHECK(surf_size > 0u);

    // Deterministic pseudo-random tiled input buffer.
    const std::vector<uint8_t> tiled_input = make_synthetic_bytes(surf_size, seed);

    // CPU reference via gfx10::detile_surface_subresource.
    std::vector<uint8_t> cpu_linear;
    const gfx10::DetileResult cpu_res =
        gfx10::detile_surface_subresource(desc, 0u, 0u, tiled_input.data(), tiled_input.size(), cpu_linear);
    CHECK(cpu_res.ok);
    if (!cpu_res.ok) {
        std::fprintf(stderr, "CPU detile failed for %s layout=0x%x %ux%u: %s\n", fmt_case.name, d3d12_layout, width,
                     height, cpu_res.error ? cpu_res.error : "unknown");
        return;
    }

    const NativeGpuDetileRequest req = NativeGpuDetileRequest::from_surface_subresource(desc, 0u, 0u);
    CHECK(detiler.supports_on_device(req));

    const uint32_t blocks_x = (width + fg.block_width - 1u) / fg.block_width;
    const uint32_t blocks_y = (height + fg.block_height - 1u) / fg.block_height;
    const uint32_t tight_row = blocks_x * fg.bytes_per_block;
    const uint32_t aligned_row = NativeGpuDetiler::align_bytes_per_row(tight_row);
    const uint64_t readback_bytes = uint64_t{aligned_row} * blocks_y;

    const bool test_texture_path = !fmt_case.requires_bc || has_bc;

    if (test_texture_path) {
        wgpu::TextureDescriptor td{};
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {blocks_x * fg.block_width, blocks_y * fg.block_height, 1u};
        td.format = fmt_case.wgpu_format;
        td.mipLevelCount = 1u;
        td.sampleCount = 1u;
        td.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
        wgpu::Texture tex = device.CreateTexture(&td);
        CHECK(static_cast<bool>(tex));

        wgpu::BufferDescriptor rbd{};
        rbd.size = readback_bytes;
        rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer readback = device.CreateBuffer(&rbd);
        CHECK(static_cast<bool>(readback));

        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        const bool ok = detiler.detile_to_texture(enc, req, tiled_input.data(), tiled_input.size(), tex, 0u, 0u);
        CHECK(ok);
        if (!ok) return;

        wgpu::TexelCopyTextureInfo copy_src{};
        copy_src.texture = tex;
        copy_src.mipLevel = 0u;
        copy_src.origin = {0u, 0u, 0u};
        copy_src.aspect = wgpu::TextureAspect::All;

        wgpu::TexelCopyBufferInfo copy_dst{};
        copy_dst.buffer = readback;
        copy_dst.layout.offset = 0u;
        copy_dst.layout.bytesPerRow = aligned_row;
        copy_dst.layout.rowsPerImage = blocks_y;

        const wgpu::Extent3D extent{blocks_x * fg.block_width, blocks_y * fg.block_height, 1u};
        enc.CopyTextureToBuffer(&copy_src, &copy_dst, &extent);

        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1u, &cb);

        std::vector<uint8_t> gpu_padded;
        CHECK(map_read_bytes(instance, readback, readback_bytes, &gpu_padded));
        const std::vector<uint8_t> gpu_linear = unpack_rows(gpu_padded, aligned_row, tight_row, blocks_y);

        if (gpu_linear != cpu_linear) {
            size_t first_diff = 0u;
            while (first_diff < gpu_linear.size() && first_diff < cpu_linear.size() &&
                   gpu_linear[first_diff] == cpu_linear[first_diff]) {
                ++first_diff;
            }
            std::fprintf(stderr,
                         "FAIL: GPU vs CPU mismatch for %s layout=0x%x %ux%u xor=0x%x at byte %zu (gpu=0x%02x cpu=0x%02x)\n",
                         fmt_case.name, d3d12_layout, width, height, pipe_bank_xor, first_diff,
                         first_diff < gpu_linear.size() ? gpu_linear[first_diff] : 0u,
                         first_diff < cpu_linear.size() ? cpu_linear[first_diff] : 0u);
            ++g_failures;
        }
    } else {
        // Adapter lacks TextureCompressionBC: verify bit-exact parity via detile_to_buffer directly.
        wgpu::BufferDescriptor rbd{};
        rbd.size = readback_bytes;
        rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer readback = device.CreateBuffer(&rbd);
        CHECK(static_cast<bool>(readback));

        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        wgpu::Buffer linear_buf;
        uint32_t out_bpr = 0u;
        const bool ok = detiler.detile_to_buffer(enc, req, tiled_input.data(), tiled_input.size(),
                                                 &linear_buf, &out_bpr);
        CHECK(ok);
        CHECK(static_cast<bool>(linear_buf));
        CHECK(out_bpr == aligned_row);
        if (!ok) return;

        enc.CopyBufferToBuffer(linear_buf, 0u, readback, 0u, readback_bytes);
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1u, &cb);

        std::vector<uint8_t> gpu_padded;
        CHECK(map_read_bytes(instance, readback, readback_bytes, &gpu_padded));
        const std::vector<uint8_t> gpu_linear = unpack_rows(gpu_padded, aligned_row, tight_row, blocks_y);
        CHECK(gpu_linear == cpu_linear);
    }
}

void test_mip_tail_and_array_slices(wgpu::Instance& instance,
                                    wgpu::Device& device,
                                    wgpu::Queue& queue,
                                    NativeGpuDetiler& detiler) {
    gfx10::TextureLayoutDesc desc{};
    desc.dxgi_format = 28u;  // RGBA8_UNORM
    desc.width = 128u;
    desc.height = 128u;
    desc.depth = 1u;
    desc.mip_levels = 5u;    // mip 0 is standard (macro_block_offset > 0), mips 1..4 live in the 64 KiB mip tail
    desc.d3d12_layout = 0x10Au;  // Sw64KBD
    desc.array_size = 2u;

    const size_t total_surf = gfx10::surface_bytes(desc);
    CHECK(total_surf > 0u);
    const std::vector<uint8_t> surface = make_synthetic_bytes(total_surf, 0x77112233u);

    wgpu::TextureDescriptor td{};
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {desc.width, desc.height, desc.array_size};
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.mipLevelCount = desc.mip_levels;
    td.sampleCount = 1u;
    td.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
    wgpu::Texture tex = device.CreateTexture(&td);
    CHECK(static_cast<bool>(tex));

    bool saw_standard_mip = false;
    bool saw_tail_mip = false;
    for (uint32_t slice = 0u; slice < desc.array_size; ++slice) {
        for (uint32_t mip = 0u; mip < desc.mip_levels; ++mip) {
            std::vector<uint8_t> cpu_linear;
            const gfx10::DetileResult cpu_res =
                gfx10::detile_surface_subresource(desc, mip, slice, surface.data(), surface.size(), cpu_linear);
            CHECK(cpu_res.ok);

            const NativeGpuDetileRequest req =
                NativeGpuDetileRequest::from_surface_subresource(desc, mip, slice);
            CHECK(detiler.supports_on_device(req));
            if (req.in_tail) {
                saw_tail_mip = true;
            } else {
                saw_standard_mip = true;
            }

            const uint32_t mip_w = std::max(1u, desc.width >> mip);
            const uint32_t mip_h = std::max(1u, desc.height >> mip);
            const uint32_t tight_row = mip_w * 4u;
            const uint32_t aligned_row = NativeGpuDetiler::align_bytes_per_row(tight_row);
            const uint64_t rb_bytes = uint64_t{aligned_row} * mip_h;

            wgpu::BufferDescriptor rbd{};
            rbd.size = rb_bytes;
            rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            wgpu::Buffer readback = device.CreateBuffer(&rbd);

            wgpu::CommandEncoder enc = device.CreateCommandEncoder();
            CHECK(detiler.detile_to_texture(enc, req, surface.data(), surface.size(), tex, mip, slice));

            wgpu::TexelCopyTextureInfo copy_src{};
            copy_src.texture = tex;
            copy_src.mipLevel = mip;
            copy_src.origin = {0u, 0u, slice};
            copy_src.aspect = wgpu::TextureAspect::All;

            wgpu::TexelCopyBufferInfo copy_dst{};
            copy_dst.buffer = readback;
            copy_dst.layout.offset = 0u;
            copy_dst.layout.bytesPerRow = aligned_row;
            copy_dst.layout.rowsPerImage = mip_h;

            const wgpu::Extent3D extent{mip_w, mip_h, 1u};
            enc.CopyTextureToBuffer(&copy_src, &copy_dst, &extent);
            wgpu::CommandBuffer cb = enc.Finish();
            queue.Submit(1u, &cb);

            std::vector<uint8_t> gpu_padded;
            CHECK(map_read_bytes(instance, readback, rb_bytes, &gpu_padded));
            const std::vector<uint8_t> gpu_linear = unpack_rows(gpu_padded, aligned_row, tight_row, mip_h);
            CHECK(gpu_linear == cpu_linear);
        }
    }
    CHECK(saw_standard_mip);
    CHECK(saw_tail_mip);
}

void test_staging_reuse_and_lifecycle(wgpu::Instance& instance,
                                      wgpu::Device& device,
                                      wgpu::Queue& queue) {
    NativeGpuDetiler detiler(device, queue);
    CHECK(detiler.stats().gpu_dispatches == 0u);
    CHECK(detiler.stats().staging_reallocs == 0u);
    CHECK(!detiler.pipeline_compiled());

    const FormatCase rgba8{"RGBA8_UNORM", 28u, wgpu::TextureFormat::RGBA8Unorm, false};

    // First small dispatch allocates both src and dst staging buffers (2 reallocs).
    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x102u, 16u, 16u, 0u, 5001u, false);
    CHECK(detiler.pipeline_compiled());
    CHECK(detiler.stats().gpu_dispatches == 1u);
    CHECK(detiler.stats().staging_reallocs == 2u);
    CHECK(detiler.stats().bytes_detiled == 16u * 16u * 4u);
    const uint64_t src_cap_1 = detiler.src_staging_capacity();
    const uint64_t dst_cap_1 = detiler.dst_staging_capacity();
    CHECK(src_cap_1 >= 4096u);
    CHECK(dst_cap_1 >= 4096u);

    // Repeated small dispatches reuse both staging buffers with ZERO reallocations.
    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x101u, 16u, 16u, 0u, 5002u, false);
    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x102u, 24u, 16u, 0u, 5003u, false);
    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x105u, 13u, 15u, 0u, 5004u, false);
    CHECK(detiler.stats().gpu_dispatches == 4u);
    CHECK(detiler.stats().staging_reallocs == 2u);
    CHECK(detiler.src_staging_capacity() == src_cap_1);
    CHECK(detiler.dst_staging_capacity() == dst_cap_1);

    // Larger dispatch forces grow-only staging reallocation (256x256 RGBA8 = 256 KiB tiled & linear).
    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x10Au, 256u, 256u, 0u, 5005u, false);
    CHECK(detiler.stats().gpu_dispatches == 5u);
    CHECK(detiler.stats().staging_reallocs == 4u);
    CHECK(detiler.src_staging_capacity() >= 256u * 256u * 4u);
    CHECK(detiler.dst_staging_capacity() >= 256u * 256u * 4u);

    // Unsupported / truncated inputs cleanly increment fallbacks and return false without device errors.
    {
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        NativeGpuDetileRequest bad{};
        bad.swizzle_mode = gfx10::SwizzleMode::Sw64KBR;
        bad.width = 16u;
        bad.height = 16u;
        bad.bytes_per_block = 4u;
        const std::vector<uint8_t> dummy(65536u, 0u);
        CHECK(!detiler.detile_to_buffer(enc, bad, dummy.data(), dummy.size(), nullptr, nullptr));
        CHECK(detiler.stats().fallbacks == 1u);

        NativeGpuDetileRequest trunc{};
        trunc.swizzle_mode = gfx10::SwizzleMode::Sw256BD;
        trunc.width = 16u;
        trunc.height = 16u;
        trunc.bytes_per_block = 4u;
        CHECK(!detiler.detile_to_buffer(enc, trunc, dummy.data(), 128u, nullptr, nullptr));
        CHECK(detiler.stats().fallbacks == 2u);

        // Null destination texture returns false and increments fallbacks once.
        CHECK(!detiler.detile_to_texture(enc, trunc, dummy.data(), dummy.size(), wgpu::Texture{}, 0u, 0u));
        CHECK(detiler.stats().fallbacks == 3u);
    }

    // reset() releases all Dawn staging buffers and pipeline; next dispatch cleanly re-initializes.
    detiler.reset();
    CHECK(detiler.src_staging_capacity() == 0u);
    CHECK(detiler.dst_staging_capacity() == 0u);
    CHECK(!detiler.pipeline_compiled());
    detiler.reset();  // idempotent

    verify_subresource_parity(instance, device, queue, detiler, rgba8, 0x106u, 32u, 32u, 0u, 5006u, false);
    CHECK(detiler.pipeline_compiled());
    CHECK(detiler.stats().gpu_dispatches == 6u);
}

void run_gpu_tests(wgpu::Instance& instance, wgpu::Adapter& adapter) {
    std::vector<std::string> device_errors;
    wgpu::FeatureName req_features[1]{};
    size_t req_feature_count = 0u;
    const bool has_bc = adapter.HasFeature(wgpu::FeatureName::TextureCompressionBC);
    if (has_bc) {
        req_features[req_feature_count++] = wgpu::FeatureName::TextureCompressionBC;
    }

    wgpu::DeviceDescriptor ddesc{};
    if (req_feature_count > 0u) {
        ddesc.requiredFeatureCount = req_feature_count;
        ddesc.requiredFeatures = req_features;
    }
    ddesc.SetUncapturedErrorCallback(
        [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView msg, std::vector<std::string>* errs) {
            errs->push_back(sv_to_string(msg));
        },
        &device_errors);

    wgpu::Device device;
    instance.WaitAny(
        adapter.RequestDevice(
            &ddesc, wgpu::CallbackMode::WaitAnyOnly,
            [](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView, wgpu::Device* out) {
                if (s == wgpu::RequestDeviceStatus::Success) *out = std::move(d);
            },
            &device),
        kWaitForever);
    CHECK(static_cast<bool>(device));
    if (!device) {
        return;
    }
    wgpu::Queue queue = device.GetQueue();

    // Verify WGSL shader compiles cleanly with zero Tint/DXC errors.
    {
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {NativeGpuDetiler::wgsl_source(), WGPU_STRLEN};
        wgpu::ShaderModuleDescriptor smd{};
        smd.nextInChain = &wgsl;
        wgpu::ShaderModule sm = device.CreateShaderModule(&smd);
        CHECK(static_cast<bool>(sm));
        std::vector<std::string> compile_errors;
        instance.WaitAny(
            sm.GetCompilationInfo(
                wgpu::CallbackMode::WaitAnyOnly,
                [](wgpu::CompilationInfoRequestStatus,
                   const wgpu::CompilationInfo* info,
                   std::vector<std::string>* errs) {
                    if (!info) return;
                    for (size_t i = 0u; i < info->messageCount; ++i) {
                        if (info->messages[i].type == wgpu::CompilationMessageType::Error) {
                            errs->push_back("WGSL line " + std::to_string(info->messages[i].lineNum) + ": " +
                                            sv_to_string(info->messages[i].message));
                        }
                    }
                },
                &compile_errors),
            kWaitForever);
        for (const auto& e : compile_errors) {
            std::fprintf(stderr, "FAIL: %s\n", e.c_str());
            ++g_failures;
        }
    }

    NativeGpuDetiler detiler(device, queue);

    const FormatCase kR8{"R8_UNORM", 61u, wgpu::TextureFormat::R8Unorm, false};
    const FormatCase kRG8{"RG8_UNORM", 49u, wgpu::TextureFormat::RG8Unorm, false};
    const FormatCase kRGBA8{"RGBA8_UNORM", 28u, wgpu::TextureFormat::RGBA8Unorm, false};
    const FormatCase kRGBA16F{"RGBA16F", 10u, wgpu::TextureFormat::RGBA16Float, false};
    const FormatCase kRGBA32F{"RGBA32F", 2u, wgpu::TextureFormat::RGBA32Float, false};
    const FormatCase kBC1{"BC1_UNORM", 71u, wgpu::TextureFormat::BC1RGBAUnorm, true};
    const FormatCase kBC7{"BC7_UNORM", 98u, wgpu::TextureFormat::BC7RGBAUnorm, true};

    uint32_t seed = 1000u;

    // 1 BPE (R8) across Linear, 256B_S, 256B_D, 4KB_S, 64KB_D + NPOT dimensions (partial u32 packing).
    for (uint32_t layout : {0x100u, 0x101u, 0x102u, 0x105u, 0x10Au}) {
        verify_subresource_parity(instance, device, queue, detiler, kR8, layout, 64u, 48u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kR8, 0x102u, 13u, 17u, 0u, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kR8, 0x105u, 37u, 29u, 0u, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kR8, 0x100u, 1u, 1u, 0u, seed++, has_bc);
    // Linear R8 with non-4-byte-multiple footprint (3x1 = 3 bytes) exercises WriteBuffer tail padding.
    {
        gfx10::TextureLayoutDesc lin3{};
        lin3.dxgi_format = 61u;
        lin3.width = 3u;
        lin3.height = 1u;
        lin3.depth = 1u;
        lin3.mip_levels = 1u;
        lin3.d3d12_layout = 1u;  // D3D12_TEXTURE_LAYOUT_ROW_MAJOR (tight 3 bytes)
        const std::vector<uint8_t> src = {0x11u, 0x22u, 0x33u};
        std::vector<uint8_t> cpu_linear;
        CHECK(gfx10::detile_surface_subresource(lin3, 0u, 0u, src.data(), src.size(), cpu_linear).ok);
        const auto req = NativeGpuDetileRequest::from_surface_subresource(lin3, 0u, 0u);
        CHECK(detiler.supports_on_device(req));

        wgpu::TextureDescriptor td{};
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {3u, 1u, 1u};
        td.format = wgpu::TextureFormat::R8Unorm;
        td.mipLevelCount = 1u;
        td.sampleCount = 1u;
        td.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
        wgpu::Texture tex = device.CreateTexture(&td);

        wgpu::BufferDescriptor rbd{};
        rbd.size = 256u;
        rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer rb = device.CreateBuffer(&rbd);

        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        CHECK(detiler.detile_to_texture(enc, req, src.data(), src.size(), tex, 0u, 0u));
        wgpu::TexelCopyTextureInfo csrc{};
        csrc.texture = tex;
        csrc.mipLevel = 0u;
        csrc.origin = {0u, 0u, 0u};
        csrc.aspect = wgpu::TextureAspect::All;
        wgpu::TexelCopyBufferInfo cdst{};
        cdst.buffer = rb;
        cdst.layout.bytesPerRow = 256u;
        cdst.layout.rowsPerImage = 1u;
        const wgpu::Extent3D ext{3u, 1u, 1u};
        enc.CopyTextureToBuffer(&csrc, &cdst, &ext);
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1u, &cb);

        std::vector<uint8_t> got;
        CHECK(map_read_bytes(instance, rb, 256u, &got));
        CHECK(got.size() >= 3u && cpu_linear.size() >= 3u &&
              got[0] == cpu_linear[0] && got[1] == cpu_linear[1] && got[2] == cpu_linear[2]);
    }

    // 2 BPE (RG8) across 256B_D, 4KB_D, 64KB_S + NPOT dimensions (odd width exercises half-word packing).
    for (uint32_t layout : {0x102u, 0x106u, 0x109u}) {
        verify_subresource_parity(instance, device, queue, detiler, kRG8, layout, 48u, 32u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kRG8, 0x106u, 19u, 11u, 0u, seed++, has_bc);

    // 4 BPE (RGBA8) across all verified 2D thin modes including XOR with non-zero pipe_bank_xor + NPOT.
    for (uint32_t layout : {0x100u, 0x101u, 0x102u, 0x105u, 0x106u, 0x109u, 0x10Au}) {
        verify_subresource_parity(instance, device, queue, detiler, kRGBA8, layout, 64u, 64u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kRGBA8, 0x119u, 128u, 64u, 0x5Au, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kRGBA8, 0x11Au, 128u, 64u, 0xA3u, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kRGBA8, 0x10Au, 65u, 33u, 0u, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kRGBA8, 0x102u, 13u, 17u, 0u, seed++, has_bc);

    // 8 BPE (RGBA16F) across 256B_D, 4KB_S, 64KB_D + NPOT.
    for (uint32_t layout : {0x102u, 0x105u, 0x10Au}) {
        verify_subresource_parity(instance, device, queue, detiler, kRGBA16F, layout, 48u, 32u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kRGBA16F, 0x106u, 17u, 13u, 0u, seed++, has_bc);

    // 16 BPE (RGBA32F) across 256B_S, 256B_D, 4KB_D, 64KB_S + NPOT.
    for (uint32_t layout : {0x101u, 0x102u, 0x106u, 0x109u}) {
        verify_subresource_parity(instance, device, queue, detiler, kRGBA32F, layout, 32u, 32u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kRGBA32F, 0x10Au, 15u, 9u, 0u, seed++, has_bc);

    // Block-compressed BC1 (8B/block) and BC7 (16B/block) across 256B, 4KB, 64KB + non-POT block counts.
    for (uint32_t layout : {0x102u, 0x105u, 0x109u, 0x10Au}) {
        verify_subresource_parity(instance, device, queue, detiler, kBC1, layout, 64u, 64u, 0u, seed++, has_bc);
        verify_subresource_parity(instance, device, queue, detiler, kBC7, layout, 64u, 64u, 0u, seed++, has_bc);
    }
    verify_subresource_parity(instance, device, queue, detiler, kBC1, 0x10Au, 36u, 28u, 0u, seed++, has_bc);
    verify_subresource_parity(instance, device, queue, detiler, kBC7, 0x109u, 20u, 12u, 0u, seed++, has_bc);

    // Multi-mip (including mip-tail block) & 2D array slices.
    test_mip_tail_and_array_slices(instance, device, queue, detiler);

    // Multi-dispatch staging buffer reuse, growth, fallbacks, and reset() lifecycle.
    test_staging_reuse_and_lifecycle(instance, device, queue);

    // Flush any pending Dawn device callbacks before checking error count.
    instance.ProcessEvents();
    for (const auto& e : device_errors) {
        std::fprintf(stderr, "FAIL: uncaptured Dawn device error: %s\n", e.c_str());
        ++g_failures;
    }
}

}  // namespace

int main() {
    // 1. Pure CPU/unit checks always execute first (no GPU adapter required).
    test_align_bytes_per_row();
    test_supports_matrix();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_native_gpu_detiler: %d pure unit failure(s)\n", g_failures);
        return 1;
    }

    // 2. Acquire Dawn adapter (hardware GPU if present, otherwise CPU/WARP fallback adapter on CI).
    static const wgpu::InstanceFeatureName kFeatures[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1u;
    idesc.requiredFeatures = kFeatures;

    auto native_instance = std::make_unique<dawn::native::Instance>(&idesc);
    if (!native_instance || !native_instance->Get()) {
        std::printf("test_native_gpu_detiler: pure unit checks OK; GPU readback SKIP (no Dawn instance)\n");
        return 77;
    }
    wgpuInstanceAddRef(native_instance->Get());
    wgpu::Instance instance = wgpu::Instance::Acquire(native_instance->Get());

    wgpu::Adapter adapter;
    instance.WaitAny(
        instance.RequestAdapter(
            nullptr, wgpu::CallbackMode::WaitAnyOnly,
            [](wgpu::RequestAdapterStatus s, wgpu::Adapter a, wgpu::StringView, wgpu::Adapter* out) {
                if (s == wgpu::RequestAdapterStatus::Success) *out = std::move(a);
            },
            &adapter),
        kWaitForever);

    if (!adapter) {
        wgpu::RequestAdapterOptions aopts{};
        for (dawn::native::Adapter& cand : native_instance->EnumerateAdapters(&aopts)) {
            wgpu::AdapterInfo ci{};
            wgpu::Adapter(cand.Get()).GetInfo(&ci);
            if (ci.adapterType != wgpu::AdapterType::CPU) continue;
            wgpuAdapterAddRef(cand.Get());
            adapter = wgpu::Adapter::Acquire(cand.Get());
            break;
        }
    }

    if (!adapter) {
        std::printf("test_native_gpu_detiler: pure unit checks OK; GPU readback SKIP (no WebGPU adapter)\n");
        return 77;
    }

    wgpu::AdapterInfo info{};
    adapter.GetInfo(&info);
    std::printf("test_native_gpu_detiler: adapter=%s (bc=%d)\n",
                sv_to_string(info.description).c_str(),
                adapter.HasFeature(wgpu::FeatureName::TextureCompressionBC) ? 1 : 0);

    run_gpu_tests(instance, adapter);

    if (g_failures > 0) {
        std::fprintf(stderr, "test_native_gpu_detiler: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_gpu_detiler: OK (all unit checks and GPU readbacks bit-exact)\n");
    return 0;
}
