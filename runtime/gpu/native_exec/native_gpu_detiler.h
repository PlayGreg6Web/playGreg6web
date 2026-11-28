#pragma once

// Standalone, cross-GPU Dawn WGSL compute AMD GFX10 / RDNA2 2D texture detiler (Issue #2278).
// Mirrors web/workers/gpu_detiler.js and runtime/gpu/gfx10_detile.{h,cpp} bit-for-bit using
// standard WebGPU WGSL v1.0 only (no vendor extensions; works on NVIDIA, AMD, Intel, Apple Silicon,
// and Windows WARP software adapter).
//
// Usage contract:
// - Reusable grow-only tiled source staging buffer (STORAGE | COPY_DST), linear output staging
//   buffer (STORAGE | COPY_SRC, 256-byte row-aligned for CopyBufferToTexture), and 64-byte uniform
//   buffer are updated via queue.WriteBuffer at offset 0 on each dispatch.
// - Submit the command encoder (and finish consuming any returned out_linear_buf) before invoking
//   another detile call on the same NativeGpuDetiler instance.
// - Single-threaded: use from the thread owning the wgpu::Device / wgpu::Queue.

#include <webgpu/webgpu_cpp.h>

#include <cstddef>
#include <cstdint>

#include "gpu/gfx10_detile.h"

namespace playgta6::gpu::native_exec {

constexpr uint32_t kWebGpuBytesPerRowAlignment = 256u;
constexpr uint32_t kDetileWorkgroupSizeX = 8u;
constexpr uint32_t kDetileWorkgroupSizeY = 8u;
constexpr uint32_t kDetileUniformU32Count = 16u;
constexpr uint32_t kDetileUniformByteSize = kDetileUniformU32Count * 4u;  // 64 bytes (16-byte aligned)
constexpr uint64_t kDetileStagingGranularityBytes = 4096ull;
constexpr uint64_t kDefaultMaxDetileStagingBytes = 64ull * 1024ull * 1024ull;  // 64 MiB safety cap
constexpr uint64_t kDefaultMaxStorageBufferBindingSize = 128ull * 1024ull * 1024ull;
constexpr uint64_t kDefaultMaxBufferSize = 256ull * 1024ull * 1024ull;
constexpr uint32_t kDefaultMaxComputeWorkgroupsPerDim = 65535u;

// Device capability bounds checked by NativeGpuDetiler::supports().
struct NativeGpuDetileLimits {
    uint64_t max_storage_buffer_binding_size = kDefaultMaxStorageBufferBindingSize;
    uint64_t max_buffer_size = kDefaultMaxBufferSize;
    uint32_t max_compute_workgroups_per_dimension = kDefaultMaxComputeWorkgroupsPerDim;
};

// Describes one 2D GFX10 subresource detile operation.
struct NativeGpuDetileRequest {
    gfx10::SwizzleMode swizzle_mode = gfx10::SwizzleMode::Unsupported;
    uint32_t width = 0;            // Subresource width in texels
    uint32_t height = 0;           // Subresource height in texels
    uint32_t depth = 1;            // Must be 1 (3D textures fall back to CPU)
    uint32_t sample_count = 1;     // Must be 1 (MSAA textures fall back to CPU)
    uint32_t block_width = 1;      // 1 for uncompressed, 4 for BC1-BC7
    uint32_t block_height = 1;     // 1 for uncompressed, 4 for BC1-BC7
    uint32_t bytes_per_block = 0;  // 1, 2, 4, 8, or 16
    uint32_t pitch_in_blocks = 0;  // 0 = tight blocks_x; otherwise >= blocks_x
    uint32_t pipe_bank_xor = 0;    // Optional 8-bit seed for _X swizzle modes (ignored on non-XOR modes)
    uint64_t src_byte_offset = 0;  // Byte offset inside caller's tiled buffer where this subresource starts
    uint32_t tail_x = 0;           // Intra-tail-block element X offset (only when in_tail == true)
    uint32_t tail_y = 0;           // Intra-tail-block element Y offset (only when in_tail == true)
    bool in_tail = false;          // True when subresource resides inside a GFX10 mip-tail block

    // Build a request for a single standalone subresource matching gfx10::detile_subresource().
    static NativeGpuDetileRequest from_subresource(const gfx10::TextureLayoutDesc& desc,
                                                   uint32_t mip = 0u) noexcept;

    // Build a request for one subresource inside a whole surface matching gfx10::detile_surface_subresource().
    // Automatically resolves macro block offsets, console-linear offsets, array slice stride, and mip-tail
    // coordinates when the mip resides inside the tail block.
    static NativeGpuDetileRequest from_surface_subresource(const gfx10::TextureLayoutDesc& desc,
                                                           uint32_t mip = 0u,
                                                           uint32_t array_slice = 0u) noexcept;
};

class NativeGpuDetiler {
public:
    // Sanitized telemetry counters (no copyrighted data or host paths).
    struct Stats {
        uint64_t gpu_dispatches = 0;
        uint64_t bytes_detiled = 0;
        uint64_t fallbacks = 0;
        uint64_t staging_reallocs = 0;
    };

    NativeGpuDetiler() = default;
    explicit NativeGpuDetiler(wgpu::Device device,
                              wgpu::Queue queue = {},
                              uint64_t max_staging_bytes = kDefaultMaxDetileStagingBytes);
    ~NativeGpuDetiler();

    NativeGpuDetiler(const NativeGpuDetiler&) = delete;
    NativeGpuDetiler& operator=(const NativeGpuDetiler&) = delete;
    NativeGpuDetiler(NativeGpuDetiler&&) noexcept;
    NativeGpuDetiler& operator=(NativeGpuDetiler&&) noexcept;

    // True for verified 2D thin GFX10 swizzle modes supported by the WGSL compute kernel.
    static bool is_swizzle_mode_supported(gfx10::SwizzleMode mode) noexcept;

    // Align tight row byte width upward to WebGPU's 256-byte CopyBufferToTexture requirement.
    // Returns 0 if tight_row_bytes is 0 or would overflow uint32_t.
    static uint32_t align_bytes_per_row(uint32_t tight_row_bytes) noexcept;

    // True when `req` is supported on the GPU compute detile path within default WebGPU limits.
    static bool supports(const NativeGpuDetileRequest& req) noexcept;

    // True when `req` is supported within explicit device limits.
    static bool supports(const NativeGpuDetileRequest& req,
                         const NativeGpuDetileLimits& limits) noexcept;

    // Standard WebGPU WGSL v1.0 compute shader source.
    static const char* wgsl_source() noexcept;

    // True when `req` is supported by this detiler instance's Dawn device limits.
    bool supports_on_device(const NativeGpuDetileRequest& req) const noexcept;

    // Upload `tiled_bytes[0..tiled_size)` into the reusable tiled source staging buffer and encode
    // a compute pass on `enc` writing 256-byte row-aligned linear texels/blocks into the reusable
    // linear output buffer. Returns false and increments stats().fallbacks if unsupported or invalid.
    bool detile_to_buffer(wgpu::CommandEncoder& enc,
                          const NativeGpuDetileRequest& req,
                          const uint8_t* tiled_bytes,
                          size_t tiled_size,
                          wgpu::Buffer* out_linear_buf,
                          uint32_t* out_bytes_per_row);

    // Detile `tiled_bytes[0..tiled_size)` into the reusable 256-byte row-aligned linear output buffer
    // and encode CopyBufferToTexture into `(dst_tex, dst_mip, dst_slice)` on `enc`.
    // Returns false and increments stats().fallbacks if unsupported or invalid.
    bool detile_to_texture(wgpu::CommandEncoder& enc,
                           const NativeGpuDetileRequest& req,
                           const uint8_t* tiled_bytes,
                           size_t tiled_size,
                           wgpu::Texture dst_tex,
                           uint32_t dst_mip = 0u,
                           uint32_t dst_slice = 0u);

    // Release all lazily created Dawn buffers, bind groups, layouts, and compute pipeline.
    // Safe to call multiple times; subsequent dispatches will lazily recreate resources if device is valid.
    void reset();

    const Stats& stats() const noexcept { return stats_; }
    const NativeGpuDetileLimits& limits() const noexcept { return limits_; }
    uint64_t src_staging_capacity() const noexcept { return src_staging_size_; }
    uint64_t dst_staging_capacity() const noexcept { return dst_staging_size_; }
    bool pipeline_compiled() const noexcept { return static_cast<bool>(pipeline_); }

private:
    bool ensure_pipeline();
    bool ensure_staging_buffer(wgpu::Buffer& buf,
                               uint64_t& current_size,
                               uint64_t required_bytes,
                               wgpu::BufferUsage usage,
                               const char* label);
    bool ensure_bind_group();
    void upload_source_bytes(const uint8_t* data, size_t byte_len);

    wgpu::Device device_;
    wgpu::Queue queue_;
    uint64_t max_staging_bytes_ = kDefaultMaxDetileStagingBytes;
    NativeGpuDetileLimits limits_{};

    wgpu::ShaderModule shader_module_;
    wgpu::BindGroupLayout bind_group_layout_;
    wgpu::PipelineLayout pipeline_layout_;
    wgpu::ComputePipeline pipeline_;
    wgpu::Buffer uniform_buf_;
    wgpu::Buffer src_staging_;
    uint64_t src_staging_size_ = 0;
    wgpu::Buffer dst_staging_;
    uint64_t dst_staging_size_ = 0;
    wgpu::BindGroup bind_group_;

    Stats stats_{};
};

}  // namespace playgta6::gpu::native_exec

// Convenience alias matching playgta6::native_exec::NativeGpuDetiler.
namespace playgta6::native_exec {
using gpu::native_exec::kDefaultMaxBufferSize;
using gpu::native_exec::kDefaultMaxComputeWorkgroupsPerDim;
using gpu::native_exec::kDefaultMaxDetileStagingBytes;
using gpu::native_exec::kDefaultMaxStorageBufferBindingSize;
using gpu::native_exec::kDetileStagingGranularityBytes;
using gpu::native_exec::kDetileUniformByteSize;
using gpu::native_exec::kDetileUniformU32Count;
using gpu::native_exec::kDetileWorkgroupSizeX;
using gpu::native_exec::kDetileWorkgroupSizeY;
using gpu::native_exec::kWebGpuBytesPerRowAlignment;
using gpu::native_exec::NativeGpuDetileLimits;
using gpu::native_exec::NativeGpuDetileRequest;
using gpu::native_exec::NativeGpuDetiler;
}  // namespace playgta6::native_exec
