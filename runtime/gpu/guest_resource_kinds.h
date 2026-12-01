#pragma once

// Boot report host_memory.guest_resources: the guest's live D3D12 resources by where their bytes live
// (#663). Every guest buffer becomes one host (Dawn) buffer of its full size whatever its placement, so
// these kinds are also the owners of the executor's buffer bytes: buffers created at a fixed GPU address
// (alias windows / mirrored reservations, #1857), reserved (tiled) resources whose virtual size is
// allocated whole, and placed resources that overlap inside one heap yet each get their own host buffer.
// Pure bookkeeping, unit-tested without a boot.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace playgta6::gpu::d3d12_guest {

enum class GuestResKind : uint8_t {
    BufferCommittedGpu,   // committed, GPU-only heap
    BufferCommittedCpu,   // committed, upload / readback heap: guest memory + shadow + host buffer
    BufferPlacedGpuHeap,  // placed in a GPU-only heap
    BufferPlacedCpuHeap,  // placed in a CPU-visible heap
    BufferReserved,       // reserved (tiled) resource
    BufferAtAddress,      // created at a fixed GPU address (alias window / mirrored MEM_PHYSICAL reservation)
    TextureRenderTarget,
    TextureDepth,
    TextureOther,
    Count
};

inline constexpr size_t kGuestResKindCount = static_cast<size_t>(GuestResKind::Count);

inline bool guest_res_kind_is_buffer(size_t kind) { return kind < static_cast<size_t>(GuestResKind::TextureRenderTarget); }

inline const char* guest_res_kind_name(size_t kind) {
    switch (static_cast<GuestResKind>(kind)) {
        case GuestResKind::BufferCommittedGpu: return "buffer_committed_gpu";
        case GuestResKind::BufferCommittedCpu: return "buffer_committed_cpu";
        case GuestResKind::BufferPlacedGpuHeap: return "buffer_placed_gpu_heap";
        case GuestResKind::BufferPlacedCpuHeap: return "buffer_placed_cpu_heap";
        case GuestResKind::BufferReserved: return "buffer_reserved";
        case GuestResKind::BufferAtAddress: return "buffer_at_address";
        case GuestResKind::TextureRenderTarget: return "texture_render_target";
        case GuestResKind::TextureDepth: return "texture_depth";
        case GuestResKind::TextureOther: return "texture_other";
        default: return "unknown";
    }
}

struct GuestResKindBytes {
    uint64_t count = 0;
    uint64_t bytes = 0;
};
using GuestResKindTable = std::array<GuestResKindBytes, kGuestResKindCount>;

// `"guest_resources": {...}` (one JSON member, no trailing comma): per kind {count, bytes}, then the
// sums of the buffer kinds and of the texture kinds. `heaps` / `upload_bytes` come along for scale.
inline std::string guest_resources_json_member(const GuestResKindTable& t, uint64_t heaps, uint64_t upload_bytes) {
    auto n = [](uint64_t v) { return std::to_string(v); };
    uint64_t buffers = 0, textures = 0;
    std::string o = "\"guest_resources\": {";
    for (size_t i = 0; i < kGuestResKindCount; ++i) {
        (guest_res_kind_is_buffer(i) ? buffers : textures) += t[i].bytes;
        o += (i ? ", \"" : "\"") + std::string(guest_res_kind_name(i)) + "\": {\"count\": " + n(t[i].count) +
             ", \"bytes\": " + n(t[i].bytes) + "}";
    }
    o += ", \"buffer_bytes\": " + n(buffers) + ", \"texture_bytes_estimate\": " + n(textures) +
         ", \"heaps\": " + n(heaps) + ", \"upload_bytes\": " + n(upload_bytes) + "}";
    return o;
}

}  // namespace playgta6::gpu::d3d12_guest
