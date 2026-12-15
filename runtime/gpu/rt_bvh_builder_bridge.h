// Bridge between XboxBvhBuilder.dll middleware shims (runtime/os/xbox_middleware.cpp) and the
// native GFX10.3 4-wide BVH builder (runtime/gpu/rt_bvh.{h,cpp}).
//
// Builds, refits, copies, and rehydrates real GFX10.3 BVH4 BLAS/TLAS acceleration structures
// directly in guest memory using safe checked guest memory reads/writes, with an optional
// invalidation callback so GPU residency/state layers can be notified without coupling.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::gpu::rt_bvh_bridge {

// ---------------------------------------------------------------------------
// D3D12 / Xbox BVH Builder Win64 ABI structures
// ---------------------------------------------------------------------------

enum AccelType : uint32_t {
    kAccelTopLevel = 0u,
    kAccelBottomLevel = 1u,
};

enum BuildFlags : uint32_t {
    kBuildFlagNone = 0x0u,
    kBuildFlagAllowUpdate = 0x1u,
    kBuildFlagAllowCompaction = 0x2u,
    kBuildFlagPreferFastTrace = 0x4u,
    kBuildFlagPreferFastBuild = 0x8u,
    kBuildFlagMinimizeMemory = 0x10u,
    kBuildFlagPerformUpdate = 0x20u,
};

enum ElementsLayout : uint32_t {
    kElementsArray = 0u,
    kElementsArrayOfPointers = 1u,
};

enum GeometryType : uint32_t {
    kGeometryTriangles = 0u,
    kGeometryProceduralAabbs = 1u,
};

enum CopyMode : uint32_t {
    kCopyModeClone = 0u,
    kCopyModeCompact = 1u,
    kCopyModeVisualizationDecode = 2u,
    kCopyModeSerialize = 3u,
    kCopyModeDeserialize = 4u,
};

enum PostbuildInfoType : uint32_t {
    kPostbuildCompactedSize = 0u,
    kPostbuildToolsVisualization = 1u,
    kPostbuildSerialization = 2u,
    kPostbuildCurrentSize = 3u,
};

// Matches D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO (24 bytes).
struct PrebuildInfo {
    uint64_t result_data_max_size_in_bytes = 0;
    uint64_t scratch_data_size_in_bytes = 0;
    uint64_t update_scratch_data_size_in_bytes = 0;
};
static_assert(sizeof(PrebuildInfo) == 24, "PrebuildInfo must be 24 bytes");

// Matches D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE (16 bytes).
struct GpuAddressAndStride {
    uint64_t start_address = 0;
    uint64_t stride_in_bytes = 0;
};
static_assert(sizeof(GpuAddressAndStride) == 16, "GpuAddressAndStride must be 16 bytes");

// Matches D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC (48 bytes).
struct GeometryTrianglesDesc {
    uint64_t transform_3x4 = 0;
    uint32_t index_format = 0;
    uint32_t vertex_format = 0;
    uint32_t index_count = 0;
    uint32_t vertex_count = 0;
    uint64_t index_buffer = 0;
    GpuAddressAndStride vertex_buffer{};
};
static_assert(sizeof(GeometryTrianglesDesc) == 48, "GeometryTrianglesDesc must be 48 bytes");

// Matches D3D12_RAYTRACING_GEOMETRY_AABBS_DESC (24 bytes).
struct GeometryAabbsDesc {
    uint64_t aabb_count = 0;
    GpuAddressAndStride aabbs{};
};
static_assert(sizeof(GeometryAabbsDesc) == 24, "GeometryAabbsDesc must be 24 bytes");

// Matches D3D12_RAYTRACING_GEOMETRY_DESC (56 bytes).
struct GeometryDesc {
    uint32_t type = kGeometryTriangles;
    uint32_t flags = 0;
    union {
        GeometryTrianglesDesc triangles;
        GeometryAabbsDesc aabbs;
    };
};
static_assert(sizeof(GeometryDesc) == 56, "GeometryDesc must be 56 bytes");
static_assert(offsetof(GeometryDesc, triangles) == 8, "GeometryDesc union offset must be 8");

// Matches D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS (24 bytes).
struct BuildInputs {
    uint32_t type = kAccelTopLevel;
    uint32_t flags = kBuildFlagNone;
    uint32_t num_descs = 0;
    uint32_t descs_layout = kElementsArray;
    uint64_t descs_or_instances = 0;  // InstanceDescs (TLAS) or pGeometryDescs/ppGeometryDescs (BLAS)
};
static_assert(sizeof(BuildInputs) == 24, "BuildInputs must be 24 bytes");

// Matches D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC (48 bytes).
struct BuildDesc {
    uint64_t dest_acceleration_structure_data = 0;
    BuildInputs inputs{};
    uint64_t source_acceleration_structure_data = 0;
    uint64_t scratch_acceleration_structure_data = 0;
};
static_assert(sizeof(BuildDesc) == 48, "BuildDesc must be 48 bytes");
static_assert(offsetof(BuildDesc, inputs) == 8, "BuildDesc::inputs offset must be 8");
static_assert(offsetof(BuildDesc, source_acceleration_structure_data) == 32,
              "BuildDesc::source offset must be 32");

// Matches D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC (16 bytes).
struct PostbuildInfoDesc {
    uint64_t dest_buffer = 0;
    uint32_t info_type = kPostbuildCompactedSize;
    uint32_t reserved = 0;
};
static_assert(sizeof(PostbuildInfoDesc) == 16, "PostbuildInfoDesc must be 16 bytes");

// Matches D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2 (80 bytes = 0x50).
struct BatchedBuildDesc2 {
    BuildDesc desc{};
    uint32_t num_postbuild_info_descs = 0;
    uint32_t reserved0 = 0;
    uint64_t postbuild_info_descs = 0;  // const PostbuildInfoDesc* (guest VA)
    uint64_t stream_desc = 0;           // optional D3D12XBOX_XDXR_STREAM_DESC* (guest VA)
    uint64_t reserved1 = 0;
};
static_assert(sizeof(BatchedBuildDesc2) == 80, "BatchedBuildDesc2 must be 80 bytes");
static_assert(offsetof(BatchedBuildDesc2, num_postbuild_info_descs) == 48,
              "BatchedBuildDesc2 postbuild count offset must be 48");
static_assert(offsetof(BatchedBuildDesc2, postbuild_info_descs) == 56,
              "BatchedBuildDesc2 postbuild ptr offset must be 56");

// Matches D3D12_RAYTRACING_INSTANCE_DESC (64 bytes).
struct D3D12InstanceDesc {
    float transform[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    };
    uint32_t instance_id_and_mask = 0xFF000000u;  // bits 0..23: InstanceID, bits 24..31: Mask
    uint32_t hit_group_and_flags = 0u;            // bits 0..23: HitGroupContrib, bits 24..31: Flags
    uint64_t acceleration_structure = 0;          // 256-byte aligned 40-bit BLAS GPU VA
};
static_assert(sizeof(D3D12InstanceDesc) == 64, "D3D12InstanceDesc must be 64 bytes");

// ---------------------------------------------------------------------------
// Optional hooks & diagnostics
// ---------------------------------------------------------------------------

// Notified whenever BVH bytes are written to guest memory (build, refit, copy, rehydrate).
using InvalidationCallback = void (*)(uint64_t gpu_va, uint64_t byte_size, void* user_data);
void set_invalidation_callback(InvalidationCallback cb, void* user_data = nullptr);

// Optional guest memory read/write hooks (defaults to xmem GPU->CPU alias + guest::com::read/write).
struct MemoryHooks {
    bool (*read)(uint64_t addr, void* dst, size_t bytes, void* user_data) = nullptr;
    bool (*write)(uint64_t addr, const void* src, size_t bytes, void* user_data) = nullptr;
    void* user_data = nullptr;
};
void set_memory_hooks(MemoryHooks hooks);

struct Stats {
    uint64_t prebuild_calls = 0;
    uint64_t blas_builds = 0;
    uint64_t tlas_builds = 0;
    uint64_t blas_refits = 0;
    uint64_t tlas_refits = 0;
    uint64_t copies = 0;
    uint64_t rehydrates = 0;
    uint64_t postbuild_writes = 0;
    uint64_t skipped_invalid = 0;
};
Stats stats();
std::string stats_json();
void reset_stats();

// Appends the most recently built/rehydrated live TLAS GPU VAs (bounded, deduplicated) into `*out`.
void copy_known_tlas_addresses(std::vector<uint64_t>* out);

// ---------------------------------------------------------------------------
// XboxBvhBuilder bridge entrypoints
// ---------------------------------------------------------------------------

void* ctor(void* self, void* d3d12_device, bool enable_flag);
void dtor(void* self);
void set_64bit_morton_codes(void* self, bool enabled);

void get_prebuild_info(void* self,
                       const void* inputs,
                       const void* stream_desc,
                       PrebuildInfo* out_info);

void build_batched_2x(void* self,
                      void* cmd_list,
                      uint32_t num_descs,
                      const void* descs);

void copy(void* self,
          void* cmd_list,
          uint64_t dest_va,
          uint64_t src_va,
          uint32_t copy_mode);

int32_t rehydrate_batched_2x(void* self,
                             void* cmd_list,
                             uint32_t num_descs,
                             const void* descs,
                             const uint64_t* dest_addresses);

}  // namespace playgta6::gpu::rt_bvh_bridge
