// Unit tests for XboxBvhBuilder.dll -> rt_bvh_builder_bridge -> rt_bvh GFX10.3 BVH4 pipeline.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "gpu/rt_bvh.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"
#include "os/xbox_middleware.h"

namespace {

namespace bridge = playgta6::gpu::rt_bvh_bridge;
namespace bvh = playgta6::gpu::rt_bvh;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_rt_bvh_middleware.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

bool near_f(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

// Synthetic contiguous guest memory buffer mapped at a 256-byte aligned 40-bit base VA.
struct SyntheticGuestMemory {
    static constexpr uint64_t kBaseVa = 0x0010000000ull;  // 256 MiB, 256-byte aligned, 40-bit
    std::vector<uint8_t> bytes;

    explicit SyntheticGuestMemory(size_t size_bytes) : bytes(size_bytes, 0u) {}

    bool in_range(uint64_t va, size_t len) const {
        if (va < kBaseVa || len > bytes.size()) {
            return false;
        }
        const uint64_t off = va - kBaseVa;
        return off <= bytes.size() - len;
    }

    static bool read_cb(uint64_t addr, void* dst, size_t len, void* user) {
        auto* self = static_cast<SyntheticGuestMemory*>(user);
        if (!self->in_range(addr, len)) {
            return false;
        }
        std::memcpy(dst, self->bytes.data() + (addr - kBaseVa), len);
        return true;
    }

    static bool write_cb(uint64_t addr, const void* src, size_t len, void* user) {
        auto* self = static_cast<SyntheticGuestMemory*>(user);
        if (!self->in_range(addr, len)) {
            return false;
        }
        std::memcpy(self->bytes.data() + (addr - kBaseVa), src, len);
        return true;
    }

    template <typename T>
    void store(uint64_t va, const T& val) {
        CHECK(write_cb(va, &val, sizeof(T), this));
    }

    template <typename T>
    T load(uint64_t va) const {
        T val{};
        CHECK(read_cb(va, &val, sizeof(T), const_cast<SyntheticGuestMemory*>(this)));
        return val;
    }

    bvh::LoadU32 make_u32_loader() const {
        return [this](uint64_t addr) -> uint32_t {
            uint32_t word = 0u;
            if (!in_range(addr, sizeof(word))) {
                return 0u;
            }
            std::memcpy(&word, bytes.data() + (addr - kBaseVa), sizeof(word));
            return word;
        };
    }

    void install() {
        bridge::MemoryHooks hooks{};
        hooks.read = &read_cb;
        hooks.write = &write_cb;
        hooks.user_data = this;
        bridge::set_memory_hooks(hooks);
    }
};

struct InvalidationLog {
    std::vector<std::pair<uint64_t, uint64_t>> entries;

    static void callback(uint64_t gpu_va, uint64_t byte_size, void* user) {
        static_cast<InvalidationLog*>(user)->entries.emplace_back(gpu_va, byte_size);
    }

    void install() {
        entries.clear();
        bridge::set_invalidation_callback(&callback, this);
    }
};

void test_prebuild_info() {
    SyntheticGuestMemory mem(64u * 1024u);
    mem.install();
    bridge::reset_stats();

    uint8_t builder_obj[64]{};
    CHECK(pg6_mw_bvh_builder_ctor(builder_obj, nullptr, true) == builder_obj);

    // 1. Null inputs -> conservative 256-byte non-zero fallback.
    Pg6D3D12RaytracingPrebuildInfo null_info{};
    pg6_mw_bvh_builder_get_prebuild_info(builder_obj, nullptr, nullptr, &null_info);
    CHECK(null_info.result_data_max_size_in_bytes == 256u);
    CHECK(null_info.scratch_data_size_in_bytes == 256u);
    CHECK(null_info.update_scratch_data_size_in_bytes == 256u);

    // 2. Triangle BLAS prebuild info (non-indexed + indexed across 2 geometries = 50 triangles).
    const uint64_t geom_array_va = SyntheticGuestMemory::kBaseVa + 0x1000u;
    bridge::GeometryDesc geoms[2]{};
    geoms[0].type = bridge::kGeometryTriangles;
    geoms[0].triangles.index_format = 0u;   // non-indexed
    geoms[0].triangles.vertex_format = 6u;  // DXGI_FORMAT_R32G32B32_FLOAT
    geoms[0].triangles.vertex_count = 90u;  // 30 triangles
    geoms[1].type = bridge::kGeometryTriangles;
    geoms[1].triangles.index_format = 57u;  // DXGI_FORMAT_R16_UINT
    geoms[1].triangles.vertex_format = 6u;
    geoms[1].triangles.index_count = 60u;   // 20 triangles
    geoms[1].triangles.vertex_count = 40u;
    mem.store(geom_array_va, geoms[0]);
    mem.store(geom_array_va + sizeof(bridge::GeometryDesc), geoms[1]);

    bridge::BuildInputs blas_inputs{};
    blas_inputs.type = bridge::kAccelBottomLevel;
    blas_inputs.num_descs = 2u;
    blas_inputs.descs_layout = bridge::kElementsArray;
    blas_inputs.descs_or_instances = geom_array_va;

    Pg6D3D12RaytracingPrebuildInfo blas_pb{};
    pg6_mw_bvh_builder_get_prebuild_info(builder_obj, &blas_inputs, nullptr, &blas_pb);
    const bvh::PrebuildInfo expected_blas = bvh::compute_prebuild_info(50u, bvh::BoxFormat::Box32, false);
    CHECK(blas_pb.result_data_max_size_in_bytes == expected_blas.result_bytes);
    CHECK(blas_pb.scratch_data_size_in_bytes == expected_blas.build_scratch_bytes);
    CHECK(blas_pb.update_scratch_data_size_in_bytes == expected_blas.update_scratch_bytes);
    CHECK(blas_pb.result_data_max_size_in_bytes > 256u);
    CHECK((blas_pb.result_data_max_size_in_bytes % 256u) == 0u);

    // 3. ArrayOfPointers layout for BLAS.
    const uint64_t ptr_array_va = SyntheticGuestMemory::kBaseVa + 0x2000u;
    mem.store<uint64_t>(ptr_array_va, geom_array_va);
    mem.store<uint64_t>(ptr_array_va + 8u, geom_array_va + sizeof(bridge::GeometryDesc));
    blas_inputs.descs_layout = bridge::kElementsArrayOfPointers;
    blas_inputs.descs_or_instances = ptr_array_va;
    Pg6D3D12RaytracingPrebuildInfo blas_ptr_pb{};
    pg6_mw_bvh_builder_get_prebuild_info(builder_obj, &blas_inputs, nullptr, &blas_ptr_pb);
    CHECK(blas_ptr_pb.result_data_max_size_in_bytes == expected_blas.result_bytes);

    // 4. Instance TLAS prebuild info (128 instances).
    bridge::BuildInputs tlas_inputs{};
    tlas_inputs.type = bridge::kAccelTopLevel;
    tlas_inputs.num_descs = 128u;
    tlas_inputs.descs_layout = bridge::kElementsArray;
    tlas_inputs.descs_or_instances = 0u;  // TLAS prebuild only needs NumDescs

    Pg6D3D12RaytracingPrebuildInfo tlas_pb{};
    pg6_mw_bvh_builder_get_prebuild_info(builder_obj, &tlas_inputs, nullptr, &tlas_pb);
    const bvh::PrebuildInfo expected_tlas = bvh::compute_prebuild_info(128u, bvh::BoxFormat::Box32, true);
    CHECK(tlas_pb.result_data_max_size_in_bytes == expected_tlas.result_bytes);
    CHECK(tlas_pb.scratch_data_size_in_bytes == expected_tlas.build_scratch_bytes);
    CHECK(tlas_pb.update_scratch_data_size_in_bytes == expected_tlas.update_scratch_bytes);
    CHECK(tlas_pb.result_data_max_size_in_bytes > 256u);

    // 5. Unreadable geometry VA falls back safely to 256 bytes without crashing.
    blas_inputs.descs_layout = bridge::kElementsArray;
    blas_inputs.descs_or_instances = 0xDEADBEEF00ull;
    Pg6D3D12RaytracingPrebuildInfo bad_pb{};
    pg6_mw_bvh_builder_get_prebuild_info(builder_obj, &blas_inputs, nullptr, &bad_pb);
    CHECK(bad_pb.result_data_max_size_in_bytes == 256u);

    pg6_mw_bvh_builder_dtor(builder_obj);
    bridge::set_memory_hooks({});
}

void test_build_blas_tlas_and_intersect() {
    SyntheticGuestMemory mem(256u * 1024u);
    mem.install();
    InvalidationLog inv;
    inv.install();
    bridge::reset_stats();

    uint8_t builder_obj[64]{};
    pg6_mw_bvh_builder_ctor(builder_obj, nullptr, true);

    // Layout inside synthetic guest memory (all AS buffers 256-byte aligned).
    const uint64_t vb_va = SyntheticGuestMemory::kBaseVa + 0x0100u;
    const uint64_t geom_va = SyntheticGuestMemory::kBaseVa + 0x0200u;
    const uint64_t postbuild_desc_va = SyntheticGuestMemory::kBaseVa + 0x0300u;
    const uint64_t postbuild_out_va = SyntheticGuestMemory::kBaseVa + 0x0400u;
    const uint64_t blas_va = SyntheticGuestMemory::kBaseVa + 0x1000u;
    const uint64_t inst_va = SyntheticGuestMemory::kBaseVa + 0x4000u;
    const uint64_t tlas_va = SyntheticGuestMemory::kBaseVa + 0x5000u;

    // Single triangle in local space at z = 0: (-1, -1, 0), (0, 1, 0), (1, -1, 0).
    struct Vertex {
        float x, y, z;
    };
    const Vertex verts[3] = {{-1.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, -1.0f, 0.0f}};
    mem.store(vb_va + 0u, verts[0]);
    mem.store(vb_va + 12u, verts[1]);
    mem.store(vb_va + 24u, verts[2]);

    bridge::GeometryDesc geom{};
    geom.type = bridge::kGeometryTriangles;
    geom.flags = 1u;  // OPAQUE
    geom.triangles.transform_3x4 = 0u;
    geom.triangles.index_format = 0u;   // non-indexed
    geom.triangles.vertex_format = 6u;  // DXGI_FORMAT_R32G32B32_FLOAT
    geom.triangles.vertex_count = 3u;
    geom.triangles.vertex_buffer.start_address = vb_va;
    geom.triangles.vertex_buffer.stride_in_bytes = 12u;
    mem.store(geom_va, geom);

    bridge::PostbuildInfoDesc pbi{};
    pbi.dest_buffer = postbuild_out_va;
    pbi.info_type = bridge::kPostbuildCompactedSize;
    mem.store(postbuild_desc_va, pbi);

    // Build BLAS via XboxBvhBuilder batched 2X shim.
    bridge::BatchedBuildDesc2 blas_batch{};
    blas_batch.desc.dest_acceleration_structure_data = blas_va;
    blas_batch.desc.inputs.type = bridge::kAccelBottomLevel;
    blas_batch.desc.inputs.flags = bridge::kBuildFlagAllowUpdate;
    blas_batch.desc.inputs.num_descs = 1u;
    blas_batch.desc.inputs.descs_layout = bridge::kElementsArray;
    blas_batch.desc.inputs.descs_or_instances = geom_va;
    blas_batch.num_postbuild_info_descs = 1u;
    blas_batch.postbuild_info_descs = postbuild_desc_va;

    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 1u, &blas_batch);

    const auto blas_hdr = mem.load<bvh::StructureHeader>(blas_va);
    CHECK((blas_hdr.version_flags & 0xFFFFu) == bvh::kHeaderVersion);
    CHECK((blas_hdr.version_flags & bvh::kHeaderFlagBottomLevel) != 0u);
    CHECK(blas_hdr.element_count == 1u);
    CHECK(blas_hdr.root_node != bvh::kNoChild);
    CHECK(blas_hdr.generation == 1u);

    const uint64_t compacted_size = mem.load<uint64_t>(postbuild_out_va);
    CHECK(compacted_size == uint64_t{blas_hdr.total_slots64} * bvh::kNodeGranularityBytes);
    CHECK(compacted_size >= 256u);

    // Build TLAS with 1 instance placing the BLAS at z = +5.0.
    bridge::D3D12InstanceDesc inst{};
    inst.transform[0][3] = 0.0f;
    inst.transform[1][3] = 0.0f;
    inst.transform[2][3] = 5.0f;
    inst.instance_id_and_mask = 0x42u | (0xFFu << 24);
    inst.hit_group_and_flags = 7u;
    inst.acceleration_structure = blas_va;
    mem.store(inst_va, inst);

    bridge::BatchedBuildDesc2 tlas_batch{};
    tlas_batch.desc.dest_acceleration_structure_data = tlas_va;
    tlas_batch.desc.inputs.type = bridge::kAccelTopLevel;
    tlas_batch.desc.inputs.flags = bridge::kBuildFlagAllowUpdate;
    tlas_batch.desc.inputs.num_descs = 1u;
    tlas_batch.desc.inputs.descs_layout = bridge::kElementsArray;
    tlas_batch.desc.inputs.descs_or_instances = inst_va;

    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 1u, &tlas_batch);

    const auto tlas_hdr = mem.load<bvh::StructureHeader>(tlas_va);
    CHECK((tlas_hdr.version_flags & 0xFFFFu) == bvh::kHeaderVersion);
    CHECK((tlas_hdr.version_flags & bvh::kHeaderFlagBottomLevel) == 0u);
    CHECK(tlas_hdr.element_count == 1u);
    CHECK(tlas_hdr.root_node != bvh::kNoChild);

    // Verify invalidation callback saw both BLAS and TLAS writes.
    CHECK(inv.entries.size() == 2u);
    CHECK(inv.entries[0].first == blas_va && inv.entries[0].second == compacted_size);
    CHECK(inv.entries[1].first == tlas_va &&
          inv.entries[1].second == uint64_t{tlas_hdr.total_slots64} * bvh::kNodeGranularityBytes);

    // Trace a ray along +Z from origin through the TLAS -> BLAS triangle at z = 5!
    const bvh::LoadU32 loader = mem.make_u32_loader();
    const bvh::TraceHit hit =
        bvh::trace_tlas(tlas_va, tlas_hdr.root_node, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 100.0f, 0xFFu,
                        loader);
    CHECK(hit.hit);
    CHECK(near_f(hit.t, 5.0f));
    CHECK(hit.primitive_index == 0u);
    CHECK(hit.instance_id == 0x42u);
    CHECK(hit.hit_group_contribution == 7u);

    // Direct low-level rt_bvh::intersect check on BLAS root box + triangle leaf.
    uint32_t blas_desc[4]{};
    bvh::make_bvh_desc(blas_va, true, blas_desc);
    const bvh::Vec3 inv_dir{1e30f, 1e30f, 1.0f};
    const bvh::Result box_res =
        bvh::intersect(blas_desc, blas_hdr.root_node, 10.0f, {0.0f, 0.0f, -2.0f}, {0.0f, 0.0f, 1.0f}, inv_dir, loader);
    CHECK(box_res.w[0] != bvh::kNoChild);
    const bvh::Result tri_res =
        bvh::intersect(blas_desc, box_res.w[0], 10.0f, {0.0f, 0.0f, -2.0f}, {0.0f, 0.0f, 1.0f}, inv_dir, loader);
    float t_num = 0.0f, t_den = 0.0f;
    std::memcpy(&t_num, &tri_res.w[0], 4);
    std::memcpy(&t_den, &tri_res.w[1], 4);
    CHECK(std::isfinite(t_num) && t_den != 0.0f && near_f(t_num / t_den, 2.0f));

    // Off-target ray must miss.
    const bvh::TraceHit miss =
        bvh::trace_tlas(tlas_va, tlas_hdr.root_node, {5.0f, 5.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 100.0f, 0xFFu,
                        loader);
    CHECK(!miss.hit);

    // Dynamic in-place refit (PERFORM_UPDATE): move triangle by (+10, 0, 0) and refit BLAS + TLAS.
    const Vertex moved[3] = {{9.0f, -1.0f, 0.0f}, {10.0f, 1.0f, 0.0f}, {11.0f, -1.0f, 0.0f}};
    mem.store(vb_va + 0u, moved[0]);
    mem.store(vb_va + 12u, moved[1]);
    mem.store(vb_va + 24u, moved[2]);
    blas_batch.desc.inputs.flags = bridge::kBuildFlagAllowUpdate | bridge::kBuildFlagPerformUpdate;
    blas_batch.desc.source_acceleration_structure_data = blas_va;
    tlas_batch.desc.inputs.flags = bridge::kBuildFlagAllowUpdate | bridge::kBuildFlagPerformUpdate;
    tlas_batch.desc.source_acceleration_structure_data = tlas_va;
    bridge::BatchedBuildDesc2 update_pair[2] = {blas_batch, tlas_batch};
    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 2u, update_pair);

    const auto refit_blas_hdr = mem.load<bvh::StructureHeader>(blas_va);
    const auto refit_tlas_hdr = mem.load<bvh::StructureHeader>(tlas_va);
    CHECK(refit_blas_hdr.generation == 2u);
    CHECK(refit_tlas_hdr.generation == 2u);
    CHECK(!bvh::trace_tlas(tlas_va, refit_tlas_hdr.root_node, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 100.0f,
                           0xFFu, loader)
               .hit);
    const bvh::TraceHit refit_hit = bvh::trace_tlas(tlas_va, refit_tlas_hdr.root_node, {10.0f, 0.0f, 0.0f},
                                                    {0.0f, 0.0f, 1.0f}, 0.001f, 100.0f, 0xFFu, loader);
    CHECK(refit_hit.hit && near_f(refit_hit.t, 5.0f));

    const bridge::Stats st = bridge::stats();
    CHECK(st.blas_builds == 1u && st.tlas_builds == 1u);
    CHECK(st.blas_refits == 1u && st.tlas_refits == 1u);
    CHECK(st.postbuild_writes >= 2u);

    pg6_mw_bvh_builder_dtor(builder_obj);
    bridge::set_invalidation_callback(nullptr, nullptr);
    bridge::set_memory_hooks({});
}

void test_copy_rehydrate_and_fault_safety() {
    SyntheticGuestMemory mem(128u * 1024u);
    mem.install();
    InvalidationLog inv;
    inv.install();
    bridge::reset_stats();

    uint8_t builder_obj[64]{};
    pg6_mw_bvh_builder_ctor(builder_obj, nullptr, true);

    const uint64_t vb_va = SyntheticGuestMemory::kBaseVa + 0x0100u;
    const uint64_t ib_va = SyntheticGuestMemory::kBaseVa + 0x0200u;
    const uint64_t xform_va = SyntheticGuestMemory::kBaseVa + 0x0300u;
    const uint64_t geom_va = SyntheticGuestMemory::kBaseVa + 0x0400u;
    const uint64_t blas_va = SyntheticGuestMemory::kBaseVa + 0x1000u;
    const uint64_t clone_va = SyntheticGuestMemory::kBaseVa + 0x3000u;
    const uint64_t compact_va = SyntheticGuestMemory::kBaseVa + 0x5000u;
    const uint64_t rehyd_va = SyntheticGuestMemory::kBaseVa + 0x7000u;

    // Indexed R16_UINT triangle with a 3x4 transform translating by (0, 0, 3).
    const float verts[9] = {-1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 0.0f};
    const uint16_t indices[3] = {0u, 1u, 2u};
    const float xform[3][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 3.0f},
    };
    mem.store(vb_va, verts);
    mem.store(ib_va, indices);
    mem.store(xform_va, xform);

    bridge::GeometryDesc geom{};
    geom.type = bridge::kGeometryTriangles;
    geom.triangles.transform_3x4 = xform_va;
    geom.triangles.index_format = 57u;  // R16_UINT
    geom.triangles.vertex_format = 6u;  // R32G32B32_FLOAT
    geom.triangles.index_count = 3u;
    geom.triangles.vertex_count = 3u;
    geom.triangles.index_buffer = ib_va;
    geom.triangles.vertex_buffer.start_address = vb_va;
    geom.triangles.vertex_buffer.stride_in_bytes = 12u;
    mem.store(geom_va, geom);

    bridge::BatchedBuildDesc2 build_desc{};
    build_desc.desc.dest_acceleration_structure_data = blas_va;
    build_desc.desc.inputs.type = bridge::kAccelBottomLevel;
    build_desc.desc.inputs.num_descs = 1u;
    build_desc.desc.inputs.descs_layout = bridge::kElementsArray;
    build_desc.desc.inputs.descs_or_instances = geom_va;
    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 1u, &build_desc);

    const auto src_hdr = mem.load<bvh::StructureHeader>(blas_va);
    const uint64_t expected_bytes = uint64_t{src_hdr.total_slots64} * bvh::kNodeGranularityBytes;
    CHECK(expected_bytes >= 256u);

    // 1. Copy (Clone) to clone_va and trace it at the new address.
    inv.entries.clear();
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, clone_va, blas_va, bridge::kCopyModeClone);
    CHECK(inv.entries.size() == 1u);
    CHECK(inv.entries[0].first == clone_va && inv.entries[0].second == expected_bytes);

    const bvh::LoadU32 loader = mem.make_u32_loader();
    const auto clone_hdr = mem.load<bvh::StructureHeader>(clone_va);
    CHECK(clone_hdr.root_node == src_hdr.root_node);
    const bvh::TraceHit clone_hit =
        bvh::trace_blas(clone_va, clone_hdr.root_node, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 50.0f, loader);
    CHECK(clone_hit.hit && near_f(clone_hit.t, 3.0f));

    // 2. Copy (Compact) sets kHeaderFlagCompacted and stays traceable.
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, compact_va, blas_va, bridge::kCopyModeCompact);
    const auto compact_hdr = mem.load<bvh::StructureHeader>(compact_va);
    CHECK((compact_hdr.version_flags & bvh::kHeaderFlagCompacted) != 0u);
    const bvh::TraceHit compact_hit = bvh::trace_blas(compact_va, compact_hdr.root_node, {0.0f, 0.0f, 0.0f},
                                                      {0.0f, 0.0f, 1.0f}, 0.001f, 50.0f, loader);
    CHECK(compact_hit.hit && near_f(compact_hit.t, 3.0f));

    // 3. Rehydrate batched 2X: mark source as packed (0x01000000), rehydrate to rehyd_va.
    bvh::StructureHeader packed_hdr = src_hdr;
    packed_hdr.version_flags |= 0x01000000u;
    mem.store(blas_va, packed_hdr);

    bridge::BuildDesc rehyd_desc{};
    rehyd_desc.source_acceleration_structure_data = blas_va;
    rehyd_desc.dest_acceleration_structure_data = rehyd_va;
    inv.entries.clear();
    CHECK(pg6_mw_bvh_builder_rehydrate_batched_2x(builder_obj, nullptr, 1u, &rehyd_desc, nullptr) == 0);
    CHECK(inv.entries.size() == 1u && inv.entries[0].first == rehyd_va && inv.entries[0].second == expected_bytes);

    const auto rehyd_hdr = mem.load<bvh::StructureHeader>(rehyd_va);
    CHECK((rehyd_hdr.version_flags & bvh::kHeaderFlagRehydrated) != 0u);
    CHECK((rehyd_hdr.version_flags & 0x01000000u) == 0u);
    const bvh::TraceHit rehyd_hit =
        bvh::trace_blas(rehyd_va, rehyd_hdr.root_node, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 50.0f, loader);
    CHECK(rehyd_hit.hit && near_f(rehyd_hit.t, 3.0f));

    // 4. Graceful failure on null / unreadable / unwritable addresses (must never crash or fire invalidation).
    inv.entries.clear();
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, 0u, blas_va, bridge::kCopyModeClone);
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, clone_va, 0u, bridge::kCopyModeClone);
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, clone_va, 0x9999999900ull, bridge::kCopyModeClone);
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, 0x9999999900ull, blas_va, bridge::kCopyModeClone);
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, clone_va, blas_va, 99u);  // unknown mode

    bridge::BatchedBuildDesc2 bad_build{};
    bad_build.desc.dest_acceleration_structure_data = 0x9999999900ull;
    bad_build.desc.inputs.type = bridge::kAccelBottomLevel;
    bad_build.desc.inputs.num_descs = 1u;
    bad_build.desc.inputs.descs_or_instances = 0x8888888800ull;
    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 1u, &bad_build);
    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 4u, nullptr);

    bridge::BuildDesc bad_rehyd{};
    bad_rehyd.source_acceleration_structure_data = 0x9999999900ull;
    bad_rehyd.dest_acceleration_structure_data = 0x8888888800ull;
    CHECK(pg6_mw_bvh_builder_rehydrate_batched_2x(builder_obj, nullptr, 1u, &bad_rehyd, nullptr) == 0);
    CHECK(inv.entries.empty());

    pg6_mw_bvh_builder_dtor(builder_obj);
    bridge::set_invalidation_callback(nullptr, nullptr);
    bridge::set_memory_hooks({});
}

void test_default_vmem_arena_path() {
    // Verify the default (no custom MemoryHooks) path through guest::com::guest_memory().
    bridge::set_memory_hooks({});
    InvalidationLog inv;
    inv.install();

    playgta6::os::VirtualMemoryArena& arena = playgta6::guest::com::guest_memory();
    const uint64_t region =
        arena.virtual_alloc(0u, 65536u, playgta6::os::kMemReserve | playgta6::os::kMemCommit,
                            playgta6::os::PageProtect::ReadWrite);
    CHECK(region != 0u);
    CHECK((region % 256u) == 0u);
    if (region == 0u) {
        return;
    }

    const uint64_t vb_va = region + 0x0100u;
    const uint64_t geom_va = region + 0x0200u;
    const uint64_t blas_va = region + 0x1000u;
    const uint64_t copy_va = region + 0x3000u;

    const float verts[9] = {-2.0f, -2.0f, 4.0f, 0.0f, 2.0f, 4.0f, 2.0f, -2.0f, 4.0f};
    CHECK(playgta6::guest::com::write_guest(vb_va, verts, sizeof(verts)));

    bridge::GeometryDesc geom{};
    geom.type = bridge::kGeometryTriangles;
    geom.triangles.vertex_format = 6u;
    geom.triangles.vertex_count = 3u;
    geom.triangles.vertex_buffer.start_address = vb_va;
    geom.triangles.vertex_buffer.stride_in_bytes = 12u;
    CHECK(playgta6::guest::com::write_guest(geom_va, geom));

    uint8_t builder_obj[64]{};
    pg6_mw_bvh_builder_ctor(builder_obj, nullptr, false);

    bridge::BatchedBuildDesc2 build{};
    build.desc.dest_acceleration_structure_data = blas_va;
    build.desc.inputs.type = bridge::kAccelBottomLevel;
    build.desc.inputs.num_descs = 1u;
    build.desc.inputs.descs_layout = bridge::kElementsArray;
    build.desc.inputs.descs_or_instances = geom_va;
    pg6_mw_bvh_builder_build_batched_2x(builder_obj, nullptr, 1u, &build);
    pg6_mw_bvh_builder_copy(builder_obj, nullptr, copy_va, blas_va, bridge::kCopyModeClone);

    bvh::StructureHeader hdr{};
    CHECK(playgta6::guest::com::read_guest(copy_va, hdr));
    CHECK((hdr.version_flags & 0xFFFFu) == bvh::kHeaderVersion);
    CHECK(hdr.element_count == 1u && hdr.root_node != bvh::kNoChild);
    CHECK(inv.entries.size() == 2u);

    const auto arena_loader = [](uint64_t addr) -> uint32_t {
        uint32_t w = 0u;
        return playgta6::guest::com::read_guest(addr, w) ? w : 0u;
    };
    const bvh::TraceHit hit =
        bvh::trace_blas(copy_va, hdr.root_node, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, 0.001f, 20.0f, arena_loader);
    CHECK(hit.hit && near_f(hit.t, 4.0f));

    pg6_mw_bvh_builder_dtor(builder_obj);
    bridge::set_invalidation_callback(nullptr, nullptr);
    CHECK(arena.release(region));
}

}  // namespace

int main() {
    test_prebuild_info();
    test_build_blas_tlas_and_intersect();
    test_copy_rehydrate_and_fault_safety();
    test_default_vmem_arena_path();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_rt_bvh_middleware FAILED with %d failure(s).\n", g_failures);
        return 1;
    }
    std::printf("test_rt_bvh_middleware PASSED.\n");
    return 0;
}
