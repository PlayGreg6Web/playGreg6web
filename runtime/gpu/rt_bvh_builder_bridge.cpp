#include "gpu/rt_bvh_builder_bridge.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gpu/rt_bvh.h"
#include "gpu/streamed_texture_residency.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/xmem_windows.h"

namespace playgta6::gpu::rt_bvh_bridge {

namespace {

constexpr uint32_t kMaxBatchDescs = 4096u;
constexpr uint32_t kMaxGeometries = 65536u;
constexpr uint32_t kMaxPrimitives = 1u << 22;          // 4,194,304 ceiling
constexpr uint32_t kMaxPostbuildDescs = 16u;
constexpr uint64_t kMaxStructureBytes = 256ull << 20;  // 256 MiB ceiling per AS
constexpr size_t kMaxBulkReadBytes = 64ull << 20;      // 64 MiB bulk guest read cap
constexpr size_t kScratchBudgetBytes = 16ull << 20;    // 16 MiB bounded thread-local scratch
constexpr uint32_t kHeaderFlagPacked = 0x01000000u;    // 0x100 << 16 (docs/RAYTRACING_DESIGN.md §2)

constexpr uint32_t kDxgiUnknown = 0u, kDxgiR32G32B32A32Float = 2u, kDxgiR32G32B32Float = 6u;
constexpr uint32_t kDxgiR16G16B16A16Float = 10u, kDxgiR16G16B16A16Unorm = 11u, kDxgiR16G16B16A16Snorm = 13u;
constexpr uint32_t kDxgiR32G32Float = 16u, kDxgiR16G16Float = 34u, kDxgiR16G16Unorm = 35u, kDxgiR16G16Snorm = 37u;
constexpr uint32_t kDxgiR32Uint = 42u, kDxgiR16Uint = 57u;

enum StatKey : size_t {
    kStatPrebuild = 0, kStatBlasBuild, kStatTlasBuild, kStatBlasRefit, kStatTlasRefit,
    kStatCopy, kStatRehydrate, kStatPostbuild, kStatSkipped, kStatCount
};

constexpr size_t kMaxKnownTlasAddresses = 16u;

struct GlobalState {
    std::mutex mutex;
    InvalidationCallback invalidation_cb = nullptr;
    void* invalidation_user = nullptr;
    MemoryHooks memory_hooks{};
    std::unordered_map<void*, bool> morton_64bit;
    std::vector<uint64_t> known_tlas_addrs;
    std::array<std::atomic<uint64_t>, kStatCount> counters{};
};

GlobalState& globals() {
    static GlobalState g;
    return g;
}

void record_known_tlas(uint64_t gpu_va) {
    const uint64_t masked = gpu_va & rt_bvh::kAddressMask;
    if (masked == 0u) return;
    std::lock_guard<std::mutex> lock(globals().mutex);
    auto& list = globals().known_tlas_addrs;
    auto it = std::find(list.begin(), list.end(), masked);
    if (it != list.end()) {
        std::rotate(it, it + 1, list.end());
        return;
    }
    if (list.size() >= kMaxKnownTlasAddresses) {
        list.erase(list.begin());
    }
    list.push_back(masked);
}

void forget_known_tlas(uint64_t gpu_va) {
    const uint64_t masked = gpu_va & rt_bvh::kAddressMask;
    if (masked == 0u) return;
    std::lock_guard<std::mutex> lock(globals().mutex);
    auto& list = globals().known_tlas_addrs;
    auto it = std::find(list.begin(), list.end(), masked);
    if (it != list.end()) {
        list.erase(it);
    }
}

inline void bump(StatKey k) { globals().counters[k].fetch_add(1u, std::memory_order_relaxed); }

inline bool is_safe_host_ptr(const void* p) {
    return p != nullptr &&
           (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)) & os::guest_window::kTrapDelta) == 0u;
}

void notify_invalidation(uint64_t gpu_va, uint64_t byte_size) {
    if (gpu_va == 0u || byte_size == 0u) return;
    InvalidationCallback cb = nullptr;
    void* user = nullptr;
    {
        std::lock_guard<std::mutex> lock(globals().mutex);
        cb = globals().invalidation_cb;
        user = globals().invalidation_user;
    }
    if (cb != nullptr) cb(gpu_va, byte_size, user);
}

class BridgeMemory {
public:
    BridgeMemory() {
        {
            std::lock_guard<std::mutex> lock(globals().mutex);
            hooks_ = globals().memory_hooks;
        }
        if (hooks_.read == nullptr || hooks_.write == nullptr) {
            aliases_ = os::xmem_windows::alias_pairs();
        }
    }

    uint64_t gpu_to_cpu(uint64_t addr) const {
        for (const auto& p : aliases_) {
            if (addr >= p.gpu_base && addr - p.gpu_base < p.size) return p.cpu_base + (addr - p.gpu_base);
        }
        return addr;
    }

    bool read(uint64_t addr, void* dst, size_t bytes) const {
        if (bytes == 0u) return true;
        if (addr == 0u || dst == nullptr || bytes > std::numeric_limits<uint64_t>::max() - addr) return false;
        return hooks_.read != nullptr
                   ? hooks_.read(addr, dst, bytes, hooks_.user_data)
                   : streamed_residency::read_gpu_or_cpu_bytes(addr, gpu_to_cpu(addr), static_cast<uint8_t*>(dst), bytes);
    }

    bool write(uint64_t addr, const void* src, size_t bytes) const {
        if (bytes == 0u) return true;
        if (addr == 0u || src == nullptr || bytes > std::numeric_limits<uint64_t>::max() - addr) return false;
        return hooks_.write != nullptr
                   ? hooks_.write(addr, src, bytes, hooks_.user_data)
                   : streamed_residency::write_gpu_or_cpu_bytes(addr, gpu_to_cpu(addr),
                                                                static_cast<const uint8_t*>(src), bytes);
    }

private:
    MemoryHooks hooks_{};
    std::vector<os::xmem_windows::AliasPair> aliases_;
};

struct ThreadScratch {
    rt_bvh::BuildScratch build;
    rt_bvh::RefitScratch refit;
    rt_bvh::BvhStructure bvh;
    std::vector<rt_bvh::Triangle> triangles;
    std::vector<rt_bvh::InstanceDesc> instances;
    std::vector<uint8_t> index_bytes, vertex_bytes, copy_bytes;

    ThreadScratch() {
        build.set_budget_bytes(kScratchBudgetBytes);
        refit.set_budget_bytes(kScratchBudgetBytes);
    }

    void trim() {
        auto trim_vec = [](auto& v) {
            if (v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type) > kScratchBudgetBytes) {
                std::decay_t<decltype(v)>().swap(v);
            }
        };
        trim_vec(bvh.dwords); trim_vec(triangles); trim_vec(instances);
        trim_vec(index_bytes); trim_vec(vertex_bytes); trim_vec(copy_bytes);
        build.trim_to_budget();
        refit.trim_to_budget();
    }
};

ThreadScratch& thread_scratch() {
    thread_local ThreadScratch s;
    return s;
}

template <typename T>
bool read_indexed_element(const BridgeMemory& mem, const BuildInputs& inputs, uint32_t index, T* out) {
    if (inputs.descs_or_instances == 0u || out == nullptr) return false;
    if (inputs.descs_layout == kElementsArrayOfPointers) {
        uint64_t elem_va = 0u;
        return mem.read(inputs.descs_or_instances + uint64_t{index} * sizeof(uint64_t), &elem_va, sizeof(elem_va)) &&
               elem_va != 0u && mem.read(elem_va, out, sizeof(T));
    }
    if (inputs.descs_layout == kElementsArray) {
        return mem.read(inputs.descs_or_instances + uint64_t{index} * sizeof(T), out, sizeof(T));
    }
    return false;
}

template <typename T>
T load_unaligned(const uint8_t* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

size_t vertex_format_bytes(uint32_t fmt) {
    switch (fmt) {
        case kDxgiR32G32B32A32Float: return 16u;
        case kDxgiR32G32B32Float: return 12u;
        case kDxgiR32G32Float:
        case kDxgiR16G16B16A16Float:
        case kDxgiR16G16B16A16Unorm:
        case kDxgiR16G16B16A16Snorm: return 8u;
        case kDxgiR16G16Float:
        case kDxgiR16G16Unorm:
        case kDxgiR16G16Snorm: return 4u;
        default: return 0u;
    }
}

bool decode_vertex(const uint8_t* src, uint32_t fmt, rt_bvh::Vec3* out) {
    auto s16 = [](const uint8_t* p) { return std::max(-1.0f, static_cast<float>(load_unaligned<int16_t>(p)) / 32767.0f); };
    auto u16 = [](const uint8_t* p) { return static_cast<float>(load_unaligned<uint16_t>(p)) / 65535.0f; };
    auto f16 = [](const uint8_t* p) { return rt_bvh::half_to_float(load_unaligned<uint16_t>(p)); };
    switch (fmt) {
        case kDxgiR32G32B32A32Float:
        case kDxgiR32G32B32Float: *out = {load_unaligned<float>(src), load_unaligned<float>(src + 4), load_unaligned<float>(src + 8)}; return true;
        case kDxgiR32G32Float: *out = {load_unaligned<float>(src), load_unaligned<float>(src + 4), 0.0f}; return true;
        case kDxgiR16G16B16A16Float: *out = {f16(src), f16(src + 2), f16(src + 4)}; return true;
        case kDxgiR16G16Float: *out = {f16(src), f16(src + 2), 0.0f}; return true;
        case kDxgiR16G16B16A16Unorm: *out = {u16(src), u16(src + 2), u16(src + 4)}; return true;
        case kDxgiR16G16Unorm: *out = {u16(src), u16(src + 2), 0.0f}; return true;
        case kDxgiR16G16B16A16Snorm: *out = {s16(src), s16(src + 2), s16(src + 4)}; return true;
        case kDxgiR16G16Snorm: *out = {s16(src), s16(src + 2), 0.0f}; return true;
        default: return false;
    }
}

void collect_geometry_triangles(const BridgeMemory& mem, const GeometryTrianglesDesc& td, uint32_t geom_index,
                                ThreadScratch& scratch) {
    const size_t min_vbytes = vertex_format_bytes(td.vertex_format);
    if (min_vbytes == 0u || td.vertex_count == 0u || td.vertex_buffer.start_address == 0u) return;
    const uint64_t vstride = td.vertex_buffer.stride_in_bytes == 0u ? min_vbytes : td.vertex_buffer.stride_in_bytes;
    if (vstride < min_vbytes || vstride > (1ull << 20)) return;

    const bool indexed = td.index_format != kDxgiUnknown;
    const size_t idx_bytes = td.index_format == kDxgiR16Uint ? 2u : (td.index_format == kDxgiR32Uint ? 4u : 0u);
    if (indexed && (idx_bytes == 0u || td.index_buffer == 0u || td.index_count < 3u)) return;

    uint32_t tri_count = indexed ? (td.index_count / 3u) : (td.vertex_count / 3u);
    if (tri_count == 0u || scratch.triangles.size() >= kMaxPrimitives) return;
    tri_count = std::min(tri_count, static_cast<uint32_t>(kMaxPrimitives - scratch.triangles.size()));

    float xform[3][4]{};
    const bool has_xform = td.transform_3x4 != 0u;
    if (has_xform && !mem.read(td.transform_3x4, xform, sizeof(xform))) return;

    if (indexed) {
        const uint64_t ib_bytes = uint64_t{tri_count} * 3ull * idx_bytes;
        if (ib_bytes > kMaxBulkReadBytes) return;
        scratch.index_bytes.resize(static_cast<size_t>(ib_bytes));
        if (!mem.read(td.index_buffer, scratch.index_bytes.data(), scratch.index_bytes.size())) return;
    }

    bool bulk_verts = false;
    const uint64_t vb_span = uint64_t{td.vertex_count - 1u} * vstride + min_vbytes;
    if (vb_span <= kMaxBulkReadBytes) {
        scratch.vertex_bytes.resize(static_cast<size_t>(vb_span));
        bulk_verts = mem.read(td.vertex_buffer.start_address, scratch.vertex_bytes.data(), scratch.vertex_bytes.size());
    }

    auto read_index = [&](uint32_t i) -> uint32_t {
        if (!indexed) return i;
        return idx_bytes == 2u ? load_unaligned<uint16_t>(scratch.index_bytes.data() + size_t{i} * 2u)
                               : load_unaligned<uint32_t>(scratch.index_bytes.data() + size_t{i} * 4u);
    };
    auto fetch_vertex = [&](uint32_t vidx, rt_bvh::Vec3* out) -> bool {
        if (vidx >= td.vertex_count) return false;
        uint8_t local_buf[16];
        const uint8_t* ptr = bulk_verts ? (scratch.vertex_bytes.data() + static_cast<size_t>(uint64_t{vidx} * vstride))
                                        : local_buf;
        if (!bulk_verts && !mem.read(td.vertex_buffer.start_address + uint64_t{vidx} * vstride, local_buf, min_vbytes)) {
            return false;
        }
        if (!decode_vertex(ptr, td.vertex_format, out)) return false;
        if (has_xform) *out = rt_bvh::transform_point_3x4(xform, *out);
        return true;
    };

    for (uint32_t ti = 0u; ti < tri_count; ++ti) {
        rt_bvh::Triangle tri{};
        if (!fetch_vertex(read_index(ti * 3u + 0u), &tri.v0) ||
            !fetch_vertex(read_index(ti * 3u + 1u), &tri.v1) ||
            !fetch_vertex(read_index(ti * 3u + 2u), &tri.v2)) {
            continue;
        }
        tri.primitive_id = ti;
        tri.geometry_id = geom_index;
        scratch.triangles.push_back(tri);
    }
}

bool read_validated_header_bytes(const BridgeMemory& mem, uint64_t src_va, uint64_t* out_bytes,
                                 rt_bvh::StructureHeader* out_hdr = nullptr) {
    rt_bvh::StructureHeader hdr{};
    if (!mem.read(src_va, &hdr, sizeof(hdr)) || (hdr.version_flags & 0xFFFFu) != rt_bvh::kHeaderVersion ||
        hdr.total_slots64 == 0u) {
        return false;
    }
    const uint64_t bytes = uint64_t{hdr.total_slots64} * rt_bvh::kNodeGranularityBytes;
    if (bytes > kMaxStructureBytes || (bytes % 4u) != 0u) return false;
    if (out_bytes != nullptr) *out_bytes = bytes;
    if (out_hdr != nullptr) *out_hdr = hdr;
    return true;
}

bool load_existing_bvh(const BridgeMemory& mem, uint64_t src_va, bool expect_tlas, uint32_t expected_count,
                       rt_bvh::BvhStructure& out) {
    uint64_t byte_size = 0u;
    rt_bvh::StructureHeader hdr{};
    if (!read_validated_header_bytes(mem, src_va, &byte_size, &hdr)) return false;
    const bool hdr_is_tlas = (hdr.version_flags & rt_bvh::kHeaderFlagBottomLevel) == 0u;
    if (hdr_is_tlas != expect_tlas || hdr.element_count != expected_count ||
        (hdr.box_kind != rt_bvh::kNodeKindBox16 && hdr.box_kind != rt_bvh::kNodeKindBox32) ||
        (hdr.box_offset_bytes % 4u) != 0u || (hdr.elements_offset_bytes % 4u) != 0u ||
        (hdr.parent_table_offset_bytes % 4u) != 0u) {
        return false;
    }
    out.dwords.resize(static_cast<size_t>(byte_size / 4u));
    if (!mem.read(src_va, out.dwords.data(), static_cast<size_t>(byte_size))) return false;
    out.is_tlas = hdr_is_tlas;
    out.box_format = static_cast<rt_bvh::BoxFormat>(hdr.box_kind);
    out.root_node = hdr.root_node;
    out.element_count = hdr.element_count;
    out.box_count = hdr.box_count;
    out.box_offset_dwords = hdr.box_offset_bytes / 4u;
    out.elements_offset_dwords = hdr.elements_offset_bytes / 4u;
    out.parent_table_offset_dwords = hdr.parent_table_offset_bytes / 4u;
    out.generation = hdr.generation;
    out.root_bounds = {{hdr.min_xyz[0], hdr.min_xyz[1], hdr.min_xyz[2]},
                       {hdr.max_xyz[0], hdr.max_xyz[1], hdr.max_xyz[2]}};
    return true;
}

void write_postbuild_infos(const BridgeMemory& mem, const BatchedBuildDesc2& batch_desc, uint64_t structure_bytes) {
    if (batch_desc.num_postbuild_info_descs == 0u || batch_desc.postbuild_info_descs == 0u) return;
    const uint32_t count = std::min(batch_desc.num_postbuild_info_descs, kMaxPostbuildDescs);
    for (uint32_t i = 0u; i < count; ++i) {
        PostbuildInfoDesc pbi{};
        if (!mem.read(batch_desc.postbuild_info_descs + uint64_t{i} * sizeof(PostbuildInfoDesc), &pbi, sizeof(pbi)) ||
            pbi.dest_buffer == 0u) {
            continue;
        }
        if ((pbi.info_type == kPostbuildCompactedSize || pbi.info_type == kPostbuildCurrentSize) &&
            mem.write(pbi.dest_buffer, &structure_bytes, sizeof(structure_bytes))) {
            bump(kStatPostbuild);
        } else if (pbi.info_type == kPostbuildSerialization) {
            const uint64_t ser[2] = {structure_bytes, 0u};
            if (mem.write(pbi.dest_buffer, ser, sizeof(ser))) bump(kStatPostbuild);
        }
    }
}

void finalize_bvh_write(const BridgeMemory& mem, const BatchedBuildDesc2& batch_desc, const rt_bvh::BvhStructure& bvh,
                        StatKey stat_key) {
    const uint64_t dst_va = batch_desc.desc.dest_acceleration_structure_data;
    const uint64_t bytes = bvh.byte_size();
    if (bvh.dwords.empty() || !mem.write(dst_va, bvh.dwords.data(), static_cast<size_t>(bytes))) {
        bump(kStatSkipped);
        return;
    }
    if (bvh.is_tlas) {
        record_known_tlas(dst_va);
    } else {
        forget_known_tlas(dst_va);
    }
    bump(stat_key);
    notify_invalidation(dst_va, bytes);
    write_postbuild_infos(mem, batch_desc, bytes);
}

uint64_t copy_bvh_payload_clamped(const BridgeMemory& mem, uint64_t dst_va, uint64_t src_va, uint64_t total_bytes,
                                  std::vector<uint8_t>& buf, void (*fixup_header)(rt_bvh::StructureHeader*)) {
    if (dst_va == 0u || src_va == 0u || total_bytes < sizeof(rt_bvh::StructureHeader) ||
        total_bytes > kMaxStructureBytes) {
        return 0u;
    }
    buf.resize(static_cast<size_t>(total_bytes));
    uint64_t readable = 0u;
    if (mem.read(src_va, buf.data(), buf.size())) {
        readable = total_bytes;
    } else {
        while (readable + rt_bvh::kNodeGranularityBytes <= total_bytes &&
               mem.read(src_va + readable, buf.data() + readable, rt_bvh::kNodeGranularityBytes)) {
            readable += rt_bvh::kNodeGranularityBytes;
        }
    }
    if (readable < sizeof(rt_bvh::StructureHeader)) return 0u;
    if (fixup_header != nullptr) {
        rt_bvh::StructureHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        fixup_header(&hdr);
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
    }
    if (mem.write(dst_va, buf.data(), static_cast<size_t>(readable))) return readable;
    uint64_t written = 0u;
    while (written + rt_bvh::kNodeGranularityBytes <= readable &&
           mem.write(dst_va + written, buf.data() + written, rt_bvh::kNodeGranularityBytes)) {
        written += rt_bvh::kNodeGranularityBytes;
    }
    return written;
}

}  // namespace

void set_invalidation_callback(InvalidationCallback cb, void* user_data) {
    std::lock_guard<std::mutex> lock(globals().mutex);
    globals().invalidation_cb = cb;
    globals().invalidation_user = user_data;
    if (cb == nullptr) {
        globals().known_tlas_addrs.clear();
    }
}

void set_memory_hooks(MemoryHooks hooks) {
    std::lock_guard<std::mutex> lock(globals().mutex);
    globals().memory_hooks = hooks;
}

Stats stats() {
    auto get = [](StatKey k) { return globals().counters[k].load(std::memory_order_relaxed); };
    return {get(kStatPrebuild), get(kStatBlasBuild), get(kStatTlasBuild), get(kStatBlasRefit), get(kStatTlasRefit),
            get(kStatCopy),     get(kStatRehydrate), get(kStatPostbuild), get(kStatSkipped)};
}

std::string stats_json() {
    const Stats s = stats();
    char buf[384];
    std::snprintf(
        buf, sizeof buf,
        "{\"prebuild_calls\": %llu, \"blas_builds\": %llu, \"tlas_builds\": %llu, "
        "\"blas_refits\": %llu, \"tlas_refits\": %llu, \"copies\": %llu, "
        "\"rehydrates\": %llu, \"postbuild_writes\": %llu, \"skipped_invalid\": %llu}",
        (unsigned long long)s.prebuild_calls, (unsigned long long)s.blas_builds,
        (unsigned long long)s.tlas_builds, (unsigned long long)s.blas_refits,
        (unsigned long long)s.tlas_refits, (unsigned long long)s.copies,
        (unsigned long long)s.rehydrates, (unsigned long long)s.postbuild_writes,
        (unsigned long long)s.skipped_invalid);
    return buf;
}

void reset_stats() {
    for (auto& c : globals().counters) c.store(0u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(globals().mutex);
    globals().known_tlas_addrs.clear();
}

void copy_known_tlas_addresses(std::vector<uint64_t>* out) {
    if (out == nullptr) return;
    std::lock_guard<std::mutex> lock(globals().mutex);
    out->assign(globals().known_tlas_addrs.begin(), globals().known_tlas_addrs.end());
}

void* ctor(void* self, void*, bool) {
    if (self != nullptr) { std::lock_guard<std::mutex> lock(globals().mutex); globals().morton_64bit[self] = false; }
    return self;
}
void dtor(void* self) {
    if (self != nullptr) { std::lock_guard<std::mutex> lock(globals().mutex); globals().morton_64bit.erase(self); }
}
void set_64bit_morton_codes(void* self, bool enabled) {
    if (self != nullptr) { std::lock_guard<std::mutex> lock(globals().mutex); globals().morton_64bit[self] = enabled; }
}

void get_prebuild_info(void*, const void* inputs_ptr, const void*, PrebuildInfo* out_info) {
    bump(kStatPrebuild);
    if (!is_safe_host_ptr(out_info)) return;
    out_info->result_data_max_size_in_bytes = rt_bvh::kStructureAlignment;
    out_info->scratch_data_size_in_bytes = rt_bvh::kStructureAlignment;
    out_info->update_scratch_data_size_in_bytes = rt_bvh::kStructureAlignment;
    if (!is_safe_host_ptr(inputs_ptr)) return;

    BuildInputs inputs{};
    std::memcpy(&inputs, inputs_ptr, sizeof(inputs));
    uint64_t total_prims = 0u;
    bool is_tlas = false;
    if (inputs.type == kAccelTopLevel) {
        is_tlas = true;
        total_prims = std::min(inputs.num_descs, kMaxPrimitives);
    } else if (inputs.type == kAccelBottomLevel) {
        const uint32_t num_geoms = std::min(inputs.num_descs, kMaxGeometries);
        if (num_geoms > 0u && inputs.descs_or_instances != 0u) {
            const BridgeMemory mem;
            for (uint32_t gi = 0u; gi < num_geoms; ++gi) {
                GeometryDesc gd{};
                if (!read_indexed_element(mem, inputs, gi, &gd)) break;
                if (gd.type == kGeometryTriangles) {
                    const uint32_t prims = (gd.triangles.index_format != kDxgiUnknown)
                                               ? (gd.triangles.index_count / 3u)
                                               : (gd.triangles.vertex_count / 3u);
                    total_prims = std::min<uint64_t>(total_prims + prims, kMaxPrimitives);
                } else if (gd.type == kGeometryProceduralAabbs) {
                    total_prims = std::min<uint64_t>(total_prims + gd.aabbs.aabb_count, kMaxPrimitives);
                }
            }
        }
    } else {
        return;
    }
    const rt_bvh::PrebuildInfo pb =
        rt_bvh::compute_prebuild_info(static_cast<uint32_t>(total_prims), rt_bvh::BoxFormat::Box32, is_tlas);
    out_info->result_data_max_size_in_bytes = pb.result_bytes;
    out_info->scratch_data_size_in_bytes = pb.build_scratch_bytes;
    out_info->update_scratch_data_size_in_bytes = pb.update_scratch_bytes;
}

void build_batched_2x(void*, void*, uint32_t num_descs, const void* descs_ptr) {
    if (num_descs == 0u || !is_safe_host_ptr(descs_ptr)) return;
    const uint32_t batch_count = std::min(num_descs, kMaxBatchDescs);
    const BridgeMemory mem;
    ThreadScratch& scratch = thread_scratch();

    for (uint32_t di = 0u; di < batch_count; ++di) {
        BatchedBuildDesc2 batch_desc{};
        std::memcpy(&batch_desc, static_cast<const uint8_t*>(descs_ptr) + size_t{di} * sizeof(BatchedBuildDesc2),
                    sizeof(batch_desc));
        const BuildDesc& bd = batch_desc.desc;
        const uint64_t dst_va = bd.dest_acceleration_structure_data;
        if (dst_va == 0u) { bump(kStatSkipped); continue; }
        const bool is_update = (bd.inputs.flags & kBuildFlagPerformUpdate) != 0u;
        const uint64_t src_va =
            bd.source_acceleration_structure_data != 0u ? bd.source_acceleration_structure_data : dst_va;

        if (bd.inputs.type == kAccelBottomLevel) {
            scratch.triangles.clear();
            const uint32_t num_geoms = std::min(bd.inputs.num_descs, kMaxGeometries);
            if (num_geoms > 0u) {
                uint32_t readable = 0u;
                for (uint32_t gi = 0u; bd.inputs.descs_or_instances != 0u && gi < num_geoms; ++gi) {
                    GeometryDesc gd{};
                    if (!read_indexed_element(mem, bd.inputs, gi, &gd)) continue;
                    ++readable;
                    if (gd.type == kGeometryTriangles) collect_geometry_triangles(mem, gd.triangles, gi, scratch);
                }
                if (readable == 0u) { bump(kStatSkipped); continue; }
            }
            const uint32_t n = static_cast<uint32_t>(scratch.triangles.size());
            const bool refitted = is_update && load_existing_bvh(mem, src_va, false, n, scratch.bvh) &&
                                  rt_bvh::refit_blas(scratch.triangles.data(), n, scratch.refit, scratch.bvh);
            if (!refitted &&
                !rt_bvh::build_blas(scratch.triangles.data(), n, rt_bvh::BoxFormat::Box32, scratch.build, scratch.bvh)) {
                bump(kStatSkipped); continue;
            }
            finalize_bvh_write(mem, batch_desc, scratch.bvh, refitted ? kStatBlasRefit : kStatBlasBuild);
        } else if (bd.inputs.type == kAccelTopLevel) {
            scratch.instances.clear();
            const uint32_t req_count = std::min(bd.inputs.num_descs, kMaxPrimitives);
            if (req_count > 0u) {
                scratch.instances.reserve(req_count);
                uint32_t readable = 0u;
                for (uint32_t ii = 0u; bd.inputs.descs_or_instances != 0u && ii < req_count; ++ii) {
                    D3D12InstanceDesc raw{};
                    if (!read_indexed_element(mem, bd.inputs, ii, &raw)) continue;
                    ++readable;
                    rt_bvh::InstanceDesc inst{};
                    inst.instance_index = ii;
                    std::memcpy(inst.transform, raw.transform, sizeof(inst.transform));
                    inst.instance_id = raw.instance_id_and_mask & 0xFFFFFFu;
                    inst.instance_mask = static_cast<uint8_t>((raw.instance_id_and_mask >> 24u) & 0xFFu);
                    inst.hit_group_contribution = raw.hit_group_and_flags & 0xFFFFFFu;
                    inst.flags = static_cast<uint8_t>((raw.hit_group_and_flags >> 24u) & 0xFFu);
                    inst.blas_address = raw.acceleration_structure;
                    rt_bvh::StructureHeader bh{};
                    if (raw.acceleration_structure != 0u && mem.read(raw.acceleration_structure, &bh, sizeof(bh)) &&
                        (bh.version_flags & 0xFFFFu) == rt_bvh::kHeaderVersion && bh.root_node != rt_bvh::kNoChild) {
                        inst.blas_root_node = bh.root_node;
                        inst.local_bounds = {{bh.min_xyz[0], bh.min_xyz[1], bh.min_xyz[2]},
                                             {bh.max_xyz[0], bh.max_xyz[1], bh.max_xyz[2]}};
                    }
                    scratch.instances.push_back(inst);
                }
                if (readable == 0u) { bump(kStatSkipped); continue; }
            }
            const uint32_t n = static_cast<uint32_t>(scratch.instances.size());
            const bool refitted = is_update && load_existing_bvh(mem, src_va, true, n, scratch.bvh) &&
                                  rt_bvh::refit_tlas(scratch.instances.data(), n, scratch.refit, scratch.bvh);
            if (!refitted &&
                !rt_bvh::build_tlas(scratch.instances.data(), n, rt_bvh::BoxFormat::Box32, scratch.build, scratch.bvh)) {
                bump(kStatSkipped); continue;
            }
            finalize_bvh_write(mem, batch_desc, scratch.bvh, refitted ? kStatTlasRefit : kStatTlasBuild);
        } else {
            bump(kStatSkipped);
        }
    }
    scratch.trim();
}

void copy(void*, void*, uint64_t dest_va, uint64_t src_va, uint32_t copy_mode) {
    const bool mode_ok = copy_mode == kCopyModeClone || copy_mode == kCopyModeCompact ||
                         copy_mode == kCopyModeSerialize || copy_mode == kCopyModeDeserialize;
    const BridgeMemory mem;
    uint64_t total_bytes = 0u;
    rt_bvh::StructureHeader hdr{};
    if (dest_va == 0u || src_va == 0u || !mode_ok || !read_validated_header_bytes(mem, src_va, &total_bytes, &hdr)) {
        bump(kStatSkipped);
        return;
    }
    ThreadScratch& scratch = thread_scratch();
    auto fixup = (copy_mode == kCopyModeCompact)
                     ? +[](rt_bvh::StructureHeader* h) { h->version_flags |= rt_bvh::kHeaderFlagCompacted; }
                     : nullptr;
    const uint64_t written = copy_bvh_payload_clamped(mem, dest_va, src_va, total_bytes, scratch.copy_bytes, fixup);
    scratch.trim();
    if (written == 0u) {
        bump(kStatSkipped);
        return;
    }
    if ((hdr.version_flags & rt_bvh::kHeaderFlagBottomLevel) == 0u) {
        record_known_tlas(dest_va);
    } else {
        forget_known_tlas(dest_va);
    }
    bump(kStatCopy);
    notify_invalidation(dest_va, written);
}

int32_t rehydrate_batched_2x(void*, void*, uint32_t num_descs, const void* descs_ptr,
                             const uint64_t* dest_addresses) {
    const bool have_descs = is_safe_host_ptr(descs_ptr);
    const bool have_addrs = is_safe_host_ptr(dest_addresses);
    if (num_descs == 0u || (!have_descs && !have_addrs)) return 0;

    const uint32_t count = std::min(num_descs, kMaxBatchDescs);
    const BridgeMemory mem;
    ThreadScratch& scratch = thread_scratch();
    auto fixup = +[](rt_bvh::StructureHeader* h) {
        h->version_flags = (h->version_flags & ~kHeaderFlagPacked) | rt_bvh::kHeaderFlagRehydrated;
        if (h->generation == 0u) h->generation = 1u;
    };

    for (uint32_t i = 0u; i < count; ++i) {
        uint64_t src_va = 0u, dst_va = 0u;
        const uint64_t override_dst = have_addrs ? dest_addresses[i] : 0u;
        if (have_descs) {
            BuildDesc bd{};
            std::memcpy(&bd, static_cast<const uint8_t*>(descs_ptr) + size_t{i} * sizeof(BuildDesc), sizeof(bd));
            src_va = bd.source_acceleration_structure_data != 0u
                         ? bd.source_acceleration_structure_data
                         : (bd.dest_acceleration_structure_data != 0u ? bd.dest_acceleration_structure_data
                                                                      : override_dst);
            dst_va = override_dst != 0u ? override_dst : bd.dest_acceleration_structure_data;
        } else {
            src_va = dst_va = override_dst;
        }
        uint64_t total_bytes = 0u;
        rt_bvh::StructureHeader hdr{};
        if (src_va == 0u || dst_va == 0u || !read_validated_header_bytes(mem, src_va, &total_bytes, &hdr)) {
            bump(kStatSkipped);
            continue;
        }
        const uint64_t written = copy_bvh_payload_clamped(mem, dst_va, src_va, total_bytes, scratch.copy_bytes, fixup);
        if (written == 0u) {
            bump(kStatSkipped);
            continue;
        }
        if ((hdr.version_flags & rt_bvh::kHeaderFlagBottomLevel) == 0u) {
            record_known_tlas(dst_va);
        } else {
            forget_known_tlas(dst_va);
        }
        bump(kStatRehydrate);
        notify_invalidation(dst_va, written);
    }
    scratch.trim();
    return 0;  // S_OK
}

}  // namespace playgta6::gpu::rt_bvh_bridge
