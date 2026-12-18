#include "os/guest_window.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/thread_spans.h"
#include "gpu/small_texture_pool.h"
#include "gpu/texture_budget.h"
#include "gpu/d3d12_guest_objects.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gpu/bind_group_trace.h"
#include "gpu/cbv_slot_read.h"
#include "gpu/depth_twin_helpers.h"
#include "gpu/ffx_upscale_bridge.h"
#include "gpu/device_generation.h"
#include "gpu/descriptor_words.h"
#include "gpu/gpu_va_watch.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/gfx10_detile.h"
#include "gpu/indirect_writer_trace.h"
#include "gpu/nop_strip.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "gpu/rt_tlas_descriptor.h"
#include "gpu/streamed_texture_residency.h"
#include "os/os_shim.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"
#include "os/xmem_windows.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

constexpr size_t kMaxDiagnostics = 256;
constexpr uint32_t kMaxRangesPerTable = 4096;

std::atomic<uint64_t> g_sret_this_first{0};
std::atomic<uint64_t> g_sret_result_first{0};

std::string hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof(b), "0x%" PRIx64, v);
    return b;
}

// Reads `count` elements of `stride` bytes (>= sizeof(T)) starting at guest `va`.
template <typename T>
bool read_array(uint64_t va, uint32_t count, size_t stride, std::vector<T>* out) {
    out->assign(count, T{});
    if (count == 0) {
        return true;
    }
    if (va == 0) {
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (!com::read_guest(va + stride * i, &(*out)[i], sizeof(T))) {
            return false;
        }
    }
    return true;
}

constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Struct returns
// ---------------------------------------------------------------------------------------------

SretStats sret_stats() {
    return SretStats{g_sret_this_first.load(), g_sret_result_first.load()};
}

void reset_sret_stats() {
    g_sret_this_first = 0;
    g_sret_result_first = 0;
}

void detail::note_sret(bool this_first) {
    (this_first ? g_sret_this_first : g_sret_result_first).fetch_add(1, std::memory_order_relaxed);
}

bool detail::resolve_sret_this(GuestState& state, const void* host_tag, com::detail::Resolved* out,
                               bool* this_first) {
    const uint64_t rcx = state.gpr[GuestReg::Rcx];
    const uint64_t rdx = state.gpr[GuestReg::Rdx];
    if (com::detail::lookup_interface(rcx, out) && out->iface->host_tag == host_tag) {
        *this_first = true;
        note_sret(true);
        return true;
    }
    if (com::detail::lookup_interface(rdx, out) && out->iface->host_tag == host_tag) {
        *this_first = false;
        note_sret(false);
        return true;
    }
    // Neither register holds the object: diagnose and fault exactly like a method thunk does.
    *out = com::detail::resolve_this_or_fault(state, host_tag);
    *this_first = true;
    return true;
}

// ---------------------------------------------------------------------------------------------
// DXGI format layout (bytes per element/block)
// ---------------------------------------------------------------------------------------------

DxgiFormatLayout dxgi_format_layout(uint32_t format) {
    DxgiFormatLayout l;
    auto set = [&](uint32_t bytes, uint32_t bw = 1, uint32_t bh = 1, uint32_t planes = 1) {
        l.block_bytes = bytes;
        l.block_width = bw;
        l.block_height = bh;
        l.planes = planes;
        l.known = true;
    };
    if (format >= 1 && format <= 4) set(16);
    else if (format >= 5 && format <= 8) set(12);
    else if (format >= 9 && format <= 18) set(8);
    else if (format >= 19 && format <= 22) set(8, 1, 1, 2);
    else if (format >= 23 && format <= 43) set(4);
    else if (format >= 44 && format <= 47) set(4, 1, 1, 2);
    else if (format >= 48 && format <= 59) set(2);
    else if (format >= 60 && format <= 65) set(1);
    else if (format == 67) set(4);
    else if (format == 68 || format == 69) set(4, 2, 1);
    else if (format >= 70 && format <= 72) set(8, 4, 4);
    else if (format >= 73 && format <= 78) set(16, 4, 4);
    else if (format >= 79 && format <= 81) set(8, 4, 4);
    else if (format >= 82 && format <= 84) set(16, 4, 4);
    else if (format == 85 || format == 86) set(2);
    else if (format >= 87 && format <= 93) set(4);
    else if (format >= 94 && format <= 99) set(16, 4, 4);
    else if (format == 115) set(2);
    // Xbox-only formats (public Xbox DXGI extensions): 116 R10G10B10_7E3_A2_FLOAT and 117
    // R10G10B10_6E4_A2_FLOAT (4 bytes), 118 D16_UNORM_S8_UINT with its plane views 119
    // R16_UNORM_X8_TYPELESS and 120 X16_TYPELESS_G8_UINT (a 2-byte depth and a 1-byte stencil plane).
    else if (format == 116 || format == 117) set(4);
    else if (format >= 118 && format <= 120) set(2, 1, 1, 2);
    return l;
}

uint32_t plane_block_bytes(uint32_t format, uint32_t plane) {
    const DxgiFormatLayout l = dxgi_format_layout(format);
    if (l.planes == 2) {
        if (format >= 118 && format <= 120) {
            return plane == 0 ? 2u : 1u;  // Xbox D16_UNORM_S8_UINT: 16-bit depth, 8-bit stencil
        }
        return plane == 0 ? 4u : 1u;  // depth (D32 / D24) plane, then the 8-bit stencil plane
    }
    return l.block_bytes;
}

// ---------------------------------------------------------------------------------------------
// Private data
// ---------------------------------------------------------------------------------------------

namespace {
std::string guid_key(const Guid& g) {
    return std::string(reinterpret_cast<const char*>(&g), sizeof(g));
}
// WKPDID_D3DDebugObjectNameW: SetName stores the name under this GUID as well.
constexpr Guid kDebugObjectNameW = com::make_guid("4cca5fd8-921f-42c8-8566-70caf2a9b741");
}  // namespace

HResult PrivateData::get(const Guid& guid, GuestPtr<uint32_t> data_size, uint64_t data) {
    uint32_t size = 0;
    if (data_size.is_null() || !data_size.read(size)) {
        return kEInvalidArg;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(guid_key(guid));
    if (it == entries_.end()) {
        data_size.write(0u);
        return kDxgiErrorNotFound;
    }
    const uint32_t stored = static_cast<uint32_t>(it->second.size());
    if (data == 0) {
        data_size.write(stored);
        return kSOk;
    }
    if (size < stored) {
        data_size.write(stored);
        return kDxgiErrorMoreData;
    }
    if (stored != 0 && !com::write_guest(data, it->second.data(), stored)) {
        return kEInvalidArg;
    }
    data_size.write(stored);
    return kSOk;
}

HResult PrivateData::set(const Guid& guid, uint32_t data_size, uint64_t data) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (data == 0 || data_size == 0) {
        entries_.erase(guid_key(guid));
        return kSOk;
    }
    std::vector<uint8_t> bytes(data_size);
    if (!com::read_guest(data, bytes.data(), bytes.size())) {
        return kEInvalidArg;
    }
    entries_[guid_key(guid)] = std::move(bytes);
    return kSOk;
}

HResult PrivateData::set_interface(const Guid& guid, uint64_t unknown) {
    // The pointer value is stored (8 bytes); guest objects are not reference counted from here.
    std::lock_guard<std::mutex> lock(mutex_);
    if (unknown == 0) {
        entries_.erase(guid_key(guid));
        return kSOk;
    }
    std::vector<uint8_t> bytes(sizeof(unknown));
    std::memcpy(bytes.data(), &unknown, sizeof(unknown));
    entries_[guid_key(guid)] = std::move(bytes);
    return kSOk;
}

HResult PrivateData::set_name(uint64_t name) {
    std::u16string text;
    if (name != 0) {
        for (uint64_t i = 0; i < 4096; ++i) {
            char16_t c = 0;
            if (!com::read_guest(name + 2 * i, &c, sizeof(c))) {
                return kEInvalidArg;
            }
            if (c == 0) {
                break;
            }
            text.push_back(c);
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    name_ = text;
    std::vector<uint8_t> bytes((text.size() + 1) * sizeof(char16_t), 0);
    std::memcpy(bytes.data(), text.data(), text.size() * sizeof(char16_t));
    entries_[guid_key(kDebugObjectNameW)] = std::move(bytes);
    return kSOk;
}

std::u16string PrivateData::name() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return name_;
}

// ---------------------------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------------------------

Device::Device(DeviceOptions options) : options_(std::move(options)) {
    const uint32_t current_generation = device_generation::current();
    device_generation_seen_.store(current_generation, std::memory_order_relaxed);
    reupload_.seen_generation = current_generation;
    readback_gate_ = std::make_unique<ReadbackGate>(options_.gpu_readback_hold,
                                                    std::chrono::milliseconds(options_.gpu_readback_timeout_ms));
    uint32_t readback_release_ms = options_.gpu_readback_release_ms;
    if (const char* env = std::getenv("PG6_READBACK_RELEASE_MS"); env != nullptr && env[0] != '\0') {
        readback_release_ms = static_cast<uint32_t>(std::strtoul(env, nullptr, 10));
    }
    if (readback_release_ms != 0) {
        readback_gate_->set_release_on_timeout(true, std::chrono::milliseconds(readback_release_ms));
    }
    if (options_.readback_hold_trace_ms != 0) {
        readback_gate_->set_hold_trace(std::chrono::milliseconds(options_.readback_hold_trace_ms));
    }
    if (const char* env = std::getenv("PG6_QUEUE_WAIT_HOLD"); env == nullptr || std::strcmp(env, "0") != 0) {
        const char* ms = std::getenv("PG6_QUEUE_WAIT_TIMEOUT_MS");
        queue_wait_gate_ = std::make_unique<QueueWaitGate>(
            std::chrono::milliseconds(ms != nullptr && ms[0] != '\0' ? std::strtoul(ms, nullptr, 10) : 50),
            [this](const std::string& line) { note_bad_argument(line); });
    }
    // #2419: guest waits on host GPU work past this freeze the guest clock (0: off).
    if (const char* env = std::getenv("PG6_GPU_WAIT_STALL_MS"); env != nullptr && env[0] != '\0') {
        os::win32::SetHostGpuWaitCompensation(
            static_cast<int64_t>(std::strtoull(env, nullptr, 10)) * 1'000'000LL, os::win32::kHostGpuWaitMaxFreezeNs);
    }
    if (const char* env = std::getenv("PG6_RING_PACKET_STATS"); env != nullptr && env[0] != '\0') {
        options_.enable_ring_packet_stats = (env[0] != '0');
    }
    // The title creates constant-buffer views at 16-byte aligned addresses and sizes (Xbox; PC
    // D3D12 requires 256).
    heaps_.set_cbv_alignment(16);
    bridge::BridgeOptions bo = options_.bridge;
    bo.id_allocator = [this] { return allocate_id(); };
    // #663: PG6_BG_SHARE=0 creates a bind group per cache miss again (A/B runs).
    if (const char* share = std::getenv("PG6_BG_SHARE"); share != nullptr && share[0] == '0') {
        bo.share_bind_groups = false;
    }
    bo.relocate_uniform = [this](uint64_t va, uint64_t size, uint64_t binding_size, uint32_t* id, uint64_t* offset) {
        return relocate_uniform(va, size, binding_size, id, offset);
    };
    bo.relocate_storage = [this](uint64_t va, uint64_t size, uint32_t* id, uint64_t* offset) {
        return relocate_storage_buffer(va, size, id, offset, /*require_zero_offset=*/false);
    };
    bo.relocation_epoch = [this] { return relocation_evictions_.load(std::memory_order_relaxed); };
    bo.present_count = [this] { return presents(); };
    bo.relocation_home = [this](uint32_t buffer_id) { return storage_relocation_home(buffer_id); };
    bo.storage_homes_unmoved = [this](const std::pair<uint32_t, uint64_t>* homes, size_t count, uint64_t since_epoch) {
        return storage_homes_unmoved(homes, count, since_epoch);
    };
    bo.storage_home_range = [this](uint32_t buffer_id, uint64_t offset, uint64_t* va, uint64_t* size) {
        return storage_home_range(buffer_id, offset, va, size);
    };
    bo.sync_texture_memory = [this](uint32_t resource_id, CommandEncoder& encoder) {
        return sync_bound_texture_memory(resource_id, encoder);
    };
    bo.texture_sync_generation = [this](uint32_t resource_id) {
        return texture_sync_generation_for(resource_id);
    };
    bo.defer_device_object = [this](uint32_t id, CommandEncoder& encoder) {
        defer_device_object(id, encoder);
    };
    if (const char* rt_env = std::getenv("PG6_RT_ENABLED"); rt_env != nullptr && rt_env[0] != '\0') {
        bo.rt_enabled = (rt_env[0] != '0');
    }
    if (!bo.rt_page_reader) {
        bo.rt_page_reader = [this](uint64_t addr, void* dst, size_t bytes) -> bool {
            return streamed_residency::read_gpu_or_cpu_bytes(
                addr, this->cpu_address_for_gpu(addr), static_cast<uint8_t*>(dst), bytes);
        };
    }
    detile_texture_ = options_.detile_texture;
    using_default_detile_ = !detile_texture_;
    if (!detile_texture_) {
        detile_texture_ = [](const TextureDetileRequest& req,
                             const uint8_t* src,
                             size_t src_bytes,
                             uint8_t* dst,
                             size_t dst_bytes) -> bool {
            if (dst == nullptr || req.dst_row_pitch == 0) {
                return false;
            }
            gfx10::TextureLayoutDesc desc{};
            desc.dxgi_format = req.dxgi_format;
            desc.width = req.width;
            desc.height = req.height;
            desc.depth = std::max<uint32_t>(1u, req.depth);
            desc.mip_levels = std::max<uint32_t>(1u, req.mip_levels);
            desc.d3d12_layout = req.layout;
            desc.pitch_bytes = 0;
            desc.array_size = desc.depth > 1u ? 1u : std::max<uint32_t>(1u, req.array_size);

            std::vector<uint8_t> linear_out;
            const gfx10::DetileResult res =
                gfx10::detile_surface_subresource(desc, req.mip, req.array_slice, src, src_bytes, linear_out);
            if (!res.ok || req.dst_row_pitch < res.row_pitch_bytes) {
                return false;
            }
            const uint64_t total_rows = uint64_t{res.rows} * res.slices;
            const uint64_t required_dst = total_rows * req.dst_row_pitch;
            const uint64_t required_src = total_rows * res.row_pitch_bytes;
            if (required_dst > dst_bytes || required_src > linear_out.size()) {
                return false;
            }
            const size_t pad_bytes = static_cast<size_t>(req.dst_row_pitch - res.row_pitch_bytes);
            for (uint64_t r = 0; r < total_rows; ++r) {
                uint8_t* dst_row = dst + static_cast<size_t>(r * req.dst_row_pitch);
                const uint8_t* src_row = linear_out.data() + static_cast<size_t>(r * res.row_pitch_bytes);
                std::memcpy(dst_row, src_row, res.row_pitch_bytes);
                if (pad_bytes > 0) {
                    std::memset(dst_row + res.row_pitch_bytes, 0, pad_bytes);
                }
            }
            return true;
        };
    }
    slot_source_ = std::make_unique<MemorySlotSource>(*this);
    bo.slot_source = slot_source_.get();
    bridge_ = std::make_unique<bridge::StateBridgeDevice>(heaps_, std::move(bo), &resource_states_);
    rt_bvh_bridge::set_invalidation_callback(
        [](uint64_t gpu_va, uint64_t byte_size, void* user) {
            static_cast<bridge::StateBridgeDevice*>(user)->rt_mark_cpu_dirty(gpu_va, byte_size);
        },
        bridge_.get());
    // Pipeline prewarm: the bridge describes pipelines by pack key; an id of the deterministic pack range
    // exists only once pack_table_ does, and is never reassigned afterwards.
    bridge_->set_module_pack_key_resolver([this](uint32_t module_id) -> uint64_t {
        return module_id >= kPackModuleIdBase && pack_table_ ? pack_table_->key_of(module_id) : 0;
    });
    bridge_->set_prewarm_sync(pipeline_prewarm().progress().total != 0);
    sink_ = options_.sink;
    // O27: the XMem CPU/GPU window pairs, whether reserved before or after this device.
    alias_listener_ = os::xmem_windows::add_alias_listener([this](const os::xmem_windows::AliasPair& p) {
        register_gpu_alias(p.gpu_base, p.cpu_base, p.size);
    });
    if (!options_.dump_dir.empty()) {
        dump_ = std::make_unique<PipelineDump>(options_.dump_dir);
        if (!dump_->ok()) {
            os::log("d3d12_xs: cannot create the pipeline dump directory " + options_.dump_dir);
            dump_.reset();
        }
    }
}

uint64_t Device::texture_sync_generation() const noexcept {
    const uint64_t gen = texture_sync_gen_.load(std::memory_order_acquire);
    const uint64_t combined = (gen ^ (os::xmem_windows::gpu_mapping_generation() * 0x9e3779b97f4a7c15ull)) &
                              ~(uint64_t{1} << 63);
    return combined != 0u ? combined : 1u;
}

uint64_t Device::texture_sync_generation_for(uint32_t resource_id) const {
    if (resource_id == 0u || !tracked_texture_index_.maybe_any(resource_id)) {
        return texture_sync_generation();
    }
    uint64_t check_va = 0;
    uint64_t check_size = 0;
    bool dedup_safe = true;
    {
        std::shared_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        const bool is_copy_dest =
            tracked_texture_index_.maybe_copy_dest_locked(resource_id) && copy_destinations_.count(resource_id) != 0u;
        if (!is_copy_dest && tracked_texture_index_.maybe_tracked_locked(resource_id)) {
            if (const auto it = tracked_textures_.find(resource_id); it != tracked_textures_.end()) {
                const TrackedTexture& cur = it->second;
                const bool host_unsettled =
                    cur.has_create && cur.layout >= gfx10::kConsoleLinearLayout &&
                    cap_floor_for(cur.width, cur.height, std::max(cur.mip_levels, 1u),
                                  texture_budget().current_cap()) != cur.host_floor;
                const bool is_readback_owned = tracked_texture_index_.maybe_readback_owned_locked(resource_id) &&
                                               readback_owned_.count(resource_id) != 0u;
                if (cur.window_indexed && cur.window_checked && !cur.host_evicted && !cur.dirty_slots.any() &&
                    !host_unsettled && !is_readback_owned && !os::guest_window::write_marks_verified()) {
                    check_va = cur.window_indexed_va;
                    check_size = cur.window_indexed_size;
                } else {
                    dedup_safe = false;
                }
            }
        }
    }
    if (dedup_safe && (check_size == 0u || !texture_dirty_slots::any_window_slot_marked(check_va, check_size))) {
        return texture_sync_generation();
    }
    return (texture_sync_miss_nonce_.fetch_add(1, std::memory_order_relaxed) + 1u) | (uint64_t{1} << 63);
}

void Device::flush_pipeline_dump() {
    if (dump_) {
        dump_->write_manifest();
    }
}

void Device::register_lag_fence(Fence* fence) {
    std::lock_guard<std::mutex> lock(lag_mutex_);
    lag_fences_.insert(fence);
    if (!lag_publisher_.joinable() && !lag_stop_) {
        // Publishes capped values while no present comes (titles poll the completed-value word).
        lag_publisher_ = std::thread([this] {
            playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
            playgta6::os::name_this_thread(L"pg6-lag-publisher");
            std::unique_lock<std::mutex> l(lag_mutex_);
            while (!lag_stop_) {
                lag_cv_.wait_for(l, std::chrono::milliseconds(4));
                if (lag_stop_) {
                    break;
                }
                l.unlock();
                publish_fences();
                l.lock();
            }
        });
    }
}

void Device::unregister_lag_fence(Fence* fence) {
    std::lock_guard<std::mutex> lock(lag_mutex_);
    lag_fences_.erase(fence);
}

void Device::on_frame_presented() {
    const uint64_t epoch = present_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
    publish_fences();
    if (epoch % gpu::kCensusPresents == 0) {
        gpu::note_storage_census(storage_texture_census());
    }
}

void Device::publish_fences() {
    uint64_t by_present = 0, by_cap = 0, lag = 0;
    const auto now = std::chrono::steady_clock::now();
    const uint64_t epoch = present_epoch();
    const uint32_t min_lag_frames = fence_publish_lag_frames();
    const std::chrono::milliseconds cap(options_.fence_publish_cap_ms);
    {
        std::lock_guard<std::mutex> lock(lag_mutex_);
        for (Fence* f : lag_fences_) {
            f->publish_due(epoch, min_lag_frames, now, cap, &by_present, &by_cap, &lag);
        }
    }
    if (by_present != 0) {
        count(xbox::Counter::FencePublishesByPresent, by_present);
        count(xbox::Counter::FencePublishLagFrames, lag);
    }
    if (by_cap != 0) {
        count(xbox::Counter::FencePublishesByCap, by_cap);
    }
}

Device::~Device() {
    rt_bvh_bridge::set_invalidation_callback(nullptr, nullptr);
    ffx_upscale::forget_device(this);
    queue_wait_gate_.reset();  // stops the watchdog; held queue work is dropped
    readback_gate_.reset();  // stops the poller; held signals are dropped
    {
        std::lock_guard<std::mutex> lock(lag_mutex_);
        lag_stop_ = true;
    }
    lag_cv_.notify_all();
    if (lag_publisher_.joinable()) {
        lag_publisher_.join();
    }
    {
        std::vector<uint32_t> storage_ids;
        {
            std::lock_guard<std::mutex> lock(storage_relocation_mutex_);
            storage_ids.swap(storage_relocation_buffers_);
            storage_relocations_.clear();
            storage_page_index_.clear();
            crosscheck_storage_.clear();
            storage_unprimed_.clear();
            storage_home_index_.clear();
            storage_relocation_lru_.clear();
            reloc_policy_stats_.reset();
            storage_relocation_bytes_ = 0;
            storage_wide_bytes_ = 0;
            storage_relocation_buffer_ = 0;
            storage_relocation_used_ = 0;
        }
        if (!storage_ids.empty()) {
            CommandEncoder enc;
            for (uint32_t id : storage_ids) {
                if (bridge_) {
                    bridge_->unregister_resource(id);
                }
                enc.destroy_resource(id);
            }
            submit(enc);
        }
    }
    {
        std::vector<std::pair<uint32_t, uint64_t>> address_entries;
        {
            std::lock_guard<std::mutex> lock(address_textures_mutex_);
            address_entries.reserve(address_textures_.size());
            for (const auto& entry : address_textures_) {
                address_entries.emplace_back(entry.second.id, entry.second.budget_bytes);
            }
            address_textures_.clear();
            address_texture_keys_.clear();
            address_texture_resident_bytes_ = 0;
        }
        std::vector<uint32_t> ids;
        ids.reserve(address_entries.size());
        for (const auto& [id, budget_bytes] : address_entries) {
            untrack_guest_texture(id, budget_bytes);
            ids.push_back(id);
        }
        {
            // Backlog 38: textures parked for reuse go with the device.
            std::vector<uint32_t> parked_ids;
            std::vector<uint64_t> parked_bytes;
            small_texture_pool().drain(reinterpret_cast<uintptr_t>(this), &parked_ids, &parked_bytes);
            large_texture_pool().drain(reinterpret_cast<uintptr_t>(this), &parked_ids, &parked_bytes);
            for (size_t i = 0; i < parked_ids.size(); ++i) {
                untrack_guest_texture(parked_ids[i], i < parked_bytes.size() ? parked_bytes[i] : 0u);
                ids.push_back(parked_ids[i]);
            }
        }
        if (!ids.empty()) {
            std::vector<uint8_t> cancelled(ids.size(), 0u);
            cancel_deferred_creates(ids, cancelled.data());
            CommandEncoder enc;
            for (size_t i = 0; i < ids.size(); ++i) {
                const uint32_t id = ids[i];
                if (bridge_) {
                    bridge_->unregister_resource(id);
                }
                if (cancelled[i] == 0u) {
                    enc.destroy_resource(id);
                }
            }
            if (enc.size() != 0) {
                submit(enc);
            }
        }
    }
    flush_pipeline_dump();
    os::xmem_windows::remove_alias_listener(alias_listener_);
    pacer_.shutdown();
    stop_frame_event_thread();
}

void Device::initialize_guest_payload() {
    const uint8_t one = 1;
    com::write_guest(identity() + kInlineApiFlagOffset, &one, sizeof(one));
}

void Device::set_sink(PacketSink sink) {
    std::lock_guard<std::mutex> lock(submit_mutex_);
    sink_ = std::move(sink);
}

void Device::submit(const uint8_t* data, size_t size) {
    submit_parts({{data, size}});
}

void Device::submit_with_next(const CommandEncoder& encoder) {
    if (encoder.size() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(next_submission_mutex_);
    next_submission_.insert(next_submission_.end(), encoder.data(), encoder.data() + encoder.size());
}

size_t Device::forget_texture_uploads_after_device_recovery() {
    size_t reset = 0;
    {
        std::unique_lock<std::shared_mutex> lock(tracked_textures_mutex_);
        for (auto& [id, tt] : tracked_textures_) {
            if (tt.host_evicted || copy_destinations_.count(id) != 0u || readback_owned_.count(id) != 0u) {
                continue;  // re-uploaded when re-materialized / content not from an upload
            }
            // As reset_evicted_texture_upload_state, keeping the host texture and its cap state.
            tt.ever_uploaded = false;
            tt.last_upload_hash = 0;
            tt.synced_submission = 0;
            tt.subresource_hashes.clear();
            tt.subresource_bands.clear();
            tt.slot_hashes.clear();
            tt.window_checked = false;
            tt.dirty_slots.mark_all();
            tt.streaming_full_frames = 0;
            tt.view_checked = false;
            ++reset;
        }
    }
    bump_texture_sync_generation();
    return reset;
}

void Device::emit_next_submission_locked(MaterializedIds* materialized_ids) {
    std::vector<uint8_t> next;
    {
        std::lock_guard<std::mutex> lock(next_submission_mutex_);
        next.swap(next_submission_);
    }
    emit_locked(next.data(), next.size(), materialized_ids);
}

void Device::submit_parts(const std::vector<std::pair<const uint8_t*, size_t>>& parts,
                          std::span<const RingLapRange> ring_laps, ro_pack_reuse::SegmentView segments) {
    device_generation::poll();  // a worker device recovery since the last submit tells its listeners first
    if (const uint32_t gen = device_generation::current();
        device_generation_seen_.exchange(gen, std::memory_order_acq_rel) != gen) {
        forget_texture_uploads_after_device_recovery();
    }
    MaterializedIds materialized;
    {
        os::lock_with_span(submit_mutex_, os::SpanKind::D3dLock);
        std::lock_guard<std::mutex> lock(submit_mutex_, std::adopt_lock);
        SubmitLockGuard submit_held(submit_lock_held_);
        if (!frame_open_) {
            CommandEncoder begin;
            begin.begin_frame();
            write_sink_locked(begin.data(), begin.size());
            frame_open_ = true;
        }
        emit_next_submission_locked(&materialized);
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i < ring_laps.size() && ring_span_guard_.admit(ring_laps[i])) {
                CommandEncoder split;
                split.emit_empty(kGpuOpcodeSubmitSplit);
                write_sink_locked(split.data(), split.size());
            }
            ro_pack_reuse::emit_part(ro_reuse_, parts[i].first, parts[i].second, i < segments.size() ? segments[i] : nullptr,
                                     [&](const uint8_t* p, size_t k) { emit_locked(p, k, &materialized); });
        }
        submissions_.fetch_add(1, std::memory_order_relaxed);
    }
    if (!materialized.empty()) {
        if (bridge_) {
            bridge_->note_resources_used(materialized.span());
        }
        if (reclaim_texture_budget_after_materialize(materialized, /*flush_now=*/true) && bridge_) {
            // Re-mark in case advance_present_frame() cleared frame_used_resources_ for a new Present.
            bridge_->note_resources_used(materialized.span());
        }
    }
}

RingSpanStats Device::ring_span_stats() const {
    std::lock_guard<std::mutex> lock(submit_mutex_);
    return ring_span_guard_.stats();
}

void Device::write_sink_locked(const uint8_t* bytes, size_t n) {
    if (n == 0) {
        return;
    }
    SubmitLockGuard submit_held(submit_lock_held_);
    ring_op_bytes_.note_stream(bytes, n);
    if (options_.enable_ring_packet_stats) {
        ring_packets_.note_stream(bytes, n);
    }
    ro_reuse_.note_sink(bytes, n);
    if (bind_group_trace::enabled()) [[unlikely]] {
        bind_group_trace::note_sink({bytes, n}, [this](uint32_t id) {
            return deferred_obj_bits_.maybe_contains(id) && deferred_device_objects_.count(id) != 0;
        });
    }
    if (sink_) {
        sink_(bytes, n);
    } else {
        os::wgpu_submit(bytes, n);
    }
}

namespace {

uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Calls `fn(id)` for every resource id (buffer or texture) the packet references. Only these
// opcodes name guest resources (playgta6_abi.h); the ids of other objects (pipelines, bind groups,
// shader modules, samplers, layouts) are never deferred.
template <typename Fn>
void for_each_resource_ref(uint16_t opcode, const uint8_t* p, uint32_t len, Fn&& fn) {
    switch (static_cast<GpuOpcode>(opcode)) {
    case GpuOpcode::WriteBuffer:
    case GpuOpcode::WriteTexture:
    case GpuOpcode::SetIndexBuffer:
    case GpuOpcode::DrawIndirect:
    case GpuOpcode::DrawIndexedIndirect:
    case GpuOpcode::DispatchIndirect:
        if (len >= 4) {
            fn(read_u32(p));
        }
        break;
    case kGpuOpcodeClearTexture:
        if (len >= sizeof(GpuClearTexturePayload)) {
            fn(read_u32(p + offsetof(GpuClearTexturePayload, texture_id)));
        }
        break;
    case kGpuOpcodeCopyTexture:  // both resources: a deferred create must precede the copy
    case kGpuOpcodeCopyBuffer:   // same dst_id / src_id offsets as GpuCopyTexturePayload (playgta6_abi.h)
        if (len >= (opcode == uint16_t{57} ? sizeof(GpuCopyBufferPayload) : sizeof(GpuCopyTexturePayload))) {
            fn(read_u32(p + offsetof(GpuCopyTexturePayload, dst_id)));
            fn(read_u32(p + offsetof(GpuCopyTexturePayload, src_id)));
        }
        break;
    case GpuOpcode::ReadbackBuffer:
    case GpuOpcode::ReadbackTexture:
        if (len >= 8) {
            fn(read_u32(p + 4));  // buffer_id / texture_id
        }
        break;
    case kGpuOpcodeResolveQuery:
        if (len >= sizeof(GpuResolveQueryPayload)) {
            fn(read_u32(p + offsetof(GpuResolveQueryPayload, buffer_id)));
        }
        break;
    case GpuOpcode::SetVertexBuffer:
        if (len >= sizeof(GpuSetVertexBufferPayload)) {
            fn(read_u32(p + offsetof(GpuSetVertexBufferPayload, buffer_id)));
        }
        break;
    case GpuOpcode::BeginRenderPass:
        if (len >= sizeof(GpuBeginRenderPassPayload)) {
            const uint32_t colors = std::min<uint32_t>(read_u32(p), kGpuMaxColorAttachments);
            for (uint32_t i = 0; i < colors; ++i) {
                fn(read_u32(p + offsetof(GpuBeginRenderPassPayload, color) + i * sizeof(GpuRenderPassColorAttachment)));
            }
            fn(read_u32(p + offsetof(GpuBeginRenderPassPayload, depth_stencil)));
        }
        break;
    case GpuOpcode::CreateBindGroup2:
        if (len >= sizeof(GpuCreateBindGroup2Payload)) {
            fn(read_u32(p + offsetof(GpuCreateBindGroup2Payload, layout_id)));
            const uint32_t count = read_u32(p + offsetof(GpuCreateBindGroup2Payload, entry_count));
            for (uint32_t i = 0; i < count; ++i) {
                const size_t at = sizeof(GpuCreateBindGroup2Payload) + size_t{i} * sizeof(GpuBindGroupEntry2);
                if (at + sizeof(GpuBindGroupEntry2) > len) {
                    break;
                }
                fn(read_u32(p + at + offsetof(GpuBindGroupEntry2, resource_id)));
            }
        }
        break;
    case GpuOpcode::SetBindGroup2:
        if (len >= sizeof(GpuSetBindGroup2Payload)) {
            fn(read_u32(p + offsetof(GpuSetBindGroup2Payload, bind_group_id)));
        }
        break;
    case GpuOpcode::SetPipeline:
        if (len >= sizeof(GpuSetPipelinePayload)) {
            fn(read_u32(p + offsetof(GpuSetPipelinePayload, pipeline_id)));
        }
        break;
    case GpuOpcode::SetComputePipeline:
        if (len >= sizeof(GpuSetComputePipelinePayload)) {
            fn(read_u32(p + offsetof(GpuSetComputePipelinePayload, pipeline_id)));
        }
        break;
    case GpuOpcode::CreateRenderPipeline2:
        if (len >= sizeof(GpuCreateRenderPipeline2Payload)) {
            fn(read_u32(p + offsetof(GpuCreateRenderPipeline2Payload, pipeline_layout_id)));
            fn(read_u32(p + offsetof(GpuCreateRenderPipeline2Payload, vs_module_id)));
            fn(read_u32(p + offsetof(GpuCreateRenderPipeline2Payload, fs_module_id)));
        }
        break;
    case GpuOpcode::CreateComputePipeline2:
        if (len >= sizeof(GpuCreateComputePipeline2Payload)) {
            fn(read_u32(p + offsetof(GpuCreateComputePipeline2Payload, pipeline_layout_id)));
            fn(read_u32(p + offsetof(GpuCreateComputePipeline2Payload, cs_module_id)));
        }
        break;
    case GpuOpcode::CreatePipelineLayout:
        if (len >= sizeof(GpuCreatePipelineLayoutPayload)) {
            const uint32_t count = read_u32(p + offsetof(GpuCreatePipelineLayoutPayload, bind_group_layout_count));
            for (uint32_t i = 0; i < count; ++i) {
                const size_t at = sizeof(GpuCreatePipelineLayoutPayload) + size_t{i} * sizeof(uint32_t);
                if (at + sizeof(uint32_t) > len) {
                    break;
                }
                fn(read_u32(p + at));
            }
        }
        break;
    case GpuOpcode::CreateBindGroup:
        if (len >= sizeof(GpuCreateBindGroupPayload)) {
            const uint32_t count = read_u32(p + offsetof(GpuCreateBindGroupPayload, entry_count));
            for (uint32_t i = 0; i < count; ++i) {
                const size_t at = sizeof(GpuCreateBindGroupPayload) + size_t{i} * sizeof(GpuBindGroupEntry);
                if (at + sizeof(GpuBindGroupEntry) > len) {
                    break;
                }
                fn(read_u32(p + at + offsetof(GpuBindGroupEntry, resource_id)));
            }
        }
        break;
    default:
        break;
    }
}

}  // namespace

void Device::emit_locked(const uint8_t* bytes, size_t n, MaterializedIds* materialized_ids) {
    if (n == 0) {
        return;
    }
    static thread_local std::vector<uint8_t> nop_strip_scratch;
    if (deferred_creates_.empty() && deferred_device_objects_.empty()) {
        nop_strip::emit_without_nops(bytes, n, nop_strip_scratch,
                                     [this](const uint8_t* p, size_t k) { write_sink_locked(p, k); });
        return;
    }
    // Walk the packets: a held create (guest resource or device-global bridge object) goes right
    // before the first packet that references its id (recursively resolving prerequisites first),
    // and a DestroyResource of a still-held id is dropped along with the create. The bytes are
    // copied only when that happens.
    std::vector<uint8_t> out;
    bool rewritten = false;
    size_t copied = 0;  // bytes[0, copied) are in `out`
    auto flush_to = [&](size_t end) {
        if (!rewritten) {
            out.reserve(n + 256);
            rewritten = true;
        }
        out.insert(out.end(), bytes + copied, bytes + end);
        copied = end;
    };
    auto emit_deferred = [&](auto&& self, uint32_t id, size_t before_off) -> void {
        if (id == 0) {
            return;
        }
        if (const auto it = deferred_create_bits_.maybe_contains(id) ? deferred_creates_.find(id) : deferred_creates_.end();
            it != deferred_creates_.end()) {
            if (it->second.pending_evict_destroy) {
                // Eviction DestroyResource(id) is queued ahead of this re-parked create: the
                // prior host object is still live, so do not materialize before that destroy runs.
                return;
            }
            std::vector<uint8_t> pkt = std::move(it->second.packet);
            deferred_creates_.erase(it);
            deferred_create_bits_.erase(id);
            gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
            gpu_objects_created_on_use_.fetch_add(1, std::memory_order_relaxed);
            count_work(Work::GpuObjectsCreatedOnUse);
            texture_budget().set_texture_resident(id);  // its host texture now counts in the budget
            texture_budget().touch_texture(id, present_epoch());
            if (materialized_ids != nullptr) {
                materialized_ids->push_back(id);
            }
            flush_to(before_off);
            out.insert(out.end(), pkt.begin(), pkt.end());
            return;
        }
        if (const auto it =
                deferred_obj_bits_.maybe_contains(id) ? deferred_device_objects_.find(id) : deferred_device_objects_.end();
            it != deferred_device_objects_.end()) {
            std::vector<uint8_t> pkt = std::move(it->second);
            deferred_device_objects_.erase(it);
            deferred_obj_bits_.erase(id);
            size_t poff = 0;
            while (poff + sizeof(GpuPacketHeader) <= pkt.size()) {
                GpuPacketHeader ph{};
                std::memcpy(&ph, pkt.data() + poff, sizeof(ph));
                const size_t pnext = poff + sizeof(GpuPacketHeader) + ph.payload_bytes;
                if (pnext > pkt.size()) {
                    break;
                }
                for_each_resource_ref(ph.opcode, pkt.data() + poff + sizeof(GpuPacketHeader), ph.payload_bytes,
                                      [&](uint32_t dep) { self(self, dep, before_off); });
                poff = pnext;
            }
            flush_to(before_off);
            out.insert(out.end(), pkt.begin(), pkt.end());
        }
    };
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= n &&
           (!deferred_creates_.empty() || !deferred_device_objects_.empty())) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + off, sizeof(h));
        if (static_cast<size_t>(h.payload_bytes) > n - off - sizeof(GpuPacketHeader)) {
            break;  // malformed tail: passed through as it is
        }
        const size_t next = off + sizeof(GpuPacketHeader) + static_cast<size_t>(h.payload_bytes);
        const uint8_t* payload = bytes + off + sizeof(GpuPacketHeader);
        if (nop_strip::is_strippable_nop(h, /*strip_zero_payload=*/false)) {
            flush_to(off);
            copied = next;  // drop unused nop_padded reservation slot
        } else if (static_cast<GpuOpcode>(h.opcode) == GpuOpcode::DestroyResource) {
            const uint32_t id = h.payload_bytes >= 4 ? read_u32(payload) : 0u;
            if (const auto it = (id != 0 && deferred_create_bits_.maybe_contains(id))
                                    ? deferred_creates_.find(id)
                                    : deferred_creates_.end();
                it != deferred_creates_.end()) {
                if (it->second.pending_evict_destroy) {
                    // Eviction DestroyResource(id) for a previously resident placed/committed
                    // texture: let DestroyResource reach the sink and keep the re-parked create
                    // ready for transparent re-materialization on the next reference. Also
                    // re-arm upload-tracking state in case a concurrent bind touched the old host
                    // texture while DestroyResource was deferred past its frame.
                    it->second.pending_evict_destroy = false;
                    reset_evicted_texture_upload_state(id);
                } else {
                    const bool from_eviction = it->second.from_eviction;
                    deferred_creates_.erase(it);
                    deferred_create_bits_.erase(id);
                    gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
                    if (!from_eviction) {
                        gpu_objects_never_created_.fetch_add(1, std::memory_order_relaxed);
                        count_work(Work::GpuObjectsNeverCreated);
                    }
                    flush_to(off);
                    copied = next;  // the packet is skipped
                }
            } else if (const auto dit = (id != 0 && deferred_obj_bits_.maybe_contains(id))
                                            ? deferred_device_objects_.find(id)
                                            : deferred_device_objects_.end();
                       dit != deferred_device_objects_.end()) {
                deferred_device_objects_.erase(dit);
                deferred_obj_bits_.erase(id);
                flush_to(off);
                copied = next;  // never created on the worker: skip DestroyResource too
            }
        } else {
            for_each_resource_ref(h.opcode, payload, h.payload_bytes,
                                  [&](uint32_t id) { emit_deferred(emit_deferred, id, off); });
        }
        off = next;
    }
    if (!rewritten) {
        nop_strip::emit_without_nops(bytes, n, nop_strip_scratch,
                                     [this](const uint8_t* p, size_t k) { write_sink_locked(p, k); },
                                     /*strip_zero_payload=*/false, /*scan_from=*/off);
        return;
    }
    flush_to(off);
    if (off < n) {
        nop_strip::append_without_nops(bytes + off, n - off, out);
    }
    write_sink_locked(out.data(), out.size());
}

void Device::defer_create(uint32_t id, const CommandEncoder& create) {
    if (id == 0 || create.size() == 0) {
        return;
    }
    CommandEncoder patched;
    const CommandEncoder* src = &create;
    if (create.size() == sizeof(GpuPacketHeader) + sizeof(GpuCreateTexture2Payload)) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, create.data(), sizeof(hdr));
        if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateTexture2) &&
            hdr.payload_bytes == sizeof(GpuCreateTexture2Payload)) {
            GpuCreateTexture2Payload p{};
            std::memcpy(&p, create.data() + sizeof(GpuPacketHeader), sizeof(p));
            if (bridge::ensure_internal_texture_binding_usage(&p)) {
                patched.emit_packet(GpuOpcode::CreateTexture2, &p, sizeof(p));
                src = &patched;
            }
        }
    }
    if (!options_.defer_gpu_objects) {
        submit(*src);
        return;
    }
    std::lock_guard<std::mutex> lock(submit_mutex_);
    deferred_create_bits_.insert(id);
    DeferredCreate& dc = deferred_creates_[id];
    dc.packet.assign(src->data(), src->data() + src->size());
    dc.pending_evict_destroy = false;
    dc.from_eviction = false;
    gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
    count_work(Work::GpuObjectsDeferred);
}

void Device::teardown_evicted_address_textures(std::span<const uint32_t> ids, CommandEncoder& drop) {
    if (ids.empty()) {
        return;
    }
    bridge_->unregister_resources(ids);
    for (const uint32_t id : ids) {
        bridge_->destroy_or_defer_resource(id, drop);
    }
    deferred_address_teardowns_.fetch_add(ids.size(), std::memory_order_relaxed);
}

void Device::teardown_evicted_address_textures(std::span<const uint32_t> ids) {
    CommandEncoder drop;
    teardown_evicted_address_textures(ids, drop);
    if (drop.size() != 0) {
        std::lock_guard<std::mutex> queue(next_submission_mutex_);
        next_submission_.insert(next_submission_.end(), drop.data(), drop.data() + drop.size());
    }
}

Device::ScopedNs::~ScopedNs() {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0);
    out.store(static_cast<uint64_t>(ns.count()), std::memory_order_relaxed);
}

void Device::commit_evicted_textures_locked(const CommandEncoder& drop,
                                            std::span<const EvictedTextureCreate> evicted_placed) {
    if (drop.size() == 0 && evicted_placed.empty()) {
        return;
    }
    std::lock_guard<std::mutex> slock(submit_mutex_);
    if (drop.size() != 0) {
        std::lock_guard<std::mutex> qlock(next_submission_mutex_);
        next_submission_.insert(next_submission_.end(), drop.data(), drop.data() + drop.size());
    }
    for (const EvictedTextureCreate& ev : evicted_placed) {
        if (ev.id == 0) {
            continue;
        }
        GpuCreateTexture2Payload create_payload = ev.create;
        bridge::ensure_internal_texture_binding_usage(&create_payload);
        CommandEncoder create_enc;
        create_enc.emit_packet(GpuOpcode::CreateTexture2, &create_payload, sizeof(create_payload));
        deferred_create_bits_.insert(ev.id);
        DeferredCreate& dc = deferred_creates_[ev.id];
        dc.packet.assign(create_enc.data(), create_enc.data() + create_enc.size());
        dc.pending_evict_destroy = true;
        dc.from_eviction = true;
    }
    gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
}

void Device::defer_device_object(uint32_t id, const CommandEncoder& create) {
    if (id == 0 || create.size() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(submit_mutex_);
    deferred_obj_bits_.insert(id);
    deferred_device_objects_[id].assign(create.data(), create.data() + create.size());
}

void Device::replace_host_texture(const GpuCreateTexture2Payload& p, CommandEncoder& encoder) {
    GpuCreateTexture2Payload patched = p;
    bridge::ensure_internal_texture_binding_usage(&patched);
    CommandEncoder create;
    create.emit_packet(GpuOpcode::CreateTexture2, &patched, sizeof(patched));
    {
        std::lock_guard<std::mutex> lock(submit_mutex_);
        const auto it =
            deferred_create_bits_.maybe_contains(patched.id) ? deferred_creates_.find(patched.id) : deferred_creates_.end();
        if (it != deferred_creates_.end() && !it->second.pending_evict_destroy) {
            it->second.packet.assign(create.data(), create.data() + create.size());
            return;
        }
    }
    // In stream order with the caller's pending packets, which may still use the old texture.
    encoder.emit_packet(GpuOpcode::CreateTexture2, &patched, sizeof(patched));
}

bool Device::cancel_deferred_create(uint32_t id) {
    if (id == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(submit_mutex_);
    const auto it = deferred_create_bits_.maybe_contains(id) ? deferred_creates_.find(id) : deferred_creates_.end();
    if (it == deferred_creates_.end()) {
        return false;
    }
    const bool from_eviction = it->second.from_eviction;
    deferred_creates_.erase(it);
    deferred_create_bits_.erase(id);
    gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
    if (!from_eviction) {
        gpu_objects_never_created_.fetch_add(1, std::memory_order_relaxed);
        count_work(Work::GpuObjectsNeverCreated);
    }
    return true;
}

void Device::cancel_deferred_creates(std::span<const uint32_t> ids, uint8_t* cancelled_out) {
    if (ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(submit_mutex_);
    if (deferred_creates_.empty()) {
        std::memset(cancelled_out, 0, ids.size());
        return;
    }
    uint64_t cancelled = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t id = ids[i];
        const auto it = (id != 0 && deferred_create_bits_.maybe_contains(id)) ? deferred_creates_.find(id)
                                                                              : deferred_creates_.end();
        if (it != deferred_creates_.end()) {
            const bool from_eviction = it->second.from_eviction;
            deferred_creates_.erase(it);
            deferred_create_bits_.erase(id);
            cancelled_out[i] = 1u;
            if (!from_eviction) {
                ++cancelled;
            }
        } else {
            cancelled_out[i] = 0u;
        }
    }
    gpu_objects_pending_.store(deferred_creates_.size(), std::memory_order_relaxed);
    if (cancelled != 0) {
        gpu_objects_never_created_.fetch_add(cancelled, std::memory_order_relaxed);
        count_work(Work::GpuObjectsNeverCreated, cancelled);
    }
}

void Device::query_deferred_creates(std::span<const uint32_t> ids, uint8_t* pending_out) const {
    if (ids.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(submit_mutex_);
    if (deferred_creates_.empty()) {
        std::memset(pending_out, 0, ids.size());
        return;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t id = ids[i];
        pending_out[i] = (id != 0 && deferred_create_bits_.maybe_contains(id) && deferred_creates_.count(id) != 0) ? 1u : 0u;
    }
}

bool Device::release_deferred(uint32_t id) { return cancel_deferred_create(id); }

bool Device::gpu_object_pending(uint32_t id) const {
    std::lock_guard<std::mutex> lock(submit_mutex_);
    return id != 0 && deferred_create_bits_.maybe_contains(id) && deferred_creates_.count(id) != 0;
}

gpu::StorageTextureCensus Device::storage_texture_census() const {
    std::vector<gpu::CensusTexture> all;
    bridge_->for_each_texture([&](uint32_t id, const bridge::TextureInfo& info) {
        if (info.swapchain) return;
        const DxgiFormatLayout l = dxgi_format_layout(static_cast<uint32_t>(info.format));
        if (!l.known || l.block_bytes == 0) return;
        const bool is3d = info.dimension == GpuTextureDimension::Dim3D;
        gpu::CensusTexture t;
        t.id = id;
        t.va = info.gpu_va < kFakeGpuVaBase ? info.gpu_va : 0;
        t.bytes = texture_chain_bytes(info.width, info.height, is3d ? info.depth_or_array_size : 1u,
                                      info.mip_levels, l.block_width, l.block_height, l.block_bytes, 0u,
                                      is3d ? 1u : info.depth_or_array_size) *
                  std::max<uint32_t>(info.sample_count, 1u);
        t.format = static_cast<uint32_t>(info.created_format);
        t.dxgi_format = static_cast<uint32_t>(info.format);
        t.width = info.width;
        t.height = info.height;
        t.depth = info.depth_or_array_size;
        t.mips = info.mip_levels;
        t.dimension = static_cast<uint8_t>(info.dimension);
        t.storage = info.storage;
        t.render_target = info.render_target;
        t.depth_stencil = info.depth_stencil;
        t.address_texture = info.sampled_only;
        all.push_back(t);
    });
    // The bridge's storage intermediates: shape of their source, in their own format.
    std::unordered_map<uint32_t, size_t> by_id;
    for (size_t i = 0; i < all.size(); ++i) by_id.emplace(all[i].id, i);
    bridge_->for_each_intermediate([&](uint32_t source, uint8_t format, uint8_t plane, uint32_t id, uint32_t mips,
                                       uint32_t idle_samples) {
        const auto it = by_id.find(source);
        const uint32_t bits = gpu::census_format_bits(pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(format)));
        if (it == by_id.end() || bits == 0 || bits % 8 != 0) {
            gpu::CensusTexture t;  // source gone (or a format the census cannot size): counted, no bytes
            t.id = id;
            t.storage = t.intermediate = true;
            t.format = format;
            t.idle_samples = idle_samples;
            all.push_back(t);
            return;
        }
        const gpu::CensusTexture& src = all[it->second];
        const bool is3d = src.dimension == static_cast<uint8_t>(GpuTextureDimension::Dim3D);
        auto chain = [&](uint32_t from) {
            return texture_chain_bytes(src.width, src.height, is3d ? src.depth : 1u, src.mips, 1u, 1u, bits / 8u,
                                       from, is3d ? 1u : src.depth);
        };
        gpu::CensusTexture t = src;
        t.id = id;
        t.va = 0;
        t.format = format;
        t.storage = t.intermediate = true;
        t.render_target = t.depth_stencil = t.address_texture = false;
        t.depth_twin = plane != 0 || src.depth_stencil;
        t.source = source;
        t.idle_samples = idle_samples;
        t.bytes = chain(0);
        for (uint32_t m = 0; m < src.mips && m < 32; ++m) {
            if (mips >> m & 1u) t.used_bytes += chain(m) - chain(m + 1);
        }
        all.push_back(t);
    });
    {
        std::lock_guard<std::mutex> lock(submit_mutex_);
        all.erase(std::remove_if(all.begin(), all.end(),
                                 [&](const gpu::CensusTexture& t) {
                                     return deferred_create_bits_.maybe_contains(t.id) &&
                                            deferred_creates_.count(t.id) != 0;
                                 }),
                  all.end());
    }
    bridge_->age_intermediates();
    return gpu::build_storage_census(std::move(all));
}

namespace {

// Fullscreen triangle sampling the presented texture (uv (0,0) = top left).
constexpr std::string_view kPresentBlitVs = R"(struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  var o: VsOut;
  o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = vec2<f32>(x, y);
  return o;
}
)";
constexpr std::string_view kPresentBlitFs = R"(@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  return textureSampleLevel(src, smp, uv, 0.0);
}
)";

// Canvas view format for a presented texture format (0: not blittable: not a filterable colour
// format). The canvas takes rgba8unorm, bgra8unorm or rgba16float, -srgb as a view format.
uint8_t present_canvas_format(pso::WgpuTextureFormat f) {
    using F = pso::WgpuTextureFormat;
    switch (f) {
    case F::Rgba8Unorm:
    case F::Rgba8UnormSrgb:
    case F::Bgra8Unorm:
    case F::Bgra8UnormSrgb:
    case F::Rgba16Float:
        return static_cast<uint8_t>(f);
    case F::Rgb10a2Unorm:
    case F::Rg11b10Ufloat:
        return static_cast<uint8_t>(F::Rgba8Unorm);
    default:
        return 0;
    }
}

}  // namespace

uint32_t emit_present_plane_blit(PresentBlitCache& b, std::span<const PresentPlaneSource> planes,
                                 const std::function<uint32_t()>& allocate_id, CommandEncoder& enc,
                                 std::vector<PresentPlaneDraw>* draws_out) {
    // Drawable planes, bottom (plane 0) first in Xbox GDK PresentX Z-order; the bottom valid plane
    // picks the canvas format and upper planes (planes[1..]) blend premultiplied alpha over it.
    std::vector<const PresentPlaneSource*> order;
    uint8_t canvas_format = 0;
    for (size_t i = 0; i < planes.size(); ++i) {
        const PresentPlaneSource& p = planes[i];
        const uint8_t format = p.texture_id != 0 ? present_canvas_format(p.format) : 0;
        if (format == 0) {
            continue;
        }
        if (order.empty()) {
            canvas_format = format;
        }
        order.push_back(&p);
    }
    if (order.empty()) {
        return 0;
    }
    const bool canvas_is_srgb = bridge::is_srgb_format(static_cast<pso::WgpuTextureFormat>(canvas_format));
    if (b.vs == 0) {
        b.vs = allocate_id();
        b.fs = allocate_id();
        enc.create_shader_module(b.vs, GpuShaderStage::Vertex, kPresentBlitVs);
        enc.create_shader_module(b.fs, GpuShaderStage::Fragment, kPresentBlitFs);
        GpuBindGroupLayoutEntry entries[2] = {};
        entries[0].binding = 0;
        entries[0].visibility = GpuShaderStageBits::Fragment;
        entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        entries[0].binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
        entries[0].view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        entries[1].binding = 1;
        entries[1].visibility = GpuShaderStageBits::Fragment;
        entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Sampler);
        entries[1].binding_type = static_cast<uint8_t>(GpuSamplerBindingType::Filtering);
        b.group_layout = allocate_id();
        GpuCreateBindGroupLayoutPayload layout{};
        layout.id = b.group_layout;
        layout.entry_count = 2;
        enc.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
        b.pipeline_layout = allocate_id();
        GpuCreatePipelineLayoutPayload pl{};
        pl.id = b.pipeline_layout;
        pl.bind_group_layout_count = 1;
        enc.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &b.group_layout, sizeof(uint32_t));
        b.sampler = allocate_id();
        GpuCreateSampler2Payload s{};
        s.id = b.sampler;
        s.mag_filter = static_cast<uint8_t>(GpuFilterMode::Linear);
        s.min_filter = static_cast<uint8_t>(GpuFilterMode::Linear);
        s.mipmap_filter = static_cast<uint8_t>(GpuFilterMode::Nearest);
        s.max_anisotropy = 1;
        s.lod_max_clamp = 32.0f;
        enc.emit_packet(GpuOpcode::CreateSampler2, &s, sizeof(s));
    }
    auto pipeline_for = [&](bool blended) {
        uint32_t& pipeline = b.pipelines[uint32_t{canvas_format} << 1 | (blended ? 1u : 0u)];
        if (pipeline == 0) {
            pipeline = allocate_id();
            GpuCreateRenderPipeline2Payload p{};
            p.id = pipeline;
            p.vs_module_id = b.vs;
            p.fs_module_id = b.fs;
            p.pipeline_layout_id = b.pipeline_layout;
            p.key.color_target_count = 1;
            GpuColorTargetKey& t = p.key.color_targets[0];
            t.format = canvas_format;
            // The swapchain pass clears to (0, 0, 0, 1). For the opaque bottom plane (k == 0,
            // !blended), write RGB only (0x7) so canvas alpha stays 1.0 even when planes[0] has
            // alpha == 0 (e.g. cleared menu background or 3D scene); blended overlays (k > 0) write
            // RGBA with (One, OneMinusSrcAlpha), which preserves dst alpha == 1.0.
            t.write_mask = blended ? 0xF : 0x7;
            if (blended) {  // premultiplied alpha over the planes below
                t.blend_enabled = 1;
                t.color = {static_cast<uint8_t>(pso::WgpuBlendOperation::Add),
                           static_cast<uint8_t>(pso::WgpuBlendFactor::One),
                           static_cast<uint8_t>(pso::WgpuBlendFactor::OneMinusSrcAlpha), 0};
                t.alpha = t.color;
            }
            p.key.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
            p.key.multisample.count = 1;
            p.key.multisample.mask = 0xFFFFFFFFu;
            enc.emit_packet(GpuOpcode::CreateRenderPipeline2, &p, sizeof(p));
        }
        return pipeline;
    };
    auto view_format_for = [&](pso::WgpuTextureFormat plane_fmt) -> uint8_t {
        // Match each plane's sampled view sRGB-ness to the canvas format so mixing UNORM and sRGB
        // planes never double-encodes (washed out) or decodes without re-encoding (darkened).
        if (const pso::WgpuTextureFormat sibling = pso::srgb_sibling(plane_fmt);
            sibling != pso::WgpuTextureFormat::Undefined && bridge::is_srgb_format(plane_fmt) != canvas_is_srgb) {
            return static_cast<uint8_t>(sibling);
        }
        return 0;
    };
    auto group_for = [&](const PresentPlaneSource& plane, uint8_t view_format) {
        // Keyed by texture and view format, but only reused while the texture keeps the size and
        // format it had when the group was made: a host texture re-created under the same id at
        // another size / format gets a fresh view.
        PresentBlitCache::Group& g = b.groups[(uint64_t{plane.texture_id} << 8) | view_format];
        if (g.id != 0 && g.width == plane.width && g.height == plane.height && g.format == plane.format) {
            return g.id;
        }
        if (g.id != 0) {
            b.retired.push_back(g.id);
        }
        g.id = allocate_id();
        g.texture_id = plane.texture_id;
        g.width = plane.width;
        g.height = plane.height;
        g.format = plane.format;
        GpuBindGroupEntry2 e[2] = {};
        e[0].binding = 0;
        e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
        e[0].resource_id = plane.texture_id;
        e[0].view.format = view_format;
        e[0].view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        e[0].view.mip_level_count = 1;
        e[0].view.array_layer_count = 1;
        e[1].binding = 1;
        e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Sampler);
        e[1].resource_id = b.sampler;
        GpuCreateBindGroup2Payload cg{};
        cg.id = g.id;
        cg.layout_id = b.group_layout;
        cg.entry_count = 2;
        enc.emit_packet(GpuOpcode::CreateBindGroup2, &cg, sizeof(cg), e, sizeof(e));
        return g.id;
    };
    std::vector<std::pair<uint32_t, uint32_t>> draws;  // (pipeline, bind group), bottom first
    for (size_t k = 0; k < order.size(); ++k) {
        const PresentPlaneSource& plane = *order[k];
        const uint8_t view_format = view_format_for(plane.format);
        const uint32_t pipeline = pipeline_for(k > 0);
        const uint32_t group = group_for(plane, view_format);
        draws.emplace_back(pipeline, group);
        if (draws_out != nullptr) {
            draws_out->push_back({plane.texture_id, plane.width, plane.height, plane.format, view_format, group, k > 0});
        }
    }
    GpuBeginRenderPassPayload pass{};
    pass.color_count = 1;
    pass.color[0].texture_id = kGpuSwapchainTextureId;
    pass.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    pass.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    pass.color[0].view.format = canvas_format;
    pass.color[0].view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    pass.color[0].view.mip_level_count = 1;
    pass.color[0].view.array_layer_count = 1;
    pass.color[0].clear_value[3] = 1.0f;
    enc.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
    for (const auto& [pipeline, group] : draws) {
        enc.set_pipeline(pipeline);
        GpuSetBindGroup2Payload set{};
        set.group_index = 0;
        set.bind_group_id = group;
        enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
        enc.draw(3);
    }
    enc.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
    return static_cast<uint32_t>(order.size());
}

uint32_t Device::emit_present_planes(std::span<const uint32_t> plane_textures, CommandEncoder& enc) {
    std::vector<PresentPlaneSource> sources(plane_textures.size());
    for (size_t i = 0; i < plane_textures.size(); ++i) {
        const uint32_t id = plane_textures[i];
        bridge::TextureInfo info;
        if (id == 0 || !bridge_->texture_info(id, &info) || info.swapchain ||
            info.dimension != GpuTextureDimension::Dim2D || info.sample_count != 1) {
            continue;  // none, gone, already the canvas (set_back_buffer), or not a plain 2D texture
        }
        PresentPlaneSource& s = sources[i];
        s.texture_id = id;
        s.format = info.created_format != pso::WgpuTextureFormat::Undefined
                       ? info.created_format
                       : pso::map_texture_format(info.format, pso::FormatUsage::RenderTarget, bridge_->options().features)
                             .format;
        // Host size (a capped texture lacks its top levels: level 0 is guest level host_mip_offset).
        s.width = std::max(1u, info.width >> info.host_mip_offset);
        s.height = std::max(1u, info.height >> info.host_mip_offset);
    }
    PresentBlitCache& b = present_blit_;
    std::vector<PresentPlaneDraw> drawn;
    const uint32_t count =
        emit_present_plane_blit(b, sources, [this] { return allocate_id(); }, enc, &drawn);
    // Bind groups of textures that are gone (and groups replaced above) are destroyed once the
    // frames that used them are retired; checked only when the cache grows past the usual planes.
    if (b.groups.size() > 16) {
        for (auto it = b.groups.begin(); it != b.groups.end();) {
            bridge::TextureInfo info;
            if (!bridge_->texture_info(it->second.texture_id, &info)) {
                b.retired.push_back(it->second.id);
                it = b.groups.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const uint32_t id : b.retired) {
        bridge_->defer_destroy_resource(id);
    }
    if (!b.retired.empty()) {
        bridge_->bind_group_budget().record_copy_destroyed(b.retired.size());
    }
    b.retired.clear();
    // Each distinct composition (plane textures, sizes, formats, views, blend, bind groups) is logged
    // once (alternating back buffers repeat theirs), so a black canvas can be traced to what the blit
    // draws sampled.
    std::string layout;
    for (const PresentPlaneDraw& d : drawn) {
        layout += " [tex " + std::to_string(d.texture_id) + " " + std::to_string(d.width) + "x" +
                  std::to_string(d.height) + " " + pso::texture_format_name(d.format) + " view " +
                  (d.view_format != 0 ? pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(d.view_format))
                                      : "own") +
                  (d.blended ? " blended" : " opaque") + " group " + std::to_string(d.bind_group) + "]";
    }
    if (b.logged_layouts.size() < 256 && b.logged_layouts.insert(layout).second) {
        os::log("d3d12_xs: present " + std::to_string(presents_.load(std::memory_order_relaxed) + 1) + ": " +
                std::to_string(count) + " of " + std::to_string(plane_textures.size()) +
                " plane(s) composited, bottom first:" + (layout.empty() ? std::string(" none") : layout));
    }
    return count;
}

bool Device::emit_msaa_resolve(uint32_t dst_texture_id, uint32_t dst_mip, uint32_t dst_layer,
                               uint32_t src_texture_id, uint32_t src_layer, uint32_t resolve_dxgi_format,
                               CommandEncoder& enc, bool dst_attachable) {
    const MsaaResolveCallbacks cb{
        [this]() { return allocate_id(); },
        [this](const CommandEncoder& setup) { submit(setup); },
    };
    return emit_msaa_resolve_impl(msaa_resolve_, resolve_mutex_, *bridge_, cb, dst_texture_id, dst_mip, dst_layer,
                                  src_texture_id, src_layer, resolve_dxgi_format, dst_attachable, enc);
}

uint32_t Device::present(std::span<const uint32_t> plane_textures) {
    if (dump_ && dump_presents_.fetch_add(1) % 60 == 59) {
        dump_->write_manifest();
    }
    MaterializedIds materialized;
    uint32_t drawn = 0u;
    const auto reuse_store = ro_pack_reuse::read_store(bridge_.get());  // before submit_mutex_ (#2419)
    {
        std::lock_guard<std::mutex> lock(submit_mutex_);
        SubmitLockGuard submit_held(submit_lock_held_);
        CommandEncoder enc;
        drawn = plane_textures.empty() ? 0u : emit_present_planes(plane_textures, enc);
        enc.present();
        CommandEncoder begin;
        if (!frame_open_) {
            begin.begin_frame();
        }
        write_sink_locked(begin.data(), begin.size());
        emit_next_submission_locked(&materialized);
        emit_locked(enc.data(), enc.size(), &materialized);
        frame_open_ = false;
        const uint64_t presented = presents_.fetch_add(1, std::memory_order_relaxed) + 1;
        va_watch::set_frame(presented);
        ring_bytes::on_present(presented);
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch());
        if (std::string line = ring_bytes_window_.on_present(presented, static_cast<uint64_t>(now_ms.count()),
                                                             ring_op_bytes_);
            !line.empty()) {
            os::log(line);
            if (options_.enable_ring_packet_stats) {
                os::log(ring_packets_window_.report(presented, ring_packets_.totals()));
            }
            ro_pack_reuse::log_windows(ro_reuse_, presented, bridge_ ? &reuse_store : nullptr);
        }
        if (std::string line = reloc_home_stats::window_line(presented, static_cast<uint64_t>(now_ms.count()));
            !line.empty()) {
            os::log(line);
        }
        ring_span_guard_.end_span();
        const RingSpanStats& rs = ring_span_guard_.stats();
        if ((rs.splits != 0 && ring_span_logged_splits_ == 0) ||
            (presented % 1800 == 0 && rs.splits != ring_span_logged_splits_)) {
            ring_span_logged_splits_ = rs.splits;
            os::log("d3d12_xs: root-constant ring at present " + std::to_string(presented) + ": " +
                    std::to_string(rs.splits) + " span splits (ring reuse inside a span avoided) over " +
                    std::to_string(rs.spans) + " spans, " + std::to_string(rs.straddling_lists) +
                    " lists wrapping it themselves, at most " + std::to_string(rs.max_span_laps) +
                    " laps one span would have mixed");
        }
    }
    if (!materialized.empty()) {
        (void)reclaim_texture_budget_after_materialize(materialized, /*flush_now=*/true);
    }
    return drawn;
}

DeviceStats Device::stats() const {
    DeviceStats s;
    s.queues = queues.load();
    s.command_allocators = allocators.load();
    s.descriptor_heaps = descriptor_heaps.load();
    s.root_signatures = root_signatures.load();
    s.fences = fences.load();
    s.presents = presents_.load(std::memory_order_relaxed);
    s.submissions = submissions_.load(std::memory_order_relaxed);
    // Wave 7H (#2419): 100% lock-free atomic reads — never acquires submit_mutex_ or sleeps
    // waiting on an in-flight submission.
    s.gpu_objects_pending = gpu_objects_pending_.load(std::memory_order_relaxed);
    s.gpu_objects_created_on_use = gpu_objects_created_on_use_.load(std::memory_order_relaxed);
    s.gpu_objects_never_created = gpu_objects_never_created_.load(std::memory_order_relaxed);
    s.submit_lock_busy = submit_lock_held_.load(std::memory_order_acquire);
    s.bad_arguments = bad_arguments_.load();
    s.resources = resources.load();
    s.heaps = memory_heaps.load();
    s.pipeline_states = pipeline_states.load();
    s.command_lists = command_lists.load();
    s.upload_bytes = upload_bytes_.load();
    s.textures_uploaded = textures_uploaded_.load();
    s.skipped_draws = skipped_draws_.load();
    s.unsupported_copies = unsupported_copies_.load();
    s.shadow_bytes = shadow_bytes_.load();
    s.shadow_resident_bytes = shadow_resident_bytes_.load();
    s.shadow_compared_bytes = shadow_compared_bytes_.load();
    for (size_t i = 0; i < kGuestResKindCount; ++i) {
        s.resource_kinds[i].count = res_kind_count_[i].load();
        s.resource_kinds[i].bytes = res_kind_bytes_[i].load();
    }
    return s;
}

void Device::note_bad_argument(const std::string& message) {
    bad_arguments_.fetch_add(1, std::memory_order_relaxed);  // exact, whatever is logged
    const std::string line = "d3d12_xs: " + message;
    LogRateLimiter::Decision decision;
    {
        std::lock_guard<std::mutex> lock(diag_mutex_);
        decision = bad_arg_log_.note(message);
        if (diags_.size() < kMaxDiagnostics) {
            diags_.push_back(line);
        }
    }
    if (decision.log) {
        os::log(decision.count > LogRateLimiter::kFirst
                    ? line + " (occurrence " + std::to_string(decision.count) + " of this reason)"
                    : line);
    }
}

std::vector<std::string> Device::diagnostics() const {
    std::lock_guard<std::mutex> lock(diag_mutex_);
    return diags_;
}

com::Ref<Device> device_ref(Device* device) {
    return com::Ref<Device>::share(device);
}

HResult Device::create_queue(const GuestCommandQueueDesc* desc, const Guid& riid, OutPtr out) {
    if (desc == nullptr) {
        note_bad_argument("CreateCommandQueue: unreadable descriptor");
        return kEInvalidArg;
    }
    // DIRECT 0, COMPUTE 2, COPY 3 (BUNDLE 1 cannot be a queue; video queues are not supported).
    // Flags: bit 0 is DISABLE_GPU_TIMEOUT; bit 1 is an Xbox queue flag the title sets on its
    // compute queues (flags 1, 2 and 3 on three of them). Both only steer scheduling on the
    // console; queues here execute the same way whatever they say, so they are accepted.
    constexpr uint32_t kKnownQueueFlags = 0x3;
    if ((desc->Type != 0 && desc->Type != 2 && desc->Type != 3) || (desc->Flags & ~kKnownQueueFlags) != 0) {
        note_bad_argument("CreateCommandQueue: unsupported type " + std::to_string(desc->Type) + " / flags " +
                          std::to_string(desc->Flags));
        return kEInvalidArg;
    }
    auto queue = com::create_object<CommandQueue>(com::implements(kID3D12CommandQueue), device_ref(this), *desc);
    return hand_out(std::move(queue), riid, out);
}

HResult Device::CreateCommandQueue(const GuestCommandQueueDesc* desc, const Guid& riid, OutPtr out) {
    return create_queue(desc, riid, out);
}

HResult Device::CreateCommandQueueX(const GuestCommandQueueDesc* desc, const Guid& riid, OutPtr out) {
    return create_queue(desc, riid, out);
}

HResult Device::CreateCommandAllocator(uint32_t type, const Guid& riid, OutPtr out) {
    if (type > 3) {
        note_bad_argument("CreateCommandAllocator: unsupported type " + std::to_string(type));
        return kEInvalidArg;
    }
    auto allocator =
        com::create_object<CommandAllocator>(com::implements(kID3D12CommandAllocator), device_ref(this), type);
    return hand_out(std::move(allocator), riid, out);
}

HResult Device::CheckFeatureSupport(uint32_t feature, uint64_t data, uint32_t size) {
    auto fill = [&](const void* value, uint32_t expected) -> HResult {
        if (size != expected || data == 0) {
            note_bad_argument("CheckFeatureSupport(" + std::to_string(feature) + "): size " + std::to_string(size) +
                              " != " + std::to_string(expected));
            return kEInvalidArg;
        }
        return com::write_guest(data, value, expected) ? kSOk : kEInvalidArg;
    };
    auto read_u32 = [&](uint32_t offset, uint32_t* v) { return data != 0 && com::read_guest(data + offset, v, 4); };
    switch (feature) {
    case 0: {  // D3D12_OPTIONS (15 x u32)
        uint32_t o[15] = {};
        o[3] = 0;   // TiledResourcesTier: not supported
        o[4] = 3;   // ResourceBindingTier 3 (G6: unbounded ranges, full heaps)
        o[9] = 40;  // MaxGPUVirtualAddressBitsPerResource
        o[14] = 2;  // ResourceHeapTier 2
        return fill(o, sizeof(o));
    }
    case 1: {  // ARCHITECTURE { NodeIndex, TileBasedRenderer, UMA, CacheCoherentUMA }
        uint32_t node = 0;
        if (size != 16 || !read_u32(0, &node)) {
            return fill(nullptr, 16);
        }
        const uint32_t a[4] = {node, 0, 1, 1};
        return fill(a, sizeof(a));
    }
    case 2: {  // FEATURE_LEVELS { u32 Num; u64 pRequested; u32 MaxSupported }
        if (size != 24 || data == 0) {
            return fill(nullptr, 24);
        }
        uint32_t num = 0;
        uint64_t requested = 0;
        read_u32(0, &num);
        com::read_guest(data + 8, &requested, sizeof(requested));
        std::vector<uint32_t> levels;
        if (num > 64 || !read_array(requested, num, 4, &levels)) {
            note_bad_argument("CheckFeatureSupport(FEATURE_LEVELS): unreadable level list");
            return kEInvalidArg;
        }
        uint32_t best = 0;
        for (uint32_t level : levels) {
            if (level <= 0xc200u && level > best) {
                best = level;  // up to D3D_FEATURE_LEVEL_12_2
            }
        }
        return com::write_guest(data + 16, &best, 4) ? kSOk : kEInvalidArg;
    }
    case 3: {  // FORMAT_SUPPORT { Format, Support1, Support2 }
        uint32_t format = 0;
        if (size != 12 || !read_u32(0, &format)) {
            return fill(nullptr, 12);
        }
        uint32_t support1 = 0;
        const auto dxgi = static_cast<pso::DxgiFormat>(format);
        const auto sampled = pso::map_texture_format(dxgi, pso::FormatUsage::Sampled, options_.bridge.features);
        const auto rt = pso::map_texture_format(dxgi, pso::FormatUsage::RenderTarget, options_.bridge.features);
        const auto ds = pso::map_texture_format(dxgi, pso::FormatUsage::DepthStencil, options_.bridge.features);
        if (format == 0) {
            support1 = 0x1;  // BUFFER
        }
        if (sampled.supported()) {
            support1 |= 0x1 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x4000;  // textures, load, sample, mip
        }
        if (rt.supported() && pso::is_color_renderable(rt.format, options_.bridge.features)) {
            support1 |= 0x10000 | 0x200000;  // RENDER_TARGET, MULTISAMPLE_RENDERTARGET
            if (pso::is_blendable(rt.format, options_.bridge.features)) {
                support1 |= 0x20000;  // BLENDABLE
            }
        }
        if (ds.supported() && pso::has_depth_aspect(ds.format)) {
            support1 |= 0x40000;  // DEPTH_STENCIL
        }
        if (format == 57 || format == 42) {
            support1 |= 0x4;  // IA_INDEX_BUFFER
        }
        if (pso::map_vertex_format(dxgi).supported()) {
            support1 |= 0x2;  // IA_VERTEX_BUFFER
        }
        if (support1 == 0) {
            const uint32_t r[3] = {format, 0, 0};
            fill(r, sizeof(r));
            return kEFail;  // D3D12: unsupported format
        }
        const uint32_t r[3] = {format, support1, 0};
        return fill(r, sizeof(r));
    }
    case 4: {  // MULTISAMPLE_QUALITY_LEVELS { Format, SampleCount, Flags, NumQualityLevels }
        uint32_t v[4] = {};
        if (size != 16 || !read_u32(0, &v[0]) || !read_u32(4, &v[1])) {
            return fill(nullptr, 16);
        }
        read_u32(8, &v[2]);
        const auto rt = pso::map_texture_format(static_cast<pso::DxgiFormat>(v[0]), pso::FormatUsage::RenderTarget,
                                                options_.bridge.features);
        const auto ds = pso::map_texture_format(static_cast<pso::DxgiFormat>(v[0]), pso::FormatUsage::DepthStencil,
                                                options_.bridge.features);
        const bool usable = rt.supported() || ds.supported();
        v[3] = (v[1] == 1 || (v[1] == 4 && usable)) ? 1u : 0u;
        return fill(v, sizeof(v));
    }
    case 5: {  // FORMAT_INFO { Format, u8 PlaneCount }
        uint32_t format = 0;
        if (size != 8 || !read_u32(0, &format)) {
            return fill(nullptr, 8);
        }
        const DxgiFormatLayout l = dxgi_format_layout(format);
        if (!l.known && format != 0) {
            return kEInvalidArg;
        }
        uint8_t r[8] = {};
        std::memcpy(r, &format, 4);
        r[4] = static_cast<uint8_t>(format == 0 ? 1 : l.planes);
        return fill(r, sizeof(r));
    }
    case 6: {  // GPU_VIRTUAL_ADDRESS_SUPPORT
        const uint32_t r[2] = {40, 44};
        return fill(r, sizeof(r));
    }
    case 7: {  // SHADER_MODEL { HighestShaderModel } (in: requested)
        uint32_t requested = 0;
        if (size != 4 || !read_u32(0, &requested)) {
            return fill(nullptr, 4);
        }
        const uint32_t highest = std::min<uint32_t>(requested, 0x66u);
        return fill(&highest, 4);
    }
    case 12: {  // ROOT_SIGNATURE { HighestVersion } (in: requested)
        uint32_t requested = 0;
        if (size != 4 || !read_u32(0, &requested)) {
            return fill(nullptr, 4);
        }
        const uint32_t highest = std::min<uint32_t>(requested, 0x3u);
        return fill(&highest, 4);
    }
    case 27: {  // OPTIONS5 { SRVOnlyTiledResourceTier3, RenderPassesTier, RaytracingTier }
        const uint32_t o[3] = {0, 0, 0};  // no ray tracing (d3d12_xs_xbox.h)
        return fill(o, sizeof(o));
    }
    case 30: {  // OPTIONS6 { AdditionalShadingRates, PerPrimitiveVRS..., VariableShadingRateTier, ... }
        const uint32_t o[5] = {0, 0, 0, 0, 0};  // no variable-rate shading: full-rate output
        return fill(o, sizeof(o));
    }
    case 32: {  // OPTIONS7 { MeshShaderTier, SamplerFeedbackTier }
        // Mesh pipelines are implemented (compute pass plus draw, #1537/#1589): tier 1 (value 10).
        // Sampler feedback is not implemented.
        const uint32_t o[2] = {10, 0};
        return fill(o, sizeof(o));
    }
    default:
        note_unanswered_feature(feature);
        return kENotImpl;  // not implemented: never claim an unimplemented feature
    }
}

void Device::note_unanswered_feature(uint32_t feature) {
    bool first = false;
    {
        std::lock_guard<std::mutex> lock(diag_mutex_);
        first = ++unanswered_features_[feature] == 1;
    }
    if (first) {  // census: each unknown feature id is logged once
        os::log("d3d12_xs: CheckFeatureSupport(" + std::to_string(feature) + ") not implemented (E_NOTIMPL)");
    }
}

std::map<uint32_t, uint64_t> Device::unanswered_features() const {
    std::lock_guard<std::mutex> lock(diag_mutex_);
    return unanswered_features_;
}

HResult Device::CreateDescriptorHeap(const GuestDescriptorHeapDesc* desc, const Guid& riid, OutPtr out) {
    if (desc == nullptr) {
        note_bad_argument("CreateDescriptorHeap: unreadable descriptor");
        return kEInvalidArg;
    }
    if (desc->Type >= d3d::kDescriptorHeapTypeCount || desc->NumDescriptors == 0 ||
        desc->NumDescriptors > d3d::kMaxDescriptorsPerHeap || desc->Flags > 1 ||
        ((desc->Flags & 1) != 0 && desc->Type >= 2)) {
        note_bad_argument("CreateDescriptorHeap: invalid descriptor (type " + std::to_string(desc->Type) +
                          ", count " + std::to_string(desc->NumDescriptors) + ", flags " +
                          std::to_string(desc->Flags) + ")");
        return kEInvalidArg;
    }
    d3d::DescriptorHeapDesc hd;
    hd.type = static_cast<d3d::DescriptorHeapType>(desc->Type);
    hd.num_descriptors = desc->NumDescriptors;
    hd.flags = desc->Flags;
    hd.node_mask = desc->NodeMask;
    // Xbox descriptor: 16 more bytes follow the public ones, {u64 address, u64 size}. A non-zero
    // address places the heap's descriptors in title memory: the title fills `size` with exactly
    // NumDescriptors * GetDescriptorHandleIncrementSize(Type) and expects the heap's CPU start to
    // equal `address`. Anything else in those bytes is ignored (a public 16-byte descriptor).
    uint64_t placement[2] = {0, 0};
    const uint64_t desc_va = com::host_to_guest(desc);
    const uint64_t placed_size =
        static_cast<uint64_t>(desc->NumDescriptors) * d3d::descriptor_handle_increment_size(hd.type);
    if (com::read_guest(desc_va + sizeof(GuestDescriptorHeapDesc), placement, sizeof(placement)) &&
        placement[0] != 0 && placement[1] == placed_size) {
        hd.cpu_address = placement[0];
    }
    // Every other heap gets guest memory of its own: on the console a CPU descriptor handle is a
    // pointer, and the title writes through it (it keeps free lists inside unused descriptors).
    // Descriptor contents written through the API stay in the registry.
    const bool placed = hd.cpu_address != 0;
    uint64_t owned_memory = 0;
    if (!placed) {
        owned_memory = com::guest_alloc(placed_size);
        if (owned_memory == 0) {
            note_bad_argument("CreateDescriptorHeap: no guest memory for " + std::to_string(placed_size) + " bytes");
            return kEOutOfMemory;
        }
        hd.cpu_address = owned_memory;
    }
    d3d::DescriptorHeap* heap = nullptr;
    const d3d::Status status = heaps_.create_heap(hd, &heap);
    if (status != d3d::Status::Ok) {
        if (owned_memory != 0) {
            com::guest_free(owned_memory);
        }
        note_bad_argument(std::string("CreateDescriptorHeap: ") + d3d::status_name(status));
        return status == d3d::Status::TooManyHeaps ? kEOutOfMemory : kEInvalidArg;
    }
    if (placed) {
        count(xbox::Counter::PlacedDescriptorHeaps);
    }
    auto object = com::create_object<DescriptorHeap>(com::implements(kID3D12DescriptorHeap), device_ref(this),
                                                     heap, *desc);
    if (!object) {
        heaps_.destroy_heap(heap);
        if (owned_memory != 0) {
            com::guest_free(owned_memory);
        }
    } else {
        object->set_owned_memory(owned_memory);
    }
    return hand_out(std::move(object), riid, out);
}

uint32_t Device::GetDescriptorHandleIncrementSize(uint32_t type) {
    if (type >= d3d::kDescriptorHeapTypeCount) {
        return 0;
    }
    return d3d::descriptor_handle_increment_size(static_cast<d3d::DescriptorHeapType>(type));
}

HResult Device::CreateRootSignature(uint32_t, uint64_t blob, uint64_t length, const Guid& riid, OutPtr out) {
    if (blob == 0 || length == 0 || length > (64u << 20)) {
        note_bad_argument("CreateRootSignature: invalid blob " + hex(blob) + " length " + std::to_string(length));
        return kEInvalidArg;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    if (!com::read_guest(blob, bytes.data(), bytes.size())) {
        note_bad_argument("CreateRootSignature: unreadable blob " + hex(blob));
        return kEInvalidArg;
    }
    d3d::RootSignatureDesc desc;
    d3d::RootSignatureError err = d3d::parse_root_signature_blob(bytes.data(), bytes.size(), &desc);
    if (!err.ok()) {
        note_bad_argument(std::string("CreateRootSignature: blob parse failed: ") + d3d::status_name(err.status) +
                          " at byte " + std::to_string(err.byte_offset));
        return kEInvalidArg;
    }
    auto signature = std::make_unique<d3d::RootSignature>();
    err = d3d::RootSignature::build(desc, signature.get());
    if (!err.ok()) {
        note_bad_argument(std::string("CreateRootSignature: invalid root signature: ") + d3d::status_name(err.status));
        return kEInvalidArg;
    }
    {
        // The parser accepts versions 1..3 only (1.0, 1.1, 1.2).
        const uint32_t version = static_cast<uint32_t>(desc.version);
        std::lock_guard<std::mutex> lock(shader_mutex_);
        if (++root_signature_versions_[version - 1] == 1) {
            os::log("d3d12_xs: first root signature of version 1." + std::to_string(version - 1));
        }
    }
    auto object = com::create_object<RootSignature>(com::implements(kID3D12RootSignature), device_ref(this),
                                                    std::move(signature));
    return hand_out(std::move(object), riid, out);
}

void Device::store_descriptor_words(uint64_t cpu_handle) {
    d3d::ResolvedDescriptor r;
    if (heaps_.resolve_cpu(d3d::CpuDescriptorHandle{cpu_handle}, &r) != d3d::Status::Ok ||
        r.heap->desc().cpu_address == 0) {
        return;
    }
    const uint64_t address = r.heap->desc().cpu_address + uint64_t{r.index} * r.heap->increment();
    uint32_t words[bridge::kViewSlotBytes / 4] = {};
    if (r.heap->type() == d3d::DescriptorHeapType::Sampler) {
        const d3d::SamplerDescriptor* s = r.heap->sampler(r.index);
        if (s != nullptr && s->kind == d3d::DescriptorKind::Sampler) {
            bridge::sampler_words(s->desc, words);
        }
        com::write_guest(address, words, bridge::kSamplerSlotBytes);
        return;
    }
    if (r.heap->type() != d3d::DescriptorHeapType::CbvSrvUav) {
        return;  // RTV / DSV slots hold render-target state on the console, not shader words
    }
    const d3d::ViewDescriptor* v = r.heap->view(r.index);
    const bridge::WordsStatus status =
        v != nullptr ? bridge::view_words(*bridge_, *v, words) : bridge::WordsStatus::Null;
    store_descriptor_words(cpu_handle, words,
                           v != nullptr && v->kind == d3d::DescriptorKind::Cbv ? bridge::kCbvWordBytes
                                                                              : bridge::kViewSlotBytes);
    descriptor_words_[static_cast<size_t>(status)].fetch_add(1, std::memory_order_relaxed);
    const uint32_t bit = 1u << static_cast<uint32_t>(status);
    if (status != bridge::WordsStatus::Ok && status != bridge::WordsStatus::Null &&
        (descriptor_words_reported_.fetch_or(bit) & bit) == 0) {
        os::log(std::string("d3d12_xs: descriptor words: ") + bridge::words_status_name(status) +
                " (first at handle " + hex(cpu_handle) + "; zero words written)");
    }
}

void Device::store_descriptor_words(uint64_t cpu_handle, const uint32_t* words, size_t bytes) {
    d3d::ResolvedDescriptor r;
    if (heaps_.resolve_cpu(d3d::CpuDescriptorHandle{cpu_handle}, &r) != d3d::Status::Ok ||
        r.heap->desc().cpu_address == 0 || bytes > r.heap->increment()) {
        return;
    }
    com::write_guest(r.heap->desc().cpu_address + uint64_t{r.index} * r.heap->increment(), words, bytes);
}

void Device::copy_descriptor_memory(const std::vector<std::pair<uint64_t, uint32_t>>& dst_ranges,
                                    const std::vector<std::pair<uint64_t, uint32_t>>& src_ranges, uint32_t type) {
    const uint32_t inc = d3d::descriptor_handle_increment_size(static_cast<d3d::DescriptorHeapType>(type));
    if (va_watch::active() && inc != 0) {
        // Pair source and destination slots in order (both lists cover the same count).
        size_t di = 0;
        uint32_t dk = 0;
        for (const auto& [start, count] : src_ranges) {
            for (uint32_t k = 0; k < count && di < dst_ranges.size(); ++k) {
                va_watch::descriptor_copied(start + uint64_t{k} * inc, dst_ranges[di].first + uint64_t{dk} * inc);
                if (++dk == dst_ranges[di].second) {
                    ++di;
                    dk = 0;
                }
            }
        }
    }
    if (inc == 0 || (type != static_cast<uint32_t>(d3d::DescriptorHeapType::CbvSrvUav) &&
                     type != static_cast<uint32_t>(d3d::DescriptorHeapType::Sampler))) {
        return;
    }
    // Read every source slot first (the result equals "read all sources, then write all
    // destinations", as for the registry copy). A source without guest memory contributes the words
    // of its registry record.
    std::vector<uint8_t> bytes;
    for (const auto& [start, count] : src_ranges) {
        d3d::ResolvedDescriptor r;
        if (heaps_.resolve_cpu(d3d::CpuDescriptorHandle{start}, &r) != d3d::Status::Ok) {
            return;
        }
        const size_t at = bytes.size();
        bytes.resize(at + size_t{count} * inc);
        if (r.heap->desc().cpu_address != 0) {
            if (!com::read_guest(r.heap->desc().cpu_address + uint64_t{r.index} * inc, bytes.data() + at,
                                 size_t{count} * inc)) {
                return;
            }
            continue;
        }
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t words[bridge::kViewSlotBytes / 4] = {};
            if (r.heap->type() == d3d::DescriptorHeapType::Sampler) {
                const d3d::SamplerDescriptor* s = r.heap->sampler(r.index + i);
                if (s != nullptr && s->kind == d3d::DescriptorKind::Sampler) {
                    bridge::sampler_words(s->desc, words);
                }
            } else if (const d3d::ViewDescriptor* v = r.heap->view(r.index + i)) {
                bridge::view_words(*bridge_, *v, words);
            }
            std::memcpy(bytes.data() + at + size_t{i} * inc, words, inc);
        }
    }
    size_t at = 0;
    for (const auto& [start, count] : dst_ranges) {
        d3d::ResolvedDescriptor r;
        if (heaps_.resolve_cpu(d3d::CpuDescriptorHandle{start}, &r) != d3d::Status::Ok) {
            return;
        }
        const size_t n = std::min(size_t{count} * inc, bytes.size() - at);
        if (r.heap->desc().cpu_address != 0 && n != 0) {
            com::write_guest(r.heap->desc().cpu_address + uint64_t{r.index} * inc, bytes.data() + at, n);
        }
        at += n;
    }
}

// ---- Root tables read from descriptor memory (G48) ----

bool Device::MemorySlotSource::reads(const d3d::DescriptorHeap& heap) const {
    return heap.desc().cpu_address != 0 && heap.shader_visible() &&
           (heap.type() == d3d::DescriptorHeapType::CbvSrvUav || heap.type() == d3d::DescriptorHeapType::Sampler);
}

bool Device::MemorySlotSource::snapshot(const d3d::DescriptorHeap& heap, uint32_t first, uint32_t count,
                                        std::vector<uint8_t>* out) const {
    out->assign(size_t{count} * heap.increment(), 0);
    if (count == 0 || first >= heap.capacity() || count > heap.capacity() - first) {
        out->clear();
        return false;
    }
    if (!com::read_guest(heap.desc().cpu_address + uint64_t{first} * heap.increment(), out->data(), out->size())) {
        out->clear();
        return false;
    }
    return true;
}

void Device::MemorySlotSource::snapshot_batch(d3d::SlotWindowBatch* batch) const {
    thread_local std::vector<os::VirtualMemoryArena::ReadRequest> requests;
    thread_local std::vector<size_t> index;
    requests.clear();
    index.clear();
    for (size_t i = 0; i < batch->reads.size(); ++i) {
        d3d::SlotWindowBatch::Read& r = batch->reads[i];
        const d3d::DescriptorHeap& heap = *r.heap;
        // As snapshot(): an empty or out-of-range window is unreadable.
        r.ok = false;
        if (r.count == 0 || r.first >= heap.capacity() || r.count > heap.capacity() - r.first ||
            r.size != size_t{r.count} * heap.increment()) {
            continue;
        }
        os::VirtualMemoryArena::ReadRequest q;
        q.addr = heap.desc().cpu_address + uint64_t{r.first} * heap.increment();
        q.dst = batch->bytes.data() + r.offset;
        q.len = r.size;
        requests.push_back(q);
        index.push_back(i);
    }
    com::read_guest_many(requests.data(), requests.size());
    for (size_t k = 0; k < requests.size(); ++k) {
        batch->reads[index[k]].ok = requests[k].ok;
    }
}

bool Device::MemorySlotSource::buffer_va_and_size(const d3d::DescriptorHeap& heap, uint32_t index,
                                                  uint64_t* gpu_va, uint64_t* byte_size) const {
    uint32_t words[gfx10::kBufferDwords] = {};
    if (index >= heap.capacity() || heap.increment() < bridge::kCbvWordBytes) return false;
    const uint64_t off = uint64_t{index} * heap.increment();
    const uint64_t cpu_slot = heap.desc().cpu_address != 0 ? heap.desc().cpu_address + off : 0ull;
    const uint64_t gpu_slot = cpu_slot != 0 ? cpu_slot : 0ull;
    const bool ok = (cpu_slot != 0 && com::read_guest(cpu_slot, words, sizeof(words))) ||
                    read_gpu_memory(gpu_slot, words, sizeof(words));
    return ok && cbv_slot_read::decode_smem_buffer_va_and_size(words, gpu_va, byte_size);
}

bool Device::MemorySlotSource::read_gpu_memory(uint64_t gpu_address, void* out, size_t bytes) const {
    if (gpu_address == 0) return false;
    const uint64_t cpu_va = device_.cpu_address_for_gpu(gpu_address);
    if (os::xmem_windows::has_gpu_page_mappings_in_range(gpu_address, bytes))
        return streamed_residency::read_gpu_window_best_effort(gpu_address, cpu_va, static_cast<uint8_t*>(out), bytes);
    return (cpu_va != 0 && com::read_guest(cpu_va, out, bytes)) || (cpu_va != gpu_address && com::read_guest(gpu_address, out, bytes));
}
void Device::MemorySlotSource::note(uint32_t kind, uint32_t status, uint64_t address) const {
    device_.slot_reads_[kind][status].fetch_add(1, std::memory_order_relaxed);
    if (status == static_cast<uint32_t>(bridge::DecodeStatus::Ok)) return;
    const uint32_t bit = 1u << (kind * 7 + status);
    if ((device_.slot_reads_reported_.fetch_or(bit) & bit) == 0) {
        static constexpr const char* kKinds[4] = {"CBV", "SRV", "UAV", "sampler"};
        os::log(std::string("d3d12_xs: root table ") + kKinds[kind] + " slot at " + hex(address) + " read from descriptor memory: " + bridge::decode_status_name(static_cast<bridge::DecodeStatus>(status)) + " (bound as null; first of its kind)");
    }
}
namespace {
uint32_t linear_tsharp_pitch(const gfx10::ImageResource& img, uint32_t fmt, uint32_t w) noexcept {
    if (img.sw_mode != 0u || (img.type != gfx10::ImageType::Tex1D && img.type != gfx10::ImageType::Tex2D) || img.depth <= 1u) return 0u;
    const DxgiFormatLayout pl = dxgi_format_layout(fmt);
    if (!pl.known || pl.block_width == 0u || pl.block_bytes == 0u) return 0u;
    const uint64_t pb = uint64_t{(gfx10::image_linear_pitch_texels(img) + pl.block_width - 1u) / pl.block_width} * pl.block_bytes;
    const uint64_t tb = uint64_t{(w + pl.block_width - 1u) / pl.block_width} * pl.block_bytes;
    return (pb >= tb && pb <= uint64_t{0xFFFFFFFFu}) ? static_cast<uint32_t>(pb) : 0u;
}
void sync_linear_tsharp_pitch(Device& dev, const uint32_t words[bridge::kViewSlotBytes / 4], const d3d::ViewDescriptor& v, d3d::DescriptorRangeType range) {
    if (range == d3d::DescriptorRangeType::Cbv || v.resource_id == 0u || v.dimension == d3d::ViewDimension::Buffer ||
        ((words[3] >> 20) & 0x1Fu) != 0u || (words[4] & 0x3FFFu) == 0u || gfx10::classify_slot(words) != gfx10::SlotContent::Image) return;
    const gfx10::ImageResource img = gfx10::decode_image(words);
    if (const uint32_t pb = linear_tsharp_pitch(img, v.format != 0u ? v.format : gfx10::dxgi_format(img.format, img.dst_sel), img.width); pb != 0u)
        dev.set_tracked_texture_row_pitch(v.resource_id, pb);
}
}  // namespace
d3d::ViewDescriptor Device::MemorySlotSource::view_existing(const d3d::DescriptorHeap& heap, uint32_t index, d3d::DescriptorRangeType range) const {
    uint32_t words[bridge::kViewSlotBytes / 4] = {}; d3d::ViewDescriptor v;
    if (heap.increment() >= bridge::kViewSlotBytes && com::read_guest(heap.desc().cpu_address + uint64_t{index} * heap.increment(), words, bridge::kViewSlotBytes) &&
        bridge::decode_view_words(*device_.bridge_, words, range, &v) == bridge::DecodeStatus::Ok) sync_linear_tsharp_pitch(device_, words, v, range);
    return v;
}

d3d::ViewDescriptor Device::MemorySlotSource::view(const d3d::DescriptorHeap& heap, uint32_t index,
                                                   d3d::DescriptorRangeType range) const {
    uint32_t words[bridge::kViewSlotBytes / 4] = {};
    const uint64_t address = heap.desc().cpu_address + uint64_t{index} * heap.increment();
    d3d::ViewDescriptor v;
    bridge::DecodeStatus status = bridge::DecodeStatus::NotDescriptor;
    if (heap.increment() >= bridge::kViewSlotBytes && com::read_guest(address, words, bridge::kViewSlotBytes)) {
        status = bridge::decode_view_words(*device_.bridge_, words, range, &v);
        if (status == bridge::DecodeStatus::Ok) sync_linear_tsharp_pitch(device_, words, v, range);
        if (range != d3d::DescriptorRangeType::Cbv && gfx10::classify_slot(words) == gfx10::SlotContent::Buffer &&
            (status == bridge::DecodeStatus::UnresolvedAddress ||
             (status == bridge::DecodeStatus::Ok && v.dimension == d3d::ViewDimension::Buffer &&
              (v.first_element_or_address % bridge::kUniformOffsetAlignment) != 0))) {
            const gfx10::BufferResource b = gfx10::decode_buffer(words);
            if (b.base != 0) {
                const uint64_t raw_bytes = (b.stride != 0 && b.oob_select != gfx10::Oob::Complete)
                                               ? uint64_t{b.num_records} * uint64_t{b.stride}
                                               : uint64_t{b.num_records};
                uint64_t byte_size = raw_bytes != 0 ? raw_bytes : (uint64_t{64u} << 10);
                if (status == bridge::DecodeStatus::Ok && v.num_elements_or_size != 0) byte_size = v.num_elements_or_size;
                byte_size = std::clamp<uint64_t>(byte_size, uint64_t{4u}, uint64_t{16u} << 20);
                const bool require_zero_offset = b.stride != 0 && (uint64_t{256u} % b.stride != 0);
                uint32_t reloc_id = 0; uint64_t reloc_offset = 0;
                if (device_.relocate_storage_buffer(b.base, byte_size, &reloc_id, &reloc_offset, require_zero_offset)) {
                    if (writer_trace::global().enabled()) writer_trace::global().note_relocation(reloc_id, reloc_offset, b.base, byte_size);
                    v = d3d::ViewDescriptor{};
                    v.kind = range == d3d::DescriptorRangeType::Uav ? d3d::DescriptorKind::Uav : d3d::DescriptorKind::Srv;
                    v.dimension = static_cast<uint8_t>(d3d::ViewDimension::Buffer);
                    v.resource_id = reloc_id;
                    v.structure_byte_stride = 1; v.hw_vsharp_stride = sbuf_stride::encode_hw_vsharp_stride(b.stride);
                    v.first_element_or_address = reloc_offset;
                    v.num_elements_or_size = static_cast<uint32_t>(std::min<uint64_t>(byte_size, uint64_t{0xFFFFFFFFu}));
                    status = bridge::DecodeStatus::Ok;
                }
            }
        } else if (status == bridge::DecodeStatus::UnknownTexture && range != d3d::DescriptorRangeType::Cbv &&
                   gfx10::classify_slot(words) == gfx10::SlotContent::Image) {
            const gfx10::ImageResource img = gfx10::decode_image(words);
            const bool is_msaa = img.type == gfx10::ImageType::Tex2DMsaa || img.type == gfx10::ImageType::Tex2DMsaaArray;
            if (!is_msaa && img.base != 0) {
                const bool is_1d = img.type == gfx10::ImageType::Tex1D || img.type == gfx10::ImageType::Tex1DArray;
                const bool is_plain_1d_2d = img.type == gfx10::ImageType::Tex1D || img.type == gfx10::ImageType::Tex2D;
                const GpuTextureDimension dim = is_1d ? GpuTextureDimension::Dim1D
                                                      : (img.type == gfx10::ImageType::Tex3D ? GpuTextureDimension::Dim3D : GpuTextureDimension::Dim2D);
                uint32_t width = img.width, height = img.height;
                uint32_t min_depth = is_plain_1d_2d ? 1u : std::max<uint32_t>(1u, img.depth);
                if (img.type == gfx10::ImageType::Cube) {
                    const uint32_t raw_slices = img.depth > img.base_array ? (img.depth - img.base_array) : 6u;
                    min_depth = img.base_array + ((std::max<uint32_t>(6u, raw_slices) + 5u) / 6u) * 6u;
                } else if (img.type == gfx10::ImageType::Tex2DArray || img.type == gfx10::ImageType::Tex1DArray) {
                    min_depth = std::max<uint32_t>(min_depth, img.base_array + 1u);
                }
                uint32_t depth = min_depth, mip_levels = std::max<uint32_t>(img.max_mip, img.last_level) + 1u;
                uint32_t d3d12_layout = (img.sw_mode == 0u) ? 1u : (0x100u | img.sw_mode);
                uint32_t dxgi_format = gfx10::dxgi_format(img.format, img.dst_sel);
                xbox::AddressTextureViewInfo view_info{};
                if (xbox::lookup_address_texture_view(img.base, &view_info)) {
                    if (view_info.dxgi_format != 0) dxgi_format = view_info.dxgi_format;
                    if (view_info.d3d12_layout != 0) d3d12_layout = view_info.d3d12_layout;
                    if (view_info.width != 0) width = view_info.width;
                    if (view_info.height != 0) height = view_info.height;
                    if (view_info.depth != 0 && !is_plain_1d_2d) depth = std::max<uint32_t>(min_depth, view_info.depth);
                    if (view_info.mip_levels != 0) mip_levels = std::max<uint32_t>(mip_levels, view_info.mip_levels);
                }
                const uint32_t explicit_pitch = linear_tsharp_pitch(img, dxgi_format, width);
                if (dxgi_format != 0 &&
                    device_.ensure_address_texture(img.base, dxgi_format, width, height, depth, mip_levels, d3d12_layout,
                                                   dim, range == d3d::DescriptorRangeType::Uav, false, explicit_pitch) != 0) {
                    status = bridge::decode_view_words(*device_.bridge_, words, range, &v);
                    if (status == bridge::DecodeStatus::Ok && explicit_pitch != 0u) device_.set_tracked_texture_row_pitch(v.resource_id, explicit_pitch);
                }
            }
        }
        // Relocate unresolved CBV V# (GPU-visible camera/view constants) into a uniform home.
        if (range == d3d::DescriptorRangeType::Cbv && status == bridge::DecodeStatus::UnresolvedAddress &&
            v.first_element_or_address != 0) {
            count_work(Work::CbvSlotsUnresolved);
            const uint64_t size = std::clamp<uint64_t>(v.num_elements_or_size != 0 ? v.num_elements_or_size : bridge::kMaxUniformBindingSize, 16u, bridge::kMaxUniformBindingSize);
            uint32_t home_id = 0; uint64_t home_offset = 0;
            if (device_.relocate_uniform(v.first_element_or_address, size, 0, &home_id, &home_offset)) {
                v.resource_id = home_id; v.counter_offset_in_bytes = home_offset;
                v.num_elements_or_size = static_cast<uint32_t>(size); status = bridge::DecodeStatus::Ok;
                count_work(Work::CbvSlotsRelocated);
            }
        } else if (range == d3d::DescriptorRangeType::Cbv &&
                   (status == bridge::DecodeStatus::NotDescriptor || status == bridge::DecodeStatus::KindMismatch) &&
                   (words[0] != 0 || words[1] != 0 || words[2] != 0 || words[3] != 0)) {
            // #2419: inline non-V# descriptor-table words (e.g. RT TLAS GPU VA loaded via SMEM):
            // bind the raw descriptor-slot bytes as a uniform instead of null.
            uint32_t home_id = 0;
            uint64_t home_offset = 0;
            if (device_.relocate_uniform(address, bridge::kViewSlotBytes, 0, &home_id, &home_offset)) {
                v = d3d::ViewDescriptor{};
                v.kind = d3d::DescriptorKind::Cbv;
                v.dimension = static_cast<uint8_t>(d3d::ViewDimension::Buffer);
                v.resource_id = home_id;
                v.counter_offset_in_bytes = home_offset;
                v.num_elements_or_size = bridge::kViewSlotBytes;
                status = bridge::DecodeStatus::Ok;
                count_work(Work::CbvSlotsRelocated);
            }
        } else if (range == d3d::DescriptorRangeType::Srv &&
                   (status == bridge::DecodeStatus::NotDescriptor || status == bridge::DecodeStatus::KindMismatch) &&
                   rt_tlas_descriptor::is_bvh_descriptor_words(words)) {
            uint32_t home_id = 0;
            uint64_t home_offset = 0;
            if (device_.relocate_storage_buffer(address, bridge::kViewSlotBytes, &home_id, &home_offset)) {
                rt_tlas_descriptor::fill_relocated_srv_view(home_id, home_offset, bridge::kViewSlotBytes, &v);
                status = bridge::DecodeStatus::Ok;
                count_work(Work::CbvSlotsRelocated);
            }
        }
    } else {
        v.kind = range == d3d::DescriptorRangeType::Cbv ? d3d::DescriptorKind::Cbv
                                                        : (range == d3d::DescriptorRangeType::Uav ? d3d::DescriptorKind::Uav
                                                                                                   : d3d::DescriptorKind::Srv);
    }
    if (status != bridge::DecodeStatus::NotDescriptor && va_watch::active()) {
        // After the decode: the event names the resource the slot resolved to (aliased placed
        // buffers share an address, so the id tells which one a dispatch reads or writes).
        static constexpr const char* kRange[4] = {"SRV", "UAV", "CBV", "sampler"};
        const char* what = kRange[static_cast<uint32_t>(range) & 3u];
        const std::string resolved = status == bridge::DecodeStatus::Ok && v.resource_id != 0
                                         ? ", res " + std::to_string(v.resource_id) + " +" + std::to_string(v.first_element_or_address)
                                         : std::string(", ") + bridge::decode_status_name(status);
        const gfx10::SlotContent content = gfx10::classify_slot(words);
        if (content == gfx10::SlotContent::Image) {
            const gfx10::ImageResource img = gfx10::decode_image(words);
            va_watch::touch("table slot (image)", img.base, 1,
                            std::string(what) + " slot at " + hex(address) + ", " + std::to_string(img.width) + "x" +
                                std::to_string(img.height) + resolved);
        } else if (content == gfx10::SlotContent::Buffer) {
            const gfx10::BufferResource b = gfx10::decode_buffer(words);
            va_watch::touch("table slot (buffer)", b.base, std::max<uint64_t>(b.num_records, 1),
                            std::string(what) + " slot at " + hex(address) + resolved);
        }
    }
    const uint32_t kind = range == d3d::DescriptorRangeType::Cbv ? 0u : (range == d3d::DescriptorRangeType::Uav ? 2u : 1u);
    note(kind, static_cast<uint32_t>(status), address);
    return v;
}

bool Device::MemorySlotSource::sampler(const d3d::DescriptorHeap& heap, uint32_t index, d3d::SamplerDesc* out) const {
    uint32_t words[bridge::kSamplerSlotBytes / 4] = {};
    const uint64_t address = heap.desc().cpu_address + uint64_t{index} * heap.increment();
    bridge::DecodeStatus status = bridge::DecodeStatus::NotDescriptor;
    if (com::read_guest(address, words, bridge::kSamplerSlotBytes)) {
        status = bridge::decode_sampler_words(words, out);
    }
    note(3, static_cast<uint32_t>(status), address);
    return status == bridge::DecodeStatus::Ok;
}

Device::SlotReadCounts Device::descriptor_slot_reads() const {
    SlotReadCounts out{};
    for (size_t k = 0; k < out.size(); ++k) {
        for (size_t s = 0; s < out[k].size(); ++s) {
            out[k][s] = slot_reads_[k][s].load(std::memory_order_relaxed);
        }
    }
    return out;
}

std::array<uint64_t, 7> Device::descriptor_word_counts() const {
    std::array<uint64_t, 7> out{};
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = descriptor_words_[i].load(std::memory_order_relaxed);
    }
    return out;
}

void Device::CreateConstantBufferView(uint64_t desc_va, uint64_t dest) {
    d3d::ConstantBufferViewDesc cbv;
    const d3d::ConstantBufferViewDesc* desc = nullptr;
    if (desc_va != 0) {
        GuestConstantBufferViewDesc g{};
        if (!com::read_guest(desc_va, g)) {
            note_bad_argument("CreateConstantBufferView: unreadable descriptor " + hex(desc_va));
            return;
        }
        cbv.buffer_location = g.BufferLocation;
        cbv.size_in_bytes = g.SizeInBytes;
        desc = &cbv;
        va_watch::touch("descriptor CBV", cbv.buffer_location, cbv.size_in_bytes,
                        "CreateConstantBufferView at handle " + hex(dest));
    }
    const d3d::Status s = heaps_.create_constant_buffer_view(desc, d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateConstantBufferView: ") + d3d::status_name(s) + " (address " +
                          hex(desc != nullptr ? desc->buffer_location : 0) + ", size " +
                          std::to_string(desc != nullptr ? desc->size_in_bytes : 0) + ", handle " + hex(dest) + ")");
        return;
    }
    store_descriptor_words(dest);
}

void Device::CreateSampler(uint64_t desc_va, uint64_t dest) {
    GuestSamplerDesc g{};
    if (desc_va == 0 || !com::read_guest(desc_va, g)) {
        note_bad_argument("CreateSampler: unreadable descriptor " + hex(desc_va));
        return;
    }
    d3d::SamplerDesc sd;
    sd.filter = g.Filter;
    sd.address_u = g.AddressU;
    sd.address_v = g.AddressV;
    sd.address_w = g.AddressW;
    sd.mip_lod_bias = g.MipLODBias;
    sd.max_anisotropy = g.MaxAnisotropy;
    sd.comparison_func = g.ComparisonFunc;
    std::memcpy(sd.border_color, g.BorderColor, sizeof(sd.border_color));
    sd.min_lod = g.MinLOD;
    sd.max_lod = g.MaxLOD;
    const d3d::Status s = heaps_.create_sampler(sd, d3d::CpuDescriptorHandle{dest});
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CreateSampler: ") + d3d::status_name(s) + " (handle " + hex(dest) + ")");
        return;
    }
    store_descriptor_words(dest);
}

void Device::CopyDescriptors(com::CallContext& ctx) {
    // (NumDestDescriptorRanges, pDestDescriptorRangeStarts, pDestDescriptorRangeSizes,
    //  NumSrcDescriptorRanges, pSrcDescriptorRangeStarts, pSrcDescriptorRangeSizes, DescriptorHeapsType)
    const uint32_t num_dst = static_cast<uint32_t>(ctx.int_arg(1));
    const uint64_t dst_starts = ctx.int_arg(2);
    const uint64_t dst_sizes = ctx.int_arg(3);
    const uint32_t num_src = static_cast<uint32_t>(ctx.int_arg(4));
    const uint64_t src_starts = ctx.int_arg(5);
    const uint64_t src_sizes = ctx.int_arg(6);
    const uint32_t type = static_cast<uint32_t>(ctx.int_arg(7));
    constexpr uint32_t kMaxRanges = 1u << 16;
    std::vector<d3d::CpuDescriptorHandle> ds, ss;
    std::vector<uint32_t> dz, sz;
    if (num_dst > kMaxRanges || num_src > kMaxRanges || type >= d3d::kDescriptorHeapTypeCount ||
        !read_array(dst_starts, num_dst, 8, &ds) || !read_array(src_starts, num_src, 8, &ss) ||
        (dst_sizes != 0 && !read_array(dst_sizes, num_dst, 4, &dz)) ||
        (src_sizes != 0 && !read_array(src_sizes, num_src, 4, &sz))) {
        note_bad_argument("CopyDescriptors: unreadable range arrays");
        return;
    }
    const d3d::Status s = heaps_.copy_descriptors(num_dst, ds.data(), dst_sizes != 0 ? dz.data() : nullptr, num_src,
                                                  ss.data(), src_sizes != 0 ? sz.data() : nullptr,
                                                  static_cast<d3d::DescriptorHeapType>(type));
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CopyDescriptors: ") + d3d::status_name(s));
        return;
    }
    std::vector<std::pair<uint64_t, uint32_t>> dst_ranges, src_ranges;
    for (uint32_t i = 0; i < num_dst; ++i) {
        dst_ranges.emplace_back(ds[i].ptr, dst_sizes != 0 ? dz[i] : 1u);
    }
    for (uint32_t i = 0; i < num_src; ++i) {
        src_ranges.emplace_back(ss[i].ptr, src_sizes != 0 ? sz[i] : 1u);
    }
    copy_descriptor_memory(dst_ranges, src_ranges, type);
}

void Device::CopyDescriptorsSimple(uint32_t count, uint64_t dest, uint64_t src, uint32_t type) {
    if (type >= d3d::kDescriptorHeapTypeCount) {
        note_bad_argument("CopyDescriptorsSimple: invalid heap type " + std::to_string(type));
        return;
    }
    const d3d::Status s = heaps_.copy_descriptors_simple(count, d3d::CpuDescriptorHandle{dest},
                                                         d3d::CpuDescriptorHandle{src},
                                                         static_cast<d3d::DescriptorHeapType>(type));
    if (s != d3d::Status::Ok) {
        note_bad_argument(std::string("CopyDescriptorsSimple: ") + d3d::status_name(s));
        return;
    }
    if (count != 0) {
        copy_descriptor_memory({{dest, count}}, {{src, count}}, type);
    }
}

namespace {

// GFX10 surface size of a texture whose Layout carries a console swizzle mode (0x100 | n) that is
// verified against AMD addrlib (gpu/gfx10_detile.h, #551): 256B/4KB/64KB _S and _D, thick 3D for
// _S, and the console linear layout 0x100 (ADDR_SW_LINEAR, #678; 1D too). Mip chain and tail as
// addrlib places them; array slices repeat the chain. 0 when the description is not such a
// texture (D3D12 layouts 0-3, depth/planar or unknown formats, MSAA, the _R / VAR / _X modes):
// those keep the tight estimate, and the unverified tiled modes are counted.
std::atomic<uint64_t> g_unverified_layout_answers{0};

uint64_t console_layout_size(const GuestResourceDesc& d) {
    const bool linear = d.Layout == gfx10::kConsoleLinearLayout;
    if ((d.Dimension != ResourceDimension::Texture2D && d.Dimension != ResourceDimension::Texture3D &&
         !(linear && d.Dimension == ResourceDimension::Texture1D)) ||
        d.Layout < 0x100u || d.Layout > 0x11Fu || d.Width == 0 || d.Width > 0xFFFFFFFFull || d.Height == 0) {
        return 0;
    }
    const gfx10::SwizzleMode mode = gfx10::decode_d3d12_layout(d.Layout);
    switch (mode) {
        case gfx10::SwizzleMode::Linear:
        case gfx10::SwizzleMode::Sw256BS:
        case gfx10::SwizzleMode::Sw256BD:
        case gfx10::SwizzleMode::Sw4KBS:
        case gfx10::SwizzleMode::Sw4KBD:
        case gfx10::SwizzleMode::Sw64KBS:
        case gfx10::SwizzleMode::Sw64KBD:
            break;
        default:
            if (g_unverified_layout_answers.fetch_add(1) == 0) {
                os::log("d3d12_xs: allocation size for console layout " + std::to_string(d.Layout) +
                        " uses the linear estimate (mode not verified against addrlib; counted)");
            }
            return 0;
    }
    const DxgiFormatLayout l = dxgi_format_layout(d.Format);
    if (d.SampleCount > 1 || !l.known || l.planes > 2) {
        return 0;
    }
    const bool is_3d = d.Dimension == ResourceDimension::Texture3D;
    uint32_t mips = d.MipLevels;
    if (mips == 0) {
        uint64_t extent = std::max<uint64_t>({d.Width, d.Height, is_3d ? d.DepthOrArraySize : 1u});
        for (mips = 1; extent > 1; extent >>= 1) {
            ++mips;
        }
    }
    gfx10::TextureLayoutDesc g{};
    g.dxgi_format = d.Format;
    g.width = static_cast<uint32_t>(d.Width);
    g.height = d.Dimension == ResourceDimension::Texture1D ? 1u : d.Height;
    g.depth = is_3d ? std::max<uint32_t>(1u, d.DepthOrArraySize) : 1u;
    g.mip_levels = mips;
    g.d3d12_layout = d.Layout;
    const uint64_t slices = is_3d ? 1u : std::max<uint32_t>(1u, d.DepthOrArraySize);
    if (l.planes == 2) {
        // Depth/stencil on GFX10 are two separate surfaces (a depth plane of 2 or 4 bytes and an
        // 8-bit stencil plane), each tiled and placed on its own with the same swizzle mode; the
        // stencil plane starts at a swizzle block boundary after the depth plane. (Not the tight
        // texel estimate: partial blocks, mip chains and tails round up per plane.)
        uint64_t total = 0;
        const gfx10::PlanarSplit split = gfx10::depth_stencil_planes(d.Format);
        for (uint32_t plane = 0; plane < 2; ++plane) {
            g.dxgi_format = split.format[plane];
            const uint64_t surface = gfx10::surface_bytes(g) * slices;
            if (surface == 0) {
                return 0;
            }
            total += surface;  // surface sizes are whole swizzle blocks: the next plane stays aligned
        }
        return total;
    }
    return gfx10::surface_bytes(g) * slices;
}

// D3D12 small-resource placement (D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, 4 KiB): a texture
// (never a buffer) that is not multisampled, a render target or depth-stencil may use the 4 KiB alignment only while its whole
// surface fits in 64 KiB (D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT), and only in a layout whose
// swizzle block is at most 4 KiB. With D3D12_TEXTURE_LAYOUT_UNKNOWN a 2D/3D texture that asks for it
// is laid out in 4 KiB swizzle blocks (GFX10 SW_4KB_S, addrlib placement); title data for such a
// texture is stored in that layout, so a 128x4 R16G16B16A16 texture takes four 4 KiB blocks
// (16 KiB), not its 4 KiB of texels. An explicit console layout keeps its own size. Returns the
// surface size, or 0 when the description cannot use small placement (the caller then answers
// with the 64 KiB default, as D3D12 does).
//
// The title relies on this: it asks for 4 KiB first for every buffer and every texture it
// estimates below 512 KiB (Texture3D with layout 0x105), sub-allocates 4 KiB-aligned answers
// inside shared 64 KiB pages, and later tile-maps resident mips of the larger ones in whole
// 64 KiB pages from the base rounded down. A 4 KiB answer for a resource over 64 KiB (or in a
// 64 KiB swizzle) therefore maps a neighbour's page: two owners of one GPU page (#2071).
constexpr uint64_t kSmallPlacementAlignment = 4u << 10;
constexpr uint64_t kDefaultPlacementAlignment = 64u << 10;
constexpr uint32_t kSw4kbSLayout = gfx10::kConsoleLinearLayout | 5u;  // 0x105: SW_4KB_S

// GFX10 swizzle modes whose block is at most 4 KiB: linear, 256B_*, 4KB_* and 4KB_*_X.
bool small_block_layout(uint32_t layout) {
    if (layout < gfx10::kConsoleLinearLayout || layout > (gfx10::kConsoleLinearLayout | 0x1Fu)) {
        return false;
    }
    const uint32_t mode = layout & 0x1Fu;
    return mode <= 7u || (mode >= 20u && mode <= 23u);
}

uint64_t small_texture_size(const GuestResourceDesc& d) {
    // Render targets and depth-stencil (ALLOW_RENDER_TARGET / ALLOW_DEPTH_STENCIL) are never small.
    if (d.Alignment != kSmallPlacementAlignment || d.SampleCount > 1 || (d.Flags & 0x3u) != 0 ||
        (d.Dimension != ResourceDimension::Texture1D && d.Dimension != ResourceDimension::Texture2D &&
         d.Dimension != ResourceDimension::Texture3D)) {
        return 0;
    }
    uint64_t size = 0;
    if (d.Layout == 0) {
        if (d.Dimension == ResourceDimension::Texture1D) {
            GuestResourceDesc any = d;
            any.Alignment = 0;
            size = resource_size_estimate(any);
        } else {
            GuestResourceDesc tiled = d;
            tiled.Layout = kSw4kbSLayout;
            size = console_layout_size(tiled);
        }
    } else if (small_block_layout(d.Layout)) {
        GuestResourceDesc any = d;
        any.Alignment = 0;
        size = resource_size_estimate(any);
    }
    return size <= kDefaultPlacementAlignment ? size : 0;
}

std::atomic<uint64_t> g_small_placement_refused{0};

}  // namespace

uint64_t resource_size_estimate(const GuestResourceDesc& d) {
    if (d.Dimension == ResourceDimension::Buffer) {
        return d.Width;
    }
    if (const uint64_t small = small_texture_size(d); small != 0) {
        return small;
    }
    if (const uint64_t console = console_layout_size(d); console != 0) {
        return console;
    }
    const DxgiFormatLayout l = dxgi_format_layout(d.Format);
    // Depth-stencil formats are stored as separate planes on this GPU: a 4-byte depth plane and a
    // 1-byte stencil plane (plane_block_bytes), i.e. 5 bytes per texel in all, not the format's
    // interleaved element size (8 for D32_S8X24, 4 for D24_S8) once per plane.
    const uint32_t bytes = !l.known ? 4u
                           : l.planes == 2 ? plane_block_bytes(d.Format, 0) + plane_block_bytes(d.Format, 1)
                                           : l.block_bytes;
    const uint32_t mips = d.MipLevels == 0 ? 1u : d.MipLevels;
    const uint32_t layers = d.Dimension == ResourceDimension::Texture3D ? 1u : std::max<uint32_t>(1, d.DepthOrArraySize);
    uint64_t total = 0;
    for (uint32_t m = 0; m < mips; ++m) {
        const uint64_t w = std::max<uint64_t>(1, d.Width >> m);
        const uint64_t h = std::max<uint64_t>(1, d.Height >> m);
        const uint64_t z = d.Dimension == ResourceDimension::Texture3D ? std::max<uint64_t>(1, d.DepthOrArraySize >> m) : 1;
        const uint64_t bw = (w + l.block_width - 1) / std::max<uint32_t>(1, l.block_width);
        const uint64_t bh = (h + l.block_height - 1) / std::max<uint32_t>(1, l.block_height);
        total += bw * bh * z * bytes;
    }
    return total * layers * std::max<uint32_t>(1, d.SampleCount);
}

ResourceAllocation resource_allocation(const GuestResourceDesc& d) {
    if (d.Alignment == kSmallPlacementAlignment) {
        if (const uint64_t small = small_texture_size(d); small != 0) {
            return {align_up(small, kSmallPlacementAlignment), kSmallPlacementAlignment};
        }
        // Not a small resource (a buffer, over 64 KiB, a 64 KiB swizzle, MSAA): D3D12 answers
        // with the default alignment instead.
        GuestResourceDesc fallback = d;
        fallback.Alignment = 0;
        const ResourceAllocation a = resource_allocation(fallback);
        if (g_small_placement_refused.fetch_add(1) < 4) {
            os::log("d3d12_xs: 4 KiB placement refused (dimension " + std::to_string(d.Dimension) + ", layout " +
                    std::to_string(d.Layout) + ", " + std::to_string(a.size) + " bytes): 64 KiB alignment");
        }
        return a;
    }
    const uint64_t alignment = d.Alignment != 0 ? d.Alignment : (d.SampleCount > 1 ? (4u << 20) : kDefaultPlacementAlignment);
    uint64_t size = resource_size_estimate(d);
    // A texture with D3D12_TEXTURE_LAYOUT_UNKNOWN is tiled on the console, never stored tight: its
    // allocation must hold at least the 4 KiB swizzle placement (SW_4KB_S: the mip tail block first,
    // then the larger mips smallest-first, each padded to whole 4 KiB blocks). The title's texture
    // streaming reserves exactly this answer and maps the asset's baked mip ranges (tail block, then
    // mips in 4 KiB pages) inside it; the tight estimate of a 64x1024 BC1 chain (0x10000) is short
    // of the 0x11000 those ranges cover, so the map spilled into a neighbour's page (#2071).
    // Depth-stencil and planar formats keep their per-plane sizes.
    if (d.Layout == 0 && (d.Dimension == ResourceDimension::Texture2D || d.Dimension == ResourceDimension::Texture3D) &&
        d.SampleCount <= 1 && (d.Flags & 0x2u) == 0 && dxgi_format_layout(d.Format).planes < 2) {
        GuestResourceDesc tiled = d;
        tiled.Layout = kSw4kbSLayout;
        tiled.Alignment = 0;
        size = std::max(size, console_layout_size(tiled));
    }
    return {align_up(size, alignment), alignment};
}

GuestResourceAllocationInfo Device::GetResourceAllocationInfo(uint32_t, uint32_t count, uint64_t descs) {
    GuestResourceAllocationInfo info{0, 0};
    std::vector<GuestResourceDesc> list;
    if (count > 4096 || !read_array(descs, count, sizeof(GuestResourceDesc), &list)) {
        note_bad_argument("GetResourceAllocationInfo: unreadable descriptor array");
        info.SizeInBytes = UINT64_MAX;  // D3D12 reports invalid input with SizeInBytes = UINT64_MAX
        return info;
    }
    for (const GuestResourceDesc& d : list) {
        if (d.Dimension < ResourceDimension::Buffer || d.Dimension > ResourceDimension::Texture3D) {
            note_bad_argument("GetResourceAllocationInfo: invalid dimension " + std::to_string(d.Dimension));
            info.SizeInBytes = UINT64_MAX;
            return info;
        }
        const ResourceAllocation a = resource_allocation(d);
        info.SizeInBytes = align_up(info.SizeInBytes, a.alignment) + a.size;
        info.Alignment = std::max(info.Alignment, a.alignment);
    }
    return info;
}

HeapPropertiesResult Device::GetCustomHeapProperties(uint32_t, uint32_t heap_type) {
    HeapPropertiesResult r{};
    r.props.Type = HeapType::Custom;
    switch (heap_type) {
    case HeapType::Default:
        r.props.CPUPageProperty = 1;  // NOT_AVAILABLE
        break;
    case HeapType::Upload:
        r.props.CPUPageProperty = 2;  // WRITE_COMBINE
        break;
    case HeapType::Readback:
        r.props.CPUPageProperty = 3;  // WRITE_BACK
        break;
    default:
        note_bad_argument("GetCustomHeapProperties: invalid heap type " + std::to_string(heap_type));
        r.props.CPUPageProperty = 0;
        break;
    }
    r.props.MemoryPoolPreference = 1;  // L0: unified memory (the console is UMA)
    r.props.CreationNodeMask = 1;
    r.props.VisibleNodeMask = 1;
    return r;
}

HResult Device::CreateFence(uint64_t initial_value, uint32_t flags, const Guid& riid, OutPtr out) {
    auto fence = com::create_object<Fence>(com::implements(kID3D12Fence), device_ref(this), initial_value, flags);
    return hand_out(std::move(fence), riid, out);
}

void Device::GetCopyableFootprints(com::CallContext& ctx) {
    // (pResourceDesc, FirstSubresource, NumSubresources, BaseOffset, pLayouts, pNumRows,
    //  pRowSizeInBytes, pTotalBytes)
    const uint64_t desc_va = ctx.int_arg(1);
    const uint32_t first = static_cast<uint32_t>(ctx.int_arg(2));
    const uint32_t num = static_cast<uint32_t>(ctx.int_arg(3));
    const uint64_t base_offset = ctx.int_arg(4);
    const uint64_t layouts = ctx.int_arg(5);
    const uint64_t num_rows = ctx.int_arg(6);
    const uint64_t row_sizes = ctx.int_arg(7);
    const uint64_t total_bytes = ctx.int_arg(8);
    GuestResourceDesc d{};
    const uint64_t invalid = UINT64_MAX;
    if (desc_va == 0 || !com::read_guest(desc_va, d) || d.Dimension < 1 || d.Dimension > 4) {
        note_bad_argument("GetCopyableFootprints: unreadable or invalid resource descriptor " + hex(desc_va));
        if (total_bytes != 0) {
            com::write_guest(total_bytes, invalid);
        }
        return;
    }
    const DxgiFormatLayout l = dxgi_format_layout(d.Format);
    const uint32_t mips = d.Dimension == ResourceDimension::Buffer ? 1u : std::max<uint32_t>(1, d.MipLevels);
    const uint32_t layers =
        (d.Dimension == ResourceDimension::Texture3D || d.Dimension == ResourceDimension::Buffer) ? 1u
                                                                                                   : std::max<uint32_t>(1, d.DepthOrArraySize);
    const uint32_t planes = d.Dimension == ResourceDimension::Buffer ? 1u : (l.known ? l.planes : 1u);
    const uint64_t subresources = uint64_t{mips} * layers * planes;
    if ((d.Dimension != ResourceDimension::Buffer && !l.known) || uint64_t{first} + num > subresources) {
        note_bad_argument("GetCopyableFootprints: unknown format " + std::to_string(d.Format) +
                          " or subresource range out of bounds");
        if (total_bytes != 0) {
            com::write_guest(total_bytes, invalid);
        }
        return;
    }
    uint64_t offset = base_offset;
    uint64_t total = 0;
    for (uint32_t i = 0; i < num; ++i) {
        const uint32_t sub = first + i;
        const uint32_t mip = sub % mips;
        const uint32_t plane = sub / (mips * layers);
        GuestPlacedSubresourceFootprint fp{};
        uint32_t rows = 1;
        uint64_t row_size = 0;
        if (d.Dimension == ResourceDimension::Buffer) {
            fp.Footprint = GuestSubresourceFootprint{0, static_cast<uint32_t>(d.Width), 1, 1,
                                                     static_cast<uint32_t>(align_up(d.Width, 256))};
            row_size = d.Width;
        } else {
            const uint32_t w = std::max<uint32_t>(1, static_cast<uint32_t>(d.Width >> mip));
            const uint32_t h = std::max<uint32_t>(1, d.Height >> mip);
            const uint32_t z = d.Dimension == ResourceDimension::Texture3D ? std::max<uint32_t>(1, d.DepthOrArraySize >> mip) : 1u;
            const uint32_t bw = (w + l.block_width - 1) / l.block_width;
            rows = (h + l.block_height - 1) / l.block_height;
            row_size = uint64_t{bw} * plane_block_bytes(d.Format, plane);
            // Block-compressed footprints keep whole blocks (width/height rounded up to the block).
            fp.Footprint = GuestSubresourceFootprint{d.Format, bw * l.block_width, rows * l.block_height, z,
                                                     static_cast<uint32_t>(align_up(row_size, 256))};
        }
        offset = align_up(offset, 512);
        fp.Offset = offset;
        const uint64_t size = uint64_t{fp.Footprint.RowPitch} * rows * fp.Footprint.Depth;
        if (layouts != 0) {
            com::write_guest(layouts + sizeof(GuestPlacedSubresourceFootprint) * i, fp);
        }
        if (num_rows != 0) {
            com::write_guest(num_rows + 4ull * i, rows);
        }
        if (row_sizes != 0) {
            com::write_guest(row_sizes + 8ull * i, row_size);
        }
        total = (offset - base_offset) + size - (fp.Footprint.RowPitch - row_size);
        offset += size;
    }
    if (total_bytes != 0) {
        com::write_guest(total_bytes, total);
    }
}

// D3D12_QUERY_HEAP_TYPE 0 OCCLUSION and 1 TIMESTAMP (5 COPY_QUEUE_TIMESTAMP: the same clock) get a
// consumer query set; pipeline / stream-output statistics have none.
QueryHeap::QueryHeap(com::Ref<Device> device, const GuestQueryHeapDesc& desc)
    : ChildBase(std::move(device)), desc_(desc) {
    constexpr uint32_t kMaxQueries = 4096;  // WebGPU's query set size limit
    const bool occlusion = desc.Type == 0;
    const bool timestamp = desc.Type == 1 || desc.Type == 5;
    if (!gpu_queries() || (!occlusion && !timestamp) || desc.Count > kMaxQueries ||
        (timestamp && device_->timestamp_frequency() != 1000000000ull)) {
        return;  // a timestamp heap needs the nanosecond clock the consumer resolves to
    }
    query_set_id_ = device_->allocate_id();
    query_set_kind_ = occlusion ? GpuQuerySetKind::Occlusion : GpuQuerySetKind::Timestamp;
    GpuCreateQuerySetPayload p{};
    p.id = query_set_id_;
    p.kind = query_set_kind_;
    p.count = desc.Count;
    CommandEncoder enc;
    enc.emit_packet(kGpuOpcodeCreateQuerySet, &p, sizeof(p));
    device_->submit(enc);
}

QueryHeap::~QueryHeap() {
    if (query_set_id_ != 0) {
        CommandEncoder enc;
        enc.destroy_resource(query_set_id_);
        device_->submit(enc);
    }
}

HResult Device::CreateQueryHeap(const GuestQueryHeapDesc* desc, const Guid& riid, OutPtr out) {
    if (desc == nullptr || desc->Type > 7 || desc->Count == 0) {
        note_bad_argument("CreateQueryHeap: invalid descriptor");
        return kEInvalidArg;
    }
    auto heap = com::create_object<QueryHeap>(com::implements(kID3D12QueryHeap), device_ref(this), *desc);
    return hand_out(std::move(heap), riid, out);
}

HResult Device::CreateCommandSignature(const GuestCommandSignatureDesc* desc, uint64_t, const Guid& riid,
                                       OutPtr out) {
    if (desc == nullptr || desc->ByteStride == 0 || desc->NumArgumentDescs == 0 || desc->pArgumentDescs == 0) {
        note_bad_argument("CreateCommandSignature: invalid descriptor");
        return kEInvalidArg;
    }
    // D3D12_INDIRECT_ARGUMENT_DESC is 16 bytes, Type first, then the union (Constant: root
    // parameter, dest offset, value count); the work argument is the last one.
    uint32_t work_type = CommandSignature::kIndirectArgUnknown;
    if (!com::read_guest(desc->pArgumentDescs + uint64_t{desc->NumArgumentDescs - 1} * 16u, &work_type,
                         sizeof(work_type))) {
        work_type = CommandSignature::kIndirectArgUnknown;
    }
    std::vector<CommandSignature::Arg> args;
    if (desc->NumArgumentDescs <= 32) {
        for (uint32_t i = 0; i < desc->NumArgumentDescs; ++i) {
            uint32_t raw[4] = {};
            if (!com::read_guest(desc->pArgumentDescs + uint64_t{i} * 16u, raw, sizeof(raw))) {
                args.clear();
                break;
            }
            args.push_back({raw[0], raw[1], raw[2], raw[3]});
        }
    }
    auto signature = com::create_object<CommandSignature>(com::implements(kID3D12CommandSignature), device_ref(this),
                                                          desc->ByteStride, desc->NumArgumentDescs, work_type,
                                                          std::move(args));
    return hand_out(std::move(signature), riid, out);
}

// ---------------------------------------------------------------------------------------------
// Blob
// ---------------------------------------------------------------------------------------------

Blob::Blob(uint64_t size) : size_(size) {
    if (size != 0) {
        buffer_ = com::guest_alloc(size);
    }
}

Blob::~Blob() {
    if (buffer_ != 0) {
        com::guest_free(buffer_);
    }
}

com::Ref<Blob> Blob::create(const void* bytes, size_t size) {
    auto blob = com::create_object<Blob>(com::implements(kID3DBlob), static_cast<uint64_t>(size));
    if (!blob || !blob->valid()) {
        return {};
    }
    if (size != 0 && !com::write_guest(blob->buffer_, bytes, size)) {
        return {};
    }
    return blob;
}

// ---------------------------------------------------------------------------------------------
// Allocator, fence, descriptor heap, root signature, queue
// ---------------------------------------------------------------------------------------------

CommandAllocator::CommandAllocator(com::Ref<Device> device, uint32_t type)
    : ChildBase(std::move(device)), type_(type) {
    device_->allocators.fetch_add(1);
}

CommandAllocator::~CommandAllocator() {
    device_->allocators.fetch_sub(1);
}

HResult CommandAllocator::Reset() {
    resets_.fetch_add(1, std::memory_order_relaxed);
    return kSOk;
}

Fence::Fence(com::Ref<Device> device, uint64_t initial_value, uint32_t flags)
    : ChildBase(std::move(device)), value_(initial_value), published_(initial_value), flags_(flags) {
    device_->fences.fetch_add(1);
}

Fence::~Fence() {
    device_->unregister_lag_fence(this);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        destroyed_ = true;
        for (const auto& [value, handle] : waits_) {
            os::win32::note_gpu_fence_event(handle, false);
        }
        waits_.clear();
    }
    cv_.notify_all();
    if (value_word_ != 0) {
        com::guest_free(value_word_);
    }
    device_->fences.fetch_sub(1);
}

uint64_t Fence::CompletedValueAddress() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (value_word_ == 0) {
        value_word_ = com::guest_alloc(sizeof(uint64_t));
        if (value_word_ == 0) {
            device_->note_bad_argument("ID3D12Fence Xbox slot 12: out of guest memory for the completed value");
            return 0;
        }
        publish_value_locked();
    }
    return value_word_;
}

// Guest code reads the word while other threads signal: one aligned 64-bit store.
void Fence::publish_value_locked() {
    if (value_word_ == 0) {
        return;
    }
    const uint64_t current = published_.load(std::memory_order_acquire);
    if (auto* word = static_cast<uint64_t*>(com::guest_to_host(value_word_, sizeof(uint64_t)))) {
        std::atomic_ref<uint64_t>(*word).store(current, std::memory_order_release);
        os::guest_window::mark_written(value_word_, sizeof(uint64_t));  // O37
    } else {
        com::write_guest(value_word_, current);
    }
}

HResult Fence::SetEventOnCompletion(uint64_t value, uint64_t event_handle) {
    // Waits complete on the executed value (our GPU work for it is done) and publish it: only
    // polling sees the publication lag (DeviceOptions::fence_publish_lag).
    if (event_handle == 0) {
        // D3D12: a null event blocks synchronously until the fence reaches `value`.
        if (value_.load(std::memory_order_acquire) < value) {
            os::win32::HostGpuWaitScope gpu_wait;  // #2419: host GPU work, not guest time
            std::unique_lock<std::mutex> lock(mutex_);
            const auto waiter = sync_waits_.emplace(value, 0u);
            cv_.wait(lock, [&] { return value_.load(std::memory_order_acquire) >= value || destroyed_; });
            sync_waits_.erase(waiter);
        }
        if (publish_for_wait(value)) {
            device_->count(xbox::Counter::FencePublishesByWait);
        }
        return kSOk;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (value_.load(std::memory_order_acquire) < value) {
            waits_.emplace(value, event_handle);
            os::win32::note_gpu_fence_event(event_handle, true);
            if (os::win32::event_trace_enabled(event_handle)) {
                char detail[96];
                std::snprintf(detail, sizeof(detail), "fence=%p wants %llu, executed %llu", static_cast<void*>(this),
                              static_cast<unsigned long long>(value),
                              static_cast<unsigned long long>(value_.load(std::memory_order_acquire)));
                os::win32::event_trace_note("fence", event_handle, detail);
            }
            return kSOk;
        }
    }
    if (os::win32::event_trace_enabled(event_handle)) {
        os::win32::event_trace_note("fence", event_handle, "already reached");
    }
    if (publish_for_wait(value)) {
        device_->count(xbox::Counter::FencePublishesByWait);
    }
    pg6_win32_set_event(event_handle);
    return kSOk;
}

HResult Fence::Signal(uint64_t value) {
    std::vector<uint64_t> to_set;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        value_.store(value, std::memory_order_release);
        // A CPU signal is visible at once; pending queue signals above it stay pending.
        published_.store(value, std::memory_order_release);
        while (!pending_.empty() && pending_.front().value <= value) {
            pending_.pop_front();
        }
        publish_value_locked();
        fire_events_locked(&to_set);
    }
    cv_.notify_all();
    for (uint64_t handle : to_set) {
        pg6_win32_set_event(handle);
    }
    release_queue_waits();
    return kSOk;
}

void Fence::signal_from_queue(uint64_t value, uint64_t present_epoch) {
    std::vector<uint64_t> to_set;
    bool register_now = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (value > value_.load(std::memory_order_acquire)) {
            value_.store(value, std::memory_order_release);
            if (device_->fence_publish_lag()) {
                pending_.push_back({value, present_epoch, std::chrono::steady_clock::now()});
                register_now = !registered_;
                registered_ = true;
            } else {
                publish_locked(value);
            }
        }
        // Events wait on the executed value: they fire now and publish what they waited for.
        const auto end = waits_.upper_bound(value_.load(std::memory_order_acquire));
        if (waits_.begin() != end) {
            publish_locked(std::prev(end)->first);
        }
        fire_events_locked(&to_set);
    }
    if (register_now) {
        device_->register_lag_fence(this);
    }
    cv_.notify_all();
    for (uint64_t handle : to_set) {
        pg6_win32_set_event(handle);
    }
    release_queue_waits();
}

void Fence::release_queue_waits() {
    if (QueueWaitGate* gate = device_->queue_waits(); gate != nullptr && gate->any_held()) {
        gate->wake();
    }
}

void Fence::publish_locked(uint64_t value) {
    if (value <= published_.load(std::memory_order_acquire)) {
        return;
    }
    published_.store(value, std::memory_order_release);
    while (!pending_.empty() && pending_.front().value <= value) {
        pending_.pop_front();
    }
    publish_value_locked();
}

bool Fence::has_waiter_upto(uint64_t value) {
    std::lock_guard<std::mutex> lock(mutex_);
    return (!waits_.empty() && waits_.begin()->first <= value) ||
           (!sync_waits_.empty() && sync_waits_.begin()->first <= value);
}

bool Fence::publish_for_wait(uint64_t value) {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t target = std::min(value, value_.load(std::memory_order_acquire));
    const bool was_pending = target > published_.load(std::memory_order_acquire);
    publish_locked(target);
    return was_pending;
}

void Fence::note_readback_seq(uint64_t value, uint64_t seq) {
    if (seq == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    rb_watermarks_.note_locked(value, seq);
}

uint64_t Fence::readback_seq_for(uint64_t value) {
    if (rb_watermarks_.max_seq() == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    return rb_watermarks_.seq_for_locked(value);
}

void Fence::publish_due(uint64_t present_epoch, uint32_t min_lag_frames, std::chrono::steady_clock::time_point now,
                        std::chrono::milliseconds cap, uint64_t* by_present, uint64_t* by_cap, uint64_t* lag_frames) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t target = 0;
    while (!pending_.empty()) {
        const PendingSignal& p = pending_.front();
        const uint64_t elapsed_presents = present_epoch >= p.epoch ? (present_epoch - p.epoch) : 0;
        if (elapsed_presents >= min_lag_frames) {
            ++*by_present;
            *lag_frames += elapsed_presents;
        } else if (now - p.at >= cap) {
            ++*by_cap;
        } else {
            break;
        }
        target = p.value;
        pending_.pop_front();
    }
    if (target != 0) {
        publish_locked(target);
    }
}

void Fence::fire_events_locked(std::vector<uint64_t>* to_set) {
    const uint64_t v = value_.load(std::memory_order_acquire);
    auto end = waits_.upper_bound(v);
    for (auto it = waits_.begin(); it != end; ++it) {
        to_set->push_back(it->second);
        os::win32::note_gpu_fence_event(it->second, false);
    }
    waits_.erase(waits_.begin(), end);
}

DescriptorHeap::DescriptorHeap(com::Ref<Device> device, d3d::DescriptorHeap* heap, const GuestDescriptorHeapDesc& desc)
    : ChildBase(std::move(device)), heap_(heap), desc_(desc) {
    device_->descriptor_heaps.fetch_add(1);
}

DescriptorHeap::~DescriptorHeap() {
    device_->heaps().destroy_heap(heap_);
    if (owned_memory_ != 0) {
        com::guest_free(owned_memory_);
    }
    device_->descriptor_heaps.fetch_sub(1);
}

RootSignature::RootSignature(com::Ref<Device> device, std::unique_ptr<d3d::RootSignature> signature)
    : ChildBase(std::move(device)), signature_(std::move(signature)) {
    device_->root_signatures.fetch_add(1);
}

RootSignature::~RootSignature() {
    device_->root_signatures.fetch_sub(1);
}

CommandQueue::CommandQueue(com::Ref<Device> device, const GuestCommandQueueDesc& desc)
    : ChildBase(std::move(device)), desc_(desc) {
    device_->queues.fetch_add(1);
}

CommandQueue::~CommandQueue() {
    device_->queues.fetch_sub(1);
}

void CommandQueue::note_blocking_readback_seq(uint64_t seq) {
    if (seq == 0) {
        return;
    }
    uint64_t prev = last_blocking_readback_seq_.load(std::memory_order_acquire);
    while (seq > prev && !last_blocking_readback_seq_.compare_exchange_weak(
                             prev, seq, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
}

HResult CommandQueue::Signal(InterfaceArg<IFenceHost> fence, uint64_t value) {
    if (!fence) {
        device_->note_bad_argument("ID3D12CommandQueue::Signal: invalid fence " + hex(fence.va()));
        return kEInvalidArg;
    }
    // Work is handed to the GPU process at ExecuteCommandLists time and executes in submission
    // order; the runtime has no GPU completion feedback, so a queue signal completes when it is
    // issued (everything submitted before it has been handed off). The exception is read-back
    // (G66): a signal behind an outstanding blocking read-back on this queue (or propagated via
    // cross-queue Wait) is held until its bytes are in guest memory.
    auto* f = static_cast<Fence*>(fence.get());
    if (QueueWaitGate* gate = device_->queue_waits(); gate != nullptr && gate->any_held()) {
        QueueWaitGate::Op op = [keep_q = com::Ref<CommandQueue>::share(this), keep_f = com::Ref<Fence>::share(f),
                                value] { keep_q->signal_now(keep_f.get(), value); };
        if (gate->defer(this, op)) {
            f->note_readback_seq(value, last_blocking_readback_seq_.load(std::memory_order_acquire));
            return kSOk;  // ordered behind this queue's unmet Wait
        }
    }
    signal_now(f, value);
    return kSOk;
}

void CommandQueue::signal_now(Fence* f, uint64_t value) {
    Device* device = device_.get();
    const uint64_t required_seq = last_blocking_readback_seq_.load(std::memory_order_acquire);
    if (required_seq != 0) {
        f->note_readback_seq(value, required_seq);
    }
    if (device->readbacks().park_for_seq(
            [keep = com::Ref<Fence>::share(f), device, value,
             parked_at = std::chrono::steady_clock::now()] {
                device->readbacks().note_held_release(keep->has_waiter_upto(value),
                                                      std::chrono::steady_clock::now() - parked_at);
                keep->signal_from_queue(value, device->present_epoch());
            },
            required_seq)) {
        return;
    }
    f->signal_from_queue(value, device->present_epoch());
}

HResult CommandQueue::Wait(InterfaceArg<IFenceHost> fence, uint64_t value) {
    if (!fence) {
        device_->note_bad_argument("ID3D12CommandQueue::Wait: invalid fence " + hex(fence.va()));
        return kEInvalidArg;
    }
    // Submissions are executed in order on one GPU timeline; a GPU wait for a value not signalled
    // yet cannot be expressed in the packet stream, so this queue's later work is held until it is
    // (d3d12_queue_wait.h). A queue wait for an executed value is satisfied (and publishes it, as a
    // blocking wait). Propagate any blocking readback watermark attached to the fence value so
    // cross-queue Signal dependencies stay 100% ordered even if the queue wait releases early.
    auto* f = static_cast<Fence*>(fence.get());
    note_blocking_readback_seq(f->readback_seq_for(value));
    if (f->executed_value() >= value && f->publish_for_wait(value)) {
        device_->count(xbox::Counter::FencePublishesByWait);
    }
    if (QueueWaitGate* gate = device_->queue_waits()) {
        gate->wait(this,
                   [keep_q = com::Ref<CommandQueue>::share(this), keep_f = com::Ref<Fence>::share(f), value] {
                       if (keep_f->executed_value() < value) {
                           return false;
                       }
                       keep_q->note_blocking_readback_seq(keep_f->readback_seq_for(value));
                       return true;
                   },
                   "fence " + hex(fence.va()) + " value " + std::to_string(value));
    } else if (f->executed_value() < value) {
        device_->note_bad_argument("ID3D12CommandQueue::Wait: fence value " + std::to_string(value) +
                                   " not reached at submission (not enforced)");
    }
    return kSOk;
}

bool CommandQueue::hold_execute(std::span<const uint64_t> lists) {
    QueueWaitGate* gate = device_->queue_waits();
    if (gate == nullptr || !gate->any_held()) {
        return false;
    }
    // The lists stay pinned while held; a list the title resets meanwhile is run first
    // (CommandList::reset -> flush_referencing), since its packets are about to be re-recorded.
    std::vector<std::shared_ptr<com::ComObject>> pins;
    std::vector<const void*> refs;
    for (uint64_t p : lists) {
        if (com::detail::Resolved r; com::detail::lookup_interface(p, &r)) {
            refs.push_back(r.object.get());
            pins.push_back(std::move(r.object));
        }
    }
    QueueWaitGate::Op op = [keep = com::Ref<CommandQueue>::share(this), held = std::vector<uint64_t>(lists.begin(), lists.end()),
                            pins = std::move(pins)] { keep->execute(held); };
    return gate->defer(this, op, std::move(refs));
}

HResult CommandQueue::GetTimestampFrequency(GuestPtr<uint64_t> frequency) {
    if (frequency.is_null() || !frequency.write(device_->timestamp_frequency())) {
        return kEInvalidArg;
    }
    return kSOk;
}

// ---------------------------------------------------------------------------------------------
// Root signature reader
// ---------------------------------------------------------------------------------------------

bool read_versioned_root_signature(uint64_t desc_va, d3d::RootSignatureDesc* out, std::string* error) {
    GuestVersionedRootSignatureDesc desc{};
    if (desc_va == 0 || !com::read_guest(desc_va, desc)) {
        *error = "unreadable D3D12_VERSIONED_ROOT_SIGNATURE_DESC at " + hex(desc_va);
        return false;
    }
    return read_versioned_root_signature(desc, out, error);
}

bool read_versioned_root_signature(const GuestVersionedRootSignatureDesc& desc, d3d::RootSignatureDesc* out,
                                   std::string* error) {
    if (desc.Version < 1 || desc.Version > 3) {
        *error = "unsupported root signature version " + std::to_string(desc.Version);
        return false;
    }
    if (desc.NumParameters > d3d::kMaxRootParameters || desc.NumStaticSamplers > d3d::kMaxStaticSamplers) {
        *error = "too many parameters / static samplers";
        return false;
    }
    const bool v10 = desc.Version == 1;
    d3d::RootSignatureDesc r;
    r.version = static_cast<d3d::RootSignatureVersion>(desc.Version);
    r.flags = desc.Flags;
    std::vector<GuestRootParameter> params;
    if (!read_array(desc.pParameters, desc.NumParameters, sizeof(GuestRootParameter), &params)) {
        *error = "unreadable root parameter array at " + hex(desc.pParameters);
        return false;
    }
    for (uint32_t i = 0; i < params.size(); ++i) {
        const GuestRootParameter& p = params[i];
        if (p.ParameterType > 4 || p.ShaderVisibility > 7) {
            *error = "root parameter " + std::to_string(i) + ": invalid type " + std::to_string(p.ParameterType) +
                     " / visibility " + std::to_string(p.ShaderVisibility);
            return false;
        }
        d3d::RootParameterDesc rp;
        rp.parameter_type = static_cast<d3d::RootParameterType>(p.ParameterType);
        rp.shader_visibility = static_cast<d3d::ShaderVisibility>(p.ShaderVisibility);
        const uint32_t low_q = static_cast<uint32_t>(p.q);
        switch (rp.parameter_type) {
        case d3d::RootParameterType::DescriptorTable: {
            const uint32_t n = p.w0;
            if (n > kMaxRangesPerTable) {
                *error = "root parameter " + std::to_string(i) + ": " + std::to_string(n) + " ranges";
                return false;
            }
            if (v10) {
                std::vector<GuestDescriptorRange> ranges;
                if (!read_array(p.q, n, sizeof(GuestDescriptorRange), &ranges)) {
                    *error = "root parameter " + std::to_string(i) + ": unreadable ranges at " + hex(p.q);
                    return false;
                }
                for (const auto& g : ranges) {
                    d3d::DescriptorRangeDesc d;
                    d.range_type = static_cast<d3d::DescriptorRangeType>(g.RangeType);
                    d.num_descriptors = g.NumDescriptors;
                    d.base_shader_register = g.BaseShaderRegister;
                    d.register_space = g.RegisterSpace;
                    d.offset_in_descriptors_from_table_start = g.OffsetInDescriptorsFromTableStart;
                    rp.ranges.push_back(d);
                }
            } else {
                std::vector<GuestDescriptorRange1> ranges;
                if (!read_array(p.q, n, sizeof(GuestDescriptorRange1), &ranges)) {
                    *error = "root parameter " + std::to_string(i) + ": unreadable ranges at " + hex(p.q);
                    return false;
                }
                for (const auto& g : ranges) {
                    d3d::DescriptorRangeDesc d;
                    d.range_type = static_cast<d3d::DescriptorRangeType>(g.RangeType);
                    d.num_descriptors = g.NumDescriptors;
                    d.base_shader_register = g.BaseShaderRegister;
                    d.register_space = g.RegisterSpace;
                    d.flags = g.Flags;
                    d.offset_in_descriptors_from_table_start = g.OffsetInDescriptorsFromTableStart;
                    rp.ranges.push_back(d);
                }
            }
            break;
        }
        case d3d::RootParameterType::Constants32Bit:
            rp.shader_register = p.w0;
            rp.register_space = p.w1;
            rp.num_32bit_values = low_q;
            break;
        default:  // root CBV / SRV / UAV
            rp.shader_register = p.w0;
            rp.register_space = p.w1;
            rp.flags = v10 ? 0u : low_q;
            break;
        }
        r.parameters.push_back(std::move(rp));
    }
    const size_t sampler_stride = desc.Version == 3 ? kGuestStaticSamplerDesc1Size : sizeof(GuestStaticSamplerDesc);
    for (uint32_t i = 0; i < desc.NumStaticSamplers; ++i) {
        GuestStaticSamplerDesc g{};
        uint32_t flags = 0;
        const uint64_t va = desc.pStaticSamplers + sampler_stride * i;
        if (desc.pStaticSamplers == 0 || !com::read_guest(va, g) ||
            (desc.Version == 3 && !com::read_guest(va + sizeof(GuestStaticSamplerDesc), &flags, 4))) {
            *error = "unreadable static sampler " + std::to_string(i);
            return false;
        }
        d3d::StaticSamplerDesc s;
        s.filter = g.Filter;
        s.address_u = g.AddressU;
        s.address_v = g.AddressV;
        s.address_w = g.AddressW;
        s.mip_lod_bias = g.MipLODBias;
        s.max_anisotropy = g.MaxAnisotropy;
        s.comparison_func = g.ComparisonFunc;
        s.border_color = g.BorderColor;
        s.min_lod = g.MinLOD;
        s.max_lod = g.MaxLOD;
        s.shader_register = g.ShaderRegister;
        s.register_space = g.RegisterSpace;
        if (g.ShaderVisibility > 7) {
            *error = "static sampler " + std::to_string(i) + ": invalid visibility";
            return false;
        }
        s.shader_visibility = static_cast<d3d::ShaderVisibility>(g.ShaderVisibility);
        s.flags = flags;
        r.static_samplers.push_back(s);
    }
    *out = std::move(r);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Vtables
// ---------------------------------------------------------------------------------------------

namespace {

using DevM = Methods<IDeviceHost>;
constexpr com::MethodDesc kDeviceMethods[] = {
    DevM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),                 // 3
    DevM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),                 // 4
    DevM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),  // 5
    DevM::method<&IObjectHost::SetName>("SetName"),                               // 6
    DevM::method<&IDeviceHost::GetNodeCount>("GetNodeCount"),                     // 7
    DevM::method<&IDeviceHost::CreateCommandQueue>("CreateCommandQueue"),         // 8
    DevM::method<&IDeviceHost::CreateCommandAllocator>("CreateCommandAllocator"), // 9
    DevM::method<&IDeviceHost::CreateGraphicsPipelineState>("CreateGraphicsPipelineState"),  // 10
    DevM::method<&IDeviceHost::CreateComputePipelineState>("CreateComputePipelineState"),    // 11
    DevM::method<&IDeviceHost::CreateCommandList>("CreateCommandList"),                      // 12
    DevM::method<&IDeviceHost::CheckFeatureSupport>("CheckFeatureSupport"),       // 13
    DevM::method<&IDeviceHost::CreateDescriptorHeap>("CreateDescriptorHeap"),     // 14
    DevM::method<&IDeviceHost::GetDescriptorHandleIncrementSize>("GetDescriptorHandleIncrementSize"),  // 15
    DevM::method<&IDeviceHost::CreateRootSignature>("CreateRootSignature"),       // 16
    DevM::method<&IDeviceHost::CreateConstantBufferView>("CreateConstantBufferView"),  // 17
    DevM::method<&IDeviceHost::CreateShaderResourceView>("CreateShaderResourceView"),    // 18
    DevM::method<&IDeviceHost::CreateUnorderedAccessView>("CreateUnorderedAccessView"),  // 19
    DevM::method<&IDeviceHost::CreateRenderTargetView>("CreateRenderTargetView"),        // 20
    DevM::method<&IDeviceHost::CreateDepthStencilView>("CreateDepthStencilView"),        // 21
    DevM::method<&IDeviceHost::CreateSampler>("CreateSampler"),                   // 22
    DevM::method<&IDeviceHost::CopyDescriptors>("CopyDescriptors"),               // 23
    DevM::method<&IDeviceHost::CopyDescriptorsSimple>("CopyDescriptorsSimple"),   // 24
    DevM::sret<&IDeviceHost::GetResourceAllocationInfo>("GetResourceAllocationInfo"),  // 25
    DevM::sret<&IDeviceHost::GetCustomHeapProperties>("GetCustomHeapProperties"),      // 26
    DevM::method<&IDeviceHost::CreateCommittedResource>("CreateCommittedResource"),  // 27
    DevM::method<&IDeviceHost::CreateHeap>("CreateHeap"),                            // 28
    DevM::method<&IDeviceHost::CreatePlacedResource>("CreatePlacedResource"),        // 29
    DevM::method<&IDeviceHost::CreateReservedResource>("CreateReservedResource"),    // 30
    DevM::stub("CreateSharedHandle"),                                             // 31
    DevM::stub("OpenSharedHandle"),                                               // 32
    DevM::stub("OpenSharedHandleByName"),                                         // 33
    DevM::method<&IDeviceHost::MakeResident>("MakeResident"),                     // 34
    DevM::method<&IDeviceHost::Evict>("Evict"),                                   // 35
    DevM::method<&IDeviceHost::CreateFence>("CreateFence"),                       // 36
    DevM::method<&IDeviceHost::GetDeviceRemovedReason>("GetDeviceRemovedReason"), // 37
    DevM::method<&IDeviceHost::GetCopyableFootprints>("GetCopyableFootprints"),   // 38
    DevM::method<&IDeviceHost::CreateQueryHeap>("CreateQueryHeap"),               // 39
    DevM::method<&IDeviceHost::SetStablePowerState>("SetStablePowerState"),       // 40
    DevM::method<&IDeviceHost::CreateCommandSignature>("CreateCommandSignature"), // 41
    DevM::stub("GetResourceTiling"),                                              // 42
    DevM::stub("GetAdapterLuid"),                                                 // 43
    DevM::stub(nullptr),                                                          // 44
    DevM::stub(nullptr),                                                          // 45
    DevM::stub(nullptr),                                                          // 46
    DevM::stub(nullptr),                                                          // 47
    DevM::method<&IDeviceHost::CreateCommandQueueX>("CreateCommandQueue (Xbox slot 48)"),  // 48
    DevM::method<&IDeviceHost::Slot49_SetFeatureToggle_unverified>("Xbox slot 49 (feature toggle)"),  // 49
    DevM::method<&IDeviceHost::Slot50_RegisterRemovalCallbacks_unverified>("Xbox slot 50"),  // 50
    DevM::stub(nullptr),  // 51
    DevM::stub(nullptr),  // 52
    DevM::stub(nullptr),  // 53
    DevM::stub(nullptr),  // 54
    DevM::method<&IDeviceHost::CreatePipelineStateWithOverrides>("CreatePipelineStateWithOverrides (Xbox slot 55)"),  // 55
    DevM::stub(nullptr),  // 56
    DevM::method<&IDeviceHost::CreateNativePipelineState>("CreatePipelineState native (Xbox slot 57)"),  // 57
    DevM::stub(nullptr),  // 58
    DevM::stub(nullptr),  // 59
    DevM::stub(nullptr),  // 60
    DevM::method<&IDeviceHost::Slot61_unverified>("Xbox slot 61"),  // 61
    DevM::method<&IDeviceHost::CreateComputePipelineStateX>("CreateComputePipelineState (Xbox slot 62)"),  // 62
    DevM::stub(nullptr),  // 63
    DevM::stub(nullptr),  // 64
    DevM::stub(nullptr),  // 65
    DevM::stub(nullptr),  // 66
    DevM::method<&IDeviceHost::CreatePipelineStateFromBlob_unverified>("native compute PSO (Xbox slot 67)"),  // 67
    DevM::stub(nullptr),  // 68
    DevM::stub(nullptr),  // 69
    DevM::method<&IDeviceHost::CreateShaderResourceViewAtAddress>("SRV at address (Xbox slot 70)"),  // 70
    DevM::method<&IDeviceHost::CreateUnorderedAccessViewAtAddress>("UAV at address (Xbox slot 71)"),  // 71
    DevM::stub(nullptr),  // 72
    DevM::method<&IDeviceHost::CreateCommandListX>("CreateCommandList (Xbox slot 73)"),  // 73
    DevM::method<&IDeviceHost::RegisterPagePool_unverified>("page pool (Xbox slot 74)"),  // 74
    DevM::stub(nullptr),  // 75
    DevM::stub(nullptr),  // 76
    DevM::stub(nullptr),  // 77
    DevM::method<&IDeviceHost::SetFrameIntervalX>("SetFrameIntervalX (Xbox slot 78)"),  // 78
    DevM::method<&IDeviceHost::ScheduleFrameEventX>("ScheduleFrameEventX (Xbox slot 79)"),  // 79
    DevM::method<&IDeviceHost::WaitFrameEventX>("WaitFrameEventX (Xbox slot 80)"),  // 80
    DevM::method<&IDeviceHost::QueryFrameStatistics_unverified>("frame statistics (Xbox slot 81)"),  // 81
    DevM::stub(nullptr),  // 82
    DevM::stub(nullptr),  // 83
    DevM::stub(nullptr),  // 84
    DevM::stub(nullptr),  // 85
    DevM::method<&IDeviceHost::CreatePipelineStateFromStream>("CreatePipelineState stream (Xbox slot 86)"),  // 86
    DevM::stub(nullptr),  // 87
    DevM::stub(nullptr),  // 88
    DevM::stub(nullptr),  // 89
    DevM::stub(nullptr),  // 90
    DevM::stub(nullptr),  // 91
    DevM::stub(nullptr),  // 92
    DevM::stub(nullptr),  // 93
    DevM::stub(nullptr),  // 94
    DevM::stub(nullptr),  // 95
    DevM::stub(nullptr),  // 96
    DevM::stub(nullptr),  // 97
    DevM::stub(nullptr),  // 98
    DevM::stub(nullptr),  // 99
    DevM::stub(nullptr),  // 100
    DevM::method<&IDeviceHost::CreateStateObject>("CreateStateObject (Xbox slot 101)"),  // 101
    DevM::stub(nullptr),  // 102
    DevM::stub(nullptr),  // 103
    DevM::stub(nullptr),  // 104
    DevM::stub(nullptr),  // 105
    DevM::stub(nullptr),  // 106
    DevM::stub(nullptr),  // 107
    DevM::sret<&IDeviceHost::GetResourceAllocationInfo1>("GetResourceAllocationInfo1 (Xbox slot 108)"),  // 108
    DevM::stub(nullptr),  // 109
    DevM::stub(nullptr),  // 110
    DevM::stub(nullptr),  // 111
    DevM::stub(nullptr),  // 112
    DevM::stub(nullptr),  // 113
    DevM::stub(nullptr),  // 114
    DevM::stub(nullptr),  // 115
    DevM::stub(nullptr),  // 116
    DevM::stub(nullptr),  // 117
    DevM::stub(nullptr),  // 118
    DevM::method<&IDeviceHost::Slot119_unverified>("Xbox slot 119"),  // 119
    DevM::stub(nullptr),  // 120
    DevM::stub(nullptr),  // 121
    DevM::stub(nullptr),  // 122
    DevM::stub(nullptr),  // 123
    DevM::stub(nullptr),  // 124
    DevM::stub(nullptr),  // 125
    DevM::stub(nullptr),  // 126
    DevM::method<&IDeviceHost::CreateCommittedResource3>("CreateCommittedResource3 (Xbox slot 127)"),  // 127
    DevM::stub(nullptr),  // 128
    DevM::stub(nullptr),  // 129
    DevM::stub(nullptr),  // 130
    DevM::stub(nullptr),  // 131
    DevM::method<&IDeviceHost::Slot132_unverified>("Xbox slot 132"),  // 132
    DevM::method<&IDeviceHost::CreatePlacedResourceX>("CreatePlacedResource (Xbox slot 133)"),  // 133
};
constexpr Guid kDeviceIids[] = {
    IID_ID3D12Object,
    IID_ID3D12Device,
    com::make_guid("77acce80-638e-4e65-8895-c1f23386863e"),  // ID3D12Device1
    com::make_guid("30baa41e-b15b-475c-a0bb-1af5c5b64328"),  // ID3D12Device2
    com::make_guid("81dadc15-2bad-4392-93c5-101345c4aa98"),  // ID3D12Device3
    com::make_guid("e865df17-a9ee-46f9-a463-3098315aa2e5"),  // ID3D12Device4
    com::make_guid("8b4f173b-2fea-4b80-8f58-4307191ab95d"),  // ID3D12Device5
    com::make_guid("c70b221b-40e4-4a17-89af-025a0727a6dc"),  // ID3D12Device6
    com::make_guid("5c014b53-68a1-4b9b-8bd1-dd6046b9358b"),  // ID3D12Device7
    com::make_guid("9218e6bb-f944-4f7e-a75c-b1b2c7b701f3"),  // ID3D12Device8
    com::make_guid("4c80e962-f032-4f60-bc9e-ebc2cfa1d83c"),  // ID3D12Device9
    com::make_guid("517f8718-aa66-49f9-b02b-a7ab89c06031"),  // ID3D12Device10
};

using QueueM = Methods<ICommandQueueHost>;
constexpr com::MethodDesc kQueueMethods[] = {
    QueueM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),                 // 3
    QueueM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),                 // 4
    QueueM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),  // 5
    QueueM::method<&IObjectHost::SetName>("SetName"),                               // 6
    QueueM::method<&IDeviceChildHost::GetDevice>("GetDevice"),                      // 7
    QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr),  // 8..11
    QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr),  // 12..15
    QueueM::method<&ICommandQueueHost::Signal>("Signal"),                           // 16
    QueueM::method<&ICommandQueueHost::Wait>("Wait"),                               // 17
    QueueM::method<&ICommandQueueHost::GetTimestampFrequency>("GetTimestampFrequency"),  // 18
    QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr),  // 19..22
    QueueM::method<&ICommandQueueHost::SuspendX>("SuspendX (Xbox slot 23)"),        // 23
    QueueM::method<&ICommandQueueHost::ResumeX>("ResumeX (Xbox slot 24)"),          // 24
    QueueM::stub(nullptr), QueueM::stub(nullptr),                                   // 25..26
    QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr), QueueM::stub(nullptr),  // 27..30
    QueueM::method<&ICommandQueueHost::Slot31_UpdatePageMappings_unverified>("page mappings (Xbox slot 31)"),  // 31
    QueueM::method<&ICommandQueueHost::PresentX>("PresentX (Xbox slot 32)"),        // 32
    QueueM::stub(nullptr), QueueM::stub(nullptr),                                   // 33..34
    QueueM::method<&ICommandQueueHost::ExecuteCommandListsX>("ExecuteCommandLists (Xbox slot 35)"),  // 35
};
constexpr Guid kQueueIids[] = {IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable};

using AllocM = Methods<ICommandAllocatorHost>;
constexpr com::MethodDesc kAllocatorMethods[] = {
    AllocM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    AllocM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    AllocM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    AllocM::method<&IObjectHost::SetName>("SetName"),
    AllocM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    AllocM::method<&ICommandAllocatorHost::Reset>("Reset"),  // 8
    AllocM::method<&ICommandAllocatorHost::SetAllocationCallback_unverified>("allocation callback (Xbox slot 9)"),  // 9
};
constexpr Guid kPageableIids[] = {IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable};

using FenceM = Methods<IFenceHost>;
constexpr com::MethodDesc kFenceMethods[] = {
    FenceM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    FenceM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    FenceM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    FenceM::method<&IObjectHost::SetName>("SetName"),
    FenceM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    FenceM::method<&IFenceHost::GetCompletedValue>("GetCompletedValue"),        // 8
    FenceM::method<&IFenceHost::SetEventOnCompletion>("SetEventOnCompletion"),  // 9
    FenceM::method<&IFenceHost::Signal>("Signal"),                              // 10
    FenceM::method<&IFenceHost::GetCreationFlags>("GetCreationFlags"),          // 11 (ID3D12Fence1)
    FenceM::method<&IFenceHost::CompletedValueAddress>("completed-value address (Xbox slot 12)"),  // 12
};
constexpr Guid kFenceIids[] = {IID_ID3D12Object, IID_ID3D12DeviceChild, IID_ID3D12Pageable, IID_ID3D12Fence1};

using HeapM = Methods<IDescriptorHeapHost>;
constexpr com::MethodDesc kDescriptorHeapMethods[] = {
    HeapM::method<&IObjectHost::GetPrivateData>("GetPrivateData"),
    HeapM::method<&IObjectHost::SetPrivateData>("SetPrivateData"),
    HeapM::method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
    HeapM::method<&IObjectHost::SetName>("SetName"),
    HeapM::method<&IDeviceChildHost::GetDevice>("GetDevice"),
    HeapM::sret<&IDescriptorHeapHost::GetDesc>("GetDesc"),                                                 // 8
    HeapM::sret<&IDescriptorHeapHost::GetCPUDescriptorHandleForHeapStart>("GetCPUDescriptorHandleForHeapStart"),  // 9
    HeapM::sret<&IDescriptorHeapHost::GetGPUDescriptorHandleForHeapStart>("GetGPUDescriptorHandleForHeapStart"),  // 10
};

template <typename Host>
struct ChildOnly {
    using M = Methods<Host>;
    static constexpr com::MethodDesc kMethods[] = {
        M::template method<&IObjectHost::GetPrivateData>("GetPrivateData"),
        M::template method<&IObjectHost::SetPrivateData>("SetPrivateData"),
        M::template method<&IObjectHost::SetPrivateDataInterface>("SetPrivateDataInterface"),
        M::template method<&IObjectHost::SetName>("SetName"),
        M::template method<&IDeviceChildHost::GetDevice>("GetDevice"),
    };
};

using BlobM = com::Methods<IBlobHost>;
constexpr com::MethodDesc kBlobMethods[] = {
    BlobM::method<&IBlobHost::GetBufferPointer>("GetBufferPointer"),  // 3
    BlobM::method<&IBlobHost::GetBufferSize>("GetBufferSize"),        // 4
};

constexpr com::InterfaceOptions options(uint32_t slots, std::span<const Guid> extra) {
    com::InterfaceOptions o;
    o.slot_count = slots;
    o.policy = com::SlotPolicy::ReturnNotImpl;
    o.extra_iids = extra;
    return o;
}

}  // namespace

const com::Interface<IDeviceHost> kID3D12Device = com::declare_interface<IDeviceHost>(
    "ID3D12Device", IID_ID3D12Device11, kDeviceMethods, options(160, kDeviceIids));
const com::Interface<ICommandQueueHost> kID3D12CommandQueue = com::declare_interface<ICommandQueueHost>(
    "ID3D12CommandQueue", IID_ID3D12CommandQueue, kQueueMethods, options(64, kQueueIids));
const com::Interface<ICommandAllocatorHost> kID3D12CommandAllocator = com::declare_interface<ICommandAllocatorHost>(
    "ID3D12CommandAllocator", IID_ID3D12CommandAllocator, kAllocatorMethods, options(16, kPageableIids));
const com::Interface<IFenceHost> kID3D12Fence =
    com::declare_interface<IFenceHost>("ID3D12Fence", IID_ID3D12Fence, kFenceMethods, options(24, kFenceIids));
const com::Interface<IDescriptorHeapHost> kID3D12DescriptorHeap = com::declare_interface<IDescriptorHeapHost>(
    "ID3D12DescriptorHeap", IID_ID3D12DescriptorHeap, kDescriptorHeapMethods, options(16, kPageableIids));
const com::Interface<IRootSignatureHost> kID3D12RootSignature = com::declare_interface<IRootSignatureHost>(
    "ID3D12RootSignature", IID_ID3D12RootSignature, ChildOnly<IRootSignatureHost>::kMethods,
    options(16, kQueueIids));
const com::Interface<IQueryHeapHost> kID3D12QueryHeap = com::declare_interface<IQueryHeapHost>(
    "ID3D12QueryHeap", IID_ID3D12QueryHeap, ChildOnly<IQueryHeapHost>::kMethods, options(16, kPageableIids));
const com::Interface<ICommandSignatureHost> kID3D12CommandSignature = com::declare_interface<ICommandSignatureHost>(
    "ID3D12CommandSignature", IID_ID3D12CommandSignature, ChildOnly<ICommandSignatureHost>::kMethods,
    options(16, kPageableIids));
const com::Interface<IBlobHost> kID3DBlob =
    com::declare_interface<IBlobHost>("ID3DBlob", IID_ID3DBlob, kBlobMethods, options(8, {}));

}  // namespace playgta6::gpu::d3d12_guest
