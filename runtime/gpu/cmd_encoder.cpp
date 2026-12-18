#include "gpu/cmd_encoder.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "os/host_memory.h"

namespace playgta6::gpu {

namespace {
// Every encoder's capacity for the boot report's host_memory owners (os/host_memory.h).
void note_capacity(size_t before, size_t after) noexcept {
    if (before != after) {
        os::host_memory_add_owner_bytes(os::HostOwner::kCmdEncoders,
                                        static_cast<int64_t>(after) - static_cast<int64_t>(before));
    }
}
}  // namespace

CommandEncoder::~CommandEncoder() noexcept {
    if (data_ != nullptr) {
        std::free(data_);
        note_capacity(capacity_, 0);
    }
}

CommandEncoder::CommandEncoder(const CommandEncoder& other) {
    if (other.size_ > 0) {
        void* mem = std::malloc(other.size_);
        if (mem == nullptr) {
            std::abort();
        }
        std::memcpy(mem, other.data_, other.size_);
        data_ = static_cast<uint8_t*>(mem);
        size_ = other.size_;
        capacity_ = other.size_;
        has_nop_padding_ = other.has_nop_padding_;
        note_capacity(0, capacity_);
    }
}

CommandEncoder& CommandEncoder::operator=(const CommandEncoder& other) {
    if (this == &other) {
        return *this;
    }
    clear_recent_peak_ = 0;
    clear_low_streak_ = 0;
    merge_at_ = kNoMerge;
    if (other.size_ == 0) {
        size_ = 0;
        has_nop_padding_ = false;
        return *this;
    }
    if (other.size_ > capacity_) {
        void* new_mem = std::malloc(other.size_);
        if (new_mem == nullptr) {
            std::abort();
        }
        std::free(data_);
        data_ = static_cast<uint8_t*>(new_mem);
        note_capacity(capacity_, other.size_);
        capacity_ = other.size_;
    }
    std::memcpy(data_, other.data_, other.size_);
    size_ = other.size_;
    has_nop_padding_ = other.has_nop_padding_;
    return *this;
}

CommandEncoder::CommandEncoder(CommandEncoder&& other) noexcept
    : data_(other.data_), size_(other.size_), capacity_(other.capacity_), has_nop_padding_(other.has_nop_padding_) {
    other.merge_at_ = kNoMerge;
    other.data_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
    other.clear_recent_peak_ = 0;
    other.clear_low_streak_ = 0;
    other.has_nop_padding_ = false;
}

CommandEncoder& CommandEncoder::operator=(CommandEncoder&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (data_ != nullptr) {
        std::free(data_);
        note_capacity(capacity_, 0);
    }
    data_ = other.data_;
    size_ = other.size_;
    capacity_ = other.capacity_;
    clear_recent_peak_ = 0;
    clear_low_streak_ = 0;
    has_nop_padding_ = other.has_nop_padding_;
    merge_at_ = kNoMerge;
    other.merge_at_ = kNoMerge;
    other.data_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
    other.clear_recent_peak_ = 0;
    other.clear_low_streak_ = 0;
    other.has_nop_padding_ = false;
    return *this;
}

void CommandEncoder::reset_and_shrink(size_t max_retain_bytes) {
    size_ = 0;
    clear_recent_peak_ = 0;
    clear_low_streak_ = 0;
    has_nop_padding_ = false;
    merge_at_ = kNoMerge;
    if (max_retain_bytes == 0) {
        if (data_ != nullptr) {
            std::free(data_);
            data_ = nullptr;
            note_capacity(capacity_, 0);
            capacity_ = 0;
        }
        return;
    }
    if (capacity_ > max_retain_bytes) {
        const size_t old_capacity = capacity_;
        std::free(data_);
        data_ = nullptr;
        capacity_ = 0;
        void* shrunk = std::malloc(max_retain_bytes);
        if (shrunk != nullptr) {
            data_ = static_cast<uint8_t*>(shrunk);
            capacity_ = max_retain_bytes;
        }
        note_capacity(old_capacity, capacity_);
    }
}

void CommandEncoder::clear_and_maybe_trim() noexcept {
    has_nop_padding_ = false;
    if (size_ <= capacity_ / 4u) {
        clear_recent_peak_ = std::max(clear_recent_peak_, size_);
        if (++clear_low_streak_ >= kClearAutoTrimStreak) {
            constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
            constexpr size_t kMaxPow2 = (kMaxSize >> 1) + 1u;
            const size_t doubled = (clear_recent_peak_ <= kMaxSize / 2u)
                                       ? (clear_recent_peak_ * 2u)
                                       : kMaxSize;
            const size_t wanted = std::max(doubled, kClearAutoTrimFloor);
            const size_t target = (wanted <= kMaxPow2) ? std::bit_ceil(wanted) : capacity_;
            if (target < capacity_) {
                reset_and_shrink(target);
            } else {
                clear_low_streak_ = 0;
                clear_recent_peak_ = 0;
                size_ = 0;
            }
            return;
        }
        size_ = 0;
        return;
    }
    clear_low_streak_ = 0;
    clear_recent_peak_ = 0;
    size_ = 0;
}

void CommandEncoder::clear_and_trim(size_t floor) {
    merge_at_ = kNoMerge;
    has_nop_padding_ = false;
    const size_t used = size_;
    if (capacity_ > floor && capacity_ / 4 > used) {
        reset_and_shrink(used > floor / 2 ? used * 2 : floor);
    } else {
        size_ = 0;
        clear_recent_peak_ = 0;
        clear_low_streak_ = 0;
    }
}

void CommandEncoder::clear_and_trim_burst(size_t steady_floor, size_t burst_threshold, size_t burst_retain) {
    if (capacity_ > burst_threshold) {
        const size_t target = (size_ <= steady_floor) ? steady_floor : std::max(steady_floor, burst_retain);
        reset_and_shrink(target);
        return;
    }
    clear_and_trim(steady_floor);
}

void CommandEncoder::shrink_tail_to_fit(size_t min_retain_bytes) noexcept {
    if (data_ == nullptr || capacity_ == 0) {
        return;
    }
    const size_t wanted = std::max(size_, min_retain_bytes);
    if (wanted == 0) {
        reset_and_shrink(0);
        return;
    }
    constexpr size_t kAlign = kMinCapacity;
    const size_t target = (wanted <= std::numeric_limits<size_t>::max() - (kAlign - 1u))
                              ? ((wanted + (kAlign - 1u)) & ~(kAlign - 1u))
                              : wanted;
    if (target >= capacity_) {
        return;
    }
    void* shrunk = std::realloc(data_, target);
    if (shrunk != nullptr) {
        data_ = static_cast<uint8_t*>(shrunk);
        note_capacity(capacity_, target);
        capacity_ = target;
        clear_recent_peak_ = 0;
        clear_low_streak_ = 0;
    }
}

void CommandEncoder::write_buffer_merging(uint32_t id, uint32_t dst_offset, const void* data, uint32_t data_len,
                                          const std::source_location& loc) {
    if (data != nullptr && data_len != 0 && merge_at_ < size_ &&
        size_ - merge_at_ >= sizeof(GpuPacketHeader) + sizeof(GpuWriteBufferPayload)) {
        GpuPacketHeader header{};
        GpuWriteBufferPayload last{};
        std::memcpy(&header, data_ + merge_at_, sizeof(header));
        std::memcpy(&last, data_ + merge_at_ + sizeof(header), sizeof(last));
        // Still the last packet, a WriteBuffer of `id` ending where this write starts.
        if (header.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer) &&
            merge_at_ + sizeof(header) + header.payload_bytes == size_ &&
            header.payload_bytes == sizeof(last) + last.data_len && last.id == id &&
            uint64_t{last.dst_offset} + last.data_len == dst_offset &&
            uint64_t{last.data_len} + data_len <= kMaxMergedWriteBytes) {
            ring_bytes::note_site(loc, static_cast<uint16_t>(GpuOpcode::WriteBuffer), id, dst_offset, data, data_len);
            const size_t at = merge_at_;
            std::memcpy(reserve_append(data_len), data, data_len);
            header.payload_bytes += data_len;
            last.data_len += data_len;
            std::memcpy(data_ + at, &header, sizeof(header));
            std::memcpy(data_ + at + sizeof(header), &last, sizeof(last));
            return;
        }
    }
    const size_t at = size_;
    write_buffer(id, dst_offset, data, data_len, loc);
    merge_at_ = at;
}

void CommandEncoder::append_raw(const void* bytes, size_t byte_size) {
    if (bytes == nullptr || byte_size == 0) {
        return;
    }
    // Guard against appending a slice from our own buffer across a reallocation.
    const auto src_addr = reinterpret_cast<uintptr_t>(bytes);
    const auto base_addr = reinterpret_cast<uintptr_t>(data_);
    if (data_ != nullptr && src_addr >= base_addr && src_addr < base_addr + capacity_) {
        const size_t src_offset = static_cast<size_t>(src_addr - base_addr);
        uint8_t* dst = reserve_append(byte_size);
        std::memmove(dst, data_ + src_offset, byte_size);
        return;
    }
    uint8_t* dst = reserve_append(byte_size);
    std::memcpy(dst, bytes, byte_size);
}

void CommandEncoder::grow_append(size_t extra_bytes) {
    if (extra_bytes > std::numeric_limits<size_t>::max() - size_) [[unlikely]] {
        std::abort();
    }
    grow_for(size_ + extra_bytes);
}

void CommandEncoder::grow_for(size_t required_capacity) {
    if (required_capacity <= capacity_) {
        return;
    }
    constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
    constexpr size_t kMaxPow2 = (kMaxSize >> 1) + 1u;
    size_t new_cap = 0;
    if (capacity_ >= kLargeGrowThreshold || required_capacity > kLargeGrowThreshold) {
        const size_t half = capacity_ / 2u;
        const size_t grown = (capacity_ <= kMaxSize - half) ? (capacity_ + half) : kMaxSize;
        const size_t target = std::max(required_capacity, grown);
        const size_t q = kLargeGrowQuantum;
        new_cap = (target <= kMaxSize - (q - 1u)) ? ((target + (q - 1u)) & ~(q - 1u)) : target;
    } else {
        size_t target = std::max(required_capacity, kMinCapacity);
        if (capacity_ > 0 && capacity_ <= kMaxSize / 2u) {
            target = std::max(target, capacity_ * 2u);
        }
        new_cap = (target <= kMaxPow2) ? std::bit_ceil(target) : required_capacity;
    }
    void* new_mem = std::realloc(data_, new_cap);
    if (new_mem == nullptr) [[unlikely]] {
        std::abort();
    }
    data_ = static_cast<uint8_t*>(new_mem);
    note_capacity(capacity_, new_cap);
    capacity_ = new_cap;
    clear_recent_peak_ = 0;
    clear_low_streak_ = 0;
}

void CommandEncoder::write_packet_with_tail(
    GpuOpcode opcode,
    const void* head,
    uint32_t head_bytes,
    const void* tail,
    uint32_t tail_bytes) {
    const uint32_t safe_head_bytes = (head != nullptr) ? head_bytes : 0u;
    const uint32_t safe_tail_bytes = (tail != nullptr) ? tail_bytes : 0u;
    if (safe_head_bytes > std::numeric_limits<uint32_t>::max() - safe_tail_bytes) [[unlikely]] {
        return;
    }
    const uint32_t payload_bytes = safe_head_bytes + safe_tail_bytes;
    if (static_cast<size_t>(payload_bytes) >
        std::numeric_limits<size_t>::max() - sizeof(GpuPacketHeader)) [[unlikely]] {
        std::abort();
    }

    const GpuPacketHeader header{
        static_cast<uint16_t>(opcode),
        0,
        payload_bytes,
    };

    const size_t total_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(payload_bytes);
    ring_oversize::check(opcode, total_bytes);
    uint8_t* dst = reserve_append(total_bytes);
    std::memcpy(dst, &header, sizeof(GpuPacketHeader));
    if (safe_head_bytes > 0) {
        std::memcpy(dst + sizeof(GpuPacketHeader), head, safe_head_bytes);
    }
    if (safe_tail_bytes > 0) {
        std::memcpy(
            dst + sizeof(GpuPacketHeader) + safe_head_bytes,
            tail,
            safe_tail_bytes);
    }
}

void CommandEncoder::nop_padded(uint32_t payload_bytes) {
    if (static_cast<size_t>(payload_bytes) >
        std::numeric_limits<size_t>::max() - sizeof(GpuPacketHeader)) [[unlikely]] {
        std::abort();
    }
    const GpuPacketHeader header{
        static_cast<uint16_t>(GpuOpcode::Nop),
        0,
        payload_bytes,
    };
    const size_t total_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(payload_bytes);
    ring_oversize::check(GpuOpcode::Nop, total_bytes);
    uint8_t* dst = reserve_append(total_bytes);
    std::memcpy(dst, &header, sizeof(GpuPacketHeader));
    if (payload_bytes > 0) {
        std::memset(dst + sizeof(GpuPacketHeader), 0, payload_bytes);
    }
    has_nop_padding_ = true;
}

void CommandEncoder::create_shader_module(
    uint32_t id,
    GpuShaderStage stage,
    std::string_view wgsl_code) {
    if (wgsl_code.size() > std::numeric_limits<uint32_t>::max()) {
        return;
    }
    const auto code_len = static_cast<uint32_t>(wgsl_code.size());
    const GpuCreateShaderModulePayload payload{
        id,
        static_cast<uint32_t>(stage),
        code_len,
        0u,
    };
    emit_pod_with_tail(GpuOpcode::CreateShaderModule, payload, wgsl_code.data(), code_len);
}

void CommandEncoder::create_render_pipeline(
    uint32_t id,
    uint32_t vs_shader_id,
    uint32_t fs_shader_id,
    uint32_t vertex_stride,
    GpuPrimitiveTopology topology,
    uint32_t flags) {
    const GpuCreateRenderPipelinePayload payload{
        id,
        vs_shader_id,
        fs_shader_id,
        vertex_stride,
        static_cast<uint32_t>(topology),
        flags,
    };
    write_pod_packet(GpuOpcode::CreateRenderPipeline, payload);
}

void CommandEncoder::create_texture(
    uint32_t id,
    uint32_t width,
    uint32_t height,
    uint32_t depth_or_layers,
    uint32_t mip_levels,
    GpuTextureFormat format,
    uint32_t usage_flags,
    GpuTextureDimension dimension) {
    const GpuCreateTexturePayload payload{
        id,
        width,
        height,
        depth_or_layers,
        mip_levels,
        static_cast<uint32_t>(format),
        usage_flags,
        static_cast<uint32_t>(dimension),
    };
    write_pod_packet(GpuOpcode::CreateTexture, payload);
}

void CommandEncoder::write_texture(
    uint32_t texture_id,
    uint32_t mip_level,
    uint32_t origin_x,
    uint32_t origin_y,
    uint32_t origin_z,
    uint32_t width,
    uint32_t height,
    uint32_t depth_or_layers,
    uint32_t bytes_per_row,
    uint32_t rows_per_image,
    const void* data,
    uint32_t data_len,
    const std::source_location& loc) {
    const uint32_t actual_len = (data != nullptr) ? data_len : 0u;
    if (actual_len > kMaxWriteTextureDataBytes && bytes_per_row != 0 && rows_per_image != 0) {
        const auto* src = static_cast<const uint8_t*>(data);
        const size_t image_bytes = size_t{rows_per_image} * bytes_per_row;
        if (depth_or_layers > 1) {
            // Whole layers (3D slices) per packet; a single oversized layer splits by rows below.
            const uint32_t step = static_cast<uint32_t>(
                std::clamp<size_t>(kMaxWriteTextureDataBytes / image_bytes, 1, depth_or_layers));
            for (uint32_t z = 0; z < depth_or_layers; z += step) {
                const size_t off = size_t{z} * image_bytes;
                if (off >= actual_len) {
                    break;
                }
                const uint32_t n = std::min(step, depth_or_layers - z);
                const auto len = static_cast<uint32_t>(std::min<size_t>(actual_len - off, size_t{n} * image_bytes));
                write_texture(texture_id, mip_level, origin_x, origin_y, origin_z + z, width, height, n, bytes_per_row,
                              rows_per_image, src + off, len, loc);
            }
            return;
        }
        const uint32_t block_h = height / rows_per_image;  // 1 (texels) or 4 (BC blocks)
        if (height % rows_per_image == 0 && (block_h == 1 || block_h == 4)) {
            const uint32_t step = static_cast<uint32_t>(
                std::clamp<size_t>(kMaxWriteTextureDataBytes / bytes_per_row, 1, rows_per_image));
            for (uint32_t r = 0; r < rows_per_image; r += step) {
                const size_t off = size_t{r} * bytes_per_row;
                if (off >= actual_len) {
                    break;
                }
                const uint32_t n = std::min(step, rows_per_image - r);
                const auto len = static_cast<uint32_t>(std::min<size_t>(actual_len - off, size_t{n} * bytes_per_row));
                write_texture(texture_id, mip_level, origin_x, origin_y + r * block_h, origin_z, width, n * block_h, 1u,
                              bytes_per_row, n, src + off, len, loc);
            }
            return;
        }
    }
    ring_bytes::note_site(loc, static_cast<uint16_t>(GpuOpcode::WriteTexture), texture_id,
                          uint64_t{mip_level} << 48 | uint64_t{origin_z} << 24 | origin_y, data, actual_len);
    const GpuWriteTexturePayload payload{
        texture_id,
        mip_level,
        origin_x,
        origin_y,
        origin_z,
        width,
        height,
        depth_or_layers,
        bytes_per_row,
        rows_per_image,
        actual_len,
        0u,
    };
    emit_pod_with_tail(GpuOpcode::WriteTexture, payload, data, actual_len);
}

void CommandEncoder::create_sampler(
    uint32_t id,
    GpuAddressMode address_u,
    GpuAddressMode address_v,
    GpuAddressMode address_w,
    GpuFilterMode mag_filter,
    GpuFilterMode min_filter,
    GpuFilterMode mipmap_filter,
    uint32_t max_anisotropy) {
    const GpuCreateSamplerPayload payload{
        id,
        static_cast<uint32_t>(address_u),
        static_cast<uint32_t>(address_v),
        static_cast<uint32_t>(address_w),
        static_cast<uint32_t>(mag_filter),
        static_cast<uint32_t>(min_filter),
        static_cast<uint32_t>(mipmap_filter),
        max_anisotropy,
    };
    write_pod_packet(GpuOpcode::CreateSampler, payload);
}

void CommandEncoder::create_bind_group(
    uint32_t id,
    uint32_t pipeline_id,
    uint32_t group_index,
    const GpuBindGroupEntry* entries,
    uint32_t entry_count) {
    const uint32_t actual_count = (entries != nullptr) ? entry_count : 0u;
    if (actual_count > std::numeric_limits<uint32_t>::max() / sizeof(GpuBindGroupEntry)) {
        return;
    }
    const GpuCreateBindGroupPayload payload{
        id,
        pipeline_id,
        group_index,
        actual_count,
    };
    const uint32_t tail_bytes = actual_count * static_cast<uint32_t>(sizeof(GpuBindGroupEntry));
    emit_pod_with_tail(GpuOpcode::CreateBindGroup, payload, entries, tail_bytes);
}

void CommandEncoder::emit_packet(
    GpuOpcode opcode,
    const void* head,
    uint32_t head_bytes,
    const void* tail,
    uint32_t tail_bytes) {
    write_packet_with_tail(opcode, head, head_bytes, tail, tail_bytes);
}

}  // namespace playgta6::gpu
