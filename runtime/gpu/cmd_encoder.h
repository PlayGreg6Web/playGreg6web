#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <source_location>
#include <string_view>
#include <type_traits>

#include "abi/playgta6_abi.h"
#include "gpu/ring_byte_stats.h"
#include "gpu/ring_oversize.h"

namespace playgta6::gpu {

class CommandEncoder {
public:
    static constexpr size_t kMinCapacity = 4096;
    // Hysteresis auto-trim parameters for clear(): buffers above kClearAutoTrimFloor shrink
    // back down to next_pow2(max(2x recent peak, kClearAutoTrimFloor)) after kClearAutoTrimStreak
    // consecutive clears where size <= capacity / 4 (#2419).
    static constexpr size_t kClearAutoTrimFloor = size_t{512} << 10;
    static constexpr uint8_t kClearAutoTrimStreak = 8u;
    // Above kLargeGrowThreshold, grow by 1.5x aligned to kLargeGrowQuantum instead of 2x bit_ceil
    // so multi-hundred-MiB load bursts do not overshoot by 256-512 MiB.
    static constexpr size_t kLargeGrowThreshold = size_t{16} << 20;
    static constexpr size_t kLargeGrowQuantum = size_t{4} << 20;
    // Largest WriteTexture data per packet: write_texture splits bigger uploads into layer / block-row
    // bands. The browser's packet ring (1-4 MiB) cannot take a packet larger than itself; the rest of
    // that batch then goes by postMessage, out of ring order, and a later ring batch (a DestroyResource
    // after Present) can reach the worker before the batch's own SetBindGroup2s (#2419).
    static constexpr uint32_t kMaxWriteTextureDataBytes = 512u * 1024u;

    CommandEncoder() noexcept = default;
    ~CommandEncoder() noexcept;
    CommandEncoder(const CommandEncoder& other);
    CommandEncoder& operator=(const CommandEncoder& other);
    CommandEncoder(CommandEncoder&& other) noexcept;
    CommandEncoder& operator=(CommandEncoder&& other) noexcept;

    void clear() noexcept {
        merge_at_ = kNoMerge;
        has_nop_padding_ = false;
        if (capacity_ > kClearAutoTrimFloor) [[unlikely]] {
            clear_and_maybe_trim();
            return;
        }
        size_ = 0;
    }
    // The next write_buffer_merging starts a packet of its own (ro_pack_reuse.h segment boundary).
    void break_merge() noexcept { merge_at_ = kNoMerge; }
    void reserve(size_t byte_capacity) {
        if (byte_capacity > capacity_) {
            grow_for(byte_capacity);
        }
    }
    void reset_and_shrink(size_t max_retain_bytes = 0);
    // clear(), and gives back what a past burst left: when the capacity is over 4x the recording just
    // cleared and over `floor`, keeps 2x that recording (at least `floor`). A steady recording stays within
    // 2x of its size by doubling, so it is never trimmed and never regrows.
    void clear_and_trim(size_t floor);
    // Burst-aware clear_and_trim: when capacity exceeds `burst_threshold` (e.g. > 2 MiB from a load
    // burst), immediately shrinks down to `steady_floor` (if used <= steady_floor) or `burst_retain`
    // (e.g. 256 KiB); otherwise delegates to clear_and_trim(steady_floor) for zero-alloc steady state.
    void clear_and_trim_burst(size_t steady_floor, size_t burst_threshold, size_t burst_retain);
    // Reclaims unused tail capacity while preserving all recorded bytes [0, size_) intact (safe on
    // closed command lists that may be re-executed before Reset).
    void shrink_tail_to_fit(size_t min_retain_bytes = kMinCapacity) noexcept;
    void append_raw(const void* bytes, size_t byte_size);

    void nop() { write_empty_packet(GpuOpcode::Nop); }
    // A Nop packet carrying `payload_bytes` of zero padding (a patchable placeholder).
    void nop_padded(uint32_t payload_bytes);
    void begin_frame() { write_empty_packet(GpuOpcode::BeginFrame); }
    void clear_color(float r, float g, float b, float a) {
        const GpuClearColorPayload payload{r, g, b, a};
        write_pod_packet(GpuOpcode::ClearColor, payload);
    }
    void create_buffer(uint32_t id, uint32_t usage_flags, uint64_t byte_size) {
        const GpuCreateBufferPayload payload{id, usage_flags, byte_size};
        write_pod_packet(GpuOpcode::CreateBuffer, payload);
    }
    void write_buffer(uint32_t id, uint32_t dst_offset, const void* data, uint32_t data_len,
                      const std::source_location& loc = std::source_location::current()) {
        const uint32_t actual_len = (data != nullptr) ? data_len : 0u;
        ring_bytes::note_site(loc, static_cast<uint16_t>(GpuOpcode::WriteBuffer), id, dst_offset, data, actual_len);
        const GpuWriteBufferPayload payload{id, dst_offset, actual_len, 0u};
        emit_pod_with_tail(GpuOpcode::WriteBuffer, payload, data, actual_len);
    }
    // write_buffer, but when the last packet encoded is a write_buffer_merging WriteBuffer to the same
    // buffer that ends at `dst_offset`, its data is appended to that packet instead (one packet up to
    // kMaxMergedWriteBytes). Only for callers that need no packet boundary between the two writes.
    static constexpr uint32_t kMaxMergedWriteBytes = 64u * 1024u;
    void write_buffer_merging(uint32_t id, uint32_t dst_offset, const void* data, uint32_t data_len,
                              const std::source_location& loc = std::source_location::current());
    void create_shader_module(uint32_t id, GpuShaderStage stage, std::string_view wgsl_code);
    void create_render_pipeline(
        uint32_t id,
        uint32_t vs_shader_id,
        uint32_t fs_shader_id,
        uint32_t vertex_stride,
        GpuPrimitiveTopology topology = GpuPrimitiveTopology::TriangleList,
        uint32_t flags = 0);
    void set_pipeline(uint32_t pipeline_id) {
        const GpuSetPipelinePayload payload{pipeline_id};
        write_pod_packet(GpuOpcode::SetPipeline, payload);
    }
    void set_vertex_buffer(uint32_t slot, uint32_t buffer_id, uint64_t offset = 0) {
        const GpuSetVertexBufferPayload payload{slot, buffer_id, offset};
        write_pod_packet(GpuOpcode::SetVertexBuffer, payload);
    }
    void draw(
        uint32_t vertex_count,
        uint32_t instance_count = 1,
        uint32_t first_vertex = 0,
        uint32_t first_instance = 0) {
        const GpuDrawPayload payload{
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        };
        write_pod_packet(GpuOpcode::Draw, payload);
    }
    void present() { write_empty_packet(GpuOpcode::Present); }
    void destroy_resource(uint32_t id) {
        const GpuDestroyResourcePayload payload{id};
        write_pod_packet(GpuOpcode::DestroyResource, payload);
    }
    void create_texture(
        uint32_t id,
        uint32_t width,
        uint32_t height,
        uint32_t depth_or_layers,
        uint32_t mip_levels,
        GpuTextureFormat format,
        uint32_t usage_flags,
        GpuTextureDimension dimension = GpuTextureDimension::Dim2D);
    // Emits one WriteTexture packet, or several (kMaxWriteTextureDataBytes) covering the same region.
    void write_texture(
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
        const std::source_location& loc = std::source_location::current());
    void create_sampler(
        uint32_t id,
        GpuAddressMode address_u = GpuAddressMode::ClampToEdge,
        GpuAddressMode address_v = GpuAddressMode::ClampToEdge,
        GpuAddressMode address_w = GpuAddressMode::ClampToEdge,
        GpuFilterMode mag_filter = GpuFilterMode::Linear,
        GpuFilterMode min_filter = GpuFilterMode::Linear,
        GpuFilterMode mipmap_filter = GpuFilterMode::Linear,
        uint32_t max_anisotropy = 1);
    void create_bind_group(
        uint32_t id,
        uint32_t pipeline_id,
        uint32_t group_index,
        const GpuBindGroupEntry* entries,
        uint32_t entry_count);
    void set_bind_group(uint32_t group_index, uint32_t bind_group_id) {
        const GpuSetBindGroupPayload payload{group_index, bind_group_id};
        write_pod_packet(GpuOpcode::SetBindGroup, payload);
    }
    void set_index_buffer(
        uint32_t buffer_id,
        GpuIndexFormat index_format = GpuIndexFormat::Uint16,
        uint64_t offset = 0) {
        const GpuSetIndexBufferPayload payload{
            buffer_id,
            static_cast<uint32_t>(index_format),
            offset,
        };
        write_pod_packet(GpuOpcode::SetIndexBuffer, payload);
    }
    void draw_indexed(
        uint32_t index_count,
        uint32_t instance_count = 1,
        uint32_t first_index = 0,
        int32_t base_vertex = 0,
        uint32_t first_instance = 0) {
        const GpuDrawIndexedPayload payload{
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        };
        write_pod_packet(GpuOpcode::DrawIndexed, payload);
    }
    void create_compute_pipeline(uint32_t id, uint32_t cs_shader_id, uint32_t flags = 0) {
        const GpuCreateComputePipelinePayload payload{id, cs_shader_id, flags, 0u};
        write_pod_packet(GpuOpcode::CreateComputePipeline, payload);
    }
    void set_compute_pipeline(uint32_t pipeline_id) {
        const GpuSetComputePipelinePayload payload{pipeline_id};
        write_pod_packet(GpuOpcode::SetComputePipeline, payload);
    }
    void dispatch_compute(uint32_t workgroup_x, uint32_t workgroup_y = 1, uint32_t workgroup_z = 1) {
        const GpuDispatchComputePayload payload{workgroup_x, workgroup_y, workgroup_z};
        write_pod_packet(GpuOpcode::DispatchCompute, payload);
    }
    // DrawIndirect / DrawIndexedIndirect / DispatchIndirect (GpuIndirectPayload).
    void indirect(GpuOpcode opcode, uint32_t buffer_id, uint64_t offset) {
        const GpuIndirectPayload payload{buffer_id, 0u, offset};
        write_pod_packet(opcode, payload);
    }
    // Tight inline emitters for hot POD / empty / POD+tail packets (exact same wire layout as emit_packet).
    void emit_empty(GpuOpcode opcode) { write_empty_packet(opcode); }
    template <typename T>
    void emit_pod(GpuOpcode opcode, const T& payload) {
        write_pod_packet(opcode, payload);
    }
    template <typename T>
    void emit_pod_with_tail(GpuOpcode opcode, const T& head, const void* tail, uint32_t tail_bytes) {
        static_assert(std::is_trivially_copyable_v<T>);
        static_assert(sizeof(T) <= 0xFFFFFFFFu);
        const uint32_t safe_tail_bytes = (tail != nullptr) ? tail_bytes : 0u;
        constexpr uint32_t kHeadBytes = static_cast<uint32_t>(sizeof(T));
        if (safe_tail_bytes > std::numeric_limits<uint32_t>::max() - kHeadBytes) [[unlikely]] {
            return;
        }
        const uint32_t payload_bytes = kHeadBytes + safe_tail_bytes;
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
        std::memcpy(dst + sizeof(GpuPacketHeader), &head, sizeof(T));
        if (safe_tail_bytes > 0) {
            std::memcpy(dst + sizeof(GpuPacketHeader) + sizeof(T), tail, safe_tail_bytes);
        }
    }
    // Generic packet for opcodes without a dedicated method: payload = `head` followed by `tail`.
    void emit_packet(
        GpuOpcode opcode,
        const void* head,
        uint32_t head_bytes,
        const void* tail = nullptr,
        uint32_t tail_bytes = 0);

    const uint8_t* data() const noexcept { return data_; }
    // Overwrites `bytes` already-encoded bytes at `offset` (false when out of range).
    bool patch(size_t offset, const void* bytes, size_t size) noexcept {
        if (offset > size_ || size > size_ - offset) [[unlikely]] {
            return false;
        }
        if (size != 0) {
            if (bytes == nullptr) [[unlikely]] {
                return false;
            }
            std::memcpy(data_ + offset, bytes, size);
        }
        return true;
    }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return capacity_; }
    bool empty() const noexcept { return size_ == 0; }
    bool has_nop_padding() const noexcept { return has_nop_padding_; }

private:
    uint8_t* reserve_append(size_t extra_bytes) {
        if (extra_bytes > capacity_ - size_) [[unlikely]] {
            grow_append(extra_bytes);
        }
        uint8_t* dst = data_ + size_;
        size_ += extra_bytes;
        return dst;
    }

    void grow_append(size_t extra_bytes);
    void grow_for(size_t required_capacity);
    void clear_and_maybe_trim() noexcept;

    void write_empty_packet(GpuOpcode opcode) {
        const GpuPacketHeader header{
            static_cast<uint16_t>(opcode),
            0,
            0,
        };
        uint8_t* dst = reserve_append(sizeof(GpuPacketHeader));
        std::memcpy(dst, &header, sizeof(GpuPacketHeader));
    }

    template <typename T>
    void write_pod_packet(GpuOpcode opcode, const T& payload) {
        static_assert(std::is_trivially_copyable_v<T>);
        static_assert(sizeof(T) <= 0xFFFFFFFFu);
        const GpuPacketHeader header{
            static_cast<uint16_t>(opcode),
            0,
            static_cast<uint32_t>(sizeof(T)),
        };
        uint8_t* dst = reserve_append(sizeof(GpuPacketHeader) + sizeof(T));
        std::memcpy(dst, &header, sizeof(GpuPacketHeader));
        std::memcpy(dst + sizeof(GpuPacketHeader), &payload, sizeof(T));
    }

    void write_packet_with_tail(
        GpuOpcode opcode,
        const void* head,
        uint32_t head_bytes,
        const void* tail,
        uint32_t tail_bytes);

    static constexpr size_t kNoMerge = ~size_t{0};

    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
    size_t clear_recent_peak_ = 0;
    uint8_t clear_low_streak_ = 0;
    bool has_nop_padding_ = false;
    size_t merge_at_ = kNoMerge;  // the last write_buffer_merging packet's header offset
};

}  // namespace playgta6::gpu
