#include "gpu/st_spill_bridge.h"

#include <algorithm>
#include <limits>

#include "gpu/pso_cache.h"

namespace playgta6::gpu::st_spill {

bool is_native_storage_writable_format(uint8_t wgpu_format, uint32_t features) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(wgpu_format)) {
        // Core WebGPU storage-writable formats (always supported without optional features).
        case F::Rgba8Unorm:
        case F::Rgba8Snorm:
        case F::Rgba8Uint:
        case F::Rgba8Sint:
        case F::Rgba16Uint:
        case F::Rgba16Sint:
        case F::Rgba16Float:
        case F::R32Uint:
        case F::R32Sint:
        case F::R32Float:
        case F::Rg32Uint:
        case F::Rg32Sint:
        case F::Rg32Float:
        case F::Rgba32Uint:
        case F::Rgba32Sint:
        case F::Rgba32Float:
            return true;
        // bgra8unorm-storage optional feature.
        case F::Bgra8Unorm:
            return (features & pso::WgpuFeature::Bgra8UnormStorage) != 0;
        // texture-formats-tier1 optional feature.
        case F::R8Unorm:
        case F::R8Snorm:
        case F::R8Uint:
        case F::R8Sint:
        case F::Rg8Unorm:
        case F::Rg8Snorm:
        case F::Rg8Uint:
        case F::Rg8Sint:
        case F::R16Unorm:
        case F::R16Snorm:
        case F::R16Uint:
        case F::R16Sint:
        case F::R16Float:
        case F::Rg16Unorm:
        case F::Rg16Snorm:
        case F::Rg16Uint:
        case F::Rg16Sint:
        case F::Rg16Float:
        case F::Rgba16Unorm:
        case F::Rgba16Snorm:
        case F::Rgb10a2Uint:
        case F::Rgb10a2Unorm:
        case F::Rg11b10Ufloat:
            return (features & pso::WgpuFeature::TextureFormatsTier1) != 0;
        default:
            return false;
    }
}

ScatterScalarKind scatter_scalar_kind(uint8_t wgpu_format) noexcept {
    using F = pso::WgpuTextureFormat;
    switch (static_cast<F>(wgpu_format)) {
        case F::R8Uint:
        case F::Rg8Uint:
        case F::Rgba8Uint:
        case F::R16Uint:
        case F::Rg16Uint:
        case F::Rgba16Uint:
        case F::R32Uint:
        case F::Rg32Uint:
        case F::Rgba32Uint:
        case F::Rgb10a2Uint:
            return ScatterScalarKind::Uint;
        case F::R8Sint:
        case F::Rg8Sint:
        case F::Rgba8Sint:
        case F::R16Sint:
        case F::Rg16Sint:
        case F::Rgba16Sint:
        case F::R32Sint:
        case F::Rg32Sint:
        case F::Rgba32Sint:
            return ScatterScalarKind::Sint;
        default:
            return ScatterScalarKind::Float;
    }
}

void build_spill_plan(std::span<const ResolvedTarget> targets,
                      SpillPlan* out,
                      uint64_t max_entry_bytes,
                      uint64_t max_total_bytes) {
    if (out == nullptr) {
        return;
    }
    out->clear();
    const uint32_t m = static_cast<uint32_t>(targets.size());
    out->entry_count = m;
    const uint32_t header_words = header_words_for_entries(m);
    out->header_words.assign(header_words, 0u);
    out->dirty_start_word = header_words;

    const uint64_t max_words_u64 =
        std::min<uint64_t>(max_total_bytes / 4ull, uint64_t{UINT32_MAX} - kDataAlignWords);
    const uint64_t max_entry_words_u64 = max_entry_bytes / 4ull;

    // Pass 1: validate targets, enforce entry & total word caps, and accumulate contiguous dirty &
    // data region sizes without allocating any temporary buffers.
    uint64_t accum_dirty_words = 0;
    uint64_t accum_data_words = 0;
    for (uint32_t slot = 0; slot < m; ++slot) {
        const ResolvedTarget& t = targets[slot];
        if (t.texture_id == 0 || t.width == 0 || t.height == 0 || t.depth == 0 || t.scatter_format == 0) {
            ++out->zero_entries;
            continue;
        }
        const uint64_t wh = uint64_t{t.width} * uint64_t{t.height};
        if (wh > (uint64_t{UINT32_MAX} / kWordsPerTexel) || t.depth > (uint64_t{UINT32_MAX} / kWordsPerTexel)) {
            ++out->zero_entries;
            continue;
        }
        const uint64_t texels = wh * uint64_t{t.depth};
        if (texels == 0 || texels > (uint64_t{UINT32_MAX} / kWordsPerTexel)) {
            ++out->zero_entries;
            continue;
        }
        const uint64_t data_words = texels * kWordsPerTexel;
        const uint64_t dirty_words = (texels + 31ull) / 32ull;
        const uint64_t aligned_dirty_words = align_up_u64(dirty_words, kDataAlignWords);
        const uint64_t slot_words = aligned_dirty_words + data_words;
        if (slot_words > max_entry_words_u64) {
            ++out->zero_entries;
            continue;
        }
        const uint64_t next_total_words =
            uint64_t{header_words} + accum_dirty_words + aligned_dirty_words + accum_data_words + data_words;
        if (next_total_words > max_words_u64) {
            ++out->zero_entries;
            continue;
        }

        ScatterOp op{};
        op.slot = slot;
        op.texture_id = t.texture_id;
        op.intermediate_texture_id = t.intermediate_texture_id;
        op.width = t.width;
        op.height = t.height;
        op.depth = t.depth;
        op.mip = t.mip;
        op.base_layer = t.base_layer;
        op.dirty_word_count = static_cast<uint32_t>(dirty_words);
        op.view_dimension = t.view_dimension;
        op.scatter_format = t.scatter_format;
        op.target_format = t.target_format;
        op.needs_render_out = t.needs_render_out;
        op.depth_twin = t.depth_twin;
        op.stencil_twin = t.stencil_twin;
        op.depth_unorm16 = t.depth_unorm16;
        out->scatters.push_back(op);

        accum_dirty_words += aligned_dirty_words;
        accum_data_words += data_words;
        ++out->live_entries;
    }

    // Pass 2: assign contiguous dirty bitmask bases immediately after the header and 4-word-aligned
    // data payload bases immediately after the dirty region, then populate the 8-word headers.
    out->total_dirty_words = static_cast<uint32_t>(accum_dirty_words);
    out->data_start_word = out->dirty_start_word + out->total_dirty_words;

    uint32_t dirty_cursor = out->dirty_start_word;
    uint32_t data_cursor = out->data_start_word;
    for (ScatterOp& op : out->scatters) {
        const uint32_t aligned_dirty = align_up_u32(op.dirty_word_count, kDataAlignWords);
        const uint32_t data_words = op.width * op.height * op.depth * kWordsPerTexel;
        op.dirty_word_base = dirty_cursor;
        op.data_word_base = data_cursor;
        dirty_cursor += aligned_dirty;
        data_cursor += data_words;

        const size_t hdr = static_cast<size_t>(op.slot) * kHeaderWordsPerSlot;
        out->header_words[hdr + 0u] = op.width;
        out->header_words[hdr + 1u] = op.height;
        out->header_words[hdr + 2u] = op.depth;
        out->header_words[hdr + 3u] = op.data_word_base;
        out->header_words[hdr + 4u] = op.dirty_word_base;
        out->header_words[hdr + 5u] = 0u;
        out->header_words[hdr + 6u] = 0u;
        out->header_words[hdr + 7u] = 0u;
    }

    out->total_words = std::max<uint32_t>(data_cursor, kMinSliceBytes / 4u);
    out->total_bytes = static_cast<uint64_t>(out->total_words) * 4ull;
}

SpillBufferPool::SpillBufferPool(PoolConfig config) noexcept : config_(config) {
    if (config_.max_slabs == 0u) {
        config_.max_slabs = 1u;
    }
    if (config_.max_slab_bytes < kSliceAlignBytes) {
        config_.max_slab_bytes = kSliceAlignBytes;
    }
    if (config_.max_total_bytes < config_.max_slab_bytes) {
        config_.max_total_bytes = config_.max_slab_bytes;
    }
    config_.initial_slab_bytes =
        std::clamp(align_up_u64(std::max<uint64_t>(config_.initial_slab_bytes, kSliceAlignBytes), kSliceAlignBytes),
                   uint64_t{kSliceAlignBytes}, config_.max_slab_bytes);
}

uint64_t SpillBufferPool::choose_slab_capacity(uint64_t min_bytes) const noexcept {
    uint64_t cap = config_.initial_slab_bytes;
    while (cap < min_bytes && cap < config_.max_slab_bytes) {
        const uint64_t doubled = cap <= (config_.max_slab_bytes / 2ull) ? (cap * 2ull) : config_.max_slab_bytes;
        if (doubled <= cap) {
            break;
        }
        cap = doubled;
    }
    cap = std::max(cap, align_up_u64(min_bytes, kSliceAlignBytes));
    return std::min(cap, config_.max_slab_bytes);
}

size_t SpillBufferPool::find_oldest_slab_index() const noexcept {
    size_t best = 0;
    for (size_t i = 1; i < slabs_.size(); ++i) {
        if (slabs_[i].last_use_tick < slabs_[best].last_use_tick) {
            best = i;
        }
    }
    return best;
}

Slice SpillBufferPool::allocate_slice(uint64_t required_bytes,
                                      const std::function<uint32_t()>& alloc_id,
                                      const std::function<void(uint32_t id, uint64_t byte_size)>& emit_create,
                                      std::vector<uint32_t>* retired_buffers,
                                      bool* out_wrapped) {
    if (out_wrapped != nullptr) {
        *out_wrapped = false;
    }
    const uint64_t bind_size = align_up_u64(std::max<uint64_t>(required_bytes, kMinSliceBytes), 16ull);
    const uint64_t stride = align_up_u64(bind_size, kSliceAlignBytes);
    if (stride > config_.max_slab_bytes || stride > config_.max_total_bytes) {
        return {};
    }

    auto commit_from_slab = [&](size_t idx) -> Slice {
        Slab& slab = slabs_[idx];
        const uint64_t off = slab.cursor;
        slab.cursor += stride;
        slab.last_use_tick = ++use_tick_;
        active_slab_ = idx;
        ++slices_allocated_;
        return Slice{slab.buffer_id, off, bind_size};
    };

    // 1. Fast path: active slab has room.
    if (!slabs_.empty() && active_slab_ < slabs_.size()) {
        const Slab& cur = slabs_[active_slab_];
        if (cur.cursor + stride <= cur.capacity) {
            return commit_from_slab(active_slab_);
        }
    }

    // 2. Scan existing slabs for one with remaining space.
    for (size_t offset = 1; offset <= slabs_.size(); ++offset) {
        const size_t idx = (active_slab_ + offset) % slabs_.size();
        if (slabs_[idx].cursor + stride <= slabs_[idx].capacity) {
            return commit_from_slab(idx);
        }
    }

    // 3. Allocate a new slab if under both slab-count and total-byte caps.
    const uint64_t desired_cap = choose_slab_capacity(stride);
    if (slabs_.size() < config_.max_slabs && total_bytes_ + stride <= config_.max_total_bytes) {
        const uint64_t room = config_.max_total_bytes - total_bytes_;
        const uint64_t cap = std::max(stride, std::min(desired_cap, align_up_u64(room, kSliceAlignBytes)));
        if (cap <= room) {
            const uint32_t id = alloc_id ? alloc_id() : 0u;
            if (id == 0u) {
                return {};
            }
            if (emit_create) {
                emit_create(id, cap);
            }
            Slab slab{};
            slab.buffer_id = id;
            slab.capacity = cap;
            slab.cursor = 0;
            slab.last_use_tick = 0;
            slabs_.push_back(slab);
            total_bytes_ += cap;
            ++buffers_created_;
            return commit_from_slab(slabs_.size() - 1u);
        }
    }

    // 4. Pool is at capacity: wrap to the oldest slab large enough to hold `stride`.
    size_t wrap_idx = SIZE_MAX;
    for (size_t i = 0; i < slabs_.size(); ++i) {
        if (slabs_[i].capacity >= stride &&
            (wrap_idx == SIZE_MAX || slabs_[i].last_use_tick < slabs_[wrap_idx].last_use_tick)) {
            wrap_idx = i;
        }
    }
    if (wrap_idx != SIZE_MAX) {
        slabs_[wrap_idx].cursor = 0;
        ++pool_wraps_;
        if (out_wrapped != nullptr) {
            *out_wrapped = true;
        }
        return commit_from_slab(wrap_idx);
    }

    // 5. No existing slab is large enough: retire oldest slabs until within caps and create one larger slab.
    while (!slabs_.empty() &&
           (slabs_.size() >= config_.max_slabs || total_bytes_ + desired_cap > config_.max_total_bytes)) {
        const size_t victim = find_oldest_slab_index();
        if (retired_buffers != nullptr) {
            retired_buffers->push_back(slabs_[victim].buffer_id);
        }
        total_bytes_ -= slabs_[victim].capacity;
        slabs_.erase(slabs_.begin() + static_cast<ptrdiff_t>(victim));
        ++buffers_retired_;
        if (active_slab_ >= slabs_.size()) {
            active_slab_ = 0;
        }
    }
    const uint64_t final_cap = std::min(desired_cap, config_.max_total_bytes - total_bytes_);
    if (final_cap < stride) {
        return {};
    }
    const uint32_t id = alloc_id ? alloc_id() : 0u;
    if (id == 0u) {
        return {};
    }
    if (emit_create) {
        emit_create(id, final_cap);
    }
    Slab slab{};
    slab.buffer_id = id;
    slab.capacity = final_cap;
    slab.cursor = 0;
    slab.last_use_tick = 0;
    slabs_.push_back(slab);
    total_bytes_ += final_cap;
    ++buffers_created_;
    ++pool_wraps_;
    if (out_wrapped != nullptr) {
        *out_wrapped = true;
    }
    return commit_from_slab(slabs_.size() - 1u);
}

void SpillBufferPool::begin_frame(const std::unordered_set<uint32_t>* pinned_buffers) noexcept {
    bool any_reset = false;
    for (Slab& slab : slabs_) {
        if (pinned_buffers != nullptr && pinned_buffers->count(slab.buffer_id) != 0) {
            continue;
        }
        if (slab.cursor != 0) {
            slab.cursor = 0;
            any_reset = true;
        }
    }
    if (any_reset) {
        ++frame_resets_;
    }
}

void SpillBufferPool::release_all(std::vector<uint32_t>* retired_buffers) {
    for (const Slab& slab : slabs_) {
        if (retired_buffers != nullptr && slab.buffer_id != 0u) {
            retired_buffers->push_back(slab.buffer_id);
        }
        ++buffers_retired_;
    }
    slabs_.clear();
    active_slab_ = 0;
    total_bytes_ = 0;
}

PoolStats SpillBufferPool::stats() const noexcept {
    PoolStats s{};
    s.buffers_created = buffers_created_;
    s.buffers_retired = buffers_retired_;
    s.slices_allocated = slices_allocated_;
    s.pool_wraps = pool_wraps_;
    s.frame_resets = frame_resets_;
    s.live_slabs = slabs_.size();
    s.live_bytes = total_bytes_;
    return s;
}

const char* clear_dirty_shader_wgsl() noexcept {
    return R"(struct StSpillClearParams {
    dst_word_offset: u32,
    word_count: u32,
    stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: StSpillClearParams;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_len = arrayLength(&dst);
    let stride = max(params.stride, 64u);
    var i = gid.x;
    loop {
        if (i >= params.word_count) {
            break;
        }
        let d = params.dst_word_offset + i;
        if (d < dst_len) {
            dst[d] = 0u;
        }
        i = i + stride;
    }
}
)";
}

std::string scatter_shader_wgsl(uint8_t dst_storage_format, uint8_t view_dimension) {
    const char* fmt = pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(dst_storage_format));
    if (fmt == nullptr) {
        fmt = "rgba8unorm";
    }
    const bool is_3d = view_dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
    const ScatterScalarKind scalar = scatter_scalar_kind(dst_storage_format);
    const char* val_expr = scalar == ScatterScalarKind::Uint   ? "raw"
                           : scalar == ScatterScalarKind::Sint ? "bitcast<vec4<i32>>(raw)"
                                                               : "bitcast<vec4<f32>>(raw)";
    std::string s;
    s.reserve(768);
    s += "struct StSpillScatterParams {\n"
         "    width: u32,\n"
         "    height: u32,\n"
         "    depth: u32,\n"
         "    data_word_base: u32,\n"
         "    dirty_word_base: u32,\n"
         "    _pad0: u32,\n"
         "    _pad1: u32,\n"
         "    _pad2: u32,\n"
         "};\n\n"
         "@group(0) @binding(0) var<uniform> params: StSpillScatterParams;\n"
         "@group(0) @binding(1) var<storage, read> spill: array<u32>;\n"
         "@group(0) @binding(2) var dst_uav: ";
    s += is_3d ? "texture_storage_3d<" : "texture_storage_2d<";
    s += fmt;
    s += ", write>;\n\n"
         "@compute @workgroup_size(8, 8, 1)\n"
         "fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
         "    if (gid.x >= params.width || gid.y >= params.height || gid.z >= params.depth) {\n"
         "        return;\n"
         "    }\n"
         "    let idx: u32 = (gid.z * params.height + gid.y) * params.width + gid.x;\n"
         "    let dirty_word: u32 = spill[params.dirty_word_base + (idx >> 5u)];\n"
         "    if (((dirty_word >> (idx & 31u)) & 1u) == 0u) {\n"
         "        return;\n"
         "    }\n"
         "    let off: u32 = params.data_word_base + idx * 4u;\n"
         "    let raw: vec4<u32> = vec4<u32>(\n"
         "        spill[off + 0u],\n"
         "        spill[off + 1u],\n"
         "        spill[off + 2u],\n"
         "        spill[off + 3u],\n"
         "    );\n"
         "    textureStore(dst_uav, ";
    s += is_3d ? "gid, " : "gid.xy, ";
    s += val_expr;
    s += ");\n}\n";
    return s;
}

uint32_t clear_dispatch_workgroups(uint32_t word_count) noexcept {
    if (word_count == 0u) {
        return 0u;
    }
    const uint32_t groups = (word_count + (kClearWorkgroupSize - 1u)) / kClearWorkgroupSize;
    return std::min(groups, kMaxWorkgroupsPerDim);
}

void emit_header_write(CommandEncoder& encoder, const Slice& slice, const SpillPlan& plan) {
    if (!slice.valid() || slice.byte_offset > uint64_t{UINT32_MAX}) {
        return;
    }
    const uint32_t dst_off = static_cast<uint32_t>(slice.byte_offset);
    if (plan.header_words.empty()) {
        static constexpr uint32_t kZeroHeader[kHeaderWordsPerSlot] = {};
        encoder.write_buffer(slice.buffer_id, dst_off, kZeroHeader, sizeof(kZeroHeader));
        return;
    }
    const uint32_t header_bytes = static_cast<uint32_t>(plan.header_words.size() * sizeof(uint32_t));
    encoder.write_buffer(slice.buffer_id, dst_off, plan.header_words.data(), header_bytes);
}

void emit_inline_dirty_clear(CommandEncoder& encoder, const Slice& slice, const SpillPlan& plan) {
    if (!slice.valid() || plan.total_dirty_words == 0u) {
        return;
    }
    const uint64_t dirty_bytes = plan.total_dirty_bytes();
    const uint64_t dst_off64 = slice.byte_offset + static_cast<uint64_t>(plan.dirty_start_word) * 4ull;
    if (dirty_bytes > kInlineZeroClearThresholdBytes || dst_off64 > uint64_t{UINT32_MAX}) {
        return;
    }
    static constexpr uint32_t kZeros[kInlineZeroClearThresholdBytes / sizeof(uint32_t)] = {};
    encoder.write_buffer(slice.buffer_id, static_cast<uint32_t>(dst_off64), kZeros,
                         static_cast<uint32_t>(dirty_bytes));
}

void emit_clear_dispatch(CommandEncoder& encoder,
                         uint32_t clear_pipeline_id,
                         uint32_t clear_bind_group_id,
                         uint32_t params_ring_id,
                         uint32_t params_ring_offset,
                         uint32_t abs_dirty_word_offset,
                         uint32_t dirty_word_count) {
    if (dirty_word_count == 0u || clear_pipeline_id == 0u || clear_bind_group_id == 0u || params_ring_id == 0u) {
        return;
    }
    const uint32_t groups = clear_dispatch_workgroups(dirty_word_count);
    ClearPassParams params{};
    params.dst_word_offset = abs_dirty_word_offset;
    params.word_count = dirty_word_count;
    params.stride = groups * kClearWorkgroupSize;
    encoder.write_buffer(params_ring_id, params_ring_offset, &params, sizeof(params));
    encoder.set_compute_pipeline(clear_pipeline_id);
    const GpuSetBindGroup2Payload set{0u, clear_bind_group_id, 1u, 0u};
    encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, &params_ring_offset, sizeof(params_ring_offset));
    encoder.dispatch_compute(groups, 1u, 1u);
}

void emit_scatter_dispatch(CommandEncoder& encoder,
                           uint32_t scatter_pipeline_id,
                           uint32_t scatter_bind_group_id,
                           uint32_t params_ring_id,
                           uint32_t params_ring_offset,
                           uint32_t slice_word_base,
                           const ScatterOp& op) {
    if (op.width == 0u || op.height == 0u || op.depth == 0u || scatter_pipeline_id == 0u ||
        scatter_bind_group_id == 0u || params_ring_id == 0u) {
        return;
    }
    ScatterPassParams params{};
    params.width = op.width;
    params.height = op.height;
    params.depth = op.depth;
    params.data_word_base = slice_word_base + op.data_word_base;
    params.dirty_word_base = slice_word_base + op.dirty_word_base;
    encoder.write_buffer(params_ring_id, params_ring_offset, &params, sizeof(params));
    encoder.set_compute_pipeline(scatter_pipeline_id);
    const GpuSetBindGroup2Payload set{0u, scatter_bind_group_id, 1u, 0u};
    encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, &params_ring_offset, sizeof(params_ring_offset));
    const uint32_t gx = (op.width + kScatterWorkgroupX - 1u) / kScatterWorkgroupX;
    const uint32_t gy = (op.height + kScatterWorkgroupY - 1u) / kScatterWorkgroupY;
    encoder.dispatch_compute(gx, gy, op.depth);
}

}  // namespace playgta6::gpu::st_spill
