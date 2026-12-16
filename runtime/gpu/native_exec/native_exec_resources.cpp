// NativeExecutor::Impl translation unit: native_exec_resources.cpp
#include "gpu/native_exec/native_executor_encoder.h"
#include "gpu/native_exec/cube_array_pack.h"

namespace playgta6::gpu::native_exec {

// _handleCreateBuffer: re-creating an id replaces the buffer.
void NativeExecutor::Impl::create_buffer(const GpuCreateBufferPayload& c) {
    wgpu::BufferDescriptor bd{};
    bd.size = c.byte_size;
    bd.usage = static_cast<wgpu::BufferUsage>(c.usage_flags);
    // A storage or uniform buffer can be copied (aliasing read-only view, ro_pack, dyn_heap, CopyBuffer).
    if ((c.usage_flags & 0xC0u) && !(bd.usage & wgpu::BufferUsage::MapRead)) bd.usage |= wgpu::BufferUsage::CopySrc;
    // --dump-inputs copies whatever a dumped draw binds (a mappable-for-read buffer may not be a copy source).
    if (!options.dump_inputs.empty() && !(bd.usage & wgpu::BufferUsage::MapRead)) bd.usage |= wgpu::BufferUsage::CopySrc;
    // ... and it can be read as a uniform: D3D12 root CBVs address any buffer, and a bind group layout
    // entry of type uniform over a buffer without the usage is a validation error.
    bd.usage |= static_cast<wgpu::BufferUsage>(buffer_usage_with_uniform(c.usage_flags));
    BufferEntry e;
    e.buffer = device.CreateBuffer(&bd);
    e.size = c.byte_size;
    e.usage = c.usage_flags;  // the title's flags: worker-parity checks read these
    buffers[c.id] = std::move(e);
}

// _handleWriteBuffer (+ staging_pool.js stageBufferUpload). Both paths land on the queue before
// the frame's passes, which are encoded at Present, exactly like the worker's.
void NativeExecutor::Impl::write_buffer(const Packet& p) {
    const uint32_t id = read_payload<uint32_t>(p);
    auto it = buffers.find(id);
    if (it == buffers.end()) return;
    const WriteBufferPlan plan = plan_write_buffer(p, it->second.size);
    switch (plan.path) {
        case WriteBufferPath::Skip:
            return;
        case WriteBufferPath::Padded: {
            if (plan.copy_size == plan.data_len) {
                queue.WriteBuffer(it->second.buffer, plan.dst_offset, plan.data, plan.data_len);
            } else {
                std::vector<uint8_t> padded(plan.copy_size, 0);
                std::memcpy(padded.data(), plan.data, plan.data_len);
                queue.WriteBuffer(it->second.buffer, plan.dst_offset, padded.data(), padded.size());
            }
            pending_queue_write_bytes += plan.copy_size;
            if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                flush_pending_queue_uploads(/*trim_after=*/true);
            }
            return;
        }
        case WriteBufferPath::Direct: {
            if (plan.data_len > kMaxDirectWriteChunkBytes) {
                for (uint64_t off = 0; off < plan.data_len; off += kMaxDirectWriteChunkBytes) {
                    const uint64_t n = std::min<uint64_t>(kMaxDirectWriteChunkBytes, plan.data_len - off);
                    queue.WriteBuffer(it->second.buffer, plan.dst_offset + off, plan.data + off, n);
                    pending_queue_write_bytes += n;
                    if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                        flush_pending_queue_uploads(/*trim_after=*/true);
                    }
                }
            } else {
                queue.WriteBuffer(it->second.buffer, plan.dst_offset, plan.data, plan.data_len);
                pending_queue_write_bytes += plan.data_len;
                if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                    flush_pending_queue_uploads(/*trim_after=*/true);
                }
            }
            return;
        }
    }
}

// _handleDestroyResource: the id leaves every table; Dawn keeps the object alive until the GPU
// is done with it (the worker's deferred destroy). Bind groups and pass commands that already
// hold a handle keep it (the worker resolves SetBindGroup2 / SetPipeline at packet time too).
// The handles leave the caches too (retire_* / purge_retired): view_meta and bg_infos used to keep a
// destroyed texture alive until they wrapped.
void NativeExecutor::Impl::destroy_resource(uint32_t id) {
    query_sets.erase(id);  // a pending command keeps its set alive until it is encoded
    if (auto it = buffers.find(id); it != buffers.end()) {
        retired_buf.add(it->second.buffer, it->second.buffer ? it->second.buffer.GetSize() : 0);
        ++stats.buffers_destroyed;
        buffers.erase(it);
        buffer_ids.drop(id);
    }
    if (auto it = textures.find(id); it != textures.end()) {
        retire_texture(it->second);
        ++stats.textures_destroyed;
        textures.erase(it);
        texture_ids.drop(id);
    }
    pending_clears.erase(id);
    samplers.erase(id);
    if (auto it = bind_groups.find(id); it != bind_groups.end()) {
        retired_bg.add(it->second);
        ++stats.bind_groups_destroyed;
        bind_groups.erase(it);
    } else if (bg_evicted.erase(id)) {
        ++stats.bind_groups_destroyed;
    }
    bg_track.erase(id);
    replay_forget_id(id);
    shader_module_lru.erase(id);
    shaders.erase(id);
    render_pipelines.erase(id);
    compute_pipelines.erase(id);
    deferred_render.erase(id);
    deferred_compute.erase(id);
    reflected_render.erase(id);
    reflected_compute.erase(id);
    compute_hash.erase(id);
    compute_inline_hash.erase(id);
    compute_bind_groups.erase(id);
    bgls.erase(id);
    pipeline_layouts.erase(id);
    bg_descs.erase(id);
    bg_usage.erase(id);
    compute_meta.erase(id);
    comparison_samplers.erase(id);
    if (pass_cmds.empty()) {
        const size_t objs = retired_tex.size() + retired_buf.size() + retired_bg.size();
        const uint64_t bytes = retired_tex.bytes() + retired_buf.bytes();
        if (bytes >= (64ull << 20) || objs >= 256) purge_retired();
    }
}

void NativeExecutor::Impl::retire_texture(const TextureEntry& t) {
    retired_tex.add(t.texture, tex_bytes(t.texture));
    for (const TwinSlot& s : t.twins) retired_tex.add(s.tex, tex_bytes(s.tex));
    retired_tex.add(t.norm_twin.tex, tex_bytes(t.norm_twin.tex));
    retired_tex.add(t.float_depth_twin.tex, tex_bytes(t.float_depth_twin.tex));
    retired_tex.add(t.rgb9e5_twin.tex, tex_bytes(t.rgb9e5_twin.tex));
    retired_tex.add(t.bitcast_twin.tex, tex_bytes(t.bitcast_twin.tex));
    for (const auto& eb : t.extra_bitcast_twins) retired_tex.add(eb.slot.tex, tex_bytes(eb.slot.tex));
}

// Drops the view_meta / bg_infos entries of destroyed objects. Only between frames (no recorded pass
// command left that could look one of them up at encode time).
void NativeExecutor::Impl::purge_retired() {
    if (!pass_cmds.empty() || (retired_tex.empty() && retired_buf.empty() && retired_bg.empty())) return;
    const uint64_t purged_bytes = retired_tex.bytes() + retired_buf.bytes();
    ++stats.cache_purges;
    if (!retired_tex.empty())
        stats.cache_views_purged += purge_cache(view_meta, [&](const auto& kv) {
            return retired_tex.contains(kv.second.tex.Get());
        });
    stats.cache_bg_infos_purged += purge_cache(bg_infos, [&](const auto& kv) {
        if (retired_bg.contains(kv.first)) return true;
        for (const BgTexInfo& t : kv.second->texs)
            if (retired_tex.contains(t.meta.tex.Get())) return true;
        for (const BgBufInfo& b : kv.second->bufs)
            if (retired_buf.contains(b.buffer.Get())) return true;
        return false;
    });
    retired_tex.clear();
    retired_buf.clear();
    retired_bg.clear();
    retired_bytes_purged += purged_bytes;
    bool urgent_trim = false;
    if (device && !lost && options.dawn_trim && retired_bytes_purged >= RetiredTrimPolicy{}.min_purged_bytes) {
        uint64_t pressure_bytes = dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory;
        if (pressure_bytes < RetiredTrimPolicy{}.min_allocated) {
            playgta6::os::GpuMemoryUsage g{};
            if (playgta6::os::gpu_memory_usage(&g) && g.local_usage > pressure_bytes) {
                pressure_bytes = g.local_usage;
            }
        }
        urgent_trim = should_urgent_trim_after_retired_purge(retired_bytes_purged, pressure_bytes);
        retired_bytes_purged = 0;
    }
    if (urgent_trim) {
        flush_pending_queue_uploads(/*trim_after=*/false);
        maybe_trim_dawn_slack(/*force_check=*/true, /*urgent_eviction=*/true);
    } else if (purged_bytes >= (32ull << 20)) {
        flush_pending_queue_uploads(/*trim_after=*/true);
    }
}

void NativeExecutor::Impl::maybe_purge_retired(bool after_present) {
    if (!pass_cmds.empty()) return;
    const size_t objs = retired_tex.size() + retired_buf.size() + retired_bg.size();
    const uint64_t bytes = retired_tex.bytes() + retired_buf.bytes();
    if (should_purge_retired(objs, bytes, after_present)) purge_retired();
}

void NativeExecutor::Impl::create_texture_v1(const Packet& p) {
    const auto c = read_payload<GpuCreateTexturePayload>(p);
    const uint8_t dimension = c.dimension <= 2 ? static_cast<uint8_t>(c.dimension) : 1;
    const uint32_t w = std::max<uint32_t>(1, c.width);
    const uint32_t h = dimension == 0 ? 1 : std::max<uint32_t>(1, c.height);
    const uint32_t d = dimension == 0 ? 1 : std::max<uint32_t>(1, c.depth_or_layers);
    const uint8_t fmt = v1_format_code(c.format);
    std::vector<uint8_t> views;
    if (uint8_t sib = srgb_sibling(fmt)) views.push_back(sib);
    create_texture(static_cast<uint16_t>(GpuOpcode::CreateTexture), c.id, w, h, d,
                   clamp_mip_levels(c.mip_levels, w, h, d, dimension), 1, c.usage_flags, dimension, fmt, views);
}

void NativeExecutor::Impl::create_texture_v2(const Packet& p) {
    const uint16_t op = static_cast<uint16_t>(GpuOpcode::CreateTexture2);
    if (p.payload_bytes < sizeof(GpuCreateTexture2Payload)) {
        packet_error(op, "CreateTexture2: payload too short");
        return;
    }
    const auto c = read_payload<GpuCreateTexture2Payload>(p);
    if (!format_valid(c.format)) {
        packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid texture format code");
        return;
    }
    if (c.dimension > 2) {
        packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid dimension");
        return;
    }
    if (c.view_format_count > kGpuMaxTextureViewFormats) {
        packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": view_format_count too large");
        return;
    }
    std::vector<uint8_t> views;
    for (uint32_t i = 0; i < c.view_format_count; ++i) {
        if (!format_valid(c.view_formats[i])) {
            packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid view format code");
            return;
        }
        views.push_back(c.view_formats[i]);
    }
    const uint32_t w = std::max<uint32_t>(1, c.width);
    const uint32_t h = c.dimension == 0 ? 1 : std::max<uint32_t>(1, c.height);
    const uint32_t d = c.dimension == 0 ? 1 : std::max<uint32_t>(1, c.depth_or_layers);
    const uint32_t mips = clamp_mip_levels(c.mip_levels, w, h, d, c.dimension);
    const uint32_t samples = clamp_sample_count(c.sample_count, mips, c.dimension, d);
    create_texture(op, c.id, w, h, d, mips, samples, c.usage_flags, c.dimension, c.format, views);
}

// TexturePackets._create: sRGB sibling view formats, 3D-BC fallback, 1D -> 2D promotion.
void NativeExecutor::Impl::create_texture(uint16_t op, uint32_t id, uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                        uint32_t samples, uint32_t usage, uint8_t dimension, uint8_t format,
                        const std::vector<uint8_t>& requested_views) {
    textures.erase(id);
    texture_ids.drop(id);
    pending_clears.erase(id);  // a new texture is zero already
    std::vector<uint8_t> view_formats;
    uint8_t eff_format = format;
    bool bc3d = false;
    if (dimension == 2 && format_is_bc(format) && !features.bc_sliced_3d) {
        bc3d = true;
        eff_format = 22;
        for (uint8_t v : requested_views)
            if (!format_is_bc(v)) view_formats.push_back(v);
    } else {
        view_formats = resolve_compatible_view_formats(format, requested_views);
    }
    bool promoted = false;
    uint32_t eff_h = h, eff_d = d, eff_mips = mips, eff_samples = samples;
    uint8_t eff_dim = dimension;
    if (dimension == 0) {  // promote1DTo2D (default on)
        eff_dim = 1;
        eff_h = 1;
        eff_d = 1;
        eff_mips = 1;
        eff_samples = 1;
        promoted = true;
    }
    wgpu::TextureDescriptor td{};
    // Every texture can be a CopyTexture source (D3D12 copies between any two textures).
    td.usage = static_cast<wgpu::TextureUsage>(usage) | wgpu::TextureUsage::CopySrc;
    td.dimension = eff_dim == 0 ? wgpu::TextureDimension::e1D
                   : eff_dim == 2 ? wgpu::TextureDimension::e3D
                                  : wgpu::TextureDimension::e2D;
    td.size = {w, eff_h, eff_d};
    td.format = wgpu_format(eff_format);
    td.mipLevelCount = eff_mips;
    td.sampleCount = eff_samples;
    std::vector<wgpu::TextureFormat> vf;
    for (uint8_t v : view_formats) vf.push_back(wgpu_format(v));
    td.viewFormatCount = vf.size();
    td.viewFormats = vf.data();
    TextureEntry e;
    // In its own scope (created_valid): a rejected texture (e.g. over maxTextureDimension2D) is counted with
    // this opcode instead of reaching the uncaptured callback as an unattributed error, which would arm the
    // per-packet diagnostic scopes (error_scope_active) for the next kErrorScopeAutoPresents presents.
    // The error texture is kept, as before (the worker keeps its invalid GPUTexture too).
    const uint64_t create_t0 = now_ns();
    const bool valid = created_valid([&] {
        e.texture = device.CreateTexture(&td);
        if (e.texture) e.default_view = e.texture.CreateView();
    });
    const uint64_t create_ns = now_ns() - create_t0;
    stats.texture_create.note(create_ns);
    if (!e.texture) {
        packet_error(op, "CreateTexture " + std::to_string(id) + ": createTexture failed");
        return;
    }
    if (!valid) ++stats.invalid_textures;
    record_view_meta(e.default_view, e.texture, nullptr);
    e.geom.width = w;
    e.geom.height = eff_h;
    e.geom.depth_or_layers = eff_d;
    e.geom.mips = eff_mips;
    e.geom.dimension = eff_dim;
    e.geom.requested_1d = dimension == 0;
    e.geom.format = eff_format;
    e.usage = usage;
    e.sample_count = eff_samples;
    e.promoted_1d = promoted;
    e.bc3d_fallback = bc3d;
    const uint64_t created_bytes = tex_bytes(e.texture);
    textures[id] = std::move(e);
    ++stats.textures_created;
    if (device && !lost && options.dawn_trim) {
        created_tex_bytes_since_trim_check += created_bytes;
        if (created_tex_bytes_since_trim_check >= kPendingUploadFlushBytes) {
            created_tex_bytes_since_trim_check = 0;
            maybe_trim_dawn_slack(true);
        }
    }
}

// WriteTexture (opcode 13): the effective upload of TexturePackets.handleWriteTexture.
void NativeExecutor::Impl::write_texture(const Packet& p) {
    const auto w = read_payload<GpuWriteTexturePayload>(p);
    if (uint64_t{48} + w.data_len > p.payload_bytes) return;
    auto it = textures.find(w.texture_id);
    if (it == textures.end()) return;
    TextureEntry& t = it->second;
    if (t.bc3d_fallback) return;
    WriteTextureArgs a;
    a.mip = w.mip_level; a.ox = w.origin_x; a.oy = w.origin_y; a.oz = w.origin_z;
    a.width = w.width; a.height = w.height; a.depth = w.depth_or_layers;
    a.bytes_per_row = w.bytes_per_row; a.rows_per_image = w.rows_per_image; a.data_len = w.data_len;
    const WriteTexturePlan plan = plan_write_texture(a, t.geom);
    if (plan.status == WriteTexturePlan::Status::BadMip) {
        packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: mipLevel out of bounds");
        return;
    }
    if (plan.status == WriteTexturePlan::Status::BadRowBytes) {
        packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: compressed bytesPerRow too small");
        return;
    }
    if (plan.status != WriteTexturePlan::Status::Write || w.data_len == 0) return;
    {
        // WebGPU requires bytesPerRow >= the row's bytes for a multi-row / multi-slice copy; Dawn
        // rejects such a write whole (nothing is written). Reject it here, counted, instead of
        // handing Dawn an invalid call (found by --gpu-validation: 128-wide writes with a
        // 32-texel pitch on a 128x128 mip chain).
        const FormatInfo& fi = format_info(t.geom.format);
        if (!fi.compressed && fi.bytes > 0 && plan.bytes_per_row > 0 && (plan.height > 1 || plan.depth > 1) &&
            plan.bytes_per_row < uint64_t{plan.width} * fi.bytes) {
            packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: bytesPerRow smaller than the row");
            return;
        }
    }
    if (!pending_clears.empty()) {
        // The write lands on the queue before the encoder the pending clear goes into.
        const auto pc = pending_clears.find(w.texture_id);
        if (pc != pending_clears.end() &&
            !pc->second.note_write(plan.mip, plan.ox, plan.oy, plan.oz, plan.width, plan.height, plan.depth)) {
            flush_pending_clears();
        }
    }
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = t.texture;
    dst.mipLevel = plan.mip;
    dst.origin = {plan.ox, plan.oy, plan.oz};
    dst.aspect = wgpu::TextureAspect::All;
    wgpu::TexelCopyBufferLayout layout{};
    layout.offset = 0;
    layout.bytesPerRow = plan.bytes_per_row ? plan.bytes_per_row : wgpu::kCopyStrideUndefined;
    layout.rowsPerImage = plan.rows_per_image ? plan.rows_per_image : wgpu::kCopyStrideUndefined;
    const wgpu::Extent3D size{plan.width, plan.height, plan.depth};
    t.dirty_by |= kDirtyWrite;
    queue.WriteTexture(&dst, p.payload + 48, w.data_len, &layout, &size);
    ++t.depth_gen;
    ++stats.texture_uploads;
    stats.texture_upload_bytes += w.data_len;
    pending_queue_write_bytes += w.data_len;
    if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
        flush_pending_queue_uploads(/*trim_after=*/true);
    }
}

// Records the texture as pending: its zero copies go into the next submitted encoder.
void NativeExecutor::Impl::clear_texture(uint32_t id) {
    const uint16_t op = static_cast<uint16_t>(kGpuOpcodeClearTexture);
    const auto it = textures.find(id);
    if (it == textures.end()) {
        ++stats.clears_missing;  // never created here (a lazy create): it is created zero later
        return;
    }
    TextureEntry& t = it->second;
    const FormatInfo& fi = format_info(t.geom.format);
    if (format_is_depth_or_stencil(t.geom.format) || t.sample_count > 1 || fi.bytes == 0 ||
        (t.usage & GpuTextureUsage::CopyDst) == 0) {
        packet_error(op, "ClearTexture " + std::to_string(id) + ": not a single-sample color COPY_DST texture");
        return;
    }
    // A texture only the GPU copy / write paths can fill, and none did since it was created or zeroed,
    // reads zero already (Dawn zero-initializes a new texture): nothing to clear. Textures a pass or a
    // dispatch can write (storage / render attachment) are never provably clean.
    const bool gpu_writable = (t.usage & (GpuTextureUsage::StorageBinding | GpuTextureUsage::RenderAttachment)) != 0;
    ClearGeometry g;
    g.width = t.geom.width;
    g.height = t.geom.height;
    g.depth_or_layers = t.geom.depth_or_layers;
    g.mips = t.geom.mips;
    g.dimension = t.geom.dimension == 2 ? 2 : 1;
    g.block_w = fi.compressed ? fi.block_w : 1;
    g.block_h = fi.compressed ? fi.block_h : 1;
    g.block_bytes = fi.bytes;
    PendingClear pc;
    pc.reset(g);
    const uint32_t reason = gpu_writable ? 2u : (t.dirty_by & kDirtyWrite) ? 0u : 1u;
    if (!gpu_writable && t.dirty_by == 0) {
        ++stats.clears_skipped_clean;
        stats.clear_bytes_skipped += pc.total_bytes();
        return;
    }
    ++stats.clear_reason_count[reason];
    stats.clear_reason_bytes[reason] += pc.total_bytes();
    const uint64_t tb = pc.total_bytes();
    ++stats.clear_size_count[tb < (64u << 10) ? 0 : tb < (1u << 20) ? 1 : tb < (4u << 20) ? 2 : tb < (16u << 20) ? 3 : 4];
    t.dirty_by = 0;
    pending_clears[id] = std::move(pc);
    ++stats.textures_cleared;
}

// Copies from the zero buffer over every still-pending part (into an encoder with no open pass).
void NativeExecutor::Impl::encode_pending_clears(wgpu::CommandEncoder& enc) {
    if (pending_clears.empty()) return;
    if (!zero_buffer) {
        wgpu::BufferDescriptor bd{};
        bd.size = kZeroBufferBytes;
        bd.usage = wgpu::BufferUsage::CopySrc;
        zero_buffer = device.CreateBuffer(&bd);
    }
    std::vector<ZeroCopy> copies;
    for (const auto& [id, pc] : pending_clears) {
        const auto it = textures.find(id);
        if (it == textures.end()) continue;
        if (!pc.pending()) {
            ++stats.clears_covered;  // every texel was written since the clear
            continue;
        }
        copies.clear();
        pc.zero_copies(kZeroBufferBytes, &copies);
        for (const ZeroCopy& c : copies) {
            wgpu::TexelCopyBufferInfo src{};
            src.buffer = zero_buffer;
            src.layout.offset = 0;
            src.layout.bytesPerRow = c.bytes_per_row;
            src.layout.rowsPerImage = c.rows_per_image;
            wgpu::TexelCopyTextureInfo dst{};
            dst.texture = it->second.texture;
            dst.mipLevel = c.mip;
            dst.origin = {0, c.y, c.z};
            dst.aspect = wgpu::TextureAspect::All;
            const wgpu::Extent3D extent{c.width, c.height, c.depth};
            enc.CopyBufferToTexture(&src, &dst, &extent);
            ++stats.clear_copies;
            stats.clear_bytes += c.bytes;
        }
        ++it->second.depth_gen;
    }
    pending_clears.clear();
}

// A write needs a pending clear done first: submit the pending clears on their own.
void NativeExecutor::Impl::flush_pending_clears() {
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    encode_pending_clears(enc);
    wgpu::CommandBuffer cb = enc.Finish();
    queue.Submit(1, &cb);
    pending_queue_write_bytes = 0;
    ++stats.clear_flushes;
}

wgpu::TextureFormat NativeExecutor::Impl::twin_format(DepthRead k) {
    switch (k) {
        case DepthRead::TwinF16: return wgpu::TextureFormat::R16Float;
        case DepthRead::TwinU32: return wgpu::TextureFormat::R32Uint;
        case DepthRead::TwinS32: return wgpu::TextureFormat::R32Sint;
        case DepthRead::TwinStencilRG8: return wgpu::TextureFormat::RG8Uint;
        default: return wgpu::TextureFormat::R32Float;
    }
}

// The twin of kind `k` of a depth texture (created on first need): same extent/mips/layers.
wgpu::Texture NativeExecutor::Impl::depth_twin(uint32_t id, TextureEntry& t, DepthRead k) {
    TwinSlot& slot = t.twins[static_cast<size_t>(k)];
    if (slot.tex) return slot.tex;
    wgpu::TextureDescriptor td{};
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
    td.format = twin_format(k);
    td.mipLevelCount = t.geom.mips;
    td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
    slot.tex = device.CreateTexture(&td);
    if (slot.tex) {
        depth_twin_sources.insert(id);
        slot.gen = 0;
        ++stats.depth_twins_created;
        if (k == DepthRead::TwinU32 || k == DepthRead::TwinS32) ++stats.depth_int_twins_created;
        if (k == DepthRead::TwinF16) ++stats.depth_half_twins_created;
    }
    return slot.tex;
}

// The range of view `d` cut to texture `t` (fit_view_range, view_alias_model.h); twins have the texture's
// extent, mips and layers. Counted; the first cases are logged with the texture and the title's range.
void NativeExecutor::Impl::fit_range_to_texture(const TextureEntry& t, uint8_t view_dim, uint32_t& base_mip, uint32_t& mip_count,
                              uint32_t& base_layer, uint32_t& layer_count, const char* what) {
    const ViewRangeFit f = fit_view_range(t.geom.dimension, t.geom.depth_or_layers, t.geom.mips, view_dim, base_mip,
                                          mip_count, base_layer, layer_count);
    if (f.fit == RangeFit::Same) return;
    if (f.fit == RangeFit::Unfixable) ++stats.view_range_unfixable;
    if (f.mips_clamped) ++stats.view_mips_clamped;
    if (f.layers_clamped) ++stats.view_layers_clamped;
    const uint64_t nth = f.fit == RangeFit::Unfixable ? stats.view_range_unfixable
                         : f.layers_clamped           ? stats.view_layers_clamped
                                                      : stats.view_mips_clamped;
    if (nth <= 8)  // the first of each kind (mip cuts are common and would hide the layer cases)
        std::fprintf(stderr,
                     "[native-exec] %s range %s: tex dim=%u %ux%u layers=%u mips=%u fmt=%u; view dim=%u mips %u+%u "
                     "layers %u+%u\n",
                     what, f.fit == RangeFit::Unfixable ? "past the texture (left)" : "cut to the texture",
                     (unsigned)t.geom.dimension, t.geom.width, t.geom.height, t.geom.depth_or_layers, t.geom.mips,
                     (unsigned)t.geom.format, (unsigned)view_dim, base_mip, mip_count, base_layer, layer_count);
    base_mip = f.base_mip;
    mip_count = f.mip_count;
    base_layer = f.base_layer;
    layer_count = f.layer_count;
}

// A twin view's descriptor from the title's view `d` (twin_format / norm_twin_format): dimension and range as
// texture_view would make them, so a twin never takes a range the texture itself could not.
wgpu::TextureViewDescriptor NativeExecutor::Impl::twin_view_desc(const TextureEntry& t, wgpu::TextureFormat format,
                                               const GpuTextureViewDesc& d, const char* what) {
    uint32_t base_mip = d.base_mip_level, mip_count = d.mip_level_count;
    uint32_t base_layer = d.base_array_layer, layer_count = d.array_layer_count;
    fit_range_to_texture(t, d.dimension, base_mip, mip_count, base_layer, layer_count, what);
    wgpu::TextureViewDescriptor vd{};
    vd.format = format;
    if (d.dimension) vd.dimension = wgpu_view_dim(d.dimension);
    vd.baseMipLevel = base_mip;
    if (mip_count) vd.mipLevelCount = mip_count;
    vd.baseArrayLayer = base_layer;
    if (layer_count) vd.arrayLayerCount = layer_count;
    return vd;
}

wgpu::TextureView NativeExecutor::Impl::depth_twin_view(TextureEntry& t, DepthRead k, const GpuTextureViewDesc& d) {
    const wgpu::TextureViewDescriptor vd = twin_view_desc(t, twin_format(k), d, "depth twin view");
    return twin_view(t, static_cast<uint32_t>(k), t.twins[static_cast<size_t>(k)].tex, vd);
}

// A twin's view for a bind group: made once per (twin, descriptor); a twin texture lives as long as its
// texture entry. No label (twin_view_desc sets none) and no chained structs, so the fields are the view.
wgpu::TextureView NativeExecutor::Impl::twin_view(TextureEntry& t, uint32_t slot, const wgpu::Texture& twin,
                                const wgpu::TextureViewDescriptor& vd) {
    auto same = [&](const wgpu::TextureViewDescriptor& a) {
        return a.format == vd.format && a.dimension == vd.dimension && a.baseMipLevel == vd.baseMipLevel &&
               a.mipLevelCount == vd.mipLevelCount && a.baseArrayLayer == vd.baseArrayLayer &&
               a.arrayLayerCount == vd.arrayLayerCount && a.aspect == vd.aspect && a.usage == vd.usage;
    };
    for (const TextureEntry::TwinView& tv : t.twin_views)
        if (tv.slot == slot && same(tv.desc)) return tv.view;
    wgpu::TextureView v = twin.CreateView(&vd);
    if (!v) return v;
    record_view_meta(v, twin, &vd);
    if (t.twin_views.size() >= 64) t.twin_views.erase(t.twin_views.begin());
    t.twin_views.push_back(TextureEntry::TwinView{slot, vd, v});
    return v;
}

wgpu::RenderPipeline NativeExecutor::Impl::depth_copy_pipeline_for(DepthRead k, uint8_t src_format) {
    const uint32_t key = static_cast<uint32_t>(k) * 256u + src_format;
    auto it = depth_copy_pipelines.find(key);
    if (it != depth_copy_pipelines.end()) return it->second;
    const std::string code = depth_twin_wgsl(k, src_format);
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = code.c_str();
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    wgpu::ShaderModule mod = device.CreateShaderModule(&md);
    wgpu::ColorTargetState ct{};
    ct.format = twin_format(k);
    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs";
    fs.targetCount = 1;
    fs.targets = &ct;
    wgpu::RenderPipelineDescriptor pd{};
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs";
    pd.fragment = &fs;
    wgpu::RenderPipeline p = device.CreateRenderPipeline(&pd);
    depth_copy_pipelines[key] = p;
    return p;
}

// Whether the pass beginning at e.idx, or a later one before the next pass that writes texture `id`'s depth,
// can read one of its twins: a bind group set in that span that binds a twin of it (or whose descriptor is
// unknown, or a v1 group), or the layout:'auto' remap's last group 0 (re-applied without a command ahead).
bool NativeExecutor::Impl::twin_read_ahead(const Encoder& e, uint32_t id, TextureEntry& t) {
    auto binds_twin = [id](const std::shared_ptr<BgDesc>& d) {
        return !d || std::find(d->twin_texs.begin(), d->twin_texs.end(), id) != d->twin_texs.end();
    };
    if ((remap.has_last_render && binds_twin(remap.last_render.desc)) ||
        (remap.has_last_compute && binds_twin(remap.last_compute.desc))) {
        return true;
    }
    TextureEntry::TwinLook& lk = t.twin_look;
    if (lk.enc == e.serial && lk.gen == t.depth_gen && e.idx < lk.until) return false;
    const std::vector<PassCmd>& cmds = *e.cmds;
    auto writes = [id](const PassCmd& c) {
        const auto* bp = std::get_if<BeginPassBox>(&c);
        const BeginPassCmd* b = bp ? bp->get() : nullptr;
        if (!b || !b->has_ds || b->ds.texture_id != id) return false;
        const bool wd = !b->ds.depth_read_only && b->ds.depth_load_op != 0;
        const bool ws = !b->ds.stencil_read_only && b->ds.stencil_load_op != 0;
        return wd || ws;
    };
    // A pass that writes the depth itself: only its own reads see the depth before it.
    const bool writer_here = writes(cmds[e.idx]);
    size_t j = e.idx;
    for (; j < cmds.size(); ++j) {
        const PassCmd& c = cmds[j];
        if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&c)) {
            if (binds_twin(bg->desc)) return true;
        } else if (std::get_if<SetBindGroup1Cmd>(&c)) {
            return true;
        } else if (writer_here ? std::holds_alternative<EndPassCmd>(c) : j > e.idx && writes(c)) {
            break;  // the depth changes here before any read: a later boundary decides
        }
    }
    lk = {e.serial, t.depth_gen, j};
    return false;
}

// Before a pass begins (no pass open): re-copy the depth plane of each stale twin, one fullscreen pass
// per mip/layer, so the pass about to run reads the depth written so far. With the encoder (`e`, its
// command list known), a twin no pass reads before its texture's next depth write stays stale: it is
// copied at the boundary of a pass that reads it (the depth unchanged since), not after every write.
void NativeExecutor::Impl::refresh_depth_twins(wgpu::CommandEncoder& enc, const Encoder* e, Encoder* timer) {
    const bool look = e && e->cmds && e->idx < e->cmds->size();
    for (auto sit = depth_twin_sources.begin(); sit != depth_twin_sources.end();) {
        const uint32_t id = *sit;
        auto tit = textures.find(id);
        if (tit == textures.end()) { sit = depth_twin_sources.erase(sit); continue; }
        ++sit;
        TextureEntry& t = tit->second;
        bool stale = false;
        for (const TwinSlot& slot : t.twins) stale = stale || (slot.tex && slot.gen != t.depth_gen);
        if (!stale) continue;
        if (look && !twin_read_ahead(*e, id, t)) {
            ++stats.depth_twin_refreshes_deferred;
            continue;
        }
        for (size_t ki = 0; ki < t.twins.size(); ++ki) {
            TwinSlot& slot = t.twins[ki];
            if (!slot.tex || slot.gen == t.depth_gen) continue;
            const DepthRead k = static_cast<DepthRead>(ki);
            wgpu::RenderPipeline pipe = depth_copy_pipeline_for(k, t.geom.format);
            if (!pipe) continue;
            const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
            for (uint32_t m = 0; m < t.geom.mips; ++m) {
                for (uint32_t l = 0; l < t.geom.depth_or_layers; ++l) {
                    wgpu::TextureViewDescriptor sv{};
                    sv.dimension = wgpu::TextureViewDimension::e2D;
                    sv.aspect = k == DepthRead::TwinStencilRG8 ? wgpu::TextureAspect::StencilOnly
                                                               : wgpu::TextureAspect::DepthOnly;
                    sv.baseMipLevel = m; sv.mipLevelCount = 1;
                    sv.baseArrayLayer = l; sv.arrayLayerCount = 1;
                    wgpu::TextureViewDescriptor dv = sv;
                    dv.format = twin_format(k);
                    dv.aspect = wgpu::TextureAspect::All;
                    wgpu::BindGroupEntry be{};
                    be.binding = 0;
                    be.textureView = t.texture.CreateView(&sv);
                    wgpu::BindGroupDescriptor bd{};
                    bd.layout = bgl;
                    bd.entryCount = 1;
                    bd.entries = &be;
                    wgpu::RenderPassColorAttachment ca{};
                    ca.view = slot.tex.CreateView(&dv);
                    ca.loadOp = wgpu::LoadOp::Clear;
                    ca.storeOp = wgpu::StoreOp::Store;
                    wgpu::RenderPassDescriptor rp{};
                    rp.colorAttachmentCount = 1;
                    rp.colorAttachments = &ca;
                    wgpu::PassTimestampWrites tw{};
                    if (helper_pass(timer, d3d12_guest::GpuHelper::DepthTwin, d3d12_guest::GpuPassKind::Render, &tw))
                        rp.timestampWrites = &tw;
                    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                    pass.SetPipeline(pipe);
                    pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                    pass.Draw(3);
                    pass.End();
                }
            }
            slot.gen = t.depth_gen;
            ++stats.depth_float_copies;
        }
    }
    refresh_norm_twins(enc, timer);
    refresh_float_depth_twins(enc, timer);
    auto& cube_pack = cube_array_pack_for(this);
    if (cube_pack.has_active_layers()) {
        for (const CubePackLayerState& st : cube_pack.active_layers()) {
            if (st.dxgi_format != cube_array_heap::kDxgiFormatR9G9B9E5) continue;
            if (TextureEntry* tp = texture_ids.find(textures, st.resource_id);
                tp && tp->geom.format == 14u && !tp->rgb9e5_twin.tex) {
                rgb9e5_twin(st.resource_id, *tp);
            }
        }
    }
    refresh_rgb9e5_twins(enc, timer);
    refresh_bitcast_twins(enc);
    if (cube_pack.has_active_layers()) {
        cube_pack.refresh_on_encoder(device, enc, [&](const CubePackLayerState& st, CubePackSource* out) -> bool {
            TextureEntry* tp = texture_ids.find(textures, st.resource_id);
            if (!tp || !tp->texture || tp->geom.dimension != 1 || tp->geom.depth_or_layers < 6u) return false;
            out->resource_id = st.resource_id;
            out->width = tp->geom.width;
            out->height = tp->geom.height;
            out->total_mips = std::max<uint32_t>(1u, tp->geom.mips);
            out->total_layers = tp->geom.depth_or_layers;
            out->base_mip = std::min<uint32_t>(st.base_mip, out->total_mips - 1u);
            const uint32_t rem_mips = out->total_mips - out->base_mip;
            out->mip_count = std::min<uint32_t>(std::max<uint32_t>(1u, st.mip_count), rem_mips);
            out->base_layer = st.base_layer;
            out->content_gen = tp->depth_gen;
            if (tp->geom.format == 14u && st.dxgi_format == cube_array_heap::kDxgiFormatR9G9B9E5 &&
                tp->rgb9e5_twin.tex) {
                out->texture = tp->rgb9e5_twin.tex;
                out->format = wgpu::TextureFormat::RGBA16Float;
            } else {
                out->texture = tp->texture;
                out->format = wgpu_format(tp->geom.format);
            }
            return out->format != wgpu::TextureFormat::Undefined;
        });
    }
}

wgpu::TextureFormat NativeExecutor::Impl::norm_twin_format(uint32_t comps) const {
    using F = wgpu::TextureFormat;
    if (features.float32_filterable) return comps == 4 ? F::RGBA32Float : comps == 2 ? F::RG32Float : F::R32Float;
    return comps == 4 ? F::RGBA16Float : comps == 2 ? F::RG16Float : F::R16Float;
}

// The twin of norm16 texture `id` (created on first need); null when the texture cannot have one.
wgpu::Texture NativeExecutor::Impl::norm16_twin(uint32_t id, TextureEntry& t) {
    if (t.norm_twin.tex) return t.norm_twin.tex;
    const uint32_t comps = norm16_components(t.geom.format);
    if (comps == 0 || t.sample_count != 1 || t.geom.dimension == 0 || t.promoted_1d) return nullptr;
    wgpu::TextureDescriptor td{};
    td.dimension = t.geom.dimension == 2 ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
    td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
    td.format = norm_twin_format(comps);
    td.mipLevelCount = t.geom.mips;
    td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
    t.norm_twin.tex = device.CreateTexture(&td);
    if (t.norm_twin.tex) {
        norm_twin_sources.insert(id);
        t.norm_twin.gen = 0;
        ++stats.norm16_twins_created;
    }
    return t.norm_twin.tex;
}

wgpu::RenderPipeline NativeExecutor::Impl::norm_copy_pipeline_for(uint8_t src_format, uint32_t comps, bool vol) {
    const uint32_t key = src_format * 4u + (features.float32_filterable ? 1u : 0u) + (vol ? 2u : 0u);
    auto it = norm_copy_pipelines.find(key);
    if (it != norm_copy_pipelines.end()) return it->second;
    // a volume: the slice rides in the instance index (firstInstance), one pass per depth slice
    static const char* const kCode3d =
        "struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n"
        "@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n}\n"
        "@group(0) @binding(0) var src: texture_3d<f32>;\n"
        "@fragment fn fs(v: VO) -> @location(0) vec4f {\n"
        "  return textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0);\n}\n";
    static const char* const kCode2d =
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n}\n"
        "@group(0) @binding(0) var src: texture_2d<f32>;\n"
        "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n"
        "  return textureLoad(src, vec2i(pos.xy), 0);\n}\n";
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = vol ? kCode3d : kCode2d;
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    wgpu::ShaderModule mod = device.CreateShaderModule(&md);
    wgpu::BindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = wgpu::ShaderStage::Fragment;
    le.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
    le.texture.viewDimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &le;
    wgpu::BindGroupLayout bgl = make_bgl(bgld);
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::ColorTargetState ct{};
    ct.format = norm_twin_format(comps);
    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs";
    fs.targetCount = 1;
    fs.targets = &ct;
    wgpu::RenderPipelineDescriptor pd{};
    pd.layout = make_pl(pld);
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs";
    pd.fragment = &fs;
    wgpu::RenderPipeline p = device.CreateRenderPipeline(&pd);
    norm_copy_pipelines[key] = p;
    return p;
}

// Before every pass begins (no pass open): re-copy each stale norm16 twin, one pass per mip/layer.
void NativeExecutor::Impl::refresh_norm_twins(wgpu::CommandEncoder& enc, Encoder* timer) {
    for (auto sit = norm_twin_sources.begin(); sit != norm_twin_sources.end();) {
        auto tit = textures.find(*sit);
        if (tit == textures.end()) { sit = norm_twin_sources.erase(sit); continue; }
        ++sit;
        TextureEntry& t = tit->second;
        if (!t.norm_twin.tex || t.norm_twin.gen == t.depth_gen) continue;
        const uint32_t comps = norm16_components(t.geom.format);
        wgpu::RenderPipeline pipe = norm_copy_pipeline_for(t.geom.format, comps, t.geom.dimension == 2);
        if (!pipe) continue;
        const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
        const bool vol = t.geom.dimension == 2;
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            const uint32_t slices = vol ? std::max(1u, t.geom.depth_or_layers >> m) : t.geom.depth_or_layers;
            for (uint32_t l = 0; l < slices; ++l) {
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                sv.baseMipLevel = m; sv.mipLevelCount = 1;
                if (!vol) { sv.baseArrayLayer = l; sv.arrayLayerCount = 1; }
                wgpu::TextureViewDescriptor dv = sv;
                dv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                dv.format = norm_twin_format(comps);
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl;
                bd.entryCount = 1;
                bd.entries = &be;
                wgpu::RenderPassColorAttachment ca{};
                ca.view = t.norm_twin.tex.CreateView(&dv);
                ca.loadOp = wgpu::LoadOp::Clear;
                ca.storeOp = wgpu::StoreOp::Store;
                if (vol) ca.depthSlice = l;
                wgpu::RenderPassDescriptor rp{};
                rp.colorAttachmentCount = 1;
                rp.colorAttachments = &ca;
                wgpu::PassTimestampWrites tw{};
                if (helper_pass(timer, d3d12_guest::GpuHelper::NormTwin, d3d12_guest::GpuPassKind::Render, &tw))
                    rp.timestampWrites = &tw;
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(pipe);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3, 1, 0, vol ? l : 0);
                pass.End();
            }
        }
        t.norm_twin.gen = t.depth_gen;
        ++stats.norm16_twin_copies;
    }
}

// The depth32float twin of float colour texture `id` (created on first need; float_depth_twin_wanted).
wgpu::Texture NativeExecutor::Impl::float_depth_twin(uint32_t id, TextureEntry& t) {
    if (t.float_depth_twin.tex) return t.float_depth_twin.tex;
    wgpu::TextureDescriptor td{};
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
    td.format = wgpu::TextureFormat::Depth32Float;
    td.mipLevelCount = t.geom.mips;
    td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
    t.float_depth_twin.tex = device.CreateTexture(&td);
    if (t.float_depth_twin.tex) {
        float_depth_twin_sources.insert(id);
        t.float_depth_twin.gen = 0;
        ++stats.float_depth_twins_created;
    }
    return t.float_depth_twin.tex;
}

// Before every pass begins (no pass open): re-copy each stale float -> depth twin, one depth-only pass per
// mip / layer whose fragment depth is the source texel (float_depth_twin_wgsl).
void NativeExecutor::Impl::refresh_float_depth_twins(wgpu::CommandEncoder& enc, Encoder* timer) {
    for (auto sit = float_depth_twin_sources.begin(); sit != float_depth_twin_sources.end();) {
        auto tit = textures.find(*sit);
        if (tit == textures.end()) { sit = float_depth_twin_sources.erase(sit); continue; }
        ++sit;
        TextureEntry& t = tit->second;
        if (!t.float_depth_twin.tex || t.float_depth_twin.gen == t.depth_gen) continue;
        if (!float_depth_copy_pipeline) {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = float_depth_twin_wgsl();
            wgpu::ShaderModuleDescriptor md{};
            md.nextInChain = &wgsl;
            wgpu::ShaderModule mod = device.CreateShaderModule(&md);
            wgpu::BindGroupLayoutEntry le{};
            le.binding = 0;
            le.visibility = wgpu::ShaderStage::Fragment;
            le.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
            le.texture.viewDimension = wgpu::TextureViewDimension::e2D;
            wgpu::BindGroupLayoutDescriptor bgld{};
            bgld.entryCount = 1;
            bgld.entries = &le;
            wgpu::BindGroupLayout bgl = make_bgl(bgld);
            wgpu::PipelineLayoutDescriptor pld{};
            pld.bindGroupLayoutCount = 1;
            pld.bindGroupLayouts = &bgl;
            wgpu::DepthStencilState ds{};
            ds.format = wgpu::TextureFormat::Depth32Float;
            ds.depthWriteEnabled = wgpu::OptionalBool::True;
            ds.depthCompare = wgpu::CompareFunction::Always;
            wgpu::FragmentState fs{};
            fs.module = mod;
            fs.entryPoint = "fs";
            wgpu::RenderPipelineDescriptor pd{};
            pd.layout = make_pl(pld);
            pd.vertex.module = mod;
            pd.vertex.entryPoint = "vs";
            pd.fragment = &fs;
            pd.depthStencil = &ds;
            float_depth_copy_pipeline = device.CreateRenderPipeline(&pd);
            if (!float_depth_copy_pipeline) return;
        }
        const wgpu::BindGroupLayout bgl = float_depth_copy_pipeline.GetBindGroupLayout(0);
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            for (uint32_t l = 0; l < t.geom.depth_or_layers; ++l) {
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = wgpu::TextureViewDimension::e2D;
                sv.baseMipLevel = m; sv.mipLevelCount = 1;
                sv.baseArrayLayer = l; sv.arrayLayerCount = 1;
                wgpu::TextureViewDescriptor dv = sv;
                dv.format = wgpu::TextureFormat::Depth32Float;
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl;
                bd.entryCount = 1;
                bd.entries = &be;
                wgpu::RenderPassDepthStencilAttachment da{};
                da.view = t.float_depth_twin.tex.CreateView(&dv);
                da.depthLoadOp = wgpu::LoadOp::Clear;
                da.depthStoreOp = wgpu::StoreOp::Store;
                da.depthClearValue = 1.0f;
                wgpu::RenderPassDescriptor rp{};
                rp.depthStencilAttachment = &da;
                wgpu::PassTimestampWrites tw{};
                if (helper_pass(timer, d3d12_guest::GpuHelper::DepthTwin, d3d12_guest::GpuPassKind::Render, &tw))
                    rp.timestampWrites = &tw;
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(float_depth_copy_pipeline);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3);
                pass.End();
            }
        }
        t.float_depth_twin.gen = t.depth_gen;
        ++stats.float_depth_twin_copies;
    }
}

// Lossless R32Uint -> RGBA16Float reinterpret twin for Xbox R9G9B9E5_SHAREDEXP sky cubemaps and
// 3D volumetric textures whose backing resource is R32_UINT (for compute UAV writes).
wgpu::Texture NativeExecutor::Impl::rgb9e5_twin(uint32_t id, TextureEntry& t) {
    if (t.rgb9e5_twin.tex) return t.rgb9e5_twin.tex;
    if (t.geom.format != 14u || t.sample_count != 1 || t.geom.dimension == 0 || t.promoted_1d) return nullptr;
    wgpu::TextureDescriptor td{};
    td.dimension = t.geom.dimension == 2 ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
    td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
    td.format = wgpu::TextureFormat::RGBA16Float;
    td.mipLevelCount = t.geom.mips;
    td.usage =
        wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
    t.rgb9e5_twin.tex = device.CreateTexture(&td);
    if (t.rgb9e5_twin.tex) {
        rgb9e5_twin_sources.insert(id);
        t.rgb9e5_twin.gen = 0;
        ++stats.rgb9e5_twins_created;
    }
    return t.rgb9e5_twin.tex;
}

wgpu::RenderPipeline NativeExecutor::Impl::rgb9e5_copy_pipeline_for(bool vol) {
    wgpu::RenderPipeline& slot = rgb9e5_copy_pipelines[vol ? 1 : 0];
    if (slot) return slot;
    static const char* const kCode3d =
        "struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n"
        "@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n}\n"
        "@group(0) @binding(0) var src: texture_3d<u32>;\n"
        "@fragment fn fs(v: VO) -> @location(0) vec4f {\n"
        "  let b = textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0).x;\n"
        "  let s = ldexp(1.0, i32((b >> 27u) & 31u) - 24);\n"
        "  return vec4f(f32(b & 511u) * s, f32((b >> 9u) & 511u) * s, f32((b >> 18u) & 511u) * s, 1.0);\n}\n";
    static const char* const kCode2d =
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
        "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
        "  return vec4f(p[i], 0.0, 1.0);\n}\n"
        "@group(0) @binding(0) var src: texture_2d<u32>;\n"
        "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n"
        "  let b = textureLoad(src, vec2i(pos.xy), 0).x;\n"
        "  let s = ldexp(1.0, i32((b >> 27u) & 31u) - 24);\n"
        "  return vec4f(f32(b & 511u) * s, f32((b >> 9u) & 511u) * s, f32((b >> 18u) & 511u) * s, 1.0);\n}\n";
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = vol ? kCode3d : kCode2d;
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    wgpu::ShaderModule mod = device.CreateShaderModule(&md);
    wgpu::BindGroupLayoutEntry le{};
    le.binding = 0;
    le.visibility = wgpu::ShaderStage::Fragment;
    le.texture.sampleType = wgpu::TextureSampleType::Uint;
    le.texture.viewDimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &le;
    wgpu::BindGroupLayout bgl = make_bgl(bgld);
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::ColorTargetState ct{};
    ct.format = wgpu::TextureFormat::RGBA16Float;
    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs";
    fs.targetCount = 1;
    fs.targets = &ct;
    wgpu::RenderPipelineDescriptor pd{};
    pd.layout = make_pl(pld);
    pd.vertex.module = mod;
    pd.vertex.entryPoint = "vs";
    pd.fragment = &fs;
    slot = device.CreateRenderPipeline(&pd);
    return slot;
}

void NativeExecutor::Impl::refresh_rgb9e5_twins(wgpu::CommandEncoder& enc, Encoder* timer) {
    for (auto sit = rgb9e5_twin_sources.begin(); sit != rgb9e5_twin_sources.end();) {
        auto tit = textures.find(*sit);
        if (tit == textures.end()) { sit = rgb9e5_twin_sources.erase(sit); continue; }
        ++sit;
        TextureEntry& t = tit->second;
        if (!t.rgb9e5_twin.tex || t.rgb9e5_twin.gen == t.depth_gen) continue;
        const bool vol = t.geom.dimension == 2;
        wgpu::RenderPipeline pipe = rgb9e5_copy_pipeline_for(vol);
        if (!pipe) continue;
        const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            const uint32_t slices = vol ? std::max(1u, t.geom.depth_or_layers >> m) : t.geom.depth_or_layers;
            for (uint32_t l = 0; l < slices; ++l) {
                wgpu::TextureViewDescriptor sv{};
                sv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                sv.format = wgpu::TextureFormat::R32Uint;
                sv.baseMipLevel = m; sv.mipLevelCount = 1;
                if (!vol) { sv.baseArrayLayer = l; sv.arrayLayerCount = 1; }
                wgpu::TextureViewDescriptor dv = sv;
                dv.format = wgpu::TextureFormat::RGBA16Float;
                wgpu::BindGroupEntry be{};
                be.binding = 0;
                be.textureView = t.texture.CreateView(&sv);
                wgpu::BindGroupDescriptor bd{};
                bd.layout = bgl;
                bd.entryCount = 1;
                bd.entries = &be;
                wgpu::RenderPassColorAttachment ca{};
                ca.view = t.rgb9e5_twin.tex.CreateView(&dv);
                ca.loadOp = wgpu::LoadOp::Clear;
                ca.storeOp = wgpu::StoreOp::Store;
                if (vol) ca.depthSlice = l;
                wgpu::RenderPassDescriptor rp{};
                rp.colorAttachmentCount = 1;
                rp.colorAttachments = &ca;
                wgpu::PassTimestampWrites tw{};
                if (helper_pass(timer, d3d12_guest::GpuHelper::NormTwin, d3d12_guest::GpuPassKind::Render, &tw))
                    rp.timestampWrites = &tw;
                wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                pass.SetPipeline(pipe);
                pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                pass.Draw(3, 1, 0, vol ? l : 0);
                pass.End();
            }
        }
        t.rgb9e5_twin.gen = t.depth_gen;
        ++stats.rgb9e5_twin_copies;
    }
}

// Lossless same-bpp bit-exact reinterpret twin (rgba8uint -> rgba8unorm, float/unorm -> uint/sint)
// refreshed via CopyTextureToBuffer + CopyBufferToTexture (standard WebGPU 1.0, zero shaders).
wgpu::Texture NativeExecutor::Impl::bitcast_twin(uint32_t id, TextureEntry& t, uint8_t target_format) {
    if (t.bitcast_twin.tex && t.bitcast_twin_fmt == target_format) return t.bitcast_twin.tex;
    for (const auto& eb : t.extra_bitcast_twins)
        if (eb.fmt == target_format && eb.slot.tex) return eb.slot.tex;
    if (!target_format || t.sample_count != 1 || t.geom.dimension == 0) return nullptr;
    if (format_info(t.geom.format).bytes != format_info(target_format).bytes) return nullptr;
    wgpu::TextureDescriptor td{};
    td.dimension = t.geom.dimension == 2 ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
    td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
    td.format = wgpu_format(target_format);
    td.mipLevelCount = t.geom.mips;
    td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;
    wgpu::Texture tex = device.CreateTexture(&td);
    if (!tex) return nullptr;
    if (!t.bitcast_twin.tex) {
        t.bitcast_twin = {tex, 0};
        t.bitcast_twin_fmt = target_format;
    } else {
        t.extra_bitcast_twins.push_back(TextureEntry::ExtraBitcastTwin{target_format, TwinSlot{tex, 0}});
        t.bitcast_twin.gen = 0;  // ensure dispatch_needs_stale_twin_refresh sees stale extra twin
    }
    bitcast_twin_sources.insert(id);
    ++stats.bitcast_twins_created;
    return tex;
}

void NativeExecutor::Impl::refresh_bitcast_twins(wgpu::CommandEncoder& enc) {
    for (auto sit = bitcast_twin_sources.begin(); sit != bitcast_twin_sources.end();) {
        auto tit = textures.find(*sit);
        if (tit == textures.end()) { sit = bitcast_twin_sources.erase(sit); continue; }
        ++sit;
        TextureEntry& t = tit->second;
        TwinSlot* stale[8];
        size_t stale_n = 0;
        if (t.bitcast_twin.tex && t.bitcast_twin.gen != t.depth_gen) stale[stale_n++] = &t.bitcast_twin;
        for (auto& eb : t.extra_bitcast_twins)
            if (eb.slot.tex && eb.slot.gen != t.depth_gen && stale_n < 8) stale[stale_n++] = &eb.slot;
        if (stale_n == 0) continue;
        const uint32_t bpp = format_info(t.geom.format).bytes;
        if (bpp == 0) continue;
        const bool vol = t.geom.dimension == 2;
        const uint32_t row0 = (t.geom.width * bpp + 255u) & ~255u;
        const uint64_t need = uint64_t{row0} * t.geom.height;
        if (need == 0) continue;
        if (!bitcast_twin_scratch || bitcast_twin_scratch_bytes < need) {
            wgpu::BufferDescriptor bd{};
            bd.size = need;
            bd.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
            bitcast_twin_scratch = device.CreateBuffer(&bd);
            bitcast_twin_scratch_bytes = bitcast_twin_scratch ? need : 0;
            if (!bitcast_twin_scratch) continue;
        }
        for (uint32_t m = 0; m < t.geom.mips; ++m) {
            const uint32_t mw = std::max(1u, t.geom.width >> m);
            const uint32_t mh = std::max(1u, t.geom.height >> m);
            const uint32_t slices = vol ? std::max(1u, t.geom.depth_or_layers >> m) : t.geom.depth_or_layers;
            const uint32_t bpr = (mw * bpp + 255u) & ~255u;
            wgpu::TexelCopyBufferInfo bi{};
            bi.buffer = bitcast_twin_scratch;
            bi.layout.bytesPerRow = bpr;
            bi.layout.rowsPerImage = mh;
            const wgpu::Extent3D ext{mw, mh, 1u};
            for (uint32_t l = 0; l < slices; ++l) {
                wgpu::TexelCopyTextureInfo src{};
                src.texture = t.texture; src.mipLevel = m; src.origin = {0, 0, l};
                enc.CopyTextureToBuffer(&src, &bi, &ext);
                for (size_t si = 0; si < stale_n; ++si) {
                    wgpu::TexelCopyTextureInfo dst{};
                    dst.texture = stale[si]->tex; dst.mipLevel = m; dst.origin = {0, 0, l};
                    enc.CopyBufferToTexture(&bi, &dst, &ext);
                }
            }
        }
        for (size_t si = 0; si < stale_n; ++si) { stale[si]->gen = t.depth_gen; ++stats.bitcast_twin_copies; }
    }
}

// After a dispatch: a storage write to a texture with a float -> depth, rgb9e5, or bitcast twin makes
// the twin stale (render target writes are counted at their pass, copies and uploads where they land).
void NativeExecutor::Impl::note_float_depth_storage_writes(const Encoder& e) {
    auto& cube_pack = cube_array_pack_for(this);
    const bool has_cubes = cube_pack.has_active_layers();
    if (float_depth_twin_sources.empty() && rgb9e5_twin_sources.empty() && bitcast_twin_sources.empty() && !has_cubes)
        return;
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask & (1u << g)) || !e.want[g].usage) continue;
        for (const ResUse& u : e.want[g].usage->m.uses) {
            if (!u.texture || u.kind != UseKind::StorageTexWrite) continue;
            for (const uint32_t id : float_depth_twin_sources) {
                auto tit = textures.find(id);
                if (tit != textures.end() && tit->second.texture.Get() == u.res) ++tit->second.depth_gen;
            }
            for (const uint32_t id : rgb9e5_twin_sources) {
                auto tit = textures.find(id);
                if (tit != textures.end() && tit->second.texture.Get() == u.res) ++tit->second.depth_gen;
            }
            for (const uint32_t id : bitcast_twin_sources) {
                auto tit = textures.find(id);
                if (tit != textures.end() && tit->second.texture.Get() == u.res) ++tit->second.depth_gen;
            }
            if (has_cubes) {
                for (const CubePackLayerState& st : cube_pack.active_layers()) {
                    if (rgb9e5_twin_sources.count(st.resource_id) != 0) continue;
                    auto tit = textures.find(st.resource_id);
                    if (tit != textures.end() && tit->second.texture.Get() == u.res) ++tit->second.depth_gen;
                }
            }
        }
    }
}

// TexturePackets / RenderStatePackets.getOrCreateTextureView (W347 1D promotion, 3D-BC fallback).
// Remembers the subresource range a view covers (storage-texture aliasing needs it at dispatch time).
void NativeExecutor::Impl::record_view_meta(const wgpu::TextureView& v, const wgpu::Texture& t, const wgpu::TextureViewDescriptor* vd) {
    if (!v || !t) return;
    if (view_meta.size() >= 65536) view_meta.clear();  // purge_retired cleans destroyed views every frame
    TexViewMeta m;
    m.view = v;
    m.tex = t;
    const uint32_t mips = t.GetMipLevelCount();
    const bool tex3d = t.GetDimension() == wgpu::TextureDimension::e3D;
    const uint32_t layers = tex3d ? 1 : t.GetDepthOrArrayLayers();
    wgpu::TextureViewDimension dim = vd ? vd->dimension : wgpu::TextureViewDimension::Undefined;
    m.dim = dim;
    m.fmt = vd && vd->format != wgpu::TextureFormat::Undefined ? vd->format : t.GetFormat();
    m.aspect = vd ? vd->aspect : wgpu::TextureAspect::All;
    m.base_mip = vd ? vd->baseMipLevel : 0;
    m.mip_count = vd && vd->mipLevelCount != WGPU_MIP_LEVEL_COUNT_UNDEFINED
                      ? vd->mipLevelCount
                      : (mips > m.base_mip ? mips - m.base_mip : 1);
    m.base_layer = tex3d ? 0 : (vd ? vd->baseArrayLayer : 0);
    if (vd && vd->arrayLayerCount != WGPU_ARRAY_LAYER_COUNT_UNDEFINED) m.layer_count = vd->arrayLayerCount;
    else if (dim == wgpu::TextureViewDimension::Cube) m.layer_count = 6;
    else if (dim == wgpu::TextureViewDimension::e1D || dim == wgpu::TextureViewDimension::e2D ||
             dim == wgpu::TextureViewDimension::e3D)
        m.layer_count = 1;
    else m.layer_count = layers > m.base_layer ? layers - m.base_layer : 1;
    view_meta[v.Get()] = std::move(m);
}

wgpu::TextureView NativeExecutor::Impl::texture_view(TextureEntry& t, const GpuTextureViewDesc* d) {
    uint8_t fmt = d ? d->format : 0, dim = d ? d->dimension : 0, aspect = d ? d->aspect : 0;
    uint32_t base_mip = d ? d->base_mip_level : 0, mip_count = d ? d->mip_level_count : 0;
    uint32_t base_layer = d ? d->base_array_layer : 0, layer_count = d ? d->array_layer_count : 0;
    if (fmt && t.bc3d_fallback && format_is_bc(fmt)) fmt = t.geom.format;
    if (fmt && fmt != t.geom.format && !format_is_depth_or_stencil(t.geom.format) && srgb_sibling(t.geom.format) != fmt)
        fmt = t.geom.format;
    if (dim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) {  // explicit 1d view of a 2d / promoted texture
        dim = 2;
        base_layer = 0;
        layer_count = 1;
        if (t.promoted_1d || t.geom.mips == 1) {
            base_mip = 0;
            mip_count = 1;
        }
    }
    // A mip / layer range past the host texture (its mip chain was created shorter, an array T# runs past
    // the resource): the subresources that exist, not an invalid view (which invalidates every bind group
    // using it).
    fit_range_to_texture(t, dim, base_mip, mip_count, base_layer, layer_count, "view");
    if (!fmt && !dim && !aspect && !base_mip && !mip_count && !base_layer && !layer_count) return t.default_view;
    const uint64_t key = uint64_t{fmt} | (uint64_t{dim} << 8) | (uint64_t{aspect} << 16) |
                         (uint64_t{base_mip & 0xffff} << 24) | (uint64_t{mip_count & 0xffff} << 40) |
                         (uint64_t{base_layer & 0xff} << 56);
    const uint64_t key2 = key ^ (uint64_t{layer_count} * 0x9E3779B97F4A7C15ull) ^
                          (uint64_t{base_layer >> 8} * 0xC2B2AE3D27D4EB4Full);
    for (const auto& [k, v] : t.views)
        if (k == key2) return v;
    wgpu::TextureViewDescriptor vd{};
    if (fmt) vd.format = wgpu_format(fmt);
    if (dim) vd.dimension = wgpu_view_dim(dim);
    vd.aspect = aspect == 1 ? wgpu::TextureAspect::DepthOnly
                : aspect == 2 ? wgpu::TextureAspect::StencilOnly
                              : wgpu::TextureAspect::Undefined;
    vd.baseMipLevel = base_mip;
    if (mip_count) vd.mipLevelCount = mip_count;
    vd.baseArrayLayer = base_layer;
    if (layer_count) vd.arrayLayerCount = layer_count;
    // An aspect view's format must be that aspect's own format (WebGPU "Texture view format
    // compatibility"): depth-only of a depth+stencil texture is its depth format, stencil-only is stencil8.
    if (vd.aspect == wgpu::TextureAspect::DepthOnly) {
        if (vd.format == wgpu::TextureFormat::Depth32FloatStencil8) vd.format = wgpu::TextureFormat::Depth32Float;
        else if (vd.format == wgpu::TextureFormat::Depth24PlusStencil8) vd.format = wgpu::TextureFormat::Depth24Plus;
    } else if (vd.aspect == wgpu::TextureAspect::StencilOnly) {
        if (vd.format == wgpu::TextureFormat::Depth32FloatStencil8 || vd.format == wgpu::TextureFormat::Depth24PlusStencil8)
            vd.format = wgpu::TextureFormat::Stencil8;
    }
    // An sRGB view of a storage-capable texture: the view inherits StorageBinding, which no sRGB format
    // allows ("usage ... includes StorageBinding, which is incompatible with the format"). Such a view is
    // only ever sampled / rendered, so it drops the storage usage.
    if ((t.usage & 0x8u) && vd.format != wgpu::TextureFormat::Undefined && fmt && format_is_srgb(fmt))
        vd.usage = static_cast<wgpu::TextureUsage>(t.usage & ~0x8u) | wgpu::TextureUsage::CopySrc;
    wgpu::TextureView v = t.texture.CreateView(&vd);
    record_view_meta(v, t.texture, &vd);
    if (t.views.size() >= 64) t.views.erase(t.views.begin());
    t.views.emplace_back(key2, v);
    return v;
}

void NativeExecutor::Impl::create_sampler_v1(const Packet& p) {  // _handleCreateSampler
    const auto c = read_payload<GpuCreateSamplerPayload>(p);
    wgpu::SamplerDescriptor sd{};
    sd.addressModeU = wgpu_address(c.address_u);
    sd.addressModeV = wgpu_address(c.address_v);
    sd.addressModeW = wgpu_address(c.address_w);
    sd.magFilter = c.mag_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
    sd.minFilter = c.min_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
    sd.mipmapFilter = c.mipmap_filter == 1 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
    sd.maxAnisotropy = static_cast<uint16_t>(std::min<uint32_t>(std::max<uint32_t>(1, c.max_anisotropy), 65535));
    samplers[c.id] = device.CreateSampler(&sd);
    comparison_samplers.erase(c.id);
    ++stats.samplers_created;
}

void NativeExecutor::Impl::create_sampler_v2(const Packet& p) {  // RenderStatePackets._createSampler / decodeSampler2Packet
    const auto c = read_payload<GpuCreateSampler2Payload>(p);
    wgpu::SamplerDescriptor sd{};
    sd.addressModeU = wgpu_address(c.address_u);
    sd.addressModeV = wgpu_address(c.address_v);
    sd.addressModeW = wgpu_address(c.address_w);
    sd.magFilter = c.mag_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
    sd.minFilter = c.min_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
    sd.mipmapFilter = c.mipmap_filter == 1 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
    sd.lodMinClamp = c.lod_min_clamp;
    sd.lodMaxClamp = c.lod_max_clamp;
    sd.maxAnisotropy = std::max<uint16_t>(1, c.max_anisotropy);
    if (c.compare != 0) sd.compare = wgpu_compare(c.compare);
    samplers[c.id] = device.CreateSampler(&sd);
    if (c.compare != 0) comparison_samplers.insert(c.id);
    else comparison_samplers.erase(c.id);
    ++stats.samplers_created;
}

// CopyTexture with reserved = kCopyTextureTranscode: a block-compressed texture and an uncompressed one with
// the same bytes per block, through a scratch buffer (texture -> buffer -> texture).
template <class Bad>
void NativeExecutor::Impl::record_texture_transcode_copy(wgpu::CommandEncoder& enc, const GpuCopyTexturePayload& c, TextureEntry& dt,
                                       const TextureEntry& st, Bad&& bad) {
    const TextureGeometry& dg = dt.geom;
    const TextureGeometry& sg = st.geom;
    const FormatInfo& sf = format_info(sg.format);
    const FormatInfo& df = format_info(dg.format);
    if (dg.dimension != 1 || sg.dimension != 1 || dt.promoted_1d || st.promoted_1d || dt.bc3d_fallback ||
        st.bc3d_fallback || dt.sample_count != 1 || st.sample_count != 1 ||
        format_is_depth_or_stencil(dg.format) || format_is_depth_or_stencil(sg.format)) {
        return bad("block reinterpretation needs single-sample 2D color textures");
    }
    if (sf.bytes == 0 || sf.bytes != df.bytes || sf.compressed == df.compressed) {
        return bad("block reinterpretation formats do not match");
    }
    if ((dt.usage & GpuTextureUsage::CopyDst) == 0) return bad("destination is not COPY_DST");
    if (c.src_mip >= sg.mips || c.dst_mip >= dg.mips) return bad("mip level out of range");
    if (c.width == 0 || c.height == 0 || c.depth_or_layers == 0) return;
    const uint32_t sbw = sf.compressed ? sf.block_w : 1, sbh = sf.compressed ? sf.block_h : 1;
    const uint32_t dbw = df.compressed ? df.block_w : 1, dbh = df.compressed ? df.block_h : 1;
    if (c.width % sbw || c.height % sbh || c.src_x % sbw || c.src_y % sbh || c.dst_x % dbw || c.dst_y % dbh) {
        return bad("block reinterpretation region is not block aligned");
    }
    const uint32_t cols = c.width / sbw, rows = c.height / sbh;
    const uint32_t dw = cols * dbw, dh = rows * dbh;
    auto up = [](uint32_t v, uint32_t b) { return (v + b - 1) / b * b; };
    auto mip_dim = [](uint32_t v, uint32_t m) { return std::max<uint32_t>(1u, v >> m); };
    const uint32_t sw = up(mip_dim(sg.width, c.src_mip), sbw), sh = up(mip_dim(sg.height, c.src_mip), sbh);
    const uint32_t pw = up(mip_dim(dg.width, c.dst_mip), dbw), ph = up(mip_dim(dg.height, c.dst_mip), dbh);
    if (uint64_t{c.src_x} + c.width > sw || uint64_t{c.src_y} + c.height > sh ||
        uint64_t{c.dst_x} + dw > pw || uint64_t{c.dst_y} + dh > ph ||
        uint64_t{c.src_z} + c.depth_or_layers > sg.depth_or_layers ||
        uint64_t{c.dst_z} + c.depth_or_layers > dg.depth_or_layers) {
        return bad("block reinterpretation region out of range");
    }
    const uint32_t row_bytes = cols * sf.bytes;
    const uint32_t bpr = (row_bytes + 255u) / 256u * 256u;
    wgpu::BufferDescriptor bd{};
    bd.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
    bd.size = uint64_t{bpr} * rows * c.depth_or_layers;
    wgpu::Buffer scratch = device.CreateBuffer(&bd);
    wgpu::TexelCopyTextureInfo src{};
    src.texture = st.texture;
    src.mipLevel = c.src_mip;
    src.origin = {c.src_x, c.src_y, c.src_z};
    src.aspect = wgpu::TextureAspect::All;
    wgpu::TexelCopyBufferInfo mid{};
    mid.buffer = scratch;
    mid.layout.bytesPerRow = bpr;
    mid.layout.rowsPerImage = rows;
    const wgpu::Extent3D sext{c.width, c.height, c.depth_or_layers};
    enc.CopyTextureToBuffer(&src, &mid, &sext);
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = dt.texture;
    dst.mipLevel = c.dst_mip;
    dst.origin = {c.dst_x, c.dst_y, c.dst_z};
    dst.aspect = wgpu::TextureAspect::All;
    const wgpu::Extent3D dext{dw, dh, c.depth_or_layers};
    enc.CopyBufferToTexture(&mid, &dst, &dext);
    dt.dirty_by |= kDirtyCopy;
    ++dt.depth_gen;
    ++stats.texture_copies;
}

// CopyTexture (opcode 62): validated against the tracked geometry (a bad copy is a packet error,
// never a Dawn validation error), then recorded as copyTextureToTexture.
void NativeExecutor::Impl::record_texture_copy(wgpu::CommandEncoder& enc, const CopyTextureCmd& cmd) {
    const GpuCopyTexturePayload& c = cmd.copy;
    const uint16_t op = static_cast<uint16_t>(kGpuOpcodeCopyTexture);
    if (!cmd.dst || !cmd.src) {
        packet_error(op, "CopyTexture: unknown texture " + std::to_string(!cmd.dst ? c.dst_id : c.src_id));
        return;
    }
    // The live entry while it is still the texture of packet time (its depth_gen moves), else the
    // packet-time snapshot (the title released it after recording the copy).
    const auto di = textures.find(c.dst_id);
    const auto si = textures.find(c.src_id);
    const bool dst_live = di != textures.end() && di->second.texture.Get() == cmd.dst->texture.Get();
    const bool src_live = si != textures.end() && si->second.texture.Get() == cmd.src->texture.Get();
    TextureEntry& dt = dst_live ? di->second : *cmd.dst;
    const TextureEntry& st = src_live ? si->second : *cmd.src;
    const TextureGeometry& dg = dt.geom;
    const TextureGeometry& sg = st.geom;
    auto bad = [&](const char* why) { packet_error(op, std::string("CopyTexture: ") + why); };
    if (c.reserved == kCopyTextureTranscode) {
        return record_texture_transcode_copy(enc, c, dt, st, bad);
    }
    if (dg.dimension != sg.dimension || dt.promoted_1d || st.promoted_1d || dt.bc3d_fallback || st.bc3d_fallback) {
        return bad("textures are not both 2D or both 3D");
    }
    if (!copy_compatible_formats(dg.format, sg.format) || dt.sample_count != st.sample_count) {
        return bad("formats or sample counts are not copy-compatible");
    }
    if (c.src_mip >= sg.mips || c.dst_mip >= dg.mips) return bad("mip level out of range");
    if (c.width == 0 || c.height == 0 || c.depth_or_layers == 0) return;  // empty: nothing to copy
    const FormatInfo& fi = format_info(dg.format);
    const bool whole_only = format_is_depth_or_stencil(dg.format) || dt.sample_count > 1;
    const bool is3d = dg.dimension == 2;
    const uint32_t bw = fi.compressed ? fi.block_w : 1, bh = fi.compressed ? fi.block_h : 1;
    auto up = [](uint32_t v, uint32_t b) { return (v + b - 1) / b * b; };
    auto mip_dim = [](uint32_t v, uint32_t m) { return std::max<uint32_t>(1u, v >> m); };
    auto aligned = [](uint32_t v, uint32_t b) { return b <= 1 || v % b == 0; };
    // Compressed textures are addressed in their physical (block rounded) mip size.
    const uint32_t sw = up(mip_dim(sg.width, c.src_mip), bw), sh = up(mip_dim(sg.height, c.src_mip), bh);
    const uint32_t dw = up(mip_dim(dg.width, c.dst_mip), bw), dh = up(mip_dim(dg.height, c.dst_mip), bh);
    const uint32_t sd = is3d ? mip_dim(sg.depth_or_layers, c.src_mip) : sg.depth_or_layers;
    const uint32_t dd = is3d ? mip_dim(dg.depth_or_layers, c.dst_mip) : dg.depth_or_layers;
    const uint64_t sx = uint64_t{c.src_x} + c.width, sy = uint64_t{c.src_y} + c.height,
                   sz = uint64_t{c.src_z} + c.depth_or_layers;
    const uint64_t dx = uint64_t{c.dst_x} + c.width, dy = uint64_t{c.dst_y} + c.height,
                   dz = uint64_t{c.dst_z} + c.depth_or_layers;
    if (sx > sw || sy > sh || sz > sd || dx > dw || dy > dh || dz > dd) return bad("region out of range");
    if (!aligned(c.src_x, bw) || !aligned(c.dst_x, bw) || !aligned(c.src_y, bh) || !aligned(c.dst_y, bh) ||
        !aligned(c.width, bw) || !aligned(c.height, bh)) {
        return bad("compressed region is not block aligned");
    }
    if (whole_only && (c.width != sw || c.height != sh || c.depth_or_layers != sd || sw != dw || sh != dh ||
                       sd != dd || c.src_x || c.src_y || c.src_z || c.dst_x || c.dst_y || c.dst_z)) {
        return bad("depth/stencil or multisampled textures are copied whole");
    }
    wgpu::TexelCopyTextureInfo src{};
    src.texture = st.texture;
    src.mipLevel = c.src_mip;
    src.origin = {c.src_x, c.src_y, c.src_z};
    src.aspect = wgpu::TextureAspect::All;
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = dt.texture;
    dst.mipLevel = c.dst_mip;
    dst.origin = {c.dst_x, c.dst_y, c.dst_z};
    dst.aspect = wgpu::TextureAspect::All;
    const wgpu::Extent3D extent{c.width, c.height, c.depth_or_layers};
    enc.CopyTextureToTexture(&src, &dst, &extent);
    dt.dirty_by |= kDirtyCopy;
    ++dt.depth_gen;
    ++stats.texture_copies;
}

// CopyBuffer (opcode 57): validated against packet-time buffer snapshots, then recorded as CopyBufferToBuffer.
void NativeExecutor::Impl::record_buffer_copy(wgpu::CommandEncoder& enc, const CopyBufferCmd& cmd) {
    const GpuCopyBufferPayload& c = cmd.copy;
    const uint16_t op = static_cast<uint16_t>(kGpuOpcodeCopyBuffer);
    auto bad = [&](const char* why) { packet_error(op, std::string("CopyBuffer: ") + why); };
    if (c.size == 0u) return;
    if (!cmd.dst.buffer || !cmd.src.buffer) return bad("missing buffer handle");
    if (c.dst_id == c.src_id || cmd.dst.buffer.Get() == cmd.src.buffer.Get()) return bad("same source and destination");
    if (((c.src_offset | c.dst_offset | c.size) & 3u) != 0u) return bad("offset or size is not 4-byte aligned");
    if (c.src_offset > cmd.src.size || c.size > cmd.src.size - c.src_offset) return bad("source range out of bounds");
    if (c.dst_offset > cmd.dst.size || c.size > cmd.dst.size - c.dst_offset) return bad("destination range out of bounds");
    // create_buffer grants CopySrc to non-MapRead Uniform/Storage buffers as well as explicit CopySrc.
    const bool src_ok = ((cmd.src.usage & (0x04u | 0xC0u)) != 0u) && ((cmd.src.usage & 0x01u) == 0u);
    const bool dst_ok = (cmd.dst.usage & 0x08u) != 0u;
    if (!src_ok || !dst_ok) return bad("buffer missing CopySrc or CopyDst usage");
    enc.CopyBufferToBuffer(cmd.src.buffer, c.src_offset, cmd.dst.buffer, c.dst_offset, c.size);
}

}  // namespace playgta6::gpu::native_exec
