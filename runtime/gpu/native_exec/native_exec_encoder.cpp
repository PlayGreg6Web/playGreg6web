// NativeExecutor::Impl translation unit: native_exec_encoder.cpp
#include "gpu/native_exec/native_executor_encoder.h"

namespace playgta6::gpu::native_exec {

namespace {
struct SubmitCopyBaseline {
    uint64_t submit_seq = 0;
    uint64_t submit_epoch = 0;
    uint64_t copy_dispatches = 0;
    uint64_t copy_bytes = 0;
};
constexpr size_t kMaxSubmitCopyBaselines = 64;
std::mutex g_submit_copy_mu;
std::unordered_map<const NativeExecutor::Impl*, SubmitCopyBaseline> g_submit_copy_baselines;

void submit_copy_totals(const NativeExecutor::Impl& s, uint64_t* dispatches, uint64_t* bytes) noexcept {
    *dispatches = s.stats.storage_alias_copy_dispatches + s.stats.depth_float_copies +
                  s.stats.norm16_twin_copies + s.stats.float_depth_twin_copies +
                  s.stats.rgb9e5_twin_copies + s.stats.bitcast_twin_copies;
    *bytes = s.stats.storage_alias_copy_bytes;
}

void submit_copy_delta(const NativeExecutor::Impl& s, uint64_t* dispatches, uint64_t* bytes) {
    uint64_t cur_d = 0, cur_b = 0;
    submit_copy_totals(s, &cur_d, &cur_b);
    std::lock_guard<std::mutex> lock(g_submit_copy_mu);
    auto it = g_submit_copy_baselines.find(&s);
    if (it == g_submit_copy_baselines.end() || cur_d < it->second.copy_dispatches || cur_b < it->second.copy_bytes) {
        *dispatches = cur_d;
        *bytes = cur_b;
        return;
    }
    if (it->second.submit_epoch != s.submit_epoch || it->second.submit_seq != s.submit_seq) {
        it->second = SubmitCopyBaseline{s.submit_seq, s.submit_epoch, cur_d, cur_b};
        *dispatches = 0;
        *bytes = 0;
        return;
    }
    *dispatches = cur_d - it->second.copy_dispatches;
    *bytes = cur_b - it->second.copy_bytes;
}

void note_submit_copy_baseline(const NativeExecutor::Impl& s) {
    uint64_t cur_d = 0, cur_b = 0;
    submit_copy_totals(s, &cur_d, &cur_b);
    std::lock_guard<std::mutex> lock(g_submit_copy_mu);
    if (g_submit_copy_baselines.size() >= kMaxSubmitCopyBaselines &&
        g_submit_copy_baselines.find(&s) == g_submit_copy_baselines.end()) {
        g_submit_copy_baselines.clear();
    }
    g_submit_copy_baselines[&s] = SubmitCopyBaseline{s.submit_seq, s.submit_epoch, cur_d, cur_b};
}
}  // namespace

bool NativeExecutor::Impl::ds_proxyable(const BeginPassCmd& b) const {
    if (!b.has_ds || b.ds.texture_id == 0 || !format_is_depth(b.ds_fmt)) return false;
    auto it = textures.find(b.ds.texture_id);
    if (it == textures.end()) return false;
    const TextureEntry& t = it->second;
    return t.geom.dimension == 1 && t.sample_count == 1 && (t.usage & 0x4u) != 0;  // TextureBinding
}

wgpu::RenderPipeline NativeExecutor::Impl::depth_proxy_blit_pipeline(uint8_t fmt) {
    if (auto it = att_ds_blit_pipes.find(fmt); it != att_ds_blit_pipes.end()) return it->second;
    if (!att_ds_blit_mod) {
        static constexpr const char kWgsl[] = R"(
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(i & 2u) * 2.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}
@group(0) @binding(0) var dtex: texture_depth_2d;
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(dtex, vec2<i32>(pos.xy), 0);
}
)";
        att_ds_blit_mod = make_module(kWgsl);
    }
    if (!att_ds_blit_bgl) {
        wgpu::BindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = wgpu::ShaderStage::Fragment;
        le.texture.sampleType = wgpu::TextureSampleType::Depth;
        le.texture.viewDimension = wgpu::TextureViewDimension::e2D;
        wgpu::BindGroupLayoutDescriptor bld{};
        bld.entryCount = 1;
        bld.entries = &le;
        att_ds_blit_bgl = device.CreateBindGroupLayout(&bld);
    }
    if (!att_ds_blit_mod || !att_ds_blit_bgl) return nullptr;
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &att_ds_blit_bgl;
    wgpu::PipelineLayout pl = device.CreatePipelineLayout(&pld);
    wgpu::FragmentState fs{};
    fs.module = att_ds_blit_mod;
    fs.entryPoint = {"fs", 2};
    wgpu::DepthStencilState ds{};
    ds.format = wgpu_format(fmt);
    ds.depthWriteEnabled = wgpu::OptionalBool::True;
    ds.depthCompare = wgpu::CompareFunction::Always;
    ds.stencilReadMask = 0;
    ds.stencilWriteMask = 0;
    wgpu::RenderPipelineDescriptor rd{};
    rd.layout = pl;
    rd.vertex.module = att_ds_blit_mod;
    rd.vertex.entryPoint = {"vs", 2};
    rd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rd.primitive.cullMode = wgpu::CullMode::None;
    rd.fragment = &fs;
    rd.depthStencil = &ds;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rd);
    if (pipe) att_ds_blit_pipes.emplace(fmt, pipe);
    return pipe;
}

wgpu::TextureView NativeExecutor::Impl::setup_depth_proxy(Encoder& e, const BeginPassCmd& b,
                                                          const AttachmentProxyPlan& plan) {
    auto it = textures.find(b.ds.texture_id);
    if (it == textures.end()) return b.ds_view;
    const TextureEntry& t = it->second;
    wgpu::TextureView pv;
    wgpu::Texture pt = attachment_proxy(t.geom.format, b.ds_fmt, kGpuMaxColorAttachments, plan.pass, &pv);
    if (!pt || !pv) return b.ds_view;
    Encoder::AttachmentProxy px;
    px.proxy = pt;
    px.real = t.texture;
    px.mip = b.ds.view.base_mip_level;
    px.layer = b.ds.view.base_array_layer;
    px.w = b.ds_size.width;
    px.h = b.ds_size.height;
    px.store = !b.ds.depth_read_only && b.ds.depth_store_op == 1;
    px.is_depth = true;
    px.fmt = b.ds_fmt ? b.ds_fmt : t.geom.format;
    if (b.ds.depth_read_only || b.ds.depth_load_op == 1) e.proxy_copy(px, false);
    e.proxies.push_back(std::move(px));
    ++stats.render_pass_proxied_colors;
    return pv;
}

void NativeExecutor::Impl::Encoder::proxy_copy(const AttachmentProxy& p, bool out) {
    if (p.is_depth) {
        wgpu::RenderPipeline pipe = s.depth_proxy_blit_pipeline(p.fmt);
        if (!pipe || !s.att_ds_blit_bgl) return;
        wgpu::TextureViewDescriptor sv{};
        sv.format = wgpu::TextureFormat::Undefined;
        sv.dimension = wgpu::TextureViewDimension::e2D;
        sv.aspect = wgpu::TextureAspect::DepthOnly;
        sv.baseMipLevel = out ? 0 : p.mip;
        sv.mipLevelCount = 1;
        sv.baseArrayLayer = out ? 0 : p.layer;
        sv.arrayLayerCount = 1;
        wgpu::TextureViewDescriptor dv{};
        dv.format = wgpu_format(p.fmt);
        dv.dimension = wgpu::TextureViewDimension::e2D;
        dv.aspect = wgpu::TextureAspect::All;
        dv.baseMipLevel = out ? p.mip : 0;
        dv.mipLevelCount = 1;
        dv.baseArrayLayer = out ? p.layer : 0;
        dv.arrayLayerCount = 1;
        wgpu::BindGroupEntry be{};
        be.binding = 0;
        be.textureView = (out ? p.proxy : p.real).CreateView(&sv);
        wgpu::BindGroupDescriptor bd{};
        bd.layout = s.att_ds_blit_bgl;
        bd.entryCount = 1;
        bd.entries = &be;
        wgpu::BindGroup bg = s.device.CreateBindGroup(&bd);
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = (out ? p.real : p.proxy).CreateView(&dv);
        da.depthLoadOp = out ? wgpu::LoadOp::Load : wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 0.0f;
        if (p.fmt == 47 || p.fmt == 49) {  // depth24plus-stencil8 / depth32float-stencil8
            da.stencilLoadOp = out ? wgpu::LoadOp::Load : wgpu::LoadOp::Clear;
            da.stencilStoreOp = wgpu::StoreOp::Store;
            da.stencilClearValue = 0;
        }
        wgpu::RenderPassDescriptor rp{};
        rp.depthStencilAttachment = &da;
        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
        pass.SetViewport(0.0f, 0.0f, static_cast<float>(p.w), static_cast<float>(p.h), 0.0f, 1.0f);
        pass.SetScissorRect(0, 0, p.w, p.h);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, bg);
        pass.Draw(3);
        pass.End();
        return;
    }
    wgpu::TexelCopyTextureInfo real{};
    real.texture = p.real;
    real.mipLevel = p.mip;
    real.origin = {0, 0, p.layer};
    wgpu::TexelCopyTextureInfo prox{};
    prox.texture = p.proxy;
    const wgpu::Extent3D size{p.w, p.h, 1};
    if (out) enc.CopyTextureToTexture(&prox, &real, &size);
    else enc.CopyTextureToTexture(&real, &prox, &size);
}

void NativeExecutor::Impl::Encoder::proxies_out() {
    for (const AttachmentProxy& p : proxies)
        if (p.store) proxy_copy(p, true);
}

void NativeExecutor::Impl::Encoder::release_snaps() {
    for (SnapEntry& se : snap_cache) s.snap_free.push_back(std::move(se.snap));
    snap_cache.clear();
    snap_cache_bytes = 0;
}

wgpu::Buffer NativeExecutor::Impl::Encoder::snap_lookup(const void* buf, uint64_t off, uint64_t size) const {
    for (const SnapEntry& se : snap_cache) {
        if (se.buf != buf || se.off != off || se.size != size) continue;
        auto it = buf_writes.find(buf);
        if (it != buf_writes.end())
            for (const WriteRange& w : it->second)
                if (w.seq > se.seq && w.off < off + size && off < w.end) return nullptr;
        return se.snap;
    }
    return nullptr;
}

void NativeExecutor::Impl::Encoder::note_write(const void* buf, uint64_t off, uint64_t size) {
    std::vector<WriteRange>& v = buf_writes[buf];
    const uint64_t end = (size == 0 || off > UINT64_MAX - size) ? UINT64_MAX : off + size;
    if (end <= off) return;
    ++write_seq;
    auto lo = std::lower_bound(v.begin(), v.end(), off,
                               [](const WriteRange& w, uint64_t p) { return w.end <= p; });
    if (lo != v.end() && lo->off == off && lo->end == end) {
        lo->seq = write_seq;
        return;
    }
    uint64_t m_off = off, m_end = end;
    auto hi = lo;
    while (hi != v.end() && hi->off < m_end) {
        m_off = std::min(m_off, hi->off);
        m_end = std::max(m_end, hi->end);
        ++hi;
    }
    if (lo == hi) {
        v.insert(lo, WriteRange{m_off, m_end, write_seq});
    } else {
        lo->off = m_off;
        lo->end = m_end;
        lo->seq = write_seq;
        if (lo + 1 < hi) v.erase(lo + 1, hi);
    }
    if (v.size() > 256) {  // merge the two neighbors with the smallest gap (minimal false overlap)
        size_t best = 0;
        uint64_t best_gap = UINT64_MAX;
        for (size_t i = 0; i + 1 < v.size(); ++i) {
            const uint64_t gap = v[i + 1].off > v[i].end ? (v[i + 1].off - v[i].end) : 0;
            if (gap < best_gap) { best_gap = gap; best = i; }
        }
        v[best].end = std::max(v[best].end, v[best + 1].end);
        v[best].seq = std::max(v[best].seq, v[best + 1].seq);
        v.erase(v.begin() + static_cast<std::ptrdiff_t>(best + 1));
    }
}

void NativeExecutor::Impl::Encoder::reset_render_pass_state() {
    bound_render_pipe = nullptr;
    for (BoundGroup& g : bound_render_groups) g = BoundGroup{};
    for (BoundVb& vb : bound_vbs) vb = BoundVb{};
    bound_ib = BoundIb{};
    bound_viewport = BoundViewport{};
    bound_scissor = BoundScissor{};
    bound_stencil_ref = BoundStencilRef{};
    bound_blend_const = BoundBlendConst{};
}

void NativeExecutor::Impl::Encoder::reset_compute_pass_state() {
    bound_compute_pipe = nullptr;
    for (BoundGroup& g : bound_compute_groups) g = BoundGroup{};
}

bool NativeExecutor::Impl::Encoder::float_bits_eq(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof ba);
    std::memcpy(&bb, &b, sizeof bb);
    return ba == bb;
}

bool NativeExecutor::Impl::Encoder::double_bits_eq(double a, double b) {
    uint64_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof ba);
    std::memcpy(&bb, &b, sizeof bb);
    return ba == bb;
}

bool NativeExecutor::Impl::Encoder::bind_group_matches(const BoundGroup& cur, WGPUBindGroup h, size_t offset_count,
                                       const uint32_t* offsets) {
    if (!cur.valid || cur.handle != h || static_cast<size_t>(cur.offset_count) != offset_count) return false;
    for (size_t i = 0; i < offset_count; ++i) {
        if (cur.offsets[i] != offsets[i]) return false;
    }
    return true;
}

void NativeExecutor::Impl::Encoder::record_bind_group(BoundGroup& cur, WGPUBindGroup h, size_t offset_count, const uint32_t* offsets) {
    if (offset_count > kTrackedDynamicOffsets || (offset_count > 0 && offsets == nullptr)) {
        cur = BoundGroup{};
        return;
    }
    cur.handle = h;
    cur.offset_count = static_cast<uint32_t>(offset_count);
    if (offset_count > 0) std::memcpy(cur.offsets, offsets, offset_count * sizeof(uint32_t));
    cur.valid = true;
}

void NativeExecutor::Impl::Encoder::set_render_pipeline(const wgpu::RenderPipeline& pipe) {
    const WGPURenderPipeline h = pipe.Get();
    if (h != nullptr && bound_render_pipe == h) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetPipeline(pipe);
    bound_render_pipe = h;
}

void NativeExecutor::Impl::Encoder::set_render_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                                   const uint32_t* offsets) {
    const WGPUBindGroup h = group.Get();
    if (group_index < kTrackedBindGroups) {
        BoundGroup& cur = bound_render_groups[group_index];
        if (offset_count <= kTrackedDynamicOffsets && (offset_count == 0 || offsets != nullptr) &&
            bind_group_matches(cur, h, offset_count, offsets)) {
            ++s.stats.redundant_state_calls_skipped;
            return;
        }
        rpass.SetBindGroup(group_index, group, offset_count, offsets);
        record_bind_group(cur, h, offset_count, offsets);
        return;
    }
    rpass.SetBindGroup(group_index, group, offset_count, offsets);
}

void NativeExecutor::Impl::Encoder::set_vertex_buffer(uint32_t slot, const wgpu::Buffer& buffer, uint64_t offset, uint64_t size) {
    const WGPUBuffer h = buffer.Get();
    if (slot < kTrackedVertexBuffers) {
        BoundVb& cur = bound_vbs[slot];
        if (cur.valid && cur.handle == h && cur.offset == offset && cur.size == size) {
            ++s.stats.redundant_state_calls_skipped;
            return;
        }
        rpass.SetVertexBuffer(slot, buffer, offset, size);
        cur = BoundVb{h, offset, size, true};
        return;
    }
    rpass.SetVertexBuffer(slot, buffer, offset, size);
}

void NativeExecutor::Impl::Encoder::set_index_buffer(const wgpu::Buffer& buffer, wgpu::IndexFormat format, uint64_t offset, uint64_t size) {
    const WGPUBuffer h = buffer.Get();
    if (bound_ib.valid && bound_ib.handle == h && bound_ib.format == format && bound_ib.offset == offset &&
        bound_ib.size == size) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetIndexBuffer(buffer, format, offset, size);
    bound_ib = BoundIb{h, format, offset, size, true};
}

void NativeExecutor::Impl::Encoder::set_viewport(float x, float y, float w, float h, float min_d, float max_d) {
    if (bound_viewport.valid && float_bits_eq(bound_viewport.x, x) && float_bits_eq(bound_viewport.y, y) &&
        float_bits_eq(bound_viewport.w, w) && float_bits_eq(bound_viewport.h, h) &&
        float_bits_eq(bound_viewport.min_d, min_d) && float_bits_eq(bound_viewport.max_d, max_d)) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetViewport(x, y, w, h, min_d, max_d);
    bound_viewport = BoundViewport{x, y, w, h, min_d, max_d, true};
}

void NativeExecutor::Impl::Encoder::set_scissor_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (bound_scissor.valid && bound_scissor.x == x && bound_scissor.y == y && bound_scissor.w == w &&
        bound_scissor.h == h) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetScissorRect(x, y, w, h);
    bound_scissor = BoundScissor{x, y, w, h, true};
}

void NativeExecutor::Impl::Encoder::set_stencil_reference(uint32_t ref) {
    if (bound_stencil_ref.valid && bound_stencil_ref.ref == ref) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetStencilReference(ref);
    bound_stencil_ref = BoundStencilRef{ref, true};
}

void NativeExecutor::Impl::Encoder::set_blend_constant(const wgpu::Color& color) {
    if (bound_blend_const.valid && double_bits_eq(bound_blend_const.r, color.r) &&
        double_bits_eq(bound_blend_const.g, color.g) && double_bits_eq(bound_blend_const.b, color.b) &&
        double_bits_eq(bound_blend_const.a, color.a)) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    rpass.SetBlendConstant(&color);
    bound_blend_const = BoundBlendConst{color.r, color.g, color.b, color.a, true};
}

void NativeExecutor::Impl::Encoder::set_compute_pipeline(const wgpu::ComputePipeline& pipe) {
    const WGPUComputePipeline h = pipe.Get();
    if (h != nullptr && bound_compute_pipe == h) {
        ++s.stats.redundant_state_calls_skipped;
        return;
    }
    cpass.SetPipeline(pipe);
    bound_compute_pipe = h;
}

void NativeExecutor::Impl::Encoder::set_compute_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                                    const uint32_t* offsets) {
    const WGPUBindGroup h = group.Get();
    if (group_index < kTrackedBindGroups) {
        BoundGroup& cur = bound_compute_groups[group_index];
        if (offset_count <= kTrackedDynamicOffsets && (offset_count == 0 || offsets != nullptr) &&
            bind_group_matches(cur, h, offset_count, offsets)) {
            ++s.stats.redundant_state_calls_skipped;
            return;
        }
        cpass.SetBindGroup(group_index, group, offset_count, offsets);
        record_bind_group(cur, h, offset_count, offsets);
        return;
    }
    cpass.SetBindGroup(group_index, group, offset_count, offsets);
}

void NativeExecutor::Impl::Encoder::bind(uint32_t g, const wgpu::BindGroup& group, const std::vector<uint32_t>& offsets,
                  std::shared_ptr<const BgUsage> usage) {
    if (g >= kBindSlots) {  // outside the tracked slots: encoded right away
        if (rpass) set_render_bind_group(g, group, offsets.size(), offsets.data());
        else if (cpass) set_compute_bind_group(g, group, offsets.size(), offsets.data());
        return;
    }
    const uint8_t bit = static_cast<uint8_t>(1u << g);
    StreamGroup& w = want[g];
    w.group = group;
    w.offsets.assign(offsets.begin(), offsets.end());  // keeps the slot's capacity
    w.usage = std::move(usage);
    want_mask |= bit;
    dirty_binds |= bit;
}

void NativeExecutor::Impl::Encoder::set_continuation(const wgpu::RenderPassColorAttachment* colors, uint32_t count,
                              const wgpu::RenderPassDepthStencilAttachment* ds) {
    cont_color_count = std::min<uint32_t>(count, kGpuMaxColorAttachments);
    cont_discards = false;
    for (uint32_t i = 0; i < cont_color_count; ++i) {
        cont_colors[i] = colors[i];
        if (!cont_colors[i].view) continue;
        cont_colors[i].loadOp = wgpu::LoadOp::Load;
        if (colors[i].storeOp == wgpu::StoreOp::Discard) cont_discards = true;
    }
    cont_has_ds = ds != nullptr;
    if (ds) {
        cont_ds = *ds;
        if (cont_ds.depthLoadOp != wgpu::LoadOp::Undefined) cont_ds.depthLoadOp = wgpu::LoadOp::Load;
        if (cont_ds.stencilLoadOp != wgpu::LoadOp::Undefined) cont_ds.stencilLoadOp = wgpu::LoadOp::Load;
        if (ds->depthStoreOp == wgpu::StoreOp::Discard || ds->stencilStoreOp == wgpu::StoreOp::Discard)
            cont_discards = true;
    }
}

void NativeExecutor::Impl::Encoder::end_segment() {
    spill_fresh = false;
    seg_close();
    occ_seg_close();
    const bool was_compute = static_cast<bool>(cpass);
    const uint64_t key = pass_key;
    if (rpass) { rpass.End(); rpass = nullptr; }
    if (cpass) { cpass.End(); cpass = nullptr; }
    reset_render_pass_state();
    reset_compute_pass_state();
    note_pass_timing(false, 0);
    s.breadcrumb_pass_end(was_compute, key);
    cut();
    if (!input_caps.empty()) s.inputs_copy(*this);
    dirty_binds = want_mask;
    subst_applied = drop_applied = 0;
    scope.clear();
}

void NativeExecutor::Impl::Encoder::resume_render(bool timed, uint64_t key) {
    if (proxy_reload) {  // a copy between the segments may have written the title's textures
        for (const AttachmentProxy& p : proxies) proxy_copy(p, false);
        proxy_reload = false;
    }
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = cont_color_count;
    rp.colorAttachments = cont_colors.data();
    if (cont_has_ds) rp.depthStencilAttachment = &cont_ds;
    rp.occlusionQuerySet = s.occ_pool;
    wgpu::PassTimestampWrites tw{};
    const bool stamped = timed && s.timer_pass(*this, d3d12_guest::GpuPassKind::Render, key, &tw);
    if (stamped) rp.timestampWrites = &tw;
    reset_render_pass_state();
    rpass = enc.BeginRenderPass(&rp);
    note_pass_timing(stamped, key);
    if (cur_rpipe) set_render_pipeline(cur_rpipe);
    for (uint32_t i = 0; i < vbs.size(); ++i)
        if (vbs[i].buffer) set_vertex_buffer(i, vbs[i].buffer, vbs[i].offset, wgpu::kWholeSize);
    if (ib) set_index_buffer(ib, ib_format, ib_offset, wgpu::kWholeSize);
    if (viewport) {
        const auto& v = *viewport;
        set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]);
    }
    if (scissor) set_scissor_rect((*scissor)[0], (*scissor)[1], (*scissor)[2], (*scissor)[3]);
    if (blend) set_blend_constant(*blend);
    if (stencil_ref) set_stencil_reference(*stencil_ref);
}

void NativeExecutor::Impl::Encoder::resume_compute(bool timed, uint64_t key) {
    wgpu::ComputePassDescriptor cd{};
    wgpu::PassTimestampWrites tw{};
    const bool stamped = timed && s.timer_pass(*this, d3d12_guest::GpuPassKind::Compute, key, &tw);
    if (stamped) cd.timestampWrites = &tw;
    reset_compute_pass_state();
    cpass = enc.BeginComputePass(&cd);
    note_pass_timing(stamped, key);
    if (cur_cpipe) set_compute_pipeline(cur_cpipe);
}

void NativeExecutor::Impl::Encoder::note_pass_timing(bool timed, uint64_t key) {
    pass_timed = timed;
    pass_key = key;
    pass_ops = 0;
}

void NativeExecutor::Impl::Encoder::occ_seg_close() {
    if (!occ_seg_open) return;
    occ_seg_open = false;
    if (rpass) rpass.EndOcclusionQuery();
}

void NativeExecutor::Impl::Encoder::cut() {
    if (rpass || cpass) return;  // never finish/submit while a render or compute pass is still open
    uint64_t copy_dispatches = 0, copy_bytes = 0;
    submit_copy_delta(s, &copy_dispatches, &copy_bytes);
    const uint64_t eff_dispatches = effective_submit_dispatch_weight(
        s.options.submit_max_dispatches, s.sub_direct, copy_dispatches, copy_bytes, s.sub_max_groups);
    const SubmitSplit trigger = submit_split_trigger(s.options.submit_budget_ns, s.sub_est_ns,
                                                     s.options.submit_worst_budget_ns, s.sub_est_worst_ns,
                                                     s.options.breadcrumbs ? 1 : s.options.submit_max_passes, s.sub_passes,
                                                     s.options.submit_max_indirect, s.sub_indirect,
                                                     s.options.submit_max_dispatches, eff_dispatches);
    const bool over = trigger != SubmitSplit::None;
    if (!s.options.split_passes && !over) return;
    done.push_back(enc.Finish());
    enc = s.device.CreateCommandEncoder();
    if (!over) return;
    for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
    s.pending_queue_write_bytes = 0;
    s.stats.command_buffers += done.size();
    switch (trigger) {
        case SubmitSplit::WorstCase: ++s.stats.submit_worst_splits; break;
        case SubmitSplit::CountPasses: ++s.stats.submit_count_splits_passes; break;
        case SubmitSplit::CountIndirect: ++s.stats.submit_count_splits_indirect; break;
        case SubmitSplit::CountDispatches: ++s.stats.submit_count_splits_dispatches; break;
        default: ++s.stats.submit_budget_splits; break;
    }
    if (splitting_compute) ++s.stats.compute_pass_split_submits;
    s.track_submit(done.size());
    note_submit_copy_baseline(s);
    done.clear();
    s.maybe_trim_alias_scratch_midframe();
    s.pump_deferred();
}

void NativeExecutor::Impl::Encoder::submit_now() {
    done.push_back(enc.Finish());
    enc = s.device.CreateCommandEncoder();
    for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
    s.pending_queue_write_bytes = 0;
    s.stats.command_buffers += done.size();
    s.track_submit(done.size());
    note_submit_copy_baseline(s);
    done.clear();
    s.maybe_trim_alias_scratch_midframe();
    s.pump_deferred();
}

void NativeExecutor::Impl::Encoder::submit() {
    done.push_back(enc.Finish());
    for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
    s.pending_queue_write_bytes = 0;
    s.stats.command_buffers += done.size();
    s.track_submit(done.size());
    note_submit_copy_baseline(s);
    done.clear();
    s.pump_deferred();
}

void NativeExecutor::Impl::Encoder::seg_begin(wgpu::PassTimestampWrites& tw, bool timed, uint64_t hash) {
    seg_open = false;
    if (!timed || !s.features.timestamp_inside_passes) return;
    seg_open = true;
    seg_end = tw.endOfPassWriteIndex;
    seg_hash = hash;
    tw.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
}

wgpu::QuerySet NativeExecutor::Impl::Encoder::timer_queries() const { return s.timer_slots[static_cast<size_t>(timer_slot)].queries; }

void NativeExecutor::Impl::Encoder::seg_close() {  // writes the open segment's end timestamp into the active pass
    if (!seg_open) return;
    seg_open = false;
    if (rpass) rpass.WriteTimestamp(timer_queries(), seg_end);
    else if (cpass) cpass.WriteTimestamp(timer_queries(), seg_end);
}

void NativeExecutor::Impl::Encoder::seg_switch(uint64_t hash, d3d12_guest::GpuPassKind kind) {
    if (!seg_open || hash == seg_hash) return;
    seg_close();
    uint32_t b = 0, en = 0;
    if (!s.time_ring->add_pass(hash, kind, &b, &en)) return;
    if (rpass) rpass.WriteTimestamp(timer_queries(), b);
    else if (cpass) cpass.WriteTimestamp(timer_queries(), b);
    else return;
    seg_open = true;
    seg_end = en;
    seg_hash = hash;
    ++s.stats.timer_segments;
}

void NativeExecutor::Impl::Encoder::end_active() {
    seg_close();
    occ_seg_close();
    const bool ended = rpass || cpass;
    const bool was_compute = static_cast<bool>(cpass);
    const uint64_t key = pass_key;
    if (rpass) {
        rpass.End();
        rpass = nullptr;
        proxies_out();
    }
    if (cpass) { cpass.End(); cpass = nullptr; }
    reset_render_pass_state();
    reset_compute_pass_state();
    note_pass_timing(false, 0);
    if (ended) {
        s.breadcrumb_pass_end(was_compute, key);
        cut();
    }
    if (!input_caps.empty()) s.inputs_copy(*this);
    proxies.clear();
    proxy_reload = false;
    render_area.reset();
    keep_kind = 0;
    explicit_pass = false;
    group0_bound = false;
    bound_groups = 0;
    invalid_binds = 0;
    view_dim_binds = 0;
    sample_type_binds = 0;
    for (auto& g : sample_type_groups) g.reset();
    overridden = 0;
    for (auto& sg : stream_groups) sg = StreamGroup{};
    for (auto& sg : cbound) sg = StreamGroup{};
    alias_replaced = 0;
    alias_swapped.clear();
    for (auto& r : repl) r.clear();
    for (auto& w : want) w = StreamGroup{};
    want_mask = dirty_binds = subst_applied = drop_applied = 0;
    snap_volatile = false;
    scope.clear();
    cur_rpipe = nullptr;
    cur_cpipe = nullptr;
    for (auto& v : vbs) v = VertexBinding{};
    ib = nullptr;
    viewport.reset();
    scissor.reset();
    blend.reset();
    stencil_ref.reset();
    active_pipeline.reset();
    // active_compute survives: the title's compute pipeline stays set across a copy that ended the pass
    // (restore_compute_pipeline re-sets it on the next pass); had_explicit_compute / compute_valid gate it.
    pass_fmt = PassFormats{};
    variant_blocked = false;
}

void NativeExecutor::Impl::Encoder::end_for_copy() {
    const uint8_t kind = rpass ? 1 : cpass ? 2 : keep_kind;
    auto w = want;
    const uint8_t wm = want_mask, bg = bound_groups;
    const uint32_t ib_mask = invalid_binds, vd_mask = view_dim_binds, st_mask = sample_type_binds;
    auto st_groups = sample_type_groups;
    auto cb = vbs;
    auto sgs = stream_groups;
    auto ibuf = ib;
    const auto ibf = ib_format;
    const auto ibo = ib_offset;
    auto vp = viewport;
    auto sc = scissor;
    auto bl = blend;
    auto sr = stencil_ref;
    auto rp = cur_rpipe;
    auto ap = active_pipeline;
    auto pf = pass_fmt;
    const bool ep = explicit_pass, g0 = group0_bound;
    const bool vb = variant_blocked;
    auto px = proxies;  // their contents went to the title's textures (end_active): reloaded on resume
    const auto ra = render_area;
    end_active();
    if (!kind) return;
    keep_kind = kind;
    want = std::move(w);
    want_mask = wm;
    dirty_binds = wm;
    bound_groups = bg;
    invalid_binds = ib_mask;
    view_dim_binds = vd_mask;
    sample_type_binds = st_mask;
    sample_type_groups = std::move(st_groups);
    stream_groups = std::move(sgs);
    group0_bound = g0;
    if (kind == 1) {
        vbs = cb;
        ib = ibuf;
        ib_format = ibf;
        ib_offset = ibo;
        viewport = vp;
        scissor = sc;
        blend = bl;
        stencil_ref = sr;
        cur_rpipe = rp;
        active_pipeline = ap;
        pass_fmt = pf;
        explicit_pass = ep;
        variant_blocked = vb;
        proxies = std::move(px);
        proxy_reload = !proxies.empty();
        render_area = ra;
    }
}

void NativeExecutor::Impl::Encoder::ensure_render() {  // _ensurePresentRenderPass
    if (rpass) return;
    if (keep_kind == 1) {
        keep_kind = 0;
        resume_render();
        return;
    }
    end_active();
    s.refresh_depth_twins(enc, this, this);
    wgpu::RenderPassColorAttachment a = s.swapchain_attachment(
        target, render_pass_opened ? LoadOp::Load : LoadOp::Clear, StoreOp::Store, s.clear_color);
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &a;
    wgpu::PassTimestampWrites tw{};
    const uint64_t key = s.lookahead_hash(*this, idx, false);
    if (s.timer_pass(*this, d3d12_guest::GpuPassKind::Render, key, &tw)) rp.timestampWrites = &tw;
    seg_begin(tw, rp.timestampWrites != nullptr, key);
    rp.occlusionQuerySet = s.occ_pool;
    reset_render_pass_state();
    rpass = enc.BeginRenderPass(&rp);
    note_pass_timing(rp.timestampWrites != nullptr, key);
    render_pass_opened = true;
    set_continuation(&a, 1, nullptr);
}

void NativeExecutor::Impl::Encoder::ensure_compute() {
    if (cpass) return;
    const bool kept = keep_kind == 2;
    if (kept) {
        keep_kind = 0;  // the state kept across a copy stays; the pass restarts with no pipeline
    } else {
        end_active();
    }
    s.refresh_depth_twins(enc, kept ? nullptr : this, this);  // kept groups are bound without a command ahead
    wgpu::ComputePassDescriptor cd{};
    wgpu::PassTimestampWrites tw{};
    const uint64_t key = s.lookahead_hash(*this, idx, true, active_compute);
    if (s.timer_pass(*this, d3d12_guest::GpuPassKind::Compute, key, &tw)) cd.timestampWrites = &tw;
    seg_begin(tw, cd.timestampWrites != nullptr, key);
    reset_compute_pass_state();
    cpass = enc.BeginComputePass(&cd);
    note_pass_timing(cd.timestampWrites != nullptr, key);
    cpass_dispatches = 0;
    cpass_key = key;
}

std::optional<AttachmentSize> NativeExecutor::Impl::Encoder::swapchain_size() const { return AttachmentSize{s.stream_w, s.stream_h}; }

std::optional<AttachmentSize> NativeExecutor::Impl::Encoder::target_size() const {
    if (explicit_pass) return explicit_size;
    return swapchain_size();
}

void NativeExecutor::Impl::reorder_clear_binds() {
    reorder_binds.clear();
    reorder_sa.reset();
    for (auto& v : reorder_vbs) v.reset();
    reorder_ib.reset();
}

// Before a packet: an early read-back flush (end of the previous batch) took the head of pass_cmds; the
// tail it left was already fed.
void NativeExecutor::Impl::reorder_sync() {
    if (reorder_models.empty()) {
        reorder_models.emplace_back(0, true);  // upper bound: attachments / load ops only, whole segment
        reorder_models.emplace_back(8);
        reorder_models.emplace_back(64);
        reorder_models.emplace_back(64, false, true);  // W=64 with the descriptor's buffer ranges (an estimate)
    }
    if (stats.early_readback_flushes != reorder_seen_flushes || pass_cmds.size() < reorder_scanned) {
        reorder_seen_flushes = stats.early_readback_flushes;
        reorder_each([](ReorderWindow& m) { m.barrier(); });
        reorder_scanned = pass_cmds.size();
    }
}

// After a packet: feeds the commands it recorded; a present ends the frame.
void NativeExecutor::Impl::reorder_feed() {
    if (stats.present_packets != reorder_seen_presents) {
        reorder_seen_presents = stats.present_packets;
        reorder_each([](ReorderWindow& m) { m.end_frame(); });
        reorder_clear_binds();
        reorder_mode = ReorderMode::None;
        reorder_scanned = pass_cmds.size();
        return;
    }
    if (pass_cmds.size() < reorder_scanned) {  // BeginFrame / a dropped frame
        reorder_each([](ReorderWindow& m) { m.barrier(); });
        reorder_scanned = 0;
    }
    for (; reorder_scanned < pass_cmds.size(); ++reorder_scanned) reorder_cmd(pass_cmds[reorder_scanned]);
}

// size: the bound range the descriptor names (0: to the end of the buffer), for the tight-range estimate.
RwAccess NativeExecutor::Impl::reorder_buffer(const wgpu::Buffer& b, uint64_t offset, bool write, uint64_t size) {
    RwAccess a;
    a.res = b.Get();
    a.write = write;
    // to the end of the buffer: covers every size fix the executor applies (min-size extension, the remap)
    a.lo = offset;
    a.hi = b.GetSize();
    a.hi_tight = size && size < a.hi - std::min(a.hi, offset) ? offset + size : a.hi;
    return a;
}

std::optional<RwAccess> NativeExecutor::Impl::reorder_buffer_id(uint32_t id, uint64_t offset) {
    auto it = buffers.find(id);
    if (it == buffers.end() || !it->second.buffer) return std::nullopt;
    return reorder_buffer(it->second.buffer, offset, false);
}

RwAccess NativeExecutor::Impl::reorder_texture(const void* tex, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                                    uint8_t aspects, bool write, bool attachment) {
    RwAccess a;
    a.res = tex;
    a.texture = true;
    a.write = write;
    a.attachment = attachment;
    a.mip_base = mip;
    a.mip_count = mips;
    a.layer_base = layer;
    a.layer_count = layers;
    a.aspects = aspects;
    return a;
}

uint8_t NativeExecutor::Impl::reorder_aspects(wgpu::TextureAspect a) {
    return a == wgpu::TextureAspect::StencilOnly ? 2 : a == wgpu::TextureAspect::DepthOnly ? 1 : 3;
}

// Everything a group set by the stream can reach, from the packet-time descriptor alone: its real resources
// (the remap binds from them too; a group over a per-stage limit has no Dawn object and is only this), the
// textures behind its depth / norm16 / stencil views. The access of each binding follows the layout entry
// (uniform, read-only storage, texture: reads; storage, storage texture: writes) and is narrowed to what the
// pipeline's shader does with it at the draw / dispatch (reorder_gather). The created group's record
// (BgInfo) only serves as a cross-check: it is capped and purged, so a group without one is not unknown.
// A bound view the executor cannot trace to a texture and no twin accounts for makes the group unknown.
ReorderBind NativeExecutor::Impl::reorder_resolve(const SetBindGroup2Cmd& c) {
    ReorderBind r;
    auto bit = c.bind_group ? bg_infos.find(c.bind_group.Get()) : bg_infos.end();
    const BgInfo* info = bit != bg_infos.end() && bit->second ? bit->second.get() : nullptr;
    if (dummy_views.size() != reorder_dummy_count) {
        reorder_dummy_count = dummy_views.size();
        reorder_dummy_views.clear();
        for (const auto& kv : dummy_views) reorder_dummy_views.insert(kv.second.Get());
    }
    const BgDesc* d = c.desc.get();
    uint32_t untraced = 0;
    if (info)
        for (const wgpu::BindGroupEntry& e : info->entries) {
            if (!e.textureView) continue;
            auto it = view_meta.find(e.textureView.Get());
            if ((it != view_meta.end() && it->second.tex) || reorder_dummy_views.count(e.textureView.Get())) continue;
            ++untraced;
        }
    switch (reorder_group_gap(c.invalid, d != nullptr, info != nullptr, untraced,
                              d && (!d->twin_texs.empty() || !d->read_texs.empty()))) {
    case ReorderGroupGap::Invalid:
        ++reorder_unknown[kRuInvalid];
        r.known = false;
        return r;
    case ReorderGroupGap::NoDescriptor:
        ++reorder_unknown[kRuNoDesc];
        r.known = false;
        return r;
    case ReorderGroupGap::EntryViewUntraced:
        ++reorder_unknown[kRuEntryView];
        r.known = false;
        break;
    case ReorderGroupGap::None:
        break;
    }
    if (!c.bind_group) ++reorder_resolved[kRrDescOnly];
    else if (!info) ++reorder_resolved[kRrNoInfo];
    r.refinable = static_cast<bool>(c.bind_group);
    for (size_t i = 0; i < d->model.size() && i < d->handles.size(); ++i) {
        const RemapResource& m = d->model[i];
        const BgHandles& h = d->handles[i];
        if (h.buffer) {
            uint64_t off = m.buffer_offset;
            if (m.has_dynamic_offset) {
                if (m.dynamic_offset_index < c.offsets.size()) off += c.offsets[m.dynamic_offset_index];
                else off = 0;
            }
            r.acc.push_back(reorder_buffer(h.buffer, off, m.kind == WgslBindingKind::Storage, m.buffer_size));
            r.binding.push_back(m.binding);
        } else if (h.view) {
            auto it = view_meta.find(h.view.Get());
            if (it == view_meta.end() || !it->second.tex) {
                ++reorder_unknown[kRuViewUntraced];
                r.known = false;
                continue;
            }
            const TexViewMeta& vm = it->second;
            r.acc.push_back(reorder_texture(vm.tex.Get(), vm.base_mip, vm.mip_count, vm.base_layer, vm.layer_count,
                                            reorder_aspects(vm.aspect), m.kind == WgslBindingKind::StorageTexture,
                                            false));
            r.binding.push_back(m.binding);
        }
    }
    for (const std::vector<uint32_t>* ids : {&d->twin_texs, &d->read_texs})
        for (uint32_t id : *ids) {
            auto it = textures.find(id);
            if (it == textures.end() || !it->second.texture) {
                ++reorder_unknown[kRuTwinTexMissing];
                r.known = false;
            } else {
                r.acc.push_back(reorder_texture(it->second.texture.Get(), 0, UINT32_MAX, 0, UINT32_MAX, 3, false, false));
                r.binding.push_back(kNoBinding);
            }
        }
    return r;
}

// The accesses of a draw / dispatch with the current bindings, into reorder_scratch; false: unknown.
bool NativeExecutor::Impl::reorder_gather(std::optional<std::pair<uint32_t, uint64_t>> indirect, bool draw) {
    reorder_scratch.clear();
    bool known = true;
    for (size_t g = 0; g < reorder_binds.size(); ++g) {
        const ReorderBind& b = reorder_binds[g];
        known = known && b.known;
        for (size_t k = 0; k < b.acc.size(); ++k) {
            RwAccess a = b.acc[k];
            if (reorder_sa && b.refinable && b.binding[k] != kNoBinding) {
                const bool was_write = a.write;
                if (!rw_refine(a, reorder_sa->of(static_cast<uint32_t>(g), b.binding[k]))) {
                    ++reorder_resolved[kRrUnreferenced];
                    continue;
                }
                ++reorder_resolved[was_write && !a.write ? kRrReadOnly : kRrKept];
            }
            reorder_scratch.push_back(a);
        }
    }
    if (draw) {
        for (const auto& v : reorder_vbs)
            if (v) reorder_scratch.push_back(*v);
        if (reorder_ib) reorder_scratch.push_back(*reorder_ib);
    }
    if (indirect) {
        if (auto a = reorder_buffer_id(indirect->first, indirect->second)) reorder_scratch.push_back(*a);
        else {
            ++reorder_unknown[kRuIndirectMissing];
            known = false;
        }
    }
    return known;
}

void NativeExecutor::Impl::reorder_begin_pass(const BeginPassCmd& b) {
    uint64_t key = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
    bool loads = true, stores = true;
    std::vector<RwAccess> atts;
    mix(b.color_count);
    for (uint32_t i = 0; i < b.color_count && i < b.colors.size(); ++i) {
        const ColorAtt& a = b.colors[i];
        mix(a.texture_id);
        mix(a.base_mip);
        mix(a.base_layer);
        mix(a.fmt);
        mix(a.samples);
        if (a.texture_id == 0) continue;
        loads = loads && a.load == LoadOp::Load;
        stores = stores && a.store == StoreOp::Store;
        const void* tex = &reorder_swapchain;
        bool vol = false;
        if (!a.swapchain) {
            auto it = textures.find(a.texture_id);
            if (it == textures.end() || !it->second.texture) continue;
            tex = it->second.texture.Get();
            vol = it->second.geom.dimension == 2;
        }
        atts.push_back(reorder_texture(tex, a.base_mip, 1, vol ? 0 : a.base_layer, vol ? UINT32_MAX : 1, 3, true, true));
    }
    mix(b.has_ds);
    if (b.has_ds) {
        const GpuRenderPassDepthStencilAttachment& d = b.ds;
        mix(d.texture_id);
        mix(d.view.base_mip_level);
        mix(d.view.base_array_layer);
        mix(b.ds_fmt);
        mix(d.depth_read_only);
        mix(d.stencil_read_only);
        constexpr auto kLoad = static_cast<uint8_t>(GpuLoadOp::Load);
        constexpr auto kDiscard = static_cast<uint8_t>(GpuStoreOp::Discard);
        loads = loads && (d.depth_read_only || d.depth_load_op == 0 || d.depth_load_op == kLoad) &&
                (d.stencil_read_only || d.stencil_load_op == 0 || d.stencil_load_op == kLoad);
        stores = stores && d.depth_store_op != kDiscard && d.stencil_store_op != kDiscard;
        auto it = textures.find(d.texture_id);
        if (it != textures.end() && it->second.texture)
            atts.push_back(reorder_texture(it->second.texture.Get(), d.view.base_mip_level, 1, d.view.base_array_layer,
                                           1, 3, !(d.depth_read_only && d.stencil_read_only), true));
    }
    reorder_each([&](ReorderWindow& m) { m.begin_render(key, loads, stores, atts); });
}

void NativeExecutor::Impl::reorder_cmd(const PassCmd& c) {
    if (const auto* bp = std::get_if<BeginPassBox>(&c)) {
        reorder_clear_binds();
        reorder_mode = ReorderMode::Render;
        if (*bp) reorder_begin_pass(**bp);
    } else if (std::get_if<EndPassCmd>(&c)) {
        if (reorder_mode == ReorderMode::Render) {
            reorder_each([](ReorderWindow& m) { m.end_render(); });
            reorder_clear_binds();
            reorder_mode = ReorderMode::None;
        }
    } else if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) {
        reorder_sa.reset();  // the remapped group 0 is numbered by the shader, not by the stream
        if (auto it = render_pipelines.find(sp->id); it != render_pipelines.end() && !it->second.auto_meta.remap)
            if (it->second.access && it->second.access->known) reorder_sa = it->second.access;
    } else if (const auto* cp = std::get_if<SetComputePipelineCmd>(&c)) {
        if (reorder_mode != ReorderMode::Compute) {
            reorder_clear_binds();
            reorder_mode = ReorderMode::Compute;
        }
        reorder_sa.reset();
        auto it = compute_pipelines.find(cp->id);
        auto mit = compute_meta.find(cp->id);
        if (it != compute_pipelines.end() && mit != compute_meta.end() && !mit->second.remap && it->second.access &&
            it->second.access->known)
            reorder_sa = it->second.access;
    } else if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&c)) {
        if (bg->group >= 32) return;
        if (reorder_binds.size() <= bg->group) reorder_binds.resize(bg->group + 1);
        reorder_binds[bg->group] = reorder_resolve(*bg);
    } else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&c)) {
        if (b1->group >= 32) return;
        if (reorder_binds.size() <= b1->group) reorder_binds.resize(b1->group + 1);
        ++reorder_unknown[kRuV1Group];
        reorder_binds[b1->group] = ReorderBind{};
        reorder_binds[b1->group].known = false;
    } else if (const auto* vb = std::get_if<SetVertexBufferCmd>(&c)) {
        if (vb->slot < reorder_vbs.size()) reorder_vbs[vb->slot] = reorder_buffer_id(vb->id, vb->offset);
    } else if (const auto* ib = std::get_if<SetIndexBufferCmd>(&c)) {
        reorder_ib = reorder_buffer_id(ib->id, ib->offset);
    } else if (std::get_if<DrawCmd>(&c) || std::get_if<DrawIndexedCmd>(&c)) {
        const bool known = reorder_gather(std::nullopt, true);
        reorder_each([&](ReorderWindow& m) { m.draw(reorder_scratch, known); });
    } else if (std::get_if<DispatchCmd>(&c)) {
        const bool known = reorder_gather(std::nullopt, false);
        reorder_each([&](ReorderWindow& m) { m.dispatch(reorder_scratch, known); });
    } else if (const auto* in = std::get_if<IndirectCmd>(&c)) {
        const bool known = reorder_gather(std::make_pair(in->id, in->offset), in->kind != 2);
        if (in->kind == 2) reorder_each([&](ReorderWindow& m) { m.dispatch(reorder_scratch, known); });
        else reorder_each([&](ReorderWindow& m) { m.draw(reorder_scratch, known); });
    } else if (std::get_if<QueryCmd>(&c)) {
        if (reorder_mode == ReorderMode::Render) reorder_each([](ReorderWindow& m) { m.pin(); });
        else reorder_each([](ReorderWindow& m) { m.barrier(); });
    } else if (std::get_if<ReadbackCmd>(&c) || std::get_if<CopyTextureCmd>(&c) || std::get_if<CopyBufferCmd>(&c) ||
               std::get_if<ResolveQueryCmd>(&c)) {
        reorder_each([](ReorderWindow& m) { m.barrier(); });  // the title's bindings survive (end_for_copy)
    }
}

}  // namespace playgta6::gpu::native_exec
