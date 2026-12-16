// NativeExecutor::Impl translation unit: native_exec_dump_probe.cpp
#include "gpu/native_exec/native_executor_encoder.h"

namespace playgta6::gpu::native_exec {

namespace {
TargetDumpRunEndBudget& dump_run_end_budget_for(const NativeExecutor::Impl* self) {
    static std::unordered_map<const NativeExecutor::Impl*, TargetDumpRunEndBudget> map;
    if (map.size() >= 64 && map.find(self) == map.end()) map.clear();
    return map[self];
}

// Cap concurrent dump writer threads so dumping 500+ targets in one frame never spikes OS threads.
constexpr uint32_t kMaxConcurrentDumpWriters = 16;
std::atomic<uint32_t> g_active_dump_writers{0};
}  // namespace

DumpCounters NativeExecutor::Impl::dump_counters_now() const {
    DumpCounters c;
    c.draws = stats.draws;
    c.draws_skipped = stats.draws_skipped;
    c.dispatches = stats.dispatches;
    c.dispatches_skipped = stats.dispatches_skipped;
    c.failed = stats.pipeline_failed_skips;
    c.pending = stats.pipeline_pending_skips;
    c.over_limit = stats.over_limit_binds_skipped;
    c.scope = stats.skip_usage_rw_buffer + stats.skip_usage_rw_texture + stats.skip_usage_alias_buffer +
              stats.skip_usage_alias_texture;
    return c;
}

bool NativeExecutor::Impl::dump_wanted_now() const {
    if (options.dump_targets_at.empty()) return false;
    if (std::binary_search(options.dump_targets_at.begin(), options.dump_targets_at.end(), frame_count)) return true;
    if (scene_entered) {
        const uint64_t next_scene_key = kSceneFrameBit | (scene_frames_seen + 1u);
        if (std::binary_search(options.dump_targets_at.begin(), options.dump_targets_at.end(), next_scene_key))
            return true;
    }
    return false;
}

void NativeExecutor::Impl::dump_note_pass(const BeginPassCmd& b) {
    if (!dump_wanted_now()) return;
    DumpPass d;
    for (uint32_t i = 0; i < b.color_count; ++i) {
        if (b.colors[i].swapchain) d.swapchain = true;
        if (b.colors[i].swapchain || b.colors[i].texture_id == 0) continue;
        d.colors.push_back(TargetRef{b.colors[i].texture_id, false, b.colors[i].base_mip, b.colors[i].base_layer});
        d.slots.push_back(i);
    }
    if (b.has_ds && b.ds.texture_id != 0) {
        d.depth = TargetRef{b.ds.texture_id, true, b.ds.view.base_mip_level, b.ds.view.base_array_layer};
        char buf[160];
        std::snprintf(buf, sizeof buf, "depth load %u store %u clear %g ro %u, stencil load %u store %u clear %u ro %u",
                      b.ds.depth_load_op, b.ds.depth_store_op, static_cast<double>(b.ds.depth_clear_value),
                      b.ds.depth_read_only, b.ds.stencil_load_op, b.ds.stencil_store_op, b.ds.stencil_clear_value,
                      b.ds.stencil_read_only);
        d.depth_ops = buf;
    }
    d.at = dump_counters_now();
    dump_passes.push_back(std::move(d));
}

// Called with no pass open once a new pass was noted: when it draws to other attachments than the pass
// before, that run of passes ended and its targets (and the storage written since the last run end) are
// copied now, before a later pass can overwrite them.
void NativeExecutor::Impl::dump_note_run_end(wgpu::CommandEncoder& enc) {
    if (!dump_wanted_now() || dump_passes.size() < 2 || !(options.dump_targets_kinds & kDumpRunEnd)) return;
    const uint32_t p = static_cast<uint32_t>(dump_passes.size() - 2);
    const DumpPass& d = dump_passes[p];
    if (d.same_targets(dump_passes.back())) return;
    TargetDumpRunEndBudget& run_end_budget = dump_run_end_budget_for(this);
    if (dump_run_ends.empty()) run_end_budget.reset();
    auto add = [&](const TargetRef& ref, const std::string& label, const char* kind, uint32_t slot) {
        if (!run_end_budget.try_take(ref.id, ref.mip, ref.layer, ref.depth)) return;
        auto j = std::make_shared<DumpJob>();
        j->stem = "end-" + target_dump_stem(p, ref.id, kind, slot);
        encode_dump_job(enc, ref, kind, j.get());
        dump_run_ends.push_back(DumpRunEnd{p, label, std::move(j)});
    };
    const uint32_t kinds = options.dump_targets_kinds;
    for (size_t c = 0; c < d.colors.size() && (kinds & kDumpColour); ++c)
        add(d.colors[c], "colour " + std::to_string(d.slots[c]), "", d.slots[c]);
    if (d.depth && (kinds & kDumpDepth)) add(*d.depth, "depth", "depth", 0);
    for (const DumpStorage& s : dump_run_storage) {
        if (!(kinds & kDumpStorage)) break;
        const uint32_t id = dump_tex_id(s.res);
        if (id) add(TargetRef{id, false, s.mip, s.layer}, "storage", "storage", 0);
    }
    dump_run_storage.clear();
}

void NativeExecutor::Impl::dump_note_dispatch(const Encoder& e) {
    if (!dump_wanted_now()) return;
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask & (1u << g)) || !e.want[g].usage) continue;
        for (const ResUse& u : e.want[g].usage->m.uses) {
            if (!u.texture || u.kind != UseKind::StorageTexWrite) continue;
            const TargetDumpBudgets budgets{};
            bool seen = false;
            for (const DumpStorage& s : dump_storage)
                seen = seen || (s.res == u.res && s.mip == u.mip_base && s.layer == u.layer_base);
            if (!seen && dump_storage.size() < budgets.max_storage_targets)
                dump_storage.push_back(DumpStorage{u.res, u.mip_base, u.layer_base,
                                                   static_cast<uint32_t>(dump_passes.size())});
            bool pending = false;
            for (const DumpStorage& s : dump_run_storage)
                pending = pending || (s.res == u.res && s.mip == u.mip_base && s.layer == u.layer_base);
            if (!pending && dump_run_storage.size() < budgets.max_run_storage_targets)
                dump_run_storage.push_back(DumpStorage{u.res, u.mip_base, u.layer_base,
                                                       static_cast<uint32_t>(dump_passes.size())});
        }
    }
}

uint32_t NativeExecutor::Impl::dump_tex_id(const void* h) {
    auto it = dump_tex_ids.find(h);
    if (it != dump_tex_ids.end()) return it->second;
    dump_tex_ids.clear();
    for (const auto& [id, t] : textures) {
        if (t.texture) dump_tex_ids.emplace(t.texture.Get(), id);
        for (const TwinSlot& s : t.twins)
            if (s.tex) dump_tex_ids.emplace(s.tex.Get(), id);
        if (t.norm_twin.tex) dump_tex_ids.emplace(t.norm_twin.tex.Get(), id);
        if (t.float_depth_twin.tex) dump_tex_ids.emplace(t.float_depth_twin.tex.Get(), id);
        if (t.rgb9e5_twin.tex) dump_tex_ids.emplace(t.rgb9e5_twin.tex.Get(), id);
        if (t.bitcast_twin.tex) dump_tex_ids.emplace(t.bitcast_twin.tex.Get(), id);
        for (const auto& eb : t.extra_bitcast_twins)
            if (eb.slot.tex) dump_tex_ids.emplace(eb.slot.tex.Get(), id);
    }
    it = dump_tex_ids.find(h);
    return it != dump_tex_ids.end() ? it->second : 0;
}

// Encodes the copies of every target of the frame; returns the frame (jobs with buffers to map after submit).
std::shared_ptr<DumpFrame> NativeExecutor::Impl::encode_target_dump(wgpu::CommandEncoder& enc) {
    auto df = std::make_shared<DumpFrame>();
    df->present = frame_count;
    df->dir = dump_dir_now();
    const DumpCounters end = dump_counters_now();
    std::unordered_map<const void*, uint32_t> by_handle;
    if (!dump_storage.empty())
        for (const auto& [id, t] : textures)
            if (t.texture) by_handle.emplace(t.texture.Get(), id);
    struct Key {
        uint32_t id, mip, layer;
        bool depth;
        bool operator==(const Key& o) const { return id == o.id && mip == o.mip && layer == o.layer && depth == o.depth; }
    };
    std::vector<std::pair<Key, size_t>> done;  // target -> job index
    TargetDumpEndBudget end_budget;
    auto job_for = [&](const TargetRef& ref, const std::string& stem, const char* kind) -> std::string {
        const uint32_t want = ref.depth && *kind == 'd' ? kDumpDepth
                              : *kind == 's'            ? kDumpStorage
                              : *kind == 'b'            ? kDumpBound
                                                        : kDumpColour;
        if (!(options.dump_targets_kinds & want)) return "not dumped (--dump-targets-only)";
        const Key k{ref.id, ref.mip, ref.layer, ref.depth};
        for (const auto& [dk, ji] : done)
            if (dk == k) return "@" + std::to_string(ji);
        const bool is_bound = *kind == 'b';
        if (!end_budget.try_take(is_bound)) {
            return is_bound ? ("not dumped (more than " + std::to_string(end_budget.budgets().max_bound_targets) +
                               " bound targets)")
                            : ("not dumped (more than " +
                               std::to_string(end_budget.budgets().max_end_of_frame_targets) + " targets)");
        }
        const size_t ji = df->jobs.size();
        df->jobs.emplace_back();
        done.emplace_back(k, ji);
        DumpJob& j = df->jobs.back();
        j.stem = stem;
        encode_dump_job(enc, ref, kind, &j);
        return "@" + std::to_string(ji);
    };
    auto delta = [](const DumpCounters& a, const DumpCounters& b) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "draws %llu skipped %llu, dispatches %llu skipped %llu (pipeline failed %llu, pending %llu, "
                      "usage scope %llu; over-limit binds dropped %llu)",
                      (unsigned long long)(b.draws - a.draws), (unsigned long long)(b.draws_skipped - a.draws_skipped),
                      (unsigned long long)(b.dispatches - a.dispatches),
                      (unsigned long long)(b.dispatches_skipped - a.dispatches_skipped),
                      (unsigned long long)(b.failed - a.failed), (unsigned long long)(b.pending - a.pending),
                      (unsigned long long)(b.scope - a.scope), (unsigned long long)(b.over_limit - a.over_limit));
        return std::string(buf);
    };
    df->head.push_back("present " + std::to_string(frame_count) + ": " + std::to_string(dump_passes.size()) +
                       " render passes, " + std::to_string(dump_storage.size()) +
                       " storage textures written by dispatches; stream " + std::to_string(stream_w) + "x" +
                       std::to_string(stream_h));
    if (!dump_passes.empty()) df->head.push_back("before pass 0: " + delta(frame_start_counters, dump_passes[0].at));
    auto work = [&](uint32_t after) {
        for (const DumpWork& w : dump_work)
            if (w.after == after)
                df->head.push_back("    " + w.text + (w.repeat > 1 ? " x" + std::to_string(w.repeat) : std::string()));
    };
    work(0);
    for (size_t p = 0; p < dump_passes.size(); ++p) {
        const DumpPass& d = dump_passes[p];
        const DumpCounters& next = p + 1 < dump_passes.size() ? dump_passes[p + 1].at : end;
        df->head.push_back("pass " + std::to_string(p) + (d.swapchain ? " (swapchain)" : "") + ": " + delta(d.at, next) +
                           " until the next pass");
        for (size_t c = 0; c < d.colors.size(); ++c)
            df->head.push_back("  colour " + std::to_string(d.slots[c]) + " " +
                               job_for(d.colors[c], target_dump_stem(static_cast<uint32_t>(p), d.colors[c].id, "", d.slots[c]), ""));
        if (d.depth)
            df->head.push_back("  depth " + job_for(*d.depth, target_dump_stem(static_cast<uint32_t>(p), d.depth->id, "depth", 0), "depth"));
        if (d.depth) df->head.push_back("  " + d.depth_ops);
        for (DumpRunEnd& r : dump_run_ends) {
            if (r.pass != p || !r.job) continue;
            df->head.push_back("  at run end: " + r.label + " @" + std::to_string(df->jobs.size()));
            df->jobs.push_back(std::move(*r.job));
            r.job.reset();
        }
        work(static_cast<uint32_t>(p + 1));
    }
    for (const DumpStorage& s : dump_storage) {
        auto it = by_handle.find(s.res);
        if (it == by_handle.end()) {
            df->head.push_back("storage (after pass " + std::to_string(s.after_pass) + "): texture no longer exists");
            continue;
        }
        df->head.push_back("storage (first written after pass " + std::to_string(s.after_pass) + ") " +
                           job_for(TargetRef{it->second, false, s.mip, s.layer},
                                   target_dump_stem(s.after_pass, it->second, "storage", 0), "storage"));
    }
    for (const auto& [r, after] : dump_sampled) {
        auto tit = textures.find(r.id);
        const bool depth = tit != textures.end() && format_is_depth(tit->second.geom.format);
        TargetRef rr = r;
        rr.depth = depth;
        df->head.push_back("bound (first after pass " + std::to_string(after) + ") " +
                           job_for(rr, target_dump_stem(after, r.id, depth ? "bound-depth" : "bound", 0),
                                   depth ? "bound depth" : "bound"));
    }
    df->results.resize(df->jobs.size());
    return df;
}

void NativeExecutor::Impl::encode_dump_job(wgpu::CommandEncoder& enc, const TargetRef& ref, const char* kind, DumpJob* j) {
    auto tit = textures.find(ref.id);
    char desc[200];
    std::snprintf(desc, sizeof desc, "tex %u%s%s", ref.id, *kind ? " " : "", kind);
    j->desc = desc;
    if (tit == textures.end()) {
        j->error = "no such texture (destroyed)";
        return;
    }
    TextureEntry& t = tit->second;
    ShowTexture st;
    st.format = t.geom.format;
    st.dimension = t.bc3d_fallback ? 2 : t.geom.dimension;
    st.usage = t.usage;
    st.sample_count = t.sample_count;
    st.width = t.geom.width;
    st.height = t.geom.height;
    st.layers = t.geom.depth_or_layers;
    st.mips = t.geom.mips;
    ShowTargetSpec spec;
    const ShowSubresource sub = show_target_subresource(spec, ref, st);
    const uint32_t mw = show_target_mip_extent(st.width, sub.mip), mh = show_target_mip_extent(st.height, sub.mip);
    std::snprintf(desc, sizeof desc, "tex %u%s%s %s%s %ux%u mip %u/%u layer %u/%u", ref.id, *kind ? " " : "", kind,
                  format_info(st.format).name, st.sample_count > 1 ? " msaa" : "", mw, mh, sub.mip, st.mips,
                  sub.layer, st.layers);
    j->desc = desc;
    // A 3d texture (a colour LUT): its middle z slice through the texture_3d variant of the display shader.
    const bool volume = st.dimension == 2 && !t.bc3d_fallback && !ref.depth;
    ShowTexture chk = st;
    if (volume) chk.dimension = 1;
    if (!ref.depth && !volume && st.sample_count == 1 && format_valid(st.format) && format_is_integer(st.format)) {
        encode_raw_dump_job(enc, t, st.format, sub, mw, mh, j);
        return;
    }
    const std::string why = show_target_unsupported(chk, ref.depth);
    if (!why.empty()) {
        j->error = "cannot be dumped: " + why;
        return;
    }
    const uint32_t slice = volume ? show_target_mip_extent(st.layers, sub.mip) / 2 : 0;
    if (volume) j->desc += " (3d, slice z=" + std::to_string(slice) + ")";
    wgpu::TextureViewDescriptor vd{};
    vd.dimension = volume ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
    vd.baseMipLevel = sub.mip;
    vd.mipLevelCount = 1;
    vd.baseArrayLayer = volume ? 0 : sub.layer;
    vd.arrayLayerCount = 1;
    wgpu::TextureView view;
    if (ref.depth) {
        if (!depth_twin(ref.id, t, DepthRead::TwinF32)) {
            j->error = "depth twin could not be created";
            return;
        }
        refresh_depth_twins(enc);
        vd.format = wgpu::TextureFormat::R32Float;
        view = t.twins[static_cast<size_t>(DepthRead::TwinF32)].tex.CreateView(&vd);
    } else {
        view = t.texture.CreateView(&vd);
    }
    const bool ms = t.sample_count > 1 && !ref.depth;
    const size_t pk = volume ? 2 : ms ? 1 : 0;
    if (!dump_pipe[pk])
        build_show_pipeline(ms && !volume, wgpu::TextureFormat::RGBA16Float, &dump_pipe[pk], &dump_bgl[pk], volume);
    if (!view || !dump_pipe[pk]) {
        j->error = "display pipeline unavailable";
        return;
    }
    const DumpExtent ext = target_dump_extent(mw, mh, options.dump_targets_max_dim);
    wgpu::TextureDescriptor td{};
    td.size = {ext.w, ext.h, 1};
    td.format = wgpu::TextureFormat::RGBA16Float;
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
    wgpu::Texture out = device.CreateTexture(&td);
    const float u[8] = {0.0f, 0.0f, static_cast<float>(ext.w), static_cast<float>(ext.h),
                        static_cast<float>(mw), static_cast<float>(mh), 0.0f, 1.0f};
    uint32_t ubits[12] = {};
    std::memcpy(ubits, u, sizeof u);
    ubits[8] = ref.depth ? 1u : 0u;
    ubits[9] = 1u;  // raw
    ubits[10] = slice;
    wgpu::BufferDescriptor ubd{};
    ubd.size = 48;
    ubd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer ub = device.CreateBuffer(&ubd);
    queue.WriteBuffer(ub, 0, ubits, sizeof ubits);
    wgpu::BindGroupEntry be[2]{};
    be[0].binding = 0;
    be[0].textureView = view;
    be[1].binding = 1;
    be[1].buffer = ub;
    be[1].size = 48;
    wgpu::BindGroupDescriptor bd{};
    bd.layout = dump_bgl[pk];
    bd.entryCount = 2;
    bd.entries = be;
    wgpu::BindGroup group = device.CreateBindGroup(&bd);
    wgpu::RenderPassColorAttachment a{};
    a.view = out.CreateView();
    a.loadOp = wgpu::LoadOp::Clear;
    a.storeOp = wgpu::StoreOp::Store;
    a.clearValue = {0, 0, 0, 0};
    wgpu::RenderPassDescriptor rp{};
    rp.label = {"playgta6-dump-target-pass", WGPU_STRLEN};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &a;
    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
    pass.SetPipeline(dump_pipe[pk]);
    pass.SetBindGroup(0, group);
    pass.Draw(3);
    pass.End();
    j->w = ext.w;
    j->h = ext.h;
    j->row = (ext.w * 8u + 255u) & ~255u;
    wgpu::BufferDescriptor rbd{};
    rbd.size = uint64_t{j->row} * ext.h;
    rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    j->buf = device.CreateBuffer(&rbd);
    wgpu::TexelCopyTextureInfo src{};
    src.texture = out;
    wgpu::TexelCopyBufferInfo dst{};
    dst.buffer = j->buf;
    dst.layout.bytesPerRow = j->row;
    dst.layout.rowsPerImage = ext.h;
    const wgpu::Extent3D extent{ext.w, ext.h, 1};
    enc.CopyTextureToBuffer(&src, &dst, &extent);
}

// An integer colour / storage target (an rg32uint visibility buffer): copied texel for texel into the
// read-back buffer, written as <stem>.bin (tight rows) with per-channel stats (uint_dump_stats).
void NativeExecutor::Impl::encode_raw_dump_job(wgpu::CommandEncoder& enc, const TextureEntry& t, uint8_t fmt, const ShowSubresource& sub,
                             uint32_t mw, uint32_t mh, DumpJob* j) {
    const FormatInfo& fi = format_info(fmt);
    const std::string_view name = fi.name;
    const bool packed = name.find("10") != std::string_view::npos;  // rgb10a2uint: one 32-bit channel
    const uint32_t channels = packed ? 1 : name.rfind("rgba", 0) == 0 || name.rfind("bgra", 0) == 0 ? 4
                                         : name.rfind("rg", 0) == 0                                   ? 2
                                                                                                      : 1;
    if (!(t.texture.GetUsage() & wgpu::TextureUsage::CopySrc)) {
        j->error = "cannot be dumped: integer format without CopySrc usage";
        return;
    }
    j->raw_channels = channels;
    j->raw_channel_bytes = fi.bytes / channels;
    j->raw_signed = name.size() >= 4 && name.substr(name.size() - 4) == "sint";
    j->desc += " (raw)";
    j->w = mw;
    j->h = mh;
    j->row = (mw * fi.bytes + 255u) & ~255u;
    wgpu::BufferDescriptor rbd{};
    rbd.size = uint64_t{j->row} * mh;
    rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    j->buf = device.CreateBuffer(&rbd);
    wgpu::TexelCopyTextureInfo src{};
    src.texture = t.texture;
    src.mipLevel = sub.mip;
    src.origin = {0, 0, sub.layer};
    wgpu::TexelCopyBufferInfo dst{};
    dst.buffer = j->buf;
    dst.layout.bytesPerRow = j->row;
    dst.layout.rowsPerImage = mh;
    const wgpu::Extent3D extent{mw, mh, 1};
    enc.CopyTextureToBuffer(&src, &dst, &extent);
}

// After queue.Submit(): maps every job; a writer thread (shot_threads, joined by wait_idle) turns each into a
// PNG + stats line; the last one writes index.txt.
void NativeExecutor::Impl::dump_collect(const std::shared_ptr<DumpFrame>& df) {
    std::error_code ec;
    std::filesystem::create_directories(df->dir, ec);
    df->remaining = df->jobs.size() + 1;  // + this call
    for (size_t i = 0; i < df->jobs.size(); ++i) {
        DumpJob& j = df->jobs[i];
        if (!j.buf) {
            ++dump_failed;
            df->results[i] = j.desc + ": " + j.error;
            dump_finish(df);
            continue;
        }
        struct Pending {
            Impl* self;
            std::shared_ptr<DumpFrame> df;
            size_t i;
        };
        auto* pend = new Pending{this, df, i};
        ++pending_maps;
        j.buf.MapAsync(
            wgpu::MapMode::Read, 0, uint64_t{j.row} * j.h, wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                Impl& s = *pd->self;
                DumpJob& jb = pd->df->jobs[pd->i];
                if (st == wgpu::MapAsyncStatus::Success && jb.raw_channels) {
                    const size_t sz = static_cast<size_t>(uint64_t{jb.row} * jb.h);
                    const auto* mapped = static_cast<const uint8_t*>(jb.buf.GetConstMappedRange(0, sz));
                    std::vector<uint8_t> raw(mapped, mapped + sz);
                    jb.buf.Unmap();
                    jb.buf = nullptr;
                    auto write_raw = [&s, df = pd->df, i = pd->i, raw = std::move(raw)]() {
                        const DumpJob& j = df->jobs[i];
                        const UintDumpStats us = uint_dump_stats(raw.data(), j.row, j.w, j.h, j.raw_channels,
                                                                 j.raw_channel_bytes, j.raw_signed);
                        const size_t tight = size_t{j.w} * j.raw_channels * j.raw_channel_bytes;
                        const std::filesystem::path p = df->dir / (j.stem + ".bin");
                        std::ofstream f(p, std::ios::binary);
                        for (uint32_t y = 0; y < j.h; ++y)
                            f.write(reinterpret_cast<const char*>(raw.data() + size_t{j.row} * y),
                                    static_cast<std::streamsize>(tight));
                        const bool ok = static_cast<bool>(f);
                        ok ? ++s.dump_saved : ++s.dump_failed;
                        df->results[i] = j.desc + ": " + uint_dump_stats_text(us) + " -> " +
                                         (ok ? p.filename().string() : std::string("(write failed)"));
                        s.dump_finish(df);
                    };
                    if (g_active_dump_writers.fetch_add(1, std::memory_order_acq_rel) < kMaxConcurrentDumpWriters) {
                        std::lock_guard<std::mutex> lock(s.shot_mu);
                        s.shot_threads.emplace_back([fn = std::move(write_raw)]() mutable {
                            fn();
                            g_active_dump_writers.fetch_sub(1, std::memory_order_acq_rel);
                        });
                    } else {
                        g_active_dump_writers.fetch_sub(1, std::memory_order_acq_rel);
                        write_raw();
                    }
                } else if (st == wgpu::MapAsyncStatus::Success) {
                    const size_t sz = static_cast<size_t>(uint64_t{jb.row} * jb.h);
                    const auto* mapped = static_cast<const uint8_t*>(jb.buf.GetConstMappedRange(0, sz));
                    std::vector<float> px = dump_rgba16f_to_float(mapped, jb.row, jb.w, jb.h);
                    jb.buf.Unmap();
                    jb.buf = nullptr;
                    auto write_png = [&s, df = pd->df, i = pd->i, px = std::move(px)]() {
                        const DumpJob& j = df->jobs[i];
                        const TargetDumpStats ts = target_dump_stats(px.data(), size_t{j.w} * j.h);
                        const std::vector<uint8_t> rgb = target_dump_rgb8(px.data(), size_t{j.w} * j.h, ts.max_rgb);
                        const std::vector<uint8_t> png = png_encode_rgb(rgb.data(), j.w, j.h);
                        const std::filesystem::path p = df->dir / (j.stem + ".png");
                        std::ofstream f(p, std::ios::binary);
                        f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
                        const bool ok = !png.empty() && static_cast<bool>(f);
                        ok ? ++s.dump_saved : ++s.dump_failed;
                        df->results[i] = j.desc + ": " + target_dump_stats_text(ts) + " -> " +
                                         (ok ? p.filename().string() : std::string("(write failed)"));
                        s.dump_finish(df);
                    };
                    if (g_active_dump_writers.fetch_add(1, std::memory_order_acq_rel) < kMaxConcurrentDumpWriters) {
                        std::lock_guard<std::mutex> lock(s.shot_mu);
                        s.shot_threads.emplace_back([fn = std::move(write_png)]() mutable {
                            fn();
                            g_active_dump_writers.fetch_sub(1, std::memory_order_acq_rel);
                        });
                    } else {
                        g_active_dump_writers.fetch_sub(1, std::memory_order_acq_rel);
                        write_png();
                    }
                } else {
                    ++s.dump_failed;
                    pd->df->results[pd->i] = jb.desc + ": read-back map failed";
                    s.dump_finish(pd->df);
                }
                --s.pending_maps;
                delete pd;
            },
            pend);
    }
    dump_finish(df);
}

void NativeExecutor::Impl::dump_finish(const std::shared_ptr<DumpFrame>& df) {
    {
        std::lock_guard<std::mutex> lock(df->mu);
        if (--df->remaining != 0) return;
    }
    std::string text;
    for (const std::string& line : df->head) {
        const size_t at = line.find('@');
        if (at != std::string::npos && at + 1 < line.size() && line[at + 1] >= '0' && line[at + 1] <= '9') {
            const size_t ji = std::strtoull(line.c_str() + at + 1, nullptr, 10);
            text += line.substr(0, at) + (ji < df->results.size() ? df->results[ji] : std::string("?")) + "\n";
        } else {
            text += line + "\n";
        }
    }
    std::ofstream f(df->dir / "index.txt", std::ios::binary);
    f << text;
    std::fprintf(stderr, "[native_exec] targets of present %llu dumped: %s\n%s",
                 static_cast<unsigned long long>(df->present), (df->dir / "index.txt").string().c_str(), text.c_str());
}

std::filesystem::path NativeExecutor::Impl::dump_dir_now() const {
    const std::filesystem::path base =
        options.dump_targets_dir.empty() ? shot_dir / "targets" : std::filesystem::path(options.dump_targets_dir);
    return base / ("present-" + std::to_string(frame_count));
}

bool NativeExecutor::Impl::probe_on() const { return !options.dump_targets_at.empty() && (options.dump_probe_all || !options.dump_probe.empty()); }

// The probe variant of a pipeline: its shaders and layout (so the bound groups stay valid), the pass's
// attachment formats, depth / stencil Always, no depth / stencil / colour writes, culling off, full sample mask.
const wgpu::RenderPipeline* NativeExecutor::Impl::probe_pipeline(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf,
                                               std::string* why) {
    if (!base.rebuild || !base.rebuild->layout || base.auto_meta.remap) {
        *why = "auto / remapped layout";
        return nullptr;
    }
    const PipelineRebuild& rb = *base.rebuild;
    if (rb.fs) {
        const ShaderBindingAccess& acc = access_of(*rb.fs);
        bool writes = !acc.known;
        for (const BindingAccessEntry& b : acc.entries) writes = writes || b.access == BindingAccess::Written;
        if (writes) {
            *why = "fragment stage writes storage";
            return nullptr;
        }
    }
    const uint64_t key = uint64_t{id} * 0x9E3779B97F4A7C15ull ^ (pf.known ? pf.hash() : 0);
    auto [it, fresh] = probe_pipes.try_emplace(key);
    if (fresh) {
        it->second = std::make_shared<RenderPipelineEntry>();
        GpuCreateRenderPipeline2Payload h = rb.h;
        GpuRenderPipelineKey& k = h.key;
        constexpr uint8_t always = 8;  // compare function code (wgpu_compare)
        k.depth_stencil.depth_compare = always;
        k.depth_stencil.depth_write_enabled = 0;
        for (GpuStencilFaceKey* f : {&k.depth_stencil.stencil_front, &k.depth_stencil.stencil_back})
            *f = GpuStencilFaceKey{always, 0, 0, 0};
        k.depth_stencil.stencil_write_mask = 0;
        k.depth_stencil.depth_bias = 0;
        k.depth_stencil.depth_bias_slope_scale_bits = 0;
        k.depth_stencil.depth_bias_clamp_bits = 0;
        k.primitive.cull_mode = 0;
        for (GpuColorTargetKey& t : k.color_targets) {
            t.write_mask = 0;
            t.blend_enabled = 0;
        }
        k.multisample.mask = 0xFFFFFFFFu;
        k.multisample.alpha_to_coverage_enabled = 0;
        if (!build_render_pipeline2(h, &*rb.layout, *rb.vs, rb.fs.get(), pf.known ? &pf : nullptr, it->second.get()))
            it->second->failed = true;
    }
    const RenderPipelineEntry& pe = *it->second;
    const wgpu::RenderPipeline& p = resolve(pe);
    if (pe.failed || !p) {
        *why = "probe pipeline failed";
        return nullptr;
    }
    return &p;
}

// Before a draw: whether it is probed (the index of its Encoder::Probe, the passed-query begun), else -1.
int NativeExecutor::Impl::probe_begin(Encoder& e) {
    if (!probe_on() || !dump_wanted_now() || !e.rpass || !e.active_pipeline) return -1;
    auto it = render_pipelines.find(*e.active_pipeline);
    if (it == render_pipelines.end()) return -1;
    const RenderPipelineEntry& base = it->second;
    if (!options.dump_probe_all) {
        bool hit = false;
        for (uint64_t h : options.dump_probe) hit = hit || h == base.perf_hash || h == base.vs_hash || h == base.fs_hash;
        if (!hit) return -1;
    }
    if (e.probes.size() >= kMaxProbesPerEncoder) return -1;
    Encoder::Probe pr;
    pr.hash = base.perf_hash;
    pr.pass = dump_passes.empty() ? 0 : static_cast<uint32_t>(dump_passes.size() - 1);
    if (!e.explicit_pass || !occ_pool) pr.skipped = "not in an explicit pass with the occlusion pool";
    else if (e.occ_seg_open) pr.skipped = "a guest occlusion query is active";
    else if (e.occ_used + 2 > kOcclusionPoolSlots) pr.skipped = "occlusion pool full";
    else if (const wgpu::RenderPipeline* p = probe_pipeline(*e.active_pipeline, base, e.pass_fmt, &pr.skipped)) pr.pipe = *p;
    e.probes.push_back(std::move(pr));
    Encoder::Probe& q = e.probes.back();
    if (!q.skipped.empty()) return -1;
    q.passed_slot = e.occ_used;
    q.covered_slot = e.occ_used + 1;
    e.occ_used += 2;
    e.rpass.BeginOcclusionQuery(q.passed_slot);
    return static_cast<int>(e.probes.size() - 1);
}

// No pass open, before occ_fold resets the pool: copies the encoder's probe results out.
void NativeExecutor::Impl::probe_resolve(Encoder& e) {
    if (e.probes.empty()) return;
    ProbeRead r;
    for (const Encoder::Probe& q : e.probes)
        if (q.skipped.empty()) r.slots = std::max(r.slots, q.covered_slot + 1);
    if (r.slots) {
        wgpu::BufferDescriptor bd{};
        bd.size = uint64_t{r.slots} * 8;
        bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
        wgpu::Buffer resolved = device.CreateBuffer(&bd);
        e.enc.ResolveQuerySet(occ_pool, 0, r.slots, resolved, 0);
        bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        r.buf = device.CreateBuffer(&bd);
        e.enc.CopyBufferToBuffer(resolved, 0, r.buf, 0, bd.size);
    }
    r.probes = std::move(e.probes);
    e.probes.clear();
    r.dir = dump_dir_now();
    probe_reads.push_back(std::move(r));
}

void NativeExecutor::Impl::probe_write(const ProbeRead& r, const uint64_t* results) {
    std::string text;
    for (const Encoder::Probe& q : r.probes) {
        if (!q.skipped.empty()) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "pass %u draw 0x%016llx not probed: ", q.pass,
                          static_cast<unsigned long long>(q.hash));
            text += buf + q.skipped + "\n";
        } else {
            text += probe_text(q.pass, q.hash, results ? results[q.passed_slot] : 0,
                               results ? results[q.covered_slot] : 0) +
                    (results ? "" : " (read-back failed)") + "\n";
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(r.dir, ec);
    std::ofstream f(r.dir / "probes.txt", std::ios::binary | std::ios::app);
    f << text;
    std::fprintf(stderr, "[native_exec] draw probes (%s):\n%s", (r.dir / "probes.txt").string().c_str(), text.c_str());
}

// After the submit: maps each resolved probe buffer and appends its lines to probes.txt.
void NativeExecutor::Impl::probe_collect() {
    for (ProbeRead& r : probe_reads) {
        if (!r.buf) {
            probe_write(r, nullptr);
            continue;
        }
        struct Pending {
            Impl* self;
            ProbeRead r;
        };
        auto* pend = new Pending{this, std::move(r)};
        ++pending_maps;
        const wgpu::Buffer buf = pend->r.buf;
        buf.MapAsync(
            wgpu::MapMode::Read, 0, uint64_t{pend->r.slots} * 8, wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                if (st == wgpu::MapAsyncStatus::Success) {
                    const auto* v =
                        static_cast<const uint64_t*>(pd->r.buf.GetConstMappedRange(0, uint64_t{pd->r.slots} * 8));
                    probe_write(pd->r, v);
                    pd->r.buf.Unmap();
                } else {
                    probe_write(pd->r, nullptr);
                }
                --pd->self->pending_maps;
                delete pd;
            },
            pend);
    }
    probe_reads.clear();
}

// After a draw: whether it is dumped; if so its layout, arguments and bound ranges are noted (copied when the
// pass ends: buffers keep what the pass read until then, a later pass of the encoder may overwrite them).
void NativeExecutor::Impl::inputs_note(Encoder& e, const char* kind, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex,
                     uint32_t first_instance, const wgpu::Buffer* indirect, uint64_t indirect_offset) {
    if (!dump_wanted_now() || !e.rpass || !e.active_pipeline) return;
    auto it = render_pipelines.find(*e.active_pipeline);
    if (it == render_pipelines.end()) return;
    const RenderPipelineEntry& base = it->second;
    uint64_t hit = 0;
    bool any_indirect = false;
    for (uint64_t h : options.dump_inputs) {
        if (h == base.perf_hash || h == base.vs_hash || h == base.fs_hash) hit = h;
        any_indirect = any_indirect || h == kDumpInputsIndirect;
    }
    const bool args_only = !hit && any_indirect && indirect;  // --dump-inputs indirect: just the arguments
    if (!hit && !args_only) return;
    if (inputs_frame != frame_count) {
        inputs_frame = frame_count;
        inputs_taken.clear();
        indirect_args_taken = 0;
    }
    if (args_only ? indirect_args_taken++ >= kMaxIndirectArgDumps : inputs_taken[hit]++ >= kMaxInputDumpsPerHash) return;
    const bool plain = !std::strcmp(kind, "draw"), indexed = !std::strcmp(kind, "indexed");
    Encoder::InputCap cap;
    cap.seq = inputs_seq++;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "input %u: pass %u pipeline %u perf 0x%016llx vs 0x%016llx fs 0x%016llx %s count %u instances %u "
                  "first %u base_vertex %d first_instance %u",
                  cap.seq, dump_passes.empty() ? 0u : static_cast<uint32_t>(dump_passes.size() - 1), *e.active_pipeline,
                  static_cast<unsigned long long>(base.perf_hash), static_cast<unsigned long long>(base.vs_hash),
                  static_cast<unsigned long long>(base.fs_hash), kind, count, instances, first, base_vertex, first_instance);
    cap.head = buf;
    const auto add = [&](const wgpu::Buffer& b, uint64_t off, uint64_t size, uint64_t cap_bytes, std::string label) {
        WatchCopy c;
        std::snprintf(buf, sizeof buf, " buf %u/%llu +%llu size %llu", watch_buffer_id(b),
                      static_cast<unsigned long long>(b ? b.GetSize() : 0), static_cast<unsigned long long>(off),
                      static_cast<unsigned long long>(size));
        label += buf;
        if (!b || !(b.GetUsage() & wgpu::BufferUsage::CopySrc) || !watch_copy_range(b.GetSize(), off, size, cap_bytes, &c)) {
            cap.head += "\n  " + label + " (not read)";
            return;
        }
        cap.ranges.push_back({std::move(label), b, c, 0});
    };
    // The vertex layout the pipeline was built with (the title's key) and the bound vertex buffers.
    uint32_t strides[8] = {};
    uint8_t steps[8] = {};
    if (base.rebuild && !args_only) {  // args only: no layout, no WGSL copies
        const GpuRenderPipelineKey& k = base.rebuild->h.key;
        const uint32_t nb = std::min<uint32_t>(k.vertex_buffer_count, 8);
        for (uint32_t i = 0; i < nb; ++i) {
            strides[i] = k.vertex_buffers[i].array_stride;
            steps[i] = k.vertex_buffers[i].step_mode;
            std::snprintf(buf, sizeof buf, "\n  layout vb%u stride %u step %u:", i, strides[i], steps[i]);
            cap.head += buf;
            for (uint32_t a = 0; a < std::min<uint32_t>(k.vertex_attribute_count, 16); ++a) {
                const GpuVertexAttributeKey& at = k.vertex_attributes[a];
                if (at.buffer_index != i) continue;
                std::snprintf(buf, sizeof buf, " loc%u fmt%u +%u", at.shader_location, at.format, at.offset);
                cap.head += buf;
            }
        }
        cap.vs = base.rebuild->vs;
        cap.fs = base.rebuild->fs;
    }
    for (uint32_t i = 0; i < 8 && !args_only; ++i) {
        if (!e.vbs[i].buffer) continue;
        // From the draw's first vertex / instance on (when the step and stride are known); an indexed draw's
        // highest index is not known here, so its range runs to the cap.
        uint64_t from = 0, size = kInputDumpVertexCap;
        const bool inst = steps[i] == 2;
        const int64_t first_el = inst ? int64_t{first_instance} : plain ? int64_t{first} : int64_t{base_vertex};
        if (strides[i] && !indirect) {
            from = static_cast<uint64_t>(std::max<int64_t>(first_el, 0)) * strides[i];
            if (inst) size = uint64_t{std::max(instances, 1u)} * strides[i];
            else if (plain) size = uint64_t{count} * strides[i];
        }
        add(e.vbs[i].buffer, e.vbs[i].offset + from, size, kInputDumpVertexCap, "vb" + std::to_string(i));
    }
    const uint64_t isz = e.ib_format == wgpu::IndexFormat::Uint32 ? 4 : 2;
    const std::string ib_label = std::string("ib u") + (isz == 4 ? "32" : "16");
    if (e.ib && indexed && !args_only)
        add(e.ib, e.ib_offset + uint64_t{first} * isz, uint64_t{count} * isz, kInputDumpVertexCap, ib_label);
    else if (e.ib && indirect && !args_only && !std::strcmp(kind, "indexed-indirect"))
        add(e.ib, e.ib_offset, kInputDumpVertexCap, kInputDumpVertexCap, ib_label);
    if (indirect) add(*indirect, indirect_offset, 20, 20, "indirect args");
    if (args_only) {
        e.input_caps.push_back(std::move(cap));
        return;
    }
    // A layout:'auto' remap pipeline: the stream's group 0 the remap picked from (binding, kind, dummy, buffer)
    // and the WGSL bindings it filled (by number, else by kind in order).
    if (base.auto_meta.remap && remap.has_last_render && remap.last_render.desc) {
        static const char* const kinds[] = {"uniform", "ro-storage", "storage", "texture", "storage-texture", "sampler"};
        const BgDesc& d = *remap.last_render.desc;
        cap.head += "\n  remap " + std::string(base.auto_meta.by_binding ? "by binding" : "by kind") + ", wgsl:";
        for (const WgslBinding& b : base.auto_meta.bindings)
            cap.head += " b" + std::to_string(b.binding) + "=" + kinds[static_cast<size_t>(b.kind) % 6];
        cap.head += "\n  remap source bg " + std::to_string(remap.last_render.id) + ":";
        for (size_t i = 0; i < d.model.size(); ++i) {
            const RemapResource& m = d.model[i];
            cap.head += " b" + std::to_string(m.binding) + "=" + kinds[static_cast<size_t>(m.kind) % 6];
            if (m.is_dummy) cap.head += "(dummy)";
            if (i < d.handles.size() && d.handles[i].buffer) {
                std::snprintf(buf, sizeof buf, "(buf %u +%llu size %llu usage 0x%x)", watch_buffer_id(d.handles[i].buffer),
                              static_cast<unsigned long long>(m.buffer_offset),
                              static_cast<unsigned long long>(m.buffer_size), m.buffer_usage.value_or(0));
                cap.head += buf;
            }
        }
    }
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask & (1u << g))) continue;
        const auto& w = e.want[g];
        auto bit = bg_infos.find(w.group.Get());
        if (bit == bg_infos.end() || !bit->second) {
            cap.head += "\n  g" + std::to_string(g) + " (no buffer record)";
            continue;
        }
        for (const BgBufInfo& bi : bit->second->bufs) {
            const uint64_t off = watch_bound_offset(bi.offset, bi.dyn_rank, w.offsets);
            add(bi.buffer, off, bi.size, kInputDumpBindCap,
                "g" + std::to_string(g) + " b" + std::to_string(bi.binding) + (bi.dyn_rank >= 0 ? " dyn" : "") +
                    (bi.writable ? " rw" : ""));
        }
        // Entries the stream left null (or bound to something unusable here): an executor dummy, all zeros.
        for (const auto& [binding, res] : bit->second->dummies)
            cap.head += "\n  g" + std::to_string(g) + " b" + std::to_string(binding) +
                        (res == 0 ? " null (dummy)" : " dummy (stream resource " + std::to_string(res) + ")");
    }
    e.input_caps.push_back(std::move(cap));
}

// Outside a pass (the dumped draws' pass ended): copies the noted ranges into one staging buffer per draw.
void NativeExecutor::Impl::inputs_copy(Encoder& e) {
    HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::InputsCopy);
    for (Encoder::InputCap& cap : e.input_caps) {
        InputRead r;
        for (Encoder::InputCap::Range& rg : cap.ranges) {
            rg.at = r.bytes;
            r.bytes += (rg.c.size + 255) & ~uint64_t{255};
        }
        if (r.bytes) {
            wgpu::BufferDescriptor bd{};
            bd.size = r.bytes;
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            r.buf = device.CreateBuffer(&bd);
            for (const Encoder::InputCap::Range& rg : cap.ranges)
                e.enc.CopyBufferToBuffer(rg.buf, rg.c.offset, r.buf, rg.at, rg.c.size);
        }
        r.cap = std::move(cap);
        r.dir = dump_dir_now();
        input_reads.push_back(std::move(r));
    }
    e.input_caps.clear();
}

void NativeExecutor::Impl::inputs_write(const InputRead& r, const uint8_t* data) {
    std::error_code ec;
    const std::filesystem::path sub = r.dir / "inputs";
    std::filesystem::create_directories(sub, ec);
    std::string text = r.cap.head;
    const std::string stem = std::to_string(r.cap.seq) + "-";
    for (size_t i = 0; i < r.cap.ranges.size(); ++i) {
        const Encoder::InputCap::Range& rg = r.cap.ranges[i];
        text += "\n  " + rg.label + " read +" + std::to_string(rg.c.offset) + " " + std::to_string(rg.c.size) + ": ";
        if (!data) {
            text += "(read-back failed)";
            continue;
        }
        const uint8_t* p = data + rg.at;
        text += rg.label.rfind("indirect args", 0) == 0
                    ? indirect_args_text(p, static_cast<size_t>(rg.c.size), r.cap.head.find("indexed-indirect") != std::string::npos)
                    : input_range_stats_text(p, static_cast<size_t>(rg.c.size));
        std::ofstream(sub / (stem + std::to_string(i) + ".bin"), std::ios::binary)
            .write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(rg.c.size));
    }
    if (r.cap.vs && !r.cap.vs->code.empty()) std::ofstream(sub / (stem + "vs.wgsl"), std::ios::binary) << r.cap.vs->code;
    if (r.cap.fs && !r.cap.fs->code.empty()) std::ofstream(sub / (stem + "fs.wgsl"), std::ios::binary) << r.cap.fs->code;
    text += "\n";
    std::ofstream(r.dir / "inputs.txt", std::ios::binary | std::ios::app) << text;
    std::fprintf(stderr, "[native_exec] draw inputs (%s):\n%s", (r.dir / "inputs.txt").string().c_str(), text.c_str());
}

// After the submit: maps each staging buffer and appends the draw's lines to inputs.txt.
void NativeExecutor::Impl::inputs_collect() {
    for (InputRead& r : input_reads) {
        if (!r.buf) {
            inputs_write(r, nullptr);
            continue;
        }
        struct Pending {
            Impl* self;
            InputRead r;
        };
        auto* pend = new Pending{this, std::move(r)};
        ++pending_maps;
        const wgpu::Buffer buf = pend->r.buf;
        buf.MapAsync(
            wgpu::MapMode::Read, 0, pend->r.bytes, wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                if (st == wgpu::MapAsyncStatus::Success) {
                    inputs_write(pd->r, static_cast<const uint8_t*>(pd->r.buf.GetConstMappedRange(0, pd->r.bytes)));
                    pd->r.buf.Unmap();
                } else {
                    inputs_write(pd->r, nullptr);
                }
                --pd->self->pending_maps;
                delete pd;
            },
            pend);
    }
    input_reads.clear();
}

}  // namespace playgta6::gpu::native_exec
