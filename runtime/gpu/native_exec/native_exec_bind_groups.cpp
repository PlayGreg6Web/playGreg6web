// NativeExecutor::Impl translation unit: native_exec_bind_groups.cpp
#include "gpu/cube_array_heap.h"
#include "gpu/native_exec/cube_array_pack.h"
#include "gpu/native_exec/native_executor_encoder.h"
#include "gpu/native_exec/alias_scratch_content_cache.h"
#include "gpu/native_exec/storage_tex_diag_model.h"
#include "gpu/native_exec/twin_refresh_helpers.h"
#include "gpu/native_exec/tex_bank_pack.h"

namespace playgta6::gpu::native_exec {

void NativeExecutor::Impl::note_bind_group_validity(uint32_t id, bool valid) {
    if (valid) {
        invalid_bind_group_ids.erase(id);
        return;
    }
    invalid_bind_group_ids.insert(id);
    ++stats.invalid_bind_groups;
}

void NativeExecutor::Impl::create_bind_group1(const Packet& p) {
    const auto h = read_payload<GpuCreateBindGroupPayload>(p);
    if (uint64_t{16} + uint64_t{h.entry_count} * sizeof(GpuBindGroupEntry) > p.payload_bytes) {
        ++stats.op_errors;  // truncated payload
        return;
    }
    wgpu::BindGroupLayout layout;
    bool compute = false;
    // getBindGroupLayout: the reflected layout of the pipeline first, else pipeline.getBindGroupLayout.
    const std::vector<reflect::LayoutEntryDesc>* synth_entries = nullptr;
    std::vector<reflect::LayoutEntryDesc> synth_from_bgl;
    auto reflected_group = [&](const std::unordered_map<uint32_t, ReflectedLayout>& m) -> const ReflectedLayout* {
        auto it = m.find(h.pipeline_id);
        return it != m.end() && h.group_index < it->second.bgls.size() ? &it->second : nullptr;
    };
    const ReflectedLayout* rl = reflected_group(reflected_render);
    const ReflectedLayout* cl = reflected_group(reflected_compute);
    auto rit = render_pipelines.find(h.pipeline_id);
    auto cit = compute_pipelines.find(h.pipeline_id);
    if (rit != render_pipelines.end()) {
        if (rl) layout = rl->bgls[h.group_index];
        else if (cl) layout = cl->bgls[h.group_index];
        else {
            // No reflection: the only source of the layout is the compiled pipeline. Budgeted; past it
            // the bind group is skipped and counted as pipeline_pending.
            const wgpu::RenderPipeline* rp = resolve_budgeted(rit->second);
            if (!rp) { if (rit->second.failed) note_pipeline_failed(rit->second.perf_hash, false); else note_pipeline_pending(rit->second.perf_hash, false); return; }
            layout = rp->GetBindGroupLayout(h.group_index);
        }
    } else if (cit != compute_pipelines.end()) {
        if (rl) layout = rl->bgls[h.group_index];
        else if (cl) layout = cl->bgls[h.group_index];
        else {
            const wgpu::ComputePipeline* cp = resolve_budgeted(cit->second);
            if (!cp) {
                const uint64_t hash = compute_hash_of(h.pipeline_id);
                if (cit->second.failed) note_pipeline_failed(hash, true); else note_pipeline_pending(hash, true);
                return;
            }
            layout = cp->GetBindGroupLayout(h.group_index);
        }
        compute = true;
    } else {
        auto bit = bgls.find(h.pipeline_id);  // a v2 bind group layout id works here too
        if (bit == bgls.end()) {
            ++stats.op_errors;  // unknown pipeline or bind group layout
            return;
        }
        layout = bit->second.layout;
    }
    // _getBindGroupLayoutEntriesForSynthesis: the reflected group, else the v2 layout record's entries.
    if (rl) {
        synth_entries = &rl->groups[h.group_index];
    } else if (cl) {
        synth_entries = &cl->groups[h.group_index];
    } else if (rit == render_pipelines.end() && cit == compute_pipelines.end()) {
        auto bit = bgls.find(h.pipeline_id);
        if (bit != bgls.end() && bit->second.entries_known && !bit->second.entries.empty()) {
            for (const LayoutEntry& le : bit->second.entries) {
                if (le.kind != 1) continue;
                reflect::LayoutEntryDesc d;
                d.kind = reflect::LayoutEntryDesc::Kind::Sampler;
                d.binding = le.binding;
                d.sampler_type = le.subtype;
                synth_from_bgl.push_back(d);
            }
            synth_entries = &synth_from_bgl;
        }
    }
    struct Entry {
        uint32_t binding;
        wgpu::Buffer buffer;
        uint64_t offset = 0, size = wgpu::kWholeSize;
        wgpu::TextureView view;
        wgpu::Sampler sampler;
    };
    std::vector<Entry> entries;
    for (uint32_t i = 0; i < h.entry_count; ++i) {
        const auto e = read_payload<GpuBindGroupEntry>(p, 16 + size_t{i} * sizeof(GpuBindGroupEntry));
        Entry pe;
        pe.binding = e.binding;
        if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
            auto it = buffers.find(e.resource_id);
            if (it == buffers.end()) {
                ++stats.op_errors;  // unknown buffer
                return;
            }
            pe.buffer = it->second.buffer;
            pe.offset = e.offset;
            if (e.size > 0) pe.size = e.size;
            // The reflected group's minBindingSize (the pipeline's layout rejects a smaller binding):
            // extended within the buffer, else a zero-padded copy of the range, else the whole range as given.
            if (synth_entries) {
                for (const reflect::LayoutEntryDesc& d : *synth_entries) {
                    if (d.kind != reflect::LayoutEntryDesc::Kind::Buffer || d.binding != e.binding || !d.min_binding_size)
                        continue;
                    const uint64_t buf_size = it->second.size;
                    const bool storage = d.buffer_type != 0;
                    const BufferBindingFit fit = fit_buffer_binding(
                        storage, buf_size, e.offset, e.size, d.min_binding_size,
                        storage ? max_storage_binding : max_uniform_binding, true);
                    if (!fit.ok) {
                        ++stats.v1_min_size_unfit;
                    } else if (fit.padded) {
                        wgpu::Buffer twin = static_min_twin(pe.buffer, e.offset, fit.data_size, fit.size);
                        if (twin) {
                            ++stats.v1_min_size_twins;
                            pe.buffer = twin;
                            pe.offset = 0;
                            pe.size = fit.size;
                        } else {
                            ++stats.v1_min_size_unfit;
                        }
                    } else if (fit.extended) {
                        ++stats.v1_min_size_extended;
                        pe.size = fit.size;
                    }
                    break;
                }
            }
        } else if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView)) {
            auto it = textures.find(e.resource_id);
            if (it == textures.end() || !it->second.default_view) {
                ++stats.op_errors;  // unknown texture
                return;
            }
            pe.view = it->second.default_view;
        } else if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::Sampler)) {
            auto it = samplers.find(e.resource_id);
            if (it != samplers.end()) {
                pe.sampler = it->second;
            } else if (e.resource_id == 0) {
                if (!default_filtering_sampler) {
                    wgpu::SamplerDescriptor sd{};
                    sd.magFilter = wgpu::FilterMode::Linear;
                    sd.minFilter = wgpu::FilterMode::Linear;
                    sd.mipmapFilter = wgpu::MipmapFilterMode::Linear;
                    default_filtering_sampler = device.CreateSampler(&sd);
                }
                pe.sampler = default_filtering_sampler;
            } else {
                ++stats.op_errors;  // unknown sampler
                return;
            }
        } else {
            ++stats.op_errors;  // invalid resourceType
            return;
        }
        entries.push_back(std::move(pe));
    }
    // synthesizeFallbackSamplerEntries: a sampler slot of the layout nothing is bound to gets the
    // default sampler of its kind; the entries then come back keyed (last wins) and sorted by binding.
    if (synth_entries) {
        std::vector<uint32_t> bound;
        for (const Entry& pe : entries) bound.push_back(pe.binding);
        std::vector<Entry> added;
        for (const reflect::LayoutEntryDesc& le : *synth_entries) {
            if (le.kind != reflect::LayoutEntryDesc::Kind::Sampler) continue;
            if (std::find(bound.begin(), bound.end(), le.binding) != bound.end()) continue;
            Entry se;
            se.binding = le.binding;
            se.sampler = fallback_sampler_kind(le.sampler_type < 3 ? le.sampler_type : 0);
            added.push_back(std::move(se));
            bound.push_back(le.binding);
            ++stats.v1_synth_samplers;
        }
        if (!added.empty()) {
            std::map<uint32_t, Entry> by_binding;
            for (Entry& pe : entries) by_binding[pe.binding] = std::move(pe);
            for (Entry& se : added) by_binding[se.binding] = std::move(se);
            entries.clear();
            for (auto& kv : by_binding) entries.push_back(std::move(kv.second));
        }
    }
    std::vector<wgpu::BindGroupEntry> wes(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        wes[i].binding = entries[i].binding; wes[i].buffer = entries[i].buffer;
        wes[i].offset = entries[i].offset; wes[i].size = entries[i].size;
        wes[i].sampler = entries[i].sampler; wes[i].textureView = entries[i].view;
    }
    wgpu::BindGroupDescriptor bd{};
    bd.layout = layout;
    bd.entryCount = wes.size();
    bd.entries = wes.data();
    bind_groups[h.id] = device.CreateBindGroup(&bd);
    if (compute) compute_bind_groups.insert(h.id);
    else compute_bind_groups.erase(h.id);
    ++stats.bind_groups;
    ++stats.v1_bind_groups;
}

Dummy NativeExecutor::Impl::dummy_resource(const LayoutEntry& le, uint64_t owner) {
    Dummy d;
    if (le.kind == 0) {
        const uint64_t size = std::max<uint64_t>(256, (le.min_binding_size + 3) / 4 * 4);
        // A read-write storage dummy is its own buffer per (owner, binding): two bindings of one buffer, one
        // of them writable, are rejected inside a dispatch (Dawn: "Writable storage buffer binding aliasing").
        DummyKey key;
        key.a = size;
        if (le.subtype == 1) {
            key.owner = owner;
            key.binding = le.binding;
            key.per_binding = 1;
        }
        auto it = dummy_buffers.find(key);
        if (it == dummy_buffers.end()) {
            wgpu::BufferDescriptor bd{};
            bd.size = size;
            bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            it = dummy_buffers.emplace(key, device.CreateBuffer(&bd)).first;
        }
        d.buffer = it->second;
        return d;
    }
    if (le.kind == 1) {
        DummyKey key;
        key.a = le.subtype;
        auto it = dummy_samplers.find(key);
        if (it == dummy_samplers.end()) {
            wgpu::SamplerDescriptor sd{};
            if (le.subtype == 2) sd.compare = wgpu::CompareFunction::Always;
            it = dummy_samplers.emplace(key, device.CreateSampler(&sd)).first;
        }
        d.sampler = it->second;
        return d;
    }
    const bool storage = le.kind == 3;
    uint8_t format = 22;
    if (storage) {
        const StorageResolution sr = resolve_storage_format(le.storage_format, features);
        format = sr.supported && sr.storage_format ? sr.storage_format : 22;
    } else {
        static const uint8_t kByType[5] = {22, 16, 48, 26, 25};  // float, unfilterable, depth, sint, uint
        format = kByType[le.subtype < 5 ? le.subtype : 0];
    }
    const bool ms = !storage && le.multisampled;
    if (ms && (!render_attachment_supported(format, features) || format_is_float32(format) || format_is_integer(format)))
        format = 22;
    DummyKey key;
    key.a = uint64_t{format} | uint64_t{le.view_dim} << 8 | uint64_t{ms} << 16 | uint64_t{storage} << 17;
    // Writable storage textures must not alias inside one pass (Dawn: "writable storage texture
    // used twice"): each (owner, binding) gets its own dummy.
    if (storage) {
        key.owner = owner;
        key.binding = le.binding;
        key.per_binding = 1;
    }
    auto it = dummy_views.find(key);
    if (it == dummy_views.end()) {
        const uint32_t layers = le.view_dim == 4 || le.view_dim == 5 ? 6 : 1;
        wgpu::TextureDescriptor td{};
        td.dimension = le.view_dim == 1 ? wgpu::TextureDimension::e1D
                       : le.view_dim == 6 ? wgpu::TextureDimension::e3D
                                          : wgpu::TextureDimension::e2D;
        td.size = {1, 1, layers};
        td.format = wgpu_format(format);
        td.usage = storage ? wgpu::TextureUsage::StorageBinding : wgpu::TextureUsage::TextureBinding;
        td.sampleCount = ms && td.dimension == wgpu::TextureDimension::e2D && layers == 1 ? 4 : 1;
        wgpu::Texture tex = device.CreateTexture(&td);
        dummy_textures.push_back(tex);
        wgpu::TextureViewDescriptor vd{};
        vd.dimension = wgpu_view_dim(le.view_dim);
        it = dummy_views.emplace(key, tex.CreateView(&vd)).first;
    }
    d.view = it->second;
    return d;
}

// The explicit bind groups' counterpart of min_size_twin: a persistent group cannot refill a twin per
// bind, so the copy of the range (zero past it) is taken when the group is created. Null: no copy possible.
wgpu::Buffer NativeExecutor::Impl::static_min_twin(const wgpu::Buffer& src, uint64_t offset, uint64_t data, uint64_t size) {
    if (!src || !(src.GetUsage() & wgpu::BufferUsage::CopySrc) || offset % 4 != 0 || data == 0 ||
        offset + data > src.GetSize())
        return {};
    wgpu::BufferDescriptor bd{};
    bd.size = std::max<uint64_t>(256, (size + 255) & ~uint64_t{255});
    bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer twin = device.CreateBuffer(&bd);
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    enc.CopyBufferToBuffer(src, offset, twin, 0, data);
    wgpu::CommandBuffer cb = enc.Finish();
    queue.Submit(1, &cb);
    pending_queue_write_bytes = 0;
    return twin;
}

// debug_describe_bind_group: what a v2 group resolved to, with every handle named by the stream id it
// belongs to (b/t/s<id>; a texture view adds its range and format) or `other` (a dummy, a twin).
std::string NativeExecutor::Impl::describe_bind_group(uint32_t id) const {
    auto name_buffer = [&](WGPUBuffer b) -> std::string {
        if (!b) return "-";
        for (const auto& [bid, be] : buffers)
            if (be.buffer.Get() == b) return "b" + std::to_string(bid);
        return "other";
    };
    auto name_view = [&](WGPUTextureView v) -> std::string {
        if (!v) return "-";
        std::string tex = "other";
        for (const auto& [tid, te] : textures) {
            if (te.default_view.Get() == v) return "t" + std::to_string(tid) + "/default";
            for (const auto& [k, tv] : te.views)
                if (tv.Get() == v) tex = "t" + std::to_string(tid);
        }
        auto mit = view_meta.find(v);
        if (mit == view_meta.end()) return tex;
        const TexViewMeta& m = mit->second;
        return tex + "/mip" + std::to_string(m.base_mip) + "+" + std::to_string(m.mip_count) + "/layer" +
               std::to_string(m.base_layer) + "+" + std::to_string(m.layer_count) + "/dim" +
               std::to_string(static_cast<int>(m.dim)) + "/fmt" + std::to_string(static_cast<int>(m.fmt)) + "/asp" +
               std::to_string(static_cast<int>(m.aspect));
    };
    auto name_sampler = [&](WGPUSampler s) -> std::string {
        if (!s) return "-";
        for (const auto& [sid, sm] : samplers)
            if (sm.Get() == s) return "s" + std::to_string(sid);
        return "other";
    };
    auto entry_text = [&](const wgpu::BindGroupEntry& e) {
        return std::to_string(e.binding) + ":" + name_buffer(e.buffer.Get()) + "@" + std::to_string(e.offset) + "+" +
               (e.size == wgpu::kWholeSize ? std::string("whole") : std::to_string(e.size)) + "," +
               name_view(e.textureView.Get()) + "," + name_sampler(e.sampler.Get());
    };
    std::string o;
    auto git = bind_groups.find(id);
    if (git == bind_groups.end()) return "none";
    o += git->second ? "group" : "no-group";
    if (invalid_bind_group_ids.count(id)) o += " invalid";
    if (git->second) {
        auto iit = bg_infos.find(git->second.Get());
        if (iit != bg_infos.end() && iit->second) {
            const BgInfo& bi = *iit->second;
            o += "\ninfo:";
            for (const auto& e : bi.entries) o += " [" + entry_text(e) + "]";
            for (const auto& b : bi.bufs)
                o += " buf(" + std::to_string(b.binding) + " " + name_buffer(b.buffer.Get()) + " " + std::to_string(b.offset) +
                     "+" + std::to_string(b.size) + " w" + std::to_string(b.writable) + " d" + std::to_string(b.dyn_rank) +
                     " e" + std::to_string(b.entry) + ")";
            for (const auto& t : bi.texs)
                o += " tex(e" + std::to_string(t.entry) + " w" + std::to_string(t.writable) + " " +
                     name_view(t.meta.view.Get()) + ")";
        }
    }
    if (auto uit = bg_usage.find(id); uit != bg_usage.end() && uit->second) {
        const BgUsage& u = *uit->second;
        o += "\nusage: any_writable " + std::to_string(u.m.any_writable);
        for (const auto& e : u.entries) o += " [" + entry_text(e) + "]";
        for (size_t i = 0; i < u.m.uses.size(); ++i) {
            const ResUse& r = u.m.uses[i];
            o += " use(e" + std::to_string(r.entry) + " k" + std::to_string(static_cast<int>(r.kind)) + " tex" +
                 std::to_string(r.texture) + " " + std::to_string(r.offset) + "+" + std::to_string(r.size) + " d" +
                 std::to_string(r.dyn_index) + " mip" + std::to_string(r.mip_base) + "+" + std::to_string(r.mip_count) +
                 " layer" + std::to_string(r.layer_base) + "+" + std::to_string(r.layer_count) + " a" +
                 std::to_string(r.aspects) + " min" + std::to_string(r.min_size) + ")";
            if (i < u.src.size()) {
                const BgSnapSrc& s = u.src[i];
                o += "src(" + name_buffer(s.buffer.Get()) + " " + std::to_string(static_cast<int>(s.tex_format)) + "/" +
                     std::to_string(static_cast<int>(s.view_format)) + " " + std::to_string(s.width) + "x" +
                     std::to_string(s.height) + "x" + std::to_string(s.depth) + " vd" + std::to_string(s.view_dim) +
                     " c" + std::to_string(s.copyable) + " t" + std::to_string(s.texture ? 1 : 0) + ")";
            }
        }
    }
    if (auto dit = bg_descs.find(id); dit != bg_descs.end() && dit->second) {
        const BgDesc& d = *dit->second;
        o += "\ndesc:";
        for (size_t i = 0; i < d.model.size(); ++i) {
            const RemapResource& r = d.model[i];
            o += " res(" + std::to_string(r.binding) + " k" + std::to_string(static_cast<int>(r.kind)) + " bu" +
                 (r.buffer_usage ? std::to_string(*r.buffer_usage) : "-") + " tu" +
                 (r.texture_usage ? std::to_string(*r.texture_usage) : "-") + " f" +
                 (r.format ? std::to_string(*r.format) : "-") + " vd" + (r.view_dim ? std::to_string(*r.view_dim) : "-") +
                 " ms" + (r.multisampled ? std::to_string(*r.multisampled) : "-") + " cmp" +
                 (r.comparison ? std::to_string(*r.comparison) : "-") + " " + std::to_string(r.buffer_offset) + "+" +
                 std::to_string(r.buffer_size) + "/" + std::to_string(r.buffer_total) + " dyn" +
                 std::to_string(r.has_dynamic_offset) + ":" + std::to_string(r.dynamic_offset_index) + ")";
            if (i < d.handles.size()) {
                const BgHandles& hd = d.handles[i];
                o += "h(" + name_buffer(hd.buffer.Get()) + "," + name_view(hd.view.Get()) + "," +
                     name_sampler(hd.sampler.Get()) + (hd.tex_use ? " tex_use" : "") + ")";
            }
        }
        for (uint32_t t : d.twin_texs) o += " twin(t" + std::to_string(t) + ")";
    }
    return o;
}

bool NativeExecutor::Impl::create_bind_group2(const Packet& p) {
    if (p.payload_bytes < 16) return false;
    const auto h = read_payload<GpuCreateBindGroup2Payload>(p);
    if (uint64_t{16} + uint64_t{h.entry_count} * 48 > p.payload_bytes) return false;
    auto lit = bgls.find(h.layout_id);
    if (lit == bgls.end()) return fail("bind group " + std::to_string(h.id) + ": unknown bind group layout");
    const BglEntry& rec = lit->second;
    // Scratch kept across groups (create_bind_group2 never runs nested): no per-group allocation for
    // the pending entries, the dynamic bindings or the writable-texture flags.
    std::vector<BgPending>& entries = bg_scratch.entries;
    entries.clear();
    entries.reserve(h.entry_count);
    // The handles leave the scratch with the call (a destroyed resource is not kept alive by it).
    struct ClearOnExit {
        std::vector<BgPending>& v;
        ~ClearOnExit() { v.clear(); }
    } clear_on_exit{entries};
    auto desc = std::make_shared<BgDesc>();
    desc->model.reserve(h.entry_count);
    desc->handles.reserve(h.entry_count);
    BgUses uses;
    uses.uses.reserve(h.entry_count);
    std::vector<BgSnapSrc> use_src;
    use_src.reserve(h.entry_count);
    // dynamicOffsetIndicesForLayoutEntries: the rank of a dynamic-offset buffer binding
    std::vector<uint32_t>& dyn_bindings = bg_scratch.dyn_bindings;
    dyn_bindings.clear();
    for (const LayoutEntry& x : rec.entries)
        if (x.kind == 0 && x.dynamic) dyn_bindings.push_back(x.binding);
    std::sort(dyn_bindings.begin(), dyn_bindings.end());
    // The layout's leading entries in strictly increasing binding order: entry i of that run is the first
    // (the one a scan finds) with its binding.
    size_t ordered = rec.entries.empty() ? 0 : 1;
    while (ordered < rec.entries.size() && rec.entries[ordered].binding > rec.entries[ordered - 1].binding) ++ordered;
    // Bindings seen so far (duplicates): a bit per binding below 256, a scan of the entries above.
    uint64_t seen[4] = {};
    bool view_dim_dummied = false;  // an entry got its dummy: no view of the texture has the entry's dimension
    std::vector<SampleTypeDummy> st_dummies;  // entries that got their dummy for the view's sample type
    std::optional<CubeArrayPack::Result> cube_pack_res;
    auto ensure_cube_pack = [&]() -> const CubeArrayPack::Result& {
        if (!cube_pack_res) {
            const auto snap = cube_array_heap::CubeHeapRegistry::global().latest();
            cube_pack_res = cube_array_pack_for(this).ensure_updated(
                device, queue, snap.get(),
                [&](const cube_array_heap::CubeHeapSlot& hs, CubePackSource* out) -> bool {
                    TextureEntry* tp = texture_ids.find(textures, hs.resource_id);
                    if (!tp || !tp->texture || tp->geom.dimension != 1 || tp->geom.depth_or_layers < 6u) return false;
                    out->resource_id = hs.resource_id;
                    out->width = tp->geom.width;
                    out->height = tp->geom.height;
                    out->total_mips = std::max<uint32_t>(1u, tp->geom.mips);
                    out->total_layers = tp->geom.depth_or_layers;
                    out->base_mip = std::min<uint32_t>(hs.base_mip, out->total_mips - 1u);
                    const uint32_t rem_mips = out->total_mips - out->base_mip;
                    out->mip_count = (hs.mip_count == 0u || hs.mip_count == 0xffffu)
                                         ? rem_mips
                                         : std::min<uint32_t>(hs.mip_count, rem_mips);
                    out->base_layer = hs.base_layer;
                    out->content_gen = tp->depth_gen;
                    if (tp->geom.format == 14u && hs.dxgi_format == cube_array_heap::kDxgiFormatR9G9B9E5 &&
                        rgb9e5_twin(hs.resource_id, *tp) && tp->rgb9e5_twin.tex) {
                        out->texture = tp->rgb9e5_twin.tex;
                        out->format = wgpu::TextureFormat::RGBA16Float;
                    } else {
                        out->texture = tp->texture;
                        out->format = wgpu_format(tp->geom.format);
                    }
                    return out->format != wgpu::TextureFormat::Undefined;
                },
                /*defer_gpu_copy=*/true);
        }
        return *cube_pack_res;
    };
    TexBankBindContext tex_banks(this, rec.entries, h.id);
    for (uint32_t i = 0; i < h.entry_count; ++i) {
        const auto e = read_payload<GpuBindGroupEntry2>(p, 16 + size_t{i} * 48);
        if (e.binding < 256) {
            uint64_t& word = seen[e.binding >> 6];
            const uint64_t bit = uint64_t{1} << (e.binding & 63);
            if (word & bit) return fail("bind group: duplicate binding " + std::to_string(e.binding));
            word |= bit;
        } else {
            for (const BgPending& prev : entries)
                if (prev.binding == e.binding) return fail("bind group: duplicate binding " + std::to_string(e.binding));
        }
        // The layout entry: usually the i-th (entries in binding order, like the layout's), else a scan.
        const LayoutEntry* le = nullptr;
        if (i < ordered && rec.entries[i].binding == e.binding) le = &rec.entries[i];
        else
            for (const LayoutEntry& x : rec.entries)
                if (x.binding == e.binding) { le = &x; break; }
        // A manifest layout has no entry list but still its buffer entries' type and minBindingSize.
        const LayoutEntry* mle = nullptr;
        if (!le)
            for (const LayoutEntry& x : rec.manifest_buffers)
                if (x.binding == e.binding) { mle = &x; break; }
        const bool expects_buffer = le && le->kind == 0, expects_texture = le && (le->kind == 2 || le->kind == 3),
                   expects_sampler = le && le->kind == 1;
        const uint32_t type = e.resource_type;
        const bool kind_mismatch = e.resource_id != 0 && le &&
                                   ((expects_buffer && type != 0) || (expects_texture && type != 1) ||
                                    (expects_sampler && type != 2));
        BgPending pe;
        pe.binding = e.binding;
        bool have = false;
        // The descriptor entry the layout:'auto' remap matches on (`descriptorResources`): only
        // real resources are recorded; a dummy entry is never picked.
        bool rec_real = false;
        RemapResource rm;
        BgHandles rh;
        rm.binding = e.binding;
        // Its usage-scope record (storage-capable resources bound as themselves; usage_scope_model.h).
        std::optional<ResUse> ru;
        BgSnapSrc rs;
        bool remap_only_use = false;  // ru describes rh only: the group itself binds a dummy there
        auto tex_use = [&](TextureEntry& t, const GpuTextureViewDesc& v, bool one_mip, UseKind kind, uint8_t view_fmt) {
            uint8_t dim = v.dimension;
            uint32_t bm = v.base_mip_level, mc = one_mip ? 1u : v.mip_level_count;
            uint32_t bl = v.base_array_layer, lc = v.array_layer_count;
            if (dim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) {  // as texture_view()
                dim = 2;
                bl = 0;
                lc = 1;
                if (t.promoted_1d || t.geom.mips == 1) { bm = 0; mc = 1; }
            }
            const ViewRange r = resolve_view_range(t.geom.dimension, t.geom.mips, t.geom.depth_or_layers, dim, bm, mc, bl, lc);
            ResUse u;
            u.res = t.texture.Get();
            u.texture = true;
            u.kind = kind;
            u.mip_base = r.mip_base;
            u.mip_count = r.mip_count;
            u.layer_base = r.layer_base;
            u.layer_count = r.layer_count;
            u.aspects = v.aspect == 1 ? 1 : v.aspect == 2 ? 2 : 3;
            ru = u;
            rs.texture = t.texture;
            rs.tex_format = wgpu_format(t.geom.format);
            rs.view_format = wgpu_format(view_fmt ? view_fmt : t.geom.format);
            rs.tex_3d = t.geom.dimension == 2;
            rs.width = t.geom.width;
            rs.height = t.geom.height;
            rs.depth = rs.tex_3d ? t.geom.depth_or_layers : 1;
            rs.view_dim = r.view_dim;
            rs.copyable = !format_is_depth(t.geom.format) && !format_is_bc(t.geom.format) && t.sample_count == 1 &&
                          !t.bc3d_fallback && !(view_fmt && format_is_depth(view_fmt));
            if (le && (le->kind == 2 || le->kind == 3)) {
                rs.has_dummy_entry = true;
                rs.dummy_entry = *le;
            }
        };
        pe.resource_id = e.resource_id;
        auto mark_zero_dyn = [&](const LayoutEntry& l) {
            if (l.kind == 0 && l.dynamic) {
                const auto rank = std::lower_bound(dyn_bindings.begin(), dyn_bindings.end(), l.binding);
                if (rank != dyn_bindings.end() && *rank == l.binding) {
                    const size_t r = static_cast<size_t>(rank - dyn_bindings.begin());
                    if (r < 32) desc->zero_dyn_mask |= (uint32_t{1} << r);
                }
            }
        };
        auto use_dummy = [&](const LayoutEntry& l) {
            mark_zero_dyn(l);
            const Dummy d = dummy_resource(l, h.layout_id);
            pe.dummy = true; pe.buffer = d.buffer; pe.offset = 0; pe.size = wgpu::kWholeSize;
            pe.sampler = d.sampler; pe.view = d.view; have = true;
        };
        auto note_st_dummy = [&](StorageTexDummyReason r, uint8_t tf = 0, uint8_t td = 0) {
            if (le && le->kind == 3)
                storage_tex_dummies_for(this).record({resolve_bgl_shader_hash_for(this, rec.layout.Get()), h.layout_id, e.binding, r, tf, le->storage_format, td, le->view_dim}, e.resource_id);
        };
        if (le && le->kind == 2 && le->view_dim == 5 &&
            le->storage_format == cube_array_heap::kCubeArrayHeapStorageFormatTag) {
            const CubeArrayPack::Result& cp = ensure_cube_pack();
            pe.view = cp.cube_array_view;
            have = static_cast<bool>(pe.view);
            if (have) {
                rec_real = true;
                rm.kind = WgslBindingKind::Texture;
                rm.format = 40u;  // Rgba16Float
                rm.view_dim = 5;
                rh.view = pe.view;
            } else {
                use_dummy(*le);
            }
        } else if (le && le->kind == 0 && le->subtype == 2 &&
                   le->view_dim == cube_array_heap::kCubeArrayLutViewDimTag) {
            const CubeArrayPack::Result& cp = ensure_cube_pack();
            pe.buffer = cp.lut_buffer;
            pe.offset = 0;
            pe.size = cp.lut_size;
            have = static_cast<bool>(pe.buffer);
            if (have) {
                rec_real = true;
                rm.kind = WgslBindingKind::ReadOnlyStorage;
                rm.buffer_usage = 0x80u;  // Storage
                rm.buffer_offset = 0;
                rm.buffer_size = cp.lut_size;
                rm.buffer_total = cp.lut_size;
                rh.buffer = pe.buffer;
            } else {
                use_dummy(*le);
            }
        } else if (tex_banks.try_bind(le, pe, have, rec_real, rm, rh, *desc, tex_use, use_dummy)) {
        } else if (e.resource_id == 0) {
            if (le) { note_st_dummy(StorageTexDummyReason::NullResourceId); use_dummy(*le); }
        } else if (type == 0) {
            if (const BufferEntry* bp = buffer_ids.find(buffers, e.resource_id)) {
                const BufferEntry& b = *bp;
                const uint64_t buf_offset = e.offset, requested = e.size;
                const uint64_t buf_size = b.size > 0 ? b.size : 0;
                uint32_t required_usage = 0;
                if (expects_buffer) required_usage = le->subtype == 0 ? 0x40u : 0x80u;
                const bool usage_mismatch = expects_buffer && required_usage && !(b.usage & required_usage);
                uint64_t min_binding = expects_buffer && !usage_mismatch ? le->min_binding_size : 0;
                if (mle) min_binding = mle->min_binding_size;
                if (buf_size && buf_offset >= buf_size) {
                    if (le) use_dummy(*le);
                } else {
                    uint64_t eff = requested;
                    if (buf_size && eff > 0 && buf_offset + eff > buf_size) eff = buf_size - buf_offset;
                    const uint64_t remaining = buf_size ? buf_size - buf_offset : 0;
                    bool undersized = false;
                    if (min_binding > 0) {
                        const uint64_t bound = eff > 0 ? eff : remaining;
                        if (buf_size && bound < min_binding) {
                            if (remaining >= min_binding) eff = min_binding;
                            else if (le) undersized = true;
                        }
                    }
                    if (undersized) {
                        use_dummy(*le);
                    } else {
                        rec_real = true;  // realResource is set even when the entry itself is a dummy
                        if (!kind_mismatch && !usage_mismatch && le && le->kind == 0)
                            rm.kind = le->subtype == 0   ? WgslBindingKind::Uniform
                                      : le->subtype == 1 ? WgslBindingKind::Storage
                                                         : WgslBindingKind::ReadOnlyStorage;
                        else
                            rm.kind = (b.usage & 0x80u) && !(b.usage & 0x40u) ? WgslBindingKind::Storage
                                                                               : WgslBindingKind::Uniform;
                        rm.buffer_usage = b.usage;
                        rm.buffer_offset = buf_offset;
                        rm.buffer_size = eff;
                        rm.buffer_total = buf_size;
                        if (le && le->kind == 0) {
                            const auto rank = std::lower_bound(dyn_bindings.begin(), dyn_bindings.end(), e.binding);
                            if (rank != dyn_bindings.end() && *rank == e.binding) {
                                rm.has_dynamic_offset = true;
                                rm.dynamic_offset_index = static_cast<uint32_t>(rank - dyn_bindings.begin());
                            }
                        }
                        rh.buffer = b.buffer;
                        if (kind_mismatch || usage_mismatch) {
                            if (kind_mismatch) note_st_dummy(StorageTexDummyReason::KindMismatch);
                            use_dummy(*le);
                        } else {
                            // Into the device's binding-size rules (binding_fit_model.h): a uniform
                            // range over 64 KiB, an unaligned storage range, ... is cut, not rejected.
                            const LayoutEntry* fe = le ? le : mle;
                            const bool storage = fe && fe->kind == 0 && fe->subtype != 0;
                            const BufferBindingFit fit = fit_buffer_binding(
                                storage, buf_size, buf_offset, eff, min_binding,
                                !fe || fe->kind != 0 ? 0 : storage ? max_storage_binding : max_uniform_binding, true);
                            wgpu::Buffer twin;
                            if (fit.ok && fit.padded) {
                                // The buffer ends before the layout's minimum: a zero-padded copy of the range.
                                twin = static_min_twin(b.buffer, buf_offset, fit.data_size, fit.size);
                                if (twin) ++stats.explicit_min_size_twins;
                            }
                            if (!fit.ok || (fit.padded && !twin)) {
                                ++stats.buffer_bindings_dummied;
                                if (min_binding) ++stats.explicit_min_size_dummies;
                                if (le) use_dummy(*le);
                                else if (fe) {
                                    mark_zero_dyn(*fe);
                                    pe.buffer = dummy_resource(*fe, h.layout_id).buffer;
                                    pe.offset = 0;
                                    pe.size = wgpu::kWholeSize;
                                    have = true;
                                }
                            } else if (twin) {
                                if (le) mark_zero_dyn(*le);
                                pe.buffer = twin;
                                pe.offset = 0;
                                pe.size = fit.size;
                                have = true;  // not a real_buffer: the usage scope sees the original only through the remap record
                            } else {
                                if (fit.clamped) ++stats.buffer_bindings_clamped;
                                if (fit.extended) ++stats.explicit_min_size_extended;
                                pe.buffer = b.buffer;
                                pe.offset = buf_offset;
                                pe.size = fit.size > 0 ? fit.size : wgpu::kWholeSize;
                                pe.real_buffer = true;
                                pe.writable = le && le->kind == 0 && le->subtype == 1;
                                if (rm.has_dynamic_offset) pe.dyn_rank = static_cast<int>(rm.dynamic_offset_index);
                                have = true;
                                if ((b.usage & 0x80u) && le && le->kind == 0) {
                                    ResUse u;
                                    u.res = b.buffer.Get();
                                    u.kind = le->subtype == 0   ? UseKind::Uniform
                                             : le->subtype == 1 ? UseKind::StorageWrite
                                                                : UseKind::StorageRead;
                                    u.offset = buf_offset;
                                    u.size = fit.size > 0 ? fit.size : (buf_size > buf_offset ? buf_size - buf_offset : 0);
                                    u.min_size = le->min_binding_size;
                                    if (le->dynamic) {
                                        const auto rank = std::lower_bound(dyn_bindings.begin(), dyn_bindings.end(), e.binding);
                                        if (rank != dyn_bindings.end() && *rank == e.binding)
                                            u.dyn_index = static_cast<int32_t>(rank - dyn_bindings.begin());
                                    }
                                    ru = u;
                                    rs.buffer = b.buffer;
                                }
                            }
                        }
                    }
                }
            }
        } else if (type == 1) {
            TextureEntry* tp = texture_ids.find(textures, e.resource_id);
            GpuTextureViewDesc ev = e.view;
            const GpuTextureViewDesc* vd = &ev;
            if (tp) {
                TextureEntry& t = *tp; if (le && le->kind == 2) tex_banks.note_sampled_texture(e.resource_id);
                // Fit view dimension to layout entry (coerce when possible; 2D -> Cube/CubeArray via cube twin).
                bool dim_unfixable = false;
                bool use_cube_twin = false;
                if (!kind_mismatch && le && (le->kind == 2 || le->kind == 3)) {
                    const uint8_t entry_dim = le->kind == 3 && (le->view_dim == 4 || le->view_dim == 5) ? 3 : le->view_dim;
                    if (le->kind == 2 && needs_cube_twin(t.geom.dimension, t.geom.width, t.geom.height,
                                                         t.geom.depth_or_layers, t.sample_count, ev.base_array_layer,
                                                         entry_dim)) {
                        use_cube_twin = true;
                    } else if (!t.promoted_1d) {
                        const EntryViewFit vf = fit_view_to_entry(t.geom.dimension, t.geom.depth_or_layers, ev.dimension,
                                                                  ev.base_array_layer, ev.array_layer_count, entry_dim);
                        if (vf.fit == ViewFit::Coerced) {
                            ev.dimension = vf.dim; ev.base_array_layer = vf.base_layer; ev.array_layer_count = vf.layer_count;
                            ++stats.view_dim_coerced;
                        } else if (vf.fit == ViewFit::Unfixable) {
                            ++stats.view_dim_unfixable;
                            dim_unfixable = true;
                            view_dim_dummied = true;
                            const uint8_t tex_vdim = t.geom.dimension == 2 ? 6 : ev.dimension ? ev.dimension
                                                     : t.geom.dimension == 0 ? 1 : t.geom.depth_or_layers > 1 ? 3 : 2;
                            const std::string kind =
                                std::string(reflect::view_dim_name(tex_vdim)) + "->" + reflect::view_dim_name(entry_dim);
                            if (stats.view_dim_unfixable_kinds.size() < 16 || stats.view_dim_unfixable_kinds.count(kind))
                                ++stats.view_dim_unfixable_kinds[kind];
                        }
                    }
                }
                bool range_unfixable = false;
                if (!kind_mismatch && !dim_unfixable && le && (le->kind == 2 || le->kind == 3)) {
                    if (use_cube_twin) {
                        if (ev.base_mip_level >= std::max(1u, t.geom.mips) ||
                            ev.base_array_layer >= std::max(1u, t.geom.depth_or_layers)) {
                            ++stats.view_range_unfixable;
                            range_unfixable = true;
                        }
                    } else {
                        uint8_t rdim = ev.dimension;
                        uint32_t rbm = ev.base_mip_level, rmc = ev.mip_level_count, rbl = ev.base_array_layer, rlc = ev.array_layer_count;
                        if (rdim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) {
                            rdim = 2; rbl = 0; rlc = 1;
                            if (t.promoted_1d || t.geom.mips == 1) { rbm = 0; rmc = 1; }
                        }
                        if (fit_view_range(t.geom.dimension, t.geom.depth_or_layers, t.geom.mips, rdim, rbm, rmc, rbl, rlc).fit ==
                            RangeFit::Unfixable) {
                            ++stats.view_range_unfixable;
                            range_unfixable = true;
                        }
                    }
                }
                uint8_t tex_format = ev.format ? ev.format : t.geom.format;
                if (ev.format && t.bc3d_fallback && format_is_bc(ev.format)) tex_format = t.geom.format;
                if (format_is_depth(t.geom.format) && ev.format && !format_is_depth(ev.format)) {
                    if (ev.format == 44u) ev.aspect = 2;
                    tex_format = t.geom.format;
                }
                if (format_is_depth(tex_format) && ev.aspect == 2 && !(tex_format == 47u || tex_format == 49u)) ev.aspect = 1;
                uint8_t rec_format = tex_format;
                bool single_sample_twin = false;
                auto bind_float_depth_twin = [&]() -> bool {
                    if (!float_depth_twin(e.resource_id, t)) return false;
                    const wgpu::TextureViewDescriptor vd2 = twin_view_desc(t, wgpu::TextureFormat::Depth32Float, ev, "float depth twin view");
                    pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount) + 1u, t.float_depth_twin.tex, vd2);
                    if (!pe.view) return false;
                    have = true; single_sample_twin = true; ++stats.float_depth_twin_binds;
                    desc->read_texs.push_back(e.resource_id);
                    return true;
                };
                auto bind_stencil_twin = [&](uint8_t sf, bool as_depth) -> bool {
                    wgpu::Texture bt = bitcast_twin(e.resource_id, t, static_cast<uint8_t>(kStencilConvertTag | sf));
                    if (!bt) return false;
                    const wgpu::TextureViewDescriptor vd2 = twin_view_desc(t, wgpu_format(sf), ev, "stencil convert twin view");
                    pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount) + 3u, bt, vd2);
                    if (!pe.view) return false;
                    have = true; single_sample_twin = true;
                    if (as_depth) { ++stats.float_depth_twin_binds; }
                    else { rec_real = true; rec_format = sf; rh.view = pe.view; ++stats.depth_stencil_direct_binds; }
                    desc->read_texs.push_back(e.resource_id);
                    return true;
                };
                if (range_unfixable) {
                    note_st_dummy(StorageTexDummyReason::RangeUnfixable, tex_format, t.geom.dimension);
                    use_dummy(*le);
                } else if (use_cube_twin && le && le->kind == 2 && tex_format) {
                    uint8_t cube_mode = 0;
                    const uint8_t cf = pick_cube_twin_target(t, ev, le->subtype, features.float32_filterable, features.tier1, &cube_mode);
                    const uint8_t tagged = cf ? static_cast<uint8_t>(kCubeTwinTag | cf) : 0u;
                    if (tagged) twin_helpers_for(this).note_cube_meta(e.resource_id, tagged, ev.base_array_layer, cube_mode);
                    if (wgpu::Texture bt = tagged ? bitcast_twin(e.resource_id, t, tagged) : nullptr) {
                        const wgpu::TextureViewDescriptor vd2 = cube_twin_view_desc(t, cf, ev, le->view_dim);
                        pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount) + 3u, bt, vd2);
                        have = static_cast<bool>(pe.view);
                        if (have) { rec_real = true; rec_format = cf; rh.view = pe.view; ev.dimension = le->view_dim; ++stats.view_dim_coerced; desc->read_texs.push_back(e.resource_id); }
                    }
                    if (!have) {
                        if (integer_sample_type_mismatch(le->subtype, tex_format)) { ++stats.bind_group_sample_type_dummies; st_dummies.push_back(SampleTypeDummy{e.binding, tex_format}); }
                        else { ++stats.view_dim_unfixable; view_dim_dummied = true; }
                        use_dummy(*le);
                    }
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 3 && tex_format) {
                    const StorageResolution sr = resolve_storage_format(tex_format, features);
                    const ExplicitStorageTexCheck chk = check_explicit_storage_tex(
                        (t.usage & 0x8u) != 0, sr.supported, sr.storage_format, tex_format, le->storage_format);
                    if (chk.dummy) {
                        note_st_dummy(chk.reason, tex_format, t.geom.dimension);
                        GpuTextureViewDesc sv = ev; sv.mip_level_count = 1;
                        if (wgpu::TextureView rv = texture_view(t, ev.mip_level_count == 1 ? vd : &sv)) {
                            rec_real = true; rec_format = tex_format; rh.view = rv;
                            if (t.usage & 0x8u) { tex_use(t, e.view, true, UseKind::StorageTexWrite, tex_format); remap_only_use = true; }
                        }
                        use_dummy(*le);
                    } else if (sr.linear_sibling) {
                        GpuTextureViewDesc lv = ev; lv.format = sr.storage_format; lv.mip_level_count = 1;
                        pe.view = texture_view(t, &lv); have = static_cast<bool>(pe.view);
                        if (!have) { note_st_dummy(StorageTexDummyReason::ViewCreateFailed, tex_format, t.geom.dimension); use_dummy(*le); }
                        else { rec_real = true; rec_format = sr.storage_format; rh.view = pe.view; }
                    } else {
                        GpuTextureViewDesc sv = ev; sv.mip_level_count = 1;
                        pe.view = texture_view(t, ev.mip_level_count == 1 ? vd : &sv); have = static_cast<bool>(pe.view);
                        if (!have) { note_st_dummy(StorageTexDummyReason::ViewCreateFailed, tex_format, t.geom.dimension); use_dummy(*le); }
                        else { rec_real = true; rh.view = pe.view; }
                    }
                    if (have && rec_real && !pe.dummy) tex_use(t, e.view, true, le->subtype == 1 ? UseKind::StorageTexRead : UseKind::StorageTexWrite, rec_format);
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && le->subtype <= 1 &&
                           t.geom.format == 14u && ev.format == 29u && rgb9e5_twin(e.resource_id, t)) {
                    const wgpu::TextureViewDescriptor vd2 = twin_view_desc(t, wgpu::TextureFormat::RGBA16Float, ev, "rgb9e5 twin view");
                    pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount) + 2u, t.rgb9e5_twin.tex, vd2);
                    have = static_cast<bool>(pe.view);
                    if (have) { rec_real = true; rec_format = 40u; rh.view = pe.view; ++stats.rgb9e5_twin_binds; desc->read_texs.push_back(e.resource_id); }
                    else use_dummy(*le);
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && le->subtype != 2 && tex_format &&
                           (integer_sample_type_mismatch(le->subtype, tex_format) ||
                            cross_type_view_needs_bitcast_twin(t.geom.format, ev.format))) {
                    uint8_t bt_tag = 0, view_fmt_code = 0;
                    if (t.geom.format == 44u && !le->multisampled && (le->subtype <= 1u || le->subtype == 3u)) {
                        bind_stencil_twin(le->subtype == 3u ? 20u : 10u, false);
                    } else {
                        if (const uint8_t bt_fmt = bitcast_twin_target_format(t.geom.format, le->subtype, ev.format, features.float32_filterable, features.tier1)) {
                            bt_tag = bt_fmt; view_fmt_code = bt_fmt;
                        } else if (const uint8_t n16 = norm16_cross_type_target_format(t.geom.format, le->subtype, ev.format, features.tier1)) {
                            bt_tag = static_cast<uint8_t>(kNorm16ConvertTag | n16);
                            view_fmt_code = norm16_twin_format_code(n16, features.float32_filterable);
                        }
                        if (wgpu::Texture bt = bt_tag ? bitcast_twin(e.resource_id, t, bt_tag) : nullptr) {
                            const wgpu::TextureViewDescriptor vd2 = twin_view_desc(t, wgpu_format(view_fmt_code), ev, "bitcast twin view");
                            pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount) + 3u, bt, vd2);
                            have = static_cast<bool>(pe.view);
                            if (have) { rec_real = true; rec_format = view_fmt_code; rh.view = pe.view; ++stats.bitcast_twin_binds; desc->read_texs.push_back(e.resource_id); }
                        }
                    }
                    if (!have) {
                        ++stats.bind_group_sample_type_dummies;
                        if (stats.bind_group_sample_type_dummies <= 60 && std::getenv("PG6_LOG_SAMPLE_TYPE_DUMMIES"))
                            std::fprintf(stderr, "sample_type_dummy tex=%u texfmt=%u viewfmt=%u lsub=%u dim=%u vdim=%u %ux%ux%u b=%u\n",
                                         e.resource_id, (unsigned)t.geom.format, (unsigned)e.view.format, (unsigned)le->subtype,
                                         (unsigned)t.geom.dimension, (unsigned)e.view.dimension, t.geom.width, t.geom.height,
                                         t.geom.depth_or_layers, e.binding);
                        st_dummies.push_back(SampleTypeDummy{e.binding, tex_format});
                        pe.view = texture_view(t, vd);
                        if (pe.view) {
                            rec_real = true; rh.view = pe.view;
                            if (t.usage & 0x8u) { tex_use(t, e.view, false, UseKind::Sampled, tex_format); remap_only_use = true; }
                        }
                        use_dummy(*le);
                    }
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format &&
                           unfilterable_float_mismatch(le->subtype, tex_format, features.float32_filterable)) {
                    const uint32_t nc = norm16_components(tex_format);
                    if (nc != 0 && tex_format == t.geom.format && norm16_twin(e.resource_id, t)) {
                        const wgpu::TextureViewDescriptor vd2 = twin_view_desc(t, norm_twin_format(nc), ev, "norm16 twin view");
                        pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount), t.norm_twin.tex, vd2);
                        have = static_cast<bool>(pe.view);
                        if (have) { ++stats.norm16_twin_binds; desc->read_texs.push_back(e.resource_id); }
                    }
                    if (!have) {
                        ++stats.bind_group_unfilterable_dummies;
                        if (nc == 0) ++stats.unfilterable_dummy_not_norm16;
                        else if (tex_format != t.geom.format) ++stats.unfilterable_dummy_view_format;
                        else ++stats.unfilterable_dummy_no_twin;
                        use_dummy(*le);
                    }
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format && format_is_depth(tex_format) &&
                           pick_depth_read(le->subtype, le->multisampled, tex_format, ev.aspect,
                                           t.sample_count, t.geom.dimension, features.float32_filterable) != DepthRead::Direct) {
                    const DepthRead dr = pick_depth_read(le->subtype, le->multisampled, tex_format, ev.aspect,
                                                         t.sample_count, t.geom.dimension, features.float32_filterable);
                    if (dr == DepthRead::StencilDirect) {
                        GpuTextureViewDesc sv = ev; sv.aspect = 2;
                        pe.view = texture_view(t, &sv);
                        have = static_cast<bool>(pe.view);
                        if (have) { ++stats.depth_stencil_direct_binds; desc->read_texs.push_back(e.resource_id); }
                    } else if (dr != DepthRead::Dummy && depth_twin(e.resource_id, t, dr)) {
                        pe.view = depth_twin_view(t, dr, ev);
                        have = static_cast<bool>(pe.view);
                        if (have) {
                            single_sample_twin = true;
                            desc->twin_texs.push_back(e.resource_id);
                            if (dr == DepthRead::TwinStencilRG8) { rec_real = true; rec_format = 12u; rh.view = pe.view; ++stats.depth_stencil_direct_binds; }
                        }
                    } else if (dr == DepthRead::Dummy && le->subtype == 2) {
                        if ((t.sample_count > 1) == le->multisampled) {
                            GpuTextureViewDesc sv = ev; sv.aspect = 1;
                            pe.view = texture_view(t, &sv);
                            have = static_cast<bool>(pe.view);
                            if (have) { rec_real = true; rh.view = pe.view; }
                        } else if (t.sample_count > 1 && !le->multisampled) { bind_float_depth_twin(); }
                    } else if (dr == DepthRead::Dummy && ev.aspect == 2 && (tex_format == 47u || tex_format == 49u) &&
                               !le->multisampled && (le->subtype <= 1u || le->subtype == 3u)) {
                        bind_stencil_twin(le->subtype == 3u ? 20u : 10u, false);
                    }
                    if (!have) {
                        ++stats.bind_group_depth_layout_dummies;
                        log_depth_layout_dummy_if_enabled(stats.bind_group_depth_layout_dummies, "depth", e.resource_id, t, e.view, ev.aspect, le->subtype, le->multisampled, e.binding);
                        if (dr == DepthRead::Dummy && ev.aspect == 2 && le->subtype <= 1) st_dummies.push_back(SampleTypeDummy{e.binding, 3u});
                        use_dummy(*le);
                    }
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 &&
                           float_depth_twin_wanted(le->subtype, le->multisampled, t.geom.format, t.sample_count, t.geom.dimension)) {
                    if (!bind_float_depth_twin()) {
                        ++stats.bind_group_depth_layout_dummies;
                        log_depth_layout_dummy_if_enabled(stats.bind_group_depth_layout_dummies, "float_depth", e.resource_id, t, e.view, ev.aspect, le->subtype, le->multisampled, e.binding);
                        use_dummy(*le);
                    }
                } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format &&
                           le->subtype == 2 && !format_is_depth(tex_format)) {
                    if (!(t.geom.format == 44u && !le->multisampled && bind_stencil_twin(48u, true))) {
                        ++stats.bind_group_depth_layout_dummies;
                        log_depth_layout_dummy_if_enabled(stats.bind_group_depth_layout_dummies, "non_depth", e.resource_id, t, e.view, ev.aspect, le->subtype, le->multisampled, e.binding);
                        use_dummy(*le);
                    }
                } else {
                    pe.view = texture_view(t, vd);
                    if (pe.view) {
                        rec_real = true; rh.view = pe.view;
                        const bool as_dummy = kind_mismatch || dim_unfixable;
                        if (as_dummy) {
                            note_st_dummy(kind_mismatch ? StorageTexDummyReason::KindMismatch : StorageTexDummyReason::DimUnfixable, tex_format, t.geom.dimension);
                            use_dummy(*le);
                        } else have = true;
                        if (t.usage & 0x8u) {
                            tex_use(t, e.view, false, UseKind::Sampled, tex_format);
                            remap_only_use = !(have && !as_dummy && le && le->kind == 2);
                        }
                    }
                }
                pe.tex_writable = !pe.dummy && !kind_mismatch && !dim_unfixable && le && le->kind == 3 && le->subtype != 1;
                if (rec_real) {
                    if (!kind_mismatch && le && le->kind == 3) rm.kind = WgslBindingKind::StorageTexture;
                    else if (!kind_mismatch && le && le->kind == 2) rm.kind = WgslBindingKind::Texture;
                    else rm.kind = (t.usage & 0x8u) && !(t.usage & 0x4u) ? WgslBindingKind::StorageTexture : WgslBindingKind::Texture;
                    rm.texture_usage = t.usage;
                    if (rec_format) rm.format = rec_format;
                    const uint8_t vdim = ev.dimension;
                    const bool actual_1d = t.geom.dimension == 0;
                    uint8_t dim;
                    if (vdim != 0) dim = (vdim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) ? 2 : (actual_1d && vdim != 1) ? 1 : vdim;
                    else { const uint8_t base = t.geom.dimension == 0 ? 1 : t.geom.dimension == 2 ? 6 : 2; dim = base == 2 && t.geom.depth_or_layers > 1 ? 3 : base; }
                    rm.view_dim = dim;
                    rm.multisampled = t.sample_count > 1 && !single_sample_twin;
                }
            }
        } else if (type == 2) {
            auto sit = samplers.find(e.resource_id);
            if (sit != samplers.end()) {
                rec_real = true;
                rm.kind = WgslBindingKind::Sampler;
                rm.comparison = comparison_samplers.count(e.resource_id) != 0;
                rh.sampler = sit->second;
                if (kind_mismatch) {
                    note_st_dummy(StorageTexDummyReason::KindMismatch);
                    use_dummy(*le);
                } else {
                    pe.sampler = sit->second;
                    have = true;
                }
            }
        }
        if (!have)
            return fail("bind group " + std::to_string(h.id) + ": binding " + std::to_string(e.binding) +
                        " resource " + std::to_string(e.resource_id) + " unavailable");
        if (rec_real) {
            if (ru && ru->texture && rh.view) {
                rh.tex_use = *ru;
                rh.tex_src = rs;
            }
            desc->model.push_back(rm);
            desc->handles.push_back(std::move(rh));
        }
        if (remap_only_use) ru.reset();
        if (ru) {
            ru->entry = static_cast<uint32_t>(entries.size());
            uses.add(*ru);
            use_src.push_back(std::move(rs));
        }
        entries.push_back(std::move(pe));
    }
    std::vector<wgpu::BindGroupEntry> wes(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        wes[i].binding = entries[i].binding; wes[i].buffer = entries[i].buffer;
        wes[i].offset = entries[i].offset; wes[i].size = entries[i].size;
        wes[i].sampler = entries[i].sampler; wes[i].textureView = entries[i].view;
    }
    wgpu::BindGroupDescriptor bd{};
    bd.layout = rec.layout;
    bd.entryCount = wes.size();
    bd.entries = wes.data();
    if (rec.over_limits) bind_groups[h.id] = nullptr;  // recorded (desc) for the remap only
    else {
        const uint64_t dawn0 = now_ns();
        wgpu::BindGroup created = device.CreateBindGroup(&bd);
        stats.bind_group_dawn_ns += now_ns() - dawn0;
        bind_groups[h.id] = std::move(created);
        std::vector<uint8_t>& tex_w = bg_scratch.tex_w;
        tex_w.assign(entries.size(), 0);
        for (size_t i = 0; i < entries.size(); ++i) tex_w[i] = entries[i].tex_writable ? 1 : 0;
        // The usage record below keeps the entries too: a copy for it, else they move into the registry.
        const bool keep_wes = !uses.uses.empty();
        std::vector<std::pair<uint32_t, uint32_t>> dummies;
        if (!options.dump_inputs.empty())
            for (const BgPending& pe : entries)
                if (pe.dummy) dummies.emplace_back(pe.binding, pe.resource_id);
        register_bg_info(bind_groups[h.id], rec.layout, keep_wes ? wes : std::move(wes), [&](size_t i, BgBufInfo& bi) {
            if (!entries[i].real_buffer) return false;
            bi.buffer_id = entries[i].resource_id; bi.writable = entries[i].writable; bi.dyn_rank = entries[i].dyn_rank;
            return true;
        }, tex_w, std::move(dummies));
    }
    bg_descs[h.id] = std::move(desc);
    if (view_dim_dummied) view_dim_dummy_bg_ids.insert(h.id); else view_dim_dummy_bg_ids.erase(h.id);
    if (!st_dummies.empty())
        sample_type_dummy_bgs[h.id] = std::make_shared<const std::vector<SampleTypeDummy>>(std::move(st_dummies));
    else
        sample_type_dummy_bgs.erase(h.id);
    if (!uses.uses.empty() && !rec.over_limits) {
        auto u = std::make_shared<BgUsage>();
        u->m = std::move(uses);
        u->src = std::move(use_src);
        u->layout = rec.layout;
        u->entries = std::move(wes);
        bg_usage[h.id] = std::move(u);
    } else {
        bg_usage.erase(h.id);
    }
    compute_bind_groups.erase(h.id);  // a v2 group of the same id is not a v1 compute group
    BgTrack& tr = bg_track[h.id];
    tr.last_use = stats.present_packets;
    tr.layout = h.layout_id;
    bg_evicted.erase(h.id);  // created again under the same id
    ++stats.bind_groups;
    return true;
}

// The live journaled CreateBindGroup2 packet of `id` (null: none, the group cannot be rebuilt).
const JournalEntry* NativeExecutor::Impl::journaled_bind_group(uint32_t id) const {
    auto it = journal_by_id.find(id);
    if (it == journal_by_id.end()) return nullptr;
    for (auto r = it->second.rbegin(); r != it->second.rend(); ++r) {
        const JournalEntry& e = journal[*r];
        if (e.live && e.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2)) return &e;
    }
    return nullptr;
}

// Between frames (pass_cmds empty): drops the Dawn objects of the least recently bound groups until the
// live count is 3/4 of the budget. Groups bound in the last 2 frames, or without a journaled packet, stay.
void NativeExecutor::Impl::enforce_bind_group_budget() {
    if (bind_group_budget == 0 || bind_groups.size() <= bind_group_budget || !pass_cmds.empty()) return;
    journal_fence();  // journaled_bind_group reads the journal
    std::vector<std::pair<uint64_t, uint32_t>> cand;
    cand.reserve(bind_groups.size());
    for (const auto& [id, tr] : bg_track)
        if (tr.last_use + 2 < stats.present_packets && bind_groups.count(id) && journaled_bind_group(id))
            cand.push_back({tr.last_use, id});
    const size_t target = bind_group_budget - bind_group_budget / 4;
    const size_t want = bind_groups.size() > target ? bind_groups.size() - target : 0;
    if (cand.size() > want)
        std::nth_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(want), cand.end());
    const size_t n = std::min(want, cand.size());
    for (size_t i = 0; i < n; ++i) {
        const uint32_t id = cand[i].second;
        auto it = bind_groups.find(id);
        retired_bg.add(it->second);
        bind_groups.erase(it);
        bg_descs.erase(id);
        bg_usage.erase(id);
        bg_evicted.insert(id);
    }
    stats.bind_groups_evicted += n;
    ++stats.bind_group_budget_passes;
}

// An evicted group the stream binds again: rebuilt from its journaled packet. False: it cannot be.
bool NativeExecutor::Impl::recreate_bind_group(uint32_t id) {
    if (!bg_evicted.erase(id)) return false;
    journal_fence();
    const JournalEntry* e = journaled_bind_group(id);
    if (!e) return false;
    const std::vector<uint8_t> payload = e->payload;  // create_bind_group2 must not see the journal move
    Packet p;
    p.opcode = e->opcode;
    p.flags = e->flags;
    p.payload_bytes = static_cast<uint32_t>(payload.size());
    p.payload = payload.data();
    bool ok = true;
    // In a validation scope, like its first creation: a group Dawn rejects is tracked and never encoded.
    const bool valid = created_valid([&] { ok = create_bind_group2(p); });
    note_bind_group_validity(id, valid);
    if (ok) ++stats.bind_groups_recreated;
    else ++stats.bind_groups_recreate_failed;
    return ok && bind_groups.count(id) != 0;
}

bool NativeExecutor::Impl::set_bind_group2(const Packet& p) {
    if (p.payload_bytes < sizeof(GpuSetBindGroup2Payload)) return false;
    const auto h = read_payload<GpuSetBindGroup2Payload>(p);
    if (uint64_t{16} + uint64_t{h.dynamic_offset_count} * 4 > p.payload_bytes) return false;
    auto it = bind_groups.find(h.bind_group_id);
    if (it == bind_groups.end() && bg_evicted.count(h.bind_group_id) && recreate_bind_group(h.bind_group_id))
        it = bind_groups.find(h.bind_group_id);
    if (it == bind_groups.end()) return fail("unknown bind group " + std::to_string(h.bind_group_id));
    if (auto tit = bg_track.find(h.bind_group_id); tit != bg_track.end()) tit->second.last_use = stats.present_packets; tex_bank_pack_for(this).note_bind_group_used(h.bind_group_id, frame_count, device.Get());
    SetBindGroup2Cmd c;
    c.group = h.group_index;
    c.bind_group = it->second;
    c.bind_group_id = h.bind_group_id;
    c.invalid = invalid_bind_group_ids.count(h.bind_group_id) != 0;
    c.view_dim_dummy = view_dim_dummy_bg_ids.count(h.bind_group_id) != 0;
    if (!sample_type_dummy_bgs.empty())
        if (auto sit = sample_type_dummy_bgs.find(h.bind_group_id); sit != sample_type_dummy_bgs.end())
            c.sample_type_dummies = sit->second;
    if (auto dit = bg_descs.find(h.bind_group_id); dit != bg_descs.end()) c.desc = dit->second;
    if (auto uit = bg_usage.find(h.bind_group_id); uit != bg_usage.end()) c.usage = uit->second;
    const uint32_t zero_mask = c.desc ? c.desc->zero_dyn_mask : 0u;
    for (uint32_t i = 0; i < h.dynamic_offset_count; ++i) {
        uint32_t off = read_payload<uint32_t>(p, 16 + size_t{i} * 4);
        if (i < 32 && (zero_mask & (uint32_t{1} << i)) != 0) {
            off = 0u;
        } else if (c.desc) {
            // Clamp OOB dynamic offsets to the buffer's valid 256-byte-aligned range so a single
            // stale/wrapped root offset cannot invalidate the entire Dawn command buffer.
            for (const RemapResource& r : c.desc->model) {
                if (!r.has_dynamic_offset || r.dynamic_offset_index != i || r.is_dummy || r.buffer_total == 0) continue;
                const uint64_t end = r.buffer_offset + static_cast<uint64_t>(off) + r.buffer_size;
                if (end > r.buffer_total) {
                    const uint64_t need = r.buffer_offset + r.buffer_size;
                    const uint64_t max_off = r.buffer_total > need ? ((r.buffer_total - need) & ~uint64_t{255}) : 0u;
                    off = static_cast<uint32_t>(std::min<uint64_t>(max_off, UINT32_MAX));
                    ++stats.remap_dynamic_clamps;
                }
                break;
            }
        }
        c.offsets.push_back(off);
    }
    pass_cmds.emplace_back(std::move(c));
    return true;
}

// pipelineCache.getOrCreateDefaultSampler('filtering' | 'comparison')
wgpu::Sampler NativeExecutor::Impl::fallback_sampler(bool comparison) { return fallback_sampler_kind(comparison ? 2 : 0); }

// kind: 0 filtering, 1 non-filtering, 2 comparison (DEFAULT_SAMPLER_DESCRIPTORS)
wgpu::Sampler NativeExecutor::Impl::fallback_sampler_kind(int kind) {
    wgpu::Sampler& s = fallback_samplers[kind];
    if (!s) {
        wgpu::SamplerDescriptor sd{};
        const bool nearest = kind == 1;
        sd.magFilter = nearest ? wgpu::FilterMode::Nearest : wgpu::FilterMode::Linear;
        sd.minFilter = nearest ? wgpu::FilterMode::Nearest : wgpu::FilterMode::Linear;
        sd.mipmapFilter = kind == 0 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
        if (kind == 2) sd.compare = wgpu::CompareFunction::LessEqual;
        s = device.CreateSampler(&sd);
    }
    return s;
}

// Slot `slot` of the padded twins for one remapped group (a fresh buffer starts zero; the copy into
// it clears what follows the range).
wgpu::Buffer NativeExecutor::Impl::min_size_twin(bool compute, uint32_t slot, uint64_t size) {
    std::vector<wgpu::Buffer>& pool = compute ? min_twins_compute : min_twins_render;
    if (slot >= pool.size()) pool.resize(slot + 1);
    wgpu::Buffer& tb = pool[slot];
    if (!tb || tb.GetSize() < size) {
        wgpu::BufferDescriptor bd{};
        bd.size = std::max<uint64_t>(256, (size + 255) & ~uint64_t{255});
        bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        tb = device.CreateBuffer(&bd);  // a replaced twin stays alive while recorded commands use it
    }
    return tb;
}

// Builds (or reuses) the bind group for the auto layout's group 0 from the recorded descriptor of
// the group the stream bound: each WGSL binding takes the first matching real resource, else a
// default sampler / a dummy. Dynamic offsets are folded into the static buffer offsets.
RemapResult NativeExecutor::Impl::get_remapped(Encoder& e, bool compute, uint32_t pipeline_id, const AutoLayoutMeta& meta, uint32_t bg_id,
                             const std::shared_ptr<BgDesc>& desc, const std::vector<uint32_t>& dyn) {
    RemapResult out;
    const bool has_pipeline = compute ? compute_pipelines.count(pipeline_id) != 0 : render_pipelines.count(pipeline_id) != 0;
    if (!has_pipeline) return out;  // 'unsupported': the original command stays
    out.status = RemapResult::Status::Empty;
    if (meta.bindings.empty()) return out;
    if (meta.reflected_over_limits) {  // no group 0 layout within the limits: never bound
        ++stats.remap_over_limit_skips;
        out.status = RemapResult::Status::Invalid;
        return out;
    }

    static const std::vector<RemapResource> kNone;
    const std::vector<RemapResource>& av = desc ? desc->model : kNone;
    std::string dyn_key;
    {
        bool any = false;
        for (uint32_t v : dyn) any = any || v > 0;
        if (any) {
            bool non_zero = false;
            std::string parts;
            for (const RemapResource& r : av) {
                if (!r.has_dynamic_offset || r.is_dummy) continue;
                const uint32_t v = r.dynamic_offset_index < dyn.size() ? dyn[r.dynamic_offset_index] : 0;
                if (v > 0) non_zero = true;
                if (!parts.empty()) parts += ',';
                parts += std::to_string(r.binding) + "=" + std::to_string(v);
            }
            if (non_zero) dyn_key = parts;
        }
    }
    auto dit = bg_descs.find(bg_id);
    const bool live = bg_id == 0 || (dit != bg_descs.end() && dit->second == desc);
    const std::string key = std::string(compute ? "c:" : "r:") + std::to_string(pipeline_id) + ":" +
                            std::to_string(bg_id) + (dyn_key.empty() ? "" : "@" + dyn_key);
    if (live) {
        auto cit = remap_cache.find(key);
        if (cit != remap_cache.end() && cit->second.desc == desc.get() && cit->second.gen == meta.gen) {
            ++stats.remap_cache_hits;
            if (cit->second.invalid) {
                out.status = RemapResult::Status::Invalid;
            } else if (cit->second.group) {
                out.status = RemapResult::Status::Ok;
                out.group = cit->second.group;
                out.usage = cit->second.usage;
            }
            return out;
        }
    }

    wgpu::BindGroupLayout auto_bgl = meta.reflected_bgl0;
    if (!auto_bgl) {
        // layout:'auto' pipeline without reflection: its layout needs the compiled pipeline. Budgeted; past
        // it (or when the compile failed) nothing is bound and nothing is cached. No drop is recorded here: a
        // remap is not a draw / dispatch, and the draw / dispatch that uses the pipeline is dropped and counted
        // (pipeline_pending / pipeline_failed, under its hash) by its own pipeline check.
        if (compute) {
            const wgpu::ComputePipeline* cp = resolve_budgeted(compute_pipelines.find(pipeline_id)->second);
            if (!cp) return out;
            auto_bgl = cp->GetBindGroupLayout(0);
        } else {
            const wgpu::RenderPipeline* rp = resolve_budgeted(render_pipelines.find(pipeline_id)->second);
            if (!rp) return out;
            auto_bgl = rp->GetBindGroupLayout(0);
        }
    }
    wgpu::BindGroup group;
    std::shared_ptr<BgUsage> usage;
    bool remap_invalid = false;
    bool twinned = false;  // a padded twin is bound: the group is not cached (the twin is refilled per bind)
    if (auto_bgl) {
        RemapPicker picker(av, dyn, features.float32_filterable);
        std::vector<wgpu::BindGroupEntry> wes(meta.bindings.size());
        // The padded twins of this group (copied once, after every binding is picked).
        struct TwinCopy {
            wgpu::Buffer src, dst;
            uint64_t offset = 0, data = 0;
        };
        std::vector<TwinCopy> twins;
        for (size_t i = 0; i < meta.bindings.size(); ++i) {
            const WgslBinding& b = meta.bindings[i];
            wgpu::BindGroupEntry& w = wes[i];
            w.binding = b.binding;
            PickResult r = meta.by_binding ? picker.pick_binding(b) : picker.pick(b);
            BufferBindingFit fit;
            wgpu::Buffer twin;
            if (r.kind == PickResult::Kind::Resource && desc->handles[r.index].buffer) {
                // The device's binding-size rules (binding_fit_model.h), at least the WGSL's minimum size:
                // extended within the buffer, else a zero-padded twin; no range fits: a dummy.
                const bool storage = b.kind != WgslBindingKind::Uniform;
                const uint64_t min_size = i < meta.min_sizes.size() ? meta.min_sizes[i] : 0;
                fit = fit_buffer_binding(storage, av[r.index].buffer_total, r.offset, r.size, min_size,
                                         storage ? max_storage_binding : max_uniform_binding, true);
                if (fit.ok && fit.padded) {
                    const wgpu::Buffer& src = desc->handles[r.index].buffer;
                    if ((src.GetUsage() & wgpu::BufferUsage::CopySrc) && r.offset % 4 == 0 &&
                        r.offset + fit.data_size <= src.GetSize()) {
                        twin = min_size_twin(compute, static_cast<uint32_t>(twins.size()), fit.size);
                        twins.push_back({src, twin, r.offset, fit.data_size});
                    } else {
                        fit.ok = false;
                    }
                }
                if (!fit.ok) {
                    ++stats.buffer_bindings_dummied;
                    if (min_size) ++stats.remap_min_size_dummies;
                    r = PickResult{PickResult::Kind::Dummy};
                } else {
                    if (fit.clamped) ++stats.buffer_bindings_clamped;
                    if (fit.extended) ++stats.remap_min_size_extended;
                    if (fit.padded) ++stats.remap_min_size_twins;
                    if ((fit.extended || fit.padded) && ++remap_min_size_logged <= 12)
                        std::fprintf(stderr,
                                     "[native_exec] remap %s pipeline %u binding %u (%s): range %llu at %llu of a "
                                     "%llu-byte buffer < WGSL minimum %llu -> %s\n",
                                     compute ? "compute" : "render", pipeline_id, b.binding,
                                     storage ? "storage" : "uniform", static_cast<unsigned long long>(r.size),
                                     static_cast<unsigned long long>(r.offset),
                                     static_cast<unsigned long long>(av[r.index].buffer_total),
                                     static_cast<unsigned long long>(min_size),
                                     fit.padded ? "zero-padded twin" : "extended in place");
                }
            }
            if (r.kind == PickResult::Kind::Resource) {
                const BgHandles& hnd = desc->handles[r.index];
                w.buffer = twin ? twin : hnd.buffer;
                w.textureView = hnd.view;
                w.sampler = hnd.sampler;
                if (hnd.buffer) {
                    w.offset = twin ? 0 : r.offset;
                    w.size = fit.size > 0 ? fit.size : wgpu::kWholeSize;
                    if (r.folded) ++stats.remap_dynamic_offsets;
                    if (r.dyn_clamped) ++stats.remap_dynamic_clamps;
                }
                // Its usage-scope record (usage_scope_model.h) in the kind this WGSL binding uses it as: the
                // remapped group is checked, snapshotted and skipped like a group the stream created. A
                // padded twin is a private copy and conflicts with nothing.
                std::optional<ResUse> ru;
                BgSnapSrc rs;
                if (hnd.buffer && !twin && (hnd.buffer.GetUsage() & wgpu::BufferUsage::Storage)) {
                    ResUse u;
                    u.res = hnd.buffer.Get();
                    u.kind = b.kind == WgslBindingKind::Storage           ? UseKind::StorageWrite
                             : b.kind == WgslBindingKind::ReadOnlyStorage ? UseKind::StorageRead
                                                                          : UseKind::Uniform;
                    u.offset = r.offset;
                    const uint64_t total = hnd.buffer.GetSize();
                    u.size = fit.size > 0 ? fit.size : (total > r.offset ? total - r.offset : 0);
                    u.min_size = i < meta.min_sizes.size() ? meta.min_sizes[i] : 0;
                    ru = u;
                    rs.buffer = hnd.buffer;
                } else if (hnd.view && hnd.tex_use &&
                           (b.kind == WgslBindingKind::Texture || b.kind == WgslBindingKind::StorageTexture)) {
                    ru = *hnd.tex_use;
                    // a remapped storage texture is write-only (synth_layout_entry) unless reflected otherwise:
                    // counted writable either way
                    ru->kind = b.kind == WgslBindingKind::StorageTexture ? UseKind::StorageTexWrite : UseKind::Sampled;
                    rs = hnd.tex_src;
                    const SynthLayoutEntry se = synth_layout_entry(b);
                    LayoutEntry dle; dle.binding = se.binding; dle.kind = se.kind; dle.subtype = se.subtype;
                    dle.view_dim = se.view_dim; dle.storage_format = se.storage_format;
                    dle.multisampled = se.multisampled; dle.min_binding_size = se.min_binding_size;
                    for (const LayoutEntry& x : meta.by_binding_entries)
                        if (x.binding == b.binding) dle = x;
                    rs.has_dummy_entry = true;
                    rs.dummy_entry = dle;
                }
                if (ru) {
                    if (!usage) usage = std::make_shared<BgUsage>();
                    ru->entry = static_cast<uint32_t>(i);
                    usage->m.add(*ru);
                    usage->src.push_back(std::move(rs));
                }
            } else if (r.kind == PickResult::Kind::FallbackSampler) {
                w.sampler = fallback_sampler(b.comparison);
                ++stats.remap_fallback_samplers;
            } else {
                if (r.dyn_oob) ++stats.remap_dynamic_clamps;
                if (b.kind == WgslBindingKind::Texture) {
                    if (const auto k = picker.pick_integer_texture(b, meta.by_binding))
                        note_remap_sample_type_hint(compute, pipeline_id, b.binding, *av[*k].format);
                } else if (b.kind == WgslBindingKind::StorageTexture) {
                    const RemapStorageTexDiag sd = diagnose_remap_storage_tex_dummy(av, b, meta.by_binding);
                    const uint64_t sh = compute ? compute_hash_of(pipeline_id)
                                                : (render_pipelines.count(pipeline_id) ? render_pipelines.find(pipeline_id)->second.perf_hash : 0);
                    storage_tex_dummies_for(this).record({sh, 0, b.binding, sd.reason, sd.tex_format, sd.declared_format, sd.tex_dim, b.view_dim}, 0);
                    if (sd.emit_format_hint) emit_native_storage_format_hint(sh, compute ? 4u : 2u, 0u, b.binding, sd.tex_format, sd.declared_format, sd.recommended_format);
                }
                const SynthLayoutEntry se = synth_layout_entry(b);
                LayoutEntry le; le.binding = se.binding; le.kind = se.kind; le.subtype = se.subtype;
                le.view_dim = se.view_dim; le.storage_format = se.storage_format;
                le.multisampled = se.multisampled; le.min_binding_size = se.min_binding_size;
                for (const LayoutEntry& x : meta.by_binding_entries)
                    if (x.binding == b.binding) {
                        le = x;
                        le.min_binding_size = std::max<uint64_t>(x.min_binding_size, se.min_binding_size);
                    }
                // The dummy covers the WGSL binding's minimum size too (its reflection can ask for more than
                // the synthesized entry's default).
                if (le.kind == 0 && i < meta.min_sizes.size())
                    le.min_binding_size = std::max<uint64_t>(le.min_binding_size, meta.min_sizes[i]);
                const Dummy d = dummy_resource(le);
                w.buffer = d.buffer;
                w.sampler = d.sampler;
                w.textureView = d.view;
                w.offset = 0;
                w.size = wgpu::kWholeSize;
                ++stats.remap_dummies;
            }
        }
        if (!twins.empty()) {
            // Encoded where the group is bound: the open pass ends around the copies and continues.
            twinned = true;
            const bool split = e.rpass || e.cpass;
            const bool render = static_cast<bool>(e.rpass);
            if (split) {
                if (render && e.cont_discards) ++stats.usage_split_discards;
                ++stats.remap_min_size_splits;
                e.end_segment();
            }
            for (const TwinCopy& t : twins) {
                if (t.data) e.enc.CopyBufferToBuffer(t.src, t.offset, t.dst, 0, t.data);
                if (t.dst.GetSize() > t.data) e.enc.ClearBuffer(t.dst, t.data, t.dst.GetSize() - t.data);
            }
            if (split) {
                if (render) e.resume_render();
                else e.resume_compute();
            }
        }
        wgpu::BindGroupDescriptor bd{};
        bd.label = {"pg-remap", WGPU_STRLEN};
        bd.layout = auto_bgl;
        bd.entryCount = wes.size();
        bd.entries = wes.data();
        remap_invalid = !created_valid([&] { group = device.CreateBindGroup(&bd); });
        if (remap_invalid && ++remap_invalid_logged <= 8) {
            std::string ents;
            for (size_t i = 0; i < wes.size(); ++i)
                if (wes[i].buffer)
                    ents += " b" + std::to_string(wes[i].binding) + "=" + std::to_string(wes[i].size) + "@" +
                            std::to_string(wes[i].offset) + "/" + std::to_string(wes[i].buffer.GetSize()) + "(min " +
                            std::to_string(i < meta.min_sizes.size() ? meta.min_sizes[i] : 0) + ")";
            std::fprintf(stderr, "[native_exec] remap %s pipeline %u: bind group rejected; buffers:%s\n",
                         compute ? "compute" : "render", pipeline_id, ents.c_str());
        }
        ++stats.remapped_bind_groups;
        if (usage) {
            usage->layout = auto_bgl;
            usage->entries = wes;
        }
        std::vector<uint8_t> tex_w(wes.size(), 0);
        for (size_t i = 0; i < wes.size(); ++i) tex_w[i] = meta.bindings[i].kind == WgslBindingKind::StorageTexture ? 1 : 0;
        register_bg_info(group, auto_bgl, wes, [&](size_t i, BgBufInfo& bi) {
            bi.writable = meta.bindings[i].kind == WgslBindingKind::Storage;
            return true;
        }, tex_w);
    }
    if (live && !twinned) {
        if (remap_cache.size() >= 8192) remap_cache.clear();
        remap_cache[key] = RemapCacheEntry{remap_invalid ? nullptr : group, remap_invalid ? nullptr : usage,
                                           remap_invalid, desc.get(), meta.gen};
    }
    if (remap_invalid) {
        ++stats.invalid_bind_groups;
        out.status = RemapResult::Status::Invalid;
    } else if (group) {
        out.status = RemapResult::Status::Ok;
        out.group = group;
        out.usage = usage;
    }
    return out;
}

}  // namespace playgta6::gpu::native_exec
