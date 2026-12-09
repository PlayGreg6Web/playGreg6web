// NativeExecutor::Impl translation unit: native_exec_layouts.cpp
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

// _buildReflectedPipelineLayout: false + !*error for no reflection record at all (the pipeline
// stays on layout:'auto'); false + *error when the loader's merge or Dawn rejects it (the
// worker's op error, the pipeline is not created).
bool NativeExecutor::Impl::build_reflected_layout(const std::vector<const reflect::StageRecord*>& refls, ReflectedLayout* out, bool* error) {
    *error = false;
    if (refls.empty()) return false;
    reflect::LayoutBuildResult r = reflect::build_bind_group_layout_descriptors(refls);
    if (!r.ok) {
        ++stats.reflection_layout_errors;
        if (r.conflict) ++stats.reflection_binding_conflicts;
        stats.last_reflection_error = r.error;
        ++stats.op_errors;
        *error = true;
        return false;
    }
    ReflectedLayout l;
    for (auto& g : r.groups) {
        wgpu::BindGroupLayout bgl;
        if (!make_bgl_from_entries(g, &bgl)) {
            ++stats.op_errors;
            *error = true;
            return false;
        }
        l.bgls.push_back(std::move(bgl));
    }
    wgpu::PipelineLayoutDescriptor pd{};
    pd.bindGroupLayoutCount = l.bgls.size();
    pd.bindGroupLayouts = l.bgls.data();
    l.pipeline_layout = make_pl(pd);
    l.groups = std::move(r.groups);
    *out = std::move(l);
    return true;
}

// The label of a layout the executor builds itself, naming the path that built it: Dawn quotes labels
// in its validation messages ("bind group layout ... does not match"), and device_error_kinds folds
// digits, so the group index is a letter (group 0 = "ga").
std::string NativeExecutor::Impl::path_label(const char* path, int group) {
    return std::string(path) + "-g" + static_cast<char>('a' + group);
}

// A bind group layout of WGSL bindings (a fitted group): buffers without a minimum size (checked
// at the draw against the shader, like the title's own entries), the rest as the remap synthesizes.
wgpu::BindGroupLayout NativeExecutor::Impl::wgsl_bgl(const std::vector<FitBinding>& fb, const std::string& label) {
    std::vector<wgpu::BindGroupLayoutEntry> wes(fb.size());
    for (size_t i = 0; i < fb.size(); ++i) {
        const SynthLayoutEntry se = synth_layout_entry(fb[i].b);
        wgpu::BindGroupLayoutEntry& w = wes[i];
        w.binding = se.binding;
        w.visibility = static_cast<wgpu::ShaderStage>(fb[i].visibility);
        if (se.kind == 0) {
            w.buffer.type = se.subtype == 0   ? wgpu::BufferBindingType::Uniform
                            : se.subtype == 1 ? wgpu::BufferBindingType::Storage
                                              : wgpu::BufferBindingType::ReadOnlyStorage;
        } else if (se.kind == 1) {
            w.sampler.type = se.subtype == 2 ? wgpu::SamplerBindingType::Comparison : wgpu::SamplerBindingType::Filtering;
        } else if (se.kind == 2) {
            static const wgpu::TextureSampleType kS[5] = {
                wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
            w.texture.sampleType = kS[se.subtype < 5 ? se.subtype : 0];
            if (se.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
                w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
            w.texture.viewDimension = wgpu_view_dim(se.view_dim);
            w.texture.multisampled = se.multisampled;
        } else {
            const StorageResolution sr = resolve_storage_format(se.storage_format, features);
            const uint8_t f = sr.supported && sr.storage_format ? sr.storage_format : 22;
            w.storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
            w.storageTexture.format = wgpu_format(f);
            w.storageTexture.viewDimension = wgpu_view_dim(se.view_dim == 4 || se.view_dim == 5 ? 3 : se.view_dim);
        }
    }
    wgpu::BindGroupLayoutDescriptor d{};
    d.label = {label.data(), label.size()};
    d.entryCount = wes.size();
    d.entries = wes.data();
    return make_bgl(d);
}

// A bind group of dummy resources for a fitted group the stream does not bind.
wgpu::BindGroup NativeExecutor::Impl::fit_dummy_group(const wgpu::BindGroupLayout& bgl, const std::vector<FitBinding>& fb) {
    const uint64_t owner = (1ull << 63) | ++fit_dummy_owner;  // distinct storage-texture dummies
    std::vector<wgpu::BindGroupEntry> wes(fb.size());
    for (size_t i = 0; i < fb.size(); ++i) {
        const SynthLayoutEntry se = synth_layout_entry(fb[i].b);
        LayoutEntry le;
        le.binding = se.binding;
        le.kind = se.kind;
        le.subtype = se.subtype;
        le.view_dim = se.kind == 3 && (se.view_dim == 4 || se.view_dim == 5) ? 3 : se.view_dim;
        le.storage_format = se.storage_format;
        le.multisampled = se.multisampled;
        le.min_binding_size = 65536;  // the largest uniform binding a WGSL struct can ask for by default
        const Dummy dm = dummy_resource(le, owner);
        wes[i].binding = se.binding;
        wes[i].buffer = dm.buffer;
        wes[i].sampler = dm.sampler;
        wes[i].textureView = dm.view;
        wes[i].size = wgpu::kWholeSize;
    }
    wgpu::BindGroupDescriptor bd{};
    bd.label = {"pg-fit-dummy", WGPU_STRLEN};
    bd.layout = bgl;
    bd.entryCount = wes.size();
    bd.entries = wes.data();
    return device.CreateBindGroup(&bd);
}

// Diagnosis only (layout_limit_model.h): Dawn's "exceeds the per-stage limit" errors name no shader, so
// a pipeline whose title layout, or whose WGSL alone (what layout:'auto' needs), has more bindings in a
// stage than the device allows is recorded under its shader hashes for the boot report. Nothing here
// changes what is created.
void NativeExecutor::Impl::note_layout_fit(bool compute, const ShaderEntry& first, const ShaderEntry* fragment, const PlEntry* pl,
                         const std::vector<FitStage>& stages) {
    auto hash_of = [](const ShaderEntry& e) { return e.hash ? e.hash : e.reflect_hash; };
    const std::array<uint64_t, 2> hashes{hash_of(first), fragment ? hash_of(*fragment) : 0};
    const uint32_t mask = compute ? 4u : fragment ? 3u : 1u;
    size_t over = 0;
    if (pl) {
        layout_limits::StageCounts lc;
        for (const auto& g : pl->entry_groups)
            for (const LayoutEntry& le : g) lc.add({le.visibility, le.kind, le.subtype});
        over += layout_over_limit.note(compute, hashes, mask, lc, stage_limits, layout_limits::OverLimitRow::Source::Layout);
    }
    size_t ng = 0;
    for (const FitStage& st : stages)
        if (st.groups) ng = std::max(ng, st.groups->size());
    layout_limits::StageCounts wc;
    for (size_t g = 0; g < ng; ++g)
        for (const FitBinding& f : merge_fit_group(stages, g)) wc.add(limit_entry_of(f));
    over += layout_over_limit.note(compute, hashes, mask, wc, stage_limits, layout_limits::OverLimitRow::Source::Wgsl);
    if (over) ++stats.layout_over_limit_pipelines;
}

// The title's explicit layout fitted to the pipeline's WGSL (layout_model.h): null when the layout
// serves the WGSL as it is (or is a manifest layout, or would stay over the limits). A group 0 that
// the remap binds (`meta.remap`, or the title's layout is over a per-stage limit: the remap then
// binds only what the WGSL references) is built from the WGSL and handed to the remap in
// `meta.reflected_bgl0`; groups above 0 that the title's layout lacks are built from the WGSL and
// get dummy bind groups (`dummies`) for passes that do not bind them.
wgpu::PipelineLayout NativeExecutor::Impl::fit_pipeline_layout(const PlEntry& pl, const std::vector<FitStage>& stages, AutoLayoutMeta& meta,
                                             const std::vector<WgslBinding>& group0, FitDummies* dummies) {
    if (pl.fit_groups.empty()) return {};
    size_t ng = 0;
    for (const FitStage& st : stages)
        if (st.groups) ng = std::max(ng, st.groups->size());
    std::vector<std::vector<FitBinding>> wg(ng);
    for (size_t g = 0; g < ng; ++g) wg[g] = merge_fit_group(stages, g);
    auto limits_of = [](const std::vector<LayoutEntry>& es, std::vector<LimitEntry>* out) {
        for (const LayoutEntry& le : es) out->push_back({le.visibility, le.kind, le.subtype});
    };
    std::vector<LimitEntry> title_entries;
    for (const auto& eg : pl.entry_groups) limits_of(eg, &title_entries);
    const bool over = !stage_limit_excess(title_entries, stage_limits).empty();
    bool upper = false;
    for (size_t g = 1; g < ng; ++g) upper = upper || !wg[g].empty();
    const bool remap0 = meta.remap || over;
    std::vector<FitSource> src = fit_layout_groups(pl.fit_groups, wg, remap0);
    if (!layout_needs_fit(src, pl.fit_groups.size(), over) && !(meta.remap && upper)) return {};
    std::vector<LimitEntry> fitted;
    for (size_t g = 0; g < src.size(); ++g) {
        if (src[g] == FitSource::Explicit) limits_of(pl.entry_groups[g], &fitted);
        else if (src[g] == FitSource::Wgsl)
            for (const FitBinding& f : wg[g]) fitted.push_back(limit_entry_of(f));
    }
    uint8_t force = 0;
    if (!stage_limit_excess(fitted, stage_limits).empty()) {
        std::vector<FitSource> padded = src;
        force = replace_unused_groups(&padded, wg);
        fitted.clear();
        for (size_t g = 0; g < padded.size(); ++g) {
            if (padded[g] == FitSource::Explicit) limits_of(pl.entry_groups[g], &fitted);
            else if (padded[g] == FitSource::Wgsl)
                for (const FitBinding& f : wg[g]) fitted.push_back(limit_entry_of(f));
        }
        const std::string excess = stage_limit_excess(fitted, stage_limits);
        if (!force || !excess.empty()) {
            if (++stats.layout_fit_still_over <= 8)
                std::fprintf(stderr, "[native_exec] layout fit: the WGSL alone is over a per-stage limit: %s\n",
                             excess.c_str());
            return {};
        }
        src = std::move(padded);
        for (uint32_t g = 0; g < kFitMaxGroups; ++g)
            if (force & (1u << g)) ++stats.layout_fit_unused_groups;
    }
    // A title group kept as it is must be a valid layout, else the fitted layout is an error object too.
    for (size_t g = 0; g < src.size() && g < 32; ++g)
        if (src[g] == FitSource::Explicit && (pl.invalid_groups >> g & 1u)) return {};
    std::vector<wgpu::BindGroupLayout> bgls(src.size());
    FitDummies fd;
    // Over the limits with a group 0 that matches the WGSL: the title's own entries for the bindings
    // the WGSL references, visible to the stages that reference them (dynamic offsets fold into the
    // remap's static ones).
    const bool by_binding = remap0 && !meta.remap && !wg.empty() && !wg[0].empty() && !pl.entry_groups.empty();
    std::vector<LayoutEntry> bb;
    if (by_binding) {
        for (const FitBinding& f : wg[0])
            for (const LayoutEntry& le : pl.entry_groups[0])
                if (le.binding == f.b.binding) {
                    LayoutEntry x = le;
                    x.visibility = f.visibility;
                    x.dynamic = false;
                    // The title's storage entry for a WGSL read-only binding: Dawn wants the WGSL's access.
                    if (x.kind == 0)
                        x.subtype = f.b.kind == WgslBindingKind::Uniform ? 0 : f.b.kind == WgslBindingKind::Storage ? 1 : 2;
                    bb.push_back(x);
                }
        std::vector<wgpu::BindGroupLayoutEntry> wes(bb.size());
        for (size_t i = 0; i < bb.size(); ++i) to_wgpu_layout_entry(bb[i], &wes[i]);
        wgpu::BindGroupLayoutDescriptor d{};
        d.label = {"pg-fit-bybinding", WGPU_STRLEN};
        d.entryCount = wes.size();
        d.entries = wes.data();
        bgls[0] = make_bgl(d);
    }
    for (size_t g = 0; g < src.size(); ++g) {
        if (src[g] == FitSource::Explicit) {
            bgls[g] = pl.bgls[g];
            continue;
        }
        if (g == 0 && by_binding) continue;
        const std::vector<FitBinding> none;
        const std::vector<FitBinding>& fb = src[g] == FitSource::Wgsl ? wg[g] : none;
        bgls[g] = fb.empty() ? empty_bgl() : wgsl_bgl(fb, path_label("pg-fit-wgsl", static_cast<int>(g)));
        if (g > 0 && src[g] == FitSource::Wgsl) ++stats.layout_fit_wgsl_groups;
        // Group 0 with bindings is the remap's; everything else the stream does not bind gets dummies.
        if (g == 0 && !fb.empty()) continue;
        fd.mask |= static_cast<uint8_t>(1u << g);
        fd.groups[g] = fit_dummy_group(bgls[g], fb);
    }
    wgpu::PipelineLayoutDescriptor pd{};
    pd.label = {"pg-fit", WGPU_STRLEN};
    pd.bindGroupLayoutCount = bgls.size();
    pd.bindGroupLayouts = bgls.data();
    wgpu::PipelineLayout fitted_pl = make_pl(pd);
    if (remap0) {
        if (!meta.remap) {
            meta.remap = true;
            meta.bindings = group0;
            meta.by_binding = by_binding;
            meta.by_binding_entries = std::move(bb);
        }
        meta.reflected_bgl0 = bgls[0];
    }
    if (over) ++stats.layout_fit_over_limits;
    ++stats.layout_fit_pipelines;
    fd.force = force;
    *dummies = std::move(fd);
    return fitted_pl;
}

// v2 remap pipelines: an explicit layout from the stages' reflection instead of layout:'auto', so
// nothing has to wait for the compiled pipeline to get its group 0 layout. Null (stay on 'auto',
// budgeted wait later) unless every stage has a record and its group 0 binds exactly the WGSL's
// bindings.
wgpu::PipelineLayout NativeExecutor::Impl::reflected_remap_layout(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls,
                                                size_t stage_count) {
    if (refls.size() != stage_count) return {};
    reflect::LayoutBuildResult r = reflect::build_bind_group_layout_descriptors(refls);
    if (!r.ok || r.groups.empty()) return {};
    std::vector<uint32_t> nums;
    for (const auto& e : r.groups[0]) nums.push_back(e.binding);
    if (!remap_bindings_match(nums, meta.bindings)) return {};
    // Over a per-stage limit: every bind group built against this group 0 would be an error too. The
    // pipeline stays on 'auto' and the remap marks group 0 invalid (nothing is created against it).
    if (const std::string excess = reflected_limit_excess(r.groups, stage_limits); !excess.empty()) {
        meta.reflected_over_limits = true;
        if (++stats.remap_layouts_over_limits <= 8)
            std::fprintf(stderr, "[native_exec] remap layout from reflection is over a per-stage limit: %s\n",
                         excess.c_str());
        return {};
    }
    for (auto& e : r.groups[0])
        if (e.kind == reflect::LayoutEntryDesc::Kind::Texture)
            e.sample_type = wgsl_texture_sample_code(meta.bindings, e.binding, e.sample_type);
    std::vector<wgpu::BindGroupLayout> bgls;
    for (auto& g : r.groups) {
        wgpu::BindGroupLayout bgl;
        if (!make_bgl_from_entries(g, &bgl, path_label("pg-refl", static_cast<int>(bgls.size())))) return {};
        bgls.push_back(std::move(bgl));
    }
    wgpu::PipelineLayoutDescriptor pd{};
    pd.label = {"pg-refl", WGPU_STRLEN};
    pd.bindGroupLayoutCount = bgls.size();
    pd.bindGroupLayouts = bgls.data();
    wgpu::PipelineLayout pl = make_pl(pd);
    meta.reflected_bgl0 = bgls[0];
    ++stats.remap_reflected_layouts;
    return pl;
}

// meta.min_sizes: each remapped WGSL binding's minimum size, the largest any stage's reflection gives
// that group 0 binding (what Dawn derives from the WGSL for layout:'auto').
void NativeExecutor::Impl::fill_remap_min_sizes(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls) {
    meta.min_sizes.assign(meta.bindings.size(), 0);
    for (const reflect::StageRecord* r : refls) {
        if (!r || r->group_layouts.empty()) continue;
        for (const reflect::LayoutEntryDesc& le : r->group_layouts[0]) {
            if (le.kind != reflect::LayoutEntryDesc::Kind::Buffer || !le.min_binding_size) continue;
            for (size_t i = 0; i < meta.bindings.size(); ++i)
                if (meta.bindings[i].binding == le.binding)
                    meta.min_sizes[i] = std::max(meta.min_sizes[i], le.min_binding_size);
        }
    }
}

// A by-binding group 0's layout keeps the title's entries: its buffers' minBindingSize counts too.
void NativeExecutor::Impl::fill_by_binding_min_sizes(AutoLayoutMeta& meta) {
    if (!meta.by_binding) return;
    std::vector<std::pair<uint32_t, uint64_t>> mins;
    for (const LayoutEntry& le : meta.by_binding_entries)
        if (le.kind == 0 && le.min_binding_size) mins.emplace_back(le.binding, le.min_binding_size);
    raise_remap_min_sizes(meta.bindings, mins, &meta.min_sizes);
}

wgpu::BindGroupLayout NativeExecutor::Impl::empty_bgl() {
    if (!empty_layout) {
        wgpu::BindGroupLayoutDescriptor d{};
        d.label = {"pg-empty", WGPU_STRLEN};
        empty_layout = make_bgl(d);
    }
    return empty_layout;
}

// The layout object a manifest id resolves to (one per id, shared by every reference).
bool NativeExecutor::Impl::manifest_bgl(const std::string& hex, const std::vector<reflect::LayoutEntryDesc>& entries, wgpu::BindGroupLayout* out) {
    auto it = manifest_bgls.find(hex);
    if (it != manifest_bgls.end()) {
        *out = it->second;
        return true;
    }
    if (!make_bgl_from_entries(entries, out)) return false;
    manifest_bgls[hex] = *out;
    return true;
}

// decodeBindGroupLayoutEntry -> the WebGPU entry (create_bind_group_layout, fitted group 0).
void NativeExecutor::Impl::to_wgpu_layout_entry(const LayoutEntry& le, wgpu::BindGroupLayoutEntry* out) {
    wgpu::BindGroupLayoutEntry& w = *out;
    w.binding = le.binding;
    w.visibility = static_cast<wgpu::ShaderStage>(le.visibility);
    if (le.kind == 0) {
        w.buffer.type = le.subtype == 0   ? wgpu::BufferBindingType::Uniform
                        : le.subtype == 1 ? wgpu::BufferBindingType::Storage
                                          : wgpu::BufferBindingType::ReadOnlyStorage;
        w.buffer.hasDynamicOffset = le.dynamic;
        w.buffer.minBindingSize = le.min_binding_size;
    } else if (le.kind == 1) {
        w.sampler.type = le.subtype == 0   ? wgpu::SamplerBindingType::Filtering
                         : le.subtype == 1 ? wgpu::SamplerBindingType::NonFiltering
                                           : wgpu::SamplerBindingType::Comparison;
    } else if (le.kind == 2) {
        static const wgpu::TextureSampleType kS[5] = {
            wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
            wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
        w.texture.sampleType = kS[le.subtype];
        // 'float' + multisampled is invalid in WebGPU (a Texture2DMS<float4> SRV): non-filterable
        if (le.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
            w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        w.texture.viewDimension = wgpu_view_dim(le.view_dim);
        w.texture.multisampled = le.multisampled;
    } else {
        w.storageTexture.access = le.subtype == 0   ? wgpu::StorageTextureAccess::WriteOnly
                                  : le.subtype == 1 ? wgpu::StorageTextureAccess::ReadOnly
                                                    : wgpu::StorageTextureAccess::ReadWrite;
        w.storageTexture.format = wgpu_format(le.storage_format);
        w.storageTexture.viewDimension = wgpu_view_dim(le.view_dim);
    }
}

bool NativeExecutor::Impl::create_bind_group_layout(const Packet& p) {
    if (p.payload_bytes < sizeof(GpuCreateBindGroupLayoutPayload)) return false;
    const auto h = read_payload<GpuCreateBindGroupLayoutPayload>(p);
    replay_forget_id(h.id);  // re-creating an id replaces its object
    if (h.flags & GpuLayoutFlags::ManifestReference) {
        // `resolveManifestLayout('bindGroupLayout', contentId)`: the loaded layout-manifest.json's
        // bind_group_layouts[contentId] (nothing loaded: unavailable, as in the replay page).
        const auto* entries = reflection.manifest_bind_group_layout(h.content_id);
        if (!entries) {
            ++stats.manifest_layouts_unavailable;
            return fail("manifest bind group layout unavailable");
        }
        wgpu::BindGroupLayout layout;
        if (!manifest_bgl(reflect::format_hash(h.content_id), *entries, &layout))
            return fail("manifest bind group layout unavailable");
        BglEntry b;
        b.layout = layout;
        b.entries_known = false;  // `entries: null`
        b.cached = true;
        for (const reflect::LayoutEntryDesc& d : *entries) {
            if (d.kind != reflect::LayoutEntryDesc::Kind::Buffer) continue;
            LayoutEntry me;
            me.binding = d.binding;
            me.kind = 0;
            me.subtype = d.buffer_type;
            me.dynamic = d.has_dynamic_offset;
            me.min_binding_size = d.min_binding_size;
            b.manifest_buffers.push_back(me);
        }
        bgls[h.id] = std::move(b);
        ++stats.bind_group_layouts;
        ++stats.manifest_layouts_resolved;
        return true;
    }
    if (uint64_t{24} + uint64_t{h.entry_count} * 24 > p.payload_bytes) return false;
    std::vector<LayoutEntry> entries;
    std::vector<bool> seen_dummy;
    for (uint32_t i = 0; i < h.entry_count; ++i) {
        const auto e = read_payload<GpuBindGroupLayoutEntry>(p, 24 + size_t{i} * 24);
        LayoutEntry le;
        le.binding = e.binding;
        le.visibility = e.visibility & 0x7;
        le.kind = e.type;
        le.subtype = e.binding_type;
        le.dynamic = (e.flags & 0x1) != 0;
        le.multisampled = (e.flags & 0x2) != 0;
        le.view_dim = e.view_dimension != 0 ? e.view_dimension : 2;
        le.storage_format = e.storage_format;
        le.min_binding_size = e.min_binding_size;
        if (le.kind == 0) {
            if (le.subtype > 2) return false;
            if (le.subtype == 1 && (le.visibility & 0x1)) le.visibility &= ~0x1u;
        } else if (le.kind == 1) {
            if (le.subtype > 2) return false;
        } else if (le.kind == 2) {
            if (le.subtype > 4 || le.view_dim > 6) return false;
        } else if (le.kind == 3) {
            if (le.subtype > 2 || !format_valid(le.storage_format) || le.view_dim > 6) return false;
            if ((le.subtype == 0 || le.subtype == 2) && (le.visibility & 0x1)) le.visibility &= ~0x1u;
        } else {
            return false;
        }
        for (const LayoutEntry& prev : entries)
            if (prev.binding == le.binding) return fail("bind group layout: duplicate binding");
        if (le.kind == 3) {
            const StorageResolution sr = resolve_storage_format(le.storage_format, features);
            le.storage_format = sr.supported && sr.storage_format ? sr.storage_format : 22;
            if (le.view_dim == 4 || le.view_dim == 5) le.view_dim = 3;
        }
        entries.push_back(le);
    }
    bool over_limits = false;
    {
        std::vector<LimitEntry> le;
        le.reserve(entries.size());
        for (const LayoutEntry& x : entries) le.push_back({x.visibility, x.kind, x.subtype});
        over_limits = !stage_limit_excess(le, stage_limits).empty();
    }
    wgpu::BindGroupLayout layout;
    bool layout_valid = true;
    const uint64_t content = h.content_id;
    if (over_limits) {
        layout_valid = false;
        layout = nullptr;
        ++stats.over_limit_bind_group_layouts;
    } else {
        auto cit = content ? layouts_by_content.find(content) : layouts_by_content.end();
        if (cit != layouts_by_content.end()) {
            layout = cit->second;
        } else {
            std::vector<wgpu::BindGroupLayoutEntry> wes(entries.size());
            for (size_t i = 0; i < entries.size(); ++i) to_wgpu_layout_entry(entries[i], &wes[i]);
            wgpu::BindGroupLayoutDescriptor d{};
            d.label = {"t-bgl", WGPU_STRLEN};  // the title's (path_label names the executor's own)
            d.entryCount = wes.size();
            d.entries = wes.data();
            layout_valid = created_valid([&] { layout = make_bgl(d); });
            if (content && layout_valid) layouts_by_content[content] = layout;  // an invalid one is never reused
        }
    }
    BglEntry b;
    b.layout = layout;
    b.over_limits = over_limits;
    b.invalid = !layout_valid || b.over_limits;
    b.cached = content && layout_valid;
    if (b.invalid) ++stats.invalid_bind_group_layouts;
    b.entries = std::move(entries);
    bgls[h.id] = std::move(b);
    ++stats.bind_group_layouts;
    return true;
}

bool NativeExecutor::Impl::create_pipeline_layout(const Packet& p) {
    if (p.payload_bytes < sizeof(GpuCreatePipelineLayoutPayload)) return false;
    const auto h = read_payload<GpuCreatePipelineLayoutPayload>(p);
    replay_forget_id(h.id);
    if (h.flags & GpuLayoutFlags::ManifestReference) {
        // `resolveManifestLayout('pipelineLayout', contentId)`: pipeline_layouts[contentId] of the
        // loaded manifest; its meta is the worker's default (no group 0 entries).
        const auto* ids = reflection.manifest_pipeline_layout(h.content_id);
        if (!ids) {
            ++stats.manifest_layouts_unavailable;
            return fail("manifest pipeline layout unavailable");
        }
        std::vector<wgpu::BindGroupLayout> layouts;
        for (const std::string& hex : *ids) {
            wgpu::BindGroupLayout l;
            const auto* entries = reflection.manifest_bind_group_layout_hex(hex);
            if (!entries || !manifest_bgl(hex, *entries, &l)) return fail("manifest pipeline layout unavailable");
            layouts.push_back(l);
        }
        wgpu::PipelineLayoutDescriptor d{};
        d.bindGroupLayoutCount = layouts.size();
        d.bindGroupLayouts = layouts.data();
        PlEntry e;
        e.layout = make_pl(d);
        pipeline_layouts[h.id] = std::move(e);
        ++stats.pipeline_layouts;
        ++stats.manifest_layouts_resolved;
        return true;
    }
    if (uint64_t{24} + uint64_t{h.bind_group_layout_count} * 4 > p.payload_bytes) return false;
    std::vector<wgpu::BindGroupLayout> layouts;
    std::vector<FitExplicitGroup> fit_groups;
    std::vector<std::vector<LayoutEntry>> entry_groups;
    const BglEntry* group0 = nullptr;
    uint32_t invalid_groups = 0;
    for (uint32_t g = 0; g < h.bind_group_layout_count; ++g) {
        const uint32_t bgl_id = read_payload<uint32_t>(p, 24 + size_t{g} * 4);
        const BglEntry* rec = nullptr;
        if (bgl_id != 0) {
            auto it = bgls.find(bgl_id);
            if (it == bgls.end()) return fail("pipeline layout: unknown bind group layout " + std::to_string(bgl_id));
            rec = &it->second;
        }
        if (rec && rec->invalid && g < 32) invalid_groups |= 1u << g;
        if (g == 0) group0 = rec;
        layouts.push_back(rec ? rec->layout : empty_bgl());
        FitExplicitGroup fg;
        std::vector<LayoutEntry> eg;
        if (!rec || rec->entries_known) {
            fg.entries.emplace();
            if (rec) {
                for (const LayoutEntry& le : rec->entries)
                    fg.entries->push_back(
                        {le.binding, le.kind, le.subtype,
                         le.kind == 3 ? (le.storage_format ? le.storage_format : uint8_t{22}) : uint8_t{0}});
                eg = rec->entries;
            }
        }
        fit_groups.push_back(std::move(fg));
        entry_groups.push_back(std::move(eg));
    }
    bool combined_over_limits = false;
    if (!invalid_groups) {
        std::vector<LimitEntry> all_le;
        for (const auto& eg : entry_groups) {
            for (const LayoutEntry& x : eg) all_le.push_back({x.visibility, x.kind, x.subtype});
        }
        combined_over_limits = !stage_limit_excess(all_le, stage_limits).empty();
    }
    wgpu::PipelineLayoutDescriptor d{};
    d.label = {"t-pl", WGPU_STRLEN};
    d.bindGroupLayoutCount = layouts.size();
    d.bindGroupLayouts = layouts.data();
    PlEntry e;
    // An invalid group layout (or combined groups over per-stage limits) makes the pipeline layout
    // invalid: it is not created (the fit may still build a valid layout from the WGSL for a
    // pipeline, fit_pipeline_layout).
    e.invalid_groups = invalid_groups;
    if (invalid_groups || combined_over_limits || !created_valid([&] { e.layout = make_pl(d); })) {
        e.invalid = true;
        e.layout = nullptr;
        ++stats.invalid_pipeline_layouts;
    }
    e.bgls = layouts;
    e.fit_groups = std::move(fit_groups);
    e.entry_groups = std::move(entry_groups);
    e.group0_has_entries = group0 && (!group0->entries_known || !group0->entries.empty());
    if (group0 && group0->entries_known) {
        std::vector<Group0LayoutEntry> g0;
        for (const LayoutEntry& le : group0->entries)
            g0.push_back({le.binding, le.kind, le.subtype,
                          le.kind == 3 ? (le.storage_format ? le.storage_format : uint8_t{22}) : uint8_t{0}});
        e.group0_entries = std::move(g0);
    }
    pipeline_layouts[h.id] = std::move(e);
    ++stats.pipeline_layouts;
    return true;
}

}  // namespace playgta6::gpu::native_exec
