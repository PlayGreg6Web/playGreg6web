// NativeExecutor::Impl translation unit: native_exec_bind_flush.cpp
#include "gpu/native_exec/native_executor_encoder.h"
#include "gpu/native_exec/alias_scratch_content_cache.h"

namespace playgta6::gpu::native_exec {

// Before a draw / dispatch: the fitted groups the pass has not bound get their dummies.
// Every draw / dispatch: a group a padded pipeline bound over the stream's own is restored first
// (unless this pipeline pads it too).
void NativeExecutor::Impl::bind_fit_dummies(Encoder& e, const FitDummies& fd) {
    if (!e.rpass && !e.cpass) return;
    for (uint32_t g = 1; g < kFitMaxGroups && e.overridden; ++g) {
        const uint8_t bit = static_cast<uint8_t>(1u << g);
        if (!(e.overridden & bit) || (fd.force & bit)) continue;
        e.overridden &= static_cast<uint8_t>(~bit);
        const auto& sg = e.stream_groups[g];
        if (!sg.group) continue;
        e.bind(g, sg.group, sg.offsets, sg.usage);
        ++stats.layout_fit_restores;
    }
    if (!fd.mask) return;
    for (uint32_t g = 0; g < kFitMaxGroups; ++g) {
        const uint8_t bit = static_cast<uint8_t>(1u << g);
        const bool force = (fd.force & bit) != 0;
        if (!(fd.mask & bit) || !fd.groups[g]) continue;
        if (!force && (e.bound_groups & bit)) continue;
        if (force && (e.overridden & bit)) continue;  // still bound from the previous draw
        if (stats.v1_bind_groups > 0) alias_scratch_contents_for(this).mark_tracked_bg(fd.groups[g].Get());
        e.bind(g, fd.groups[g], {}, nullptr);
        e.bound_groups |= bit;
        if (force) e.overridden |= bit;
        ++stats.layout_fit_dummy_binds;
    }
}

// SetBindGroup on the compute pass, remembering what the stream bound.
void NativeExecutor::Impl::cset(Encoder& e, uint32_t g, const wgpu::BindGroup& bg, const uint32_t* offs, size_t n) {
    e.set_compute_bind_group(g, bg, n, offs);
    if (g < e.cbound.size()) {
        e.cbound[g].group = bg;
        e.cbound[g].offsets.assign(offs, offs + n);
        e.alias_replaced &= static_cast<uint8_t>(~(1u << g));
    }
}

wgpu::Buffer NativeExecutor::Impl::alias_scratch_buffer(uint64_t size) {
    const auto& sc = alias_scratch_contents_for(this);
    return alias_scratch_pool.acquire_prefer_uncached(
        size, frame_count, [&](const wgpu::Buffer& b) { return sc.is_live_global(b.Get()); },
        [&](uint64_t bucket_bytes) {
            wgpu::BufferDescriptor bd{};
            bd.size = bucket_bytes;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            return device.CreateBuffer(&bd);
        });
}

// Post-submit idle / soft-budget trim for storage-alias scratch buffers (alias_scratch_model.h)
// and idle alias twin textures (`alias_tex_pool`). Must only run after `queue.Submit` when no
// unsubmitted command encoder can reference a scratch buffer or twin texture.
void NativeExecutor::Impl::trim_alias_scratch(bool include_tex_pool) {
    alias_scratch_pool.end_dispatch();
    const uint64_t live_before = alias_scratch_pool.live_bytes();
    const uint64_t urgent_threshold = std::max(options.alias_scratch_soft_budget_bytes, kAliasScratchUrgentBytes);
    uint64_t pressure_bytes = 0;
    bool pressure_queried = false;
    auto ensure_pressure_bytes = [&]() -> uint64_t {
        if (pressure_queried) return pressure_bytes;
        pressure_queried = true;
        if (device && !lost) {
            pressure_bytes = dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory;
        }
        if (pressure_bytes < kAliasScratchVramPressureBytes) {
            playgta6::os::GpuMemoryUsage g{};
            if (playgta6::os::gpu_memory_usage(&g) && g.local_usage > pressure_bytes) {
                pressure_bytes = g.local_usage;
            }
        }
        return pressure_bytes;
    };
    uint64_t alloc_bytes = 0;
    if (live_before > options.alias_scratch_soft_budget_bytes && live_before <= urgent_threshold) {
        alloc_bytes = ensure_pressure_bytes();
    }
    const AliasScratchPolicy policy = alias_scratch_effective_policy(
        live_before, options.alias_scratch_soft_budget_bytes, options.alias_scratch_idle_frames, alloc_bytes);
    AliasScratchContentCache& sc_cache = alias_scratch_contents_for(this);
    const size_t evicted = alias_scratch_pool.trim_idle_prefer_uncached(
        frame_count, policy, [&](const wgpu::Buffer& b) { return sc_cache.is_live_global(b.Get()); },
        [&](wgpu::Buffer& buf) { if (buf) { sc_cache.erase(buf.Get()); buf.Destroy(); } });
    uint64_t buf_freed = 0;
    if (evicted > 0) {
        alias_kernel_groups.clear();
        const uint64_t live_after = alias_scratch_pool.live_bytes();
        buf_freed = live_before > live_after ? (live_before - live_after) : 0;
    }
    uint64_t tex_freed = 0;
    if (include_tex_pool && !alias_tex_pool.empty()) {
        const bool vram_pressure = ensure_pressure_bytes() >= kAliasScratchVramPressureBytes;
        const uint64_t normal_idle =
            std::max<uint64_t>(options.alias_scratch_idle_frames, kAliasScratchPressureMinIdleFrames);
        const uint64_t tex_idle_limit = vram_pressure ? kAliasScratchPressureMinIdleFrames : normal_idle;
        for (auto it = alias_tex_pool.begin(); it != alias_tex_pool.end();) {
            auto& entries = it->second;
            for (size_t i = 0; i < entries.size();) {
                const uint64_t last = entries[i].last_used_frame;
                const uint64_t age = frame_count >= last ? (frame_count - last) : 0;
                if (age >= tex_idle_limit) {
                    tex_freed += entries[i].bytes;
                    if (entries[i].tex) entries[i].tex.Destroy();
                    if (i + 1 < entries.size()) entries[i] = std::move(entries.back());
                    entries.pop_back();
                } else {
                    ++i;
                }
            }
            if (entries.empty()) {
                alias_tex_used.erase(it->first);
                it = alias_tex_pool.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& kv : alias_tex_used) kv.second = 0;
    }
    if (buf_freed + tex_freed >= kAliasScratchTrimDawnMinFreedBytes) {
        // Mid-frame submits only force a synchronous GPU queue drain under VRAM pressure.
        const bool urgent_trim = include_tex_pool || ensure_pressure_bytes() >= kAliasScratchVramPressureBytes;
        maybe_trim_dawn_slack(urgent_trim, urgent_trim);
    }
}

// Safe post-submit mid-frame reclaim for storage-alias scratch buffers: only called right after
// all recorded command buffers have been submitted (no open pass, no unsubmitted commands, no
// active dispatch borrow/merge/snapshot state). Sheds burst allocations (> soft_budget_bytes,
// e.g. 192 MiB) immediately after mid-frame submits instead of holding them until Present (#2419, #663).
void NativeExecutor::Impl::maybe_trim_alias_scratch_midframe() {
    if (!device || lost) return;
    if (!should_trim_alias_scratch_midframe(alias_scratch_pool.live_bytes(),
                                            options.alias_scratch_soft_budget_bytes,
                                            alias_scratch_pool.borrowed_buckets(),
                                            alias_merges.size() + alias_tex_merges.size(),
                                            alias_snaps.size())) {
        return;
    }
    // Avoid thrashing active working-set scratch buffers (<= 256 MiB) mid-frame across spill/split
    // submits when VRAM is not under pressure; present() still trims everything at frame end.
    constexpr uint64_t kMidframeTrimForceBytes = uint64_t{256} << 20;
    if (alias_scratch_pool.live_bytes() <= kMidframeTrimForceBytes) {
        const uint64_t alloc = dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory;
        if (alloc < kAliasScratchVramPressureBytes) return;
    }
    trim_alias_scratch(/*include_tex_pool=*/false);
}

bool NativeExecutor::Impl::alias_fmt_depth(wgpu::TextureFormat f) {
    return f == wgpu::TextureFormat::Stencil8 || f == wgpu::TextureFormat::Depth16Unorm ||
           f == wgpu::TextureFormat::Depth24Plus || f == wgpu::TextureFormat::Depth24PlusStencil8 ||
           f == wgpu::TextureFormat::Depth32Float || f == wgpu::TextureFormat::Depth32FloatStencil8;
}

bool NativeExecutor::Impl::alias_fmt_compressed(wgpu::TextureFormat f) {
    return f >= wgpu::TextureFormat::BC1RGBAUnorm && f <= wgpu::TextureFormat::BC7RGBAUnormSrgb;
}

// A twin texture to copy a binding's subresource range into (pooled by shape, reused every dispatch).
wgpu::Texture NativeExecutor::Impl::alias_texture_twin(const wgpu::Texture& src) {
    std::string key;
    const uint32_t k[7] = {static_cast<uint32_t>(src.GetFormat()), static_cast<uint32_t>(src.GetDimension()),
                           src.GetWidth(), src.GetHeight(), src.GetDepthOrArrayLayers(), src.GetMipLevelCount(),
                           static_cast<uint32_t>(src.GetUsage() & wgpu::TextureUsage::StorageBinding)};
    key.assign(reinterpret_cast<const char*>(k), sizeof k);
    auto& pool = alias_tex_pool[key];
    size_t& used = alias_tex_used[key];
    if (used < pool.size()) {
        AliasTexEntry& entry = pool[used++];
        entry.last_used_frame = frame_count;
        return entry.tex;
    }
    wgpu::TextureDescriptor td{};
    td.dimension = src.GetDimension();
    td.size = {src.GetWidth(), src.GetHeight(), src.GetDepthOrArrayLayers()};
    td.format = src.GetFormat();
    td.mipLevelCount = src.GetMipLevelCount();
    td.sampleCount = 1;
    td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
               (src.GetUsage() & wgpu::TextureUsage::StorageBinding);
    wgpu::Texture created = device.CreateTexture(&td);
    const uint64_t bytes = tex_bytes(created);
    pool.push_back(AliasTexEntry{std::move(created), bytes, frame_count});
    return pool[used++].tex;
}

void NativeExecutor::Impl::ensure_alias_kernels() {
    if (ak.ready) return;
    auto build = [&](const std::string& body) {
        wgpu::ComputePipelineDescriptor cd{};
        cd.compute.module = make_module(body);
        cd.compute.entryPoint = {"main", WGPU_STRLEN};
        return device.CreateComputePipeline(&cd);
    };
    const std::string head =
        "fn gi(w: vec3<u32>, n: vec3<u32>, l: u32) -> u32 { return (w.y * n.x + w.x) * 64u + l; }\n";
    const std::string sig =
        "@compute @workgroup_size(64) fn main(@builtin(workgroup_id) w: vec3<u32>, "
        "@builtin(num_workgroups) n: vec3<u32>, @builtin(local_invocation_index) l: u32) {\n"
        "  let i = gi(w, n, l);\n";
    ak.copy1 = build(head + "@group(0) @binding(0) var<storage, read> src: array<u32>;\n"
                            "@group(0) @binding(1) var<storage, read_write> d0: array<u32>;\n" +
                     sig + "  if (i < arrayLength(&src) && i < arrayLength(&d0)) { d0[i] = src[i]; }\n}\n");
    ak.copy1_vec4 = build(head + "@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;\n"
                                 "@group(0) @binding(1) var<storage, read_write> d0: array<vec4<u32>>;\n" +
                          sig + "  if (i < arrayLength(&src) && i < arrayLength(&d0)) { d0[i] = src[i]; }\n}\n");
    ak.copy2 = build(head +
                     "@group(0) @binding(0) var<storage, read> src: array<u32>;\n"
                     "@group(0) @binding(1) var<storage, read_write> d0: array<u32>;\n"
                     "@group(0) @binding(2) var<storage, read_write> d1: array<u32>;\n" +
                     sig +
                     "  if (i < arrayLength(&src) && i < arrayLength(&d0) && i < arrayLength(&d1)) {\n"
                     "    let v = src[i]; d0[i] = v; d1[i] = v; }\n}\n");
    // dst takes every word the writer changed (scratch != the copy the dispatch started from)
    ak.merge = build(head +
                     "@group(0) @binding(0) var<storage, read_write> dst: array<u32>;\n"
                     "@group(0) @binding(1) var<storage, read> cur: array<u32>;\n"
                     "@group(0) @binding(2) var<storage, read> base: array<u32>;\n" +
                     sig +
                     "  if (i < arrayLength(&dst) && i < arrayLength(&cur) && i < arrayLength(&base)) {\n"
                     "    let c = cur[i]; if (c != base[i]) { dst[i] = c; } }\n}\n");
    ak.ready = true;
}

static bool alias_tex_storage_wgsl(wgpu::TextureFormat f, const char** fmt_name, const char** scalar) {
    using F = wgpu::TextureFormat;
    switch (f) {
        case F::RGBA8Unorm: *fmt_name = "rgba8unorm"; *scalar = "f32"; return true;
        case F::RGBA8Snorm: *fmt_name = "rgba8snorm"; *scalar = "f32"; return true;
        case F::BGRA8Unorm: *fmt_name = "bgra8unorm"; *scalar = "f32"; return true;
        case F::RGBA16Float: *fmt_name = "rgba16float"; *scalar = "f32"; return true;
        case F::RGBA32Float: *fmt_name = "rgba32float"; *scalar = "f32"; return true;
        case F::R32Float: *fmt_name = "r32float"; *scalar = "f32"; return true;
        case F::RG32Float: *fmt_name = "rg32float"; *scalar = "f32"; return true;
        case F::R8Unorm: *fmt_name = "r8unorm"; *scalar = "f32"; return true;
        case F::RG8Unorm: *fmt_name = "rg8unorm"; *scalar = "f32"; return true;
        case F::R16Float: *fmt_name = "r16float"; *scalar = "f32"; return true;
        case F::RG16Float: *fmt_name = "rg16float"; *scalar = "f32"; return true;
        case F::RGB10A2Unorm: *fmt_name = "rgb10a2unorm"; *scalar = "f32"; return true;
        case F::RG11B10Ufloat: *fmt_name = "rg11b10ufloat"; *scalar = "f32"; return true;
        case F::RGBA8Uint: *fmt_name = "rgba8uint"; *scalar = "u32"; return true;
        case F::RGBA16Uint: *fmt_name = "rgba16uint"; *scalar = "u32"; return true;
        case F::RGBA32Uint: *fmt_name = "rgba32uint"; *scalar = "u32"; return true;
        case F::R32Uint: *fmt_name = "r32uint"; *scalar = "u32"; return true;
        case F::RG32Uint: *fmt_name = "rg32uint"; *scalar = "u32"; return true;
        case F::RGBA8Sint: *fmt_name = "rgba8sint"; *scalar = "i32"; return true;
        case F::RGBA16Sint: *fmt_name = "rgba16sint"; *scalar = "i32"; return true;
        case F::RGBA32Sint: *fmt_name = "rgba32sint"; *scalar = "i32"; return true;
        case F::R32Sint: *fmt_name = "r32sint"; *scalar = "i32"; return true;
        case F::RG32Sint: *fmt_name = "rg32sint"; *scalar = "i32"; return true;
        default: return false;
    }
}

static uint8_t alias_tex_merge_kind(const wgpu::Texture& src, uint32_t layer_count) {
    if (src.GetDimension() == wgpu::TextureDimension::e1D) return 0;
    if (src.GetDimension() == wgpu::TextureDimension::e3D) return 3;
    return layer_count > 1 ? 2 : 1;
}

wgpu::ComputePipeline NativeExecutor::Impl::alias_tex_merge_pipeline(wgpu::TextureFormat fmt, uint8_t kind) {
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(fmt)) << 8) | kind;
    if (auto it = ak.tex_merge.find(key); it != ak.tex_merge.end()) return it->second;
    const char *fn = nullptr, *sc = nullptr;
    if (!alias_tex_storage_wgsl(fmt, &fn, &sc)) { ak.tex_merge.emplace(key, wgpu::ComputePipeline{}); return {}; }
    static constexpr const char* kDim[4] = {"1d", "2d", "2d_array", "3d"};
    static constexpr const char* kWg[4] = {"64, 1, 1", "8, 8, 1", "8, 8, 1", "8, 8, 1"};
    static constexpr const char* kBounds[4] = {
        "if (g.x >= textureDimensions(dst)) { return; }",
        "let d = textureDimensions(dst); if (g.x >= d.x || g.y >= d.y) { return; }",
        "let d = textureDimensions(dst); if (g.x >= d.x || g.y >= d.y || g.z >= textureNumLayers(dst)) { return; }",
        "let d = textureDimensions(dst); if (g.x >= d.x || g.y >= d.y || g.z >= d.z) { return; }"};
    static constexpr const char* kCoord[4] = {"g.x", "g.xy", "g.xy, g.z", "g"};
    const uint8_t k = kind < 4 ? kind : 3;
    const std::string body =
        std::string("@group(0) @binding(0) var dst: texture_storage_") + kDim[k] + "<" + fn + ", write>;\n" +
        "@group(0) @binding(1) var cur: texture_" + kDim[k] + "<" + sc + ">;\n" +
        "@group(0) @binding(2) var base: texture_" + kDim[k] + "<" + sc + ">;\n" +
        "@compute @workgroup_size(" + kWg[k] + ") fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n  " +
        kBounds[k] + "\n  let c = textureLoad(cur, " + kCoord[k] + ", 0u); let b = textureLoad(base, " + kCoord[k] +
        ", 0u);\n  if (any(bitcast<vec4<u32>>(c) != bitcast<vec4<u32>>(b))) { textureStore(dst, " + kCoord[k] +
        ", c); }\n}\n";
    wgpu::ComputePipeline pl;
    if (!created_valid([&] {
            wgpu::ComputePipelineDescriptor cd{};
            cd.compute.module = make_module(body);
            cd.compute.entryPoint = {"main", WGPU_STRLEN};
            pl = device.CreateComputePipeline(&cd);
        })) pl = nullptr;
    ak.tex_merge.emplace(key, pl);
    return pl;
}

// Runs a kernel on `words` words with the given buffers (binding i = bufs[i]) as bindings 0..n-1.
void NativeExecutor::Impl::alias_run_kernel(Encoder& e, const wgpu::ComputePipeline& pl, const std::vector<KBuf>& bufs, uint64_t words) {
    std::string key(1, static_cast<char>(bufs.size()));
    const void* plp = pl.Get();
    key.append(reinterpret_cast<const char*>(&plp), sizeof plp);
    for (const KBuf& b : bufs) {
        const void* p = b.buf.Get();
        key.append(reinterpret_cast<const char*>(&p), sizeof p);
        key.append(reinterpret_cast<const char*>(&b.offset), sizeof b.offset);
        key.append(reinterpret_cast<const char*>(&b.size), sizeof b.size);
    }
    auto it = alias_kernel_groups.find(key);
    if (it == alias_kernel_groups.end()) {
        if (alias_kernel_groups.size() >= 512) alias_kernel_groups.clear();
        std::vector<wgpu::BindGroupEntry> es(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            es[i].binding = static_cast<uint32_t>(i);
            es[i].buffer = bufs[i].buf;
            es[i].offset = bufs[i].offset;
            es[i].size = bufs[i].size;
        }
        wgpu::BindGroupDescriptor bd{};
        bd.layout = pl.GetBindGroupLayout(0);
        bd.entryCount = es.size();
        bd.entries = es.data();
        it = alias_kernel_groups.emplace(std::move(key), device.CreateBindGroup(&bd)).first;
    }
    // --gpu-time-split: the kernel is its own segment of the title's pass; the title's key resumes after it.
    const uint64_t seg_prev = e.seg_hash;
    if (e.seg_open)
        e.seg_switch(d3d12_guest::gpu_helper_key(d3d12_guest::GpuHelper::AliasKernel), d3d12_guest::GpuPassKind::Compute);
    e.set_compute_pipeline(pl);
    e.set_compute_bind_group(0, it->second, 0, nullptr);
    const uint64_t groups = (words + 63) / 64;
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(groups, max_workgroups_per_dim));
    const uint32_t gy = static_cast<uint32_t>((groups + gx - 1) / gx);
    e.cpass.DispatchWorkgroups(gx, std::max<uint32_t>(gy, 1), 1);
    if (e.seg_open && e.seg_hash != seg_prev) e.seg_switch(seg_prev, d3d12_guest::GpuPassKind::Compute);
    ++stats.storage_alias_copy_dispatches;
}

// A new compute pass (after a copy ended the previous one) starts without a pipeline; the title's compute
// pipeline is still the current one, so set it before the dispatch.
void NativeExecutor::Impl::restore_compute_pipeline(Encoder& e) {
    if (e.cur_cpipe || !e.cpass || !e.had_explicit_compute || !e.compute_valid || !e.active_compute) return;
    auto pit = compute_pipelines.find(*e.active_compute);
    if (pit == compute_pipelines.end()) return;
    if (const wgpu::ComputePipeline* cp = resolve_budgeted(pit->second)) {
        e.set_compute_pipeline(*cp);
        e.cur_cpipe = *cp;
    }
}

// The pipeline and groups of a compute pass as the stream set them (swaps applied to the groups they name).
void NativeExecutor::Impl::alias_restore_state(Encoder& e, const std::vector<AliasSwap>& swaps) {
    e.alias_swapped.clear();
    if (e.active_compute && e.compute_valid) {
        auto pit = compute_pipelines.find(*e.active_compute);
        if (pit != compute_pipelines.end())
            if (const wgpu::ComputePipeline* cp = resolve_budgeted(pit->second)) { e.set_compute_pipeline(*cp); e.cur_cpipe = *cp; }
    }
    for (uint32_t g = 0; g < e.cbound.size(); ++g) {
        const auto& sg = e.cbound[g];
        if (!sg.group) continue;
        wgpu::BindGroup use = sg.group;
        std::vector<uint32_t> offs = sg.offsets;
        auto sit = e.subst_bg_infos.find(sg.group.Get());
        const BgInfo* info =
            sit != e.subst_bg_infos.end() && sit->second->group.Get() == sg.group.Get() ? sit->second.get() : nullptr;
        if (!info) {
            auto it = bg_infos.find(sg.group.Get());
            info = it != bg_infos.end() && it->second->group.Get() == sg.group.Get() ? it->second.get() : nullptr;
        }
        if (info && !swaps.empty()) {
            std::vector<wgpu::BindGroupEntry> wes = info->entries;
            bool changed = false;
            for (const AliasSwap& sw : swaps) {
                if (sw.group != g) continue;
                wgpu::BindGroupEntry& w = wes[sw.entry];
                if (sw.view) {
                    w.textureView = sw.view;
                } else {
                    w.buffer = sw.scratch;
                    w.offset = sw.offset;
                    w.size = sw.size;
                    for (const BgBufInfo& b : info->bufs)
                        if (b.entry == sw.entry && b.dyn_rank >= 0 && static_cast<size_t>(b.dyn_rank) < offs.size())
                            offs[static_cast<size_t>(b.dyn_rank)] = 0;  // the copy already starts at the dynamic offset
                }
                changed = true;
            }
            if (changed) {
                wgpu::BindGroupDescriptor bd{};
                bd.label = {"pg-alias", WGPU_STRLEN};
                bd.layout = info->layout;
                bd.entryCount = wes.size();
                bd.entries = wes.data();
                use = device.CreateBindGroup(&bd);
                e.alias_replaced |= static_cast<uint8_t>(1u << g);
                for (const AliasSwap& sw : swaps)
                    if (sw.group == g) e.alias_swapped.emplace_back(g, sw.entry);
            }
        }
        e.set_compute_bind_group(g, use, offs.size(), offs.data());
    }
}

// After a dispatch that ran on twin scratch buffers / textures: fold changed words / texels back.
void NativeExecutor::Impl::alias_post_dispatch(Encoder& e) {
    bool restored = false;
    if (!alias_merges.empty() || !alias_tex_merges.empty()) {
        if (!e.cpass) { alias_merges.clear(); alias_tex_merges.clear(); } else {
            auto& wt = alias_scratch_contents_for(this).write_tracker();
            for (const AliasMerge& m : alias_merges) {
                alias_run_kernel(
                    e, ak.merge, {{m.dst, m.offset, m.size}, {m.cur, 0, m.size}, {m.base, m.base_offset, m.size}},
                    m.size / 4);
                wt.note_write(m.dst.Get(), m.offset, m.size);
            }
            for (const AliasTexMerge& tm : alias_tex_merges) {
                const bool tex3d = tm.dst.GetDimension() == wgpu::TextureDimension::e3D;
                const uint32_t layers = tex3d ? 1u : tm.layer_count;
                const uint8_t kind = alias_tex_merge_kind(tm.dst, layers);
                wgpu::ComputePipeline pl = alias_tex_merge_pipeline(tm.fmt, kind);
                if (!pl) continue;
                const wgpu::TextureViewDimension vdim =
                    kind == 0 ? wgpu::TextureViewDimension::e1D
                    : kind == 1 ? wgpu::TextureViewDimension::e2D
                    : kind == 2 ? wgpu::TextureViewDimension::e2DArray
                                : wgpu::TextureViewDimension::e3D;
                const uint64_t seg_prev = e.seg_hash;
                if (e.seg_open)
                    e.seg_switch(d3d12_guest::gpu_helper_key(d3d12_guest::GpuHelper::AliasKernel),
                                 d3d12_guest::GpuPassKind::Compute);
                e.set_compute_pipeline(pl);
                for (uint32_t mip = tm.base_mip;
                     mip < tm.base_mip + tm.mip_count && mip < tm.dst.GetMipLevelCount(); ++mip) {
                    wgpu::TextureViewDescriptor vd{};
                    vd.format = tm.fmt;
                    vd.dimension = vdim;
                    vd.baseMipLevel = mip;
                    vd.mipLevelCount = 1;
                    vd.baseArrayLayer = tex3d ? 0u : tm.base_layer;
                    vd.arrayLayerCount = layers;
                    wgpu::BindGroupEntry es[3]{};
                    es[0].binding = 0; es[0].textureView = tm.dst.CreateView(&vd);
                    es[1].binding = 1; es[1].textureView = tm.cur.CreateView(&vd);
                    es[2].binding = 2; es[2].textureView = tm.base.CreateView(&vd);
                    wgpu::BindGroupDescriptor bd{};
                    bd.layout = pl.GetBindGroupLayout(0);
                    bd.entryCount = 3;
                    bd.entries = es;
                    wgpu::BindGroup bg = device.CreateBindGroup(&bd);
                    e.set_compute_bind_group(0, bg, 0, nullptr);
                    const uint32_t w = std::max<uint32_t>(1, tm.dst.GetWidth() >> mip);
                    const uint32_t h = std::max<uint32_t>(1, tm.dst.GetHeight() >> mip);
                    const uint32_t d = tex3d ? std::max<uint32_t>(1, tm.dst.GetDepthOrArrayLayers() >> mip) : layers;
                    if (kind == 0) e.cpass.DispatchWorkgroups((w + 63) / 64, 1, 1);
                    else e.cpass.DispatchWorkgroups((w + 7) / 8, (h + 7) / 8, d);
                    ++stats.storage_alias_copy_dispatches;
                }
                if (e.seg_open && e.seg_hash != seg_prev)
                    e.seg_switch(seg_prev, d3d12_guest::GpuPassKind::Compute);
            }
            alias_merges.clear(); alias_tex_merges.clear(); e.alias_replaced = 0;
            alias_restore_state(e, {}); restored = true;
        }
    }
    restore_alias_spec_pipe_if_active(this, e, restored);
    alias_scratch_pool.end_dispatch();
}

// Dawn rejects a dispatch whose writable storage buffer binding overlaps another binding of the same buffer
// (inside one bind group or across groups), and one that uses a storage-write texture subresource as anything
// else. Read-only buffer sides are bound through a copy of their range (a kernel inside the pass: no split);
// a later writable buffer overlapping an earlier one runs on a scratch copy whose changed words are merged back
// after the dispatch; a texture read side is bound through a twin texture (that needs the pass split).
void NativeExecutor::Impl::resolve_buffer_aliases(Encoder& e) {
    alias_merges.clear();
    alias_tex_merges.clear();
    if (!e.cpass) return;
    const ShaderBindingAccess* acc = active_access(e);
    // Per-dispatch scratch (keeps its capacity).
    std::vector<AliasBinding>& bs = alias_bs;
    std::vector<AliasRef>& refs = alias_refs;
    std::vector<AliasTexBinding>& ts = alias_ts;
    std::vector<std::pair<const BgInfo*, size_t>>& trefs = alias_trefs;
    bs.clear();
    refs.clear();
    ts.clear();
    trefs.clear();
    bool any_writable = false, any_tex_writable = false;
    for (uint32_t g = 0; g < e.cbound.size(); ++g) {
        const auto& sg = e.cbound[g];
        if (!sg.group) continue;
        auto sit = e.subst_bg_infos.find(sg.group.Get());
        const BgInfo* infop = sit != e.subst_bg_infos.end() && sit->second->group.Get() == sg.group.Get() ? sit->second.get() : nullptr;
        if (!infop) {
            auto it = bg_infos.find(sg.group.Get());
            if (it == bg_infos.end() || it->second->group.Get() != sg.group.Get()) continue;
            infop = it->second.get();
        }
        const BgInfo& info = *infop;
        for (size_t i = 0; i < info.bufs.size(); ++i) {
            const BgBufInfo& b = info.bufs[i];
            AliasBinding ab;
            ab.buffer = reinterpret_cast<uint64_t>(b.buffer.Get());
            ab.group = g;
            ab.binding = b.binding;
            const uint64_t dyn_off = b.dyn_rank >= 0 && static_cast<size_t>(b.dyn_rank) < sg.offsets.size()
                                         ? sg.offsets[static_cast<size_t>(b.dyn_rank)]
                                         : 0;
            ab.offset = b.offset + dyn_off;
            const uint64_t btot = b.buffer ? b.buffer.GetSize() : 0;
            ab.size = (btot > ab.offset) ? std::min(b.size, btot - ab.offset) : b.size;
            ab.writable = b.writable;
            ab.never_written = b.writable && acc && acc->of(g, b.binding) == BindingAccess::Read;
            any_writable = any_writable || b.writable;
            bs.push_back(ab);
            refs.push_back({g, i, &info});
        }
        for (size_t i = 0; i < info.texs.size(); ++i) {
            const BgTexInfo& t = info.texs[i];
            AliasTexBinding tb;
            tb.texture = reinterpret_cast<uint64_t>(t.meta.tex.Get());
            tb.group = g;
            tb.binding = info.entries[t.entry].binding;
            tb.base_mip = t.meta.base_mip;
            tb.mip_count = t.meta.mip_count;
            tb.base_layer = t.meta.base_layer;
            tb.layer_count = t.meta.layer_count;
            tb.writable = t.writable;
            tb.never_written = t.writable && acc && acc->of(g, tb.binding) == BindingAccess::Read;
            any_tex_writable = any_tex_writable || t.writable;
            ts.push_back(tb);
            trefs.push_back({&info, i});
        }
    }
    AliasPlan plan;
    if (any_writable) plan = plan_alias_copies(bs);
    TexAliasPlan tplan;
    if (any_tex_writable) tplan = plan_texture_alias(ts);
    stats.storage_alias_unfixable += tplan.unfixable;
    stats.storage_alias_unfixable_tex_writers += tplan.unfixable;
    // Groups the pass still has rebuilt from an earlier dispatch but that no longer need it: back to the stream's.
    uint8_t need = 0;
    for (size_t c : plan.copy) need |= static_cast<uint8_t>(1u << bs[c].group);
    for (size_t c : plan.twin) need |= static_cast<uint8_t>(1u << bs[c].group);
    for (size_t c : tplan.copy) need |= static_cast<uint8_t>(1u << ts[c].group);
    for (size_t c : tplan.twin) need |= static_cast<uint8_t>(1u << ts[c].group);
    for (uint32_t g = 0; g < e.cbound.size(); ++g) {
        const uint8_t bit = static_cast<uint8_t>(1u << g);
        if ((e.alias_replaced & bit) && !(need & bit)) {
            e.set_compute_bind_group(g, e.cbound[g].group, e.cbound[g].offsets.size(), e.cbound[g].offsets.data());
            e.alias_replaced &= static_cast<uint8_t>(~bit);
        }
    }
    if (plan.copy.empty() && plan.twin.empty() && tplan.copy.empty() && tplan.twin.empty()) return;

    alias_scratch_pool.begin_dispatch();
    for (auto& kv : alias_tex_used) kv.second = 0;
    std::vector<AliasSwap> swaps;
    wgpu::ComputePipeline spec_pipe = try_specialize_alias_merge_compute<Impl, Encoder, wgpu::ComputePipeline, wgpu::Buffer>(this, e, bs, refs, plan, swaps);

    // Texture twins (read-only copies + dual-writer cur/base pairs): CopyTextureToTexture needs the
    // pass closed, then the pass is re-opened.
    struct TexTwinCopy {
        size_t idx;
        wgpu::Texture cur;
        wgpu::Texture base;  // non-null for dual-writer texture twins (diff-merged back in alias_post_dispatch)
    };
    auto tex_copy_blocker = [&](const TexViewMeta& m, bool need_merge) -> uint64_t* {
        const wgpu::Texture& src = m.tex;
        if (src.GetSampleCount() > 1) return &stats.storage_alias_unfixable_tex_ms;
        if (alias_fmt_depth(src.GetFormat())) return &stats.storage_alias_unfixable_tex_depth;
        if (alias_fmt_compressed(src.GetFormat())) return &stats.storage_alias_unfixable_tex_bc;
        if (m.fmt != src.GetFormat() ||
            (m.aspect != wgpu::TextureAspect::All && m.aspect != wgpu::TextureAspect::Undefined))
            return &stats.storage_alias_unfixable_tex_view;
        if (!(src.GetUsage() & wgpu::TextureUsage::CopySrc)) return &stats.storage_alias_unfixable_tex_copysrc;
        if (need_merge) {
            if (!(src.GetUsage() & wgpu::TextureUsage::StorageBinding)) return &stats.storage_alias_unfixable_tex_writers;
            const bool tex3d = src.GetDimension() == wgpu::TextureDimension::e3D;
            const uint8_t kind = alias_tex_merge_kind(src, tex3d ? 1u : m.layer_count);
            if (!alias_tex_merge_pipeline(m.fmt, kind)) return &stats.storage_alias_unfixable_tex_writers;
        }
        return nullptr;
    };
    std::vector<TexTwinCopy> tcopies;
    for (size_t c : tplan.copy) {
        const TexViewMeta& m = trefs[c].first->texs[trefs[c].second].meta;
        if (uint64_t* why = tex_copy_blocker(m, false)) {
            ++*why;
            ++stats.storage_alias_unfixable;
            continue;
        }
        tcopies.push_back({c, alias_texture_twin(m.tex), {}});
    }
    for (size_t c : tplan.twin) {
        const TexViewMeta& m = trefs[c].first->texs[trefs[c].second].meta;
        if (uint64_t* why = tex_copy_blocker(m, true)) {
            ++*why;
            ++stats.storage_alias_unfixable;
            continue;
        }
        tcopies.push_back({c, alias_texture_twin(m.tex), alias_texture_twin(m.tex)});
    }
    if (!tcopies.empty()) {
        const uint8_t saved_subst = e.subst_applied, saved_drop = e.drop_applied;
        e.end_segment();
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::UsageSnapshot);
        for (auto& tc : tcopies) {
            const BgTexInfo& ti = trefs[tc.idx].first->texs[trefs[tc.idx].second];
            const TexViewMeta& m = ti.meta;
            const wgpu::Texture& src = m.tex;
            const bool tex3d = src.GetDimension() == wgpu::TextureDimension::e3D;
            for (uint32_t mip = m.base_mip; mip < m.base_mip + m.mip_count && mip < src.GetMipLevelCount(); ++mip) {
                wgpu::TexelCopyTextureInfo s{}, d{};
                s.texture = src;
                s.mipLevel = mip;
                s.origin = {0, 0, tex3d ? 0 : m.base_layer};
                d.texture = tc.cur;
                d.mipLevel = mip;
                d.origin = s.origin;
                const wgpu::Extent3D ext{std::max<uint32_t>(1, src.GetWidth() >> mip),
                                         std::max<uint32_t>(1, src.GetHeight() >> mip),
                                         tex3d ? std::max<uint32_t>(1, src.GetDepthOrArrayLayers() >> mip)
                                               : m.layer_count};
                e.enc.CopyTextureToTexture(&s, &d, &ext);
                if (tc.base) {
                    d.texture = tc.base;
                    e.enc.CopyTextureToTexture(&s, &d, &ext);
                }
            }
            wgpu::TextureViewDescriptor vd{};
            vd.format = m.fmt;
            vd.dimension = m.dim;
            vd.baseMipLevel = m.base_mip;
            vd.mipLevelCount = m.mip_count;
            vd.baseArrayLayer = m.base_layer;
            vd.arrayLayerCount = m.layer_count;
            AliasSwap sw{};
            sw.group = ts[tc.idx].group;
            sw.entry = ti.entry;
            sw.view = tc.cur.CreateView(&vd);
            swaps.push_back(std::move(sw));
            if (tc.base) {
                alias_tex_merges.push_back(
                    {src, std::move(tc.cur), std::move(tc.base), m.fmt, m.base_mip, m.mip_count, m.base_layer,
                     m.layer_count});
                ++stats.storage_alias_twin_writers;
            }
            ++stats.storage_tex_alias_copies;
        }
        ++stats.storage_tex_alias_restarts;
        // The pass state survives the split (Encoder::end_segment / resume_compute); the groups are set below.
        e.resume_compute();
        e.dirty_binds = 0;
        e.subst_applied = saved_subst;
        e.drop_applied = saved_drop;
    }

    // Buffer copies and twin writers: kernels inside the pass.
    const uint64_t align = storage_offset_align ? storage_offset_align : 1;
    auto fit_words = [&](size_t c, uint64_t* words) {
        const AliasBinding& ab = bs[c];
        const BgBufInfo& b = refs[c].info->bufs[refs[c].buf];
        const uint64_t total = b.buffer.GetSize();
        *words = ab.size / 4;
        if (*words == 0 || (align > 1 && (ab.offset % align) != 0) || ab.offset + *words * 4 > total) {
            ++stats.storage_alias_unfixable;
            ++stats.storage_alias_unfixable_buf_range;
            return false;
        }
        return true;
    };
    bool kernels = false;
    // Read-only sides: one copy per binding, or (alias_share_copies) one per group of bindings plan_shared_copies
    // puts together. The bindings it could share are counted either way.
    std::vector<size_t> copyable;
    for (size_t c : plan.copy) {
        uint64_t words;
        if (fit_words(c, &words)) copyable.push_back(c);
    }
    const std::vector<uint8_t> write_ov = compute_alias_write_overlaps(bs);
    const std::vector<SharedCopy> shared = plan_shared_copies(bs, copyable, storage_offset_align, &write_ov);
    const bool share = alias_share_env >= 0 ? alias_share_env == 1 : options.alias_share_copies;
    std::vector<SharedCopy> runs;
    if (share) { runs = shared; }
    else { for (size_t c : copyable) runs.push_back({bs[c].buffer, bs[c].offset, bs[c].size, {c}, {0}}); }
    for (const SharedCopy& sc : shared)
        for (size_t m = 1; m < sc.members.size(); ++m) {
            ++stats.storage_alias_shareable;
            stats.storage_alias_shareable_bytes += bs[sc.members[m]].size;
        }
    alias_snaps.clear();
    AliasScratchContentCache& scratch_contents = alias_scratch_contents_for(this);
    const uint64_t pipe_hash = e.active_compute ? compute_timing_key(*e.active_compute) : 0;
    bool all_groups_tracked = true;
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g)
        if ((e.want_mask >> g & 1u) && !e.want[g].usage && scratch_contents.is_untracked_bg(e.want[g].group.Get())) {
            all_groups_tracked = false; break;
        }
    for (const SharedCopy& sc : runs) {
        const size_t lead = sc.members.front();
        const BgBufInfo& lb = refs[lead].info->bufs[refs[lead].buf];
        const uint64_t words = sc.size / 4, copy_bytes = words * 4;
        wgpu::Buffer scratch;
        uint64_t rel_off = 0, rw_off = 0, rw_size = 0;
        const bool reuse_hit =
            all_groups_tracked &&
            alias_scratch_pool.try_borrow_matching(
                copy_bytes, frame_count,
                [&](const wgpu::Buffer& b) {
                    return scratch_contents.match_slice_global(b.Get(), lb.buffer.Get(), sc.offset, copy_bytes, align, &rel_off);
                },
                &scratch);
        const bool cur_writes_overlap = find_alias_writer_range(bs, sc.buffer, sc.offset, copy_bytes, &rw_off, &rw_size);
        const AliasCopyHotKey hot_key{pipe_hash, lb.buffer_id, sc.offset, copy_bytes, rw_off, rw_size};
        const AliasCopyKey key{sc.buffer, sc.offset, sc.size};
        if (reuse_hit) {
            ++stats.storage_alias_cache_hits;
            stats.storage_alias_cache_hit_bytes += copy_bytes;
            scratch_contents.histogram().record(hot_key, copy_bytes, AliasCopyOutcome::Hit);
            if (cur_writes_overlap) scratch_contents.erase(scratch.Get());
        } else {
            AliasCopyOutcome oc = AliasCopyOutcome::MissCold;
            if (!all_groups_tracked) { ++stats.storage_alias_cache_miss_untracked; oc = AliasCopyOutcome::MissUntracked; }
            else if (scratch_contents.has_write_invalidated_match_global(lb.buffer.Get(), sc.offset, copy_bytes, align)) {
                ++stats.storage_alias_cache_miss_write; oc = AliasCopyOutcome::MissWrite;
            } else if (cur_writes_overlap) { ++stats.storage_alias_cache_miss_overlap; oc = AliasCopyOutcome::MissOverlap; }
            else { ++stats.storage_alias_cache_miss_cold; }
            scratch_contents.histogram().record(hot_key, copy_bytes, oc);
            scratch = alias_scratch_buffer((sc.size + 3) / 4 * 4);
            if (!kernels) ensure_alias_kernels();
            kernels = true;
            const bool v4 = (copy_bytes % 16) == 0 && ak.copy1_vec4;
            alias_run_kernel(e, v4 ? ak.copy1_vec4 : ak.copy1,
                             {{lb.buffer, sc.offset, copy_bytes}, {scratch, 0, copy_bytes}}, v4 ? copy_bytes / 16 : words);
            stats.storage_alias_copy_bytes += copy_bytes;
            if (all_groups_tracked && !cur_writes_overlap)
                scratch_contents.record_global(scratch.Get(), lb.buffer.Get(), sc.offset, copy_bytes);
            else scratch_contents.erase(scratch.Get());
            if (std::find(alias_prev_copies.begin(), alias_prev_copies.end(), key) != alias_prev_copies.end()) {
                ++stats.storage_alias_repeat_prev;
                stats.storage_alias_repeat_prev_bytes += copy_bytes;
            }
            alias_cur_copies.push_back(key);
        }
        if (rel_off == 0) alias_snaps.push_back({sc.buffer, sc.offset, copy_bytes, scratch});
        for (size_t m = 0; m < sc.members.size(); ++m) {
            const size_t c = sc.members[m];
            const AliasBinding& ab = bs[c];
            AliasSwap sw{};
            sw.group = ab.group;
            sw.entry = refs[c].info->bufs[refs[c].buf].entry;
            sw.scratch = scratch;
            sw.offset = rel_off + sc.at[m];
            sw.size = ab.size;
            swaps.push_back(std::move(sw));
            ++stats.storage_alias_copies;
            if (m) {
                ++stats.storage_alias_shared;
                stats.storage_alias_shared_bytes += ab.size;
            }
        }
    }
    if (!alias_cur_copies.empty()) alias_prev_copies.swap(alias_cur_copies);
    alias_cur_copies.clear();
    for (size_t c : plan.twin) {
        uint64_t words;
        if (!fit_words(c, &words)) continue;
        if (!kernels) ensure_alias_kernels();
        kernels = true;
        const AliasBinding& ab = bs[c];
        const BgBufInfo& b = refs[c].info->bufs[refs[c].buf];
        const uint64_t twin_bytes = words * 4;
        wgpu::Buffer cur = alias_scratch_buffer((ab.size + 3) / 4 * 4);
        if (cur) scratch_contents.erase(cur.Get());
        wgpu::Buffer base;
        uint64_t base_offset = 0;
        for (const AliasSnap& snap : alias_snaps) {
            if (snap.buffer == ab.buffer && ab.offset >= snap.offset && twin_bytes <= snap.size &&
                (ab.offset - snap.offset) <= snap.size - twin_bytes &&
                (ab.offset - snap.offset) % align == 0) {
                base = snap.scratch;
                base_offset = ab.offset - snap.offset;
                break;
            }
        }
        if (base) {
            alias_run_kernel(e, ak.copy1, {{b.buffer, ab.offset, twin_bytes}, {cur, 0, twin_bytes}}, words);
        } else {
            base = alias_scratch_buffer((ab.size + 3) / 4 * 4);
            if (base) scratch_contents.erase(base.Get());
            alias_run_kernel(
                e, ak.copy2, {{b.buffer, ab.offset, twin_bytes}, {cur, 0, twin_bytes}, {base, 0, twin_bytes}},
                words);
            alias_snaps.push_back({ab.buffer, ab.offset, twin_bytes, base});
        }
        AliasSwap sw{};
        sw.group = ab.group;
        sw.entry = b.entry;
        sw.scratch = cur;
        sw.size = ab.size;
        swaps.push_back(std::move(sw));
        alias_merges.push_back({b.buffer, ab.offset, twin_bytes, cur, std::move(base), base_offset});
        ++stats.storage_alias_twin_writers;
    }
    alias_snaps.clear();
    if (swaps.empty() && !kernels && !spec_pipe) return;
    alias_restore_state(e, swaps);
    if (spec_pipe) { e.set_compute_pipeline(spec_pipe); e.cur_cpipe = spec_pipe; alias_spec_pipe_cache_for<wgpu::ComputePipeline, wgpu::Buffer>(this).set_spec_pipe_active(true); }
}

// Copies the read range of use `ui` of `u` into a scratch resource (slot `slot` of this split) and points
// `entry` at it; a dynamic offset of the entry becomes 0 in `dyn`. False: no snapshot could be made.
bool NativeExecutor::Impl::snapshot_use(Encoder& e, const BgUsage& u, uint32_t ui, std::vector<uint32_t>& dyn,
                      wgpu::BindGroupEntry& entry, std::unordered_map<std::string, uint32_t>& tex_slots, uint32_t& buf_slot,
                      bool vol) {
    wgpu::CommandEncoder& enc = e.enc;
    HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::UsageSnapshot);
    const ResUse& r = u.m.uses[ui];
    const BgSnapSrc& s = u.src[ui];
    if (!r.texture) {
        const uint64_t off = use_offset(r, &dyn);
        const uint64_t total = s.buffer ? s.buffer.GetSize() : 0;
        const uint64_t size = r.size;
        const uint64_t copy = (size + 3) & ~uint64_t{3};
        if (!s.buffer || size == 0 || off % 4 || off + copy > total) return false;
        if (!vol) {  // a range nothing wrote since its snapshot: reuse it (no copy)
            if (wgpu::Buffer hit = e.snap_lookup(s.buffer.Get(), off, size)) {
                entry.buffer = hit;
                entry.offset = 0;
                entry.size = size;
                if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
                ++stats.usage_snapshot_reused;
                stats.usage_snapshot_bytes_saved += copy;
                return true;
            }
            if (e.snap_cache.size() >= 256 || e.snap_cache_bytes + copy > (uint64_t{512} << 20)) {
                e.release_snaps();
                // the released buffers may still be bound by recorded commands; queue order keeps reuse safe
            }
            uint64_t cls = 256;
            while (cls < copy) cls <<= 1;
            wgpu::Buffer nb;
            for (size_t i = 0; i < snap_free.size(); ++i)
                if (snap_free[i].GetSize() == cls) {
                    nb = std::move(snap_free[i]);
                    snap_free.erase(snap_free.begin() + static_cast<std::ptrdiff_t>(i));
                    break;
                }
            if (!nb) {
                wgpu::BufferDescriptor bd{};
                bd.size = cls;
                bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
                nb = device.CreateBuffer(&bd);
            }
            enc.CopyBufferToBuffer(s.buffer, off, nb, 0, copy);
            e.snap_cache.push_back({s.buffer.Get(), off, size, e.write_seq, nb});
            e.snap_cache_bytes += cls;
            entry.buffer = nb;
            entry.offset = 0;
            entry.size = size;
            if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
            ++stats.usage_buffer_snapshots;
            stats.usage_snapshot_bytes += copy;
            return true;
        }
        if (buf_slot >= snap_buffers.size()) snap_buffers.resize(buf_slot + 1);
        wgpu::Buffer& sb = snap_buffers[buf_slot++];
        if (!sb || sb.GetSize() < copy) {
            wgpu::BufferDescriptor bd{};
            bd.size = std::max<uint64_t>((copy + 0xffff) & ~uint64_t{0xffff}, sb ? sb.GetSize() : 0);
            bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            sb = device.CreateBuffer(&bd);
        }
        enc.CopyBufferToBuffer(s.buffer, off, sb, 0, copy);
        entry.buffer = sb;
        entry.offset = 0;
        entry.size = size;
        if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
        ++stats.usage_buffer_snapshots;
        stats.usage_snapshot_bytes += copy;
        return true;
    }
    if (!s.copyable || !s.texture) return false;
    const uint32_t w = std::max<uint32_t>(1, s.width >> r.mip_base), h = std::max<uint32_t>(1, s.height >> r.mip_base);
    const uint32_t d = s.tex_3d ? std::max<uint32_t>(1, s.depth >> r.mip_base) : r.layer_count;
    const std::string key = std::to_string(static_cast<uint32_t>(s.tex_format)) + ":" +
                            std::to_string(static_cast<uint32_t>(s.view_format)) + ":" + (s.tex_3d ? "3" : "2") + ":" +
                            std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(d) + ":" +
                            std::to_string(r.mip_count);
    const uint32_t slot = tex_slots[key]++;
    std::vector<wgpu::Texture>& pool = snap_textures[key];
    if (slot >= pool.size()) {
        if (snap_texture_count >= 64) {  // bounded: in-flight copies keep their textures alive
            snap_textures.clear();
            snap_texture_count = 0;
            tex_slots.clear();
            return snapshot_use(e, u, ui, dyn, entry, tex_slots, buf_slot, vol);
        }
        wgpu::TextureDescriptor td{};
        td.dimension = s.tex_3d ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
        td.size = {w, h, d};
        td.format = s.tex_format;
        td.mipLevelCount = r.mip_count;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
        if (s.view_format != s.tex_format) {
            td.viewFormatCount = 1;
            td.viewFormats = &s.view_format;
        }
        pool.push_back(device.CreateTexture(&td));
        ++snap_texture_count;
    }
    const wgpu::Texture& st = pool[slot];
    for (uint32_t m = 0; m < r.mip_count; ++m) {
        wgpu::TexelCopyTextureInfo src{}, dst{};
        src.texture = s.texture;
        src.mipLevel = r.mip_base + m;
        src.origin = {0, 0, s.tex_3d ? 0 : r.layer_base};
        dst.texture = st;
        dst.mipLevel = m;
        const wgpu::Extent3D ext{std::max<uint32_t>(1, w >> m), std::max<uint32_t>(1, h >> m),
                                 s.tex_3d ? std::max<uint32_t>(1, d >> m) : d};
        enc.CopyTextureToTexture(&src, &dst, &ext);
        stats.usage_snapshot_bytes += uint64_t{ext.width} * ext.height * ext.depthOrArrayLayers * 4;
    }
    wgpu::TextureViewDescriptor vd{};
    vd.format = s.view_format;
    vd.dimension = wgpu_view_dim(s.view_dim);
    vd.baseMipLevel = 0;
    vd.mipLevelCount = r.mip_count;
    vd.baseArrayLayer = 0;
    vd.arrayLayerCount = s.tex_3d ? 1 : r.layer_count;
    entry.textureView = st.CreateView(&vd);
    ++stats.usage_texture_snapshots;
    return true;
}

// Before a draw / dispatch: encodes the bind groups recorded since the last one (Encoder::bind), after the
// usage-scope check. A conflict inside the draw / dispatch binds snapshots of the read-only uses; a render
// draw conflicting with an earlier draw of the pass continues in a new pass segment (load ops).
// The writable buffer ranges the draw / dispatch about to be encoded binds (they invalidate cached snapshots).
void NativeExecutor::Impl::note_bound_writes(Encoder& e) {
    const ShaderBindingAccess* acc = nullptr;
    bool acc_done = false;
    AliasScratchContentCache& scratch_contents = alias_scratch_contents_for(this);
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask >> g & 1u)) continue;
        if (!e.want[g].usage) {
            if (scratch_contents.is_untracked_bg(e.want[g].group.Get())) {
                scratch_contents.clear();
                scratch_contents.write_tracker().invalidate_all();
            }
            continue;
        }
        if (!e.want[g].usage->m.any_writable) continue;
        const BgUsage& u = *e.want[g].usage;
        for (const ResUse& r : u.m.uses) {
            if (r.texture || !use_writable(r.kind)) continue;
            if (!acc_done) {
                acc = active_access(e);
                acc_done = true;
            }
            // A binding the pipeline never writes through does not invalidate cached snapshots.
            if (acc && r.entry < u.entries.size() && acc->of(g, u.entries[r.entry].binding) != BindingAccess::Written) {
                ++stats.usage_writes_not_noted;
                continue;
            }
            const uint64_t off = use_offset(r, &e.want[g].offsets);
            e.note_write(r.res, off, r.size);
            scratch_contents.write_tracker().note_write(r.res, off, r.size);
        }
    }
}

// The binding access of the pipeline the next draw / dispatch runs (null: unknown, everything is written).
const ShaderBindingAccess* NativeExecutor::Impl::active_access(const Encoder& e) {
    if (!binding_access_on) return nullptr;
    const ShaderBindingAccess* a = nullptr;
    if (e.rpass) {
        if (!e.active_pipeline) return nullptr;
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it != render_pipelines.end()) a = it->second.access.get();
    } else if (e.cpass) {
        if (!e.active_compute) return nullptr;
        auto it = compute_pipelines.find(*e.active_compute);
        if (it != compute_pipelines.end()) a = it->second.access.get();
    }
    return a && a->known ? a : nullptr;
}

// A dummy for an unreferenced buffer binding: slot `slot` of the writable / read-only pool, at least `need`.
wgpu::Buffer NativeExecutor::Impl::unref_dummy(bool writable, uint32_t slot, uint64_t need) {
    std::vector<wgpu::Buffer>& pool = writable ? unref_dummy_w : unref_dummy_r;
    if (slot >= pool.size()) pool.resize(slot + 1);
    wgpu::Buffer& b = pool[slot];
    if (!b || b.GetSize() < need) {
        uint64_t cls = 256;
        while (cls < need) cls <<= 1;
        wgpu::BufferDescriptor bd{};
        bd.size = cls;
        bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        b = device.CreateBuffer(&bd);
    }
    return b;
}

// False: the draw is skipped (a render draw whose bindings would still break a usage scope rule; nothing
// of it is encoded). A dispatch is checked after the aliasing pass (compute_scope_blocked).
bool NativeExecutor::Impl::flush_binds(Encoder& e) {
    if (!flush_binds_impl(e)) return false;
    note_bound_writes(e);
    return true;
}

void NativeExecutor::Impl::count_scope_skip(ScopeViolation v, bool dispatch) {
    switch (v) {
        case ScopeViolation::RwBuffer: ++stats.skip_usage_rw_buffer; break;
        case ScopeViolation::RwTexture: ++stats.skip_usage_rw_texture; break;
        case ScopeViolation::AliasBuffer: ++stats.skip_usage_alias_buffer; break;
        case ScopeViolation::AliasTexture: ++stats.skip_usage_alias_texture; break;
        case ScopeViolation::None: return;
    }
    if (dispatch) ++stats.dispatches_skipped;
    else ++stats.draws_skipped;
}

// A dispatch about to be encoded (after flush_binds and resolve_buffer_aliases): true = skipped, what it
// binds would still break a usage scope rule and invalidate the command buffer.
bool NativeExecutor::Impl::compute_scope_blocked(Encoder& e) {
    if (!e.cpass) return false;
    std::vector<BoundUses>& bound = e.flush_bound;  // per-dispatch scratch (keeps its capacity)
    std::vector<std::vector<uint8_t>>& replaced = e.flush_snapped;
    bound.clear();
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask >> g & 1u) || !e.want[g].usage) continue;
        const BgUses& m = e.want[g].usage->m;
        if (replaced.size() <= bound.size()) replaced.resize(bound.size() + 1);
        std::vector<uint8_t>& rp = replaced[bound.size()];
        rp.assign(m.uses.size(), 0);
        for (uint32_t ui : e.repl[g])
            if (ui < rp.size()) rp[ui] = 1;
        if (e.alias_replaced >> g & 1u)
            for (const auto& sw : e.alias_swapped)
                if (sw.first == g)
                    for (size_t ui = 0; ui < m.uses.size(); ++ui)
                        if (m.uses[ui].entry == sw.second) rp[ui] = 1;
        bound.push_back(BoundUses{g, &m, &e.want[g].offsets});
    }
    const ScopeViolation v = bound.empty() ? ScopeViolation::None : scope_violation(bound, &replaced);
    if (v == ScopeViolation::None) return false;
    count_scope_skip(v, true);
    return true;
}

// Bytes a snapshot of use `sn` copies (textures at 4 per texel); 0 when a cached copy serves it.
uint64_t NativeExecutor::Impl::snapshot_cost(const Encoder& e, const std::vector<BoundUses>& bound, const SnapshotUse& sn) const {
    const uint32_t g = bound[sn.group].group;
    const BgUsage& u = *e.want[g].usage;
    const ResUse& r = u.m.uses[sn.use];
    const BgSnapSrc& src = u.src[sn.use];
    if (!r.texture) {
        if (!sn.volatile_ && src.buffer && r.size &&
            e.snap_lookup(src.buffer.Get(), use_offset(r, &e.want[g].offsets), r.size))
            return 0;
        return r.size ? (r.size + 3) & ~uint64_t{3} : UINT64_MAX;
    }
    uint64_t total = 0;
    const uint32_t w = std::max<uint32_t>(1, src.width >> r.mip_base), h = std::max<uint32_t>(1, src.height >> r.mip_base);
    const uint32_t d = src.tex_3d ? std::max<uint32_t>(1, src.depth >> r.mip_base) : r.layer_count;
    for (uint32_t m = 0; m < r.mip_count && m < 16; ++m)
        total += uint64_t{std::max<uint32_t>(1, w >> m)} * std::max<uint32_t>(1, h >> m) *
                 (src.tex_3d ? std::max<uint32_t>(1, d >> m) : d) * 4;
    return total;
}

bool NativeExecutor::Impl::flush_binds_impl(Encoder& e) {
    const bool render = static_cast<bool>(e.rpass);
    if (!render && !e.cpass) return true;
    note_bound_bgl_shader_hashes_for(this, e);
    if (!e.dirty_binds && !e.snap_volatile) return true;
    std::vector<BoundUses>& bound = e.flush_bound;  // per-draw scratch (keeps its capacity)
    bound.clear();
    std::array<int, Encoder::kBindSlots> bound_of{};
    bound_of.fill(-1);
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask >> g & 1u) || !e.want[g].usage) continue;
        bound_of[g] = static_cast<int>(bound.size());
        bound.push_back(BoundUses{g, &e.want[g].usage->m, &e.want[g].offsets});
    }
    // Buffer bindings the pipeline never references that touch another binding of the same buffer: bound
    // to a dummy (no snapshot, no alias copy); writable ones it never writes keep their reads cacheable.
    std::array<std::vector<uint32_t>, Encoder::kBindSlots>& drops = e.flush_drops;
    for (std::vector<uint32_t>& d : drops) d.clear();
    std::array<BgUses, Encoder::kBindSlots>& masked = e.flush_masked;  // read only where `touched` set it
    uint8_t drop_mask = 0;
    if (const ShaderBindingAccess* acc = bound.empty() ? nullptr : active_access(e)) {
        bool any_w = false;
        for (const BoundUses& b : bound) any_w = any_w || b.uses->any_writable;
        if (any_w || (render && !e.scope.empty())) {
            uint8_t touched = 0;
            for (BoundUses& b : bound) {
                const BgUsage& u = *e.want[b.group].usage;
                for (uint32_t ui = 0; ui < u.m.uses.size(); ++ui) {
                    const ResUse& r = u.m.uses[ui];
                    if (r.entry >= u.entries.size()) continue;
                    const BindingAccess a = acc->of(b.group, u.entries[r.entry].binding);
                    if (a == BindingAccess::Written) continue;
                    if (a == BindingAccess::Read) {
                        if (!use_writable(r.kind)) continue;
                        if (!(touched >> b.group & 1u)) masked[b.group] = u.m;
                        touched |= static_cast<uint8_t>(1u << b.group);
                        masked[b.group].uses[ui].never_written = true;
                        ++stats.usage_never_written_uses;
                        continue;
                    }
                    if (r.texture && (ui >= u.src.size() || !u.src[ui].has_dummy_entry)) continue;
                    bool hit = render && e.scope.conflicts(r);
                    for (const BoundUses& o : bound) {
                        if (hit) break;
                        const std::vector<ResUse>& ov = e.want[o.group].usage->m.uses;
                        for (uint32_t oj = 0; oj < ov.size() && !hit; ++oj)
                            hit = !(o.group == b.group && oj == ui) && uses_touch(r, ov[oj]) &&
                                  (use_writable(r.kind) || use_writable(ov[oj].kind));
                    }
                    if (!hit) continue;
                    if (!(touched >> b.group & 1u)) masked[b.group] = u.m;
                    touched |= static_cast<uint8_t>(1u << b.group);
                    masked[b.group].uses[ui].res = nullptr;  // out of every conflict check
                    masked[b.group].uses[ui].kind = r.texture ? UseKind::Sampled : UseKind::Uniform;
                    drops[b.group].push_back(ui);
                    drop_mask |= static_cast<uint8_t>(1u << b.group);
                }
            }
            for (BoundUses& b : bound) {
                if (!(touched >> b.group & 1u)) continue;
                BgUses& m = masked[b.group];
                m.any_writable = false;
                for (const ResUse& r : m.uses) m.any_writable = m.any_writable || (r.res && use_writable(r.kind));
                b.uses = &m;
            }
        }
    }
    BindPlan plan = bound.empty() ? BindPlan{} : plan_binds(bound, e.scope, render);
    if (!options.usage_snapshots && !plan.snapshots.empty()) {
        // Snapshots are opt-in (ExecutorOptions::usage_snapshots). Off, only small ones are taken where
        // nothing cheaper fixes the conflict: in a render draw, and in a dispatch for a buffer range the
        // dispatch does not write (the aliasing pass copies overlapping buffer ranges and texture read sides
        // itself). The rest stay bound as themselves; scope_violation skips what Dawn would still reject.
        std::vector<SnapshotUse> kept;
        for (const SnapshotUse& sn : plan.snapshots) {
            const ResUse& r = bound[sn.group].uses->uses[sn.use];
            if (!render && (r.texture || sn.volatile_)) {
                ++stats.usage_snapshots_off;
                continue;
            }
            const uint64_t cost = snapshot_cost(e, bound, sn);
            if (cost > options.usage_snapshot_cap) {
                ++stats.usage_snapshot_over_cap;
                ++stats.usage_snapshots_off;
                continue;
            }
            if (e.snap_budget_used + cost > options.usage_snapshot_budget) {
                ++stats.usage_snapshot_over_budget;
                ++stats.usage_snapshots_off;
                continue;
            }
            e.snap_budget_used += cost;
            ++stats.usage_small_snapshots;
            kept.push_back(sn);
        }
        plan.snapshots = std::move(kept);
        if (plan.snapshots.empty() && !plan.scope_conflict) plan.split = false;
    }
    if (!render && !plan.snapshots.empty()) {
        // A big read-only range against a small writable one: the writer runs on a scratch copy instead
        // (resolve_buffer_aliases), so the big range is not copied.
        const uint64_t align = storage_offset_align ? storage_offset_align : 1;
        auto writer_twinnable = [&](const BoundUses& rb, const ResUse& r) {
            if (r.texture || !r.size) return false;
            bool any = false;
            for (const BoundUses& wb : bound) {
                if (!wb.uses || !wb.uses->any_writable) continue;
                for (const ResUse& w : wb.uses->uses) {
                    if (!use_writable(w.kind) || !uses_conflict(r, w)) continue;
                    if (w.texture || !prefer_writer_twin(r.size, w.size)) return false;
                    const uint64_t wo = use_offset(w, wb.dyn);
                    if (w.size < 4 || (align > 1 && (wo % align) != 0)) return false;
                    auto bit = bg_infos.find(e.want[wb.group].group.Get());
                    if (bit == bg_infos.end() || bit->second->group.Get() != e.want[wb.group].group.Get()) return false;
                    any = true;
                }
            }
            return any;
        };
        std::vector<SnapshotUse> kept;
        for (const SnapshotUse& sn : plan.snapshots)
            if (!writer_twinnable(bound[sn.group], bound[sn.group].uses->uses[sn.use])) kept.push_back(sn);
        if (kept.size() != plan.snapshots.size()) {
            stats.usage_snapshots_to_writer_twin += plan.snapshots.size() - kept.size();
            plan.snapshots = std::move(kept);
            if (plan.snapshots.empty() && !plan.scope_conflict) plan.split = false;
        }
    }
    std::array<wgpu::BindGroup, Encoder::kBindSlots> subst{};
    std::array<std::vector<uint32_t>, Encoder::kBindSlots>& subst_dyn = e.flush_subst_dyn;  // read only where subst is set
    // Per bound group: uses bound from a snapshot (scratch; entries past bound.size() are stale, never read).
    std::vector<std::vector<uint8_t>>& snapped = e.flush_snapped;
    if (snapped.size() < bound.size()) snapped.resize(bound.size());
    for (size_t gi = 0; gi < bound.size(); ++gi) snapped[gi].assign(bound[gi].uses->uses.size(), 0);
    bool volatile_now = false;
    // Every snapshot a reusable, still valid buffer snapshot (and no render scope conflict): no copy, no split.
    bool all_hit = plan.split && !plan.scope_conflict && !plan.snapshots.empty();
    for (const SnapshotUse& sn : plan.snapshots) {
        if (!all_hit) break;
        const BgUsage& u = *e.want[bound[sn.group].group].usage;
        const ResUse& r = u.m.uses[sn.use];
        const uint64_t off = use_offset(r, &e.want[bound[sn.group].group].offsets);
        all_hit = !sn.volatile_ && !r.texture && u.src[sn.use].buffer && r.size &&
                  e.snap_lookup(u.src[sn.use].buffer.Get(), off, r.size);
    }
    if (plan.split || drop_mask) {
        if (plan.split) {
            if (plan.scope_conflict) ++stats.usage_scope_splits;
            if (!plan.snapshots.empty() && !all_hit) ++stats.usage_snapshot_splits;
            if (render && e.cont_discards) ++stats.usage_split_discards;
            if (!all_hit) e.end_segment();
        }
        // The snapshots, between the two halves: per group, its entries with the snapshot ones replaced
        // (and the unreferenced ones by dummies, which need no copy).
        std::unordered_map<std::string, uint32_t> tex_slots;
        uint32_t buf_slot = 0, dummy_w = 0, dummy_r = 0;
        for (uint32_t gi = 0; gi < bound.size(); ++gi) {
            const uint32_t g = bound[gi].group;
            const BgUsage& u = *e.want[g].usage;
            std::vector<wgpu::BindGroupEntry> entries;
            std::vector<uint32_t> dyn = e.want[g].offsets;
            bool any = false;
            for (const SnapshotUse& sn : plan.snapshots) {
                if (sn.group != gi) continue;
                if (entries.empty()) entries = u.entries;
                const uint32_t ei = u.m.uses[sn.use].entry;
                if (ei >= entries.size() || !snapshot_use(e, u, sn.use, dyn, entries[ei], tex_slots, buf_slot, sn.volatile_)) {
                    ++stats.usage_snapshot_skipped;
                    continue;
                }
                snapped[gi][sn.use] = 1;
                any = true;
                volatile_now = volatile_now || sn.volatile_;
            }
            for (uint32_t ui : drops[g]) {
                const ResUse& r = u.m.uses[ui];
                if (entries.empty()) entries = u.entries;
                if (r.texture) {
                    const BgSnapSrc& s = u.src[ui];
                    const uint64_t owner = reinterpret_cast<uintptr_t>(u.layout.Get()) ^ (uint64_t{g} << 48);
                    entries[r.entry].textureView = dummy_resource(s.dummy_entry, owner).view;
                    ++stats.usage_unref_dummies;
                    any = true;
                    continue;
                }
                const bool w = use_writable(r.kind);
                const uint64_t need = std::max<uint64_t>(256, (r.min_size + 255) & ~uint64_t{255});
                wgpu::BindGroupEntry& en = entries[r.entry];
                en.buffer = unref_dummy(w, w ? dummy_w++ : dummy_r++, need);
                en.offset = 0;
                en.size = need;
                if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
                ++stats.usage_unref_dummies;
                any = true;
            }
            if (!any) continue;
            if (!drops[g].empty()) ++stats.usage_unref_groups;
            wgpu::BindGroupDescriptor bd{};
            bd.label = {"pg-subst", WGPU_STRLEN};
            bd.layout = u.layout;
            bd.entryCount = entries.size();
            bd.entries = entries.data();
            subst[g] = device.CreateBindGroup(&bd);
            // The substitute stays visible to the buffer / texture aliasing pass (resolve_buffer_aliases).
            auto oit = bg_infos.find(e.want[g].group.Get());
            if (oit != bg_infos.end() && oit->second->group.Get() == e.want[g].group.Get() && subst[g]) {
                auto ni = std::make_shared<BgInfo>(*oit->second);
                ni->group = subst[g];
                ni->entries = entries;
                for (BgBufInfo& b : ni->bufs) {
                    const wgpu::BindGroupEntry& en = entries[b.entry];
                    if (en.buffer.Get() == b.buffer.Get()) continue;
                    b.buffer = en.buffer;
                    b.offset = en.offset;
                    b.size = en.size == wgpu::kWholeSize ? en.buffer.GetSize() - en.offset : en.size;
                }
                ni->texs.erase(std::remove_if(ni->texs.begin(), ni->texs.end(),
                                              [&](const BgTexInfo& t) {
                                                  return entries[t.entry].textureView.Get() != t.meta.view.Get();
                                              }),
                               ni->texs.end());
                e.subst_bg_infos[subst[g].Get()] = std::move(ni);
            }
            subst_dyn[g] = std::move(dyn);
        }
        if (plan.split && !all_hit) {
            if (render) e.resume_render();
            else e.resume_compute();
        }
    }
    if (render && !bound.empty()) {
        // What the draw binds after the snapshots and dummies: anything Dawn would still reject skips the
        // draw (nothing of it encoded; its groups stay dirty for the next one). Dummies have res == null.
        const ScopeViolation v = scope_violation(bound, &snapped);
        if (v != ScopeViolation::None) {
            count_scope_skip(v, false);
            return false;
        }
    }
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        const uint8_t bit = static_cast<uint8_t>(1u << g);
        if (!(e.want_mask & bit)) continue;
        const bool use_subst = static_cast<bool>(subst[g]);
        if (!(e.dirty_binds & bit) && !use_subst && !(e.subst_applied & bit)) continue;
        const wgpu::BindGroup& grp = use_subst ? subst[g] : e.want[g].group;
        const std::vector<uint32_t>& dyn = use_subst ? subst_dyn[g] : e.want[g].offsets;
        if (render) e.set_render_bind_group(g, grp, dyn.size(), dyn.data());
        else cset(e, g, grp, dyn.data(), dyn.size());
        if (use_subst) e.subst_applied |= bit;
        else e.subst_applied &= static_cast<uint8_t>(~bit);
        e.repl[g].clear();
        if (use_subst && bound_of[g] >= 0) {
            const std::vector<uint8_t>& sp = snapped[static_cast<size_t>(bound_of[g])];
            for (uint32_t ui = 0; ui < sp.size(); ++ui)
                if (sp[ui]) e.repl[g].push_back(ui);
            for (uint32_t d : drops[g]) e.repl[g].push_back(d);
        }
        // A group with dummies is only right for this pipeline: a pipeline change re-encodes it.
        if (use_subst && !drops[g].empty()) e.drop_applied |= bit;
        else e.drop_applied &= static_cast<uint8_t>(~bit);
        if (render && bound_of[g] >= 0) {
            const BgUses& m = e.want[g].usage->m;
            for (uint32_t ui = 0; ui < m.uses.size(); ++ui) {
                bool snapped = false;
                if (use_subst) {
                    for (const SnapshotUse& sn : plan.snapshots)
                        snapped = snapped || (sn.group == static_cast<uint32_t>(bound_of[g]) && sn.use == ui);
                    for (uint32_t d : drops[g]) snapped = snapped || d == ui;
                }
                if (!snapped) e.scope.add(m.uses[ui]);
            }
        }
    }
    e.dirty_binds = 0;
    e.snap_volatile = volatile_now;
    return true;
}

void NativeExecutor::Impl::bind_compute_fit_dummies(Encoder& e) {
    static const FitDummies kNone;
    if (!e.active_compute || !e.compute_valid) return bind_fit_dummies(e, kNone);
    auto it = compute_pipelines.find(*e.active_compute);
    bind_fit_dummies(e, it != compute_pipelines.end() ? it->second.fit : kNone);
}

// RemappedSetBindGroupCommand.run: `if (!ctl.pass) return`.
void NativeExecutor::Impl::apply_remapped(Encoder& e, const RemapResult& r) {
    if (!e.rpass && !e.cpass) return;
    if (stats.v1_bind_groups > 0) alias_scratch_contents_for(this).mark_tracked_bg(r.group.Get());
    e.bind(0, r.group, {}, r.usage);
    e.invalid_binds &= ~1u;  // a valid group 0 replaces an invalid one
    if (e.rpass) e.group0_bound = true;  // _recordPassBindGroup
    e.bound_groups |= 1u;
}

void NativeExecutor::Impl::remap_reset_compute() {
    remap.compute_pipe = 0;
    remap.compute_valid = false;
    remap.compute_auto = false;
    remap.had_explicit_compute = false;
    remap.group0_compute = false;
    remap.has_last_compute = false;
}

void NativeExecutor::Impl::remap_reset_render() {
    remap.render_pipe = 0;
    remap.render_auto = false;
    remap.group0_render = false;
    remap.has_last_render = false;
}

void NativeExecutor::Impl::remap_pass_boundary(bool begin) {
    remap.mode = begin ? 1 : 0;
    remap_reset_compute();
    remap_reset_render();
}

void NativeExecutor::Impl::remap_set_render_pipeline(uint32_t id) {
    remap.mode = 1;
    remap_reset_compute();
    remap.render_pipe = id;
    auto it = render_pipelines.find(id);
    remap.render_auto = it != render_pipelines.end() && it->second.auto_meta.remap;
    remap.group0_render = false;
}

void NativeExecutor::Impl::remap_set_compute_pipeline(uint32_t id) {
    remap.mode = 2;
    remap_reset_render();
    remap.had_explicit_compute = true;
    remap.compute_pipe = id;
    remap.compute_valid = compute_pipelines.count(id) != 0;
    auto it = compute_meta.find(id);
    remap.compute_auto = remap.compute_valid && it != compute_meta.end() && it->second.remap;
    remap.group0_compute = false;
}

// SetBindGroup2 of group 0: true = the command was replaced (the original is not run).
bool NativeExecutor::Impl::remap_set_group0(Encoder& e, const SetBindGroup2Cmd& c) {
    const Group0Src src{c.bind_group_id, c.desc, c.offsets};
    if (remap.mode == 2) {
        remap.last_compute = src;
        remap.has_last_compute = true;
        if (remap.compute_valid && remap.compute_auto) {
            auto mit = compute_meta.find(remap.compute_pipe);
            const RemapResult r = get_remapped(e, true, remap.compute_pipe, mit->second, c.bind_group_id, c.desc, c.offsets);
            remap.group0_compute = true;
            if (r.status == RemapResult::Status::Ok) {
                apply_remapped(e, r);
                return true;
            }
            if (r.status == RemapResult::Status::Empty) return true;
            if (r.status == RemapResult::Status::Invalid) {  // never encoded: the draws / dispatches are skipped
                e.invalid_binds |= 1u;
                return true;
            }
        }
    } else if (remap.mode == 1) {
        remap.last_render = src;
        remap.has_last_render = true;
        if (remap.render_auto) {
            auto pit = render_pipelines.find(remap.render_pipe);
            if (pit != render_pipelines.end()) {
                const RemapResult r =
                    get_remapped(e, false, remap.render_pipe, pit->second.auto_meta, c.bind_group_id, c.desc, c.offsets);
                remap.group0_render = true;
                if (r.status == RemapResult::Status::Ok) {
                    apply_remapped(e, r);
                    return true;
                }
                if (r.status == RemapResult::Status::Empty) return true;  // NoopRenderGroup0Command
                if (r.status == RemapResult::Status::Invalid) {
                    e.invalid_binds |= 1u;
                    return true;
                }
            } else {
                remap.group0_render = true;
            }
        }
    } else {
        remap.last_render = src;
        remap.has_last_render = true;
        remap.last_compute = src;
        remap.has_last_compute = true;
    }
    return false;
}

// A draw / dispatch of an auto-layout pipeline with no group 0 set yet in this pass binds the
// remap of the last group 0 the stream bound (or none: dummies).
void NativeExecutor::Impl::remap_before_draw(Encoder& e) {
    remap.mode = 1;
    remap_reset_compute();
    if (!remap.render_auto || remap.group0_render) return;
    auto pit = render_pipelines.find(remap.render_pipe);
    const Group0Src none;
    const Group0Src& src = remap.has_last_render ? remap.last_render : none;
    remap.group0_render = true;
    if (pit == render_pipelines.end()) return;
    const RemapResult r = get_remapped(e, false, remap.render_pipe, pit->second.auto_meta, src.id, src.desc, src.dyn);
    if (r.status == RemapResult::Status::Ok) apply_remapped(e, r);
    else if (r.status == RemapResult::Status::Invalid) e.invalid_binds |= 1u;
}

void NativeExecutor::Impl::remap_before_dispatch(Encoder& e) {
    if (!remap.compute_auto || remap.group0_compute) return;
    auto mit = compute_meta.find(remap.compute_pipe);
    const Group0Src none;
    const Group0Src& src = remap.has_last_compute ? remap.last_compute : none;
    remap.group0_compute = true;
    if (mit == compute_meta.end()) return;
    const RemapResult r = get_remapped(e, true, remap.compute_pipe, mit->second, src.id, src.desc, src.dyn);
    if (r.status == RemapResult::Status::Ok) apply_remapped(e, r);
    else if (r.status == RemapResult::Status::Invalid) e.invalid_binds |= 1u;
}

}  // namespace playgta6::gpu::native_exec
