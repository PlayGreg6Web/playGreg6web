// NativeExecutor::Impl translation unit: native_exec_pass_encode.cpp
#include "gpu/native_exec/native_executor_encoder.h"
#include "gpu/native_exec/alias_scratch_content_cache.h"
#include "gpu/native_exec/cube_array_pack.h"
#include "gpu/native_exec/pipeline_compile_policy.h"

namespace playgta6::gpu::native_exec {

namespace {
static constexpr const char* kOcclusionFoldWgsl = R"(
struct Entry { dst: u32, first: u32, count: u32, flags: u32 }
@group(0) @binding(0) var<storage, read> pool: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> entries: array<Entry>;
@group(0) @binding(2) var<storage, read_write> results: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> slots: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&entries)) { return; }
  let e = entries[id.x]; var lo = 0u; var hi = 0u;
  if ((e.flags & 1u) == 0u) { lo = results[e.dst].x; hi = results[e.dst].y; }
  for (var i = 0u; i < e.count; i++) { let v = pool[slots[e.first + i]]; let s = lo + v.x; hi = hi + v.y + select(0u, 1u, s < lo); lo = s; }
  if ((e.flags & 2u) != 0u) { lo = select(0u, 1u, lo != 0u || hi != 0u); hi = 0u; }
  results[e.dst] = vec2<u32>(lo, hi);
}
)";
}  // namespace

void NativeExecutor::Impl::begin_explicit_pass(Encoder& e, const BeginPassCmd& b) {
    if (show_spec) {
        PassTarget pt;
        pt.pass = frame_pass_count++;
        for (uint32_t i = 0; i < b.color_count && !pt.color_id; ++i) {
            if (b.colors[i].swapchain || b.colors[i].texture_id == 0) continue;
            pt.color_id = b.colors[i].texture_id;
            pt.color_mip = b.colors[i].base_mip;
            pt.color_layer = b.colors[i].base_layer;
        }
        if (b.has_ds && b.ds.texture_id != 0) {
            pt.depth_id = b.ds.texture_id;
            pt.depth_mip = b.ds.view.base_mip_level;
            pt.depth_layer = b.ds.view.base_array_layer;
        }
        frame_passes.push_back(pt);
    }
    if (!options.dump_targets_at.empty()) dump_note_pass(b);
    e.end_active();
    if (!options.dump_targets_at.empty()) dump_note_run_end(e.enc);
    refresh_depth_twins(e.enc, &e, &e);
    for (uint32_t i = 0; i < b.color_count; ++i) {  // a twinned or cubemap color target: its twin/pack goes stale
        auto cit = b.colors[i].swapchain ? textures.end() : textures.find(b.colors[i].texture_id);
        if (cit != textures.end() &&
            (cit->second.norm_twin.tex || cit->second.float_depth_twin.tex || cit->second.rgb9e5_twin.tex ||
             cit->second.bitcast_twin.tex || (cit->second.geom.dimension == 1 && cit->second.geom.depth_or_layers >= 6u)))
            ++cit->second.depth_gen;
    }
    if (b.has_ds && ((!b.ds.depth_read_only && b.ds.depth_load_op != 0) ||
                     (!b.ds.stencil_read_only && b.ds.stencil_load_op != 0))) {
        auto wit = textures.find(b.ds.texture_id);
        if (wit != textures.end()) ++wit->second.depth_gen;
    }
    std::array<AttachmentSize, kGpuMaxColorAttachments> sizes{};
    RenderPassPlan plan;
    plan.color_count = b.color_count;
    for (uint32_t i = 0; i < b.color_count; ++i) {
        plan.colors[i].texture_id = b.colors[i].texture_id;
        sizes[i] = b.colors[i].swapchain ? AttachmentSize{stream_w, stream_h} : b.colors[i].size;
    }
    plan.has_depth_stencil = b.has_ds;
    // Attachments of different sizes: proxies keep them all where they can (plan_attachment_proxies).
    uint32_t proxyable = 0;
    std::array<const TextureEntry*, kGpuMaxColorAttachments> reals{};
    for (uint32_t i = 0; i < b.color_count; ++i) {
        const ColorAtt& c = b.colors[i];
        if (c.texture_id == 0 || c.swapchain) continue;
        auto it = textures.find(c.texture_id);
        if (it == textures.end()) continue;
        const TextureEntry& t = it->second;
        const bool copy_out_ok = c.store == StoreOp::Discard || (t.usage & 0x2u) != 0;  // CopyDst
        if (t.geom.dimension == 1 && t.sample_count == 1 && copy_out_ok) {
            proxyable |= 1u << i;
            reals[i] = &t;
        }
    }
    std::optional<AttachmentProxyPlan> proxy_plan = plan_attachment_proxies(plan, sizes, b.ds_size, proxyable, ds_proxyable(b));
    const uint32_t dropped = proxy_plan ? 0 : drop_mismatched_colors(plan, sizes, b.ds_size);
    // sanitizeRenderPassAttachments reference size: first color with a known size, else depth.
    AttachmentSize ref{};
    for (uint32_t i = 0; i < b.color_count; ++i)
        if (b.colors[i].texture_id != 0 && sizes[i].known()) { ref = sizes[i]; break; }
    if (!ref.known() && b.has_ds) ref = b.ds_size;
    if (proxy_plan) ref = proxy_plan->pass;
    bool drop_ds = b.has_ds && ref.known() && b.ds_size.known() && !(b.ds_size == ref) && !(proxy_plan && proxy_plan->proxy_ds);
    if ((dropped || drop_ds || proxy_plan) && attachment_size_notes < 6) {
        ++attachment_size_notes;
        std::string m = "[native_exec] render pass attachments of different sizes (";
        m += proxy_plan ? "proxied" : "dropped";
        m += "): colors";
        for (uint32_t i = 0; i < b.color_count; ++i)
            m += " " + std::to_string(b.colors[i].texture_id) + ":" + std::to_string(sizes[i].width) + "x" +
                 std::to_string(sizes[i].height) + "/" + std::to_string(b.colors[i].fmt);
        if (b.has_ds)
            m += "; depth " + std::to_string(b.ds.texture_id) + ":" + std::to_string(b.ds_size.width) + "x" +
                 std::to_string(b.ds_size.height) + "/" + std::to_string(b.ds_fmt);
        m += "; proxyable " + std::to_string(proxyable);
        std::fprintf(stderr, "%s\n", m.c_str());
    }

    std::array<wgpu::RenderPassColorAttachment, kGpuMaxColorAttachments> colors{};
    for (uint32_t i = 0; i < b.color_count; ++i) {
        const ColorAtt& c = b.colors[i];
        if (c.texture_id == 0 || (dropped & (1u << i))) {
            if (dropped & (1u << i)) ++stats.render_pass_dropped_colors;
            continue;
        }
        if (proxy_plan && (proxy_plan->proxied >> i & 1u)) {
            const TextureEntry& t = *reals[i];
            Encoder::AttachmentProxy px;
            px.real = t.texture;
            px.mip = c.base_mip;
            px.layer = c.base_layer;
            px.w = proxy_plan->copy[i].width;
            px.h = proxy_plan->copy[i].height;
            px.store = c.store != StoreOp::Discard;
            wgpu::TextureView pv;
            px.proxy = attachment_proxy(t.geom.format, c.fmt, i, proxy_plan->pass, &pv);
            if (!px.proxy || !pv) {  // cannot happen for a valid view; the attachment is left out
                ++stats.render_pass_dropped_colors;
                continue;
            }
            if (c.load != LoadOp::Clear) e.proxy_copy(px, false);  // e has no open pass (end_active above)
            colors[i].view = pv;
            colors[i].loadOp = c.load == LoadOp::Clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
            colors[i].storeOp = wgpu::StoreOp::Store;
            if (c.load == LoadOp::Clear) colors[i].clearValue = {c.clear.r, c.clear.g, c.clear.b, c.clear.a};
            e.proxies.push_back(std::move(px));
            ++stats.render_pass_proxied_colors;
            continue;
        }
        if (c.swapchain) {
            colors[i] = swapchain_attachment(e.target, c.load, c.store, c.clear);
        } else {
            colors[i].view = c.view;
            colors[i].loadOp = c.load == LoadOp::Clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
            colors[i].storeOp = c.store == StoreOp::Discard ? wgpu::StoreOp::Discard : wgpu::StoreOp::Store;
            if (c.load == LoadOp::Clear) colors[i].clearValue = {c.clear.r, c.clear.g, c.clear.b, c.clear.a};
        }
    }
    wgpu::RenderPassDepthStencilAttachment ds{};
    wgpu::RenderPassDescriptor rp{};
    rp.colorAttachmentCount = b.color_count;
    rp.colorAttachments = colors.data();
    if (b.has_ds && !drop_ds) {
        const GpuRenderPassDepthStencilAttachment& d = b.ds;
        auto lop = [](uint8_t v) {
            return v == 1 ? wgpu::LoadOp::Load : v == 2 ? wgpu::LoadOp::Clear : wgpu::LoadOp::Undefined;
        };
        auto sop = [](uint8_t v) {
            return v == 1 ? wgpu::StoreOp::Store : v == 2 ? wgpu::StoreOp::Discard : wgpu::StoreOp::Undefined;
        };
        ds.view = (proxy_plan && proxy_plan->proxy_ds) ? setup_depth_proxy(e, b, *proxy_plan) : b.ds_view;
        if (d.depth_load_op != 0 && !d.depth_read_only) {
            ds.depthLoadOp = lop(d.depth_load_op);
            ds.depthStoreOp = sop(d.depth_store_op);
            if (ds.depthLoadOp == wgpu::LoadOp::Clear) {
                const double c = std::min(1.0, std::max(0.0, finite_or(d.depth_clear_value, 1)));
                ds.depthClearValue = static_cast<float>(or_zero(c));
            }
        }
        if (d.stencil_load_op != 0 && !d.stencil_read_only) {
            ds.stencilLoadOp = lop(d.stencil_load_op);
            ds.stencilStoreOp = sop(d.stencil_store_op);
            if (ds.stencilLoadOp == wgpu::LoadOp::Clear) ds.stencilClearValue = d.stencil_clear_value;
        }
        if (d.depth_read_only) ds.depthReadOnly = true;
        if (d.stencil_read_only) ds.stencilReadOnly = true;
        rp.depthStencilAttachment = &ds;
    } else if (drop_ds) {
        ++stats.render_pass_dropped_colors;
    }
    wgpu::PassTimestampWrites tw{};
    if (timer_pass(e, d3d12_guest::GpuPassKind::Render, lookahead_hash(e, e.idx + 1, false), &tw))
        rp.timestampWrites = &tw;
    e.seg_begin(tw, rp.timestampWrites != nullptr, lookahead_hash(e, e.idx + 1, false));
    if (!occ_pool && probe_on()) ensure_occlusion_pool();
    rp.occlusionQuerySet = occ_pool;  // guest occlusion queries count this pass's draws (occ_before_draw)
    e.reset_render_pass_state();
    e.rpass = e.enc.BeginRenderPass(&rp);
    e.render_pass_opened = true;
    e.explicit_pass = true;
    e.set_continuation(colors.data(), b.color_count, rp.depthStencilAttachment);
    e.pass_fmt = pass_formats_of(b, dropped, b.has_ds && !drop_ds);
    // BeginRenderPassCommand.run: the pass's target size is the sanitized reference size, else the
    // swapchain size (swapchain target) or the static attachment size.
    if (ref.known()) e.explicit_size = ref;
    else e.explicit_size = std::nullopt;
    if (proxy_plan && !(proxy_plan->area == proxy_plan->pass)) {
        // D3D12 draws only inside every attachment: the scissor stays within the shared region.
        e.render_area = proxy_plan->area;
        const std::array<uint32_t, 4> r{0, 0, proxy_plan->area.width, proxy_plan->area.height};
        e.set_scissor_rect(r[0], r[1], r[2], r[3]);
        e.scissor = r;
    }
    // A new pass resets the compute filter state (_preparePassCommandsForFlush).
    e.had_explicit_compute = false;
    e.compute_valid = false;
}

std::array<uint32_t, 4> NativeExecutor::Impl::clamp_to_area(std::array<uint32_t, 4> r, AttachmentSize a) {
    r[0] = std::min(r[0], a.width);
    r[1] = std::min(r[1], a.height);
    r[2] = std::min(r[2], a.width - r[0]);
    r[3] = std::min(r[3], a.height - r[1]);
    return r;
}

wgpu::Texture NativeExecutor::Impl::attachment_proxy(uint8_t format, uint8_t view_format, uint32_t slot, AttachmentSize size,
                                   wgpu::TextureView* view) {
    const uint64_t key = uint64_t{size.width & 0xffffu} | uint64_t{size.height & 0xffffu} << 16 |
                         uint64_t{format} << 32 | uint64_t{view_format} << 40 | uint64_t{slot & 0xffu} << 48;
    if (auto it = att_proxies.find(key); it != att_proxies.end()) {
        *view = it->second.second;
        return it->second.first;
    }
    if (att_proxies.size() >= 64) att_proxies.clear();
    const wgpu::TextureFormat vf = wgpu_format(view_format ? view_format : format);
    wgpu::TextureDescriptor td{};
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst |
               (format_is_depth(format) ? wgpu::TextureUsage::TextureBinding : wgpu::TextureUsage::None);
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {size.width, size.height, 1};
    td.format = wgpu_format(format);
    if (vf != td.format) {
        td.viewFormatCount = 1;
        td.viewFormats = &vf;
    }
    wgpu::Texture t = device.CreateTexture(&td);
    if (!t) return nullptr;
    wgpu::TextureViewDescriptor vd{};
    vd.format = vf;
    vd.dimension = wgpu::TextureViewDimension::e2D;
    vd.mipLevelCount = 1;
    vd.arrayLayerCount = 1;
    *view = t.CreateView(&vd);
    ++stats.render_pass_proxy_textures;
    att_proxies.emplace(key, std::make_pair(t, *view));
    return t;
}

void NativeExecutor::Impl::run_cmd(Encoder& e, const PassCmd& cmd) {
    if (e.idx == 0 && e.cmds && (!deferred_render.empty() || !deferred_compute.empty()) &&
        (dump_wanted_now() || scheduled_capture_frame_active(options.screenshot_at, frame_count, scene_entered, scene_frames_seen, kSceneFrameBit))) {
        auto sz = [](const ShaderRef& s) -> uint64_t { return !s ? 0u : (s->worker_code_bytes ? s->worker_code_bytes : s->code.size()); };
        auto kick = [&](const ShaderRef& s) { return use_shader_workers && shader_on_worker(s, /*priority=*/true); };
        prekick_capture_frame_warm_pipelines(*e.cmds, kMaxShaderWorkerBacklog, [&](const PassCmd& c) -> bool {
            if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) return prekick_capture_deferred_slot(deferred_render, sp->id, sz, kick);
            if (const auto* sc = std::get_if<SetComputePipelineCmd>(&c)) return prekick_capture_deferred_slot(deferred_compute, sc->id, sz, kick);
            return false;
        });
        deferred_pump_dirty = true;
        pump_deferred();
    }
    const uint64_t t0 = now_ns();
    run_cmd_body(e, cmd);
    const size_t k = cmd.index();
    stats.pass_cmd_ns[k] += now_ns() - t0;
    ++stats.pass_cmd_count[k];
}

void NativeExecutor::Impl::run_cmd_body(Encoder& e, const PassCmd& cmd) {
    if (const auto* b = std::get_if<BeginPassBox>(&cmd)) {
        remap_pass_boundary(true);
        begin_explicit_pass(e, **b);
    } else if (std::get_if<EndPassCmd>(&cmd)) {
        remap_pass_boundary(false);
        if (e.rpass || e.keep_kind == 1) e.end_active();  // EndRenderPass: `if (ctl.passKind === 'render') ctl.endPass()`
        e.explicit_pass = false;
        e.had_explicit_compute = false;
        e.compute_valid = false;
    } else if (const auto* sp = std::get_if<SetPipelineCmd>(&cmd)) {
        auto it = render_pipelines.find(sp->id);
        if (it != render_pipelines.end() && it->second.deferred) {
            settle_budgeted(it->second);
            it = render_pipelines.find(sp->id);
        }
        remap_set_render_pipeline(sp->id);
        e.ensure_render();
        e.active_pipeline = sp->id;
        e.dirty_binds |= e.drop_applied;
        e.had_explicit_compute = false;
        e.compute_valid = false;
        const wgpu::RenderPipeline* plp = &sp->at_packet;
        if (it != render_pipelines.end()) {
            if (!it->second.pending && !it->second.failed) {
                note_pipe_use(it->second);
                plp = &it->second.pipeline;
            } else {
                plp = resolve_budgeted(it->second);
            }
        }
        e.variant_blocked = false;
        if (plp && *plp && it != render_pipelines.end() && e.pass_fmt.known) {
            // The pipeline must have the attachment state of the pass it is drawn into.
            const VariantPick vp = pipeline_variant(sp->id, it->second, e.pass_fmt);
            if (vp.block) {
                e.variant_blocked = true;
            } else if (vp.v) {
                if (const wgpu::RenderPipeline* p = resolve_budgeted(*vp.v)) {
                    plp = p;
                } else {
                    // Still compiling past the budget, or failed: the base pipeline would not match the pass.
                    if (vp.v->failed) {
                        note_variant_problem("variant failed", sp->id, it->second, e.pass_fmt);
                        ++stats.pipeline_variants_failed;
                    }
                    e.variant_blocked = true;
                }
            }
        }
        if (e.variant_blocked) plp = nullptr;
        if (!plp) {
            // Still compiling past the budget (or failed): draw_allowed() drops the draws.
        } else if (*plp) {
            e.set_render_pipeline(*plp);
            e.cur_rpipe = *plp;
        } else {
            ++stats.op_errors;  // SetPipeline: render pipeline not found
        }
        if (e.seg_open) e.seg_switch(it != render_pipelines.end() ? it->second.perf_hash : 0, d3d12_guest::GpuPassKind::Render);
    } else if (const auto* vb = std::get_if<SetVertexBufferCmd>(&cmd)) {
        e.ensure_render();
        auto it = buffers.find(vb->id);
        if (it != buffers.end()) {
            e.set_vertex_buffer(vb->slot, it->second.buffer, vb->offset, wgpu::kWholeSize);
            if (vb->slot < e.vbs.size()) e.vbs[vb->slot] = {it->second.buffer, vb->offset};
        }
    } else if (const auto* ib = std::get_if<SetIndexBufferCmd>(&cmd)) {
        e.ensure_render();
        auto it = buffers.find(ib->id);
        if (it != buffers.end()) {
            const wgpu::IndexFormat f = ib->format == 1 ? wgpu::IndexFormat::Uint32 : wgpu::IndexFormat::Uint16;
            e.set_index_buffer(it->second.buffer, f, ib->offset, wgpu::kWholeSize);
            e.ib = it->second.buffer;
            e.ib_format = f;
            e.ib_offset = ib->offset;
        }
    } else if (const auto* d = std::get_if<DrawCmd>(&cmd)) {
        e.had_explicit_compute = false;
        e.compute_valid = false;
        if (e.keep_kind == 1) e.ensure_render();
        remap_before_draw(e);
        if (draw_ready(e)) {
            occ_before_draw(e);
            const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
            const auto draw = [&] {
                e.rpass.Draw(d->vertex_count, clamp_draw_instances(d->vertex_count, d->instance_count),
                             d->first_vertex, d->first_instance);
            };
            draw();
            if (probe >= 0) probe_end(e, probe, draw);
            if (!options.dump_inputs.empty())
                inputs_note(e, "draw", d->vertex_count, d->instance_count, d->first_vertex, 0, d->first_instance, nullptr, 0);
            ++stats.draws;
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
            if (!options.dump_targets_at.empty())
                dump_note_work(e, false, "v" + std::to_string(d->vertex_count) + "x" + std::to_string(d->instance_count));
        }
    } else if (const auto* di = std::get_if<DrawIndexedCmd>(&cmd)) {
        e.had_explicit_compute = false;
        e.compute_valid = false;
        if (e.keep_kind == 1) e.ensure_render();
        remap_before_draw(e);
        if (draw_ready(e)) {
            occ_before_draw(e);
            const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
            const auto draw = [&] {
                e.rpass.DrawIndexed(di->index_count, clamp_draw_instances(di->index_count, di->instance_count),
                                    di->first_index, di->base_vertex, di->first_instance);
            };
            draw();
            if (probe >= 0) probe_end(e, probe, draw);
            if (!options.dump_inputs.empty())
                inputs_note(e, "indexed", di->index_count, di->instance_count, di->first_index, di->base_vertex,
                            di->first_instance, nullptr, 0);
            ++stats.draws;
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
            if (!options.dump_targets_at.empty())
                dump_note_work(e, false, "i" + std::to_string(di->index_count) + "x" + std::to_string(di->instance_count));
        }
    } else if (const auto* in = std::get_if<IndirectCmd>(&cmd)) {
        auto it = buffers.find(in->id);
        if (it == buffers.end()) {
            ++stats.op_errors;  // indirect buffer not found
            return;
        }
        if (in->kind == 2) {
            if (dispatch_pipeline_skipped(e)) return;
            if (!options.watch_dispatch.empty()) watch_dispatch_call(e, &it->second.buffer, in->offset, nullptr, nullptr);
            spill_isolate_before(e);
            if (!prepare_dispatch(e)) {
                note_mesh_output_dispatch(e, false);
                return;
            }
            e.cpass.DispatchWorkgroupsIndirect(it->second.buffer, in->offset);
            note_mesh_output_dispatch(e, true);
            ++stats.dispatches;
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, true);
            note_dispatch_dummies(e);
            ++sub_indirect;
            note_sub_dispatch(e.active_compute, 0, true);
            note_float_depth_storage_writes(e);
            if (!options.dump_targets_at.empty()) dump_note_dispatch(e);
            if (!options.dump_targets_at.empty()) dump_note_work(e, true);
            alias_post_dispatch(e);
            spill_isolate_after(e);
        } else {
            e.had_explicit_compute = false;
            e.compute_valid = false;
            if (e.keep_kind == 1) e.ensure_render();
            remap_before_draw(e);
            if (draw_ready(e)) {
                occ_before_draw(e);
                const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
                const auto draw = [&] {
                    if (in->kind == 1) e.rpass.DrawIndexedIndirect(it->second.buffer, in->offset);
                    else e.rpass.DrawIndirect(it->second.buffer, in->offset);
                };
                draw();
                if (probe >= 0) probe_end(e, probe, draw);
                if (!options.dump_inputs.empty())
                    inputs_note(e, in->kind == 1 ? "indexed-indirect" : "indirect", 0, 0, 0, 0, 0, &it->second.buffer,
                                in->offset);
                ++stats.draws;
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
                if (!options.dump_targets_at.empty()) dump_note_work(e, false, in->kind == 1 ? "indexed-indirect" : "indirect");
                ++sub_indirect;
            }
        }
    } else if (const auto* sc = std::get_if<SetComputePipelineCmd>(&cmd)) {
        auto it = compute_pipelines.find(sc->id);
        if (it != compute_pipelines.end() && it->second.deferred) {
            settle_budgeted(it->second);
            it = compute_pipelines.find(sc->id);
        }
        remap_set_compute_pipeline(sc->id);
        e.ensure_compute();
        const bool pipe_changed = !e.active_compute || *e.active_compute != sc->id;
        e.active_compute = sc->id;
        e.dirty_binds |= e.drop_applied;
        if (pipe_changed && e.want_mask) {
            bool any_w = false;
            for (uint32_t g = 0; g < Encoder::kBindSlots; ++g)
                if ((e.want_mask >> g & 1u) && e.want[g].usage && e.want[g].usage->m.any_writable) { any_w = true; break; }
            if (any_w) e.dirty_binds |= e.want_mask;
        }
        e.had_explicit_compute = true;
        e.compute_valid = it != compute_pipelines.end();
        e.compute_pending_hash = 0;
        e.compute_pending = false;
        e.compute_failed = false;
        e.compute_quarantined_hash = 0;
        if (!options.quarantine.empty()) {
            auto qh = compute_hash.find(sc->id);
            if (qh != compute_hash.end() && options.quarantine.contains(qh->second))
                e.compute_quarantined_hash = qh->second;
        }
        if (e.compute_valid) {
            const wgpu::ComputePipeline* cp = nullptr;
            if (!it->second.pending && !it->second.failed) {
                note_pipe_use(it->second);
                cp = &it->second.pipeline;
            } else {
                cp = resolve_budgeted(it->second);
            }
            if (cp) {
                e.set_compute_pipeline(*cp);
                e.cur_cpipe = *cp;
            } else {
                e.compute_valid = false;
                e.compute_failed = it->second.failed;
                e.compute_pending = !e.compute_failed;
                e.compute_pending_hash = compute_hash_of(sc->id);
            }
        }
        if (e.seg_open) {
            auto hit = compute_hash.find(sc->id);
            e.seg_switch(hit != compute_hash.end() ? hit->second : 0, d3d12_guest::GpuPassKind::Compute);
        }
    } else if (const auto* dc = std::get_if<DispatchCmd>(&cmd)) {
        if (dispatch_pipeline_skipped(e)) return;
        // validateComputeDispatch
        if (dc->x == 0 || dc->y == 0 || dc->z == 0) {
            ++stats.dispatches_skipped;
            return;
        }
        uint32_t x = dc->x, y = dc->y, z = dc->z;
        if (x > max_workgroups_per_dim || y > max_workgroups_per_dim || z > max_workgroups_per_dim) {
            ++stats.dispatches_clamped;
            x = std::min(x, max_workgroups_per_dim);
            y = std::min(y, max_workgroups_per_dim);
            z = std::min(z, max_workgroups_per_dim);
        }
        if (clamp_dispatch_groups(&x, &y, &z)) ++stats.dispatches_clamped;
        if (!options.watch_dispatch.empty()) {
            const uint32_t want[3] = {dc->x, dc->y, dc->z}, got[3] = {x, y, z};
            watch_dispatch_call(e, nullptr, 0, want, got);
        }
        spill_isolate_before(e);
        if (!prepare_dispatch(e)) {
            note_mesh_output_dispatch(e, false);
            return;
        }
        e.cpass.DispatchWorkgroups(x, y, z);
        note_mesh_output_dispatch(e, true);
        ++stats.dispatches;
        ++sub_direct;
        note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, true);
        note_dispatch_dummies(e);
        note_float_depth_storage_writes(e);
        if (!options.dump_targets_at.empty()) dump_note_dispatch(e);
        if (!options.dump_targets_at.empty()) dump_note_work(e, true);
        note_sub_dispatch(e.active_compute, uint64_t{x} * y * z, false);
        if (uint64_t{x} * y * z > sub_max_groups) {
            sub_max_groups = uint64_t{x} * y * z;
            sub_max_groups_key = sub_pipe_key(e.active_compute);
        }
        alias_post_dispatch(e);
        spill_isolate_after(e);
    } else if (const auto* vp = std::get_if<ViewportCmd>(&cmd)) {
        if (!e.rpass && e.keep_kind != 1) return;
        const auto ts = e.target_size();
        const Viewport c = clamp_viewport_to_target(vp->vp, ts ? ts->width : 0, ts ? ts->height : 0);
        const std::array<float, 6> v{static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.width),
                                     static_cast<float>(c.height), static_cast<float>(c.min_depth),
                                     static_cast<float>(c.max_depth)};
        if (e.rpass) e.set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]);
        e.viewport = v;
    } else if (const auto* sr = std::get_if<ScissorCmd>(&cmd)) {
        if (!e.rpass && e.keep_kind != 1) return;
        const auto ts = e.target_size();
        const Rect c = clamp_scissor_to_target(sr->x, sr->y, sr->w, sr->h, ts ? ts->width : 0, ts ? ts->height : 0);
        std::array<uint32_t, 4> r{static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                                  static_cast<uint32_t>(c.width), static_cast<uint32_t>(c.height)};
        if (e.render_area) r = clamp_to_area(r, *e.render_area);
        if (e.rpass) e.set_scissor_rect(r[0], r[1], r[2], r[3]);
        e.scissor = r;
    } else if (const auto* bc = std::get_if<BlendConstantCmd>(&cmd)) {
        if (!e.rpass && e.keep_kind != 1) return;
        const wgpu::Color color{bc->r, bc->g, bc->b, bc->a};
        if (e.rpass) e.set_blend_constant(color);
        e.blend = color;
    } else if (const auto* st = std::get_if<StencilRefCmd>(&cmd)) {
        if (!e.rpass && e.keep_kind != 1) return;
        if (e.rpass) e.set_stencil_reference(st->ref);
        e.stencil_ref = st->ref;
    } else if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&cmd)) {
        if (bg->invalid) {  // Dawn rejected the group: never encoded (not even through the remap)
            ++stats.skip_invalid_bind_group_sets;
            if ((e.rpass || e.cpass || e.keep_kind) && bg->group < 32) e.invalid_binds |= 1u << bg->group;
            return;
        }
        if (bg->group < 32) {
            e.invalid_binds &= ~(1u << bg->group);
            if (bg->view_dim_dummy) e.view_dim_binds |= 1u << bg->group;
            else e.view_dim_binds &= ~(1u << bg->group);
            if (bg->group < e.sample_type_groups.size()) {
                e.sample_type_groups[bg->group] = bg->sample_type_dummies;
                if (bg->sample_type_dummies) e.sample_type_binds |= 1u << bg->group;
                else e.sample_type_binds &= ~(1u << bg->group);
            }
        }
        if (e.keep_kind && !e.rpass && !e.cpass &&
            (bg->group >= Encoder::kBindSlots ||
             (bg->group == 0 &&
              ((remap.mode == 1 && remap.render_auto) || (remap.mode == 2 && remap.compute_auto))))) {
            if (e.keep_kind == 1) e.ensure_render();
            else if (e.keep_kind == 2) e.ensure_compute();
        }
        if (bg->group == 0 && remap_set_group0(e, *bg)) return;  // layout:'auto' remap
        if (!e.rpass && !e.cpass && !e.keep_kind) return;  // `if (!ctl.pass) return`
        if (!bg->bind_group) {  // a group of an over-limit layout: only a fitted pipeline can use it (remap)
            ++stats.over_limit_binds_skipped;
            return;
        }
        if (stats.v1_bind_groups > 0) alias_scratch_contents_for(this).mark_tracked_bg(bg->bind_group.Get());
        e.bind(bg->group, bg->bind_group, bg->offsets, bg->usage);
        if (bg->group == 0) e.group0_bound = true;
        if (bg->group < 8) e.bound_groups |= static_cast<uint8_t>(1u << bg->group);
        if (bg->group > 0 && bg->group < kFitMaxGroups) {
            Encoder::StreamGroup& sg = e.stream_groups[bg->group];
            sg.group = bg->bind_group;
            sg.offsets.assign(bg->offsets.begin(), bg->offsets.end());  // keeps the slot's capacity
            sg.usage = bg->usage;
            e.overridden &= static_cast<uint8_t>(~(1u << bg->group));
        }
    } else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&cmd)) {
        // `this.bindGroups.get(id) || cmd.bindGroup`; a missing group is a validation error.
        auto it = bind_groups.find(b1->id);
        wgpu::BindGroup bg = it != bind_groups.end() ? it->second : b1->at_packet;
        if (!bg) {
            ++stats.op_errors;  // bind group not found
            return;
        }
        if (!e.rpass && !e.cpass) {
            if (compute_bind_groups.count(b1->id)) e.ensure_compute();
            else e.ensure_render();
        }
        if (invalid_bind_group_ids.count(b1->id)) {  // Dawn rejected the group: never encoded
            ++stats.skip_invalid_bind_group_sets;
            if (b1->group < 32) e.invalid_binds |= 1u << b1->group;
            return;
        }
        if (b1->group < 32) e.invalid_binds &= ~(1u << b1->group);
        alias_scratch_contents_for(this).mark_untracked_bg(bg.Get());
        e.bind(b1->group, bg, {}, nullptr);
        if (b1->group == 0) e.group0_bound = true;
        if (b1->group < 8) e.bound_groups |= static_cast<uint8_t>(1u << b1->group);
        if (b1->group > 0 && b1->group < kFitMaxGroups) {
            e.stream_groups[b1->group] = {bg, {}, nullptr};
            e.overridden &= static_cast<uint8_t>(~(1u << b1->group));
        }
    } else if (const auto* rb = std::get_if<ReadbackCmd>(&cmd)) {
        e.end_for_copy();  // _recordReadbackCopy: pc.endPass(); the title's state survives
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::Readback);
        record_readback_copy(e.enc, rb->req);
    } else if (const auto* ct = std::get_if<CopyTextureCmd>(&cmd)) {
        e.end_for_copy();
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::TitleCopy);
        record_texture_copy(e.enc, *ct);
    } else if (const auto* cb = std::get_if<CopyBufferCmd>(&cmd)) {
        e.end_for_copy();
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::TitleCopy);
        record_buffer_copy(e.enc, *cb);
        if (cb->dst.buffer) {
            e.note_write(cb->dst.buffer.Get(), cb->copy.dst_offset, cb->copy.size);
            alias_scratch_contents_for(this).write_tracker().note_write(cb->dst.buffer.Get(), cb->copy.dst_offset,
                                                                        cb->copy.size);
        }
    } else if (const auto* qc = std::get_if<QueryCmd>(&cmd)) {
        run_query(e, *qc);
    } else if (const auto* rq = std::get_if<ResolveQueryCmd>(&cmd)) {
        e.end_active();
        resolve_query(e, *rq);
        if (rq->dst) {
            e.note_write(rq->dst.Get(), rq->r.dst_offset, uint64_t{rq->r.count} * 8);
            alias_scratch_contents_for(this).write_tracker().note_write(rq->dst.Get(), rq->r.dst_offset,
                                                                        uint64_t{rq->r.count} * 8);
        }
    }
}

bool NativeExecutor::Impl::ensure_occlusion_pool() {
    if (occ_pool && occ_pool_resolve && occ_fold_pipeline) return true;
    wgpu::QuerySetDescriptor qd{};
    qd.type = wgpu::QueryType::Occlusion;
    qd.count = kOcclusionPoolSlots;
    occ_pool = device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor bd{};
    bd.size = uint64_t{kOcclusionPoolSlots} * 8;
    bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::Storage;
    occ_pool_resolve = device.CreateBuffer(&bd);
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {kOcclusionFoldWgsl, WGPU_STRLEN};
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    md.label = {"playgta6-occlusion-fold", WGPU_STRLEN};
    wgpu::ComputePipelineDescriptor cd{};
    cd.compute.module = device.CreateShaderModule(&md);
    cd.compute.entryPoint = {"main", 4};
    occ_fold_pipeline = device.CreateComputePipeline(&cd);
    return occ_pool && occ_pool_resolve && occ_fold_pipeline;
}

// The storage of a guest query heap: occlusion results (zero until a query ends) or a timestamp set.
void NativeExecutor::Impl::create_query_set(const GpuCreateQuerySetPayload& c) {
    if (c.count == 0 || c.count > kOcclusionPoolSlots) {
        ++stats.query_unsupported;
        return;
    }
    auto qs = std::make_shared<GuestQuerySet>();
    qs->kind = c.kind;
    qs->count = c.count;
    wgpu::BufferDescriptor bd{};
    bd.size = uint64_t{c.count} * 8;
    if (c.kind == GpuQuerySetKind::Occlusion && ensure_occlusion_pool()) {
        bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
        qs->results = device.CreateBuffer(&bd);
    } else if (c.kind == GpuQuerySetKind::Timestamp && features.timestamp_query) {
        wgpu::QuerySetDescriptor qd{};
        qd.type = wgpu::QueryType::Timestamp;
        qd.count = c.count;
        qs->stamps = device.CreateQuerySet(&qd);
        bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
        qs->resolve = device.CreateBuffer(&bd);
    } else {
        ++stats.query_unsupported;  // no timestamp-query on this device (or an unknown kind)
        return;
    }
    query_sets[c.id] = std::move(qs);
    ++stats.query_sets_created;
}

// Before a draw in the active render pass: the active occlusion queries count it, in a pool slot begun
// at the first such draw of this pass segment (ended by occ_seg_close when the segment ends or the set
// of active queries changes).
void NativeExecutor::Impl::occ_before_draw(Encoder& e) {
    if (e.occ.empty() || e.occ_seg_open || !e.rpass) return;
    if (e.occ_used >= kOcclusionPoolSlots) {
        for (GuestOcclusionQuery& q : e.occ) {
            if (!q.lost) ++stats.query_pool_exhausted;
            q.lost = true;
        }
        return;
    }
    for (GuestOcclusionQuery& q : e.occ) q.slots.push_back(e.occ_used);
    e.rpass.BeginOcclusionQuery(e.occ_used);
    ++e.occ_used;
    e.occ_seg_open = true;
    ++stats.query_occlusion_segments;
}

void NativeExecutor::Impl::run_query(Encoder& e, const QueryCmd& c) {
    const GuestQuerySet& qs = *c.set;
    if (c.q.index >= qs.count) {
        ++stats.query_unsupported;
        return;
    }
    if (qs.kind == GpuQuerySetKind::Timestamp) {
        if (c.q.op == 1 && c.q.type == 2) write_timestamp(e, qs, c.q.index);
        else ++stats.query_unsupported;
        return;
    }
    if (c.q.type > 1) {
        ++stats.query_unsupported;
        return;
    }
    auto it = std::find_if(e.occ.begin(), e.occ.end(),
                           [&](const GuestOcclusionQuery& q) { return q.set == c.set && q.index == c.q.index; });
    if ((c.q.op == 0) == (it != e.occ.end())) {
        ++stats.query_unsupported;  // a begin of an active query, an end of one not begun
        return;
    }
    e.occ_seg_close();  // the next draw counts for the new set of active queries
    if (c.q.op == 0) {
        GuestOcclusionQuery q;
        q.set = c.set;
        q.index = c.q.index;
        q.binary = c.q.type == 1;
        e.occ.push_back(std::move(q));
        ++stats.query_begins;
        return;
    }
    e.occ_done.push_back(std::move(*it));
    e.occ.erase(it);
    ++stats.query_ends;
}

// A timestamp at this point of the stream: inside the pass with timestamps-inside-passes, else in an
// empty compute pass between the two halves of the split pass (or between passes).
void NativeExecutor::Impl::write_timestamp(Encoder& e, const GuestQuerySet& qs, uint32_t index) {
    if ((e.rpass || e.cpass) && features.timestamp_inside_passes) {
        if (e.rpass) e.rpass.WriteTimestamp(qs.stamps, index);
        else e.cpass.WriteTimestamp(qs.stamps, index);
        ++stats.query_timestamps;
        return;
    }
    const bool render = static_cast<bool>(e.rpass), compute = static_cast<bool>(e.cpass);
    if (render || compute) {
        e.end_segment();
        ++stats.query_timestamp_splits;
    }
    wgpu::PassTimestampWrites tw{};
    tw.querySet = qs.stamps;
    tw.beginningOfPassWriteIndex = index;
    tw.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
    wgpu::ComputePassDescriptor cd{};
    cd.timestampWrites = &tw;
    e.enc.BeginComputePass(&cd).End();
    if (render) e.resume_render();
    else if (compute) e.resume_compute();
    ++stats.query_timestamps;
}

// Folds this encoder's ended occlusion queries (with `active`, also what the active one counted so
// far: it goes on adding in the next encoder) into their heaps' results. No pass may be open.
void NativeExecutor::Impl::occ_fold(Encoder& e, bool active) {
    std::vector<GuestOcclusionQuery> todo = std::move(e.occ_done);
    e.occ_done.clear();
    if (active) {
        for (GuestOcclusionQuery& q : e.occ) {
            todo.push_back(q);
            q.reset = false;
            q.slots.clear();
        }
        occ_carry = e.occ;
    }
    // The encoder is about to be submitted: the next one starts the pool over.
    const uint32_t used = e.occ_used;
    if (active) e.occ_used = 0;
    if (todo.empty()) return;
    // Per heap, its entries {result index, first of its slots, slot count, flags} and their slot lists; a later
    // begin of the same query replaces an earlier one (whose result it would overwrite anyway).
    struct Group {
        GuestQuerySet* set;
        std::vector<uint32_t> words, slots;
    };
    std::vector<Group> groups;
    for (size_t i = 0; i < todo.size(); ++i) {
        const GuestOcclusionQuery& q = todo[i];
        if (q.lost || !q.set || !q.set->results) continue;
        bool superseded = false;
        for (size_t j = i + 1; j < todo.size() && !superseded; ++j)
            superseded = todo[j].set == q.set && todo[j].index == q.index && todo[j].reset;
        if (superseded) continue;
        auto g = std::find_if(groups.begin(), groups.end(), [&](const Group& x) { return x.set == q.set.get(); });
        if (g == groups.end()) g = groups.insert(groups.end(), Group{q.set.get(), {}, {}});
        g->words.insert(g->words.end(), {q.index, static_cast<uint32_t>(g->slots.size()),
                                         static_cast<uint32_t>(q.slots.size()),
                                         (q.reset ? 1u : 0u) | (q.binary ? 2u : 0u)});
        g->slots.insert(g->slots.end(), q.slots.begin(), q.slots.end());
    }
    if (groups.empty()) return;
    if (used > 0) e.enc.ResolveQuerySet(occ_pool, 0, used, occ_pool_resolve, 0);
    wgpu::ComputePassEncoder pass = e.enc.BeginComputePass();
    pass.SetPipeline(occ_fold_pipeline);
    for (Group& g : groups) {
        const std::vector<uint32_t>& words = g.words;
        if (g.slots.empty()) g.slots.push_back(0);  // a binding cannot be empty
        wgpu::BufferDescriptor bd{};
        bd.size = words.size() * sizeof(uint32_t);
        bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer entries = device.CreateBuffer(&bd);
        queue.WriteBuffer(entries, 0, words.data(), bd.size);
        wgpu::BufferDescriptor sd{};
        sd.size = (g.slots.size() * sizeof(uint32_t) + 15) & ~uint64_t{15};
        sd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer slot_list = device.CreateBuffer(&sd);
        queue.WriteBuffer(slot_list, 0, g.slots.data(), g.slots.size() * sizeof(uint32_t));
        GuestQuerySet* set = g.set;
        wgpu::BindGroupEntry be[4] = {};
        be[0].binding = 0;
        be[0].buffer = occ_pool_resolve;
        be[0].size = uint64_t{kOcclusionPoolSlots} * 8;
        be[1].binding = 1;
        be[1].buffer = entries;
        be[1].size = bd.size;
        be[2].binding = 2;
        be[2].buffer = set->results;
        be[2].size = uint64_t{set->count} * 8;
        be[3].binding = 3;
        be[3].buffer = slot_list;
        be[3].size = sd.size;
        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = occ_fold_pipeline.GetBindGroupLayout(0);
        bgd.entryCount = 4;
        bgd.entries = be;
        pass.SetBindGroup(0, device.CreateBindGroup(&bgd));
        pass.DispatchWorkgroups(static_cast<uint32_t>((words.size() / 4 + 63) / 64));
    }
    pass.End();
}

// ResolveQueryData: the queries' 64-bit results into the destination buffer (no pass is open).
void NativeExecutor::Impl::resolve_query(Encoder& e, const ResolveQueryCmd& c) {
    const GuestQuerySet& qs = *c.set;
    const GpuResolveQueryPayload& r = c.r;
    const uint64_t bytes = uint64_t{r.count} * 8;
    const bool type_ok = qs.kind == GpuQuerySetKind::Timestamp ? r.type == 2 : r.type <= 1;
    if (!c.dst || !type_ok || r.count == 0 || r.first > qs.count || r.count > qs.count - r.first ||
        (r.dst_offset & 7u) != 0 || r.dst_offset > c.dst_size || bytes > c.dst_size - r.dst_offset ||
        !(c.dst.GetUsage() & wgpu::BufferUsage::CopyDst)) {
        ++stats.query_unsupported;
        return;
    }
    if (qs.kind == GpuQuerySetKind::Occlusion) {
        occ_fold(e, false);
        e.enc.CopyBufferToBuffer(qs.results, uint64_t{r.first} * 8, c.dst, r.dst_offset, bytes);
    } else {
        e.enc.ResolveQuerySet(qs.stamps, r.first, r.count, qs.resolve, 0);
        e.enc.CopyBufferToBuffer(qs.resolve, 0, c.dst, r.dst_offset, bytes);
    }
    ++stats.query_resolves;
    stats.query_results_written += r.count;
}

// One outcome of a draw / dispatch against the stage hashes of the pipeline it ran (or would have run)
// with: the per-pipeline draw table of the boot report (gpu/pipeline_draw_table.h). A watched hash
// (--watch-pipeline) logs its first executed draw / dispatch.
void NativeExecutor::Impl::note_pipeline_outcome(const Encoder& e, PipelineDrawTable::Outcome outcome, bool dispatch) {
    uint64_t hashes[2] = {0, 0};
    if (dispatch) {
        if (e.active_compute) hashes[0] = compute_hash_of(*e.active_compute);
    } else if (e.active_pipeline) {
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it != render_pipelines.end()) {
            hashes[0] = it->second.vs_hash;
            hashes[1] = it->second.fs_hash;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (hashes[i] == 0 || (i == 1 && hashes[1] == hashes[0])) continue;
        if (pipeline_draw_table().record(hashes[i], outcome, dispatch, stats.present_packets))
            std::fprintf(stderr, "[native_exec] watch-pipeline %s: first %s executed at present %llu\n",
                         hash_hex(hashes[i]).c_str(), dispatch ? "dispatch" : "draw",
                         static_cast<unsigned long long>(stats.present_packets));
    }
}

// Direct and indirect dispatches share these two steps. A dispatch is dropped before anything is encoded when
// its compute shader is quarantined or its pipeline was not set (unknown, still compiling past the budget,
// failed).
bool NativeExecutor::Impl::dispatch_pipeline_skipped(Encoder& e) {
    if (e.had_explicit_compute && e.compute_quarantined_hash) {
        note_quarantined(e.compute_quarantined_hash, true);
        note_pipeline_outcome(e, PipelineDrawTable::Outcome::Quarantined, true);
        note_mesh_output_dispatch(e, false);
        return true;
    }
    if (e.had_explicit_compute && !e.compute_valid) {
        ++stats.dispatches_skipped;
        note_mesh_output_dispatch(e, false);
        if (e.compute_failed) {
            note_pipeline_failed(e.compute_pending_hash, true);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelineFailed, true);
        } else if (e.compute_pending) {
            note_pipeline_pending(e.compute_pending_hash, true);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelinePending, true);
        }
        return true;
    }
    return false;
}

// G66: a draw after a dropped mesh stage dispatch is dropped too (mesh_output_model.h).
void NativeExecutor::Impl::note_mesh_output_dispatch(const Encoder& e, bool ran) {
    if (!e.active_compute) return;
    auto it = compute_pipelines.find(*e.active_compute);
    if (it != compute_pipelines.end()) mesh_output_gate.dispatch(it->second.mesh_output, ran);
}

// Dispatch watch (dispatch_watch_model.h): logs a watched compute shader's dispatch with its arguments and
// the buffers its groups bind, read back right before it. The pass ends here, the copies follow in the same
// encoder, everything so far is submitted and waited for, and the pass continues with the same state.
std::unordered_map<uint64_t, uint64_t> watch_calls;       // compute hash -> dispatches seen
    std::unordered_map<std::string, uint64_t> watch_digests;  // "<hash> <binding label>" -> last read-back digest
    uint32_t NativeExecutor::Impl::watch_buffer_id(const wgpu::Buffer& b) const {
    for (const auto& kv : buffers)
        if (kv.second.buffer.Get() == b.Get()) return kv.first;
    return 0;  // not a title buffer (a dummy, snapshot or scratch copy)
}

void NativeExecutor::Impl::watch_dispatch_call(Encoder& e, const wgpu::Buffer* indirect, uint64_t indirect_offset, const uint32_t* want,
                             const uint32_t* got) {
    const uint64_t hash = e.active_compute ? compute_hash_of(*e.active_compute) : 0;
    if (std::find(options.watch_dispatch.begin(), options.watch_dispatch.end(), hash) == options.watch_dispatch.end())
        return;
    remap_before_dispatch(e);  // group 0 of a remapped pipeline is what the dispatch binds
    const uint64_t call = ++watch_calls[hash];
    char head[160];
    std::snprintf(head, sizeof head, "[dispatch-watch] cs 0x%016llx call %llu present %llu",
                  static_cast<unsigned long long>(hash), static_cast<unsigned long long>(call),
                  static_cast<unsigned long long>(stats.present_packets));
    std::string line = head;
    struct Src {
        wgpu::Buffer buf;
        WatchCopy c;
        uint64_t at = 0;  // in the staging buffer
        std::string label;
    };
    std::vector<Src> srcs;
    uint64_t staging_bytes = 0;
    const auto add = [&](const wgpu::Buffer& b, uint64_t off, uint64_t size, std::string label) {
        WatchCopy c;
        if (!b || !(b.GetUsage() & wgpu::BufferUsage::CopySrc) ||
            !watch_copy_range(b.GetSize(), off, size, kDispatchWatchCopyCap, &c)) {
            line += "\n  " + label + " (not read)";
            return;
        }
        srcs.push_back({b, c, staging_bytes, std::move(label)});
        staging_bytes += (c.size + 255) & ~uint64_t{255};
    };
    if (indirect) {
        line += " indirect buf " + std::to_string(watch_buffer_id(*indirect)) + " +" + std::to_string(indirect_offset) +
                " (size " + std::to_string(indirect->GetSize()) + ")";
        add(*indirect, indirect_offset, 12, "args");
    } else if (want && got) {
        char d[96];
        std::snprintf(d, sizeof d, " direct %u %u %u -> %u %u %u", want[0], want[1], want[2], got[0], got[1], got[2]);
        line += d;
    }
    for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
        if (!(e.want_mask & (1u << g))) continue;
        const auto& w = e.want[g];
        auto it = bg_infos.find(w.group.Get());
        std::string dyn;
        for (uint32_t o : w.offsets) dyn += (dyn.empty() ? "" : ",") + std::to_string(o);
        line += " g" + std::to_string(g) + "[dyn " + (dyn.empty() ? std::string("-") : dyn) + "]";
        if (it == bg_infos.end() || !it->second) {
            line += "?";
            continue;
        }
        for (const BgBufInfo& bi : it->second->bufs) {
            const uint64_t off = watch_bound_offset(bi.offset, bi.dyn_rank, w.offsets);
            add(bi.buffer, off, bi.size,
                "g" + std::to_string(g) + " b" + std::to_string(bi.binding) + " buf " +
                    std::to_string(watch_buffer_id(bi.buffer)) + "/" + std::to_string(bi.buffer.GetSize()) + " +" +
                    std::to_string(bi.offset) + (bi.dyn_rank >= 0 ? "+dyn" + std::to_string(off - bi.offset) : "") +
                    " size " + std::to_string(bi.size) + (bi.writable ? " rw" : ""));
        }
    }
    std::vector<uint8_t> data;
    if (staging_bytes) {
        wgpu::BufferDescriptor bd{};
        bd.size = staging_bytes;
        bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer staging = device.CreateBuffer(&bd);
        const bool open = static_cast<bool>(e.cpass);
        if (open) e.end_segment();
        for (const Src& sc : srcs) e.enc.CopyBufferToBuffer(sc.buf, sc.c.offset, staging, sc.at, sc.c.size);
        e.submit_now();
        std::string err;
        if (map_read(staging, staging_bytes, &err)) {
            const auto* m = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(staging_bytes)));
            data.assign(m, m + staging_bytes);
            staging.Unmap();
        } else {
            line += " (read-back failed: " + err + ")";
        }
        if (open) e.resume_compute();
    }
    for (const Src& sc : srcs) {
        if (data.empty()) break;
        const uint8_t* p = data.data() + sc.at;
        const uint64_t digest = watch_fnv1a(p, static_cast<size_t>(sc.c.size));
        char d[40];
        std::snprintf(d, sizeof d, " fnv %016llx", static_cast<unsigned long long>(digest));
        line += "\n  " + sc.label + d;
        uint64_t& last = watch_digests[std::to_string(hash) + " " + sc.label];
        if (sc.label == "args" || last != digest) line += watch_words(p, static_cast<size_t>(sc.c.size), kDispatchWatchPrintWords);
        else line += " (same)";
        last = digest;
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    std::fflush(stderr);
}

// The group 0 remap, then the bind groups and buffer aliases, in the order both dispatch kinds need them.
// False = the dispatch is dropped (blocked binds or compute scope).
bool NativeExecutor::Impl::dispatch_needs_stale_twin_refresh(const Encoder& e) const {
    const auto& cube_pack = cube_array_pack_for(this);
    const bool has_cubes = cube_pack.has_active_layers() && static_cast<bool>(cube_pack.cube_view());
    if (rgb9e5_twin_sources.empty() && float_depth_twin_sources.empty() && bitcast_twin_sources.empty() && !has_cubes)
        return false;
    auto reads_any_view = [&](const TextureEntry& t, uint32_t slot) -> bool {
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g)) || !e.want[g].usage) continue;
            for (const wgpu::BindGroupEntry& en : e.want[g].usage->entries) {
                if (!en.textureView) continue;
                for (const TextureEntry::TwinView& tv : t.twin_views)
                    if (tv.slot == slot && tv.view.Get() == en.textureView.Get()) return true;
            }
        }
        return false;
    };
    const uint32_t kRgb9e5Slot = static_cast<uint32_t>(kDepthReadCount) + 2u;
    for (uint32_t tid : rgb9e5_twin_sources) {
        auto it = textures.find(tid);
        if (it == textures.end()) continue;
        const TextureEntry& t = it->second;
        if (t.rgb9e5_twin.tex && t.rgb9e5_twin.gen != t.depth_gen && reads_any_view(t, kRgb9e5Slot)) return true;
    }
    const uint32_t kFloatDepthSlot = static_cast<uint32_t>(kDepthReadCount) + 1u;
    for (uint32_t tid : float_depth_twin_sources) {
        auto it = textures.find(tid);
        if (it == textures.end()) continue;
        const TextureEntry& t = it->second;
        if (t.float_depth_twin.tex && t.float_depth_twin.gen != t.depth_gen && reads_any_view(t, kFloatDepthSlot))
            return true;
    }
    const uint32_t kBitcastSlot = static_cast<uint32_t>(kDepthReadCount) + 3u;
    for (uint32_t tid : bitcast_twin_sources) {
        auto it = textures.find(tid);
        if (it != textures.end() && it->second.bitcast_twin.tex && it->second.bitcast_twin.gen != it->second.depth_gen &&
            reads_any_view(it->second, kBitcastSlot))
            return true;
    }
    if (has_cubes) {
        const void* cv = cube_pack.cube_view().Get();
        bool binds_cube = false;
        for (uint32_t g = 0; g < Encoder::kBindSlots && !binds_cube; ++g) {
            if (!(e.want_mask & (1u << g)) || !e.want[g].usage) continue;
            for (const wgpu::BindGroupEntry& en : e.want[g].usage->entries) {
                if (en.textureView && en.textureView.Get() == cv) { binds_cube = true; break; }
            }
        }
        if (binds_cube && cube_pack.has_stale_layers([&](const CubePackLayerState& st, CubePackSource* out) -> bool {
                auto it = textures.find(st.resource_id);
                if (it == textures.end() || !it->second.texture) return false;
                const TextureEntry& t = it->second;
                out->content_gen = t.depth_gen;
                out->texture = (t.geom.format == 14u && st.dxgi_format == cube_array_heap::kDxgiFormatR9G9B9E5 &&
                                t.rgb9e5_twin.tex)
                                   ? t.rgb9e5_twin.tex
                                   : t.texture;
                return static_cast<bool>(out->texture);
            })) {
            return true;
        }
    }
    return false;
}

bool NativeExecutor::Impl::prepare_dispatch(Encoder& e) {
    if (e.keep_kind == 2) e.ensure_compute();
    remap_before_dispatch(e);
    if (invalid_binds_block(e, true)) return false;
    // Guard against a stale group-0 bind group whose BGL differs from the compute pipeline's
    // explicit pipeline layout: letting Dawn encode it invalidates the entire CommandBuffer (#3380).
    if (e.active_compute && e.compute_valid && (e.want_mask & 1u) != 0 && e.want[0].usage &&
        e.want[0].usage->layout) {
        auto cit = compute_pipelines.find(*e.active_compute);
        if (cit != compute_pipelines.end() && cit->second.expected_g0_bgl &&
            cit->second.expected_g0_bgl.Get() != e.want[0].usage->layout.Get()) {
            static uint32_t logged = 0;
            if (logged < 8) {
                ++logged;
                std::fprintf(stderr,
                             "[native-exec] skipped compute dispatch with group-0 BGL mismatch (cs=0x%016llx)\n",
                             static_cast<unsigned long long>(cit->second.vs_hash));
            }
            ++stats.dispatches_skipped;
            return false;
        }
    }
    if (e.cpass && dispatch_needs_stale_twin_refresh(e)) e.end_for_copy();
    e.ensure_compute();
    compute_pass_split_before(e);
    time_split_before(e, true);
    restore_compute_pipeline(e);
    if (!e.cur_cpipe) { ++stats.dispatches_skipped; return false; }
    bind_compute_fit_dummies(e);
    if (!flush_binds_impl(e)) {
        ++stats.dispatches_skipped;
        return false;
    }
    resolve_buffer_aliases(e);
    if (compute_scope_blocked(e)) {
        alias_post_dispatch(e);
        return false;
    }
    note_bound_writes(e);
    return true;
}

// The key of the pass that is about to open: the pipeline its first SetPipeline /
// SetComputePipeline selects (a pass can only be timed as a whole; WebGPU has no timestamp
// writes inside a pass). Render pipelines count under the fragment shader's hash (else the
// vertex shader's), compute pipelines under the compute shader's; 0 = no pipeline or an inline
// WGSL shader. `from` is the first command that belongs to the pass.
// The timing key of a compute pipeline: its shader hash, else (a runtime helper) its WGSL text hash.
uint64_t NativeExecutor::Impl::compute_timing_key(uint32_t id) const {
    auto it = compute_hash.find(id);
    if (it != compute_hash.end() && it->second) return it->second;
    auto in = compute_inline_hash.find(id);
    return in != compute_inline_hash.end() ? in->second : 0;
}

// `carried`: the compute pipeline the title already had set (a pass that starts at a dispatch, with no
// SetComputePipeline of its own, runs that one).
uint64_t NativeExecutor::Impl::lookahead_hash(const Encoder& e, size_t from, bool compute,
                            const std::optional<uint32_t>& carried) const {
    if (!e.cmds) return 0;
    const std::vector<PassCmd>& cmds = *e.cmds;
    for (size_t j = from; j < cmds.size(); ++j) {
        const PassCmd& c = cmds[j];
        if (std::get_if<BeginPassBox>(&c) || std::get_if<EndPassCmd>(&c) || std::get_if<ReadbackCmd>(&c) ||
            std::get_if<CopyTextureCmd>(&c) || std::get_if<CopyBufferCmd>(&c) || std::get_if<ResolveQueryCmd>(&c))
            break;
        const auto* ind = std::get_if<IndirectCmd>(&c);
        const bool compute_op = std::get_if<SetComputePipelineCmd>(&c) || std::get_if<DispatchCmd>(&c) ||
                                (ind && ind->kind == 2);
        const bool render_op = std::get_if<SetPipelineCmd>(&c) || std::get_if<SetVertexBufferCmd>(&c) ||
                               std::get_if<SetIndexBufferCmd>(&c) || std::get_if<DrawCmd>(&c) ||
                               std::get_if<DrawIndexedCmd>(&c) || (ind && ind->kind != 2);
        if (compute ? render_op : compute_op) break;
        if (compute) {
            // An inline module (a runtime helper) is timed under its text hash, not lumped under 0.
            if (const auto* sc = std::get_if<SetComputePipelineCmd>(&c)) return compute_timing_key(sc->id);
            if (carried && (std::get_if<DispatchCmd>(&c) || (ind && ind->kind == 2))) return compute_timing_key(*carried);
        } else if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) {
            auto it = render_pipelines.find(sp->id);
            return it != render_pipelines.end() ? it->second.perf_hash : 0;
        }
    }
    return 0;
}

// compute_pass_max_dispatches: before a dispatch, ends the open compute pass once it holds the limit and begins
// a new one with the same state (the bind groups are re-set by the dirty binds, the pipeline by resume_compute).
// The pass boundary is also a cut for the submit budgets (Encoder::cut), the point of the split. The new
// part is timed under the key of the pass it continues, so a pass's estimate stays parts x the average part
// (a key of its own would borrow the average of unrelated short passes and hide the cost from the budgets).
void NativeExecutor::Impl::compute_pass_split_before(Encoder& e) {
    ++e.cpass_dispatches;
    stats.compute_pass_max_dispatches = std::max<uint64_t>(stats.compute_pass_max_dispatches, e.cpass_dispatches);
    if (!compute_pass_split_wanted(options.compute_pass_max_dispatches, e.pass_ops) || !e.cpass) return;
    e.splitting_compute = true;
    e.end_segment();
    e.splitting_compute = false;
    ++stats.compute_pass_splits;
    e.resume_compute(true, e.cpass_key);
}

// spill_isolate_* lives in native_exec_present_readback.cpp (submit-split helpers).

// --gpu-time-per-dispatch: before a dispatch (compute) or a draw (render), ends the open pass and begins a
// timed one keyed to the shader about to run, so the pass timestamps land on single shaders. The commands and
// their state are unchanged (Encoder::end_segment / resume_*); only the pass boundaries move.
void NativeExecutor::Impl::time_split_before(Encoder& e, bool compute) {
    if (!options.gpu_time_per_dispatch || !time_ring) {
        ++e.pass_ops;
        return;
    }
    uint64_t key = 0;
    if (compute) {
        if (e.active_compute) key = compute_timing_key(*e.active_compute);
    } else if (e.active_pipeline) {
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it != render_pipelines.end()) key = it->second.perf_hash;
    }
    TimeSplitPass p;
    p.open = compute ? static_cast<bool>(e.cpass) : static_cast<bool>(e.rpass);
    p.timed = e.pass_timed;
    p.key = e.pass_key;
    p.ops = e.pass_ops;
    p.discards = !compute && e.cont_discards;
    const bool can_time = e.timer_slot != -1 && (e.timer_slot == -2 || time_ring->has_room());
    if (time_split_wanted(true, can_time, p, compute, key)) {
        e.end_segment();
        ++stats.timer_splits;
        if (compute) e.resume_compute(true, key);
        else e.resume_render(true, key);
    }
    ++e.pass_ops;
}

// Reserves the query pair of one pass in this submit's ring slot; false = the pass goes untimed.
bool NativeExecutor::Impl::timer_pass(Encoder& e, d3d12_guest::GpuPassKind kind, uint64_t hash, wgpu::PassTimestampWrites* out) {
    note_pass_estimate(hash, kind);
    if (!time_ring) return false;
    if (e.timer_slot == -2) {
        e.timer_slot = time_ring->begin_frame();
        if (e.timer_slot < 0) {
            ++stats.timer_frames_skipped;
            time_table->note_skipped_frame();
        }
    }
    if (e.timer_slot < 0) return false;
    uint32_t b = 0, en = 0;
    if (!time_ring->add_pass(hash, kind, &b, &en)) return false;
    out->querySet = timer_slots[static_cast<size_t>(e.timer_slot)].queries;
    out->beginningOfPassWriteIndex = b;
    out->endOfPassWriteIndex = en;
    ++e.timer_passes;
    ++stats.timer_passes;
    return true;
}

// --gpu-time-split: the executor's own passes and copies get timing rows of their own (gpu_time.h GpuHelper).
bool NativeExecutor::Impl::helper_timing_on() const { return options.gpu_time_split && time_ring != nullptr; }

// A helper pass (twin refresh): its own query pair under the helper's key; false = untimed.
bool NativeExecutor::Impl::helper_pass(Encoder* e, d3d12_guest::GpuHelper h, d3d12_guest::GpuPassKind kind, wgpu::PassTimestampWrites* tw) {
    if (!e || !helper_timing_on()) return false;
    return timer_pass(*e, kind, d3d12_guest::gpu_helper_key(h), tw);
}

// Before encoder.Finish(): resolves the slot's queries and copies them to the mappable buffer.
void NativeExecutor::Impl::timer_resolve(Encoder& e) {
    if (e.timer_slot < 0) return;
    const size_t n = time_ring->end_frame(e.timer_slot);
    if (n == 0) {
        time_ring->abandon(e.timer_slot, *time_table);
        e.timer_slot = -1;
        return;
    }
    TimerSlot& ts = timer_slots[static_cast<size_t>(e.timer_slot)];
    e.enc.ResolveQuerySet(ts.queries, 0, static_cast<uint32_t>(n * 2), ts.resolve, 0);
    e.enc.CopyBufferToBuffer(ts.resolve, 0, ts.staging, 0, n * 2 * 8);
    ++stats.timer_frames;
    e.timer_passes = n;
}

// After queue.Submit(): maps the slot; the table is fed when the GPU is done (poll / wait_idle).
void NativeExecutor::Impl::timer_collect(const Encoder& e) {
    if (e.timer_slot < 0) return;
    struct Pending {
        Impl* self;
        int slot;
        size_t count;
        uint64_t epoch;
    };
    auto* pend = new Pending{this, e.timer_slot, e.timer_passes * 2, submit_epoch};
    TimerSlot& ts = timer_slots[static_cast<size_t>(e.timer_slot)];
    ++pending_maps;
    ts.staging.MapAsync(
        wgpu::MapMode::Read, 0, pend->count * 8, wgpu::CallbackMode::AllowProcessEvents,
        [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
            Impl& s = *pd->self;
            // A device loss releases the ring and the slots (release_device_objects) before it delivers the
            // old device's maps: such a callback, or one landing after a new device built a new ring, has
            // nothing left to complete (dereferencing the reset ring was a host access violation at 0x8).
            if (pd->epoch != s.submit_epoch || !s.time_ring || !s.time_table ||
                static_cast<size_t>(pd->slot) >= s.timer_slots.size()) {
                --s.pending_maps;
                delete pd;
                return;
            }
            TimerSlot& slot = s.timer_slots[static_cast<size_t>(pd->slot)];
            if (st == wgpu::MapAsyncStatus::Success) {
                const auto* ticks = static_cast<const uint64_t*>(slot.staging.GetConstMappedRange(0, pd->count * 8));
                // Dawn resolves timestamps to nanoseconds: the period is 1.
                s.time_ring->complete(pd->slot, ticks, ticks ? pd->count : 0, 1.0, *s.time_table);
                slot.staging.Unmap();
            } else {
                s.time_ring->abandon(pd->slot, *s.time_table);
            }
            --s.pending_maps;
            delete pd;
        },
        pend);
}

// _executePresentRenderDraw: opens the lazy render pass, then skips a draw whose pipeline is
// unavailable or whose expected @group(0) bind group is not bound.
// A draw / dispatch with an invalid bind group set: skipped (encoded, it would invalidate the whole
// command buffer and black out the frame).
bool NativeExecutor::Impl::invalid_binds_block(Encoder& e, bool dispatch) {
    if (!e.invalid_binds) return false;
    ++stats.skip_invalid_bind_group;
    note_pipeline_outcome(e, PipelineDrawTable::Outcome::InvalidBindGroup, dispatch);
    if (dispatch) ++stats.dispatches_skipped;
    else ++stats.draws_skipped;
    return true;
}

// The draw is allowed and its binds are encoded (--gpu-time-per-dispatch: in a pass of its own pipeline).
bool NativeExecutor::Impl::draw_ready(Encoder& e) {
    if (!draw_allowed(e)) return false;
    time_split_before(e, false);
    return flush_binds(e);
}

bool NativeExecutor::Impl::draw_allowed(Encoder& e) {
    if (e.rpass && dispatch_needs_stale_twin_refresh(e)) {
        e.end_for_copy();
        refresh_depth_twins(e.enc, nullptr, &e);
    }
    e.ensure_render();
    if (invalid_binds_block(e, false)) return false;
    if (e.variant_blocked) {
        ++stats.draws_skipped;
        return false;
    }
    if (e.active_pipeline) {
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it == render_pipelines.end()) {
            ++stats.draws_skipped;
            ++stats.op_errors;
            return false;
        }
        if (it->second.quarantined_hash) {
            note_quarantined(it->second.quarantined_hash, false);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Quarantined, false);
            return false;
        }
        if (it->second.failed) {
            ++stats.draws_skipped;
            note_pipeline_failed(it->second.perf_hash, false);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelineFailed, false);
            return false;
        }
        if (pipe_still_pending(it->second)) {
            ++stats.draws_skipped;
            note_pipeline_pending(it->second.perf_hash, false);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelinePending, false);
            return false;
        }
        if (mesh_output_gate.draw_blocked(it->second.mesh_output)) {
            ++stats.draws_skipped;
            ++stats.mesh_draws_stale_skips;
            return false;
        }
        if (it->second.expects_group0 && !e.group0_bound) {
            ++stats.draws_skipped;
            ++stats.op_errors;
            return false;
        }
        bind_fit_dummies(e, it->second.fit);
        if (e.view_dim_binds) note_view_dim_dummy(it->second.vs_hash, it->second.fs_hash);
        if (e.sample_type_binds) note_sample_type_hints(e, it->second, it->second.auto_meta.remap, false, &it->second);
    }
    if (!e.cur_rpipe) { ++stats.draws_skipped; return false; }
    return true;
}

bool NativeExecutor::Impl::stage_owns_sample_type_binding(uint64_t hash, uint32_t group, uint32_t wgsl_binding,
                                                          uint32_t orig_binding, const ShaderEntry* shader) {
    if (shader != nullptr && shader->groups_cache) {
        return wgsl_groups_own_texture_binding(*shader->groups_cache, group, wgsl_binding);
    }
    if (hash != 0 && reflection.shader_count() != 0) {
        if (const reflect::StageRecord* rec = reflection.lookup_hash(hash)) {
            return stage_record_owns_texture_binding(*rec, group, orig_binding);
        }
    }
    return true;
}

// A draw / dispatch that bound sample-type dummies: each such entry, by the stage(s) of the pipeline
// (sample_type_hints_model.h), gated on stage binding ownership so vertex stages never receive
// spurious hints for fragment-only texture bindings. A remapped group 0 is skipped: its bindings
// are the title's, not the WGSL's (get_remapped records it: note_remap_sample_type_hint).
void NativeExecutor::Impl::note_sample_type_hints(const Encoder& e, const AsyncSlot& pipe, bool g0_remap, bool compute,
                                                  const RenderPipelineEntry* rpe) {
    const ShaderEntry* vs_sh = rpe && rpe->rebuild ? rpe->rebuild->vs.get() : nullptr;
    const ShaderEntry* fs_sh = rpe && rpe->rebuild ? rpe->rebuild->fs.get() : nullptr;
    for (uint32_t g = 0; g < e.sample_type_groups.size(); ++g) {
        if (!(e.sample_type_binds >> g & 1u) || !e.sample_type_groups[g] || (g == 0 && g0_remap)) continue;
        for (const SampleTypeDummy& d : *e.sample_type_groups[g]) {
            auto note = [&](uint64_t hash, uint8_t stage, uint32_t shift, const ShaderEntry* sh) {
                if (g == 0 && d.binding < shift) return;
                const uint32_t orig_binding = g == 0 ? d.binding - shift : d.binding;
                if (!compute && !stage_owns_sample_type_binding(hash, g, d.binding, orig_binding, sh)) return;
                if (sample_type_hints.note(hash, stage, g, orig_binding, d.format)) ++stats.sample_type_hints;
            };
            if (compute) {
                note(pipe.vs_hash, 2, pipe.vs_g0_shift, nullptr);
            } else {
                note(pipe.vs_hash, 0, pipe.vs_g0_shift, vs_sh);
                note(pipe.fs_hash, 1, pipe.fs_g0_shift, fs_sh);
            }
        }
    }
}

// A remapped group 0 that bound a dummy where the WGSL declares a float texture and the title's group has an
// integer view (RemapPicker::pick_integer_texture): the hint, by the pipeline's stage(s), gated on stage
// binding ownership. `binding` is the WGSL's (renumbered by the stage's group0_binding_shift).
void NativeExecutor::Impl::note_remap_sample_type_hint(bool compute, uint32_t pipeline_id, uint32_t binding, uint8_t format) {
    const AsyncSlot* pipe = nullptr;
    const RenderPipelineEntry* rpe = nullptr;
    if (compute) {
        if (auto it = compute_pipelines.find(pipeline_id); it != compute_pipelines.end()) pipe = &it->second;
    } else if (auto it = render_pipelines.find(pipeline_id); it != render_pipelines.end()) {
        pipe = &it->second;
        rpe = &it->second;
    }
    if (!pipe) return;
    const ShaderEntry* vs_sh = rpe && rpe->rebuild ? rpe->rebuild->vs.get() : nullptr;
    const ShaderEntry* fs_sh = rpe && rpe->rebuild ? rpe->rebuild->fs.get() : nullptr;
    auto note = [&](uint64_t hash, uint8_t stage, uint32_t shift, const ShaderEntry* sh) {
        if (binding < shift) return;
        const uint32_t orig_binding = binding - shift;
        if (!compute && !stage_owns_sample_type_binding(hash, 0, binding, orig_binding, sh)) return;
        if (sample_type_hints.note(hash, stage, 0, orig_binding, format)) ++stats.sample_type_hints;
    };
    if (compute) {
        note(pipe->vs_hash, 2, pipe->vs_g0_shift, nullptr);
    } else {
        note(pipe->vs_hash, 0, pipe->vs_g0_shift, vs_sh);
        note(pipe->fs_hash, 1, pipe->fs_g0_shift, fs_sh);
    }
}

// A dispatch (direct or indirect) that bound dummies: the view-dimension and sample-type records.
void NativeExecutor::Impl::note_dispatch_dummies(const Encoder& e) {
    if (e.view_dim_binds) {
        auto hit = e.active_compute ? compute_hash.find(*e.active_compute) : compute_hash.end();
        note_view_dim_dummy(hit != compute_hash.end() ? hit->second : 0, 0);
    }
    if (e.sample_type_binds && e.active_compute) {
        if (auto cit = compute_pipelines.find(*e.active_compute); cit != compute_pipelines.end()) {
            const auto mit = compute_meta.find(*e.active_compute);
            note_sample_type_hints(e, cit->second, mit != compute_meta.end() && mit->second.remap, true);
        }
    }
}

// A draw / dispatch that bound a view-dimension dummy, by its stage hashes (fs 0: a compute pipeline).
void NativeExecutor::Impl::note_view_dim_dummy(uint64_t vs, uint64_t fs) {
    ++stats.view_dim_dummy_uses;
    const auto key = std::make_pair(vs, fs);
    if (stats.view_dim_dummy_pipelines.size() < 64 || stats.view_dim_dummy_pipelines.count(key))
        ++stats.view_dim_dummy_pipelines[key];
}

}  // namespace playgta6::gpu::native_exec
