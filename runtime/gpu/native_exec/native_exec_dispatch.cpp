// NativeExecutor::Impl translation unit: native_exec_dispatch.cpp
#include "gpu/native_exec/native_executor_encoder.h"

namespace playgta6::gpu::native_exec {

void NativeExecutor::Impl::note_slow_packet(uint16_t opcode, uint64_t ns) {
    ++stats.slow_packets;
    stats.slow_packet_max_ns = std::max(stats.slow_packet_max_ns, ns);
    if (stats.slow_packets <= 32) {
        std::fprintf(stderr, "[native_exec] slow packet: opcode %u took %llu ms%s%s\n", static_cast<unsigned>(opcode),
                     static_cast<unsigned long long>(ns / 1000000), slow_note.empty() ? "" : "; ", slow_note.c_str());
    }
}

bool NativeExecutor::Impl::dispatch(const Packet& p) {
    if (lost || fatal || gpu_stall_stop.load(std::memory_order_relaxed)) {
        if (!ensure_device()) {
            ++stats.dropped_while_lost;
            return false;
        }
    }
    journal_record(p);
    if (p.opcode == static_cast<uint16_t>(GpuOpcode::DestroyResource) && p.payload_bytes >= 4) journal_prune_packet(p);
    cur_opcode = kDeviceErrorDeferredOpcode;  // deferred pipelines built ahead of this packet
    pump_deferred();
    const uint64_t t0 = now_ns();
    bool r;
    cur_opcode = p.opcode;
    const bool diag_scopes = error_scope_active(options.gpu_error_scopes, unattributed_errors, last_unattributed_present,
                                                stats.present_packets, error_scoped_total.load());
    if (options.gpu_validation || diag_scopes) {
        validation_cur_packet = validation_packet_index++;
        validation_cur_opcode = p.opcode;
        ++validation_scoped_packets;
        if (diag_scopes) ++stats.error_scope_packets;
        const bool is_present = p.opcode == static_cast<uint16_t>(GpuOpcode::Present);
        const uint64_t present_index = stats.present_packets;
        // A present encodes, finishes and submits the recorded passes: take their context before it is consumed.
        std::string ctx = diag_scopes && is_present ? frame_scope_context() : std::string();
        device.PushErrorScope(wgpu::ErrorFilter::Internal);
        device.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
        r = dispatch_op(p);
        if (diag_scopes) {
            const std::string pc = packet_scope_context(p);
            if (!pc.empty()) ctx += (ctx.empty() ? "" : " ") + pc;
        }
        struct Kind {
            const char* scope_kind;
            const char* diag_kind;
        };
        for (const Kind k : {Kind{"scope-validation", "validation"}, Kind{"scope-oom", "out-of-memory"},
                             Kind{"scope-internal", "internal"}}) {
            struct Ctx {
                Impl* self;
                uint64_t packet;
                uint16_t opcode;
                uint64_t present_index;
                Kind kind;
                bool validation, diag;
                std::string context;
            };
            auto* c = new Ctx{this, validation_cur_packet, p.opcode, present_index, k, options.gpu_validation, diag_scopes, ctx};
            device.PopErrorScope(
                wgpu::CallbackMode::AllowSpontaneous,
                [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, Ctx* c) {
                    if (type != wgpu::ErrorType::NoError && type != wgpu::ErrorType::Unknown) {
                        // Counted as the uncaptured callback would have (the scope swallowed it), and it
                        // keeps the auto window open while the error recurs.
                        Impl* self = c->self;
                        ++self->stats.device_errors;
                        ++self->unattributed_errors;
                        self->last_unattributed_present = self->stats.present_packets;
                        self->stats.last_device_error = to_string(msg);
                        self->device_error_kinds.record(c->opcode, self->stats.last_device_error);
                        if (self->stats.device_error_log.size() < 20) self->stats.device_error_log.push_back(self->stats.last_device_error);
                        if (c->validation) c->self->record_validation(c->kind.scope_kind, to_string(msg), c->packet, c->opcode);
                        if (c->diag) {
                            c->self->error_scope_log.record(c->kind.diag_kind, to_string(msg), error_scope_phase(c->opcode),
                                                            c->context, c->present_index, c->packet, c->opcode);
                            ++c->self->error_scoped_total;
                        }
                    }
                    delete c;
                },
                c);
        }
    } else {
        r = dispatch_op(p);
    }
    const uint64_t dt = now_ns() - t0;
    if (p.opcode < kOpcodeSlots) stats.opcode_ns[p.opcode] += dt;
    if (dt >= kSlowPacketNs) note_slow_packet(p.opcode, dt);
    slow_note.clear();
    return r;
}

bool NativeExecutor::Impl::dispatch_op(const Packet& p) {
    const uint16_t op = p.opcode;
    const playgta6::os::HostAllocTagScope alloc_tag(exec_alloc_tag(op));
    bool handled = true;
    const uint32_t n = p.payload_bytes;
    switch (static_cast<GpuOpcode>(op)) {
        case GpuOpcode::Nop:
            break;
        case GpuOpcode::BeginFrame:
            reset_frame_state();
            break;
        case GpuOpcode::ClearColor:
            if (auto c = decode_clear_color(p)) clear_color = *c;
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateBuffer:
            if (auto c = decode_create_buffer(p)) create_buffer(*c);
            else ++stats.op_errors;
            break;
        case GpuOpcode::WriteBuffer:
            if (n >= sizeof(GpuWriteBufferPayload)) write_buffer(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateShaderModule:
            if (n >= 16) create_shader_module(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::Present:
            ++stats.present_packets;
            present();
            pipe_budget.begin_frame();
            pump_deferred();
            replay_maybe_save();
            break;
        case GpuOpcode::DestroyResource:
            if (n >= 4) destroy_resource(read_payload<uint32_t>(p));
            break;
        case GpuOpcode::CreateTexture:
            if (n >= 32) create_texture_v1(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateTexture2:
            create_texture_v2(p);
            break;
        case GpuOpcode::WriteTexture:
            if (n >= 48) write_texture(p);
            else ++stats.op_errors;
            break;
        case kGpuOpcodeClearTexture:
            if (n >= sizeof(GpuClearTexturePayload)) clear_texture(read_payload<GpuClearTexturePayload>(p).texture_id);
            else packet_error(op, "ClearTexture: payload too short");
            break;
        case GpuOpcode::CreateSampler:
            if (n >= 32) create_sampler_v1(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateSampler2:
            if (n >= 24) create_sampler_v2(p);
            else packet_error(op, "CreateSampler2: malformed or truncated v2 packet");
            break;
        case GpuOpcode::SetPipeline:
            if (n >= 4) {
                const uint32_t id = read_payload<uint32_t>(p);
                auto it = render_pipelines.find(id);
                pass_cmds.emplace_back(SetPipelineCmd{id, it != render_pipelines.end() && !it->second.pending
                                                            ? it->second.pipeline
                                                            : wgpu::RenderPipeline()});
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::SetVertexBuffer:
            if (n >= 16) {
                const auto v = read_payload<GpuSetVertexBufferPayload>(p);
                pass_cmds.emplace_back(SetVertexBufferCmd{v.slot, v.buffer_id, v.offset});
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::SetIndexBuffer:
            if (n >= 16) {
                const auto v = read_payload<GpuSetIndexBufferPayload>(p);
                pass_cmds.emplace_back(SetIndexBufferCmd{v.buffer_id, v.index_format, v.offset});
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::Draw:
            if (n >= 16) {
                const auto v = read_payload<GpuDrawPayload>(p);
                pass_cmds.emplace_back(DrawCmd{v.vertex_count, v.instance_count, v.first_vertex, v.first_instance});
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::DrawIndexed:
            if (n >= 20) {
                const auto v = read_payload<GpuDrawIndexedPayload>(p);
                pass_cmds.emplace_back(
                    DrawIndexedCmd{v.index_count, v.instance_count, v.first_index, v.base_vertex, v.first_instance});
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::SetComputePipeline:
            if (n >= 4) pass_cmds.emplace_back(SetComputePipelineCmd{read_payload<uint32_t>(p)});
            break;
        case GpuOpcode::DispatchCompute:
            if (n >= 12) {
                const auto v = read_payload<GpuDispatchComputePayload>(p);
                pass_cmds.emplace_back(DispatchCmd{v.workgroup_x, v.workgroup_y, v.workgroup_z});
            }
            break;
        case GpuOpcode::DrawIndirect:
        case GpuOpcode::DrawIndexedIndirect:
        case GpuOpcode::DispatchIndirect:
            if (n >= 16) {
                const auto v = read_payload<GpuIndirectPayload>(p);
                pass_cmds.emplace_back(IndirectCmd{
                    static_cast<uint8_t>(op == static_cast<uint16_t>(GpuOpcode::DrawIndirect)          ? 0
                                         : op == static_cast<uint16_t>(GpuOpcode::DrawIndexedIndirect) ? 1
                                                                                                       : 2),
                    v.buffer_id, v.offset});
            } else {
                ++stats.op_errors;
            }
            break;
        // ABI v2 (render_state_packets.js handlePacket). A rejected packet is counted as a
        // packet error and is still "handled" (the worker counts it too).
        case GpuOpcode::CreateBindGroupLayout:
            if (!create_bind_group_layout(p)) packet_error(op, pending_error("malformed bind group layout"));
            break;
        case GpuOpcode::CreatePipelineLayout:
            if (!create_pipeline_layout(p)) packet_error(op, pending_error("malformed pipeline layout"));
            break;
        case GpuOpcode::CreateRenderPipeline2:
            if (!(n >= 16 + sizeof(GpuRenderPipelineKey) && create_render_pipeline2(p)))
                packet_error(op, pending_error("malformed or truncated v2 packet"));
            break;
        case GpuOpcode::CreateComputePipeline2:
            if (!(n >= 32 && create_compute_pipeline2(p))) packet_error(op, pending_error("malformed or truncated v2 packet"));
            break;
        case GpuOpcode::BeginRenderPass:
            if (!(n >= sizeof(GpuBeginRenderPassPayload) && begin_render_pass(p)))
                packet_error(op, pending_error("malformed or truncated v2 packet"));
            break;
        case GpuOpcode::EndRenderPass:
            pass_cmds.emplace_back(EndPassCmd{});
            break;
        case GpuOpcode::SetViewport:
            if (n >= 24) {
                const auto v = read_payload<GpuSetViewportPayload>(p);
                Viewport vp;
                vp.x = v.x; vp.y = v.y; vp.width = v.width; vp.height = v.height;
                vp.min_depth = v.min_depth; vp.max_depth = v.max_depth;
                pass_cmds.emplace_back(ViewportCmd{vp});
            } else {
                packet_error(op, "malformed or truncated v2 packet");
            }
            break;
        case GpuOpcode::SetScissorRect:
            if (n >= 16) {
                const auto v = read_payload<GpuSetScissorRectPayload>(p);
                pass_cmds.emplace_back(ScissorCmd{v.x, v.y, v.width, v.height});
            } else {
                packet_error(op, "malformed or truncated v2 packet");
            }
            break;
        case GpuOpcode::SetBlendConstant:
            if (n >= 16) {
                const auto v = read_payload<GpuSetBlendConstantPayload>(p);
                pass_cmds.emplace_back(BlendConstantCmd{v.r, v.g, v.b, v.a});
            } else {
                packet_error(op, "malformed or truncated v2 packet");
            }
            break;
        case GpuOpcode::SetStencilReference:
            if (n >= 4) pass_cmds.emplace_back(StencilRefCmd{read_payload<uint32_t>(p)});
            else packet_error(op, "malformed or truncated v2 packet");
            break;
        case GpuOpcode::CreateBindGroup2: {
            // In a validation scope: a group Dawn rejects (an invalid view, a usage mismatch) is tracked
            // as invalid and never encoded (one invalid group in a pass invalidates the command buffer).
            bool ok = true;
            const bool valid = created_valid([&] { ok = create_bind_group2(p); });
            if (!ok) packet_error(op, pending_error("malformed or truncated v2 packet"));
            if (n >= sizeof(GpuCreateBindGroup2Payload)) note_bind_group_validity(read_payload<GpuCreateBindGroup2Payload>(p).id, valid);
            break;
        }
        case GpuOpcode::SetBindGroup2:
            if (!set_bind_group2(p)) packet_error(op, pending_error("malformed or truncated v2 packet"));
            break;
        // v1 pipelines and bind groups (wgpu_worker.js, no reflection registry loaded).
        case GpuOpcode::CreateRenderPipeline:
            if (n >= sizeof(GpuCreateRenderPipelinePayload)) create_render_pipeline1(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateComputePipeline:
            if (n >= sizeof(GpuCreateComputePipelinePayload)) create_compute_pipeline1(p);
            else ++stats.op_errors;
            break;
        case GpuOpcode::CreateBindGroup:
            if (n >= sizeof(GpuCreateBindGroupPayload)) {
                const bool valid = created_valid([&] { create_bind_group1(p); });
                note_bind_group_validity(read_payload<GpuCreateBindGroupPayload>(p).id, valid);
            } else {
                ++stats.op_errors;
            }
            break;
        case GpuOpcode::SetBindGroup:
            if (n >= sizeof(GpuSetBindGroupPayload)) {
                const auto v = read_payload<GpuSetBindGroupPayload>(p);
                auto it = bind_groups.find(v.bind_group_id);
                pass_cmds.emplace_back(SetBindGroup1Cmd{v.group_index, v.bind_group_id,
                                                        it != bind_groups.end() ? it->second : wgpu::BindGroup()});
            } else {
                ++stats.op_errors;
            }
            break;
        case kGpuOpcodeSubmitSplit:
            submit_split_now();
            pump_deferred();
            break;
        case kGpuOpcodeCopyBuffer:
            if (n >= sizeof(GpuCopyBufferPayload)) {
                CopyBufferCmd cb{read_payload<GpuCopyBufferPayload>(p), {}, {}};
                const auto di = buffers.find(cb.copy.dst_id);
                const auto si = buffers.find(cb.copy.src_id);
                if (di == buffers.end() || si == buffers.end() || !di->second.buffer || !si->second.buffer) {
                    packet_error(op, std::string("CopyBuffer: unknown ") +
                                         (di != buffers.end() && di->second.buffer ? "source" : "destination") +
                                         " buffer at packet time");
                } else {
                    cb.dst = di->second;
                    cb.src = si->second;
                    pass_cmds.emplace_back(std::move(cb));
                }
            } else {
                packet_error(op, "CopyBuffer: payload too short");
            }
            break;
        case kGpuOpcodeCopyTexture:
            if (n >= sizeof(GpuCopyTexturePayload)) {
                CopyTextureCmd ct{read_payload<GpuCopyTexturePayload>(p), nullptr, nullptr};
                auto snap = [&](uint32_t id) -> std::shared_ptr<TextureEntry> {
                    auto it = textures.find(id);
                    if (it == textures.end()) return nullptr;
                    auto e = std::make_shared<TextureEntry>();
                    e->texture = it->second.texture;
                    e->geom = it->second.geom;
                    e->usage = it->second.usage;
                    e->sample_count = it->second.sample_count;
                    e->promoted_1d = it->second.promoted_1d;
                    e->bc3d_fallback = it->second.bc3d_fallback;
                    return e;
                };
                ct.dst = snap(ct.copy.dst_id);
                ct.src = snap(ct.copy.src_id);
                if (!ct.dst || !ct.src)
                    packet_error(op, std::string("CopyTexture: unknown ") + (ct.dst ? "source" : "destination") +
                                         " texture at packet time");
                else pass_cmds.emplace_back(std::move(ct));
            } else {
                packet_error(op, "CopyTexture: payload too short");
            }
            break;
        case kGpuOpcodeCreateQuerySet:
            if (n >= sizeof(GpuCreateQuerySetPayload)) create_query_set(read_payload<GpuCreateQuerySetPayload>(p));
            else packet_error(op, "CreateQuerySet: payload too short");
            break;
        case kGpuOpcodeQuery:
            if (n >= sizeof(GpuQueryPayload)) {
                const auto q = read_payload<GpuQueryPayload>(p);
                auto it = query_sets.find(q.set_id);
                if (it == query_sets.end()) ++stats.query_unsupported;
                else pass_cmds.emplace_back(QueryCmd{it->second, q});
            } else {
                packet_error(op, "Query: payload too short");
            }
            break;
        case kGpuOpcodeResolveQuery:
            if (n >= sizeof(GpuResolveQueryPayload)) {
                const auto r = read_payload<GpuResolveQueryPayload>(p);
                auto it = query_sets.find(r.set_id);
                auto bit = buffers.find(r.buffer_id);
                if (it == query_sets.end() || bit == buffers.end()) ++stats.query_unsupported;
                else pass_cmds.emplace_back(ResolveQueryCmd{it->second, bit->second.buffer, bit->second.size, r});
            } else {
                packet_error(op, "ResolveQuery: payload too short");
            }
            break;
        case GpuOpcode::ReadbackBuffer:
        case GpuOpcode::ReadbackTexture:
            if (auto r = decode_readback(p)) {
                ++stats.readbacks_requested;
                readback_flush_wanted = true;
                pass_cmds.emplace_back(ReadbackCmd{*r});
            } else {
                ++stats.op_errors;
            }
            break;
        default:
            handled = false;
            break;
    }
    if (op >= kOpcodeSlots) ++stats.unknown_opcodes;
    else if (handled) ++stats.handled[op];
    else ++stats.unhandled[op];
    return !fatal;
}

// _textureAttachmentSize
AttachmentSize NativeExecutor::Impl::texture_attachment_size(const TextureEntry& t, const GpuTextureViewDesc& v) {
    return mip_size(AttachmentSize{t.geom.width, t.geom.height}, v.base_mip_level);
}

bool NativeExecutor::Impl::begin_render_pass(const Packet& p) {
    const auto plan = decode_begin_render_pass(p);
    if (!plan) return false;
    BeginPassCmd cmd;
    cmd.color_count = plan->color_count;
    for (uint32_t i = 0; i < plan->color_count; ++i) {
        const ColorAttachmentPlan& c = plan->colors[i];
        if (c.texture_id == 0) continue;
        ColorAtt& a = cmd.colors[i];
        a.texture_id = c.texture_id;
        a.load = c.load;
        a.store = c.store;
        a.clear = c.clear;
        if (c.texture_id == kGpuSwapchainTextureId) {
            a.swapchain = true;
            if (c.view.format != 0) set_swapchain_format(c.view.format);  // #709
            continue;
        }
        auto it = textures.find(c.texture_id);
        if (it == textures.end()) {
            ++stats.render_pass_missing_texture;
            return fail("render pass: unknown texture " + std::to_string(c.texture_id));
        }
        a.base_mip = c.view.base_mip_level;
        a.base_layer = c.view.base_array_layer;
        a.view = texture_view(it->second, &c.view);
        if (!a.view) {
            ++stats.render_pass_missing_texture;
            return fail("render pass: texture " + std::to_string(c.texture_id) + " createView failed");
        }
        a.size = texture_attachment_size(it->second, c.view);
        a.fmt = c.view.format != 0 ? c.view.format : it->second.geom.format;
        a.samples = it->second.sample_count;
    }
    if (plan->has_depth_stencil) {
        const GpuRenderPassDepthStencilAttachment& d = plan->depth_stencil;
        auto it = d.texture_id == kGpuSwapchainTextureId ? textures.end() : textures.find(d.texture_id);
        if (it == textures.end()) {
            ++stats.render_pass_missing_texture;
            return fail("render pass: unknown texture " + std::to_string(d.texture_id));
        }
        cmd.has_ds = true;
        cmd.ds = d;
        cmd.ds_view = texture_view(it->second, &d.view);
        if (!cmd.ds_view) {
            ++stats.render_pass_missing_texture;
            return fail("render pass: depth texture createView failed");
        }
        cmd.ds_size = texture_attachment_size(it->second, d.view);
        cmd.ds_fmt = d.view.format != 0 ? d.view.format : it->second.geom.format;
        cmd.ds_samples = it->second.sample_count;
    }
    pass_cmds.emplace_back(std::make_unique<const BeginPassCmd>(std::move(cmd)));
    return true;
}

// kGpuOpcodeSubmitSplit (opcode 58): flush and submit all queued pass commands immediately
// without presenting so subsequent queue.WriteBuffer uploads (e.g. a wrapped root-constant or
// ExecuteIndirect parameter ring) land after the earlier passes consume the prior ring bytes.
void NativeExecutor::Impl::submit_split_now() {
    if (lost || pass_cmds.empty()) return;
    if (!acquire_target()) return;
    std::vector<PassCmd> head;
    head.swap(pass_cmds);
    Encoder e{*this, *frame_target, device.CreateCommandEncoder()};
    {
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::PendingClear);
        encode_pending_clears(e.enc);
    }
    e.render_pass_opened = early_flushed;
    e.cmds = &head;
    for (size_t i = 0; i < head.size(); ++i) {
        e.idx = i;
        run_cmd(e, head[i]);
    }
    e.end_active();
    probe_resolve(e);
    occ_fold(e, true);
    timer_resolve(e);
    e.submit();
    probe_collect();
    inputs_collect();
    timer_collect(e);
    if (readback_flush_wanted || !recorded_readbacks.empty()) {
        readback_flush_wanted = false;
        start_recorded_readbacks(true);
    }
    maybe_trim_alias_scratch_midframe();
    maybe_purge_retired(false);
    early_flushed = early_flushed || e.render_pass_opened;
}

}  // namespace playgta6::gpu::native_exec
