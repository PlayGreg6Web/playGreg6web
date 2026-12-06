#include "gpu/indirect_view_args.h"

#include <algorithm>
#include <cstring>

#include "gpu/d3d12_guest_resources.h"
#include "gpu/d3d12_guest_structs.h"
#include "gpu/descriptor_heap.h"
#include "guest/com_bridge.h"

namespace playgta6::gpu::indirect_view_args {

namespace {

uint32_t work_record_bytes(bridge::IndirectKind kind) noexcept {
    switch (kind) {
    case bridge::IndirectKind::Draw:
        return 16u;
    case bridge::IndirectKind::DrawIndexed:
        return 20u;
    case bridge::IndirectKind::Dispatch:
    case bridge::IndirectKind::DispatchMesh:
        return 12u;
    default:
        return 0u;
    }
}

bool read_bytes(const ApplyCallbacks& cb, uint64_t guest_va, void* dst, size_t bytes) {
    if (cb.read_guest) {
        return cb.read_guest(guest_va, dst, bytes);
    }
    return guest::com::read_guest(guest_va, dst, bytes);
}

}  // namespace

SignatureClassification classify_signature(std::span<const d3d12_guest::CommandSignature::Arg> args,
                                           bridge::IndirectKind work_kind) noexcept {
    SignatureClassification cls{};
    cls.work_bytes = work_record_bytes(work_kind);
    if (args.empty() || cls.work_bytes == 0u) {
        cls.has_unsupported_arg = true;
        return cls;
    }
    using Sig = d3d12_guest::CommandSignature;
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        const Sig::Arg& arg = args[i];
        switch (arg.type) {
        case Sig::kIndirectArgVertexBufferView:
        case Sig::kIndirectArgIndexBufferView:
            cls.has_vertex_or_index_view = true;
            cls.pre_work_bytes += 16u;
            break;
        case Sig::kIndirectArgCbv:
        case Sig::kIndirectArgSrv:
        case Sig::kIndirectArgUav:
            cls.has_root_view = true;
            cls.pre_work_bytes += 8u;
            break;
        case Sig::kIndirectArgConstant:
            if (arg.num_words > d3d12_state::kMaxRootSignatureDwords) {
                cls.has_unsupported_arg = true;
                return cls;
            }
            cls.has_constants = true;
            cls.pre_work_bytes += 4u * arg.num_words;
            break;
        default:
            cls.has_unsupported_arg = true;
            return cls;
        }
    }
    cls.valid = true;
    return cls;
}

ParseResult parse_and_apply(const ParseRequest& req, const ApplyCallbacks& cb) {
    ParseResult result{};
    const SignatureClassification cls = classify_signature(req.args, req.work_kind);
    if (!cls.valid || req.args_cpu_va == 0u || (req.args_offset & 3u) != 0u ||
        req.byte_stride < cls.min_stride() || req.args_offset > req.args_buffer_size) {
        return result;
    }

    uint32_t effective_count = req.max_count;
    if (req.has_count_buffer) {
        if (req.count_cpu_va == 0u || (req.count_offset & 3u) != 0u ||
            req.count_offset > req.count_buffer_size ||
            req.count_buffer_size - req.count_offset < sizeof(uint32_t)) {
            return result;
        }
        uint32_t count_value = 0u;
        if (!read_bytes(cb, req.count_cpu_va + req.count_offset, &count_value, sizeof(count_value))) {
            return result;
        }
        effective_count = std::min(effective_count, count_value);
    }

    if (effective_count == 0u) {
        result.ok = true;
        return result;
    }

    const uint64_t avail_bytes = req.args_buffer_size - req.args_offset;
    uint64_t max_fitting = 0u;
    if (avail_bytes >= cls.min_stride()) {
        max_fitting = 1u + (avail_bytes - cls.min_stride()) / uint64_t{req.byte_stride};
    }
    const uint32_t limit =
        static_cast<uint32_t>(std::min<uint64_t>(effective_count, std::min<uint64_t>(max_fitting, kMaxExpandedCommands)));
    result.commands_truncated = effective_count > limit ? (effective_count - limit) : 0u;

    using Sig = d3d12_guest::CommandSignature;
    uint32_t const_scratch[d3d12_state::kMaxRootSignatureDwords] = {};

    for (uint32_t cmd = 0u; cmd < limit; ++cmd) {
        const uint64_t cmd_va = req.args_cpu_va + req.args_offset + uint64_t{cmd} * uint64_t{req.byte_stride};
        const uint64_t work_va = cmd_va + uint64_t{cls.pre_work_bytes};

        DrawArgs draw_args{};
        DrawIndexedArgs draw_indexed_args{};
        DispatchArgs dispatch_args{};
        bool degenerate = false;

        switch (req.work_kind) {
        case bridge::IndirectKind::Draw: {
            uint32_t w[4] = {};
            if (!read_bytes(cb, work_va, w, sizeof(w))) {
                return result;
            }
            draw_args.vertex_count_per_instance = w[0];
            draw_args.instance_count = w[1];
            draw_args.start_vertex_location = w[2];
            draw_args.start_instance_location = w[3];
            degenerate = (draw_args.vertex_count_per_instance == 0u || draw_args.instance_count == 0u);
            break;
        }
        case bridge::IndirectKind::DrawIndexed: {
            uint32_t w[5] = {};
            if (!read_bytes(cb, work_va, w, sizeof(w))) {
                return result;
            }
            draw_indexed_args.index_count_per_instance = w[0];
            draw_indexed_args.instance_count = w[1];
            draw_indexed_args.start_index_location = w[2];
            std::memcpy(&draw_indexed_args.base_vertex_location, &w[3], sizeof(int32_t));
            draw_indexed_args.start_instance_location = w[4];
            degenerate = (draw_indexed_args.index_count_per_instance == 0u || draw_indexed_args.instance_count == 0u);
            break;
        }
        case bridge::IndirectKind::Dispatch:
        case bridge::IndirectKind::DispatchMesh: {
            uint32_t w[3] = {};
            if (!read_bytes(cb, work_va, w, sizeof(w))) {
                return result;
            }
            dispatch_args.x = w[0];
            dispatch_args.y = w[1];
            dispatch_args.z = w[2];
            degenerate = (dispatch_args.x == 0u || dispatch_args.y == 0u || dispatch_args.z == 0u);
            break;
        }
        }

        if (degenerate) {
            ++result.commands_read;
            continue;
        }

        uint64_t field_off = 0u;
        for (size_t a = 0; a + 1 < req.args.size(); ++a) {
            const Sig::Arg& arg = req.args[a];
            const uint64_t field_va = cmd_va + field_off;
            switch (arg.type) {
            case Sig::kIndirectArgVertexBufferView: {
                d3d12_guest::GuestVertexBufferView g{};
                if (!read_bytes(cb, field_va, &g, sizeof(g))) {
                    return result;
                }
                if (cb.set_vertex_buffer) {
                    cb.set_vertex_buffer(
                        VertexBufferArg{arg.root_parameter, g.BufferLocation, g.SizeInBytes, g.StrideInBytes, field_va});
                }
                field_off += sizeof(g);
                break;
            }
            case Sig::kIndirectArgIndexBufferView: {
                d3d12_guest::GuestIndexBufferView g{};
                if (!read_bytes(cb, field_va, &g, sizeof(g))) {
                    return result;
                }
                if (cb.set_index_buffer) {
                    cb.set_index_buffer(IndexBufferArg{g.BufferLocation, g.SizeInBytes, g.Format, field_va});
                }
                field_off += sizeof(g);
                break;
            }
            case Sig::kIndirectArgConstant: {
                const uint32_t bytes = 4u * arg.num_words;
                if (arg.num_words != 0u) {
                    if (!read_bytes(cb, field_va, const_scratch, bytes)) {
                        return result;
                    }
                    if (cb.set_constants) {
                        cb.set_constants(
                            ConstantArg{arg.root_parameter, arg.dest_word, arg.num_words, field_va, const_scratch});
                    }
                }
                field_off += bytes;
                break;
            }
            case Sig::kIndirectArgCbv: {
                uint64_t va = 0u;
                if (!read_bytes(cb, field_va, &va, sizeof(va))) {
                    return result;
                }
                if (cb.set_root_cbv) {
                    cb.set_root_cbv(arg.root_parameter, va);
                }
                field_off += sizeof(va);
                break;
            }
            case Sig::kIndirectArgSrv: {
                uint64_t va = 0u;
                if (!read_bytes(cb, field_va, &va, sizeof(va))) {
                    return result;
                }
                if (cb.set_root_srv) {
                    cb.set_root_srv(arg.root_parameter, va);
                }
                field_off += sizeof(va);
                break;
            }
            case Sig::kIndirectArgUav: {
                uint64_t va = 0u;
                if (!read_bytes(cb, field_va, &va, sizeof(va))) {
                    return result;
                }
                if (cb.set_root_uav) {
                    cb.set_root_uav(arg.root_parameter, va);
                }
                field_off += sizeof(va);
                break;
            }
            default:
                return result;
            }
        }

        switch (req.work_kind) {
        case bridge::IndirectKind::Draw:
            if (cb.draw) {
                cb.draw(draw_args);
            }
            break;
        case bridge::IndirectKind::DrawIndexed:
            if (cb.draw_indexed) {
                cb.draw_indexed(draw_indexed_args);
            }
            break;
        case bridge::IndirectKind::Dispatch:
            if (cb.dispatch) {
                cb.dispatch(dispatch_args);
            }
            break;
        case bridge::IndirectKind::DispatchMesh:
            if (cb.dispatch_mesh) {
                cb.dispatch_mesh(dispatch_args);
            }
            break;
        }

        ++result.commands_read;
        ++result.commands_issued;
    }

    result.ok = true;
    return result;
}

ApplyCallbacks make_command_list_callbacks(d3d12_guest::CommandList& cl,
                                           bool graphics,
                                           std::function<void(const DispatchArgs&)> dispatch_mesh) {
    ApplyCallbacks cb{};
    cb.set_vertex_buffer = [&cl](const VertexBufferArg& v) { cl.IASetVertexBuffers(v.slot, 1u, v.guest_va); };
    cb.set_index_buffer = [&cl](const IndexBufferArg& ib) { cl.IASetIndexBuffer(ib.guest_va); };
    cb.set_constants = [&cl, graphics](const ConstantArg& c) {
        if (graphics) {
            cl.SetGraphicsRoot32BitConstants(c.root_parameter, c.num_words, c.guest_va, c.dest_word);
        } else {
            cl.SetComputeRoot32BitConstants(c.root_parameter, c.num_words, c.guest_va, c.dest_word);
        }
    };
    cb.set_root_cbv = [&cl, graphics](uint32_t param, uint64_t va) {
        if (graphics) {
            cl.SetGraphicsRootConstantBufferView(param, va);
        } else {
            cl.SetComputeRootConstantBufferView(param, va);
        }
    };
    cb.set_root_srv = [&cl, graphics](uint32_t param, uint64_t va) {
        if (graphics) {
            cl.SetGraphicsRootShaderResourceView(param, va);
        } else {
            cl.SetComputeRootShaderResourceView(param, va);
        }
    };
    cb.set_root_uav = [&cl, graphics](uint32_t param, uint64_t va) {
        if (graphics) {
            cl.SetGraphicsRootUnorderedAccessView(param, va);
        } else {
            cl.SetComputeRootUnorderedAccessView(param, va);
        }
    };
    cb.draw = [&cl](const DrawArgs& d) {
        cl.DrawInstanced(d.vertex_count_per_instance, d.instance_count, d.start_vertex_location,
                         d.start_instance_location);
    };
    cb.draw_indexed = [&cl](const DrawIndexedArgs& d) {
        cl.DrawIndexedInstanced(d.index_count_per_instance, d.instance_count, d.start_index_location,
                                d.base_vertex_location, d.start_instance_location);
    };
    cb.dispatch = [&cl](const DispatchArgs& d) { cl.Dispatch(d.x, d.y, d.z); };
    cb.dispatch_mesh = std::move(dispatch_mesh);
    return cb;
}

CpuIndirectOutcome execute_cpu_view_indirect(const CpuIndirectCall& call) {
    CpuIndirectOutcome out{};
    if (call.max_count == 0u) {
        out.status = CpuIndirectOutcome::Status::ZeroCount;
        return out;
    }
    const auto skip_view = [&](CpuIndirectOutcome* o) {
        o->status = CpuIndirectOutcome::Status::Skipped;
        o->skip_counter = call.cls.has_vertex_or_index_view
                              ? d3d12_guest::xbox::Counter::IndirectVertexIndexArgsSkipped
                              : d3d12_guest::xbox::Counter::IndirectRootViewArgsSkipped;
        o->skip_reason = call.cls.has_vertex_or_index_view ? IndirectSkipReason::SigVertexIndexViewArg
                                                           : IndirectSkipReason::SigRootViewArg;
    };
    const bool args_cpu =
        call.args != nullptr && call.args->is_buffer() && call.args->cpu_address() != 0u && !call.args->gpu_written();
    const bool count_cpu = call.count_pointer == 0u || (call.count != nullptr && call.count->is_buffer() &&
                                                        call.count->cpu_address() != 0u && !call.count->gpu_written());
    if (!args_cpu || !count_cpu) {
        skip_view(&out);
        return out;
    }
    if (call.byte_stride < call.cls.min_stride() || (call.args_offset & 3u) != 0u ||
        (call.count != nullptr && (call.count_offset & 3u) != 0u) ||
        (call.pso != nullptr && !call.pso->resolved()) || call.rect_list_unsupported) {
        out.status = CpuIndirectOutcome::Status::Skipped;
        out.skip_counter = d3d12_guest::xbox::Counter::IndirectSkipped;
        out.skip_reason = call.byte_stride < call.cls.min_stride() ? IndirectSkipReason::StrideTooSmall
                          : (call.args_offset & 3u) != 0u          ? IndirectSkipReason::ArgsMisaligned
                          : (call.count != nullptr && (call.count_offset & 3u) != 0u)
                              ? IndirectSkipReason::CountMisaligned
                          : (call.pso != nullptr && !call.pso->resolved()) ? IndirectSkipReason::PipelineUnresolved
                                                                           : IndirectSkipReason::RectListPerVertex;
        return out;
    }

    const ParseRequest req{call.sig_args,
                           call.kind,
                           call.byte_stride,
                           call.max_count,
                           call.args->cpu_address(),
                           call.args->desc().Width,
                           call.args_offset,
                           call.count != nullptr,
                           call.count != nullptr ? call.count->cpu_address() : 0u,
                           call.count != nullptr ? call.count->desc().Width : 0u,
                           call.count_offset};
    const bool graphics = call.kind != bridge::IndirectKind::Dispatch;
    const ApplyCallbacks cb = make_command_list_callbacks(call.list, graphics, call.dispatch_mesh);
    const ParseResult res = parse_and_apply(req, cb);
    if (!res.ok) {
        skip_view(&out);
        return out;
    }
    out.status = CpuIndirectOutcome::Status::Executed;
    out.commands_issued = res.commands_issued;
    out.commands_truncated = res.commands_truncated;
    return out;
}

}  // namespace playgta6::gpu::indirect_view_args
