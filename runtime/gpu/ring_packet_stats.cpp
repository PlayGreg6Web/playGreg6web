#include "gpu/ring_packet_stats.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/ring_byte_stats.h"

namespace playgta6::gpu::ring_packets {

namespace {

constexpr size_t kMaxContents = size_t{1} << 16;

constexpr uint16_t op_u16(GpuOpcode op) noexcept { return static_cast<uint16_t>(op); }

uint32_t read_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t hash_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 0xCBF29CE484222325ull ^ n;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001B3ull;
    }
    h ^= h >> 31;
    return h * 0x9E3779B97F4A7C15ull;
}

// Packets a compute pass can hold, or device-level creates that need no pass boundary.
bool keeps_compute_run(uint16_t op) noexcept {
    switch (static_cast<GpuOpcode>(op)) {
    case GpuOpcode::Nop:
    case GpuOpcode::SetComputePipeline:
    case GpuOpcode::SetBindGroup2:
    case GpuOpcode::CreateBindGroup2:
    case GpuOpcode::CreateBindGroupLayout:
    case GpuOpcode::CreatePipelineLayout:
    case GpuOpcode::CreateComputePipeline2:
    case GpuOpcode::DispatchCompute:
    case GpuOpcode::DispatchIndirect:
        return true;
    default:
        return false;
    }
}

bool is_draw(uint16_t op) noexcept {
    return op == op_u16(GpuOpcode::Draw) || op == op_u16(GpuOpcode::DrawIndexed) ||
           op == op_u16(GpuOpcode::DrawIndirect) || op == op_u16(GpuOpcode::DrawIndexedIndirect);
}

}  // namespace

StreamStats::StreamStats() {
    created_.reserve(8192);
    contents_.reserve(8192);
}

bool StreamStats::repeat(Slot& s, const uint8_t* payload, uint32_t len) noexcept {
    if (len > sizeof(s.bytes)) {
        s.len = 0xFF;
        return false;
    }
    const bool same = s.len == len && std::memcmp(s.bytes, payload, len) == 0;
    s.len = static_cast<uint8_t>(len);
    std::memcpy(s.bytes, payload, len);
    return same;
}

void StreamStats::reset_scope() noexcept {
    for (Slot* s : {&pipeline_, &compute_pipeline_, &viewport_, &scissor_, &blend_, &stencil_, &index_buffer_}) {
        s->len = 0xFF;
    }
    for (Slot& s : vertex_buffers_) {
        s.len = 0xFF;
    }
    for (Slot& s : bind_groups_) {
        s.len = 0xFF;
    }
    std::fill(std::begin(pipeline_changed_), std::end(pipeline_changed_), false);
}

void StreamStats::end_compute_run(uint16_t op) noexcept {
    if (in_compute_run_) {
        in_compute_run_ = false;
        pending_split_op_ = op;
    }
}

void StreamStats::end_present() noexcept {
    ++t_.presents;
    created_.clear();
    contents_.clear();
    pending_split_op_ = 0xFFFF;
}

void StreamStats::note_packet(uint16_t op, const uint8_t* p, uint32_t len) noexcept {
    const size_t slot = op < kOpcodeSlots ? op : 0;
    ++t_.packets[slot];
    const bool was_write = last_was_write_;
    last_was_write_ = false;

    if (!in_render_pass_ && !keeps_compute_run(op)) {
        end_compute_run(op);
        reset_scope();
    }

    bool repeated = false;
    switch (static_cast<GpuOpcode>(op)) {
    case GpuOpcode::BeginRenderPass:
        ++t_.render_passes;
        in_render_pass_ = true;
        pass_has_draw_ = false;
        pending_split_op_ = 0xFFFF;
        reset_scope();
        break;
    case GpuOpcode::EndRenderPass:
        if (in_render_pass_ && !pass_has_draw_) {
            ++t_.empty_render_passes;
        }
        in_render_pass_ = false;
        reset_scope();
        break;
    case GpuOpcode::Present:
        end_present();
        break;
    case GpuOpcode::SetPipeline:
    case GpuOpcode::SetComputePipeline:
        repeated = repeat(op == op_u16(GpuOpcode::SetPipeline) ? pipeline_ : compute_pipeline_, p, len);
        if (!repeated) {
            std::fill(std::begin(pipeline_changed_), std::end(pipeline_changed_), true);
        }
        break;
    case GpuOpcode::SetViewport:
        repeated = repeat(viewport_, p, len);
        break;
    case GpuOpcode::SetScissorRect:
        repeated = repeat(scissor_, p, len);
        break;
    case GpuOpcode::SetBlendConstant:
        repeated = repeat(blend_, p, len);
        break;
    case GpuOpcode::SetStencilReference:
        repeated = repeat(stencil_, p, len);
        break;
    case GpuOpcode::SetIndexBuffer:
        repeated = repeat(index_buffer_, p, len);
        break;
    case GpuOpcode::SetVertexBuffer:
        if (len >= 4) {
            const uint32_t vb = read_u32(p);
            repeated = vb < vertex_buffers_.size() && repeat(vertex_buffers_[vb], p, len);
        }
        break;
    case GpuOpcode::SetBindGroup2:
        if (len >= sizeof(GpuSetBindGroup2Payload)) {
            const uint32_t g = read_u32(p);
            const uint32_t id = read_u32(p + offsetof(GpuSetBindGroup2Payload, bind_group_id));
            if (g < bind_groups_.size()) {
                repeated = repeat(bind_groups_[g], p, len);
                if (repeated && !pipeline_changed_[g]) {
                    ++t_.repeated_bind_same_pipeline;
                }
                pipeline_changed_[g] = false;
            }
            if (auto it = created_.find(id); it != created_.end()) {
                ++it->second.sets;
            }
        }
        break;
    case GpuOpcode::CreateBindGroup2:
        if (len >= sizeof(GpuCreateBindGroup2Payload)) {
            ++t_.bind_group_creates;
            created_[read_u32(p)] = Created{};
            const uint64_t h = hash_bytes(p + sizeof(uint32_t), len - sizeof(uint32_t));
            if (contents_.count(h) != 0) {
                ++t_.bind_group_dup_content;
            } else if (contents_.size() < kMaxContents) {
                contents_.insert(h);
            }
        }
        break;
    case GpuOpcode::DestroyResource:
        if (len >= sizeof(GpuDestroyResourcePayload)) {
            if (auto it = created_.find(read_u32(p)); it != created_.end()) {
                ++t_.bind_group_create_destroy;
                if (it->second.sets == 1) {
                    ++t_.bind_group_set_once;
                }
                created_.erase(it);
            }
        }
        break;
    case GpuOpcode::WriteBuffer:
        if (len >= sizeof(GpuWriteBufferPayload)) {
            GpuWriteBufferPayload w{};
            std::memcpy(&w, p, sizeof(w));
            ++t_.write_buffers;
            if (w.data_len <= kSmallWriteBytes) {
                ++t_.write_buffer_small;
            }
            if (was_write && w.id == last_write_id_) {
                ++t_.write_buffer_same_dst_adjacent;
                if (w.dst_offset == last_write_end_) {
                    ++t_.write_buffer_contiguous;
                }
            }
            last_was_write_ = true;
            last_write_id_ = w.id;
            last_write_end_ = uint64_t{w.dst_offset} + w.data_len;
        }
        break;
    case GpuOpcode::DispatchCompute:
    case GpuOpcode::DispatchIndirect:
        if (!in_render_pass_ && !in_compute_run_) {
            in_compute_run_ = true;
            ++t_.compute_runs;
            if (pending_split_op_ < kOpcodeSlots) {
                ++t_.compute_split_by[pending_split_op_];
            }
            pending_split_op_ = 0xFFFF;
        }
        break;
    default:
        if (is_draw(op)) {
            pass_has_draw_ = true;
        }
        break;
    }
    if (repeated) {
        ++t_.repeated[slot];
    }
}

void StreamStats::note_stream(const uint8_t* bytes, size_t n) noexcept {
    if (bytes == nullptr) {
        return;
    }
    size_t off = 0;
    while (n - off >= sizeof(GpuPacketHeader)) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + off, sizeof(h));
        const size_t len = sizeof(GpuPacketHeader) + static_cast<size_t>(h.payload_bytes);
        if (len > n - off) {
            break;
        }
        note_packet(h.opcode, bytes + off + sizeof(GpuPacketHeader), h.payload_bytes);
        off += len;
    }
}

std::string WindowReporter::report(uint64_t presents, const Totals& t) {
    if (!armed_) {
        armed_ = true;
        prev_presents_ = presents;
        prev_ = t;
        return {};
    }
    const uint64_t n = presents > prev_presents_ ? presents - prev_presents_ : 0;
    const double div = n != 0 ? static_cast<double>(n) : 1.0;
    auto per = [div](uint64_t cur, uint64_t prev) { return static_cast<double>(cur - prev) / div; };

    uint64_t total = 0;
    for (size_t i = 0; i < kOpcodeSlots; ++i) {
        total += t.packets[i] - prev_.packets[i];
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "[ring_packets] presents %llu-%llu (%llu): %.0f packets/present; top:",
                  static_cast<unsigned long long>(prev_presents_), static_cast<unsigned long long>(presents),
                  static_cast<unsigned long long>(n), static_cast<double>(total) / div);
    std::string line = buf;

    std::vector<size_t> order;
    for (size_t i = 0; i < kOpcodeSlots; ++i) {
        if (t.packets[i] != prev_.packets[i]) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return t.packets[a] - prev_.packets[a] > t.packets[b] - prev_.packets[b];
    });
    for (size_t i = 0; i < order.size() && i < 12; ++i) {
        const size_t op = order[i];
        std::snprintf(buf, sizeof(buf), " %s %.0f", ring_bytes::opcode_name(op), per(t.packets[op], prev_.packets[op]));
        line += buf;
        if (t.repeated[op] != prev_.repeated[op]) {
            std::snprintf(buf, sizeof(buf), " (rep %.0f)", per(t.repeated[op], prev_.repeated[op]));
            line += buf;
        }
    }
    std::snprintf(buf, sizeof(buf),
                  "; bind rep same-pipeline %.0f; rpass %.0f empty %.0f; compute runs %.0f split by:",
                  per(t.repeated_bind_same_pipeline, prev_.repeated_bind_same_pipeline),
                  per(t.render_passes, prev_.render_passes), per(t.empty_render_passes, prev_.empty_render_passes),
                  per(t.compute_runs, prev_.compute_runs));
    line += buf;
    order.clear();
    for (size_t i = 0; i < kOpcodeSlots; ++i) {
        if (t.compute_split_by[i] != prev_.compute_split_by[i]) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return t.compute_split_by[a] - prev_.compute_split_by[a] > t.compute_split_by[b] - prev_.compute_split_by[b];
    });
    for (size_t i = 0; i < order.size() && i < 4; ++i) {
        std::snprintf(buf, sizeof(buf), " %s %.0f", ring_bytes::opcode_name(order[i]),
                      per(t.compute_split_by[order[i]], prev_.compute_split_by[order[i]]));
        line += buf;
    }
    std::snprintf(buf, sizeof(buf),
                  "; bind groups %.0f dup-content %.0f create+destroy %.0f set-once %.0f; "
                  "writes %.0f small %.0f same-dst-adjacent %.0f contiguous %.0f",
                  per(t.bind_group_creates, prev_.bind_group_creates),
                  per(t.bind_group_dup_content, prev_.bind_group_dup_content),
                  per(t.bind_group_create_destroy, prev_.bind_group_create_destroy),
                  per(t.bind_group_set_once, prev_.bind_group_set_once), per(t.write_buffers, prev_.write_buffers),
                  per(t.write_buffer_small, prev_.write_buffer_small),
                  per(t.write_buffer_same_dst_adjacent, prev_.write_buffer_same_dst_adjacent),
                  per(t.write_buffer_contiguous, prev_.write_buffer_contiguous));
    line += buf;
    prev_presents_ = presents;
    prev_ = t;
    return line;
}

}  // namespace playgta6::gpu::ring_packets
