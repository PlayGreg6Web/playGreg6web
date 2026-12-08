#include "gpu/ring_packet_stats.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/ring_byte_stats.h"

namespace playgta6::gpu::ring_packets {

namespace {

constexpr size_t kMaxContents = size_t{1} << 16;
constexpr size_t kInitialCreatedSlots = 1024u;
constexpr size_t kMaxCreatedSlots = size_t{1} << 18;
constexpr size_t kInitialContentSlots = 1024u;
constexpr size_t kMaxContentSlots = kMaxContents * 2u;
constexpr uint32_t kMaxGen = (uint32_t{1} << 30) - 1u;
constexpr uint32_t kCreatedTombstone = 3u;

constexpr uint16_t op_u16(GpuOpcode op) noexcept { return static_cast<uint16_t>(op); }

std::mutex g_sources_mutex;
std::unordered_map<uint32_t, DispatchSource>& pipeline_sources() {
    static std::unordered_map<uint32_t, DispatchSource> m;
    return m;
}

uint32_t read_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ull;
    x ^= x >> 33;
    return x;
}

uint64_t hash_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, sizeof(w));
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 31;
    }
    if (i < n) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, n - i);
        h = (h ^ tail) * 0x9E3779B97F4A7C15ull;
    }
    return mix64(h);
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

const char* dispatch_source_name(DispatchSource s) noexcept {
    switch (s) {
    case DispatchSource::Guest: return "guest";
    case DispatchSource::MeshStage: return "mesh";
    case DispatchSource::IndirectClamp: return "clamp";
    case DispatchSource::IndirectConstants: return "indirect-constants";
    case DispatchSource::BufferCopy: return "copy";
    case DispatchSource::StSpill: return "st-spill";
    case DispatchSource::UavClear: return "uav-clear";
    case DispatchSource::DepthStencilTwin: return "twin";
    case DispatchSource::StorageConversion: return "conversion";
    case DispatchSource::TextureCopy: return "texture-copy";
    case DispatchSource::Count: break;
    }
    return "?";
}

void register_pipeline_source(uint32_t pipeline_id, DispatchSource s) {
    if (pipeline_id == 0 || s >= DispatchSource::Count) {
        return;
    }
    std::lock_guard lock(g_sources_mutex);
    pipeline_sources()[pipeline_id] = s;
}

DispatchSource pipeline_source(uint32_t pipeline_id) noexcept {
    std::lock_guard lock(g_sources_mutex);
    const auto& m = pipeline_sources();
    const auto it = m.find(pipeline_id);
    return it != m.end() ? it->second : DispatchSource::Guest;
}

void clear_pipeline_sources() noexcept {
    std::lock_guard lock(g_sources_mutex);
    pipeline_sources().clear();
}

StreamStats::StreamStats() = default;

bool StreamStats::repeat(Slot& s, const uint8_t* payload, uint32_t len) noexcept {
    if (len > sizeof(s.bytes)) {
        s.len = 0xFF;
        return false;
    }
    if (s.len == len && std::memcmp(s.bytes, payload, len) == 0) {
        return true;
    }
    s.len = static_cast<uint8_t>(len);
    std::memcpy(s.bytes, payload, len);
    scope_dirty_ = true;
    return false;
}

void StreamStats::reset_scope() noexcept {
    if (!scope_dirty_) {
        return;
    }
    scope_dirty_ = false;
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
    created_live_ = 0u;
    created_used_ = 0u;
    contents_count_ = 0u;
    if (gen_ >= kMaxGen) {
        std::fill(created_table_.begin(), created_table_.end(), CreatedSlot{});
        std::fill(contents_table_.begin(), contents_table_.end(), ContentSlot{});
        gen_ = 1u;
    } else {
        ++gen_;
    }
    pending_split_op_ = 0xFFFF;
}

void StreamStats::rehash_created(size_t new_cap) noexcept {
    std::vector<CreatedSlot> next(new_cap);
    const size_t mask = new_cap - 1u;
    const uint32_t cur_gen = gen_;
    size_t live = 0;
    for (const CreatedSlot& s : created_table_) {
        if ((s.gen_sets >> 2) != cur_gen || (s.gen_sets & 3u) == kCreatedTombstone) {
            continue;
        }
        size_t idx = static_cast<size_t>(hash_u32(s.id)) & mask;
        while ((next[idx].gen_sets >> 2) == cur_gen) {
            idx = (idx + 1u) & mask;
        }
        next[idx] = s;
        ++live;
    }
    created_table_.swap(next);
    created_live_ = live;
    created_used_ = live;
}

void StreamStats::record_created(uint32_t id) noexcept {
    if (created_table_.empty()) {
        created_table_.resize(kInitialCreatedSlots);
    } else if (created_used_ * 2u >= created_table_.size()) {
        const size_t cap = created_table_.size();
        if (created_live_ * 4u < cap) {
            rehash_created(cap);
        } else if (cap < kMaxCreatedSlots) {
            rehash_created(cap * 2u);
        } else if (created_live_ < created_used_) {
            rehash_created(cap);
        }
    }
    const size_t cap = created_table_.size();
    const size_t mask = cap - 1u;
    const uint32_t cur_gen = gen_;
    const uint32_t fresh = cur_gen << 2;
    size_t idx = static_cast<size_t>(hash_u32(id)) & mask;
    size_t first_tomb = cap;
    for (size_t probed = 0; probed < cap; ++probed) {
        CreatedSlot& s = created_table_[idx];
        if ((s.gen_sets >> 2) != cur_gen) {
            if (first_tomb != cap) {
                created_table_[first_tomb] = CreatedSlot{fresh, id};
            } else {
                if (created_used_ + 1u >= cap) {
                    return;
                }
                s = CreatedSlot{fresh, id};
                ++created_used_;
            }
            ++created_live_;
            return;
        }
        if (s.id == id) {
            if ((s.gen_sets & 3u) == kCreatedTombstone) {
                ++created_live_;
            }
            s.gen_sets = fresh;
            return;
        }
        if (first_tomb == cap && (s.gen_sets & 3u) == kCreatedTombstone) {
            first_tomb = idx;
        }
        idx = (idx + 1u) & mask;
    }
}

void StreamStats::note_created_set(uint32_t id) noexcept {
    if (created_live_ == 0u) {
        return;
    }
    const size_t mask = created_table_.size() - 1u;
    const uint32_t cur_gen = gen_;
    size_t idx = static_cast<size_t>(hash_u32(id)) & mask;
    while ((created_table_[idx].gen_sets >> 2) == cur_gen) {
        CreatedSlot& s = created_table_[idx];
        if (s.id == id) {
            const uint32_t sets = s.gen_sets & 3u;
            if (sets < 2u) {
                s.gen_sets = (cur_gen << 2) | (sets + 1u);
            }
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

void StreamStats::note_created_destroy(uint32_t id) noexcept {
    if (created_live_ == 0u) {
        return;
    }
    const size_t mask = created_table_.size() - 1u;
    const uint32_t cur_gen = gen_;
    size_t idx = static_cast<size_t>(hash_u32(id)) & mask;
    while ((created_table_[idx].gen_sets >> 2) == cur_gen) {
        CreatedSlot& s = created_table_[idx];
        if (s.id == id) {
            const uint32_t sets = s.gen_sets & 3u;
            if (sets != kCreatedTombstone) {
                ++t_.bind_group_create_destroy;
                if (sets == 1u) {
                    ++t_.bind_group_set_once;
                }
                s.gen_sets = (cur_gen << 2) | kCreatedTombstone;
                --created_live_;
            }
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

void StreamStats::rehash_contents(size_t new_cap) noexcept {
    std::vector<ContentSlot> next(new_cap);
    const size_t mask = new_cap - 1u;
    const uint32_t cur_gen = gen_;
    for (const ContentSlot& s : contents_table_) {
        if (s.gen != cur_gen) {
            continue;
        }
        size_t idx = static_cast<size_t>(s.hash) & mask;
        while (next[idx].gen == cur_gen) {
            idx = (idx + 1u) & mask;
        }
        next[idx] = s;
    }
    contents_table_.swap(next);
}

void StreamStats::note_content_hash(uint64_t hash) noexcept {
    if (contents_table_.empty()) {
        contents_table_.resize(kInitialContentSlots);
    } else if (contents_count_ < kMaxContents && contents_count_ * 2u >= contents_table_.size()) {
        rehash_contents(std::min(contents_table_.size() * 2u, kMaxContentSlots));
    }
    const size_t mask = contents_table_.size() - 1u;
    const uint32_t cur_gen = gen_;
    size_t idx = static_cast<size_t>(hash) & mask;
    while (contents_table_[idx].gen == cur_gen) {
        if (contents_table_[idx].hash == hash) {
            ++t_.bind_group_dup_content;
            return;
        }
        idx = (idx + 1u) & mask;
    }
    if (contents_count_ < kMaxContents) {
        contents_table_[idx].hash = hash;
        contents_table_[idx].gen = cur_gen;
        ++contents_count_;
    }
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
        if (op == op_u16(GpuOpcode::SetComputePipeline) && len >= sizeof(uint32_t)) {
            const uint32_t id = read_u32(p);
            if (id != compute_pipeline_id_) {
                compute_pipeline_id_ = id;
                compute_source_ = pipeline_source(id);
            }
        }
        repeated = repeat(op == op_u16(GpuOpcode::SetPipeline) ? pipeline_ : compute_pipeline_, p, len);
        if (!repeated) {
            std::fill(std::begin(pipeline_changed_), std::end(pipeline_changed_), true);
            scope_dirty_ = true;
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
            note_created_set(id);
        }
        break;
    case GpuOpcode::CreateBindGroup2:
        if (len >= sizeof(GpuCreateBindGroup2Payload)) {
            ++t_.bind_group_creates;
            record_created(read_u32(p));
            note_content_hash(hash_bytes(p + sizeof(uint32_t), len - sizeof(uint32_t)));
        }
        break;
    case GpuOpcode::DestroyResource:
        if (len >= sizeof(GpuDestroyResourcePayload)) {
            note_created_destroy(read_u32(p));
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
        ++t_.dispatches_by_source[static_cast<size_t>(compute_source_)];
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
    order.clear();
    for (size_t i = 0; i < kDispatchSources; ++i) {
        if (t.dispatches_by_source[i] != prev_.dispatches_by_source[i]) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return t.dispatches_by_source[a] - prev_.dispatches_by_source[a] >
               t.dispatches_by_source[b] - prev_.dispatches_by_source[b];
    });
    if (!order.empty()) {
        line += "; dispatches by source:";
    }
    for (const size_t i : order) {
        std::snprintf(buf, sizeof(buf), " %s %.0f", dispatch_source_name(static_cast<DispatchSource>(i)),
                      per(t.dispatches_by_source[i], prev_.dispatches_by_source[i]));
        line += buf;
    }
    prev_presents_ = presents;
    prev_ = t;
    return line;
}

}  // namespace playgta6::gpu::ring_packets
