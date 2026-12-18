#include "gpu/ro_pack_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::ro_pack {

void build_pack_plan(std::span<const ResolvedEntry> entries,
                     PackPlan* out,
                     uint32_t max_entry_bytes,
                     uint64_t max_total_bytes) {
    if (out == nullptr) {
        return;
    }
    out->clear();
    const uint32_t n = static_cast<uint32_t>(entries.size());
    out->entry_count = n;
    out->header_words.assign(static_cast<size_t>(n) * 2u, 0u);
    const uint32_t data_start = data_start_word_for_entries(n);
    out->data_start_word = data_start;

    const uint64_t max_words_u64 = std::min<uint64_t>(max_total_bytes / 4ull, uint64_t{UINT32_MAX} - kDataAlignWords);
    const uint32_t max_total_words = static_cast<uint32_t>(max_words_u64);
    const uint32_t max_entry_words = max_entry_bytes / 4u;

    struct Candidate {
        uint32_t buffer_id = 0;
        uint32_t clamped_words = 0;
        uint32_t owner = 0;
        uint32_t copied_word_offset = 0;
        uint32_t copied_words = 0;
        uint64_t src_off = 0;
        uint64_t src_end = 0;
        uint64_t view_words = 0;
        bool valid = false;
    };
    Candidate stack_candidates[kMaxEntries];
    std::vector<Candidate> heap_candidates;
    Candidate* info = stack_candidates;
    if (n > kMaxEntries) {
        heap_candidates.resize(n);
        info = heap_candidates.data();
    } else {
        for (uint32_t k = 0; k < n; ++k) {
            info[k] = Candidate{};
        }
    }

    uint32_t valid_count = 0u;
    for (uint32_t k = 0; k < n; ++k) {
        const ResolvedEntry& e = entries[k];
        const uint64_t aligned_src_off = e.src_byte_offset & ~3ull;
        if (e.buffer_id == 0 || e.src_byte_size < 4ull || (aligned_src_off / 4ull) > uint64_t{UINT32_MAX}) {
            out->header_words[static_cast<size_t>(k) * 2u + 0u] = 0u;
            out->header_words[static_cast<size_t>(k) * 2u + 1u] = 0u;
            ++out->zero_entries;
            continue;
        }
        const uint64_t view_words = e.src_byte_size / 4ull;
        out->view_bytes += view_words * 4ull;
        out->max_view_bytes = std::max<uint64_t>(out->max_view_bytes, view_words * 4ull);
        if (view_words * 4ull > kDefaultMaxEntryBytes) {
            ++out->over_default_entries;
            out->over_default_bytes += view_words * 4ull;
        }
        const uint64_t clamped_bytes = std::min<uint64_t>(e.src_byte_size, uint64_t{max_entry_words} * 4ull);
        const uint32_t clamped_words = static_cast<uint32_t>(clamped_bytes / 4ull);
        if (clamped_words == 0u || aligned_src_off > UINT64_MAX - uint64_t{clamped_words} * 4ull) {
            ++out->truncated_entries;
            out->truncated_bytes += view_words * 4ull;
            out->header_words[static_cast<size_t>(k) * 2u + 0u] = 0u;
            out->header_words[static_cast<size_t>(k) * 2u + 1u] = 0u;
            ++out->zero_entries;
            continue;
        }
        Candidate& c = info[k];
        c.buffer_id = e.buffer_id;
        c.clamped_words = clamped_words;
        c.owner = k;
        c.src_off = aligned_src_off;
        c.src_end = aligned_src_off + uint64_t{clamped_words} * 4ull;
        c.view_words = view_words;
        c.valid = true;
        ++valid_count;
    }

    // Deduplicate identical or contained spans within the same set: each entry points to the
    // largest containing span in the same buffer (ties broken by lowest slot index).
    if (valid_count > 1u) {
        for (uint32_t k = 0; k < n; ++k) {
            if (!info[k].valid) {
                continue;
            }
            uint32_t best = k;
            uint64_t best_span = info[k].src_end - info[k].src_off;
            for (uint32_t m = 0; m < n; ++m) {
                if (m == k || !info[m].valid || info[m].buffer_id != info[k].buffer_id) {
                    continue;
                }
                if (info[m].src_off <= info[k].src_off && info[m].src_end >= info[k].src_end) {
                    const uint64_t span = info[m].src_end - info[m].src_off;
                    if (span > best_span || (span == best_span && m < best)) {
                        best = m;
                        best_span = span;
                    }
                }
            }
            info[k].owner = best;
        }
    }

    // Pass 1: emit copies for maximal owner spans in ascending slot order.
    uint32_t cursor_word = data_start;
    for (uint32_t k = 0; k < n; ++k) {
        if (!info[k].valid || info[k].owner != k) {
            continue;
        }
        uint32_t word_len = info[k].clamped_words;
        if (word_len != 0u && cursor_word < max_total_words) {
            word_len = std::min(word_len, max_total_words - cursor_word);
        } else {
            word_len = 0u;
        }
        if (word_len < info[k].view_words) {
            ++out->truncated_entries;
            out->truncated_bytes += (info[k].view_words - word_len) * 4ull;
        }
        if (word_len == 0u) {
            out->header_words[static_cast<size_t>(k) * 2u + 0u] = 0u;
            out->header_words[static_cast<size_t>(k) * 2u + 1u] = 0u;
            ++out->zero_entries;
            continue;
        }
        out->copied_bytes += uint64_t{word_len} * 4ull;

        const uint32_t word_offset = cursor_word;
        out->header_words[static_cast<size_t>(k) * 2u + 0u] = word_offset;
        out->header_words[static_cast<size_t>(k) * 2u + 1u] = word_len;
        info[k].copied_word_offset = word_offset;
        info[k].copied_words = word_len;

        CopyOp op{};
        op.entry_index = k;
        op.src_buffer_id = info[k].buffer_id;
        op.dst_buffer_id = 0u;
        op.src_byte_offset = info[k].src_off;
        op.dst_byte_offset = static_cast<uint64_t>(word_offset) * 4ull;
        op.word_offset = word_offset;
        op.word_len = word_len;
        out->copies.push_back(op);

        cursor_word = align_up_u32(cursor_word + word_len, kDataAlignWords);
        ++out->non_zero_entries;
    }

    // Pass 2: alias identical or contained spans directly into their owner's copied slice range.
    for (uint32_t k = 0; k < n; ++k) {
        if (!info[k].valid || info[k].owner == k) {
            continue;
        }
        const Candidate& ow = info[info[k].owner];
        const uint64_t rel_words_u64 = (info[k].src_off - ow.src_off) / 4ull;
        uint32_t word_len = 0u;
        if (rel_words_u64 < uint64_t{ow.copied_words}) {
            word_len = std::min<uint32_t>(info[k].clamped_words,
                                          ow.copied_words - static_cast<uint32_t>(rel_words_u64));
        }
        if (word_len < info[k].view_words) {
            ++out->truncated_entries;
            out->truncated_bytes += (info[k].view_words - word_len) * 4ull;
        }
        if (word_len == 0u) {
            out->header_words[static_cast<size_t>(k) * 2u + 0u] = 0u;
            out->header_words[static_cast<size_t>(k) * 2u + 1u] = 0u;
            ++out->zero_entries;
            continue;
        }
        const uint32_t word_offset = ow.copied_word_offset + static_cast<uint32_t>(rel_words_u64);
        out->header_words[static_cast<size_t>(k) * 2u + 0u] = word_offset;
        out->header_words[static_cast<size_t>(k) * 2u + 1u] = word_len;
        ++out->non_zero_entries;
    }

    out->total_words = std::max<uint32_t>(cursor_word, kMinSliceBytes / 4u);
    out->total_bytes = static_cast<uint64_t>(out->total_words) * 4ull;
}

MegaBufferPool::MegaBufferPool(PoolConfig config) noexcept : config_(config) {
    if (config_.max_slabs == 0u) {
        config_.max_slabs = 1u;
    }
    if (config_.max_slab_bytes < kSliceAlignBytes) {
        config_.max_slab_bytes = kSliceAlignBytes;
    }
    if (config_.max_total_bytes < config_.max_slab_bytes) {
        config_.max_total_bytes = config_.max_slab_bytes;
    }
    config_.initial_slab_bytes =
        std::clamp(align_up_u64(std::max<uint64_t>(config_.initial_slab_bytes, kSliceAlignBytes), kSliceAlignBytes),
                   uint64_t{kSliceAlignBytes}, config_.max_slab_bytes);
}

uint64_t MegaBufferPool::choose_slab_capacity(uint64_t min_bytes) const noexcept {
    uint64_t cap = config_.initial_slab_bytes;
    while (cap < min_bytes && cap < config_.max_slab_bytes) {
        const uint64_t doubled = cap <= (config_.max_slab_bytes / 2ull) ? (cap * 2ull) : config_.max_slab_bytes;
        if (doubled <= cap) {
            break;
        }
        cap = doubled;
    }
    cap = std::max(cap, align_up_u64(min_bytes, kSliceAlignBytes));
    return std::min(cap, config_.max_slab_bytes);
}

size_t MegaBufferPool::find_oldest_slab_index() const noexcept {
    size_t best = 0;
    for (size_t i = 1; i < slabs_.size(); ++i) {
        if (slabs_[i].last_use_tick < slabs_[best].last_use_tick) {
            best = i;
        }
    }
    return best;
}

Slice MegaBufferPool::allocate_slice(uint64_t required_bytes,
                                     const std::function<uint32_t()>& alloc_id,
                                     const std::function<void(uint32_t id, uint64_t byte_size)>& emit_create,
                                     std::vector<uint32_t>* retired_buffers,
                                     bool* out_wrapped) {
    if (out_wrapped != nullptr) {
        *out_wrapped = false;
    }
    const uint64_t bind_size = align_up_u64(std::max<uint64_t>(required_bytes, kMinSliceBytes), 16ull);
    const uint64_t stride = align_up_u64(bind_size, kSliceAlignBytes);
    if (stride > config_.max_slab_bytes || stride > config_.max_total_bytes) {
        return {};
    }

    auto commit_from_slab = [&](size_t idx) -> Slice {
        Slab& slab = slabs_[idx];
        const uint64_t off = slab.cursor;
        slab.cursor += stride;
        slab.last_use_tick = ++use_tick_;
        active_slab_ = idx;
        ++slices_allocated_;
        return Slice{slab.buffer_id, off, bind_size};
    };

    // 1. Fast path: active slab has room.
    if (!slabs_.empty() && active_slab_ < slabs_.size()) {
        const Slab& cur = slabs_[active_slab_];
        if (cur.cursor + stride <= cur.capacity) {
            return commit_from_slab(active_slab_);
        }
    }

    // 2. Scan existing slabs for one with remaining space (preferring empty/recycled slabs).
    for (size_t offset = 1; offset <= slabs_.size(); ++offset) {
        const size_t idx = (active_slab_ + offset) % slabs_.size();
        if (slabs_[idx].cursor + stride <= slabs_[idx].capacity) {
            return commit_from_slab(idx);
        }
    }

    // 3. Allocate a new slab if under both slab-count and total-byte caps.
    const uint64_t desired_cap = choose_slab_capacity(stride);
    if (slabs_.size() < config_.max_slabs && total_bytes_ + stride <= config_.max_total_bytes) {
        const uint64_t room = config_.max_total_bytes - total_bytes_;
        const uint64_t cap = std::max(stride, std::min(desired_cap, align_up_u64(room, kSliceAlignBytes)));
        if (cap <= room) {
            const uint32_t id = alloc_id ? alloc_id() : 0u;
            if (id == 0u) {
                return {};
            }
            if (emit_create) {
                emit_create(id, cap);
            }
            Slab slab{};
            slab.buffer_id = id;
            slab.capacity = cap;
            slab.cursor = 0;
            slab.last_use_tick = 0;
            slabs_.push_back(slab);
            total_bytes_ += cap;
            ++buffers_created_;
            return commit_from_slab(slabs_.size() - 1u);
        }
    }

    // 4. Pool is at capacity: wrap to the oldest slab large enough to hold `stride`.
    size_t wrap_idx = SIZE_MAX;
    for (size_t i = 0; i < slabs_.size(); ++i) {
        if (slabs_[i].capacity >= stride &&
            (wrap_idx == SIZE_MAX || slabs_[i].last_use_tick < slabs_[wrap_idx].last_use_tick)) {
            wrap_idx = i;
        }
    }
    if (wrap_idx != SIZE_MAX) {
        slabs_[wrap_idx].cursor = 0;
        ++pool_wraps_;
        if (out_wrapped != nullptr) {
            *out_wrapped = true;
        }
        return commit_from_slab(wrap_idx);
    }

    // 5. No existing slab is large enough (a single dispatch grew past initial_slab_bytes):
    // retire oldest slabs until there is room within max_total_bytes and create one larger slab.
    while (!slabs_.empty() &&
           (slabs_.size() >= config_.max_slabs || total_bytes_ + desired_cap > config_.max_total_bytes)) {
        const size_t victim = find_oldest_slab_index();
        if (retired_buffers != nullptr) {
            retired_buffers->push_back(slabs_[victim].buffer_id);
        }
        total_bytes_ -= slabs_[victim].capacity;
        slabs_.erase(slabs_.begin() + static_cast<ptrdiff_t>(victim));
        ++buffers_retired_;
        if (active_slab_ >= slabs_.size()) {
            active_slab_ = 0;
        }
    }
    const uint64_t final_cap = std::min(desired_cap, config_.max_total_bytes - total_bytes_);
    if (final_cap < stride) {
        return {};
    }
    const uint32_t id = alloc_id ? alloc_id() : 0u;
    if (id == 0u) {
        return {};
    }
    if (emit_create) {
        emit_create(id, final_cap);
    }
    Slab slab{};
    slab.buffer_id = id;
    slab.capacity = final_cap;
    slab.cursor = 0;
    slab.last_use_tick = 0;
    slabs_.push_back(slab);
    total_bytes_ += final_cap;
    ++buffers_created_;
    ++pool_wraps_;
    if (out_wrapped != nullptr) {
        *out_wrapped = true;
    }
    return commit_from_slab(slabs_.size() - 1u);
}

void MegaBufferPool::begin_frame(const std::unordered_set<uint32_t>* pinned_buffers) noexcept {
    bool any_reset = false;
    for (Slab& slab : slabs_) {
        if (pinned_buffers != nullptr && pinned_buffers->count(slab.buffer_id) != 0) {
            continue;
        }
        if (slab.cursor != 0) {
            slab.cursor = 0;
            any_reset = true;
        }
    }
    if (any_reset) {
        ++frame_resets_;
    }
}

void MegaBufferPool::release_all(std::vector<uint32_t>* retired_buffers) {
    for (const Slab& slab : slabs_) {
        if (retired_buffers != nullptr && slab.buffer_id != 0u) {
            retired_buffers->push_back(slab.buffer_id);
        }
        ++buffers_retired_;
    }
    slabs_.clear();
    active_slab_ = 0;
    total_bytes_ = 0;
}

PoolStats MegaBufferPool::stats() const noexcept {
    PoolStats s{};
    s.buffers_created = buffers_created_;
    s.buffers_retired = buffers_retired_;
    s.slices_allocated = slices_allocated_;
    s.pool_wraps = pool_wraps_;
    s.frame_resets = frame_resets_;
    s.live_slabs = slabs_.size();
    s.live_bytes = total_bytes_;
    return s;
}

const char* copy_shader_wgsl() noexcept {
    return R"(struct RoPackCopyParams {
    src_word_offset: u32,
    dst_word_offset: u32,
    word_count: u32,
    stride: u32,
};

@group(0) @binding(0) var<uniform> params: RoPackCopyParams;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let src_len = arrayLength(&src);
    let dst_len = arrayLength(&dst);
    let stride = max(params.stride, 64u);
    var i = gid.x;
    loop {
        if (i >= params.word_count) {
            break;
        }
        let s = params.src_word_offset + i;
        let d = params.dst_word_offset + i;
        if (d < dst_len) {
            dst[d] = select(0u, src[s], s < src_len);
        }
        i = i + stride;
    }
}
)";
}

uint32_t copy_dispatch_workgroups(uint32_t word_count) noexcept {
    if (word_count == 0u) {
        return 0u;
    }
    const uint32_t groups = (word_count + (kCopyWorkgroupSize - 1u)) / kCopyWorkgroupSize;
    return std::min(groups, kMaxWorkgroupsPerDim);
}

void populate_slice_offsets(PackPlan* plan, const Slice& slice) noexcept {
    if (plan == nullptr) {
        return;
    }
    for (CopyOp& op : plan->copies) {
        op.dst_buffer_id = slice.buffer_id;
        op.dst_byte_offset = slice.byte_offset + static_cast<uint64_t>(op.word_offset) * 4ull;
    }
}

void emit_header_write(CommandEncoder& encoder, const Slice& slice, const PackPlan& plan) {
    if (!slice.valid() || slice.byte_offset > uint64_t{UINT32_MAX}) {
        return;
    }
    const uint32_t dst_off = static_cast<uint32_t>(slice.byte_offset);
    if (plan.header_words.empty()) {
        static constexpr uint32_t kZeroHeader[4] = {0u, 0u, 0u, 0u};
        encoder.write_buffer(slice.buffer_id, dst_off, kZeroHeader, sizeof(kZeroHeader));
        return;
    }
    const uint32_t header_bytes = static_cast<uint32_t>(plan.header_words.size() * sizeof(uint32_t));
    encoder.write_buffer(slice.buffer_id, dst_off, plan.header_words.data(), header_bytes);
}

bool emit_gpu_ordered_header_copy(CommandEncoder& encoder,
                                  uint32_t copy_pipeline_id,
                                  uint32_t copy_bind_group_id,
                                  uint32_t params_ring_id,
                                  uint32_t ring_capacity_bytes,
                                  uint32_t (*alloc_ring)(void* ctx, uint32_t bytes),
                                  void* alloc_ctx,
                                  uint32_t dst_buffer_id,
                                  uint64_t dst_byte_offset,
                                  std::span<const uint32_t> header_words,
                                  uint32_t min_zero_words) {
    if (dst_buffer_id == 0u || dst_byte_offset > uint64_t{UINT32_MAX}) {
        return false;
    }
    static constexpr uint32_t kZeroWords[16] = {};
    const uint32_t* src_words = header_words.data();
    uint32_t total_words = static_cast<uint32_t>(header_words.size());
    if (src_words == nullptr || total_words == 0u) {
        src_words = kZeroWords;
        total_words = std::min<uint32_t>(std::max<uint32_t>(min_zero_words, 4u), 16u);
    }
    if (copy_pipeline_id == 0u || copy_bind_group_id == 0u || params_ring_id == 0u ||
        alloc_ring == nullptr || ring_capacity_bytes < 2u * kSliceAlignBytes) {
        encoder.write_buffer(dst_buffer_id, static_cast<uint32_t>(dst_byte_offset), src_words,
                             total_words * static_cast<uint32_t>(sizeof(uint32_t)));
        return false;
    }
    const uint32_t max_chunk_bytes = (ring_capacity_bytes - kSliceAlignBytes) & ~(kSliceAlignBytes - 1u);
    const uint32_t max_chunk_words = std::max<uint32_t>(max_chunk_bytes / 4u, 1u);
    uint32_t word_pos = 0u;
    bool dispatched = false;
    while (word_pos < total_words) {
        const uint32_t chunk_words = std::min<uint32_t>(total_words - word_pos, max_chunk_words);
        const uint32_t chunk_bytes = chunk_words * static_cast<uint32_t>(sizeof(uint32_t));
        const uint32_t hdr_off = alloc_ring(alloc_ctx, chunk_bytes);
        CopyOp op{};
        op.src_buffer_id = params_ring_id;
        op.dst_buffer_id = dst_buffer_id;
        op.src_byte_offset = hdr_off;
        op.dst_byte_offset = dst_byte_offset + static_cast<uint64_t>(word_pos) * 4ull;
        op.word_offset = word_pos;
        op.word_len = chunk_words;
        if (copy_as_packet(op)) {
            encoder.write_buffer(params_ring_id, hdr_off, src_words + word_pos, chunk_bytes);
            emit_copy_buffer(encoder, op);  // no params slot
        } else {
            const uint32_t params_off = alloc_ring(alloc_ctx, static_cast<uint32_t>(sizeof(CopyPassParams)));
            const uint32_t aligned_hdr = align_up_u32(chunk_bytes, kSliceAlignBytes);
            if (params_off >= hdr_off && params_off - hdr_off == aligned_hdr &&
                static_cast<size_t>(params_off - hdr_off) + sizeof(CopyPassParams) <= 65536u) {
                const CopyPassParams params = copy_pass_params(op);
                const size_t rel = static_cast<size_t>(params_off - hdr_off);
                const size_t total = rel + sizeof(params);
                if (total <= 512u) {
                    uint8_t merged[512] = {};
                    std::memcpy(merged, src_words + word_pos, chunk_bytes);
                    std::memcpy(merged + rel, &params, sizeof(params));
                    encoder.write_buffer(params_ring_id, hdr_off, merged, static_cast<uint32_t>(total));
                } else {
                    std::vector<uint8_t> merged(total, 0u);
                    std::memcpy(merged.data(), src_words + word_pos, chunk_bytes);
                    std::memcpy(merged.data() + rel, &params, sizeof(params));
                    encoder.write_buffer(params_ring_id, hdr_off, merged.data(), static_cast<uint32_t>(total));
                }
                emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, params_off, op,
                                   /*write_params=*/false);
            } else {
                encoder.write_buffer(params_ring_id, hdr_off, src_words + word_pos, chunk_bytes);
                emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, params_off, op);
            }
            dispatched = true;
        }
        word_pos += chunk_words;
    }
    return dispatched;
}

namespace {
std::atomic<bool> g_copy_buffer_packet{false};
}  // namespace

void set_copy_buffer_packet(bool on) noexcept {
    g_copy_buffer_packet.store(on, std::memory_order_relaxed);
}

bool copy_buffer_packet() noexcept {
    return g_copy_buffer_packet.load(std::memory_order_relaxed);
}

bool copy_as_packet(const CopyOp& op) noexcept {
    return op.word_len != 0u && op.src_buffer_id != 0u && op.dst_buffer_id != 0u &&
           op.src_buffer_id != op.dst_buffer_id && copy_buffer_packet();
}

void emit_copy_buffer(CommandEncoder& encoder, const CopyOp& op) {
    GpuCopyBufferPayload c{};
    c.dst_id = op.dst_buffer_id;
    c.src_id = op.src_buffer_id;
    c.dst_offset = op.dst_byte_offset;
    c.src_offset = op.src_byte_offset;
    c.size = uint64_t{op.word_len} * 4u;
    encoder.emit_packet(kGpuOpcodeCopyBuffer, &c, sizeof(c));
}

CopyPassParams copy_pass_params(const CopyOp& op) {
    CopyPassParams params{};
    params.src_word_offset = static_cast<uint32_t>(op.src_byte_offset / 4ull);
    params.dst_word_offset = static_cast<uint32_t>(op.dst_byte_offset / 4ull);
    params.word_count = op.word_len;
    params.stride = copy_dispatch_workgroups(op.word_len) * kCopyWorkgroupSize;
    return params;
}

void emit_copy_dispatch(CommandEncoder& encoder,
                        uint32_t copy_pipeline_id,
                        uint32_t copy_bind_group_id,
                        uint32_t params_ring_id,
                        uint32_t params_ring_offset,
                        const CopyOp& op,
                        bool write_params) {
    if (op.word_len == 0u || copy_pipeline_id == 0u || copy_bind_group_id == 0u || params_ring_id == 0u) {
        return;
    }
    if (copy_as_packet(op)) {
        emit_copy_buffer(encoder, op);
        return;
    }
    const uint32_t groups = copy_dispatch_workgroups(op.word_len);
    if (write_params) {
        const CopyPassParams params = copy_pass_params(op);
        encoder.write_buffer(params_ring_id, params_ring_offset, &params, sizeof(params));
    }
    encoder.set_compute_pipeline(copy_pipeline_id);
    const GpuSetBindGroup2Payload set{0u, copy_bind_group_id, 1u, 0u};
    encoder.emit_pod_with_tail(GpuOpcode::SetBindGroup2, set, &params_ring_offset, sizeof(params_ring_offset));
    encoder.dispatch_compute(groups, 1u, 1u);
}

}  // namespace playgta6::gpu::ro_pack
