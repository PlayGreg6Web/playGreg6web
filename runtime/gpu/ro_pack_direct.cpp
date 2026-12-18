#include "gpu/ro_pack_direct.h"

#include <algorithm>

namespace playgta6::gpu::ro_pack_direct {

bool Bindings::operator==(const Bindings& o) const noexcept {
    if (count != o.count) {
        return false;
    }
    for (uint32_t j = 0; j < count; ++j) {
        if (b[j].buffer_id != o.b[j].buffer_id || b[j].byte_offset != o.b[j].byte_offset ||
            b[j].byte_size != o.b[j].byte_size) {
            return false;
        }
    }
    return true;
}

uint64_t Bindings::hash() const noexcept {
    uint64_t h = 0xcbf29ce484222325ull ^ count;
    auto mix = [&h](uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    };
    for (uint32_t j = 0; j < count; ++j) {
        mix(b[j].buffer_id);
        mix(b[j].byte_offset);
        mix(b[j].byte_size);
    }
    return h;
}

void build_plan(std::span<const ro_pack::ResolvedEntry> entries,
                uint32_t direct_count,
                uint32_t max_entry_bytes,
                uint64_t max_total_bytes,
                Scratch* scratch,
                ro_pack::PackPlan* plan,
                Bindings* out,
                uint64_t max_binding_bytes) {
    if (out != nullptr) {
        out->count = 0;
    }
    direct_count = std::min(direct_count, kMaxDirect);
    if (direct_count == 0 || scratch == nullptr || out == nullptr) {
        ro_pack::build_pack_plan(entries, plan, max_entry_bytes, max_total_bytes);
        return;
    }
    const uint32_t n = static_cast<uint32_t>(entries.size());
    const uint64_t kMaxRelSpanBytes = (uint64_t{kRelWordMask} + 1ull) * 4ull;
    const uint64_t span_limit_bytes = std::min(max_binding_bytes, kMaxRelSpanBytes) & ~3ull;

    scratch->order.clear();
    for (uint32_t k = 0; k < n; ++k) {
        const ro_pack::ResolvedEntry& e = entries[k];
        if (e.buffer_id == 0u || e.src_byte_size < 4ull) {
            continue;
        }
        const uint64_t src = e.src_byte_offset & ~3ull;
        const uint64_t view_bytes = (e.src_byte_size / 4ull) * 4ull;
        const uint64_t aligned = src & ~(kOffsetAlign - 1ull);
        if (src > UINT64_MAX - view_bytes || (src - aligned) + 4ull > span_limit_bytes) {
            continue;
        }
        scratch->order.push_back(k);
    }

    // Group eligible views by (buffer_id, offset) into <= span_limit_bytes windows so multiple
    // views into the same buffer share one direct binding slot without extra truncation.
    std::sort(scratch->order.begin(), scratch->order.end(), [&](uint32_t a, uint32_t b) {
        const ro_pack::ResolvedEntry& ea = entries[a];
        const ro_pack::ResolvedEntry& eb = entries[b];
        if (ea.buffer_id != eb.buffer_id) {
            return ea.buffer_id < eb.buffer_id;
        }
        const uint64_t sa = ea.src_byte_offset & ~3ull;
        const uint64_t sb = eb.src_byte_offset & ~3ull;
        return sa != sb ? sa < sb : a < b;
    });

    scratch->groups.clear();
    for (uint32_t idx = 0; idx < static_cast<uint32_t>(scratch->order.size()); ++idx) {
        const uint32_t k = scratch->order[idx];
        const ro_pack::ResolvedEntry& e = entries[k];
        const uint64_t src = e.src_byte_offset & ~3ull;
        const uint64_t view_bytes = (e.src_byte_size / 4ull) * 4ull;
        const uint64_t end = src + view_bytes;
        const uint64_t aligned = src & ~(kOffsetAlign - 1ull);

        if (!scratch->groups.empty()) {
            Scratch::Group& g = scratch->groups.back();
            if (g.buffer_id == e.buffer_id && end - g.byte_offset <= span_limit_bytes) {
                g.count += 1u;
                g.min_slot = std::min(g.min_slot, k);
                g.byte_size = std::max(g.byte_size, end - g.byte_offset);
                if (end > g.covered_end) {
                    g.unique_view_bytes += end - std::max(src, g.covered_end);
                    g.covered_end = end;
                }
                continue;
            }
        }
        Scratch::Group g{};
        g.buffer_id = e.buffer_id;
        g.min_slot = k;
        g.first = idx;
        g.count = 1u;
        g.byte_offset = aligned;
        g.byte_size = std::min(end - aligned, span_limit_bytes);
        g.covered_end = end;
        g.unique_view_bytes = view_bytes;
        scratch->groups.push_back(g);
    }

    const size_t group_count = scratch->groups.size();
    scratch->group_order.resize(group_count);
    for (uint32_t i = 0; i < static_cast<uint32_t>(group_count); ++i) {
        scratch->group_order[i] = i;
    }
    const size_t picked = std::min<size_t>(direct_count, group_count);
    auto larger = [&](uint32_t a, uint32_t b) {
        const Scratch::Group& ga = scratch->groups[a];
        const Scratch::Group& gb = scratch->groups[b];
        return ga.unique_view_bytes != gb.unique_view_bytes ? ga.unique_view_bytes > gb.unique_view_bytes
                                                            : ga.min_slot < gb.min_slot;
    };
    std::partial_sort(scratch->group_order.begin(), scratch->group_order.begin() + static_cast<ptrdiff_t>(picked),
                      scratch->group_order.end(), larger);

    scratch->packed.assign(entries.begin(), entries.end());
    for (size_t j = 0; j < picked; ++j) {
        const Scratch::Group& g = scratch->groups[scratch->group_order[j]];
        for (uint32_t m = 0; m < g.count; ++m) {
            scratch->packed[scratch->order[g.first + m]] = ro_pack::ResolvedEntry{};
        }
    }
    ro_pack::build_pack_plan(scratch->packed, plan, max_entry_bytes, max_total_bytes);

    const uint64_t max_words = span_limit_bytes / 4ull;
    for (size_t j = 0; j < picked; ++j) {
        const Scratch::Group& g = scratch->groups[scratch->group_order[j]];
        Binding& bd = out->b[j];
        bd.buffer_id = g.buffer_id;
        bd.slot = g.min_slot;
        bd.byte_offset = g.byte_offset;
        bd.byte_size = g.byte_size;

        for (uint32_t m = 0; m < g.count; ++m) {
            const uint32_t k = scratch->order[g.first + m];
            const ro_pack::ResolvedEntry& e = entries[k];
            const uint64_t src = e.src_byte_offset & ~3ull;
            const uint64_t rel_words = (src - g.byte_offset) / 4ull;
            const uint64_t view_words = e.src_byte_size / 4ull;
            const uint64_t words = std::min(view_words, max_words - rel_words);
            plan->header_words[size_t{k} * 2u + 0u] =
                (static_cast<uint32_t>(j) << kSlotShift) | static_cast<uint32_t>(rel_words);
            plan->header_words[size_t{k} * 2u + 1u] = kFlag | static_cast<uint32_t>(words);

            // build_pack_plan saw an empty slot here; account the view as bound directly instead.
            --plan->zero_entries;
            ++plan->non_zero_entries;
            ++plan->direct_entries;
            plan->direct_bytes += words * 4ull;
            plan->view_bytes += view_words * 4ull;
            plan->max_view_bytes = std::max<uint64_t>(plan->max_view_bytes, view_words * 4ull);
            if (view_words * 4ull > ro_pack::kDefaultMaxEntryBytes) {
                ++plan->over_default_entries;
                plan->over_default_bytes += view_words * 4ull;
            }
            if (words < view_words) {
                ++plan->truncated_entries;
                plan->truncated_bytes += (view_words - words) * 4ull;
                ++plan->direct_truncated_entries;
            }
        }
    }
    out->count = static_cast<uint32_t>(picked);
}

void fill_unused(Bindings* out, uint32_t direct_count, const ro_pack::Slice& slice) noexcept {
    if (out == nullptr) {
        return;
    }
    direct_count = std::min(direct_count, kMaxDirect);
    for (uint32_t j = out->count; j < direct_count; ++j) {
        out->b[j] = Binding{slice.buffer_id, 0u, slice.byte_offset, slice.byte_size};
    }
    out->count = std::max(out->count, direct_count);
}

GpuBindGroupLayoutEntry layout_entry(uint32_t j, uint32_t visibility) noexcept {
    GpuBindGroupLayoutEntry entry{};
    entry.binding = kBindBase + j;
    entry.visibility = visibility;
    entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
    return entry;
}

uint32_t write_bind_entries(const Bindings& bindings, GpuBindGroupEntry2* out) noexcept {
    for (uint32_t j = 0; j < bindings.count; ++j) {
        out[j] = GpuBindGroupEntry2{};
        out[j].binding = kBindBase + j;
        out[j].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
        out[j].resource_id = bindings.b[j].buffer_id;
        out[j].offset = bindings.b[j].byte_offset;
        out[j].size = bindings.b[j].byte_size;
    }
    return bindings.count;
}

}  // namespace playgta6::gpu::ro_pack_direct
