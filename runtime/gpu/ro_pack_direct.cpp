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
    scratch->order.clear();
    for (uint32_t k = 0; k < n; ++k) {
        if (entries[k].buffer_id != 0 && entries[k].src_byte_size >= 4ull) {
            scratch->order.push_back(k);
        }
    }
    const size_t picked = std::min<size_t>(direct_count, scratch->order.size());
    auto larger = [&](uint32_t a, uint32_t b) {
        return entries[a].src_byte_size != entries[b].src_byte_size
                   ? entries[a].src_byte_size > entries[b].src_byte_size
                   : a < b;
    };
    std::partial_sort(scratch->order.begin(), scratch->order.begin() + static_cast<ptrdiff_t>(picked),
                      scratch->order.end(), larger);

    scratch->packed.assign(entries.begin(), entries.end());
    for (size_t j = 0; j < picked; ++j) {
        scratch->packed[scratch->order[j]] = ro_pack::ResolvedEntry{};
    }
    ro_pack::build_pack_plan(scratch->packed, plan, max_entry_bytes, max_total_bytes);

    const uint64_t max_words = max_binding_bytes / 4ull;
    for (size_t j = 0; j < picked; ++j) {
        const uint32_t k = scratch->order[j];
        const ro_pack::ResolvedEntry& e = entries[k];
        const uint64_t src = e.src_byte_offset & ~3ull;
        const uint64_t aligned = src & ~(kOffsetAlign - 1ull);
        const uint64_t delta_words = (src - aligned) / 4ull;
        const uint64_t view_words = e.src_byte_size / 4ull;
        const uint64_t words = std::min(view_words, max_words - delta_words);
        Binding& bd = out->b[j];
        bd.buffer_id = e.buffer_id;
        bd.slot = k;
        bd.byte_offset = aligned;
        bd.byte_size = (delta_words + words) * 4ull;
        plan->header_words[size_t{k} * 2u + 0u] = (static_cast<uint32_t>(j) << 8) | static_cast<uint32_t>(delta_words);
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
