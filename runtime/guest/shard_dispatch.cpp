#include "guest/shard_dispatch.h"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace playgta6::guest {

namespace {

void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

std::string format_hex(uint64_t value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(value));
    return std::string(buf);
}

inline size_t hash_guest_va(uint64_t va, size_t mask) noexcept {
    uint64_t x = va;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<size_t>(x) & mask;
}

}  // namespace

bool ShardDispatchRegistry::add_table(const Pg6ShardDispatchTable& table, std::string* error) {
    if (table.version != kPg6ShardDispatchVersion) {
        set_error(error, "unsupported shard dispatch table version " +
                             std::to_string(table.version) + " (expected " +
                             std::to_string(kPg6ShardDispatchVersion) + ")");
        return false;
    }

    if (table.shard_count > 0 && table.shards == nullptr) {
        set_error(error, "shard dispatch table has non-zero shard_count with null shards pointer");
        return false;
    }

    if (table.entry_count > 0 && table.entries == nullptr) {
        set_error(error, "shard dispatch table has non-zero entry_count with null entries pointer");
        return false;
    }

    if (table.entry_count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        set_error(error, "shard dispatch table entry_count exceeds addressable size");
        return false;
    }

    const size_t base_shard_offset = shards_.size();
    const uint64_t total_shards =
        static_cast<uint64_t>(base_shard_offset) + static_cast<uint64_t>(table.shard_count);
    if (total_shards > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        set_error(error, "combined shard count exceeds uint32_t capacity");
        return false;
    }

    for (uint32_t i = 0; i < table.shard_count; ++i) {
        if (table.shards[i] == nullptr) {
            set_error(error, "null shard dispatcher at shard_idx " + std::to_string(i));
            return false;
        }
    }

    const size_t incoming_count = static_cast<size_t>(table.entry_count);
    std::vector<Pg6ShardFunctionEntry> incoming;
    incoming.reserve(incoming_count);

    bool already_strictly_sorted = true;
    uint64_t prev_va = 0;
    for (size_t i = 0; i < incoming_count; ++i) {
        const Pg6ShardFunctionEntry& src = table.entries[i];
        if (src.shard_idx >= table.shard_count) {
            set_error(error, "entry " + std::to_string(i) + " (guest_va " +
                                 format_hex(src.guest_va) + ") has out-of-range shard_idx " +
                                 std::to_string(src.shard_idx) + " (shard_count " +
                                 std::to_string(table.shard_count) + ")");
            return false;
        }
        if (table.shards[src.shard_idx] == nullptr) {
            set_error(error, "entry " + std::to_string(i) + " (guest_va " +
                                 format_hex(src.guest_va) +
                                 ") references null shard dispatcher at shard_idx " +
                                 std::to_string(src.shard_idx));
            return false;
        }
        if (i > 0 && src.guest_va <= prev_va) {
            already_strictly_sorted = false;
        }
        prev_va = src.guest_va;
        Pg6ShardFunctionEntry remapped{};
        remapped.guest_va = src.guest_va;
        remapped.shard_idx = static_cast<uint32_t>(base_shard_offset + src.shard_idx);
        remapped.local_idx = src.local_idx;
        incoming.push_back(remapped);
    }

    if (!already_strictly_sorted) {
        std::sort(incoming.begin(), incoming.end(),
                  [](const Pg6ShardFunctionEntry& a, const Pg6ShardFunctionEntry& b) {
                      return a.guest_va < b.guest_va;
                  });

        for (size_t i = 1; i < incoming.size(); ++i) {
            if (incoming[i].guest_va == incoming[i - 1].guest_va) {
                set_error(error, "duplicate guest_va " + format_hex(incoming[i].guest_va) +
                                     " within shard dispatch table");
                return false;
            }
        }
    }

    std::vector<Pg6ShardFunctionEntry> merged;
    merged.reserve(entries_.size() + incoming.size());

    size_t existing_idx = 0;
    size_t incoming_idx = 0;
    while (existing_idx < entries_.size() && incoming_idx < incoming.size()) {
        const Pg6ShardFunctionEntry& existing_entry = entries_[existing_idx];
        const Pg6ShardFunctionEntry& incoming_entry = incoming[incoming_idx];
        if (existing_entry.guest_va < incoming_entry.guest_va) {
            merged.push_back(existing_entry);
            ++existing_idx;
        } else if (incoming_entry.guest_va < existing_entry.guest_va) {
            merged.push_back(incoming_entry);
            ++incoming_idx;
        } else {
            set_error(error, "duplicate guest_va " + format_hex(incoming_entry.guest_va) +
                                 " already registered");
            return false;
        }
    }
    while (existing_idx < entries_.size()) {
        merged.push_back(entries_[existing_idx++]);
    }
    while (incoming_idx < incoming.size()) {
        merged.push_back(incoming[incoming_idx++]);
    }

    std::vector<Pg6ShardDispatchFn> new_shards;
    new_shards.reserve(base_shard_offset + table.shard_count);
    new_shards.insert(new_shards.end(), shards_.begin(), shards_.end());
    if (table.shard_count > 0) {
        new_shards.insert(new_shards.end(), table.shards, table.shards + table.shard_count);
    }

    shards_.swap(new_shards);
    entries_.swap(merged);
    rebuild_index();

    if (error != nullptr) {
        error->clear();
    }
    return true;
}

void ShardDispatchRegistry::rebuild_index() {
    const size_t n = entries_.size();
    if (n == 0 || n >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        va_index_.clear();
        va_mask_ = 0;
        return;
    }
    size_t cap = 16;
    while (cap < n * 2) {
        cap <<= 1;
    }
    va_index_.assign(cap, 0u);
    va_mask_ = cap - 1;
    for (size_t i = 0; i < n; ++i) {
        size_t slot = hash_guest_va(entries_[i].guest_va, va_mask_);
        while (va_index_[slot] != 0u) {
            slot = (slot + 1) & va_mask_;
        }
        va_index_[slot] = static_cast<uint32_t>(i + 1);
    }
}

bool ShardDispatchRegistry::lookup(uint64_t guest_va, ResolvedShardTarget& out) const noexcept {
    if (!va_index_.empty()) [[likely]] {
        const size_t mask = va_mask_;
        size_t slot = hash_guest_va(guest_va, mask);
        for (;;) {
            const uint32_t stored = va_index_[slot];
            if (stored == 0u) {
                out = ResolvedShardTarget{};
                return false;
            }
            const Pg6ShardFunctionEntry& entry = entries_[stored - 1u];
            if (entry.guest_va == guest_va) [[likely]] {
                out.dispatcher = shards_[entry.shard_idx];
                out.local_idx = entry.local_idx;
                return true;
            }
            slot = (slot + 1) & mask;
        }
    }
    const auto it = std::lower_bound(
        entries_.begin(), entries_.end(), guest_va,
        [](const Pg6ShardFunctionEntry& entry, uint64_t va) { return entry.guest_va < va; });
    if (it == entries_.end() || it->guest_va != guest_va) {
        out = ResolvedShardTarget{};
        return false;
    }
    out.dispatcher = shards_[it->shard_idx];
    out.local_idx = it->local_idx;
    return true;
}

bool ShardDispatchRegistry::dispatch(uint64_t guest_va, Pg6GuestState* state) const {
    ResolvedShardTarget target{};
    if (!lookup(guest_va, target) || target.dispatcher == nullptr) {
        return false;
    }
    target.dispatcher(target.local_idx, state);
    return true;
}

bool ShardDispatchRegistry::nearest_entry(uint64_t guest_va, uint64_t& entry_va) const noexcept {
    if (entries_.empty() || guest_va < entries_.front().guest_va) {
        entry_va = 0;
        return false;
    }
    const auto it = std::upper_bound(
        entries_.begin(), entries_.end(), guest_va,
        [](uint64_t va, const Pg6ShardFunctionEntry& entry) { return va < entry.guest_va; });
    if (it == entries_.begin()) {
        entry_va = 0;
        return false;
    }
    entry_va = (it - 1)->guest_va;
    return true;
}

void ShardDispatchRegistry::clear() noexcept {
    entries_.clear();
    shards_.clear();
    va_index_.clear();
    va_mask_ = 0;
}

}  // namespace playgta6::guest
