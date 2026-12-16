#pragma once

// Exact hardware V#.STRIDE runtime uniform table (`pg6_sbuf_strides`) for `idxen` MUBUF/MTBUF ops.
//
// Shaders with runtime-resolvable `idxen` storage buffers declare one compact `@group(0)` uniform
// buffer `pg6_sbuf_strides: Pg6SbufStrides` (`source: {"sbuf_stride_table": true}`) and a stage
// sidecar `"sbuf_strides": {"group": 0, "binding": B, "entries": [{"slot": k, "binding": b |
// "ro_pack_slot": r}, ...]}`. At bind-group build time (and during submit-time memory-table
// refresh), the bridge gathers each tracked buffer's exact hardware `V#.STRIDE`, interns the
// 256-byte stride vector into a tiny immutable 128 KiB device uniform pool (with automatic
// fallback to the root-constant ring if >512 distinct stride tuples occur), and binds that
// 256-byte-aligned slice so every `idxen` load/store/atomic uses exact `V#.STRIDE` with zero
// per-draw bind-group churn.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gpu/buffer_view_format.h"
#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::sbuf_stride {

inline constexpr uint32_t kHwVsharpStrideValid = 0x80000000u;
inline constexpr uint32_t kHwVsharpStrideMask = 0x3FFFu;  // GFX10 V#.STRIDE is 14 bits
inline constexpr uint32_t kMaxSlots = 64u;                // 16 vec4<u32> = 256 bytes max
inline constexpr uint32_t kPoolSlotBytes = 256u;          // WebGPU minUniformBufferOffsetAlignment
inline constexpr uint32_t kPoolCapacity = 512u;           // 128 KiB total VRAM
inline constexpr uint32_t kPoolTotalBytes = kPoolCapacity * kPoolSlotBytes;

// Encode a 14-bit GFX10 V#.STRIDE into ViewDescriptor::hw_vsharp_stride (distinguishing
// raw V# `stride == 0` from an unset/API-created ViewDescriptor).
inline constexpr uint32_t encode_hw_vsharp_stride(uint32_t stride) noexcept {
    return kHwVsharpStrideValid | (stride & kHwVsharpStrideMask);
}

// Extract the exact runtime element byte stride for a resolved BindGroupEntry (0 = unknown/raw).
inline uint32_t entry_stride(const d3d12_state::BindGroupEntry& e) noexcept {
    if (e.kind != d3d12_state::BindResourceKind::Buffer) {
        return 0u;
    }
    const d3d12_state::ViewDescriptor& v = e.view;
    if (v.dimension != static_cast<uint8_t>(d3d12_state::ViewDimension::Buffer)) {
        return 0u;
    }
    if ((v.hw_vsharp_stride & kHwVsharpStrideValid) != 0u) {
        return v.hw_vsharp_stride & kHwVsharpStrideMask;
    }
    if (v.structure_byte_stride != 0u) {
        return v.structure_byte_stride;
    }
    if ((v.flags & d3d12_state::BufferViewFlags::Raw) != 0u) {
        return 0u;
    }
    if (v.format != 0u) {
        return d3d12_state::dxgi_typed_buffer_element_bytes(v.format);
    }
    return 0u;
}

struct Entry {
    uint8_t slot = 0;       // 0..63
    bool is_ro_pack = false;
    uint32_t target = 0;    // @group(0) binding number OR ro_pack slot index

    bool operator==(const Entry& o) const noexcept {
        return slot == o.slot && is_ro_pack == o.is_ro_pack && target == o.target;
    }
};

struct Table {
    uint32_t binding = 0;    // @group(0) binding number of `pg6_sbuf_strides`
    uint32_t byte_size = 0;  // 16-byte-aligned uniform block size (16..256)
    std::vector<Entry> entries;

    bool operator==(const Table& o) const noexcept {
        return binding == o.binding && byte_size == o.byte_size && entries == o.entries;
    }
};

inline uint32_t compute_table_byte_size(const std::vector<Entry>& entries) noexcept {
    uint32_t max_slot = 0u;
    for (const Entry& e : entries) {
        if (e.slot > max_slot) max_slot = e.slot;
    }
    const uint32_t vec4s = (max_slot + 4u) / 4u;
    return std::clamp<uint32_t>(vec4s * 16u, 16u, kPoolSlotBytes);
}

inline uint64_t hash_tables(uint64_t seed, const std::vector<Table>& tables) noexcept {
    uint64_t h = seed;
    auto mix = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
        return a;
    };
    h = mix(h, tables.size());
    for (const Table& t : tables) {
        h = mix(h, (uint64_t{t.binding} << 32) | t.byte_size);
        h = mix(h, t.entries.size());
        for (const Entry& e : t.entries) {
            h = mix(h, (uint64_t{e.slot} << 40) | (uint64_t{e.is_ro_pack ? 1u : 0u} << 32) | e.target);
        }
    }
    return h;
}

// Deduplicated stage-reflection intern pool so StageReflection only stores a 32-bit id (0 = none).
namespace detail {

struct StageTablePool {
    std::mutex mu;
    std::deque<Table> tables;  // 1-based externally (id - 1); deque keeps const Table* stable across push_back()
};

inline StageTablePool& stage_table_pool() {
    static StageTablePool pool;
    return pool;
}

}  // namespace detail

inline uint32_t intern_stage_table(Table t) {
    if (t.entries.empty()) {
        return 0u;
    }
    if (t.byte_size == 0u) {
        t.byte_size = compute_table_byte_size(t.entries);
    }
    detail::StageTablePool& pool = detail::stage_table_pool();
    std::lock_guard lock(pool.mu);
    for (size_t i = 0; i < pool.tables.size(); ++i) {
        if (pool.tables[i] == t) {
            return static_cast<uint32_t>(i + 1u);
        }
    }
    pool.tables.push_back(std::move(t));
    return static_cast<uint32_t>(pool.tables.size());
}

inline const Table* lookup_stage_table(uint32_t id) noexcept {
    if (id == 0u) {
        return nullptr;
    }
    detail::StageTablePool& pool = detail::stage_table_pool();
    std::lock_guard lock(pool.mu);
    if (id > pool.tables.size()) {
        return nullptr;
    }
    return &pool.tables[id - 1u];
}

// Shift legacy fragment @group(0) bindings on an interned stage table (ro_pack targets unchanged).
inline uint32_t shift_stage_table_bindings(uint32_t id, uint32_t shift) {
    const Table* orig = lookup_stage_table(id);
    if (orig == nullptr || shift == 0u) {
        return id;
    }
    Table shifted = *orig;
    shifted.binding += shift;
    for (Entry& e : shifted.entries) {
        if (!e.is_ro_pack) {
            e.target += shift;
        }
    }
    return intern_stage_table(std::move(shifted));
}

// Parse stage-level `"sbuf_strides": {"group": 0, "binding": B, "entries": [...]}` using stage_reflection's JsonReader.
template <typename Reader, typename ErrFn>
inline bool parse_stage_sbuf_strides_json(Reader& rd, int depth, Table* out, ErrFn&& set_err, bool* syn) {
    rd.skip_ws();
    if (rd.peek() == 'n') {
        if (!rd.skip_value(depth)) {
            *syn = true;
            return false;
        }
        return true;
    }
    if (rd.peek() != '{') {
        if (!rd.skip_value(depth)) {
            *syn = true;
            return false;
        }
        set_err("sbuf_strides must be an object or null");
        return true;
    }
    uint32_t grp = 0u, bnd = 0u, seen = 0u;
    bool grp_ok = false, bnd_ok = false;
    Table parsed{};
    if (!rd.for_each_object_member(
            depth,
            [&](std::string_view key, bool* s2) -> bool {
                if (key == "group" && (seen & 1u) == 0u) {
                    seen |= 1u;
                    if (!rd.read_u32_field(depth + 1, &grp, &grp_ok)) {
                        *s2 = true;
                        return false;
                    }
                    return true;
                }
                if (key == "binding" && (seen & 2u) == 0u) {
                    seen |= 2u;
                    if (!rd.read_u32_field(depth + 1, &bnd, &bnd_ok)) {
                        *s2 = true;
                        return false;
                    }
                    return true;
                }
                if (key == "entries" && (seen & 4u) == 0u) {
                    seen |= 4u;
                    rd.skip_ws();
                    if (rd.peek() != '[') {
                        if (!rd.skip_value(depth + 1)) {
                            *s2 = true;
                            return false;
                        }
                        set_err("sbuf_strides.entries must be an array");
                        return true;
                    }
                    return rd.for_each_array_element(
                        depth + 1,
                        [&](bool* s3) -> bool {
                            rd.skip_ws();
                            if (rd.peek() != '{') {
                                if (!rd.skip_value(depth + 2)) {
                                    *s3 = true;
                                    return false;
                                }
                                set_err("sbuf_strides entry must be an object");
                                return true;
                            }
                            uint32_t eseen = 0u, slot_v = 0u, b_v = 0u, r_v = 0u;
                            bool slot_ok = false, b_ok = false, r_ok = false;
                            if (!rd.for_each_object_member(
                                    depth + 2,
                                    [&](std::string_view ekey, bool* s4) -> bool {
                                        if (ekey == "slot" && (eseen & 1u) == 0u) {
                                            eseen |= 1u;
                                            if (!rd.read_u32_field(depth + 3, &slot_v, &slot_ok)) {
                                                *s4 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (ekey == "binding" && (eseen & 2u) == 0u) {
                                            eseen |= 2u;
                                            if (!rd.read_u32_field(depth + 3, &b_v, &b_ok)) {
                                                *s4 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (ekey == "ro_pack_slot" && (eseen & 4u) == 0u) {
                                            eseen |= 4u;
                                            if (!rd.read_u32_field(depth + 3, &r_v, &r_ok)) {
                                                *s4 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (!rd.skip_value(depth + 3)) {
                                            *s4 = true;
                                            return false;
                                        }
                                        return true;
                                    },
                                    s3)) {
                                return false;
                            }
                            if (!slot_ok || slot_v >= kMaxSlots) {
                                set_err("sbuf_strides entry slot out of range");
                                return true;
                            }
                            if ((b_ok && r_ok) || (!b_ok && !r_ok)) {
                                set_err("sbuf_strides entry must specify exactly one of binding or ro_pack_slot");
                                return true;
                            }
                            Entry ent{};
                            ent.slot = static_cast<uint8_t>(slot_v);
                            ent.is_ro_pack = r_ok;
                            ent.target = r_ok ? r_v : b_v;
                            parsed.entries.push_back(ent);
                            return true;
                        },
                        s2);
                }
                if (!rd.skip_value(depth + 1)) {
                    *s2 = true;
                    return false;
                }
                return true;
            },
            syn)) {
        return false;
    }
    if (!grp_ok || grp != 0u || !bnd_ok) {
        set_err("sbuf_strides must use group 0 and a valid binding");
        return true;
    }
    parsed.binding = bnd;
    parsed.byte_size = compute_table_byte_size(parsed.entries);
    *out = std::move(parsed);
    return true;
}

// Gather up to 64 u32 runtime V#.STRIDE words from already-resolved @group(0) & ro_pack entries.
inline void gather_stride_words(const Table& table,
                                std::span<const d3d12_state::BindGroupEntry> group0_entries,
                                std::span<const uint32_t> ro_pack_strides,
                                uint32_t out_words[kMaxSlots]) noexcept {
    std::memset(out_words, 0, sizeof(uint32_t) * kMaxSlots);
    for (const Entry& e : table.entries) {
        if (e.slot >= kMaxSlots) {
            continue;
        }
        uint32_t stride = 0u;
        if (e.is_ro_pack) {
            if (e.target < ro_pack_strides.size()) {
                stride = ro_pack_strides[e.target];
            }
        } else {
            for (const d3d12_state::BindGroupEntry& ce : group0_entries) {
                if (ce.binding == e.target) {
                    stride = entry_stride(ce);
                    break;
                }
            }
        }
        out_words[e.slot] = stride;
    }
}

// Immutable 512-slot (128 KiB) device-level stride-pattern interner.
// Each slot is 256 bytes and holds one unique 64-dword stride vector forever, ensuring 100%
// compatibility with device-shared GPUBindGroup caching and submit-time memory-table refreshes.
class DevicePool {
public:
    struct Key {
        std::array<uint32_t, kMaxSlots> words{};
        bool operator==(const Key& o) const noexcept { return words == o.words; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = 14695981039346656037ull;
            for (uint32_t w : k.words) {
                h ^= w;
                h *= 1099511628211ull;
            }
            return static_cast<size_t>(h);
        }
    };

    // Intern `words` into a stable slot `0..kPoolCapacity-1`. Returns true on hit/insert, false if full.
    bool intern(const uint32_t words[kMaxSlots], uint32_t* out_slot) {
        Key k{};
        std::memcpy(k.words.data(), words, sizeof(k.words));
        std::lock_guard lock(mu_);
        if (const auto it = by_key_.find(k); it != by_key_.end()) {
            *out_slot = it->second;
            return true;
        }
        if (next_slot_ >= kPoolCapacity) {
            return false;
        }
        const uint32_t slot = next_slot_++;
        by_key_.emplace(k, slot);
        *out_slot = slot;
        return true;
    }

private:
    std::mutex mu_;
    std::unordered_map<Key, uint32_t, KeyHash> by_key_;
    uint32_t next_slot_ = 0u;
};

// Per-command-list 512-bit bitset tracking which immutable pool slots have already had their
// 256-byte WriteBuffer emitted on this CommandEncoder (idempotent across submission orders).
struct WrittenMask {
    uint64_t bits[kPoolCapacity / 64u] = {};
    void reset() noexcept { std::memset(bits, 0, sizeof(bits)); }
    bool mark_if_unset(uint32_t slot) noexcept {
        if (slot >= kPoolCapacity) return true;
        const uint32_t word = slot >> 6u;
        const uint64_t mask = uint64_t{1u} << (slot & 63u);
        if ((bits[word] & mask) != 0u) return false;
        bits[word] |= mask;
        return true;
    }
};

}  // namespace playgta6::gpu::sbuf_stride
