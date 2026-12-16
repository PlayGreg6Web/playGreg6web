#pragma once

// DXBC ISG1 / ISGN vertex-shader input signature parser and bounded cache.
// Unlinked Xbox Series FSSM vertex shaders (`positional: true` in stage reflection) assign
// `@location(0..N-1)` in the order of the shader's used non-system-value DXIL input signature
// entries, while `D3D12_INPUT_ELEMENT_DESC[]` can list those semantics in any order. Matching
// `positional` inputs by `(SemanticName, SemanticIndex)` from the VS DXBC `ISG1`/`ISGN` chunk
// (case-insensitive per D3D12) resolves reordered input layouts cleanly and losslessly.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gpu/stage_reflection.h"
#include "guest/com_bridge.h"

namespace playgta6::gpu::dxbc_isg {

inline bool ascii_iequals(const char* a, std::string_view b) noexcept {
    if (a == nullptr) {
        return false;
    }
    for (size_t i = 0; i < b.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        if (ca == 0u) {
            return false;
        }
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
        if (la != lb) {
            return false;
        }
    }
    return a[b.size()] == '\0';
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline bool parse_isg_chunk(const uint8_t* chunk, size_t chunk_len, bool is_isg1,
                            std::vector<ReflectedInputSemantic>* out) {
    if (chunk == nullptr || out == nullptr || chunk_len < 8u) {
        return false;
    }
    const uint32_t elem_count = read_u32_le(chunk);
    const size_t entry_size = is_isg1 ? 32u : 24u;
    if (elem_count == 0u || elem_count > 128u || 8u + static_cast<size_t>(elem_count) * entry_size > chunk_len) {
        return false;
    }
    struct RawEntry {
        uint32_t reg = 0;
        uint32_t order = 0;
        uint8_t rw_mask = 0;
        ReflectedInputSemantic sem{};
    };
    std::vector<RawEntry> entries;
    entries.reserve(elem_count);
    bool any_used = false;
    for (uint32_t i = 0; i < elem_count; ++i) {
        const uint8_t* e = chunk + 8u + static_cast<size_t>(i) * entry_size;
        const uint32_t name_off = read_u32_le(e + (is_isg1 ? 4u : 0u));
        const uint32_t sem_idx = read_u32_le(e + (is_isg1 ? 8u : 4u));
        const uint32_t sys_val = read_u32_le(e + (is_isg1 ? 12u : 8u));
        const uint32_t reg = read_u32_le(e + (is_isg1 ? 20u : 16u));
        const uint32_t mask_rw = read_u32_le(e + (is_isg1 ? 24u : 20u));
        if (sys_val != 0u) {
            continue;  // exclude SV_VertexID, SV_InstanceID, etc.
        }
        if (name_off >= chunk_len) {
            return false;
        }
        size_t len = 0;
        while (name_off + len < chunk_len && len < 64u && chunk[name_off + len] != 0u) {
            ++len;
        }
        if (len == 0u || name_off + len >= chunk_len || chunk[name_off + len] != 0u) {
            return false;
        }
        const uint8_t rw_mask = static_cast<uint8_t>((mask_rw >> 8u) & 0xFu);
        if (rw_mask != 0u) {
            any_used = true;
        }
        RawEntry re{};
        re.reg = reg;
        re.order = i;
        re.rw_mask = rw_mask;
        re.sem.name.assign(reinterpret_cast<const char*>(chunk + name_off), len);
        re.sem.index = sem_idx;
        entries.push_back(std::move(re));
    }
    if (entries.empty()) {
        return false;
    }
    std::stable_sort(entries.begin(), entries.end(), [](const RawEntry& a, const RawEntry& b) noexcept {
        return a.reg != b.reg ? a.reg < b.reg : a.order < b.order;
    });
    out->clear();
    out->reserve(entries.size());
    for (RawEntry& re : entries) {
        if (any_used && re.rw_mask == 0u) {
            continue;
        }
        out->push_back(std::move(re.sem));
    }
    return !out->empty();
}

// Parses the vertex input signature semantics from an in-memory DXBC container.
inline bool parse_dxbc_input_signature(const uint8_t* bytes, size_t size,
                                       std::vector<ReflectedInputSemantic>* out) {
    if (bytes == nullptr || out == nullptr || size < 32u || std::memcmp(bytes, "DXBC", 4u) != 0) {
        return false;
    }
    const uint32_t chunk_count = read_u32_le(bytes + 28u);
    if (chunk_count == 0u || chunk_count > 64u || 32u + static_cast<size_t>(chunk_count) * 4u > size) {
        return false;
    }
    for (uint32_t i = 0; i < chunk_count; ++i) {
        const uint32_t off = read_u32_le(bytes + 32u + static_cast<size_t>(i) * 4u);
        if (off > size || size - off < 8u) {
            continue;
        }
        const bool is_isg1 = std::memcmp(bytes + off, "ISG1", 4u) == 0;
        const bool is_isgn = !is_isg1 && std::memcmp(bytes + off, "ISGN", 4u) == 0;
        if (!is_isg1 && !is_isgn) {
            continue;
        }
        const uint32_t clen = read_u32_le(bytes + off + 4u);
        if (clen > size - off - 8u) {
            return false;
        }
        return parse_isg_chunk(bytes + off + 8u, clen, is_isg1, out);
    }
    return false;
}

class Cache {
public:
    static constexpr size_t kMaxEntries = 4096u;

    void cache_from_guest(uint64_t dxil_id, uint64_t guest_va, uint64_t bytecode_len) {
        if (dxil_id == 0u || guest_va == 0u || bytecode_len < 32u) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (entries_.find(dxil_id) != entries_.end()) {
                return;
            }
        }
        uint8_t header[32] = {};
        if (!guest::com::read_guest(guest_va, header, sizeof(header)) || std::memcmp(header, "DXBC", 4u) != 0) {
            return;
        }
        const uint32_t chunk_count = read_u32_le(header + 28u);
        if (chunk_count == 0u || chunk_count > 64u || 32u + uint64_t{chunk_count} * 4u > bytecode_len) {
            return;
        }
        uint32_t offs[64] = {};
        if (!guest::com::read_guest(guest_va + 32u, offs, static_cast<size_t>(chunk_count) * 4u)) {
            return;
        }
        std::vector<ReflectedInputSemantic> parsed;
        for (uint32_t i = 0; i < chunk_count; ++i) {
            const uint64_t off = offs[i];
            if (off > bytecode_len || bytecode_len - off < 8u) {
                continue;
            }
            uint8_t chdr[8] = {};
            if (!guest::com::read_guest(guest_va + off, chdr, sizeof(chdr))) {
                continue;
            }
            const bool is_isg1 = std::memcmp(chdr, "ISG1", 4u) == 0;
            const bool is_isgn = !is_isg1 && std::memcmp(chdr, "ISGN", 4u) == 0;
            if (!is_isg1 && !is_isgn) {
                continue;
            }
            const uint32_t clen = read_u32_le(chdr + 4u);
            if (clen == 0u || clen > 65536u || clen > bytecode_len - off - 8u) {
                break;
            }
            std::vector<uint8_t> buf(clen);
            if (guest::com::read_guest(guest_va + off + 8u, buf.data(), buf.size())) {
                parse_isg_chunk(buf.data(), buf.size(), is_isg1, &parsed);
            }
            break;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (entries_.size() >= kMaxEntries && entries_.find(dxil_id) == entries_.end()) {
            entries_.clear();
        }
        entries_.emplace(dxil_id, std::move(parsed));
    }

    bool lookup(uint64_t dxil_id, std::vector<ReflectedInputSemantic>* out) const {
        if (dxil_id == 0u || out == nullptr) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(dxil_id);
        if (it == entries_.end() || it->second.empty()) {
            return false;
        }
        *out = it->second;
        return true;
    }

    void reset_for_testing() {
        std::lock_guard<std::mutex> lock(mu_);
        entries_.clear();
    }

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::vector<ReflectedInputSemantic>> entries_;
};

inline Cache& global_cache() {
    static Cache c;
    return c;
}

}  // namespace playgta6::gpu::dxbc_isg
