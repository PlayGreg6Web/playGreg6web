#include "gpu/shader_pack_index.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu {

namespace {

uint32_t u32_at(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

uint64_t u64_at(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

size_t hash_pack_key(uint64_t key, size_t mask) noexcept {
    uint64_t x = key;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return static_cast<size_t>(x) & mask;
}

void write_hex16(char* dst, uint64_t value) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 15; i >= 0; --i) {
        dst[i] = kHex[value & 0xFu];
        value >>= 4;
    }
}

void set_error(std::string* error, std::string message) {
    if (error != nullptr) {
        *error = std::move(message);
    }
}

}  // namespace

size_t shader_pack_entry_bytes(uint32_t version) {
    return version == 1 ? kShaderPackEntryBytes : version == 2 ? kShaderPackEntryBytesV2 : 0;
}

bool parse_shader_pack_header(const uint8_t* data,
                              size_t size,
                              uint32_t* out_count,
                              std::string* error,
                              uint32_t* out_version) {
    if (data == nullptr || size < kShaderPackHeaderBytes || std::memcmp(data, "WGPK", 4) != 0) {
        set_error(error, "not a WGPK shader pack");
        return false;
    }
    const uint32_t version = u32_at(data + 4);
    const uint32_t count = u32_at(data + 8);
    if (shader_pack_entry_bytes(version) == 0) {
        set_error(error, "unsupported WGPK version " + std::to_string(version));
        return false;
    }
    if (out_count != nullptr) {
        *out_count = count;
    }
    if (out_version != nullptr) {
        *out_version = version;
    }
    return true;
}

bool parse_shader_pack_index_toc(const uint8_t* toc_data,
                                 size_t toc_size,
                                 uint64_t total_file_size,
                                 ShaderPackIndex* out,
                                 std::string* error,
                                 ShaderPackSizes* out_sizes) {
    if (out == nullptr) {
        set_error(error, "null shader pack index output");
        return false;
    }
    out->clear();
    if (out_sizes != nullptr) {
        out_sizes->clear();
    }

    uint32_t count = 0;
    uint32_t version = 0;
    if (!parse_shader_pack_header(toc_data, toc_size, &count, error, &version)) {
        return false;
    }
    const size_t entry_bytes = shader_pack_entry_bytes(version);
    if (count > (toc_size - kShaderPackHeaderBytes) / entry_bytes) {
        set_error(error, "WGPK entry table exceeds the file");
        return false;
    }
    const uint64_t toc_bytes =
        uint64_t{kShaderPackHeaderBytes} + uint64_t{count} * uint64_t{entry_bytes};
    if (total_file_size > 0 && toc_bytes > total_file_size) {
        set_error(error, "WGPK entry table exceeds the file");
        return false;
    }

    out->reserve(count);
    if (out_sizes != nullptr) {
        out_sizes->reserve(count);
    }
    const uint8_t* e = toc_data + kShaderPackHeaderBytes;
    if (version == 1) {
        for (uint32_t i = 0; i < count; ++i, e += kShaderPackEntryBytes) {
            const uint64_t hash = u64_at(e);
            const uint8_t stage = e[8];
            const uint64_t offset = uint64_t{u32_at(e + 12)};
            const uint32_t length = u32_at(e + 16);
            if (e[9] || e[10] || e[11]) {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "nonzero WGPK reserved bytes at entry " + std::to_string(i));
                return false;
            }
            if (stage < 1 || stage > 3) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " has stage " + std::to_string(stage));
                return false;
            }
            const uint64_t payload_end = offset + uint64_t{length};
            if (payload_end > std::numeric_limits<uint32_t>::max()) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload range overflows");
                return false;
            }
            if (length != 0 && offset < toc_bytes) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload overlaps header/TOC");
                return false;
            }
            if (total_file_size > 0 && payload_end > total_file_size) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload exceeds the file");
                return false;
            }
            out->emplace(hash, static_cast<PackStage>(stage));
            if (out_sizes != nullptr) out_sizes->emplace(hash, length);
        }
    } else {
        for (uint32_t i = 0; i < count; ++i, e += kShaderPackEntryBytesV2) {
            const uint64_t hash = u64_at(e);
            const uint8_t stage = e[8];
            const uint32_t length = u32_at(e + 12);
            const uint64_t offset = u64_at(e + 16);
            if (e[9] || e[10] || e[11]) {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "nonzero WGPK reserved bytes at entry " + std::to_string(i));
                return false;
            }
            if (stage < 1 || stage > 3) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " has stage " + std::to_string(stage));
                return false;
            }
            if (offset > std::numeric_limits<uint64_t>::max() - length) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload range overflows");
                return false;
            }
            const uint64_t payload_end = offset + uint64_t{length};
            if (length != 0 && offset < toc_bytes) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload overlaps header/TOC");
                return false;
            }
            if (total_file_size > 0 && payload_end > total_file_size) [[unlikely]] {
                out->clear();
                if (out_sizes != nullptr) out_sizes->clear();
                set_error(error, "WGPK entry " + std::to_string(i) + " payload exceeds the file");
                return false;
            }
            out->emplace(hash, static_cast<PackStage>(stage));
            if (out_sizes != nullptr) out_sizes->emplace(hash, length);
        }
    }
    return true;
}

bool parse_shader_pack_index(const uint8_t* data,
                             size_t size,
                             ShaderPackIndex* out,
                             std::string* error,
                             ShaderPackSizes* out_sizes) {
    return parse_shader_pack_index_toc(data, size, static_cast<uint64_t>(size), out, error, out_sizes);
}

namespace {
uint32_t v3_u32(const uint8_t* p) {
    return uint32_t{p[0]} | (uint32_t{p[1]} << 8) | (uint32_t{p[2]} << 16) | (uint32_t{p[3]} << 24);
}
uint64_t v3_u64(const uint8_t* p) {
    return uint64_t{v3_u32(p)} | (uint64_t{v3_u32(p + 4)} << 32);
}
// Strict UTF-8: reject overlong encodings, surrogates and code points above U+10FFFF.
bool valid_utf8(const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i < n) {
        const uint8_t c = p[i++];
        if (c < 0x80) continue;
        unsigned more;
        uint8_t low = 0x80, high = 0xbf;
        if (c >= 0xc2 && c <= 0xdf) more = 1;
        else if (c >= 0xe0 && c <= 0xef) {
            more = 2;
            if (c == 0xe0) low = 0xa0;
            if (c == 0xed) high = 0x9f;
        } else if (c >= 0xf0 && c <= 0xf4) {
            more = 3;
            if (c == 0xf0) low = 0x90;
            if (c == 0xf4) high = 0x8f;
        } else return false;
        if (more > n - i || p[i] < low || p[i] > high) return false;
        ++i;
        for (unsigned j = 1; j < more; ++j, ++i)
            if (p[i] < 0x80 || p[i] > 0xbf) return false;
    }
    return true;
}
}  // namespace

bool inspect_shader_pack_v3(const uint8_t* data, size_t size,
                            std::vector<V3InspectionEntry>* out, std::string* error) {
    if (out == nullptr) {
        set_error(error, "null WGPK v3 inspection output");
        return false;
    }
    out->clear();
    auto fail = [&](const char* why) { set_error(error, why); return false; };
    if (!data || size < 16 || std::memcmp(data, "WGPK", 4) != 0 ||
        v3_u32(data + 4) != 3 || v3_u32(data + 12) != 0)
        return fail("invalid WGPK v3 header");
    const uint32_t count = v3_u32(data + 8);
    if (count > (size - 16) / 24) return fail("truncated WGPK v3 table");
    const size_t table_end = 16 + static_cast<size_t>(count) * 24;
    std::vector<V3InspectionEntry> parsed;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    std::unordered_set<uint64_t> hashes;
    parsed.reserve(count);
    ranges.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* e = data + 16 + static_cast<size_t>(i) * 24;
        const uint64_t hash = v3_u64(e);
        const uint8_t stage = e[8], status = e[9];
        const uint16_t reason = static_cast<uint16_t>(e[10]) | (static_cast<uint16_t>(e[11]) << 8);
        const uint32_t len = v3_u32(e + 12);
        const uint64_t start = v3_u64(e + 16);
        if (!hashes.insert(hash).second || stage < 1 || stage > 3 ||
            !((status == 0 && reason == 0) || (status == 1 && reason == 1)) ||
            (status == 1 && (len == 0 || len > 4096)))
            return fail("invalid WGPK v3 entry");
        if (start < table_end || start > size || len > size - start)
            return fail("WGPK v3 payload out of bounds");
        const auto* payload = data + static_cast<size_t>(start);
        if (!valid_utf8(payload, len)) return fail("invalid WGPK v3 UTF-8");
        ranges.emplace_back(start, start + len);
        parsed.push_back({hash, static_cast<PackStage>(stage), static_cast<V3RecordStatus>(status),
                          reason, std::string(reinterpret_cast<const char*>(payload), len)});
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) return fail("overlapping WGPK v3 payloads");
    *out = std::move(parsed);
    return true;
}

std::string pack_key_code(uint64_t key) {
    char b[18];
    b[0] = '0';
    b[1] = 'x';
    write_hex16(b + 2, key);
    return std::string(b, sizeof(b));
}

std::string pack_key_code(uint64_t key, uint32_t group0_binding_shift) {
    if (group0_binding_shift == 0) {
        return pack_key_code(key);
    }
    static constexpr char kPrefix[] = "wgpk:0x";
    static constexpr char kMiddle[] = ";group0_binding_shift=";
    char b[64];
    char* p = b;
    std::memcpy(p, kPrefix, sizeof(kPrefix) - 1);
    p += sizeof(kPrefix) - 1;
    write_hex16(p, key);
    p += 16;
    std::memcpy(p, kMiddle, sizeof(kMiddle) - 1);
    p += sizeof(kMiddle) - 1;
    char digits[12];
    size_t nd = 0;
    uint32_t v = group0_binding_shift;
    do {
        digits[nd++] = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    } while (v != 0);
    while (nd > 0) {
        *p++ = digits[--nd];
    }
    return std::string(b, static_cast<size_t>(p - b));
}

PackModuleTable::PackModuleTable(const ShaderPackIndex& pack) {
    const size_t n = pack.size();
    if (n == 0) {
        return;
    }
    keys_.reserve(n);
    for (const auto& kv : pack) {
        keys_.push_back(kv.first);
    }
    std::sort(keys_.begin(), keys_.end());

    size_t cap = 16;
    while (cap < n * 2) {
        cap <<= 1;
    }
    index_table_.assign(cap, 0u);
    index_mask_ = cap - 1;
    for (size_t i = 0; i < n; ++i) {
        size_t slot = hash_pack_key(keys_[i], index_mask_);
        while (index_table_[slot] != 0u) {
            slot = (slot + 1) & index_mask_;
        }
        index_table_[slot] = static_cast<uint32_t>(i + 1);
    }
    built_flags_ = std::make_unique<std::atomic<uint8_t>[]>(n);
    for (size_t i = 0; i < n; ++i) {
        built_flags_[i].store(0, std::memory_order_relaxed);
    }
}

uint32_t PackModuleTable::id_of(uint64_t key) const {
    if (index_table_.empty()) [[unlikely]] {
        return 0u;
    }
    size_t slot = hash_pack_key(key, index_mask_);
    for (;;) {
        const uint32_t stored = index_table_[slot];
        if (stored == 0u) {
            return 0u;
        }
        const uint32_t idx = stored - 1u;
        if (keys_[idx] == key) [[likely]] {
            return kPackModuleIdBase + idx;
        }
        slot = (slot + 1) & index_mask_;
    }
}

uint64_t PackModuleTable::key_of(uint32_t id) const {
    if (id < kPackModuleIdBase) {
        return 0;
    }
    const size_t index = id - kPackModuleIdBase;
    return index < keys_.size() ? keys_[index] : 0;
}

uint32_t PackModuleTable::get_or_create(uint64_t key, const std::function<void(uint32_t id)>& create) {
    const uint32_t id = id_of(key);
    if (id == 0) {
        return 0;
    }
    const size_t idx = static_cast<size_t>(id - kPackModuleIdBase);
    if (built_flags_[idx].load(std::memory_order_acquire) != 0) [[likely]] {
        return id;
    }
    std::lock_guard<std::mutex> lock(mutex_);  // held across create: a concurrent caller waits for the one build
    if (built_flags_[idx].load(std::memory_order_relaxed) == 0) {
        create(id);
        built_flags_[idx].store(1, std::memory_order_release);
        created_count_.fetch_add(1, std::memory_order_release);
    }
    return id;
}

size_t PackModuleTable::created() const {
    return created_count_.load(std::memory_order_acquire);
}

}  // namespace playgta6::gpu
