#include "gpu/storage_texture_census.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <tuple>

#include "abi/playgta6_abi.h"
#include "gpu/pipeline_draw_table.h"
#include "gpu/pso_cache.h"

namespace playgta6::gpu {

namespace {

bool storage_only(const CensusTexture& t) { return t.storage && !t.render_target && !t.depth_stencil; }

bool same_shape(const CensusTexture& a, const CensusTexture& b) {
    return a.format == b.format && a.width == b.width && a.height == b.height && a.depth == b.depth &&
           a.mips == b.mips && a.dimension == b.dimension;
}

// Bits per texture of what it shares memory with.
constexpr uint8_t kAliasAny = 1, kAliasSameShape = 2, kAliasNonStorage = 4;

}  // namespace

uint32_t census_format_bits(const char* name) noexcept {
    if (name == nullptr) return 0;
    uint32_t bits = 0, pending = 0;
    for (const char* p = name; *p;) {
        if (*p == 'r' || *p == 'g' || *p == 'b' || *p == 'a') {
            ++pending;
            ++p;
        } else if (*p >= '0' && *p <= '9') {
            uint32_t n = 0;
            while (*p >= '0' && *p <= '9') n = n * 10 + static_cast<uint32_t>(*p++ - '0');
            if (pending == 0) return 0;
            bits += n * pending;
            pending = 0;
        } else {
            break;
        }
    }
    return pending == 0 ? bits : 0;
}

StorageTextureCensus build_storage_census(std::vector<CensusTexture> textures, size_t top_n) {
    StorageTextureCensus c;
    // Overlapping guest ranges: sorted by address, a texture overlaps every later one that starts
    // before it ends.
    std::sort(textures.begin(), textures.end(), [](const CensusTexture& a, const CensusTexture& b) {
        return a.va != b.va ? a.va < b.va : a.id < b.id;
    });
    std::vector<uint8_t> alias(textures.size(), 0);
    for (size_t i = 0; i < textures.size(); ++i) {
        const CensusTexture& a = textures[i];
        if (a.va == 0) continue;
        const uint64_t end = a.va + std::max<uint64_t>(a.bytes, 1);
        for (size_t j = i + 1; j < textures.size() && textures[j].va < end; ++j) {
            const CensusTexture& b = textures[j];
            const uint8_t shape = same_shape(a, b) ? kAliasSameShape : 0;
            alias[i] |= kAliasAny | shape | (storage_only(b) ? 0 : kAliasNonStorage);
            alias[j] |= kAliasAny | shape | (storage_only(a) ? 0 : kAliasNonStorage);
        }
    }
    using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint8_t>;
    std::map<Key, CensusShape> shapes;
    for (size_t i = 0; i < textures.size(); ++i) {
        const CensusTexture& t = textures[i];
        ++c.all_textures;
        c.all_bytes += t.bytes;
        if (!storage_only(t)) continue;
        ++c.textures;
        c.bytes += t.bytes;
        if (t.address_texture) {
            ++c.address_textures;
            c.address_bytes += t.bytes;
        }
        if (t.mips > 1) ++c.mip_chained;
        if (t.intermediate) {
            ++c.intermediates;
            c.intermediate_bytes += t.bytes;
            c.intermediate_unused_bytes += t.bytes - std::min(t.used_bytes, t.bytes);
            if (t.depth_twin) {
                ++c.depth_twins;
                c.depth_twin_bytes += t.bytes;
            }
            if (t.source == 0) ++c.intermediate_sources_released;
            if (t.idle_samples >= 1) {
                ++c.intermediate_idle;
                c.intermediate_idle_bytes += t.bytes;
            }
            if (t.idle_samples >= kCensusIdleLongSamples) {
                ++c.intermediate_idle_long;
                c.intermediate_idle_long_bytes += t.bytes;
            }
        }
        if (alias[i] & kAliasAny) {
            ++c.aliased;
            c.aliased_bytes += t.bytes;
        }
        if (alias[i] & kAliasSameShape) {
            ++c.aliased_same_shape;
            c.aliased_same_shape_bytes += t.bytes;
        }
        if (alias[i] & kAliasNonStorage) {
            ++c.aliased_non_storage;
            c.aliased_non_storage_bytes += t.bytes;
        }
        CensusShape& s = shapes[Key{t.format, t.dxgi_format, t.width, t.height, t.depth, t.mips, t.dimension}];
        s.format = t.format;
        s.dxgi_format = t.dxgi_format;
        s.width = t.width;
        s.height = t.height;
        s.depth = t.depth;
        s.mips = t.mips;
        s.dimension = t.dimension;
        ++s.textures;
        s.bytes += t.bytes;
        if (alias[i] & kAliasAny) ++s.aliased;
        if (t.intermediate) ++s.intermediates;
    }
    for (auto& kv : shapes) c.top.push_back(kv.second);
    std::sort(c.top.begin(), c.top.end(),
              [](const CensusShape& a, const CensusShape& b) { return a.bytes > b.bytes; });
    if (c.top.size() > top_n) c.top.resize(top_n);
    return c;
}

std::string StorageTextureCensus::json() const {
    std::string o = "{";
    auto f = [&](const char* k, uint64_t v) {
        if (o.size() > 1) o += ", ";
        o += "\"";
        o += k;
        o += "\": " + std::to_string(v);
    };
    f("textures", textures);
    f("bytes", bytes);
    f("address_textures", address_textures);
    f("address_bytes", address_bytes);
    f("mip_chained", mip_chained);
    f("intermediates", intermediates);
    f("intermediate_bytes", intermediate_bytes);
    f("depth_twins", depth_twins);
    f("depth_twin_bytes", depth_twin_bytes);
    f("intermediate_unused_bytes", intermediate_unused_bytes);
    f("intermediate_sources_released", intermediate_sources_released);
    f("intermediate_idle", intermediate_idle);
    f("intermediate_idle_bytes", intermediate_idle_bytes);
    f("intermediate_idle_long", intermediate_idle_long);
    f("intermediate_idle_long_bytes", intermediate_idle_long_bytes);
    f("aliased", aliased);
    f("aliased_bytes", aliased_bytes);
    f("aliased_same_shape", aliased_same_shape);
    f("aliased_same_shape_bytes", aliased_same_shape_bytes);
    f("aliased_non_storage", aliased_non_storage);
    f("aliased_non_storage_bytes", aliased_non_storage_bytes);
    f("all_textures", all_textures);
    f("all_bytes", all_bytes);
    o += ", \"top\": [";
    for (size_t i = 0; i < top.size(); ++i) {
        const CensusShape& s = top[i];
        o += (i ? ", " : "") + std::string("{\"format\": ") + std::to_string(s.format) +
             ", \"dxgi\": " + std::to_string(s.dxgi_format) + ", \"width\": " + std::to_string(s.width) +
             ", \"height\": " + std::to_string(s.height) + ", \"depth\": " + std::to_string(s.depth) +
             ", \"mips\": " + std::to_string(s.mips) + ", \"dim\": " + std::to_string(s.dimension) +
             ", \"textures\": " + std::to_string(s.textures) + ", \"bytes\": " + std::to_string(s.bytes) +
             ", \"aliased\": " + std::to_string(s.aliased) +
             ", \"intermediates\": " + std::to_string(s.intermediates) + "}";
    }
    o += "]}";
    return o;
}

namespace {
std::mutex g_peak_mutex;
StorageTextureCensus g_peak;
uint64_t g_samples = 0;

using HintKey = std::tuple<uint64_t, uint8_t, uint8_t, uint32_t, uint32_t, uint8_t, uint8_t, uint8_t>;
std::mutex g_hint_mutex;
std::map<HintKey, StorageFormatHint> g_hints;
uint64_t g_hint_total_hits = 0;
uint64_t g_hint_dropped = 0;

const char* hint_stage_name(uint8_t stage) noexcept {
    if ((stage & GpuShaderStageBits::Compute) != 0) return "cs";
    if ((stage & GpuShaderStageBits::Fragment) != 0) return "ps";
    if ((stage & GpuShaderStageBits::Vertex) != 0) return "vs";
    return "unknown";
}

const char* hint_format_name(uint8_t code) noexcept {
    const char* name = pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(code));
    return name != nullptr ? name : "undefined";
}

std::string hex_u64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string hex_u64_padded(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

const char* pack_stage_name(uint8_t stage) noexcept {
    if ((stage & GpuShaderStageBits::Compute) != 0) return "compute";
    if ((stage & GpuShaderStageBits::Fragment) != 0) return "fragment";
    if ((stage & GpuShaderStageBits::Vertex) != 0) return "vertex";
    return "compute";
}
}  // namespace

void note_storage_census(StorageTextureCensus census) {
    std::lock_guard<std::mutex> lock(g_peak_mutex);
    ++g_samples;
    if (census.bytes > g_peak.bytes || g_samples == 1) g_peak = std::move(census);
}

void note_storage_format_hint(const StorageFormatHint& hint) {
    const HintKey key{hint.shader_hash, hint.stage, hint.group, hint.binding, hint.guest_dxgi,
                      hint.wgpu_format, hint.declared_storage_format, static_cast<uint8_t>(hint.kind)};
    const uint64_t add = hint.hits != 0 ? hint.hits : 1u;
    std::lock_guard<std::mutex> lock(g_hint_mutex);
    g_hint_total_hits += add;
    if (const auto it = g_hints.find(key); it != g_hints.end()) {
        it->second.hits += add;
        return;
    }
    if (g_hints.size() >= kMaxStorageFormatHints) {
        ++g_hint_dropped;
        return;
    }
    StorageFormatHint stored = hint;
    stored.hits = add;
    g_hints.emplace(key, stored);
}

void reset_storage_format_hints() {
    std::lock_guard<std::mutex> lock(g_hint_mutex);
    g_hints.clear();
    g_hint_total_hits = 0;
    g_hint_dropped = 0;
}

std::vector<StorageFormatHint> snapshot_storage_format_hints() {
    std::vector<StorageFormatHint> out;
    {
        std::lock_guard<std::mutex> lock(g_hint_mutex);
        out.reserve(g_hints.size());
        for (const auto& kv : g_hints) {
            out.push_back(kv.second);
        }
    }
    std::sort(out.begin(), out.end(), [](const StorageFormatHint& a, const StorageFormatHint& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.shader_hash != b.shader_hash) return a.shader_hash < b.shader_hash;
        if (a.group != b.group) return a.group < b.group;
        return a.binding < b.binding;
    });
    return out;
}

std::string storage_format_hints_json() {
    uint64_t total = 0;
    uint64_t dropped = 0;
    std::vector<StorageFormatHint> entries;
    {
        std::lock_guard<std::mutex> lock(g_hint_mutex);
        if (g_hints.empty() && g_hint_total_hits == 0) {
            return {};
        }
        total = g_hint_total_hits;
        dropped = g_hint_dropped;
        entries.reserve(g_hints.size());
        for (const auto& kv : g_hints) {
            entries.push_back(kv.second);
        }
    }
    std::sort(entries.begin(), entries.end(), [](const StorageFormatHint& a, const StorageFormatHint& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        if (a.shader_hash != b.shader_hash) return a.shader_hash < b.shader_hash;
        if (a.group != b.group) return a.group < b.group;
        return a.binding < b.binding;
    });
    std::string o = "{\"total\": " + std::to_string(total) +
                    ", \"tracked\": " + std::to_string(entries.size()) +
                    ", \"dropped\": " + std::to_string(dropped) + ", \"entries\": [";
    for (size_t i = 0; i < entries.size(); ++i) {
        const StorageFormatHint& h = entries[i];
        const uint64_t key = pipeline_draw_table().pack_key_of(h.shader_hash);
        if (i != 0) o += ", ";
        o += "{\"shader_hash\": \"" + hex_u64(key) + "\", ";
        if (key != h.shader_hash) o += "\"dxil_hash\": \"" + hex_u64(h.shader_hash) + "\", ";
        o += std::string("\"stage\": \"") + hint_stage_name(h.stage) +
             "\", \"group\": " + std::to_string(h.group) +
             ", \"binding\": " + std::to_string(h.binding) +
             ", \"kind\": \"" +
             (h.kind == StorageFormatHintKind::DepthUntwinned ? "depth_untwinned" : "format_mismatch") +
             "\", \"guest_dxgi\": " + std::to_string(h.guest_dxgi) +
             ", \"wgpu_format\": \"" + hint_format_name(h.wgpu_format) +
             "\", \"declared_storage_format\": \"" + hint_format_name(h.declared_storage_format) +
             "\", \"recommended_storage_format\": \"" + hint_format_name(h.recommended_storage_format) +
             "\", \"hits\": " + std::to_string(h.hits) + "}";
    }
    o += "]}";
    return o;
}

size_t storage_format_hint_count() {
    std::lock_guard<std::mutex> lock(g_hint_mutex);
    return g_hints.size();
}

std::string storage_format_hints_pack_json() {
    std::vector<StorageFormatHint> entries = snapshot_storage_format_hints();
    struct PackSlot {
        const char* stage = "compute";
        const char* format = nullptr;
        uint64_t hits = 0;
    };
    std::map<std::tuple<uint64_t, uint8_t, uint32_t>, PackSlot> dedup;
    for (const StorageFormatHint& h : entries) {
        const uint64_t key = pipeline_draw_table().pack_key_of(h.shader_hash);
        if (key == 0) continue;
        const uint8_t fmt_code = h.recommended_storage_format != 0 ? h.recommended_storage_format : h.wgpu_format;
        const char* fmt = pso::texture_format_name(static_cast<pso::WgpuTextureFormat>(fmt_code));
        if (fmt == nullptr || fmt[0] == '\0') continue;
        const auto slot_key = std::make_tuple(key, h.group, h.binding);
        auto it = dedup.find(slot_key);
        if (it == dedup.end() || h.hits > it->second.hits) {
            dedup[slot_key] = PackSlot{pack_stage_name(h.stage), fmt, h.hits};
        }
    }
    std::string o = "{\"version\":1,\"hints\":[";
    bool first = true;
    for (const auto& [k, v] : dedup) {
        if (!first) o += ',';
        first = false;
        o += "{\"hash\":\"" + hex_u64_padded(std::get<0>(k)) + "\",\"stage\":\"" + v.stage +
             "\",\"group\":" + std::to_string(std::get<1>(k)) +
             ",\"binding\":" + std::to_string(std::get<2>(k)) +
             ",\"format\":\"" + v.format + "\"}";
    }
    o += "]}\n";
    return o;
}

std::string storage_census_peak_json() {
    std::string hints = storage_format_hints_json();
    std::lock_guard<std::mutex> lock(g_peak_mutex);
    if (g_samples == 0) {
        if (hints.empty()) return "{}";
        return "{\"storage_format_hints\": " + hints + "}";
    }
    std::string o = g_peak.json();
    o.insert(1, "\"samples\": " + std::to_string(g_samples) + ", ");
    if (!hints.empty() && !o.empty() && o.back() == '}') {
        o.pop_back();
        o += ", \"storage_format_hints\": " + hints + "}";
    }
    return o;
}

}  // namespace playgta6::gpu
