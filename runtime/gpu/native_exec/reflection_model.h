// Native executor, GPU-independent part of the reflection loader: a port of the parts of
// web/workers/reflection_loader.js (`ReflectionRegistry`, `parseStageReflectionSidecar`,
// `parseReflectionManifest`, `buildBindGroupLayoutDescriptors`, `buildVertexBufferLayouts`) that
// decide what the worker's `_resolveShaderReflection` / `_buildReflectedPipelineLayout` hand to
// WebGPU: the stage record of a shader (entry point, per-group layout entries, vertex inputs), the
// merged bind group layout descriptors of a pipeline and the reflected vertex buffer layout.
// Validation follows the loader: a document it rejects is rejected here, nothing is repaired.
// Binding *sources* (the console ABI side: user SGPRs, heaps, static samplers) never reach WebGPU;
// they are validated exactly like the loader does and then dropped. The producer-side join to the
// root signature, `diagnoseStageBindings` and `synthesizeMissingStaticSamplers` are not ported.
// No WebGPU types: tests/test_native_exec_reflection.cpp runs on every host build.
// Design: docs/NATIVE_EXECUTOR_DESIGN.md.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec::reflect {

// ---- JSON (the subset of JSON.parse's behaviour the loader depends on) ----

struct Json {
    enum class T : uint8_t { Null, Bool, Num, Str, Arr, Obj };
    T t = T::Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    bool is_obj() const { return t == T::Obj; }
    bool is_arr() const { return t == T::Arr; }
    bool is_str() const { return t == T::Str; }
    bool is_num() const { return t == T::Num; }
    bool is_bool() const { return t == T::Bool; }
    bool is_null() const { return t == T::Null; }
    // `obj.key` : nullptr is JS `undefined`; a present null is a Json of type Null.
    const Json* get(std::string_view k) const {
        if (t != T::Obj) return nullptr;
        for (const auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct ReflectError : std::runtime_error {
    explicit ReflectError(const std::string& m) : std::runtime_error(m) {}
};

[[noreturn]] inline void fail(const std::string& msg, const std::string& path = std::string()) {
    throw ReflectError(path.empty() ? msg : (path + ": " + msg));
}

namespace detail {

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}
    void parse(Json* out) {
        skip_ws();
        value(out, 0);
        skip_ws();
        if (i_ != s_.size()) err("unexpected trailing characters");
    }
    size_t pos() const { return i_; }
    bool eof() const { return i_ >= s_.size(); }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    void consume_ws() { skip_ws(); }
    void expect_eof() {
        skip_ws();
        if (i_ != s_.size()) err("unexpected trailing characters");
    }
    void parse_value(Json* out, int depth) { value(out, depth); }
    void skip(int depth) { skip_value(depth); }

    // Stream a JSON object starting at the current '{', invoking `on_member(key)` with the parser
    // positioned at the start of the member's value (after ':'). `on_member` must consume the value
    // and return true to continue or false to stop scanning early.
    template <class Fn>
    bool stream_object(int depth, Fn&& on_member) {
        if (depth > 256) err("nesting too deep");
        if (i_ >= s_.size() || s_[i_] != '{') err("expected '{'");
        ++i_;
        skip_ws();
        if (i_ < s_.size() && s_[i_] == '}') {
            ++i_;
            return true;
        }
        std::string key;
        for (;;) {
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != '"') err("expected a key");
            key.clear();
            string(&key);
            skip_ws();
            if (i_ >= s_.size() || s_[i_] != ':') err("expected ':'");
            ++i_;
            skip_ws();
            if (!on_member(key)) return false;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ',') {
                ++i_;
                continue;
            }
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            err("expected ',' or '}'");
        }
    }

private:
    std::string_view s_;
    size_t i_ = 0;

    [[noreturn]] void err(const char* m) const { fail(std::string("malformed JSON: ") + m + " at offset " + std::to_string(i_)); }
    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }
    bool lit(std::string_view w) {
        if (s_.substr(i_, w.size()) == w) {
            i_ += w.size();
            return true;
        }
        return false;
    }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) {
            o += static_cast<char>(cp);
        } else if (cp < 0x800) {
            o += static_cast<char>(0xC0 | (cp >> 6));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            o += static_cast<char>(0xE0 | (cp >> 12));
            o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            o += static_cast<char>(0xF0 | (cp >> 18));
            o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) err("bad unicode escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else err("bad unicode escape");
        }
        return v;
    }
    void string(std::string* out) {
        ++i_;  // opening quote
        for (;;) {
            if (i_ >= s_.size()) err("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return;
            if (c < 0x20) err("control character in string");
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (i_ >= s_.size()) err("unterminated escape");
            const char e = s_[i_++];
            switch (e) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        const size_t save = i_;
                        i_ += 2;
                        const uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else i_ = save;
                    }
                    put_utf8(*out, cp);
                    break;
                }
                default: err("bad escape");
            }
        }
    }
    void skip_string() {
        ++i_;  // opening quote
        for (;;) {
            if (i_ >= s_.size()) err("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return;
            if (c < 0x20) err("control character in string");
            if (c != '\\') continue;
            if (i_ >= s_.size()) err("unterminated escape");
            const char e = s_[i_++];
            switch (e) {
                case '"':
                case '\\':
                case '/':
                case 'b':
                case 'f':
                case 'n':
                case 'r':
                case 't':
                    break;
                case 'u':
                    (void)hex4();
                    break;
                default:
                    err("bad escape");
            }
        }
    }
    void skip_number() {
        if (i_ < s_.size() && s_[i_] == '-') ++i_;
        if (i_ >= s_.size()) err("bad number");
        if (s_[i_] == '0') {
            ++i_;
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        } else {
            err("bad number");
        }
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') err("bad number");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') err("bad number");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
    }
    void number(Json* out) {
        const size_t start = i_;
        skip_number();
        const std::string tok(s_.substr(start, i_ - start));
        out->t = Json::T::Num;
        out->n = std::strtod(tok.c_str(), nullptr);
    }
    void skip_value(int depth) {
        if (depth > 256) err("nesting too deep");
        if (i_ >= s_.size()) err("unexpected end");
        const char c = s_[i_];
        if (c == '{') {
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return;
            }
            for (;;) {
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != '"') err("expected a key");
                skip_string();
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') err("expected ':'");
                ++i_;
                skip_ws();
                skip_value(depth + 1);
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == '}') {
                    ++i_;
                    return;
                }
                err("expected ',' or '}'");
            }
        } else if (c == '[') {
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return;
            }
            for (;;) {
                skip_ws();
                skip_value(depth + 1);
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == ']') {
                    ++i_;
                    return;
                }
                err("expected ',' or ']'");
            }
        } else if (c == '"') {
            skip_string();
        } else if (c == 't') {
            if (!lit("true")) err("bad literal");
        } else if (c == 'f') {
            if (!lit("false")) err("bad literal");
        } else if (c == 'n') {
            if (!lit("null")) err("bad literal");
        } else {
            skip_number();
        }
    }
    // A JS object lists canonical array-index keys (decimal, no leading zero, < 2^32 - 1) first in
    // ascending order, then the other keys in insertion order.
    static bool array_index(const std::string& k, uint64_t* v) {
        if (k.empty() || k.size() > 10) return false;
        if (k.size() > 1 && k[0] == '0') return false;
        uint64_t x = 0;
        for (char c : k) {
            if (c < '0' || c > '9') return false;
            x = x * 10 + static_cast<uint64_t>(c - '0');
        }
        if (x >= 4294967295ull) return false;
        *v = x;
        return true;
    }
    static void order_keys(Json* obj) {
        bool any = false;
        uint64_t tmp;
        for (const auto& kv : obj->o)
            if (array_index(kv.first, &tmp)) {
                any = true;
                break;
            }
        if (!any) return;
        std::stable_sort(obj->o.begin(), obj->o.end(), [](const auto& x, const auto& y) {
            uint64_t a, b;
            const bool ia = array_index(x.first, &a), ib = array_index(y.first, &b);
            if (ia && ib) return a < b;
            return ia && !ib;
        });
    }
    void value(Json* out, int depth) {
        if (depth > 256) err("nesting too deep");
        if (i_ >= s_.size()) err("unexpected end");
        const char c = s_[i_];
        if (c == '{') {
            ++i_;
            out->t = Json::T::Obj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return;
            }
            for (;;) {
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != '"') err("expected a key");
                std::string key;
                string(&key);
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') err("expected ':'");
                ++i_;
                skip_ws();
                Json v;
                value(&v, depth + 1);
                bool dup = false;
                for (auto& kv : out->o)
                    if (kv.first == key) {
                        kv.second = std::move(v);  // a duplicate key keeps its first position, last value
                        dup = true;
                        break;
                    }
                if (!dup) out->o.emplace_back(std::move(key), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == '}') {
                    ++i_;
                    break;
                }
                err("expected ',' or '}'");
            }
            order_keys(out);
        } else if (c == '[') {
            ++i_;
            out->t = Json::T::Arr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return;
            }
            for (;;) {
                skip_ws();
                out->a.emplace_back();
                value(&out->a.back(), depth + 1);
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == ']') {
                    ++i_;
                    break;
                }
                err("expected ',' or ']'");
            }
        } else if (c == '"') {
            out->t = Json::T::Str;
            string(&out->s);
        } else if (c == 't') {
            if (!lit("true")) err("bad literal");
            out->t = Json::T::Bool;
            out->b = true;
        } else if (c == 'f') {
            if (!lit("false")) err("bad literal");
            out->t = Json::T::Bool;
            out->b = false;
        } else if (c == 'n') {
            if (!lit("null")) err("bad literal");
            out->t = Json::T::Null;
        } else {
            number(out);
        }
    }
};

}  // namespace detail

inline void parse_json(std::string_view text, Json* out) { detail::JsonParser(text).parse(out); }

// ---- constants (reflection_loader.js) ----

inline constexpr uint32_t kManifestSchemaVersion = 1;
inline constexpr uint32_t kStageReflectionMinVersion = 1;
inline constexpr uint32_t kStageReflectionVersionRootTableOffset = 2;
inline constexpr uint32_t kStageReflectionVersionUnresolved = 3;
inline constexpr uint32_t kStageReflectionMaxVersion = 3;
inline constexpr uint32_t kMaxWebGpuBindGroups = 4;
inline constexpr uint32_t kMaxReflectedGroups = 64;
inline constexpr uint32_t kMaxHeapIndexShift = 31;
inline constexpr uint32_t kMaxLaneIndexedWindow = 256;
inline constexpr uint32_t kMaxMeshVertices = 256, kMaxMeshPrimitives = 256, kMaxMeshAttributes = 15;
inline constexpr uint32_t kRtArenaGroup = 3, kRtArenaFirstBinding = 16, kRtArenaLastBinding = 21;
inline constexpr uint32_t kRtArenaFullMask = 0x3f;
// Runtime-owned compaction buffers (reflection_parser.js RO_PACK_* / ST_SPILL_*; the guest fills them, ro_pack_bridge.h).
inline constexpr uint32_t kRoPackGroup = 3, kRoPackBinding = 5, kStSpillGroup = 3, kStSpillBinding = 6;
// Runtime-owned dynamic descriptor heap view (gpu/dyn_heap_bridge.h, #2419): meta 24, arena 25, ctx 26.
inline constexpr uint32_t kDynHeapGroup = 3, kDynHeapFirstBinding = 24;
inline constexpr uint32_t kInlineSamplerSdwords = 4;
inline constexpr uint32_t kVisVertex = 1, kVisFragment = 2, kVisCompute = 4, kValidVisibilityMask = 7;

// ---- helpers (isNonNegativeInt, normalizeShaderHash, ...) ----

inline bool is_u32_int(const Json* v) {
    return v && v->t == Json::T::Num && std::isfinite(v->n) && v->n == std::floor(v->n) && v->n >= 0 && v->n <= 4294967295.0;
}
inline bool is_js_int(const Json* v) { return v && v->t == Json::T::Num && std::isfinite(v->n) && v->n == std::floor(v->n); }
inline uint32_t as_u32(const Json* v) { return static_cast<uint32_t>(v->n); }
inline bool is_bool(const Json* v) { return v && v->t == Json::T::Bool; }
inline bool is_str(const Json* v) { return v && v->t == Json::T::Str; }
inline bool nonempty_str(const Json* v) { return is_str(v) && !v->s.empty(); }

inline std::string js_trim(std::string_view s) {
    size_t a = 0, b = s.size();
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
    while (a < b && ws(s[a])) ++a;
    while (b > a && ws(s[b - 1])) --b;
    return std::string(s.substr(a, b - a));
}
inline std::string js_lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

inline std::string format_hash(uint64_t h) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(h));
    return buf;
}

// normalizeShaderHash for a string: optional 0x, 1..16 hex digits.
inline std::optional<uint64_t> parse_hash_string(std::string_view raw) {
    std::string t = js_trim(raw);
    size_t i = 0;
    if (t.size() >= 2 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) i = 2;
    const size_t n = t.size() - i;
    if (n < 1 || n > 16) return std::nullopt;
    uint64_t v = 0;
    for (size_t k = i; k < t.size(); ++k) {
        const char c = t[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint64_t>(c - 'A' + 10);
        else return std::nullopt;
    }
    return v;
}

// validateHashKey over a JSON value (a string, or a non-negative safe integer).
inline uint64_t hash_from_json(const Json& v, const std::string& path) {
    if (v.t == Json::T::Str) {
        if (auto h = parse_hash_string(v.s)) return *h;
        fail("invalid 64-bit hex hash \"" + v.s + "\"", path);
    }
    if (v.t == Json::T::Num && std::isfinite(v.n) && v.n == std::floor(v.n) && v.n >= 0 && v.n <= 9007199254740991.0)
        return static_cast<uint64_t>(v.n);
    fail("invalid 64-bit hex hash", path);
}

inline uint64_t fnv1a64(std::string_view bytes) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : bytes) {
        h ^= c;
        h *= 0x00000100000001b3ull;
    }
    return h;
}

// ---- layout entries (GPUBindGroupLayoutEntry) ----

// Compact 2-byte interned WebGPU storage-texture format name.
// Avoids a 32-byte `std::string` on every `LayoutEntryDesc` (most entries are buffers/samplers/textures
// with an empty storage format) while staying 100% source-compatible with callers expecting
// `const std::string&` (e.g. `format_code_by_name(le.storage_format)`) or string comparisons.
class StorageFormatRef {
public:
    StorageFormatRef() = default;
    StorageFormatRef(std::string_view s) : id_(intern(s)) {}
    StorageFormatRef(const std::string& s) : id_(intern(s)) {}
    StorageFormatRef(const char* s) : id_(s ? intern(std::string_view(s)) : 0) {}

    StorageFormatRef& operator=(std::string_view s) {
        id_ = intern(s);
        return *this;
    }
    StorageFormatRef& operator=(const std::string& s) {
        id_ = intern(s);
        return *this;
    }
    StorageFormatRef& operator=(const char* s) {
        id_ = s ? intern(std::string_view(s)) : 0;
        return *this;
    }

    operator const std::string&() const { return str(); }
    const std::string& str() const {
        const auto& builtins = builtin_table();
        if (id_ < builtins.size()) return builtins[id_];
        auto& custom = custom_pool();
        std::lock_guard<std::mutex> lock(custom.mu);
        const size_t idx = static_cast<size_t>(id_) - builtins.size();
        return idx < custom.strings.size() ? custom.strings[idx] : builtins[0];
    }
    std::string_view view() const { return str(); }
    bool empty() const { return id_ == 0; }
    size_t size() const { return str().size(); }
    const char* c_str() const { return str().c_str(); }
    const char* data() const { return str().data(); }
    uint16_t raw_id() const { return id_; }
    static StorageFormatRef from_raw_id(uint16_t id) {
        StorageFormatRef r;
        r.id_ = id;
        return r;
    }

    friend bool operator==(StorageFormatRef a, StorageFormatRef b) { return a.id_ == b.id_; }
    friend bool operator==(StorageFormatRef a, std::string_view b) { return a.str() == b; }
    friend bool operator==(StorageFormatRef a, const char* b) { return b != nullptr && a.str() == b; }
    friend bool operator==(StorageFormatRef a, const std::string& b) { return a.str() == b; }

private:
    uint16_t id_ = 0;

    static const std::array<std::string, 64>& builtin_table() {
        static const std::array<std::string, 64> kTable = {
            "",
            "r8unorm", "r8snorm", "r8uint", "r8sint",
            "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float",
            "rg8unorm", "rg8snorm", "rg8uint", "rg8sint",
            "r32uint", "r32sint", "r32float",
            "rg16unorm", "rg16snorm", "rg16uint", "rg16sint", "rg16float",
            "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint",
            "bgra8unorm", "bgra8unorm-srgb",
            "rgb9e5ufloat", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat",
            "rg32uint", "rg32sint", "rg32float",
            "rgba16unorm", "rgba16snorm", "rgba16uint", "rgba16sint", "rgba16float",
            "rgba32uint", "rgba32sint", "rgba32float",
            "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8",
            "depth32float", "depth32float-stencil8",
            "bc1-rgba-unorm", "bc1-rgba-unorm-srgb",
            "bc2-rgba-unorm", "bc2-rgba-unorm-srgb",
            "bc3-rgba-unorm", "bc3-rgba-unorm-srgb",
            "bc4-r-unorm", "bc4-r-snorm",
            "bc5-rg-unorm", "bc5-rg-snorm",
            "bc6h-rgb-ufloat", "bc6h-rgb-float",
            "bc7-rgba-unorm", "bc7-rgba-unorm-srgb",
        };
        return kTable;
    }

    struct CustomPool {
        std::mutex mu;
        std::deque<std::string> strings;
        std::unordered_map<std::string_view, uint16_t> by_name;
    };
    static CustomPool& custom_pool() {
        static CustomPool pool;
        return pool;
    }

    static uint16_t intern(std::string_view s) {
        if (s.empty()) return 0;
        const auto& builtins = builtin_table();
        for (size_t i = 1; i < builtins.size(); ++i) {
            if (builtins[i].size() == s.size() && builtins[i] == s) {
                return static_cast<uint16_t>(i);
            }
        }
        auto& custom = custom_pool();
        std::lock_guard<std::mutex> lock(custom.mu);
        auto it = custom.by_name.find(s);
        if (it != custom.by_name.end()) return it->second;
        const size_t next_id = builtins.size() + custom.strings.size();
        if (next_id > 65535u) fail("storage_format interner capacity exceeded");
        custom.strings.emplace_back(s);
        const uint16_t id = static_cast<uint16_t>(next_id);
        custom.by_name.emplace(std::string_view(custom.strings.back()), id);
        return id;
    }
};

struct LayoutEntryDesc {
    enum class Kind : uint8_t { Buffer, Sampler, Texture, StorageTexture, ExternalTexture };
    uint64_t min_binding_size = 0;
    uint32_t binding = 0;
    uint32_t visibility = 0;
    StorageFormatRef storage_format;  // WebGPU name, as the document wrote it (interned, 2 B)
    Kind kind = Kind::Buffer;
    uint8_t view_dim = 2;             // GPU enum code: 1 1d, 2 2d, 3 2d-array, 4 cube, 5 cube-array, 6 3d
    uint8_t buffer_type : 4 = 0;      // 0 uniform, 1 storage, 2 read-only-storage
    uint8_t sampler_type : 4 = 0;     // 0 filtering, 1 non-filtering, 2 comparison
    uint8_t sample_type : 4 = 0;      // 0 float, 1 unfilterable-float, 2 depth, 3 sint, 4 uint
    uint8_t access : 4 = 0;           // storage texture: 0 write-only, 1 read-only, 2 read-write
    bool has_dynamic_offset = false;
    bool multisampled = false;
};
static_assert(sizeof(LayoutEntryDesc) == 24, "LayoutEntryDesc should stay compact (24 bytes)");

inline const char* view_dim_name(uint8_t c) {
    static const char* k[7] = {"", "1d", "2d", "2d-array", "cube", "cube-array", "3d"};
    return c < 7 ? k[c] : "";
}
inline std::optional<uint8_t> view_dim_code(std::string_view n, bool storage) {
    static const std::pair<const char*, uint8_t> k[6] = {
        {"1d", uint8_t{1}}, {"2d", uint8_t{2}}, {"2d-array", uint8_t{3}},
        {"cube", uint8_t{4}}, {"cube-array", uint8_t{5}}, {"3d", uint8_t{6}}};
    for (const auto& e : k)
        if (n == e.first) {
            if (storage && (e.second == 4 || e.second == 5)) return std::nullopt;
            return e.second;
        }
    return std::nullopt;
}
inline std::optional<uint8_t> sample_type_code(std::string_view n) {
    static const char* k[5] = {"float", "unfilterable-float", "depth", "sint", "uint"};
    for (uint8_t i = 0; i < 5; ++i)
        if (n == k[i]) return i;
    return std::nullopt;
}

// ---- vertex formats (VERTEX_FORMAT_BYTE_SIZES); the code is the GPU enum code (docs/gpu_commands.md) ----

struct VertexFormatName {
    const char* name;
    uint8_t code;
    uint32_t bytes;
};
inline const std::array<VertexFormatName, 41>& vertex_format_table() {
    static const std::array<VertexFormatName, 41> k = {{
        {"uint8", 1, 1},     {"uint8x2", 2, 2},     {"uint8x4", 3, 4},     {"sint8", 4, 1},      {"sint8x2", 5, 2},
        {"sint8x4", 6, 4},   {"unorm8", 7, 1},      {"unorm8x2", 8, 2},    {"unorm8x4", 9, 4},   {"snorm8", 10, 1},
        {"snorm8x2", 11, 2}, {"snorm8x4", 12, 4},   {"uint16", 13, 2},     {"uint16x2", 14, 4},  {"uint16x4", 15, 8},
        {"sint16", 16, 2},   {"sint16x2", 17, 4},   {"sint16x4", 18, 8},   {"unorm16", 19, 2},   {"unorm16x2", 20, 4},
        {"unorm16x4", 21, 8}, {"snorm16", 22, 2},   {"snorm16x2", 23, 4},  {"snorm16x4", 24, 8}, {"float16", 25, 2},
        {"float16x2", 26, 4}, {"float16x4", 27, 8}, {"float32", 28, 4},    {"float32x2", 29, 8}, {"float32x3", 30, 12},
        {"float32x4", 31, 16}, {"uint32", 32, 4},   {"uint32x2", 33, 8},   {"uint32x3", 34, 12}, {"uint32x4", 35, 16},
        {"sint32", 36, 4},   {"sint32x2", 37, 8},   {"sint32x3", 38, 12},  {"sint32x4", 39, 16}, {"unorm10-10-10-2", 40, 4},
        {"unorm8x4-bgra", 41, 4}}};
    return k;
}
inline const VertexFormatName* vertex_format_by_name(std::string_view n) {
    for (const auto& e : vertex_format_table())
        if (n == e.name) return &e;
    return nullptr;
}
inline const char* vertex_format_name_by_code(uint8_t code) {
    const auto& k = vertex_format_table();
    return (code >= 1 && code <= k.size()) ? k[code - 1].name : "";
}

// ---- stage / shader records ----

struct VertexInputRec {
    uint32_t location = 0;
    std::string format;  // WebGPU vertex format; empty = null (no format: the vertex layout cannot be built)
};

struct VsOutputRef {
    uint32_t semantic_reg = 0;
    uint32_t location = 0;
};

struct PsInputRef {
    uint32_t semantic_reg = 0;
    uint32_t location = 0;
    uint32_t mask = 0;
    bool has_mask = false;
};

struct InterstageLocationRemap {
    uint32_t ps_location = 0;
    uint32_t vs_location = 0;
    uint32_t semantic_reg = 0;
};

struct StageRecord {
    uint64_t hash = 0;
    std::string hash_hex;
    std::string stage;  // "vertex" | "fragment" | "compute"
    uint32_t visibility = 0;
    std::string entry_point;
    std::string name;  // empty = none
    std::vector<std::vector<LayoutEntryDesc>> group_layouts;  // `bindGroupLayouts[g].entries`, sorted by binding
    bool layout_complete = true;
    std::vector<VertexInputRec> vertex_inputs;  // sorted by location
    std::vector<VsOutputRef> vs_outputs;
    std::vector<PsInputRef> ps_inputs;
    bool has_explicit_entry_point = false;
    bool from_sidecar = false;
};

// ---- layout entry normalization (normalizeLayoutEntry) ----

namespace detail {

inline int32_t to_int32(double d) {
    if (!std::isfinite(d)) return 0;
    const double m = std::fmod(std::trunc(d), 4294967296.0);
    const uint32_t u = static_cast<uint32_t>(m < 0 ? m + 4294967296.0 : m);
    return static_cast<int32_t>(u);
}

inline const Json* first_defined(const Json* a, const Json* b) { return a ? a : b; }

}  // namespace detail

inline LayoutEntryDesc normalize_layout_entry(const Json& raw, const std::string& path, std::optional<uint32_t> fallback_visibility) {
    if (!raw.is_obj()) fail("layout entry must be an object", path);
    const Json* binding = raw.get("binding");
    if (!is_u32_int(binding)) fail("invalid binding index", path + ".binding");
    const Json* vis = raw.get("visibility");
    double visibility;
    if (!vis && fallback_visibility) {
        visibility = *fallback_visibility;
    } else if (vis && vis->t == Json::T::Num) {
        visibility = vis->n;
    } else {
        fail("invalid visibility bitmask", path + ".visibility");
    }
    if (!(std::isfinite(visibility) && visibility == std::floor(visibility)) || visibility < 1 ||
        (detail::to_int32(visibility) & ~static_cast<int32_t>(kValidVisibilityMask)) != 0)
        fail("invalid visibility bitmask", path + ".visibility");

    const Json* rb = raw.get("buffer");
    const Json* rs = raw.get("sampler");
    const Json* rt = raw.get("texture");
    const Json* rst = detail::first_defined(raw.get("storageTexture"), raw.get("storage_texture"));
    const Json* ret = detail::first_defined(raw.get("externalTexture"), raw.get("external_texture"));
    const int members = (rb ? 1 : 0) + (rs ? 1 : 0) + (rt ? 1 : 0) + (rst ? 1 : 0) + (ret ? 1 : 0);
    if (members != 1)
        fail("layout entry must define exactly one resource member (buffer, sampler, texture, storageTexture, or externalTexture)", path);

    LayoutEntryDesc e;
    e.binding = as_u32(binding);
    e.visibility = static_cast<uint32_t>(visibility) & 0xffffffffu;

    if (rb) {
        if (!rb->is_obj()) fail("buffer layout must be an object", path + ".buffer");
        const Json* type = rb->get("type");
        if (!type) {
            e.buffer_type = 0;
        } else if (is_str(type) && type->s == "uniform") {
            e.buffer_type = 0;
        } else if (is_str(type) && type->s == "storage") {
            e.buffer_type = 1;
        } else if (is_str(type) && type->s == "read-only-storage") {
            e.buffer_type = 2;
        } else {
            fail("invalid buffer type", path + ".buffer.type");
        }
        const Json* dyn = detail::first_defined(rb->get("hasDynamicOffset"), rb->get("has_dynamic_offset"));
        if (dyn && !is_bool(dyn)) fail("hasDynamicOffset must be a boolean", path + ".buffer.hasDynamicOffset");
        e.has_dynamic_offset = dyn && dyn->b;
        const Json* ms = detail::first_defined(rb->get("minBindingSize"), rb->get("min_binding_size"));
        if (ms) {
            if (!is_js_int(ms) || ms->n < 0) fail("minBindingSize must be a non-negative integer", path + ".buffer.minBindingSize");
            e.min_binding_size = static_cast<uint64_t>(ms->n);
        }
        e.kind = LayoutEntryDesc::Kind::Buffer;
    } else if (rs) {
        if (!rs->is_obj()) fail("sampler layout must be an object", path + ".sampler");
        const Json* type = rs->get("type");
        if (!type || (is_str(type) && type->s == "filtering")) e.sampler_type = 0;
        else if (is_str(type) && type->s == "non-filtering") e.sampler_type = 1;
        else if (is_str(type) && type->s == "comparison") e.sampler_type = 2;
        else fail("invalid sampler type", path + ".sampler.type");
        e.kind = LayoutEntryDesc::Kind::Sampler;
    } else if (rt) {
        if (!rt->is_obj()) fail("texture layout must be an object", path + ".texture");
        const Json* st = detail::first_defined(rt->get("sampleType"), rt->get("sample_type"));
        e.sample_type = 0;
        if (st) {
            auto c = is_str(st) ? sample_type_code(st->s) : std::nullopt;
            if (!c) fail("invalid texture sampleType", path + ".texture.sampleType");
            e.sample_type = *c;
        }
        const Json* vd = detail::first_defined(rt->get("viewDimension"), rt->get("view_dimension"));
        e.view_dim = 2;
        if (vd) {
            auto c = is_str(vd) ? view_dim_code(vd->s, false) : std::nullopt;
            if (!c) fail("invalid texture viewDimension", path + ".texture.viewDimension");
            e.view_dim = *c;
        }
        const Json* msd = rt->get("multisampled");
        if (msd && !is_bool(msd)) fail("multisampled must be a boolean", path + ".texture.multisampled");
        e.multisampled = msd && msd->b;
        if (e.multisampled && e.view_dim != 2) fail("multisampled texture must have viewDimension \"2d\"", path + ".texture");
        e.kind = LayoutEntryDesc::Kind::Texture;
    } else if (rst) {
        if (!rst->is_obj()) fail("storageTexture layout must be an object", path + ".storageTexture");
        const Json* acc = rst->get("access");
        if (!acc || (is_str(acc) && acc->s == "write-only")) e.access = 0;
        else if (is_str(acc) && acc->s == "read-only") e.access = 1;
        else if (is_str(acc) && acc->s == "read-write") e.access = 2;
        else fail("invalid storageTexture access", path + ".storageTexture.access");
        const Json* fmt = rst->get("format");
        if (!nonempty_str(fmt)) fail("storageTexture format must be a non-empty string", path + ".storageTexture.format");
        e.storage_format = fmt->s;
        const Json* vd = detail::first_defined(rst->get("viewDimension"), rst->get("view_dimension"));
        e.view_dim = 2;
        if (vd) {
            auto c = is_str(vd) ? view_dim_code(vd->s, true) : std::nullopt;
            if (!c) fail("invalid storageTexture viewDimension", path + ".storageTexture.viewDimension");
            e.view_dim = *c;
        }
        e.kind = LayoutEntryDesc::Kind::StorageTexture;
    } else {
        if (!ret->is_obj()) fail("externalTexture layout must be an object", path + ".externalTexture");
        e.kind = LayoutEntryDesc::Kind::ExternalTexture;
    }
    return e;
}

// ---- binding sources (parseBindingSource and its helpers): validated, then dropped ----

namespace detail {

inline bool has(const Json& o, std::string_view k) { return o.get(k) != nullptr; }

inline void check_shift(const Json* v, const char* what, const std::string& path) {
    if (!is_u32_int(v) || as_u32(v) > kMaxHeapIndexShift) fail(std::string(what) + " must be an integer in 0..31", path);
}

inline void parse_cbv_dword_spec(const Json* body, const std::string& path, bool allow_cbv_index_offset = true) {
    if (!body || !body->is_obj()) fail("CBV dword descriptor must be an object", path);
    const Json* cbv = body->get("cbv");
    if (!cbv || !cbv->is_obj()) fail("cbv must be an object", path + ".cbv");
    if (!is_u32_int(cbv->get("user_sgpr"))) fail("cbv.user_sgpr must be a non-negative uint32 safe integer", path + ".cbv.user_sgpr");
    if (has(*cbv, "root_descriptor") && !is_bool(cbv->get("root_descriptor"))) fail("cbv.root_descriptor must be a boolean", path + ".cbv.root_descriptor");
    if (has(*cbv, "root_constants") && !is_bool(cbv->get("root_constants"))) fail("cbv.root_constants must be a boolean", path + ".cbv.root_constants");
    const bool rd = cbv->get("root_descriptor") && cbv->get("root_descriptor")->b;
    const bool rc = cbv->get("root_constants") && cbv->get("root_constants")->b;
    const bool tbl = has(*cbv, "table_byte_offset");
    if ((rd ? 1 : 0) + (rc ? 1 : 0) + (tbl ? 1 : 0) != 1)
        fail("cbv must specify exactly one of root_descriptor: true, root_constants: true, or table_byte_offset", path + ".cbv");
    if (!rd && !rc && !is_u32_int(cbv->get("table_byte_offset")))
        fail("cbv.table_byte_offset must be a non-negative uint32 safe integer", path + ".cbv.table_byte_offset");
    const Json* bo = body->get("byte_offset");
    if (!is_u32_int(bo) || as_u32(bo) % 4 != 0) fail("byte_offset must be a dword-aligned non-negative uint32 integer", path + ".byte_offset");
    const Json* bit = body->get("bit_offset");
    if (bit && !bit->is_null() && (!is_u32_int(bit) || as_u32(bit) > kMaxHeapIndexShift))
        fail("bit_offset must be an integer in 0..31", path + ".bit_offset");
    const Json* mask = body->get("mask");
    if (mask && !mask->is_null() && (!is_u32_int(mask) || as_u32(mask) == 0)) fail("mask must be a non-zero uint32 integer", path + ".mask");
    const Json* io = body->get("index_offset");
    const Json* cio = body->get("cbv_index_offset");
    const bool has_io = io && !io->is_null();
    const bool has_cio = cio && !cio->is_null();
    if (has_io && has_cio)
        fail("index_offset and cbv_index_offset are mutually exclusive", path);
    if (has_io) {
        if (!io->is_obj()) fail("index_offset must be an object", path + ".index_offset");
        if (!is_u32_int(io->get("user_sgpr")))
            fail("index_offset.user_sgpr must be a non-negative uint32 safe integer", path + ".index_offset.user_sgpr");
        const Json* st = io->get("stride");
        const uint32_t stride_val = is_u32_int(st) ? as_u32(st) : 0u;
        if (!is_u32_int(st) || (stride_val != 1u && (stride_val == 0u || stride_val % 4u != 0u)))
            fail("index_offset.stride must be 1 or a positive dword-aligned uint32 integer", path + ".index_offset.stride");
    }
    if (has_cio) {
        if (!allow_cbv_index_offset)
            fail("cbv_index_offset cannot be nested (max depth 1)", path + ".cbv_index_offset");
        if (!cio->is_obj()) fail("cbv_index_offset must be an object", path + ".cbv_index_offset");
        parse_cbv_dword_spec(cio, path + ".cbv_index_offset", false);
        const Json* st = cio->get("stride");
        const uint32_t stride_val = is_u32_int(st) ? as_u32(st) : 0u;
        if (!is_u32_int(st) || (stride_val != 1u && (stride_val == 0u || stride_val % 4u != 0u)))
            fail("cbv_index_offset.stride must be 1 or a positive dword-aligned uint32 integer",
                 path + ".cbv_index_offset.stride");
    }
}

inline void check_opt_stride(const Json& body, const char* kind, const std::string& path) {
    const Json* st = body.get("stride");
    if (st && !st->is_null() && !is_u32_int(st)) fail(std::string(kind) + ".stride must be a non-negative uint32 integer", path + ".stride");
}

}  // namespace detail

struct SourceInfo {
    enum class Kind : uint8_t {
        Table, RootConstants, RootDescriptor, StaticSampler, SamplerHeap, ResourceHeap, InlineSampler,
        CbvIndexedSamplerHeap, CbvIndexedResourceHeap, LaneIndexedSamplerHeap, LaneIndexedResourceHeap,
        Unresolved, RtArena, RoPack, StSpill, DynHeap, CubeArrayLut, SbufStrideTable, TexBankLut, TexBankSlot
    } kind = Kind::Table;
    uint32_t dyn_heap_part = 0;  // DynHeap: 0 meta, 1 arena, 2 ctx
    uint8_t tex_bank_kind = 0;   // TexBankLut / TexBankSlot: 1..5
    uint8_t tex_bank_slot = 0;   // TexBankSlot: 0..63
};

inline SourceInfo parse_binding_source(const Json& src, const std::string& path, uint32_t version, const std::string& binding_kind) {
    using namespace detail;
    using K = SourceInfo::Kind;
    if (!src.is_obj()) fail("binding source must be an object or null", path);
    const bool sampler_heap = has(src, "sampler_heap"), resource_heap = has(src, "resource_heap");
    const bool cbv_s = has(src, "cbv_indexed_sampler_heap"), cbv_r = has(src, "cbv_indexed_resource_heap");
    const bool lane_s = has(src, "lane_indexed_sampler_heap"), lane_r = has(src, "lane_indexed_resource_heap");
    const bool inline_s = has(src, "inline_sampler"), unresolved = has(src, "unresolved"), rt_arena = has(src, "rt_arena");
    const bool ro_pack = has(src, "ro_pack"), st_spill = has(src, "st_spill"), cube_array_lut = has(src, "cube_array_lut");
    const bool sbuf_stride_table = has(src, "sbuf_stride_table");
    const bool tex_bank_lut = has(src, "tex_bank_lut"), tex_bank_slot = has(src, "tex_bank_slot");
    const bool static_s = has(src, "static_sampler"), user_sgpr = has(src, "user_sgpr"), table_off = has(src, "table_byte_offset");
    const bool root_c = has(src, "root_constants"), root_d = has(src, "root_descriptor");

    if (sampler_heap && resource_heap) fail("binding source cannot define both sampler_heap and resource_heap", path);
    const bool v2v3 = cbv_s || cbv_r || lane_s || lane_r || unresolved || rt_arena || ro_pack || st_spill || cube_array_lut || sbuf_stride_table || tex_bank_lut || tex_bank_slot;

    const Json* rh = src.get("resource_heap");
    if (resource_heap && rh->t == Json::T::Bool && rh->b) {
        if (v2v3 || inline_s || static_s || table_off || root_c || root_d)
            fail("resource_heap source cannot be combined with other binding source fields", path);
        if (user_sgpr && !is_u32_int(src.get("user_sgpr"))) fail("user_sgpr must be a non-negative uint32 safe integer", path + ".user_sgpr");
        return {K::ResourceHeap};
    }
    if (sampler_heap || resource_heap) {
        const char* key = sampler_heap ? "sampler_heap" : "resource_heap";
        if (v2v3 || inline_s || static_s || user_sgpr || table_off || root_c || root_d)
            fail(std::string(key) + " source cannot be combined with other binding source fields", path);
        const Json* h = src.get(key);
        const std::string hp = path + "." + key;
        if (!h->is_obj()) fail(std::string(key) + " must be an object", hp);
        if (!is_u32_int(h->get("base_user_sgpr"))) fail("base_user_sgpr must be a non-negative uint32 safe integer", hp + ".base_user_sgpr");
        if (!is_u32_int(h->get("stride")) || as_u32(h->get("stride")) == 0) fail("stride must be a positive uint32 safe integer (> 0)", hp + ".stride");
        const Json* idx = h->get("index");
        if (!idx || !idx->is_obj()) fail("index must be an object with user_sgpr and shift", hp + ".index");
        if (!is_u32_int(idx->get("user_sgpr"))) fail("index.user_sgpr must be a non-negative uint32 safe integer", hp + ".index.user_sgpr");
        check_shift(idx->get("shift"), "index.shift", hp + ".index.shift");
        return {sampler_heap ? K::SamplerHeap : K::ResourceHeap};
    }
    if (cbv_s || cbv_r) {
        if (cbv_s && cbv_r) fail("binding source cannot define both cbv_indexed_sampler_heap and cbv_indexed_resource_heap", path);
        const char* key = cbv_s ? "cbv_indexed_sampler_heap" : "cbv_indexed_resource_heap";
        if (lane_s || lane_r || inline_s || unresolved || rt_arena || ro_pack || st_spill || cube_array_lut || sbuf_stride_table || static_s || user_sgpr || table_off || root_c || root_d)
            fail(std::string(key) + " source cannot be combined with other binding source fields", path);
        const Json* b = src.get(key);
        const std::string bp = path + "." + key;
        if (!b->is_obj()) fail(std::string(key) + " must be an object", bp);
        parse_cbv_dword_spec(b, bp);
        check_shift(b->get("shift"), "shift", bp + ".shift");
        check_opt_stride(*b, key, bp);
        return {cbv_s ? K::CbvIndexedSamplerHeap : K::CbvIndexedResourceHeap};
    }
    if (lane_s || lane_r) {
        if (lane_s && lane_r) fail("binding source cannot define both lane_indexed_sampler_heap and lane_indexed_resource_heap", path);
        const char* key = lane_s ? "lane_indexed_sampler_heap" : "lane_indexed_resource_heap";
        if (inline_s || unresolved || rt_arena || ro_pack || st_spill || cube_array_lut || sbuf_stride_table || static_s || user_sgpr || table_off || root_c || root_d)
            fail(std::string(key) + " source cannot be combined with other binding source fields", path);
        const Json* b = src.get(key);
        const std::string bp = path + "." + key;
        if (!b->is_obj()) fail(std::string(key) + " must be an object", bp);
        const Json* mc = b->get("max_count");
        if (!is_u32_int(mc) || as_u32(mc) < 1 || as_u32(mc) > kMaxLaneIndexedWindow) fail("max_count must be an integer in 1..256", bp + ".max_count");
        check_shift(b->get("shift"), "shift", bp + ".shift");
        check_opt_stride(*b, key, bp);
        const Json* wb = b->get("window_base");
        if (wb && !wb->is_null()) parse_cbv_dword_spec(wb, bp + ".window_base");
        return {lane_s ? K::LaneIndexedSamplerHeap : K::LaneIndexedResourceHeap};
    }
    if (inline_s) {
        if (unresolved || rt_arena || ro_pack || st_spill || cube_array_lut || sbuf_stride_table || static_s || user_sgpr || table_off || root_c || root_d)
            fail("inline_sampler source cannot be combined with other binding source fields", path);
        const Json* in = src.get("inline_sampler");
        const std::string ip = path + ".inline_sampler";
        if (!in->is_obj()) fail("inline_sampler must be an object", ip);
        const Json* w = in->get("sdwords");
        if (!w || !w->is_arr() || w->a.size() != kInlineSamplerSdwords)
            fail("inline_sampler.sdwords must be an array of 4 unsigned 32-bit integers", ip + ".sdwords");
        for (size_t i = 0; i < w->a.size(); ++i)
            if (!is_u32_int(&w->a[i])) fail("inline_sampler.sdwords[" + std::to_string(i) + "] must be an unsigned 32-bit integer", ip + ".sdwords[" + std::to_string(i) + "]");
        return {K::InlineSampler};
    }
    if (rt_arena) {
        if (unresolved || ro_pack || st_spill || cube_array_lut || sbuf_stride_table || static_s || user_sgpr || table_off || root_c || root_d)
            fail("rt_arena source cannot be combined with other binding source fields", path);
        const Json* v = src.get("rt_arena");
        if (!(v->t == Json::T::Bool && v->b)) fail("rt_arena source must be true", path + ".rt_arena");
        return {K::RtArena};
    }
    if (ro_pack) {
        if (st_spill || cube_array_lut || sbuf_stride_table || unresolved || static_s || user_sgpr || table_off || root_c || root_d)
            fail("ro_pack source cannot be combined with other binding source fields", path);
        const Json* v = src.get("ro_pack");
        if (!(v->t == Json::T::Bool && v->b)) fail("ro_pack source must be true", path + ".ro_pack");
        return {K::RoPack};
    }
    if (st_spill) {
        if (cube_array_lut || sbuf_stride_table || unresolved || static_s || user_sgpr || table_off || root_c || root_d)
            fail("st_spill source cannot be combined with other binding source fields", path);
        const Json* v = src.get("st_spill");
        if (!(v->t == Json::T::Bool && v->b)) fail("st_spill source must be true", path + ".st_spill");
        return {K::StSpill};
    }
    if (cube_array_lut) {
        if (src.o.size() != 1)
            fail("cube_array_lut source cannot be combined with other binding source fields", path);
        const Json* v = src.get("cube_array_lut");
        if (!(v->t == Json::T::Bool && v->b)) fail("cube_array_lut source must be true", path + ".cube_array_lut");
        if (!binding_kind.empty() && binding_kind != "read_only_storage")
            fail("cube_array_lut must stand alone on read_only_storage", path);
        return {K::CubeArrayLut};
    }
    if (sbuf_stride_table) {
        if (src.o.size() != 1)
            fail("sbuf_stride_table source cannot be combined with other binding source fields", path);
        const Json* v = src.get("sbuf_stride_table");
        if (!(v->t == Json::T::Bool && v->b)) fail("sbuf_stride_table source must be true", path + ".sbuf_stride_table");
        if (!binding_kind.empty() && binding_kind != "uniform")
            fail("sbuf_stride_table must stand alone on uniform", path);
        return {K::SbufStrideTable};
    }
    if (tex_bank_lut) {
        if (src.o.size() != 1)
            fail("tex_bank_lut source cannot be combined with other binding source fields", path);
        const Json* v = src.get("tex_bank_lut");
        const uint8_t bk = !is_str(v) ? 0u : v->s == "2d" ? 1u : v->s == "2d-array" ? 2u : v->s == "sampler" ? 3u : v->s == "comparison-sampler" ? 4u : v->s == "depth-2d-array" ? 5u : v->s == "cube-array" ? 6u : 0u;
        if (bk == 0u) fail("tex_bank_lut must be \"2d\", \"2d-array\", \"depth-2d-array\", \"cube-array\", \"sampler\", or \"comparison-sampler\"", path + ".tex_bank_lut");
        if (!binding_kind.empty() && binding_kind != "read_only_storage" && binding_kind != "uniform")
            fail("tex_bank_lut must stand alone on read_only_storage or uniform", path);
        SourceInfo si{K::TexBankLut};
        si.tex_bank_kind = bk;
        return si;
    }
    if (tex_bank_slot) {
        if (src.o.size() != 1)
            fail("tex_bank_slot source cannot be combined with other binding source fields", path);
        const Json* obj = src.get("tex_bank_slot");
        const std::string tp = path + ".tex_bank_slot";
        if (!obj || !obj->is_obj()) fail("tex_bank_slot must be an object", tp);
        const Json* kv = obj->get("kind");
        const uint8_t bk = !is_str(kv) ? 0u : kv->s == "2d" ? 1u : kv->s == "2d-array" ? 2u : kv->s == "sampler" ? 3u : kv->s == "comparison-sampler" ? 4u : kv->s == "depth-2d-array" ? 5u : kv->s == "cube-array" ? 6u : 0u;
        if (bk == 0u) fail("tex_bank_slot.kind must be \"2d\", \"2d-array\", \"depth-2d-array\", \"cube-array\", \"sampler\", or \"comparison-sampler\"", tp + ".kind");
        const Json* sv = obj->get("slot");
        const uint32_t max_s = (bk == 3u || bk == 4u) ? 16u : 64u;
        if (!is_u32_int(sv) || as_u32(sv) >= max_s) fail("tex_bank_slot.slot out of range", tp + ".slot");
        SourceInfo si{K::TexBankSlot};
        si.tex_bank_kind = bk;
        si.tex_bank_slot = static_cast<uint8_t>(as_u32(sv));
        return si;
    }
    if (has(src, "dyn_heap")) {
        const Json* v = src.get("dyn_heap");
        if (src.o.size() != 1) fail("dyn_heap source cannot be combined with other binding source fields", path);
        const int part = !is_str(v) ? -1 : v->s == "meta" ? 0 : v->s == "arena" ? 1 : v->s == "ctx" ? 2 : v->s == "arena1" ? 3 : v->s == "arena2" ? 4 : v->s == "arena3" ? 5 : -1;
        if (part < 0) fail("dyn_heap source must be \"meta\", \"arena\", \"ctx\", \"arena1\", \"arena2\" or \"arena3\"", path + ".dyn_heap");
        SourceInfo si{K::DynHeap};
        si.dyn_heap_part = static_cast<uint32_t>(part);
        return si;
    }
    if (has(src, "index_chain")) {  // unresolved plus a per-draw heap offset chain the bridge evaluates (#2419)
        if (src.o.size() != 1 || version < kStageReflectionVersionUnresolved ||
            (binding_kind != "texture" && binding_kind != "sampler" && binding_kind != "comparison_sampler"))
            fail("an index_chain source stands alone, on a texture or sampler, version >= 3", path + ".index_chain");
        return {K::Unresolved};
    }
    if (unresolved) {
        if (static_s || user_sgpr || table_off || root_c || root_d)
            fail("unresolved source cannot be combined with other binding source fields", path);
        const Json* u = src.get("unresolved");
        const bool marked = (u->t == Json::T::Bool && u->b) || (u->t == Json::T::Str && !u->s.empty());
        if (version < kStageReflectionVersionUnresolved || !marked)
            fail("unresolved source needs \"unresolved\": true or a non-empty reason string, and version >= 3", path + ".unresolved");
        if (binding_kind == "storage" || binding_kind == "storage_texture")
            fail("a " + binding_kind + " binding cannot have an unresolved source", path + ".unresolved");
        return {K::Unresolved};
    }
    if (static_s) {
        if (user_sgpr || table_off || root_c || root_d) fail("static_sampler source cannot be combined with user_sgpr source fields", path);
        if (!is_u32_int(src.get("static_sampler"))) fail("static_sampler must be a non-negative uint32 safe integer", path + ".static_sampler");
        return {K::StaticSampler};
    }
    if (user_sgpr) {
        if (!is_u32_int(src.get("user_sgpr"))) fail("user_sgpr must be a non-negative uint32 safe integer", path + ".user_sgpr");
        if (root_c && !is_bool(src.get("root_constants"))) fail("root_constants must be a boolean", path + ".root_constants");
        if (root_d && !is_bool(src.get("root_descriptor"))) fail("root_descriptor must be a boolean", path + ".root_descriptor");
        const bool rc = root_c && src.get("root_constants")->b;
        const bool rd = root_d && src.get("root_descriptor")->b;
        const bool tbl = table_off;
        if (rc) {
            if (rd || tbl) fail("user_sgpr source must specify exactly one of table_byte_offset, root_constants: true, or root_descriptor: true", path);
            return {K::RootConstants};
        }
        if (rd) {
            if (tbl && version >= kStageReflectionVersionRootTableOffset && !is_u32_int(src.get("table_byte_offset")))
                fail("bad root_descriptor table_byte_offset", path + ".table_byte_offset");
            return {K::RootDescriptor};
        }
        if (!tbl) fail("user_sgpr source must specify exactly one of table_byte_offset, root_constants: true, or root_descriptor: true", path);
        if (!is_u32_int(src.get("table_byte_offset"))) fail("table_byte_offset must be a non-negative uint32 safe integer", path + ".table_byte_offset");
        return {K::Table};
    }
    if (table_off || root_c || root_d) fail("binding source requires user_sgpr alongside table_byte_offset, root_constants, or root_descriptor", path);
    fail("unrecognized binding source", path);
}

inline void parse_mesh_output_layout(const Json& m, const std::string& path) {
    if (!m.is_obj()) fail("mesh_output must be an object", path);
    const Json* mv = detail::first_defined(m.get("max_vertices"), m.get("maxVertices"));
    const Json* mp = detail::first_defined(m.get("max_primitives"), m.get("maxPrimitives"));
    const Json* vw = detail::first_defined(m.get("vertex_words"), m.get("vertexWords"));
    if (!is_u32_int(mv) || as_u32(mv) < 1 || as_u32(mv) > kMaxMeshVertices) fail("mesh_output.max_vertices must be an integer in 1..256", path + ".max_vertices");
    if (!is_u32_int(mp) || as_u32(mp) < 1 || as_u32(mp) > kMaxMeshPrimitives) fail("mesh_output.max_primitives must be an integer in 1..256", path + ".max_primitives");
    const uint32_t max_words = 4 + 4 * kMaxMeshAttributes;
    if (!is_u32_int(vw) || as_u32(vw) < 4 || as_u32(vw) % 4 != 0 || as_u32(vw) > max_words)
        fail("mesh_output.vertex_words must be 4 + 4 * n", path + ".vertex_words");
}

// ---- shared helpers of the two document kinds ----

inline std::optional<std::string> normalize_stage_name(const Json* raw, bool allow_pixel) {
    if (!is_str(raw)) return std::nullopt;
    const std::string l = js_lower(js_trim(raw->s));
    if (allow_pixel && l == "pixel") return std::string("fragment");
    if (l == "vertex" || l == "fragment" || l == "compute") return l;
    return std::nullopt;
}
inline uint32_t stage_visibility(const std::string& stage) { return stage == "vertex" ? kVisVertex : stage == "fragment" ? kVisFragment : kVisCompute; }

// resolveVertexInputMode (only its validation matters here).
inline void check_vertex_input_mode(const Json& st, const std::string& path) {
    const Json* m = st.get("vertex_input_mode");
    if (!m) m = st.get("vertexInputMode");
    if (!m) {
        const Json* bs = st.get("binding_summary");
        if (bs && bs->is_obj() && bs->get("vertex_input_mode")) m = bs->get("vertex_input_mode");
        else {
            const Json* bs2 = st.get("bindingSummary");
            if (bs2 && bs2->is_obj() && bs2->get("vertexInputMode")) m = bs2->get("vertexInputMode");
        }
    }
    if (m && !m->is_null() && (!is_str(m) || js_trim(m->s).empty())) fail("vertex_input_mode must be a non-empty string", path + ".vertex_input_mode");
}

// ---- sidecar (`playgta6-stage-reflection`, versions 1..3) ----

namespace detail {

struct SidecarBinding {
    uint32_t group = 0, binding = 0;
    std::string kind;  // uniform | storage | read_only_storage | texture | storage_texture | sampler | comparison_sampler
    uint64_t min_binding_size = 0;
    std::string storage_format;  // empty unless a non-empty string was given
    uint8_t view_dim = 2, sample_type = 0;
    bool multisampled = false;
};

inline std::string sidecar_kind(const std::string& raw) {
    const std::string k = js_lower(js_trim(raw));
    if (k == "uniform") return "uniform";
    if (k == "storage") return "storage";
    if (k == "read_only_storage" || k == "read-only-storage") return "read_only_storage";
    if (k == "texture" || k == "texture_2d") return "texture";
    if (k == "storage_texture" || k == "storage-texture" || k == "storagetexture") return "storage_texture";
    if (k == "sampler") return "sampler";
    if (k == "comparison_sampler" || k == "comparison-sampler" || k == "sampler_comparison") return "comparison_sampler";
    return std::string();
}

inline std::string dash_norm(std::string s) {
    s = js_lower(js_trim(s));
    for (char& c : s)
        if (c == '_') c = '-';
    return s;
}

// buildSidecarLayoutEntry: nullopt when the loader produces no entry (storage texture without a format).
inline std::optional<LayoutEntryDesc> sidecar_layout_entry(const SidecarBinding& r, uint32_t visibility) {
    LayoutEntryDesc e;
    e.binding = r.binding;
    e.visibility = visibility;
    if (r.kind == "uniform" || r.kind == "storage" || r.kind == "read_only_storage") {
        e.kind = LayoutEntryDesc::Kind::Buffer;
        e.buffer_type = r.kind == "uniform" ? 0 : r.kind == "storage" ? 1 : 2;
        e.min_binding_size = r.min_binding_size;
        return e;
    }
    if (r.kind == "texture") {
        e.kind = LayoutEntryDesc::Kind::Texture;
        e.sample_type = r.sample_type;
        e.view_dim = r.view_dim;
        e.multisampled = r.multisampled;
        return e;
    }
    if (r.kind == "storage_texture") {
        if (r.storage_format.empty()) return std::nullopt;
        e.kind = LayoutEntryDesc::Kind::StorageTexture;
        e.access = 0;  // write-only
        e.storage_format = r.storage_format;
        e.view_dim = r.view_dim;
        return e;
    }
    e.kind = LayoutEntryDesc::Kind::Sampler;
    e.sampler_type = r.kind == "sampler" ? 0 : 2;
    return e;
}

inline VertexInputRec parse_sidecar_vertex_input(const Json& raw, const std::string& path) {
    if (!raw.is_obj()) fail("vertex_input must be an object", path);
    if (!is_u32_int(raw.get("location"))) fail("invalid location", path + ".location");
    const Json* slot = first_defined(raw.get("vb_slot"), raw.get("vbSlot"));
    if (slot && !is_u32_int(slot)) fail("vb_slot must be a non-negative uint32 integer", path + ".vb_slot");
    const Json* off = first_defined(raw.get("byte_offset"), raw.get("byteOffset"));
    if (off && !is_u32_int(off)) fail("byte_offset must be a non-negative uint32 integer", path + ".byte_offset");
    const Json* comp = raw.get("components");
    if (comp && !comp->is_null() && !is_u32_int(comp)) fail("components must be a non-negative uint32 integer", path + ".components");
    const Json* ct = first_defined(raw.get("component_type"), raw.get("componentType"));
    if (ct && !ct->is_null() && !is_str(ct)) fail("component_type must be a string or null", path + ".component_type");
    const Json* ff = first_defined(raw.get("fetch_format"), raw.get("fetchFormat"));
    if (ff && !ff->is_null() && !is_str(ff)) fail("fetch_format must be a string or null", path + ".fetch_format");
    const Json* fmt = raw.get("format");
    if (fmt && !fmt->is_null() && !is_str(fmt)) fail("format must be a string or null", path + ".format");
    VertexInputRec v;
    v.location = as_u32(raw.get("location"));
    const bool have_ff = ff && !ff->is_null();
    if (fmt && !fmt->is_null()) v.format = fmt->s;
    else if (have_ff) v.format = ff->s;
    return v;
}

inline void parse_vs_outputs(const Json* raw, const std::string& stage, const std::string& path,
                             std::vector<VsOutputRef>* out) {
    if (!raw || raw->is_null()) return;
    if (!raw->is_arr()) fail("vs_outputs must be an array", path);
    if (raw->a.empty()) return;
    if (stage != "vertex") fail("vs_outputs is only valid on vertex stages", path);
    out->reserve(raw->a.size());
    for (size_t i = 0; i < raw->a.size(); ++i) {
        const Json& item = raw->a[i];
        const std::string ep = path + "[" + std::to_string(i) + "]";
        if (!item.is_obj()) fail("stage param entry must be an object", ep);
        const Json* sem = first_defined(item.get("semantic_reg"), item.get("semanticReg"));
        if (!is_u32_int(sem) || as_u32(sem) > 255u) fail("semantic_reg must be an integer in 0..255", ep + ".semantic_reg");
        const Json* loc = item.get("location");
        if (!is_u32_int(loc)) fail("location must be a non-negative uint32 integer", ep + ".location");
        const Json* mask = item.get("mask");
        if (mask && !mask->is_null() && (!is_u32_int(mask) || as_u32(mask) > 15u))
            fail("mask must be an integer in 0..15", ep + ".mask");
        out->push_back(VsOutputRef{as_u32(sem), as_u32(loc)});
    }
}

inline void parse_ps_inputs(const Json* raw, const std::string& stage, const std::string& path,
                            std::vector<PsInputRef>* out) {
    if (!raw || raw->is_null()) return;
    if (!raw->is_arr()) fail("ps_inputs must be an array", path);
    if (raw->a.empty()) return;
    if (stage != "fragment") fail("ps_inputs is only valid on fragment stages", path);
    out->reserve(raw->a.size());
    for (size_t i = 0; i < raw->a.size(); ++i) {
        const Json& item = raw->a[i];
        const std::string ep = path + "[" + std::to_string(i) + "]";
        if (!item.is_obj()) fail("stage param entry must be an object", ep);
        const Json* sem = first_defined(item.get("semantic_reg"), item.get("semanticReg"));
        if (!is_u32_int(sem) || as_u32(sem) > 255u) fail("semantic_reg must be an integer in 0..255", ep + ".semantic_reg");
        const Json* loc = item.get("location");
        if (!is_u32_int(loc)) fail("location must be a non-negative uint32 integer", ep + ".location");
        PsInputRef ref;
        ref.semantic_reg = as_u32(sem);
        ref.location = as_u32(loc);
        const Json* mask = item.get("mask");
        if (mask && !mask->is_null()) {
            if (!is_u32_int(mask) || as_u32(mask) > 15u) fail("mask must be an integer in 0..15", ep + ".mask");
            ref.mask = as_u32(mask);
            ref.has_mask = true;
        }
        out->push_back(ref);
    }
}

inline void shrink_stage_record(StageRecord& rec) {
    rec.group_layouts.shrink_to_fit();
    for (auto& g : rec.group_layouts) g.shrink_to_fit();
    rec.vertex_inputs.shrink_to_fit();
    rec.vs_outputs.shrink_to_fit();
    rec.ps_inputs.shrink_to_fit();
}

inline uint8_t stage_name_to_code(std::string_view stage) {
    return stage == "vertex" ? 0u : stage == "fragment" ? 1u : 2u;
}
inline const char* stage_code_to_name(uint8_t code) {
    return code == 0u ? "vertex" : code == 1u ? "fragment" : "compute";
}
inline const char* stage_code_default_entry(uint8_t code) {
    return code == 0u ? "vs_main" : code == 1u ? "fs_main" : "cs_main";
}
inline uint32_t stage_code_visibility(uint8_t code) {
    return code == 0u ? kVisVertex : code == 1u ? kVisFragment : kVisCompute;
}

inline void parse_single_sidecar_stage_into(
    const std::string& hash_key, uint64_t hash, const Json& rs, uint32_t version, StageRecord* rec) {
    const std::string st_path = "stages[\"" + hash_key + "\"]";
    if (!rs.is_obj()) fail("stage record must be an object", st_path);

    auto stage = normalize_stage_name(rs.get("stage"), true);
    if (!stage) fail("unsupported shader stage (expected \"vertex\", \"fragment\", \"pixel\", or \"compute\")", st_path + ".stage");
    const uint32_t visibility = stage_visibility(*stage);

    const Json* mesh = first_defined(rs.get("mesh_output"), rs.get("meshOutput"));
    if (mesh && !mesh->is_null()) parse_mesh_output_layout(*mesh, st_path + ".mesh_output");
    const Json* rta = rs.get("rt_arena");
    if (rta && !is_bool(rta)) fail("rt_arena must be a boolean", st_path + ".rt_arena");

    const Json* bindings_j = rs.get("bindings");
    if (!bindings_j || !bindings_j->is_arr()) fail("bindings must be an array", st_path + ".bindings");

    std::set<std::pair<uint32_t, uint32_t>> seen_slots;
    std::map<uint32_t, std::vector<LayoutEntryDesc>> group_entries;
    int64_t max_group = -1;
    bool layout_complete = true;
    for (size_t i = 0; i < bindings_j->a.size(); ++i) {
        const Json& b = bindings_j->a[i];
        const std::string bp = st_path + ".bindings[" + std::to_string(i) + "]";
        if (!b.is_obj()) fail("binding record must be an object", bp);
        if (!is_u32_int(b.get("group"))) fail("invalid group", bp + ".group");
        if (!is_u32_int(b.get("binding"))) fail("invalid binding", bp + ".binding");
        const uint32_t group = as_u32(b.get("group")), binding = as_u32(b.get("binding"));
        const Json* bsrc = b.get("source");
        if (bsrc && bsrc->is_obj() && bsrc->get("rt_arena") && bsrc->get("rt_arena")->t == Json::T::Bool && bsrc->get("rt_arena")->b) {
            parse_binding_source(*bsrc, bp + ".source", version, std::string());
            if (group != kRtArenaGroup || binding < kRtArenaFirstBinding || binding > kRtArenaLastBinding)
                fail("an rt_arena binding must be group 3, binding 16..21", bp);
            continue;  // runtime-owned, not part of the layout
        }
        if (!seen_slots.insert({group, binding}).second)
            fail("duplicate binding at @group(" + std::to_string(group) + ") @binding(" + std::to_string(binding) + ")", bp);
        const Json* name = b.get("name");
        if (name && !name->is_null() && !is_str(name)) fail("name must be a string or null", bp + ".name");
        const Json* kind_j = b.get("kind");
        if (!is_str(kind_j)) fail("kind must be a string", bp + ".kind");
        SidecarBinding sb;
        sb.group = group;
        sb.binding = binding;
        sb.kind = sidecar_kind(kind_j->s);
        if (sb.kind.empty()) fail("unknown binding kind \"" + kind_j->s + "\"", bp + ".kind");
        if (!bsrc || bsrc->is_null()) fail("binding source is required in stage reflection sidecar", bp + ".source");
        const SourceInfo si = parse_binding_source(*bsrc, bp + ".source", version, sb.kind);
        // Runtime-owned ro_pack / st_spill buffers: a plain group 3 buffer entry in the layout (the JS loader's rule).
        if (si.kind == SourceInfo::Kind::RoPack) {
            if (group != kRoPackGroup || binding != kRoPackBinding) fail("an ro_pack binding must be group 3, binding 5", bp);
            if (sb.kind != "read_only_storage") fail("an ro_pack binding must have kind \"read_only_storage\"", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::StSpill) {
            if (group != kStSpillGroup || binding != kStSpillBinding) fail("an st_spill binding must be group 3, binding 6", bp);
            if (sb.kind != "storage") fail("an st_spill binding must have kind \"storage\"", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::DynHeap) {
            if (group != kDynHeapGroup || binding != kDynHeapFirstBinding + si.dyn_heap_part)
                fail("a dyn_heap binding must be group 3, binding 24 (meta), 25 (arena) or 26 (ctx)", bp);
            if (sb.kind != (si.dyn_heap_part == 2 ? "uniform" : "read_only_storage"))
                fail("a dyn_heap meta / arena binding is read_only_storage, ctx is uniform", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::CubeArrayLut) {
            if (sb.kind != "read_only_storage")
                fail("a cube_array_lut binding must have kind \"read_only_storage\"", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::SbufStrideTable) {
            if (sb.kind != "uniform")
                fail("an sbuf_stride_table binding must have kind \"uniform\"", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::TexBankLut) {
            if (sb.kind != "read_only_storage" && sb.kind != "uniform")
                fail("a tex_bank_lut binding must have kind \"read_only_storage\" or \"uniform\"", bp + ".kind");
        } else if (si.kind == SourceInfo::Kind::TexBankSlot) {
            const bool want_tex = si.tex_bank_kind == 1u || si.tex_bank_kind == 2u || si.tex_bank_kind == 5u || si.tex_bank_kind == 6u;
            const bool want_samp = si.tex_bank_kind == 3u;
            const bool want_csamp = si.tex_bank_kind == 4u;
            if ((want_tex && sb.kind != "texture") || (want_samp && sb.kind != "sampler") ||
                (want_csamp && sb.kind != "comparison_sampler"))
                fail("tex_bank_slot kind does not match binding kind", bp + ".kind");
        }

        const Json* mbs = first_defined(b.get("min_binding_size_bytes"), b.get("minBindingSizeBytes"));
        if (mbs && !mbs->is_null()) {
            if (!is_u32_int(mbs)) fail("min_binding_size_bytes must be a non-negative uint32 safe integer", bp + ".min_binding_size_bytes");
            sb.min_binding_size = as_u32(mbs);
        }
        const Json* sf = first_defined(b.get("storage_format"), b.get("storageFormat"));
        if (sf && !sf->is_null()) {
            if ((!is_str(sf) || sf->s.empty()) && !is_u32_int(sf))
                fail("storage_format must be a non-empty string or non-negative integer", bp + ".storage_format");
            if (is_str(sf)) sb.storage_format = sf->s;  // an integer code leaves the layout entry out (typeof !== 'string')
        }
        const bool is_tex = sb.kind == "texture", is_stex = sb.kind == "storage_texture";
        const Json* vd = first_defined(b.get("view_dimension"), b.get("viewDimension"));
        if (is_tex || is_stex) {
            uint8_t code = 2;
            if (vd && !vd->is_null()) {
                if (!is_str(vd)) fail("view_dimension must be a string", bp + ".view_dimension");
                auto c = view_dim_code(dash_norm(vd->s), is_stex);
                if (!c) fail("invalid view_dimension \"" + vd->s + "\"", bp + ".view_dimension");
                code = *c;
            }
            sb.view_dim = code;
        }
        const Json* stj = first_defined(b.get("sample_type"), b.get("sampleType"));
        if (is_tex) {
            uint8_t code = 0;
            if (stj && !stj->is_null()) {
                if (!is_str(stj)) fail("sample_type must be a string", bp + ".sample_type");
                auto c = sample_type_code(dash_norm(stj->s));
                if (!c) fail("invalid sample_type \"" + stj->s + "\"", bp + ".sample_type");
                code = *c;
            }
            sb.sample_type = code;
        }
        const Json* msj = b.get("multisampled");
        if (msj && !is_bool(msj)) fail("multisampled must be a boolean", bp + ".multisampled");
        sb.multisampled = msj && msj->b;
        if (is_tex && sb.multisampled && sb.view_dim != 2) fail("multisampled texture must have view_dimension \"2d\"", bp + ".view_dimension");

        if (auto entry = sidecar_layout_entry(sb, visibility)) {
            max_group = std::max<int64_t>(max_group, group);
            group_entries[group].push_back(std::move(*entry));
        } else {
            layout_complete = false;
        }
    }

    rec->group_layouts.clear();
    rec->vertex_inputs.clear();
    rec->vs_outputs.clear();
    rec->ps_inputs.clear();
    rec->name.clear();
    rec->from_sidecar = true;
    if (max_group >= 0) {
        if (max_group >= static_cast<int64_t>(kMaxReflectedGroups))
            fail("bind group index " + std::to_string(max_group) + " exceeds reflection limit 64", st_path + ".bindings");
        rec->group_layouts.resize(static_cast<size_t>(max_group) + 1);
        for (auto& g : group_entries) {
            auto& v = g.second;
            std::stable_sort(v.begin(), v.end(), [](const LayoutEntryDesc& x, const LayoutEntryDesc& y) { return x.binding < y.binding; });
            rec->group_layouts[g.first] = std::move(v);
        }
    }

    const Json* vi = first_defined(rs.get("vertex_inputs"), rs.get("vertexInputs"));
    if (vi && !vi->is_null()) {
        if (!vi->is_arr()) fail("vertex_inputs must be an array", st_path + ".vertex_inputs");
        rec->vertex_inputs.reserve(vi->a.size());
        for (size_t i = 0; i < vi->a.size(); ++i)
            rec->vertex_inputs.push_back(parse_sidecar_vertex_input(vi->a[i], st_path + ".vertex_inputs[" + std::to_string(i) + "]"));
        std::stable_sort(rec->vertex_inputs.begin(), rec->vertex_inputs.end(),
                         [](const VertexInputRec& x, const VertexInputRec& y) { return x.location < y.location; });
    }
    parse_vs_outputs(first_defined(rs.get("vs_outputs"), rs.get("vsOutputs")), *stage, st_path + ".vs_outputs", &rec->vs_outputs);
    parse_ps_inputs(first_defined(rs.get("ps_inputs"), rs.get("psInputs")), *stage, st_path + ".ps_inputs", &rec->ps_inputs);
    check_vertex_input_mode(rs, st_path);

    const Json* ep = rs.get("entry_point");
    const Json* ep2 = rs.get("entryPoint");
    rec->has_explicit_entry_point = nonempty_str(ep) || nonempty_str(ep2);
    rec->entry_point = nonempty_str(ep) ? ep->s : nonempty_str(ep2) ? ep2->s
                       : *stage == "vertex" ? "vs_main" : *stage == "fragment" ? "fs_main" : "cs_main";
    const Json* nm = rs.get("name");
    if (nonempty_str(nm)) rec->name = nm->s;
    rec->hash = hash;
    rec->hash_hex = format_hash(hash);
    rec->stage = *stage;
    rec->visibility = visibility;
    rec->layout_complete = layout_complete;
}

inline std::shared_ptr<StageRecord> parse_single_sidecar_stage(
    const std::string& hash_key, uint64_t hash, const Json& rs, uint32_t version) {
    auto rec = std::make_shared<StageRecord>();
    parse_single_sidecar_stage_into(hash_key, hash, rs, version, rec.get());
    shrink_stage_record(*rec);
    return rec;
}

// ---- compact flat-arena representation for in-memory sidecars ----

inline constexpr uint32_t kCompactNoString = UINT32_MAX;
inline constexpr uint8_t kCompactFlagLayoutComplete = 1u << 2;
inline constexpr uint8_t kCompactFlagExplicitEp = 1u << 3;
inline constexpr uint8_t kCompactFlagHasVsOutputs = 1u << 4;
inline constexpr uint8_t kCompactFlagHasPsInputs = 1u << 5;

struct CompactLayoutEntry {
    uint32_t binding = 0;
    uint32_t min_binding_size = 0;  // sidecars validate min_binding_size_bytes as uint32
    uint16_t storage_format_id = 0;
    // bits 0..5: group (0..63), bits 6..8: kind (0..4), bits 9..11: subtype (0..4),
    // bits 12..14: view_dim (0..6), bit 15: multisampled (0..1)
    uint16_t packed = 0;

    static CompactLayoutEntry pack(uint32_t group, const LayoutEntryDesc& e) {
        CompactLayoutEntry out;
        out.binding = e.binding;
        out.min_binding_size = static_cast<uint32_t>(e.min_binding_size);
        out.storage_format_id = e.storage_format.raw_id();
        uint8_t sub = 0;
        switch (e.kind) {
            case LayoutEntryDesc::Kind::Buffer: sub = e.buffer_type; break;
            case LayoutEntryDesc::Kind::Sampler: sub = e.sampler_type; break;
            case LayoutEntryDesc::Kind::Texture: sub = e.sample_type; break;
            case LayoutEntryDesc::Kind::StorageTexture: sub = e.access; break;
            case LayoutEntryDesc::Kind::ExternalTexture: sub = 0; break;
        }
        out.packed = static_cast<uint16_t>((group & 0x3Fu) |
                                           ((static_cast<uint32_t>(e.kind) & 0x7u) << 6) |
                                           ((static_cast<uint32_t>(sub) & 0x7u) << 9) |
                                           ((static_cast<uint32_t>(e.view_dim) & 0x7u) << 12) |
                                           (e.multisampled ? (1u << 15) : 0u));
        return out;
    }

    uint32_t group() const { return static_cast<uint32_t>(packed & 0x3Fu); }
    LayoutEntryDesc unpack(uint32_t visibility) const {
        LayoutEntryDesc e;
        e.binding = binding;
        e.visibility = visibility;
        e.kind = static_cast<LayoutEntryDesc::Kind>((packed >> 6) & 0x7u);
        const uint8_t sub = static_cast<uint8_t>((packed >> 9) & 0x7u);
        const uint8_t vd = static_cast<uint8_t>((packed >> 12) & 0x7u);
        const bool ms = (packed & (1u << 15)) != 0;
        switch (e.kind) {
            case LayoutEntryDesc::Kind::Buffer:
                e.buffer_type = sub;
                e.min_binding_size = min_binding_size;
                break;
            case LayoutEntryDesc::Kind::Sampler:
                e.sampler_type = sub;
                break;
            case LayoutEntryDesc::Kind::Texture:
                e.sample_type = sub;
                e.view_dim = vd;
                e.multisampled = ms;
                break;
            case LayoutEntryDesc::Kind::StorageTexture:
                e.access = sub;
                e.storage_format = StorageFormatRef::from_raw_id(storage_format_id);
                e.view_dim = vd;
                break;
            case LayoutEntryDesc::Kind::ExternalTexture:
                break;
        }
        return e;
    }
};
static_assert(sizeof(CompactLayoutEntry) == 12, "CompactLayoutEntry must stay 12 bytes");

struct CompactVertexInput {
    uint32_t location = 0;
    // 0 = empty, 1..41 = builtin vertex format code, >= 42 = offset (format_ref - 42) in null-terminated string pool
    uint32_t format_ref = 0;
};
static_assert(sizeof(CompactVertexInput) == 8, "CompactVertexInput must stay 8 bytes");

struct CompactVsOutput {
    uint32_t location = 0;
    uint16_t semantic_reg = 0;
    uint16_t pad = 0;
};
static_assert(sizeof(CompactVsOutput) == 8, "CompactVsOutput must stay 8 bytes");

struct CompactPsInput {
    uint32_t location = 0;
    uint8_t semantic_reg = 0;
    uint8_t mask = 0;
    uint8_t has_mask = 0;
    uint8_t pad = 0;
};
static_assert(sizeof(CompactPsInput) == 8, "CompactPsInput must stay 8 bytes");

struct CompactStageMeta {
    uint64_t hash = 0;
    uint32_t entry_off = 0;
    uint32_t entry_count = 0;
    uint32_t vi_off = 0;
    uint32_t io_off = 0;
    uint32_t entry_point_off = kCompactNoString;
    uint32_t name_off = kCompactNoString;
    uint16_t vi_count = 0;
    uint16_t io_count = 0;
    uint8_t group_count = 0;
    uint8_t flags = 0;  // bits 0..1: stage_code (0=vs, 1=fs, 2=cs), bits 2..5: kCompactFlag*
    uint16_t pad = 0;

    uint8_t stage_code() const { return static_cast<uint8_t>(flags & 0x3u); }
    bool layout_complete() const { return (flags & kCompactFlagLayoutComplete) != 0; }
    bool has_explicit_ep() const { return (flags & kCompactFlagExplicitEp) != 0; }
    bool has_vs_outputs() const { return (flags & kCompactFlagHasVsOutputs) != 0; }
    bool has_ps_inputs() const { return (flags & kCompactFlagHasPsInputs) != 0; }
    bool has_interstage() const { return has_vs_outputs() || has_ps_inputs(); }
    bool is_interstage_only() const {
        return group_count == 0 && entry_count == 0 && vi_count == 0 &&
               name_off == kCompactNoString && !has_explicit_ep() && has_interstage();
    }
};
static_assert(sizeof(CompactStageMeta) == 40, "CompactStageMeta must stay 40 bytes");

struct CompactSidecarBatch {
    std::vector<CompactStageMeta> stages;
    std::vector<CompactLayoutEntry> entries;
    std::vector<CompactVertexInput> vertex_inputs;
    std::vector<CompactVsOutput> vs_outputs;
    std::vector<CompactPsInput> ps_inputs;
    std::string strings;  // null-terminated strings

    void clear() {
        stages.clear();
        entries.clear();
        vertex_inputs.clear();
        vs_outputs.clear();
        ps_inputs.clear();
        strings.clear();
    }

    uint32_t add_string(std::string_view s) {
        if (s.empty()) return kCompactNoString;
        const uint32_t off = static_cast<uint32_t>(strings.size());
        strings.append(s.data(), s.size());
        strings.push_back('\0');
        return off;
    }

    CompactStageMeta pack_stage(const StageRecord& rec) {
        CompactStageMeta m;
        m.hash = rec.hash;
        const uint8_t sc = stage_name_to_code(rec.stage);
        m.flags = sc;
        if (rec.layout_complete) m.flags |= kCompactFlagLayoutComplete;
        if (rec.has_explicit_entry_point) m.flags |= kCompactFlagExplicitEp;
        m.group_count = static_cast<uint8_t>(rec.group_layouts.size());

        m.entry_off = static_cast<uint32_t>(entries.size());
        for (size_t g = 0; g < rec.group_layouts.size(); ++g) {
            for (const LayoutEntryDesc& e : rec.group_layouts[g]) {
                entries.push_back(CompactLayoutEntry::pack(static_cast<uint32_t>(g), e));
            }
        }
        m.entry_count = static_cast<uint32_t>(entries.size()) - m.entry_off;

        m.vi_off = static_cast<uint32_t>(vertex_inputs.size());
        for (const VertexInputRec& v : rec.vertex_inputs) {
            CompactVertexInput cv;
            cv.location = v.location;
            if (!v.format.empty()) {
                if (const VertexFormatName* vf = vertex_format_by_name(v.format)) {
                    cv.format_ref = vf->code;
                } else {
                    cv.format_ref = 42u + add_string(v.format);
                }
            }
            vertex_inputs.push_back(cv);
        }
        m.vi_count = static_cast<uint16_t>(vertex_inputs.size() - m.vi_off);

        if (!rec.vs_outputs.empty()) {
            m.flags |= kCompactFlagHasVsOutputs;
            m.io_off = static_cast<uint32_t>(vs_outputs.size());
            for (const VsOutputRef& o : rec.vs_outputs) {
                vs_outputs.push_back(CompactVsOutput{o.location, static_cast<uint16_t>(o.semantic_reg), 0});
            }
            m.io_count = static_cast<uint16_t>(vs_outputs.size() - m.io_off);
        } else if (!rec.ps_inputs.empty()) {
            m.flags |= kCompactFlagHasPsInputs;
            m.io_off = static_cast<uint32_t>(ps_inputs.size());
            for (const PsInputRef& in : rec.ps_inputs) {
                ps_inputs.push_back(CompactPsInput{
                    in.location, static_cast<uint8_t>(in.semantic_reg),
                    static_cast<uint8_t>(in.mask), static_cast<uint8_t>(in.has_mask ? 1u : 0u), 0});
            }
            m.io_count = static_cast<uint16_t>(ps_inputs.size() - m.io_off);
        }

        if (rec.entry_point != stage_code_default_entry(sc)) {
            m.entry_point_off = add_string(rec.entry_point);
        }
        if (!rec.name.empty()) {
            m.name_off = add_string(rec.name);
        }
        return m;
    }
};

enum class StreamSidecarOutcome : uint8_t {
    ParsedSidecar,
    FallbackToManifest,
};

inline void stream_sidecar_stages_object_compact(
    JsonParser& parser, int obj_depth, uint32_t version,
    CompactSidecarBatch* batch, std::string* first_semantic_err) {
    struct SeenStageKey {
        size_t key_off = 0;
        size_t key_len = 0;
        size_t record_idx = 0;
    };
    std::string key_arena;
    std::unordered_map<uint64_t, SeenStageKey> seen_by_hash;
    batch->clear();
    first_semantic_err->clear();

    StageRecord scratch;
    parser.stream_object(obj_depth, [&](const std::string& hash_key) -> bool {
        if (!first_semantic_err->empty()) {
            // A semantic validation error was already recorded; finish validating JSON syntax
            // of the remaining entries without allocating per-stage DOMs or StageRecords.
            parser.skip(obj_depth + 1);
            return true;
        }
        Json rs;
        parser.parse_value(&rs, obj_depth + 1);
        try {
            const std::string st_path = "stages[\"" + hash_key + "\"]";
            const auto hash = parse_hash_string(hash_key);
            if (!hash) fail("invalid 64-bit hex hash \"" + hash_key + "\"", st_path);
            auto it = seen_by_hash.find(*hash);
            if (it != seen_by_hash.end()) {
                const bool exact_dup_key =
                    it->second.key_len == hash_key.size() &&
                    key_arena.compare(it->second.key_off, it->second.key_len, hash_key) == 0;
                if (!exact_dup_key) {
                    fail("duplicate stage hash " + format_hash(*hash), st_path);
                }
                // Exact duplicate JSON object key: last value wins (matches JSON.parse / DOM).
                parse_single_sidecar_stage_into(hash_key, *hash, rs, version, &scratch);
                batch->stages[it->second.record_idx] = batch->pack_stage(scratch);
            } else {
                parse_single_sidecar_stage_into(hash_key, *hash, rs, version, &scratch);
                CompactStageMeta meta = batch->pack_stage(scratch);
                const size_t key_off = key_arena.size();
                key_arena.append(hash_key);
                seen_by_hash.emplace(*hash, SeenStageKey{key_off, hash_key.size(), batch->stages.size()});
                batch->stages.push_back(meta);
            }
        } catch (const ReflectError& e) {
            *first_semantic_err = e.what();
            batch->clear();
        }
        return true;
    });
}

// Stream-parse a `playgta6-stage-reflection` sidecar one stage at a time into a flat compact arena
// so multi-100MB sidecars neither materialize a full-document `Json` DOM tree nor allocate tens of
// thousands of heap `StageRecord`s. Returns `FallbackToManifest` when the document is not a sidecar
// (non-object root, `schema_version` present, or `schema` differs); throws `ReflectError` on
// malformed JSON or sidecar validation errors.
inline StreamSidecarOutcome try_stream_stage_reflection_sidecar_compact(
    std::string_view json_text, CompactSidecarBatch* out) {
    JsonParser p(json_text);
    p.consume_ws();
    if (p.eof() || p.peek() != '{') return StreamSidecarOutcome::FallbackToManifest;

    bool has_schema = false;
    Json schema_val;
    bool has_version = false;
    Json version_val;
    bool has_schema_version = false;

    bool has_stages = false;
    bool stages_is_obj = false;
    bool stages_streamed_inline = false;
    bool need_restream_stages = false;
    size_t stages_start = 0;
    size_t stages_end = 0;
    uint32_t streamed_version = 0;
    std::string inline_stage_error;
    CompactSidecarBatch staged;

    const bool finished_root = p.stream_object(0, [&](const std::string& key) -> bool {
        if (key == "schema_version") {
            has_schema_version = true;
            return false;  // Layout manifest: abort early so `parse_reflection_manifest` handles it.
        }
        if (key == "schema") {
            schema_val = Json{};
            p.parse_value(&schema_val, 1);
            has_schema = true;
            return true;
        }
        if (key == "version") {
            version_val = Json{};
            p.parse_value(&version_val, 1);
            has_version = true;
            if (stages_streamed_inline) {
                const bool ver_ok = is_js_int(&version_val) && version_val.n >= kStageReflectionMinVersion &&
                                    version_val.n <= kStageReflectionMaxVersion;
                if (!ver_ok || static_cast<uint32_t>(version_val.n) != streamed_version) {
                    need_restream_stages = true;
                    staged.clear();
                    inline_stage_error.clear();
                }
            }
            return true;
        }
        if (key == "stages") {
            has_stages = true;
            stages_start = p.pos();
            stages_streamed_inline = false;
            need_restream_stages = false;
            staged.clear();
            inline_stage_error.clear();

            const bool is_obj = !p.eof() && p.peek() == '{';
            stages_is_obj = is_obj;
            const bool schema_ready = has_schema && is_str(&schema_val) && schema_val.s == "playgta6-stage-reflection";
            const bool ver_ready = has_version && is_js_int(&version_val) &&
                                   version_val.n >= kStageReflectionMinVersion &&
                                   version_val.n <= kStageReflectionMaxVersion;
            if (is_obj && schema_ready && ver_ready) {
                streamed_version = static_cast<uint32_t>(version_val.n);
                stream_sidecar_stages_object_compact(p, 1, streamed_version, &staged, &inline_stage_error);
                stages_end = p.pos();
                stages_streamed_inline = true;
            } else {
                p.skip(1);
                stages_end = p.pos();
            }
            return true;
        }
        p.skip(1);
        return true;
    });

    if (!finished_root || has_schema_version) {
        return StreamSidecarOutcome::FallbackToManifest;
    }
    p.expect_eof();

    if (!(has_schema && is_str(&schema_val) && schema_val.s == "playgta6-stage-reflection")) {
        return StreamSidecarOutcome::FallbackToManifest;
    }
    if (!has_version || !is_js_int(&version_val) || version_val.n < kStageReflectionMinVersion ||
        version_val.n > kStageReflectionMaxVersion) {
        fail("unsupported stage reflection version (expected 1..3)", "version");
    }
    const uint32_t version = static_cast<uint32_t>(version_val.n);
    if (!has_stages || !stages_is_obj) {
        fail("stages must be an object", "stages");
    }
    if (!stages_streamed_inline || need_restream_stages) {
        JsonParser stages_parser(json_text.substr(stages_start, stages_end - stages_start));
        stream_sidecar_stages_object_compact(stages_parser, 1, version, &staged, &inline_stage_error);
        stages_parser.expect_eof();
    }
    if (!inline_stage_error.empty()) {
        throw ReflectError(inline_stage_error);
    }
    *out = std::move(staged);
    return StreamSidecarOutcome::ParsedSidecar;
}

// ---- streaming file-backed sidecar indexer (lazy on-demand stage parsing) ----

inline bool seek_file_u64(FILE* fp, uint64_t offset) {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<long long>(offset), SEEK_SET) == 0;
#else
    return std::fseek(fp, static_cast<long>(offset), SEEK_SET) == 0;
#endif
}

struct LazyIndexedStage {
    uint64_t hash = 0;
    uint64_t file_offset = 0;
    uint32_t byte_len = 0;
    uint8_t stage_code = 0;
    bool has_interstage = false;
    bool interstage_only = false;
    std::string name;  // non-empty only for named sidecar stages (rare)
};

struct LazyFileIndexBatch {
    uint32_t version = 0;
    std::vector<LazyIndexedStage> entries;

    void clear() { entries.clear(); }
};

class FileJsonScanner {
public:
    explicit FileJsonScanner(FILE* fp, size_t chunk_bytes = 65536) : fp_(fp), buf_(chunk_bytes) {}

    uint64_t pos() const { return buf_file_off_ + static_cast<uint64_t>(buf_pos_); }
    bool eof() { return peek() < 0; }
    int peek() {
        if (buf_pos_ >= buf_len_ && !fill()) return -1;
        return static_cast<unsigned char>(buf_[buf_pos_]);
    }
    void consume_ws() { skip_ws(); }
    void expect_eof() {
        skip_ws();
        if (!eof()) err("unexpected trailing characters");
    }

    template <class Fn>
    bool stream_object(int depth, Fn&& on_member) {
        if (depth > 256) err("nesting too deep");
        if (peek() != '{') err("expected '{'");
        (void)get();
        skip_ws();
        if (peek() == '}') {
            (void)get();
            return true;
        }
        std::string key;
        for (;;) {
            skip_ws();
            if (peek() != '"') err("expected a key");
            key.clear();
            read_string(&key);
            skip_ws();
            if (peek() != ':') err("expected ':'");
            (void)get();
            skip_ws();
            if (!on_member(key)) return false;
            skip_ws();
            const int c = peek();
            if (c == ',') {
                (void)get();
                continue;
            }
            if (c == '}') {
                (void)get();
                return true;
            }
            err("expected ',' or '}'");
        }
    }

    void read_scalar_or_skip(Json* out, int depth) {
        if (depth > 256) err("nesting too deep");
        const int c = peek();
        if (c < 0) err("unexpected end");
        if (c == '"') {
            out->t = Json::T::Str;
            out->s.clear();
            read_string(&out->s);
        } else if (c == 't') {
            expect_lit("true");
            out->t = Json::T::Bool;
            out->b = true;
        } else if (c == 'f') {
            expect_lit("false");
            out->t = Json::T::Bool;
            out->b = false;
        } else if (c == 'n') {
            expect_lit("null");
            out->t = Json::T::Null;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            std::string tok;
            read_number_token(&tok);
            out->t = Json::T::Num;
            out->n = std::strtod(tok.c_str(), nullptr);
        } else if (c == '{' || c == '[') {
            skip_value(depth);
            out->t = (c == '{') ? Json::T::Obj : Json::T::Arr;
        } else {
            err("bad value");
        }
    }

    void skip(int depth) { skip_value(depth); }

    struct StageScanHints {
        bool is_object = false;
        bool stage_valid = false;
        uint8_t stage_code = 0;
        bool has_bindings_arr = false;
        bool bindings_nonempty = false;
        bool has_vi_snake = false, vi_snake_nonempty = false;
        bool has_vi_camel = false, vi_camel_nonempty = false;
        bool has_vs_out_snake = false, vs_out_snake_nonempty = false, vs_out_snake_bad = false;
        bool has_vs_out_camel = false, vs_out_camel_nonempty = false, vs_out_camel_bad = false;
        bool has_ps_in_snake = false, ps_in_snake_nonempty = false, ps_in_snake_bad = false;
        bool has_ps_in_camel = false, ps_in_camel_nonempty = false, ps_in_camel_bad = false;
        bool ep_snake_nonempty = false;
        bool ep_camel_nonempty = false;
        std::string name;

        bool vi_nonempty() const { return has_vi_snake ? vi_snake_nonempty : vi_camel_nonempty; }
        bool vs_out_nonempty() const { return has_vs_out_snake ? vs_out_snake_nonempty : vs_out_camel_nonempty; }
        bool vs_out_bad() const { return has_vs_out_snake ? vs_out_snake_bad : vs_out_camel_bad; }
        bool ps_in_nonempty() const { return has_ps_in_snake ? ps_in_snake_nonempty : ps_in_camel_nonempty; }
        bool ps_in_bad() const { return has_ps_in_snake ? ps_in_snake_bad : ps_in_camel_bad; }
        bool has_explicit_ep() const { return ep_snake_nonempty || ep_camel_nonempty; }
    };

    void scan_stage_value(int depth, StageScanHints* h) {
        *h = StageScanHints{};
        if (peek() != '{') {
            skip_value(depth);
            return;
        }
        h->is_object = true;
        std::string tmp;
        auto scan_opt_array = [&](int d, bool* seen, bool* nonempty, bool* bad_type) {
            *seen = true;
            *nonempty = false;
            *bad_type = false;
            const int c = peek();
            if (c == '[') {
                *nonempty = scan_array_nonempty(d);
            } else if (c == 'n') {
                expect_lit("null");
            } else {
                *bad_type = true;
                skip_value(d);
            }
        };
        stream_object(depth, [&](const std::string& k) -> bool {
            if (k == "stage") {
                if (peek() == '"') {
                    tmp.clear();
                    read_string(&tmp);
                    const std::string l = js_lower(js_trim(tmp));
                    if (l == "vertex") {
                        h->stage_valid = true;
                        h->stage_code = 0;
                    } else if (l == "fragment" || l == "pixel") {
                        h->stage_valid = true;
                        h->stage_code = 1;
                    } else if (l == "compute") {
                        h->stage_valid = true;
                        h->stage_code = 2;
                    } else {
                        h->stage_valid = false;
                    }
                } else {
                    h->stage_valid = false;
                    skip_value(depth + 1);
                }
            } else if (k == "bindings") {
                if (peek() == '[') {
                    h->has_bindings_arr = true;
                    h->bindings_nonempty = scan_array_nonempty(depth + 1);
                } else {
                    h->has_bindings_arr = false;
                    h->bindings_nonempty = false;
                    skip_value(depth + 1);
                }
            } else if (k == "name") {
                h->name.clear();
                if (peek() == '"') {
                    read_string(&h->name);
                } else {
                    skip_value(depth + 1);
                }
            } else if (k == "entry_point") {
                if (peek() == '"') {
                    tmp.clear();
                    read_string(&tmp);
                    h->ep_snake_nonempty = !tmp.empty();
                } else {
                    h->ep_snake_nonempty = false;
                    skip_value(depth + 1);
                }
            } else if (k == "entryPoint") {
                if (peek() == '"') {
                    tmp.clear();
                    read_string(&tmp);
                    h->ep_camel_nonempty = !tmp.empty();
                } else {
                    h->ep_camel_nonempty = false;
                    skip_value(depth + 1);
                }
            } else if (k == "vertex_inputs") {
                bool dummy_bad = false;
                scan_opt_array(depth + 1, &h->has_vi_snake, &h->vi_snake_nonempty, &dummy_bad);
            } else if (k == "vertexInputs") {
                bool dummy_bad = false;
                scan_opt_array(depth + 1, &h->has_vi_camel, &h->vi_camel_nonempty, &dummy_bad);
            } else if (k == "vs_outputs") {
                scan_opt_array(depth + 1, &h->has_vs_out_snake, &h->vs_out_snake_nonempty, &h->vs_out_snake_bad);
            } else if (k == "vsOutputs") {
                scan_opt_array(depth + 1, &h->has_vs_out_camel, &h->vs_out_camel_nonempty, &h->vs_out_camel_bad);
            } else if (k == "ps_inputs") {
                scan_opt_array(depth + 1, &h->has_ps_in_snake, &h->ps_in_snake_nonempty, &h->ps_in_snake_bad);
            } else if (k == "psInputs") {
                scan_opt_array(depth + 1, &h->has_ps_in_camel, &h->ps_in_camel_nonempty, &h->ps_in_camel_bad);
            } else {
                skip_value(depth + 1);
            }
            return true;
        });
    }

private:
    FILE* fp_ = nullptr;
    uint64_t buf_file_off_ = 0;
    size_t buf_pos_ = 0;
    size_t buf_len_ = 0;
    std::vector<char> buf_;

    bool fill() {
        buf_file_off_ += static_cast<uint64_t>(buf_len_);
        buf_pos_ = 0;
        buf_len_ = std::fread(buf_.data(), 1, buf_.size(), fp_);
        return buf_len_ > 0;
    }
    int get() {
        if (buf_pos_ >= buf_len_ && !fill()) return -1;
        return static_cast<unsigned char>(buf_[buf_pos_++]);
    }
    [[noreturn]] void err(const char* m) const {
        fail(std::string("malformed JSON: ") + m + " at offset " + std::to_string(pos()));
    }
    void skip_ws() {
        for (;;) {
            while (buf_pos_ < buf_len_) {
                const char c = buf_[buf_pos_];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++buf_pos_;
                else return;
            }
            if (!fill()) return;
        }
    }
    void expect_lit(const char* w) {
        for (; *w; ++w) {
            if (get() != static_cast<unsigned char>(*w)) err("bad literal");
        }
    }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) {
            o += static_cast<char>(cp);
        } else if (cp < 0x800) {
            o += static_cast<char>(0xC0 | (cp >> 6));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            o += static_cast<char>(0xE0 | (cp >> 12));
            o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            o += static_cast<char>(0xF0 | (cp >> 18));
            o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            o += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const int c = get();
            if (c < 0) err("bad unicode escape");
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else err("bad unicode escape");
        }
        return v;
    }
    void read_string(std::string* out) {
        if (get() != '"') err("expected '\"'");
        for (;;) {
            const int c = get();
            if (c < 0) err("unterminated string");
            if (c == '"') return;
            if (c < 0x20) err("control character in string");
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            const int e = get();
            if (e < 0) err("unterminated escape");
            switch (e) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && peek() == '\\') {
                        // Look ahead for a low surrogate `\uXXXX`.
                        (void)get();  // consume '\\'
                        const int next_e = get();
                        if (next_e < 0) err("unterminated escape");
                        if (next_e == 'u') {
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00 && lo < 0xE000) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                put_utf8(*out, cp);
                            } else {
                                put_utf8(*out, cp);
                                put_utf8(*out, lo);
                            }
                        } else {
                            put_utf8(*out, cp);
                            switch (next_e) {
                                case '"': out->push_back('"'); break;
                                case '\\': out->push_back('\\'); break;
                                case '/': out->push_back('/'); break;
                                case 'b': out->push_back('\b'); break;
                                case 'f': out->push_back('\f'); break;
                                case 'n': out->push_back('\n'); break;
                                case 'r': out->push_back('\r'); break;
                                case 't': out->push_back('\t'); break;
                                default: err("bad escape");
                            }
                        }
                    } else {
                        put_utf8(*out, cp);
                    }
                    break;
                }
                default: err("bad escape");
            }
        }
    }
    void skip_string() {
        if (get() != '"') err("expected '\"'");
        for (;;) {
            // Fast scan inside current buffer for unescaped ASCII chars.
            while (buf_pos_ < buf_len_) {
                const unsigned char ch = static_cast<unsigned char>(buf_[buf_pos_++]);
                if (ch == '"') return;
                if (ch < 0x20) err("control character in string");
                if (ch == '\\') {
                    const int e = get();
                    if (e < 0) err("unterminated escape");
                    switch (e) {
                        case '"': case '\\': case '/': case 'b':
                        case 'f': case 'n': case 'r': case 't':
                            break;
                        case 'u':
                            (void)hex4();
                            break;
                        default:
                            err("bad escape");
                    }
                }
            }
            if (!fill()) err("unterminated string");
        }
    }
    void read_number_token(std::string* tok) {
        auto take = [&]() {
            const int c = get();
            if (tok) tok->push_back(static_cast<char>(c));
        };
        if (peek() == '-') take();
        const int first = peek();
        if (first < 0) err("bad number");
        if (first == '0') {
            take();
        } else if (first >= '1' && first <= '9') {
            while (peek() >= '0' && peek() <= '9') take();
        } else {
            err("bad number");
        }
        if (peek() == '.') {
            take();
            if (peek() < '0' || peek() > '9') err("bad number");
            while (peek() >= '0' && peek() <= '9') take();
        }
        if (peek() == 'e' || peek() == 'E') {
            take();
            if (peek() == '+' || peek() == '-') take();
            if (peek() < '0' || peek() > '9') err("bad number");
            while (peek() >= '0' && peek() <= '9') take();
        }
    }
    bool scan_array_nonempty(int depth) {
        if (depth > 256) err("nesting too deep");
        if (get() != '[') err("expected '['");
        skip_ws();
        if (peek() == ']') {
            (void)get();
            return false;
        }
        for (;;) {
            skip_ws();
            skip_value(depth + 1);
            skip_ws();
            const int c = peek();
            if (c == ',') {
                (void)get();
                continue;
            }
            if (c == ']') {
                (void)get();
                return true;
            }
            err("expected ',' or ']'");
        }
    }
    void skip_value(int depth) {
        if (depth > 256) err("nesting too deep");
        const int c = peek();
        if (c < 0) err("unexpected end");
        if (c == '{') {
            (void)get();
            skip_ws();
            if (peek() == '}') {
                (void)get();
                return;
            }
            for (;;) {
                skip_ws();
                if (peek() != '"') err("expected a key");
                skip_string();
                skip_ws();
                if (peek() != ':') err("expected ':'");
                (void)get();
                skip_ws();
                skip_value(depth + 1);
                skip_ws();
                const int n = peek();
                if (n == ',') {
                    (void)get();
                    continue;
                }
                if (n == '}') {
                    (void)get();
                    return;
                }
                err("expected ',' or '}'");
            }
        } else if (c == '[') {
            (void)scan_array_nonempty(depth);
        } else if (c == '"') {
            skip_string();
        } else if (c == 't') {
            expect_lit("true");
        } else if (c == 'f') {
            expect_lit("false");
        } else if (c == 'n') {
            expect_lit("null");
        } else {
            read_number_token(nullptr);
        }
    }
};

// Stream-scan a `playgta6-stage-reflection` sidecar directly from disk without loading the file
// into RAM or constructing `StageRecord`s. Records only `(hash -> file_offset, byte_len, hints)`
// so stages are parsed on demand on first lookup.
inline StreamSidecarOutcome try_index_sidecar_file(FILE* fp, LazyFileIndexBatch* out) {
    FileJsonScanner sc(fp);
    sc.consume_ws();
    if (sc.eof() || sc.peek() != '{') return StreamSidecarOutcome::FallbackToManifest;

    bool has_schema = false;
    Json schema_val;
    bool has_version = false;
    Json version_val;
    bool has_schema_version = false;
    bool has_stages = false;
    bool stages_is_obj = false;
    std::string first_semantic_err;
    LazyFileIndexBatch batch;

    const bool finished_root = sc.stream_object(0, [&](const std::string& key) -> bool {
        if (key == "schema_version") {
            has_schema_version = true;
            return false;
        }
        if (key == "schema") {
            schema_val = Json{};
            sc.read_scalar_or_skip(&schema_val, 1);
            has_schema = true;
            return true;
        }
        if (key == "version") {
            version_val = Json{};
            sc.read_scalar_or_skip(&version_val, 1);
            has_version = true;
            return true;
        }
        if (key == "stages") {
            has_stages = true;
            batch.clear();
            first_semantic_err.clear();
            stages_is_obj = (sc.peek() == '{');
            if (!stages_is_obj) {
                sc.skip(1);
                return true;
            }
            struct SeenKey {
                size_t key_off = 0;
                size_t key_len = 0;
                size_t entry_idx = 0;
            };
            std::string key_arena;
            std::unordered_map<uint64_t, SeenKey> seen_by_hash;
            sc.stream_object(1, [&](const std::string& hash_key) -> bool {
                if (!first_semantic_err.empty()) {
                    sc.skip(2);
                    return true;
                }
                const uint64_t val_start = sc.pos();
                FileJsonScanner::StageScanHints hints;
                sc.scan_stage_value(2, &hints);
                const uint64_t val_end = sc.pos();
                try {
                    const std::string st_path = "stages[\"" + hash_key + "\"]";
                    const auto hash = parse_hash_string(hash_key);
                    if (!hash) fail("invalid 64-bit hex hash \"" + hash_key + "\"", st_path);
                    if (!hints.is_object) fail("stage record must be an object", st_path);
                    if (!hints.stage_valid)
                        fail("unsupported shader stage (expected \"vertex\", \"fragment\", \"pixel\", or \"compute\")", st_path + ".stage");
                    if (!hints.has_bindings_arr) fail("bindings must be an array", st_path + ".bindings");
                    if (hints.vs_out_bad()) fail("vs_outputs must be an array", st_path + ".vs_outputs");
                    if (hints.ps_in_bad()) fail("ps_inputs must be an array", st_path + ".ps_inputs");
                    if (hints.vs_out_nonempty() && hints.stage_code != 0)
                        fail("vs_outputs is only valid on vertex stages", st_path + ".vs_outputs");
                    if (hints.ps_in_nonempty() && hints.stage_code != 1)
                        fail("ps_inputs is only valid on fragment stages", st_path + ".ps_inputs");
                    const uint64_t len = val_end - val_start;
                    if (len > UINT32_MAX) fail("stage record exceeds 4 GiB", st_path);

                    LazyIndexedStage entry;
                    entry.hash = *hash;
                    entry.file_offset = val_start;
                    entry.byte_len = static_cast<uint32_t>(len);
                    entry.stage_code = hints.stage_code;
                    entry.has_interstage = hints.vs_out_nonempty() || hints.ps_in_nonempty();
                    entry.interstage_only = !hints.bindings_nonempty && !hints.vi_nonempty() &&
                                            hints.name.empty() && !hints.has_explicit_ep() &&
                                            entry.has_interstage;
                    entry.name = std::move(hints.name);

                    auto it = seen_by_hash.find(*hash);
                    if (it != seen_by_hash.end()) {
                        const bool exact_dup = it->second.key_len == hash_key.size() &&
                                               key_arena.compare(it->second.key_off, it->second.key_len, hash_key) == 0;
                        if (!exact_dup) fail("duplicate stage hash " + format_hash(*hash), st_path);
                        batch.entries[it->second.entry_idx] = std::move(entry);
                    } else {
                        const size_t key_off = key_arena.size();
                        key_arena.append(hash_key);
                        seen_by_hash.emplace(*hash, SeenKey{key_off, hash_key.size(), batch.entries.size()});
                        batch.entries.push_back(std::move(entry));
                    }
                } catch (const ReflectError& e) {
                    first_semantic_err = e.what();
                    batch.clear();
                }
                return true;
            });
            return true;
        }
        sc.skip(1);
        return true;
    });

    if (!finished_root || has_schema_version) {
        return StreamSidecarOutcome::FallbackToManifest;
    }
    sc.expect_eof();

    if (!(has_schema && is_str(&schema_val) && schema_val.s == "playgta6-stage-reflection")) {
        return StreamSidecarOutcome::FallbackToManifest;
    }
    if (!has_version || !is_js_int(&version_val) || version_val.n < kStageReflectionMinVersion ||
        version_val.n > kStageReflectionMaxVersion) {
        fail("unsupported stage reflection version (expected 1..3)", "version");
    }
    if (!has_stages || !stages_is_obj) {
        fail("stages must be an object", "stages");
    }
    if (!first_semantic_err.empty()) {
        throw ReflectError(first_semantic_err);
    }
    batch.version = static_cast<uint32_t>(version_val.n);
    *out = std::move(batch);
    return StreamSidecarOutcome::ParsedSidecar;
}

}  // namespace detail

inline std::vector<std::shared_ptr<StageRecord>> parse_stage_reflection_sidecar(const Json& raw) {
    using namespace detail;
    if (!raw.is_obj()) fail("stage reflection sidecar root must be a JSON object");
    const Json* schema = raw.get("schema");
    if (!is_str(schema) || schema->s != "playgta6-stage-reflection") fail("unsupported stage reflection schema", "schema");
    const Json* ver = raw.get("version");
    if (!is_js_int(ver) || ver->n < kStageReflectionMinVersion || ver->n > kStageReflectionMaxVersion)
        fail("unsupported stage reflection version (expected 1..3)", "version");
    const uint32_t version = static_cast<uint32_t>(ver->n);
    const Json* stages_j = raw.get("stages");
    if (!stages_j || !stages_j->is_obj()) fail("stages must be an object", "stages");

    std::vector<std::shared_ptr<StageRecord>> out;
    out.reserve(stages_j->o.size());
    std::set<uint64_t> seen_hashes;
    for (const auto& kv : stages_j->o) {
        const std::string st_path = "stages[\"" + kv.first + "\"]";
        const auto hash = parse_hash_string(kv.first);
        if (!hash) fail("invalid 64-bit hex hash \"" + kv.first + "\"", st_path);
        if (!seen_hashes.insert(*hash).second) fail("duplicate stage hash " + format_hash(*hash), st_path);
        out.push_back(parse_single_sidecar_stage(kv.first, *hash, kv.second, version));
    }
    return out;
}

// ---- S6 layout manifest (`layout-manifest.json`, schema_version 1) ----

struct ManifestTables {
    std::unordered_map<std::string, std::vector<LayoutEntryDesc>> bind_group_layouts;  // id hex -> entries sorted by binding
    std::unordered_map<std::string, std::vector<std::string>> pipeline_layouts;        // id hex -> bind group layout id hexes
    std::vector<std::shared_ptr<StageRecord>> shaders;
    size_t pipelines = 0;
};

namespace detail {

inline void parse_binding_record(const Json& raw, const std::string& path) {
    if (!raw.is_obj()) fail("binding record must be an object", path);
    if (!is_u32_int(raw.get("group"))) fail("invalid group", path + ".group");
    if (!is_u32_int(raw.get("binding"))) fail("invalid binding", path + ".binding");
    const Json* name = raw.get("name");
    if (name && !name->is_null() && !is_str(name)) fail("name must be a string or null", path + ".name");
    const Json* res = raw.get("resource");
    static const char* kRes[6] = {"buffer", "sampler", "texture", "storageTexture", "externalTexture", "accelerationStructure"};
    bool ok = false;
    if (is_str(res))
        for (const char* r : kRes)
            if (res->s == r) ok = true;
    if (!ok) fail("invalid resource kind", path + ".resource");
    const Json* inl = raw.get("in_layout");
    if (inl && !is_bool(inl)) fail("in_layout must be a boolean", path + ".in_layout");
    const Json* reg = raw.get("register");
    if (reg && !reg->is_null()) {
        if (!reg->is_obj()) fail("register must be an object or null", path + ".register");
        const Json* cl = reg->get("class");
        if (!is_str(cl) || !(cl->s == "b" || cl->s == "t" || cl->s == "u" || cl->s == "s")) fail("invalid register class", path + ".register.class");
        if (!is_u32_int(reg->get("index")) || !is_u32_int(reg->get("space"))) fail("register index and space must be non-negative integers", path + ".register");
    }
    const Json* sp = raw.get("spirv");
    if (sp && !sp->is_null()) {
        if (!sp->is_obj()) fail("spirv must be an object or null", path + ".spirv");
        if (!is_u32_int(sp->get("set")) || !is_u32_int(sp->get("binding"))) fail("spirv set and binding must be non-negative integers", path + ".spirv");
    }
    const Json* rc = raw.get("root_constants");
    if (rc && !is_bool(rc)) fail("root_constants must be a boolean", path + ".root_constants");
    const Json* ba = raw.get("binding_array");
    if (ba && !ba->is_null()) {
        if (!ba->is_obj()) fail("binding_array must be an object or null", path + ".binding_array");
        const Json* c = ba->get("count");
        // `count !== null && !isNonNegativeInt(count)`: an absent count (undefined) is rejected too.
        if (!(c && c->is_null()) && !is_u32_int(c)) fail("binding_array.count must be a non-negative integer or null", path + ".binding_array.count");
    }
    const Json* src = raw.get("source");
    if (src && !src->is_null()) parse_binding_source(*src, path + ".source", kStageReflectionMaxVersion, std::string());
    const Json* mbs = first_defined(raw.get("min_binding_size_bytes"), raw.get("minBindingSizeBytes"));
    if (mbs && !mbs->is_null() && !is_u32_int(mbs)) fail("min_binding_size_bytes must be a non-negative uint32 safe integer", path + ".min_binding_size_bytes");
    const Json* sf = first_defined(raw.get("storage_format"), raw.get("storageFormat"));
    if (sf && !sf->is_null() && (!is_str(sf) || sf->s.empty()) && !is_u32_int(sf))
        fail("storage_format must be a non-empty string or non-negative integer", path + ".storage_format");
}

inline void parse_limit_violation(const Json& raw, const std::string& path) {
    if (!raw.is_obj()) fail("limit_violation item must be an object", path);
    if (!nonempty_str(raw.get("limit"))) fail("limit must be a non-empty string", path + ".limit");
    const Json* st = raw.get("stage");
    if (st && !st->is_null() && !normalize_stage_name(st, false)) fail("unsupported shader stage", path + ".stage");
    const Json* c = raw.get("count");
    if (!is_js_int(c) || c->n < 0) fail("count must be a non-negative integer", path + ".count");
    const Json* m = raw.get("max");
    if (!is_js_int(m) || m->n < 0) fail("max must be a non-negative integer", path + ".max");
}

inline void parse_array_with(const Json* arr, const char* what, const std::string& path, void (*fn)(const Json&, const std::string&)) {
    if (!arr) return;
    if (!arr->is_arr()) fail(std::string(what) + " must be an array", path);
    for (size_t i = 0; i < arr->a.size(); ++i) fn(arr->a[i], path + "[" + std::to_string(i) + "]");
}

inline void check_fragment_output(const Json& raw, const std::string& path) {
    if (!raw.is_obj()) fail("fragment_output must be an object", path);
    if (!is_u32_int(raw.get("location"))) fail("invalid location", path + ".location");
    if (!nonempty_str(raw.get("type"))) fail("type must be a non-empty string", path + ".type");
}
inline void check_lowering_need(const Json& raw, const std::string& path) {
    if (!raw.is_obj()) fail("requires_lowering item must be an object", path);
    if (!nonempty_str(raw.get("kind"))) fail("kind must be a non-empty string", path + ".kind");
    const Json* g = raw.get("group");
    if (g && !g->is_null() && !is_u32_int(g)) fail("group must be a non-negative integer or null", path + ".group");
    const Json* bd = raw.get("binding");
    if (bd && !bd->is_null() && !is_u32_int(bd)) fail("binding must be a non-negative integer or null", path + ".binding");
    if (!is_str(raw.get("detail"))) fail("detail must be a string", path + ".detail");
}

}  // namespace detail

inline ManifestTables parse_reflection_manifest(const Json& raw) {
    using namespace detail;
    ManifestTables out;
    if (!raw.is_obj()) fail("manifest root must be a JSON object");
    const Json* sv = raw.get("schema_version");
    if (!sv || sv->t != Json::T::Num || sv->n != kManifestSchemaVersion) fail("unsupported schema_version (expected 1)", "schema_version");

    // register_convention
    if (const Json* rc = raw.get("register_convention"); rc && !rc->is_null()) {
        if (!rc->is_obj()) fail("register_convention must be an object", "register_convention");
        const Json* src = rc->get("source");
        if (src && !nonempty_str(src)) fail("source must be a non-empty string", "register_convention.source");
        const Json* sh = rc->get("shifts");
        if (sh && !sh->is_obj()) fail("shifts must be an object", "register_convention.shifts");
        if (sh)
            for (const char* k : {"b", "t", "u", "s"})
                if (const Json* v = sh->get(k); v && !is_u32_int(v)) fail("shift must be a non-negative uint32 integer", std::string("register_convention.shifts.") + k);
    }

    std::set<uint64_t> seen_bgl;
    if (const Json* t = raw.get("bind_group_layouts")) {
        if (!t->is_obj()) fail("bind_group_layouts must be an object", "bind_group_layouts");
        for (const auto& kv : t->o) {
            const std::string bp = "bind_group_layouts[\"" + kv.first + "\"]";
            const auto id = parse_hash_string(kv.first);
            if (!id) fail("invalid 64-bit hex hash \"" + kv.first + "\"", bp);
            if (!seen_bgl.insert(*id).second) fail("duplicate bind group layout id " + format_hash(*id), bp);
            const Json* ents = kv.second.get("entries");
            if (!kv.second.is_obj() || !ents || !ents->is_arr()) fail("bind group layout must be an object with an \"entries\" array", bp);
            std::set<uint32_t> seen_bind;
            std::vector<LayoutEntryDesc> entries;
            for (size_t i = 0; i < ents->a.size(); ++i) {
                const std::string ep = bp + ".entries[" + std::to_string(i) + "]";
                LayoutEntryDesc e = normalize_layout_entry(ents->a[i], ep, std::nullopt);
                if (!seen_bind.insert(e.binding).second) fail("duplicate binding index " + std::to_string(e.binding), ep);
                entries.push_back(std::move(e));
            }
            std::stable_sort(entries.begin(), entries.end(), [](const LayoutEntryDesc& x, const LayoutEntryDesc& y) { return x.binding < y.binding; });
            out.bind_group_layouts[format_hash(*id)] = std::move(entries);
        }
    }

    std::set<uint64_t> seen_pl;
    const Json* pls = raw.get("pipeline_layouts");
    if (pls) {
        if (!pls->is_obj()) fail("pipeline_layouts must be an object", "pipeline_layouts");
        for (const auto& kv : pls->o) {
            const std::string pp = "pipeline_layouts[\"" + kv.first + "\"]";
            const auto id = parse_hash_string(kv.first);
            if (!id) fail("invalid 64-bit hex hash \"" + kv.first + "\"", pp);
            if (!seen_pl.insert(*id).second) fail("duplicate pipeline layout id " + format_hash(*id), pp);
            const Json* bgls = kv.second.get("bindGroupLayouts");
            if (!kv.second.is_obj() || !bgls || !bgls->is_arr()) fail("pipeline layout must be an object with a \"bindGroupLayouts\" array", pp);
            std::vector<std::string> ids;
            for (size_t g = 0; g < bgls->a.size(); ++g) {
                const std::string gp = pp + ".bindGroupLayouts[" + std::to_string(g) + "]";
                const std::string hex = format_hash(hash_from_json(bgls->a[g], gp));
                if (!out.bind_group_layouts.count(hex)) fail("references unknown bind_group_layout " + hex, gp);
                ids.push_back(hex);
            }
            out.pipeline_layouts[format_hash(*id)] = std::move(ids);
        }
    }

    const Json* shaders = raw.get("shaders");
    if (!shaders || !shaders->is_obj()) fail("shaders must be an object", "shaders");
    std::set<uint64_t> seen_hash;
    for (const auto& kv : shaders->o) {
        const std::string sp = "shaders[\"" + kv.first + "\"]";
        const auto hash = parse_hash_string(kv.first);
        if (!hash) fail("invalid 64-bit hex hash \"" + kv.first + "\"", sp);
        if (!seen_hash.insert(*hash).second) fail("duplicate shader hash " + format_hash(*hash), sp);
        const Json& rs = kv.second;
        if (!rs.is_obj()) fail("shader record must be an object", sp);
        auto stage = normalize_stage_name(rs.get("stage"), false);
        if (!stage) fail("unsupported shader stage (expected \"vertex\", \"fragment\", or \"compute\")", sp + ".stage");

        const Json* ep = first_defined(rs.get("entry_point"), rs.get("entryPoint"));
        if (!nonempty_str(ep)) fail("entry_point must be a non-empty string", sp + ".entry_point");
        const Json* nm = rs.get("name");
        if (nm && !nm->is_null() && !is_str(nm)) fail("name must be a string", sp + ".name");

        if (const Json* pl = rs.get("pipeline_layout"); pl && !pl->is_null()) {
            const std::string hex = format_hash(hash_from_json(*pl, sp + ".pipeline_layout"));
            if (pls && !out.pipeline_layouts.count(hex)) fail("references unknown pipeline_layout " + hex, sp + ".pipeline_layout");
        }

        auto rec = std::make_shared<StageRecord>();
        const Json* ids = rs.get("bind_group_layouts");
        if (ids) {
            if (!ids->is_arr()) fail("bind_group_layouts must be an array of layout ids", sp + ".bind_group_layouts");
            if (ids->a.size() > kMaxReflectedGroups) fail("bind_group_layouts length exceeds reflection limit 64", sp + ".bind_group_layouts");
            for (size_t g = 0; g < ids->a.size(); ++g) {
                const std::string gp = sp + ".bind_group_layouts[" + std::to_string(g) + "]";
                const std::string hex = format_hash(hash_from_json(ids->a[g], gp));
                auto it = out.bind_group_layouts.find(hex);
                if (it == out.bind_group_layouts.end()) fail("references unknown bind_group_layout " + hex, gp);
                rec->group_layouts.push_back(it->second);
            }
        }
        if (const Json* lc = rs.get("layout_complete")) {
            if (!is_bool(lc)) fail("layout_complete must be a boolean", sp + ".layout_complete");
            rec->layout_complete = lc->b;
        }
        if (const Json* wg = rs.get("workgroup_size"); wg && !wg->is_null()) {
            bool ok = wg->is_arr() && wg->a.size() == 3;
            if (ok)
                for (const Json& n : wg->a)
                    if (!is_u32_int(&n) || n.n < 1) ok = false;
            if (!ok) fail("workgroup_size must be null or a 3-element array of positive integers", sp + ".workgroup_size");
        }
        if (const Json* bs = rs.get("bindings")) {
            if (!bs->is_arr()) fail("bindings must be an array", sp + ".bindings");
            for (size_t i = 0; i < bs->a.size(); ++i) parse_binding_record(bs->a[i], sp + ".bindings[" + std::to_string(i) + "]");
        }
        const Json* vi = first_defined(rs.get("vertex_inputs"), rs.get("vertexInputs"));
        if (vi) {
            if (!vi->is_arr()) fail("vertex_inputs must be an array", sp + ".vertex_inputs");
            for (size_t i = 0; i < vi->a.size(); ++i) {
                const Json& v = vi->a[i];
                const std::string vp = sp + ".vertex_inputs[" + std::to_string(i) + "]";
                if (!v.is_obj()) fail("vertex_input must be an object", vp);
                if (!is_u32_int(v.get("location"))) fail("invalid location", vp + ".location");
                if (const Json* t = v.get("type"); t && !is_str(t)) fail("type must be a string", vp + ".type");
                const Json* f = v.get("format");
                if (f && !f->is_null() && !is_str(f)) fail("format must be a string or null", vp + ".format");
                VertexInputRec r;
                r.location = as_u32(v.get("location"));
                if (f && is_str(f)) r.format = f->s;
                rec->vertex_inputs.push_back(std::move(r));
            }
            std::stable_sort(rec->vertex_inputs.begin(), rec->vertex_inputs.end(),
                             [](const VertexInputRec& x, const VertexInputRec& y) { return x.location < y.location; });
        }
        if (const Json* fo = first_defined(rs.get("fragment_outputs"), rs.get("fragmentOutputs")))
            parse_array_with(fo, "fragment_outputs", sp + ".fragment_outputs", check_fragment_output);
        parse_vs_outputs(first_defined(rs.get("vs_outputs"), rs.get("vsOutputs")), *stage, sp + ".vs_outputs", &rec->vs_outputs);
        parse_ps_inputs(first_defined(rs.get("ps_inputs"), rs.get("psInputs")), *stage, sp + ".ps_inputs", &rec->ps_inputs);
        parse_array_with(rs.get("requires_lowering"), "requires_lowering", sp + ".requires_lowering", check_lowering_need);
        parse_array_with(rs.get("limit_violations"), "limit_violations", sp + ".limit_violations", parse_limit_violation);
        check_vertex_input_mode(rs, sp);

        rec->hash = *hash;
        rec->hash_hex = format_hash(*hash);
        rec->stage = *stage;
        rec->visibility = stage_visibility(*stage);
        rec->entry_point = ep->s;
        rec->has_explicit_entry_point = true;
        if (nonempty_str(nm)) rec->name = nm->s;
        out.shaders.push_back(std::move(rec));
    }

    if (const Json* ps = raw.get("pipelines")) {
        if (!ps->is_obj()) fail("pipelines must be an object", "pipelines");
        std::set<uint64_t> shader_hashes;
        for (const auto& s : out.shaders) shader_hashes.insert(s->hash);
        std::set<std::string> keys;
        for (const auto& kv : ps->o) {
            const std::string pp = "pipelines[\"" + kv.first + "\"]";
            const Json& rp = kv.second;
            if (!rp.is_obj()) fail("pipeline record must be an object", pp);
            const Json* st = rp.get("stages");
            if (!st || !st->is_obj()) fail("stages must be an object", pp + ".stages");
            std::vector<std::pair<std::pair<int, uint64_t>, std::string>> list;
            for (const auto& sk : st->o) {
                const std::string kp = pp + ".stages." + sk.first;
                const std::string l = js_lower(js_trim(sk.first));
                if (!(l == "vertex" || l == "fragment" || l == "compute")) fail("unsupported shader stage", kp);
                const uint64_t h = hash_from_json(sk.second, kp);
                if (!shader_hashes.count(h)) fail("references unknown shader " + format_hash(h), kp);
                list.push_back({{l == "vertex" ? 0 : l == "fragment" ? 1 : 2, h}, format_hash(h)});
            }
            if (const Json* pl = rp.get("pipeline_layout"); pl && !pl->is_null()) {
                const std::string hex = format_hash(hash_from_json(*pl, pp + ".pipeline_layout"));
                if (pls && !out.pipeline_layouts.count(hex)) fail("references unknown pipeline_layout " + hex, pp + ".pipeline_layout");
            }
            if (const Json* bg = rp.get("bind_group_layouts")) {
                if (!bg->is_arr()) fail("bind_group_layouts must be an array", pp + ".bind_group_layouts");
                for (size_t g = 0; g < bg->a.size(); ++g) {
                    const std::string gp = pp + ".bind_group_layouts[" + std::to_string(g) + "]";
                    const std::string hex = format_hash(hash_from_json(bg->a[g], gp));
                    if (!out.bind_group_layouts.count(hex)) fail("references unknown bind_group_layout " + hex, gp);
                }
            }
            if (const Json* lc = rp.get("layout_complete"); lc && !is_bool(lc)) fail("layout_complete must be a boolean", pp + ".layout_complete");
            parse_array_with(rp.get("limit_violations"), "limit_violations", pp + ".limit_violations", parse_limit_violation);
            std::sort(list.begin(), list.end());
            std::string key;
            for (const auto& e : list) key += (key.empty() ? "" : "+") + e.second;
            keys.insert(key);  // later pipelines with the same canonical key replace earlier ones
        }
        out.pipelines = keys.size();
    }
    return out;
}

// ---- merging and the layout / vertex builders ----

// mergeLayoutEntries; an empty optional + *reason on conflict.
inline std::optional<LayoutEntryDesc> merge_layout_entries(const LayoutEntryDesc& a, const LayoutEntryDesc& b, std::string* reason) {
    using K = LayoutEntryDesc::Kind;
    if (a.kind != b.kind) {
        *reason = "resource kind mismatch";
        return std::nullopt;
    }
    LayoutEntryDesc m = a;
    m.visibility = a.visibility | b.visibility;
    switch (a.kind) {
        case K::Buffer:
            if (a.buffer_type != b.buffer_type) {
                *reason = "buffer type mismatch";
                return std::nullopt;
            }
            if (a.has_dynamic_offset != b.has_dynamic_offset) {
                *reason = "buffer hasDynamicOffset mismatch";
                return std::nullopt;
            }
            m.min_binding_size = std::max(a.min_binding_size, b.min_binding_size);
            return m;
        case K::Sampler:
            if (a.sampler_type != b.sampler_type) {
                *reason = "sampler type mismatch";
                return std::nullopt;
            }
            return m;
        case K::Texture:
            if (a.view_dim != b.view_dim) {
                *reason = "texture viewDimension mismatch";
                return std::nullopt;
            }
            if (a.multisampled != b.multisampled) {
                *reason = "texture multisampled mismatch";
                return std::nullopt;
            }
            if (a.sample_type != b.sample_type) {
                const bool float_pair = (a.sample_type == 0 && b.sample_type == 1) || (a.sample_type == 1 && b.sample_type == 0);
                if (!float_pair) {
                    *reason = "texture sampleType mismatch";
                    return std::nullopt;
                }
                m.sample_type = 0;  // "float" wins over "unfilterable-float"
            }
            return m;
        case K::StorageTexture:
            if (a.access != b.access || a.storage_format != b.storage_format || a.view_dim != b.view_dim) {
                *reason = "storageTexture mismatch";
                return std::nullopt;
            }
            return m;
        case K::ExternalTexture: return m;
    }
    return m;
}

struct LayoutBuildResult {
    bool ok = false;
    bool conflict = false;  // a BindingConflictError (counted separately by the registry)
    std::string error;
    std::vector<std::vector<LayoutEntryDesc>> groups;  // GPUBindGroupLayoutDescriptor.entries per group, dense 0..max
};

// buildBindGroupLayoutDescriptors (ReflectionRegistry options: maxBindGroups 4, no requireLayoutComplete).
inline LayoutBuildResult build_bind_group_layout_descriptors(const std::vector<const StageRecord*>& refls, uint32_t max_bind_groups = kMaxWebGpuBindGroups) {
    LayoutBuildResult r;
    std::map<uint32_t, std::map<uint32_t, LayoutEntryDesc>> groups;
    int64_t max_group_seen = -1;
    for (const StageRecord* st : refls) {
        for (size_t g = 0; g < st->group_layouts.size(); ++g) {
            for (const LayoutEntryDesc& e : st->group_layouts[g]) {
                if (g >= max_bind_groups) {
                    r.error = "Bind group index " + std::to_string(g) + " exceeds WebGPU maxBindGroups limit (" + std::to_string(max_bind_groups) + ")";
                    return r;
                }
                max_group_seen = std::max<int64_t>(max_group_seen, static_cast<int64_t>(g));
                auto& gm = groups[static_cast<uint32_t>(g)];
                auto it = gm.find(e.binding);
                if (it == gm.end()) {
                    gm.emplace(e.binding, e);
                } else {
                    std::string reason;
                    auto merged = merge_layout_entries(it->second, e, &reason);
                    if (!merged) {
                        r.conflict = true;
                        r.error = "Bind group " + std::to_string(g) + " binding " + std::to_string(e.binding) + " conflict: " + reason;
                        return r;
                    }
                    it->second = std::move(*merged);
                }
            }
        }
    }
    r.groups.resize(static_cast<size_t>(max_group_seen + 1));
    for (auto& g : groups)
        for (auto& e : g.second) r.groups[g.first].push_back(std::move(e.second));  // std::map: ascending binding
    r.ok = true;
    return r;
}

struct VertexAttributeDesc {
    uint32_t location = 0;
    uint32_t offset = 0;
    uint8_t format = 0;  // GPU vertex format code
};
struct VertexBufferLayoutDesc {
    uint32_t array_stride = 0;
    std::vector<VertexAttributeDesc> attributes;
};

// buildVertexBufferLayouts(vsRefl, stride): one vertex-step buffer; offsets run on in location order.
inline bool build_vertex_buffer_layouts(const StageRecord& vs, uint32_t explicit_stride, std::vector<VertexBufferLayoutDesc>* out, std::string* error) {
    out->clear();
    if (vs.vertex_inputs.empty()) return true;
    struct In {
        uint32_t location;
        uint8_t format;
        uint32_t bytes;
    };
    std::vector<In> ins;
    for (const VertexInputRec& v : vs.vertex_inputs) {
        const VertexFormatName* f = v.format.empty() ? nullptr : vertex_format_by_name(v.format);
        if (!f) {
            *error = "Vertex input @location(" + std::to_string(v.location) + ") has unsupported or missing GPUVertexFormat";
            return false;
        }
        ins.push_back({v.location, f->code, f->bytes});
    }
    std::stable_sort(ins.begin(), ins.end(), [](const In& x, const In& y) { return x.location < y.location; });
    VertexBufferLayoutDesc vb;
    uint64_t running = 0, max_end = 0;
    std::set<uint32_t> seen;
    for (const In& in : ins) {
        if (!seen.insert(in.location).second) {
            *error = "Duplicate vertex input @location(" + std::to_string(in.location) + ")";
            return false;
        }
        const uint64_t offset = running;
        const uint64_t end = offset + in.bytes;
        max_end = std::max(max_end, end);
        running = end;
        vb.attributes.push_back({in.location, static_cast<uint32_t>(offset), in.format});
    }
    if (explicit_stride < max_end) {
        *error = "Explicit vertex stride (" + std::to_string(explicit_stride) + ") is smaller than required attribute extent (" + std::to_string(max_end) + " bytes)";
        return false;
    }
    vb.array_stride = explicit_stride;
    out->push_back(std::move(vb));
    return true;
}

// ---- inter-stage @location remapping (SPI_PS_INPUT_CNTL, #2085 / #2265) ----

inline std::vector<InterstageLocationRemap> compute_interstage_location_remaps(const StageRecord& vs,
                                                                               const StageRecord& ps) {
    std::vector<InterstageLocationRemap> remaps;
    if (vs.vs_outputs.empty() || ps.ps_inputs.empty()) return remaps;

    std::unordered_map<uint32_t, uint32_t> vs_loc_by_semantic;
    vs_loc_by_semantic.reserve(vs.vs_outputs.size());
    for (const VsOutputRef& o : vs.vs_outputs) {
        vs_loc_by_semantic.emplace(o.semantic_reg, o.location);  // first matching semantic_reg wins
    }

    std::set<uint32_t> seen_ps_loc;
    for (const PsInputRef& in : ps.ps_inputs) {
        if (in.has_mask && in.mask == 0) continue;
        if (!seen_ps_loc.insert(in.location).second) continue;
        auto it = vs_loc_by_semantic.find(in.semantic_reg);
        if (it == vs_loc_by_semantic.end()) continue;
        if (it->second != in.location) {
            InterstageLocationRemap r;
            r.ps_location = in.location;
            r.vs_location = it->second;
            r.semantic_reg = in.semantic_reg;
            remaps.push_back(r);
        }
    }
    std::sort(remaps.begin(), remaps.end(), [](const InterstageLocationRemap& a, const InterstageLocationRemap& b) {
        return a.ps_location < b.ps_location;
    });
    return remaps;
}

namespace detail {

inline bool is_wgsl_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
inline bool is_wgsl_id_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
inline bool is_wgsl_id_char(char c) {
    return is_wgsl_id_start(c) || (c >= '0' && c <= '9');
}

// Replace WGSL line (`//...`) and nested block (`/*...*/`) comments with spaces, preserving byte offsets 1:1.
inline std::string strip_wgsl_comments(std::string_view wgsl) {
    std::string out(wgsl);
    const size_t n = out.size();
    size_t i = 0;
    while (i < n) {
        if (i + 1 < n && out[i] == '/' && out[i + 1] == '/') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            while (i < n && out[i] != '\n' && out[i] != '\r') {
                out[i] = ' ';
                ++i;
            }
        } else if (i + 1 < n && out[i] == '/' && out[i + 1] == '*') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            int depth = 1;
            while (i < n && depth > 0) {
                if (i + 1 < n && out[i] == '/' && out[i + 1] == '*') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    ++depth;
                } else if (i + 1 < n && out[i] == '*' && out[i + 1] == '/') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    --depth;
                } else {
                    if (out[i] != '\n' && out[i] != '\r') out[i] = ' ';
                    ++i;
                }
            }
        } else {
            ++i;
        }
    }
    return out;
}

inline size_t skip_wgsl_ws(std::string_view s, size_t i, size_t limit) {
    while (i < limit && is_wgsl_ws(s[i])) ++i;
    return i;
}

inline std::string_view read_wgsl_ident(std::string_view s, size_t* pos, size_t limit) {
    const size_t start = *pos;
    if (start >= limit || !is_wgsl_id_start(s[start])) return std::string_view();
    size_t end = start + 1;
    while (end < limit && is_wgsl_id_char(s[end])) ++end;
    *pos = end;
    return s.substr(start, end - start);
}

inline size_t match_wgsl_delim(std::string_view s, size_t open_pos, size_t limit, char open_ch, char close_ch) {
    if (open_pos >= limit || s[open_pos] != open_ch) return std::string_view::npos;
    int depth = 0;
    for (size_t i = open_pos; i < limit; ++i) {
        if (s[i] == open_ch) {
            ++depth;
        } else if (s[i] == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string_view::npos;
}

inline std::vector<std::pair<size_t, size_t>> split_wgsl_top_level_commas(std::string_view s, size_t from, size_t to) {
    std::vector<std::pair<size_t, size_t>> parts;
    int paren = 0, bracket = 0, brace = 0, angle = 0;
    size_t seg_start = from;
    for (size_t i = from; i < to; ++i) {
        const char c = s[i];
        if (c == '(') ++paren;
        else if (c == ')' && paren > 0) --paren;
        else if (c == '[') ++bracket;
        else if (c == ']' && bracket > 0) --bracket;
        else if (c == '{') ++brace;
        else if (c == '}' && brace > 0) --brace;
        else if (c == '<') ++angle;
        else if (c == '>' && angle > 0) --angle;
        else if (c == ',' && paren == 0 && bracket == 0 && brace == 0 && angle == 0) {
            parts.emplace_back(seg_start, i);
            seg_start = i + 1;
        }
    }
    if (seg_start < to) parts.emplace_back(seg_start, to);
    return parts;
}

inline bool parse_wgsl_location_arg(std::string_view arg, uint32_t* out_loc) {
    size_t a = 0, b = arg.size();
    while (a < b && is_wgsl_ws(arg[a])) ++a;
    while (b > a && is_wgsl_ws(arg[b - 1])) --b;
    if (b > a && arg[b - 1] == ',') {
        --b;
        while (b > a && is_wgsl_ws(arg[b - 1])) --b;
    }
    if (a == b) return false;
    if (arg[b - 1] == 'u' || arg[b - 1] == 'U' || arg[b - 1] == 'i' || arg[b - 1] == 'I') --b;
    if (a == b) return false;
    uint64_t val = 0;
    for (size_t i = a; i < b; ++i) {
        if (arg[i] < '0' || arg[i] > '9') return false;
        val = val * 10 + static_cast<uint64_t>(arg[i] - '0');
        if (val > 4294967295ull) return false;
    }
    *out_loc = static_cast<uint32_t>(val);
    return true;
}

struct WgslIoSegment {
    bool has_location = false;
    uint32_t location = 0;
    size_t loc_start = 0;
    size_t loc_end = 0;
    bool has_builtin = false;
    std::string type_name;
};

inline WgslIoSegment parse_wgsl_io_segment(std::string_view s, size_t from, size_t to) {
    WgslIoSegment seg;
    std::vector<std::pair<size_t, size_t>> attr_spans;
    size_t i = from;
    while (i < to) {
        if (s[i] != '@') {
            ++i;
            continue;
        }
        const size_t attr_start = i;
        ++i;
        i = skip_wgsl_ws(s, i, to);
        const std::string_view name = read_wgsl_ident(s, &i, to);
        if (name.empty()) continue;
        size_t attr_end = i;
        std::string_view args;
        bool has_args = false;
        const size_t after_ws = skip_wgsl_ws(s, i, to);
        if (after_ws < to && s[after_ws] == '(') {
            const size_t close_p = match_wgsl_delim(s, after_ws, to, '(', ')');
            if (close_p == std::string_view::npos) continue;
            args = s.substr(after_ws + 1, close_p - after_ws - 1);
            has_args = true;
            attr_end = close_p + 1;
            i = attr_end;
        }
        attr_spans.emplace_back(attr_start, attr_end);
        if (name == "location" && has_args) {
            uint32_t loc = 0;
            if (parse_wgsl_location_arg(args, &loc)) {
                seg.has_location = true;
                seg.location = loc;
                seg.loc_start = attr_start;
                seg.loc_end = attr_end;
            }
        } else if (name == "builtin") {
            seg.has_builtin = true;
        }
    }
    std::string rem;
    rem.reserve(to - from);
    size_t cur = from;
    for (const auto& sp : attr_spans) {
        if (sp.first > cur) rem.append(s.data() + cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < to) rem.append(s.data() + cur, to - cur);
    const size_t colon = rem.find(':');
    if (colon != std::string::npos) {
        const std::string lhs = js_trim(std::string_view(rem).substr(0, colon));
        const std::string rhs = js_trim(std::string_view(rem).substr(colon + 1));
        if (!lhs.empty() && !rhs.empty()) seg.type_name = rhs;
    }
    return seg;
}

inline bool is_plain_wgsl_ident(std::string_view s) {
    if (s.empty() || !is_wgsl_id_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i)
        if (!is_wgsl_id_char(s[i])) return false;
    return true;
}

inline bool find_fragment_entry_params(std::string_view stripped, std::string_view entry_point,
                                       size_t* open_paren_out, size_t* close_paren_out) {
    const size_t n = stripped.size();
    for (size_t pos = 0; pos < n; ++pos) {
        if (stripped[pos] != '@') continue;
        size_t cur = skip_wgsl_ws(stripped, pos + 1, n);
        const std::string_view attr = read_wgsl_ident(stripped, &cur, n);
        if (attr != "fragment") continue;

        bool attrs_ok = true;
        for (;;) {
            cur = skip_wgsl_ws(stripped, cur, n);
            if (cur >= n || stripped[cur] != '@') break;
            ++cur;
            cur = skip_wgsl_ws(stripped, cur, n);
            if (read_wgsl_ident(stripped, &cur, n).empty()) {
                attrs_ok = false;
                break;
            }
            const size_t after = skip_wgsl_ws(stripped, cur, n);
            if (after < n && stripped[after] == '(') {
                const size_t cp = match_wgsl_delim(stripped, after, n, '(', ')');
                if (cp == std::string_view::npos) {
                    attrs_ok = false;
                    break;
                }
                cur = cp + 1;
            }
        }
        if (!attrs_ok) continue;

        cur = skip_wgsl_ws(stripped, cur, n);
        if (read_wgsl_ident(stripped, &cur, n) != "fn") continue;
        cur = skip_wgsl_ws(stripped, cur, n);
        const std::string_view fn_name = read_wgsl_ident(stripped, &cur, n);
        if (fn_name.empty()) continue;
        cur = skip_wgsl_ws(stripped, cur, n);
        if (cur >= n || stripped[cur] != '(') continue;
        const size_t open_p = cur;
        const size_t close_p = match_wgsl_delim(stripped, open_p, n, '(', ')');
        if (close_p == std::string_view::npos) continue;

        if (entry_point.empty() || fn_name == entry_point) {
            *open_paren_out = open_p;
            *close_paren_out = close_p;
            return true;
        }
    }
    return false;
}

inline bool find_wgsl_struct_body(std::string_view stripped, std::string_view struct_name,
                                  size_t* open_brace_out, size_t* close_brace_out) {
    const size_t n = stripped.size();
    for (size_t pos = stripped.find("struct"); pos != std::string_view::npos; pos = stripped.find("struct", pos + 6)) {
        if (pos > 0 && is_wgsl_id_char(stripped[pos - 1])) continue;
        if (pos + 6 < n && is_wgsl_id_char(stripped[pos + 6])) continue;
        size_t cur = skip_wgsl_ws(stripped, pos + 6, n);
        const std::string_view name = read_wgsl_ident(stripped, &cur, n);
        if (name != struct_name) continue;
        cur = skip_wgsl_ws(stripped, cur, n);
        if (cur >= n || stripped[cur] != '{') continue;
        const size_t close_b = match_wgsl_delim(stripped, cur, n, '{', '}');
        if (close_b == std::string_view::npos) return false;
        *open_brace_out = cur;
        *close_brace_out = close_b;
        return true;
    }
    return false;
}

}  // namespace detail

// Rewrites `@location(N)` input attributes on the fragment entry point `entry_point` (both direct
// parameter-list inputs and input-struct fields referenced by parameters) according to `remaps`.
// Swap-safe (two-phase span collection + single linear pass), comment-aware, and never touches
// fragment return outputs or unrelated structs. Returns nullopt when no input location changed.
inline std::optional<std::string> remap_wgsl_fragment_input_locations(
    std::string_view wgsl, std::string_view entry_point, const std::vector<InterstageLocationRemap>& remaps) {
    using namespace detail;
    if (wgsl.empty() || remaps.empty()) return std::nullopt;

    std::unordered_map<uint32_t, uint32_t> raw_remap;
    raw_remap.reserve(remaps.size());
    for (const InterstageLocationRemap& r : remaps) {
        if (r.ps_location != r.vs_location) raw_remap.emplace(r.ps_location, r.vs_location);
    }
    if (raw_remap.empty()) return std::nullopt;

    const std::string stripped = strip_wgsl_comments(wgsl);
    size_t open_p = 0, close_p = 0;
    if (!find_fragment_entry_params(stripped, entry_point, &open_p, &close_p)) return std::nullopt;

    struct InputLocSpan {
        uint32_t loc = 0;
        size_t start = 0;
        size_t end = 0;
    };
    std::vector<InputLocSpan> spans;
    std::vector<std::string> input_structs;
    std::set<std::string> seen_structs;

    for (const auto& part : split_wgsl_top_level_commas(stripped, open_p + 1, close_p)) {
        const WgslIoSegment seg = parse_wgsl_io_segment(stripped, part.first, part.second);
        if (seg.has_location) {
            spans.push_back(InputLocSpan{seg.location, seg.loc_start, seg.loc_end});
        } else if (!seg.has_builtin && is_plain_wgsl_ident(seg.type_name) && seen_structs.insert(seg.type_name).second) {
            input_structs.push_back(seg.type_name);
        }
    }

    for (const std::string& struct_name : input_structs) {
        size_t open_b = 0, close_b = 0;
        if (!find_wgsl_struct_body(stripped, struct_name, &open_b, &close_b)) continue;
        for (const auto& part : split_wgsl_top_level_commas(stripped, open_b + 1, close_b)) {
            const WgslIoSegment seg = parse_wgsl_io_segment(stripped, part.first, part.second);
            if (seg.has_location) {
                spans.push_back(InputLocSpan{seg.location, seg.loc_start, seg.loc_end});
            }
        }
    }
    if (spans.empty()) return std::nullopt;

    std::set<uint32_t> present_locs;
    bool any_active_remap = false;
    for (const InputLocSpan& sp : spans) {
        present_locs.insert(sp.loc);
        if (raw_remap.count(sp.loc)) any_active_remap = true;
    }
    if (!any_active_remap) return std::nullopt;

    // Assign final target locations without creating duplicate input @locations.
    std::unordered_map<uint32_t, uint32_t> assigned;
    std::set<uint32_t> used_targets;
    std::vector<uint32_t> displaced;
    for (uint32_t ps_loc : present_locs) {
        auto it = raw_remap.find(ps_loc);
        if (it == raw_remap.end()) continue;
        if (used_targets.insert(it->second).second) {
            assigned[ps_loc] = it->second;
        } else {
            displaced.push_back(ps_loc);
        }
    }
    for (uint32_t ps_loc : present_locs) {
        if (assigned.count(ps_loc) || raw_remap.count(ps_loc)) continue;
        if (used_targets.insert(ps_loc).second) {
            assigned[ps_loc] = ps_loc;
        } else {
            displaced.push_back(ps_loc);
        }
    }
    uint32_t next_free = 0;
    for (uint32_t ps_loc : displaced) {
        while (used_targets.count(next_free)) ++next_free;
        assigned[ps_loc] = next_free;
        used_targets.insert(next_free);
        ++next_free;
    }

    struct Edit {
        size_t start = 0;
        size_t end = 0;
        std::string text;
    };
    std::vector<Edit> edits;
    for (const InputLocSpan& sp : spans) {
        auto it = assigned.find(sp.loc);
        if (it == assigned.end() || it->second == sp.loc) continue;
        edits.push_back(Edit{sp.start, sp.end, "@location(" + std::to_string(it->second) + ")"});
    }
    if (edits.empty()) return std::nullopt;

    std::sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) { return a.start < b.start; });
    std::string out;
    out.reserve(wgsl.size() + edits.size() * 4);
    size_t cursor = 0;
    for (const Edit& ed : edits) {
        out.append(wgsl.data() + cursor, ed.start - cursor);
        out.append(ed.text);
        cursor = ed.end;
    }
    out.append(wgsl.data() + cursor, wgsl.size() - cursor);
    return out;
}

// ---- the registry (ReflectionRegistry: loadManifest / getShaderReflection / getStats) ----

class ReflectionRegistry {
public:
    struct Stats {
        uint64_t manifests_loaded = 0, sidecars_loaded = 0, load_errors = 0;
        uint64_t lookup_hits = 0, lookup_misses = 0;
        uint64_t layouts_built = 0, pipeline_layouts_built = 0, vertex_layouts_built = 0, binding_conflicts = 0;
    };

    ReflectionRegistry() = default;
    ReflectionRegistry(const ReflectionRegistry&) = delete;
    ReflectionRegistry& operator=(const ReflectionRegistry&) = delete;

    // loadManifest: a `playgta6-stage-reflection` document (without `schema_version`) is a sidecar,
    // everything else is parsed as a layout manifest. Sidecars are stored in a flat compact arena
    // and materialized into `StageRecord`s on demand. Returns "" on success, else the error.
    std::string load(std::string_view json_text) {
        std::lock_guard<std::mutex> lock(mu_);
        try {
            detail::CompactSidecarBatch batch;
            if (detail::try_stream_stage_reflection_sidecar_compact(json_text, &batch) ==
                detail::StreamSidecarOutcome::ParsedSidecar) {
                commit_compact_batch_locked(std::move(batch));
                ++stats_.manifests_loaded;
                ++stats_.sidecars_loaded;
                return std::string();
            }
            Json root;
            parse_json(json_text, &root);
            if (root.is_obj() && root.get("schema") && is_str(root.get("schema")) && root.get("schema")->s == "playgta6-stage-reflection" &&
                !root.get("schema_version")) {
                auto stages = parse_stage_reflection_sidecar(root);
                detail::CompactSidecarBatch dom_batch;
                dom_batch.stages.reserve(stages.size());
                for (const auto& s : stages) dom_batch.stages.push_back(dom_batch.pack_stage(*s));
                commit_compact_batch_locked(std::move(dom_batch));
                ++stats_.manifests_loaded;
                ++stats_.sidecars_loaded;
                return std::string();
            }
            ManifestTables t = parse_reflection_manifest(root);
            for (auto& kv : t.bind_group_layouts) bgls_[kv.first] = std::move(kv.second);
            for (auto& kv : t.pipeline_layouts) pls_[kv.first] = std::move(kv.second);
            commit_manifest_shaders_locked(std::move(t.shaders));
            ++stats_.manifests_loaded;
            return std::string();
        } catch (const ReflectError& e) {
            ++stats_.load_errors;
            return e.what();
        }
    }

    // Stream-index a `playgta6-stage-reflection` sidecar directly from disk without loading the file
    // into RAM or eagerly parsing individual stage records. Stages are read and parsed on demand on
    // first lookup and cached with pointer stability. Non-sidecar documents (e.g. S6 layout
    // manifests) fall back cleanly to `load(...)`. Returns "" on success, else the error.
    std::string load_file(const std::string& path) {
        auto lf = std::make_shared<LazyFile>();
        lf->path = path;
        lf->fp = std::fopen(path.c_str(), "rb");
        if (!lf->fp) {
            std::lock_guard<std::mutex> lock(mu_);
            ++stats_.load_errors;
            return "cannot open reflection file: " + path;
        }
        try {
            detail::LazyFileIndexBatch batch;
            const auto outcome = detail::try_index_sidecar_file(lf->fp, &batch);
            if (outcome == detail::StreamSidecarOutcome::FallbackToManifest) {
                std::string text;
                if (!detail::seek_file_u64(lf->fp, 0)) {
                    std::lock_guard<std::mutex> lock(mu_);
                    ++stats_.load_errors;
                    return "failed to rewind reflection file: " + path;
                }
                char buf[65536];
                for (;;) {
                    const size_t n = std::fread(buf, 1, sizeof buf, lf->fp);
                    if (n == 0) break;
                    text.append(buf, n);
                }
                lf.reset();  // close file before parsing in memory
                return load(text);
            }
            std::lock_guard<std::mutex> lock(mu_);
            if (lazy_files_.size() >= 65535u) fail("too many lazy reflection files");
            lf->version = batch.version;
            const uint16_t file_index = static_cast<uint16_t>(lazy_files_.size());
            lazy_files_.push_back(std::move(lf));
            commit_lazy_batch_locked(file_index, std::move(batch));
            ++stats_.manifests_loaded;
            ++stats_.sidecars_loaded;
            return std::string();
        } catch (const ReflectError& e) {
            std::lock_guard<std::mutex> lock(mu_);
            ++stats_.load_errors;
            return e.what();
        }
    }

    std::string load_sidecar_file(const std::string& path) { return load_file(path); }

    size_t shader_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return index_.size();
    }
    size_t interstage_stage_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return interstage_count_;
    }
    size_t bind_group_layout_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return bgls_.size();
    }
    size_t pipeline_layout_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return pls_.size();
    }
    size_t materialized_stage_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return materialized_.size();
    }
    size_t lazy_file_stage_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        size_t n = 0;
        for (const StageIndexEntry& e : index_) {
            if (e.kind == StageSourceKind::LazyFile) ++n;
        }
        return n;
    }
    size_t compact_stage_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        size_t n = 0;
        for (const StageIndexEntry& e : index_) {
            if (e.kind == StageSourceKind::Compact) ++n;
        }
        return n;
    }
    const Stats& stats() const { return stats_; }
    Stats& mutable_stats() { return stats_; }

    // getShaderReflection(bigint | hex string | name)
    const StageRecord* by_hash(uint64_t h) const {
        std::lock_guard<std::mutex> lock(mu_);
        return by_hash_locked(h);
    }
    // The worker's lookups by name: `"<stage>:<entryPoint>"` (manifest shaders) and shader names.
    const StageRecord* by_name(const std::string& n) const {
        std::lock_guard<std::mutex> lock(mu_);
        return by_name_locked(n);
    }
    const StageRecord* lookup_hash(uint64_t h) {
        std::lock_guard<std::mutex> lock(mu_);
        return count_locked(by_hash_locked(h));
    }
    const StageRecord* lookup_name(const std::string& n) {
        std::lock_guard<std::mutex> lock(mu_);
        return count_locked(by_name_locked(n));
    }

    // Manifest tables for ManifestReference layouts: nullptr when not loaded.
    const std::vector<LayoutEntryDesc>* manifest_bind_group_layout(uint64_t id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = bgls_.find(format_hash(id));
        return it == bgls_.end() ? nullptr : &it->second;
    }
    const std::vector<std::string>* manifest_pipeline_layout(uint64_t id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = pls_.find(format_hash(id));
        return it == pls_.end() ? nullptr : &it->second;
    }
    const std::vector<LayoutEntryDesc>* manifest_bind_group_layout_hex(const std::string& hex) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = bgls_.find(hex);
        return it == bgls_.end() ? nullptr : &it->second;
    }

private:
    static constexpr uint32_t kNoInterstage = UINT32_MAX;
    static constexpr uint8_t kIndexFlagHasInterstage = 1u << 0;

    enum class StageSourceKind : uint8_t {
        Eager = 0,
        Compact = 1,
        LazyFile = 2,
    };

    struct LazyFile {
        std::string path;
        uint32_t version = kStageReflectionMaxVersion;
        FILE* fp = nullptr;
        ~LazyFile() {
            if (fp) std::fclose(fp);
        }
    };

    struct LazyStageSlot {
        uint64_t hash = 0;
        uint64_t file_offset = 0;
        uint32_t byte_len = 0;
        uint16_t file_index = 0;
        uint8_t stage_code = 0;
        uint8_t pad = 0;
    };
    static_assert(sizeof(LazyStageSlot) == 24, "LazyStageSlot must stay 24 bytes");

    struct InterstageOverlay {
        StageSourceKind source = StageSourceKind::Compact;
        uint8_t stage_code = 0;
        uint16_t pad = 0;
        uint32_t idx = 0;  // index into eager_records_ / compact_stages_ / lazy_stages_
    };

    struct StageIndexEntry {
        uint64_t hash = 0;
        uint32_t primary_idx = 0;
        uint32_t interstage_idx = kNoInterstage;
        StageSourceKind kind = StageSourceKind::Eager;
        uint8_t stage_code = 0;
        uint8_t flags = 0;
        uint8_t pad = 0;
    };
    static_assert(sizeof(StageIndexEntry) == 24, "StageIndexEntry must stay 24 bytes");

    struct NameTarget {
        std::shared_ptr<StageRecord> eager;  // non-null for manifest records or detached prior named sidecars
        uint64_t hash = 0;                   // resolved via `by_hash_locked(hash)` when `eager == nullptr`
    };

    mutable std::mutex mu_;

    // Sorted flat index by `hash` (24 bytes/stage, zero per-stage hash-map nodes).
    std::vector<StageIndexEntry> index_;
    size_t interstage_count_ = 0;

    // Eager records (layout manifests only; small).
    std::vector<std::shared_ptr<StageRecord>> eager_records_;

    // Compact flat arena for in-memory `load(...)` sidecars.
    std::vector<detail::CompactStageMeta> compact_stages_;
    std::vector<detail::CompactLayoutEntry> compact_entries_;
    std::vector<detail::CompactVertexInput> compact_vertex_inputs_;
    std::vector<detail::CompactVsOutput> compact_vs_outputs_;
    std::vector<detail::CompactPsInput> compact_ps_inputs_;
    std::string compact_strings_;

    // Lazy file-backed index for `load_file(...)` sidecars.
    std::vector<std::shared_ptr<LazyFile>> lazy_files_;
    std::vector<LazyStageSlot> lazy_stages_;

    // Optional interstage overlays when `.interstage.json` merges onto a stage (either load order).
    std::vector<InterstageOverlay> interstage_overlays_;

    // On-demand materialized `StageRecord` cache (pointer-stable via `shared_ptr`).
    mutable std::unordered_map<uint64_t, std::shared_ptr<StageRecord>> materialized_;

    std::unordered_map<std::string, NameTarget> by_name_;
    std::unordered_map<std::string, std::vector<LayoutEntryDesc>> bgls_;
    std::unordered_map<std::string, std::vector<std::string>> pls_;
    Stats stats_;

    const StageRecord* count_locked(const StageRecord* r) {
        r ? ++stats_.lookup_hits : ++stats_.lookup_misses;
        return r;
    }

    StageIndexEntry* find_index_locked(uint64_t h) {
        auto it = std::lower_bound(index_.begin(), index_.end(), h,
                                   [](const StageIndexEntry& e, uint64_t key) { return e.hash < key; });
        return (it != index_.end() && it->hash == h) ? &(*it) : nullptr;
    }
    const StageIndexEntry* find_index_locked(uint64_t h) const {
        auto it = std::lower_bound(index_.begin(), index_.end(), h,
                                   [](const StageIndexEntry& e, uint64_t key) { return e.hash < key; });
        return (it != index_.end() && it->hash == h) ? &(*it) : nullptr;
    }

    const char* compact_cstr_locked(uint32_t off) const {
        return (off == detail::kCompactNoString || off >= compact_strings_.size()) ? "" : (compact_strings_.c_str() + off);
    }

    std::shared_ptr<StageRecord> materialize_compact_locked(const detail::CompactStageMeta& meta) const {
        auto rec = std::make_shared<StageRecord>();
        const uint8_t sc = meta.stage_code();
        const uint32_t vis = detail::stage_code_visibility(sc);
        rec->hash = meta.hash;
        rec->hash_hex = format_hash(meta.hash);
        rec->stage = detail::stage_code_to_name(sc);
        rec->visibility = vis;
        rec->entry_point = (meta.entry_point_off == detail::kCompactNoString)
                               ? std::string(detail::stage_code_default_entry(sc))
                               : std::string(compact_cstr_locked(meta.entry_point_off));
        if (meta.name_off != detail::kCompactNoString) {
            rec->name = compact_cstr_locked(meta.name_off);
        }
        rec->layout_complete = meta.layout_complete();
        rec->has_explicit_entry_point = meta.has_explicit_ep();
        rec->from_sidecar = true;

        if (meta.group_count > 0) {
            rec->group_layouts.resize(meta.group_count);
            uint16_t counts[kMaxReflectedGroups] = {};
            const size_t end = static_cast<size_t>(meta.entry_off) + meta.entry_count;
            for (size_t i = meta.entry_off; i < end; ++i) {
                const uint32_t g = compact_entries_[i].group();
                if (g < meta.group_count) ++counts[g];
            }
            for (size_t g = 0; g < meta.group_count; ++g) {
                if (counts[g] > 0) rec->group_layouts[g].reserve(counts[g]);
            }
            for (size_t i = meta.entry_off; i < end; ++i) {
                const auto& ce = compact_entries_[i];
                const uint32_t g = ce.group();
                if (g < meta.group_count) rec->group_layouts[g].push_back(ce.unpack(vis));
            }
        }
        if (meta.vi_count > 0) {
            rec->vertex_inputs.reserve(meta.vi_count);
            const size_t end = static_cast<size_t>(meta.vi_off) + meta.vi_count;
            for (size_t i = meta.vi_off; i < end; ++i) {
                const auto& cv = compact_vertex_inputs_[i];
                VertexInputRec v;
                v.location = cv.location;
                if (cv.format_ref >= 1 && cv.format_ref <= 41) {
                    v.format = vertex_format_name_by_code(static_cast<uint8_t>(cv.format_ref));
                } else if (cv.format_ref >= 42) {
                    v.format = compact_cstr_locked(cv.format_ref - 42u);
                }
                rec->vertex_inputs.push_back(std::move(v));
            }
        }
        if (meta.has_vs_outputs() && meta.io_count > 0) {
            rec->vs_outputs.reserve(meta.io_count);
            const size_t end = static_cast<size_t>(meta.io_off) + meta.io_count;
            for (size_t i = meta.io_off; i < end; ++i) {
                const auto& o = compact_vs_outputs_[i];
                rec->vs_outputs.push_back(VsOutputRef{o.semantic_reg, o.location});
            }
        } else if (meta.has_ps_inputs() && meta.io_count > 0) {
            rec->ps_inputs.reserve(meta.io_count);
            const size_t end = static_cast<size_t>(meta.io_off) + meta.io_count;
            for (size_t i = meta.io_off; i < end; ++i) {
                const auto& in = compact_ps_inputs_[i];
                rec->ps_inputs.push_back(PsInputRef{in.semantic_reg, in.location, in.mask, in.has_mask != 0});
            }
        }
        return rec;
    }

    std::shared_ptr<StageRecord> materialize_lazy_slot_locked(const LazyStageSlot& slot) const {
        if (slot.file_index >= lazy_files_.size()) return nullptr;
        const auto& lf = lazy_files_[slot.file_index];
        if (!lf || !lf->fp) return nullptr;
        if (!detail::seek_file_u64(lf->fp, slot.file_offset)) return nullptr;
        std::string slice(slot.byte_len, '\0');
        if (slot.byte_len > 0 && std::fread(slice.data(), 1, slot.byte_len, lf->fp) != slot.byte_len) {
            return nullptr;
        }
        try {
            Json rs;
            parse_json(slice, &rs);
            return detail::parse_single_sidecar_stage(format_hash(slot.hash), slot.hash, rs, lf->version);
        } catch (const ReflectError&) {
            return nullptr;
        }
    }

    void apply_interstage_overlay_locked(const InterstageOverlay& ov, StageRecord* dst) const {
        if (ov.source == StageSourceKind::Compact) {
            const auto& meta = compact_stages_[ov.idx];
            if (meta.has_vs_outputs() && meta.io_count > 0) {
                dst->vs_outputs.clear();
                dst->vs_outputs.reserve(meta.io_count);
                const size_t end = static_cast<size_t>(meta.io_off) + meta.io_count;
                for (size_t i = meta.io_off; i < end; ++i) {
                    const auto& o = compact_vs_outputs_[i];
                    dst->vs_outputs.push_back(VsOutputRef{o.semantic_reg, o.location});
                }
            } else if (meta.has_ps_inputs() && meta.io_count > 0) {
                dst->ps_inputs.clear();
                dst->ps_inputs.reserve(meta.io_count);
                const size_t end = static_cast<size_t>(meta.io_off) + meta.io_count;
                for (size_t i = meta.io_off; i < end; ++i) {
                    const auto& in = compact_ps_inputs_[i];
                    dst->ps_inputs.push_back(PsInputRef{in.semantic_reg, in.location, in.mask, in.has_mask != 0});
                }
            }
        } else if (ov.source == StageSourceKind::LazyFile) {
            auto ov_rec = materialize_lazy_slot_locked(lazy_stages_[ov.idx]);
            if (ov_rec) {
                if (!ov_rec->vs_outputs.empty()) dst->vs_outputs = std::move(ov_rec->vs_outputs);
                if (!ov_rec->ps_inputs.empty()) dst->ps_inputs = std::move(ov_rec->ps_inputs);
            }
        } else if (ov.source == StageSourceKind::Eager) {
            const auto& ov_rec = eager_records_[ov.idx];
            if (ov_rec) {
                if (!ov_rec->vs_outputs.empty()) dst->vs_outputs = ov_rec->vs_outputs;
                if (!ov_rec->ps_inputs.empty()) dst->ps_inputs = ov_rec->ps_inputs;
            }
        }
    }

    std::shared_ptr<StageRecord> by_hash_shared_locked(uint64_t h) const {
        auto mit = materialized_.find(h);
        if (mit != materialized_.end()) return mit->second;
        const StageIndexEntry* entry = find_index_locked(h);
        if (!entry) return nullptr;
        if (entry->kind == StageSourceKind::Eager && entry->interstage_idx == kNoInterstage) {
            return eager_records_[entry->primary_idx];
        }
        std::shared_ptr<StageRecord> rec;
        if (entry->kind == StageSourceKind::Compact) {
            rec = materialize_compact_locked(compact_stages_[entry->primary_idx]);
        } else if (entry->kind == StageSourceKind::LazyFile) {
            rec = materialize_lazy_slot_locked(lazy_stages_[entry->primary_idx]);
        } else {
            rec = std::make_shared<StageRecord>(*eager_records_[entry->primary_idx]);
        }
        if (rec && entry->interstage_idx != kNoInterstage) {
            apply_interstage_overlay_locked(interstage_overlays_[entry->interstage_idx], rec.get());
        }
        if (rec) detail::shrink_stage_record(*rec);
        auto [it, _] = materialized_.emplace(h, std::move(rec));
        return it->second;
    }

    const StageRecord* by_hash_locked(uint64_t h) const {
        auto mit = materialized_.find(h);
        if (mit != materialized_.end()) return mit->second.get();
        const StageIndexEntry* entry = find_index_locked(h);
        if (!entry) return nullptr;
        if (entry->kind == StageSourceKind::Eager && entry->interstage_idx == kNoInterstage) {
            return eager_records_[entry->primary_idx].get();
        }
        return by_hash_shared_locked(h).get();
    }

    const StageRecord* by_name_locked(const std::string& n) const {
        auto it = by_name_.find(n);
        if (it == by_name_.end()) return nullptr;
        if (it->second.eager) return it->second.eager.get();
        return by_hash_locked(it->second.hash);
    }

    void detach_names_for_hash_locked(uint64_t h) {
        if (by_name_.empty()) return;
        std::shared_ptr<StageRecord> detached;
        for (auto& kv : by_name_) {
            if (!kv.second.eager && kv.second.hash == h) {
                if (!detached) detached = by_hash_shared_locked(h);
                kv.second.eager = detached;
            }
        }
    }

    void merge_index_entry_locked(
        uint64_t hash, StageSourceKind kind, uint32_t primary_idx, uint8_t stage_code,
        bool has_interstage, bool interstage_only, std::vector<StageIndexEntry>* new_entries) {
        StageIndexEntry* existing = find_index_locked(hash);
        if (!existing) {
            StageIndexEntry e;
            e.hash = hash;
            e.primary_idx = primary_idx;
            e.interstage_idx = kNoInterstage;
            e.kind = kind;
            e.stage_code = stage_code;
            e.flags = has_interstage ? kIndexFlagHasInterstage : 0u;
            new_entries->push_back(e);
            return;
        }
        if (existing->stage_code == stage_code && interstage_only) {
            // Compact interstage-only sidecar merges vs_outputs/ps_inputs onto existing stage without
            // discarding its bindings/vertex_inputs/name/entry_point.
            const uint32_t ov_idx = static_cast<uint32_t>(interstage_overlays_.size());
            interstage_overlays_.push_back(InterstageOverlay{kind, stage_code, 0, primary_idx});
            existing->interstage_idx = ov_idx;
            existing->flags |= kIndexFlagHasInterstage;
            materialized_.erase(hash);
            return;
        }
        // Primary replacement: detach any name index pointing to the old hash record first.
        detach_names_for_hash_locked(hash);
        uint32_t preserved_interstage = kNoInterstage;
        bool final_has_interstage = has_interstage;
        if (existing->stage_code == stage_code && !has_interstage &&
            (existing->flags & kIndexFlagHasInterstage) != 0) {
            if (existing->interstage_idx != kNoInterstage) {
                preserved_interstage = existing->interstage_idx;
            } else {
                preserved_interstage = static_cast<uint32_t>(interstage_overlays_.size());
                interstage_overlays_.push_back(InterstageOverlay{existing->kind, existing->stage_code, 0, existing->primary_idx});
            }
            final_has_interstage = true;
        }
        existing->kind = kind;
        existing->primary_idx = primary_idx;
        existing->stage_code = stage_code;
        existing->interstage_idx = preserved_interstage;
        existing->flags = final_has_interstage ? kIndexFlagHasInterstage : 0u;
        materialized_.erase(hash);
    }

    void finalize_index_locked(std::vector<StageIndexEntry>& new_entries) {
        if (!new_entries.empty()) {
            index_.reserve(index_.size() + new_entries.size());
            index_.insert(index_.end(), new_entries.begin(), new_entries.end());
            std::sort(index_.begin(), index_.end(),
                      [](const StageIndexEntry& a, const StageIndexEntry& b) { return a.hash < b.hash; });
            index_.shrink_to_fit();
        }
        size_t inter = 0;
        for (const StageIndexEntry& e : index_) {
            if ((e.flags & kIndexFlagHasInterstage) != 0) ++inter;
        }
        interstage_count_ = inter;
    }

    void commit_compact_batch_locked(detail::CompactSidecarBatch batch) {
        const uint32_t base_entry = static_cast<uint32_t>(compact_entries_.size());
        const uint32_t base_vi = static_cast<uint32_t>(compact_vertex_inputs_.size());
        const uint32_t base_vso = static_cast<uint32_t>(compact_vs_outputs_.size());
        const uint32_t base_psi = static_cast<uint32_t>(compact_ps_inputs_.size());
        const uint32_t base_str = static_cast<uint32_t>(compact_strings_.size());

        compact_entries_.insert(compact_entries_.end(), batch.entries.begin(), batch.entries.end());
        compact_vertex_inputs_.reserve(compact_vertex_inputs_.size() + batch.vertex_inputs.size());
        for (auto cv : batch.vertex_inputs) {
            if (cv.format_ref >= 42u) cv.format_ref += base_str;
            compact_vertex_inputs_.push_back(cv);
        }
        compact_vs_outputs_.insert(compact_vs_outputs_.end(), batch.vs_outputs.begin(), batch.vs_outputs.end());
        compact_ps_inputs_.insert(compact_ps_inputs_.end(), batch.ps_inputs.begin(), batch.ps_inputs.end());
        compact_strings_.append(batch.strings);

        compact_stages_.reserve(compact_stages_.size() + batch.stages.size());
        std::vector<StageIndexEntry> new_entries;
        new_entries.reserve(batch.stages.size());
        for (auto meta : batch.stages) {
            meta.entry_off += base_entry;
            meta.vi_off += base_vi;
            if (meta.has_vs_outputs()) meta.io_off += base_vso;
            else if (meta.has_ps_inputs()) meta.io_off += base_psi;
            if (meta.entry_point_off != detail::kCompactNoString) meta.entry_point_off += base_str;
            if (meta.name_off != detail::kCompactNoString) meta.name_off += base_str;

            const uint32_t compact_idx = static_cast<uint32_t>(compact_stages_.size());
            compact_stages_.push_back(meta);
            merge_index_entry_locked(meta.hash, StageSourceKind::Compact, compact_idx, meta.stage_code(),
                                     meta.has_interstage(), meta.is_interstage_only(), &new_entries);
            if (meta.name_off != detail::kCompactNoString) {
                by_name_[compact_cstr_locked(meta.name_off)] = NameTarget{nullptr, meta.hash};
            }
        }
        finalize_index_locked(new_entries);
        compact_stages_.shrink_to_fit();
        compact_entries_.shrink_to_fit();
        compact_vertex_inputs_.shrink_to_fit();
        compact_vs_outputs_.shrink_to_fit();
        compact_ps_inputs_.shrink_to_fit();
        compact_strings_.shrink_to_fit();
    }

    void commit_lazy_batch_locked(uint16_t file_index, detail::LazyFileIndexBatch batch) {
        lazy_stages_.reserve(lazy_stages_.size() + batch.entries.size());
        std::vector<StageIndexEntry> new_entries;
        new_entries.reserve(batch.entries.size());
        for (auto& item : batch.entries) {
            const uint32_t lazy_idx = static_cast<uint32_t>(lazy_stages_.size());
            lazy_stages_.push_back(LazyStageSlot{
                item.hash, item.file_offset, item.byte_len, file_index, item.stage_code, 0});
            merge_index_entry_locked(item.hash, StageSourceKind::LazyFile, lazy_idx, item.stage_code,
                                     item.has_interstage, item.interstage_only, &new_entries);
            if (!item.name.empty()) {
                by_name_[item.name] = NameTarget{nullptr, item.hash};
            }
        }
        finalize_index_locked(new_entries);
        lazy_stages_.shrink_to_fit();
    }

    void commit_manifest_shaders_locked(std::vector<std::shared_ptr<StageRecord>> shaders) {
        eager_records_.reserve(eager_records_.size() + shaders.size());
        std::vector<StageIndexEntry> new_entries;
        new_entries.reserve(shaders.size());
        for (auto& s : shaders) {
            detail::shrink_stage_record(*s);
            const uint32_t eager_idx = static_cast<uint32_t>(eager_records_.size());
            const uint8_t sc = detail::stage_name_to_code(s->stage);
            const bool has_inter = !s->vs_outputs.empty() || !s->ps_inputs.empty();
            eager_records_.push_back(s);
            merge_index_entry_locked(s->hash, StageSourceKind::Eager, eager_idx, sc, has_inter, false, &new_entries);
            by_name_[s->entry_point] = NameTarget{s, 0};
            by_name_[s->stage + ":" + s->entry_point] = NameTarget{s, 0};
            if (!s->name.empty() && s->name != s->entry_point) by_name_[s->name] = NameTarget{s, 0};
        }
        finalize_index_locked(new_entries);
    }
};

}  // namespace playgta6::gpu::native_exec::reflect
