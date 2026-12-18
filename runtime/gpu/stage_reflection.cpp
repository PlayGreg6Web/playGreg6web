#include "gpu/stage_reflection.h"

#include "gpu/descriptor_words.h"
#include "gpu/cube_array_heap.h"
#include "gpu/tex_bank_heap.h"
#include "gpu/dyn_heap_arena.h"
#include "gpu/dyn_index_join.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/ro_pack_direct.h"
#include "gpu/rt_arena.h"
#include "gpu/st_spill_bridge.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

namespace playgta6::gpu {

namespace {

// ---------------------------------------------------------------------------------------------
// Zero-DOM streaming JSON scanner over std::string_view (no per-token heap allocations).
// Preserves exact grammar, depth limit (<= 32), escape handling, and first-key-wins semantics.
// ---------------------------------------------------------------------------------------------

constexpr std::array<uint8_t, 256> make_hex_lut() {
    std::array<uint8_t, 256> t{};
    for (uint8_t& v : t) {
        v = 0xFFu;
    }
    for (uint8_t i = 0; i < 10; ++i) {
        t[static_cast<size_t>('0' + i)] = i;
    }
    for (uint8_t i = 0; i < 6; ++i) {
        t[static_cast<size_t>('a' + i)] = static_cast<uint8_t>(10 + i);
        t[static_cast<size_t>('A' + i)] = static_cast<uint8_t>(10 + i);
    }
    return t;
}

inline constexpr std::array<uint8_t, 256> kHexLut = make_hex_lut();

inline bool is_json_num_char(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E';
}

bool parse_hex_stage_key(std::string_view key, uint64_t* out) noexcept {
    if (key.size() < 3) {
        return false;
    }
    size_t i = 0;
    if (key[0] == '0' && (key[1] == 'x' || key[1] == 'X')) {
        i = 2;
    }
    if (i >= key.size()) {
        return false;
    }
    uint64_t v = 0;
    for (; i < key.size(); ++i) {
        const uint8_t d = kHexLut[static_cast<unsigned char>(key[i])];
        if (d == 0xFFu || v > (UINT64_MAX >> 4)) {
            return false;
        }
        v = (v << 4) | d;
    }
    if (v == 0) {
        return false;
    }
    *out = v;
    return true;
}

inline bool is_valid_hex4(const char* p) noexcept {
    return kHexLut[static_cast<unsigned char>(p[0])] != 0xFFu &&
           kHexLut[static_cast<unsigned char>(p[1])] != 0xFFu &&
           kHexLut[static_cast<unsigned char>(p[2])] != 0xFFu &&
           kHexLut[static_cast<unsigned char>(p[3])] != 0xFFu;
}

bool parse_double_token(std::string_view tok, double* out) {
    if (tok.empty()) {
        return false;
    }
    char stack_buf[64];
    char* end = nullptr;
    if (tok.size() < sizeof(stack_buf)) {
        std::memcpy(stack_buf, tok.data(), tok.size());
        stack_buf[tok.size()] = '\0';
        *out = std::strtod(stack_buf, &end);
        return end == stack_buf + tok.size() && std::isfinite(*out);
    }
    std::string tmp(tok);
    *out = std::strtod(tmp.c_str(), &end);
    return end == tmp.c_str() + tmp.size() && std::isfinite(*out);
}

bool parse_u32_token(std::string_view tok, uint32_t* out) {
    if (tok.empty()) {
        return false;
    }
    // Fast path: plain unsigned decimal integer (99.999%+ of .reflect.json numbers).
    uint64_t acc = 0;
    size_t i = 0;
    for (; i < tok.size(); ++i) {
        const unsigned char d = static_cast<unsigned char>(tok[i] - '0');
        if (d > 9u) {
            break;
        }
        acc = acc * 10u + d;
        if (acc > 4294967295ull) {
            // Check if any non-digit follows (e.g. scientific notation); plain digits > UINT32_MAX fail.
            size_t j = i + 1;
            while (j < tok.size() && tok[j] >= '0' && tok[j] <= '9') {
                ++j;
            }
            if (j == tok.size()) {
                return false;
            }
            break;
        }
    }
    if (i == tok.size()) {
        *out = static_cast<uint32_t>(acc);
        return true;
    }
    double d = 0.0;
    if (!parse_double_token(tok, &d)) {
        return false;
    }
    if (d < 0.0 || d > 4294967295.0 || d != static_cast<double>(static_cast<uint32_t>(d))) {
        return false;
    }
    *out = static_cast<uint32_t>(d);
    return true;
}

enum class JsonTokenKind : uint8_t { Invalid, Null, Bool, Number, String, Array, Object };

class StreamReader {
public:
    explicit StreamReader(std::string_view s, size_t base_offset = 0)
        : data_(s.data()), size_(s.size()), base_offset_(base_offset) {}

    size_t pos() const noexcept { return at_; }
    std::string_view slice(size_t from, size_t to) const noexcept { return {data_ + from, to - from}; }
    size_t abs_pos() const noexcept { return base_offset_ + at_; }
    bool eof() const noexcept { return at_ >= size_; }

    inline void skip_ws() noexcept {
        while (at_ < size_) {
            const unsigned char c = static_cast<unsigned char>(data_[at_]);
            if (c > ' ') {
                break;
            }
            if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
                break;
            }
            ++at_;
        }
    }

    char peek() const noexcept { return at_ < size_ ? data_[at_] : '\0'; }

    bool consume(char expected) noexcept {
        skip_ws();
        if (at_ < size_ && data_[at_] == expected) {
            ++at_;
            return true;
        }
        return false;
    }

    bool literal(std::string_view word) noexcept {
        if (size_ - at_ < word.size() || std::memcmp(data_ + at_, word.data(), word.size()) != 0) {
            return false;
        }
        at_ += word.size();
        return true;
    }

    // Zero-copy slice for unescaped strings; unescapes into *scratch only when '\\' appears.
    bool read_string(std::string_view* out, std::string* scratch) {
        skip_ws();
        if (at_ >= size_ || data_[at_] != '"') {
            return false;
        }
        ++at_;
        const size_t start = at_;
        while (at_ < size_) {
            const char c = data_[at_];
            if (c == '"') {
                *out = std::string_view(data_ + start, at_ - start);
                ++at_;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return false;
            }
            if (c == '\\') {
                scratch->assign(data_ + start, at_ - start);
                while (at_ < size_ && data_[at_] != '"') {
                    char ch = data_[at_++];
                    if (static_cast<unsigned char>(ch) < 0x20u) {
                        return false;
                    }
                    if (ch == '\\') {
                        if (at_ >= size_) {
                            return false;
                        }
                        const char e = data_[at_++];
                        switch (e) {
                            case '"': ch = '"'; break;
                            case '\\': ch = '\\'; break;
                            case '/': ch = '/'; break;
                            case 'n': ch = '\n'; break;
                            case 't': ch = '\t'; break;
                            case 'r': ch = '\r'; break;
                            case 'b': ch = '\b'; break;
                            case 'f': ch = '\f'; break;
                            case 'u':
                                if (at_ + 4 > size_ || !is_valid_hex4(data_ + at_)) {
                                    return false;
                                }
                                at_ += 4;
                                ch = '?';
                                break;
                            default:
                                return false;
                        }
                    }
                    scratch->push_back(ch);
                }
                if (at_ >= size_) {
                    return false;
                }
                ++at_;
                *out = *scratch;
                return true;
            }
            ++at_;
        }
        return false;
    }

    bool skip_string() noexcept {
        skip_ws();
        if (at_ >= size_ || data_[at_] != '"') {
            return false;
        }
        ++at_;
        while (at_ < size_) {
            const char c = data_[at_++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return false;
            }
            if (c == '\\') {
                if (at_ >= size_) {
                    return false;
                }
                const char e = data_[at_++];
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
                        if (at_ + 4 > size_ || !is_valid_hex4(data_ + at_)) {
                            return false;
                        }
                        at_ += 4;
                        break;
                    default:
                        return false;
                }
            }
        }
        return false;
    }

    bool read_number_token(std::string_view* out) noexcept {
        skip_ws();
        const size_t start = at_;
        while (at_ < size_ && is_json_num_char(static_cast<unsigned char>(data_[at_]))) {
            ++at_;
        }
        if (at_ == start) {
            return false;
        }
        *out = std::string_view(data_ + start, at_ - start);
        return true;
    }

    bool skip_value(int depth) noexcept {
        if (depth > 32) {
            return false;
        }
        skip_ws();
        if (at_ >= size_) {
            return false;
        }
        const char c = data_[at_];
        if (c == '{') {
            ++at_;
            skip_ws();
            if (at_ < size_ && data_[at_] == '}') {
                ++at_;
                return true;
            }
            for (;;) {
                if (!skip_string()) {
                    return false;
                }
                skip_ws();
                if (at_ >= size_ || data_[at_] != ':') {
                    return false;
                }
                ++at_;
                if (!skip_value(depth + 1)) {
                    return false;
                }
                skip_ws();
                if (at_ < size_ && data_[at_] == ',') {
                    ++at_;
                    continue;
                }
                if (at_ < size_ && data_[at_] == '}') {
                    ++at_;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            ++at_;
            skip_ws();
            if (at_ < size_ && data_[at_] == ']') {
                ++at_;
                return true;
            }
            for (;;) {
                if (!skip_value(depth + 1)) {
                    return false;
                }
                skip_ws();
                if (at_ < size_ && data_[at_] == ',') {
                    ++at_;
                    continue;
                }
                if (at_ < size_ && data_[at_] == ']') {
                    ++at_;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            return skip_string();
        }
        if (c == 't') {
            return literal("true");
        }
        if (c == 'f') {
            return literal("false");
        }
        if (c == 'n') {
            return literal("null");
        }
        std::string_view num;
        return read_number_token(&num);
    }

    // Typed value readers: validate syntax via skip_value when type mismatches, returning false in
    // `*matched` while keeping the return value true (syntax valid). Returns false only on malformed JSON.
    bool read_u32_field(int depth, uint32_t* out, bool* valid_u32) {
        if (depth > 32) {
            return false;
        }
        skip_ws();
        if (at_ >= size_) {
            return false;
        }
        if (is_json_num_char(static_cast<unsigned char>(data_[at_]))) {
            std::string_view tok;
            if (!read_number_token(&tok)) {
                return false;
            }
            *valid_u32 = parse_u32_token(tok, out);
            return true;
        }
        *valid_u32 = false;
        return skip_value(depth);
    }

    bool read_bool_field(int depth, bool* out, bool* was_bool = nullptr) {
        if (depth > 32) {
            return false;
        }
        skip_ws();
        if (at_ >= size_) {
            return false;
        }
        const char c = data_[at_];
        if (c == 't' && literal("true")) {
            *out = true;
            if (was_bool != nullptr) *was_bool = true;
            return true;
        }
        if (c == 'f' && literal("false")) {
            *out = false;
            if (was_bool != nullptr) *was_bool = true;
            return true;
        }
        *out = false;
        if (was_bool != nullptr) *was_bool = false;
        return skip_value(depth);
    }

    bool read_string_field(int depth, std::string_view* out, std::string* scratch, bool* was_string = nullptr) {
        if (depth > 32) {
            return false;
        }
        skip_ws();
        if (at_ >= size_) {
            return false;
        }
        if (data_[at_] == '"') {
            if (!read_string(out, scratch)) {
                return false;
            }
            if (was_string != nullptr) *was_string = true;
            return true;
        }
        *out = {};
        if (was_string != nullptr) *was_string = false;
        return skip_value(depth);
    }

    std::string malformed_error() const { return "malformed JSON near byte " + std::to_string(abs_pos()); }

    // Iterates object key/value pairs at `depth` (caller already checked depth <= 32 and peek() == '{').
    // Callback signature: bool(std::string_view key, bool* syntax_err).
    template <typename Fn>
    bool for_each_object_member(int depth, Fn&& on_member, bool* syntax_err) {
        if (depth > 32) {
            *syntax_err = true;
            return false;
        }
        skip_ws();
        if (at_ >= size_ || data_[at_] != '{') {
            *syntax_err = true;
            return false;
        }
        ++at_;
        skip_ws();
        if (at_ < size_ && data_[at_] == '}') {
            ++at_;
            return true;
        }
        std::string key_scratch;
        for (;;) {
            std::string_view key;
            if (!read_string(&key, &key_scratch)) {
                *syntax_err = true;
                return false;
            }
            skip_ws();
            if (at_ >= size_ || data_[at_] != ':') {
                *syntax_err = true;
                return false;
            }
            ++at_;
            if (!on_member(key, syntax_err)) {
                return false;
            }
            skip_ws();
            if (at_ < size_ && data_[at_] == ',') {
                ++at_;
                continue;
            }
            if (at_ < size_ && data_[at_] == '}') {
                ++at_;
                return true;
            }
            *syntax_err = true;
            return false;
        }
    }

    // Iterates array elements at `depth` (caller already checked peek() == '[').
    template <typename Fn>
    bool for_each_array_element(int depth, Fn&& on_elem, bool* syntax_err) {
        if (depth > 32) {
            *syntax_err = true;
            return false;
        }
        skip_ws();
        if (at_ >= size_ || data_[at_] != '[') {
            *syntax_err = true;
            return false;
        }
        ++at_;
        skip_ws();
        if (at_ < size_ && data_[at_] == ']') {
            ++at_;
            return true;
        }
        for (;;) {
            if (!on_elem(syntax_err)) {
                return false;
            }
            skip_ws();
            if (at_ < size_ && data_[at_] == ',') {
                ++at_;
                continue;
            }
            if (at_ < size_ && data_[at_] == ']') {
                ++at_;
                return true;
            }
            *syntax_err = true;
            return false;
        }
    }

private:
    const char* data_;
    size_t size_;
    size_t base_offset_;
    size_t at_ = 0;
};

bool vertex_format_from_name(std::string_view name, pso::WgpuVertexFormat* out) {
    using F = pso::WgpuVertexFormat;
    if (name.size() < 5) {
        return false;
    }
    switch (name[0]) {
        case 'f':
            if (name == "float32") { *out = F::Float32; return true; }
            if (name == "float32x2") { *out = F::Float32x2; return true; }
            if (name == "float32x3") { *out = F::Float32x3; return true; }
            if (name == "float32x4") { *out = F::Float32x4; return true; }
            if (name == "float16") { *out = F::Float16; return true; }
            if (name == "float16x2") { *out = F::Float16x2; return true; }
            if (name == "float16x4") { *out = F::Float16x4; return true; }
            return false;
        case 'u':
            if (name[1] == 'n') {
                if (name == "unorm8x4") { *out = F::Unorm8x4; return true; }
                if (name == "unorm8x2") { *out = F::Unorm8x2; return true; }
                if (name == "unorm8") { *out = F::Unorm8; return true; }
                if (name == "unorm16x4") { *out = F::Unorm16x4; return true; }
                if (name == "unorm16x2") { *out = F::Unorm16x2; return true; }
                if (name == "unorm16") { *out = F::Unorm16; return true; }
                if (name == "unorm10-10-10-2") { *out = F::Unorm10_10_10_2; return true; }
                if (name == "unorm8x4-bgra") { *out = F::Unorm8x4Bgra; return true; }
                return false;
            }
            if (name == "uint32") { *out = F::Uint32; return true; }
            if (name == "uint32x2") { *out = F::Uint32x2; return true; }
            if (name == "uint32x3") { *out = F::Uint32x3; return true; }
            if (name == "uint32x4") { *out = F::Uint32x4; return true; }
            if (name == "uint16") { *out = F::Uint16; return true; }
            if (name == "uint16x2") { *out = F::Uint16x2; return true; }
            if (name == "uint16x4") { *out = F::Uint16x4; return true; }
            if (name == "uint8") { *out = F::Uint8; return true; }
            if (name == "uint8x2") { *out = F::Uint8x2; return true; }
            if (name == "uint8x4") { *out = F::Uint8x4; return true; }
            return false;
        case 's':
            if (name[1] == 'n') {
                if (name == "snorm8x4") { *out = F::Snorm8x4; return true; }
                if (name == "snorm8x2") { *out = F::Snorm8x2; return true; }
                if (name == "snorm8") { *out = F::Snorm8; return true; }
                if (name == "snorm16x4") { *out = F::Snorm16x4; return true; }
                if (name == "snorm16x2") { *out = F::Snorm16x2; return true; }
                if (name == "snorm16") { *out = F::Snorm16; return true; }
                return false;
            }
            if (name == "sint32") { *out = F::Sint32; return true; }
            if (name == "sint32x2") { *out = F::Sint32x2; return true; }
            if (name == "sint32x3") { *out = F::Sint32x3; return true; }
            if (name == "sint32x4") { *out = F::Sint32x4; return true; }
            if (name == "sint16") { *out = F::Sint16; return true; }
            if (name == "sint16x2") { *out = F::Sint16x2; return true; }
            if (name == "sint16x4") { *out = F::Sint16x4; return true; }
            if (name == "sint8") { *out = F::Sint8; return true; }
            if (name == "sint8x2") { *out = F::Sint8x2; return true; }
            if (name == "sint8x4") { *out = F::Sint8x4; return true; }
            return false;
        default:
            return false;
    }
}

bool view_dimension_from_name(std::string_view name, GpuTextureViewDimension* out) {
    using D = GpuTextureViewDimension;
    if (name.empty()) {
        return false;
    }
    switch (name[0]) {
        case '2':
            if (name == "2d") { *out = D::Dim2D; return true; }
            if (name == "2d-array" || name == "2d_array") { *out = D::Dim2DArray; return true; }
            return false;
        case 'c':
            if (name == "cube") { *out = D::Cube; return true; }
            if (name == "cube-array" || name == "cube_array") { *out = D::CubeArray; return true; }
            return false;
        case '3':
            if (name == "3d") { *out = D::Dim3D; return true; }
            return false;
        case '1':
            if (name == "1d") { *out = D::Dim1D; return true; }
            return false;
        default:
            return false;
    }
}

bool binding_kind_from_name(std::string_view name, ReflectedBindingKind* out) noexcept {
    if (name.empty()) {
        return false;
    }
    switch (name[0]) {
        case 'u':
            if (name == "uniform") { *out = ReflectedBindingKind::Uniform; return true; }
            return false;
        case 't':
            if (name == "texture") { *out = ReflectedBindingKind::Texture; return true; }
            return false;
        case 's':
            if (name == "sampler") { *out = ReflectedBindingKind::Sampler; return true; }
            if (name == "storage") { *out = ReflectedBindingKind::Storage; return true; }
            if (name == "storage_texture") { *out = ReflectedBindingKind::StorageTexture; return true; }
            return false;
        case 'r':
            if (name == "read_only_storage") { *out = ReflectedBindingKind::ReadOnlyStorage; return true; }
            return false;
        case 'c':
            if (name == "comparison_sampler") { *out = ReflectedBindingKind::ComparisonSampler; return true; }
            return false;
        default:
            return false;
    }
}

// Parsed CB dword fields shared by inner CBV descriptors and depth-1 outer `cbv_index_offset`.
struct ParsedCbDwordFields {
    bool has_cbv_obj = false;
    bool cbv_user_sgpr_ok = false;
    uint32_t user_sgpr = 0;
    bool is_root_desc = false;
    bool is_root_const = false;
    bool has_table_off = false;
    bool table_off_ok = false;
    uint32_t table_byte_offset = 0;
    bool byte_offset_ok = false;
    uint32_t byte_offset = 0;
    bool bit_offset_present = false;
    bool bit_offset_ok = true;
    uint32_t bit_offset = 0;
    bool mask_present = false;
    bool mask_ok = true;
    uint32_t mask = 0xffffffffu;
    bool index_offset_present = false;
    bool index_offset_obj = false;
    bool index_offset_sgpr_ok = false;
    uint32_t index_offset_user_sgpr = 0;
    bool index_offset_stride_ok = false;
    uint32_t index_offset_stride = 0;

    bool apply_fields(uint32_t version, ReflectedCbv* out_cbv, uint32_t* out_user_sgpr,
                      uint32_t* out_table_byte_offset, bool* out_root_table_offset_given,
                      uint32_t* out_byte_offset, uint32_t* out_bit_offset, uint32_t* out_mask,
                      uint32_t* out_index_user_sgpr, uint32_t* out_index_stride) const noexcept {
        if (!has_cbv_obj || !cbv_user_sgpr_ok || !byte_offset_ok || !bit_offset_ok || !mask_ok) {
            return false;
        }
        if (index_offset_present) {
            if (!index_offset_obj || !index_offset_sgpr_ok || !index_offset_stride_ok ||
                !d3d::is_valid_cb_index_stride(index_offset_stride)) {
                return false;
            }
            *out_index_user_sgpr = index_offset_user_sgpr;
            *out_index_stride = index_offset_stride;
        }
        *out_user_sgpr = user_sgpr;
        *out_byte_offset = byte_offset;
        if (bit_offset_present) *out_bit_offset = bit_offset;
        if (mask_present) *out_mask = mask;
        bool ok = true;
        if (is_root_desc && !is_root_const) {
            *out_cbv = ReflectedCbv::RootDescriptor;
            if (has_table_off && version >= kStageReflectionVersionRootTableOffset) {
                ok = table_off_ok;
                if (ok) {
                    *out_table_byte_offset = table_byte_offset;
                }
                *out_root_table_offset_given = ok;
            }
        } else if (is_root_const && !is_root_desc && !has_table_off) {
            *out_cbv = ReflectedCbv::RootConstants;
        } else if (has_table_off && !is_root_desc && !is_root_const) {
            *out_cbv = ReflectedCbv::Table;
            ok = table_off_ok;
            if (ok) {
                *out_table_byte_offset = table_byte_offset;
            }
        } else {
            return false;
        }
        return ok && *out_bit_offset < 32 && *out_mask != 0 && *out_byte_offset % 4 == 0;
    }
};

// Parsed CB dword fields (for CB-indexed heap or lane-indexed window_base), with optional
// mutually exclusive depth-1 `cbv_index_offset` (#663, #2419).
struct ParsedCbDword {
    ParsedCbDwordFields inner{};
    bool cbv_index_offset_present = false;
    bool cbv_index_offset_obj = false;
    bool cbv_index_offset_nested = false;
    bool cbv_index_offset_stride_ok = false;
    uint32_t cbv_index_offset_stride = 0;
    ParsedCbDwordFields outer{};

    bool apply(uint32_t version, ReflectedBindingExt* ext, bool* root_table_offset_given) const noexcept {
        // `index_offset` and `cbv_index_offset` are strictly mutually exclusive on the inner CBV.
        if (inner.index_offset_present && cbv_index_offset_present) {
            return false;
        }
        if (!inner.apply_fields(version, &ext->cbv, &ext->user_sgpr, &ext->table_byte_offset, root_table_offset_given,
                                &ext->cb_byte_offset, &ext->cb_bit_offset, &ext->cb_mask, &ext->cb_index_user_sgpr,
                                &ext->cb_index_stride)) {
            return false;
        }
        if (cbv_index_offset_present) {
            if (!cbv_index_offset_obj || cbv_index_offset_nested || !cbv_index_offset_stride_ok ||
                !d3d::is_valid_cb_index_stride(cbv_index_offset_stride)) {
                return false;
            }
            if (!outer.apply_fields(version, &ext->cb_outer_cbv, &ext->cb_outer_user_sgpr,
                                    &ext->cb_outer_table_byte_offset, &ext->cb_outer_root_table_offset_given,
                                    &ext->cb_outer_byte_offset, &ext->cb_outer_bit_offset, &ext->cb_outer_mask,
                                    &ext->cb_outer_index_user_sgpr, &ext->cb_outer_index_stride)) {
                return false;
            }
            ext->cb_outer_stride = cbv_index_offset_stride;
        }
        return true;
    }
};

bool parse_cb_index_offset_subobject(StreamReader& rd, int depth, ParsedCbDwordFields* cb, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        cb->index_offset_obj = false;
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    cb->index_offset_obj = true;
    uint32_t seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            if (key == "user_sgpr" && (seen & 1u) == 0) {
                seen |= 1u;
                if (!rd.read_u32_field(depth + 1, &cb->index_offset_user_sgpr, &cb->index_offset_sgpr_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "stride" && (seen & 2u) == 0) {
                seen |= 2u;
                if (!rd.read_u32_field(depth + 1, &cb->index_offset_stride, &cb->index_offset_stride_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

bool parse_cbv_subobject(StreamReader& rd, int depth, ParsedCbDwordFields* cb, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    cb->has_cbv_obj = true;
    uint32_t seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            if (key == "user_sgpr" && (seen & 1u) == 0) {
                seen |= 1u;
                if (!rd.read_u32_field(depth + 1, &cb->user_sgpr, &cb->cbv_user_sgpr_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "root_descriptor" && (seen & 2u) == 0) {
                seen |= 2u;
                if (!rd.read_bool_field(depth + 1, &cb->is_root_desc)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "root_constants" && (seen & 4u) == 0) {
                seen |= 4u;
                if (!rd.read_bool_field(depth + 1, &cb->is_root_const)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "table_byte_offset" && (seen & 8u) == 0) {
                seen |= 8u;
                cb->has_table_off = true;
                if (!rd.read_u32_field(depth + 1, &cb->table_byte_offset, &cb->table_off_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

bool try_parse_cb_dword_field_member(StreamReader& rd, int depth, std::string_view key, uint32_t& cb_seen,
                                     ParsedCbDwordFields* cb, bool* syntax_err, bool* out_ok) {
    if (key == "cbv" && (cb_seen & 1u) == 0) {
        cb_seen |= 1u;
        *out_ok = parse_cbv_subobject(rd, depth + 1, cb, syntax_err);
        return true;
    }
    if (key == "byte_offset" && (cb_seen & 2u) == 0) {
        cb_seen |= 2u;
        if (!rd.read_u32_field(depth + 1, &cb->byte_offset, &cb->byte_offset_ok)) {
            *syntax_err = true;
            *out_ok = false;
        } else {
            *out_ok = true;
        }
        return true;
    }
    if (key == "bit_offset" && (cb_seen & 4u) == 0) {
        cb_seen |= 4u;
        cb->bit_offset_present = true;
        if (!rd.read_u32_field(depth + 1, &cb->bit_offset, &cb->bit_offset_ok)) {
            *syntax_err = true;
            *out_ok = false;
        } else {
            *out_ok = true;
        }
        return true;
    }
    if (key == "mask" && (cb_seen & 8u) == 0) {
        cb_seen |= 8u;
        cb->mask_present = true;
        if (!rd.read_u32_field(depth + 1, &cb->mask, &cb->mask_ok)) {
            *syntax_err = true;
            *out_ok = false;
        } else {
            *out_ok = true;
        }
        return true;
    }
    if (key == "index_offset" && (cb_seen & 16u) == 0) {
        cb_seen |= 16u;
        cb->index_offset_present = true;
        *out_ok = parse_cb_index_offset_subobject(rd, depth + 1, cb, syntax_err);
        return true;
    }
    return false;
}

bool parse_cbv_index_offset_subobject(StreamReader& rd, int depth, ParsedCbDword* cb, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        cb->cbv_index_offset_obj = false;
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    cb->cbv_index_offset_obj = true;
    uint32_t seen = 0;
    uint32_t outer_seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            bool ok = true;
            if (try_parse_cb_dword_field_member(rd, depth, key, outer_seen, &cb->outer, syn, &ok)) {
                return ok;
            }
            if (key == "stride" && (seen & 1u) == 0) {
                seen |= 1u;
                if (!rd.read_u32_field(depth + 1, &cb->cbv_index_offset_stride, &cb->cbv_index_offset_stride_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "cbv_index_offset") {
                // Strictly max depth 1: reject nested cbv_index_offset!
                cb->cbv_index_offset_nested = true;
                if (!rd.skip_value(depth + 1)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

// Parse one member of a CB-dword host object (`cbv`, `byte_offset`, `bit_offset`, `mask`,
// `index_offset`, or mutually-exclusive depth-1 `cbv_index_offset`).
// Returns true if `key` was handled as a CB-dword member (and sets *out_ok = false on syntax error).
bool try_parse_cb_dword_member(StreamReader& rd, int depth, std::string_view key, uint32_t& cb_seen,
                               ParsedCbDword* cb, bool* syntax_err, bool* out_ok) {
    if (try_parse_cb_dword_field_member(rd, depth, key, cb_seen, &cb->inner, syntax_err, out_ok)) {
        return true;
    }
    if (key == "cbv_index_offset" && (cb_seen & 32u) == 0) {
        cb_seen |= 32u;
        cb->cbv_index_offset_present = true;
        *out_ok = parse_cbv_index_offset_subobject(rd, depth + 1, cb, syntax_err);
        return true;
    }
    return false;
}

bool parse_stage_params_stream(StreamReader& rd, int depth, const char* field_name,
                               std::vector<ReflectedStageParam>* out, std::string* error, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '[') {
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        *error = std::string(field_name) + " must be an array";
        return false;
    }
    bool semantic_ok = true;
    auto fail_param = [&](std::string msg) {
        if (semantic_ok) {
            *error = std::move(msg);
            semantic_ok = false;
        }
    };
    if (!rd.for_each_array_element(
            depth,
            [&](bool* syn) -> bool {
                rd.skip_ws();
                if (rd.peek() != '{') {
                    if (!rd.skip_value(depth + 1)) {
                        *syn = true;
                        return false;
                    }
                    fail_param(std::string(field_name) + " entries must be objects");
                    return true;
                }
                uint32_t seen = 0;
                uint32_t semantic_reg = 0;
                uint32_t location = 0;
                uint32_t mask = 0;
                bool sem_ok = false;
                bool loc_ok = false;
                bool has_mask = false;
                bool mask_ok = true;
                if (!rd.for_each_object_member(
                        depth + 1,
                        [&](std::string_view key, bool* s2) -> bool {
                            if (key == "semantic_reg" && (seen & 1u) == 0) {
                                seen |= 1u;
                                if (!rd.read_u32_field(depth + 2, &semantic_reg, &sem_ok)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            }
                            if (key == "location" && (seen & 2u) == 0) {
                                seen |= 2u;
                                if (!rd.read_u32_field(depth + 2, &location, &loc_ok)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            }
                            if (key == "mask" && (seen & 4u) == 0) {
                                seen |= 4u;
                                rd.skip_ws();
                                if (rd.peek() == 'n' && rd.literal("null")) {
                                    return true;
                                }
                                has_mask = true;
                                if (!rd.read_u32_field(depth + 2, &mask, &mask_ok)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            }
                            if (!rd.skip_value(depth + 2)) {
                                *s2 = true;
                                return false;
                            }
                            return true;
                        },
                        syn)) {
                    return false;
                }
                if (!sem_ok || semantic_reg > 255u || !loc_ok || location > 0xffffu) {
                    fail_param(std::string(field_name) + " entries need semantic_reg (0..255) and location");
                    return true;
                }
                ReflectedStageParam p;
                p.semantic_reg = static_cast<uint8_t>(semantic_reg);
                p.location = static_cast<uint16_t>(location);
                if (has_mask) {
                    if (!mask_ok || mask > 15u) {
                        fail_param(std::string(field_name) + " mask must be in 0..15");
                        return true;
                    }
                    p.mask = static_cast<uint8_t>(mask);
                    p.has_mask = true;
                }
                if (semantic_ok) {
                    out->push_back(p);
                }
                return true;
            },
            syntax_err)) {
        return false;
    }
    return semantic_ok;
}

// Stack-allocated parsed representation of a binding's `"source": { ... }` object.
// Preserves exact priority order and key-order independence without building a Json DOM.
struct ParsedSource {
    bool is_object = false;
    bool is_null = false;
    size_t member_count = 0;

    bool rt_arena = false; bool ro_pack = false; bool st_spill = false; bool cube_array_lut = false; bool sbuf_stride_table = false;
    bool has_tex_bank_lut = false, has_tex_bank_slot = false, tex_bank_slot_ok = false; uint8_t tex_bank_lut_kind = 0, tex_bank_slot_kind = 0, tex_bank_slot_index = 0;
    uint8_t dyn_heap_part = 0;  // 1 meta, 2 arena, 3 ctx (bindings 24..26); 0 none / unknown

    bool has_sampler_heap = false;
    bool sampler_heap_ok = false;
    uint32_t sh_base = 0, sh_stride = 0, sh_idx = 0, sh_shift = 0;

    bool has_resource_heap = false;
    bool resource_heap_ok = false;
    uint32_t rh_base = 0, rh_stride = 0, rh_idx = 0, rh_shift = 0;

    bool has_cb_sampler_heap = false;
    bool cb_sampler_obj = false;
    ParsedCbDword cb_sampler{};
    bool cb_sampler_shift_ok = false;
    uint32_t cb_sampler_shift = 0;
    bool cb_sampler_stride_ok = true;
    uint32_t cb_sampler_stride = 0;

    bool has_cb_resource_heap = false;
    bool cb_resource_obj = false;
    ParsedCbDword cb_resource{};
    bool cb_resource_shift_ok = false;
    uint32_t cb_resource_shift = 0;
    bool cb_resource_stride_ok = true;
    uint32_t cb_resource_stride = 0;

    bool has_lane_sampler_heap = false;
    bool lane_sampler_obj = false;
    bool lane_sampler_max_ok = false;
    uint32_t lane_sampler_max = 0;
    bool lane_sampler_shift_ok = false;
    uint32_t lane_sampler_shift = 0;
    bool lane_sampler_stride_ok = true;
    uint32_t lane_sampler_stride = 0;
    bool lane_sampler_has_base = false;
    bool lane_sampler_base_obj = false;
    ParsedCbDword lane_sampler_base{};

    bool has_lane_resource_heap = false;
    bool lane_resource_obj = false;
    bool lane_resource_max_ok = false;
    uint32_t lane_resource_max = 0;
    bool lane_resource_shift_ok = false;
    uint32_t lane_resource_shift = 0;
    bool lane_resource_stride_ok = true;
    uint32_t lane_resource_stride = 0;
    bool lane_resource_has_base = false;
    bool lane_resource_base_obj = false;
    ParsedCbDword lane_resource_base{};

    bool has_inline_sampler = false;
    bool inline_sampler_ok = false;
    uint32_t sampler_words[4] = {0, 0, 0, 0};

    bool has_unresolved = false;
    bool unresolved_marked = false;
    bool unresolved_has_reason_str = false;
    uint16_t unresolved_reason_len = 0;
    char unresolved_reason_buf[kMaxUnresolvedReasonBytes] = {};
    bool has_index_chain = false;
    uint32_t index_chain = 0;  // dyn_index::reflected_chain id (0: malformed or pool full)

    bool has_static_sampler = false;
    bool static_sampler_ok = false;
    uint32_t static_sampler = 0;

    bool user_sgpr_ok = false;
    uint32_t user_sgpr = 0;
    bool root_constants = false;
    bool root_descriptor = false;
    bool has_table_byte_offset = false;
    bool table_byte_offset_ok = false;
    uint32_t table_byte_offset = 0;
};

bool parse_heap_subobject(StreamReader& rd, int depth, uint32_t* base_sgpr, uint32_t* stride, uint32_t* idx_sgpr,
                          uint32_t* shift, bool* valid_out, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        *valid_out = false;
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    uint32_t seen = 0;
    bool base_ok = false, stride_ok = false, idx_ok = false, shift_ok = false, has_idx_obj = false;
    if (!rd.for_each_object_member(
            depth,
            [&](std::string_view key, bool* syn) -> bool {
                if (key == "base_user_sgpr" && (seen & 1u) == 0) {
                    seen |= 1u;
                    if (!rd.read_u32_field(depth + 1, base_sgpr, &base_ok)) {
                        *syn = true;
                        return false;
                    }
                    return true;
                }
                if (key == "stride" && (seen & 2u) == 0) {
                    seen |= 2u;
                    if (!rd.read_u32_field(depth + 1, stride, &stride_ok)) {
                        *syn = true;
                        return false;
                    }
                    return true;
                }
                if (key == "index" && (seen & 4u) == 0) {
                    seen |= 4u;
                    rd.skip_ws();
                    if (rd.peek() != '{') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        return true;
                    }
                    has_idx_obj = true;
                    uint32_t iseen = 0;
                    return rd.for_each_object_member(
                        depth + 1,
                        [&](std::string_view ikey, bool* s2) -> bool {
                            if (ikey == "user_sgpr" && (iseen & 1u) == 0) {
                                iseen |= 1u;
                                if (!rd.read_u32_field(depth + 2, idx_sgpr, &idx_ok)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            }
                            if (ikey == "shift" && (iseen & 2u) == 0) {
                                iseen |= 2u;
                                if (!rd.read_u32_field(depth + 2, shift, &shift_ok)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            }
                            if (!rd.skip_value(depth + 2)) {
                                *s2 = true;
                                return false;
                            }
                            return true;
                        },
                        syn);
                }
                if (!rd.skip_value(depth + 1)) {
                    *syn = true;
                    return false;
                }
                return true;
            },
            syntax_err)) {
        return false;
    }
    *valid_out = has_idx_obj && base_ok && stride_ok && idx_ok && shift_ok && (*shift < 32u);
    return true;
}

bool parse_cb_heap_subobject(StreamReader& rd, int depth, bool* is_obj, ParsedCbDword* cb, bool* shift_ok,
                             uint32_t* shift, bool* stride_ok, uint32_t* stride, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        *is_obj = false;
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    *is_obj = true;
    uint32_t seen = 0;
    uint32_t cb_seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            bool ok = true;
            if (try_parse_cb_dword_member(rd, depth, key, cb_seen, cb, syn, &ok)) {
                return ok;
            }
            if (key == "shift" && (seen & 1u) == 0) {
                seen |= 1u;
                if (!rd.read_u32_field(depth + 1, shift, shift_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "stride" && (seen & 2u) == 0) {
                seen |= 2u;
                if (!rd.read_u32_field(depth + 1, stride, stride_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

bool parse_lane_heap_subobject(StreamReader& rd, int depth, bool* is_obj, bool* max_ok, uint32_t* max_count,
                               bool* shift_ok, uint32_t* shift, bool* stride_ok, uint32_t* stride, bool* has_base,
                               bool* base_obj, ParsedCbDword* base_cb, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        *is_obj = false;
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    *is_obj = true;
    uint32_t seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            if (key == "max_count" && (seen & 1u) == 0) {
                seen |= 1u;
                if (!rd.read_u32_field(depth + 1, max_count, max_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "shift" && (seen & 2u) == 0) {
                seen |= 2u;
                if (!rd.read_u32_field(depth + 1, shift, shift_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "stride" && (seen & 4u) == 0) {
                seen |= 4u;
                if (!rd.read_u32_field(depth + 1, stride, stride_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "window_base" && (seen & 8u) == 0) {
                seen |= 8u;
                *has_base = true;
                rd.skip_ws();
                if (rd.peek() != '{') {
                    *base_obj = false;
                    if (!rd.skip_value(depth + 1)) {
                        *syn = true;
                        return false;
                    }
                    return true;
                }
                *base_obj = true;
                uint32_t cb_seen = 0;
                return rd.for_each_object_member(
                    depth + 1,
                    [&](std::string_view bkey, bool* s2) -> bool {
                        bool ok = true;
                        if (try_parse_cb_dword_member(rd, depth + 1, bkey, cb_seen, base_cb, s2, &ok)) {
                            return ok;
                        }
                        if (!rd.skip_value(depth + 2)) {
                            *s2 = true;
                            return false;
                        }
                        return true;
                    },
                    syn);
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

bool parse_source_object(StreamReader& rd, int depth, ParsedSource* src, std::string* scratch, bool* syntax_err) {
    rd.skip_ws();
    if (rd.peek() != '{') {
        src->is_object = false;
        if (rd.peek() == 'n' && rd.literal("null")) {
            src->is_null = true;
            return true;
        }
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        return true;
    }
    src->is_object = true;
    uint32_t seen = 0;
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            ++src->member_count;
            // Fast path: table / root_descriptor / root_constants sources are ~95% of all bindings.
            if (key == "user_sgpr" && (seen & (1u << 0)) == 0) {
                seen |= (1u << 0);
                if (!rd.read_u32_field(depth + 1, &src->user_sgpr, &src->user_sgpr_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "table_byte_offset" && (seen & (1u << 1)) == 0) {
                seen |= (1u << 1);
                src->has_table_byte_offset = true;
                if (!rd.read_u32_field(depth + 1, &src->table_byte_offset, &src->table_byte_offset_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "root_constants" && (seen & (1u << 2)) == 0) {
                seen |= (1u << 2);
                if (!rd.read_bool_field(depth + 1, &src->root_constants)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "root_descriptor" && (seen & (1u << 3)) == 0) {
                seen |= (1u << 3);
                if (!rd.read_bool_field(depth + 1, &src->root_descriptor)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "static_sampler" && (seen & (1u << 4)) == 0) {
                seen |= (1u << 4);
                src->has_static_sampler = true;
                if (!rd.read_u32_field(depth + 1, &src->static_sampler, &src->static_sampler_ok)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "rt_arena" && (seen & (1u << 5)) == 0) {
                seen |= (1u << 5);
                if (!rd.read_bool_field(depth + 1, &src->rt_arena)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (key == "dyn_heap" && (seen & (1u << 16)) == 0) {
                seen |= (1u << 16);
                std::string_view part;
                if (!rd.read_string_field(depth + 1, &part, scratch)) {
                    *syn = true;
                    return false;
                }
                src->dyn_heap_part = part == "meta" ? 1u : part == "arena" ? 2u : part == "ctx" ? 3u : part == "arena1" ? 4u : part == "arena2" ? 5u : part == "arena3" ? 6u : 0u;
                return true;
            }
            if (key == "index_chain" && (seen & (1u << 17)) == 0) {  // #2419, gpu/dyn_index_join.h
                seen |= (1u << 17);
                rd.skip_ws();
                const size_t from = rd.pos();
                dyn_index::ReflectedChain chain;
                std::string chain_err;
                if (!rd.skip_value(depth + 1)) { *syn = true; return false; }
                src->has_index_chain = true;
                if (dyn_index::parse_reflected_chain(rd.slice(from, rd.pos()), &chain, &chain_err)) {
                    src->index_chain = dyn_index::intern_reflected_chain(chain);
                }
                return true;
            }
            if (key == "ro_pack" && (seen & (1u << 14)) == 0) { seen |= (1u << 14); if (!rd.read_bool_field(depth + 1, &src->ro_pack)) { *syn = true; return false; } return true; }
            if (key == "st_spill" && (seen & (1u << 15)) == 0) { seen |= (1u << 15); if (!rd.read_bool_field(depth + 1, &src->st_spill)) { *syn = true; return false; } return true; }
            if (key == "cube_array_lut" && (seen & (1u << 18)) == 0) { seen |= (1u << 18); if (!rd.read_bool_field(depth + 1, &src->cube_array_lut)) { *syn = true; return false; } return true; }
            if (key == "sbuf_stride_table" && (seen & (1u << 21)) == 0) { seen |= (1u << 21); if (!rd.read_bool_field(depth + 1, &src->sbuf_stride_table)) { *syn = true; return false; } return true; }
            if (tex_bank_heap::try_parse_source_key(rd, depth, key, seen, scratch, *src, syn)) return !*syn;
            if (key == "sampler_heap" && (seen & (1u << 6)) == 0) {
                seen |= (1u << 6);
                src->has_sampler_heap = true;
                return parse_heap_subobject(rd, depth + 1, &src->sh_base, &src->sh_stride, &src->sh_idx, &src->sh_shift,
                                            &src->sampler_heap_ok, syn);
            }
            if (key == "resource_heap" && (seen & (1u << 7)) == 0) {
                seen |= (1u << 7);
                src->has_resource_heap = true;
                return parse_heap_subobject(rd, depth + 1, &src->rh_base, &src->rh_stride, &src->rh_idx, &src->rh_shift,
                                            &src->resource_heap_ok, syn);
            }
            if (key == "cbv_indexed_sampler_heap" && (seen & (1u << 8)) == 0) {
                seen |= (1u << 8);
                src->has_cb_sampler_heap = true;
                return parse_cb_heap_subobject(rd, depth + 1, &src->cb_sampler_obj, &src->cb_sampler,
                                               &src->cb_sampler_shift_ok, &src->cb_sampler_shift,
                                               &src->cb_sampler_stride_ok, &src->cb_sampler_stride, syn);
            }
            if (key == "cbv_indexed_resource_heap" && (seen & (1u << 9)) == 0) {
                seen |= (1u << 9);
                src->has_cb_resource_heap = true;
                return parse_cb_heap_subobject(rd, depth + 1, &src->cb_resource_obj, &src->cb_resource,
                                               &src->cb_resource_shift_ok, &src->cb_resource_shift,
                                               &src->cb_resource_stride_ok, &src->cb_resource_stride, syn);
            }
            if (key == "lane_indexed_sampler_heap" && (seen & (1u << 10)) == 0) {
                seen |= (1u << 10);
                src->has_lane_sampler_heap = true;
                return parse_lane_heap_subobject(rd, depth + 1, &src->lane_sampler_obj, &src->lane_sampler_max_ok,
                                                 &src->lane_sampler_max, &src->lane_sampler_shift_ok,
                                                 &src->lane_sampler_shift, &src->lane_sampler_stride_ok,
                                                 &src->lane_sampler_stride, &src->lane_sampler_has_base,
                                                 &src->lane_sampler_base_obj, &src->lane_sampler_base, syn);
            }
            if (key == "lane_indexed_resource_heap" && (seen & (1u << 11)) == 0) {
                seen |= (1u << 11);
                src->has_lane_resource_heap = true;
                return parse_lane_heap_subobject(rd, depth + 1, &src->lane_resource_obj, &src->lane_resource_max_ok,
                                                 &src->lane_resource_max, &src->lane_resource_shift_ok,
                                                 &src->lane_resource_shift, &src->lane_resource_stride_ok,
                                                 &src->lane_resource_stride, &src->lane_resource_has_base,
                                                 &src->lane_resource_base_obj, &src->lane_resource_base, syn);
            }
            if (key == "inline_sampler" && (seen & (1u << 12)) == 0) {
                seen |= (1u << 12);
                src->has_inline_sampler = true;
                rd.skip_ws();
                if (rd.peek() != '{') {
                    if (!rd.skip_value(depth + 1)) {
                        *syn = true;
                        return false;
                    }
                    return true;
                }
                bool saw_sdwords = false;
                bool words_ok = false;
                if (!rd.for_each_object_member(
                        depth + 1,
                        [&](std::string_view ikey, bool* s2) -> bool {
                            if (ikey == "sdwords" && !saw_sdwords) {
                                saw_sdwords = true;
                                rd.skip_ws();
                                if (rd.peek() != '[') {
                                    if (!rd.skip_value(depth + 2)) {
                                        *s2 = true;
                                        return false;
                                    }
                                    return true;
                                }
                                size_t count = 0;
                                bool all_ok = true;
                                if (!rd.for_each_array_element(
                                        depth + 2,
                                        [&](bool* s3) -> bool {
                                            uint32_t w = 0;
                                            bool wok = false;
                                            if (!rd.read_u32_field(depth + 3, &w, &wok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (count < 4 && wok) {
                                                src->sampler_words[count] = w;
                                            } else {
                                                all_ok = false;
                                            }
                                            ++count;
                                            return true;
                                        },
                                        s2)) {
                                    return false;
                                }
                                words_ok = all_ok && count == 4;
                                return true;
                            }
                            if (!rd.skip_value(depth + 2)) {
                                *s2 = true;
                                return false;
                            }
                            return true;
                        },
                        syn)) {
                    return false;
                }
                src->inline_sampler_ok = saw_sdwords && words_ok;
                return true;
            }
            if (key == "unresolved" && (seen & (1u << 13)) == 0) {
                seen |= (1u << 13);
                src->has_unresolved = true;
                rd.skip_ws();
                const char c = rd.peek();
                if (c == 't' && rd.literal("true")) {
                    src->unresolved_marked = true;
                    src->unresolved_has_reason_str = false;
                    src->unresolved_reason_len = 0;
                    return true;
                }
                if (c == 'f' && rd.literal("false")) {
                    src->unresolved_marked = false;
                    return true;
                }
                if (c == '"') {
                    std::string_view reason;
                    if (!rd.read_string(&reason, scratch)) {
                        *syn = true;
                        return false;
                    }
                    src->unresolved_marked = !reason.empty();
                    if (!reason.empty()) {
                        src->unresolved_has_reason_str = true;
                        const size_t n = std::min(reason.size(), kMaxUnresolvedReasonBytes);
                        std::memcpy(src->unresolved_reason_buf, reason.data(), n);
                        src->unresolved_reason_len = static_cast<uint16_t>(n);
                    }
                    return true;
                }
                if (!rd.skip_value(depth + 1)) {
                    *syn = true;
                    return false;
                }
                return true;
            }
            if (!rd.skip_value(depth + 1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        syntax_err);
}

bool apply_parsed_binding_source(uint32_t version, const ParsedSource& psrc, ReflectedBinding* r, std::string* err) {
    if (psrc.cube_array_lut) { if (psrc.member_count != 1 || r->kind != ReflectedBindingKind::ReadOnlyStorage) { *err = "cube_array_lut must stand alone on read_only_storage"; return false; } r->source = ReflectedSource::CubeArrayLut; return true; }
    if (psrc.sbuf_stride_table) { if (psrc.member_count != 1 || r->kind != ReflectedBindingKind::Uniform) { *err = "sbuf_stride_table must stand alone on uniform"; return false; } r->source = ReflectedSource::SbufStrideTable; return true; }
    if (const int tb = tex_bank_heap::try_apply_parsed_source(psrc, r, err, ReflectedSource::TexBankLut, ReflectedSource::TexBankSlot, ReflectedBindingKind::ReadOnlyStorage, ReflectedBindingKind::Uniform); tb != 0) return tb > 0;
    if (psrc.has_index_chain) {  // a dynamic_offset_unbounded texture / sampler with its index chain
        if (version < kStageReflectionVersionUnresolved || psrc.member_count != 1 ||
            (r->kind != ReflectedBindingKind::Texture && r->kind != ReflectedBindingKind::Sampler &&
             r->kind != ReflectedBindingKind::ComparisonSampler)) {
            *err = "an index_chain source stands alone, on a texture or sampler, version >= 3";
            return false;
        }
        r->source = ReflectedSource::Unresolved;
        r->set_unresolved_reason("dynamic_offset_unbounded");
        if (psrc.index_chain != 0) r->set_index_chain(psrc.index_chain);
        return true;
    }
    if (psrc.has_unresolved) {
        if (version < kStageReflectionVersionUnresolved || !psrc.unresolved_marked || psrc.member_count != 1) {
            *err = "unresolved source needs \"unresolved\": true or a reason string, and version >= 3";
            return false;
        }
        if (r->kind == ReflectedBindingKind::Storage || r->kind == ReflectedBindingKind::StorageTexture) {
            *err = std::string("a ") +
                   (r->kind == ReflectedBindingKind::Storage ? "storage" : "storage_texture") +
                   " binding cannot have an unresolved source";
            return false;
        }
        r->source = ReflectedSource::Unresolved;
        if (psrc.unresolved_has_reason_str) {
            r->set_unresolved_reason(std::string_view(psrc.unresolved_reason_buf, psrc.unresolved_reason_len));
        } else {
            r->unresolved_reason_kind = UnresolvedReasonKind::Unspecified;
            r->set_unresolved_reason_id(0);
        }
        return true;
    }
    if (psrc.has_sampler_heap || psrc.has_resource_heap) {
        const bool sampler_heap = psrc.has_sampler_heap;
        r->source = sampler_heap ? ReflectedSource::SamplerHeap : ReflectedSource::ResourceHeap;
        const bool ok = sampler_heap ? psrc.sampler_heap_ok : psrc.resource_heap_ok;
        if (!ok) {
            *err = std::string(sampler_heap ? "sampler_heap" : "resource_heap") +
                   " needs base_user_sgpr, stride and index {user_sgpr, shift}";
            return false;
        }
        ReflectedBindingExt ext{};
        ext.heap_base_sgpr = sampler_heap ? psrc.sh_base : psrc.rh_base;
        ext.heap_stride = sampler_heap ? psrc.sh_stride : psrc.rh_stride;
        ext.heap_index_sgpr = sampler_heap ? psrc.sh_idx : psrc.rh_idx;
        ext.heap_shift = sampler_heap ? psrc.sh_shift : psrc.rh_shift;
        r->set_extended(ext);
        return true;
    }
    if (psrc.has_cb_sampler_heap || psrc.has_cb_resource_heap) {
        const bool sampler_cb = psrc.has_cb_sampler_heap;
        const char* name = sampler_cb ? "cbv_indexed_sampler_heap" : "cbv_indexed_resource_heap";
        r->source = sampler_cb ? ReflectedSource::CbvIndexedSamplerHeap : ReflectedSource::CbvIndexedResourceHeap;
        const bool is_obj = sampler_cb ? psrc.cb_sampler_obj : psrc.cb_resource_obj;
        const ParsedCbDword& cb = sampler_cb ? psrc.cb_sampler : psrc.cb_resource;
        const bool shift_ok = sampler_cb ? psrc.cb_sampler_shift_ok : psrc.cb_resource_shift_ok;
        const uint32_t shift = sampler_cb ? psrc.cb_sampler_shift : psrc.cb_resource_shift;
        const bool stride_ok = sampler_cb ? psrc.cb_sampler_stride_ok : psrc.cb_resource_stride_ok;
        const uint32_t stride = sampler_cb ? psrc.cb_sampler_stride : psrc.cb_resource_stride;
        ReflectedBindingExt ext{};
        bool root_tbl_given = false;
        const bool ok = is_obj && cb.apply(version, &ext, &root_tbl_given) && shift_ok && stride_ok && shift < 32u;
        if (!ok) {
            *err = std::string(name) +
                   " needs cbv {user_sgpr, root_descriptor | table_byte_offset | root_constants}, a dword-aligned "
                   "byte_offset, shift < 32 and (optional) bit_offset < 32, non-zero mask, stride, and at most one of "
                   "index_offset {user_sgpr, stride} or cbv_index_offset {cbv, byte_offset, stride, ...}";
            return false;
        }
        ext.heap_shift = shift;
        ext.heap_stride = stride;
        r->root_table_offset_given = root_tbl_given;
        r->set_extended(ext);
        return true;
    }
    if (psrc.has_lane_sampler_heap || psrc.has_lane_resource_heap) {
        const bool sampler_lane = psrc.has_lane_sampler_heap;
        const char* name = sampler_lane ? "lane_indexed_sampler_heap" : "lane_indexed_resource_heap";
        r->source = sampler_lane ? ReflectedSource::LaneIndexedSamplerHeap : ReflectedSource::LaneIndexedResourceHeap;
        const bool is_obj = sampler_lane ? psrc.lane_sampler_obj : psrc.lane_resource_obj;
        const bool max_ok = sampler_lane ? psrc.lane_sampler_max_ok : psrc.lane_resource_max_ok;
        const uint32_t max_c = sampler_lane ? psrc.lane_sampler_max : psrc.lane_resource_max;
        const bool shift_ok = sampler_lane ? psrc.lane_sampler_shift_ok : psrc.lane_resource_shift_ok;
        const uint32_t shift = sampler_lane ? psrc.lane_sampler_shift : psrc.lane_resource_shift;
        const bool stride_ok = sampler_lane ? psrc.lane_sampler_stride_ok : psrc.lane_resource_stride_ok;
        const uint32_t stride = sampler_lane ? psrc.lane_sampler_stride : psrc.lane_resource_stride;
        const bool has_base = sampler_lane ? psrc.lane_sampler_has_base : psrc.lane_resource_has_base;
        const bool base_obj = sampler_lane ? psrc.lane_sampler_base_obj : psrc.lane_resource_base_obj;
        const ParsedCbDword& base_cb = sampler_lane ? psrc.lane_sampler_base : psrc.lane_resource_base;
        ReflectedBindingExt ext{};
        bool root_tbl_given = false;
        bool ok =
            is_obj && max_ok && shift_ok && stride_ok && max_c != 0 && max_c <= kMaxLaneIndexedWindow && shift < 32u;
        if (ok && has_base) {
            ext.lane_has_window_base = true;
            ok = base_obj && base_cb.apply(version, &ext, &root_tbl_given);
        }
        if (!ok) {
            *err = std::string(name) + " needs max_count in 1.." + std::to_string(kMaxLaneIndexedWindow) +
                   ", shift < 32, (optional) stride and (optional) window_base {cbv {user_sgpr, root_descriptor | "
                   "table_byte_offset | root_constants}, a dword-aligned byte_offset, bit_offset < 32, non-zero mask, "
                   "(optional) index_offset or cbv_index_offset}";
            return false;
        }
        ext.lane_max_count = max_c;
        ext.heap_shift = shift;
        ext.heap_stride = stride;
        r->root_table_offset_given = root_tbl_given;
        r->set_extended(ext);
        return true;
    }
    if (psrc.has_inline_sampler) {
        r->source = ReflectedSource::InlineSampler;
        if (!psrc.inline_sampler_ok) {
            *err = "inline_sampler needs sdwords: four 32-bit unsigned integers";
            return false;
        }
        r->set_sampler_words(psrc.sampler_words);
        return true;
    }
    if (psrc.has_static_sampler) {
        r->source = ReflectedSource::StaticSampler;
        if (!psrc.static_sampler_ok) {
            *err = "bad static_sampler";
            return false;
        }
        r->set_static_sampler(psrc.static_sampler);
        return true;
    }
    if (!psrc.user_sgpr_ok) {
        *err = "source needs user_sgpr";
        return false;
    }
    if (psrc.root_constants) {
        if (psrc.root_descriptor || psrc.has_table_byte_offset) {
            *err = "source cannot combine root_constants with root_descriptor or table_byte_offset";
            return false;
        }
        r->source = ReflectedSource::RootConstants;
        r->set_user_sgpr(psrc.user_sgpr);
        return true;
    }
    if (psrc.root_descriptor) {
        r->source = ReflectedSource::RootDescriptor;
        r->set_user_sgpr(psrc.user_sgpr);
        if (version >= kStageReflectionVersionRootTableOffset && psrc.has_table_byte_offset) {
            if (!psrc.table_byte_offset_ok) {
                *err = "bad root_descriptor table_byte_offset";
                return false;
            }
            r->set_table_byte_offset(psrc.table_byte_offset);
            r->root_table_offset_given = true;
        }
        return true;
    }
    if (psrc.has_table_byte_offset && psrc.table_byte_offset_ok) {
        r->source = ReflectedSource::Table;
        r->set_user_sgpr(psrc.user_sgpr);
        r->set_table_byte_offset(psrc.table_byte_offset);
        return true;
    }
    *err = "source needs table_byte_offset, root_constants or root_descriptor";
    return false;
}

struct StageParseScratch {
    std::vector<ReflectedVertexInput> vertex_inputs;
    std::vector<ReflectedBinding> bindings;
    std::vector<ReflectedBinding> ro_pack_entries;
    std::vector<ReflectedBinding> st_spill_entries;
    std::vector<ReflectedStageParam> vs_outputs;
    std::vector<ReflectedStageParam> ps_inputs;
    std::vector<rt_residency::AddressSource> address_sources;
    std::string str;

    void clear_stage() noexcept {
        vertex_inputs.clear();
        bindings.clear();
        ro_pack_entries.clear();
        st_spill_entries.clear();
        vs_outputs.clear();
        ps_inputs.clear();
        address_sources.clear();
    }
};

bool parse_stage_stream(StreamReader& rd, int depth, uint32_t version, StageParseScratch& st_scratch,
                        StageReflection* out, std::string* error, bool* syntax_err) {
    st_scratch.clear_stage();
    rd.skip_ws();
    if (rd.peek() != '{') {
        if (!rd.skip_value(depth)) {
            *syntax_err = true;
            return false;
        }
        *error = "unknown stage \"\"";
        return false;
    }

    uint32_t seen = 0;
    bool stage_valid = false;
    std::string bad_stage_name;
    bool has_stage_field = false;
    std::string& scratch = st_scratch.str;
    std::string pending_stage_err;  // deferred semantic error if "stage" itself turns out invalid
    bool has_pending_err = false;

    auto set_err = [&](std::string msg) {
        if (!has_pending_err) {
            pending_stage_err = std::move(msg);
            has_pending_err = true;
        }
    };

    if (!rd.for_each_object_member(
            depth,
            [&](std::string_view key, bool* syn) -> bool {
                if (key == "stage" && (seen & (1u << 0)) == 0) {
                    seen |= (1u << 0);
                    has_stage_field = true;
                    std::string_view st;
                    bool is_str = false;
                    if (!rd.read_string_field(depth + 1, &st, &scratch, &is_str)) {
                        *syn = true;
                        return false;
                    }
                    if (is_str && st == "vertex") {
                        out->stage = ReflectedStage::Vertex;
                        stage_valid = true;
                    } else if (is_str && (st == "fragment" || st == "pixel")) {
                        out->stage = ReflectedStage::Fragment;
                        stage_valid = true;
                    } else if (is_str && st == "compute") {
                        out->stage = ReflectedStage::Compute;
                        stage_valid = true;
                    } else {
                        bad_stage_name.assign(is_str ? st : std::string_view{});
                    }
                    return true;
                }
                if (key == "mesh_output" && (seen & (1u << 1)) == 0) {
                    seen |= (1u << 1);
                    rd.skip_ws();
                    if (rd.peek() != '{') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        set_err("mesh_output needs max_vertices and max_primitives in 1..256 and vertex_words 4 + 4 * n (n <= " +
                                std::to_string(bridge::kMaxMeshAttributes) + ")");
                        return true;
                    }
                    bridge::MeshOutputLayout& m = out->mesh_output;
                    uint32_t mseen = 0;
                    bool mv_ok = false, mp_ok = false, vw_ok = false, root_len_phase = false;
                    if (!rd.for_each_object_member(
                            depth + 1,
                            [&](std::string_view mkey, bool* s2) -> bool {
                                // Each field once; root_len_phase (ROADMAP N2) is optional.
                                const uint32_t bit = mkey == "max_vertices"     ? 1u
                                                     : mkey == "max_primitives" ? 2u
                                                     : mkey == "vertex_words"   ? 4u
                                                     : mkey == "root_len_phase" ? 8u
                                                                                : 0u;
                                if (bit != 0 && (mseen & bit) == 0) {
                                    mseen |= bit;
                                    uint32_t* field = bit == 1u ? &m.max_vertices : bit == 2u ? &m.max_primitives : &m.vertex_words;
                                    bool* ok = bit == 1u ? &mv_ok : bit == 2u ? &mp_ok : &vw_ok;
                                    *s2 = !(bit == 8u ? rd.read_bool_field(depth + 2, &root_len_phase)
                                                      : rd.read_u32_field(depth + 2, field, ok));
                                    return !*s2;
                                }
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            },
                            syn)) {
                        return false;
                    }
                    if (!mv_ok || !mp_ok || !vw_ok || !bridge::valid_mesh_output_layout(m)) {
                        set_err("mesh_output needs max_vertices and max_primitives in 1..256 and vertex_words 4 + 4 * n (n <= " +
                                std::to_string(bridge::kMaxMeshAttributes) + ")");
                    } else {
                        out->has_mesh_output = true;
                        out->mesh_root_len_phase = root_len_phase;
                    }
                    return true;
                }
                if (key == "rt_arena" && (seen & (1u << 2)) == 0) {
                    seen |= (1u << 2);
                    bool v = false;
                    if (!rd.read_bool_field(depth + 1, &v)) {
                        *syn = true;
                        return false;
                    }
                    if (v) {
                        out->rt_arena_mask |= 0x3fu;
                    }
                    return true;
                }
                if (key == "rect_list_expanded" && (seen & (1u << 9)) == 0) {
                    seen |= (1u << 9);
                    bool v = false;
                    bool was_bool = false;
                    if (!rd.read_bool_field(depth + 1, &v, &was_bool)) {
                        *syn = true;
                        return false;
                    }
                    if (!was_bool) {
                        set_err("rect_list_expanded must be a boolean");
                        return true;
                    }
                    out->rect_list_expanded = v;
                    return true;
                }
                if (key == "ro_pack" && (seen & (1u << 8)) == 0) {
                    seen |= (1u << 8);
                    rd.skip_ws();
                    const char pc = rd.peek();
                    if (pc == 'n' && rd.literal("null")) {
                        return true;
                    }
                    if (pc == 't' && rd.literal("true")) {
                        out->has_ro_pack = true;
                        return true;
                    }
                    if (pc == 'f' && rd.literal("false")) {
                        return true;
                    }
                    if (pc != '{') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        set_err("ro_pack must be an object, boolean, or null");
                        return true;
                    }
                    uint32_t rp_seen = 0;
                    uint32_t rp_group = ro_pack::kBindGroup;
                    uint32_t rp_binding = ro_pack::kBindBuffer;
                    bool rp_group_ok = true;
                    bool rp_binding_ok = true;
                    if (!rd.for_each_object_member(
                            depth + 1,
                            [&](std::string_view rkey, bool* s2) -> bool {
                                if (rkey == "group" && (rp_seen & 1u) == 0) {
                                    rp_seen |= 1u;
                                    if (!rd.read_u32_field(depth + 2, &rp_group, &rp_group_ok)) {
                                        *s2 = true;
                                        return false;
                                    }
                                    return true;
                                }
                                if (rkey == "binding" && (rp_seen & 2u) == 0) {
                                    rp_seen |= 2u;
                                    if (!rd.read_u32_field(depth + 2, &rp_binding, &rp_binding_ok)) {
                                        *s2 = true;
                                        return false;
                                    }
                                    return true;
                                }
                                if (rkey == "direct" && (rp_seen & 8u) == 0) {
                                    rp_seen |= 8u;  // [40, 41, ...]: alternates of ro_pack_direct.h
                                    return rd.for_each_array_element(
                                        depth + 2,
                                        [&](bool* s3) -> bool {
                                            uint32_t b = 0;
                                            bool b_ok = false;
                                            if (!rd.read_u32_field(depth + 3, &b, &b_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (!b_ok || out->ro_pack_direct >= ro_pack_direct::kMaxDirect ||
                                                b != ro_pack_direct::kBindBase + out->ro_pack_direct) {
                                                set_err("ro_pack.direct must list bindings 40.. in order");
                                            } else {
                                                ++out->ro_pack_direct;
                                            }
                                            return true;
                                        },
                                        s2);
                                }
                                if (rkey == "entries" && (rp_seen & 4u) == 0) {
                                    rp_seen |= 4u;
                                    rd.skip_ws();
                                    if (rd.peek() != '[') {
                                        if (!rd.skip_value(depth + 2)) {
                                            *s2 = true;
                                            return false;
                                        }
                                        set_err("ro_pack.entries must be an array");
                                        return true;
                                    }
                                    return rd.for_each_array_element(
                                        depth + 2,
                                        [&](bool* s3) -> bool {
                                            rd.skip_ws();
                                            if (rd.peek() != '{') {
                                                if (!rd.skip_value(depth + 3)) {
                                                    *s3 = true;
                                                    return false;
                                                }
                                                set_err("ro_pack entry must be an object");
                                                return true;
                                            }
                                            ReflectedBinding entry{};
                                            ParsedSource esrc{};
                                            uint32_t eseen = 0;
                                            uint32_t slot_val = 0;
                                            bool slot_ok = false;
                                            bool kind_ok = false;
                                            uint32_t min_sz = 0;
                                            bool min_sz_ok = true;
                                            bool has_source_field = false;
                                            if (!rd.for_each_object_member(
                                                    depth + 3,
                                                    [&](std::string_view ekey, bool* s4) -> bool {
                                                        if (ekey == "slot" && (eseen & 1u) == 0) {
                                                            eseen |= 1u;
                                                            if (!rd.read_u32_field(depth + 4, &slot_val, &slot_ok)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "kind" && (eseen & 2u) == 0) {
                                                            eseen |= 2u;
                                                            std::string_view kv;
                                                            if (!rd.read_string_field(depth + 4, &kv, &scratch)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            if (binding_kind_from_name(kv, &entry.kind)) {
                                                                kind_ok = true;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "min_binding_size_bytes" && (eseen & 4u) == 0) {
                                                            eseen |= 4u;
                                                            if (!rd.read_u32_field(depth + 4, &min_sz, &min_sz_ok)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "source" && (eseen & 8u) == 0) {
                                                            eseen |= 8u;
                                                            has_source_field = true;
                                                            return parse_source_object(rd, depth + 4, &esrc, &scratch,
                                                                                       s4);
                                                        }
                                                        if (!rd.skip_value(depth + 4)) {
                                                            *s4 = true;
                                                            return false;
                                                        }
                                                        return true;
                                                    },
                                                    s3)) {
                                                return false;
                                            }
                                            if (!slot_ok || slot_val >= ro_pack::kMaxEntries) {
                                                set_err("ro_pack entry slot out of range");
                                                return true;
                                            }
                                            if (!kind_ok || (entry.kind != ReflectedBindingKind::Uniform &&
                                                             entry.kind != ReflectedBindingKind::ReadOnlyStorage)) {
                                                set_err("ro_pack entry kind must be uniform or read_only_storage");
                                                return true;
                                            }
                                            if (!min_sz_ok) {
                                                set_err("ro_pack entry has bad min_binding_size_bytes");
                                                return true;
                                            }
                                            entry.group = ro_pack::kBindGroup;
                                            entry.binding = static_cast<uint16_t>(slot_val);
                                            entry.min_binding_size = min_sz;
                                            if (!has_source_field || esrc.is_null) {
                                                entry.source = ReflectedSource::Unresolved;
                                                entry.unresolved_reason_kind = UnresolvedReasonKind::Unspecified;
                                                entry.set_unresolved_reason_id(0);
                                            } else if (!esrc.is_object) {
                                                set_err("ro_pack entry " + std::to_string(slot_val) +
                                                        " has invalid source");
                                                return true;
                                            } else {
                                                std::string src_err;
                                                if (!apply_parsed_binding_source(version, esrc, &entry, &src_err)) {
                                                    set_err(std::move(src_err));
                                                    return true;
                                                }
                                            }
                                            st_scratch.ro_pack_entries.push_back(entry);
                                            return true;
                                        },
                                        s2);
                                }
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            },
                            syn)) {
                        return false;
                    }
                    if (!rp_group_ok || !rp_binding_ok || rp_group != ro_pack::kBindGroup ||
                        rp_binding != ro_pack::kBindBuffer) {
                        set_err("ro_pack must use group 3, binding 5");
                        return true;
                    }
                    if (st_scratch.ro_pack_entries.size() > 1u) {
                        std::sort(st_scratch.ro_pack_entries.begin(), st_scratch.ro_pack_entries.end(),
                                  [](const ReflectedBinding& a, const ReflectedBinding& b) noexcept {
                                      return a.binding < b.binding;
                                  });
                        for (size_t i = 1; i < st_scratch.ro_pack_entries.size(); ++i) {
                            if (st_scratch.ro_pack_entries[i].binding ==
                                st_scratch.ro_pack_entries[i - 1u].binding) {
                                set_err("ro_pack has duplicate slot " +
                                        std::to_string(st_scratch.ro_pack_entries[i].binding));
                                return true;
                            }
                        }
                    }
                    out->has_ro_pack = true;
                    return true;
                }
                if (key == "st_spill" && (seen & (1u << 10)) == 0) {
                    seen |= (1u << 10);
                    rd.skip_ws();
                    const char pc = rd.peek();
                    if (pc == 'n' && rd.literal("null")) {
                        return true;
                    }
                    if (pc == 't' && rd.literal("true")) {
                        out->has_st_spill = true;
                        return true;
                    }
                    if (pc == 'f' && rd.literal("false")) {
                        return true;
                    }
                    if (pc != '{') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        set_err("st_spill must be an object, boolean, or null");
                        return true;
                    }
                    uint32_t sp_seen = 0;
                    uint32_t sp_group = st_spill::kBindGroup;
                    uint32_t sp_binding = st_spill::kBindBuffer;
                    bool sp_group_ok = true;
                    bool sp_binding_ok = true;
                    if (!rd.for_each_object_member(
                            depth + 1,
                            [&](std::string_view rkey, bool* s2) -> bool {
                                if (rkey == "group" && (sp_seen & 1u) == 0) {
                                    sp_seen |= 1u;
                                    if (!rd.read_u32_field(depth + 2, &sp_group, &sp_group_ok)) {
                                        *s2 = true;
                                        return false;
                                    }
                                    return true;
                                }
                                if (rkey == "binding" && (sp_seen & 2u) == 0) {
                                    sp_seen |= 2u;
                                    if (!rd.read_u32_field(depth + 2, &sp_binding, &sp_binding_ok)) {
                                        *s2 = true;
                                        return false;
                                    }
                                    return true;
                                }
                                if (rkey == "entries" && (sp_seen & 4u) == 0) {
                                    sp_seen |= 4u;
                                    rd.skip_ws();
                                    if (rd.peek() != '[') {
                                        if (!rd.skip_value(depth + 2)) {
                                            *s2 = true;
                                            return false;
                                        }
                                        set_err("st_spill.entries must be an array");
                                        return true;
                                    }
                                    return rd.for_each_array_element(
                                        depth + 2,
                                        [&](bool* s3) -> bool {
                                            rd.skip_ws();
                                            if (rd.peek() != '{') {
                                                if (!rd.skip_value(depth + 3)) {
                                                    *s3 = true;
                                                    return false;
                                                }
                                                set_err("st_spill entry must be an object");
                                                return true;
                                            }
                                            ReflectedBinding entry{};
                                            entry.kind = ReflectedBindingKind::StorageTexture;
                                            ParsedSource esrc{};
                                            uint32_t eseen = 0;
                                            uint32_t slot_val = 0;
                                            bool slot_ok = false;
                                            bool dim_ok = false;
                                            uint32_t sf_val = 0;
                                            bool sf_ok = false;
                                            bool has_source_field = false;
                                            if (!rd.for_each_object_member(
                                                    depth + 3,
                                                    [&](std::string_view ekey, bool* s4) -> bool {
                                                        if (ekey == "slot" && (eseen & 1u) == 0) {
                                                            eseen |= 1u;
                                                            if (!rd.read_u32_field(depth + 4, &slot_val, &slot_ok)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "view_dimension" && (eseen & 2u) == 0) {
                                                            eseen |= 2u;
                                                            std::string_view dv;
                                                            if (!rd.read_string_field(depth + 4, &dv, &scratch)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            if (dv == "2d") {
                                                                entry.view_dimension = GpuTextureViewDimension::Dim2D;
                                                                dim_ok = true;
                                                            } else if (dv == "3d") {
                                                                entry.view_dimension = GpuTextureViewDimension::Dim3D;
                                                                dim_ok = true;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "storage_format" && (eseen & 4u) == 0) {
                                                            eseen |= 4u;
                                                            if (!rd.read_u32_field(depth + 4, &sf_val, &sf_ok)) {
                                                                *s4 = true;
                                                                return false;
                                                            }
                                                            return true;
                                                        }
                                                        if (ekey == "source" && (eseen & 8u) == 0) {
                                                            eseen |= 8u;
                                                            has_source_field = true;
                                                            return parse_source_object(rd, depth + 4, &esrc, &scratch,
                                                                                       s4);
                                                        }
                                                        if (!rd.skip_value(depth + 4)) {
                                                            *s4 = true;
                                                            return false;
                                                        }
                                                        return true;
                                                    },
                                                    s3)) {
                                                return false;
                                            }
                                            if (!slot_ok || slot_val >= st_spill::kMaxEntries) {
                                                set_err("st_spill entry slot out of range");
                                                return true;
                                            }
                                            if (!dim_ok) {
                                                set_err("st_spill entry view_dimension must be 2d or 3d");
                                                return true;
                                            }
                                            if (!sf_ok || sf_val > 255u) {
                                                set_err("st_spill entry has bad storage_format");
                                                return true;
                                            }
                                            entry.group = st_spill::kBindGroup;
                                            entry.binding = static_cast<uint16_t>(slot_val);
                                            entry.storage_format = static_cast<uint8_t>(sf_val);
                                            if (!has_source_field || esrc.is_null) {
                                                entry.source = ReflectedSource::Unresolved;
                                                entry.unresolved_reason_kind = UnresolvedReasonKind::Unspecified;
                                                entry.set_unresolved_reason_id(0);
                                            } else if (!esrc.is_object) {
                                                set_err("st_spill entry " + std::to_string(slot_val) +
                                                        " has invalid source");
                                                return true;
                                            } else {
                                                std::string src_err;
                                                if (!apply_parsed_binding_source(version, esrc, &entry, &src_err)) {
                                                    set_err(std::move(src_err));
                                                    return true;
                                                }
                                            }
                                            st_scratch.st_spill_entries.push_back(entry);
                                            return true;
                                        },
                                        s2);
                                }
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                return true;
                            },
                            syn)) {
                        return false;
                    }
                    if (!sp_group_ok || !sp_binding_ok || sp_group != st_spill::kBindGroup ||
                        sp_binding != st_spill::kBindBuffer) {
                        set_err("st_spill must use group 3, binding 6");
                        return true;
                    }
                    if (st_scratch.st_spill_entries.size() > 1u) {
                        std::sort(st_scratch.st_spill_entries.begin(), st_scratch.st_spill_entries.end(),
                                  [](const ReflectedBinding& a, const ReflectedBinding& b) noexcept {
                                      return a.binding < b.binding;
                                  });
                        for (size_t i = 1; i < st_scratch.st_spill_entries.size(); ++i) {
                            if (st_scratch.st_spill_entries[i].binding ==
                                st_scratch.st_spill_entries[i - 1u].binding) {
                                set_err("st_spill has duplicate slot " +
                                        std::to_string(st_scratch.st_spill_entries[i].binding));
                                return true;
                            }
                        }
                    }
                    out->has_st_spill = true; return true;
                }
                if (key == "sbuf_strides" && (seen & (1u << 11)) == 0) { seen |= (1u << 11); sbuf_stride::Table tbl{}; if (!sbuf_stride::parse_stage_sbuf_strides_json(rd, depth + 1, &tbl, set_err, syn)) return false; if (!tbl.entries.empty()) out->set_sbuf_strides(std::move(tbl)); return true; }
                if (key == "address_sources" && (seen & (1u << 3)) == 0) {
                    seen |= (1u << 3);
                    rd.skip_ws();
                    if (rd.peek() != '[') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        set_err("address_sources must be an array");
                        return true;
                    }
                    return rd.for_each_array_element(
                        depth + 1,
                        [&](bool* s2) -> bool {
                            rd.skip_ws();
                            if (rd.peek() != '{') {
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                set_err("an address source needs a string kind and a numeric index");
                                return true;
                            }
                            rt_residency::AddressSource a;
                            uint32_t aseen = 0;
                            bool has_kind = false;
                            std::string kind_str;
                            bool idx_ok = false;
                            if (!rd.for_each_object_member(
                                    depth + 2,
                                    [&](std::string_view akey, bool* s3) -> bool {
                                        if (akey == "kind" && (aseen & 1u) == 0) {
                                            aseen |= 1u;
                                            std::string_view kv;
                                            if (!rd.read_string_field(depth + 3, &kv, &scratch, &has_kind)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (has_kind) {
                                                kind_str.assign(kv);
                                            }
                                            return true;
                                        }
                                        if (akey == "index" && (aseen & 2u) == 0) {
                                            aseen |= 2u;
                                            if (!rd.read_u32_field(depth + 3, &a.index, &idx_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (akey == "dword" && (aseen & 4u) == 0) {
                                            aseen |= 4u;
                                            uint32_t dw = 0;
                                            bool dw_ok = false;
                                            if (!rd.read_u32_field(depth + 3, &dw, &dw_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (dw_ok) a.dword = dw;
                                            return true;
                                        }
                                        if (akey == "extent" && (aseen & 8u) == 0) {
                                            aseen |= 8u;
                                            rd.skip_ws();
                                            if (is_json_num_char(static_cast<unsigned char>(rd.peek()))) {
                                                std::string_view tok;
                                                if (!rd.read_number_token(&tok)) {
                                                    *s3 = true;
                                                    return false;
                                                }
                                                double d = 0.0;
                                                if (parse_double_token(tok, &d) && d >= 1.0 &&
                                                    d <= static_cast<double>(UINT64_MAX)) {
                                                    a.extent = static_cast<uint64_t>(d);
                                                }
                                            } else if (!rd.skip_value(depth + 3)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (akey == "bvh_root" && (aseen & 16u) == 0) {
                                            aseen |= 16u;
                                            if (!rd.read_bool_field(depth + 3, &a.bvh_root)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (!rd.skip_value(depth + 3)) {
                                            *s3 = true;
                                            return false;
                                        }
                                        return true;
                                    },
                                    s2)) {
                                return false;
                            }
                            if (!has_kind || !idx_ok) {
                                set_err("an address source needs a string kind and a numeric index");
                                return true;
                            }
                            if (kind_str == "root_param") {
                                a.kind = rt_residency::SourceKind::RootParam;
                            } else if (kind_str == "root_constants") {
                                a.kind = rt_residency::SourceKind::RootConstants;
                            } else if (kind_str == "user_data") {
                                a.kind = rt_residency::SourceKind::UserData;
                            } else {
                                set_err("unknown address source kind \"" + kind_str + "\"");
                                return true;
                            }
                            st_scratch.address_sources.push_back(a);
                            return true;
                        },
                        syn);
                }
                if (key == "vertex_inputs" && (seen & (1u << 4)) == 0) {
                    seen |= (1u << 4);
                    rd.skip_ws();
                    if (rd.peek() != '[') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        return true;
                    }
                    return rd.for_each_array_element(
                        depth + 1,
                        [&](bool* s2) -> bool {
                            rd.skip_ws();
                            if (rd.peek() != '{') {
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                set_err("vertex input needs location, vb_slot and byte_offset");
                                return true;
                            }
                            ReflectedVertexInput v;
                            uint32_t loc_val = 0, vb_val = 0, comp_val = 4;
                            uint32_t vseen = 0;
                            bool loc_ok = false, vb_ok = false, off_ok = false, comp_ok = true;
                            bool bad_fmt = false;
                            std::string bad_fmt_str;
                            if (!rd.for_each_object_member(
                                    depth + 2,
                                    [&](std::string_view vkey, bool* s3) -> bool {
                                        if (vkey == "location" && (vseen & 1u) == 0) {
                                            vseen |= 1u;
                                            if (!rd.read_u32_field(depth + 3, &loc_val, &loc_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (vkey == "vb_slot" && (vseen & 2u) == 0) {
                                            vseen |= 2u;
                                            if (!rd.read_u32_field(depth + 3, &vb_val, &vb_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (vkey == "byte_offset" && (vseen & 4u) == 0) {
                                            vseen |= 4u;
                                            if (!rd.read_u32_field(depth + 3, &v.byte_offset, &off_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (vkey == "components" && (vseen & 8u) == 0) {
                                            vseen |= 8u;
                                            if (!rd.read_u32_field(depth + 3, &comp_val, &comp_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (vkey == "component_type" && (vseen & 16u) == 0) {
                                            vseen |= 16u;
                                            std::string_view ct;
                                            if (!rd.read_string_field(depth + 3, &ct, &scratch)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            v.component_type = ct == "u32"   ? ReflectedComponentType::U32
                                                               : ct == "i32" ? ReflectedComponentType::I32
                                                                             : ReflectedComponentType::F32;
                                            return true;
                                        }
                                        if (vkey == "fetch_format" && (vseen & 32u) == 0) {
                                            vseen |= 32u;
                                            std::string_view fmt;
                                            if (!rd.read_string_field(depth + 3, &fmt, &scratch)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (!fmt.empty() && !vertex_format_from_name(fmt, &v.fetch_format)) {
                                                bad_fmt = true;
                                                bad_fmt_str.assign(fmt);
                                            }
                                            return true;
                                        }
                                        if (vkey == "positional" && (vseen & 64u) == 0) {
                                            vseen |= 64u;
                                            if (!rd.read_bool_field(depth + 3, &v.positional)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (!rd.skip_value(depth + 3)) {
                                            *s3 = true;
                                            return false;
                                        }
                                        return true;
                                    },
                                    s2)) {
                                return false;
                            }
                            if (!loc_ok || !vb_ok || !off_ok || !comp_ok || loc_val > 0xffffu || vb_val > 0xffffu ||
                                comp_val > 0xffu) {
                                set_err("vertex input needs location, vb_slot and byte_offset");
                                return true;
                            }
                            if (bad_fmt) {
                                set_err("unknown fetch_format \"" + bad_fmt_str + "\"");
                                return true;
                            }
                            v.location = static_cast<uint16_t>(loc_val);
                            v.vb_slot = static_cast<uint16_t>(vb_val);
                            v.components = static_cast<uint8_t>(comp_val);
                            st_scratch.vertex_inputs.push_back(v);
                            return true;
                        },
                        syn);
                }
                if (key == "vs_outputs" && (seen & (1u << 5)) == 0) {
                    seen |= (1u << 5);
                    rd.skip_ws();
                    if (rd.peek() == 'n' && rd.literal("null")) {
                        return true;
                    }
                    std::string perr;
                    if (!parse_stage_params_stream(rd, depth + 1, "vs_outputs", &st_scratch.vs_outputs, &perr, syn)) {
                        if (*syn) {
                            return false;
                        }
                        set_err(std::move(perr));
                    }
                    return true;
                }
                if (key == "ps_inputs" && (seen & (1u << 6)) == 0) {
                    seen |= (1u << 6);
                    rd.skip_ws();
                    if (rd.peek() == 'n' && rd.literal("null")) {
                        return true;
                    }
                    std::string perr;
                    if (!parse_stage_params_stream(rd, depth + 1, "ps_inputs", &st_scratch.ps_inputs, &perr, syn)) {
                        if (*syn) {
                            return false;
                        }
                        set_err(std::move(perr));
                    }
                    return true;
                }
                if (key == "bindings" && (seen & (1u << 7)) == 0) {
                    seen |= (1u << 7);
                    rd.skip_ws();
                    if (rd.peek() != '[') {
                        if (!rd.skip_value(depth + 1)) {
                            *syn = true;
                            return false;
                        }
                        return true;
                    }
                    return rd.for_each_array_element(
                        depth + 1,
                        [&](bool* s2) -> bool {
                            rd.skip_ws();
                            if (rd.peek() != '{') {
                                if (!rd.skip_value(depth + 2)) {
                                    *s2 = true;
                                    return false;
                                }
                                set_err("binding needs group and binding");
                                return true;
                            }
                            ReflectedBinding r;
                            ParsedSource psrc{};
                            uint32_t bseen = 0;
                            uint32_t group_val = 0;
                            uint32_t binding_val = 0;
                            bool grp_ok = false, bnd_ok = false;
                            bool kind_ok = false;
                            std::string bad_kind;
                            bool bad_dim = false;
                            std::string bad_dim_str;
                            uint32_t storage_format = 0;
                            bool sf_ok = true;
                            uint32_t min_size = 0;
                            bool ms_ok = true;
                            bool multisampled = false;
                            if (!rd.for_each_object_member(
                                    depth + 2,
                                    [&](std::string_view bkey, bool* s3) -> bool {
                                        if (bkey == "group" && (bseen & (1u << 0)) == 0) {
                                            bseen |= (1u << 0);
                                            if (!rd.read_u32_field(depth + 3, &group_val, &grp_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (bkey == "binding" && (bseen & (1u << 1)) == 0) {
                                            bseen |= (1u << 1);
                                            if (!rd.read_u32_field(depth + 3, &binding_val, &bnd_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (bkey == "kind" && (bseen & (1u << 2)) == 0) {
                                            bseen |= (1u << 2);
                                            std::string_view kv;
                                            if (!rd.read_string_field(depth + 3, &kv, &scratch)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (binding_kind_from_name(kv, &r.kind)) {
                                                kind_ok = true;
                                            } else {
                                                bad_kind.assign(kv);
                                            }
                                            return true;
                                        }
                                        if (bkey == "source" && (bseen & (1u << 3)) == 0) {
                                            bseen |= (1u << 3);
                                            return parse_source_object(rd, depth + 3, &psrc, &scratch, s3);
                                        }
                                        if (bkey == "min_binding_size_bytes" && (bseen & (1u << 4)) == 0) {
                                            bseen |= (1u << 4);
                                            if (!rd.read_u32_field(depth + 3, &min_size, &ms_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (bkey == "view_dimension" && (bseen & (1u << 5)) == 0) {
                                            bseen |= (1u << 5);
                                            std::string_view dim;
                                            if (!rd.read_string_field(depth + 3, &dim, &scratch)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            if (!dim.empty()) {
                                                if (!view_dimension_from_name(dim, &r.view_dimension)) { bad_dim = true; bad_dim_str.assign(dim); }
                                                else { r.has_view_dimension = true; }
                                            }
                                            return true;
                                        }
                                        if (bkey == "sample_type" && (bseen & (1u << 6)) == 0) {
                                            bseen |= (1u << 6);
                                            std::string_view st;
                                            if (!rd.read_string_field(depth + 3, &st, &scratch)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            r.sample_type =
                                                (st == "unfilterable_float" || st == "unfilterable-float")
                                                    ? GpuTextureSampleType::UnfilterableFloat
                                                    : st == "depth" ? GpuTextureSampleType::Depth
                                                    : st == "sint"  ? GpuTextureSampleType::Sint
                                                    : st == "uint"  ? GpuTextureSampleType::Uint
                                                                    : GpuTextureSampleType::Float;
                                            return true;
                                        }
                                        if (bkey == "multisampled" && (bseen & (1u << 7)) == 0) {
                                            bseen |= (1u << 7);
                                            if (!rd.read_bool_field(depth + 3, &multisampled)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (bkey == "storage_format" && (bseen & (1u << 8)) == 0) {
                                            bseen |= (1u << 8);
                                            if (!rd.read_u32_field(depth + 3, &storage_format, &sf_ok)) {
                                                *s3 = true;
                                                return false;
                                            }
                                            return true;
                                        }
                                        if (!rd.skip_value(depth + 3)) {
                                            *s3 = true;
                                            return false;
                                        }
                                        return true;
                                    },
                                    s2)) {
                                return false;
                            }
                            if (!grp_ok || !bnd_ok) {
                                set_err("binding needs group and binding");
                                return true;
                            }
                            if (group_val >= 16u) {
                                set_err("binding group " + std::to_string(group_val) + " out of range");
                                return true;
                            }
                            if (binding_val > 0xffffu) {
                                set_err("binding " + std::to_string(binding_val) + " out of range");
                                return true;
                            }
                            r.group = static_cast<uint8_t>(group_val);
                            r.binding = static_cast<uint16_t>(binding_val);
                            r.multisampled = multisampled;
                            if (psrc.is_object && psrc.rt_arena && !psrc.has_unresolved) {
                                if (r.group != rt_arena::kBindGroup || r.binding < rt_arena::kBindArena0 ||
                                    r.binding > rt_arena::kBindStats) {
                                    set_err("an rt_arena binding must be group 3, binding 16..21");
                                    return true;
                                }
                                out->rt_arena_mask |= 1u << (r.binding - rt_arena::kBindArena0);
                                return true;  // runtime-owned: not joined
                            }
                            if (psrc.is_object && psrc.dyn_heap_part != 0 && !psrc.has_unresolved) {
                                if (r.group != dyn_heap::kBindGroup ||
                                    r.binding != dyn_heap::kBindMeta + psrc.dyn_heap_part - 1u) {
                                    set_err("a dyn_heap binding must be group 3, binding 24 (meta), 25 (arena) or 26 (ctx)");
                                    return true;
                                }
                                out->has_dyn_heap = true;
                                if (psrc.dyn_heap_part >= 4u) { out->has_dyn_heap_arena1 = true; out->dyn_heap_extra_arenas = std::max<uint8_t>(out->dyn_heap_extra_arenas, static_cast<uint8_t>(psrc.dyn_heap_part - 3u)); }
                                return true;  // runtime-owned: not joined
                            }
                            if (psrc.is_object && psrc.ro_pack && !psrc.has_unresolved) {
                                if (r.group != ro_pack::kBindGroup || r.binding != ro_pack::kBindBuffer) {
                                    set_err("an ro_pack binding must be group 3, binding 5");
                                    return true;
                                }
                                out->has_ro_pack = true;
                                return true;  // runtime-owned: not joined
                            }
                            if (psrc.is_object && psrc.st_spill && !psrc.has_unresolved) {
                                if (r.group != st_spill::kBindGroup || r.binding != st_spill::kBindBuffer) {
                                    set_err("an st_spill binding must be group 3, binding 6");
                                    return true;
                                }
                                out->has_st_spill = true;
                                return true;  // runtime-owned: not joined
                            }
                            if (!kind_ok) {
                                set_err("unknown binding kind \"" + bad_kind + "\"");
                                return true;
                            }
                            if (bad_dim) {
                                set_err("unknown view_dimension \"" + bad_dim_str + "\"");
                                return true;
                            }
                            if (!sf_ok || storage_format > 255u || !ms_ok) {
                                set_err("bad storage_format or min_binding_size_bytes");
                                return true;
                            }
                            r.storage_format = static_cast<uint8_t>(storage_format);
                            r.min_binding_size = min_size;
                            if (!psrc.is_object) {
                                set_err("binding " + std::to_string(r.group) + ":" + std::to_string(r.binding) +
                                        " has no source");
                                return true;
                            }
                            std::string src_err;
                            if (!apply_parsed_binding_source(version, psrc, &r, &src_err)) {
                                set_err(std::move(src_err));
                                return true;
                            }
                            st_scratch.bindings.push_back(r);
                            return true;
                        },
                        syn);
                }
                if (!rd.skip_value(depth + 1)) {
                    *syn = true;
                    return false;
                }
                return true;
            },
            syntax_err)) {
        return false;
    }

    if (!has_stage_field || !stage_valid) {
        *error = "unknown stage \"" + bad_stage_name + "\"";
        return false;
    }
    if (has_pending_err) {
        *error = std::move(pending_stage_err);
        return false;
    }
    if (!st_scratch.vs_outputs.empty() && out->stage != ReflectedStage::Vertex) {
        *error = "vs_outputs is only valid on vertex stages";
        return false;
    }
    if (!st_scratch.ps_inputs.empty() && out->stage != ReflectedStage::Fragment) {
        *error = "ps_inputs is only valid on fragment stages";
        return false;
    }
    if (out->rect_list_expanded && out->stage != ReflectedStage::Vertex) {
        *error = "rect_list_expanded is only valid on vertex stages";
        return false;
    }
    out->vertex_inputs.assign_exact(st_scratch.vertex_inputs.data(), st_scratch.vertex_inputs.size());
    out->bindings.assign_exact(st_scratch.bindings.data(), st_scratch.bindings.size());
    out->vs_outputs.assign_exact(st_scratch.vs_outputs.data(), st_scratch.vs_outputs.size());
    out->ps_inputs.assign_exact(st_scratch.ps_inputs.data(), st_scratch.ps_inputs.size());
    out->address_sources.assign_exact(st_scratch.address_sources.data(), st_scratch.address_sources.size());
    if (!st_scratch.ro_pack_entries.empty() || !st_scratch.st_spill_entries.empty()) {
        out->set_pack_entries(st_scratch.ro_pack_entries, st_scratch.st_spill_entries);
    }
    return true;
}

bool parse_stages_object_stream(StreamReader& rd, int depth, uint32_t version, size_t remaining_bytes,
                                StageReflectionIndex* out, std::string* error, bool* syntax_err) {
    const size_t est = std::max<size_t>(4u, remaining_bytes / 3072u);
    out->reserve(out->size() + est);
    StageParseScratch st_scratch;
    struct FinalizeGuard {
        StageReflectionIndex* idx;
        ~FinalizeGuard() { idx->finalize_sorted(); }
    } guard{out};
    return rd.for_each_object_member(
        depth,
        [&](std::string_view key, bool* syn) -> bool {
            uint64_t k = 0;
            if (!parse_hex_stage_key(key, &k)) {
                *error = "bad stage key \"" + std::string(key) + "\"";
                return false;
            }
            StageReflection r;
            std::string why;
            if (!parse_stage_stream(rd, depth + 1, version, st_scratch, &r, &why, syn)) {
                if (!*syn) {
                    *error = "stage " + std::string(key) + ": " + why;
                }
                return false;
            }
            out->append_unsorted(k, std::move(r));
            return true;
        },
        syntax_err);
}

uint32_t parameter_dwords(const d3d::RootParameterDesc& p) {
    switch (p.parameter_type) {
        case d3d::RootParameterType::DescriptorTable: return 1;
        case d3d::RootParameterType::Constants32Bit: return p.num_32bit_values;
        default: return 2;
    }
}

const char* kind_name(ReflectedBindingKind k) {
    switch (k) {
        case ReflectedBindingKind::Uniform: return "uniform";
        case ReflectedBindingKind::Storage: return "storage";
        case ReflectedBindingKind::ReadOnlyStorage: return "read_only_storage";
        case ReflectedBindingKind::Texture: return "texture";
        case ReflectedBindingKind::StorageTexture: return "storage_texture";
        case ReflectedBindingKind::Sampler: return "sampler";
        case ReflectedBindingKind::ComparisonSampler: return "comparison_sampler";
    }
    return "?";
}

std::string heap_scale_str(const ReflectedBinding& b) {
    const uint32_t stride = b.heap_stride();
    const uint32_t shift = b.heap_shift();
    if (stride != 0 && (shift >= 32 || stride != (1u << shift))) {
        return " * " + std::to_string(stride);
    }
    return " << " + std::to_string(shift);
}

std::string binding_key(const ReflectedBinding& b) {
    std::string k = "@group(" + std::to_string(b.group) + ") @binding(" + std::to_string(b.binding) + ")";
    switch (b.source) {
        case ReflectedSource::Table:
            k += " <- table at s" + std::to_string(b.user_sgpr()) + " + " + std::to_string(b.table_byte_offset());
            break;
        case ReflectedSource::RootConstants: k += " <- root constants at s" + std::to_string(b.user_sgpr()); break;
        case ReflectedSource::RootDescriptor:
            k += " <- root descriptor at s" + std::to_string(b.user_sgpr());
            if (b.root_table_offset_given) {
                k += " + " + std::to_string(b.table_byte_offset());
            }
            break;
        case ReflectedSource::StaticSampler: k += " <- static sampler " + std::to_string(b.static_sampler()); break;
        case ReflectedSource::InlineSampler: {
            const std::array<uint32_t, 4> sw = b.sampler_words();
            char w[64];
            std::snprintf(w, sizeof(w), " <- inline sampler %08x %08x %08x %08x", sw[0], sw[1], sw[2], sw[3]);
            k += w;
            break;
        }
        case ReflectedSource::SamplerHeap:
        case ReflectedSource::ResourceHeap:
            k += std::string(" <- ") + (b.source == ReflectedSource::SamplerHeap ? "sampler" : "resource") +
                 " heap[s" + std::to_string(b.heap_index_sgpr()) + heap_scale_str(b) + "]";
            break;
        case ReflectedSource::CbvIndexedSamplerHeap:
        case ReflectedSource::CbvIndexedResourceHeap: {
            auto fmt_cb_offset = [](const ReflectedBinding& rb) {
                std::string off = "[" + std::to_string(rb.cb_byte_offset());
                if (rb.cb_outer_stride() != 0) {
                    std::string outer = "cb(" +
                                        (rb.cb_outer_cbv() == ReflectedCbv::RootDescriptor ? std::string("root CBV")
                                         : rb.cb_outer_cbv() == ReflectedCbv::RootConstants
                                             ? std::string("root constants")
                                             : "table + " + std::to_string(rb.cb_outer_table_byte_offset())) +
                                        " at s" + std::to_string(rb.cb_outer_user_sgpr()) + ")[" +
                                        std::to_string(rb.cb_outer_byte_offset());
                    if (rb.cb_outer_index_stride() == 1u) {
                        outer += " + (s" + std::to_string(rb.cb_outer_index_user_sgpr()) + " & ~3)";
                    } else if (rb.cb_outer_index_stride() != 0) {
                        outer += " + s" + std::to_string(rb.cb_outer_index_user_sgpr()) + " * " +
                                 std::to_string(rb.cb_outer_index_stride());
                    }
                    outer += "]";
                    if (rb.cb_outer_stride() == 1u) {
                        off += " + (" + outer + " & ~3)";
                    } else {
                        off += " + " + outer + " * " + std::to_string(rb.cb_outer_stride());
                    }
                } else if (rb.cb_index_stride() == 1u) {
                    off += " + (s" + std::to_string(rb.cb_index_user_sgpr()) + " & ~3)";
                } else if (rb.cb_index_stride() != 0) {
                    off += " + s" + std::to_string(rb.cb_index_user_sgpr()) + " * " +
                           std::to_string(rb.cb_index_stride());
                }
                off += "]";
                return off;
            };
            k += std::string(" <- ") + (b.source == ReflectedSource::CbvIndexedSamplerHeap ? "sampler" : "resource") +
                 " heap[cb(" +
                 (b.cbv() == ReflectedCbv::RootDescriptor ? "root CBV"
                  : b.cbv() == ReflectedCbv::RootConstants ? "root constants"
                                                           : "table + " + std::to_string(b.table_byte_offset())) +
                 " at s" + std::to_string(b.user_sgpr()) + ")" + fmt_cb_offset(b) + heap_scale_str(b) + "]";
            break;
        }
        case ReflectedSource::LaneIndexedSamplerHeap:
        case ReflectedSource::LaneIndexedResourceHeap: {
            std::string base_str = "0";
            if (b.lane_has_window_base()) {
                base_str = "cb(" +
                           (b.cbv() == ReflectedCbv::RootDescriptor ? std::string("root CBV")
                            : b.cbv() == ReflectedCbv::RootConstants ? std::string("root constants")
                                                                     : "table + " + std::to_string(b.table_byte_offset())) +
                           " at s" + std::to_string(b.user_sgpr()) + ")[" + std::to_string(b.cb_byte_offset());
                if (b.cb_outer_stride() != 0) {
                    std::string outer = "cb(" +
                                        (b.cb_outer_cbv() == ReflectedCbv::RootDescriptor ? std::string("root CBV")
                                         : b.cb_outer_cbv() == ReflectedCbv::RootConstants
                                             ? std::string("root constants")
                                             : "table + " + std::to_string(b.cb_outer_table_byte_offset())) +
                                        " at s" + std::to_string(b.cb_outer_user_sgpr()) + ")[" +
                                        std::to_string(b.cb_outer_byte_offset());
                    if (b.cb_outer_index_stride() == 1u) {
                        outer += " + (s" + std::to_string(b.cb_outer_index_user_sgpr()) + " & ~3)";
                    } else if (b.cb_outer_index_stride() != 0) {
                        outer += " + s" + std::to_string(b.cb_outer_index_user_sgpr()) + " * " +
                                 std::to_string(b.cb_outer_index_stride());
                    }
                    outer += "]";
                    if (b.cb_outer_stride() == 1u) {
                        base_str += " + (" + outer + " & ~3)";
                    } else {
                        base_str += " + " + outer + " * " + std::to_string(b.cb_outer_stride());
                    }
                } else if (b.cb_index_stride() == 1u) {
                    base_str += " + (s" + std::to_string(b.cb_index_user_sgpr()) + " & ~3)";
                } else if (b.cb_index_stride() != 0) {
                    base_str += " + s" + std::to_string(b.cb_index_user_sgpr()) + " * " +
                                std::to_string(b.cb_index_stride());
                }
                base_str += "]";
            }
            k += std::string(" <- ") + (b.source == ReflectedSource::LaneIndexedSamplerHeap ? "sampler" : "resource") +
                 " heap[(" + base_str + " + lane)" + heap_scale_str(b) + "] x " + std::to_string(b.lane_max_count());
            break;
        }
        case ReflectedSource::CubeArrayLut: k += " <- cube_array_lut"; break; case ReflectedSource::TexBankLut: k += " <- tex_bank_lut"; break; case ReflectedSource::TexBankSlot: k += " <- tex_bank_slot"; break;
        case ReflectedSource::Unresolved:
            k += " <- unresolved";
            if (const std::string_view reason = b.unresolved_reason(); !reason.empty()) {
                k += " (";
                k += reason;
                k += ")";
            }
            break;
    }
    return k;
}

// The root-constants parameter holding user SGPR `user_sgpr` and the 32-bit value's index in it
// (-1 when no constants parameter covers it).
int root_constant_for_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr, uint32_t* dword,
                                uint32_t base = 0) {
    uint32_t sgpr = base != 0 ? base : compute ? kComputeUserDataBase : kGraphicsUserDataBase;
    for (size_t i = 0; i < rs.parameters.size(); ++i) {
        const uint32_t n = parameter_dwords(rs.parameters[i]);
        if (user_sgpr >= sgpr && user_sgpr < sgpr + n) {
            if (rs.parameters[i].parameter_type != d3d::RootParameterType::Constants32Bit) {
                return -1;
            }
            *dword = user_sgpr - sgpr;
            return static_cast<int>(i);
        }
        sgpr += n;
    }
    return -1;
}

bool kind_accepts(ReflectedBindingKind kind, d3d::DescriptorRangeType cls) {
    switch (kind) {
        case ReflectedBindingKind::Uniform:
            return cls == d3d::DescriptorRangeType::Cbv || cls == d3d::DescriptorRangeType::Srv;
        case ReflectedBindingKind::ReadOnlyStorage:
            return cls == d3d::DescriptorRangeType::Srv || cls == d3d::DescriptorRangeType::Uav ||
                   cls == d3d::DescriptorRangeType::Cbv;
        case ReflectedBindingKind::Storage:
        case ReflectedBindingKind::StorageTexture:
            return cls == d3d::DescriptorRangeType::Uav;
        case ReflectedBindingKind::Texture:
            return cls == d3d::DescriptorRangeType::Srv;
        case ReflectedBindingKind::Sampler:
        case ReflectedBindingKind::ComparisonSampler:
            return cls == d3d::DescriptorRangeType::Sampler;
    }
    return false;
}

// The (class, register, space) of descriptor `slot` of a table (D3D12 numbering: ranges in order,
// appended unless they give an explicit offset). False when no range covers the slot.
bool table_slot_register(const d3d::RootParameterDesc& p, uint32_t slot, d3d::DescriptorRangeType* cls,
                         uint32_t* reg, uint32_t* space) {
    uint64_t next = 0;
    for (const d3d::DescriptorRangeDesc& r : p.ranges) {
        const uint64_t start =
            r.offset_in_descriptors_from_table_start == d3d::kDescriptorRangeOffsetAppend ? next
                                                                                          : r.offset_in_descriptors_from_table_start;
        const bool unbounded = r.num_descriptors == d3d::kUnboundedDescriptorCount;
        if (slot >= start && (unbounded || slot < start + r.num_descriptors)) {
            *cls = r.range_type;
            *reg = r.base_shader_register + static_cast<uint32_t>(slot - start);
            *space = r.register_space;
            return true;
        }
        next = unbounded ? UINT64_MAX / 2 : start + r.num_descriptors;
    }
    return false;
}

bool same_entry(const GpuBindGroupLayoutEntry& a, const GpuBindGroupLayoutEntry& b) {
    return a.type == b.type && a.binding_type == b.binding_type && a.view_dimension == b.view_dimension &&
           a.flags == b.flags && a.storage_format == b.storage_format && a.binding_array_size == b.binding_array_size;
}

bool same_binding(const bridge::LayoutBinding& a, const bridge::LayoutBinding& b) {
    return same_entry(a.entry, b.entry) && a.join.register_class == b.join.register_class &&
           a.join.shader_register == b.join.shader_register && a.join.register_space == b.join.register_space &&
           d3d::same_join(a.join, b.join);
}

pso::WgpuVertexFormat element_class(pso::WgpuVertexFormat f, ReflectedComponentType* cls) {
    using F = pso::WgpuVertexFormat;
    switch (f) {
        case F::Uint8: case F::Uint8x2: case F::Uint8x4: case F::Uint16: case F::Uint16x2: case F::Uint16x4:
        case F::Uint32: case F::Uint32x2: case F::Uint32x3: case F::Uint32x4:
            *cls = ReflectedComponentType::U32;
            break;
        case F::Sint8: case F::Sint8x2: case F::Sint8x4: case F::Sint16: case F::Sint16x2: case F::Sint16x4:
        case F::Sint32: case F::Sint32x2: case F::Sint32x3: case F::Sint32x4:
            *cls = ReflectedComponentType::I32;
            break;
        default:
            *cls = ReflectedComponentType::F32;
            break;
    }
    return f;
}

const char* class_name(ReflectedComponentType c) {
    return c == ReflectedComponentType::U32 ? "u32" : c == ReflectedComponentType::I32 ? "i32" : "f32";
}

// 32-bit component count of a Float32/Uint32/Sint32 format (0 for any other format).
uint32_t dword_components(pso::WgpuVertexFormat f) {
    using F = pso::WgpuVertexFormat;
    switch (f) {
        case F::Float32: case F::Uint32: case F::Sint32: return 1;
        case F::Float32x2: case F::Uint32x2: case F::Sint32x2: return 2;
        case F::Float32x3: case F::Uint32x3: case F::Sint32x3: return 3;
        case F::Float32x4: case F::Uint32x4: case F::Sint32x4: return 4;
        default: return 0;
    }
}

pso::WgpuVertexFormat dword_format(ReflectedComponentType cls, uint32_t n) {
    using F = pso::WgpuVertexFormat;
    static constexpr F kF32[] = {F::Float32, F::Float32x2, F::Float32x3, F::Float32x4};
    static constexpr F kU32[] = {F::Uint32, F::Uint32x2, F::Uint32x3, F::Uint32x4};
    static constexpr F kI32[] = {F::Sint32, F::Sint32x2, F::Sint32x3, F::Sint32x4};
    const F* t = cls == ReflectedComponentType::U32 ? kU32 : cls == ReflectedComponentType::I32 ? kI32 : kF32;
    return t[n - 1];
}

// 16-bit component count of a 16-bit vertex format (0 for any other format).
uint32_t half_components(pso::WgpuVertexFormat f) {
    using F = pso::WgpuVertexFormat;
    switch (f) {
        case F::Float16: case F::Unorm16: case F::Snorm16: case F::Uint16: case F::Sint16: return 1;
        case F::Float16x2: case F::Unorm16x2: case F::Snorm16x2: case F::Uint16x2: case F::Sint16x2: return 2;
        case F::Float16x4: case F::Unorm16x4: case F::Snorm16x4: case F::Uint16x4: case F::Sint16x4: return 4;
        default: return 0;
    }
}

// Same 16-bit format family as `base` with `n` components (n must be 1, 2 or 4).
pso::WgpuVertexFormat half_format_like(pso::WgpuVertexFormat base, uint32_t n) {
    using F = pso::WgpuVertexFormat;
    switch (base) {
        case F::Float16: case F::Float16x2: case F::Float16x4:
            return n == 1 ? F::Float16 : n == 2 ? F::Float16x2 : F::Float16x4;
        case F::Unorm16: case F::Unorm16x2: case F::Unorm16x4:
            return n == 1 ? F::Unorm16 : n == 2 ? F::Unorm16x2 : F::Unorm16x4;
        case F::Snorm16: case F::Snorm16x2: case F::Snorm16x4:
            return n == 1 ? F::Snorm16 : n == 2 ? F::Snorm16x2 : F::Snorm16x4;
        case F::Uint16: case F::Uint16x2: case F::Uint16x4:
            return n == 1 ? F::Uint16 : n == 2 ? F::Uint16x2 : F::Uint16x4;
        case F::Sint16: case F::Sint16x2: case F::Sint16x4:
            return n == 1 ? F::Sint16 : n == 2 ? F::Sint16x2 : F::Sint16x4;
        default:
            return F::Undefined;
    }
}

}  // namespace

bool parse_stage_reflection_json(std::string_view json, StageReflectionIndex* out, std::string* error) {
    StreamReader rd(json);
    rd.skip_ws();
    if (rd.eof()) {
        *error = rd.malformed_error();
        return false;
    }
    if (rd.peek() != '{') {
        if (!rd.skip_value(0)) {
            *error = rd.malformed_error();
            return false;
        }
        rd.skip_ws();
        if (!rd.eof()) {
            *error = "trailing data at byte " + std::to_string(rd.abs_pos());
            return false;
        }
        *error = "not a playgta6-stage-reflection document";
        return false;
    }

    bool seen_schema = false;
    bool schema_ok = false;
    bool seen_version = false;
    bool version_ok = false;
    uint32_t version = 0;
    bool seen_stages = false;
    bool stages_is_object = false;
    bool stages_parsed_inline = false;
    std::string_view stages_deferred;
    size_t stages_deferred_offset = 0;
    std::string scratch;
    bool syntax_err = false;
    std::string stage_err;
    bool has_stage_err = false;

    const bool root_ok = rd.for_each_object_member(
        0,
        [&](std::string_view key, bool* syn) -> bool {
            if (key == "schema" && !seen_schema) {
                seen_schema = true;
                std::string_view sv;
                bool is_str = false;
                if (!rd.read_string_field(1, &sv, &scratch, &is_str)) {
                    *syn = true;
                    return false;
                }
                schema_ok = is_str && sv == "playgta6-stage-reflection";
                return true;
            }
            if (key == "version" && !seen_version) {
                seen_version = true;
                bool u32_ok = false;
                if (!rd.read_u32_field(1, &version, &u32_ok)) {
                    *syn = true;
                    return false;
                }
                version_ok =
                    u32_ok && version >= kStageReflectionVersion && version <= kStageReflectionMaxVersion;
                return true;
            }
            if (key == "stages" && !seen_stages) {
                seen_stages = true;
                rd.skip_ws();
                if (rd.peek() != '{') {
                    stages_is_object = false;
                    if (!rd.skip_value(1)) {
                        *syn = true;
                        return false;
                    }
                    return true;
                }
                stages_is_object = true;
                if (seen_schema && schema_ok && seen_version && version_ok) {
                    stages_parsed_inline = true;
                    const size_t rem = json.size() - rd.pos();
                    if (!parse_stages_object_stream(rd, 1, version, rem, out, &stage_err, syn)) {
                        if (!*syn) {
                            has_stage_err = true;
                        }
                        return false;
                    }
                    return true;
                }
                stages_deferred_offset = rd.pos();
                if (!rd.skip_value(1)) {
                    *syn = true;
                    return false;
                }
                stages_deferred = json.substr(stages_deferred_offset, rd.pos() - stages_deferred_offset);
                return true;
            }
            if (!rd.skip_value(1)) {
                *syn = true;
                return false;
            }
            return true;
        },
        &syntax_err);

    if (!root_ok) {
        if (syntax_err) {
            *error = rd.malformed_error();
        } else if (has_stage_err) {
            *error = std::move(stage_err);
        }
        return false;
    }
    rd.skip_ws();
    if (!rd.eof()) {
        *error = "trailing data at byte " + std::to_string(rd.abs_pos());
        return false;
    }
    if (!seen_schema || !schema_ok) {
        *error = "not a playgta6-stage-reflection document";
        return false;
    }
    if (!seen_version || !version_ok) {
        *error = "unsupported reflection version";
        return false;
    }
    if (!seen_stages || !stages_is_object) {
        *error = "missing \"stages\"";
        return false;
    }
    if (!stages_parsed_inline) {
        StreamReader srd(stages_deferred, stages_deferred_offset);
        bool syn = false;
        if (!parse_stages_object_stream(srd, 1, version, stages_deferred.size(), out, error, &syn)) {
            if (syn) {
                *error = srd.malformed_error();
            }
            return false;
        }
    }
    return true;
}

int root_parameter_containing_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr,
                                        uint32_t* dword, uint32_t base) {
    uint32_t sgpr = base != 0 ? base : compute ? kComputeUserDataBase : kGraphicsUserDataBase;
    for (size_t i = 0; i < rs.parameters.size(); ++i) {
        const uint32_t n = parameter_dwords(rs.parameters[i]);
        if (user_sgpr >= sgpr && user_sgpr < sgpr + n) {
            if (dword != nullptr) {
                *dword = user_sgpr - sgpr;
            }
            return static_cast<int>(i);
        }
        sgpr += n;
    }
    return -1;
}

int root_parameter_for_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr, uint32_t base) {
    uint32_t sgpr = base != 0 ? base : compute ? kComputeUserDataBase : kGraphicsUserDataBase;
    for (size_t i = 0; i < rs.parameters.size(); ++i) {
        if (sgpr == user_sgpr) {
            return static_cast<int>(i);
        }
        sgpr += parameter_dwords(rs.parameters[i]);
    }
    return -1;
}

namespace {

static_assert(kTableSlotBytes == (1u << 5), "CBV/SRV/UAV descriptor slot stride must be 32 bytes (1 << 5)");
static_assert(bridge::kSamplerSlotBytes == (1u << 4), "Sampler descriptor slot stride must be 16 bytes (1 << 4)");

uint32_t effective_user_data_base(bool compute, uint32_t base) {
    return base != 0 ? base : (compute ? kComputeUserDataBase : kGraphicsUserDataBase);
}

uint32_t total_root_dwords(const d3d::RootSignatureDesc& rs) {
    uint32_t total = 0;
    for (const d3d::RootParameterDesc& p : rs.parameters) {
        total += parameter_dwords(p);
    }
    return total;
}

bool has_implicit_heap_sgprs(const d3d::RootSignatureDesc& rs) {
    return (rs.flags & (d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed |
                        d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed)) != 0;
}

enum class ImplicitHeapSgpr : uint8_t { None = 0, Resource = 1, Sampler = 2 };

// SM 6.6 directly-indexed descriptor heaps: when CbvSrvUavHeapDirectlyIndexed (0x400) and/or
// SamplerHeapDirectlyIndexed (0x800) are set, the console appends 1-SGPR heap base pointers
// immediately after the explicit root parameters:
//   s_res = base + total_root_dwords(rs)                 (when 0x400)
//   s_smp = base + total_root_dwords(rs) + (has_res?1:0) (when 0x800)
ImplicitHeapSgpr implicit_heap_for_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr,
                                             uint32_t base = 0) {
    const bool has_res = (rs.flags & d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed) != 0;
    const bool has_smp = (rs.flags & d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed) != 0;
    if (!has_res && !has_smp) {
        return ImplicitHeapSgpr::None;
    }
    uint32_t sgpr = effective_user_data_base(compute, base) + total_root_dwords(rs);
    if (has_res) {
        if (user_sgpr == sgpr) {
            return ImplicitHeapSgpr::Resource;
        }
        ++sgpr;
    }
    if (has_smp && user_sgpr == sgpr) {
        return ImplicitHeapSgpr::Sampler;
    }
    return ImplicitHeapSgpr::None;
}

// Joined CB dword resolution (inner CBV plus optional mutually-exclusive depth-1 outer CBV).
struct JoinedCbDword {
    int pi = -1;
    d3d::HeapIndexSource from = d3d::HeapIndexSource::CbRootDescriptor;
    uint32_t cb_table_slot = 0;
    uint32_t cb_byte_offset = 0;
    uint32_t cb_index_param = d3d::kNoIndex;
    uint32_t cb_index_dword = 0;
    uint32_t cb_index_stride = 0;

    d3d::HeapIndexSource cb_outer_source = d3d::HeapIndexSource::RootConstantIndex;
    uint32_t cb_outer_param = d3d::kNoIndex;
    uint32_t cb_outer_table_slot = 0;
    uint32_t cb_outer_byte_offset = 0;
    uint32_t cb_outer_bit_offset = 0;
    uint32_t cb_outer_mask = 0xffffffffu;
    uint32_t cb_outer_stride = 0;
    uint32_t cb_outer_index_param = d3d::kNoIndex;
    uint32_t cb_outer_index_dword = 0;
    uint32_t cb_outer_index_stride = 0;
};

bool join_single_cbv_ref(const d3d::RootSignatureDesc& rs, bool compute, ReflectedCbv cbv, uint32_t user_sgpr,
                         uint32_t table_byte_offset, bool root_table_offset_given, uint32_t cb_byte_offset,
                         uint32_t cb_bit_offset, uint32_t cb_mask, uint32_t idx_user_sgpr, uint32_t idx_stride,
                         int* pi_out, d3d::HeapIndexSource* from, uint32_t* cb_table_slot, uint32_t* cb_byte_offset_out,
                         uint32_t* cb_index_param_out, uint32_t* cb_index_dword_out, uint32_t* cb_index_stride_out,
                         bool* is_root_table_out, bool* is_implicit_heap_out, uint64_t* root_table_coercions,
                         std::string* why, uint32_t base) {
    *cb_index_param_out = d3d::kNoIndex;
    *cb_index_dword_out = 0;
    *cb_index_stride_out = 0;
    if (cb_byte_offset % 4 != 0) {
        *why = "byte offset " + std::to_string(cb_byte_offset) + " is not dword-aligned";
        return false;
    }
    if (cb_bit_offset >= 32 || cb_mask == 0) {
        *why = "bit_offset must be < 32 and mask must be non-zero";
        return false;
    }
    uint32_t idx_param = d3d::kNoIndex;
    uint32_t idx_dword = 0;
    if (idx_stride != 0) {
        if (!d3d::is_valid_cb_index_stride(idx_stride)) {
            *why = "index_offset stride " + std::to_string(idx_stride) + " must be 1 or dword-aligned";
            return false;
        }
        const int idx_pi = root_constant_for_user_sgpr(rs, compute, idx_user_sgpr, &idx_dword, base);
        if (idx_pi < 0) {
            *why = "index_offset s" + std::to_string(idx_user_sgpr) + " is not inside a root-constants parameter";
            return false;
        }
        idx_param = static_cast<uint32_t>(idx_pi);
    }
    uint32_t into = 0;
    const int pi = cbv == ReflectedCbv::RootConstants
                       ? root_parameter_containing_user_sgpr(rs, compute, user_sgpr, &into, base)
                       : root_parameter_for_user_sgpr(rs, compute, user_sgpr, base);
    if (pi < 0) {
        const ImplicitHeapSgpr implicit = implicit_heap_for_user_sgpr(rs, compute, user_sgpr, base);
        if (implicit != ImplicitHeapSgpr::None) {
            if (cbv == ReflectedCbv::RootConstants) {
                *why = "s" + std::to_string(user_sgpr) + " is an implicit " +
                       (implicit == ImplicitHeapSgpr::Sampler ? "sampler" : "resource") +
                       " heap pointer, not root constants";
                return false;
            }
            if (implicit == ImplicitHeapSgpr::Sampler) {
                *why = "s" + std::to_string(user_sgpr) +
                       " is the implicit sampler heap, not a CBV_SRV_UAV descriptor heap";
                return false;
            }
            const uint32_t table_off =
                (cbv == ReflectedCbv::RootDescriptor && !root_table_offset_given) ? 0u : table_byte_offset;
            if (table_off % kTableSlotBytes != 0) {
                *why = "implicit resource heap at s" + std::to_string(user_sgpr) + ": byte offset " +
                       std::to_string(table_off) + " is not a descriptor boundary";
                return false;
            }
            *pi_out = -1;
            *from = d3d::HeapIndexSource::CbTable;
            *cb_table_slot = table_off / kTableSlotBytes;
            *cb_byte_offset_out = cb_byte_offset;
            *cb_index_param_out = idx_param;
            *cb_index_dword_out = idx_dword;
            *cb_index_stride_out = idx_stride;
            *is_implicit_heap_out = true;
            return true;
        }
        *why = cbv == ReflectedCbv::RootConstants
                   ? "no root parameter covers s" + std::to_string(user_sgpr)
                   : "no root parameter starts at s" + std::to_string(user_sgpr);
        return false;
    }
    const d3d::RootParameterDesc& p = rs.parameters[static_cast<size_t>(pi)];
    const auto pname = [pi]() { return "root parameter " + std::to_string(pi); };
    uint32_t eff_byte_offset = cb_byte_offset;
    auto is_sampler_table = [&]() {
        for (const d3d::DescriptorRangeDesc& r : p.ranges) {
            if (r.range_type == d3d::DescriptorRangeType::Sampler) {
                return true;
            }
        }
        return false;
    };
    switch (cbv) {
        case ReflectedCbv::RootDescriptor:
            if (p.parameter_type == d3d::RootParameterType::Cbv ||
                p.parameter_type == d3d::RootParameterType::Srv || p.parameter_type == d3d::RootParameterType::Uav) {
                *from = d3d::HeapIndexSource::CbRootDescriptor;
            } else if (p.parameter_type == d3d::RootParameterType::DescriptorTable && !is_sampler_table()) {
                const uint32_t table_off = root_table_offset_given ? table_byte_offset : 0u;
                if (table_off % kTableSlotBytes != 0) {
                    *why = pname() + ": byte offset " + std::to_string(table_off) + " is not a descriptor boundary";
                    return false;
                }
                *from = d3d::HeapIndexSource::CbTable;
                *cb_table_slot = table_off / kTableSlotBytes;
                *is_root_table_out = true;
                if (!root_table_offset_given) {
                    ++(*root_table_coercions);
                }
            } else {
                *why = pname() + " is not a root CBV";
                return false;
            }
            break;
        case ReflectedCbv::RootConstants: {
            const uint64_t eff = uint64_t{cb_byte_offset} + uint64_t{into} * 4u;
            if (p.parameter_type != d3d::RootParameterType::Constants32Bit || eff > UINT32_MAX ||
                eff / 4u >= p.num_32bit_values) {
                *why = pname() + " is not root constants covering byte " + std::to_string(eff);
                return false;
            }
            eff_byte_offset = static_cast<uint32_t>(eff);
            *from = d3d::HeapIndexSource::CbRootConstants;
            break;
        }
        case ReflectedCbv::Table: {
            if (p.parameter_type != d3d::RootParameterType::DescriptorTable || is_sampler_table()) {
                *why = pname() + " is not a CBV_SRV_UAV descriptor table";
                return false;
            }
            if (table_byte_offset % kTableSlotBytes != 0) {
                *why = pname() + ": byte offset " + std::to_string(table_byte_offset) + " is not a descriptor boundary";
                return false;
            }
            *from = d3d::HeapIndexSource::CbTable;
            *cb_table_slot = table_byte_offset / kTableSlotBytes;
            break;
        }
    }
    *pi_out = pi;
    *cb_byte_offset_out = eff_byte_offset;
    *cb_index_param_out = idx_param;
    *cb_index_dword_out = idx_dword;
    *cb_index_stride_out = idx_stride;
    return true;
}

// An `index_chain` joined to the root signature (gpu/dyn_index_join.h, #2419); 0 when it cannot be.
uint32_t join_index_chain(const d3d::RootSignatureDesc& rs, bool compute, uint32_t id, bool sampler, uint32_t base) {
    const dyn_index::ReflectedChain* chain = dyn_index::reflected_chain(id);
    uint64_t coercions = 0;
    dyn_index::JoinedChain joined;
    std::string why;
    const auto sgpr = [&](uint32_t s, dyn_index::SgprRef* out, std::string*) {
        const int pi = root_constant_for_user_sgpr(rs, compute, s, &out->dword, base);
        out->parameter = static_cast<uint32_t>(pi);
        return pi >= 0;
    };
    const auto cbv = [&](const dyn_index::ReflectedCbvRef& c, dyn_index::CbvRef* out, std::string* w) {
        int pi = -1;
        uint32_t ip = 0, idw = 0, is = 0;
        bool root_table = false, implicit = false;
        const bool ok = join_single_cbv_ref(rs, compute, static_cast<ReflectedCbv>(c.shape), c.user_sgpr,
                                            c.table_byte_offset, c.table_offset_given, 0, 0, 0xffffffffu, 0, 0, &pi,
                                            &out->source, &out->table_slot, &out->byte_base, &ip, &idw, &is,
                                            &root_table, &implicit, &coercions, w, base);
        out->parameter = pi < 0 ? d3d::kNoIndex : static_cast<uint32_t>(pi);
        return ok;
    };
    const bool ok = chain != nullptr && chain->sampler_heap == sampler &&
                    dyn_index::join_chain(*chain, sgpr, cbv, &joined, &why);
    return ok ? dyn_index::intern_joined_chain(joined) : 0u;
}

// The constant buffer a CB-indexed index or a lane-indexed window base is read from (G62): the
// root parameter at b.user_sgpr (or the SM 6.6 implicit ResourceDescriptorHeap SGPR when 0x400 is
// set), checked against b.cbv, plus optional mutually-exclusive depth-1 `cbv_index_offset` (#663).
bool join_cb_dword(const d3d::RootSignatureDesc& rs, bool compute, const ReflectedBinding& b, JoinedCbDword* out,
                   bool* is_root_table_out, bool* is_implicit_heap_out, uint64_t* root_table_coercions,
                   std::string* why, uint32_t base) {
    *out = JoinedCbDword{};
    const ReflectedBindingExt* ext = b.extended();
    const uint32_t b_cb_byte_offset = ext != nullptr ? ext->cb_byte_offset : 0u;
    const uint32_t b_cb_bit_offset = ext != nullptr ? ext->cb_bit_offset : 0u;
    const uint32_t b_cb_mask = ext != nullptr ? ext->cb_mask : 0xffffffffu;
    const uint32_t b_cb_index_stride = ext != nullptr ? ext->cb_index_stride : 0u;
    const uint32_t b_cb_index_user_sgpr = ext != nullptr ? ext->cb_index_user_sgpr : 0u;
    const uint32_t b_cb_outer_stride = ext != nullptr ? ext->cb_outer_stride : 0u;
    const uint32_t b_user_sgpr = ext != nullptr ? ext->user_sgpr : b.user_sgpr();
    const uint32_t b_table_byte_offset = ext != nullptr ? ext->table_byte_offset : b.table_byte_offset();
    const ReflectedCbv b_cbv = ext != nullptr ? ext->cbv : ReflectedCbv::RootDescriptor;
    if (b_cb_index_stride != 0 && b_cb_outer_stride != 0) {
        *why = "index_offset and cbv_index_offset are mutually exclusive";
        return false;
    }
    if (!join_single_cbv_ref(rs, compute, b_cbv, b_user_sgpr, b_table_byte_offset, b.root_table_offset_given,
                             b_cb_byte_offset, b_cb_bit_offset, b_cb_mask, b_cb_index_user_sgpr, b_cb_index_stride,
                             &out->pi, &out->from, &out->cb_table_slot, &out->cb_byte_offset, &out->cb_index_param,
                             &out->cb_index_dword, &out->cb_index_stride, is_root_table_out, is_implicit_heap_out,
                             root_table_coercions, why, base)) {
        return false;
    }
    if (b_cb_outer_stride != 0) {
        if (!d3d::is_valid_cb_index_stride(b_cb_outer_stride)) {
            *why = "cbv_index_offset stride " + std::to_string(b_cb_outer_stride) + " must be 1 or dword-aligned";
            return false;
        }
        int outer_pi = -1;
        std::string outer_why;
        if (!join_single_cbv_ref(rs, compute, ext->cb_outer_cbv, ext->cb_outer_user_sgpr,
                                 ext->cb_outer_table_byte_offset, ext->cb_outer_root_table_offset_given,
                                 ext->cb_outer_byte_offset, ext->cb_outer_bit_offset, ext->cb_outer_mask,
                                 ext->cb_outer_index_user_sgpr, ext->cb_outer_index_stride, &outer_pi,
                                 &out->cb_outer_source, &out->cb_outer_table_slot, &out->cb_outer_byte_offset,
                                 &out->cb_outer_index_param, &out->cb_outer_index_dword, &out->cb_outer_index_stride,
                                 is_root_table_out, is_implicit_heap_out, root_table_coercions, &outer_why, base)) {
            *why = "cbv_index_offset: " + outer_why;
            return false;
        }
        out->cb_outer_param = outer_pi < 0 ? d3d::kNoIndex : static_cast<uint32_t>(outer_pi);
        out->cb_outer_bit_offset = ext->cb_outer_bit_offset;
        out->cb_outer_mask = ext->cb_outer_mask;
        out->cb_outer_stride = b_cb_outer_stride;
    }
    return true;
}

struct StageJoinedBinding {
    std::pair<uint32_t, uint32_t> key{};
    const ReflectedBinding* src = nullptr;
    bridge::LayoutBinding lb{};
    bool unresolved = false;
    UnresolvedReasonKind unresolved_reason = UnresolvedReasonKind::Unspecified;
    bool outside_rs = false;
    bool lane_array = false;
    bool lane_scalar = false;
    bool root_table = false;
    bool implicit_heap = false;
};

// Candidate GFX10.3 shifted user-data bases for a graphics stage whose user SGPRs fall past the
// default s8 range: try canonical NGG/merged (s16) and 4-SGPR-shifted (s12) bases first, then
// bases derived by aligning the stage's minimum user SGPR with each root parameter (even bases
// first, bounded to valid graphics user SGPR bases <= 24). Stored inline on the stack (at most 16
// possible values in 9..24; zero heap allocations).
struct ShiftedBaseCandidates {
    std::array<uint32_t, 16> data{};
    uint32_t count = 0;

    const uint32_t* begin() const noexcept { return data.data(); }
    const uint32_t* end() const noexcept { return data.data() + count; }
};

ShiftedBaseCandidates collect_shifted_user_data_bases(const d3d::RootSignatureDesc& rs,
                                                      const StageReflection& refl) noexcept {
    constexpr uint32_t kMaxShiftedUserDataBase = 24;
    uint32_t min_sgpr = UINT32_MAX;
    auto scan_binding = [&](const ReflectedBinding& b) noexcept {
        const ReflectedBindingExt* ext = b.extended();
        switch (b.source) {
            case ReflectedSource::Table:
            case ReflectedSource::RootConstants:
            case ReflectedSource::RootDescriptor:
            case ReflectedSource::CbvIndexedSamplerHeap:
            case ReflectedSource::CbvIndexedResourceHeap:
                min_sgpr = std::min(min_sgpr, ext != nullptr ? ext->user_sgpr : b.user_sgpr());
                if (ext != nullptr && ext->cb_index_stride != 0) {
                    min_sgpr = std::min(min_sgpr, ext->cb_index_user_sgpr);
                }
                if (ext != nullptr && ext->cb_outer_stride != 0) {
                    min_sgpr = std::min(min_sgpr, ext->cb_outer_user_sgpr);
                    if (ext->cb_outer_index_stride != 0) {
                        min_sgpr = std::min(min_sgpr, ext->cb_outer_index_user_sgpr);
                    }
                }
                break;
            case ReflectedSource::LaneIndexedSamplerHeap:
            case ReflectedSource::LaneIndexedResourceHeap:
                if (ext != nullptr && ext->lane_has_window_base) {
                    min_sgpr = std::min(min_sgpr, ext->user_sgpr);
                    if (ext->cb_index_stride != 0) {
                        min_sgpr = std::min(min_sgpr, ext->cb_index_user_sgpr);
                    }
                    if (ext->cb_outer_stride != 0) {
                        min_sgpr = std::min(min_sgpr, ext->cb_outer_user_sgpr);
                        if (ext->cb_outer_index_stride != 0) {
                            min_sgpr = std::min(min_sgpr, ext->cb_outer_index_user_sgpr);
                        }
                    }
                }
                break;
            case ReflectedSource::SamplerHeap:
            case ReflectedSource::ResourceHeap:
                min_sgpr = std::min(min_sgpr, ext != nullptr ? ext->heap_index_sgpr : 0u);
                break;
            case ReflectedSource::StaticSampler:
            case ReflectedSource::InlineSampler: case ReflectedSource::CubeArrayLut: case ReflectedSource::SbufStrideTable: case ReflectedSource::TexBankLut: case ReflectedSource::TexBankSlot:
                break;
            case ReflectedSource::Unresolved:
                if (const dyn_index::ReflectedChain* ch = dyn_index::reflected_chain(b.index_chain()); ch != nullptr) {
                    for (const dyn_index::Insn& in : ch->program.insns) if (in.op == dyn_index::Op::Sgpr) min_sgpr = std::min(min_sgpr, in.arg);
                    for (const dyn_index::ReflectedCbvRef& c : ch->cbvs) min_sgpr = std::min(min_sgpr, c.user_sgpr);
                }
                break;
        }
    };
    for (const ReflectedBinding& b : refl.bindings) {
        scan_binding(b);
    }
    for (const ReflectedBinding& b : refl.ro_pack_entries()) {
        scan_binding(b);
    }
    for (const ReflectedBinding& b : refl.st_spill_entries()) {
        scan_binding(b);
    }
    ShiftedBaseCandidates candidates{};
    uint32_t seen_mask = 0;
    auto add_unique = [&](uint32_t base) noexcept {
        if (base <= kGraphicsUserDataBase || base > kMaxShiftedUserDataBase) {
            return;
        }
        const uint32_t bit = 1u << (base - kGraphicsUserDataBase - 1u);
        if ((seen_mask & bit) == 0u) {
            seen_mask |= bit;
            candidates.data[candidates.count++] = base;
        }
    };
    add_unique(kMeshUserDataBase);  // 16: NGG / merged VS
    add_unique(12);                 // 12: 4-SGPR-shifted VS
    if (min_sgpr != UINT32_MAX) {
        std::array<uint32_t, 16> even_derived{};
        std::array<uint32_t, 16> odd_derived{};
        uint32_t even_count = 0;
        uint32_t odd_count = 0;
        uint32_t derived_mask = 0;
        auto record_derived = [&](uint32_t cand) noexcept {
            if (cand <= kGraphicsUserDataBase || cand > kMaxShiftedUserDataBase) {
                return;
            }
            const uint32_t bit = 1u << (cand - kGraphicsUserDataBase - 1u);
            if ((derived_mask & bit) != 0u) {
                return;
            }
            derived_mask |= bit;
            if ((cand % 2u) == 0u) {
                even_derived[even_count++] = cand;
            } else {
                odd_derived[odd_count++] = cand;
            }
        };
        uint32_t param_off = 0;
        for (const d3d::RootParameterDesc& p : rs.parameters) {
            const uint32_t dwords = parameter_dwords(p);
            const uint32_t span = p.parameter_type == d3d::RootParameterType::Constants32Bit ? dwords : 1u;
            for (uint32_t d = 0; d < span; ++d) {
                const uint32_t off = param_off + d;
                if (min_sgpr >= off) {
                    record_derived(min_sgpr - off);
                }
            }
            param_off += dwords;
        }
        if ((rs.flags & d3d::RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed) != 0) {
            if (min_sgpr >= param_off) {
                record_derived(min_sgpr - param_off);
            }
            ++param_off;
        }
        if ((rs.flags & d3d::RootSignatureFlags::SamplerHeapDirectlyIndexed) != 0) {
            if (min_sgpr >= param_off) {
                record_derived(min_sgpr - param_off);
            }
        }
        for (uint32_t i = 0; i < even_count; ++i) {
            add_unique(even_derived[i]);
        }
        for (uint32_t i = 0; i < odd_count; ++i) {
            add_unique(odd_derived[i]);
        }
    }
    return candidates;
}

bool resolve_binding_list(const d3d::RootSignatureDesc& rs, bool compute, std::span<const ReflectedBinding> bindings,
                          uint32_t visibility, uint32_t stage_base, const JoinOptions& options,
                          std::vector<StageJoinedBinding>* out_bindings, std::string* stage_report,
                          bool* had_uncovered_user_sgpr, uint64_t* root_table_coercions,
                          bool allow_unresolved_storage = false) {
    out_bindings->reserve(out_bindings->size() + bindings.size());
    bool stage_ok = true;
    auto fail = [&](const ReflectedBinding& b, const std::string& why) {
        *stage_report += binding_key(b) + ": " + why + "\n";
        stage_ok = false;
    };
    for (const ReflectedBinding& b : bindings) {
        if (b.group >= 16u) {
            fail(b, "binding group " + std::to_string(b.group) + " out of range");
            continue;
        }
        bridge::LayoutBinding lb;
        lb.entry.binding = b.binding;
        lb.join.binding = b.binding;
        lb.entry.visibility = visibility;
        bool is_unresolved = false;
        UnresolvedReasonKind unresolved_reason = UnresolvedReasonKind::Unspecified;
        bool is_outside_rs = false;
        bool is_lane_array = false;
        bool is_lane_scalar = false;
        bool is_root_table = false;
        bool is_implicit_heap = false;
        // Where the descriptor comes from, as a root-signature register.
        d3d::DescriptorRangeType cls = d3d::DescriptorRangeType::Srv;
        uint32_t reg = 0, space = 0;
        if (b.source == ReflectedSource::SamplerHeap || b.source == ReflectedSource::ResourceHeap) {
            const ReflectedBindingExt* ext = b.extended();
            const uint32_t b_heap_shift = ext != nullptr ? ext->heap_shift : 0u;
            const uint32_t b_heap_stride = ext != nullptr ? ext->heap_stride : 0u;
            const uint32_t b_heap_index_sgpr = ext != nullptr ? ext->heap_index_sgpr : 0u;
            const uint32_t b_heap_base_sgpr = ext != nullptr ? ext->heap_base_sgpr : 0u;
            if (b_heap_shift >= 32) {
                fail(b, "heap shift " + std::to_string(b_heap_shift) + " must be < 32");
                continue;
            }
            // Heap-indexed: the index must be a root constant; the class follows the kind.
            uint32_t dword = 0;
            const int pi = root_constant_for_user_sgpr(rs, compute, b_heap_index_sgpr, &dword, stage_base);
            if (pi < 0) {
                if (root_parameter_containing_user_sgpr(rs, compute, b_heap_index_sgpr, nullptr, stage_base) < 0) {
                    *had_uncovered_user_sgpr = true;
                }
                fail(b, "s" + std::to_string(b_heap_index_sgpr) + " is not inside a root-constants parameter");
                continue;
            }
            const bool sampler_kind =
                b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler;
            if ((b.source == ReflectedSource::SamplerHeap) != sampler_kind) {
                fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot come from the " +
                            (b.source == ReflectedSource::SamplerHeap ? "sampler" : "resource") + " heap");
                continue;
            }
            const ImplicitHeapSgpr implicit_base =
                implicit_heap_for_user_sgpr(rs, compute, b_heap_base_sgpr, stage_base);
            if (implicit_base != ImplicitHeapSgpr::None) {
                if ((implicit_base == ImplicitHeapSgpr::Sampler) != (b.source == ReflectedSource::SamplerHeap)) {
                    fail(b, "s" + std::to_string(b_heap_base_sgpr) + " is the implicit " +
                                (implicit_base == ImplicitHeapSgpr::Sampler ? "sampler" : "resource") +
                                " heap, not the " +
                                (b.source == ReflectedSource::SamplerHeap ? "sampler" : "resource") + " heap");
                    continue;
                }
                is_implicit_heap = true;
            }
            cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                  : sampler_kind                          ? d3d::DescriptorRangeType::Sampler
                  : (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)
                      ? d3d::DescriptorRangeType::Uav
                      : d3d::DescriptorRangeType::Srv;
            lb.join.heap = sampler_kind ? d3d::HeapAccess::Sampler : d3d::HeapAccess::Resource;
            lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage || b.kind == ReflectedBindingKind::Uniform;
            lb.join.heap_index_parameter = static_cast<uint32_t>(pi); lb.join.heap_index_dword = dword;
            lb.join.heap_shift = b_heap_shift;
            if (b_heap_stride != 0 && b_heap_stride != (1u << b_heap_shift)) {
                lb.join.heap_stride = b_heap_stride;
            }
        } else if (b.source == ReflectedSource::CbvIndexedSamplerHeap ||
                   b.source == ReflectedSource::CbvIndexedResourceHeap) {
            const ReflectedBindingExt* ext = b.extended();
            const uint32_t b_heap_shift = ext != nullptr ? ext->heap_shift : 0u;
            const uint32_t b_heap_stride = ext != nullptr ? ext->heap_stride : 0u;
            const uint32_t b_user_sgpr = ext != nullptr ? ext->user_sgpr : b.user_sgpr();
            const uint32_t b_cb_index_stride = ext != nullptr ? ext->cb_index_stride : 0u;
            const uint32_t b_cb_index_user_sgpr = ext != nullptr ? ext->cb_index_user_sgpr : 0u;
            const uint32_t b_cb_outer_stride = ext != nullptr ? ext->cb_outer_stride : 0u;
            const uint32_t b_cb_outer_user_sgpr = ext != nullptr ? ext->cb_outer_user_sgpr : 0u;
            const uint32_t b_cb_outer_index_stride = ext != nullptr ? ext->cb_outer_index_stride : 0u;
            const uint32_t b_cb_outer_index_user_sgpr = ext != nullptr ? ext->cb_outer_index_user_sgpr : 0u;
            if (b_heap_shift >= 32) {
                fail(b, "heap shift " + std::to_string(b_heap_shift) + " must be < 32");
                continue;
            }
            // CB-indexed heap (G62): the CB is the root parameter at user_sgpr; the index is read
            // from it at draw time, the class follows the kind.
            JoinedCbDword jcb{};
            std::string why;
            if (!join_cb_dword(rs, compute, b, &jcb, &is_root_table, &is_implicit_heap, root_table_coercions, &why,
                               stage_base)) {
                if (root_parameter_containing_user_sgpr(rs, compute, b_user_sgpr, nullptr, stage_base) < 0 ||
                    (b_cb_index_stride != 0 &&
                     root_parameter_containing_user_sgpr(rs, compute, b_cb_index_user_sgpr, nullptr, stage_base) < 0) ||
                    (b_cb_outer_stride != 0 &&
                     (root_parameter_containing_user_sgpr(rs, compute, b_cb_outer_user_sgpr, nullptr, stage_base) < 0 ||
                      (b_cb_outer_index_stride != 0 &&
                       root_parameter_containing_user_sgpr(rs, compute, b_cb_outer_index_user_sgpr, nullptr,
                                                           stage_base) < 0)))) {
                    *had_uncovered_user_sgpr = true;
                }
                fail(b, why);
                continue;
            }
            const bool sampler_kind =
                b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler;
            if ((b.source == ReflectedSource::CbvIndexedSamplerHeap) != sampler_kind) {
                fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot come from the " +
                            (b.source == ReflectedSource::CbvIndexedSamplerHeap ? "sampler" : "resource") + " heap");
                continue;
            }
            cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                  : sampler_kind                          ? d3d::DescriptorRangeType::Sampler
                  : (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)
                      ? d3d::DescriptorRangeType::Uav
                      : d3d::DescriptorRangeType::Srv;
            lb.join.heap = sampler_kind ? d3d::HeapAccess::Sampler : d3d::HeapAccess::Resource;
            lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage || b.kind == ReflectedBindingKind::Uniform;
            lb.join.heap_index_parameter = jcb.pi < 0 ? d3d::kNoIndex : static_cast<uint32_t>(jcb.pi); lb.join.heap_index_source = jcb.from;
            lb.join.cb_table_slot = jcb.cb_table_slot;
            lb.join.heap_shift = b_heap_shift;
            if (b_heap_stride != 0 && b_heap_stride != (1u << b_heap_shift)) {
                lb.join.heap_stride = b_heap_stride;
            }
            lb.join.cb_byte_offset = jcb.cb_byte_offset;
            lb.join.cb_bit_offset = ext != nullptr ? ext->cb_bit_offset : 0u;
            lb.join.cb_mask = ext != nullptr ? ext->cb_mask : 0xffffffffu;
            lb.join.cb_index_parameter = jcb.cb_index_param;
            lb.join.cb_index_dword = jcb.cb_index_dword;
            lb.join.cb_index_stride = jcb.cb_index_stride;
            if (jcb.cb_outer_stride != 0) {
                lb.join.cb_outer_source = jcb.cb_outer_source;
                lb.join.cb_outer_parameter = jcb.cb_outer_param;
                lb.join.cb_outer_table_slot = jcb.cb_outer_table_slot;
                lb.join.cb_outer_byte_offset = jcb.cb_outer_byte_offset;
                lb.join.cb_outer_bit_offset = jcb.cb_outer_bit_offset;
                lb.join.cb_outer_mask = jcb.cb_outer_mask;
                lb.join.cb_outer_stride = jcb.cb_outer_stride;
                lb.join.cb_outer_index_parameter = jcb.cb_outer_index_param;
                lb.join.cb_outer_index_dword = jcb.cb_outer_index_dword;
                lb.join.cb_outer_index_stride = jcb.cb_outer_index_stride;
            }
        } else if (b.source == ReflectedSource::LaneIndexedSamplerHeap ||
                   b.source == ReflectedSource::LaneIndexedResourceHeap) {
            const ReflectedBindingExt* ext = b.extended();
            const uint32_t b_lane_max_count = ext != nullptr ? ext->lane_max_count : 0u;
            const uint32_t b_heap_shift = ext != nullptr ? ext->heap_shift : 0u;
            const uint32_t b_heap_stride = ext != nullptr ? ext->heap_stride : 0u;
            const bool b_lane_has_window_base = ext != nullptr ? ext->lane_has_window_base : false;
            const uint32_t b_user_sgpr = ext != nullptr ? ext->user_sgpr : b.user_sgpr();
            const uint32_t b_cb_index_stride = ext != nullptr ? ext->cb_index_stride : 0u;
            const uint32_t b_cb_index_user_sgpr = ext != nullptr ? ext->cb_index_user_sgpr : 0u;
            const uint32_t b_cb_outer_stride = ext != nullptr ? ext->cb_outer_stride : 0u;
            const uint32_t b_cb_outer_user_sgpr = ext != nullptr ? ext->cb_outer_user_sgpr : 0u;
            const uint32_t b_cb_outer_index_stride = ext != nullptr ? ext->cb_outer_index_stride : 0u;
            const uint32_t b_cb_outer_index_user_sgpr = ext != nullptr ? ext->cb_outer_index_user_sgpr : 0u;
            if (b_lane_max_count == 0 || b_lane_max_count > kMaxLaneIndexedWindow || b_heap_shift >= 32) {
                fail(b, "lane-indexed heap needs max_count in 1.." + std::to_string(kMaxLaneIndexedWindow) +
                            " and shift < 32");
                continue;
            }
            // Lane-indexed heap window (G62): validated like a CB-indexed source. With a consumer
            // that binds binding arrays (JoinOptions::binding_arrays) it joins as an array of
            // lane_max_count heap descriptors starting at the window base; otherwise it degrades
            // to a single scalar heap binding at window_base + 0 (or constant slot 0 without
            // window_base), keeping telemetry in JoinStats::lane_indexed_bindings.
            const bool sampler_kind =
                b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler;
            if ((b.source == ReflectedSource::LaneIndexedSamplerHeap) != sampler_kind) {
                fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot come from the " +
                            (b.source == ReflectedSource::LaneIndexedSamplerHeap ? "sampler" : "resource") +
                            " heap");
                continue;
            }
            JoinedCbDword jcb{};
            jcb.from = d3d::HeapIndexSource::Constant;
            if (b_lane_has_window_base) {
                std::string why;
                if (!join_cb_dword(rs, compute, b, &jcb, &is_root_table, &is_implicit_heap, root_table_coercions, &why,
                                   stage_base)) {
                    if (root_parameter_containing_user_sgpr(rs, compute, b_user_sgpr, nullptr, stage_base) < 0 ||
                        (b_cb_index_stride != 0 &&
                         root_parameter_containing_user_sgpr(rs, compute, b_cb_index_user_sgpr, nullptr, stage_base) <
                             0) ||
                        (b_cb_outer_stride != 0 &&
                         (root_parameter_containing_user_sgpr(rs, compute, b_cb_outer_user_sgpr, nullptr, stage_base) <
                              0 ||
                          (b_cb_outer_index_stride != 0 &&
                           root_parameter_containing_user_sgpr(rs, compute, b_cb_outer_index_user_sgpr, nullptr,
                                                               stage_base) < 0)))) {
                        *had_uncovered_user_sgpr = true;
                    }
                    fail(b, "window base: " + why);
                    continue;
                }
            }
            cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                  : sampler_kind                          ? d3d::DescriptorRangeType::Sampler
                  : (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)
                      ? d3d::DescriptorRangeType::Uav
                      : d3d::DescriptorRangeType::Srv;
            lb.join.heap = sampler_kind ? d3d::HeapAccess::Sampler : d3d::HeapAccess::Resource;
            lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage || b.kind == ReflectedBindingKind::Uniform;
            lb.join.heap_index_source = jcb.from; lb.join.heap_shift = b_heap_shift;
            // S63 emits a non-power-of-two scale (s_mul_i32 * 24) as shift 0 plus that stride;
            // a power-of-two stride is the shift itself.
            if (b_heap_stride != 0 && b_heap_stride != (1u << b_heap_shift)) {
                lb.join.heap_stride = b_heap_stride;
            }
            if (b_lane_has_window_base) {
                lb.join.heap_index_parameter = jcb.pi < 0 ? d3d::kNoIndex : static_cast<uint32_t>(jcb.pi);
                lb.join.cb_table_slot = jcb.cb_table_slot;
                lb.join.cb_byte_offset = jcb.cb_byte_offset;
                lb.join.cb_bit_offset = ext != nullptr ? ext->cb_bit_offset : 0u;
                lb.join.cb_mask = ext != nullptr ? ext->cb_mask : 0xffffffffu;
                lb.join.cb_index_parameter = jcb.cb_index_param;
                lb.join.cb_index_dword = jcb.cb_index_dword;
                lb.join.cb_index_stride = jcb.cb_index_stride;
                if (jcb.cb_outer_stride != 0) {
                    lb.join.cb_outer_source = jcb.cb_outer_source;
                    lb.join.cb_outer_parameter = jcb.cb_outer_param;
                    lb.join.cb_outer_table_slot = jcb.cb_outer_table_slot;
                    lb.join.cb_outer_byte_offset = jcb.cb_outer_byte_offset;
                    lb.join.cb_outer_bit_offset = jcb.cb_outer_bit_offset;
                    lb.join.cb_outer_mask = jcb.cb_outer_mask;
                    lb.join.cb_outer_stride = jcb.cb_outer_stride;
                    lb.join.cb_outer_index_parameter = jcb.cb_outer_index_param;
                    lb.join.cb_outer_index_dword = jcb.cb_outer_index_dword;
                    lb.join.cb_outer_index_stride = jcb.cb_outer_index_stride;
                }
            }
            if (options.binding_arrays) {
                lb.join.array_size = b_lane_max_count;
                lb.entry.binding_array_size = static_cast<uint16_t>(b_lane_max_count);
                is_lane_array = true;
            } else {
                lb.join.array_size = 0;
                lb.join.array_index = 0;
                lb.entry.binding_array_size = 0;
                is_lane_scalar = true;
            }
        } else if (b.source == ReflectedSource::InlineSampler) {
            if (b.kind != ReflectedBindingKind::Sampler && b.kind != ReflectedBindingKind::ComparisonSampler) {
                fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot take an inline sampler");
                continue;
            }
            d3d::SamplerDesc desc;
            const std::array<uint32_t, 4> sw = b.sampler_words();
            const bridge::DecodeStatus st_dec = bridge::decode_sampler_words(sw.data(), &desc);
            if (st_dec != bridge::DecodeStatus::Ok) {
                fail(b, std::string("the inline sampler words do not decode (") + bridge::decode_status_name(st_dec) +
                            ")");
                continue;
            }
            cls = d3d::DescriptorRangeType::Sampler;
            reg = space = d3d::kNoIndex;
            lb.join.inline_sampler = true;
            lb.join.sampler = gfx10::d3d12_from_sampler_for_comparison(
                gfx10::decode_sampler(sw.data()), b.kind == ReflectedBindingKind::ComparisonSampler);
        } else if (b.source == ReflectedSource::Unresolved) {
            if (!allow_unresolved_storage &&
                (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)) {
                fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot have an unresolved source");
                continue;
            }
            // The translator could not trace the descriptor (#482), or an st_spill entry was
            // explicitly marked null/unbound: bind as unresolved (zero-dim dummy for st_spill).
            const bool sampler_kind =
                b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler;
            cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                  : sampler_kind                          ? d3d::DescriptorRangeType::Sampler
                  : (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)
                      ? d3d::DescriptorRangeType::Uav
                      : d3d::DescriptorRangeType::Srv;
            reg = space = d3d::kNoIndex;
            is_unresolved = true;
            unresolved_reason = b.unresolved_reason_kind;
            if (const uint32_t chain = b.index_chain(); chain != 0 && dyn_index::enabled()) {
                // Per-draw index chain (#2419): heap-indexed at the offset the chain evaluates to.
                lb.join.index_chain = join_index_chain(rs, compute, chain, sampler_kind, stage_base);
                if (lb.join.index_chain != 0) {
                    lb.join.heap = sampler_kind ? d3d::HeapAccess::Sampler : d3d::HeapAccess::Resource;
                    reg = space = 0;
                    is_unresolved = false;
                }
            }
        } else if (b.source == ReflectedSource::CubeArrayLut || b.source == ReflectedSource::TexBankLut) {
            if (b.kind != ReflectedBindingKind::ReadOnlyStorage && !(b.source == ReflectedSource::TexBankLut && b.kind == ReflectedBindingKind::Uniform)) { fail(b, "bank lut must be read_only_storage or uniform"); continue; }
            cls = (b.kind == ReflectedBindingKind::Uniform) ? d3d::DescriptorRangeType::Cbv : d3d::DescriptorRangeType::Srv; reg = space = d3d::kNoIndex; lb.join.cube_array_lut = true;
        } else if (b.source == ReflectedSource::TexBankSlot) {
            cls = (b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler) ? d3d::DescriptorRangeType::Sampler : d3d::DescriptorRangeType::Srv; reg = space = d3d::kNoIndex; lb.join.cube_array_lut = true;
        } else if (b.source == ReflectedSource::SbufStrideTable) { if (b.kind != ReflectedBindingKind::Uniform) { fail(b, "sbuf_stride_table must be uniform"); continue; } cls = d3d::DescriptorRangeType::Cbv; reg = space = d3d::kNoIndex; lb.join.sbuf_stride_table = true;
        } else if (b.source == ReflectedSource::StaticSampler) {
            cls = d3d::DescriptorRangeType::Sampler;
            const d3d::StaticSamplerDesc* ss = d3d::pick_static_sampler(
                rs, compute, visibility, b.static_sampler(), b.kind == ReflectedBindingKind::ComparisonSampler);
            reg = ss != nullptr ? ss->shader_register : d3d::kNoIndex;
            space = ss != nullptr ? ss->register_space : d3d::kNoIndex;
        } else {
            const uint32_t b_user_sgpr = b.user_sgpr();
            const uint32_t b_table_byte_offset = b.table_byte_offset();
            uint32_t into = 0;
            const int pi = root_parameter_containing_user_sgpr(rs, compute, b_user_sgpr, &into, stage_base);
            if (pi < 0) {
                const ImplicitHeapSgpr implicit_heap =
                    implicit_heap_for_user_sgpr(rs, compute, b_user_sgpr, stage_base);
                if (implicit_heap == ImplicitHeapSgpr::None) {
                    *had_uncovered_user_sgpr = true;
                    fail(b, "no root parameter covers s" + std::to_string(b_user_sgpr));
                    continue;
                }
                const bool is_sampler_heap = implicit_heap == ImplicitHeapSgpr::Sampler;
                if (b.source == ReflectedSource::RootConstants) {
                    *had_uncovered_user_sgpr = true;
                    fail(b, "s" + std::to_string(b_user_sgpr) + " is an implicit " +
                                (is_sampler_heap ? "sampler" : "resource") + " heap pointer, not root constants");
                    continue;
                }
                const bool sampler_kind =
                    b.kind == ReflectedBindingKind::Sampler || b.kind == ReflectedBindingKind::ComparisonSampler;
                if (is_sampler_heap && b.kind == ReflectedBindingKind::Uniform &&
                    b.source == ReflectedSource::RootDescriptor) {
                    // The stage reads raw dwords of the sampler heap (s_load of S# words through the
                    // SamplerDescriptorHeap pointer, e.g. to pick a sampler by a branch), which the
                    // translator declares as a uniform buffer over that SGPR. Our heap holds no console
                    // S# words to expose, and the samplers the stage samples with join on their own; bind
                    // the worker's default buffer (an unresolved register, as for #482) so the pipeline
                    // still joins instead of skipping every draw (mesh scene passes, #2214).
                    cls = d3d::DescriptorRangeType::Cbv;
                    reg = space = d3d::kNoIndex;
                    is_unresolved = true;
                } else {
                    if (sampler_kind != is_sampler_heap) {
                        *had_uncovered_user_sgpr = true;
                        fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot come from the implicit " +
                                    (is_sampler_heap ? "sampler" : "resource") + " heap at s" +
                                    std::to_string(b_user_sgpr));
                        continue;
                    }
                    const uint32_t table_byte_offset =
                        (b.source == ReflectedSource::RootDescriptor && !b.root_table_offset_given)
                            ? 0u
                            : b_table_byte_offset;
                    const uint32_t slot_bytes = is_sampler_heap ? bridge::kSamplerSlotBytes : kTableSlotBytes;
                    if (table_byte_offset % slot_bytes != 0) {
                        *had_uncovered_user_sgpr = true;
                        fail(b, std::string("implicit ") + (is_sampler_heap ? "sampler" : "resource") + " heap at s" +
                                    std::to_string(b_user_sgpr) + ": byte offset " + std::to_string(table_byte_offset) +
                                    " is not a descriptor boundary");
                        continue;
                    }
                    const uint32_t slot_index = table_byte_offset / slot_bytes;
                    cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                          : sampler_kind                          ? d3d::DescriptorRangeType::Sampler
                          : (b.kind == ReflectedBindingKind::Storage || b.kind == ReflectedBindingKind::StorageTexture)
                              ? d3d::DescriptorRangeType::Uav
                              : d3d::DescriptorRangeType::Srv;
                    reg = space = 0;
                    lb.join.heap = is_sampler_heap ? d3d::HeapAccess::Sampler : d3d::HeapAccess::Resource;
                    lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage || b.kind == ReflectedBindingKind::Uniform;
                    lb.join.heap_index_source = d3d::HeapIndexSource::Constant; lb.join.heap_index_parameter = d3d::kNoIndex;
                    lb.join.heap_index_dword = slot_index;
                    lb.join.heap_shift = is_sampler_heap ? 4u : 5u;
                    is_implicit_heap = true;
                }
            } else {
            if (into != 0 && (b.source == ReflectedSource::Table || b.source == ReflectedSource::RootDescriptor) &&
                rs.parameters[static_cast<size_t>(pi)].parameter_type != d3d::RootParameterType::DescriptorTable) {
                fail(b, "s" + std::to_string(b_user_sgpr) + " is dword " + std::to_string(into) + " of root parameter " +
                            std::to_string(pi) + ", not a table pointer or root descriptor");
                continue;
            }
            const d3d::RootParameterDesc& p = rs.parameters[static_cast<size_t>(pi)];
            const auto pname = [pi]() { return "root parameter " + std::to_string(pi); };
            ReflectedSource source = b.source;
            uint32_t table_byte_offset = b_table_byte_offset;
            lb.join.root_len_phase = options.root_len_phase && source == ReflectedSource::RootDescriptor &&
                                     b.kind == ReflectedBindingKind::ReadOnlyStorage && !b.root_table_offset_given;
            if (source == ReflectedSource::RootDescriptor &&
                p.parameter_type == d3d::RootParameterType::DescriptorTable) {
                // The stage builds its buffer from the SGPR that holds the table pointer (#482):
                // join the table's descriptor the sidecar names, else its first one.
                source = ReflectedSource::Table;
                table_byte_offset = b.root_table_offset_given ? b_table_byte_offset : 0;
                is_root_table = true;
                if (!b.root_table_offset_given) {
                    ++(*root_table_coercions);
                }
            }
            switch (source) {
                case ReflectedSource::Table: {
                    if (p.parameter_type != d3d::RootParameterType::DescriptorTable) {
                        fail(b, pname() + " is not a descriptor table");
                        continue;
                    }
                    bool sampler_table = false;
                    for (const d3d::DescriptorRangeDesc& r : p.ranges) {
                        sampler_table = sampler_table || r.range_type == d3d::DescriptorRangeType::Sampler;
                    }
                    const uint32_t slot_bytes = sampler_table ? bridge::kSamplerSlotBytes : kTableSlotBytes;
                    if (table_byte_offset % slot_bytes != 0) {
                        fail(b, pname() + ": byte offset " + std::to_string(table_byte_offset) +
                                    " is not a descriptor boundary");
                        continue;
                    }
                    const uint32_t slot_index = table_byte_offset / slot_bytes;
                    const bool read_only_kind = b.kind != ReflectedBindingKind::Storage &&
                                                b.kind != ReflectedBindingKind::StorageTexture;
                    const bool declared = table_slot_register(p, slot_index, &cls, &reg, &space);
                    if (!declared || (read_only_kind && !kind_accepts(b.kind, cls)) ||
                        (!read_only_kind && cls != d3d::DescriptorRangeType::Uav)) {
                        // A slot the root signature does not declare, or declares as another class:
                        // console stages read their tables as memory, past and regardless of the
                        // declared ranges. Join the slot itself, with the class the stage reads.
                        // That includes a writable binding over a declared SRV or CBV: the stage
                        // stores through the descriptor (image_store / buffer_store), so the slot
                        // holds a UAV-capable view on the console (#482: shared root signatures
                        // whose space-1 table lists a CBV where the stage's compact layout has a
                        // UAV). It is bound as a storage view; a slot that holds no UAV at draw
                        // time binds null (translate_view), as does a texture created without
                        // storage usage (see the state bridge).
                        const bool sampler_kind = b.kind == ReflectedBindingKind::Sampler ||
                                                  b.kind == ReflectedBindingKind::ComparisonSampler;
                        if (sampler_kind != sampler_table) {
                            fail(b, pname() + " has no descriptor at byte offset " +
                                        std::to_string(table_byte_offset) + " and is a " +
                                        (sampler_table ? "sampler" : "resource") + " table");
                            continue;
                        }
                        cls = b.kind == ReflectedBindingKind::Uniform ? d3d::DescriptorRangeType::Cbv
                              : sampler_kind                         ? d3d::DescriptorRangeType::Sampler
                              : (b.kind == ReflectedBindingKind::Storage ||
                                 b.kind == ReflectedBindingKind::StorageTexture)
                                  ? d3d::DescriptorRangeType::Uav
                                  : d3d::DescriptorRangeType::Srv;
                        reg = space = 0;
                        lb.join.table_parameter = static_cast<uint32_t>(pi);
                        lb.join.table_slot = slot_index;
                        lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage || b.kind == ReflectedBindingKind::Uniform;
                        is_outside_rs = true;
                    }
                    break;
                }
                case ReflectedSource::RootConstants:
                    if (p.parameter_type != d3d::RootParameterType::Constants32Bit) {
                        fail(b, pname() + " is not root constants");
                        continue;
                    }
                    cls = d3d::DescriptorRangeType::Cbv;
                    reg = p.shader_register;
                    space = p.register_space;
                    lb.join.root_constants = true;
                    lb.join.root_constants_dword_offset = into;
                    break;
                case ReflectedSource::RootDescriptor:
                    if (p.parameter_type == d3d::RootParameterType::Cbv) {
                        cls = d3d::DescriptorRangeType::Cbv;
                    } else if (p.parameter_type == d3d::RootParameterType::Srv) {
                        cls = d3d::DescriptorRangeType::Srv;
                    } else if (p.parameter_type == d3d::RootParameterType::Uav) {
                        cls = d3d::DescriptorRangeType::Uav;
                    } else {
                        fail(b, pname() + " is not a root descriptor");
                        continue;
                    }
                    reg = p.shader_register; space = p.register_space;
                    lb.join.allow_any_readonly_buffer = b.kind == ReflectedBindingKind::ReadOnlyStorage;
                    break;
                case ReflectedSource::StaticSampler:
                case ReflectedSource::SamplerHeap:
                case ReflectedSource::ResourceHeap:
                case ReflectedSource::InlineSampler:
                case ReflectedSource::CubeArrayLut: case ReflectedSource::SbufStrideTable: case ReflectedSource::TexBankLut: case ReflectedSource::TexBankSlot:
                case ReflectedSource::CbvIndexedSamplerHeap:
                case ReflectedSource::CbvIndexedResourceHeap:
                case ReflectedSource::LaneIndexedSamplerHeap:
                case ReflectedSource::LaneIndexedResourceHeap:
                case ReflectedSource::Unresolved:
                    break;
            }
            }
        }
        if (!lb.join.root_constants && !kind_accepts(b.kind, cls)) {
            fail(b, std::string("a ") + kind_name(b.kind) + " binding cannot take a " +
                        (cls == d3d::DescriptorRangeType::Cbv   ? "CBV"
                         : cls == d3d::DescriptorRangeType::Srv ? "SRV"
                         : cls == d3d::DescriptorRangeType::Uav ? "UAV"
                                                                : "sampler"));
            continue;
        }
        if (lb.join.root_constants && b.kind != ReflectedBindingKind::Uniform) {
            fail(b, "root constants bind as a uniform buffer only");
            continue;
        }
        lb.join.register_class = cls;
        lb.join.shader_register = reg;
        lb.join.register_space = space;
        // The WebGPU entry, from the reflection.
        switch (b.kind) {
            case ReflectedBindingKind::Uniform:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
                lb.entry.min_binding_size = b.min_binding_size;
                break;
            case ReflectedBindingKind::Storage:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
                if (b.has_view_dimension) lb.entry.view_dimension = static_cast<uint8_t>(b.view_dimension);
                lb.entry.min_binding_size = b.min_binding_size; break;
            case ReflectedBindingKind::ReadOnlyStorage:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
                if (b.source == ReflectedSource::CubeArrayLut) lb.entry.view_dimension = cube_array_heap::kCubeArrayLutViewDimTag;
                lb.entry.min_binding_size = b.min_binding_size; break;
            case ReflectedBindingKind::Texture:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
                lb.entry.binding_type = static_cast<uint8_t>(b.sample_type);
                lb.entry.view_dimension = static_cast<uint8_t>(b.view_dimension);
                if (is_lane_scalar && b.view_dimension == GpuTextureViewDimension::CubeArray) lb.entry.storage_format = cube_array_heap::kCubeArrayHeapStorageFormatTag;
                if (b.multisampled) lb.entry.flags |= GpuBindGroupLayoutEntryFlags::Multisampled;
                break;
            case ReflectedBindingKind::StorageTexture:
                if (b.storage_format == 0) {
                    fail(b, "a storage texture needs its format");
                    continue;
                }
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
                // The translator declares storage textures write-only (texture_storage_*<fmt, write>);
                // the layout must match, and read-write access is not even allowed for formats
                // such as rgba8unorm (WebGPU rejects the layout, the pipeline and the frame).
                lb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
                lb.entry.view_dimension = static_cast<uint8_t>(b.view_dimension);
                lb.entry.storage_format = b.storage_format;
                break;
            case ReflectedBindingKind::Sampler:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Sampler);
                lb.entry.binding_type = static_cast<uint8_t>(GpuSamplerBindingType::Filtering);
                break;
            case ReflectedBindingKind::ComparisonSampler:
                lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Sampler);
                lb.entry.binding_type = static_cast<uint8_t>(GpuSamplerBindingType::Comparison);
                break;
        }
        if (b.source == ReflectedSource::TexBankLut) lb.entry.storage_format = tex_bank_heap::lut_tag_for_kind(static_cast<tex_bank_heap::BankKind>(b.tex_bank_kind()));
        else if (b.source == ReflectedSource::TexBankSlot) lb.entry.storage_format = tex_bank_heap::encode_slot_tag(b.tex_bank_slot());
        out_bindings->push_back(StageJoinedBinding{{b.group, b.binding},
                                                   &b,
                                                   lb,
                                                   is_unresolved,
                                                   unresolved_reason,
                                                   is_outside_rs,
                                                   is_lane_array,
                                                   is_lane_scalar,
                                                   is_root_table,
                                                   is_implicit_heap});
    }
    return stage_ok;
}

bool resolve_stage_bindings(const d3d::RootSignatureDesc& rs, bool compute, const ReflectedStageRef& st,
                            uint32_t stage_base, const JoinOptions& options,
                            std::vector<StageJoinedBinding>* out_bindings,
                            std::vector<StageJoinedBinding>* out_ro_pack_bindings,
                            std::vector<StageJoinedBinding>* out_st_spill_bindings, std::string* stage_report,
                            bool* had_uncovered_user_sgpr, uint64_t* root_table_coercions) {
    const std::span<const ReflectedBinding> main_bindings(st.reflection->bindings.data(),
                                                          st.reflection->bindings.size());
    JoinOptions main_options = options;
    main_options.root_len_phase = st.reflection->has_mesh_output && st.reflection->mesh_root_len_phase;
    bool ok = resolve_binding_list(rs, compute, main_bindings, st.visibility, stage_base, main_options, out_bindings,
                                   stage_report, had_uncovered_user_sgpr, root_table_coercions);
    const std::span<const ReflectedBinding> ro_entries = st.reflection->ro_pack_entries();
    if (!ro_entries.empty()) {
        ok = resolve_binding_list(rs, compute, ro_entries, st.visibility, stage_base, options, out_ro_pack_bindings,
                                  stage_report, had_uncovered_user_sgpr, root_table_coercions) &&
             ok;
    }
    const std::span<const ReflectedBinding> sp_entries = st.reflection->st_spill_entries();
    if (!sp_entries.empty()) {
        ok = resolve_binding_list(rs, compute, sp_entries, st.visibility, stage_base, options, out_st_spill_bindings,
                                  stage_report, had_uncovered_user_sgpr, root_table_coercions,
                                  /*allow_unresolved_storage=*/true) &&
             ok;
    }
    return ok;
}

}  // namespace

size_t shift_legacy_fragment_bindings(StageReflectionIndex* index, uint32_t shift, const ShaderPackIndex* pack) {
    if (index == nullptr || shift == 0 || shift >= kMaxGroup0Binding) {
        return 0;
    }
    size_t shifted = 0;
    for (auto& [key, r] : *index) {
        bool fragment = r.stage == ReflectedStage::Fragment;
        if (pack != nullptr) {
            const auto it = pack->find(key);
            fragment = it != pack->end() && it->second == PackStage::Fragment;
        }
        if (!fragment || r.group0_binding_shift != 0) {
            continue;
        }
        uint32_t lo = UINT32_MAX;
        uint32_t hi = 0;
        for (const ReflectedBinding& b : r.bindings) {
            if (b.group == 0) {
                lo = std::min(lo, static_cast<uint32_t>(b.binding));
                hi = std::max(hi, static_cast<uint32_t>(b.binding));
            }
        }
        if (lo == UINT32_MAX || hi >= shift || hi + shift >= kMaxGroup0Binding) {
            continue;  // no group 0, already numbered from `shift`, or no room
        }
        for (ReflectedBinding& b : r.bindings) {
            if (b.group == 0) {
                b.binding = static_cast<uint16_t>(b.binding + shift);
            }
        }
        r.group0_binding_shift = static_cast<uint16_t>(shift); r.sbuf_stride_pool_id_ = static_cast<uint16_t>(sbuf_stride::shift_stage_table_bindings(r.sbuf_stride_pool_id_, shift)); ++shifted;
    }
    return shifted;
}

bool join_pipeline_layout(const d3d::RootSignatureDesc& rs, bool compute, const std::vector<ReflectedStageRef>& stages,
                          bridge::PipelineLayoutDesc* out, std::string* report, JoinStats* stats,
                          const JoinOptions& options) {
    struct JoinedBinding {
        uint64_t packed_key = 0;  // (uint64_t{group} << 32) | binding
        bridge::LayoutBinding lb{};
        bool unresolved = false;
        UnresolvedReasonKind unresolved_reason = UnresolvedReasonKind::Unspecified;
        bool outside_rs = false;
        bool lane_array = false;
        bool lane_scalar = false;
        bool root_table = false;
        bool implicit_heap = false;
    };
    size_t total_stage_bindings = 0;
    for (const ReflectedStageRef& st : stages) {
        if (st.reflection != nullptr) {
            total_stage_bindings += st.reflection->bindings.size();
        }
    }
    std::vector<JoinedBinding> joined;
    std::vector<uint64_t> joined_keys;  // parallel 8-byte keys for cache-dense scan (zero std::map node allocs)
    joined.reserve(total_stage_bindings);
    joined_keys.reserve(total_stage_bindings);
    uint64_t failed_lane_indexed = 0;
    uint64_t shifted_stages = 0;
    bool rt_arena = false;
    bool dyn_heap = false, dyn_heap_arena1 = false; uint8_t dyn_heap_extra = 0;
    bool dyn_heap_compute_only = true;
    std::vector<rt_residency::AddressSource> rt_sources;
    bool has_ro_pack = false;
    uint32_t ro_pack_visibility = 0, ro_pack_direct = 0;
    std::vector<JoinedBinding> ro_pack_joined;
    bool has_ro_pack_entries = false;
    bool has_st_spill = false;
    uint32_t st_spill_visibility = 0;
    std::vector<JoinedBinding> st_spill_joined;
    bool has_st_spill_entries = false;
    bool rect_list_expanded = false;
    bool ok = true;
    auto fail = [&](const ReflectedBinding& b, const std::string& why) {
        *report += binding_key(b) + ": " + why + "\n";
        ok = false;
    };
    std::vector<StageJoinedBinding> stage_bindings;
    std::vector<StageJoinedBinding> stage_ro_pack;
    std::vector<StageJoinedBinding> stage_st_spill;
    std::string stage_report;
    for (const ReflectedStageRef& st : stages) {
        if (st.reflection == nullptr) {
            continue;
        }
        if ((st.reflection->rt_arena_mask & ~0x3fu) != 0) {
            *report += "rt_arena_mask has bits outside group 3 bindings 16..21\n";
            ok = false;
        }
        if (st.reflection->rt_arena_mask != 0) {
            rt_arena = true;
        }
        if (st.reflection->has_dyn_heap) {
            dyn_heap = true;
            dyn_heap_arena1 = dyn_heap_arena1 || st.reflection->has_dyn_heap_arena1; dyn_heap_extra = std::max<uint8_t>(dyn_heap_extra, std::max<uint8_t>(st.reflection->dyn_heap_extra_arenas, st.reflection->has_dyn_heap_arena1 ? 1u : 0u));
        }
        if (st.reflection->stage != ReflectedStage::Compute ||
            (st.visibility != 0 && st.visibility != GpuShaderStageBits::Compute)) {
            dyn_heap_compute_only = false;
        }
        if (st.reflection->rect_list_expanded) {
            if (compute || st.reflection->stage != ReflectedStage::Vertex) {
                *report += "rect_list_expanded is only valid on vertex stages\n";
                ok = false;
            } else {
                rect_list_expanded = true;
            }
        }
        rt_sources.insert(rt_sources.end(), st.reflection->address_sources.begin(), st.reflection->address_sources.end());
        if (st.reflection->has_ro_pack || !st.reflection->ro_pack_entries().empty()) {
            has_ro_pack = true;
            const uint32_t stage_vis = st.visibility != 0
                                           ? st.visibility
                                           : (st.reflection->stage == ReflectedStage::Compute
                                                  ? GpuShaderStageBits::Compute
                                                  : st.reflection->stage == ReflectedStage::Fragment
                                                        ? GpuShaderStageBits::Fragment
                                                        : GpuShaderStageBits::Vertex);
            ro_pack_visibility |= stage_vis;
            ro_pack_direct = std::max<uint32_t>(ro_pack_direct, st.reflection->ro_pack_direct);
        }
        if (st.reflection->has_st_spill || !st.reflection->st_spill_entries().empty()) {
            has_st_spill = true;
            const uint32_t stage_vis = st.visibility != 0
                                           ? st.visibility
                                           : (st.reflection->stage == ReflectedStage::Compute
                                                  ? GpuShaderStageBits::Compute
                                                  : st.reflection->stage == ReflectedStage::Fragment
                                                        ? GpuShaderStageBits::Fragment
                                                        : GpuShaderStageBits::Vertex);
            st_spill_visibility |= stage_vis;
        }

        const uint32_t explicit_base = st.user_data_base != 0 ? st.user_data_base : options.user_data_base;
        stage_bindings.clear();
        stage_ro_pack.clear();
        stage_st_spill.clear();
        stage_report.clear();
        bool had_uncovered_user_sgpr = false;
        uint64_t root_table_coercions = 0;
        bool stage_ok =
            resolve_stage_bindings(rs, compute, st, explicit_base, options, &stage_bindings, &stage_ro_pack,
                                   &stage_st_spill, &stage_report, &had_uncovered_user_sgpr, &root_table_coercions);

        // GFX10.3 shifted-base fallback: on graphics pipelines, NGG/merged or shifted VS stages
        // place user data starting above s8 (commonly s16 or s12). Probe shifted bases when:
        //   - default s8 leaves one or more user SGPRs uncovered by the root signature, OR
        //   - a Vertex stage on a wide root signature (where shifted SGPRs still fall inside the s8
        //     range) fails parameter-type validation at s8 with min_sgpr >= s16 or >= 2 distinct
        //     user SGPRs — in this covered case, require an exact match (zero implicit coercions).
        const bool is_non_compute_stage =
            !compute && (st.visibility & GpuShaderStageBits::Compute) == 0 &&
            st.reflection->stage != ReflectedStage::Compute;
        const bool is_vertex_stage =
            is_non_compute_stage && (st.visibility & GpuShaderStageBits::Vertex) != 0 &&
            st.reflection->stage == ReflectedStage::Vertex;
        const bool has_rs_sgprs = !rs.parameters.empty() || has_implicit_heap_sgprs(rs);
        bool allow_covered_shift = false;
        if (!stage_ok && !had_uncovered_user_sgpr && explicit_base == 0 && is_vertex_stage && has_rs_sgprs) {
            uint32_t min_sgpr = UINT32_MAX;
            uint32_t first_sgpr = UINT32_MAX;
            bool has_two_distinct_sgprs = false;
            auto note_sgpr = [&](uint32_t sgpr) noexcept {
                min_sgpr = std::min(min_sgpr, sgpr);
                if (first_sgpr == UINT32_MAX) {
                    first_sgpr = sgpr;
                } else if (first_sgpr != sgpr) {
                    has_two_distinct_sgprs = true;
                }
            };
            auto scan_for_shift = [&](const ReflectedBinding& b) noexcept {
                const ReflectedBindingExt* ext = b.extended();
                switch (b.source) {
                    case ReflectedSource::Table:
                    case ReflectedSource::RootConstants:
                    case ReflectedSource::RootDescriptor:
                    case ReflectedSource::CbvIndexedSamplerHeap:
                    case ReflectedSource::CbvIndexedResourceHeap:
                        note_sgpr(ext != nullptr ? ext->user_sgpr : b.user_sgpr());
                        if (ext != nullptr && ext->cb_index_stride != 0) {
                            note_sgpr(ext->cb_index_user_sgpr);
                        }
                        if (ext != nullptr && ext->cb_outer_stride != 0) {
                            note_sgpr(ext->cb_outer_user_sgpr);
                            if (ext->cb_outer_index_stride != 0) {
                                note_sgpr(ext->cb_outer_index_user_sgpr);
                            }
                        }
                        break;
                    case ReflectedSource::LaneIndexedSamplerHeap:
                    case ReflectedSource::LaneIndexedResourceHeap:
                        if (ext != nullptr && ext->lane_has_window_base) {
                            note_sgpr(ext->user_sgpr);
                            if (ext->cb_index_stride != 0) {
                                note_sgpr(ext->cb_index_user_sgpr);
                            }
                            if (ext->cb_outer_stride != 0) {
                                note_sgpr(ext->cb_outer_user_sgpr);
                                if (ext->cb_outer_index_stride != 0) {
                                    note_sgpr(ext->cb_outer_index_user_sgpr);
                                }
                            }
                        }
                        break;
                    case ReflectedSource::SamplerHeap:
                    case ReflectedSource::ResourceHeap:
                        note_sgpr(ext != nullptr ? ext->heap_index_sgpr : 0u);
                        break;
                    case ReflectedSource::StaticSampler:
                    case ReflectedSource::InlineSampler:
                case ReflectedSource::CubeArrayLut: case ReflectedSource::SbufStrideTable: case ReflectedSource::TexBankLut: case ReflectedSource::TexBankSlot:
                    case ReflectedSource::Unresolved:
                        if (const dyn_index::ReflectedChain* ch = dyn_index::reflected_chain(b.index_chain()); ch != nullptr) {
                            for (const dyn_index::Insn& in : ch->program.insns) if (in.op == dyn_index::Op::Sgpr) note_sgpr(in.arg);
                            for (const dyn_index::ReflectedCbvRef& c : ch->cbvs) note_sgpr(c.user_sgpr);
                        }
                        break;
                }
            };
            for (const ReflectedBinding& b : st.reflection->bindings) {
                scan_for_shift(b);
            }
            for (const ReflectedBinding& b : st.reflection->ro_pack_entries()) {
                scan_for_shift(b);
            }
            for (const ReflectedBinding& b : st.reflection->st_spill_entries()) {
                scan_for_shift(b);
            }
            allow_covered_shift =
                min_sgpr != UINT32_MAX && (min_sgpr >= kMeshUserDataBase || has_two_distinct_sgprs);
        }
        auto count_chains = [](const std::vector<StageJoinedBinding>& list, uint32_t* joined_out) noexcept {
            uint32_t failed = 0, ok_n = 0;
            for (const StageJoinedBinding& sb : list)
                if (sb.src != nullptr && sb.src->index_chain() != 0) (sb.lb.join.index_chain != 0 ? ok_n : failed)++;
            if (joined_out != nullptr) *joined_out = ok_n;
            return failed;
        };
        uint32_t base_joined_chains = 0;
        const bool chain_shift_probe = stage_ok && dyn_index::enabled() && count_chains(stage_bindings, &base_joined_chains) > 0;
        if (((!stage_ok && (had_uncovered_user_sgpr || allow_covered_shift)) || chain_shift_probe) && explicit_base == 0 &&
            is_non_compute_stage && has_rs_sgprs) {
            bool found_exact = false, found_fallback = false;
            uint32_t best_chains = base_joined_chains;
            std::vector<StageJoinedBinding> best_bindings, best_ro_pack, best_st_spill;
            for (const uint32_t cand_base : collect_shifted_user_data_bases(rs, *st.reflection)) {
                std::vector<StageJoinedBinding> cand_bindings, cand_ro_pack, cand_st_spill;
                std::string cand_report;
                bool cand_uncovered = false;
                uint64_t cand_coercions = 0;
                if (resolve_stage_bindings(rs, false, st, cand_base, options, &cand_bindings, &cand_ro_pack,
                                           &cand_st_spill, &cand_report, &cand_uncovered, &cand_coercions)) {
                    uint32_t cand_chains = 0;
                    const uint32_t cand_failed = count_chains(cand_bindings, &cand_chains);
                    if (chain_shift_probe) {
                        if (cand_coercions == 0 && cand_chains > best_chains) {
                            best_bindings = std::move(cand_bindings); best_ro_pack = std::move(cand_ro_pack); best_st_spill = std::move(cand_st_spill);
                            best_chains = cand_chains; found_exact = true;
                            if (cand_failed == 0) break;
                        }
                        continue;
                    }
                    if (cand_coercions == 0) {
                        best_bindings = std::move(cand_bindings); best_ro_pack = std::move(cand_ro_pack); best_st_spill = std::move(cand_st_spill);
                        found_exact = true; break;
                    }
                    if (had_uncovered_user_sgpr && !found_fallback) {
                        best_bindings = std::move(cand_bindings); best_ro_pack = std::move(cand_ro_pack); best_st_spill = std::move(cand_st_spill);
                        found_fallback = true;
                    }
                }
            }
            if (found_exact || found_fallback) {
                stage_bindings = std::move(best_bindings); stage_ro_pack = std::move(best_ro_pack); stage_st_spill = std::move(best_st_spill);
                stage_report.clear(); stage_ok = true; ++shifted_stages;
            }
        }
        if (dyn_index::enabled()) {
            for (const StageJoinedBinding& sb : stage_bindings)
                if (sb.src != nullptr && sb.src->index_chain() != 0) dyn_index::note_join(sb.lb.join.index_chain != 0);
        }

        if (!stage_ok) {
            *report += stage_report;
            ok = false;
            for (const auto* list : {&stage_bindings, &stage_ro_pack, &stage_st_spill})
                for (const StageJoinedBinding& sb : *list) if (sb.lane_scalar) ++failed_lane_indexed;
            continue;
        }

        if (!stage_ro_pack.empty()) {
            std::sort(stage_ro_pack.begin(), stage_ro_pack.end(),
                      [](const StageJoinedBinding& a, const StageJoinedBinding& b) noexcept {
                          return a.key.second < b.key.second;
                      });
            if (!has_ro_pack_entries) {
                has_ro_pack_entries = true;
                ro_pack_joined.reserve(stage_ro_pack.size());
                for (const StageJoinedBinding& sb : stage_ro_pack) {
                    const uint64_t pk = (uint64_t{sb.key.first} << 32) | uint64_t{sb.key.second};
                    ro_pack_joined.push_back(JoinedBinding{pk, sb.lb, sb.unresolved, sb.unresolved_reason,
                                                           sb.outside_rs, sb.lane_array, sb.lane_scalar,
                                                           sb.root_table, sb.implicit_heap});
                }
            } else {
                bool compatible = (ro_pack_joined.size() == stage_ro_pack.size());
                for (size_t idx = 0; compatible && idx < stage_ro_pack.size(); ++idx) {
                    JoinedBinding& existing = ro_pack_joined[idx];
                    const StageJoinedBinding& sb = stage_ro_pack[idx];
                    const uint64_t pk = (uint64_t{sb.key.first} << 32) | uint64_t{sb.key.second};
                    if (existing.packed_key != pk) {
                        compatible = false;
                    } else if (same_binding(existing.lb, sb.lb)) {
                        existing.lb.entry.visibility |= sb.lb.entry.visibility;
                        existing.lb.entry.min_binding_size =
                            std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                        existing.unresolved = existing.unresolved && sb.unresolved;
                        existing.unresolved_reason =
                            existing.unresolved
                                ? merge_unresolved_reason_kind(existing.unresolved_reason, sb.unresolved_reason)
                                : UnresolvedReasonKind::Unspecified;
                        existing.outside_rs = existing.outside_rs || sb.outside_rs;
                        existing.lane_array = existing.lane_array || sb.lane_array;
                        existing.lane_scalar = existing.lane_scalar || sb.lane_scalar;
                        existing.root_table = existing.root_table || sb.root_table;
                        existing.implicit_heap = existing.implicit_heap || sb.implicit_heap;
                    } else if ((existing.unresolved || sb.unresolved) && same_entry(existing.lb.entry, sb.lb.entry)) {
                        if (existing.unresolved) {
                            const uint32_t vis = existing.lb.entry.visibility | sb.lb.entry.visibility;
                            const uint64_t min_sz =
                                std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                            existing.lb = sb.lb;
                            existing.lb.entry.visibility = vis;
                            existing.lb.entry.min_binding_size = min_sz;
                            existing.unresolved = false;
                            existing.unresolved_reason = UnresolvedReasonKind::Unspecified;
                            existing.outside_rs = sb.outside_rs;
                            existing.lane_array = sb.lane_array;
                            existing.lane_scalar = sb.lane_scalar;
                            existing.root_table = sb.root_table;
                            existing.implicit_heap = sb.implicit_heap;
                        } else {
                            existing.lb.entry.visibility |= sb.lb.entry.visibility;
                            existing.lb.entry.min_binding_size =
                                std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                        }
                    } else {
                        compatible = false;
                    }
                }
                if (!compatible) {
                    *report += "ro_pack: stages disagree on @group(3) @binding(5) entries\n";
                    ok = false;
                }
            }
        }

        if (!stage_st_spill.empty()) {
            std::sort(stage_st_spill.begin(), stage_st_spill.end(),
                      [](const StageJoinedBinding& a, const StageJoinedBinding& b) noexcept {
                          return a.key.second < b.key.second;
                      });
            if (!has_st_spill_entries) {
                has_st_spill_entries = true;
                st_spill_joined.reserve(stage_st_spill.size());
                for (const StageJoinedBinding& sb : stage_st_spill) {
                    const uint64_t pk = (uint64_t{sb.key.first} << 32) | uint64_t{sb.key.second};
                    st_spill_joined.push_back(JoinedBinding{pk, sb.lb, sb.unresolved, sb.unresolved_reason,
                                                            sb.outside_rs, sb.lane_array, sb.lane_scalar,
                                                            sb.root_table, sb.implicit_heap});
                }
            } else {
                bool compatible = (st_spill_joined.size() == stage_st_spill.size());
                for (size_t idx = 0; compatible && idx < stage_st_spill.size(); ++idx) {
                    JoinedBinding& existing = st_spill_joined[idx];
                    const StageJoinedBinding& sb = stage_st_spill[idx];
                    const uint64_t pk = (uint64_t{sb.key.first} << 32) | uint64_t{sb.key.second};
                    if (existing.packed_key != pk) {
                        compatible = false;
                    } else if (same_binding(existing.lb, sb.lb)) {
                        existing.lb.entry.visibility |= sb.lb.entry.visibility;
                        existing.unresolved = existing.unresolved && sb.unresolved;
                        existing.unresolved_reason =
                            existing.unresolved
                                ? merge_unresolved_reason_kind(existing.unresolved_reason, sb.unresolved_reason)
                                : UnresolvedReasonKind::Unspecified;
                        existing.outside_rs = existing.outside_rs || sb.outside_rs;
                        existing.lane_array = existing.lane_array || sb.lane_array;
                        existing.lane_scalar = existing.lane_scalar || sb.lane_scalar;
                        existing.root_table = existing.root_table || sb.root_table;
                        existing.implicit_heap = existing.implicit_heap || sb.implicit_heap;
                    } else if ((existing.unresolved || sb.unresolved) && same_entry(existing.lb.entry, sb.lb.entry)) {
                        if (existing.unresolved) {
                            const uint32_t vis = existing.lb.entry.visibility | sb.lb.entry.visibility;
                            existing.lb = sb.lb;
                            existing.lb.entry.visibility = vis;
                            existing.unresolved = false;
                            existing.unresolved_reason = UnresolvedReasonKind::Unspecified;
                            existing.outside_rs = sb.outside_rs;
                            existing.lane_array = sb.lane_array;
                            existing.lane_scalar = sb.lane_scalar;
                            existing.root_table = sb.root_table;
                            existing.implicit_heap = sb.implicit_heap;
                        } else {
                            existing.lb.entry.visibility |= sb.lb.entry.visibility;
                        }
                    } else {
                        compatible = false;
                    }
                }
                if (!compatible) {
                    *report += "st_spill: stages disagree on @group(3) @binding(6) entries\n";
                    ok = false;
                }
            }
        }

        for (const StageJoinedBinding& sb : stage_bindings) {
            const uint64_t pk = (uint64_t{sb.key.first} << 32) | uint64_t{sb.key.second};
            size_t found_idx = SIZE_MAX;
            for (size_t idx = 0; idx < joined_keys.size(); ++idx) {
                if (joined_keys[idx] == pk) {
                    found_idx = idx;
                    break;
                }
            }
            if (found_idx == SIZE_MAX) {
                joined_keys.push_back(pk);
                joined.push_back(JoinedBinding{pk, sb.lb, sb.unresolved, sb.unresolved_reason, sb.outside_rs,
                                               sb.lane_array, sb.lane_scalar, sb.root_table, sb.implicit_heap});
            } else if (JoinedBinding& existing = joined[found_idx]; same_binding(existing.lb, sb.lb)) {
                existing.lb.entry.visibility |= sb.lb.entry.visibility;
                existing.lb.entry.min_binding_size =
                    std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                existing.unresolved = existing.unresolved && sb.unresolved;
                existing.unresolved_reason =
                    existing.unresolved ? merge_unresolved_reason_kind(existing.unresolved_reason, sb.unresolved_reason)
                                        : UnresolvedReasonKind::Unspecified;
                existing.outside_rs = existing.outside_rs || sb.outside_rs;
                existing.lane_array = existing.lane_array || sb.lane_array;
                existing.lane_scalar = existing.lane_scalar || sb.lane_scalar;
                existing.root_table = existing.root_table || sb.root_table;
                existing.implicit_heap = existing.implicit_heap || sb.implicit_heap;
            } else if ((existing.unresolved || sb.unresolved) && same_entry(existing.lb.entry, sb.lb.entry)) {
                // One stage traced this binding's descriptor and another could not (version >= 3
                // "unresolved"): when their WebGPU layout entries agree, keep the resolved source.
                if (existing.unresolved) {
                    const uint32_t vis = existing.lb.entry.visibility | sb.lb.entry.visibility;
                    const uint64_t min_sz =
                        std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                    existing.lb = sb.lb;
                    existing.lb.entry.visibility = vis;
                    existing.lb.entry.min_binding_size = min_sz;
                    existing.unresolved = false;
                    existing.unresolved_reason = UnresolvedReasonKind::Unspecified;
                    existing.outside_rs = sb.outside_rs;
                    existing.lane_array = sb.lane_array;
                    existing.lane_scalar = sb.lane_scalar;
                    existing.root_table = sb.root_table;
                    existing.implicit_heap = sb.implicit_heap;
                } else {
                    existing.lb.entry.visibility |= sb.lb.entry.visibility;
                    existing.lb.entry.min_binding_size =
                        std::max(existing.lb.entry.min_binding_size, sb.lb.entry.min_binding_size);
                }
            } else {
                fail(*sb.src, "the stages disagree on this binding's kind or source");
            }
        }
    }
    uint64_t lane_indexed = failed_lane_indexed;
    for (const auto* list : {&joined, &ro_pack_joined, &st_spill_joined})
        for (const JoinedBinding& jb : *list) if (jb.lane_scalar) ++lane_indexed;
    if (stats != nullptr) {
        stats->lane_indexed_bindings += lane_indexed;
    }
    if (!ok) {
        return false;
    }
    std::sort(joined.begin(), joined.end(),
              [](const JoinedBinding& a, const JoinedBinding& b) { return a.packed_key < b.packed_key; });
    bridge::PipelineLayoutDesc layout;
    uint64_t outside_rs = 0;
    uint64_t lane_arrays = 0;
    uint64_t root_tables = 0;
    uint64_t unresolved = 0;
    std::array<uint64_t, kUnresolvedReasonKindCount> unresolved_by_reason{};
    uint64_t implicit_heap = 0;
    for (const JoinedBinding& jb : joined) {
        const uint32_t grp = static_cast<uint32_t>(jb.packed_key >> 32);
        if (layout.groups.size() <= grp) {
            layout.groups.resize(grp + 1);
        }
        bridge::LayoutBinding lb = jb.lb;
        if (jb.unresolved) {
            lb.join.unresolved_reason = static_cast<uint8_t>(jb.unresolved_reason);
        }
        layout.groups[grp].bindings.push_back(lb);
        if (jb.outside_rs) {
            ++outside_rs;
        }
        if (jb.lane_array) {
            ++lane_arrays;
        }
        if (jb.root_table) {
            ++root_tables;
        }
        if (jb.unresolved) {
            ++unresolved;
            const size_t ridx = static_cast<size_t>(jb.unresolved_reason);
            if (ridx < unresolved_by_reason.size()) {
                ++unresolved_by_reason[ridx];
            }
        }
        if (jb.implicit_heap) {
            ++implicit_heap;
        }
    }
    if (layout.groups.empty()) { layout.groups.resize(1); }
    for (const ReflectedStageRef& st : stages) { if (st.reflection != nullptr) { if (const sbuf_stride::Table* tbl = st.reflection->sbuf_strides()) { layout.groups[0].sbuf_stride_tables.push_back(*tbl); } } }
    if (rt_arena) {
        if (layout.groups.size() > rt_arena::kBindGroup) {
            *report += "rt_arena stage: the runtime owns group 3, the stage joined " +
                       std::to_string(layout.groups.size()) + " groups\n";
            return false;
        }
        layout.rt_arena = true;
        layout.rt_address_sources = std::move(rt_sources);
    }
    if (dyn_heap) {
        if ((!compute && !dyn_heap_compute_only) || layout.groups.size() > dyn_heap::kBindGroup) {
            *report += "dyn_heap stage: compute only, and the runtime owns group 3\n";
            return false;
        }
        layout.dyn_heap = true;
        layout.dyn_heap_arena1 = dyn_heap_arena1; layout.dyn_heap_extra_arenas = dyn_heap_extra;
    }
    if (has_ro_pack) {
        if (layout.groups.size() > ro_pack::kBindGroup) {
            *report += "ro_pack stage: the runtime owns group 3, the stage joined " +
                       std::to_string(layout.groups.size()) + " groups\n";
            return false;
        }
        layout.ro_pack = true;
        layout.ro_pack_direct = ro_pack_direct;
        layout.ro_pack_visibility =
            ro_pack_visibility != 0
                ? ro_pack_visibility
                : (compute ? GpuShaderStageBits::Compute
                           : (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));
        if (!ro_pack_joined.empty()) {
            std::sort(ro_pack_joined.begin(), ro_pack_joined.end(),
                      [](const JoinedBinding& a, const JoinedBinding& b) { return a.packed_key < b.packed_key; });
            const uint32_t max_slot = static_cast<uint32_t>(ro_pack_joined.back().packed_key & 0xffffffffu);
            layout.ro_pack_entries.resize(static_cast<size_t>(max_slot) + 1u);
            for (uint32_t s = 0; s <= max_slot; ++s) {
                bridge::LayoutBinding empty_slot{};
                empty_slot.entry.binding = s;
                empty_slot.entry.visibility = layout.ro_pack_visibility;
                empty_slot.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
                empty_slot.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
                empty_slot.join.binding = s;
                empty_slot.join.register_class = d3d::DescriptorRangeType::Srv;
                empty_slot.join.shader_register = d3d::kNoIndex;
                empty_slot.join.register_space = d3d::kNoIndex;
                layout.ro_pack_entries[s] = empty_slot;
            }
            for (const JoinedBinding& jb : ro_pack_joined) {
                const uint32_t slot = static_cast<uint32_t>(jb.packed_key & 0xffffffffu);
                bridge::LayoutBinding lb = jb.lb;
                if (jb.unresolved) {
                    lb.join.unresolved_reason = static_cast<uint8_t>(jb.unresolved_reason);
                }
                layout.ro_pack_entries[slot] = lb;
                if (jb.outside_rs) {
                    ++outside_rs;
                }
                if (jb.lane_array) {
                    ++lane_arrays;
                }
                if (jb.root_table) {
                    ++root_tables;
                }
                if (jb.unresolved) {
                    ++unresolved;
                    const size_t ridx = static_cast<size_t>(jb.unresolved_reason);
                    if (ridx < unresolved_by_reason.size()) {
                        ++unresolved_by_reason[ridx];
                    }
                }
                if (jb.implicit_heap) {
                    ++implicit_heap;
                }
            }
        }
    }
    if (has_st_spill) {
        if (layout.groups.size() > st_spill::kBindGroup) {
            *report += "st_spill stage: the runtime owns group 3, the stage joined " +
                       std::to_string(layout.groups.size()) + " groups\n";
            return false;
        }
        layout.st_spill = true;
        layout.st_spill_visibility =
            st_spill_visibility != 0
                ? st_spill_visibility
                : (compute ? GpuShaderStageBits::Compute
                           : (GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment));
        if (!st_spill_joined.empty()) {
            std::sort(st_spill_joined.begin(), st_spill_joined.end(),
                      [](const JoinedBinding& a, const JoinedBinding& b) { return a.packed_key < b.packed_key; });
            const uint32_t max_slot = static_cast<uint32_t>(st_spill_joined.back().packed_key & 0xffffffffu);
            layout.st_spill_entries.resize(static_cast<size_t>(max_slot) + 1u);
            for (uint32_t s = 0; s <= max_slot; ++s) {
                bridge::LayoutBinding empty_slot{};
                empty_slot.entry.binding = s;
                empty_slot.entry.visibility = layout.st_spill_visibility;
                empty_slot.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
                empty_slot.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
                empty_slot.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
                empty_slot.join.binding = s;
                empty_slot.join.register_class = d3d::DescriptorRangeType::Uav;
                empty_slot.join.shader_register = d3d::kNoIndex;
                empty_slot.join.register_space = d3d::kNoIndex;
                layout.st_spill_entries[s] = empty_slot;
            }
            for (const JoinedBinding& jb : st_spill_joined) {
                const uint32_t slot = static_cast<uint32_t>(jb.packed_key & 0xffffffffu);
                bridge::LayoutBinding lb = jb.lb;
                if (jb.unresolved) {
                    lb.join.unresolved_reason = static_cast<uint8_t>(jb.unresolved_reason);
                }
                layout.st_spill_entries[slot] = lb;
                if (jb.outside_rs) {
                    ++outside_rs;
                }
                if (jb.lane_array) {
                    ++lane_arrays;
                }
                if (jb.root_table) {
                    ++root_tables;
                }
                if (jb.unresolved) {
                    ++unresolved;
                    const size_t ridx = static_cast<size_t>(jb.unresolved_reason);
                    if (ridx < unresolved_by_reason.size()) {
                        ++unresolved_by_reason[ridx];
                    }
                }
                if (jb.implicit_heap) {
                    ++implicit_heap;
                }
            }
        }
    }
    layout.rect_list_expanded = rect_list_expanded;
    *out = std::move(layout);
    if (stats != nullptr) {
        stats->table_slots_outside_rs += outside_rs;
        stats->lane_indexed_arrays += lane_arrays;
        stats->root_descriptor_tables += root_tables;
        stats->unresolved_bindings += unresolved;
        for (size_t i = 0; i < unresolved_by_reason.size(); ++i) {
            stats->unresolved_by_reason[i] += unresolved_by_reason[i];
        }
        stats->shifted_user_data_base_stages += shifted_stages;
        stats->implicit_heap_bindings += implicit_heap;
    }
    return true;
}

bool join_vertex_inputs(const StageReflection& vs, const pso::D3D12InputElementDesc* elements, uint32_t count,
                        std::vector<pso::VertexInputFetch>* out, std::string* report, JoinStats* stats,
                        const ReflectedInputSemantic* vs_semantics, uint32_t vs_semantic_count) {
    struct Element {
        uint32_t element_index;
        uint32_t slot, offset, size;
        pso::WgpuVertexFormat format;
        const char* name;
        uint32_t index;
    };
    std::vector<Element> placed_heap;
    Element placed_stack[pso::kD3D12IaVertexInputSlotCount];
    uint32_t placed_count = 0;
    const bool use_stack = count <= pso::kD3D12IaVertexInputSlotCount;
    if (!use_stack) {
        placed_heap.reserve(count);
    }
    uint32_t slot_end[pso::kD3D12IaVertexInputSlotCount] = {};
    for (uint32_t i = 0; i < count && elements != nullptr; ++i) {
        const pso::D3D12InputElementDesc& e = elements[i];
        if (e.InputSlot >= pso::kD3D12IaVertexInputSlotCount) {
            continue;
        }
        const pso::VertexFormatMapping vf = pso::map_vertex_format(e.Format);
        const uint32_t byte_size = vf.supported() ? vf.byte_size : pso::dxgi_vertex_element_byte_size(e.Format);
        if (byte_size == 0) {
            continue;
        }
        uint32_t offset = e.AlignedByteOffset;
        if (offset == pso::kD3D12AppendAlignedElement) {
            const uint32_t a = std::min(4u, byte_size);
            offset = (slot_end[e.InputSlot] + a - 1) / a * a;
        }
        slot_end[e.InputSlot] = std::max(slot_end[e.InputSlot], offset + byte_size);
        if (!vf.supported()) {
            continue;
        }
        const Element el{i, e.InputSlot, offset, vf.byte_size, vf.format, e.SemanticName, e.SemanticIndex};
        if (use_stack) { placed_stack[placed_count++] = el; } else { placed_heap.push_back(el); }
    }
    const Element* const placed_data = use_stack ? placed_stack : placed_heap.data();
    const size_t placed_size = use_stack ? placed_count : placed_heap.size();
    bool ok = true;
    uint64_t defaulted = 0;
    std::vector<pso::VertexInputFetch> fetches;
    fetches.reserve(vs.vertex_inputs.size());
    for (const ReflectedVertexInput& in : vs.vertex_inputs) {
        const auto make_key = [&in]() {
            return in.positional ? "@location(" + std::to_string(in.location) + ") <- positional element " +
                                       std::to_string(in.location)
                                 : "@location(" + std::to_string(in.location) + ") <- slot " +
                                       std::to_string(in.vb_slot) + " + " + std::to_string(in.byte_offset);
        };
        const Element* hit = nullptr;
        if (in.positional) {
            const bool by_sem = vs_semantics != nullptr && in.location < vs_semantic_count;
            for (size_t pi = 0; pi < placed_size; ++pi) {
                const Element& el = placed_data[pi];
                const bool match = by_sem
                    ? (el.index == vs_semantics[in.location].index && match_input_semantic_name(el.name, vs_semantics[in.location].name))
                    : (el.element_index == in.location);
                if (match) { hit = &el; break; }
            }
        } else {
            for (size_t pi = 0; pi < placed_size; ++pi) {
                const Element& el = placed_data[pi];
                if (el.slot == in.vb_slot && in.byte_offset >= el.offset && in.byte_offset < el.offset + el.size) {
                    if (el.offset == in.byte_offset) { hit = &el; break; }
                    if (hit == nullptr) { hit = &el; }
                }
            }
        }
        if (hit == nullptr) {
            // D3D12 reads (0, 0, 0, 1) for an attribute the layout does not provide.
            pso::VertexInputFetch d;
            d.location = in.location;
            d.constant_default = true;
            d.offset = in.component_type == ReflectedComponentType::F32 ? 0u : pso::kDefaultVertexIntOffset;
            d.format = dword_format(in.component_type, std::min(std::max(static_cast<uint32_t>(in.components), 1u), 4u));
            fetches.push_back(d);
            ++defaulted;
            continue;
        }
        pso::VertexInputFetch f;
        f.slot = in.positional ? hit->slot : in.vb_slot;
        f.offset = in.positional ? hit->offset : in.byte_offset;
        f.location = in.location;
        if (in.positional) {
            f.format = in.fetch_format != pso::WgpuVertexFormat::Undefined ? in.fetch_format : hit->format;
        } else if (in.byte_offset == hit->offset && in.fetch_format == pso::WgpuVertexFormat::Undefined) {
            f.format = hit->format;
            // A dword fetch wider than its element (#691: one 4-dword load of TEXCOORD float2 @4 plus
            // POSITION float2 @12) spans the following 32-bit elements of the same class; widen the
            // attribute over them, or the extra components read WebGPU's (0, 1) defaults.
            const uint32_t have = dword_components(hit->format);
            const uint32_t h_have = half_components(hit->format);
            if (have != 0 && in.components > have && in.components <= 4) {
                ReflectedComponentType hit_cls;
                element_class(hit->format, &hit_cls);
                uint32_t covered = have;
                bool extended = true;
                while (covered < in.components && extended) {
                    extended = false;
                    for (size_t pi = 0; pi < placed_size; ++pi) {
                        const Element& el = placed_data[pi];
                        ReflectedComponentType el_cls;
                        element_class(el.format, &el_cls);
                        const uint32_t n = dword_components(el.format);
                        if (el.slot == hit->slot && el.offset == hit->offset + covered * 4u && n != 0 &&
                            el_cls == hit_cls) {
                            covered += n;
                            extended = true;
                            break;
                        }
                    }
                }
                if (covered >= in.components) {
                    f.format = dword_format(hit_cls, in.components);
                }
            } else if (h_have != 0 && in.components > h_have && in.components <= 4 && in.byte_offset % 4u == 0) {
                const pso::WgpuVertexFormat base_half = half_format_like(hit->format, 1);
                uint32_t covered = h_have;
                bool extended = true;
                while (covered < in.components && extended) {
                    extended = false;
                    for (size_t pi = 0; pi < placed_size; ++pi) {
                        const Element& el = placed_data[pi];
                        const uint32_t n = half_components(el.format);
                        if (el.slot == hit->slot && el.offset == hit->offset + covered * 2u && n != 0 &&
                            half_format_like(el.format, 1) == base_half) {
                            covered += n;
                            extended = true;
                            break;
                        }
                    }
                }
                if (in.components >= 3 && covered >= 4) {
                    f.format = half_format_like(hit->format, 4);
                } else if (in.components >= 2 && covered >= 2) {
                    f.format = half_format_like(hit->format, 2);
                }
            }
        } else if (in.fetch_format != pso::WgpuVertexFormat::Undefined) {
            f.format = in.fetch_format;  // the stage's own fetch (inside an element, or a reinterpretation)
        } else {
            // Sub-element fetch without an explicit fetch_format: infer the format for aligned
            // reads inside 32-bit dword elements (including spanning adjacent same-class 32-bit
            // elements) and 2-byte aligned reads inside 16-bit elements when WebGPU alignment holds.
            const uint32_t rel = in.byte_offset - hit->offset;
            const uint32_t dw_have = dword_components(hit->format);
            const uint32_t h_have = half_components(hit->format);
            const uint32_t want = std::min(std::max(static_cast<uint32_t>(in.components), 1u), 4u);
            if (dw_have != 0 && rel % 4u == 0 && in.byte_offset % 4u == 0) {
                ReflectedComponentType hit_cls;
                element_class(hit->format, &hit_cls);
                uint32_t covered = dw_have - rel / 4u;
                bool extended = true;
                while (covered < want && extended) {
                    extended = false;
                    for (size_t pi = 0; pi < placed_size; ++pi) {
                        const Element& el = placed_data[pi];
                        ReflectedComponentType el_cls;
                        element_class(el.format, &el_cls);
                        const uint32_t n = dword_components(el.format);
                        if (el.slot == hit->slot && el.offset == in.byte_offset + covered * 4u && n != 0 &&
                            el_cls == hit_cls) {
                            covered += n;
                            extended = true;
                            break;
                        }
                    }
                }
                const uint32_t comp_count = std::min(want, covered);
                f.format = dword_format(in.component_type, comp_count);
            } else if (h_have != 0 && rel % 2u == 0 && in.byte_offset % 2u == 0) {
                const pso::WgpuVertexFormat base_half = half_format_like(hit->format, 1);
                uint32_t covered = h_have - rel / 2u;
                bool extended = true;
                while (covered < want && extended) {
                    extended = false;
                    for (size_t pi = 0; pi < placed_size; ++pi) {
                        const Element& el = placed_data[pi];
                        const uint32_t n = half_components(el.format);
                        if (el.slot == hit->slot && el.offset == in.byte_offset + covered * 2u && n != 0 &&
                            half_format_like(el.format, 1) == base_half) {
                            covered += n;
                            extended = true;
                            break;
                        }
                    }
                }
                uint32_t half_count = 0;
                if ((want == 1 || covered == 1) && covered >= 1) {
                    half_count = 1;
                } else if (in.byte_offset % 4u == 0) {
                    if (want >= 3 && covered >= 4) {
                        half_count = 4;
                    } else if (want >= 2 && covered >= 2) {
                        half_count = 2;
                    } else if (covered >= 1) {
                        half_count = 1;
                    }
                }
                if (half_count != 0) {
                    f.format = half_format_like(hit->format, half_count);
                } else {
                    *report += make_key() + ": reads inside element " + std::string(hit->name ? hit->name : "?") +
                               std::to_string(hit->index) + " and has no fetch_format\n";
                    ok = false;
                    continue;
                }
            } else {
                *report += make_key() + ": reads inside element " + std::string(hit->name ? hit->name : "?") +
                           std::to_string(hit->index) + " and has no fetch_format\n";
                ok = false;
                continue;
            }
        }
        ReflectedComponentType cls;
        element_class(f.format, &cls);
        if (cls != in.component_type && dword_components(f.format) != 0) {
            // Same 32-bit bits, other class (f32 vs u32/i32): the vertex format is ours, so reinterpret it.
            f.format = dword_format(in.component_type, dword_components(f.format));
            cls = in.component_type;
        } else if (cls != in.component_type &&
                   (cls == ReflectedComponentType::U32 || cls == ReflectedComponentType::I32) &&
                   (in.component_type == ReflectedComponentType::U32 ||
                    in.component_type == ReflectedComponentType::I32)) {
            // Same-width 8-bit/16-bit integer signedness reinterpretation (uint <-> sint).
            using F = pso::WgpuVertexFormat;
            const bool to_u = in.component_type == ReflectedComponentType::U32;
            F reinterpreted = F::Undefined;
            switch (f.format) {
                case F::Uint8: case F::Sint8: reinterpreted = to_u ? F::Uint8 : F::Sint8; break;
                case F::Uint8x2: case F::Sint8x2: reinterpreted = to_u ? F::Uint8x2 : F::Sint8x2; break;
                case F::Uint8x4: case F::Sint8x4: reinterpreted = to_u ? F::Uint8x4 : F::Sint8x4; break;
                case F::Uint16: case F::Sint16: reinterpreted = to_u ? F::Uint16 : F::Sint16; break;
                case F::Uint16x2: case F::Sint16x2: reinterpreted = to_u ? F::Uint16x2 : F::Sint16x2; break;
                case F::Uint16x4: case F::Sint16x4: reinterpreted = to_u ? F::Uint16x4 : F::Sint16x4; break;
                default: break;
            }
            if (reinterpreted != F::Undefined) {
                f.format = reinterpreted;
                cls = in.component_type;
            }
        }
        if (cls != in.component_type) {
            *report += make_key() + ": the stage expects " + class_name(in.component_type) + ", the attribute gives " +
                       class_name(cls) + "\n";
            ok = false;
            continue;
        }
        fetches.push_back(f);
    }
    if (!ok) {
        return false;
    }
    *out = std::move(fetches);
    if (stats != nullptr) {
        stats->vertex_inputs_defaulted += defaulted;
    }
    return true;
}

std::vector<InterstageLocationRemap> compute_interstage_location_remaps(const StageReflection& vs,
                                                                        const StageReflection& ps) {
    std::vector<InterstageLocationRemap> remaps;
    if (vs.vs_outputs.empty() || ps.ps_inputs.empty()) {
        return remaps;
    }
    int64_t vs_loc_by_semantic[256];
    std::fill_n(vs_loc_by_semantic, 256, int64_t{-1});
    for (const ReflectedStageParam& o : vs.vs_outputs) {
        if (vs_loc_by_semantic[o.semantic_reg] < 0) {
            vs_loc_by_semantic[o.semantic_reg] = static_cast<int64_t>(o.location);
        }
    }
    uint64_t seen_lo[4] = {};  // bitset for locations 0..255 (zero heap alloc on common path)
    std::vector<uint32_t> seen_hi;
    for (const ReflectedStageParam& in : ps.ps_inputs) {
        if (in.has_mask && in.mask == 0) {
            continue;
        }
        if (in.location < 256u) {
            const uint64_t bit = uint64_t{1} << (in.location & 63u);
            uint64_t& word = seen_lo[in.location >> 6];
            if ((word & bit) != 0) {
                continue;
            }
            word |= bit;
        } else {
            if (std::find(seen_hi.begin(), seen_hi.end(), in.location) != seen_hi.end()) {
                continue;
            }
            seen_hi.push_back(in.location);
        }
        const int64_t vs_loc = vs_loc_by_semantic[in.semantic_reg];
        if (vs_loc < 0) {
            continue;
        }
        const uint32_t target = static_cast<uint32_t>(vs_loc);
        if (target != in.location) {
            InterstageLocationRemap r;
            r.semantic_reg = in.semantic_reg;
            r.ps_location = in.location;
            r.vs_location = target;
            remaps.push_back(r);
        }
    }
    std::sort(remaps.begin(), remaps.end(), [](const InterstageLocationRemap& a, const InterstageLocationRemap& b) {
        return a.ps_location < b.ps_location;
    });
    return remaps;
}

namespace {

inline constexpr const char* kUnresolvedReasonNames[kUnresolvedReasonKindCount] = {
    "unspecified",
    "unwritten_sgpr",
    "unknown_origin",
    "system_or_unmapped_sgpr",
    "unsupported_salu_op",
    "vgpr_spill_untracked",
    "dynamic_offset_unbounded",
    "loaded_from_unknown_ptr",
    "cfg_join_conflict",
    "partial_descriptor_overwrite",
    "shader_call_clobber",
    "descriptor_loaded_from_cbv_or_buffer",
    "other",
};

inline constexpr uint16_t kFirstCustomReasonId = static_cast<uint16_t>(UnresolvedReasonKind::Other);
inline constexpr size_t kMaxCustomUnresolvedReasons = 256;
inline constexpr uint16_t kOverflowCustomReasonId = 0xFFFFu;

struct CustomReasonSlot {
    uint16_t len = 0;
    char text[kMaxUnresolvedReasonBytes + 1] = {};
};

struct CustomReasonPool {
    std::mutex write_mu;
    std::atomic<uint32_t> count{0};
    std::array<CustomReasonSlot, kMaxCustomUnresolvedReasons> slots{};
};

CustomReasonPool& custom_reason_pool() {
    static CustomReasonPool pool;
    return pool;
}

}  // namespace

const char* unresolved_reason_kind_name(UnresolvedReasonKind kind) noexcept {
    const size_t idx = static_cast<size_t>(kind);
    return idx < kUnresolvedReasonKindCount ? kUnresolvedReasonNames[idx] : "other";
}

UnresolvedReasonKind classify_unresolved_reason(std::string_view reason) noexcept {
    if (reason.empty()) {
        return UnresolvedReasonKind::Unspecified;
    }
    switch (reason[0]) {
        case 'u':
            if (reason == "unwritten_sgpr") return UnresolvedReasonKind::UnwrittenSgpr;
            if (reason == "unknown_origin") return UnresolvedReasonKind::UnknownOrigin;
            if (reason == "unsupported_salu_op") return UnresolvedReasonKind::UnsupportedSaluOp;
            return UnresolvedReasonKind::Other;
        case 's':
            if (reason == "system_or_unmapped_sgpr") return UnresolvedReasonKind::SystemOrUnmappedSgpr;
            if (reason == "shader_call_clobber") return UnresolvedReasonKind::ShaderCallClobber;
            return UnresolvedReasonKind::Other;
        case 'v':
            if (reason == "vgpr_spill_untracked") return UnresolvedReasonKind::VgprSpillUntracked;
            return UnresolvedReasonKind::Other;
        case 'd':
            if (reason == "dynamic_offset_unbounded") return UnresolvedReasonKind::DynamicOffsetUnbounded;
            if (reason == "descriptor_loaded_from_cbv_or_buffer") {
                return UnresolvedReasonKind::DescriptorLoadedFromCbvOrBuffer;
            }
            return UnresolvedReasonKind::Other;
        case 'l':
            if (reason == "loaded_from_unknown_ptr") return UnresolvedReasonKind::LoadedFromUnknownPtr;
            return UnresolvedReasonKind::Other;
        case 'c':
            if (reason == "cfg_join_conflict") return UnresolvedReasonKind::CfgJoinConflict;
            return UnresolvedReasonKind::Other;
        case 'p':
            if (reason == "partial_descriptor_overwrite") return UnresolvedReasonKind::PartialDescriptorOverwrite;
            return UnresolvedReasonKind::Other;
        default:
            return UnresolvedReasonKind::Other;
    }
}

uint16_t intern_unresolved_reason(std::string_view reason) noexcept {
    if (reason.empty()) {
        return 0;
    }
    const UnresolvedReasonKind kind = classify_unresolved_reason(reason);
    if (kind != UnresolvedReasonKind::Other) {
        return static_cast<uint16_t>(kind);
    }
    const size_t n = std::min(reason.size(), kMaxUnresolvedReasonBytes);
    CustomReasonPool& pool = custom_reason_pool();
    const uint32_t observed = pool.count.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < observed; ++i) {
        const CustomReasonSlot& s = pool.slots[i];
        if (s.len == n && std::memcmp(s.text, reason.data(), n) == 0) {
            return static_cast<uint16_t>(kFirstCustomReasonId + i);
        }
    }
    std::lock_guard<std::mutex> lock(pool.write_mu);
    const uint32_t current = pool.count.load(std::memory_order_relaxed);
    for (uint32_t i = observed; i < current; ++i) {
        const CustomReasonSlot& s = pool.slots[i];
        if (s.len == n && std::memcmp(s.text, reason.data(), n) == 0) {
            return static_cast<uint16_t>(kFirstCustomReasonId + i);
        }
    }
    if (current >= kMaxCustomUnresolvedReasons) {
        return kOverflowCustomReasonId;
    }
    CustomReasonSlot& dst = pool.slots[current];
    std::memcpy(dst.text, reason.data(), n);
    dst.text[n] = '\0';
    dst.len = static_cast<uint16_t>(n);
    pool.count.store(current + 1u, std::memory_order_release);
    return static_cast<uint16_t>(kFirstCustomReasonId + current);
}

std::string_view unresolved_reason_string(uint16_t reason_id) noexcept {
    if (reason_id == 0) {
        return {};
    }
    if (reason_id < kFirstCustomReasonId) {
        return kUnresolvedReasonNames[reason_id];
    }
    if (reason_id == kOverflowCustomReasonId) {
        return "other";
    }
    const uint32_t idx = static_cast<uint32_t>(reason_id - kFirstCustomReasonId);
    const CustomReasonPool& pool = custom_reason_pool();
    if (idx < pool.count.load(std::memory_order_acquire)) {
        const CustomReasonSlot& s = pool.slots[idx];
        return std::string_view(s.text, s.len);
    }
    return {};
}

namespace {

// Lock-free-read, mutex-deduplicated chunked interning pool for rare/extended binding payloads.
// Chunks are never moved or reallocated once published via release-store, so concurrent lookups
// from any thread are lock-free O(1) array loads with acquire semantics. The write-side dedup
// table stores only 4-byte 1-based pool IDs in a flat open-addressed vector (zero duplicate
// copies of T, zero std::unordered_map node allocations, and zero-alloc view lookups on hits).
template <typename T, typename HashFn, uint32_t kChunkBits, uint32_t kMaxChunks>
class DeduplicatedChunkPool {
public:
    static constexpr uint32_t kChunkSize = 1u << kChunkBits;
    static constexpr uint32_t kChunkMask = kChunkSize - 1u;
    static constexpr uint32_t kMaxEntries = kChunkSize * kMaxChunks;

    struct Chunk {
        T items[kChunkSize];
    };

    DeduplicatedChunkPool() {
        for (auto& c : chunks_) {
            c.store(nullptr, std::memory_order_relaxed);
        }
    }

    ~DeduplicatedChunkPool() {
        const uint32_t n = chunk_count_.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < n; ++i) {
            delete chunks_[i].load(std::memory_order_relaxed);
        }
    }

    template <typename ViewT, typename ViewHashFn, typename ViewEqFn, typename MaterializeFn>
    uint32_t intern_with(const ViewT& view, const ViewHashFn& view_hash, const ViewEqFn& view_eq,
                         const MaterializeFn& materialize) noexcept {
        const size_t h = view_hash(view);
        std::lock_guard<std::mutex> lock(mu_);
        if (!hash_table_.empty()) {
            const size_t mask = hash_table_.size() - 1u;
            size_t pos = h & mask;
            for (;;) {
                const uint32_t id = hash_table_[pos];
                if (id == 0u) {
                    break;
                }
                if (view_eq(item_unlocked(id - 1u), view)) {
                    return id;
                }
                pos = (pos + 1u) & mask;
            }
        }
        const uint32_t idx = count_.load(std::memory_order_relaxed);
        if (idx >= kMaxEntries) {
            return 0;  // bounded cap guard (never reached in practice)
        }
        try {
            if (hash_table_.empty()) {
                hash_table_.assign(64u, 0u);
            } else if ((static_cast<size_t>(idx) + 1u) * 10u >= hash_table_.size() * 7u) {
                rehash_unlocked(hash_table_.size() * 2u);
            }
            const uint32_t ci = idx >> kChunkBits;
            const uint32_t slot = idx & kChunkMask;
            Chunk* chunk = chunks_[ci].load(std::memory_order_relaxed);
            if (chunk == nullptr) {
                chunk = new (std::nothrow) Chunk{};
                if (chunk == nullptr) {
                    return 0;
                }
                chunks_[ci].store(chunk, std::memory_order_release);
                chunk_count_.store(ci + 1u, std::memory_order_release);
            }
            chunk->items[slot] = materialize(view);
            const uint32_t id = idx + 1u;  // 1-based id; 0 = default
            const size_t mask = hash_table_.size() - 1u;
            size_t pos = h & mask;
            while (hash_table_[pos] != 0u) {
                pos = (pos + 1u) & mask;
            }
            hash_table_[pos] = id;
            count_.store(id, std::memory_order_release);
            return id;
        } catch (...) {
            return 0;
        }
    }

    uint32_t intern(const T& value) noexcept {
        return intern_with(
            value, HashFn{},
            [](const T& a, const T& b) noexcept { return a == b; },
            [](const T& v) { return v; });
    }

    const T* lookup(uint32_t id) const noexcept {
        if (id == 0) {
            return nullptr;
        }
        const uint32_t idx = id - 1u;
        if (idx >= count_.load(std::memory_order_acquire)) {
            return nullptr;
        }
        const Chunk* chunk = chunks_[idx >> kChunkBits].load(std::memory_order_acquire);
        if (chunk == nullptr) {
            return nullptr;
        }
        return &chunk->items[idx & kChunkMask];
    }

    uint32_t size() const noexcept { return count_.load(std::memory_order_acquire); }

    size_t allocated_bytes() const noexcept {
        return static_cast<size_t>(chunk_count_.load(std::memory_order_acquire)) * sizeof(Chunk);
    }

private:
    const T& item_unlocked(uint32_t idx) const noexcept {
        const Chunk* chunk = chunks_[idx >> kChunkBits].load(std::memory_order_relaxed);
        return chunk->items[idx & kChunkMask];
    }

    void rehash_unlocked(size_t new_cap) {
        std::vector<uint32_t> next(new_cap, 0u);
        const size_t mask = new_cap - 1u;
        const HashFn hasher{};
        for (const uint32_t id : hash_table_) {
            if (id == 0u) {
                continue;
            }
            size_t pos = hasher(item_unlocked(id - 1u)) & mask;
            while (next[pos] != 0u) {
                pos = (pos + 1u) & mask;
            }
            next[pos] = id;
        }
        hash_table_ = std::move(next);
    }

    std::array<std::atomic<Chunk*>, kMaxChunks> chunks_{};
    std::atomic<uint32_t> chunk_count_{0};
    std::atomic<uint32_t> count_{0};
    std::mutex mu_;
    std::vector<uint32_t> hash_table_;
};

struct InlineSamplerKey {
    std::array<uint32_t, 4> words{};
    bool operator==(const InlineSamplerKey&) const noexcept = default;
};

struct InlineSamplerKeyHash {
    size_t operator()(const InlineSamplerKey& k) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint32_t w : k.words) {
            h ^= w;
            h *= 0x100000001b3ull;
        }
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct BindingExtHash {
    size_t operator()(const ReflectedBindingExt& e) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = 0x517cc1b727220a95ull;
        h = mix(h, (uint64_t{e.user_sgpr} << 32) | e.table_byte_offset);
        h = mix(h, (uint64_t{e.static_sampler} << 32) | e.heap_base_sgpr);
        h = mix(h, (uint64_t{e.heap_stride} << 32) | e.heap_index_sgpr);
        h = mix(h, (uint64_t{e.heap_shift} << 32) | e.cb_byte_offset);
        h = mix(h, (uint64_t{e.cb_bit_offset} << 32) | e.cb_mask);
        h = mix(h, (uint64_t{e.cb_index_user_sgpr} << 32) | e.cb_index_stride);
        h = mix(h, (uint64_t{e.lane_max_count} << 32) | (uint64_t{static_cast<uint8_t>(e.cbv)} << 24) |
                       (uint64_t{e.lane_has_window_base ? 1u : 0u} << 16) | e.unresolved_reason_id);
        h = mix(h, e.index_chain);
        if (e.cb_outer_stride != 0) {
            h = mix(h, (uint64_t{e.cb_outer_user_sgpr} << 32) | e.cb_outer_table_byte_offset);
            h = mix(h, (uint64_t{e.cb_outer_byte_offset} << 32) | e.cb_outer_bit_offset);
            h = mix(h, (uint64_t{e.cb_outer_mask} << 32) | e.cb_outer_stride);
            h = mix(h, (uint64_t{e.cb_outer_index_user_sgpr} << 32) | e.cb_outer_index_stride);
            h = mix(h, (uint64_t{static_cast<uint8_t>(e.cb_outer_cbv)} << 8) |
                           (e.cb_outer_root_table_offset_given ? 1u : 0u));
        }
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct StagePackEntryList {
    CompactVector<ReflectedBinding> ro_pack;
    CompactVector<ReflectedBinding> st_spill;

    bool operator==(const StagePackEntryList& o) const noexcept {
        if (ro_pack.size() != o.ro_pack.size() || st_spill.size() != o.st_spill.size()) {
            return false;
        }
        const bool ro_same =
            ro_pack.empty() ||
            std::memcmp(ro_pack.data(), o.ro_pack.data(), ro_pack.size() * sizeof(ReflectedBinding)) == 0;
        const bool st_same =
            st_spill.empty() ||
            std::memcmp(st_spill.data(), o.st_spill.data(), st_spill.size() * sizeof(ReflectedBinding)) == 0;
        return ro_same && st_same;
    }
};

struct StagePackEntryView {
    std::span<const ReflectedBinding> ro_pack;
    std::span<const ReflectedBinding> st_spill;
};

size_t hash_stage_pack_spans(std::span<const ReflectedBinding> ro_pack,
                             std::span<const ReflectedBinding> st_spill) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix_bytes = [&](std::span<const ReflectedBinding> v) noexcept {
        const uint64_t sz = v.size();
        for (size_t i = 0; i < sizeof(sz); ++i) {
            h ^= static_cast<uint8_t>((sz >> (i * 8u)) & 0xffu);
            h *= 0x100000001b3ull;
        }
        const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
        const size_t n = v.size() * sizeof(ReflectedBinding);
        for (size_t i = 0; i < n; ++i) {
            h ^= bytes[i];
            h *= 0x100000001b3ull;
        }
    };
    mix_bytes(ro_pack);
    mix_bytes(st_spill);
    return static_cast<size_t>(h ^ (h >> 33));
}

struct StagePackEntryListHash {
    size_t operator()(const StagePackEntryList& list) const noexcept {
        return hash_stage_pack_spans(std::span<const ReflectedBinding>(list.ro_pack.data(), list.ro_pack.size()),
                                     std::span<const ReflectedBinding>(list.st_spill.data(), list.st_spill.size()));
    }
};

using InlineSamplerPool = DeduplicatedChunkPool<InlineSamplerKey, InlineSamplerKeyHash, 8u, 256u>;
using BindingExtPool = DeduplicatedChunkPool<ReflectedBindingExt, BindingExtHash, 9u, 1024u>;
// Up to 65,280 unique (ro_pack, st_spill) entry lists (255 chunks * 256 items, fits in uint16_t 1-based id).
using StagePackEntriesPool = DeduplicatedChunkPool<StagePackEntryList, StagePackEntryListHash, 8u, 255u>;

InlineSamplerPool& inline_sampler_pool() noexcept {
    static InlineSamplerPool pool;
    return pool;
}

BindingExtPool& binding_ext_pool() noexcept {
    static BindingExtPool pool;
    return pool;
}

StagePackEntriesPool& stage_pack_entries_pool() noexcept {
    static StagePackEntriesPool pool;
    return pool;
}

}  // namespace

namespace detail {

uint32_t intern_inline_sampler_words(const uint32_t words[4]) noexcept {
    if (words[0] == 0 && words[1] == 0 && words[2] == 0 && words[3] == 0) {
        return 0;
    }
    InlineSamplerKey key{{words[0], words[1], words[2], words[3]}};
    return inline_sampler_pool().intern(key);
}

std::array<uint32_t, 4> lookup_inline_sampler_words(uint32_t id) noexcept {
    const InlineSamplerKey* k = inline_sampler_pool().lookup(id);
    return k != nullptr ? k->words : std::array<uint32_t, 4>{0, 0, 0, 0};
}

uint32_t intern_binding_ext(const ReflectedBindingExt& ext) noexcept {
    static const ReflectedBindingExt kDefault{};
    if (ext == kDefault) {
        return 0;
    }
    return binding_ext_pool().intern(ext);
}

const ReflectedBindingExt& lookup_binding_ext(uint32_t id) noexcept {
    static const ReflectedBindingExt kDefault{};
    const ReflectedBindingExt* p = binding_ext_pool().lookup(id);
    return p != nullptr ? *p : kDefault;
}

uint16_t intern_stage_pack_entries(std::span<const ReflectedBinding> ro_pack,
                                   std::span<const ReflectedBinding> st_spill) noexcept {
    if (ro_pack.empty() && st_spill.empty()) {
        return 0;
    }
    const StagePackEntryView view{ro_pack, st_spill};
    const uint32_t id = stage_pack_entries_pool().intern_with(
        view,
        [](const StagePackEntryView& v) noexcept { return hash_stage_pack_spans(v.ro_pack, v.st_spill); },
        [](const StagePackEntryList& stored, const StagePackEntryView& v) noexcept {
            if (stored.ro_pack.size() != v.ro_pack.size() || stored.st_spill.size() != v.st_spill.size()) {
                return false;
            }
            const bool ro_same =
                v.ro_pack.empty() ||
                std::memcmp(stored.ro_pack.data(), v.ro_pack.data(), v.ro_pack.size() * sizeof(ReflectedBinding)) == 0;
            const bool st_same =
                v.st_spill.empty() ||
                std::memcmp(stored.st_spill.data(), v.st_spill.data(), v.st_spill.size() * sizeof(ReflectedBinding)) ==
                    0;
            return ro_same && st_same;
        },
        [](const StagePackEntryView& v) {
            StagePackEntryList list;
            if (!v.ro_pack.empty()) {
                list.ro_pack.assign_exact(v.ro_pack.data(), v.ro_pack.size());
            }
            if (!v.st_spill.empty()) {
                list.st_spill.assign_exact(v.st_spill.data(), v.st_spill.size());
            }
            return list;
        });
    return id <= 0xffffu ? static_cast<uint16_t>(id) : 0u;
}

std::span<const ReflectedBinding> lookup_ro_pack_entries(uint16_t id) noexcept {
    const StagePackEntryList* p = stage_pack_entries_pool().lookup(id);
    if (p == nullptr || p->ro_pack.empty()) {
        return {};
    }
    return std::span<const ReflectedBinding>(p->ro_pack.data(), p->ro_pack.size());
}

std::span<const ReflectedBinding> lookup_st_spill_entries(uint16_t id) noexcept {
    const StagePackEntryList* p = stage_pack_entries_pool().lookup(id);
    if (p == nullptr || p->st_spill.empty()) {
        return {};
    }
    return std::span<const ReflectedBinding>(p->st_spill.data(), p->st_spill.size());
}

}  // namespace detail

StageReflectionPoolStats stage_reflection_pool_stats() noexcept {
    StageReflectionPoolStats s;
    s.inline_sampler_entries = inline_sampler_pool().size();
    s.extended_source_entries = binding_ext_pool().size();
    s.inline_sampler_bytes = inline_sampler_pool().allocated_bytes();
    s.extended_source_bytes = binding_ext_pool().allocated_bytes();
    return s;
}

}  // namespace playgta6::gpu
