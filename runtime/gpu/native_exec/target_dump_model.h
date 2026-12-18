// Native executor: --dump-targets-at (dump every render / storage target of a frame). Pure logic, no GPU:
// the output size, the half-float read-back conversion, per-target value statistics (to find the first stage
// of a frame that is black without opening any image), the auto-scaled PNG pixels and the index line.
// The executor draws each target with the --show-target display shader in raw mode (show_target_model.h,
// mode.y = 1: the texel as it is, no range mapping) into an rgba16float texture of target_dump_extent() and
// reads it back. Unit tested in tests/test_native_exec_model.cpp; the GPU path in tests/test_native_executor.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::native_exec {

// The dump's size: the target's size scaled down (nearest, aspect kept) so the larger side is at most max_dim.
struct DumpExtent {
    uint32_t w = 1, h = 1;
};
inline DumpExtent target_dump_extent(uint32_t w, uint32_t h, uint32_t max_dim) {
    DumpExtent d{std::max<uint32_t>(1, w), std::max<uint32_t>(1, h)};
    if (max_dim == 0) return d;
    const uint32_t big = std::max(d.w, d.h);
    if (big <= max_dim) return d;
    d.w = std::max<uint32_t>(1, static_cast<uint32_t>(uint64_t{d.w} * max_dim / big));
    d.h = std::max<uint32_t>(1, static_cast<uint32_t>(uint64_t{d.h} * max_dim / big));
    return d;
}

// IEEE half to float, keeping NaN and infinity (shot_half_to_float maps them for display).
inline float dump_half_to_float(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {  // subnormal
            const float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// rgba16float read-back (rows padded_row bytes apart) to tightly packed float rgba.
inline std::vector<float> dump_rgba16f_to_float(const uint8_t* src, size_t padded_row, uint32_t w, uint32_t h) {
    std::vector<float> out;
    if (!src || padded_row < size_t{w} * 8) return out;
    out.resize(size_t{w} * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = src + padded_row * y;
        float* d = out.data() + size_t{w} * 4 * y;
        for (uint32_t i = 0; i < w * 4; ++i) {
            uint16_t hv;
            std::memcpy(&hv, s + 2 * i, 2);
            d[i] = dump_half_to_float(hv);
        }
    }
    return out;
}

// Value statistics of one dumped target (rgba). NaN / inf texels do not enter min / max / mean.
struct TargetDumpStats {
    float min[4] = {0, 0, 0, 0}, max[4] = {0, 0, 0, 0};
    double mean[4] = {0, 0, 0, 0};
    uint64_t texels = 0;
    uint64_t nonzero_rgb = 0;  // texels whose rgb is not (0, 0, 0)
    uint64_t nan = 0, inf = 0;  // texels with any NaN / infinite channel
    float max_rgb = 0;          // the largest finite rgb channel value (the PNG's scale)
    bool black() const { return nonzero_rgb == 0; }
    bool flat() const {  // every finite texel the same (a cleared target)
        for (int c = 0; c < 4; ++c)
            if (min[c] != max[c]) return false;
        return true;
    }
};

inline TargetDumpStats target_dump_stats(const float* rgba, size_t texels) {
    TargetDumpStats s;
    s.texels = texels;
    double sum[4] = {0, 0, 0, 0};
    uint64_t finite = 0;
    bool first = true;
    for (size_t i = 0; i < texels; ++i) {
        const float* p = rgba + i * 4;
        bool is_nan = false, is_inf = false;
        for (int c = 0; c < 4; ++c) {
            if (std::isnan(p[c])) is_nan = true;
            else if (std::isinf(p[c])) is_inf = true;
        }
        if (is_nan) ++s.nan;
        if (is_inf) ++s.inf;
        if (is_nan || is_inf) continue;
        ++finite;
        for (int c = 0; c < 4; ++c) {
            if (first || p[c] < s.min[c]) s.min[c] = p[c];
            if (first || p[c] > s.max[c]) s.max[c] = p[c];
            sum[c] += p[c];
        }
        first = false;
        if (p[0] != 0.0f || p[1] != 0.0f || p[2] != 0.0f) ++s.nonzero_rgb;
        s.max_rgb = std::max({s.max_rgb, p[0], p[1], p[2]});
    }
    for (int c = 0; c < 4; ++c) s.mean[c] = finite ? sum[c] / static_cast<double>(finite) : 0.0;
    return s;
}

// PNG pixels: rgb scaled by 1 / max_rgb (auto exposure, so a dim HDR or a tiny-valued target is still
// visible; the index line names the scale), negative / NaN -> 0. A black target stays black.
inline std::vector<uint8_t> target_dump_rgb8(const float* rgba, size_t texels, float max_rgb) {
    std::vector<uint8_t> out(texels * 3);
    const float k = max_rgb > 0.0f ? 1.0f / max_rgb : 0.0f;
    for (size_t i = 0; i < texels; ++i)
        for (int c = 0; c < 3; ++c) {
            const float v = rgba[i * 4 + c] * k;
            out[i * 3 + c] = !(v > 0.0f) ? 0 : v >= 1.0f ? 255 : static_cast<uint8_t>(v * 255.0f + 0.5f);
        }
    return out;
}

// One index line (index.txt and the log): what the target is, its values, the work of its pass.
inline std::string target_dump_stats_text(const TargetDumpStats& s) {
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "%s nonzero %.1f%% rgb max %.4g mean %.4g %.4g %.4g alpha %.4g..%.4g nan %llu inf %llu",
                  s.black() ? "BLACK" : s.flat() ? "FLAT" : "ok",
                  s.texels ? 100.0 * static_cast<double>(s.nonzero_rgb) / static_cast<double>(s.texels) : 0.0,
                  static_cast<double>(s.max_rgb), s.mean[0], s.mean[1], s.mean[2], static_cast<double>(s.min[3]),
                  static_cast<double>(s.max[3]), static_cast<unsigned long long>(s.nan),
                  static_cast<unsigned long long>(s.inf));
    return buf;
}

// "pass-007-tex-1234-depth" (no extension): the dump's file stem; kind is "", "depth" or "storage".
inline std::string target_dump_stem(uint32_t pass, uint32_t id, const char* kind, uint32_t slot) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "pass-%03u-tex-%u%s%s", pass, id, kind && *kind ? "-" : "", kind ? kind : "");
    std::string s = buf;
    if (slot) s += "-c" + std::to_string(slot);
    return s;
}

// Integer targets (an rg32uint visibility buffer, ...) cannot go through the display shader: they are copied
// raw (rows padded_row bytes apart, channels x channel_bytes per texel), written as <stem>.bin (tight rows) and
// summarised per channel. mode0 is the most common channel-0 value (a cleared texel); "not-mode" is the share
// of texels whose channel 0 differs from it.
struct UintDumpStats {
    uint32_t channels = 0;
    uint64_t texels = 0, nonzero = 0;  // nonzero: any channel is not 0
    int64_t min[4] = {0, 0, 0, 0}, max[4] = {0, 0, 0, 0};
    uint64_t distinct0 = 0;  // distinct channel-0 values (at most kUintDumpDistinctCap are tracked)
    bool distinct_capped = false;
    int64_t mode0 = 0;
    uint64_t mode0_count = 0;
};
inline constexpr size_t kUintDumpDistinctCap = size_t{1} << 16;

inline int64_t uint_dump_channel(const uint8_t* p, uint32_t channel_bytes, bool is_signed) {
    uint32_t u = 0;
    std::memcpy(&u, p, channel_bytes);
    if (!is_signed) return u;
    const uint32_t bits = channel_bytes * 8;
    if (bits == 32) return static_cast<int32_t>(u);
    return (u >> (bits - 1) & 1u) ? static_cast<int64_t>(u) - (int64_t{1} << bits) : static_cast<int64_t>(u);
}

inline UintDumpStats uint_dump_stats(const uint8_t* src, size_t padded_row, uint32_t w, uint32_t h, uint32_t channels,
                                     uint32_t channel_bytes, bool is_signed) {
    UintDumpStats s;
    if (!src || channels == 0 || channels > 4 || (channel_bytes != 1 && channel_bytes != 2 && channel_bytes != 4) ||
        padded_row < size_t{w} * channels * channel_bytes)
        return s;
    s.channels = channels;
    std::unordered_map<int64_t, uint64_t> seen;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = src + padded_row * y;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* t = row + size_t{x} * channels * channel_bytes;
            bool nz = false;
            for (uint32_t c = 0; c < channels; ++c) {
                const int64_t v = uint_dump_channel(t + c * channel_bytes, channel_bytes, is_signed);
                if (s.texels == 0 || v < s.min[c]) s.min[c] = v;
                if (s.texels == 0 || v > s.max[c]) s.max[c] = v;
                nz = nz || v != 0;
                if (c != 0) continue;
                auto it = seen.find(v);
                if (it != seen.end()) ++it->second;
                else if (seen.size() < kUintDumpDistinctCap) seen.emplace(v, 1);
                else s.distinct_capped = true;
            }
            ++s.texels;
            if (nz) ++s.nonzero;
        }
    }
    s.distinct0 = seen.size();
    for (const auto& [v, n] : seen)
        if (n > s.mode0_count || (n == s.mode0_count && v < s.mode0)) {
            s.mode0 = v;
            s.mode0_count = n;
        }
    return s;
}

inline std::string uint_dump_stats_text(const UintDumpStats& s) {
    if (s.texels == 0) return "EMPTY";
    bool flat = true;
    for (uint32_t c = 0; c < s.channels; ++c) flat = flat && s.min[c] == s.max[c];
    const double t = static_cast<double>(s.texels);
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s raw nonzero %.1f%%", flat ? "FLAT" : "ok", 100.0 * static_cast<double>(s.nonzero) / t);
    std::string out = buf;
    for (uint32_t c = 0; c < s.channels; ++c) {
        std::snprintf(buf, sizeof buf, " ch%u %lld..%lld", c, static_cast<long long>(s.min[c]), static_cast<long long>(s.max[c]));
        out += buf;
    }
    std::snprintf(buf, sizeof buf, " distinct ch0 %llu%s mode ch0 0x%llx not-mode %.1f%%",
                  static_cast<unsigned long long>(s.distinct0), s.distinct_capped ? "+" : "",
                  static_cast<unsigned long long>(static_cast<uint64_t>(s.mode0)),
                  100.0 * static_cast<double>(s.texels - s.mode0_count) / t);
    return out + buf;
}

// What a draw of a dumped frame ran with: the pipeline's depth-stencil / primitive / multisample state as the
// executor builds it (depth_fmt: the pass's depth format code when it overrides the pipeline's, 0 = no
// depth-stencil state) and the pass's dynamic viewport / stencil reference (null: not set in this pass).
inline const char* dump_compare_name(uint8_t c) {
    static const char* kN[9] = {"undef", "never", "less", "equal", "less-equal", "greater", "not-equal", "greater-equal", "always"};
    return c < 9 ? kN[c] : "bad";
}
// Safe bounded append into a fixed char buffer: guards against MSVC UCRT `_invalid_parameter_noinfo()`
// when a prior `snprintf` returns an untruncated length >= remaining size (or < 0 on error).
template <size_t N>
inline void append_snprintf(char (&buf)[N], size_t& pos, const char* text) noexcept {
    if (pos >= N || !text) return;
    const size_t rem = N - pos;
    if (rem <= 1) {
        buf[N - 1] = '\0';
        pos = N - 1;
        return;
    }
    const size_t len = std::min<size_t>(std::strlen(text), rem - 1);
    std::memcpy(buf + pos, text, len);
    pos += len;
    buf[pos] = '\0';
}

template <size_t N, class First, class... Rest>
inline void append_snprintf(char (&buf)[N], size_t& pos, const char* fmt, First first, Rest... rest) noexcept {
    if (pos >= N || !fmt) return;
    const size_t rem = N - pos;
    if (rem <= 1) {
        buf[N - 1] = '\0';
        pos = N - 1;
        return;
    }
    const int n = std::snprintf(buf + pos, rem, fmt, first, rest...);
    if (n > 0) {
        pos += std::min<size_t>(static_cast<size_t>(n), rem - 1);
    } else if (n < 0) {
        buf[pos] = '\0';
    }
}

inline const char* dump_blend_op_name(uint8_t op) {
    static const char* kOp[5] = {"add", "sub", "rev-sub", "min", "max"};
    return op < 5 ? kOp[op] : "bad";
}
inline const char* dump_blend_factor_name(uint8_t f) {
    static const char* kFac[17] = {"0",    "1",     "src",  "1-src",   "srcA",   "1-srcA",  "dst",   "1-dst", "dstA",
                                   "1-dstA", "srcAsat", "const", "1-const", "src1", "1-src1", "src1A", "1-src1A"};
    return f < 17 ? kFac[f] : "bad";
}
// One index.txt work line for a draw / dispatch skipped because its pipeline was still compiling.
inline std::string pending_skip_work_text(uint64_t hash, bool dispatch) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "pending-skip %s 0x%016llx", dispatch ? "dispatch" : "draw",
                  static_cast<unsigned long long>(hash));
    return buf;
}

inline std::string draw_state_text(const GpuRenderPipelineKey& k, uint8_t depth_fmt, const float* viewport6,
                                   const uint32_t* stencil_ref) {
    const GpuDepthStencilKey& d = k.depth_stencil;
    const GpuPrimitiveKey& p = k.primitive;
    float slope = 0, clamp = 0;
    std::memcpy(&slope, &d.depth_bias_slope_scale_bits, 4);
    std::memcpy(&clamp, &d.depth_bias_clamp_bits, 4);
    char buf[768];
    buf[0] = '\0';
    size_t pos = 0;
    if (depth_fmt == 0) {
        append_snprintf(buf, pos, " | ds none");
    } else {
        append_snprintf(buf, pos,
                        " | ds fmt%u cmp %s write %u bias %d/%g/%g stencil f %s %u/%u/%u b %s %u/%u/%u rm 0x%x wm 0x%x",
                        depth_fmt, dump_compare_name(d.depth_compare), d.depth_write_enabled, d.depth_bias,
                        static_cast<double>(slope), static_cast<double>(clamp), dump_compare_name(d.stencil_front.compare),
                        d.stencil_front.fail_op, d.stencil_front.depth_fail_op, d.stencil_front.pass_op,
                        dump_compare_name(d.stencil_back.compare), d.stencil_back.fail_op, d.stencil_back.depth_fail_op,
                        d.stencil_back.pass_op, d.stencil_read_mask, d.stencil_write_mask);
    }
    static const char* kCull[3] = {"none", "front", "back"};
    const uint32_t target_count = std::min<uint32_t>(k.color_target_count, 8);
    uint32_t wm = 0;
    for (uint32_t i = 0; i < target_count; ++i)
        wm |= uint32_t{k.color_targets[i].write_mask & 0xfu} << (4 * i);
    append_snprintf(buf, pos, " | prim topo %u cull %s front %s unclipped %u | ms %u mask 0x%x a2c %u wmask 0x%x",
                    p.topology, p.cull_mode < 3 ? kCull[p.cull_mode] : "bad", p.front_face == 1 ? "cw" : "ccw",
                    p.unclipped_depth, k.multisample.count, k.multisample.mask, k.multisample.alpha_to_coverage_enabled, wm);
    if (viewport6)
        append_snprintf(buf, pos, " | vp %g,%g %gx%g depth %g..%g", static_cast<double>(viewport6[0]),
                        static_cast<double>(viewport6[1]), static_cast<double>(viewport6[2]),
                        static_cast<double>(viewport6[3]), static_cast<double>(viewport6[4]),
                        static_cast<double>(viewport6[5]));
    else
        append_snprintf(buf, pos, " | vp default");
    if (stencil_ref) append_snprintf(buf, pos, " sref %u", *stencil_ref);
    bool any_blend = false;
    for (uint32_t i = 0; i < target_count; ++i) {
        const GpuColorTargetKey& ct = k.color_targets[i];
        if (!ct.blend_enabled) continue;
        if (!any_blend) {
            append_snprintf(buf, pos, " | blend");
            any_blend = true;
        }
        const bool same_ca = ct.color.operation == ct.alpha.operation &&
                             ct.color.src_factor == ct.alpha.src_factor &&
                             ct.color.dst_factor == ct.alpha.dst_factor;
        if (same_ca) {
            append_snprintf(buf, pos, " c%u(%s %s,%s)", i, dump_blend_op_name(ct.color.operation),
                            dump_blend_factor_name(ct.color.src_factor), dump_blend_factor_name(ct.color.dst_factor));
        } else {
            append_snprintf(buf, pos, " c%u(%s %s,%s/%s %s,%s)", i, dump_blend_op_name(ct.color.operation),
                            dump_blend_factor_name(ct.color.src_factor), dump_blend_factor_name(ct.color.dst_factor),
                            dump_blend_op_name(ct.alpha.operation), dump_blend_factor_name(ct.alpha.src_factor),
                            dump_blend_factor_name(ct.alpha.dst_factor));
        }
    }
    if (!any_blend) append_snprintf(buf, pos, " | blend off");
    return std::string(buf, pos);
}

// --dump-probe all | 0x<hash>[,0x<hash>...]: the draws to probe (pipeline hash, or its vertex / fragment shader).
inline bool parse_dump_probe(const std::string& v, bool* all, std::vector<uint64_t>* hashes, std::string* err) {
    *all = false;
    hashes->clear();
    if (v == "all") {
        *all = true;
        return true;
    }
    size_t at = 0;
    while (at <= v.size()) {
        const size_t comma = std::min(v.find(',', at), v.size());
        const std::string item = v.substr(at, comma - at);
        char* end = nullptr;
        const unsigned long long h = std::strtoull(item.c_str(), &end, 16);
        if (item.empty() || !end || *end != 0 || h == 0) {
            *err = "--dump-probe: expected all or 0x<hash>[,0x<hash>...], got '" + item + "'";
            return false;
        }
        hashes->push_back(h);
        at = comma + 1;
    }
    return true;
}

// --dump-targets-only <kind>[,<kind>...]: which targets a dumped frame copies out (a full 3D frame has hundreds;
// copying them all stalls the frame long enough to break the title). Kinds: colour, depth, storage (dispatch-
// written), bound (sampled), run-end (the per-run copies; without it only the frame's final state is copied),
// none (only the index, --dump-probe and --dump-inputs). The default (all) is every kind.
enum DumpKind : uint32_t {
    kDumpColour = 1u << 0,
    kDumpDepth = 1u << 1,
    kDumpStorage = 1u << 2,
    kDumpBound = 1u << 3,
    kDumpRunEnd = 1u << 4,
    kDumpAll = 0x1Fu,
};
inline bool parse_dump_kinds(const std::string& v, uint32_t* mask, std::string* err) {
    *mask = 0;
    size_t at = 0;
    while (at <= v.size()) {
        const size_t comma = std::min(v.find(',', at), v.size());
        const std::string item = v.substr(at, comma - at);
        if (item == "colour" || item == "color") *mask |= kDumpColour;
        else if (item == "depth") *mask |= kDumpDepth;
        else if (item == "storage") *mask |= kDumpStorage;
        else if (item == "bound") *mask |= kDumpBound;
        else if (item == "run-end") *mask |= kDumpRunEnd;
        else if (item == "all") *mask |= kDumpAll;
        else if (item != "none") {
            *err = "--dump-targets-only: expected none|all|colour|depth|storage|bound|run-end[,...], got '" + item + "'";
            return false;
        }
        at = comma + 1;
    }
    return true;
}

// --dump-inputs 0x<hash>[,...]: the --dump-probe list without "all" (each dumped draw copies its buffers out).
// The item `indirect` (kDumpInputsIndirect in the list) also reads back the arguments of every indirect draw of the
// dumped frame (only those, up to kMaxIndirectArgDumps): GPU-written draw counts are the first thing to rule out.
inline constexpr uint64_t kDumpInputsIndirect = ~uint64_t{0};
inline bool parse_dump_inputs(const std::string& v, std::vector<uint64_t>* hashes, std::string* err) {
    bool all = false;
    std::string rest;
    bool indirect = false;
    size_t at = 0;
    while (at <= v.size()) {
        const size_t comma = std::min(v.find(',', at), v.size());
        const std::string item = v.substr(at, comma - at);
        if (item == "indirect") indirect = true;
        else rest += (rest.empty() ? "" : ",") + item;
        at = comma + 1;
    }
    hashes->clear();
    if (!rest.empty() && (!parse_dump_probe(rest, &all, hashes, err) || all)) {
        *err = "--dump-inputs: expected indirect or 0x<hash>[,0x<hash>...], got '" + v + "'";
        return false;
    }
    if (rest.empty() && !indirect) {
        *err = "--dump-inputs: expected indirect or 0x<hash>[,0x<hash>...], got '" + v + "'";
        return false;
    }
    if (indirect) hashes->push_back(kDumpInputsIndirect);
    return true;
}

// --dump-inputs indirect: an indirect draw's argument record as the draw read it (DrawIndirect: vertex count,
// instance count, first vertex, first instance; DrawIndexedIndirect: index count, instance count, first index,
// base vertex, first instance), flagged EMPTY when it draws nothing.
inline std::string indirect_args_text(const uint8_t* p, size_t bytes, bool indexed) {
    uint32_t w[5] = {};
    std::memcpy(w, p, std::min<size_t>(bytes, sizeof w));
    char buf[160];
    if (indexed)
        std::snprintf(buf, sizeof buf, "indexed count %u instances %u first %u base_vertex %d first_instance %u%s", w[0], w[1],
                      w[2], static_cast<int32_t>(w[3]), w[4], w[0] == 0 || w[1] == 0 ? " EMPTY" : "");
    else
        std::snprintf(buf, sizeof buf, "count %u instances %u first %u first_instance %u%s", w[0], w[1], w[2], w[3],
                      w[0] == 0 || w[1] == 0 ? " EMPTY" : "");
    return buf;
}

// --dump-probe: per probed draw of a dumped frame, two occlusion counts in the draw's own pass: the samples that
// passed with the title's state, and the samples the same draw covers with depth / stencil Always, culling off
// and no writes (empty fragment stage, write masks 0): what the vertex stage puts on screen. One probes.txt line.
inline std::string probe_text(uint32_t pass, uint64_t hash, uint64_t passed, uint64_t covered) {
    const char* verdict = covered == 0  ? "NO COVERAGE (vertex output off screen or degenerate)"
                          : passed == 0 ? "COVERED, NOTHING PASSED (pipeline / pass state)"
                                        : "ok";
    char buf[200];
    std::snprintf(buf, sizeof buf, "pass %u draw 0x%016llx passed %llu covered %llu: %s", pass,
                  static_cast<unsigned long long>(hash), static_cast<unsigned long long>(passed),
                  static_cast<unsigned long long>(covered), verdict);
    return buf;
}

// --dump-inputs: one line of a buffer range a dumped draw's stages read (inputs.txt): its size, how many dwords
// are non-zero and the byte span they lie in (a large buffer may be zero only at its start), its dwords read as f32 (NaN / Inf counts, finite min / max) and where a 4x4 f32 matrix sits (16
// finite floats at a 16-byte offset, not all zero, with a (0,0,0,1) row or column: affine; or a projection's
// +-1 / 0 pair in the last row or column), at most `max_matrices` offsets.
inline std::string input_range_stats_text(const uint8_t* p, size_t bytes, size_t max_matrices = 4) {
    const size_t n = bytes / 4;
    std::vector<float> f(n);
    size_t nonzero = 0, nan = 0, inf = 0, finite = 0, first_nz = 0, last_nz = 0;
    float lo = std::numeric_limits<float>::infinity(), hi = -lo;
    for (size_t i = 0; i < n; ++i) {
        uint32_t w;
        std::memcpy(&w, p + i * 4, 4);
        std::memcpy(&f[i], &w, 4);
        if (w != 0) {
            if (!nonzero) first_nz = i;
            last_nz = i;
            ++nonzero;
        }
        if (std::isnan(f[i])) ++nan;
        else if (std::isinf(f[i])) ++inf;
        else {
            ++finite;
            lo = std::min(lo, f[i]);
            hi = std::max(hi, f[i]);
        }
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "%zu B, nonzero dwords %zu/%zu, f32 nan %zu inf %zu", bytes, nonzero, n, nan, inf);
    std::string s = buf;
    if (finite) {
        std::snprintf(buf, sizeof buf, " finite %g..%g", static_cast<double>(lo), static_cast<double>(hi));
        s += buf;
    }
    if (nonzero == 0) s += " ALL ZERO";
    else {
        std::snprintf(buf, sizeof buf, " nonzero span +%zu..+%zu", first_nz * 4, last_nz * 4 + 4);
        s += buf;
    }
    const auto close_to = [](float v, float want) { return std::fabs(v - want) < 1e-4f; };
    std::string mats;
    size_t found = 0;
    for (size_t at = 0; at + 16 <= n && found < max_matrices; at += 4) {
        const float* m = &f[at];
        bool ok = true, any = false;
        for (int i = 0; i < 16; ++i) {
            ok = ok && std::isfinite(m[i]) && std::fabs(m[i]) < 1e9f;
            any = any || m[i] != 0.0f;
        }
        if (!ok || !any) continue;
        const bool row3 = close_to(m[12], 0) && close_to(m[13], 0) && close_to(m[14], 0) && close_to(m[15], 1);
        const bool col3 = close_to(m[3], 0) && close_to(m[7], 0) && close_to(m[11], 0) && close_to(m[15], 1);
        const bool proj_row = close_to(m[15], 0) && m[0] != 0.0f && m[5] != 0.0f &&
                              (close_to(std::fabs(m[14]), 1) || close_to(std::fabs(m[11]), 1));
        if (!row3 && !col3 && !proj_row) continue;
        std::snprintf(buf, sizeof buf, "%s+%zu %s", found ? ", " : "", at * 4, proj_row ? "proj" : "affine");
        mats += buf;
        ++found;
        at += 12;  // the next window starts after this matrix
    }
    if (found) s += " mat4 at " + mats;
    return s;
}

// Target-dump budgets: decouple end-of-frame unique target caps from mid-frame run-end snapshots
// so repeating early/mid-frame passes cannot starve late lighting/GI/bloom/tonemap targets, and
// bound per-target run-end repeats so recycled scratch targets cannot exhaust the run-end budget
// before the end of a multi-thousand-pass frame.
struct TargetDumpBudgets {
    size_t max_end_of_frame_targets = 512;  // unique colour + depth + storage targets at present
    size_t max_bound_targets = 256;         // additional sampled/bound-only textures at present
    size_t max_run_end_snapshots = 1024;    // total mid-frame run-end snapshots across all passes
    size_t max_run_end_per_target = 12;     // max run-end snapshots per (tex_id, mip, layer, depth)
    size_t max_storage_targets = 512;       // unique storage textures tracked across the frame
    size_t max_run_storage_targets = 128;   // unique storage textures queued per pass run
};

struct TargetDumpSubresourceKey {
    uint32_t id = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    bool depth = false;
    bool operator==(const TargetDumpSubresourceKey& o) const noexcept {
        return id == o.id && mip == o.mip && layer == o.layer && depth == o.depth;
    }
};

struct TargetDumpSubresourceKeyHash {
    size_t operator()(const TargetDumpSubresourceKey& k) const noexcept {
        uint64_t h = (uint64_t{k.id} << 32) ^ (uint64_t{k.mip} << 16) ^ uint64_t{k.layer} ^
                     (k.depth ? 0x80000000ull : 0ull);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

class TargetDumpRunEndBudget {
public:
    explicit TargetDumpRunEndBudget(TargetDumpBudgets b = {}) : budgets_(b) {}

    void reset() {
        total_ = 0;
        per_target_.clear();
    }

    bool try_take(uint32_t id, uint32_t mip, uint32_t layer, bool depth) {
        if (total_ >= budgets_.max_run_end_snapshots) return false;
        const TargetDumpSubresourceKey key{id, mip, layer, depth};
        size_t& count = per_target_[key];
        if (count >= budgets_.max_run_end_per_target) return false;
        ++count;
        ++total_;
        return true;
    }

    size_t total() const noexcept { return total_; }
    size_t count_for(uint32_t id, uint32_t mip, uint32_t layer, bool depth) const {
        auto it = per_target_.find(TargetDumpSubresourceKey{id, mip, layer, depth});
        return it != per_target_.end() ? it->second : 0;
    }
    const TargetDumpBudgets& budgets() const noexcept { return budgets_; }

private:
    TargetDumpBudgets budgets_;
    size_t total_ = 0;
    std::unordered_map<TargetDumpSubresourceKey, size_t, TargetDumpSubresourceKeyHash> per_target_;
};

class TargetDumpEndBudget {
public:
    explicit TargetDumpEndBudget(TargetDumpBudgets b = {}) : budgets_(b) {}

    // Returns true if another unique end-of-frame target (decoupled from run-end snapshots) fits.
    bool try_take(bool is_bound) noexcept {
        if (is_bound) {
            if (bound_ >= budgets_.max_bound_targets) return false;
            ++bound_;
            return true;
        }
        if (targets_ >= budgets_.max_end_of_frame_targets) return false;
        ++targets_;
        return true;
    }

    size_t targets() const noexcept { return targets_; }
    size_t bound() const noexcept { return bound_; }
    const TargetDumpBudgets& budgets() const noexcept { return budgets_; }

private:
    TargetDumpBudgets budgets_;
    size_t targets_ = 0;
    size_t bound_ = 0;
};

}  // namespace playgta6::gpu::native_exec
