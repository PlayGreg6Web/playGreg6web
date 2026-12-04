// Native executor: which WGSL texts may be released after their module and scans exist (#2074).
// A pack-backed shader's text is ~3 MB (~2 GB over a std-pack boot); the pack can deliver it again, so
// it is not kept. Inline WGSL (hash 0) has no other source, and a pack miss compiled the tiny hash text.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace playgta6::gpu::native_exec {

inline bool shader_text_droppable(uint64_t pack_hash, bool pack_miss) { return pack_hash != 0 && !pack_miss; }

// The text handed to Dawn for a title shader, without each line's indentation (#2419). Dawn keeps its own
// copy of every module's WGSL for the module's life (ShaderModuleBase::mWgsl, ~1 GiB over a std-pack boot)
// and ~28% of the pack's bytes are indentation. No WGSL token spans a line break (block comments may, and
// lose only their own blanks), so the module is the same; the line breaks stay, so error lines do too.
// Every path that creates a title module (inline, shader workers, pipeline replay) uses it, so equal texts
// still meet in Dawn's module cache. Idempotent.
inline std::string strip_wgsl_indent(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool line_start = true;
    for (const char c : text) {
        if (line_start && (c == ' ' || c == '\t')) continue;
        line_start = c == '\n';
        out.push_back(c);
    }
    return out;
}

// Inject `diagnostic(off, subgroup_uniformity);` right after `enable subgroups;` when not
// already present (#2419). RDNA2 scalar branches lower to `var<function>` locals so Tint
// cannot statically prove subgroup uniformity on translated `subgroupBallot`/`subgroupBroadcastFirst`
// calls; idempotent and leaves non-subgroup shaders untouched.
inline std::string ensure_subgroup_uniformity_diagnostic(std::string_view text) {
    constexpr std::string_view kEnable = "enable subgroups;";
    constexpr std::string_view kDiag = "diagnostic(off, subgroup_uniformity);";
    const size_t pos = text.find(kEnable);
    if (pos == std::string_view::npos) return std::string(text);
    if (text.find(kDiag) != std::string_view::npos) return std::string(text);
    const size_t insert_at = pos + kEnable.size();
    std::string out;
    out.reserve(text.size() + 1 + kDiag.size());
    out.append(text.substr(0, insert_at));
    out.push_back('\n');
    out.append(kDiag);
    out.append(text.substr(insert_at));
    return out;
}

}  // namespace playgta6::gpu::native_exec
