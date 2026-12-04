#include "gpu/indirect_skip_table.h"
#include "gpu/indirect_dispatch_split.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>

namespace playgta6::gpu {

const char* indirect_skip_reason_name(IndirectSkipReason r) {
    switch (r) {
    case IndirectSkipReason::None: return "none";
    case IndirectSkipReason::NullSignature: return "null_signature";
    case IndirectSkipReason::UnsupportedSignature: return "unsupported_signature";
    case IndirectSkipReason::MeshNoPipeline: return "mesh_no_pipeline";
    case IndirectSkipReason::Type105NoPipeline: return "type105_no_pipeline";
    case IndirectSkipReason::SigVertexIndexViewArg: return "sig_vertex_index_view_arg";
    case IndirectSkipReason::SigRootViewArg: return "sig_root_view_arg";
    case IndirectSkipReason::SigOtherArg: return "sig_other_arg";
    case IndirectSkipReason::SigTooManyConstants: return "sig_too_many_constants";
    case IndirectSkipReason::SigMeshConstants: return "sig_mesh_constants";
    case IndirectSkipReason::SigArgCountMismatch: return "sig_arg_count_mismatch";
    case IndirectSkipReason::StrideTooSmall: return "stride_too_small";
    case IndirectSkipReason::ArgsUnresolved: return "args_unresolved";
    case IndirectSkipReason::ArgsMisaligned: return "args_misaligned";
    case IndirectSkipReason::CountUnresolved: return "count_unresolved";
    case IndirectSkipReason::CountMisaligned: return "count_misaligned";
    case IndirectSkipReason::PipelineUnresolved: return "pipeline_unresolved";
    case IndirectSkipReason::RectListPerVertex: return "rect_list_per_vertex";
    case IndirectSkipReason::BridgeNotWritable: return "bridge_not_writable";
    case IndirectSkipReason::BridgeBadConstants: return "bridge_bad_constants";
    case IndirectSkipReason::BridgeBadArgs: return "bridge_bad_args";
    case IndirectSkipReason::BridgeConstantsTooLarge: return "bridge_constants_too_large";
    case IndirectSkipReason::BridgeMeshNoPipeline: return "bridge_mesh_no_pipeline";
    case IndirectSkipReason::BridgeMeshNotMaterialized: return "bridge_mesh_not_materialized";
    case IndirectSkipReason::BridgeNoComputePipeline: return "bridge_no_compute_pipeline";
    case IndirectSkipReason::BridgeNoGraphicsPipeline: return "bridge_no_graphics_pipeline";
    case IndirectSkipReason::BridgeNoIndexBuffer: return "bridge_no_index_buffer";
    case IndirectSkipReason::BridgeConstantsEmitFailed: return "bridge_constants_emit_failed";
    case IndirectSkipReason::BridgeMeshPrepareFailed: return "bridge_mesh_prepare_failed";
    case IndirectSkipReason::BridgeRenderPrepareFailed: return "bridge_render_prepare_failed";
    case IndirectSkipReason::BridgeComputePrepareFailed: return "bridge_compute_prepare_failed";
    case IndirectSkipReason::BridgeRtSkipped: return "bridge_rt_skipped";
    case IndirectSkipReason::BridgeNullStorage: return "bridge_null_storage";
    case IndirectSkipReason::Count: break;
    }
    return "?";
}

namespace {

const char* kind_name(IndirectSkipKind k) {
    switch (k) {
    case IndirectSkipKind::None: return "none";
    case IndirectSkipKind::Draw: return "draw";
    case IndirectSkipKind::DrawIndexed: return "draw_indexed";
    case IndirectSkipKind::Dispatch: return "dispatch";
    case IndirectSkipKind::DispatchMesh: return "dispatch_mesh";
    case IndirectSkipKind::Count: break;
    }
    return "?";
}

void append_u64(std::string& o, const char* key, uint64_t v, bool comma = true) {
    char b[64];
    const int n = std::snprintf(b, sizeof b, "%s\"%s\":%" PRIu64, comma ? "," : "", key, v);
    if (n > 0) o.append(b, static_cast<size_t>(n));
}

void append_hex(std::string& o, const char* key, uint64_t v) {
    char b[64];
    const int n = std::snprintf(b, sizeof b, ",\"%s\":\"0x%016" PRIx64 "\"", key, v);
    if (n > 0) o.append(b, static_cast<size_t>(n));
}

}  // namespace

IndirectSkipTable& indirect_skip_table() {
    static IndirectSkipTable t;
    return t;
}

void IndirectSkipTable::record(const IndirectSkipSample& s) {
    const size_t r = std::min(static_cast<size_t>(s.reason), kIndirectSkipReasons - 1);
    std::lock_guard<std::mutex> lock(mu_);
    ++counts_[r];
    ++skipped_by_kind_[std::min(static_cast<size_t>(s.kind), skipped_by_kind_.size() - 1)];
    if (sampled_[r] < kSamplesPerReason) {
        ++sampled_[r];
        samples_.push_back(s);
    }
}

uint64_t IndirectSkipTable::count(IndirectSkipReason r) const {
    std::lock_guard<std::mutex> lock(mu_);
    return counts_[std::min(static_cast<size_t>(r), kIndirectSkipReasons - 1)];
}

uint64_t IndirectSkipTable::skipped() const {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t t = 0;
    for (uint64_t n : counts_) t += n;
    return t;
}

std::vector<IndirectSkipSample> IndirectSkipTable::samples() const {
    std::lock_guard<std::mutex> lock(mu_);
    return samples_;
}

void IndirectSkipTable::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    counts_ = {};
    skipped_by_kind_ = {};
    sampled_ = {};
    samples_.clear();
    for (auto& e : executed_) e.store(0, std::memory_order_relaxed);
    commands_.store(0, std::memory_order_relaxed);
    truncated_executions_.store(0, std::memory_order_relaxed);
    truncated_commands_.store(0, std::memory_order_relaxed);
}

std::string IndirectSkipTable::json() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string o;
    o.reserve(512 + samples_.size() * 256);
    uint64_t total = 0;
    for (uint64_t n : counts_) total += n;
    o.push_back('{');
    append_u64(o, "skipped", total, false);
    o.append(",\"executed\":{");
    for (size_t k = 1; k < executed_.size(); ++k) {
        append_u64(o, kind_name(static_cast<IndirectSkipKind>(k)), executed_[k].load(std::memory_order_relaxed),
                   k != 1);
    }
    o.push_back('}');
    append_u64(o, "commands", commands_.load(std::memory_order_relaxed));
    append_u64(o, "truncated_executions", truncated_executions_.load(std::memory_order_relaxed));
    append_u64(o, "truncated_commands", truncated_commands_.load(std::memory_order_relaxed));
    o.append(",\"oversize_dispatch\":");
    o.append(indirect_split::report_json());
    o.append(",\"skipped_by_kind\":{");
    for (size_t k = 0; k < skipped_by_kind_.size(); ++k) {
        append_u64(o, kind_name(static_cast<IndirectSkipKind>(k)), skipped_by_kind_[k], k != 0);
    }
    o.append("},\"reasons\":{");
    std::vector<size_t> order;
    for (size_t r = 0; r < kIndirectSkipReasons; ++r) {
        if (counts_[r] != 0) order.push_back(r);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return counts_[a] > counts_[b]; });
    for (size_t i = 0; i < order.size(); ++i) {
        append_u64(o, indirect_skip_reason_name(static_cast<IndirectSkipReason>(order[i])), counts_[order[i]], i != 0);
    }
    o.append("},\"samples\":[");
    for (size_t i = 0; i < samples_.size(); ++i) {
        const IndirectSkipSample& s = samples_[i];
        if (i != 0) o.push_back(',');
        o.append("{\"reason\":\"");
        o.append(indirect_skip_reason_name(s.reason));
        o.append("\",\"kind\":\"");
        o.append(kind_name(s.kind));
        o.push_back('"');
        append_u64(o, "sig_type", s.signature_type);
        append_u64(o, "sig_args", s.signature_args);
        append_u64(o, "stride", s.stride);
        append_u64(o, "constants", s.constants);
        append_u64(o, "args_buffer", s.args_buffer);
        append_u64(o, "args_offset", s.args_offset);
        append_u64(o, "count_buffer", s.count_buffer);
        append_u64(o, "count_offset", s.count_offset);
        append_u64(o, "max_count", s.max_count);
        append_hex(o, "args_ptr", s.args_pointer);
        append_hex(o, "count_ptr", s.count_pointer);
        append_hex(o, "pipeline", s.pipeline_hash);
        o.push_back('}');
    }
    o.append("]}");
    return o;
}

}  // namespace playgta6::gpu
