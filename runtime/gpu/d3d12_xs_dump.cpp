#include "gpu/d3d12_xs_dump.h"

#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <string_view>
#include <system_error>

#include "gpu/d3d12_guest_resources.h"
#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::d3d12_guest {

namespace {

inline constexpr char kHexChars[] = "0123456789abcdef";

void append_hex64(std::string& out, uint64_t v) {
    char b[18];
    b[0] = '0';
    b[1] = 'x';
    for (int i = 15; i >= 0; --i) {
        b[2 + i] = kHexChars[v & 0xFu];
        v >>= 4;
    }
    out.append(b, sizeof(b));
}

void append_u64(std::string& out, uint64_t v) {
    char b[24];
    char* p = b + sizeof(b);
    do {
        *--p = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    } while (v != 0);
    out.append(p, static_cast<size_t>((b + sizeof(b)) - p));
}

void append_i64(std::string& out, int64_t v) {
    if (v < 0) {
        out.push_back('-');
        append_u64(out, static_cast<uint64_t>(-(v + 1)) + 1u);
    } else {
        append_u64(out, static_cast<uint64_t>(v));
    }
}

void append_fnum(std::string& out, float v) {
    char b[32];
    const int n = std::snprintf(b, sizeof(b), "%.9g", static_cast<double>(v));
    if (n > 0) {
        out.append(b, static_cast<size_t>(n));
    }
}

void append_bool(std::string& out, bool v) {
    if (v) {
        out.append("true", 4);
    } else {
        out.append("false", 5);
    }
}

template <typename E>
void append_en(std::string& out, E v) {
    append_u64(out, static_cast<uint64_t>(v));
}

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char c : s) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (uc < 0x20u) {
            char b[6] = {'\\', 'u', '0', '0', kHexChars[(uc >> 4) & 0xFu], kHexChars[uc & 0xFu]};
            out.append(b, sizeof(b));
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
}

void append_json_hex64(std::string& out, uint64_t v) {
    out.push_back('"');
    append_hex64(out, v);
    out.push_back('"');
}

void append_json_digest(std::string& out, const std::array<uint8_t, 16>& d) {
    out.push_back('"');
    bool any_nonzero = false;
    for (uint8_t x : d) {
        if (x != 0) {
            any_nonzero = true;
            break;
        }
    }
    if (any_nonzero) {
        char b[32];
        for (size_t i = 0; i < 16; ++i) {
            b[i * 2] = kHexChars[(d[i] >> 4) & 0xFu];
            b[i * 2 + 1] = kHexChars[d[i] & 0xFu];
        }
        out.append(b, sizeof(b));
    }
    out.push_back('"');
}

void append_stage_ref_entry(std::string& out, const PipelineDump::DumpStageRef& st) {
    if (st.dxil_identity == 0 && st.native_identity == 0) {
        out.append("null", 4);
        return;
    }
    out.append("{\"dxil_identity\": ");
    if (st.dxil_identity != 0) {
        append_json_hex64(out, st.dxil_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.append(", \"hash_digest\": ");
    append_json_digest(out, st.hash_digest);
    out.append(", \"native_code_identity\": ");
    if (st.native_identity != 0) {
        append_json_hex64(out, st.native_code_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.append(", \"native_identity\": ");
    if (st.native_identity != 0) {
        append_json_hex64(out, st.native_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.push_back('}');
}

void append_stage_entry(std::string& out, uint64_t dxil, const std::array<uint8_t, 16>& digest,
                        const Device::NativeStageRecord& n) {
    if (dxil == 0) {
        out.append("null", 4);
        return;
    }
    PipelineDump::DumpStageRef ref{};
    ref.dxil_identity = dxil;
    ref.hash_digest = digest;
    ref.native_code_identity = n.code_identity;
    ref.native_identity = n.identity;
    append_stage_ref_entry(out, ref);
}

void append_compute_stage_entry(std::string& out, uint64_t dxil, const std::array<uint8_t, 16>& digest,
                                uint64_t native_code_identity, uint64_t native_identity,
                                uint64_t embedded_code_identity) {
    if (dxil == 0 && native_identity == 0) {
        out.append("null", 4);
        return;
    }
    out.append("{\"dxil_identity\": ");
    if (dxil != 0) {
        append_json_hex64(out, dxil);
    } else {
        out.append("\"\"", 2);
    }
    out.append(", \"hash_digest\": ");
    append_json_digest(out, digest);
    out.append(", \"native_code_identity\": ");
    if (native_identity != 0) {
        append_json_hex64(out, native_code_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.append(", \"native_identity\": ");
    if (native_identity != 0) {
        append_json_hex64(out, native_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.append(", \"embedded_code_identity\": ");
    if (embedded_code_identity != 0) {
        append_json_hex64(out, embedded_code_identity);
    } else {
        out.append("\"\"", 2);
    }
    out.push_back('}');
}

const char* range_type(d3d::DescriptorRangeType t) {
    switch (t) {
        case d3d::DescriptorRangeType::Srv:
            return "srv";
        case d3d::DescriptorRangeType::Uav:
            return "uav";
        case d3d::DescriptorRangeType::Cbv:
            return "cbv";
        default:
            return "sampler";
    }
}

const char* parameter_type(d3d::RootParameterType t) {
    switch (t) {
        case d3d::RootParameterType::DescriptorTable:
            return "table";
        case d3d::RootParameterType::Constants32Bit:
            return "constants";
        case d3d::RootParameterType::Cbv:
            return "cbv";
        case d3d::RootParameterType::Srv:
            return "srv";
        default:
            return "uav";
    }
}

std::string root_entry(int index, const d3d::RootSignatureDesc& d) {
    std::string s;
    s.reserve(128 + d.parameters.size() * 128);
    s.append("{\"index\": ");
    append_i64(s, index);
    s.append(", \"version\": \"1.");
    append_u64(s, static_cast<uint32_t>(d.version) - 1u);
    s.append("\", \"flags\": ");
    append_u64(s, d.flags);
    s.append(", \"static_samplers\": ");
    append_u64(s, d.static_samplers.size());
    s.append(", \"parameters\": [");
    for (size_t p = 0; p < d.parameters.size(); ++p) {
        const d3d::RootParameterDesc& r = d.parameters[p];
        if (p != 0) {
            s.append(", ", 2);
        }
        s.append("{\"type\": \"");
        s.append(parameter_type(r.parameter_type));
        s.append("\", \"visibility\": ");
        append_en(s, r.shader_visibility);
        s.append(", \"register\": ");
        append_u64(s, r.shader_register);
        s.append(", \"space\": ");
        append_u64(s, r.register_space);
        s.append(", \"num_32bit_values\": ");
        append_u64(s, r.num_32bit_values);
        s.append(", \"ranges\": [");
        for (size_t i = 0; i < r.ranges.size(); ++i) {
            const d3d::DescriptorRangeDesc& g = r.ranges[i];
            if (i != 0) {
                s.append(", ", 2);
            }
            s.append("{\"type\": \"");
            s.append(range_type(g.range_type));
            s.append("\", \"count\": ");
            if (g.num_descriptors == d3d::kUnboundedDescriptorCount) {
                s.append("-1", 2);
            } else {
                append_u64(s, g.num_descriptors);
            }
            s.append(", \"base_register\": ");
            append_u64(s, g.base_shader_register);
            s.append(", \"space\": ");
            append_u64(s, g.register_space);
            s.append(", \"offset\": ");
            append_u64(s, g.offset_in_descriptors_from_table_start);
            s.push_back('}');
        }
        s.append("]}", 2);
    }
    s.append("]}", 2);
    return s;
}

void append_op_entry(std::string& out, const pso::D3D12DepthStencilOpDesc& o) {
    out.push_back('[');
    append_en(out, o.StencilFailOp);
    out.append(", ", 2);
    append_en(out, o.StencilDepthFailOp);
    out.append(", ", 2);
    append_en(out, o.StencilPassOp);
    out.append(", ", 2);
    append_en(out, o.StencilFunc);
    out.push_back(']');
}

void append_graphics_state_tail(std::string& s, const pso::D3D12GraphicsPsoDesc& d, bool rect_list, int root) {
    s.append(", \"root_signature\": ");
    append_i64(s, root);
    s.append(", \"topology_type\": ");
    append_en(s, d.PrimitiveTopologyType);
    s.append(", \"rect_list\": ");
    append_bool(s, rect_list);
    s.append(", \"sample_mask\": ");
    append_u64(s, d.SampleMask);
    s.append(", \"sample_count\": ");
    append_u64(s, d.SampleDesc.Count);
    s.append(", \"rtv_formats\": [");
    for (uint32_t i = 0; i < d.NumRenderTargets && i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
        if (i != 0) {
            s.append(", ", 2);
        }
        append_en(s, d.RTVFormats[i]);
    }
    s.append("], \"dsv_format\": ");
    append_en(s, d.DSVFormat);
    s.append(", \"ib_strip_cut\": ");
    append_en(s, d.IBStripCutValue);
    s.append(", \"blend\": {\"alpha_to_coverage\": ");
    append_bool(s, d.BlendState.AlphaToCoverageEnable);
    s.append(", \"independent\": ");
    append_bool(s, d.BlendState.IndependentBlendEnable);
    s.append(", \"targets\": [");
    for (uint32_t i = 0; i < d.NumRenderTargets && i < pso::kD3D12SimultaneousRenderTargetCount; ++i) {
        const pso::D3D12RenderTargetBlendDesc& t = d.BlendState.RenderTarget[i];
        if (i != 0) {
            s.append(", ", 2);
        }
        s.append("{\"enable\": ");
        append_bool(s, t.BlendEnable);
        s.append(", \"logic_enable\": ");
        append_bool(s, t.LogicOpEnable);
        s.append(", \"src\": ");
        append_en(s, t.SrcBlend);
        s.append(", \"dst\": ");
        append_en(s, t.DestBlend);
        s.append(", \"op\": ");
        append_en(s, t.BlendOp);
        s.append(", \"src_alpha\": ");
        append_en(s, t.SrcBlendAlpha);
        s.append(", \"dst_alpha\": ");
        append_en(s, t.DestBlendAlpha);
        s.append(", \"op_alpha\": ");
        append_en(s, t.BlendOpAlpha);
        s.append(", \"logic_op\": ");
        append_en(s, t.LogicOp);
        s.append(", \"write_mask\": ");
        append_u64(s, t.RenderTargetWriteMask);
        s.push_back('}');
    }
    const pso::D3D12DepthStencilDesc& z = d.DepthStencilState;
    s.append("]}, \"depth_stencil\": {\"depth_enable\": ");
    append_bool(s, z.DepthEnable);
    s.append(", \"depth_write_mask\": ");
    append_en(s, z.DepthWriteMask);
    s.append(", \"depth_func\": ");
    append_en(s, z.DepthFunc);
    s.append(", \"stencil_enable\": ");
    append_bool(s, z.StencilEnable);
    s.append(", \"read_mask\": ");
    append_u64(s, z.StencilReadMask);
    s.append(", \"write_mask\": ");
    append_u64(s, z.StencilWriteMask);
    s.append(", \"front\": ");
    append_op_entry(s, z.FrontFace);
    s.append(", \"back\": ");
    append_op_entry(s, z.BackFace);
    s.append(", \"depth_bounds\": ");
    append_bool(s, z.DepthBoundsTestEnable);
    const pso::D3D12RasterizerDesc& r = d.RasterizerState;
    s.append("}, \"rasterizer\": {\"fill\": ");
    append_en(s, r.FillMode);
    s.append(", \"cull\": ");
    append_en(s, r.CullMode);
    s.append(", \"front_ccw\": ");
    append_bool(s, r.FrontCounterClockwise);
    s.append(", \"depth_bias\": ");
    append_i64(s, r.DepthBias);
    s.append(", \"depth_bias_clamp\": ");
    append_fnum(s, r.DepthBiasClamp);
    s.append(", \"slope_scaled_depth_bias\": ");
    append_fnum(s, r.SlopeScaledDepthBias);
    s.append(", \"depth_clip\": ");
    append_bool(s, r.DepthClipEnable);
    s.append(", \"multisample\": ");
    append_bool(s, r.MultisampleEnable);
    s.append(", \"antialiased_line\": ");
    append_bool(s, r.AntialiasedLineEnable);
    s.append(", \"forced_sample_count\": ");
    append_u64(s, r.ForcedSampleCount);
    s.append(", \"conservative\": ");
    append_en(s, r.ConservativeRaster);
    s.append("}, \"input_layout\": [");
    for (uint32_t i = 0; i < d.NumInputElements && d.pInputElementDescs != nullptr; ++i) {
        const pso::D3D12InputElementDesc& e = d.pInputElementDescs[i];
        if (i != 0) {
            s.append(", ", 2);
        }
        s.append("{\"semantic\": ");
        append_json_string(s, e.SemanticName != nullptr ? std::string_view(e.SemanticName) : std::string_view{});
        s.append(", \"index\": ");
        append_u64(s, e.SemanticIndex);
        s.append(", \"format\": ");
        append_en(s, e.Format);
        s.append(", \"slot\": ");
        append_u64(s, e.InputSlot);
        s.append(", \"offset\": ");
        append_u64(s, e.AlignedByteOffset);
        s.append(", \"per_instance\": ");
        append_bool(s, e.InputSlotClass == pso::D3D12InputClassification::PerInstanceData);
        s.append(", \"step_rate\": ");
        append_u64(s, e.InstanceDataStepRate);
        s.push_back('}');
    }
    s.push_back(']');
}

}  // namespace

PipelineDump::PipelineDump(std::string dir) : dir_(std::move(dir)) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(dir_) / "native", ec);
    std::filesystem::create_directories(std::filesystem::path(dir_) / "dxil", ec);
    ok_ = !ec;
}

bool PipelineDump::write_file(const std::string& path, const uint8_t* bytes, size_t size) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    const bool ok = size == 0 || std::fwrite(bytes, 1, size, f) == size;
    return std::fclose(f) == 0 && ok;
}

void PipelineDump::native_stage(uint64_t code_identity, uint64_t identity, bool pixel, bool layout_b,
                                const uint8_t* code, size_t code_size, const uint8_t* metadata, size_t metadata_size) {
    native_stage(code_identity, identity, pixel ? NativeStageKind::Pixel : NativeStageKind::Vertex, layout_b, code,
                 code_size, metadata, metadata_size);
}

void PipelineDump::native_stage(uint64_t code_identity, uint64_t identity, NativeStageKind stage, bool layout_b,
                                const uint8_t* code, size_t code_size, const uint8_t* metadata, size_t metadata_size) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!ok_ || !native_seen_.insert(identity).second) {
        return;
    }
    std::string code_hex;
    code_hex.reserve(18);
    append_hex64(code_hex, code_identity);

    std::string base;
    base.reserve(dir_.size() + 32);
    base.append(dir_);
    base.append("/native/");
    base.append(code_hex);

    std::string code_file;
    code_file.reserve(32);
    code_file.append("native/");
    code_file.append(code_hex);
    code_file.append(".bin");

    std::string meta_file;
    auto it = code_meta_.find(code_identity);
    if (it == code_meta_.end()) {
        meta_file.reserve(32);
        meta_file.append("native/");
        meta_file.append(code_hex);
        meta_file.append(".meta");
        write_file(base + ".bin", code, code_size);
        write_file(base + ".meta", metadata, metadata_size);
        code_meta_.emplace(code_identity, identity);
    } else {
        meta_file.reserve(52);
        meta_file.append("native/");
        meta_file.append(code_hex);
        meta_file.push_back('-');
        append_hex64(meta_file, identity);
        meta_file.append(".meta");
        write_file(dir_ + "/" + meta_file, metadata, metadata_size);
    }
    const char* stage_name = stage == NativeStageKind::Compute         ? "compute"
                             : stage == NativeStageKind::Mesh          ? "mesh"
                             : stage == NativeStageKind::Amplification ? "as"
                             : stage == NativeStageKind::Pixel         ? "pixel"
                                                                       : "vertex";
    std::string entry;
    entry.reserve(256);
    entry.append("{\"code_identity\": ");
    append_json_hex64(entry, code_identity);
    entry.append(", \"identity\": ");
    append_json_hex64(entry, identity);
    entry.append(", \"stage\": \"");
    entry.append(stage_name);
    entry.append("\", \"layout\": \"");
    entry.push_back(layout_b ? 'B' : 'A');
    entry.append("\", \"code_bytes\": ");
    append_u64(entry, code_size);
    entry.append(", \"metadata_bytes\": ");
    append_u64(entry, metadata_size);
    entry.append(", \"code_file\": ");
    append_json_string(entry, code_file);
    entry.append(", \"metadata_file\": ");
    append_json_string(entry, meta_file);
    entry.push_back('}');
    native_entries_.push_back(std::move(entry));
}

void PipelineDump::dxil(uint64_t identity, const std::array<uint8_t, 16>* hash_digest, int kind, const uint8_t* bytes,
                        size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!ok_ || identity == 0 || !dxil_seen_.insert(identity).second) {
        return;
    }
    std::string file;
    file.reserve(32);
    file.append("dxil/");
    append_hex64(file, identity);
    file.append(".dxbc");
    write_file(dir_ + "/" + file, bytes, size);
    std::string entry;
    entry.reserve(192);
    entry.append("{\"identity\": ");
    append_json_hex64(entry, identity);
    entry.append(", \"hash_digest\": ");
    if (hash_digest != nullptr) {
        append_json_digest(entry, *hash_digest);
    } else {
        entry.append("\"\"", 2);
    }
    entry.append(", \"kind\": ");
    append_i64(entry, kind);
    entry.append(", \"bytes\": ");
    append_u64(entry, size);
    entry.append(", \"file\": ");
    append_json_string(entry, file);
    entry.push_back('}');
    dxil_entries_.push_back(std::move(entry));
}

int PipelineDump::intern_root_signature_locked(const void* root_signature,
                                               const d3d::RootSignatureDesc* root_desc) {
    if (root_signature == nullptr || root_desc == nullptr) {
        return -1;
    }
    auto it = root_index_.find(root_signature);
    if (it != root_index_.end()) {
        return it->second;
    }
    const int root = static_cast<int>(root_entries_.size());
    root_index_.emplace(root_signature, root);
    root_entries_.push_back(root_entry(root, *root_desc));
    return root;
}

uint32_t PipelineDump::pipeline(const GraphicsPsoSource& src, const std::array<uint8_t, 16>& vs_digest,
                                const std::array<uint8_t, 16>& ps_digest, const void* root_signature,
                                const d3d::RootSignatureDesc* root_desc) {
    const pso::D3D12GraphicsPsoDesc& d = src.desc;
    std::lock_guard<std::mutex> lock(mutex_);
    const int root = intern_root_signature_locked(root_signature, root_desc);
    std::string s;
    s.reserve(1024 + d.NumInputElements * 112);
    s.append("\"vs\": ");
    append_stage_entry(s, d.vs, vs_digest, src.native_vs);
    s.append(", \"ps\": ");
    append_stage_entry(s, d.ps, ps_digest, src.native_ps);
    append_graphics_state_tail(s, d, src.rect_list, root);
    auto it = pipeline_index_.find(s);
    if (it != pipeline_index_.end()) {
        ++pipelines_[it->second].created;
        return it->second;
    }
    const uint32_t index = static_cast<uint32_t>(pipelines_.size());
    pipeline_index_.emplace(s, index);
    pipelines_.push_back(Pipeline{std::move(s), 1, 0});
    return index;
}

uint32_t PipelineDump::mesh_pipeline(const DumpStageRef& ms, const DumpStageRef& as, const DumpStageRef& ps,
                                     const pso::D3D12GraphicsPsoDesc& d, const void* root_signature,
                                     const d3d::RootSignatureDesc* root_desc) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int root = intern_root_signature_locked(root_signature, root_desc);
    std::string s;
    s.reserve(1024);
    s.append("\"ms\": ");
    append_stage_ref_entry(s, ms);
    if (as.dxil_identity != 0 || as.native_identity != 0) {
        s.append(", \"as\": ");
        append_stage_ref_entry(s, as);
    }
    s.append(", \"ps\": ");
    append_stage_ref_entry(s, ps);
    append_graphics_state_tail(s, d, /*rect_list=*/false, root);
    auto it = pipeline_index_.find(s);
    if (it != pipeline_index_.end()) {
        ++pipelines_[it->second].created;
        return it->second;
    }
    const uint32_t index = static_cast<uint32_t>(pipelines_.size());
    pipeline_index_.emplace(s, index);
    pipelines_.push_back(Pipeline{std::move(s), 1, 0});
    return index;
}

void PipelineDump::draw(uint32_t pipeline_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pipeline_index < pipelines_.size()) {
        ++pipelines_[pipeline_index].draws;
    }
}

uint32_t PipelineDump::compute_pipeline(uint64_t cs_identity, const std::array<uint8_t, 16>& cs_digest,
                                        uint64_t native_code_identity, uint64_t native_identity,
                                        uint64_t embedded_code_identity, const void* root_signature,
                                        const d3d::RootSignatureDesc* root_desc) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int root = intern_root_signature_locked(root_signature, root_desc);
    std::string s;
    s.reserve(256);
    s.append("\"cs\": ");
    append_compute_stage_entry(s, cs_identity, cs_digest, native_code_identity, native_identity,
                               embedded_code_identity);
    s.append(", \"root_signature\": ");
    append_i64(s, root);
    auto it = compute_pipeline_index_.find(s);
    if (it != compute_pipeline_index_.end()) {
        ++compute_pipelines_[it->second].created;
        return it->second;
    }
    const uint32_t index = static_cast<uint32_t>(compute_pipelines_.size());
    compute_pipeline_index_.emplace(s, index);
    compute_pipelines_.push_back(ComputePipeline{std::move(s), 1, 0});
    return index;
}

void PipelineDump::dispatch(uint32_t compute_pipeline_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (compute_pipeline_index < compute_pipelines_.size()) {
        ++compute_pipelines_[compute_pipeline_index].dispatches;
    }
}

void PipelineDump::write_manifest() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!ok_) {
        return;
    }
    size_t est = 256;
    for (const std::string& e : native_entries_) est += e.size() + 4;
    for (const std::string& e : dxil_entries_) est += e.size() + 4;
    for (const std::string& e : root_entries_) est += e.size() + 4;
    for (const Pipeline& p : pipelines_) est += p.body.size() + 80;
    for (const ComputePipeline& p : compute_pipelines_) est += p.body.size() + 80;

    std::string s;
    s.reserve(est);
    s.append("{\"schema\": \"playgta6-pipeline-dump\", \"schema_version\": 1,\n\"native_stages\": [");
    auto list = [&](const std::vector<std::string>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (i != 0) {
                s.append(",\n ", 3);
            } else {
                s.append("\n ", 2);
            }
            s.append(v[i]);
        }
    };
    list(native_entries_);
    s.append("],\n\"dxil\": [");
    list(dxil_entries_);
    s.append("],\n\"root_signatures\": [");
    list(root_entries_);
    s.append("],\n\"pipelines\": [");
    for (size_t i = 0; i < pipelines_.size(); ++i) {
        if (i != 0) {
            s.append(",\n ", 3);
        } else {
            s.append("\n ", 2);
        }
        s.append("{\"index\": ");
        append_u64(s, i);
        s.append(", \"created\": ");
        append_u64(s, pipelines_[i].created);
        s.append(", \"draws\": ");
        append_u64(s, pipelines_[i].draws);
        s.append(", ", 2);
        s.append(pipelines_[i].body);
        s.push_back('}');
    }
    s.append("],\n\"compute_pipelines\": [");
    for (size_t i = 0; i < compute_pipelines_.size(); ++i) {
        if (i != 0) {
            s.append(",\n ", 3);
        } else {
            s.append("\n ", 2);
        }
        s.append("{\"index\": ");
        append_u64(s, i);
        s.append(", \"created\": ");
        append_u64(s, compute_pipelines_[i].created);
        s.append(", \"dispatches\": ");
        append_u64(s, compute_pipelines_[i].dispatches);
        s.append(", ", 2);
        s.append(compute_pipelines_[i].body);
        s.push_back('}');
    }
    s.append("]}\n");
    const std::string tmp = dir_ + "/manifest.json.tmp";
    if (write_file(tmp, reinterpret_cast<const uint8_t*>(s.data()), s.size())) {
        std::error_code ec;
        std::filesystem::rename(tmp, dir_ + "/manifest.json", ec);
    }
}

}  // namespace playgta6::gpu::d3d12_guest
