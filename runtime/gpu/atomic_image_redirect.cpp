#include "gpu/atomic_image_redirect.h"

#include "gpu/state_bridge.h"

#include <algorithm>
#include <cstring>

namespace playgta6::gpu::atomic_image_redirect {

namespace {

using F = pso::WgpuTextureFormat;
using D = GpuTextureViewDimension;

enum class ScalarKind : uint8_t {
    Unsupported = 0,
    Uint,
    Sint,
    Float,
};

ScalarKind scalar_kind_for_format(uint8_t fmt) noexcept {
    switch (static_cast<F>(fmt)) {
        case F::R8Uint:
        case F::R16Uint:
        case F::R32Uint:
            return ScalarKind::Uint;
        case F::R8Sint:
        case F::R16Sint:
        case F::R32Sint:
            return ScalarKind::Sint;
        case F::R8Unorm:
        case F::R16Float:
        case F::R32Float:
            return ScalarKind::Float;
        default:
            return ScalarKind::Unsupported;
    }
}

bool is_core_r32_storage_format(uint8_t fmt) noexcept {
    const F f = static_cast<F>(fmt);
    return f == F::R32Uint || f == F::R32Sint || f == F::R32Float;
}

const char* wgsl_storage_format_name(uint8_t fmt) noexcept {
    switch (static_cast<F>(fmt)) {
        case F::R32Uint: return "r32uint";
        case F::R32Sint: return "r32sint";
        case F::R32Float: return "r32float";
        default: return "r32uint";
    }
}

GpuTextureSampleType sample_type_for_format(uint8_t fmt) noexcept {
    switch (scalar_kind_for_format(fmt)) {
        case ScalarKind::Uint: return GpuTextureSampleType::Uint;
        case ScalarKind::Sint: return GpuTextureSampleType::Sint;
        case ScalarKind::Float:
        case ScalarKind::Unsupported:
        default:
            return GpuTextureSampleType::UnfilterableFloat;
    }
}

uint32_t mip_extent(uint32_t base, uint32_t mip) noexcept {
    const uint32_t shifted = mip >= 31u ? 0u : (base >> mip);
    return shifted > 0u ? shifted : 1u;
}

uint64_t align_up16(uint64_t v) noexcept {
    return (v + 15ull) & ~15ull;
}

}  // namespace

Plan plan_redirect(const GpuBindGroupLayoutEntry& layout,
                   uint8_t own_format,
                   uint32_t width,
                   uint32_t height,
                   uint32_t depth_or_array_size,
                   uint32_t mip_levels,
                   uint32_t sample_count,
                   GpuTextureDimension tex_dim,
                   bool has_storage,
                   bool has_render_target,
                   const GpuTextureViewDesc& view) noexcept {
    Plan p{};
    if (layout.type != static_cast<uint8_t>(GpuBindingLayoutType::Buffer) ||
        layout.binding_type != static_cast<uint8_t>(GpuBufferBindingType::Storage) ||
        layout.view_dimension == 0) {
        return p;
    }
    const bool compute_only = (layout.visibility & ~GpuShaderStageBits::Compute) == 0;
    const bool render_only = (layout.visibility & GpuShaderStageBits::Compute) == 0;
    if (layout.visibility == 0 || (!compute_only && !render_only) || sample_count > 1u) {
        return p;
    }
    if (scalar_kind_for_format(own_format) == ScalarKind::Unsupported) {
        return p;
    }
    if (view.base_mip_level >= std::max(mip_levels, 1u)) {
        return p;
    }
    D dim = static_cast<D>(layout.view_dimension);
    if (dim == D::Cube || dim == D::CubeArray) {
        dim = D::Dim2DArray;
    }
    const bool volume = tex_dim == GpuTextureDimension::Dim3D;
    if (volume && dim != D::Dim3D) {
        return p;
    }
    if (!volume && dim != D::Dim2D && dim != D::Dim2DArray) {
        return p;
    }
    if (!volume && tex_dim != GpuTextureDimension::Dim2D) {
        return p;
    }
    const bool can_compute_out = has_storage && is_core_r32_storage_format(own_format);
    const bool can_render_out = !volume && has_render_target;
    if (!can_compute_out && !can_render_out) {
        return p;
    }
    const uint32_t mip = view.base_mip_level;
    const uint32_t layers = volume ? 1u : std::max(depth_or_array_size, 1u);
    const uint32_t base_layer = volume ? 0u : view.base_array_layer;
    if (base_layer >= layers) {
        return p;
    }
    const uint32_t avail = layers - base_layer;
    const uint32_t layer_count =
        dim == D::Dim2DArray ? (view.array_layer_count != 0 ? std::min(view.array_layer_count, avail) : avail) : 1u;
    if (layer_count == 0) {
        return p;
    }
    const uint32_t ex = mip_extent(width, mip);
    const uint32_t ey = mip_extent(height, mip);
    const uint32_t ez = volume ? mip_extent(depth_or_array_size, mip) : layer_count;
    const uint64_t xy = uint64_t{ex} * uint64_t{ey};
    if (xy == 0 || ez == 0 || xy > (kMaxBufferBytes - kHeaderBytes) / (4ull * ez)) {
        return p;
    }
    const uint64_t raw_bytes = kHeaderBytes + xy * uint64_t{ez} * 4ull;
    const uint64_t buf_bytes = std::max(align_up16(raw_bytes), kMinBufferBytes);
    if (buf_bytes > kMaxBufferBytes) {
        return p;
    }
    p.supported = true;
    p.render_copy_out = !can_compute_out;
    p.format = own_format;
    p.dimension = static_cast<uint8_t>(dim);
    p.mip = mip;
    p.base_layer = base_layer;
    p.layer_count = layer_count;
    p.extent[0] = ex;
    p.extent[1] = ey;
    p.extent[2] = ez;
    p.buffer_bytes = buf_bytes;
    return p;
}

uint64_t buffer_bytes_for_extent(const uint32_t extent[3]) noexcept {
    const uint64_t texels = uint64_t{extent[0]} * uint64_t{extent[1]} * uint64_t{extent[2]};
    const uint64_t raw_bytes = kHeaderBytes + texels * 4ull;
    return std::max(align_up16(raw_bytes), kMinBufferBytes);
}

std::string copy_in_wgsl(uint8_t format, uint8_t dimension) {
    const ScalarKind sk = scalar_kind_for_format(format);
    const char* scalar = sk == ScalarKind::Uint ? "u32" : (sk == ScalarKind::Sint ? "i32" : "f32");
    const D dim = static_cast<D>(dimension);
    const bool is_3d = dim == D::Dim3D;
    const bool is_arr = dim == D::Dim2DArray;
    const char* tex_ty = is_3d ? "texture_3d" : (is_arr ? "texture_2d_array" : "texture_2d");
    const char* wg_size = is_3d ? "4, 4, 4" : "8, 8, 1";
    const char* load_expr =
        is_3d ? "textureLoad(src_tex, vec3<u32>(gid.x, gid.y, gid.z), 0).x"
              : (is_arr ? "textureLoad(src_tex, vec2<u32>(gid.x, gid.y), gid.z, 0).x"
                        : "textureLoad(src_tex, vec2<u32>(gid.x, gid.y), 0).x");
    const char* cast_open = sk == ScalarKind::Uint ? "" : "bitcast<u32>(";
    const char* cast_close = sk == ScalarKind::Uint ? "" : ")";
    std::string s;
    s.reserve(768);
    s += "@group(0) @binding(0) var src_tex: ";
    s += tex_ty;
    s += "<";
    s += scalar;
    s += ">;\n@group(0) @binding(1) var<storage, read_write> dst_buf: array<u32>;\n";
    s += "@compute @workgroup_size(";
    s += wg_size;
    s += ")\nfn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n";
    s += "    let dims = textureDimensions(src_tex);\n";
    s += "    let w: u32 = dims.x;\n";
    s += "    let h: u32 = dims.y;\n";
    if (is_3d) {
        s += "    let d: u32 = dims.z;\n";
    } else if (is_arr) {
        s += "    let d: u32 = textureNumLayers(src_tex);\n";
    } else {
        s += "    let d: u32 = 1u;\n";
    }
    s += "    if (gid.x == 0u && gid.y == 0u && gid.z == 0u) {\n";
    s += "        dst_buf[0u] = w;\n        dst_buf[1u] = h;\n        dst_buf[2u] = d;\n        dst_buf[3u] = 0u;\n";
    s += "    }\n";
    s += "    if (gid.x >= w || gid.y >= h || gid.z >= d) { return; }\n";
    s += "    let idx: u32 = 4u + (gid.z * h + gid.y) * w + gid.x;\n";
    s += "    dst_buf[idx] = ";
    s += cast_open;
    s += load_expr;
    s += cast_close;
    s += ";\n}\n";
    return s;
}

std::string copy_out_wgsl(uint8_t format, uint8_t dimension) {
    const ScalarKind sk = scalar_kind_for_format(format);
    const char* fmt_name = wgsl_storage_format_name(format);
    const D dim = static_cast<D>(dimension);
    const bool is_3d = dim == D::Dim3D;
    const bool is_arr = dim == D::Dim2DArray;
    const char* tex_ty = is_3d ? "texture_storage_3d" : (is_arr ? "texture_storage_2d_array" : "texture_storage_2d");
    const char* wg_size = is_3d ? "4, 4, 4" : "8, 8, 1";
    const char* val_expr = sk == ScalarKind::Uint
                               ? "vec4<u32>(v, 0u, 0u, 0u)"
                               : (sk == ScalarKind::Sint ? "vec4<i32>(bitcast<i32>(v), 0, 0, 0)"
                                                         : "vec4<f32>(bitcast<f32>(v), 0.0, 0.0, 0.0)");
    std::string s;
    s.reserve(768);
    s += "@group(0) @binding(0) var<storage, read> src_buf: array<u32>;\n";
    s += "@group(0) @binding(1) var dst_tex: ";
    s += tex_ty;
    s += "<";
    s += fmt_name;
    s += ", write>;\n@compute @workgroup_size(";
    s += wg_size;
    s += ")\nfn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {\n";
    s += "    let dims = textureDimensions(dst_tex);\n";
    s += "    let w: u32 = dims.x;\n";
    s += "    let h: u32 = dims.y;\n";
    if (is_3d) {
        s += "    let d: u32 = dims.z;\n";
    } else if (is_arr) {
        s += "    let d: u32 = textureNumLayers(dst_tex);\n";
    } else {
        s += "    let d: u32 = 1u;\n";
    }
    s += "    if (gid.x >= w || gid.y >= h || gid.z >= d) { return; }\n";
    s += "    let idx: u32 = 4u + (gid.z * h + gid.y) * w + gid.x;\n";
    s += "    let v: u32 = src_buf[idx];\n";
    if (is_3d) {
        s += "    textureStore(dst_tex, vec3<u32>(gid.x, gid.y, gid.z), ";
    } else if (is_arr) {
        s += "    textureStore(dst_tex, vec2<u32>(gid.x, gid.y), gid.z, ";
    } else {
        s += "    textureStore(dst_tex, vec2<u32>(gid.x, gid.y), ";
    }
    s += val_expr;
    s += ");\n}\n";
    return s;
}

std::string render_out_wgsl(uint8_t format) {
    const ScalarKind sk = scalar_kind_for_format(format);
    const char* ret_ty = sk == ScalarKind::Uint ? "vec4<u32>" : (sk == ScalarKind::Sint ? "vec4<i32>" : "vec4<f32>");
    const char* ret_expr = sk == ScalarKind::Uint
                               ? "vec4<u32>(v, 0u, 0u, 0u)"
                               : (sk == ScalarKind::Sint ? "vec4<i32>(bitcast<i32>(v), 0, 0, 0)"
                                                         : "vec4<f32>(bitcast<f32>(v), 0.0, 0.0, 0.0)");
    std::string s;
    s.reserve(768);
    s += "@group(0) @binding(0) var<storage, read> src_buf: array<u32>;\n";
    s += "struct VsOut {\n";
    s += "    @builtin(position) pos: vec4<f32>,\n";
    s += "    @location(0) @interpolate(flat) slice: u32,\n";
    s += "};\n";
    s += "@vertex fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {\n";
    s += "    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n";
    s += "    return VsOut(vec4<f32>(p[vid], 0.0, 1.0), iid);\n";
    s += "}\n";
    s += "@fragment fn fs_main(in: VsOut) -> @location(0) ";
    s += ret_ty;
    s += " {\n";
    s += "    let w: u32 = src_buf[0u];\n";
    s += "    let h: u32 = src_buf[1u];\n";
    s += "    let d: u32 = src_buf[2u];\n";
    s += "    let x: u32 = u32(in.pos.x);\n";
    s += "    let y: u32 = u32(in.pos.y);\n";
    s += "    let z: u32 = in.slice;\n";
    s += "    var v: u32 = 0u;\n";
    s += "    if (x < w && y < h && z < d) {\n";
    s += "        let idx: u32 = 4u + (z * h + y) * w + x;\n";
    s += "        if (idx < arrayLength(&src_buf)) { v = src_buf[idx]; }\n";
    s += "    }\n";
    s += "    return ";
    s += ret_expr;
    s += ";\n}\n";
    return s;
}

void Cache::evict_buffers_locked(std::vector<uint32_t>* evicted_to_destroy) {
    while (buffers_.size() > kMaxShadowBuffers) {
        auto victim = buffers_.begin();
        for (auto it = buffers_.begin(); it != buffers_.end(); ++it) {
            if (it->second.stamp < victim->second.stamp) {
                victim = it;
            }
        }
        const uint32_t old_buf = victim->second.buffer_id;
        buffers_.erase(victim);
        if (evicted_to_destroy != nullptr && old_buf != 0) {
            evicted_to_destroy->push_back(old_buf);
        }
        for (auto git = groups_.begin(); git != groups_.end();) {
            if (git->first.a == old_buf || git->first.b == old_buf) {
                if (evicted_to_destroy != nullptr && git->second.group_id != 0) {
                    evicted_to_destroy->push_back(git->second.group_id);
                }
                git = groups_.erase(git);
            } else {
                ++git;
            }
        }
    }
}

void Cache::evict_groups_locked(std::vector<uint32_t>* evicted_to_destroy) {
    while (groups_.size() > kMaxConversionGroups) {
        auto victim = groups_.begin();
        for (auto it = groups_.begin(); it != groups_.end(); ++it) {
            if (it->second.stamp < victim->second.stamp) {
                victim = it;
            }
        }
        if (evicted_to_destroy != nullptr && victim->second.group_id != 0) {
            evicted_to_destroy->push_back(victim->second.group_id);
        }
        groups_.erase(victim);
    }
}

uint32_t Cache::acquire_buffer(uint32_t texture_id,
                               uint32_t mip,
                               uint32_t base_layer,
                               uint32_t layer_count,
                               uint64_t bytes,
                               const AllocateIdFn& alloc_id,
                               const EmitObjectFn& emit_obj,
                               std::vector<uint32_t>* evicted_to_destroy) {
    std::lock_guard lock(mutex_);
    const BufferKey key{texture_id, mip, base_layer, layer_count};
    auto it = buffers_.find(key);
    if (it != buffers_.end() && it->second.bytes >= bytes) {
        it->second.stamp = ++buffer_tick_;
        return it->second.buffer_id;
    }
    if (it != buffers_.end() && it->second.buffer_id != 0) {
        const uint32_t old_buf = it->second.buffer_id;
        if (evicted_to_destroy != nullptr) {
            evicted_to_destroy->push_back(old_buf);
        }
        for (auto git = groups_.begin(); git != groups_.end();) {
            if (git->first.a == old_buf || git->first.b == old_buf) {
                if (evicted_to_destroy != nullptr && git->second.group_id != 0) {
                    evicted_to_destroy->push_back(git->second.group_id);
                }
                git = groups_.erase(git);
            } else {
                ++git;
            }
        }
    }
    const uint32_t id = alloc_id();
    emit_obj(id, [id, bytes](CommandEncoder& dst) {
        GpuCreateBufferPayload p{};
        p.id = id;
        p.usage_flags = GpuBufferUsage::Storage | GpuBufferUsage::CopySrc | GpuBufferUsage::CopyDst;
        p.byte_size = bytes;
        dst.emit_packet(GpuOpcode::CreateBuffer, &p, sizeof(p));
    });
    buffers_[key] = BufferEntry{id, bytes, ++buffer_tick_};
    evict_buffers_locked(evicted_to_destroy);
    return id;
}

Pipeline Cache::copy_in_pipeline(uint8_t format,
                                 uint8_t dimension,
                                 const AllocateIdFn& alloc_id,
                                 const EmitObjectFn& emit_obj) {
    std::lock_guard lock(mutex_);
    const uint8_t sample_kind = static_cast<uint8_t>(sample_type_for_format(format));
    const uint32_t key = (uint32_t{sample_kind} << 8) | uint32_t{dimension};
    Pipeline& c = copy_in_pipelines_[key];
    if (c.pipeline != 0) {
        return c;
    }
    GpuBindGroupLayoutEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].visibility = GpuShaderStageBits::Compute;
    entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
    entries[0].binding_type = sample_kind;
    entries[0].view_dimension = dimension;
    entries[1].binding = 1;
    entries[1].visibility = GpuShaderStageBits::Compute;
    entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    entries[1].binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);
    c.group_layout = alloc_id();
    emit_obj(c.group_layout, [&](CommandEncoder& dst) {
        GpuCreateBindGroupLayoutPayload layout{};
        layout.id = c.group_layout;
        layout.entry_count = 2;
        dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
    });
    c.pipeline = alloc_id();
    emit_obj(c.pipeline, [&](CommandEncoder& dst) {
        const uint32_t module = alloc_id();
        dst.create_shader_module(module, GpuShaderStage::Compute, copy_in_wgsl(format, dimension));
        GpuCreatePipelineLayoutPayload pl{};
        pl.id = alloc_id();
        pl.bind_group_layout_count = 1;
        dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
        GpuCreateComputePipeline2Payload p{};
        p.id = c.pipeline;
        p.cs_module_id = module;
        p.pipeline_layout_id = pl.id;
        dst.emit_packet(GpuOpcode::CreateComputePipeline2, &p, sizeof(p));
    });
    return c;
}

Pipeline Cache::copy_out_pipeline(uint8_t format,
                                  uint8_t dimension,
                                  const AllocateIdFn& alloc_id,
                                  const EmitObjectFn& emit_obj) {
    std::lock_guard lock(mutex_);
    const uint32_t key = (uint32_t{format} << 8) | uint32_t{dimension};
    Pipeline& c = copy_out_pipelines_[key];
    if (c.pipeline != 0) {
        return c;
    }
    GpuBindGroupLayoutEntry entries[2] = {};
    entries[0].binding = 0;
    entries[0].visibility = GpuShaderStageBits::Compute;
    entries[0].type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    entries[0].binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
    entries[1].binding = 1;
    entries[1].visibility = GpuShaderStageBits::Compute;
    entries[1].type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
    entries[1].binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
    entries[1].view_dimension = dimension;
    entries[1].storage_format = format;
    c.group_layout = alloc_id();
    emit_obj(c.group_layout, [&](CommandEncoder& dst) {
        GpuCreateBindGroupLayoutPayload layout{};
        layout.id = c.group_layout;
        layout.entry_count = 2;
        dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), entries, sizeof(entries));
    });
    c.pipeline = alloc_id();
    emit_obj(c.pipeline, [&](CommandEncoder& dst) {
        const uint32_t module = alloc_id();
        dst.create_shader_module(module, GpuShaderStage::Compute, copy_out_wgsl(format, dimension));
        GpuCreatePipelineLayoutPayload pl{};
        pl.id = alloc_id();
        pl.bind_group_layout_count = 1;
        dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
        GpuCreateComputePipeline2Payload p{};
        p.id = c.pipeline;
        p.cs_module_id = module;
        p.pipeline_layout_id = pl.id;
        dst.emit_packet(GpuOpcode::CreateComputePipeline2, &p, sizeof(p));
    });
    return c;
}

Pipeline Cache::render_out_pipeline(uint8_t format,
                                    uint32_t features,
                                    const AllocateIdFn& alloc_id,
                                    const EmitObjectFn& emit_obj) {
    std::lock_guard lock(mutex_);
    Pipeline& c = render_out_pipelines_[format];
    if (c.pipeline != 0) {
        return c;
    }
    GpuBindGroupLayoutEntry entry{};
    entry.binding = 0;
    entry.visibility = GpuShaderStageBits::Fragment;
    entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
    entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
    c.group_layout = alloc_id();
    emit_obj(c.group_layout, [&](CommandEncoder& dst) {
        GpuCreateBindGroupLayoutPayload layout{};
        layout.id = c.group_layout;
        layout.entry_count = 1;
        dst.emit_packet(GpuOpcode::CreateBindGroupLayout, &layout, sizeof(layout), &entry, sizeof(entry));
    });
    c.pipeline = alloc_id();
    emit_obj(c.pipeline, [&](CommandEncoder& dst) {
        const std::string wgsl = render_out_wgsl(format);
        const uint32_t vs = alloc_id();
        const uint32_t fs = alloc_id();
        dst.create_shader_module(vs, GpuShaderStage::Vertex, wgsl);
        dst.create_shader_module(fs, GpuShaderStage::Fragment, wgsl);
        GpuCreatePipelineLayoutPayload pl{};
        pl.id = alloc_id();
        pl.bind_group_layout_count = 1;
        dst.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), &c.group_layout, sizeof(uint32_t));
        GpuCreateRenderPipeline2Payload p{};
        p.id = c.pipeline;
        p.vs_module_id = vs;
        p.fs_module_id = fs;
        p.pipeline_layout_id = pl.id;
        GpuRenderPipelineKey& k = p.key;
        k.ps_shader = 1;
        k.color_target_count = 1;
        k.color_targets[0].format = format;
        k.color_targets[0].write_mask = 0xFu;
        k.primitive.topology = static_cast<uint8_t>(GpuPrimitiveTopology::TriangleList);
        k.multisample.count = 1;
        k.multisample.mask = 0xFFFFFFFFu;
        bridge::sanitize_render_pipeline_key(&k, features);
        dst.emit_packet(GpuOpcode::CreateRenderPipeline2, &p, sizeof(p));
    });
    return c;
}

uint32_t Cache::copy_in_group(uint32_t layout,
                              uint8_t dimension,
                              uint32_t texture_id,
                              uint8_t format,
                              uint32_t buffer_id,
                              uint64_t buffer_bytes,
                              uint32_t mip,
                              uint32_t base_layer,
                              uint32_t layer_count,
                              const AllocateIdFn& alloc_id,
                              const EmitObjectFn& emit_obj,
                              std::vector<uint32_t>* evicted_to_destroy) {
    std::lock_guard lock(mutex_);
    const GroupKey key{layout, texture_id, buffer_id, mip, base_layer, layer_count, format, dimension};
    auto it = groups_.find(key);
    if (it != groups_.end()) {
        it->second.stamp = ++group_tick_;
        return it->second.group_id;
    }
    const uint32_t id = alloc_id();
    GpuBindGroupEntry2 e[2] = {};
    e[0].binding = 0;
    e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
    e[0].resource_id = texture_id;
    e[0].view.format = format;
    e[0].view.dimension = dimension;
    e[0].view.base_mip_level = static_cast<uint16_t>(mip);
    e[0].view.mip_level_count = 1;
    e[0].view.base_array_layer = base_layer;
    e[0].view.array_layer_count = layer_count;
    e[1].binding = 1;
    e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e[1].resource_id = buffer_id;
    e[1].offset = 0;
    e[1].size = buffer_bytes;
    emit_obj(id, [&](CommandEncoder& dst) {
        GpuCreateBindGroup2Payload g{};
        g.id = id;
        g.layout_id = layout;
        g.entry_count = 2;
        dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
    });
    groups_[key] = GroupEntry{id, ++group_tick_};
    evict_groups_locked(evicted_to_destroy);
    return id;
}

uint32_t Cache::copy_out_group(uint32_t layout,
                               uint8_t dimension,
                               uint32_t buffer_id,
                               uint64_t buffer_bytes,
                               uint32_t texture_id,
                               uint8_t format,
                               uint32_t mip,
                               uint32_t base_layer,
                               uint32_t layer_count,
                               const AllocateIdFn& alloc_id,
                               const EmitObjectFn& emit_obj,
                               std::vector<uint32_t>* evicted_to_destroy) {
    std::lock_guard lock(mutex_);
    const GroupKey key{layout, buffer_id, texture_id, mip, base_layer, layer_count, format, dimension};
    auto it = groups_.find(key);
    if (it != groups_.end()) {
        it->second.stamp = ++group_tick_;
        return it->second.group_id;
    }
    const uint32_t id = alloc_id();
    GpuBindGroupEntry2 e[2] = {};
    e[0].binding = 0;
    e[0].resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e[0].resource_id = buffer_id;
    e[0].offset = 0;
    e[0].size = buffer_bytes;
    e[1].binding = 1;
    e[1].resource_type = static_cast<uint32_t>(GpuBindResourceType::TextureView);
    e[1].resource_id = texture_id;
    e[1].view.format = format;
    e[1].view.dimension = dimension;
    e[1].view.base_mip_level = static_cast<uint16_t>(mip);
    e[1].view.mip_level_count = 1;
    e[1].view.base_array_layer = base_layer;
    e[1].view.array_layer_count = layer_count;
    emit_obj(id, [&](CommandEncoder& dst) {
        GpuCreateBindGroup2Payload g{};
        g.id = id;
        g.layout_id = layout;
        g.entry_count = 2;
        dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), e, sizeof(e));
    });
    groups_[key] = GroupEntry{id, ++group_tick_};
    evict_groups_locked(evicted_to_destroy);
    return id;
}

uint32_t Cache::render_out_group(uint32_t layout,
                                 uint32_t buffer_id,
                                 uint64_t buffer_bytes,
                                 const AllocateIdFn& alloc_id,
                                 const EmitObjectFn& emit_obj,
                                 std::vector<uint32_t>* evicted_to_destroy) {
    std::lock_guard lock(mutex_);
    const GroupKey key{layout, buffer_id, 0u, 0u, 0u, 1u, 0u, 0u};
    auto it = groups_.find(key);
    if (it != groups_.end()) {
        it->second.stamp = ++group_tick_;
        return it->second.group_id;
    }
    const uint32_t id = alloc_id();
    GpuBindGroupEntry2 e{};
    e.binding = 0;
    e.resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    e.resource_id = buffer_id;
    e.offset = 0;
    e.size = buffer_bytes;
    emit_obj(id, [&](CommandEncoder& dst) {
        GpuCreateBindGroup2Payload g{};
        g.id = id;
        g.layout_id = layout;
        g.entry_count = 1;
        dst.emit_packet(GpuOpcode::CreateBindGroup2, &g, sizeof(g), &e, sizeof(e));
    });
    groups_[key] = GroupEntry{id, ++group_tick_};
    evict_groups_locked(evicted_to_destroy);
    return id;
}

bool Cache::emit_conversion(CommandEncoder& encoder,
                            uint32_t texture_id,
                            uint32_t buffer_id,
                            uint8_t format,
                            uint8_t dimension,
                            uint32_t mip,
                            uint32_t base_layer,
                            uint32_t layer_count,
                            const uint32_t extent[3],
                            bool render_copy_out,
                            bool into_buffer,
                            uint32_t features,
                            const AllocateIdFn& alloc_id,
                            const EmitObjectFn& emit_obj,
                            const std::function<void(uint32_t)>& note_recorded,
                            std::vector<uint32_t>* evicted_to_destroy,
                            uint32_t* render_passes_added) {
    const uint64_t buf_bytes = buffer_bytes_for_extent(extent);
    if (!into_buffer && render_copy_out) {
        const Pipeline p = render_out_pipeline(format, features, alloc_id, emit_obj);
        const uint32_t group =
            render_out_group(p.group_layout, buffer_id, buf_bytes, alloc_id, emit_obj, evicted_to_destroy);
        for (uint32_t layer = base_layer; layer < base_layer + layer_count; ++layer) {
            GpuBeginRenderPassPayload pass{};
            pass.color_count = 1;
            GpuRenderPassColorAttachment& a = pass.color[0];
            a.texture_id = texture_id;
            a.load_op = static_cast<uint8_t>(GpuLoadOp::Load);
            a.store_op = static_cast<uint8_t>(GpuStoreOp::Store);
            a.view.format = format;
            a.view.dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            a.view.aspect = static_cast<uint8_t>(GpuTextureAspect::All);
            a.view.base_mip_level = static_cast<uint16_t>(mip);
            a.view.mip_level_count = 1;
            a.view.base_array_layer = layer;
            a.view.array_layer_count = 1;
            encoder.emit_packet(GpuOpcode::BeginRenderPass, &pass, sizeof(pass));
            if (render_passes_added != nullptr) {
                ++(*render_passes_added);
            }
            encoder.set_pipeline(p.pipeline);
            const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
            encoder.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
            if (note_recorded) {
                note_recorded(texture_id);
                note_recorded(buffer_id);
                note_recorded(group);
            }
            encoder.draw(3, 1, 0, layer - base_layer);
            encoder.emit_packet(GpuOpcode::EndRenderPass, nullptr, 0);
        }
        return true;
    }
    const Pipeline p = into_buffer ? copy_in_pipeline(format, dimension, alloc_id, emit_obj)
                                   : copy_out_pipeline(format, dimension, alloc_id, emit_obj);
    const uint32_t group =
        into_buffer ? copy_in_group(p.group_layout, dimension, texture_id, format, buffer_id, buf_bytes, mip,
                                    base_layer, layer_count, alloc_id, emit_obj, evicted_to_destroy)
                    : copy_out_group(p.group_layout, dimension, buffer_id, buf_bytes, texture_id, format, mip,
                                     base_layer, layer_count, alloc_id, emit_obj, evicted_to_destroy);
    encoder.set_compute_pipeline(p.pipeline);
    const GpuSetBindGroup2Payload set{0u, group, 0u, 0u};
    encoder.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
    if (note_recorded) {
        note_recorded(texture_id);
        note_recorded(buffer_id);
        note_recorded(group);
    }
    const bool volume = dimension == static_cast<uint8_t>(GpuTextureViewDimension::Dim3D);
    const uint32_t xy = volume ? 4u : 8u;
    encoder.dispatch_compute((extent[0] + xy - 1u) / xy, (extent[1] + xy - 1u) / xy,
                             volume ? (extent[2] + 3u) / 4u : extent[2]);
    return false;
}

void Cache::retire_textures(const std::unordered_set<uint32_t>& texture_ids,
                            std::vector<uint32_t>* retired_buffers,
                            std::vector<uint32_t>* to_defer) {
    if (texture_ids.empty()) {
        return;
    }
    std::lock_guard lock(mutex_);
    std::unordered_set<uint32_t> gone(texture_ids);
    for (auto it = buffers_.begin(); it != buffers_.end();) {
        if (texture_ids.count(it->first.texture_id) != 0) {
            const uint32_t buf_id = it->second.buffer_id;
            gone.insert(buf_id);
            if (retired_buffers != nullptr) {
                retired_buffers->push_back(buf_id);
            }
            if (to_defer != nullptr) {
                to_defer->push_back(buf_id);
            }
            it = buffers_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = groups_.begin(); it != groups_.end();) {
        if (gone.count(it->first.a) != 0 || gone.count(it->first.b) != 0) {
            if (to_defer != nullptr && it->second.group_id != 0) {
                to_defer->push_back(it->second.group_id);
            }
            it = groups_.erase(it);
        } else {
            ++it;
        }
    }
}

void Cache::reset() {
    std::lock_guard lock(mutex_);
    buffers_.clear();
    copy_in_pipelines_.clear();
    copy_out_pipelines_.clear();
    render_out_pipelines_.clear();
    groups_.clear();
    buffer_tick_ = 0;
    group_tick_ = 0;
}

}  // namespace playgta6::gpu::atomic_image_redirect

namespace playgta6::gpu::bridge {

uint32_t StateBridgeDevice::acquire_atomic_image_buffer(uint32_t texture_id,
                                                        const atomic_image_redirect::Plan& plan,
                                                        CommandEncoder& side) {
    std::vector<uint32_t> evicted;
    const uint32_t buf_id = atomic_image_cache_.acquire_buffer(
        texture_id, plan.mip, plan.base_layer, plan.layer_count, plan.buffer_bytes,
        [this]() { return allocate_id(); },
        [this, &side](uint32_t id, const std::function<void(CommandEncoder&)>& fn) {
            emit_device_object(id, side, fn);
        },
        &evicted);
    for (const uint32_t old_id : evicted) {
        defer_destroy_resource(old_id);
    }
    return buf_id;
}

bool CommandListBridge::try_atomic_image_redirect(size_t entry_index,
                                                  const GpuBindGroupLayoutEntry& layout,
                                                  uint32_t resource_id,
                                                  bool known,
                                                  const TextureInfo& info,
                                                  uint8_t own_format,
                                                  const GpuTextureViewDesc& view,
                                                  CommandEncoder& side,
                                                  GpuBindGroupEntry2* out) {
    out->resource_type = static_cast<uint32_t>(GpuBindResourceType::Buffer);
    out->resource_id = 0;
    out->offset = 0;
    out->size = 0;
    out->view = GpuTextureViewDesc{};
    if (resource_id == 0 || !known) {
        diagnostics_ |= BridgeDiag::UnknownTexture | BridgeDiag::NullBinding;
        return false;
    }
    const atomic_image_redirect::Plan plan = atomic_image_redirect::plan_redirect(
        layout, own_format, info.width, info.height, info.depth_or_array_size, info.mip_levels, info.sample_count,
        info.dimension, info.storage, info.render_target, view);
    if (!plan.supported) {
        diagnostics_ |= BridgeDiag::StorageViewNoUsage;
        ++stats_.storage_views_without_usage;
        return false;
    }
    const uint32_t buf_id = device_.acquire_atomic_image_buffer(resource_id, plan, side);
    out->resource_id = buf_id;
    out->offset = 0;
    out->size = plan.buffer_bytes;
    note_recorded_resource(buf_id);
    StorageRedirect r{};
    r.entry = entry_index;
    r.texture = resource_id;
    r.intermediate = buf_id;
    r.format = plan.format;
    r.storage_format = plan.format;
    r.dimension = plan.dimension;
    r.access = static_cast<uint8_t>(GpuStorageTextureAccess::ReadWrite);
    r.mip = plan.mip;
    r.base_layer = plan.base_layer;
    r.layer_count = plan.layer_count;
    r.extent[0] = plan.extent[0];
    r.extent[1] = plan.extent[1];
    r.extent[2] = plan.extent[2];
    r.render_copy_out = plan.render_copy_out;
    r.atomic_image = true;
    pending_redirects_.push_back(r);
    return true;
}

void CommandListBridge::emit_atomic_image_conversion(const StorageRedirect& r, bool into_buffer) {
    std::vector<uint32_t> evicted;
    uint32_t passes_added = 0;
    const bool did_render = device_.atomic_image_cache().emit_conversion(
        encoder_, r.texture, r.intermediate, r.format, r.dimension, r.mip, r.base_layer, r.layer_count, r.extent,
        r.render_copy_out, into_buffer, device_.options().features, [this]() { return device_.allocate_id(); },
        [this](uint32_t id, const std::function<void(CommandEncoder&)>& fn) {
            device_.emit_device_object(id, encoder_, fn);
        },
        [this](uint32_t id) { note_recorded_resource(id); }, &evicted, &passes_added);
    for (const uint32_t old_id : evicted) {
        device_.defer_destroy_resource(old_id);
    }
    stats_.render_passes += passes_added;
    ++stats_.storage_conversions;
    if (did_render) {
        invalidate_pass_bindings();
        compute_pass_valid_ = false;
        compute_pipeline_bound_ = 0;
        compute_groups_.clear();
    }
}

}  // namespace playgta6::gpu::bridge
