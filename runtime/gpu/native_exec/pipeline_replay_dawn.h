// Native executor: the Dawn side of the pipeline descriptor replay (pipeline_replay_model.h). Captures a
// wgpu render / compute pipeline descriptor into a ReplayPipeline (shader modules and the pipeline layout
// resolved through lookups the executor keeps while recording) and rebuilds the exact descriptor from it.
// Anything the replay cannot describe (chained structs, pipeline constants, a module or layout the
// executor did not register) makes the capture fail: such a pipeline is simply not recorded.
#pragma once

#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <webgpu/webgpu_cpp.h>

#include "gpu/native_exec/pipeline_replay_model.h"

namespace playgta6::gpu::native_exec {

using ReplayModuleLookup = std::function<bool(WGPUShaderModule, uint64_t* key)>;
using ReplayLayoutLookup = std::function<bool(WGPUPipelineLayout, ReplayLayout* layout)>;

// False when an entry carries a chained struct.
inline bool capture_bgl_entries(const wgpu::BindGroupLayoutDescriptor& d, std::vector<ReplayBglEntry>* out) {
    if (d.nextInChain) return false;
    out->clear();
    out->reserve(d.entryCount);
    for (size_t i = 0; i < d.entryCount; ++i) {
        const wgpu::BindGroupLayoutEntry& w = d.entries[i];
        if (w.nextInChain || w.buffer.nextInChain || w.sampler.nextInChain || w.texture.nextInChain ||
            w.storageTexture.nextInChain)
            return false;
        ReplayBglEntry e;
        e.binding = w.binding;
        e.visibility = static_cast<uint64_t>(w.visibility);
        e.binding_array_size = w.bindingArraySize;
        e.buffer_type = static_cast<uint32_t>(w.buffer.type);
        e.buffer_dynamic = w.buffer.hasDynamicOffset ? 1 : 0;
        e.buffer_min_size = w.buffer.minBindingSize;
        e.sampler_type = static_cast<uint32_t>(w.sampler.type);
        e.texture_sample_type = static_cast<uint32_t>(w.texture.sampleType);
        e.texture_view_dimension = static_cast<uint32_t>(w.texture.viewDimension);
        e.texture_multisampled = w.texture.multisampled ? 1 : 0;
        e.storage_access = static_cast<uint32_t>(w.storageTexture.access);
        e.storage_format = static_cast<uint32_t>(w.storageTexture.format);
        e.storage_view_dimension = static_cast<uint32_t>(w.storageTexture.viewDimension);
        out->push_back(e);
    }
    return true;
}

inline std::vector<wgpu::BindGroupLayoutEntry> rebuild_bgl_entries(const std::vector<ReplayBglEntry>& entries) {
    std::vector<wgpu::BindGroupLayoutEntry> out(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const ReplayBglEntry& e = entries[i];
        wgpu::BindGroupLayoutEntry& w = out[i];
        w.binding = e.binding;
        w.visibility = static_cast<wgpu::ShaderStage>(e.visibility);
        w.bindingArraySize = e.binding_array_size;
        w.buffer.type = static_cast<wgpu::BufferBindingType>(e.buffer_type);
        w.buffer.hasDynamicOffset = e.buffer_dynamic != 0;
        w.buffer.minBindingSize = e.buffer_min_size;
        w.sampler.type = static_cast<wgpu::SamplerBindingType>(e.sampler_type);
        w.texture.sampleType = static_cast<wgpu::TextureSampleType>(e.texture_sample_type);
        w.texture.viewDimension = static_cast<wgpu::TextureViewDimension>(e.texture_view_dimension);
        w.texture.multisampled = e.texture_multisampled != 0;
        w.storageTexture.access = static_cast<wgpu::StorageTextureAccess>(e.storage_access);
        w.storageTexture.format = static_cast<wgpu::TextureFormat>(e.storage_format);
        w.storageTexture.viewDimension = static_cast<wgpu::TextureViewDimension>(e.storage_view_dimension);
    }
    return out;
}

namespace replay_dawn_detail {

inline bool capture_stage(const wgpu::ShaderModule& module, wgpu::StringView ep, size_t constants,
                          const ReplayModuleLookup& modules, ReplayStage* out) {
    if (constants != 0 || !module) return false;
    if (!modules(module.Get(), &out->module)) return false;
    out->null_entry = ep.data ? 0 : 1;
    out->entry = ep.data ? std::string(ep.data, ep.length == WGPU_STRLEN ? std::strlen(ep.data) : ep.length) : std::string();
    return true;
}

inline bool capture_layout(const wgpu::PipelineLayout& layout, const ReplayLayoutLookup& layouts, ReplayPipeline* out) {
    out->has_layout = layout ? 1 : 0;
    return !layout || layouts(layout.Get(), &out->layout);
}

}  // namespace replay_dawn_detail

inline bool capture_render_pipeline(const wgpu::RenderPipelineDescriptor& rd, const ReplayModuleLookup& modules,
                                    const ReplayLayoutLookup& layouts, ReplayPipeline* out) {
    using namespace replay_dawn_detail;
    ReplayPipeline p;
    p.kind = kReplayRender;
    if (rd.nextInChain || rd.vertex.nextInChain || rd.primitive.nextInChain || rd.multisample.nextInChain) return false;
    if (!capture_layout(rd.layout, layouts, &p)) return false;
    if (!capture_stage(rd.vertex.module, rd.vertex.entryPoint, rd.vertex.constantCount, modules, &p.stage)) return false;
    p.buffers.resize(rd.vertex.bufferCount);
    for (size_t i = 0; i < rd.vertex.bufferCount; ++i) {
        const wgpu::VertexBufferLayout& b = rd.vertex.buffers[i];
        if (b.nextInChain) return false;
        ReplayVertexBuffer& o = p.buffers[i];
        o.step_mode = static_cast<uint32_t>(b.stepMode);
        o.stride = b.arrayStride;
        o.attrs.resize(b.attributeCount);
        for (size_t a = 0; a < b.attributeCount; ++a) {
            o.attrs[a].format = static_cast<uint32_t>(b.attributes[a].format);
            o.attrs[a].offset = b.attributes[a].offset;
            o.attrs[a].location = b.attributes[a].shaderLocation;
        }
    }
    p.topology = static_cast<uint32_t>(rd.primitive.topology);
    p.strip_index_format = static_cast<uint32_t>(rd.primitive.stripIndexFormat);
    p.front_face = static_cast<uint32_t>(rd.primitive.frontFace);
    p.cull_mode = static_cast<uint32_t>(rd.primitive.cullMode);
    p.unclipped_depth = rd.primitive.unclippedDepth ? 1 : 0;
    if (const wgpu::DepthStencilState* ds = rd.depthStencil) {
        if (ds->nextInChain) return false;
        p.has_depth_stencil = 1;
        ReplayDepthStencil& d = p.depth_stencil;
        d.format = static_cast<uint32_t>(ds->format);
        d.depth_write = static_cast<uint32_t>(ds->depthWriteEnabled);
        d.depth_compare = static_cast<uint32_t>(ds->depthCompare);
        auto face = [](const wgpu::StencilFaceState& f, ReplayStencilFace* o) {
            o->compare = static_cast<uint32_t>(f.compare);
            o->fail = static_cast<uint32_t>(f.failOp);
            o->depth_fail = static_cast<uint32_t>(f.depthFailOp);
            o->pass = static_cast<uint32_t>(f.passOp);
        };
        face(ds->stencilFront, &d.front);
        face(ds->stencilBack, &d.back);
        d.read_mask = ds->stencilReadMask;
        d.write_mask = ds->stencilWriteMask;
        d.bias = ds->depthBias;
        std::memcpy(&d.slope_bits, &ds->depthBiasSlopeScale, 4);
        std::memcpy(&d.clamp_bits, &ds->depthBiasClamp, 4);
    }
    p.sample_count = rd.multisample.count;
    p.sample_mask = rd.multisample.mask;
    p.alpha_to_coverage = rd.multisample.alphaToCoverageEnabled ? 1 : 0;
    if (const wgpu::FragmentState* fs = rd.fragment) {
        if (fs->nextInChain) return false;
        p.has_fragment = 1;
        if (!capture_stage(fs->module, fs->entryPoint, fs->constantCount, modules, &p.fragment)) return false;
        p.targets.resize(fs->targetCount);
        for (size_t i = 0; i < fs->targetCount; ++i) {
            const wgpu::ColorTargetState& t = fs->targets[i];
            if (t.nextInChain) return false;
            ReplayTarget& o = p.targets[i];
            o.format = static_cast<uint32_t>(t.format);
            o.write_mask = static_cast<uint64_t>(t.writeMask);
            if (t.blend) {
                o.has_blend = 1;
                o.color = {static_cast<uint32_t>(t.blend->color.operation), static_cast<uint32_t>(t.blend->color.srcFactor),
                           static_cast<uint32_t>(t.blend->color.dstFactor)};
                o.alpha = {static_cast<uint32_t>(t.blend->alpha.operation), static_cast<uint32_t>(t.blend->alpha.srcFactor),
                           static_cast<uint32_t>(t.blend->alpha.dstFactor)};
            }
        }
    }
    *out = std::move(p);
    return true;
}

inline bool capture_compute_pipeline(const wgpu::ComputePipelineDescriptor& cd, const ReplayModuleLookup& modules,
                                     const ReplayLayoutLookup& layouts, ReplayPipeline* out) {
    using namespace replay_dawn_detail;
    ReplayPipeline p;
    p.kind = kReplayCompute;
    if (cd.nextInChain || cd.compute.nextInChain) return false;
    if (!capture_layout(cd.layout, layouts, &p)) return false;
    if (!capture_stage(cd.compute.module, cd.compute.entryPoint, cd.compute.constantCount, modules, &p.stage)) return false;
    *out = std::move(p);
    return true;
}

// A rebuilt descriptor with the storage it points into. Not movable: build in place, use, drop.
struct ReplayDescriptor {
    ReplayDescriptor() = default;
    ReplayDescriptor(const ReplayDescriptor&) = delete;
    ReplayDescriptor& operator=(const ReplayDescriptor&) = delete;

    wgpu::RenderPipelineDescriptor render{};
    wgpu::ComputePipelineDescriptor compute{};

    // `module_of` maps a module key to the created module; `layout` is the explicit layout (null = auto).
    // False when a module is missing.
    bool build(const ReplayPipeline& p, const std::function<wgpu::ShaderModule(uint64_t)>& module_of,
               wgpu::PipelineLayout layout) {
        stage_ep_ = p.stage.entry;
        const wgpu::ShaderModule sm = module_of(p.stage.module);
        if (!sm) return false;
        const wgpu::StringView ep = entry_view(p.stage, stage_ep_);
        if (p.kind == kReplayCompute) {
            compute.layout = layout;
            compute.compute.module = sm;
            compute.compute.entryPoint = ep;
            return true;
        }
        render.layout = layout;
        render.vertex.module = sm;
        render.vertex.entryPoint = ep;
        attrs_.resize(p.buffers.size());
        buffers_.resize(p.buffers.size());
        for (size_t i = 0; i < p.buffers.size(); ++i) {
            const ReplayVertexBuffer& b = p.buffers[i];
            attrs_[i].resize(b.attrs.size());
            for (size_t a = 0; a < b.attrs.size(); ++a) {
                attrs_[i][a].format = static_cast<wgpu::VertexFormat>(b.attrs[a].format);
                attrs_[i][a].offset = b.attrs[a].offset;
                attrs_[i][a].shaderLocation = b.attrs[a].location;
            }
            buffers_[i].stepMode = static_cast<wgpu::VertexStepMode>(b.step_mode);
            buffers_[i].arrayStride = b.stride;
            buffers_[i].attributeCount = attrs_[i].size();
            buffers_[i].attributes = attrs_[i].data();
        }
        render.vertex.bufferCount = buffers_.size();
        render.vertex.buffers = buffers_.data();
        render.primitive.topology = static_cast<wgpu::PrimitiveTopology>(p.topology);
        render.primitive.stripIndexFormat = static_cast<wgpu::IndexFormat>(p.strip_index_format);
        render.primitive.frontFace = static_cast<wgpu::FrontFace>(p.front_face);
        render.primitive.cullMode = static_cast<wgpu::CullMode>(p.cull_mode);
        render.primitive.unclippedDepth = p.unclipped_depth != 0;
        if (p.has_depth_stencil) {
            const ReplayDepthStencil& d = p.depth_stencil;
            ds_.format = static_cast<wgpu::TextureFormat>(d.format);
            ds_.depthWriteEnabled = static_cast<wgpu::OptionalBool>(d.depth_write);
            ds_.depthCompare = static_cast<wgpu::CompareFunction>(d.depth_compare);
            auto face = [](const ReplayStencilFace& f) {
                wgpu::StencilFaceState s{};
                s.compare = static_cast<wgpu::CompareFunction>(f.compare);
                s.failOp = static_cast<wgpu::StencilOperation>(f.fail);
                s.depthFailOp = static_cast<wgpu::StencilOperation>(f.depth_fail);
                s.passOp = static_cast<wgpu::StencilOperation>(f.pass);
                return s;
            };
            ds_.stencilFront = face(d.front);
            ds_.stencilBack = face(d.back);
            ds_.stencilReadMask = d.read_mask;
            ds_.stencilWriteMask = d.write_mask;
            ds_.depthBias = d.bias;
            std::memcpy(&ds_.depthBiasSlopeScale, &d.slope_bits, 4);
            std::memcpy(&ds_.depthBiasClamp, &d.clamp_bits, 4);
            render.depthStencil = &ds_;
        }
        render.multisample.count = p.sample_count;
        render.multisample.mask = p.sample_mask;
        render.multisample.alphaToCoverageEnabled = p.alpha_to_coverage != 0;
        if (p.has_fragment) {
            frag_ep_ = p.fragment.entry;
            fragment_.module = module_of(p.fragment.module);
            if (!fragment_.module) return false;
            fragment_.entryPoint = entry_view(p.fragment, frag_ep_);
            targets_.resize(p.targets.size());
            blends_.resize(p.targets.size());
            for (size_t i = 0; i < p.targets.size(); ++i) {
                const ReplayTarget& t = p.targets[i];
                targets_[i].format = static_cast<wgpu::TextureFormat>(t.format);
                targets_[i].writeMask = static_cast<wgpu::ColorWriteMask>(t.write_mask);
                if (t.has_blend) {
                    blends_[i].color = {static_cast<wgpu::BlendOperation>(t.color.op), static_cast<wgpu::BlendFactor>(t.color.src),
                                        static_cast<wgpu::BlendFactor>(t.color.dst)};
                    blends_[i].alpha = {static_cast<wgpu::BlendOperation>(t.alpha.op), static_cast<wgpu::BlendFactor>(t.alpha.src),
                                        static_cast<wgpu::BlendFactor>(t.alpha.dst)};
                    targets_[i].blend = &blends_[i];
                }
            }
            fragment_.targetCount = targets_.size();
            fragment_.targets = targets_.data();
            render.fragment = &fragment_;
        }
        return true;
    }

private:
    static wgpu::StringView entry_view(const ReplayStage& st, const std::string& s) {
        return st.null_entry ? wgpu::StringView{} : wgpu::StringView{s.data(), s.size()};
    }
    std::string stage_ep_, frag_ep_;
    std::vector<std::vector<wgpu::VertexAttribute>> attrs_;
    std::vector<wgpu::VertexBufferLayout> buffers_;
    wgpu::DepthStencilState ds_{};
    wgpu::FragmentState fragment_{};
    std::vector<wgpu::ColorTargetState> targets_;
    std::vector<wgpu::BlendState> blends_;
};

}  // namespace playgta6::gpu::native_exec
