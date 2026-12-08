#pragma once

// Drops render passes that do nothing (#2419). The bridge opens a pass when a draw is prepared, and
// the draw can still be skipped (bind groups not applicable, storage redirects copied in first,
// ...), so the pass ends with no draw. A pass whose attachments are all loaded (no clear) and that
// draws nothing leaves its attachments as they were, but the worker still pays a WebGPU render pass
// for it (begin / end calls, attachment load / store on the GPU) and marks its attachments written.
//
// try_elide() is called where the bridge would emit the EndRenderPass: when the packets from the
// BeginRenderPass at `begin_offset` to the end of the encoder hold no draw and nothing else that needs
// the pass, the BeginRenderPass and the pass-scoped state packets in it become Nop packets of the same
// size (no byte moves, so offsets recorded for later patches stay valid), the resource packets
// (creates, writes, destroys) stay where they are, and the caller emits no EndRenderPass.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"

namespace playgta6::gpu::empty_pass_elision {

enum class PacketClass : uint8_t {
    Keep,       // valid outside a pass, left as it is
    PassState,  // only meaningful inside the pass: becomes a Nop
    Blocks,     // a draw or anything else: the pass stays
};

inline PacketClass classify(uint16_t opcode) noexcept {
    switch (static_cast<GpuOpcode>(opcode)) {
    case GpuOpcode::Nop:
    case GpuOpcode::CreateBuffer:
    case GpuOpcode::WriteBuffer:
    case GpuOpcode::CreateShaderModule:
    case GpuOpcode::CreateRenderPipeline:
    case GpuOpcode::DestroyResource:
    case GpuOpcode::CreateTexture:
    case GpuOpcode::CreateSampler:
    case GpuOpcode::CreateBindGroup:
    case GpuOpcode::CreateComputePipeline:
    case GpuOpcode::CreateBindGroupLayout:
    case GpuOpcode::CreatePipelineLayout:
    case GpuOpcode::CreateRenderPipeline2:
    case GpuOpcode::CreateComputePipeline2:
    case GpuOpcode::CreateBindGroup2:
    case GpuOpcode::CreateSampler2:
    case GpuOpcode::CreateTexture2:
        return PacketClass::Keep;
    case GpuOpcode::SetPipeline:
    case GpuOpcode::SetVertexBuffer:
    case GpuOpcode::SetBindGroup:
    case GpuOpcode::SetIndexBuffer:
    case GpuOpcode::SetViewport:
    case GpuOpcode::SetScissorRect:
    case GpuOpcode::SetBlendConstant:
    case GpuOpcode::SetStencilReference:
    case GpuOpcode::SetBindGroup2:
        return PacketClass::PassState;
    default:
        return PacketClass::Blocks;
    }
}

// True when the pass loads every attachment (a cleared one must stay, the clear is its effect).
inline bool loads_only(const GpuBeginRenderPassPayload& p) noexcept {
    const uint32_t n = p.color_count < kGpuMaxColorAttachments ? p.color_count : kGpuMaxColorAttachments;
    for (uint32_t i = 0; i < n; ++i) {
        if (p.color[i].texture_id != 0 && p.color[i].load_op == static_cast<uint8_t>(GpuLoadOp::Clear)) {
            return false;
        }
    }
    const GpuRenderPassDepthStencilAttachment& d = p.depth_stencil;
    return d.texture_id == 0 || (d.depth_load_op != static_cast<uint8_t>(GpuLoadOp::Clear) &&
                                 d.stencil_load_op != static_cast<uint8_t>(GpuLoadOp::Clear));
}

// Elides the pass begun at `begin_offset` (see above). False (nothing changed) when the packet there
// is not a whole BeginRenderPass, it clears, or a packet after it blocks.
inline bool try_elide(CommandEncoder& enc, size_t begin_offset) {
    const uint8_t* data = enc.data();
    const size_t size = enc.size();
    GpuPacketHeader h{};
    if (begin_offset > size || size - begin_offset < sizeof(h) + sizeof(GpuBeginRenderPassPayload)) {
        return false;
    }
    std::memcpy(&h, data + begin_offset, sizeof(h));
    if (h.opcode != static_cast<uint16_t>(GpuOpcode::BeginRenderPass) || h.payload_bytes != sizeof(GpuBeginRenderPassPayload)) {
        return false;
    }
    GpuBeginRenderPassPayload pass{};
    std::memcpy(&pass, data + begin_offset + sizeof(h), sizeof(pass));
    if (!loads_only(pass)) {
        return false;
    }
    const size_t first = begin_offset + sizeof(h) + sizeof(pass);
    for (size_t at = first; at < size;) {
        if (size - at < sizeof(h)) {
            return false;
        }
        std::memcpy(&h, data + at, sizeof(h));
        if (h.payload_bytes > size - at - sizeof(h) || classify(h.opcode) == PacketClass::Blocks) {
            return false;
        }
        at += sizeof(h) + h.payload_bytes;
    }
    const uint16_t nop = static_cast<uint16_t>(GpuOpcode::Nop);
    enc.patch(begin_offset + offsetof(GpuPacketHeader, opcode), &nop, sizeof(nop));
    for (size_t at = first; at < size;) {
        std::memcpy(&h, enc.data() + at, sizeof(h));
        if (classify(h.opcode) == PacketClass::PassState) {
            enc.patch(at + offsetof(GpuPacketHeader, opcode), &nop, sizeof(nop));
        }
        at += sizeof(h) + h.payload_bytes;
    }
    return true;
}

}  // namespace playgta6::gpu::empty_pass_elision
