#include "gpu/prewarm_pipeline_desc.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "gpu/dyn_index_join.h"
#include "gpu/ro_pack_direct.h"

namespace playgta6::gpu {

namespace {

constexpr uint32_t kMaxGroups = 16;
constexpr uint32_t kMaxBindingsPerGroup = 4096;
constexpr uint32_t kMaxAddressSources = 256;
constexpr uint32_t kLayoutFlagRtArena = 1u << 0;
constexpr uint32_t kLayoutFlagMesh = 1u << 1;
constexpr uint32_t kLayoutFlagRoPack = 1u << 2;
constexpr uint32_t kLayoutFlagStSpill = 1u << 3;
constexpr uint32_t kLayoutFlagDynHeap = 1u << 4;
constexpr uint32_t kLayoutFlagsV2V3 = kLayoutFlagRtArena | kLayoutFlagMesh;
constexpr uint32_t kLayoutFlagsV4 =
    kLayoutFlagsV2V3 | kLayoutFlagRoPack | kLayoutFlagStSpill | kLayoutFlagDynHeap;
constexpr uint8_t kMaxDynHeapExtraArenas = 3u;

constexpr uint8_t kBindExtAllowAnyRoBuf = 1u << 0;
constexpr uint8_t kBindExtRootLenPhase = 1u << 1;
constexpr uint8_t kBindExtRootConstDwordOffset = 1u << 2;
constexpr uint8_t kBindExtCbOuter = 1u << 3;
constexpr uint8_t kBindExtIndexChain = 1u << 4;
constexpr uint8_t kBindExtCubeArrayLut = 1u << 5;
constexpr uint8_t kBindExtSbufStrideTable = 1u << 6;
constexpr uint8_t kBindExtAll = kBindExtAllowAnyRoBuf | kBindExtRootLenPhase | kBindExtRootConstDwordOffset |
                                kBindExtCbOuter | kBindExtIndexChain | kBindExtCubeArrayLut | kBindExtSbufStrideTable;

static_assert(std::is_trivially_copyable_v<GpuBindGroupLayoutEntry>);
static_assert(std::is_trivially_copyable_v<d3d12_state::SamplerDesc>);

constexpr size_t kEncodedBindingBytes =
    sizeof(GpuBindGroupLayoutEntry) + 16 * sizeof(uint32_t) + 4 * sizeof(uint8_t) + sizeof(d3d12_state::SamplerDesc);
constexpr size_t kEncodedBindingCbIndexBytes = 3 * sizeof(uint32_t);
constexpr size_t kEncodedBindingV4BaseBytes = 2 * sizeof(uint8_t);
constexpr size_t kEncodedBindingCbOuterBytes = sizeof(uint8_t) + 9 * sizeof(uint32_t);

bool binding_needs_v4(const bridge::LayoutBinding& b) noexcept {
    const d3d12_state::ShaderBinding& j = b.join;
    return j.root_constants_dword_offset != 0 || j.allow_any_readonly_buffer || j.cb_outer_stride != 0 ||
           j.unresolved_reason != 0 || j.root_len_phase || j.cube_array_lut || j.sbuf_stride_table ||
           (j.index_chain != 0 && dyn_index::joined_chain(j.index_chain) != nullptr);
}

size_t binding_encoded_size(const bridge::LayoutBinding& b, uint32_t version) noexcept {
    size_t n = kEncodedBindingBytes;
    if (version >= kPrewarmDescVersionCbIndexOffset) {
        n += kEncodedBindingCbIndexBytes;
    }
    if (version >= kPrewarmDescVersionFullGroup3) {
        const d3d12_state::ShaderBinding& j = b.join;
        n += kEncodedBindingV4BaseBytes;
        if (j.root_constants_dword_offset != 0) n += sizeof(uint32_t);
        if (j.cb_outer_stride != 0) n += kEncodedBindingCbOuterBytes;
        if (j.index_chain != 0) {
            if (const dyn_index::JoinedChain* c = dyn_index::joined_chain(j.index_chain)) {
                n += 1 + 4 + 4 + c->program.insns.size() * 5 + 4 + c->sgprs.size() * 8 + 4 + c->cbvs.size() * 13;
            }
        }
    }
    return n;
}

class Writer {
public:
    explicit Writer(uint8_t* dst) noexcept : dst_(dst) {}
    void u8(uint32_t v) noexcept { dst_[pos_++] = static_cast<uint8_t>(v); }
    void u32(uint32_t v) noexcept {
        std::memcpy(dst_ + pos_, &v, sizeof(v));
        pos_ += sizeof(v);
    }
    void u64(uint64_t v) noexcept {
        std::memcpy(dst_ + pos_, &v, sizeof(v));
        pos_ += sizeof(v);
    }
    void raw(const void* p, size_t n) noexcept {
        std::memcpy(dst_ + pos_, p, n);
        pos_ += n;
    }
    size_t written() const noexcept { return pos_; }

private:
    uint8_t* dst_;
    size_t pos_ = 0;
};

class Reader {
public:
    Reader(const uint8_t* p, size_t n) noexcept : p_(p), n_(n) {}
    bool u8(uint32_t* v) noexcept {
        if (n_ - pos_ < 1) return false;
        *v = p_[pos_++];
        return true;
    }
    bool u32(uint32_t* v) noexcept {
        if (n_ - pos_ < 4) return false;
        std::memcpy(v, p_ + pos_, sizeof(*v));
        pos_ += 4;
        return true;
    }
    bool u64(uint64_t* v) noexcept {
        if (n_ - pos_ < 8) return false;
        std::memcpy(v, p_ + pos_, sizeof(*v));
        pos_ += 8;
        return true;
    }
    bool raw(void* p, size_t n) noexcept {
        if (n_ - pos_ < n) return false;
        std::memcpy(p, p_ + pos_, n);
        pos_ += n;
        return true;
    }
    size_t remaining() const noexcept { return n_ - pos_; }

private:
    const uint8_t* p_;
    size_t n_;
    size_t pos_ = 0;
};

void write_binding(Writer& w, const bridge::LayoutBinding& b, uint32_t version) {
    w.raw(&b.entry, sizeof(b.entry));
    const d3d12_state::ShaderBinding& j = b.join;
    w.u32(j.binding);
    w.u32(static_cast<uint32_t>(j.register_class));
    w.u32(j.shader_register);
    w.u32(j.register_space);
    w.u8(j.root_constants ? 1 : 0);
    w.u8(static_cast<uint32_t>(j.heap));
    w.u32(j.heap_index_parameter);
    w.u32(j.heap_index_dword);
    w.u32(j.heap_shift);
    w.u8(static_cast<uint32_t>(j.heap_index_source));
    w.u32(j.cb_table_slot);
    w.u32(j.cb_byte_offset);
    w.u32(j.cb_bit_offset);
    w.u32(j.cb_mask);
    w.u32(j.heap_stride);
    w.u32(j.array_size);
    w.u32(j.array_index);
    w.u32(j.table_parameter);
    w.u32(j.table_slot);
    w.u8(j.inline_sampler ? 1 : 0);
    w.raw(&j.sampler, sizeof(j.sampler));
    if (version >= kPrewarmDescVersionCbIndexOffset) {
        w.u32(j.cb_index_parameter);
        w.u32(j.cb_index_dword);
        w.u32(j.cb_index_stride);
    }
    if (version >= kPrewarmDescVersionFullGroup3) {
        const dyn_index::JoinedChain* chain = j.index_chain != 0 ? dyn_index::joined_chain(j.index_chain) : nullptr;
        uint8_t ext_flags = 0;
        if (j.allow_any_readonly_buffer) ext_flags |= kBindExtAllowAnyRoBuf;
        if (j.root_len_phase) ext_flags |= kBindExtRootLenPhase;
        if (j.root_constants_dword_offset != 0) ext_flags |= kBindExtRootConstDwordOffset;
        if (j.cb_outer_stride != 0) ext_flags |= kBindExtCbOuter;
        if (chain != nullptr) ext_flags |= kBindExtIndexChain;
        if (j.cube_array_lut) ext_flags |= kBindExtCubeArrayLut;
        if (j.sbuf_stride_table) ext_flags |= kBindExtSbufStrideTable;
        w.u8(ext_flags);
        w.u8(j.unresolved_reason);
        if (j.root_constants_dword_offset != 0) {
            w.u32(j.root_constants_dword_offset);
        }
        if (j.cb_outer_stride != 0) {
            w.u8(static_cast<uint32_t>(j.cb_outer_source));
            w.u32(j.cb_outer_parameter);
            w.u32(j.cb_outer_table_slot);
            w.u32(j.cb_outer_byte_offset);
            w.u32(j.cb_outer_bit_offset);
            w.u32(j.cb_outer_mask);
            w.u32(j.cb_outer_stride);
            w.u32(j.cb_outer_index_parameter);
            w.u32(j.cb_outer_index_dword);
            w.u32(j.cb_outer_index_stride);
        }
        if (chain != nullptr) {
            w.u8(chain->sampler_heap ? 1 : 0);
            w.u32(chain->program.cbv_refs);
            w.u32(static_cast<uint32_t>(chain->program.insns.size()));
            for (const dyn_index::Insn& insn : chain->program.insns) {
                w.u8(static_cast<uint32_t>(insn.op));
                w.u32(insn.arg);
            }
            w.u32(static_cast<uint32_t>(chain->sgprs.size()));
            for (const dyn_index::SgprRef& sgpr : chain->sgprs) {
                w.u32(sgpr.parameter);
                w.u32(sgpr.dword);
            }
            w.u32(static_cast<uint32_t>(chain->cbvs.size()));
            for (const dyn_index::CbvRef& cbv : chain->cbvs) {
                w.u8(static_cast<uint32_t>(cbv.source));
                w.u32(cbv.parameter);
                w.u32(cbv.table_slot);
                w.u32(cbv.byte_base);
            }
        }
    }
}

bool read_binding(Reader& r, bridge::LayoutBinding* b, uint32_t version) {
    namespace d3d = d3d12_state;
    d3d::ShaderBinding& j = b->join;
    uint32_t v = 0;
    if (!r.raw(&b->entry, sizeof(b->entry))) return false;
    if (!r.u32(&j.binding)) return false;
    if (!r.u32(&v)) return false;
    j.register_class = static_cast<d3d::DescriptorRangeType>(v);
    if (!r.u32(&j.shader_register) || !r.u32(&j.register_space)) return false;
    if (!r.u8(&v)) return false;
    j.root_constants = v != 0;
    if (!r.u8(&v)) return false;
    j.heap = static_cast<d3d::HeapAccess>(v);
    if (!r.u32(&j.heap_index_parameter) || !r.u32(&j.heap_index_dword) || !r.u32(&j.heap_shift)) return false;
    if (!r.u8(&v)) return false;
    j.heap_index_source = static_cast<d3d::HeapIndexSource>(v);
    if (!r.u32(&j.cb_table_slot) || !r.u32(&j.cb_byte_offset) || !r.u32(&j.cb_bit_offset) || !r.u32(&j.cb_mask) ||
        !r.u32(&j.heap_stride) || !r.u32(&j.array_size) || !r.u32(&j.array_index) || !r.u32(&j.table_parameter) ||
        !r.u32(&j.table_slot)) {
        return false;
    }
    if (!r.u8(&v)) return false;
    j.inline_sampler = v != 0;
    if (!r.raw(&j.sampler, sizeof(j.sampler))) return false;
    if (version >= kPrewarmDescVersionCbIndexOffset) {
        if (!r.u32(&j.cb_index_parameter) || !r.u32(&j.cb_index_dword) || !r.u32(&j.cb_index_stride)) {
            return false;
        }
    }
    if (version >= kPrewarmDescVersionFullGroup3) {
        uint32_t ext_flags = 0;
        uint32_t unresolved_reason = 0;
        if (!r.u8(&ext_flags) || (ext_flags & ~static_cast<uint32_t>(kBindExtAll)) != 0 ||
            !r.u8(&unresolved_reason)) {
            return false;
        }
        j.allow_any_readonly_buffer = (ext_flags & kBindExtAllowAnyRoBuf) != 0;
        j.root_len_phase = (ext_flags & kBindExtRootLenPhase) != 0;
        j.cube_array_lut = (ext_flags & kBindExtCubeArrayLut) != 0;
        j.sbuf_stride_table = (ext_flags & kBindExtSbufStrideTable) != 0;
        j.unresolved_reason = static_cast<uint8_t>(unresolved_reason);
        if ((ext_flags & kBindExtRootConstDwordOffset) != 0) {
            if (!r.u32(&j.root_constants_dword_offset) || j.root_constants_dword_offset == 0) return false;
        }
        if ((ext_flags & kBindExtCbOuter) != 0) {
            uint32_t src = 0;
            if (!r.u8(&src) || src > static_cast<uint32_t>(d3d::HeapIndexSource::Constant) ||
                !r.u32(&j.cb_outer_parameter) || !r.u32(&j.cb_outer_table_slot) ||
                !r.u32(&j.cb_outer_byte_offset) || !r.u32(&j.cb_outer_bit_offset) || !r.u32(&j.cb_outer_mask) ||
                !r.u32(&j.cb_outer_stride) || j.cb_outer_stride == 0 || !r.u32(&j.cb_outer_index_parameter) ||
                !r.u32(&j.cb_outer_index_dword) || !r.u32(&j.cb_outer_index_stride)) {
                return false;
            }
            j.cb_outer_source = static_cast<d3d::HeapIndexSource>(src);
        }
        if ((ext_flags & kBindExtIndexChain) != 0) {
            dyn_index::JoinedChain chain{};
            uint32_t sh = 0;
            uint32_t insn_count = 0;
            uint32_t sgpr_count = 0;
            uint32_t cbv_count = 0;
            if (!r.u8(&sh) || sh > 1u || !r.u32(&chain.program.cbv_refs) ||
                chain.program.cbv_refs > dyn_index::kMaxCbvRefs || !r.u32(&insn_count) ||
                insn_count > dyn_index::kMaxInsns || insn_count > r.remaining() / 5) {
                return false;
            }
            chain.sampler_heap = sh != 0;
            chain.program.insns.resize(insn_count);
            for (dyn_index::Insn& insn : chain.program.insns) {
                uint32_t op = 0;
                if (!r.u8(&op) || op >= static_cast<uint32_t>(dyn_index::Op::Count) || !r.u32(&insn.arg)) {
                    return false;
                }
                insn.op = static_cast<dyn_index::Op>(op);
            }
            if (!r.u32(&sgpr_count) || sgpr_count > dyn_index::kMaxInsns || sgpr_count > r.remaining() / 8) {
                return false;
            }
            chain.sgprs.resize(sgpr_count);
            for (dyn_index::SgprRef& sgpr : chain.sgprs) {
                if (!r.u32(&sgpr.parameter) || !r.u32(&sgpr.dword)) return false;
            }
            if (!r.u32(&cbv_count) || cbv_count > dyn_index::kMaxCbvRefs || cbv_count > r.remaining() / 13 ||
                chain.program.cbv_refs > cbv_count) {
                return false;
            }
            chain.cbvs.resize(cbv_count);
            for (dyn_index::CbvRef& cbv : chain.cbvs) {
                uint32_t src = 0;
                if (!r.u8(&src) || src > static_cast<uint32_t>(d3d::HeapIndexSource::Constant) ||
                    !r.u32(&cbv.parameter) || !r.u32(&cbv.table_slot) || !r.u32(&cbv.byte_base)) {
                    return false;
                }
                cbv.source = static_cast<d3d::HeapIndexSource>(src);
            }
            if (dyn_index::validate(chain.program) != dyn_index::ProgramError::None) return false;
            for (const dyn_index::Insn& insn : chain.program.insns) {
                if (insn.op == dyn_index::Op::Sgpr && insn.arg >= chain.sgprs.size()) return false;
                if (insn.op == dyn_index::Op::Cbv && insn.arg >= chain.cbvs.size()) return false;
            }
            j.index_chain = dyn_index::intern_joined_chain(chain);
            if (j.index_chain == 0) return false;
        }
    }
    return true;
}

}  // namespace

std::vector<uint8_t> encode_prewarm_pipeline_desc(const PrewarmPipelineDesc& d) {
    const size_t key_size = (d.kind == kPrewarmKindCompute) ? sizeof(d.compute) : sizeof(d.graphics);
    const bool has_v4_group3 = d.has_layout && (d.layout.ro_pack || d.layout.st_spill || d.layout.dyn_heap);
    const bool has_v2_group3 = d.has_layout && (d.layout.rt_arena || d.layout.mesh);
    bool has_cb_index_offset = false;
    bool has_v4_binding = false;
    if (d.has_layout) {
        auto scan = [&](const std::vector<bridge::LayoutBinding>& list) {
            for (const bridge::LayoutBinding& b : list) {
                if (b.join.cb_index_stride != 0) has_cb_index_offset = true;
                if (binding_needs_v4(b)) has_v4_binding = true;
            }
        };
        for (const bridge::GroupLayoutDesc& g : d.layout.groups) scan(g.bindings);
        if (d.layout.ro_pack) scan(d.layout.ro_pack_entries);
        if (d.layout.st_spill) scan(d.layout.st_spill_entries);
    }
    const uint32_t version = d.has_mesh_vs                      ? kPrewarmDescVersionMeshDraw
                             : (has_v4_group3 || has_v4_binding) ? kPrewarmDescVersionFullGroup3
                             : has_cb_index_offset               ? kPrewarmDescVersionCbIndexOffset
                             : has_v2_group3                     ? kPrewarmDescVersionRuntimeGroups
                                                                 : kPrewarmDescVersion;
    size_t total_bytes = 4 + 4 + 8 + 8 + 4 + key_size + 4;
    if (d.has_layout) {
        total_bytes += 8 + 4;
        for (const bridge::GroupLayoutDesc& g : d.layout.groups) {
            total_bytes += 8 + 4;
            for (const bridge::LayoutBinding& b : g.bindings) total_bytes += binding_encoded_size(b, version);
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            total_bytes += 4;
            if (d.layout.mesh) total_bytes += 4 + 4;
            if (d.layout.rt_arena) total_bytes += 4 + d.layout.rt_address_sources.size() * (4 + 4 + 4 + 8 + 1);
            if (version >= kPrewarmDescVersionFullGroup3) {
                if (d.layout.ro_pack) {
                    total_bytes += 4 + 4 + 4;
                    for (const bridge::LayoutBinding& b : d.layout.ro_pack_entries) {
                        total_bytes += binding_encoded_size(b, version);
                    }
                }
                if (d.layout.st_spill) {
                    total_bytes += 4 + 4;
                    for (const bridge::LayoutBinding& b : d.layout.st_spill_entries) {
                        total_bytes += binding_encoded_size(b, version);
                    }
                }
                if (d.layout.dyn_heap) total_bytes += 1;
            }
        }
    }
    if (version >= kPrewarmDescVersionMeshDraw) {
        total_bytes += 4 + 4 + 4 + 1;
        if (d.mesh_vs_has_remap) total_bytes += 1 + bridge::kMaxMeshAttributes;
    }
    std::vector<uint8_t> out(total_bytes);
    Writer w(out.data());
    w.u32(version);
    w.u32(d.kind);
    w.u64(d.pack_key0);
    w.u64(d.pack_key1);
    if (d.kind == kPrewarmKindCompute) {
        w.u32(sizeof(d.compute));
        w.raw(&d.compute, sizeof(d.compute));
    } else {
        w.u32(sizeof(d.graphics));
        w.raw(&d.graphics, sizeof(d.graphics));
    }
    w.u32(d.has_layout ? 1 : 0);
    if (d.has_layout) {
        w.u64(d.layout.content_id);
        w.u32(static_cast<uint32_t>(d.layout.groups.size()));
        for (const bridge::GroupLayoutDesc& g : d.layout.groups) {
            w.u64(g.content_id);
            w.u32(static_cast<uint32_t>(g.bindings.size()));
            for (const bridge::LayoutBinding& b : g.bindings) write_binding(w, b, version);
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            uint32_t flags = (d.layout.rt_arena ? kLayoutFlagRtArena : 0u) | (d.layout.mesh ? kLayoutFlagMesh : 0u);
            if (version >= kPrewarmDescVersionFullGroup3) {
                if (d.layout.ro_pack) flags |= kLayoutFlagRoPack;
                if (d.layout.st_spill) flags |= kLayoutFlagStSpill;
                if (d.layout.dyn_heap) flags |= kLayoutFlagDynHeap;
            }
            w.u32(flags);
            if (d.layout.mesh) {
                w.u32(d.layout.mesh_visibility);
                w.u32(d.layout.mesh_binding_type);
            }
            if (d.layout.rt_arena) {
                w.u32(static_cast<uint32_t>(d.layout.rt_address_sources.size()));
                for (const rt_residency::AddressSource& a : d.layout.rt_address_sources) {
                    w.u32(static_cast<uint32_t>(a.kind));
                    w.u32(a.index);
                    w.u32(a.dword);
                    w.u64(a.extent);
                    w.u8(a.bvh_root ? 1 : 0);
                }
            }
            if (version >= kPrewarmDescVersionFullGroup3) {
                if (d.layout.ro_pack) {
                    w.u32(d.layout.ro_pack_visibility);
                    w.u32(d.layout.ro_pack_direct);
                    w.u32(static_cast<uint32_t>(d.layout.ro_pack_entries.size()));
                    for (const bridge::LayoutBinding& b : d.layout.ro_pack_entries) write_binding(w, b, version);
                }
                if (d.layout.st_spill) {
                    w.u32(d.layout.st_spill_visibility);
                    w.u32(static_cast<uint32_t>(d.layout.st_spill_entries.size()));
                    for (const bridge::LayoutBinding& b : d.layout.st_spill_entries) write_binding(w, b, version);
                }
                if (d.layout.dyn_heap) {
                    const uint8_t extra =
                        std::max<uint8_t>(d.layout.dyn_heap_extra_arenas, d.layout.dyn_heap_arena1 ? 1u : 0u);
                    w.u8(extra);
                }
            }
        }
    }
    if (version >= kPrewarmDescVersionMeshDraw) {
        w.u32(d.mesh_vs_output.max_vertices);
        w.u32(d.mesh_vs_output.max_primitives);
        w.u32(d.mesh_vs_output.vertex_words);
        w.u8(d.mesh_vs_has_remap ? 1u : 0u);
        if (d.mesh_vs_has_remap) {
            w.u8(d.mesh_vs_remap.count);
            w.raw(d.mesh_vs_remap.slot.data(), d.mesh_vs_remap.slot.size());
        }
    }
    return out;
}

bool decode_prewarm_pipeline_desc(const uint8_t* data, size_t size, PrewarmPipelineDesc* out) {
    if (data == nullptr || out == nullptr) return false;
    Reader r(data, size);
    PrewarmPipelineDesc d;
    uint32_t version = 0;
    uint32_t key_bytes = 0;
    uint32_t has_layout = 0;
    if (!r.u32(&version) || (version != kPrewarmDescVersion && version != kPrewarmDescVersionRuntimeGroups &&
                             version != kPrewarmDescVersionCbIndexOffset &&
                             version != kPrewarmDescVersionFullGroup3 &&
                             version != kPrewarmDescVersionMeshDraw)) {
        return false;
    }
    if (!r.u32(&d.kind) || d.kind > kPrewarmKindCompute) return false;
    if (!r.u64(&d.pack_key0) || !r.u64(&d.pack_key1) || !r.u32(&key_bytes)) return false;
    if (d.kind == kPrewarmKindCompute) {
        if (key_bytes != sizeof(d.compute) || !r.raw(&d.compute, sizeof(d.compute))) return false;
    } else {
        if (key_bytes != sizeof(d.graphics) || !r.raw(&d.graphics, sizeof(d.graphics))) return false;
    }
    if (!r.u32(&has_layout) || has_layout > 1) return false;
    d.has_layout = has_layout != 0;
    if (d.has_layout) {
        uint32_t groups = 0;
        if (!r.u64(&d.layout.content_id) || !r.u32(&groups) || groups > kMaxGroups) return false;
        d.layout.groups.resize(groups);
        for (bridge::GroupLayoutDesc& g : d.layout.groups) {
            uint32_t bindings = 0;
            if (!r.u64(&g.content_id) || !r.u32(&bindings) || bindings > kMaxBindingsPerGroup) return false;
            // A binding takes well over 64 bytes: refuse a count the blob cannot hold.
            if (bindings > r.remaining() / 64) return false;
            g.bindings.resize(bindings);
            for (bridge::LayoutBinding& b : g.bindings) {
                if (!read_binding(r, &b, version)) return false;
            }
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            uint32_t flags = 0;
            const uint32_t allowed_flags =
                version >= kPrewarmDescVersionFullGroup3 ? kLayoutFlagsV4 : kLayoutFlagsV2V3;
            if (!r.u32(&flags) || (flags & ~allowed_flags) != 0 ||
                (version == kPrewarmDescVersionRuntimeGroups && flags == 0)) {
                return false;
            }
            d.layout.rt_arena = (flags & kLayoutFlagRtArena) != 0;
            d.layout.mesh = (flags & kLayoutFlagMesh) != 0;
            d.layout.ro_pack = (flags & kLayoutFlagRoPack) != 0;
            d.layout.st_spill = (flags & kLayoutFlagStSpill) != 0;
            d.layout.dyn_heap = (flags & kLayoutFlagDynHeap) != 0;
            if (d.layout.mesh) {
                uint32_t binding_type = 0;
                if (!r.u32(&d.layout.mesh_visibility) || !r.u32(&binding_type) || binding_type > 0xFFu) return false;
                d.layout.mesh_binding_type = static_cast<uint8_t>(binding_type);
            }
            if (d.layout.rt_arena) {
                uint32_t count = 0;
                if (!r.u32(&count) || count > kMaxAddressSources || count > r.remaining() / 21) return false;
                d.layout.rt_address_sources.resize(count);
                for (rt_residency::AddressSource& a : d.layout.rt_address_sources) {
                    uint32_t kind = 0;
                    uint32_t bvh = 0;
                    if (!r.u32(&kind) || kind > static_cast<uint32_t>(rt_residency::SourceKind::UserData) ||
                        !r.u32(&a.index) || !r.u32(&a.dword) || !r.u64(&a.extent) || !r.u8(&bvh)) {
                        return false;
                    }
                    a.kind = static_cast<rt_residency::SourceKind>(kind);
                    a.bvh_root = bvh != 0;
                }
            }
            if (version >= kPrewarmDescVersionFullGroup3) {
                if (d.layout.ro_pack) {
                    uint32_t count = 0;
                    if (!r.u32(&d.layout.ro_pack_visibility) || !r.u32(&d.layout.ro_pack_direct) ||
                        d.layout.ro_pack_direct > ro_pack_direct::kMaxDirect || !r.u32(&count) ||
                        count > kMaxBindingsPerGroup || count > r.remaining() / 64) {
                        return false;
                    }
                    d.layout.ro_pack_entries.resize(count);
                    for (bridge::LayoutBinding& b : d.layout.ro_pack_entries) {
                        if (!read_binding(r, &b, version)) return false;
                    }
                }
                if (d.layout.st_spill) {
                    uint32_t count = 0;
                    if (!r.u32(&d.layout.st_spill_visibility) || !r.u32(&count) || count > kMaxBindingsPerGroup ||
                        count > r.remaining() / 64) {
                        return false;
                    }
                    d.layout.st_spill_entries.resize(count);
                    for (bridge::LayoutBinding& b : d.layout.st_spill_entries) {
                        if (!read_binding(r, &b, version)) return false;
                    }
                }
                if (d.layout.dyn_heap) {
                    uint32_t extra = 0;
                    if (!r.u8(&extra) || extra > kMaxDynHeapExtraArenas) return false;
                    d.layout.dyn_heap_extra_arenas = static_cast<uint8_t>(extra);
                    d.layout.dyn_heap_arena1 = extra >= 1u;
                }
            }
        }
    } else if (version != kPrewarmDescVersion && version != kPrewarmDescVersionMeshDraw) {
        return false;  // versions 2, 3 and 4 only exist to carry layout extensions
    }
    if (version >= kPrewarmDescVersionMeshDraw) {
        if (d.kind != kPrewarmKindGraphics) return false;
        uint32_t has_remap = 0;
        if (!r.u32(&d.mesh_vs_output.max_vertices) || !r.u32(&d.mesh_vs_output.max_primitives) ||
            !r.u32(&d.mesh_vs_output.vertex_words) || !r.u8(&has_remap) || has_remap > 1u ||
            !bridge::valid_mesh_output_layout(d.mesh_vs_output)) {
            return false;
        }
        d.has_mesh_vs = true;
        d.mesh_vs_has_remap = has_remap != 0u;
        if (d.mesh_vs_has_remap) {
            uint32_t count = 0;
            if (!r.u8(&count) || count > bridge::kMaxMeshAttributes ||
                !r.raw(d.mesh_vs_remap.slot.data(), d.mesh_vs_remap.slot.size())) {
                return false;
            }
            d.mesh_vs_remap.count = static_cast<uint8_t>(count);
        }
    }
    if (r.remaining() != 0) return false;
    *out = std::move(d);
    return true;
}

}  // namespace playgta6::gpu
