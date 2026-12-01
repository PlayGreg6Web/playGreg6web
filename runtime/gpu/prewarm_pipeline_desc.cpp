#include "gpu/prewarm_pipeline_desc.h"

#include <cstring>
#include <type_traits>

namespace playgta6::gpu {

namespace {

constexpr uint32_t kMaxGroups = 16;
constexpr uint32_t kMaxBindingsPerGroup = 4096;
constexpr uint32_t kMaxAddressSources = 256;
constexpr uint32_t kLayoutFlagRtArena = 1;
constexpr uint32_t kLayoutFlagMesh = 2;

static_assert(std::is_trivially_copyable_v<GpuBindGroupLayoutEntry>);
static_assert(std::is_trivially_copyable_v<d3d12_state::SamplerDesc>);

constexpr size_t kEncodedBindingBytes =
    sizeof(GpuBindGroupLayoutEntry) + 16 * sizeof(uint32_t) + 4 * sizeof(uint8_t) + sizeof(d3d12_state::SamplerDesc);
constexpr size_t kEncodedBindingCbIndexBytes = 3 * sizeof(uint32_t);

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

void write_binding(Writer& w, const bridge::LayoutBinding& b, bool write_cb_index) {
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
    if (write_cb_index) {
        w.u32(j.cb_index_parameter);
        w.u32(j.cb_index_dword);
        w.u32(j.cb_index_stride);
    }
}

bool read_binding(Reader& r, bridge::LayoutBinding* b, bool read_cb_index) {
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
    if (read_cb_index) {
        if (!r.u32(&j.cb_index_parameter) || !r.u32(&j.cb_index_dword) || !r.u32(&j.cb_index_stride)) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::vector<uint8_t> encode_prewarm_pipeline_desc(const PrewarmPipelineDesc& d) {
    const size_t key_size = (d.kind == kPrewarmKindCompute) ? sizeof(d.compute) : sizeof(d.graphics);
    const bool runtime_groups = d.has_layout && (d.layout.rt_arena || d.layout.mesh);
    bool has_cb_index_offset = false;
    if (d.has_layout) {
        for (const bridge::GroupLayoutDesc& g : d.layout.groups) {
            for (const bridge::LayoutBinding& b : g.bindings) {
                if (b.join.cb_index_stride != 0) {
                    has_cb_index_offset = true;
                    break;
                }
            }
            if (has_cb_index_offset) break;
        }
    }
    const uint32_t version = has_cb_index_offset ? kPrewarmDescVersionCbIndexOffset
                             : runtime_groups    ? kPrewarmDescVersionRuntimeGroups
                                                 : kPrewarmDescVersion;
    const size_t binding_bytes = kEncodedBindingBytes + (has_cb_index_offset ? kEncodedBindingCbIndexBytes : 0);
    size_t total_bytes = 4 + 4 + 8 + 8 + 4 + key_size + 4;
    if (d.has_layout) {
        total_bytes += 8 + 4;
        for (const bridge::GroupLayoutDesc& g : d.layout.groups) {
            total_bytes += 8 + 4 + g.bindings.size() * binding_bytes;
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            total_bytes += 4;
            if (d.layout.mesh) total_bytes += 4 + 4;
            if (d.layout.rt_arena) total_bytes += 4 + d.layout.rt_address_sources.size() * (4 + 4 + 4 + 8 + 1);
        }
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
            for (const bridge::LayoutBinding& b : g.bindings) write_binding(w, b, has_cb_index_offset);
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            w.u32((d.layout.rt_arena ? kLayoutFlagRtArena : 0) | (d.layout.mesh ? kLayoutFlagMesh : 0));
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
                             version != kPrewarmDescVersionCbIndexOffset)) {
        return false;
    }
    const bool read_cb_index = version >= kPrewarmDescVersionCbIndexOffset;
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
                if (!read_binding(r, &b, read_cb_index)) return false;
            }
        }
        if (version >= kPrewarmDescVersionRuntimeGroups) {
            uint32_t flags = 0;
            if (!r.u32(&flags) || (flags & ~(kLayoutFlagRtArena | kLayoutFlagMesh)) != 0 ||
                (version == kPrewarmDescVersionRuntimeGroups && flags == 0)) {
                return false;
            }
            d.layout.rt_arena = (flags & kLayoutFlagRtArena) != 0;
            d.layout.mesh = (flags & kLayoutFlagMesh) != 0;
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
        }
    } else if (version != kPrewarmDescVersion) {
        return false;  // versions 2 and 3 only exist to carry layout extensions
    }
    if (r.remaining() != 0) return false;
    *out = std::move(d);
    return true;
}

}  // namespace playgta6::gpu
