#pragma once

// Stage reflection (G62, #651): what a translated (pack-resolved) stage reads, in terms both the
// translator and the D3D12 guest layer can compute, so the layer can build the WebGPU vertex
// state and pipeline layout the translated WGSL expects instead of numbering by convention.
//
// Per stage:
//   - vertex inputs: @location <- (vertex-buffer slot, byte offset in the vertex), with the fetch
//     format when the stage reads inside an input-layout element and the component type it expects;
//   - resource bindings: @group/@binding <- where the console stage loads the descriptor from: the
//     user-data SGPR holding a descriptor-table pointer plus the descriptor's byte offset in that
//     table, root constants or a root descriptor at a user-data SGPR, or a static sampler; plus
//     the binding's kind and minimum size.
//
// User data -> root parameter (console ABI, established from the stage metadata of every pipeline
// the title creates): root parameters occupy consecutive user-data SGPRs from s8 in graphics
// stages and from s4 in compute stages; a descriptor table takes one SGPR (32-bit pointer), root
// constants one per 32-bit value and a root descriptor two. When the root signature enables SM 6.6
// directly-indexed descriptor heaps (`CbvSrvUavHeapDirectlyIndexed` = 0x400 and/or
// `SamplerHeapDirectlyIndexed` = 0x800), the console appends implicit 1-SGPR heap base pointers
// immediately after the explicit root parameters: `s_res = base + total_root_dwords` (when 0x400),
// then `s_smp = base + total_root_dwords + (has_res ? 1 : 0)` (when 0x800). CBV_SRV_UAV table and
// resource-heap descriptors are 32-byte slots (`slot = table_byte_offset / 32`); sampler table and
// sampler-heap descriptors are 16-byte slots (`slot = table_byte_offset / 16`), matching
// `descriptor_handle_increment_size` and GFX10 S# size.
// Slots are numbered as D3D12 numbers them (ranges appended in order unless they give an explicit
// offset).
//
// Source: a sidecar `<pack>.reflect.json` next to the shader pack, keyed by the pack key (stage
// identity): {"schema": "playgta6-stage-reflection", "version": 1, "stages": {"0x<key>": {
//   "stage": "vertex" | "fragment" | "compute",
//   "rect_list_expanded": true (optional, vertex stages only; 6-vertex procedural RECTLIST expansion),
//   "vertex_inputs": [{"location", "vb_slot", "byte_offset", "components", "component_type":
//                      "f32" | "u32" | "i32", "fetch_format": "<WebGPU vertex format>" (optional),
//                      "positional": true (optional, FSSM s_swappc_b64 positional IA element join)}],
//   "bindings": [{"group", "binding", "kind": "uniform" | "storage" | "read_only_storage" | "texture" |
//                 "storage_texture" | "sampler" | "comparison_sampler", "view_dimension" ("2d" ...),
//                 "sample_type" ("float" | "unfilterable_float" | "depth" | "sint" | "uint"),
//                 "multisampled", "min_binding_size_bytes",
//                 "source": {"user_sgpr", "table_byte_offset"} | {"user_sgpr", "root_constants": true} |
//                           {"user_sgpr", "root_descriptor": true} | {"static_sampler": <index>} |
//                           {"sampler_heap" | "resource_heap": {"base_user_sgpr", "stride",
//                                                               "index": {"user_sgpr", "shift"}}} |
//                           {"inline_sampler": {"sdwords": [d0, d1, d2, d3]}} |
//                           {"cbv_indexed_resource_heap" | "cbv_indexed_sampler_heap": {
//                               "cbv": {"user_sgpr", "root_descriptor": true} | {"user_sgpr", "table_byte_offset"} |
//                                      {"user_sgpr", "root_constants": true},
//                               "byte_offset", "shift", "bit_offset" (0), "mask" (0xffffffff), "stride" (opt.),
//                               "index_offset" (opt.): {"user_sgpr", "stride" (1 | positive multiple of 4)} |
//                               "cbv_index_offset" (opt., mutually exclusive with index_offset, max depth 1): {
//                                   "cbv": <as above>, "byte_offset", "bit_offset" (0), "mask" (0xffffffff),
//                                   "stride" (1 | positive multiple of 4),
//                                   "index_offset" (opt.): {"user_sgpr", "stride"}}}} |
//                           {"lane_indexed_resource_heap" | "lane_indexed_sampler_heap": {
//                               "max_count", "shift", "stride" (opt.),
//                               "window_base" (opt.): {"cbv": <as above>, "byte_offset", "bit_offset" (0),
//                                                      "mask" (0xffffffff),
//                                                      "index_offset" (opt.) | "cbv_index_offset" (opt.)}}} |
//                           {"unresolved": true | "<reason>"} (version >= 3)}]}}}
// An unresolved source (G62, #482; version >= 3): the translator reflected the binding but could
// not trace where the stage loads its descriptor from (mostly SM 6.6 bindless textures whose heap
// index is a constant-buffer dword at an offset computed from a root constant, which the CB-indexed
// source cannot express yet). The stage still joins: such a binding is bound as the worker's
// default for its kind (an unresolved register, like a sampler without a static sampler), counted
// in JoinStats::unresolved_bindings, instead of the whole stage falling back to conventions.
// Writable kinds (storage, storage_texture) cannot be unresolved: their writes would be lost.
// A lane-indexed heap source (G62, #482; SM 6.6 ResourceDescriptorHeap[NonUniformResourceIndex(i)]:
// a VGPR index, v_readfirstlane_b32 waterfall loops): each lane picks its own descriptor, so the
// stage reads a window of "max_count" consecutive heap descriptors as a WGSL
// binding_array<T, max_count>. Element k of the window is the descriptor at byte offset
// (window_base + k) << shift of the bound heap; window_base is the CB dword read like a CB-indexed
// source ((dword >> bit_offset) & mask), 0 without "window_base". The stage subtracts the same base
// from its lane index and bounds-checks against max_count. Such a binding joins as a binding array
// (GpuBindGroupLayoutEntry::binding_array_size = max_count; the bridge binds heap descriptors
// window_base + 0 .. max_count - 1, see d3d::ShaderBinding::array_size) when the consumer binds
// binding arrays (JoinOptions::binding_arrays, from bridge::BridgeOptions::binding_arrays; off by
// default). Otherwise it degrades to a single scalar heap binding at window_base + 0 (or constant
// slot 0 without window_base, binding_array_size = 0) and is counted in JoinStats::lane_indexed_bindings.
// A CB-indexed heap source (G62, #482; SM 6.6 ResourceDescriptorHeap[cb.index]): the index is the
// 32-bit dword at "byte_offset" of a constant buffer: the root CBV, the CBV in a table slot or the
// root constants of the root parameter whose user data starts at "cbv"."user_sgpr". The descriptor
// is the one at byte offset ((dword >> bit_offset) & mask) << shift of the bound heap, read at
// draw time; an index that cannot be read or falls outside the heap binds null (counted).
// An inline sampler (#482): the stage builds the sampler from constants in its code; "sdwords" are
// the four GFX10 S# dwords, decoded at the join (bridge::decode_sampler_words) and bound as that
// sampler. Words that do not decode as a sampler fail the join.
// A heap source (S34; SM 6.6 SamplerDescriptorHeap[i] / ResourceDescriptorHeap[i] under the root-
// signature flags SAMPLER_HEAP_DIRECTLY_INDEXED / CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED): the index is
// a root constant (the user SGPR inside a constants parameter); the descriptor is the one at byte
// offset (index << shift) of the bound heap, chosen at draw time.
// A root-descriptor source over a descriptor table (G62, #482): the translator reports
// "root_descriptor" when the stage builds a buffer from the user-data SGPR pair itself, but the
// root parameter that starts at that SGPR may be a descriptor table (one SGPR, a 32-bit pointer).
// Such a binding joins as the table's descriptor at "table_byte_offset" when the sidecar gives it
// next to "root_descriptor": true (version >= 2, kStageReflectionVersionRootTableOffset), else as
// the table's first descriptor (slot 0). Counted in JoinStats::root_descriptor_tables.
// Stages without an entry keep the layer's conventions (layout_from_root_signature, input element i
// -> @location(i)).

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/descriptor_heap.h"
#include "gpu/pso_cache.h"
#include "gpu/shader_pack_index.h"
#include "gpu/state_bridge.h"

namespace playgta6::gpu {

namespace d3d = playgta6::gpu::d3d12_state;

// Single-pointer thin vector for compact stage reflection storage (#2419, #663):
//   - Empty vectors occupy only sizeof(void*) (8 bytes on 64-bit) with zero heap allocations.
//   - Non-empty vectors store an inline 8-byte {size, capacity} header directly ahead of the
//     element buffer, and `assign_exact` allocates capacity == size (0% growth slack).
template <typename T>
class CompactVector {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>,
                  "CompactVector requires trivially copyable and destructible element types");

    struct Header {
        uint32_t size;
        uint32_t capacity;
    };

    static constexpr size_t kAllocAlign = alignof(T) > alignof(Header) ? alignof(T) : alignof(Header);
    static constexpr size_t kDataOffset = (sizeof(Header) + alignof(T) - 1u) & ~(alignof(T) - 1u);

    static std::byte* alloc_raw(uint32_t cap) {
        if (cap == 0) {
            return nullptr;
        }
        const size_t max_elems = (static_cast<size_t>(-1) - kDataOffset) / sizeof(T);
        if (static_cast<size_t>(cap) > max_elems) {
            throw std::bad_alloc();
        }
        const size_t bytes = kDataOffset + static_cast<size_t>(cap) * sizeof(T);
        void* p = nullptr;
        if constexpr (kAllocAlign > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            p = ::operator new(bytes, std::align_val_t{kAllocAlign});
        } else {
            p = ::operator new(bytes);
        }
        auto* raw = static_cast<std::byte*>(p);
        ::new (raw) Header{0u, cap};
        return raw;
    }

    static void free_raw(std::byte* raw) noexcept {
        if (raw == nullptr) {
            return;
        }
        if constexpr (kAllocAlign > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            ::operator delete(raw, std::align_val_t{kAllocAlign});
        } else {
            ::operator delete(raw);
        }
    }

    Header* header() noexcept { return reinterpret_cast<Header*>(raw_); }
    const Header* header() const noexcept { return reinterpret_cast<const Header*>(raw_); }

public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    CompactVector() noexcept = default;
    ~CompactVector() noexcept { free_raw(raw_); }

    CompactVector(const CompactVector& other) {
        if (!other.empty()) {
            assign_exact(other.data(), other.size());
        }
    }

    CompactVector(CompactVector&& other) noexcept : raw_(other.raw_) { other.raw_ = nullptr; }

    CompactVector(std::initializer_list<T> init) {
        if (init.size() != 0) {
            assign_exact(init.begin(), init.size());
        }
    }

    CompactVector& operator=(const CompactVector& other) {
        if (this == &other) {
            return *this;
        }
        assign_exact(other.data(), other.size());
        return *this;
    }

    CompactVector& operator=(CompactVector&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        free_raw(raw_);
        raw_ = other.raw_;
        other.raw_ = nullptr;
        return *this;
    }

    CompactVector& operator=(std::initializer_list<T> init) {
        assign_exact(init.begin(), init.size());
        return *this;
    }

    size_t size() const noexcept { return raw_ != nullptr ? static_cast<size_t>(header()->size) : 0u; }
    size_t capacity() const noexcept { return raw_ != nullptr ? static_cast<size_t>(header()->capacity) : 0u; }
    bool empty() const noexcept { return size() == 0; }

    T* data() noexcept { return raw_ != nullptr ? reinterpret_cast<T*>(raw_ + kDataOffset) : nullptr; }
    const T* data() const noexcept {
        return raw_ != nullptr ? reinterpret_cast<const T*>(raw_ + kDataOffset) : nullptr;
    }

    T* begin() noexcept { return data(); }
    const T* begin() const noexcept { return data(); }
    const T* cbegin() const noexcept { return data(); }
    T* end() noexcept { return data() + size(); }
    const T* end() const noexcept { return data() + size(); }
    const T* cend() const noexcept { return data() + size(); }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }

    T& at(size_t i) {
        if (i >= size()) {
            throw std::out_of_range("CompactVector::at");
        }
        return data()[i];
    }
    const T& at(size_t i) const {
        if (i >= size()) {
            throw std::out_of_range("CompactVector::at");
        }
        return data()[i];
    }

    T& front() noexcept { return data()[0]; }
    const T& front() const noexcept { return data()[0]; }
    T& back() noexcept { return data()[size() - 1u]; }
    const T& back() const noexcept { return data()[size() - 1u]; }

    void clear() noexcept {
        if (raw_ != nullptr) {
            header()->size = 0;
        }
    }

    void clear_and_free() noexcept {
        free_raw(raw_);
        raw_ = nullptr;
    }

    void reserve(size_t new_cap) {
        if (new_cap <= capacity()) {
            return;
        }
        if (new_cap > UINT32_MAX) {
            throw std::bad_alloc();
        }
        reallocate(static_cast<uint32_t>(new_cap));
    }

    void shrink_to_fit() {
        const size_t n = size();
        if (n == 0) {
            clear_and_free();
            return;
        }
        if (capacity() > n) {
            reallocate(static_cast<uint32_t>(n));
        }
    }

    void assign_exact(const T* src, size_t n) {
        if (n == 0) {
            clear_and_free();
            return;
        }
        if (n > UINT32_MAX) {
            throw std::bad_alloc();
        }
        // Allocate new buffer first so self-aliasing ranges remain valid during copy.
        std::byte* next = alloc_raw(static_cast<uint32_t>(n));
        reinterpret_cast<Header*>(next)->size = static_cast<uint32_t>(n);
        std::memcpy(next + kDataOffset, src, n * sizeof(T));
        free_raw(raw_);
        raw_ = next;
    }

    void push_back(const T& v) {
        const size_t n = size();
        if (n == capacity()) {
            T copy = v;  // guard against self-aliasing (vec.push_back(vec[0]))
            grow_for_one(n);
            data()[n] = copy;
        } else {
            data()[n] = v;
        }
        header()->size = static_cast<uint32_t>(n + 1u);
    }

    void push_back(T&& v) {
        const size_t n = size();
        if (n == capacity()) {
            T copy = std::move(v);
            grow_for_one(n);
            data()[n] = std::move(copy);
        } else {
            data()[n] = std::move(v);
        }
        header()->size = static_cast<uint32_t>(n + 1u);
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        T val(std::forward<Args>(args)...);
        push_back(std::move(val));
        return back();
    }

    void pop_back() noexcept {
        if (raw_ != nullptr && header()->size > 0) {
            --header()->size;
        }
    }

    iterator erase(const_iterator pos) noexcept {
        if (raw_ == nullptr || pos < begin() || pos >= end()) {
            return end();
        }
        const size_t idx = static_cast<size_t>(pos - begin());
        const size_t n = size();
        T* p = data();
        if (idx + 1u < n) {
            std::memmove(p + idx, p + idx + 1u, (n - idx - 1u) * sizeof(T));
        }
        header()->size = static_cast<uint32_t>(n - 1u);
        return p + idx;
    }

    iterator erase(const_iterator first, const_iterator last) noexcept {
        if (raw_ == nullptr || first >= last || first < begin() || last > end()) {
            return begin() + (first >= begin() && first <= end() ? static_cast<size_t>(first - begin()) : size());
        }
        const size_t idx = static_cast<size_t>(first - begin());
        const size_t count = static_cast<size_t>(last - first);
        const size_t n = size();
        T* p = data();
        if (idx + count < n) {
            std::memmove(p + idx, p + idx + count, (n - idx - count) * sizeof(T));
        }
        header()->size = static_cast<uint32_t>(n - count);
        return p + idx;
    }

    void resize(size_t new_size) {
        if (new_size == 0) {
            clear();
            return;
        }
        if (new_size > UINT32_MAX) {
            throw std::bad_alloc();
        }
        const size_t old_size = size();
        if (new_size > capacity()) {
            reallocate(static_cast<uint32_t>(new_size));
        }
        if (new_size > old_size) {
            T* p = data();
            for (size_t i = old_size; i < new_size; ++i) {
                p[i] = T{};
            }
        }
        header()->size = static_cast<uint32_t>(new_size);
    }

    void swap(CompactVector& other) noexcept { std::swap(raw_, other.raw_); }

    size_t heap_bytes() const noexcept {
        return raw_ != nullptr ? (kDataOffset + capacity() * sizeof(T)) : 0u;
    }

private:
    void reallocate(uint32_t new_cap) {
        const size_t n = size();
        std::byte* next = alloc_raw(new_cap);
        if (n != 0) {
            reinterpret_cast<Header*>(next)->size = static_cast<uint32_t>(n);
            std::memcpy(next + kDataOffset, data(), n * sizeof(T));
        }
        free_raw(raw_);
        raw_ = next;
    }

    void grow_for_one(size_t current_size) {
        const size_t cap = capacity();
        size_t next = cap == 0 ? 4u : (cap < 16u ? cap * 2u : cap + (cap >> 1));
        if (next <= current_size) {
            next = current_size + 1u;
        }
        if (next > UINT32_MAX) {
            next = UINT32_MAX;
            if (next <= current_size) {
                throw std::bad_alloc();
            }
        }
        reallocate(static_cast<uint32_t>(next));
    }

    std::byte* raw_ = nullptr;
};

enum class ReflectedComponentType : uint8_t { F32 = 0, U32 = 1, I32 = 2 };

struct ReflectedVertexInput {
    uint16_t location = 0;
    uint16_t vb_slot = 0;
    uint32_t byte_offset = 0;
    uint8_t components = 4;
    ReflectedComponentType component_type = ReflectedComponentType::F32;
    pso::WgpuVertexFormat fetch_format = pso::WgpuVertexFormat::Undefined;  // Undefined: not given
    // When true (unlinked Xbox Series FSSM s_swappc_b64 fetch shader), join positionally against
    // D3D12_INPUT_ELEMENT_DESC[location] using that element's actual slot, offset, and format.
    bool positional = false;
};
static_assert(sizeof(ReflectedVertexInput) == 12, "ReflectedVertexInput must stay compact (12 bytes)");

enum class ReflectedBindingKind : uint8_t {
    Uniform = 0,
    Storage,
    ReadOnlyStorage,
    Texture,
    StorageTexture,
    Sampler,
    ComparisonSampler,
};

enum class ReflectedSource : uint8_t {
    Table = 0,
    RootConstants,
    RootDescriptor,
    StaticSampler,
    SamplerHeap,
    ResourceHeap,
    InlineSampler,  // the stage builds the S# from constants in its code (sampler_words)
    CbvIndexedSamplerHeap,   // heap index read from a constant buffer (cb_*), G62
    CbvIndexedResourceHeap,
    LaneIndexedSamplerHeap,  // per-lane index into a window of the heap (lane_*), G62
    LaneIndexedResourceHeap,
    Unresolved,  // origin not traced by the translator: bound as the default (version >= 3), G62
};

// Sanitized per-binding unresolved-reason categories emitted by `shaders/` (PR #2565, #663) in v3
// sidecar `"source": {"unresolved": "<reason>"}` entries, plus `Unspecified` (legacy `"unresolved":
// true`) and `Other` (any other non-empty reason string).
enum class UnresolvedReasonKind : uint8_t {
    Unspecified = 0,                       // legacy "unresolved": true (or programmatic default)
    UnwrittenSgpr = 1,                     // "unwritten_sgpr"
    UnknownOrigin = 2,                     // "unknown_origin"
    SystemOrUnmappedSgpr = 3,              // "system_or_unmapped_sgpr"
    UnsupportedSaluOp = 4,                 // "unsupported_salu_op"
    VgprSpillUntracked = 5,                // "vgpr_spill_untracked"
    DynamicOffsetUnbounded = 6,            // "dynamic_offset_unbounded"
    LoadedFromUnknownPtr = 7,              // "loaded_from_unknown_ptr"
    CfgJoinConflict = 8,                   // "cfg_join_conflict"
    PartialDescriptorOverwrite = 9,        // "partial_descriptor_overwrite"
    ShaderCallClobber = 10,                // "shader_call_clobber"
    DescriptorLoadedFromCbvOrBuffer = 11,  // "descriptor_loaded_from_cbv_or_buffer"
    Other = 12,                            // custom/future non-empty reason tag
    Count = 13,
};
inline constexpr size_t kUnresolvedReasonKindCount = static_cast<size_t>(UnresolvedReasonKind::Count);
inline constexpr size_t kMaxUnresolvedReasonBytes = 128;

// Stable snake_case name for an UnresolvedReasonKind ("unspecified", "shader_call_clobber", ..., "other").
const char* unresolved_reason_kind_name(UnresolvedReasonKind kind) noexcept;

// Classify a raw reason string into UnresolvedReasonKind (empty -> Unspecified, canonical 11 PR #2565
// tags -> exact enum, any other non-empty string -> Other).
UnresolvedReasonKind classify_unresolved_reason(std::string_view reason) noexcept;

// Monotonic merge of two unresolved reasons (shared across stage merge and fallback attribution):
// Unspecified loses to everything; canonical specific PR #2565 reasons beat generic/other tags,
// and higher-ranked canonical reasons win (matching shaders/src/rdna2_to_wgsl/unresolved_reason.rs).
inline constexpr UnresolvedReasonKind merge_unresolved_reason_kind(
    UnresolvedReasonKind a, UnresolvedReasonKind b) noexcept {
    if (a == UnresolvedReasonKind::Unspecified) return b;
    if (b == UnresolvedReasonKind::Unspecified) return a;
    if (a == b) return a;
    auto rank = [](UnresolvedReasonKind k) noexcept -> uint8_t {
        if (k == UnresolvedReasonKind::Other) {
            return static_cast<uint8_t>(UnresolvedReasonKind::UnknownOrigin) + 1u;
        }
        const uint8_t raw = static_cast<uint8_t>(k);
        return raw >= static_cast<uint8_t>(UnresolvedReasonKind::SystemOrUnmappedSgpr)
                   ? static_cast<uint8_t>(raw + 1u)
                   : raw;
    };
    return rank(a) >= rank(b) ? a : b;
}

// Primary UnresolvedReasonKind represented by a bitmask (bit 1u << static_cast<uint8_t>(kind)).
// Returns Unspecified when the mask is empty or only sets bit 0.
inline constexpr UnresolvedReasonKind primary_unresolved_reason_from_mask(uint32_t mask) noexcept {
    UnresolvedReasonKind best = UnresolvedReasonKind::Unspecified;
    for (uint32_t i = 1; i < static_cast<uint32_t>(kUnresolvedReasonKindCount); ++i) {
        if ((mask & (1u << i)) != 0u) {
            best = merge_unresolved_reason_kind(best, static_cast<UnresolvedReasonKind>(i));
        }
    }
    constexpr uint32_t kKnownBits = (1u << static_cast<uint32_t>(kUnresolvedReasonKindCount)) - 1u;
    if ((mask & ~kKnownBits) != 0u) {
        best = merge_unresolved_reason_kind(best, UnresolvedReasonKind::Other);
    }
    return best;
}

// Bounded, thread-safe interning for unresolved reason strings (lock-free reads, zero heap allocs).
// 0 = empty/unspecified; 1..11 = canonical PR #2565 tags; >= 12 = bounded custom string pool.
uint16_t intern_unresolved_reason(std::string_view reason) noexcept;
std::string_view unresolved_reason_string(uint16_t reason_id) noexcept;

// Largest lane-indexed window a sidecar may ask for (WebGPU's per-stage sampled-texture limit we
// request is at most 256).
inline constexpr uint32_t kMaxLaneIndexedWindow = 256;

// Where a CB-indexed heap source's constant buffer is (the root parameter at user_sgpr).
enum class ReflectedCbv : uint8_t { RootDescriptor = 0, Table = 1, RootConstants = 2 };

// Deduplicated out-of-line payload for rare/extended binding sources (SamplerHeap, ResourceHeap,
// CbvIndexed*Heap, LaneIndexed*Heap, or user_sgpr > 65535). Stored in a lock-free-read chunked
// interning pool so common bindings (`Table`, `RootConstants`, `RootDescriptor`, `StaticSampler`,
// `Unresolved`) remain purely inline in a 20-byte `ReflectedBinding`.
struct ReflectedBindingExt {
    uint32_t user_sgpr = 0;
    uint32_t table_byte_offset = 0;
    uint32_t static_sampler = 0;
    uint32_t heap_base_sgpr = 0;
    uint32_t heap_stride = 0;
    uint32_t heap_index_sgpr = 0;
    uint32_t heap_shift = 0;
    uint32_t cb_byte_offset = 0;
    uint32_t cb_bit_offset = 0;
    uint32_t cb_mask = 0xffffffffu;
    uint32_t cb_index_user_sgpr = 0;
    uint32_t cb_index_stride = 0;
    // Optional 2-level CBV-to-CBV indirection ("cbv_index_offset", #663, #2419; mutually exclusive
    // with cb_index_stride != 0, max depth 1). Stored strictly inside the deduplicated pool (+0 B
    // added to inline 20-byte ReflectedBinding).
    uint32_t cb_outer_user_sgpr = 0;
    uint32_t cb_outer_table_byte_offset = 0;
    uint32_t cb_outer_byte_offset = 0;
    uint32_t cb_outer_bit_offset = 0;
    uint32_t cb_outer_mask = 0xffffffffu;
    uint32_t cb_outer_stride = 0;
    uint32_t cb_outer_index_user_sgpr = 0;
    uint32_t cb_outer_index_stride = 0;
    uint32_t lane_max_count = 0;
    ReflectedCbv cbv = ReflectedCbv::RootDescriptor;
    ReflectedCbv cb_outer_cbv = ReflectedCbv::RootDescriptor;
    bool lane_has_window_base = false;
    bool cb_outer_root_table_offset_given = false;
    uint16_t unresolved_reason_id = 0;
    // Unresolved texture / sampler with an `index_chain` source (gpu/dyn_index_join.h, #2419): the
    // 1-based dyn_index::reflected_chain id; 0 = none.
    uint32_t index_chain = 0;

    bool operator==(const ReflectedBindingExt&) const noexcept = default;
};

// Diagnostics for the deduplicated inline-sampler and extended-source pools.
struct StageReflectionPoolStats {
    uint32_t inline_sampler_entries = 0;
    uint32_t extended_source_entries = 0;
    size_t inline_sampler_bytes = 0;
    size_t extended_source_bytes = 0;
};
StageReflectionPoolStats stage_reflection_pool_stats() noexcept;

struct ReflectedBinding;

namespace detail {
uint32_t intern_inline_sampler_words(const uint32_t words[4]) noexcept;
std::array<uint32_t, 4> lookup_inline_sampler_words(uint32_t id) noexcept;
uint32_t intern_binding_ext(const ReflectedBindingExt& ext) noexcept;
const ReflectedBindingExt& lookup_binding_ext(uint32_t id) noexcept;
uint16_t intern_stage_pack_entries(std::span<const ReflectedBinding> ro_pack,
                                   std::span<const ReflectedBinding> st_spill) noexcept;
std::span<const ReflectedBinding> lookup_ro_pack_entries(uint16_t id) noexcept;
std::span<const ReflectedBinding> lookup_st_spill_entries(uint16_t id) noexcept;
}  // namespace detail

struct ReflectedBinding {
    static constexpr uint8_t kExtInline = 0;
    static constexpr uint8_t kExtInlineSampler = 1;
    static constexpr uint8_t kExtFull = 2;

    uint32_t min_binding_size = 0;
    uint32_t payload0_ = 0;  // Table/RootDesc: table_byte_offset; StaticSampler: index; Ext: 1-based pool id
    uint16_t binding = 0;
    uint16_t payload1_ = 0;  // Table/RootConst/RootDesc: user_sgpr (<=65535); Unresolved: unresolved_reason_id
    uint8_t group : 6 = 0;
    uint8_t ext_kind_ : 2 = kExtInline;
    ReflectedBindingKind kind = ReflectedBindingKind::Uniform;
    GpuTextureViewDimension view_dimension = GpuTextureViewDimension::Dim2D;
    GpuTextureSampleType sample_type = GpuTextureSampleType::Float;
    uint8_t storage_format = 0;  // storage textures: WebGPU texture format code (0 = not given)
    ReflectedSource source = ReflectedSource::Table;
    // Unresolved (version >= 3, PR #2565): classified reason category.
    UnresolvedReasonKind unresolved_reason_kind = UnresolvedReasonKind::Unspecified;
    bool multisampled : 1 = false;
    // RootDescriptor: the sidecar gave table_byte_offset with it (version >= 2), used when the root
    // parameter at user_sgpr is a descriptor table; otherwise such a table joins at slot 0.
    bool root_table_offset_given : 1 = false;
    // Explicit zero-initialized padding bits so every byte of ReflectedBinding is deterministic
    // under std::memcmp and byte hashing (StagePackEntryList deduplication).
    uint8_t reserved_bits_ : 6 = 0;

    // Single-lookup accessor for extended-source bindings (returns nullptr for inline/sampler kinds),
    // avoiding repeated atomic pool lookups when reading multiple extended fields of one binding.
    const ReflectedBindingExt* extended() const noexcept {
        return ext_kind_ == kExtFull ? &detail::lookup_binding_ext(payload0_) : nullptr;
    }

    uint32_t user_sgpr() const noexcept {
        if (ext_kind_ == kExtFull) {
            return detail::lookup_binding_ext(payload0_).user_sgpr;
        }
        if (ext_kind_ == kExtInline && source != ReflectedSource::Unresolved &&
            source != ReflectedSource::StaticSampler) {
            return payload1_;
        }
        return 0;
    }

    void set_user_sgpr(uint32_t v) noexcept {
        if (ext_kind_ == kExtInline && v <= 0xffffu && source != ReflectedSource::Unresolved &&
            source != ReflectedSource::StaticSampler && source != ReflectedSource::InlineSampler) {
            payload1_ = static_cast<uint16_t>(v);
            return;
        }
        ReflectedBindingExt ext = materialize_ext();
        ext.user_sgpr = v;
        set_extended(ext);
    }

    uint32_t table_byte_offset() const noexcept {
        if (ext_kind_ == kExtFull) {
            return detail::lookup_binding_ext(payload0_).table_byte_offset;
        }
        if (ext_kind_ == kExtInline && source != ReflectedSource::StaticSampler &&
            source != ReflectedSource::Unresolved) {
            return payload0_;
        }
        return 0;
    }

    void set_table_byte_offset(uint32_t v) noexcept {
        if (ext_kind_ == kExtInline && source != ReflectedSource::StaticSampler &&
            source != ReflectedSource::Unresolved && source != ReflectedSource::InlineSampler) {
            payload0_ = v;
            return;
        }
        ReflectedBindingExt ext = materialize_ext();
        ext.table_byte_offset = v;
        set_extended(ext);
    }

    uint32_t static_sampler() const noexcept {
        if (ext_kind_ == kExtFull) {
            return detail::lookup_binding_ext(payload0_).static_sampler;
        }
        if (ext_kind_ == kExtInline && source == ReflectedSource::StaticSampler) {
            return payload0_;
        }
        return 0;
    }

    void set_static_sampler(uint32_t v) noexcept {
        if (ext_kind_ == kExtInline && source == ReflectedSource::StaticSampler) {
            payload0_ = v;
            return;
        }
        ReflectedBindingExt ext = materialize_ext();
        ext.static_sampler = v;
        set_extended(ext);
    }

    uint32_t heap_base_sgpr() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).heap_base_sgpr : 0u;
    }
    void set_heap_base_sgpr(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.heap_base_sgpr = v;
        set_extended(ext);
    }

    uint32_t heap_stride() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).heap_stride : 0u;
    }
    void set_heap_stride(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.heap_stride = v;
        set_extended(ext);
    }

    uint32_t heap_index_sgpr() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).heap_index_sgpr : 0u;
    }
    void set_heap_index_sgpr(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.heap_index_sgpr = v;
        set_extended(ext);
    }

    uint32_t heap_shift() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).heap_shift : 0u;
    }
    void set_heap_shift(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.heap_shift = v;
        set_extended(ext);
    }

    std::array<uint32_t, 4> sampler_words() const noexcept {
        if (ext_kind_ == kExtInlineSampler) {
            return detail::lookup_inline_sampler_words(payload0_);
        }
        return {0, 0, 0, 0};
    }
    void set_sampler_words(const uint32_t words[4]) noexcept {
        ext_kind_ = kExtInlineSampler;
        payload0_ = detail::intern_inline_sampler_words(words);
        payload1_ = 0;
    }
    void set_sampler_word(size_t idx, uint32_t value) noexcept {
        if (idx >= 4u) {
            return;
        }
        std::array<uint32_t, 4> w = sampler_words();
        w[idx] = value;
        set_sampler_words(w.data());
    }

    ReflectedCbv cbv() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cbv : ReflectedCbv::RootDescriptor;
    }
    void set_cbv(ReflectedCbv v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cbv = v;
        set_extended(ext);
    }

    uint32_t cb_byte_offset() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_byte_offset : 0u;
    }
    void set_cb_byte_offset(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_byte_offset = v;
        set_extended(ext);
    }

    uint32_t cb_bit_offset() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_bit_offset : 0u;
    }
    void set_cb_bit_offset(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_bit_offset = v;
        set_extended(ext);
    }

    uint32_t cb_mask() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_mask : 0xffffffffu;
    }
    void set_cb_mask(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_mask = v;
        set_extended(ext);
    }

    uint32_t cb_index_user_sgpr() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_index_user_sgpr : 0u;
    }
    void set_cb_index_user_sgpr(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_index_user_sgpr = v;
        set_extended(ext);
    }

    uint32_t cb_index_stride() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_index_stride : 0u;
    }
    void set_cb_index_stride(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_index_stride = v;
        set_extended(ext);
    }

    ReflectedCbv cb_outer_cbv() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_cbv
                                     : ReflectedCbv::RootDescriptor;
    }
    void set_cb_outer_cbv(ReflectedCbv v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_cbv = v;
        set_extended(ext);
    }

    uint32_t cb_outer_user_sgpr() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_user_sgpr : 0u;
    }
    void set_cb_outer_user_sgpr(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_user_sgpr = v;
        set_extended(ext);
    }

    uint32_t cb_outer_table_byte_offset() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_table_byte_offset : 0u;
    }
    void set_cb_outer_table_byte_offset(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_table_byte_offset = v;
        set_extended(ext);
    }

    bool cb_outer_root_table_offset_given() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_root_table_offset_given : false;
    }
    void set_cb_outer_root_table_offset_given(bool v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_root_table_offset_given = v;
        set_extended(ext);
    }

    uint32_t cb_outer_byte_offset() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_byte_offset : 0u;
    }
    void set_cb_outer_byte_offset(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_byte_offset = v;
        set_extended(ext);
    }

    uint32_t cb_outer_bit_offset() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_bit_offset : 0u;
    }
    void set_cb_outer_bit_offset(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_bit_offset = v;
        set_extended(ext);
    }

    uint32_t cb_outer_mask() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_mask : 0xffffffffu;
    }
    void set_cb_outer_mask(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_mask = v;
        set_extended(ext);
    }

    uint32_t cb_outer_stride() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_stride : 0u;
    }
    void set_cb_outer_stride(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_stride = v;
        set_extended(ext);
    }

    uint32_t cb_outer_index_user_sgpr() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_index_user_sgpr : 0u;
    }
    void set_cb_outer_index_user_sgpr(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_index_user_sgpr = v;
        set_extended(ext);
    }

    uint32_t cb_outer_index_stride() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).cb_outer_index_stride : 0u;
    }
    void set_cb_outer_index_stride(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.cb_outer_index_stride = v;
        set_extended(ext);
    }

    uint32_t lane_max_count() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).lane_max_count : 0u;
    }
    void set_lane_max_count(uint32_t v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.lane_max_count = v;
        set_extended(ext);
    }

    bool lane_has_window_base() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).lane_has_window_base : false;
    }
    void set_lane_has_window_base(bool v) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.lane_has_window_base = v;
        set_extended(ext);
    }

    uint16_t unresolved_reason_id() const noexcept {
        if (ext_kind_ == kExtFull) {
            return detail::lookup_binding_ext(payload0_).unresolved_reason_id;
        }
        if (ext_kind_ == kExtInline && source == ReflectedSource::Unresolved) {
            return payload1_;
        }
        return 0;
    }

    void set_unresolved_reason_id(uint16_t id) noexcept {
        if (ext_kind_ == kExtInline && source == ReflectedSource::Unresolved) {
            payload1_ = id;
            return;
        }
        ReflectedBindingExt ext = materialize_ext();
        ext.unresolved_reason_id = id;
        set_extended(ext);
    }

    std::string_view unresolved_reason() const noexcept {
        const uint16_t rid = unresolved_reason_id();
        if (rid != 0) {
            return unresolved_reason_string(rid);
        }
        if (unresolved_reason_kind != UnresolvedReasonKind::Unspecified &&
            unresolved_reason_kind != UnresolvedReasonKind::Other) {
            return unresolved_reason_kind_name(unresolved_reason_kind);
        }
        return {};
    }

    uint32_t index_chain() const noexcept {
        return ext_kind_ == kExtFull ? detail::lookup_binding_ext(payload0_).index_chain : 0u;
    }
    void set_index_chain(uint32_t id) noexcept {
        ReflectedBindingExt ext = materialize_ext();
        ext.index_chain = id;
        set_extended(ext);
    }

    void set_unresolved_reason(std::string_view reason) noexcept {
        unresolved_reason_kind = classify_unresolved_reason(reason);
        set_unresolved_reason_id(intern_unresolved_reason(reason));
    }

    void set_extended(const ReflectedBindingExt& ext) noexcept {
        ext_kind_ = kExtFull;
        payload0_ = detail::intern_binding_ext(ext);
        payload1_ = 0;
    }

    ReflectedBindingExt materialize_ext() const noexcept {
        if (ext_kind_ == kExtFull) {
            return detail::lookup_binding_ext(payload0_);
        }
        ReflectedBindingExt ext{};
        if (ext_kind_ == kExtInline) {
            if (source == ReflectedSource::StaticSampler) {
                ext.static_sampler = payload0_;
            } else if (source == ReflectedSource::Unresolved) {
                ext.unresolved_reason_id = payload1_;
            } else {
                ext.user_sgpr = payload1_;
                ext.table_byte_offset = payload0_;
            }
        }
        return ext;
    }
};
static_assert(sizeof(ReflectedBinding) == 20, "ReflectedBinding must stay compact (20 bytes)");
static_assert(std::is_trivially_copyable_v<ReflectedBinding>, "ReflectedBinding must remain trivially copyable");

enum class ReflectedStage : uint8_t { Vertex = 1, Fragment = 2, Compute = 3 };

// Inter-stage parameter semantic mapping entry from Xbox Series FSSM stage metadata (#2085):
//   - vs_outputs (OSG1): semantic_reg -> exp param<location>
//   - ps_inputs  (ISG1): semantic_reg -> v_interp attr<location>, with optional component mask (0..15)
struct ReflectedStageParam {
    uint8_t semantic_reg = 0;
    uint16_t location = 0;
    uint8_t mask = 0x0fu;
    bool has_mask = false;
};
static_assert(sizeof(ReflectedStageParam) == 6, "ReflectedStageParam must stay compact (6 bytes)");

// Non-identity SPI_PS_INPUT_CNTL inter-stage @location remap: rewrite PS input @location(ps_location)
// to read VS output @location(vs_location) for matching FSSM semantic_reg (#2085).
struct InterstageLocationRemap {
    uint8_t semantic_reg = 0;
    uint32_t ps_location = 0;
    uint32_t vs_location = 0;
};

struct StageReflection {
    CompactVector<ReflectedVertexInput> vertex_inputs;
    CompactVector<ReflectedBinding> bindings;
    // Optional FSSM inter-stage parameter semantic maps (#2085).
    CompactVector<ReflectedStageParam> vs_outputs;
    CompactVector<ReflectedStageParam> ps_inputs;
    // C2 "address_sources" (rt_residency.h): which root params / constants hold guest addresses.
    CompactVector<rt_residency::AddressSource> address_sources;
    // G66: a mesh stage translated to compute (pack key bridge::mesh_compute_pack_key): its output
    // record layout, from the optional "mesh_output": {"max_vertices", "max_primitives",
    // "vertex_words"} (see bridge::MeshOutputLayout; validated by bridge::valid_mesh_output_layout).
    bridge::MeshOutputLayout mesh_output{};
    // RT arena bindings (docs/RAYTRACING_DESIGN.md C3): the stage uses the runtime-owned prelude
    // (group 3, bindings 16-21). Bit i = binding 16 + i. Set by a stage-level "rt_arena": true (all
    // six) or by bindings {"group": 3, "binding": 16..21, "source": {"rt_arena": true}}; those
    // bindings are runtime-owned and are not joined to the root signature.
    uint32_t rt_arena_mask = 0;
    // Set by shift_legacy_fragment_bindings: every @group(0) binding number of the stage was raised
    // by this much, so the module built for the stage must be renumbered the same way
    // (pack_key_code(key, shift)). 0 = numbered as translated.
    uint16_t group0_binding_shift = 0;  // 1..999 (m1_model.h)
    uint8_t ro_pack_direct = 0;  // `ro_pack.direct` alternates @group(3) @binding(40..) (ro_pack_direct.h)
    ReflectedStage stage = ReflectedStage::Vertex;
    bool has_mesh_output : 1 = false;
    // mesh_output.root_len_phase: the stage reads its raw root SRVs past the view's word phase (JoinOptions).
    bool mesh_root_len_phase : 1 = false;
    // Phase 1 lossless over-limit read-only buffer mega-packing (`ro_pack`, @group(3) @binding(5),
    // #2419, #663): set by a binding {"group": 3, "binding": 5, "kind": "read_only_storage",
    // "source": {"ro_pack": true}} and/or stage-level "ro_pack": {"group": 3, "binding": 5,
    // "entries": [...]}. Runtime-owned group 3 (not joined into groups 0..2); entries are stored in
    // a deduplicated chunk pool so stages without `ro_pack`/`st_spill` incur zero extra RAM.
    bool has_ro_pack : 1 = false;
    // Phase 2 lossless over-limit write-only storage-texture spillover (`st_spill`,
    // @group(3) @binding(6), #2419, #663): set by a binding {"group": 3, "binding": 6,
    // "kind": "storage", "source": {"st_spill": true}} and/or stage-level "st_spill":
    // {"group": 3, "binding": 6, "entries": [...]}. Runtime-owned group 3 (not joined into 0..2).
    bool has_st_spill : 1 = false;
    // Procedural D3D_PRIMITIVE_TOPOLOGY_RECTLIST 6-vertex VS expansion (#663, PR #2752): vertex
    // stage only; expects 6 vertices (2 triangles) per 3-vertex rectangle.
    bool rect_list_expanded : 1 = false;
    // Dynamic descriptor heap view (docs/DYNAMIC_DESCRIPTOR_ABI.md, #2419): set by bindings
    // {"group": 3, "binding": 24..27, "source": {"dyn_heap": "meta" | "arena" | "ctx" | "arena1"}}.
    bool has_dyn_heap : 1 = false;
    bool has_dyn_heap_arena1 : 1 = false;
    uint16_t pack_pool_id_ = 0;

    std::span<const ReflectedBinding> ro_pack_entries() const noexcept {
        return detail::lookup_ro_pack_entries(pack_pool_id_);
    }
    void set_ro_pack_entries(std::span<const ReflectedBinding> entries) noexcept {
        pack_pool_id_ = detail::intern_stage_pack_entries(entries, st_spill_entries());
        if (!entries.empty()) {
            has_ro_pack = true;
        }
    }
    std::span<const ReflectedBinding> st_spill_entries() const noexcept {
        return detail::lookup_st_spill_entries(pack_pool_id_);
    }
    void set_st_spill_entries(std::span<const ReflectedBinding> entries) noexcept {
        pack_pool_id_ = detail::intern_stage_pack_entries(ro_pack_entries(), entries);
        if (!entries.empty()) {
            has_st_spill = true;
        }
    }
    void set_pack_entries(std::span<const ReflectedBinding> ro_pack,
                          std::span<const ReflectedBinding> st_spill) noexcept {
        pack_pool_id_ = detail::intern_stage_pack_entries(ro_pack, st_spill);
        if (!ro_pack.empty()) {
            has_ro_pack = true;
        }
        if (!st_spill.empty()) {
            has_st_spill = true;
        }
    }
};
static_assert(sizeof(StageReflection) <= 64, "StageReflection must fit in a single 64-byte cache line");

// Lazy (ranged) index state (ROADMAP B3, gpu/stage_reflection_bin.h): `load` parses the stage in
// `slot` into `out` on its first lookup; `on_resident` reports the loaded stages' heap bytes.
// Different slots load concurrently (`load` runs outside `mu`, so a slow ranged read never blocks
// the lookups of other stages); a second lookup of a slot being loaded waits on `loaded_cv`.
struct StageReflectionLazyState {
    std::function<bool(size_t slot, uint64_t key, StageReflection* out)> load;
    std::function<void(uint64_t resident_bytes)> on_resident;
    std::unique_ptr<std::atomic<uint8_t>[]> slot_state;  // 0 not loaded, 1 loaded, 2 failed, 3 loading
    std::mutex mu;
    std::condition_variable loaded_cv;
    std::atomic<size_t> loaded{0};
    std::atomic<size_t> failed{0};
    uint64_t resident_bytes = 0;  // guarded by mu
};

// Pack key (stage identity) -> reflection.
// Contiguous sorted vector: eliminates per-node std::unordered_map heap allocations and bucket
// table overhead while keeping O(log N) lock-free concurrent lookups and full map-like API compat.
// A lazy index (make_lazy) holds every key up front and parses a stage on its first find(); a
// stage whose record fails to load is reported absent. Iterating a lazy index sees the stages not
// looked up yet as their seeds (only has_mesh_output set), and a lazy index is read-only.
class StageReflectionIndex {
public:
    using key_type = uint64_t;
    using mapped_type = StageReflection;
    using value_type = std::pair<uint64_t, StageReflection>;
    using size_type = size_t;
    using iterator = value_type*;
    using const_iterator = const value_type*;

    StageReflectionIndex() = default;

    size_t size() const noexcept { return entries_.size(); }
    bool empty() const noexcept { return entries_.empty(); }
    size_t capacity() const noexcept { return entries_.capacity(); }
    size_t bucket_count() const noexcept { return 0u; }

    void clear() noexcept { entries_.clear(); }
    void reserve(size_t n) { entries_.reserve(n); }
    void shrink_to_fit() { entries_.shrink_to_fit(); }

    iterator begin() noexcept { return entries_.data(); }
    const_iterator begin() const noexcept { return entries_.data(); }
    const_iterator cbegin() const noexcept { return entries_.data(); }
    iterator end() noexcept { return entries_.data() + entries_.size(); }
    const_iterator end() const noexcept { return entries_.data() + entries_.size(); }
    const_iterator cend() const noexcept { return entries_.data() + entries_.size(); }

    iterator find(uint64_t key) noexcept {
        auto it = lower_bound_mut(key);
        return (it != entries_.end() && it->first == key && slot_ready(it - entries_.begin())) ? (&*it) : end();
    }

    const_iterator find(uint64_t key) const noexcept {
        auto it = lower_bound_const(key);
        return (it != entries_.end() && it->first == key && slot_ready(it - entries_.begin())) ? (&*it) : end();
    }

    // Turns this (sorted, seeded) index lazy; see the class comment.
    void make_lazy(std::function<bool(size_t slot, uint64_t key, StageReflection* out)> load,
                   std::function<void(uint64_t resident_bytes)> on_resident = {});
    bool lazy() const noexcept { return lazy_ != nullptr; }
    // Lazy index: parses `slot` with `parse` unless a lookup or another fill has claimed it (then
    // false). The `.reflect.bin` prefetch fills stages from bulk reads with it.
    bool prefill_slot(size_t slot, const std::function<bool(StageReflection* out)>& parse) const noexcept;
    size_t lazy_loaded() const noexcept { return lazy_ ? lazy_->loaded.load(std::memory_order_relaxed) : 0u; }
    size_t lazy_failed() const noexcept { return lazy_ ? lazy_->failed.load(std::memory_order_relaxed) : 0u; }

    StageReflection& at(uint64_t key) {
        iterator it = find(key);
        if (it == end()) {
            throw std::out_of_range("StageReflectionIndex::at");
        }
        return it->second;
    }

    const StageReflection& at(uint64_t key) const {
        const_iterator it = find(key);
        if (it == end()) {
            throw std::out_of_range("StageReflectionIndex::at");
        }
        return it->second;
    }

    size_t count(uint64_t key) const noexcept { return find(key) != end() ? 1u : 0u; }
    bool contains(uint64_t key) const noexcept { return find(key) != end(); }

    StageReflection& operator[](uint64_t key) {
        auto it = lower_bound_mut(key);
        if (it != entries_.end() && it->first == key) {
            return it->second;
        }
        auto ins = entries_.emplace(it, key, StageReflection{});
        return ins->second;
    }

    std::pair<iterator, bool> emplace(uint64_t key, StageReflection value) {
        auto it = lower_bound_mut(key);
        if (it != entries_.end() && it->first == key) {
            return {&*it, false};
        }
        auto ins = entries_.emplace(it, key, std::move(value));
        return {&*ins, true};
    }

    std::pair<iterator, bool> insert(const value_type& kv) { return emplace(kv.first, kv.second); }
    std::pair<iterator, bool> insert(value_type&& kv) { return emplace(kv.first, std::move(kv.second)); }

    size_t erase(uint64_t key) {
        auto it = lower_bound_mut(key);
        if (it == entries_.end() || it->first != key) {
            return 0u;
        }
        entries_.erase(it);
        return 1u;
    }

    // Bulk-load helpers used by parse_stage_reflection_json: append unsorted in O(1), then sort,
    // deduplicate with last-key-wins semantics, and shrink to exact capacity.
    void append_unsorted(uint64_t key, StageReflection&& value) { entries_.emplace_back(key, std::move(value)); }

    void finalize_sorted() {
        if (entries_.size() > 1u) {
            std::stable_sort(entries_.begin(), entries_.end(),
                             [](const value_type& a, const value_type& b) noexcept { return a.first < b.first; });
            size_t write = 0;
            for (size_t read = 0; read < entries_.size(); ++read) {
                if (read + 1u < entries_.size() && entries_[read].first == entries_[read + 1u].first) {
                    continue;  // last key wins, matching unordered_map operator[]
                }
                if (write != read) {
                    entries_[write] = std::move(entries_[read]);
                }
                ++write;
            }
            entries_.resize(write);
        }
        entries_.shrink_to_fit();
    }

    // Exact heap footprint of this index and all owned stage reflection buffers (excludes shared
    // deduplicated extended-source/inline-sampler pools, reported by stage_reflection_pool_stats()).
    size_t memory_usage_bytes() const noexcept {
        size_t total = entries_.capacity() * sizeof(value_type);
        for (const auto& kv : entries_) {
            total += kv.second.vertex_inputs.heap_bytes();
            total += kv.second.bindings.heap_bytes();
            total += kv.second.vs_outputs.heap_bytes();
            total += kv.second.ps_inputs.heap_bytes();
            total += kv.second.address_sources.heap_bytes();
        }
        return total;
    }

private:
    bool slot_ready(ptrdiff_t slot) const noexcept {
        if (lazy_ == nullptr) {
            return true;
        }
        const uint8_t st = lazy_->slot_state[static_cast<size_t>(slot)].load(std::memory_order_acquire);
        return st == 1u || (st != 2u && load_slot(static_cast<size_t>(slot)));
    }
    bool load_slot(size_t slot) const noexcept;
    bool fill_slot(size_t slot, const std::function<bool(StageReflection* out)>& parse, bool wait) const noexcept;

    std::vector<value_type>::iterator lower_bound_mut(uint64_t key) noexcept {
        return std::lower_bound(entries_.begin(), entries_.end(), key,
                                [](const value_type& e, uint64_t k) noexcept { return e.first < k; });
    }

    std::vector<value_type>::const_iterator lower_bound_const(uint64_t key) const noexcept {
        return std::lower_bound(entries_.begin(), entries_.end(), key,
                                [](const value_type& e, uint64_t k) noexcept { return e.first < k; });
    }

    std::vector<value_type> entries_;
    std::unique_ptr<StageReflectionLazyState> lazy_;
};

// Sidecar versions this parser reads. Version 2 adds the optional "table_byte_offset" of a
// "root_descriptor" source (ignored in version 1 documents); version 3 adds the "unresolved" source
// (malformed in older documents).
inline constexpr uint32_t kStageReflectionVersion = 1;
inline constexpr uint32_t kStageReflectionVersionRootTableOffset = 2;
inline constexpr uint32_t kStageReflectionVersionUnresolved = 3;
inline constexpr uint32_t kStageReflectionMaxVersion = 3;

// Parses a sidecar (see above). False + message when malformed; unknown members are ignored.
bool parse_stage_reflection_json(std::string_view json, StageReflectionIndex* out, std::string* error);

// Packs translated before the disjoint fragment numbering (#1868) number a fragment stage's
// @group(0) bindings from 0, like every vertex stage, so a vertex and a pixel stage that read
// different descriptors at the same binding number cannot share one pipeline layout (the join
// reports "the stages disagree on this binding's kind or source"). This raises every @group(0)
// binding of each such fragment stage (one with a group-0 binding below `shift`, none at or above
// it, and the highest one plus `shift` still under kMaxGroup0Binding) by `shift` and records it in
// StageReflection::group0_binding_shift; the stage's module must then be renumbered alike. A
// fragment stage already numbered from `shift` (current packs) is left as it is. With `pack`, a
// stage is a fragment stage when the pack holds its key as one (the pipeline binds it as the pixel
// stage whatever its reflection says: std-pack sidecars carry "compute" reflections for some
// fragment keys); without, when its reflection says so. Returns the number of stages shifted.
inline constexpr uint32_t kLegacyFragmentBindingShift = 128;
inline constexpr uint32_t kMaxGroup0Binding = 1000;  // WebGPU maxBindingsPerBindGroup (binding < 1000)
size_t shift_legacy_fragment_bindings(StageReflectionIndex* index, uint32_t shift = kLegacyFragmentBindingShift,
                                      const ShaderPackIndex* pack = nullptr);

// The root parameter whose user data starts at `user_sgpr` (-1 when none does).
inline constexpr uint32_t kGraphicsUserDataBase = 8;
inline constexpr uint32_t kComputeUserDataBase = 4;
// The mesh stage (lowered to compute) reads the graphics root arguments from s16 on: its reflections
// put the first root parameter's table at s16 (s8..s15 hold the mesh/NGG system values).
inline constexpr uint32_t kMeshUserDataBase = 16;
inline constexpr uint32_t kTableSlotBytes = 32;
// `base` (0 = the graphics or compute default) overrides the first root parameter's user SGPR.
int root_parameter_for_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr, uint32_t base = 0);
// The root parameter whose user data *covers* `user_sgpr` (-1 when none), with the dword index into it.
int root_parameter_containing_user_sgpr(const d3d::RootSignatureDesc& rs, bool compute, uint32_t user_sgpr,
                                        uint32_t* dword, uint32_t base = 0);

// Pipeline layout for pack-resolved stages from their reflection joined to the root signature.
// `stages`: each stage's reflection with its GpuShaderStageBits. Bindings that two stages share
// (same group and binding) must agree on kind and source. False (with one line per failed key in
// *report) when a binding cannot be joined; no partial layout is produced then.
struct ReflectedStageRef {
    uint32_t visibility = 0;  // GpuShaderStageBits
    const StageReflection* reflection = nullptr;
    // Optional per-stage first root parameter's user SGPR (0: use JoinOptions::user_data_base / default).
    uint32_t user_data_base = 0;
};
// Join statistics (added to on success only, except lane_indexed_bindings).
struct JoinStats {
    // Table bindings joined by slot (ShaderBinding::table_parameter): the root signature does not
    // declare the slot, or declares it as another class.
    uint64_t table_slots_outside_rs = 0;
    // Lane-indexed heap bindings (LaneIndexed*Heap) degraded to a single scalar heap binding at the
    // window base because the consumer does not bind binding arrays (JoinOptions::binding_arrays off).
    // Counted for telemetry whether or not the join succeeds.
    uint64_t lane_indexed_bindings = 0;
    // Lane-indexed heap bindings joined as binding arrays (JoinOptions::binding_arrays; on success).
    uint64_t lane_indexed_arrays = 0;
    // Root-descriptor bindings whose user SGPR starts a descriptor table, joined as a table slot
    // (the given table_byte_offset, else the first descriptor; on success).
    uint64_t root_descriptor_tables = 0;
    // Vertex inputs no input-layout element covers, read as D3D12's (0, 0, 0, 1) defaults from a
    // shared constant buffer (join_vertex_inputs; on success).
    uint64_t vertex_inputs_defaulted = 0;
    // Bindings with an unresolved source, bound as the worker's default (on success).
    uint64_t unresolved_bindings = 0;
    // Per-reason breakdown of `unresolved_bindings` (indexed by UnresolvedReasonKind; sums to
    // `unresolved_bindings`; on success).
    std::array<uint64_t, kUnresolvedReasonKindCount> unresolved_by_reason{};
    // Non-compute stages whose user-data SGPRs resolved via GFX10.3 shifted-base fallback (e.g.
    // s16 for NGG/merged VS or s12 for 4-SGPR-shifted VS) instead of the default s8 (on success).
    uint64_t shifted_user_data_base_stages = 0;
    // Bindings resolved via SM 6.6 trailing implicit directly-indexed descriptor heap SGPRs
    // (`s_res` for CbvSrvUavHeapDirectlyIndexed, `s_smp` for SamplerHeapDirectlyIndexed; on success).
    uint64_t implicit_heap_bindings = 0;
};

// Aggregate unresolved-binding breakdown across a parsed StageReflectionIndex (zero allocations).
struct UnresolvedReasonSummary {
    uint64_t total_unresolved_bindings = 0;
    uint64_t stages_with_unresolved = 0;
    std::array<uint64_t, kUnresolvedReasonKindCount> by_reason{};
};
UnresolvedReasonSummary summarize_unresolved_reasons(const StageReflectionIndex& index) noexcept;
struct JoinOptions {
    // The consumer binds binding arrays (GpuLayoutFlags::BindingArrays): lane-indexed heap windows
    // join as arrays instead of failing the join.
    bool binding_arrays = false;
    // First root parameter's user SGPR (0: the graphics / compute default); kMeshUserDataBase for a mesh stage.
    uint32_t user_data_base = 0;
    // ROADMAP N2 (#3380): set from StageReflection::mesh_root_len_phase; its read-only raw root SRV
    // joins get d3d::ShaderBinding::root_len_phase.
    bool root_len_phase = false;
};
bool join_pipeline_layout(const d3d::RootSignatureDesc& rs, bool compute, const std::vector<ReflectedStageRef>& stages,
                          bridge::PipelineLayoutDesc* out, std::string* report, JoinStats* stats = nullptr,
                          const JoinOptions& options = {});

// Vertex attributes for a pack-resolved vertex stage: each reflected input is matched to the input
// element of its slot that covers its byte offset. An element starting at that offset gives its own
// format (its component class must match the input's: float for unorm/snorm/float formats, uint,
// sint); an input inside an element needs its fetch format. Elements no input reads are dropped.
// An input no element covers is not a failure: D3D12 reads (0, 0, 0, 1), so it becomes a
// `constant_default` fetch. False (one line per failed location in *report) when the classes differ.
bool join_vertex_inputs(const StageReflection& vs, const pso::D3D12InputElementDesc* elements, uint32_t count,
                        std::vector<pso::VertexInputFetch>* out, std::string* report, JoinStats* stats = nullptr);

// Compute non-identity PS->VS @location remaps by matching `ps.ps_inputs[i].semantic_reg` against
// `vs.vs_outputs[j].semantic_reg` (SPI_PS_INPUT_CNTL, #2085). Skips unused PS inputs (`has_mask && mask == 0`)
// and identity mappings (`ps_location == vs_location`). Results are sorted by ascending `ps_location`.
std::vector<InterstageLocationRemap> compute_interstage_location_remaps(const StageReflection& vs,
                                                                        const StageReflection& ps);

}  // namespace playgta6::gpu
