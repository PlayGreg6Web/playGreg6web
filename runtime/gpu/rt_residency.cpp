#include "gpu/rt_residency.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "gpu/gfx10_descriptors.h"
#include "gpu/rt_bvh.h"
#include "gpu/rt_json.h"
#include "gpu/rt_tlas_descriptor.h"

namespace playgta6::gpu::rt_residency {

namespace {

constexpr double kMaxSafeJsonInt = 9007199254740991.0;  // 2^53 - 1
constexpr size_t kMaxThreadLocalPlanRanges = 1024u;
constexpr size_t kMaxThreadLocalScratchSlots = 512u;

bool json_u64_checked(const rt_json::Value& v, uint64_t* out) {
    if (v.type != rt_json::Value::Type::Number || !std::isfinite(v.num) || v.num < 0.0 || v.num > kMaxSafeJsonInt) {
        return false;
    }
    *out = static_cast<uint64_t>(v.num);
    return true;
}

inline bool range_overflows_40bit(uint64_t addr, uint64_t size) {
    const uint64_t span = size ? size : 1ull;
    const uint64_t masked = addr & rt_bvh::kAddressMask;
    return (span - 1ull) > (rt_bvh::kAddressMask - masked);
}

inline size_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return static_cast<size_t>(x);
}

inline size_t next_pow2(size_t n) noexcept {
    size_t p = 8;
    while (p < n && p < (size_t{1} << 30)) {
        p <<= 1;
    }
    return p;
}

}  // namespace

bool parse_address_sources(const std::string& json, std::vector<AddressSource>* out, std::string* error) {
    if (out == nullptr) {
        if (error) *error = "address_sources output pointer is null";
        return false;
    }
    out->clear();
    rt_json::Value root;
    std::string err;
    if (!rt_json::parse(json, &root, &err) || root.type != rt_json::Value::Type::Array) {
        if (error) *error = err.empty() ? "address_sources must be an array" : err;
        return false;
    }
    for (const rt_json::Value& e : root.arr) {
        AddressSource s;
        const rt_json::Value* kind = e.type == rt_json::Value::Type::Object ? e.get("kind") : nullptr;
        const rt_json::Value* index = e.type == rt_json::Value::Type::Object ? e.get("index") : nullptr;
        uint64_t idx64 = 0;
        if (kind == nullptr || kind->type != rt_json::Value::Type::String || index == nullptr ||
            !json_u64_checked(*index, &idx64) || idx64 > 0xFFFFFFFFull) {
            if (error) *error = "an address source needs a string kind and a non-negative 32-bit numeric index";
            return false;
        }
        if (kind->str == "root_param") s.kind = SourceKind::RootParam;
        else if (kind->str == "root_constants") s.kind = SourceKind::RootConstants;
        else if (kind->str == "user_data") s.kind = SourceKind::UserData;
        else {
            if (error) *error = "unknown address source kind '" + kind->str + "'";
            return false;
        }
        s.index = static_cast<uint32_t>(idx64);
        if (const rt_json::Value* d = e.get("dword")) {
            uint64_t dw64 = 0;
            if (!json_u64_checked(*d, &dw64) || dw64 > 0xFFFFFFFFull) {
                if (error) *error = "address source dword must be a non-negative 32-bit number";
                return false;
            }
            s.dword = static_cast<uint32_t>(dw64);
        }
        if (const rt_json::Value* x = e.get("extent")) {
            uint64_t ext64 = 1;
            if (json_u64_checked(*x, &ext64)) {
                s.extent = std::max<uint64_t>(ext64, 1);
            } else {
                s.extent = 1;
            }
        }
        if (const rt_json::Value* b = e.get("bvh_root")) s.bvh_root = b->type == rt_json::Value::Type::Bool && b->b;
        out->push_back(s);
    }
    return true;
}

void Plan::reset(size_t max_retained_capacity) {
    ranges.clear();
    if (max_retained_capacity > 0 && ranges.capacity() > max_retained_capacity) {
        std::vector<std::pair<uint64_t, uint64_t>>().swap(ranges);
    }
    zero_guard_pages = 0;
    unresolved = 0;
    std::memset(unresolved_by_reason, 0, sizeof(unresolved_by_reason));
    tables_followed = 0;
    table_buffers = 0;
    std::memset(table_skips, 0, sizeof(table_skips));
    structures = 0;
    bad_headers = 0;
    structures_unavailable = false;
    walk_truncated = false;
}

void PlanScratch::clear_for_walk() {
    visited_count = 0;
    ++current_stamp;
    if (current_stamp == 0u) {
        std::fill(visited_stamps.begin(), visited_stamps.end(), 0u);
        current_stamp = 1u;
    }
}

bool PlanScratch::mark_visited(uint64_t addr) {
    if (visited_keys.empty()) {
        constexpr size_t kInitialSlots = 64u;
        visited_keys.assign(kInitialSlots, 0u);
        visited_stamps.assign(kInitialSlots, 0u);
        if (current_stamp == 0u) current_stamp = 1u;
    }
    auto find_in = [&](uint64_t key) -> bool {
        const size_t mask = visited_keys.size() - 1u;
        size_t pos = hash_u64(key) & mask;
        for (;;) {
            if (visited_stamps[pos] != current_stamp) return false;
            if (visited_keys[pos] == key) return true;
            pos = (pos + 1u) & mask;
        }
    };
    if (find_in(addr)) {
        return false;
    }
    if (visited_count >= max_walked_structures) {
        return false;
    }
    if ((static_cast<size_t>(visited_count) + 1u) * 10u > visited_keys.size() * 7u) {
        const size_t new_cap = visited_keys.size() * 2u;
        std::vector<uint64_t> next_keys(new_cap, 0u);
        std::vector<uint32_t> next_stamps(new_cap, 0u);
        const size_t new_mask = new_cap - 1u;
        for (size_t i = 0; i < visited_keys.size(); ++i) {
            if (visited_stamps[i] != current_stamp) continue;
            size_t pos = hash_u64(visited_keys[i]) & new_mask;
            while (next_stamps[pos] == 1u) {
                pos = (pos + 1u) & new_mask;
            }
            next_keys[pos] = visited_keys[i];
            next_stamps[pos] = 1u;
        }
        visited_keys.swap(next_keys);
        visited_stamps.swap(next_stamps);
        current_stamp = 1u;
    }
    const size_t mask = visited_keys.size() - 1u;
    size_t pos = hash_u64(addr) & mask;
    while (visited_stamps[pos] == current_stamp) {
        pos = (pos + 1u) & mask;
    }
    visited_keys[pos] = addr;
    visited_stamps[pos] = current_stamp;
    ++visited_count;
    return true;
}

void PlanScratch::trim(size_t max_slots) {
    if (visited_keys.size() > max_slots) {
        reset();
    }
}

void PlanScratch::reset() {
    std::vector<uint64_t>().swap(visited_keys);
    std::vector<uint32_t>().swap(visited_stamps);
    current_stamp = 0;
    visited_count = 0;
}

size_t PlanScratch::bytes_allocated() const {
    return visited_keys.capacity() * sizeof(uint64_t) + visited_stamps.capacity() * sizeof(uint32_t);
}

namespace {
constexpr uint32_t kMaxDepth = 4;
constexpr uint32_t kInstanceChunk = 32;  // 128-byte instances read per guest read (4 KiB)

class Walker {
public:
    Walker(const DispatchInputs& in, const rt_arena::Arena* arena, Plan* plan, PlanScratch* scratch)
        : in_(in), arena_(arena), plan_(plan), scratch_(scratch) {}

    void walk(uint64_t addr, uint32_t depth, bool optional_table_slot = false) {
        addr &= rt_bvh::kAddressMask;
        if (addr == 0u || depth > kMaxDepth) return;
        const VisitOutcome vo = mark_visited(addr);
        if (vo == VisitOutcome::AlreadyVisited) return;
        if (vo == VisitOutcome::LimitReached) {
            plan_->walk_truncated = true;
            return;
        }
        if (range_overflows_40bit(addr, 64u)) {
            ++plan_->bad_headers;
            return;
        }
        uint32_t h[16];
        if (!in_.read_guest || gpu_owned(addr, sizeof h)) {
            plan_->structures_unavailable = true;
            return;
        }
        if (!read(addr, h, sizeof h)) {
            // An unmapped non-BVH buffer slot in a descriptor table or a single stale/freed child
            // BLAS inside a valid TLAS should not abort the entire RT dispatch; only a missing
            // direct root (or GPU-owned page / absent reader) makes structures unavailable.
            if (optional_table_slot || depth > 0u) {
                ++plan_->bad_headers;
                if (depth > 0u) {
                    // Stage the stale child BLAS header page as a resident zero page so rays
                    // entering a freed instance's AABB read zero instead of faulting repeatedly.
                    plan_->ranges.emplace_back(addr, sizeof h);
                }
                return;
            }
            plan_->structures_unavailable = true;
            return;
        }
        const uint64_t size = static_cast<uint64_t>(h[1]) * rt_bvh::kNodeGranularityBytes;
        if ((h[0] & 0xFFFFu) != rt_bvh::kHeaderVersion || size < sizeof h || size > kMaxStructureBytes ||
            range_overflows_40bit(addr, size)) {
            ++plan_->bad_headers;
            plan_->ranges.emplace_back(addr, sizeof h);
            return;
        }
        ++plan_->structures;
        plan_->ranges.emplace_back(addr, size);
        if ((h[0] & rt_bvh::kHeaderFlagBottomLevel) != 0) return;
        walk_tlas_instances(addr, size, h[3], h[10], depth, optional_table_slot);
    }

    // Walks a regular GFX10 Buffer descriptor co-located in a bvh_root descriptor table:
    // if it has a valid BVH header, walks it as a BVH; otherwise stages its bounded buffer range
    // without inflating bad_headers or truncating the buffer to 64 bytes.
    void walk_optional_table_buffer(uint64_t addr, uint64_t fallback_bytes) {
        addr &= rt_bvh::kAddressMask;
        if (addr == 0u) return;
        const VisitOutcome vo = mark_visited(addr);
        if (vo == VisitOutcome::AlreadyVisited) return;
        if (vo == VisitOutcome::LimitReached) {
            plan_->walk_truncated = true;
            return;
        }
        if (range_overflows_40bit(addr, 64u)) return;
        uint32_t h[16];
        if (!in_.read_guest || gpu_owned(addr, sizeof h)) {
            plan_->structures_unavailable = true;
            return;
        }
        if (!read(addr, h, sizeof h)) return;
        const uint64_t size = static_cast<uint64_t>(h[1]) * rt_bvh::kNodeGranularityBytes;
        if ((h[0] & 0xFFFFu) == rt_bvh::kHeaderVersion && size >= sizeof h && size <= kMaxStructureBytes &&
            !range_overflows_40bit(addr, size)) {
            ++plan_->structures;
            plan_->ranges.emplace_back(addr, size);
            if ((h[0] & rt_bvh::kHeaderFlagBottomLevel) == 0u) {
                walk_tlas_instances(addr, size, h[3], h[10], 0u, /*optional_table_slot=*/true);
            }
            return;
        }
        constexpr uint64_t kMaxNonBvhTableBufferBytes = 4ull << 20;
        const uint64_t span = (fallback_bytes == 0u || fallback_bytes > kMaxNonBvhTableBufferBytes)
                                  ? rt_arena::kPageBytes
                                  : fallback_bytes;
        if (!range_overflows_40bit(addr, span)) {
            plan_->ranges.emplace_back(addr, span);
        }
    }

    // Speculatively walks a ring-buffered TLAS VA tracked by rt_bvh_bridge for SM 6.6 implicit
    // resource heaps. Silently ignores stale, freed, GPU-owned, or overwritten entries so they
    // never inflate bad_headers, abort unrelated dispatches, or stage garbage pages.
    void walk_known_tlas(uint64_t addr) {
        addr &= rt_bvh::kAddressMask;
        if (addr == 0u || range_overflows_40bit(addr, 64u) || !in_.read_guest || gpu_owned(addr, 64u)) {
            return;
        }
        uint32_t h[16];
        if (!read(addr, h, sizeof h)) return;
        const uint64_t size = static_cast<uint64_t>(h[1]) * rt_bvh::kNodeGranularityBytes;
        if ((h[0] & 0xFFFFu) != rt_bvh::kHeaderVersion || (h[0] & rt_bvh::kHeaderFlagBottomLevel) != 0u ||
            size < sizeof h || size > kMaxStructureBytes || range_overflows_40bit(addr, size)) {
            return;
        }
        walk(addr, 0u, /*optional_table_slot=*/true);
    }

private:
    void walk_tlas_instances(uint64_t addr, uint64_t size, uint32_t count, uint64_t offset,
                             uint32_t depth, bool optional_table_slot) {
        if (count > kMaxInstances || (count > 0u && offset < 64u) || offset > size ||
            static_cast<uint64_t>(count) * rt_bvh::kInstanceNodeBytes > size - offset) {
            ++plan_->bad_headers;
            return;
        }
        uint32_t words[kInstanceChunk * rt_bvh::kInstanceNodeDwords];
        for (uint32_t first = 0; first < count; first += kInstanceChunk) {
            const uint32_t n = std::min(kInstanceChunk, count - first);
            const uint64_t at = addr + offset + static_cast<uint64_t>(first) * rt_bvh::kInstanceNodeBytes;
            const size_t bytes = static_cast<size_t>(n) * rt_bvh::kInstanceNodeBytes;
            if (!in_.read_guest || gpu_owned(at, bytes)) {
                plan_->structures_unavailable = true;
                return;
            }
            if (!read(at, words, bytes)) {
                if (optional_table_slot || depth > 0u) {
                    ++plan_->bad_headers;
                    return;
                }
                plan_->structures_unavailable = true;
                return;
            }
            for (uint32_t i = 0; i < n; ++i) {
                const rt_bvh::PackedInstanceView v =
                    rt_bvh::unpack_instance_node(&words[i * rt_bvh::kInstanceNodeDwords]);
                if ((v.blas_address & rt_bvh::kAddressMask) != 0u && v.blas_root_node != rt_bvh::kNoChild) {
                    walk(v.blas_address, depth + 1);
                }
            }
        }
    }
    static constexpr size_t kInlineVisitedCap = 16;
    enum class VisitOutcome : uint8_t { Inserted, AlreadyVisited, LimitReached };

    VisitOutcome mark_visited(uint64_t addr) {
        const uint32_t limit = scratch_ != nullptr ? scratch_->max_walked_structures : kMaxWalkedStructures;
        if (!using_scratch_) {
            for (size_t i = 0; i < inline_visited_count_; ++i) {
                if (inline_visited_[i] == addr) return VisitOutcome::AlreadyVisited;
            }
            if (inline_visited_count_ >= limit) {
                return VisitOutcome::LimitReached;
            }
            if (inline_visited_count_ < kInlineVisitedCap) {
                inline_visited_[inline_visited_count_++] = addr;
                return VisitOutcome::Inserted;
            }
            if (scratch_ == nullptr) {
                return VisitOutcome::LimitReached;
            }
            using_scratch_ = true;
            scratch_->clear_for_walk();
            for (size_t i = 0; i < inline_visited_count_; ++i) {
                (void)scratch_->mark_visited(inline_visited_[i]);
            }
        }
        const uint32_t before = scratch_->visited_count;
        if (scratch_->mark_visited(addr)) {
            return VisitOutcome::Inserted;
        }
        // Distinguish already-present vs hitting max_walked_structures.
        if (before >= limit) {
            const size_t mask = scratch_->visited_keys.size() - 1u;
            size_t pos = hash_u64(addr) & mask;
            while (scratch_->visited_stamps[pos] == scratch_->current_stamp) {
                if (scratch_->visited_keys[pos] == addr) return VisitOutcome::AlreadyVisited;
                pos = (pos + 1u) & mask;
            }
            return VisitOutcome::LimitReached;
        }
        return VisitOutcome::AlreadyVisited;
    }

    bool read(uint64_t addr, void* dst, size_t bytes) const { return in_.read_guest && in_.read_guest(addr, dst, bytes); }
    bool gpu_owned(uint64_t addr, uint64_t size) const {
        if (arena_ == nullptr || size == 0) return false;
        const uint64_t masked = addr & rt_bvh::kAddressMask;
        const uint64_t end_addr =
            (size - 1ull > rt_bvh::kAddressMask - masked) ? rt_bvh::kAddressMask : (masked + size - 1ull);
        for (uint64_t p = rt_arena::page_of(masked); p <= rt_arena::page_of(end_addr); ++p) {
            if (arena_->is_gpu_owned(p)) return true;
        }
        return false;
    }

    const DispatchInputs& in_;
    const rt_arena::Arena* arena_;
    Plan* plan_;
    PlanScratch* scratch_;
    uint64_t inline_visited_[kInlineVisitedCap]{};
    size_t inline_visited_count_ = 0;
    bool using_scratch_ = false;
};

Unresolved resolve(const AddressSource& s, const DispatchInputs& in, uint64_t* addr) {
    switch (s.kind) {
    case SourceKind::RootParam:
        if (!in.root_param) return Unresolved::NoInput;
        return in.root_param(s.index, addr) ? Unresolved::Count : Unresolved::Unbound;
    case SourceKind::RootConstants: {
        uint32_t lo = 0, hi = 0;
        if (!in.root_constant) return Unresolved::NoInput;
        if (!in.root_constant(s.index, s.dword, &lo) || !in.root_constant(s.index, s.dword + 1, &hi)) {
            return Unresolved::Unbound;
        }
        *addr = (static_cast<uint64_t>(hi) << 32) | lo;
        return Unresolved::Count;
    }
    case SourceKind::UserData: {
        uint32_t lo = 0, hi = 0;
        if (!in.user_data) return Unresolved::NoInput;
        if (!in.user_data(s.index, &lo) || !in.user_data(s.index + 1, &hi)) {
            return in.user_data_failure ? in.user_data_failure(s.index) : Unresolved::Unbound;
        }
        *addr = (static_cast<uint64_t>(hi) << 32) | lo;
        return Unresolved::Count;
    }
    }
    return Unresolved::Unbound;
}
}  // namespace

const char* unresolved_name(Unresolved r) {
    switch (r) {
    case Unresolved::NoInput: return "no_input";
    case Unresolved::Unbound: return "unbound";
    case Unresolved::Null: return "null";
    case Unresolved::DescriptorTable: return "descriptor_table";
    case Unresolved::OutOfRange: return "out_of_range";
    default: return "?";
    }
}

const char* table_skip_name(TableSkip r) {
    switch (r) {
    case TableSkip::Zero: return "zero";
    case TableSkip::NotBuffer: return "not_buffer";
    case TableSkip::Unreadable: return "unreadable";
    case TableSkip::NullBase: return "null_base";
    case TableSkip::Truncated: return "truncated";
    default: return "?";
    }
}

namespace {
// Bounded zero-based guard pages staged for non-BVH SM 6.6 implicit resource heap sources:
// shaders whose implicit heap SGPR lowered to 0u issue `pg6_load32(vec2<u32>((idx << 5) + off, 0u))`
// into low unmapped pages 1..N across the bound CBV/SRV/UAV heap's index space (e.g. pages
// 1500..1501 = ~93.75 MiB on Xbox). All guarded pages alias a single shared pinned 64 KiB zero
// page in rt_arena (1 arena slot = 64 KiB VRAM total, 1 L2 table = 16 KiB dir) covering L2 table
// 0's full 256 MiB span (pages 1..4095 = 8,388,608 x 32B descriptors; page 0 is short-circuited
// by pg6_resolve) so first-dispatch GPU fault storms never happen and VRAM stays O(1).
constexpr uint64_t kImplicitHeapZeroBaseGuardPages = rt_arena::kL2Entries - 1u;  // pages 1..4095 (256 MiB)

// Follows `t` into buffer descriptors; true when the table could be walked at all.
bool follow_table(const DescriptorTableRef& t, const AddressSource& s, const DispatchInputs& in,
                  Walker& walker, Plan& plan) {
    if (!in.read_guest) return false;
    const bool has_table_mem = t.address != 0 && t.stride >= 32 && t.stride <= kMaxTableSlotBytes;
    if (!has_table_mem && !(t.is_implicit_heap && s.bvh_root && in.known_tlas_addresses)) return false;
    ++plan.tables_followed;
    if (t.is_implicit_heap && s.bvh_root && in.known_tlas_addresses) {
        thread_local std::vector<uint64_t> known_tlas;
        known_tlas.clear();
        in.known_tlas_addresses(&known_tlas);
        for (uint64_t va : known_tlas) {
            walker.walk_known_tlas(va);
        }
    }
    if (t.is_implicit_heap && !s.bvh_root) {
        const uint64_t heap_pages =
            t.heap_byte_size > rt_arena::kPageBytes ? ((t.heap_byte_size - 1u) >> rt_arena::kPageShift) : 0u;
        const uint64_t guard_pages = std::max(heap_pages, kImplicitHeapZeroBaseGuardPages);
        // Clamp to L2 table 0 (pages 1..4095 = 256 MiB) so guarding never consumes additional L2 tables.
        plan.zero_guard_pages = std::max(plan.zero_guard_pages, std::min(guard_pages, kImplicitHeapZeroBaseGuardPages));
    }
    if (!has_table_mem) return true;
    const uint32_t count = std::min(t.count, kMaxTableDescriptors);
    if (t.truncated || t.count > kMaxTableDescriptors) ++plan.table_skips[static_cast<size_t>(TableSkip::Truncated)];
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t byte_off = uint64_t{i} * t.stride;
        if (byte_off > std::numeric_limits<uint64_t>::max() - t.address) {
            ++plan.table_skips[static_cast<size_t>(TableSkip::Unreadable)];
            continue;
        }
        uint32_t w[kMaxTableSlotBytes / 4] = {};
        if (!in.read_guest(t.address + byte_off, w, 32)) {
            ++plan.table_skips[static_cast<size_t>(TableSkip::Unreadable)];
            continue;
        }
        // GFX10.3 type-8 BVH descriptors (w[3] >> 28 == 8) share their top nibble with SQ_RSRC_IMG_1D
        // (1D textures). Exclude plausible 1D images so they are classified as NotBuffer instead of
        // being walked as BVH roots and inflating bad_headers.
        if (rt_tlas_descriptor::is_bvh_descriptor_words(w) && !gfx10::plausible_image(w)) {
            const uint64_t bvh_base = (((static_cast<uint64_t>(w[1] & 0xFFu) << 32) | w[0]) << 8) & rt_bvh::kAddressMask;
            if (bvh_base == 0u) {
                ++plan.table_skips[static_cast<size_t>(TableSkip::NullBase)];
                continue;
            }
            ++plan.table_buffers;
            walker.walk(bvh_base, 0, /*optional_table_slot=*/true);
            continue;
        }
        switch (gfx10::classify_slot(w)) {
        case gfx10::SlotContent::Zero: ++plan.table_skips[static_cast<size_t>(TableSkip::Zero)]; continue;
        case gfx10::SlotContent::Buffer: break;
        default: ++plan.table_skips[static_cast<size_t>(TableSkip::NotBuffer)]; continue;
        }
        const gfx10::BufferResource b = gfx10::decode_buffer(w);
        if ((b.base & rt_bvh::kAddressMask) == 0u) {
            ++plan.table_skips[static_cast<size_t>(TableSkip::NullBase)];
            continue;
        }
        ++plan.table_buffers;
        const uint64_t bytes = std::min<uint64_t>(uint64_t{b.num_records} * std::max<uint32_t>(b.stride, 1u), kMaxStructureBytes);
        if (s.bvh_root) {
            walker.walk_optional_table_buffer(b.base, bytes);
        } else {
            plan.ranges.emplace_back(b.base, std::max<uint64_t>(bytes, 1));
        }
    }
    return true;
}
}  // namespace

void plan_dispatch_into(const std::vector<AddressSource>& sources, const DispatchInputs& in,
                        const rt_arena::Arena* arena, Plan* out, PlanScratch* scratch) {
    if (out == nullptr) return;
    out->reset();
    thread_local PlanScratch tls_scratch;
    const bool using_tls = (scratch == nullptr);
    PlanScratch* active_scratch = using_tls ? &tls_scratch : scratch;

    Walker walker(in, arena, out, active_scratch);
    for (const AddressSource& s : sources) {
        uint64_t addr = 0;
        Unresolved why = resolve(s, in, &addr);
        if (why == Unresolved::Count && (addr & rt_bvh::kAddressMask) == 0u) why = Unresolved::Null;
        if (why == Unresolved::DescriptorTable && in.descriptor_table) {
            DescriptorTableRef table;
            if (in.descriptor_table(s.index, &table) && follow_table(table, s, in, walker, *out)) continue;
        }
        if (why != Unresolved::Count) {
            ++out->unresolved;
            ++out->unresolved_by_reason[static_cast<size_t>(why)];
            continue;
        }
        if (s.bvh_root) {
            walker.walk(addr, 0);
        } else {
            out->ranges.emplace_back(addr, s.extent);
        }
    }
    if (using_tls) {
        tls_scratch.trim(kMaxThreadLocalScratchSlots);
    }
}

Plan plan_dispatch(const std::vector<AddressSource>& sources, const DispatchInputs& in, const rt_arena::Arena* arena) {
    Plan plan;
    plan_dispatch_into(sources, in, arena, &plan, nullptr);
    return plan;
}

Outcome prepare_dispatch(rt_arena::Arena& arena, const std::vector<AddressSource>& sources, const DispatchInputs& in,
                         Plan* plan_out, PlanScratch* scratch) {
    thread_local Plan tls_plan;
    Plan* plan = plan_out != nullptr ? plan_out : &tls_plan;
    plan_dispatch_into(sources, in, &arena, plan, scratch);

    Outcome out;
    const auto fail = [&](rt_arena::SkipReason r) {
        arena.note_skip(r);
        out.ok = false;
        out.reason = r;
    };
    if (plan->structures_unavailable) {
        fail(rt_arena::SkipReason::StructuresUnavailable);
    } else {
        bool failed = false;
        if (plan->zero_guard_pages > 0u) {
            const rt_arena::Ensure e = arena.ensure_zero_guard_range(1u, plan->zero_guard_pages);
            if (e == rt_arena::Ensure::ArenaFull || e == rt_arena::Ensure::TableFull) {
                fail(rt_arena::SkipReason::ArenaFull);
                failed = true;
            } else if (e == rt_arena::Ensure::OutOfRange) {
                fail(rt_arena::SkipReason::NotResident);
                failed = true;
            }
        }
        for (const auto& [addr, size] : plan->ranges) {
            if (failed) break;
            const rt_arena::Ensure e = arena.ensure_range(addr, size);
            if (e == rt_arena::Ensure::ArenaFull || e == rt_arena::Ensure::TableFull) {
                fail(rt_arena::SkipReason::ArenaFull);
                break;
            }
            if (e == rt_arena::Ensure::OutOfRange) {
                fail(rt_arena::SkipReason::NotResident);
                break;
            }
        }
    }
    if (plan_out == nullptr) {
        tls_plan.reset(kMaxThreadLocalPlanRanges);
    }
    return out;
}

bool read_arena_page_best_effort(const std::function<bool(uint64_t, void*, size_t)>& reader,
                                 uint64_t page_addr, uint8_t* dst, size_t page_bytes) {
    if (dst == nullptr || page_bytes == 0u) return false;
    if (!reader) {
        std::memset(dst, 0, page_bytes);
        return false;
    }
    if (reader(page_addr, dst, page_bytes)) {
        return true;
    }
    constexpr size_t kSubPageBytes = 4096u;
    if (page_bytes <= kSubPageBytes) {
        std::memset(dst, 0, page_bytes);
        return false;
    }
    bool any_readable = false;
    for (size_t off = 0; off < page_bytes; off += kSubPageBytes) {
        const size_t step = std::min(kSubPageBytes, page_bytes - off);
        if (reader(page_addr + off, dst + off, step)) {
            any_readable = true;
        } else {
            std::memset(dst + off, 0, step);
        }
    }
    return any_readable;
}

// -----------------------------------------------------------------------------
// StructureResidencyCache
// -----------------------------------------------------------------------------

StructureResidencyCache::StructureResidencyCache(uint64_t max_pinned_pages, uint32_t max_structures)
    : max_pinned_pages_(max_pinned_pages),
      max_structures_(std::max(max_structures, 1u)),
      slots_(max_structures_),
      hash_table_(next_pow2(static_cast<size_t>(max_structures_) * 2u), kNoSlot),
      hash_mask_(hash_table_.size() - 1u) {
    free_slots_.reserve(max_structures_);
    for (uint32_t i = 0; i < max_structures_; ++i) {
        free_slots_.push_back(max_structures_ - 1u - i);
    }
}

size_t StructureResidencyCache::hash_addr(uint64_t addr) noexcept {
    return hash_u64(addr >> 8);  // structures are 256-byte aligned
}

uint32_t StructureResidencyCache::find_slot_locked(uint64_t masked_addr) const noexcept {
    if (masked_addr == 0u || hash_table_.empty()) return kNoSlot;
    size_t pos = hash_addr(masked_addr) & hash_mask_;
    for (;;) {
        const uint32_t idx = hash_table_[pos];
        if (idx == kNoSlot) return kNoSlot;
        if (slots_[idx].entry.gpu_addr == masked_addr) return idx;
        pos = (pos + 1u) & hash_mask_;
    }
}

void StructureResidencyCache::insert_index_locked(uint64_t masked_addr, uint32_t slot_idx) noexcept {
    size_t pos = hash_addr(masked_addr) & hash_mask_;
    while (hash_table_[pos] != kNoSlot) {
        pos = (pos + 1u) & hash_mask_;
    }
    hash_table_[pos] = slot_idx;
}

void StructureResidencyCache::erase_index_locked(uint64_t masked_addr) noexcept {
    size_t pos = hash_addr(masked_addr) & hash_mask_;
    for (;;) {
        const uint32_t idx = hash_table_[pos];
        if (idx == kNoSlot) return;
        if (slots_[idx].entry.gpu_addr == masked_addr) break;
        pos = (pos + 1u) & hash_mask_;
    }
    // Backward-shift deletion avoids tombstones so probe chains stay short indefinitely.
    size_t empty = pos;
    size_t cur = (pos + 1u) & hash_mask_;
    while (hash_table_[cur] != kNoSlot) {
        const uint32_t cur_slot = hash_table_[cur];
        const size_t home = hash_addr(slots_[cur_slot].entry.gpu_addr) & hash_mask_;
        if (((empty - home) & hash_mask_) < ((cur - home) & hash_mask_)) {
            hash_table_[empty] = cur_slot;
            empty = cur;
        }
        cur = (cur + 1u) & hash_mask_;
    }
    hash_table_[empty] = kNoSlot;
}

void StructureResidencyCache::lru_unlink_locked(uint32_t idx) noexcept {
    Slot& s = slots_[idx];
    if (s.lru_prev != kNoSlot) {
        slots_[s.lru_prev].lru_next = s.lru_next;
    } else if (lru_head_ == idx) {
        lru_head_ = s.lru_next;
    }
    if (s.lru_next != kNoSlot) {
        slots_[s.lru_next].lru_prev = s.lru_prev;
    } else if (lru_tail_ == idx) {
        lru_tail_ = s.lru_prev;
    }
    s.lru_prev = kNoSlot;
    s.lru_next = kNoSlot;
}

void StructureResidencyCache::lru_push_front_locked(uint32_t idx) noexcept {
    Slot& s = slots_[idx];
    s.lru_prev = kNoSlot;
    s.lru_next = lru_head_;
    if (lru_head_ != kNoSlot) {
        slots_[lru_head_].lru_prev = idx;
    } else {
        lru_tail_ = idx;
    }
    lru_head_ = idx;
}

void StructureResidencyCache::lru_move_front_locked(uint32_t idx) noexcept {
    if (idx == lru_head_) return;
    lru_unlink_locked(idx);
    lru_push_front_locked(idx);
}

void StructureResidencyCache::clear_tlas_refs_locked(Slot& tlas_slot) noexcept {
    for (uint32_t blas_idx : tlas_slot.referenced_slots) {
        if (blas_idx < slots_.size() && slots_[blas_idx].active) {
            Slot& bs = slots_[blas_idx];
            if (bs.entry.tlas_refs > 0u) {
                --bs.entry.tlas_refs;
                if (bs.entry.tlas_refs == 0u && referenced_blas_ > 0u) {
                    --referenced_blas_;
                }
            }
        }
    }
    tlas_slot.referenced_slots.clear();
}

void StructureResidencyCache::release_slot_locked(rt_arena::Arena* arena, uint32_t idx) noexcept {
    Slot& s = slots_[idx];
    if (!s.active) return;
    if (s.entry.is_tlas) {
        clear_tlas_refs_locked(s);
        if (live_tlas_ > 0u) --live_tlas_;
    } else {
        if (s.entry.tlas_refs > 0u && referenced_blas_ > 0u) {
            --referenced_blas_;
        }
        if (live_blas_ > 0u) --live_blas_;
    }
    if (arena != nullptr) {
        arena->release_structure(s.entry.id);
    }
    erase_index_locked(s.entry.gpu_addr);
    lru_unlink_locked(idx);
    pinned_pages_ -= s.entry.page_count;
    if (live_structures_ > 0u) --live_structures_;
    s.entry = StructureEntry{};
    s.active = false;
    free_slots_.push_back(idx);
}

bool StructureResidencyCache::evict_one_locked(rt_arena::Arena& arena, uint32_t skip_slot,
                                               bool allow_tlas_eviction) noexcept {
    // Pass 1: evict the least-recently-used unreferenced BLAS (never evict referenced BLASes!).
    for (uint32_t cur = lru_tail_; cur != kNoSlot; cur = slots_[cur].lru_prev) {
        if (cur == skip_slot) continue;
        const StructureEntry& e = slots_[cur].entry;
        if (!e.is_tlas && e.tlas_refs == 0u) {
            release_slot_locked(&arena, cur);
            ++evictions_;
            return true;
        }
    }
    // Pass 2: only when pinning/growing a TLAS, allow evicting an older previous-frame TLAS
    // (automatically releasing its BLAS reference counts with zero dangling references).
    if (allow_tlas_eviction) {
        for (uint32_t cur = lru_tail_; cur != kNoSlot; cur = slots_[cur].lru_prev) {
            if (cur == skip_slot) continue;
            const StructureEntry& e = slots_[cur].entry;
            if (e.is_tlas && e.last_frame < frame_) {
                release_slot_locked(&arena, cur);
                ++evictions_;
                return true;
            }
        }
    }
    return false;
}

void StructureResidencyCache::begin_frame() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    ++frame_;
}

uint64_t StructureResidencyCache::current_frame() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return frame_;
}

bool StructureResidencyCache::contains(uint64_t gpu_addr) const {
    if ((gpu_addr & ~rt_bvh::kAddressMask) != 0u) return false;
    const uint64_t masked = gpu_addr & rt_bvh::kAddressMask;
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return find_slot_locked(masked) != kNoSlot;
}

bool StructureResidencyCache::lookup(uint64_t gpu_addr, StructureEntry* out) const {
    if ((gpu_addr & ~rt_bvh::kAddressMask) != 0u) return false;
    const uint64_t masked = gpu_addr & rt_bvh::kAddressMask;
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const uint32_t idx = find_slot_locked(masked);
    if (idx == kNoSlot) return false;
    if (out != nullptr) *out = slots_[idx].entry;
    return true;
}

ResidencyStats StructureResidencyCache::stats() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    ResidencyStats s;
    s.live_structures = live_structures_;
    s.live_tlas = live_tlas_;
    s.live_blas = live_blas_;
    s.referenced_blas = referenced_blas_;
    s.pinned_pages = pinned_pages_;
    s.max_pinned_pages = max_pinned_pages_;
    s.max_structures = max_structures_;
    s.pins = pins_;
    s.hits = hits_;
    s.evictions = evictions_;
    s.stale_evictions = stale_evictions_;
    s.rejected_invalid = rejected_invalid_;
    s.rejected_budget = rejected_budget_;
    s.resets = resets_;
    return s;
}

rt_arena::Ensure StructureResidencyCache::pin_or_touch(rt_arena::Arena& arena, uint64_t gpu_addr, uint64_t byte_size,
                                                       bool is_tlas, uint32_t generation) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if ((gpu_addr & ~rt_bvh::kAddressMask) != 0u || gpu_addr == 0u ||
        (gpu_addr & (rt_bvh::kStructureAlignment - 1u)) != 0u || byte_size < rt_bvh::kNodeGranularityBytes ||
        byte_size > kMaxStructureBytes || range_overflows_40bit(gpu_addr, byte_size)) {
        ++rejected_invalid_;
        return rt_arena::Ensure::OutOfRange;
    }

    const uint64_t masked = gpu_addr & rt_bvh::kAddressMask;
    const uint64_t first = rt_arena::page_of(masked);
    const uint64_t last = rt_arena::page_of(masked + byte_size - 1ull);
    const uint32_t needed_pages = static_cast<uint32_t>(last - first + 1ull);
    const uint64_t eff_max_pages =
        max_pinned_pages_ > 0u ? std::min(max_pinned_pages_, arena.capacity_pages()) : arena.capacity_pages();

    if (needed_pages > eff_max_pages) {
        ++rejected_budget_;
        return rt_arena::Ensure::ArenaFull;
    }

    const uint32_t existing = find_slot_locked(masked);
    if (existing != kNoSlot) {
        Slot& s = slots_[existing];
        const bool role_changed = (s.entry.is_tlas != is_tlas);
        if (role_changed && !s.entry.is_tlas && s.entry.tlas_refs > 0u) {
            // Cannot silently repurpose a BLAS address still referenced by a live TLAS.
            ++rejected_invalid_;
            return rt_arena::Ensure::OutOfRange;
        }
        auto apply_role_change = [&]() {
            if (!role_changed) return;
            if (s.entry.is_tlas) {
                clear_tlas_refs_locked(s);
                --live_tlas_;
                ++live_blas_;
            } else {
                --live_blas_;
                ++live_tlas_;
            }
            s.entry.is_tlas = is_tlas;
        };
        if (s.entry.byte_size == byte_size) {
            apply_role_change();
            s.entry.last_frame = frame_;
            s.entry.generation = generation;
            lru_move_front_locked(existing);
            ++hits_;
            return rt_arena::Ensure::Resident;
        }

        // Resized structure at an existing address: ensure budget covers delta before re-pinning.
        const uint64_t old_size = s.entry.byte_size;
        const uint32_t old_pages = s.entry.page_count;
        if (needed_pages > old_pages) {
            const uint64_t delta = static_cast<uint64_t>(needed_pages - old_pages);
            while (pinned_pages_ + delta > eff_max_pages) {
                if (!evict_one_locked(arena, existing, is_tlas)) {
                    ++rejected_budget_;
                    return rt_arena::Ensure::ArenaFull;
                }
            }
        }

        rt_arena::Ensure res = arena.pin_structure(s.entry.id, masked, byte_size);
        while (res == rt_arena::Ensure::ArenaFull && evict_one_locked(arena, existing, is_tlas)) {
            res = arena.pin_structure(s.entry.id, masked, byte_size);
        }
        if (res != rt_arena::Ensure::Resident && res != rt_arena::Ensure::Uploaded) {
            // Arena::pin_structure releases the old pin first; restore old pin or drop slot so
            // cache state never diverges from arena pin state.
            const rt_arena::Ensure restored = arena.pin_structure(s.entry.id, masked, old_size);
            if (restored != rt_arena::Ensure::Resident && restored != rt_arena::Ensure::Uploaded) {
                if (!s.entry.is_tlas && s.entry.tlas_refs > 0u) {
                    for (Slot& other : slots_) {
                        if (!other.active || !other.entry.is_tlas) continue;
                        auto& refs = other.referenced_slots;
                        refs.erase(std::remove(refs.begin(), refs.end(), existing), refs.end());
                    }
                    s.entry.tlas_refs = 0u;
                    if (referenced_blas_ > 0u) --referenced_blas_;
                }
                release_slot_locked(nullptr, existing);
            }
            if (res == rt_arena::Ensure::ArenaFull || res == rt_arena::Ensure::TableFull) {
                ++rejected_budget_;
            }
            return res;
        }

        apply_role_change();
        pinned_pages_ = pinned_pages_ - old_pages + needed_pages;
        s.entry.byte_size = byte_size;
        s.entry.page_count = needed_pages;
        s.entry.generation = generation;
        s.entry.last_frame = frame_;
        lru_move_front_locked(existing);
        ++pins_;
        return res;
    }

    // New structure: evict unreferenced entries until within both page and structure limits.
    while (pinned_pages_ + needed_pages > eff_max_pages || live_structures_ >= max_structures_) {
        if (!evict_one_locked(arena, kNoSlot, is_tlas)) {
            ++rejected_budget_;
            return rt_arena::Ensure::ArenaFull;
        }
    }

    const uint64_t pin_id = next_pin_id_;
    if (++next_pin_id_ == 0u) next_pin_id_ = 1u;

    rt_arena::Ensure res = arena.pin_structure(pin_id, masked, byte_size);
    while (res == rt_arena::Ensure::ArenaFull && evict_one_locked(arena, kNoSlot, is_tlas)) {
        res = arena.pin_structure(pin_id, masked, byte_size);
    }
    if (res != rt_arena::Ensure::Resident && res != rt_arena::Ensure::Uploaded) {
        if (res == rt_arena::Ensure::ArenaFull || res == rt_arena::Ensure::TableFull) {
            ++rejected_budget_;
        }
        return res;
    }

    const uint32_t idx = free_slots_.back();
    free_slots_.pop_back();
    Slot& s = slots_[idx];
    s.active = true;
    s.entry.id = pin_id;
    s.entry.gpu_addr = masked;
    s.entry.byte_size = byte_size;
    s.entry.page_count = needed_pages;
    s.entry.generation = generation;
    s.entry.last_frame = frame_;
    s.entry.tlas_refs = 0u;
    s.entry.is_tlas = is_tlas;
    s.referenced_slots.clear();

    insert_index_locked(masked, idx);
    lru_push_front_locked(idx);
    pinned_pages_ += needed_pages;
    ++live_structures_;
    if (is_tlas) {
        ++live_tlas_;
    } else {
        ++live_blas_;
    }
    ++pins_;
    return res;
}

bool StructureResidencyCache::touch(uint64_t gpu_addr) {
    if ((gpu_addr & ~rt_bvh::kAddressMask) != 0u) return false;
    const uint64_t masked = gpu_addr & rt_bvh::kAddressMask;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const uint32_t idx = find_slot_locked(masked);
    if (idx == kNoSlot) return false;
    slots_[idx].entry.last_frame = frame_;
    lru_move_front_locked(idx);
    ++hits_;
    return true;
}

bool StructureResidencyCache::set_tlas_references(uint64_t tlas_addr, const uint64_t* blas_addrs, size_t count) {
    if ((tlas_addr & ~rt_bvh::kAddressMask) != 0u || (count > 0u && blas_addrs == nullptr)) {
        return false;
    }
    const uint64_t masked_tlas = tlas_addr & rt_bvh::kAddressMask;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const uint32_t tlas_idx = find_slot_locked(masked_tlas);
    if (tlas_idx == kNoSlot || !slots_[tlas_idx].entry.is_tlas) {
        return false;
    }

    scratch_new_refs_.clear();
    for (size_t i = 0; i < count; ++i) {
        const uint64_t baddr = blas_addrs[i];
        if ((baddr & ~rt_bvh::kAddressMask) != 0u || baddr == 0u) continue;
        const uint32_t bidx = find_slot_locked(baddr & rt_bvh::kAddressMask);
        if (bidx == kNoSlot || bidx == tlas_idx || slots_[bidx].entry.is_tlas) continue;
        scratch_new_refs_.push_back(bidx);
    }
    if (scratch_new_refs_.size() > 1u) {
        std::sort(scratch_new_refs_.begin(), scratch_new_refs_.end());
        scratch_new_refs_.erase(std::unique(scratch_new_refs_.begin(), scratch_new_refs_.end()),
                                scratch_new_refs_.end());
    }

    // Increment new references FIRST so overlapping BLASes never dip transiently to 0 refs.
    for (uint32_t bidx : scratch_new_refs_) {
        Slot& bs = slots_[bidx];
        if (bs.entry.tlas_refs == 0u) {
            ++referenced_blas_;
        }
        ++bs.entry.tlas_refs;
        bs.entry.last_frame = frame_;
        lru_move_front_locked(bidx);
    }

    Slot& tlas_slot = slots_[tlas_idx];
    clear_tlas_refs_locked(tlas_slot);
    tlas_slot.referenced_slots.assign(scratch_new_refs_.begin(), scratch_new_refs_.end());
    tlas_slot.entry.last_frame = frame_;
    lru_move_front_locked(tlas_idx);
    return true;
}

bool StructureResidencyCache::release(rt_arena::Arena& arena, uint64_t gpu_addr, bool force) {
    if ((gpu_addr & ~rt_bvh::kAddressMask) != 0u) return false;
    const uint64_t masked = gpu_addr & rt_bvh::kAddressMask;
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const uint32_t idx = find_slot_locked(masked);
    if (idx == kNoSlot) return false;
    Slot& s = slots_[idx];
    if (!s.entry.is_tlas && s.entry.tlas_refs > 0u) {
        if (!force) {
            return false;  // refuse to create dangling TLAS -> BLAS reference
        }
        for (Slot& other : slots_) {
            if (!other.active || !other.entry.is_tlas) continue;
            auto& refs = other.referenced_slots;
            refs.erase(std::remove(refs.begin(), refs.end(), idx), refs.end());
        }
    }
    release_slot_locked(&arena, idx);
    return true;
}

uint32_t StructureResidencyCache::evict_stale(rt_arena::Arena& arena, uint64_t max_idle_frames) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    uint32_t total_evicted = 0;
    // Up to two passes: releasing a stale TLAS in pass 1 decrements refcounts on its BLASes so
    // stale BLASes held only by that expired TLAS are also reclaimed in the same call.
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t pass_evicted = 0;
        uint32_t cur = lru_tail_;
        while (cur != kNoSlot) {
            const uint32_t prev = slots_[cur].lru_prev;
            const StructureEntry& e = slots_[cur].entry;
            if (frame_ <= e.last_frame || (frame_ - e.last_frame) <= max_idle_frames) {
                break;  // LRU list is ordered by last_frame; remaining entries are newer
            }
            if (e.tlas_refs == 0u) {
                release_slot_locked(&arena, cur);
                ++evictions_;
                ++stale_evictions_;
                ++pass_evicted;
                ++total_evicted;
            }
            cur = prev;
        }
        if (pass_evicted == 0u) break;
    }
    return total_evicted;
}

void StructureResidencyCache::reset(rt_arena::Arena* arena) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    for (uint32_t i = 0; i < max_structures_; ++i) {
        Slot& s = slots_[i];
        if (s.active) {
            if (arena != nullptr) {
                arena->release_structure(s.entry.id);
            }
            s.entry = StructureEntry{};
            s.active = false;
        }
        s.lru_prev = kNoSlot;
        s.lru_next = kNoSlot;
        std::vector<uint32_t>().swap(s.referenced_slots);
    }
    std::fill(hash_table_.begin(), hash_table_.end(), kNoSlot);
    free_slots_.clear();
    for (uint32_t i = 0; i < max_structures_; ++i) {
        free_slots_.push_back(max_structures_ - 1u - i);
    }
    std::vector<uint32_t>().swap(scratch_new_refs_);
    lru_head_ = kNoSlot;
    lru_tail_ = kNoSlot;
    live_structures_ = 0;
    live_tlas_ = 0;
    live_blas_ = 0;
    referenced_blas_ = 0;
    pinned_pages_ = 0;
    frame_ = 1;
    ++resets_;
}

// -----------------------------------------------------------------------------
// FaultTracker
// -----------------------------------------------------------------------------

bool FaultTracker::consume(const uint32_t* words, size_t count, rt_arena::Arena& arena) {
    if (words == nullptr || count < kStatsWords) return false;
    std::lock_guard<std::mutex> lock(write_mutex_);
    readbacks_.fetch_add(1u, std::memory_order_relaxed);
    const uint32_t delta = words[0] - last_count_;  // wraps like the GPU counter
    last_count_ = words[0];
    const uint64_t total_faults = faults_.fetch_add(delta, std::memory_order_relaxed) + delta;
    arena.set_fault_count(total_faults);
    if (delta == 0 && words[1] == 0) return false;

    const uint32_t attempts = words[1];
    uint64_t seen[kFaultLogEntries];
    size_t seen_count = 0;
    uint64_t serviced = 0;
    uint64_t already = 0;
    uint64_t unserviceable = 0;
    uint64_t null_pages = 0;
    uint64_t unlogged = 0;

    // Scan all kFaultLogEntries slots so both sequential logs and open-addressed hash-dedup logs
    // written by pg6_fault() are harvested completely.
    for (uint32_t i = 0; i < kFaultLogEntries; ++i) {
        const uint32_t v = words[2 + i];
        if (v == 0) continue;  // slot reserved but not yet visible
        const uint64_t page = static_cast<uint64_t>(v - 1);
        if (page == 0) {
            ++null_pages;
            continue;  // page 0 is the null guard region; never stage in rt_arena (#2419)
        }
        bool dup = false;
        for (size_t s = 0; s < seen_count; ++s) {
            if (seen[s] == page) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        seen[seen_count++] = page;
        const uint32_t sample_n = sample_page_count_.load(std::memory_order_relaxed);
        if (sample_n < kMaxFaultSamplePages) {
            bool already_sampled = false;
            for (uint32_t sp = 0; sp < sample_n; ++sp) {
                if (sample_pages_[sp].load(std::memory_order_relaxed) == page) {
                    already_sampled = true;
                    break;
                }
            }
            if (!already_sampled) {
                sample_pages_[sample_n].store(page, std::memory_order_relaxed);
                sample_page_count_.store(sample_n + 1u, std::memory_order_release);
            }
        }
        if (arena.is_resident(page)) {
            ++already;
            continue;
        }
        const rt_arena::Ensure e = arena.ensure_page(page);
        if (e == rt_arena::Ensure::Resident || e == rt_arena::Ensure::Uploaded) ++serviced;
        else ++unserviceable;
    }
    if (attempts > kFaultLogEntries) unlogged += attempts - kFaultLogEntries;

    if (serviced) pages_serviced_.fetch_add(serviced, std::memory_order_relaxed);
    if (already) pages_already_resident_.fetch_add(already, std::memory_order_relaxed);
    if (unserviceable) pages_unserviceable_.fetch_add(unserviceable, std::memory_order_relaxed);
    if (null_pages) null_page_faults_.fetch_add(null_pages, std::memory_order_relaxed);
    if (unlogged) unlogged_.fetch_add(unlogged, std::memory_order_relaxed);
    return true;
}

void FaultTracker::reset() {
    std::lock_guard<std::mutex> lock(write_mutex_);
    last_count_ = 0;
    faults_.store(0u, std::memory_order_relaxed);
    pages_serviced_.store(0u, std::memory_order_relaxed);
    pages_already_resident_.store(0u, std::memory_order_relaxed);
    pages_unserviceable_.store(0u, std::memory_order_relaxed);
    null_page_faults_.store(0u, std::memory_order_relaxed);
    unlogged_.store(0u, std::memory_order_relaxed);
    readbacks_.store(0u, std::memory_order_relaxed);
    sample_page_count_.store(0u, std::memory_order_release);
    for (auto& sp : sample_pages_) sp.store(0u, std::memory_order_relaxed);
}

FaultStats FaultTracker::stats() const {
    FaultStats s;
    s.faults = faults_.load(std::memory_order_relaxed);
    s.pages_serviced = pages_serviced_.load(std::memory_order_relaxed);
    s.pages_already_resident = pages_already_resident_.load(std::memory_order_relaxed);
    s.pages_unserviceable = pages_unserviceable_.load(std::memory_order_relaxed);
    s.null_page_faults = null_page_faults_.load(std::memory_order_relaxed);
    s.unlogged = unlogged_.load(std::memory_order_relaxed);
    s.readbacks = readbacks_.load(std::memory_order_relaxed);
    const uint32_t n = std::min(sample_page_count_.load(std::memory_order_acquire), kMaxFaultSamplePages);
    s.sample_page_count = n;
    for (uint32_t i = 0; i < n; ++i) {
        s.sample_pages[i] = sample_pages_[i].load(std::memory_order_relaxed);
    }
    return s;
}

std::string FaultTracker::json() const {
    const FaultStats s = stats();
    char buf[512];
    int pos = std::snprintf(buf, sizeof buf,
                            "{\"rt_fault\": %llu, \"pages_serviced\": %llu, \"pages_already_resident\": %llu, "
                            "\"pages_unserviceable\": %llu, \"null_page_faults\": %llu, \"unlogged\": %llu, "
                            "\"readbacks\": %llu, \"sample_pages\": [",
                            (unsigned long long)s.faults, (unsigned long long)s.pages_serviced,
                            (unsigned long long)s.pages_already_resident, (unsigned long long)s.pages_unserviceable,
                            (unsigned long long)s.null_page_faults, (unsigned long long)s.unlogged,
                            (unsigned long long)s.readbacks);
    std::string out(buf, pos > 0 ? static_cast<size_t>(pos) : 0u);
    for (uint32_t i = 0; i < s.sample_page_count && i < kMaxFaultSamplePages; ++i) {
        char num[32];
        const int n = std::snprintf(num, sizeof num, "%s%llu", i != 0 ? ", " : "",
                                    (unsigned long long)s.sample_pages[i]);
        if (n > 0) out.append(num, static_cast<size_t>(n));
    }
    out += "]}";
    return out;
}

}  // namespace playgta6::gpu::rt_residency
