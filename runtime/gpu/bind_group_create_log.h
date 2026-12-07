#pragma once

// Opt-in breakdown of why the bridge creates bind groups (#2419; on with the boot option
// "bind_group_trace"). Every CreateBindGroup2 the bridge emits is compared with the previous group
// the same command list created for the same layout: which kinds of entries changed (buffer offset /
// buffer id or size / texture / view / sampler / entry count), and through which plan source
// (root descriptor, descriptor table, heap-indexed). Its content hash is also remembered in a
// bounded set, so a group created again with content created before (destroyed in between) is
// counted. Every window a `[bg_create]` line carries the deltas of these and of the caller's totals.
//
// A refresh at execution (refresh_memory_bind_groups) that rebuilds a memory group is also classified
// against the entries the group had before (what a dynamic-offset CBV group could have absorbed): a
// `[bg_refresh_class]` line follows each `[bg_create]` line, with the per-window class counts and the
// aggregate of the pipeline layouts' dynamic uniform needs (CBVs plus root constants, WebGPU takes 8).
//
// Off: enabled() is one relaxed load and nothing else runs.

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <utility>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::bind_group_create_log {

// Bits of a create's difference from the previous create of the same layout by the same list.
enum Diff : uint32_t {
    kFirst = 1u << 0,         // no previous create of this layout by this list
    kSame = 1u << 1,          // identical entries
    kCount = 1u << 2,         // another entry count or binding / resource type order
    kBufferOffset = 1u << 3,  // a buffer entry's offset
    kBufferId = 1u << 4,      // a buffer entry's buffer
    kTexture = 1u << 5,       // a texture entry's texture
    kView = 1u << 6,          // a texture entry's view description (same texture)
    kSampler = 1u << 7,
    kNullToggle = 1u << 8,    // an entry went null or non-null
    kSrcRoot = 1u << 9,       // a changed entry is a root descriptor (CBV / SRV / UAV address)
    kSrcTable = 1u << 10,     // ... a descriptor table entry
    kSrcHeap = 1u << 11,      // ... a heap-indexed entry
    kSrcOther = 1u << 12,     // ... anything else (root constants, samplers, unresolved, no plan)
    kBufferSize = 1u << 13,   // a buffer entry's size (same buffer)
    kBuffersOnly = 1u << 14,  // only buffer entries changed
    kBuffersOnlyRelocated = 1u << 15,  // ... and every changed one is bound through a relocated copy
    kDiffBits = 16,
};

const char* diff_name(uint32_t bit_index) noexcept;

using LogFn = std::function<void(const std::string&)>;

namespace detail {
extern std::atomic<bool> g_enabled;
}

inline bool enabled() noexcept { return detail::g_enabled.load(std::memory_order_relaxed); }

// Clears previous state; `log` gets the `[bg_create]` lines.
void enable(LogFn log, uint32_t window_ms = 10000);
void disable();

// Where an entry's resource comes from (kSrc* bits of a changed entry); kRelocated or-ed in when the
// entry is bound through a relocated copy.
enum class Source : uint8_t { Other = 0, Root, Table, Heap, kRelocated = 0x80 };

// The Diff mask of `cur` against `prev` (the previous create of the layout; `first`: none).
// `sources[i]` is entry i's Source (missing entries count as Other).
uint32_t diff_entries(bool first, std::span<const GpuBindGroupEntry2> prev, std::span<const GpuBindGroupEntry2> cur,
                      std::span<const Source> sources);

// One CreateBindGroup2 emitted: `diff` is a Diff mask, `content_hash` the hash of its layout, flags
// and entries; `offsetless_hash` / `rangeless_hash` the same with buffer offsets (and sizes) zeroed:
// how often a group would repeat if buffer ranges were bound with dynamic offsets (0: not counted).
// `aligned_hash` (aligned_offsetless_hash()): the same with only the offsets WebGPU could take as dynamic
// offsets zeroed, the bound on what moving buffer ranges to dynamic offsets can save.
void note_create(uint32_t diff, uint64_t content_hash, uint64_t offsetless_hash = 0, uint64_t rangeless_hash = 0,
                 uint64_t aligned_hash = 0);

// WebGPU dynamic offsets (and binding offsets) must be multiples of min{Uniform,Storage}BufferOffsetAlignment
// (256 on every adapter we run on), and a pipeline layout takes at most 8 uniform + 4 storage of them. The title
// places its CBVs at 16-byte aligned addresses, so an offset off that grid cannot become a dynamic offset.
inline constexpr uint64_t kDynamicOffsetAlignment = 256;
inline constexpr uint32_t kMaxDynamicBufferEntries = 12;

// Hash of `entries` seeded by `seed` with the buffer offsets that are multiples of kDynamicOffsetAlignment
// zeroed (the first kMaxDynamicBufferEntries of them); other offsets stay in the hash. Never 0.
uint64_t aligned_offsetless_hash(std::span<const GpuBindGroupEntry2> entries, uint64_t seed) noexcept;

// The caller's monotonic totals (name, value) logged as deltas next to the create breakdown when a
// window has elapsed since the previous line (or `force`). Returns true when a line was logged.
bool maybe_log(std::span<const std::pair<const char*, uint64_t>> totals, bool force = false);

// What a refresh at execution changed in a memory group's entries against the entries it had before.
enum class RefreshClass : uint8_t {
    First = 0,   // no previous entries known
    Same,        // the refresh rebuilt identical entries
    CbvOnly,     // only uniform-buffer entries (buffer / offset / size)
    TexSampler,  // only texture / sampler entries
    Storage,     // only storage-buffer entries
    Mixed,       // several kinds (or another entry count / order)
    kCount,
};
inline constexpr uint32_t kRefreshClasses = static_cast<uint32_t>(RefreshClass::kCount);
const char* refresh_class_name(uint32_t index) noexcept;

// `layout[i]` is the group layout entry of entry i (its buffer binding type tells uniform from storage;
// a missing one counts as storage).
RefreshClass classify_refresh(bool first, std::span<const GpuBindGroupEntry2> prev,
                              std::span<const GpuBindGroupEntry2> cur,
                              std::span<const GpuBindGroupLayoutEntry> layout) noexcept;

// One refresh rebuilt a memory group; `created`: it emitted a CreateBindGroup2 (else it patched the
// recorded one in place).
void note_refresh(RefreshClass c, bool created);

// One pipeline layout seen: its uniform-buffer bindings that still need a dynamic offset (`cbvs`) and its
// root-constant bindings (`root_constants`, dynamic already); together they must fit
// kMaxDynamicUniformBuffers for CBV groups to become dynamic-offset groups.
inline constexpr uint32_t kMaxDynamicUniformBuffers = 8;
void note_layout(uint32_t cbvs, uint32_t root_constants);

struct Stats {
    uint64_t creates = 0;
    uint64_t by_bit[kDiffBits] = {};
    uint64_t content_seen_before = 0;  // creates whose content hash was created before
    uint64_t offsetless_seen_before = 0;
    uint64_t rangeless_seen_before = 0;
    uint64_t aligned_offsetless_seen_before = 0;  // repeats were the 256-aligned offsets dynamic
    uint64_t lines = 0;
    uint64_t refreshes[kRefreshClasses] = {};        // every classified refresh
    uint64_t refresh_creates[kRefreshClasses] = {};  // ... of which emitted a CreateBindGroup2
    uint64_t layouts = 0;
    uint64_t layouts_le8 = 0;         // cbvs + root_constants <= kMaxDynamicUniformBuffers
    uint64_t layout_buckets[5] = {};  // cbvs + root_constants: 0, 1-4, 5-8, 9-12, 13+
    uint32_t layout_max = 0;
};
Stats stats();

}  // namespace playgta6::gpu::bind_group_create_log
