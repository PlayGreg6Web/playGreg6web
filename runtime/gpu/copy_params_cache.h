#pragma once

// Ring slots already holding a copy dispatch's params in this recording (#2419).
//
// Every runtime copy dispatch (ro_pack entry copies, dyn-heap arena refreshes, relocation-home
// copies) used to upload its 16-byte CopyPassParams into the root-constant ring with its own
// WriteBuffer, about 11k per present in game. Some repeat the params of an earlier copy in the
// same command list (about 12% in game; most repeats are across lists, which this cannot reuse).
// A repeat binds the earlier slot instead: no WriteBuffer packet.
//
// Same reuse rule as the bridge's root-constant uploads: a slot is only reused while the recording
// stays inside one ring lap. CommandListBridge::allocate_ring clears this cache when the recording
// straddles a wrap, and Reset clears it. Bounded: a direct-mapped table, no allocation.

#include <array>
#include <cstdint>
#include <cstring>

#include "gpu/cmd_encoder.h"
#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu {

class CopyParamsCache {
public:
    static constexpr size_t kSlots = 64;

    void clear() noexcept {
        for (Entry& e : entries_) {
            e.valid = false;
        }
    }

    // The ring offset for `params`: a cached slot (`*write` false) or `alloc(16)` (`*write` true).
    template <typename Alloc>
    uint32_t offset_for(const ro_pack::CopyPassParams& params, Alloc&& alloc, bool* write) {
        Entry& e = entries_[slot_of(params)];
        if (e.valid && std::memcmp(&e.params, &params, sizeof(params)) == 0) {
            *write = false;
            ++hits_;
            return e.offset;
        }
        // alloc may clear the cache (a ring wrap); the new slot is stored after it.
        const uint32_t offset = alloc(static_cast<uint32_t>(sizeof(ro_pack::CopyPassParams)));
        e.params = params;
        e.offset = offset;
        e.valid = true;
        *write = true;
        return offset;
    }

    // ro_pack::emit_copy_dispatch, with the params WriteBuffer skipped when a slot already holds them.
    template <typename Alloc>
    void emit(CommandEncoder& encoder, Alloc&& alloc, uint32_t copy_pipeline_id, uint32_t copy_bind_group_id,
              uint32_t params_ring_id, const ro_pack::CopyOp& op) {
        if (op.word_len == 0u || copy_pipeline_id == 0u || copy_bind_group_id == 0u || params_ring_id == 0u) {
            return;
        }
        bool write = true;
        const uint32_t offset = offset_for(ro_pack::copy_pass_params(op), alloc, &write);
        ro_pack::emit_copy_dispatch(encoder, copy_pipeline_id, copy_bind_group_id, params_ring_id, offset, op, write);
    }

    uint64_t hits() const noexcept { return hits_; }

private:
    struct Entry {
        ro_pack::CopyPassParams params{};
        uint32_t offset = 0;
        bool valid = false;
    };

    static size_t slot_of(const ro_pack::CopyPassParams& p) noexcept {
        uint64_t h = (uint64_t{p.src_word_offset} << 32 | p.dst_word_offset) * 0x9E3779B97F4A7C15ull;
        h ^= (uint64_t{p.word_count} << 32 | p.stride) * 0xC2B2AE3D27D4EB4Full;
        h ^= h >> 29;
        return static_cast<size_t>(h % kSlots);
    }

    std::array<Entry, kSlots> entries_{};
    uint64_t hits_ = 0;
};

}  // namespace playgta6::gpu
