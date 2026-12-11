// Backlog 35: depth planes written by compute shaders.
//
// WebGPU has no storage access on depth/stencil formats, so a compute stage that writes a depth
// plane (the title's material classifier does, through an unordered-access view of the depth
// resource) is bound to a colour-format "twin" texture instead. This tracker records, per depth
// texture subresource (mip level x array layer) and per command list, whether the twin holds the depth plane's current contents, so the
// depth -> twin copy runs only when the depth side may have changed since the twin was last made
// equal to it, and the twin -> depth copy only after a dispatch that wrote the twin.
//
// Side states of one subresource:
//   Stale     the depth plane may differ from the twin (initial; a render pass, clear or copy wrote the
//             depth, or the twin was never filled in this list): copy depth -> twin before the next use.
//   Synced    twin and depth plane hold the same values: no copy needed.
//   TwinNewer a dispatch wrote the twin: the depth plane must be refreshed (twin -> depth).
// State is per command list: lists can be recorded in another order than they run, so no list may
// assume what an earlier one left in the depth plane. An untracked subresource is Stale.
// Copies: a depth write of any kind (render pass, clear, texture write) stales the covered
// subresources; a copy out of the depth texture (read-back) first writes pending twin data back.
// Stencil: the stencil plane has its own twin (an r32uint / r8uint texture holding the 8-bit value) and
// its own instance of this tracker (CommandListBridge::stencil_twin_): the stencil aspect is copied in by
// a compute pass, and written back after a dispatch by a pass that clears the plane to 0 and runs eight
// masked Replace draws (write mask and reference 1<<k, fragment discards where bit k of the twin is 0).
// The single-subresource overloads (mip 0, layer 0) are the plain 2D case.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::gpu::bridge {

class DepthTwinTracker {
public:
    enum class Side : uint8_t { Stale = 0, Synced, TwinNewer };
    enum class SrvState : uint8_t { Stale = 0, Synced };
    static constexpr uint32_t kClearFlagDepth = 0x1u;
    static constexpr uint32_t kClearFlagStencil = 0x2u;

    struct Sub {
        uint32_t mip = 0;
        uint32_t layer = 0;

        bool operator==(const Sub& o) const noexcept { return mip == o.mip && layer == o.layer; }
        bool operator<(const Sub& o) const noexcept {
            return layer != o.layer ? layer < o.layer : mip < o.mip;
        }
    };

    // Synchronization plan before a depth texture is sampled as an SRV (SSAO/SSR/decals/shadows):
    //   flush_twin_to_depth  subresources where a compute stage wrote the twin (Side::TwinNewer)
    //                        and must be written back to the depth plane before sampling.
    //   refresh_depth_to_srv subresources where the depth plane was written/cleared/copied since
    //                        the SRV twin was last synced (and not already flushed above).
    struct SrvSyncPlan {
        std::vector<Sub> flush_twin_to_depth;
        std::vector<Sub> refresh_depth_to_srv;

        bool any() const noexcept {
            return !flush_twin_to_depth.empty() || !refresh_depth_to_srv.empty();
        }
    };

    Side side(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) const {
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return Side::Stale;
        }
        const SubEntry* sub = find_sub(*tex, mip, layer);
        return (sub != nullptr && sub->has_side) ? sub->side : Side::Stale;
    }
    // The depth plane's contents must be copied into `twin_id` before a dispatch uses it.
    // When `twin_id` is non-zero and differs from the twin last synced for `(mip, layer)` (e.g.
    // two dispatches bound different twin formats for the same depth texture), force a copy-in
    // so the fresh twin never overwrites the depth plane with uninitialized zeros.
    bool needs_copy_in(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0,
                       uint32_t twin_id = 0) const {
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return true;
        }
        const SubEntry* sub = find_sub(*tex, mip, layer);
        if (sub == nullptr || !sub->has_side || sub->side == Side::Stale) {
            return true;
        }
        return twin_id != 0u && sub->side == Side::Synced && sub->twin_id != twin_id;
    }
    // The twin was written and the depth plane not yet refreshed.
    bool needs_copy_out(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) const {
        return side(texture, mip, layer) == Side::TwinNewer;
    }

    SrvState srv_state(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) const {
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return SrvState::Stale;
        }
        const SubEntry* sub = find_sub(*tex, mip, layer);
        if (sub == nullptr) {
            return SrvState::Stale;
        }
        if (sub->has_side && sub->side == Side::TwinNewer) {
            return SrvState::Stale;
        }
        return sub->has_srv ? sub->srv : SrvState::Stale;
    }
    bool needs_srv_refresh(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) const {
        return srv_state(texture, mip, layer) != SrvState::Synced;
    }

    void note_copied_in(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0,
                        uint32_t twin_id = 0) {
        SubEntry& sub = get_or_create_sub(texture, mip, layer);
        if (!sub.has_side) {
            sub.has_side = true;
            ++tracked_count_;
        }
        if (!sub.has_srv) {
            sub.has_srv = true;
            ++tracked_srv_count_;
        }
        sub.side = Side::Synced;
        sub.srv = SrvState::Synced;
        sub.twin_id = twin_id;
    }
    void note_copied_out(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0,
                         uint32_t twin_id = 0) {
        SubEntry& sub = get_or_create_sub(texture, mip, layer);
        if (!sub.has_side) {
            sub.has_side = true;
            ++tracked_count_;
        }
        if (!sub.has_srv) {
            sub.has_srv = true;
            ++tracked_srv_count_;
        }
        sub.side = Side::Synced;
        sub.srv = SrvState::Synced;
        if (twin_id != 0u) {
            sub.twin_id = twin_id;
        }
    }
    // Marks the depth-as-SRV twin for (mip, layer) up to date with the depth plane.
    void note_srv_synced(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) {
        SubEntry& sub = get_or_create_sub(texture, mip, layer);
        if (sub.has_side && sub.side == Side::TwinNewer) {
            return;  // pending twin writes must be flushed (note_copied_out) before SRV is synced
        }
        if (!sub.has_srv) {
            sub.has_srv = true;
            ++tracked_srv_count_;
        }
        sub.srv = SrvState::Synced;
    }
    // A dispatch wrote the twin (writable access).
    void note_twin_written(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) {
        SubEntry& sub = get_or_create_sub(texture, mip, layer);
        if (!sub.has_side) {
            sub.has_side = true;
            ++tracked_count_;
        }
        if (!sub.has_srv) {
            sub.has_srv = true;
            ++tracked_srv_count_;
        }
        sub.side = Side::TwinNewer;
        sub.srv = SrvState::Stale;
        sub.gen = next_gen_++;
    }
    // Something wrote the depth plane of the given subresources (a render pass with depth writes, a
    // clear, a copy or an upload): the twin is behind. A count of 0 means "all remaining". A twin
    // with pending writes keeps them (they are flushed first by the caller).
    void note_depth_written(uint32_t texture, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                            uint32_t layers) {
        const uint64_t gen = next_gen_++;
        TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return;
        }
        for (SubEntry& sub : tex->subs) {
            if (!in_range(sub.sub, base_mip, mips, base_layer, layers)) {
                continue;
            }
            bool touched = false;
            if (sub.has_side) {
                if (sub.side == Side::Synced) {
                    sub.side = Side::Stale;
                }
                touched = true;
            }
            if (sub.has_srv) {
                sub.srv = SrvState::Stale;
                touched = true;
            }
            if (touched) {
                sub.gen = gen;
            }
        }
    }
    // Mip 0 / layer 0 only.
    void note_depth_written(uint32_t texture) { note_depth_written(texture, 0, 1, 0, 1); }
    // Every subresource of the texture.
    void note_depth_written_all(uint32_t texture) { note_depth_written(texture, 0, 0, 0, 0); }

    // ClearDepthStencilView synchronization: only clears with kClearFlagDepth (D3D12_CLEAR_FLAG_DEPTH)
    // modify the depth plane; stencil-only clears leave depth twin state untouched. A full-subresource
    // depth clear replaces every texel (discarding stale/pending twin state to Stale); a partial-rect
    // clear preserves pending TwinNewer writes so the caller flushes them before clearing.
    void note_depth_cleared(uint32_t texture, uint32_t clear_flags, uint32_t base_mip, uint32_t mips,
                            uint32_t base_layer, uint32_t layers, bool full_subresource = true) {
        if ((clear_flags & kClearFlagDepth) == 0u) {
            return;
        }
        if (!full_subresource) {
            note_depth_written(texture, base_mip, mips, base_layer, layers);
            return;
        }
        const uint64_t gen = next_gen_++;
        TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return;
        }
        for (SubEntry& sub : tex->subs) {
            if (!in_range(sub.sub, base_mip, mips, base_layer, layers)) {
                continue;
            }
            bool touched = false;
            if (sub.has_side) {
                sub.side = Side::Stale;
                touched = true;
            }
            if (sub.has_srv) {
                sub.srv = SrvState::Stale;
                touched = true;
            }
            if (touched) {
                sub.gen = gen;
            }
        }
    }

    // CopyTextureRegion / CopyResource / ResolveSubresource targeting a depth texture.
    void note_depth_copied(uint32_t texture, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                           uint32_t layers) {
        note_depth_written(texture, base_mip, mips, base_layer, layers);
    }

    // Subresources whose twin holds writes the depth plane has not received yet (a copy out of the
    // depth texture must flush these first). Sorted deterministically by (layer, mip).
    std::vector<Sub> pending_out(uint32_t texture) const {
        return pending_out(texture, 0, 0, 0, 0);
    }
    std::vector<Sub> pending_out(uint32_t texture, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                                 uint32_t layers) const {
        std::vector<Sub> out;
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return out;
        }
        // tex->subs is kept sorted by (layer, mip), so collected entries are already sorted.
        for (const SubEntry& sub : tex->subs) {
            if (sub.has_side && sub.side == Side::TwinNewer &&
                in_range(sub.sub, base_mip, mips, base_layer, layers)) {
                out.push_back(sub.sub);
            }
        }
        return out;
    }
    bool has_pending_out(uint32_t texture) const { return has_pending_out(texture, 0, 0, 0, 0); }
    bool has_pending_out(uint32_t texture, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                         uint32_t layers) const {
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return false;
        }
        for (const SubEntry& sub : tex->subs) {
            if (sub.has_side && sub.side == Side::TwinNewer &&
                in_range(sub.sub, base_mip, mips, base_layer, layers)) {
                return true;
            }
        }
        return false;
    }

    // Computes which subresources of `texture` in [base_mip, +mips) x [base_layer, +layers) need
    // synchronization before an SRV samples the depth target. Counts of 0 mean "all tracked
    // remaining subresources".
    SrvSyncPlan plan_srv_read(uint32_t texture, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                              uint32_t layers) const {
        SrvSyncPlan plan;
        const TextureEntry* tex = find_texture(texture);

        // Bounded explicit subresource range: enumerate every (mip, layer) in sorted (layer, mip)
        // order, advancing a single cursor through tex->subs with zero hash lookups or set allocs.
        if (mips > 0 && layers > 0 && mips <= 64u && layers <= 2048u) {
            if (tex == nullptr) {
                plan.refresh_depth_to_srv.reserve(static_cast<size_t>(mips) * layers);
                for (uint32_t l = 0; l < layers; ++l) {
                    for (uint32_t m = 0; m < mips; ++m) {
                        plan.refresh_depth_to_srv.push_back(Sub{base_mip + m, base_layer + l});
                    }
                }
                return plan;
            }
            const auto& subs = tex->subs;
            size_t cur = lower_bound_sub(subs, base_mip, base_layer);
            for (uint32_t l = 0; l < layers; ++l) {
                const uint32_t layer = base_layer + l;
                for (uint32_t m = 0; m < mips; ++m) {
                    const uint32_t mip = base_mip + m;
                    const Sub target{mip, layer};
                    while (cur < subs.size() && subs[cur].sub < target) {
                        ++cur;
                    }
                    if (cur < subs.size() && subs[cur].sub == target) {
                        const SubEntry& e = subs[cur];
                        if (e.has_side && e.side == Side::TwinNewer) {
                            // Flushing twin -> depth leaves both depth and SRV twin equal.
                            plan.flush_twin_to_depth.push_back(target);
                        } else if (!e.has_srv || e.srv != SrvState::Synced) {
                            plan.refresh_depth_to_srv.push_back(target);
                        }
                    } else {
                        plan.refresh_depth_to_srv.push_back(target);
                    }
                }
            }
            return plan;
        }

        // Open-ended range (0 or unbounded sentinel): inspect all tracked subresources in range.
        // tex->subs is already sorted by (layer, mip), so both output vectors stay sorted with
        // zero temporary sets or sorts.
        if (tex == nullptr) {
            return plan;
        }
        for (const SubEntry& e : tex->subs) {
            if (!in_range(e.sub, base_mip, mips, base_layer, layers)) {
                continue;
            }
            if (e.has_side && e.side == Side::TwinNewer) {
                plan.flush_twin_to_depth.push_back(e.sub);
            } else if ((e.has_side || e.has_srv) && (!e.has_srv || e.srv != SrvState::Synced)) {
                plan.refresh_depth_to_srv.push_back(e.sub);
            }
        }
        return plan;
    }

    // Applies a previously computed SrvSyncPlan once its flush/refresh passes have been emitted.
    void apply_srv_sync(uint32_t texture, const SrvSyncPlan& plan) {
        for (const Sub& s : plan.flush_twin_to_depth) {
            note_copied_out(texture, s.mip, s.layer);
        }
        for (const Sub& s : plan.refresh_depth_to_srv) {
            note_srv_synced(texture, s.mip, s.layer);
        }
    }

    uint64_t write_generation(uint32_t texture, uint32_t mip = 0, uint32_t layer = 0) const {
        const TextureEntry* tex = find_texture(texture);
        if (tex == nullptr) {
            return 0;
        }
        const SubEntry* sub = find_sub(*tex, mip, layer);
        return sub != nullptr ? sub->gen : 0;
    }

    void forget(uint32_t texture) {
        const auto it = std::lower_bound(textures_.begin(), textures_.end(), texture,
                                         [](const TextureEntry& e, uint32_t id) { return e.texture < id; });
        if (it == textures_.end() || it->texture != texture) {
            return;
        }
        for (const SubEntry& sub : it->subs) {
            if (sub.has_side) {
                --tracked_count_;
            }
            if (sub.has_srv) {
                --tracked_srv_count_;
            }
        }
        textures_.erase(it);
    }
    void reset() {
        textures_.clear();
        tracked_count_ = 0;
        tracked_srv_count_ = 0;
        next_gen_ = 1;
    }
    // Tracked subresources over all textures (compute twin map).
    size_t tracked() const { return tracked_count_; }
    // Tracked depth-as-SRV subresources over all textures.
    size_t tracked_srv() const { return tracked_srv_count_; }

private:
    struct SubEntry {
        Sub sub{};
        Side side = Side::Stale;
        SrvState srv = SrvState::Stale;
        bool has_side = false;
        bool has_srv = false;
        uint32_t twin_id = 0;
        uint64_t gen = 0;
    };
    struct TextureEntry {
        uint32_t texture = 0;
        std::vector<SubEntry> subs;  // sorted ascending by Sub (layer, mip)
    };

    static bool in_range(const Sub& sub, uint32_t base_mip, uint32_t mips, uint32_t base_layer,
                         uint32_t layers) noexcept {
        return sub.mip >= base_mip && (mips == 0 || sub.mip - base_mip < mips) &&
               sub.layer >= base_layer && (layers == 0 || sub.layer - base_layer < layers);
    }

    static size_t lower_bound_sub(const std::vector<SubEntry>& subs, uint32_t mip, uint32_t layer) noexcept {
        const Sub target{mip, layer};
        const auto it = std::lower_bound(subs.begin(), subs.end(), target,
                                         [](const SubEntry& e, const Sub& t) { return e.sub < t; });
        return static_cast<size_t>(it - subs.begin());
    }

    const TextureEntry* find_texture(uint32_t texture) const noexcept {
        const auto it = std::lower_bound(textures_.begin(), textures_.end(), texture,
                                         [](const TextureEntry& e, uint32_t id) { return e.texture < id; });
        return (it != textures_.end() && it->texture == texture) ? &(*it) : nullptr;
    }

    TextureEntry* find_texture(uint32_t texture) noexcept {
        const auto it = std::lower_bound(textures_.begin(), textures_.end(), texture,
                                         [](const TextureEntry& e, uint32_t id) { return e.texture < id; });
        return (it != textures_.end() && it->texture == texture) ? &(*it) : nullptr;
    }

    static const SubEntry* find_sub(const TextureEntry& tex, uint32_t mip, uint32_t layer) noexcept {
        const size_t idx = lower_bound_sub(tex.subs, mip, layer);
        return (idx < tex.subs.size() && tex.subs[idx].sub.mip == mip && tex.subs[idx].sub.layer == layer)
                   ? &tex.subs[idx]
                   : nullptr;
    }

    SubEntry& get_or_create_sub(uint32_t texture, uint32_t mip, uint32_t layer) {
        auto tit = std::lower_bound(textures_.begin(), textures_.end(), texture,
                                    [](const TextureEntry& e, uint32_t id) { return e.texture < id; });
        if (tit == textures_.end() || tit->texture != texture) {
            tit = textures_.insert(tit, TextureEntry{texture, {}});
        }
        const Sub target{mip, layer};
        auto sit = std::lower_bound(tit->subs.begin(), tit->subs.end(), target,
                                    [](const SubEntry& e, const Sub& t) { return e.sub < t; });
        if (sit == tit->subs.end() || !(sit->sub == target)) {
            SubEntry fresh;
            fresh.sub = target;
            sit = tit->subs.insert(sit, fresh);
        }
        return *sit;
    }

    std::vector<TextureEntry> textures_;  // sorted ascending by texture id
    size_t tracked_count_ = 0;
    size_t tracked_srv_count_ = 0;
    uint64_t next_gen_ = 1;
};

}  // namespace playgta6::gpu::bridge
