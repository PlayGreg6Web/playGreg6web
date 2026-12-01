// Native executor: how many compute <-> render pass switches a bounded reordering window WOULD remove
// (#663, measurement only; nothing is reordered). Heavy frames alternate ~1 compute and ~1 render pass
// (95% of render passes begin right after a dispatch), so almost every pass boundary is forced by WebGPU.
// Moving a guest render pass back over compute work it does not depend on (so it joins an earlier pass
// with the same attachments), or a compute run back over render passes (so it joins an earlier compute
// pass), removes a Begin / End pair each time.
//
// Units, in stream order: a render unit is one guest render pass (BeginRenderPass .. EndRenderPass with
// its draws), a compute unit one run of dispatches between two render passes. Each carries its access
// set: every resource its draws / dispatches can read or write (bind groups, vertex / index / indirect
// buffers, attachments). A segment is the span between two barriers (read-back, copy, query resolve,
// encoder break / present): nothing moves across one.
//
// Placement (greedy, per unit as it completes): scan the segment's groups from the newest back, at most
// `window` of them. The unit joins the first group of its kind it may join (compute: any compute group;
// render: same attachment key, the unit loads every attachment, the group stores every one, and the
// union stays a valid render pass usage scope). Every group it passes on the way must be independent:
// no resource range both touch where either writes. An unknown access set (a binding the executor
// cannot resolve) never moves and is never passed. Dispatch order among themselves and draw order among
// themselves are kept, so the result is the guest's order whenever the dependencies say it is visible.
// Pure; no GPU involved.
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/native_exec/binding_access_model.h"

namespace playgta6::gpu::native_exec {

// One resource a draw / dispatch can touch. Buffers: the byte range [lo, hi). Textures: the subresources.
struct RwAccess {
    const void* res = nullptr;  // the Dawn buffer / texture identity
    bool texture = false;
    bool write = false;
    bool attachment = false;  // a render attachment of the unit's pass (not a binding)
    uint64_t lo = 0, hi = UINT64_MAX;
    uint64_t hi_tight = UINT64_MAX;  // buffers: the end of the bound range the descriptor names (a tighter guess than `hi`)
    uint32_t mip_base = 0, mip_count = UINT32_MAX, layer_base = 0, layer_count = UINT32_MAX;
    uint8_t aspects = 3;  // bit 0 colour / depth, bit 1 stencil
};

inline bool rw_spans(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
    const uint64_t ae = an > UINT64_MAX - a ? UINT64_MAX : a + an, be = bn > UINT64_MAX - b ? UINT64_MAX : b + bn;
    return a < be && b < ae;
}
inline bool rw_tex_touch(const RwAccess& a, const RwAccess& b) {
    return (a.aspects & b.aspects) && rw_spans(a.mip_base, a.mip_count, b.mip_base, b.mip_count) &&
           rw_spans(a.layer_base, a.layer_count, b.layer_base, b.layer_count);
}
// A data hazard (read-after-write, write-after-read, write-after-write) on overlapping bytes / subresources.
// tight: buffers compare their descriptor ranges (hi_tight) instead of running to the end of the buffer.
inline bool rw_hazard(const RwAccess& a, const RwAccess& b, bool tight = false) {
    if (a.res != b.res || a.texture != b.texture || !a.res || !(a.write || b.write)) return false;
    if (a.texture) return rw_tex_touch(a, b);
    return tight ? a.lo < b.hi_tight && b.lo < a.hi_tight : a.lo < b.hi && b.lo < a.hi;
}
// What a binding really does under the pipeline that runs (binding_access_model.h): a binding the shader never
// names is no access at all (false), one it only reads is a read even where the layout declares read_write;
// anything else stays as the layout declares it.
inline bool rw_refine(RwAccess& a, BindingAccess how) {
    if (how == BindingAccess::Unreferenced) return false;
    if (how == BindingAccess::Read) a.write = false;
    return true;
}
// Why a bind group set by the stream has no usable access set. The recorded descriptor (`desc`) is the group's
// resource list: it also covers a group that has no Dawn object (over a per-stage limit: the remap binds from
// the descriptor) and one whose created-group record is gone (BgInfo is capped / purged), so neither of those
// is a gap. Only a view the created group binds that is traced to no texture is, unless the descriptor names
// the textures behind its derived views (depth / norm16 twins, a stencil view: `derived_reads`).
enum class ReorderGroupGap : uint8_t { None, Invalid, NoDescriptor, EntryViewUntraced };
inline ReorderGroupGap reorder_group_gap(bool invalid, bool has_desc, bool has_info, uint32_t untraced_entry_views,
                                         bool derived_reads) {
    if (invalid) return ReorderGroupGap::Invalid;
    if (!has_desc) return ReorderGroupGap::NoDescriptor;
    if (has_info && untraced_entry_views && !derived_reads) return ReorderGroupGap::EntryViewUntraced;
    return ReorderGroupGap::None;
}
// Two uses one render pass cannot hold (Dawn's usage scope: a buffer is tracked whole, a texture per
// subresource): a writable binding against any other use, or an attachment against a binding.
inline bool rw_scope_conflict(const RwAccess& a, const RwAccess& b) {
    if (a.res != b.res || a.texture != b.texture || !a.res) return false;
    if (a.texture && !rw_tex_touch(a, b)) return false;
    if (a.attachment && b.attachment) return false;
    if (a.attachment != b.attachment) return true;
    return a.write != b.write;
}

struct ReorderStats {
    uint64_t frames = 0, segments = 0;
    uint64_t draws = 0, dispatches = 0;
    uint64_t render_units = 0, compute_units = 0;  // passes today (guest render passes, compute runs)
    uint64_t render_joined = 0, compute_joined = 0;  // units folded into an earlier group: passes removed
    uint64_t render_joined_adjacent = 0;  // ... of them with nothing in between (no reordering needed)
    uint64_t unknown_units = 0;
    // Why a unit that found no group to join stopped scanning.
    uint64_t stop_dependency = 0, stop_unknown = 0, stop_window = 0, stop_segment = 0;
    uint64_t switches_before = 0, switches_after = 0;  // compute <-> render transitions inside segments

    uint64_t passes_before() const { return render_units + compute_units; }
    uint64_t passes_removed() const { return render_joined + compute_joined; }
    ReorderStats& operator+=(const ReorderStats& o) {
        frames += o.frames; segments += o.segments; draws += o.draws; dispatches += o.dispatches;
        render_units += o.render_units; compute_units += o.compute_units;
        render_joined += o.render_joined; compute_joined += o.compute_joined;
        render_joined_adjacent += o.render_joined_adjacent; unknown_units += o.unknown_units;
        stop_dependency += o.stop_dependency; stop_unknown += o.stop_unknown;
        stop_window += o.stop_window; stop_segment += o.stop_segment;
        switches_before += o.switches_before; switches_after += o.switches_after;
        return *this;
    }
};

class ReorderWindow {
public:
    // window: groups scanned back per unit (0 = the whole segment). ignore_hazards: the upper bound
    // (attachment keys, load / store ops and segments still apply; dependencies do not).
    // tight_ranges: hazards compare the descriptor's buffer ranges, not "to the end of the buffer".
    explicit ReorderWindow(uint32_t window = 16, bool ignore_hazards = false, bool tight_ranges = false)
        : window_(window), ignore_hazards_(ignore_hazards), tight_(tight_ranges) {}

    // A guest render pass. key: its attachments (views, formats, read-only flags); loads_all: no attachment
    // is cleared / discarded on load; stores_all: every attachment is stored.
    void begin_render(uint64_t key, bool loads_all, bool stores_all, const std::vector<RwAccess>& attachments) {
        close_unit();
        cur_ = Unit{};
        cur_.open = true;
        cur_.render = true;
        cur_.key = key;
        cur_.loads_all = loads_all;
        cur_.stores_all = stores_all;
        for (const RwAccess& a : attachments) cur_.add(a);
    }
    void end_render() {
        if (cur_.open && cur_.render) close_unit();
    }
    void draw(const std::vector<RwAccess>& acc, bool known) {
        ++frame_.draws;
        if (!cur_.open || !cur_.render) {  // outside an explicit pass (the implicit swapchain pass): pinned
            close_unit();
            cur_ = Unit{};
            cur_.open = true;
            cur_.render = true;
            cur_.known = false;
            close_unit();
            return;
        }
        cur_.known = cur_.known && known;
        for (const RwAccess& a : acc) cur_.add(a);
    }
    void dispatch(const std::vector<RwAccess>& acc, bool known) {
        ++frame_.dispatches;
        if (cur_.open && cur_.render) close_unit();  // a dispatch inside a render pass ends it (not seen in practice)
        if (!cur_.open) {
            cur_ = Unit{};
            cur_.open = true;
            cur_.render = false;
        }
        cur_.known = cur_.known && known;
        for (const RwAccess& a : acc) cur_.add(a);
    }
    // The open unit can neither move nor be passed (an occlusion / timestamp query inside a render pass).
    void pin() {
        if (cur_.open) cur_.known = false;
    }
    // Nothing moves across this point.
    void barrier() {
        close_unit();
        if (!groups_.empty() || seg_units_) ++frame_.segments;
        frame_.switches_after += switches(groups_);
        groups_.clear();
        seg_units_ = 0;
        last_kind_ = -1;
    }
    // A frame ended (present): a barrier, then the frame's numbers go to the totals (and to `heavy` when it
    // drew [heavy_lo, heavy_hi] draws).
    void end_frame(uint64_t heavy_lo = 100, uint64_t heavy_hi = 999) {
        barrier();
        ++frame_.frames;
        total_ += frame_;
        if (frame_.draws >= heavy_lo && frame_.draws <= heavy_hi) heavy_ += frame_;
        frame_ = ReorderStats{};
    }

    const ReorderStats& total() const { return total_; }
    const ReorderStats& heavy() const { return heavy_; }
    const ReorderStats& frame() const { return frame_; }  // the frame in progress
    uint32_t window() const { return window_; }
    bool ignore_hazards() const { return ignore_hazards_; }
    bool tight_ranges() const { return tight_; }

private:
    struct Unit {
        bool open = false, render = false, known = true;
        uint64_t key = 0;
        bool loads_all = false, stores_all = false;
        std::vector<RwAccess> acc;
        void add(const RwAccess& a) {
            for (const RwAccess& o : acc)  // the same use again (a draw rebinding the same group)
                if (o.res == a.res && o.write == a.write && o.attachment == a.attachment && o.lo == a.lo &&
                    o.hi == a.hi && o.hi_tight == a.hi_tight && o.mip_base == a.mip_base && o.mip_count == a.mip_count &&
                    o.layer_base == a.layer_base && o.layer_count == a.layer_count && o.aspects == a.aspects)
                    return;
            acc.push_back(a);
        }
    };
    struct Group {
        bool render = false, known = true;
        uint64_t key = 0;
        bool stores_all = false;
        std::unordered_map<const void*, std::vector<RwAccess>> by_res;
        void add(const Unit& u) {
            known = known && u.known;
            for (const RwAccess& a : u.acc) by_res[a.res].push_back(a);
        }
        template <typename F>
        bool any(const Unit& u, F f) const {
            for (const RwAccess& a : u.acc) {
                auto it = by_res.find(a.res);
                if (it == by_res.end()) continue;
                for (const RwAccess& b : it->second)
                    if (f(a, b)) return true;
            }
            return false;
        }
    };

    static uint64_t switches(const std::vector<Group>& gs) {
        uint64_t n = 0;
        for (size_t i = 1; i < gs.size(); ++i) n += gs[i].render != gs[i - 1].render;
        return n;
    }

    bool joinable(const Group& g, const Unit& u) const {
        if (g.render != u.render) return false;
        if (!u.render) return true;  // dispatches keep their order at the end of the earlier compute pass
        if (!g.known || !u.known || g.key != u.key || !u.loads_all || !g.stores_all) return false;
        return !g.any(u, rw_scope_conflict);
    }

    void close_unit() {
        if (!cur_.open) return;
        Unit u = std::move(cur_);
        cur_ = Unit{};
        (u.render ? frame_.render_units : frame_.compute_units)++;
        if (!u.known) ++frame_.unknown_units;
        const int kind = u.render ? 1 : 0;
        if (last_kind_ >= 0 && last_kind_ != kind) ++frame_.switches_before;
        last_kind_ = kind;
        ++seg_units_;
        place(std::move(u));
    }

    void place(Unit&& u) {
        const size_t n = groups_.size();
        const size_t lim = window_ ? std::min<size_t>(n, window_) : n;
        for (size_t k = 0; k < lim; ++k) {
            Group& g = groups_[n - 1 - k];
            if (joinable(g, u)) {
                if (u.render) {
                    ++frame_.render_joined;
                    if (k == 0) ++frame_.render_joined_adjacent;
                } else {
                    ++frame_.compute_joined;
                }
                if (g.stores_all && u.render) g.stores_all = u.stores_all;
                g.add(u);
                return;
            }
            if (!ignore_hazards_ && (!u.known || !g.known)) {
                ++frame_.stop_unknown;
                append(std::move(u));
                return;
            }
            if (!ignore_hazards_ && g.any(u, [&](const RwAccess& a, const RwAccess& b) { return rw_hazard(a, b, tight_); })) {
                ++frame_.stop_dependency;
                append(std::move(u));
                return;
            }
        }
        if (n) ++(lim < n ? frame_.stop_window : frame_.stop_segment);
        append(std::move(u));
    }

    void append(Unit&& u) {
        Group g;
        g.render = u.render;
        g.key = u.key;
        g.stores_all = u.stores_all;
        g.add(u);
        groups_.push_back(std::move(g));
    }

    uint32_t window_;
    bool ignore_hazards_;
    bool tight_;
    Unit cur_;
    std::vector<Group> groups_;  // the open segment, in the order the reordered stream would encode them
    uint64_t seg_units_ = 0;
    int last_kind_ = -1;
    ReorderStats frame_, total_, heavy_;
};

}  // namespace playgta6::gpu::native_exec
