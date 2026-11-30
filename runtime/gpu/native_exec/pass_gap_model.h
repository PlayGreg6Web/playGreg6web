// Native executor: render pass boundary census (#663). Each explicit BeginRenderPass is classified by what
// separates it from the previous explicit pass's end, and each explicit pass by whether it drew anything, to
// size what a lazy begin / deferred end could save. Measurement only: it decides nothing. Pure logic.
#pragma once

#include <array>
#include <cstdint>

namespace playgta6::gpu::native_exec {

// An explicit pass's attachments (zero texture ids: absent).
struct PassSig {
    struct Att {
        uint32_t texture_id = 0;
        uint32_t mip = 0, layer = 0;
        uint8_t fmt = 0;
        bool swapchain = false;
        bool operator==(const Att&) const = default;
    };
    uint32_t color_count = 0;
    std::array<Att, 8> colors{};
    Att ds{};
    bool depth_read_only = false, stencil_read_only = false;
    bool any_clear = false;    // a color or depth / stencil attachment is cleared at begin
    bool any_discard = false;  // ... or stored as Discard at end
    bool operator==(const PassSig& o) const {
        if (color_count != o.color_count || !(ds == o.ds) || depth_read_only != o.depth_read_only ||
            stencil_read_only != o.stencil_read_only)
            return false;
        for (uint32_t i = 0; i < color_count && i < 8; ++i)
            if (!(colors[i] == o.colors[i])) return false;
        return true;
    }
};

// What came between the previous explicit pass's end and this begin (the first that applies, in this order).
enum class PassGap : uint8_t {
    First,          // no explicit pass ended before in this encoder
    EncoderBreak,   // the previous one ended in another command encoder (submit / read-back flush / present)
    Copy,           // a read-back, texture copy or query resolve
    Compute,        // a compute pipeline or dispatch
    ImplicitRender, // a draw / pipeline outside an explicit pass (the swapchain pass)
    AttachmentChange,  // nothing but state commands, different attachments
    SameClear,      // nothing but state commands, same attachments, but this pass clears one
    Mergeable,      // nothing but state commands, same attachments, every attachment loads
    Count
};
constexpr const char* kPassGapNames[static_cast<size_t>(PassGap::Count)] = {
    "first", "encoder_break", "copy", "compute", "implicit_render", "attachment_change", "same_clear", "mergeable"};

// Explicit passes by what was encoded inside them.
enum class PassBody : uint8_t {
    Draws,          // at least one draw
    EmptyClear,     // no draw, clears an attachment (a clear-only pass)
    EmptyDiscard,   // no draw, no clear, discards an attachment
    EmptyNoop,      // no draw, loads and stores everything: a no-op
    Count
};
constexpr const char* kPassBodyNames[static_cast<size_t>(PassBody::Count)] = {"draws", "empty_clear", "empty_discard",
                                                                               "empty_noop"};

struct PassGapCensus {
    std::array<uint64_t, static_cast<size_t>(PassGap::Count)> gaps{};
    std::array<uint64_t, static_cast<size_t>(PassBody::Count)> bodies{};
    uint64_t compute_inside = 0;  // explicit passes a dispatch broke open (the render pass ends before it)

    // Between passes: what the stream did since the last explicit end.
    bool open = false;
    bool have_prev = false;
    PassSig prev;
    uint64_t prev_encoder = 0;
    bool gap_copy = false, gap_compute = false, gap_render = false;
    // Inside the open pass.
    PassSig cur;
    uint32_t draws = 0;
    bool broke = false;

    PassGap begin(const PassSig& s, uint64_t encoder) {
        if (open) end(encoder);  // a begin without an end: the stream's next begin closes it
        PassGap g;
        if (!have_prev) g = PassGap::First;
        else if (encoder != prev_encoder) g = PassGap::EncoderBreak;
        else if (gap_copy) g = PassGap::Copy;
        else if (gap_compute) g = PassGap::Compute;
        else if (gap_render) g = PassGap::ImplicitRender;
        else if (!(s == prev)) g = PassGap::AttachmentChange;
        else if (s.any_clear) g = PassGap::SameClear;
        else g = PassGap::Mergeable;
        ++gaps[static_cast<size_t>(g)];
        open = true;
        cur = s;
        draws = 0;
        broke = false;
        return g;
    }
    void end(uint64_t encoder) {
        if (!open) return;
        open = false;
        PassBody b = draws ? PassBody::Draws
                     : cur.any_clear ? PassBody::EmptyClear
                     : cur.any_discard ? PassBody::EmptyDiscard
                                       : PassBody::EmptyNoop;
        ++bodies[static_cast<size_t>(b)];
        if (broke) ++compute_inside;
        have_prev = true;
        prev = cur;
        prev_encoder = encoder;
        gap_copy = gap_compute = gap_render = false;
    }
    void draw() {
        if (open) ++draws;
        else gap_render = true;
    }
    void render_state() {  // SetPipeline outside an explicit pass opens the swapchain pass
        if (!open) gap_render = true;
    }
    void compute() {
        if (open) broke = true;
        else gap_compute = true;
    }
    void copy() { gap_copy = true; }  // read-backs and copies end the open pass too; they count for the next gap
};

}  // namespace playgta6::gpu::native_exec
