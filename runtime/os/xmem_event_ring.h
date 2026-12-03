#pragma once
// XMem event ring (#2419): a fixed-size ring of the events that decide what a guest load of a
// MEM_PHYSICAL window slot sees, for one burst of streaming: window pages mapped / unmapped /
// aliased, XMem pages mapped / unmapped per slot (and how: out of the lock, under it, in place),
// in-place fills, writes into physical pages, and DirectStorage deliveries into window memory
// (begin / end, and whether the window still showed the memory the delivery wrote).
//
// Off by default (boot option `xmem_ring_start_ms`: record from that many ms after enable()).
// Dumped as `[xmem-ring] {...}` log lines for one address when a probe with `ring=REG` hits
// (guest/guest_probe.h), and its tail at a guest fault. Addresses, sizes and handles only.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace playgta6::os::xmem_ring {

enum class Kind : uint8_t {
    WinMap,     // window page shown: a = window VA, b = host page, c = bytes, d = 1 alias
    WinUnmap,   // window page unmapped (kTrapDelta): a = window VA, c = bytes
    XMap,       // XMem page mapped at a slot: a = arena VA, b = window VA (0: none), c = handle, d = Shape
    XUnmap,     // XMem slot unmapped: a = arena VA, b = window VA, c = handle, d = Shape
    Fill,       // in-place fill of a committed slot: a = arena VA, c = bytes
    PhysWrite,  // bytes written into a physical page: a = home arena VA, b = first window slot, c = handle,
                // d = offset << 32 | bytes
    DsBegin,    // DirectStorage delivery starts: a = destination VA, b = host pointer (0: by slot), c = bytes,
                // d = 1 physical pages
    DsEnd,      // the delivery finished: same fields
    DsStale,    // the delivery wrote memory the window no longer shows at its destination: a = destination VA,
                // b = host pointer written, c = bytes, d = host the window shows now
    Reloc,      // a window run page moved (O29 relocation): a = window VA, b = old host, c = new host,
                // d = bytes that differ between old and new right after the switch (a store lost in the old
                // frame, or one already made through the new mapping)
    Retire,     // a relocated page's old frame is freed for reuse: a = window VA it served, b = frame arena VA
};

// How an XMap / XUnmap went (XMem map_slot_* paths).
enum Shape : uint64_t {
    kShapeFast = 1,        // data work outside the lock (R40)
    kShapeLocked = 2,      // under the lock
    kShapeInPlace = 4,     // remap in place: the slot stayed shown (docs/XMEM_REMAP.md)
};

struct Event {
    uint64_t seq = 0;  // 1-based publish order; 0: empty or being written
    uint64_t ns = 0;   // steady clock
    uint64_t a = 0, b = 0, c = 0, d = 0;
    uint32_t thread = 0;
    Kind kind = Kind::WinMap;
};

// Allocates the ring (`capacity` rounded up to a power of 2) and the per-slot history and records
// events from `start_after_ms` after this call. Calling it again resets both.
void enable(uint64_t start_after_ms, size_t capacity = size_t{1} << 16);
void disable();
// Whether events are recorded right now (one relaxed load while off).
bool active() noexcept;
// Records one event in the ring and, for the 64 KiB window slots of [win_va, win_va + win_len)
// (at most 256), in each slot's own short history, so a slot's last events survive a busy burst.
void record(Kind kind, uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0, uint64_t win_va = 0,
            uint64_t win_len = 0) noexcept;

// The ring's kept events, oldest first (torn slots skipped).
std::vector<Event> snapshot();
// The last events recorded for the window slot of `win_va`, oldest first.
std::vector<Event> slot_history(uint64_t win_va);
inline constexpr size_t kSlotHistory = 16;
const char* kind_name(Kind kind);
// One JSON object (no newline); `now_ns` (steady clock) and `now_boot_ms` turn `ns` into boot ms.
std::string format_event(const Event& e, uint64_t now_ns, uint64_t now_boot_ms);
uint64_t now_ns() noexcept;

// Logs the history of `va`'s window slot (and the slot before it) and the last `tail` ring events,
// one `[xmem-ring]` line each. Returns the number of lines. `why` names the trigger (probe name,
// "fault").
size_t dump(uint64_t va, size_t tail, const std::string& why, uint64_t now_boot_ms);

}  // namespace playgta6::os::xmem_ring
