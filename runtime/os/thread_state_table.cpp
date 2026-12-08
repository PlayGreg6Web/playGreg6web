#include "os/thread_state_table.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/threading.h>
#endif

namespace playgta6::os::thread_state {

namespace {

struct Header {
    uint32_t magic;
    uint32_t version;
    uint32_t slot_count;
    uint32_t slot_bytes;
    uint32_t stack_bytes;
    uint32_t slots_high_water;
    uint32_t overflow;
    uint32_t pad0;
    double coordinator_heartbeat_ms;
    uint32_t coordinator_activity;
    uint32_t pad1;
    double coordinator_activity_since_ms;
    uint64_t readback_issued;
    uint64_t readback_done_counter_addr;
    double created_ms;
    uint64_t fault_context_table;  // guest/fault_context.h
    uint8_t reserved[kHeaderBytes - 88];
};

struct Slot {
    uint32_t tid;
    uint32_t state;
    uint32_t guest_tid;
    uint32_t flags;
    uint64_t object;
    uint64_t caller;
    double state_since_ms;
    double progress_ms;
    uint64_t futex_addr;
    double futex_since_ms;
    uint64_t guest_entry;
    uint32_t transitions;
    uint32_t futex_waits;
    char kind[kKindBytes];
    char name[kNameBytes];
    char stack[kStackBytes];
};

struct alignas(64) Table {
    Header header;
    Slot slots[kSlotCount];
};

static_assert(sizeof(Header) == kHeaderBytes, "thread state header layout");
static_assert(sizeof(Slot) == kSlotBytes, "thread state slot layout");
static_assert(offsetof(Header, coordinator_heartbeat_ms) == 32 && offsetof(Header, coordinator_activity) == 40 &&
                  offsetof(Header, coordinator_activity_since_ms) == 48 && offsetof(Header, readback_issued) == 56 &&
                  offsetof(Header, readback_done_counter_addr) == 64 && offsetof(Header, created_ms) == 72 &&
                  offsetof(Header, fault_context_table) == 80,
              "thread state header offsets are read by web/telemetry/thread_state_poller.js");
static_assert(offsetof(Slot, object) == 16 && offsetof(Slot, state_since_ms) == 32 && offsetof(Slot, futex_addr) == 48 &&
                  offsetof(Slot, guest_entry) == 64 && offsetof(Slot, transitions) == 72 && offsetof(Slot, kind) == 80 &&
                  offsetof(Slot, name) == 96 && offsetof(Slot, stack) == 128,
              "thread state slot offsets are read by web/telemetry/thread_state_poller.js");

Table g_table;
std::atomic<uint32_t> g_next_tid{1};
#ifdef __EMSCRIPTEN__
CachedWallClock g_cached_clock;
thread_local uint32_t t_clock_ops = 0;
thread_local double t_last_hb = 0.0;
#endif

double system_now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count();
}

template <typename T>
void put(T& field, T value) noexcept {
    std::atomic_ref<T>(field).store(value, std::memory_order_relaxed);
}

template <typename T>
T get(T& field) noexcept {
    return std::atomic_ref<T>(field).load(std::memory_order_relaxed);
}

void copy_text(char* dst, size_t cap, const char* src) noexcept {
    size_t n = 0;
    if (src != nullptr) {
        for (; n + 1 < cap && src[n] != '\0'; ++n) {
            dst[n] = src[n];
        }
    }
    std::memset(dst + n, 0, cap - n);
}

Header& header() noexcept {
    Header& h = g_table.header;
    if (get(h.magic) != kMagic) {
        put(h.version, kVersion);
        put(h.slot_count, kSlotCount);
        put(h.slot_bytes, kSlotBytes);
        put(h.stack_bytes, kStackBytes);
        put(h.created_ms, refresh_clock_ms());
        std::atomic_ref<uint32_t>(h.magic).store(kMagic, std::memory_order_release);
    }
    return h;
}

struct ThreadSlot {
    int index = -1;
    bool dead = false;
    bool sliced = false;  // the last futex wait returned only because its slice ended
    uintptr_t futex_addr = 0;

    ~ThreadSlot() {
        if (index >= 0) {
            Slot& s = g_table.slots[index];
            put(s.state, static_cast<uint32_t>(State::Free));
            put(s.futex_addr, uint64_t{0});
            std::atomic_ref<uint32_t>(s.tid).store(0, std::memory_order_release);
        }
        index = -1;
        dead = true;
    }
};

thread_local ThreadSlot t_slot;

int claim() noexcept {
    if (t_slot.index >= 0 || t_slot.dead) {
        return t_slot.index;
    }
    Header& h = header();
    const uint32_t tid = g_next_tid.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t i = 0; i < kSlotCount; ++i) {
        Slot& s = g_table.slots[i];
        uint32_t expected = 0;
        if (std::atomic_ref<uint32_t>(s.tid).compare_exchange_strong(expected, tid, std::memory_order_acq_rel,
                                                                    std::memory_order_relaxed)) {
            const double now = refresh_clock_ms();
            uint32_t flags = 0;
#ifdef __EMSCRIPTEN__
            if (emscripten_is_main_runtime_thread()) {
                flags |= kFlagMainRuntimeThread;
            }
#endif
            put(s.flags, flags);
            put(s.guest_tid, 0u);
            put(s.guest_entry, uint64_t{0});
            put(s.object, uint64_t{0});
            put(s.caller, uint64_t{0});
            put(s.futex_addr, uint64_t{0});
            put(s.transitions, 0u);
            put(s.futex_waits, 0u);
            put(s.state_since_ms, now);
            put(s.progress_ms, now);
            copy_text(s.kind, kKindBytes, nullptr);
            copy_text(s.name, kNameBytes, nullptr);
            s.stack[0] = '\0';
            put(s.state, static_cast<uint32_t>(State::Running));
            uint32_t hw = get(h.slots_high_water);
            while (i + 1 > hw && !std::atomic_ref<uint32_t>(h.slots_high_water).compare_exchange_weak(hw, i + 1)) {
            }
            t_slot.index = static_cast<int>(i);
            return t_slot.index;
        }
    }
    std::atomic_ref<uint32_t>(h.overflow).fetch_add(1, std::memory_order_relaxed);
    t_slot.dead = true;  // no slot: stop trying on every wait
    return -1;
}

}  // namespace

double refresh_clock_ms() noexcept {
#ifdef __EMSCRIPTEN__
    return g_cached_clock.publish(system_now_ms());
#else
    return system_now_ms();
#endif
}

double now_ms() noexcept {
#ifdef __EMSCRIPTEN__
    return g_cached_clock.read(get(g_table.header.coordinator_heartbeat_ms), t_clock_ops, t_last_hb,
                               system_now_ms);
#else
    return system_now_ms();
#endif
}

Scope::Scope(State state, const char* kind, uint64_t object, uint64_t caller) noexcept
    : slot_(claim()), prev_state_(0), prev_object_(0), prev_caller_(0), prev_since_(0), prev_kind_{} {
    if (slot_ < 0) {
        return;
    }
    Slot& s = g_table.slots[slot_];
    prev_state_ = get(s.state);
    prev_object_ = get(s.object);
    prev_caller_ = get(s.caller);
    prev_since_ = get(s.state_since_ms);
    std::memcpy(prev_kind_, s.kind, kKindBytes);
    put(s.object, object);
    put(s.caller, caller);
    put(s.state_since_ms, now_ms());
    copy_text(s.kind, kKindBytes, kind);
    put(s.transitions, get(s.transitions) + 1);
    put(s.state, static_cast<uint32_t>(state));
}

Scope::~Scope() noexcept {
    if (slot_ < 0 || t_slot.index != slot_) {
        return;
    }
    Slot& s = g_table.slots[slot_];
    put(s.state, prev_state_);
    put(s.object, prev_object_);
    put(s.caller, prev_caller_);
    put(s.state_since_ms, prev_since_);
    std::memcpy(s.kind, prev_kind_, kKindBytes);
    put(s.progress_ms, now_ms());
    put(s.transitions, get(s.transitions) + 1);
}

void set_identity(uint32_t guest_tid, uint64_t guest_entry) noexcept {
    const int i = claim();
    if (i < 0) {
        return;
    }
    Slot& s = g_table.slots[i];
    put(s.guest_tid, guest_tid);
    if (guest_entry != 0) {
        put(s.guest_entry, guest_entry);
    }
}

void set_name(const char* name) noexcept {
    const int i = claim();
    if (i >= 0) {
        copy_text(g_table.slots[i].name, kNameBytes, name);
    }
}

void futex_begin(uintptr_t addr, bool continuing) noexcept {
    const int i = claim();
    if (i < 0) {
        return;
    }
    Slot& s = g_table.slots[i];
    if (!continuing) {
        put(s.futex_since_ms, now_ms());
        put(s.flags, get(s.flags) & ~kFlagStackValid);
        put(s.futex_waits, get(s.futex_waits) + 1);
    }
    put(s.futex_addr, static_cast<uint64_t>(addr));
    t_slot.futex_addr = addr;
}

void futex_end(bool sliced) noexcept {
    t_slot.sliced = sliced;
    if (t_slot.index < 0) {
        return;
    }
    // A sliced wait keeps its start time for the caller's next wait on the same address, but the row
    // shows no wait in between, so a caller that leaves after the slice is not reported as parked.
    Slot& s = g_table.slots[t_slot.index];
    put(s.futex_addr, uint64_t{0});
    if (!sliced) {
        put(s.progress_ms, now_ms());
    }
}

bool futex_continues(uintptr_t addr) noexcept {
    return t_slot.sliced && t_slot.futex_addr == addr;
}

char* stack_buffer() noexcept {
    if (t_slot.index < 0) {
        return nullptr;
    }
    Slot& s = g_table.slots[t_slot.index];
    return (get(s.flags) & kFlagStackValid) != 0 ? nullptr : s.stack;
}

void mark_stack_valid() noexcept {
    if (t_slot.index >= 0) {
        Slot& s = g_table.slots[t_slot.index];
        s.stack[kStackBytes - 1] = '\0';
        put(s.flags, get(s.flags) | kFlagStackValid);
    }
}

void note_readback_issued(uint64_t issued, const void* done_counter) noexcept {
    Header& h = header();
    put(h.readback_issued, issued);
    put(h.readback_done_counter_addr, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(done_counter)));
}

int current_slot() noexcept {
    return claim();
}

void set_fault_context_table(const void* table) noexcept {
    put(header().fault_context_table, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(table)));
}

const uint8_t* table() noexcept {
    (void)header();
    return reinterpret_cast<const uint8_t*>(&g_table);
}

size_t table_bytes() noexcept {
    return sizeof(Table);
}

}  // namespace playgta6::os::thread_state

#ifdef __EMSCRIPTEN__
// The page's poller maps the table once: address in linear memory (layout in os/thread_state_table.h).
extern "C" EMSCRIPTEN_KEEPALIVE const uint8_t* playgta6_thread_state_table(void) {
    return playgta6::os::thread_state::table();
}
#endif
