#include "os/xmem_event_ring.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "os/guest_window.h"
#include "os/os_shim.h"

namespace playgta6::os::xmem_ring {
namespace {

struct Slot {
    std::atomic<uint64_t> seq{0};
    Event e;
};

// A window slot's own history: the last kSlotHistory events of the slot hashed here (a different
// slot hashing here starts it over).
struct Bucket {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    uint64_t slot = 0;  // window slot index + 1; 0: empty
    uint32_t count = 0;
    Event ev[kSlotHistory];
};
constexpr size_t kBuckets = size_t{1} << 14;
constexpr uint64_t kMaxSlotsPerEvent = 256;

struct Ring {
    std::unique_ptr<Slot[]> slots;
    size_t mask = 0;
    std::atomic<uint64_t> head{0};
    std::unique_ptr<Bucket[]> buckets{new Bucket[kBuckets]};
};

Bucket& bucket_of(Ring& ring, uint64_t slot) {
    return ring.buckets[(slot * 0x9E3779B97F4A7C15ull) >> (64 - 14)];
}

void lock_bucket(Bucket& b) {
    while (b.busy.test_and_set(std::memory_order_acquire)) {
    }
}

std::mutex g_config_mutex;
std::atomic<Ring*> g_ring{nullptr};
std::atomic<uint64_t> g_start_ns{UINT64_MAX};  // UINT64_MAX: off

uint32_t this_thread_tag() noexcept {
    thread_local const uint32_t tag =
        static_cast<uint32_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffffffu);
    return tag;
}

}  // namespace

uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void enable(uint64_t start_after_ms, size_t capacity) {
    std::lock_guard<std::mutex> lock(g_config_mutex);
    size_t cap = 1024;
    while (cap < capacity) {
        cap <<= 1;
    }
    g_start_ns.store(UINT64_MAX, std::memory_order_release);
    // An older ring is kept (a recorder may still hold it); only its contents restart.
    Ring* ring = g_ring.load(std::memory_order_acquire);
    if (ring == nullptr || ring->mask + 1 != cap) {
        ring = new Ring;
        ring->slots.reset(new Slot[cap]);
        ring->mask = cap - 1;
        g_ring.store(ring, std::memory_order_release);
    } else {
        for (size_t i = 0; i < cap; ++i) {
            ring->slots[i].seq.store(0, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < kBuckets; ++i) {
            lock_bucket(ring->buckets[i]);
            ring->buckets[i].slot = 0;
            ring->buckets[i].count = 0;
            ring->buckets[i].busy.clear(std::memory_order_release);
        }
        ring->head.store(0, std::memory_order_release);
    }
    g_start_ns.store(now_ns() + start_after_ms * 1000000ull, std::memory_order_release);
}

void disable() {
    g_start_ns.store(UINT64_MAX, std::memory_order_release);
}

bool active() noexcept {
    const uint64_t start = g_start_ns.load(std::memory_order_relaxed);
    return start != UINT64_MAX && now_ns() >= start;
}

void record(Kind kind, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t win_va, uint64_t win_len) noexcept {
    const uint64_t start = g_start_ns.load(std::memory_order_relaxed);
    if (start == UINT64_MAX) [[likely]] {
        return;
    }
    const uint64_t t = now_ns();
    Ring* ring = g_ring.load(std::memory_order_acquire);
    if (t < start || ring == nullptr) {
        return;
    }
    const uint64_t idx = ring->head.fetch_add(1, std::memory_order_relaxed);
    Slot& s = ring->slots[idx & ring->mask];
    s.seq.store(0, std::memory_order_release);
    s.e.ns = t;
    s.e.a = a;
    s.e.b = b;
    s.e.c = c;
    s.e.d = d;
    s.e.thread = this_thread_tag();
    s.e.kind = kind;
    s.e.seq = idx + 1;
    s.seq.store(idx + 1, std::memory_order_release);
    if (win_len == 0 || !guest_window::in_window(win_va)) {
        return;
    }
    Event e;
    e.seq = idx + 1;
    e.ns = t;
    e.a = a;
    e.b = b;
    e.c = c;
    e.d = d;
    e.thread = this_thread_tag();
    e.kind = kind;
    const uint64_t first = win_va >> guest_window::kSlotShift;
    const uint64_t last = std::min((win_va + win_len - 1) >> guest_window::kSlotShift, first + kMaxSlotsPerEvent - 1);
    for (uint64_t slot = first; slot <= last; ++slot) {
        Bucket& bk = bucket_of(*ring, slot);
        lock_bucket(bk);
        if (bk.slot != slot + 1) {
            bk.slot = slot + 1;
            bk.count = 0;
        }
        bk.ev[bk.count % kSlotHistory] = e;
        ++bk.count;
        bk.busy.clear(std::memory_order_release);
    }
}

std::vector<Event> slot_history(uint64_t win_va) {
    std::vector<Event> out;
    Ring* ring = g_ring.load(std::memory_order_acquire);
    if (ring == nullptr || !guest_window::in_window(win_va)) {
        return out;
    }
    const uint64_t slot = win_va >> guest_window::kSlotShift;
    Bucket& bk = bucket_of(*ring, slot);
    lock_bucket(bk);
    if (bk.slot == slot + 1) {
        const uint32_t n = std::min<uint32_t>(bk.count, kSlotHistory);
        for (uint32_t i = bk.count - n; i < bk.count; ++i) {
            out.push_back(bk.ev[i % kSlotHistory]);
        }
    }
    bk.busy.clear(std::memory_order_release);
    return out;
}

std::vector<Event> snapshot() {
    std::vector<Event> out;
    Ring* ring = g_ring.load(std::memory_order_acquire);
    if (ring == nullptr) {
        return out;
    }
    const uint64_t head = ring->head.load(std::memory_order_acquire);
    const uint64_t cap = ring->mask + 1;
    const uint64_t first = head > cap ? head - cap : 0;
    out.reserve(static_cast<size_t>(head - first));
    for (uint64_t i = first; i < head; ++i) {
        Slot& s = ring->slots[i & ring->mask];
        if (s.seq.load(std::memory_order_acquire) != i + 1) {
            continue;  // being written, or already overwritten
        }
        Event e = s.e;
        if (s.seq.load(std::memory_order_acquire) == i + 1 && e.seq == i + 1) {
            out.push_back(e);
        }
    }
    return out;
}

const char* kind_name(Kind kind) {
    switch (kind) {
        case Kind::WinMap:
            return "win_map";
        case Kind::WinUnmap:
            return "win_unmap";
        case Kind::XMap:
            return "xmap";
        case Kind::XUnmap:
            return "xunmap";
        case Kind::Fill:
            return "fill";
        case Kind::PhysWrite:
            return "phys_write";
        case Kind::DsBegin:
            return "ds_begin";
        case Kind::DsEnd:
            return "ds_end";
        case Kind::DsStale:
            return "ds_stale";
        case Kind::Reloc:
            return "reloc";
        case Kind::Retire:
            return "retire";
    }
    return "?";
}

std::string format_event(const Event& e, uint64_t now, uint64_t now_boot_ms) {
    const double age_ms = now >= e.ns ? static_cast<double>(now - e.ns) / 1e6 : 0.0;
    const double t_ms = static_cast<double>(now_boot_ms) - age_ms;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "{\"seq\":%" PRIu64 ",\"t_ms\":%.3f,\"thread\":\"%08x\",\"kind\":\"%s\",\"a\":\"0x%" PRIx64
                  "\",\"b\":\"0x%" PRIx64 "\",\"c\":\"0x%" PRIx64 "\",\"d\":\"0x%" PRIx64 "\"}",
                  e.seq, t_ms, e.thread, kind_name(e.kind), e.a, e.b, e.c, e.d);
    return buf;
}

size_t dump(uint64_t va, size_t tail, const std::string& why, uint64_t now_boot_ms) {
    if (g_ring.load(std::memory_order_acquire) == nullptr) {
        return 0;
    }
    const uint64_t now = now_ns();
    const std::vector<Event> events = snapshot();
    char head[256];
    std::snprintf(head, sizeof(head),
                  "[xmem-ring] dump why=%s va=0x%" PRIx64 " shows=0x%" PRIx64 " kept=%zu tail=%zu now_ms=%" PRIu64,
                  why.c_str(), va,
                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(guest_window::slot_host(va))), events.size(),
                  std::min(tail, events.size()), now_boot_ms);
    log(head);
    size_t lines = 1;
    if (guest_window::in_window(va)) {
        for (const uint64_t s : {va - guest_window::kSlotBytes, va}) {
            for (const Event& e : slot_history(s)) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "[xmem-ring] slot 0x%" PRIx64 " ",
                              s & ~(guest_window::kSlotBytes - 1));
                log(tag + format_event(e, now, now_boot_ms));
                ++lines;
            }
        }
    }
    for (size_t i = events.size() > tail ? events.size() - tail : 0; i < events.size(); ++i) {
        log("[xmem-ring] tail " + format_event(events[i], now, now_boot_ms));
        ++lines;
    }
    return lines;
}

}  // namespace playgta6::os::xmem_ring
