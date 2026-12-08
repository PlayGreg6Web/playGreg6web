#include "guest/fault_context.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

#include "guest/guest_runtime.h"
#include "os/guest_window.h"
#include "os/thread_state_table.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xmem_windows.h"

namespace playgta6::guest::fault_context {

namespace {

// D3D12 resources without guest memory get GPU VAs from here up (gpu/d3d12_guest_objects.h).
constexpr uint64_t kFakeGpuVaBase = 0x00007E0000000000ull;
constexpr uint64_t kFakeGpuVaLimit = 0x00007F0000000000ull;

struct Header {
    uint32_t magic;
    uint32_t version;
    uint32_t slot_count;
    uint32_t slot_bytes;
    uint32_t host_ring;
    uint32_t d3d12_ring;
    uint32_t dispatch_record_bytes;
    uint32_t pad0;
    uint64_t arena_base;
    uint64_t arena_end;
    uint64_t phantom_base;
    uint64_t phantom_limit;
    uint64_t synthetic_base;
    uint64_t synthetic_limit;
    uint64_t fake_gpu_va_base;
    uint64_t window_base;
    uint64_t window_limit;
    uint8_t reserved[kHeaderBytes - 104];
};

struct Call {
    uint64_t target;
    uint64_t name;
};

struct Slot {
    uint32_t tid;
    uint32_t guest_tid;
    uint32_t dispatch_ring_len;
    uint32_t pad0;
    uint64_t dispatch_ring;
    uint64_t dispatch_count;
    uint64_t host_calls;
    uint64_t d3d12_calls;
    uint64_t stack_limit;
    uint64_t stack_top;
    Call host[kHostRing];
    Call d3d12[kD3d12Ring];
};

struct alignas(64) Table {
    Header header;
    Slot slots[kSlotCount];
};

static_assert(sizeof(Header) == kHeaderBytes, "fault context header layout");
static_assert(sizeof(Slot) == kSlotBytes, "fault context slot layout");
static_assert(offsetof(Header, arena_base) == 32 && offsetof(Header, synthetic_base) == 64 &&
                  offsetof(Header, window_limit) == 96,
              "fault context header offsets are read by web/telemetry/fault_context_table.js");
static_assert(offsetof(Slot, dispatch_ring) == 16 && offsetof(Slot, host_calls) == 32 &&
                  offsetof(Slot, stack_top) == 56 && offsetof(Slot, host) == kSlotHeadBytes,
              "fault context slot offsets are read by web/telemetry/fault_context_table.js");
static_assert(kSlotCount == os::thread_state::kSlotCount, "slot i pairs with thread state slot i");

Table g_table;
thread_local Slot* t_slot = nullptr;
thread_local bool t_no_slot = false;

template <typename T>
void put(T& field, T value) noexcept {
    std::atomic_ref<T>(field).store(value, std::memory_order_relaxed);
}

template <typename T>
T get(T& field) noexcept {
    return std::atomic_ref<T>(field).load(std::memory_order_relaxed);
}

uint64_t addr_of(const void* p) noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

Header& header() noexcept {
    Header& h = g_table.header;
    if (std::atomic_ref<uint32_t>(h.magic).load(std::memory_order_acquire) != kMagic) {
        put(h.version, kVersion);
        put(h.slot_count, kSlotCount);
        put(h.slot_bytes, kSlotBytes);
        put(h.host_ring, kHostRing);
        put(h.d3d12_ring, kD3d12Ring);
        put(h.dispatch_record_bytes, kDispatchRecordBytes);
        put(h.phantom_base, os::xmem_windows::kPhantomBase);
        put(h.phantom_limit, os::xmem_windows::kPhantomLimit);
        put(h.synthetic_base, kSyntheticBase);
        put(h.synthetic_limit, kSyntheticBase + kMaxSyntheticTargets * kSyntheticStride);
        put(h.fake_gpu_va_base, kFakeGpuVaBase);
        put(h.window_base, os::guest_window::kWindowBase);
        put(h.window_limit, os::guest_window::kWindowBase + os::guest_window::kWindowMaxSize);
        std::atomic_ref<uint32_t>(h.magic).store(kMagic, std::memory_order_release);
        os::thread_state::set_fault_context_table(&g_table);
    }
    return h;
}

uint32_t thread_state_tid(int index) noexcept {
    uint32_t tid = 0;
    std::memcpy(&tid, os::thread_state::table() + os::thread_state::kHeaderBytes +
                          static_cast<size_t>(index) * os::thread_state::kSlotBytes,
                sizeof(tid));
    return tid;
}

// The calling thread's slot, bound on first use (null when the thread state table is full).
Slot* slot() noexcept {
    if (t_slot != nullptr || t_no_slot) {
        return t_slot;
    }
    (void)header();
    const int index = os::thread_state::current_slot();
    if (index < 0) {
        t_no_slot = true;
        return nullptr;
    }
    Slot& s = g_table.slots[index];
    put(s.guest_tid, 0u);
    put(s.dispatch_ring_len, 0u);
    put(s.dispatch_ring, uint64_t{0});
    put(s.dispatch_count, uint64_t{0});
    put(s.host_calls, uint64_t{0});
    put(s.d3d12_calls, uint64_t{0});
    put(s.stack_limit, uint64_t{0});
    put(s.stack_top, uint64_t{0});
    put(s.tid, thread_state_tid(index));
    t_slot = &s;
    return t_slot;
}

void append_json_string(std::string& o, const char* s) {
    o += '"';
    for (const char* p = s; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c == '"' || c == '\\') {
            o += '\\';
            o += static_cast<char>(c);
        } else if (c < 0x20 || c >= 0x7f) {
            char esc[8];
            std::snprintf(esc, sizeof(esc), "\\u%04x", c);
            o += esc;
        } else {
            o += static_cast<char>(c);
        }
    }
    o += '"';
}

// Names of a call ring, oldest first: "name" or "0x<target>" for unnamed ones.
void append_calls(std::string& o, Call* ring, uint32_t ring_len, uint64_t count, size_t max_calls) {
    o += '[';
    const uint64_t n = std::min<uint64_t>({count, ring_len, max_calls});
    for (uint64_t k = count - n; k < count; ++k) {
        Call& c = ring[k % ring_len];
        const char* name = reinterpret_cast<const char*>(static_cast<uintptr_t>(get(c.name)));
        if (k != count - n) {
            o += ", ";
        }
        if (name != nullptr && name[0] != '\0') {
            append_json_string(o, name);
        } else {
            char hex[24];
            std::snprintf(hex, sizeof(hex), "\"0x%llx\"",
                          static_cast<unsigned long long>(get(c.target)));
            o += hex;
        }
    }
    o += ']';
}

}  // namespace

void register_thread(const void* dispatch_ring, uint32_t ring_len, const uint64_t* dispatch_count,
                     uint32_t guest_tid, uint64_t stack_limit, uint64_t stack_top) noexcept {
    Slot* s = slot();
    if (s == nullptr) {
        return;
    }
    put(s->guest_tid, guest_tid);
    put(s->dispatch_ring, addr_of(dispatch_ring));
    put(s->dispatch_ring_len, ring_len);
    put(s->dispatch_count, addr_of(dispatch_count));
    put(s->stack_limit, stack_limit);
    put(s->stack_top, stack_top);
    if (os::VirtualMemoryArena* arena = os::win32::get_vmem_arena()) {
        Header& h = header();
        put(h.arena_base, arena->space_base());
        put(h.arena_end, arena->space_base() + arena->space_size());
    }
}

bool is_d3d12_name(const char* name) noexcept {
    return name != nullptr && (std::strncmp(name, "ID3D12", 6) == 0 || std::strncmp(name, "D3D12", 5) == 0);
}

void note_host_call(uint64_t target, const char* name) noexcept {
    Slot* s = slot();
    if (s == nullptr) {
        return;
    }
    const uint64_t n = get(s->host_calls);
    Call& c = s->host[n % kHostRing];
    put(c.target, target);
    put(c.name, addr_of(name));
    put(s->host_calls, n + 1);
    if (is_d3d12_name(name)) {
        const uint64_t d = get(s->d3d12_calls);
        Call& dc = s->d3d12[d % kD3d12Ring];
        put(dc.target, target);
        put(dc.name, addr_of(name));
        put(s->d3d12_calls, d + 1);
    }
}

const char* address_class(uint64_t va, const os::VirtualMemoryArena* arena, uint64_t stack_limit,
                          uint64_t stack_top) {
    if (va < kNullPageLimit) {
        return "null_page";
    }
    if (is_synthetic_address(va)) {
        return "host_thunk";
    }
    if (va >= kFakeGpuVaBase && va < kFakeGpuVaLimit) {
        return "fake_gpu_va";
    }
    if (va >= os::xmem_windows::kPhantomBase && va < os::xmem_windows::kPhantomLimit) {
        return "gpu_mirror";
    }
    os::xmem_windows::Window w;
    if (os::xmem_windows::find_window(va, 1, &w)) {
        return w.kind == os::xmem_windows::WindowKind::Gpu ? "gpu_mirror" : "cpu_window";
    }
    if (os::guest_window::in_window(va) && os::guest_window::enabled()) {
        return "translated_window";
    }
    if (stack_top > stack_limit && va >= stack_limit && va < stack_top) {
        return "guest_stack";
    }
    if (arena == nullptr || !arena->valid()) {
        return "unmapped";
    }
    if (va < arena->space_base() || va - arena->space_base() >= arena->space_size()) {
        return "unmapped";
    }
    switch (arena->query(va).state) {
        case os::MemState::Commit:
            return "guest_heap";
        case os::MemState::Reserve:
            return "reserved_uncommitted";
        default:
            return "unmapped";
    }
}

std::string thread_context_json(uint64_t va, const os::VirtualMemoryArena* arena, size_t max_calls) {
    Slot* s = slot();
    char name[os::thread_state::kNameBytes] = {};
    const int index = s != nullptr ? static_cast<int>(s - g_table.slots) : -1;
    if (index >= 0) {
        // name[32] at offset 96 of the thread state slot (os/thread_state_table.h).
        std::memcpy(name, os::thread_state::table() + os::thread_state::kHeaderBytes +
                              static_cast<size_t>(index) * os::thread_state::kSlotBytes + 96,
                    sizeof(name) - 1);
    }
    const uint64_t stack_limit = s != nullptr ? get(s->stack_limit) : 0;
    const uint64_t stack_top = s != nullptr ? get(s->stack_top) : 0;
    std::string o = "{\"thread_name\": ";
    if (name[0] != '\0') {
        append_json_string(o, name);
    } else {
        o += "null";
    }
    o += ", \"address_class\": ";
    append_json_string(o, address_class(va, arena, stack_limit, stack_top));
    o += ", \"host_calls\": " + std::to_string(s != nullptr ? get(s->host_calls) : 0);
    o += ", \"recent_host_calls\": ";
    if (s != nullptr) {
        append_calls(o, s->host, kHostRing, get(s->host_calls), max_calls);
    } else {
        o += "[]";
    }
    o += ", \"recent_d3d12_calls\": ";
    if (s != nullptr) {
        append_calls(o, s->d3d12, kD3d12Ring, get(s->d3d12_calls), max_calls);
    } else {
        o += "[]";
    }
    return o + "}";
}

const uint8_t* table() noexcept {
    (void)header();
    return reinterpret_cast<const uint8_t*>(&g_table);
}

size_t table_bytes() noexcept {
    return sizeof(Table);
}

void reset_for_testing() noexcept {
    std::memset(&g_table, 0, sizeof(g_table));
    t_slot = nullptr;
    t_no_slot = false;
}

}  // namespace playgta6::guest::fault_context
