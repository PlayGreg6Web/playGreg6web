// Per-thread fault context (guest/fault_context.h, #2419): the byte layout the coordinator reads after a
// wasm trap, the host-call and D3D12 rings, the thread context JSON of in-process faults and the address
// range classes.

#include "guest/fault_context.h"
#include "guest/guest_runtime.h"
#include "os/thread_state_table.h"
#include "os/vmem.h"
#include "os/xmem_windows.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace fc = playgta6::guest::fault_context;
namespace ts = playgta6::os::thread_state;
using playgta6::os::PageProtect;
using playgta6::os::VirtualMemoryArena;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <typename T>
static T read_at(const uint8_t* base, size_t offset) {
    T v{};
    std::memcpy(&v, base + offset, sizeof(T));
    return v;
}

static bool contains(const std::string& s, const char* needle) {
    return s.find(needle) != std::string::npos;
}

static void test_layout_and_rings() {
    fc::reset_for_testing();
    const uint8_t* t = fc::table();
    check(read_at<uint32_t>(t, 0) == fc::kMagic, "magic");
    check(read_at<uint32_t>(t, 8) == fc::kSlotCount, "slot count");
    check(read_at<uint32_t>(t, 12) == fc::kSlotBytes, "slot bytes");
    check(read_at<uint32_t>(t, 16) == fc::kHostRing && read_at<uint32_t>(t, 20) == fc::kD3d12Ring, "ring sizes");
    check(read_at<uint64_t>(t, 64) == playgta6::guest::kSyntheticBase, "synthetic base");
    check(read_at<uint64_t>(ts::table(), 80) == reinterpret_cast<uintptr_t>(t),
          "thread state header publishes the table");

    uint64_t ring[16 * 4] = {};
    uint64_t count = 3;
    fc::register_thread(ring, 16, &count, 42, 0x2000'0000, 0x2010'0000);
    const int index = ts::current_slot();
    check(index >= 0, "slot claimed");
    const uint8_t* slot = t + fc::kHeaderBytes + static_cast<size_t>(index) * fc::kSlotBytes;
    const uint8_t* ts_slot = ts::table() + ts::kHeaderBytes + static_cast<size_t>(index) * ts::kSlotBytes;
    check(read_at<uint32_t>(slot, 0) == read_at<uint32_t>(ts_slot, 0), "slot tid pairs with the thread state row");
    check(read_at<uint32_t>(slot, 4) == 42, "guest tid");
    check(read_at<uint32_t>(slot, 8) == 16, "dispatch ring length");
    check(read_at<uint64_t>(slot, 16) == reinterpret_cast<uintptr_t>(ring), "dispatch ring address");
    check(read_at<uint64_t>(slot, 24) == reinterpret_cast<uintptr_t>(&count), "dispatch count address");
    check(read_at<uint64_t>(slot, 48) == 0x2000'0000 && read_at<uint64_t>(slot, 56) == 0x2010'0000, "stack");

    static const char kCreateEvent[] = "CreateEventW";
    static const char kDraw[] = "ID3D12GraphicsCommandList::DrawInstanced";
    static const char kCreateDevice[] = "D3D12XboxCreateDevice";
    for (uint32_t i = 0; i < fc::kHostRing + 3; ++i) {
        fc::note_host_call(playgta6::guest::kSyntheticBase + 16 * i, kCreateEvent);
    }
    fc::note_host_call(playgta6::guest::kSyntheticBase + 0x100, kCreateDevice);
    fc::note_host_call(playgta6::guest::kSyntheticBase + 0x110, kDraw);
    fc::note_host_call(playgta6::guest::kSyntheticBase + 0x120, nullptr);
    check(read_at<uint64_t>(slot, 32) == fc::kHostRing + 6, "host call count");
    check(read_at<uint64_t>(slot, 40) == 2, "d3d12 call count");
    const uint8_t* d3d12 = slot + fc::kSlotHeadBytes + fc::kHostRing * 16;
    check(read_at<uint64_t>(d3d12, 16 + 8) == reinterpret_cast<uintptr_t>(kDraw), "d3d12 ring holds the name");

    ts::set_name("pg6-worker");
    const std::string j = fc::thread_context_json(0, nullptr, 4);
    check(contains(j, "\"thread_name\": \"pg6-worker\""), "thread name");
    check(contains(j, "\"address_class\": \"null_page\""), "null target class");
    check(contains(j, "\"recent_host_calls\": [\"CreateEventW\", \"D3D12XboxCreateDevice\", "
                      "\"ID3D12GraphicsCommandList::DrawInstanced\", \"0x5047000000000120\"]"),
          "last host calls oldest first, unnamed as hex");
    check(contains(j, "\"recent_d3d12_calls\": [\"D3D12XboxCreateDevice\", "
                      "\"ID3D12GraphicsCommandList::DrawInstanced\"]"),
          "d3d12 calls");

    // Another thread gets its own slot and empty rings.
    std::string other;
    std::thread([&other] { other = fc::thread_context_json(0, nullptr); }).join();
    check(contains(other, "\"recent_host_calls\": []"), "other thread has its own ring");
}

static void test_address_classes() {
    check(std::strcmp(fc::address_class(0, nullptr), "null_page") == 0, "null");
    check(std::strcmp(fc::address_class(0xfff8, nullptr), "null_page") == 0, "null page");
    check(std::strcmp(fc::address_class(playgta6::guest::kSyntheticBase + 32, nullptr), "host_thunk") == 0, "thunk");
    check(std::strcmp(fc::address_class(0x00007E0000010000ull, nullptr), "fake_gpu_va") == 0, "fake gpu va");
    check(std::strcmp(fc::address_class(playgta6::os::xmem_windows::kPhantomBase + 0x1000, nullptr), "gpu_mirror") ==
              0,
          "phantom gpu window");
    check(std::strcmp(fc::address_class(0x2000'0100, nullptr, 0x2000'0000, 0x2010'0000), "guest_stack") == 0,
          "stack");
    check(std::strcmp(fc::address_class(0x1234'5678'0000ull, nullptr), "unmapped") == 0, "no arena");

    VirtualMemoryArena arena(0x2'0000'0000ull, 64ull << 20);
    if (!arena.valid()) {
        std::fprintf(stderr, "SKIP: arena backing unavailable\n");
        return;
    }
    const uint64_t base = arena.reserve(0, 1 << 20, PageProtect::ReadWrite);
    check(base != 0 && arena.commit(base, 64 << 10, PageProtect::ReadWrite), "arena setup");
    check(std::strcmp(fc::address_class(base + 8, &arena), "guest_heap") == 0, "committed");
    check(std::strcmp(fc::address_class(base + (512 << 10), &arena), "reserved_uncommitted") == 0, "reserved");
    check(std::strcmp(fc::address_class(base + (2 << 20), &arena), "unmapped") == 0, "free arena page");
    check(std::strcmp(fc::address_class(0x2'0000'0000ull + (128ull << 20), &arena), "unmapped") == 0,
          "beyond the arena");
}

int main() {
    test_layout_and_rings();
    test_address_classes();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("fault context tests passed\n");
    return 0;
}
