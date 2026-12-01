// The commit map's reservation classes and the heap summary (os/process_memory.h) against allocations the test
// makes itself.
#ifdef _WIN32
#include <cstdint>
#include <cstdio>
#include <cstring>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "os/process_memory.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6::os;

void test_live_commit_map_classes() {
    ProcessCommitMap before;
    CHECK(process_commit_map(0, 0, &before, true));
    ProcessHeaps heaps;
    CHECK(process_heaps(&heaps) && heaps.count >= 1 && heaps.committed > 0 && heaps.committed >= heaps.allocated);

    // 3 separate 4 MiB private allocations (one touched), one 6 MiB with a reserved tail, one 300 MiB reserve
    // of which 8 MiB are committed.
    constexpr size_t k4 = size_t{4} << 20;
    void* a[3] = {};
    for (void*& p : a) {
        p = VirtualAlloc(nullptr, k4, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        CHECK(p != nullptr);
    }
    std::memset(a[0], 0x5a, k4);
    void* tail = VirtualAlloc(nullptr, size_t{6} << 20, MEM_RESERVE, PAGE_READWRITE);
    CHECK(tail != nullptr && VirtualAlloc(tail, size_t{2} << 20, MEM_COMMIT, PAGE_READWRITE) != nullptr);
    void* big = VirtualAlloc(nullptr, size_t{300} << 20, MEM_RESERVE, PAGE_READWRITE);
    CHECK(big != nullptr && VirtualAlloc(big, size_t{8} << 20, MEM_COMMIT, PAGE_READWRITE) != nullptr);
    std::memset(big, 1, size_t{8} << 20);

    ProcessCommitMap after;
    CHECK(process_commit_map(0, 0, &after, true));
    const auto& e4b = before.span_class[3];
    const auto& e4a = after.span_class[3];
    CHECK(e4a.allocs >= e4b.allocs + 3);
    CHECK(e4a.committed >= e4b.committed + 3 * k4);
    CHECK(e4a.resident > 0);
    CHECK(e4a.resident <= e4a.committed);
    CHECK(after.span_class[4].allocs >= before.span_class[4].allocs + 1);  // 6 MiB span, 2 MiB committed
    CHECK(after.span_class[4].committed >= before.span_class[4].committed + (size_t{2} << 20));
    CHECK(after.span_class[7].allocs >= before.span_class[7].allocs + 1);  // 300 MiB span
    CHECK(after.span_class[7].committed >= before.span_class[7].committed + (size_t{8} << 20));
    uint64_t classes = 0;
    for (const auto& c : after.span_class) classes += c.committed;
    CHECK(classes == after.other_private);  // every private commit outside the (empty) arena is in one class
    // The 8 largest allocations are sorted by commit and carry their reservation.
    for (int i = 1; i < ProcessCommitMap::kTop; ++i) CHECK(after.top_bytes[i - 1] >= after.top_bytes[i]);
    CHECK(after.top_span[0] >= after.top_bytes[0]);

    VirtualFree(big, 0, MEM_RELEASE);
    VirtualFree(tail, 0, MEM_RELEASE);
    for (void* p : a) VirtualFree(p, 0, MEM_RELEASE);

    // The same call without the page query leaves the resident columns at 0.
    ProcessCommitMap cheap;
    CHECK(process_commit_map(0, 0, &cheap, false));
    uint64_t resident = 0;
    for (const auto& c : cheap.span_class) resident += c.resident;
    CHECK(resident == 0 && cheap.other_private_resident == 0);
}

void test_process_memory_optional_outputs() {
    uint64_t priv = 0, ws = 0, peak = 0;
    CHECK(process_memory_bytes(&priv, &ws, &peak) && priv > 0 && ws > 0 && peak >= priv);

    // Every individual output pointer is optional (e.g. native_executor's compile_budget_now passes
    // (&priv, nullptr, nullptr)).
    uint64_t priv_only = 0;
    CHECK(process_memory_bytes(&priv_only, nullptr, nullptr) && priv_only > 0);
    uint64_t ws_only = 0;
    CHECK(process_memory_bytes(nullptr, &ws_only, nullptr) && ws_only > 0);
    uint64_t peak_only = 0;
    CHECK(process_memory_bytes(nullptr, nullptr, &peak_only) && peak_only > 0);
    CHECK(process_memory_bytes(nullptr, nullptr, nullptr));

    uint64_t commit_total = 0, commit_limit = 0;
    CHECK(system_commit_bytes(&commit_total, &commit_limit) && commit_total > 0 && commit_limit >= commit_total);
    uint64_t commit_only = 0;
    CHECK(system_commit_bytes(&commit_only, nullptr) && commit_only > 0);
    uint64_t limit_only = 0;
    CHECK(system_commit_bytes(nullptr, &limit_only) && limit_only > 0);
    CHECK(system_commit_bytes(nullptr, nullptr));

    CHECK(!gpu_memory_usage(nullptr));
    CHECK(!process_commit_map(0, 0, nullptr, false));
    CHECK(!process_heaps(nullptr));
}

}  // namespace

int main() {
    test_process_memory_optional_outputs();
    test_live_commit_map_classes();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_process_commit_map: ok");
    return 0;
}
#else
int main() { return 0; }
#endif
