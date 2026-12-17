// playgta6_host_alloc: operator new / delete of a binary linking it allocate from mimalloc.
#include <mimalloc.h>

#include "os/host_alloc_tags.h"
#include "os/host_memory.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

// playgta6_host_alloc registers its stats and collector with os/host_memory.cpp (playgta6_core), which this
// test does not link: capture the registered collector so we can verify registration and mi_collect(force).
namespace playgta6::os {
namespace {
std::atomic<HostAllocCollectFn> g_registered_collect{nullptr};
std::atomic<HostAllocPurgeFn> g_registered_purge{nullptr};
}  // namespace
void set_host_alloc_stats_provider(HostAllocStatsFn) {}
void set_host_alloc_tags_provider(HostAllocTagsFn) {}
void set_host_alloc_purge_provider(HostAllocPurgeFn fn) { g_registered_purge.store(fn, std::memory_order_release); }
void set_host_alloc_collect_provider(HostAllocCollectFn fn) {
    g_registered_collect.store(fn, std::memory_order_release);
}
bool host_alloc_collect(bool force) {
    const HostAllocCollectFn fn = g_registered_collect.load(std::memory_order_acquire);
    if (fn == nullptr) return false;
    fn(force);
    return true;
}
}  // namespace playgta6::os

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct alignas(256) Wide {
    unsigned char bytes[256];
};

#if defined(_WIN32)
// A huge block (above mimalloc's large-object size) whose commit fails must come back as nullptr, not
// as reserved-only memory: mimalloc 2.1.7 kept only a huge segment's info area committed when its
// arena commit failed and faulted on the first write of the block (a boot at the host's commit limit
// died with a host access violation in mi_page_free_list_extend). The commit is made to fail by
// capping this process's commit with a job object, after a forced collect has decommitted the freed
// memory the block could otherwise reuse. Last in main: the cap stays.
void huge_block_under_commit_cap() {
    mi_collect(true);
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        check(false, "GetProcessMemoryInfo");
        return;
    }
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limit.ProcessMemoryLimit = pmc.PrivateUsage + (size_t{8} << 20);
    if (job == nullptr || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit)) ||
        !AssignProcessToJobObject(job, GetCurrentProcess())) {
        check(false, "commit cap (job object)");
        return;
    }
    constexpr size_t kHuge = size_t{28} << 20;  // more than the 8 MiB the cap leaves
    char* block = new (std::nothrow) char[kHuge];
    if (block != nullptr) {
        std::memset(block, 1, kHuge);  // (would have to be committed after all)
        delete[] block;
    }
    check(block == nullptr, "a huge new over the commit cap returns nullptr");
}
#endif

}  // namespace

int main() {
    int* one = new int(7);
    check(mi_is_in_heap_region(one), "new int is a mimalloc block");
    delete one;

    auto* many = new double[1000];
    check(mi_is_in_heap_region(many), "new[] is a mimalloc block");
    delete[] many;

    auto* wide = new Wide;
    check(mi_is_in_heap_region(wide), "aligned new is a mimalloc block");
    check(reinterpret_cast<uintptr_t>(wide) % alignof(Wide) == 0, "aligned new honours the alignment");
    delete wide;

    int* nothrow = new (std::nothrow) int(3);
    check(nothrow != nullptr && mi_is_in_heap_region(nothrow), "nothrow new is a mimalloc block");
    delete nothrow;

    // Standard containers (what the executor and Dawn allocate through) grow and free through it too.
    std::vector<int> v;
    for (int i = 0; i < 100000; ++i) v.push_back(i);
    check(mi_is_in_heap_region(v.data()), "std::vector storage is a mimalloc block");
    std::unordered_map<int, std::string> m;
    for (int i = 0; i < 1000; ++i) m.emplace(i, std::string(64, 'x'));
    check(mi_is_in_heap_region(m.at(500).data()), "std::string storage is a mimalloc block");
    auto shared = std::make_shared<std::vector<int>>(4096, 1);
    check(mi_is_in_heap_region(shared.get()), "make_shared storage is a mimalloc block");

    // Verify playgta6_host_alloc registered its mi_collect provider and reclaims a large freed block cleanly.
    {
        constexpr size_t kLarge = size_t{16} << 20;
        auto* big = new (std::nothrow) char[kLarge];
        check(big != nullptr && mi_is_in_heap_region(big), "large allocation comes from mimalloc");
        if (big != nullptr) {
            std::memset(big, 0x5a, kLarge);
            delete[] big;
        }
        check(playgta6::os::host_alloc_collect(true), "host_alloc_collect(true) is registered and runs");
        check(playgta6::os::host_alloc_collect(false), "host_alloc_collect(false) is registered and runs");
    }

    // PG6_MI_PURGE defaults to burst (unset / "" / "1" / "burst"): the governor is registered, the delay
    // is 0 while a compile is in flight and back to the normal one when the last compile ends. Explicit
    // PG6_MI_PURGE=off / 0 disables registration and never touches the delay.
    {
        const char* mode = std::getenv("PG6_MI_PURGE");
        const bool burst = mode == nullptr || *mode == '\0' || std::strcmp(mode, "1") == 0 || std::strcmp(mode, "burst") == 0;
        const auto fn = playgta6::os::g_registered_purge.load();
        check(burst == (fn != nullptr), "the purge governor is registered exactly in burst mode");
        check(mi_option_get(mi_option_purge_delay) == 10, "normal purge delay is 10 ms");
        if (fn != nullptr) {
            fn(0);
            check(mi_option_get(mi_option_purge_delay) == 0, "purge delay is 0 while a compile runs");
            fn(0);
            fn(1);
            check(mi_option_get(mi_option_purge_delay) == 0, "purge delay stays 0 until the last compile ends");
            fn(1);
            check(mi_option_get(mi_option_purge_delay) == 10, "purge delay returns to 10 ms after the last compile");
            fn(0);
            fn(2);
            check(mi_option_get(mi_option_purge_delay) == 10, "a device reset returns the delay to normal");
        }
    }

    // The tag attribution sees a block allocated inside a tag scope and forgets it when it is freed.
    {
        using namespace playgta6::os;
        HostAllocTracker* t = g_host_alloc_tracker.load();
        check(t != nullptr, "the allocation tracker is enabled");
        if (t != nullptr) {
            const size_t audio = static_cast<size_t>(HostAllocTag::Audio);
            const int64_t before = t->tag_totals(audio).live;
            // The vector's own buffer is allocated before the scope: grown inside it, the live (capacity-16) buffer
            // is an Audio-tagged allocation that the sampler records about once per 1000 runs, and it outlives
            // blocks.clear(), so the "freed blocks leave the tag" check saw its weight.
            std::vector<std::unique_ptr<char[]>> blocks;
            blocks.reserve(16);
            {
                HostAllocTagScope scope(HostAllocTag::Audio);
                for (int i = 0; i < 16; ++i) blocks.emplace_back(new char[size_t{4} << 20]);  // above the sampling gap: all recorded
            }
            const int64_t held = t->tag_totals(audio).live - before;
            check(held >= (60 << 20) && held <= (68 << 20), "blocks of a tag scope are attributed to the tag");
            check(t->tag_totals(static_cast<size_t>(HostAllocTag::Untagged)).live < held + (64 << 20), "other tags do not take them");
            blocks.clear();
            check(t->tag_totals(audio).live == before, "freed blocks leave the tag");
            const std::string json = host_alloc_tags_json(*t, 0, nullptr);
            check(json.find("\"audio\"") != std::string::npos, "the report JSON names the tags");
        }
    }

#if defined(_WIN32)
    huge_block_under_commit_cap();
#endif

    if (g_failures == 0) std::printf("test_host_alloc: ok\n");
    return g_failures == 0 ? 0 : 1;
}
