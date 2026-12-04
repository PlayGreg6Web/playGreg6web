// Reader epochs (os/reader_epochs.h): when XMem may reuse a retired frame. Unit tests of the epoch
// protocol, then a relocation storm with a guest-style reader that stalls 30 ms (past the old
// 20 ms grace) between loading a window delta and reading through it. Synthetic data only.

#include "os/guest_window.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace gw = playgta6::os::guest_window;
namespace re = playgta6::os::reader_epochs;
namespace xw = playgta6::os::xmem_windows;
using playgta6::os::scarlett::xmem_compact_slab_summary;
using playgta6::os::scarlett::xmem_reset_for_testing;
using playgta6::os::scarlett::xmem_virtual_free;

namespace {

int g_failures = 0;
uint64_t g_violation = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [test_reader_epochs.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void record_violation(uint64_t va) { g_violation = va; }

constexpr uint64_t GiB = uint64_t{1} << 30;
constexpr uint64_t k64K = uint64_t{64} << 10;
constexpr uint64_t W = gw::kWindowBase;
constexpr uint32_t kWindowType = 0x20402000u;  // MEM_RESERVE | MEM_64K_PAGES | MEM_PHYSICAL bit
constexpr uint32_t kCpuProtect = 0x4u;

// Runs `fn` on a thread that stays alive until `release` is set; `step` advances it one action at
// a time so the main thread can observe each state.
class Stepper {
public:
    template <class Fn>
    explicit Stepper(Fn fn)
        : thread_([this, fn] {
              uint32_t done = 0;
              while (!stop_.load(std::memory_order_acquire)) {
                  const uint32_t want = requested_.load(std::memory_order_acquire);
                  if (want != done) {
                      fn(want);
                      done = want;
                      done_.store(done, std::memory_order_release);
                  }
                  std::this_thread::yield();
              }
          }) {}
    ~Stepper() {
        stop_.store(true, std::memory_order_release);
        thread_.join();
    }
    void step() {
        const uint32_t want = requested_.fetch_add(1, std::memory_order_acq_rel) + 1;
        while (done_.load(std::memory_order_acquire) != want) {
            std::this_thread::yield();
        }
    }

private:
    std::atomic<uint32_t> requested_{0};
    std::atomic<uint32_t> done_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

void test_epoch_protocol() {
    // Nothing online: every stamp is safe at once.
    CHECK(re::safe(re::horizon(), re::advance()));

    // Step 1: the thread runs guest code. 2: an import call (quiesce). 3: it parks (offline).
    // 4: a guest callback while parked (online again). 5: back from the callback. 6: wakes up.
    // 7: leaves guest code.
    re::GuestCodeScope* online = nullptr;
    re::OfflineScope* parked = nullptr;
    re::GuestCodeScope* callback = nullptr;
    Stepper t([&](uint32_t step) {
        switch (step) {
        case 1: online = new re::GuestCodeScope(); break;
        case 2: re::quiesce(); break;
        case 3: parked = new re::OfflineScope(); break;
        case 4: callback = new re::GuestCodeScope(); break;
        case 5: delete callback; break;
        case 6: delete parked; break;
        case 7: delete online; break;
        default: break;
        }
    });
    t.step();
    const uint64_t s1 = re::advance();
    CHECK(!re::safe(re::horizon(), s1));  // online since before s1, has not passed it
    CHECK(re::horizon().lagging_slot != 0);
    t.step();
    CHECK(re::safe(re::horizon(), s1));
    const uint64_t s2 = re::advance();
    CHECK(!re::safe(re::horizon(), s2));
    t.step();
    CHECK(re::safe(re::horizon(), s2));  // parked: holds nothing
    t.step();
    const uint64_t s3 = re::advance();
    CHECK(!re::safe(re::horizon(), s3));  // the callback runs guest code
    t.step();
    CHECK(re::safe(re::horizon(), s3));  // parked again
    t.step();
    CHECK(re::safe(re::horizon(), s3));  // woke up after s3 was published
    CHECK(!re::safe(re::horizon(), re::advance()));
    t.step();
    CHECK(re::safe(re::horizon(), re::advance()));

    // The calling thread never holds itself back (it is inside the runtime when it reclaims).
    {
        const re::GuestCodeScope self;
        CHECK(re::safe(re::horizon(), re::advance()));
    }
    CHECK(!re::safe(re::horizon(), 0));  // unstamped retirements are never safe by epoch
}

// A relocation storm on a live 2-page run while guest-style readers scan it through a cached delta.
// One reader stalls 30 ms after loading its delta (a descheduled thread); under the old 20 ms /
// 32-relocation grace the frame it reads would be reused for other pages by then.
void test_paused_reader_never_sees_reused_frame() {
    xmem_reset_for_testing();
    gw::reset_for_testing();
    gw::set_enabled(true);
    xw::set_policy(xw::PlacementPolicy::PhantomGpuTranslatedCpu);
    gw::set_contiguous_runs_required(true, &record_violation);
    g_violation = 0;
    const uint64_t forced_before = xmem_compact_slab_summary().retired_forced;

    void* cpu = pg6_xbox_XMemVirtualAlloc(nullptr, 16 * GiB, kWindowType, 0x21u, kCpuProtect);
    void* pool = pg6_xbox_XMemVirtualAlloc(nullptr, 2 * GiB, kWindowType, 0x23u, kCpuProtect);
    CHECK(cpu != nullptr && pool != nullptr);
    constexpr size_t kPool = 512;
    size_t count = kPool;
    std::vector<uint64_t> pfn(kPool, 0);
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0x380u, &count, pfn.data()) == 1 && count == kPool);
    CHECK(pg6_xbox_XMemMapPhysicalPages(pool, kPool, pfn.data()) == pool);

    auto* pool_bytes = static_cast<uint8_t*>(pool);
    constexpr size_t kWords = k64K / sizeof(uint64_t);
    const auto expected_word = [](size_t page, size_t word) {
        return (static_cast<uint64_t>(page + 1) << 32) | static_cast<uint64_t>(word * 0x9E37u + 1u);
    };
    for (size_t p = 0; p < kPool; ++p) {
        auto* words = reinterpret_cast<uint64_t*>(pool_bytes + p * k64K);
        for (size_t w = 0; w < kWords; ++w) {
            words[w] = expected_word(p, w);
        }
    }

    const uint64_t run_va = W + 16 * k64K;
    const uint64_t init_vas[] = {run_va, run_va + k64K};
    const uint64_t init_pgs[] = {pfn[0], pfn[1]};
    CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(init_vas, 2, init_pgs) == 1);

    std::atomic<bool> stop{false};
    std::atomic<int> ready{0};
    std::atomic<uint64_t> torn{0};
    std::atomic<uint64_t> scans{0};
    std::atomic<uint64_t> paused_stale_scans{0};  // paused scans that read a retired frame
    const auto reader = [&](bool paused) {
        const re::GuestCodeScope online;
        const uint64_t slot0 = (run_va - W) >> gw::kSlotShift;
        ready.fetch_add(1, std::memory_order_release);
        while (!stop.load(std::memory_order_relaxed)) {
            re::quiesce();  // an import call between two scans
            const uint64_t delta = static_cast<uint64_t>(
                std::atomic_ref<int64_t>(__playgta6_window_table[slot0]).load(std::memory_order_acquire));
            if (delta == gw::kTrapDelta) {
                torn.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (paused) {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            const auto* words = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(run_va + delta));
            for (size_t i = 0; i < 2 * kWords; i += 13) {
                if (words[i] != expected_word(i / kWords, i % kWords)) {
                    torn.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            if (paused && static_cast<uint64_t>(std::atomic_ref<int64_t>(__playgta6_window_table[slot0]).load(
                              std::memory_order_acquire)) != delta) {
                paused_stale_scans.fetch_add(1, std::memory_order_relaxed);
            }
            scans.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> readers;
    readers.emplace_back(reader, true);
    readers.emplace_back(reader, false);
    readers.emplace_back(reader, false);
    while (ready.load(std::memory_order_acquire) < 3 || scans.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
    }

    // Force run relocations: map the page owning the frame right after the run's last frame at a
    // blocker slot, then grow the run by a third page, then unmap both (as in test_guest_window).
    const uint64_t blocker_slot = W + 64 * k64K;
    const uint64_t third_slot = run_va + 2 * k64K;
    const uint64_t unmap_zero[] = {0};
    // Run at least 600 ms, and until the relocation and paused-scan counts below are reached: how many
    // rounds relocate (and how often the 30 ms paused reader finishes a scan) depends on how the OS
    // schedules the readers, so a time bound alone is short on a loaded runner. Bounded by the hard
    // deadline so a real regression still fails.
    const auto start = std::chrono::steady_clock::now();
    const auto min_end = start + std::chrono::milliseconds(600);
    const auto hard_end = start + std::chrono::seconds(30);
    size_t rounds = 0;
    for (;; ++rounds) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= hard_end) {
            break;
        }
        if (now >= min_end && paused_stale_scans.load() >= 3 &&
            playgta6::os::scarlett::xmem_window_contiguity().run_relocations >= 32) {
            break;
        }
        const auto* h1 = static_cast<const uint8_t*>(gw::slot_host(run_va + k64K));
        CHECK(h1 != nullptr);
        const size_t next_idx = static_cast<size_t>((h1 - pool_bytes) / k64K) + 1;
        if (next_idx < kPool) {
            uint64_t stamped = 0;
            std::memcpy(&stamped, pool_bytes + next_idx * k64K + 8, sizeof(stamped));
            const size_t owner = static_cast<size_t>((stamped >> 32) - 1);
            if (owner >= 2 && owner < kPool) {
                CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&blocker_slot, 1, &pfn[owner]) == 1);
            }
        }
        size_t third = 2 + (rounds % 200);
        if (const void* b = gw::slot_host(blocker_slot)) {
            uint64_t word = 0;
            std::memcpy(&word, static_cast<const uint8_t*>(b) + 8, sizeof(word));
            if (static_cast<size_t>((word >> 32) - 1) == third) {
                third = 300 + (rounds % 200);
            }
        }
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&third_slot, 1, &pfn[third]) == 1);
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&third_slot, 1, unmap_zero) == 1);
        CHECK(pg6_xbox_XMemMapPhysicalPagesScatter(&blocker_slot, 1, unmap_zero) == 1);
        // ~1 ms between rounds (sleep_for rounds up to the 15.6 ms timer tick on Windows).
        for (const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
             std::chrono::steady_clock::now() < until;) {
            std::this_thread::yield();
        }
    }
    stop.store(true, std::memory_order_release);
    for (auto& t : readers) {
        t.join();
    }

    const playgta6::os::scarlett::XMemWindowContiguity c = playgta6::os::scarlett::xmem_window_contiguity();
    std::printf("  paused reader: %zu rounds, %llu relocations, %llu scans, %llu paused scans on a retired frame\n",
                rounds, static_cast<unsigned long long>(c.run_relocations),
                static_cast<unsigned long long>(scans.load()),
                static_cast<unsigned long long>(paused_stale_scans.load()));
    CHECK(torn.load() == 0);
    CHECK(paused_stale_scans.load() > 0);
    CHECK(c.run_relocations >= 32);
    CHECK(xmem_compact_slab_summary().retired_forced == forced_before);
    CHECK(g_violation == 0);

    gw::set_contiguous_runs_required(false);
    CHECK(xmem_virtual_free(pool));
    CHECK(xmem_virtual_free(cpu));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kPool, pfn.data()) == 1);
    xmem_reset_for_testing();
    gw::reset_for_testing();
}

}  // namespace

int main() {
    std::printf("test_reader_epochs\n");
    test_epoch_protocol();
    test_paused_reader_never_sees_reused_frame();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_reader_epochs: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_reader_epochs: all tests passed\n");
    return 0;
}
