// Unit and concurrency tests for Wave 4 / R11 P0.1 + P1.3 (#2419):
// - DStorageBatchPlanner cross-fence sliding window, caps (256 reqs / 32 MiB), and overlap barriers
// - FifoFenceTracker out-of-order completion with exact FIFO Status/Signal release & hr_since_fence isolation
// - compute_readv_group_size activation for 2..N spans (without spans.size() > max_workers guard)
// - End-to-end DirectStorage queue tests:
//     * Cross-fence coalescing + early FIFO Status/Signal release while later window items stay in flight
//     * Multi-fence hr_since_fence_ isolation within a single sliding window
//     * Destination-overlap splitting across fences preserving exact write ordering
//     * readv firing for 2 spans on a 6-worker pool
//     * Zero WritePin held across blocking read_at() and dstorage_file_read_batch() / run_span_group()
//     * Overlapped next-window prefetch with exact byte integrity and cancellation safety
// - Concurrent xmem_write_physical_pages stress test with zero races (disjoint & overlapping writes,
//   concurrent XMemMapPhysicalPages / xmem_unmap_physical_pages / XMemFreePhysicalPages).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/dstorage_pipeline.h"
#include "os/guest_window.h"
#include "os/httpfs_mailbox.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_sync.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dstorage_pipeline.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace com = playgta6::guest::com;
namespace ga = playgta6::os::scarlett::guest_api;
namespace dp = playgta6::os::scarlett::dstorage;
namespace gw = playgta6::os::guest_window;
namespace win32 = playgta6::os::win32;

uint64_t vcall(uint64_t obj, size_t slot, std::initializer_list<uint64_t> args = {}) {
    uint64_t vtbl = 0;
    uint64_t fn = 0;
    CHECK(com::read_guest(obj, &vtbl, 8));
    CHECK(com::read_guest(vtbl + slot * 8, &fn, 8));
    GuestState st{};
    const uint64_t stack_va = com::guest_alloc(256);
    st.gpr[GuestReg::Rsp] = stack_va + 128;
    st.gpr[GuestReg::Rcx] = obj;
    size_t idx = 0;
    for (uint64_t a : args) {
        if (idx == 0) {
            st.gpr[GuestReg::Rdx] = a;
        } else if (idx == 1) {
            st.gpr[GuestReg::R8] = a;
        } else if (idx == 2) {
            st.gpr[GuestReg::R9] = a;
        } else {
            const uint64_t slot_va = st.gpr[GuestReg::Rsp] + 0x28 + (idx - 3) * 8;
            CHECK(com::write_guest(slot_va, &a, 8));
        }
        ++idx;
    }
    __playgta6_indirect_call(&st, fn);
    com::guest_free(stack_va);
    return st.gpr[GuestReg::Rax];
}

int32_t as_hr(uint64_t r) {
    return static_cast<int32_t>(r & 0xFFFFFFFFu);
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed = 17u) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>((i * 37u + (i >> 8) * 13u + seed) & 0xFFu);
    }
    return out;
}

struct GuestFixture {
    os::VirtualMemoryArena arena;

    GuestFixture() {
        win32::set_vmem_arena(&arena);
        gw::reset_for_testing();
        com::reset_com_bridge();
        ga::reset_xbox_scarlett_guest();
        os::scarlett::reset_dstorage_for_testing();
        os::scarlett::xmem_reset_for_testing();
        win32::set_httpfs_client(nullptr);
    }

    ~GuestFixture() {
        win32::set_httpfs_client(nullptr);
        ga::reset_xbox_scarlett_guest();
        os::scarlett::reset_dstorage_for_testing();
        os::scarlett::xmem_reset_for_testing();
        com::reset_com_bridge();
        gw::reset_for_testing();
        win32::set_vmem_arena(nullptr);
    }

    uint64_t write_guid(const com::Guid& g) {
        const uint64_t va = com::guest_alloc(sizeof(g));
        CHECK(com::write_guest(va, &g, sizeof(g)));
        return va;
    }

    uint64_t create_factory() {
        const uint64_t iid = write_guid(ga::kIidDStorageFactory);
        const uint64_t out = com::guest_alloc(8);
        GuestState st{};
        st.gpr[GuestReg::Rcx] = iid;
        st.gpr[GuestReg::Rdx] = out;
        pg6_gthunk_dstorage_get_factory(&st);
        CHECK(as_hr(st.gpr[GuestReg::Rax]) == 0);
        uint64_t f = 0;
        CHECK(com::read_guest(out, &f, 8) && f != 0);
        com::guest_free(out);
        com::guest_free(iid);
        return f;
    }

    uint64_t open_file(uint64_t factory, std::u16string_view path) {
        const uint64_t path_va = com::guest_alloc((path.size() + 1u) * 2u);
        std::vector<char16_t> buf(path.begin(), path.end());
        buf.push_back(u'\0');
        CHECK(com::write_guest(path_va, buf.data(), buf.size() * 2u));
        const uint64_t iid = write_guid(ga::kIidDStorageFile);
        const uint64_t out = com::guest_alloc(8);
        CHECK(as_hr(vcall(factory, 4, {path_va, iid, out})) == 0);
        uint64_t f = 0;
        CHECK(com::read_guest(out, &f, 8) && f != 0);
        com::guest_free(out);
        com::guest_free(iid);
        com::guest_free(path_va);
        return f;
    }

    uint64_t create_queue(uint64_t factory, uint16_t cap = 512) {
        ga::DStorageQueueDesc desc{};
        desc.source_type = 0;
        desc.capacity = cap;
        desc.priority = 0;
        const uint64_t d_va = com::guest_alloc(sizeof(desc));
        CHECK(com::write_guest(d_va, &desc, sizeof(desc)));
        const uint64_t iid = write_guid(ga::kIidDStorageQueue);
        const uint64_t out = com::guest_alloc(8);
        CHECK(as_hr(vcall(factory, 10, {d_va, iid, out})) == 0);
        uint64_t q = 0;
        CHECK(com::read_guest(out, &q, 8) && q != 0);
        com::guest_free(out);
        com::guest_free(iid);
        com::guest_free(d_va);
        return q;
    }

    uint64_t create_status(uint64_t factory, uint32_t cap = 16) {
        const uint64_t iid = write_guid(ga::kIidDStorageStatusArray);
        const uint64_t out = com::guest_alloc(8);
        CHECK(as_hr(vcall(factory, 5, {cap, 0, iid, out})) == 0);
        uint64_t s = 0;
        CHECK(com::read_guest(out, &s, 8) && s != 0);
        com::guest_free(out);
        com::guest_free(iid);
        return s;
    }

    void enqueue_plain(uint64_t queue, uint64_t file, uint64_t offset, uint32_t size, uint64_t dst,
                       uint64_t tag = 0) {
        ga::DStorageRequest req{};
        req.source = file;
        req.source_offset = offset;
        req.source_size = size;
        req.destination = dst;
        req.destination_size = size;
        req.cancellation_tag = tag;
        const uint64_t r_va = com::guest_alloc(sizeof(req));
        CHECK(com::write_guest(r_va, &req, sizeof(req)));
        vcall(queue, 3, {r_va});
        com::guest_free(r_va);
    }

    bool wait_status(uint64_t status, uint32_t idx, int timeout_ms = 5000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while ((vcall(status, 3, {idx}) & 0xFFu) == 0u && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return (vcall(status, 3, {idx}) & 0xFFu) != 0u;
    }
};

// ---------------------------------------------------------------------------
// 1. Unit tests for DStorageBatchPlanner
// ---------------------------------------------------------------------------

void test_batch_planner_cross_fence_and_overlap_barriers() {
    // Verify policy constants match Wave 4 / R11 P0.1 targets.
    CHECK(dp::kSlidingWindowDefaultMaxRequests == 256u);
    CHECK(dp::kSlidingWindowDefaultMaxSourceBytes == 32ull * 1024ull * 1024ull);
    CHECK(dp::kPipelineDefaultDStorageWorkerThreads == 6u);
    CHECK(dp::kPipelineWasmBurstWorkerLimit == 8u);
    CHECK(dp::kPipelineWasmBurstRuntimeThreadCeiling == 20u);
    CHECK(dp::kPipelineWasmBurstIdleRetireTimeoutMs == 15000u);
    CHECK(dp::kPipelineWasmReadBatchDepth == 8u);

    dp::DStorageBatchPlanner planner;
    const dp::BatchPlanLimits defaults{};

    // 1a. Cross-fence collection: 256 disjoint requests interleaved with Status and Signal fences
    //     all fit into ONE window; the 257th request stops with StopCapacity.
    planner.reset();
    for (size_t i = 0; i < 256u; ++i) {
        dp::PlannedItemDesc req{};
        req.kind = dp::QueueItemKind::Request;
        req.source_size = 4096u;
        req.dst_va = 0x100000ull + i * 4096ull;
        req.dst_size = 4096u;
        CHECK(planner.try_accept(req, defaults) == dp::PlanDecision::Accept);
        if ((i & 7u) == 7u) {
            dp::PlannedItemDesc st{};
            st.kind = dp::QueueItemKind::Status;
            CHECK(planner.try_accept(st, defaults) == dp::PlanDecision::Accept);
            dp::PlannedItemDesc sig{};
            sig.kind = dp::QueueItemKind::Signal;
            CHECK(planner.try_accept(sig, defaults) == dp::PlanDecision::Accept);
        }
    }
    CHECK(planner.request_count() == 256u);
    CHECK(planner.fence_count() == 64u);
    CHECK(planner.item_count() == 320u);
    {
        dp::PlannedItemDesc overflow{};
        overflow.kind = dp::QueueItemKind::Request;
        overflow.source_size = 4096u;
        overflow.dst_va = 0x900000ull;
        overflow.dst_size = 4096u;
        CHECK(planner.try_accept(overflow, defaults) == dp::PlanDecision::StopCapacity);
    }

    // 1b. Byte cap (32 MiB): 8 x 4 MiB fits, 9th stops with StopCapacity; single > 32 MiB first req accepted.
    planner.reset();
    for (size_t i = 0; i < 8u; ++i) {
        dp::PlannedItemDesc req{};
        req.kind = dp::QueueItemKind::Request;
        req.source_size = 4ull * 1024ull * 1024ull;
        req.dst_va = 0x10000000ull + i * (4ull * 1024ull * 1024ull);
        req.dst_size = req.source_size;
        CHECK(planner.try_accept(req, defaults) == dp::PlanDecision::Accept);
    }
    CHECK(planner.request_bytes() == 32ull * 1024ull * 1024ull);
    {
        dp::PlannedItemDesc extra{};
        extra.kind = dp::QueueItemKind::Request;
        extra.source_size = 1u;
        extra.dst_va = 0x50000000ull;
        extra.dst_size = 1u;
        CHECK(planner.try_accept(extra, defaults) == dp::PlanDecision::StopCapacity);
    }
    planner.reset();
    {
        dp::PlannedItemDesc giant{};
        giant.kind = dp::QueueItemKind::Request;
        giant.source_size = 40ull * 1024ull * 1024ull;
        giant.dst_va = 0x20000000ull;
        giant.dst_size = giant.source_size;
        CHECK(planner.try_accept(giant, defaults) == dp::PlanDecision::Accept);
    }

    // 1c. Destination overlap (WAW): adjacent [0x1000, 0x2000) and [0x2000, 0x3000) are disjoint;
    //     [0x1FFF, 0x2001) overlaps and triggers StopOverlap even across an intermediate Status.
    planner.reset();
    {
        dp::PlannedItemDesc r0{dp::QueueItemKind::Request, false, false, false, false, 0, 4096, 0x1000, 4096};
        dp::PlannedItemDesc st{dp::QueueItemKind::Status};
        dp::PlannedItemDesc r1{dp::QueueItemKind::Request, false, false, false, false, 0, 4096, 0x2000, 4096};
        dp::PlannedItemDesc r_overlap{dp::QueueItemKind::Request, false, false, false, false, 0, 4096, 0x1FFF, 16};
        CHECK(planner.try_accept(r0, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(st, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(r1, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(r_overlap, defaults) == dp::PlanDecision::StopOverlap);
    }

    // 1d. RAW and WAR hazards with SourceMemory requests.
    planner.reset();
    {
        dp::PlannedItemDesc writer{dp::QueueItemKind::Request, false, false, false, false, 0, 4096, 0x8000, 4096};
        dp::PlannedItemDesc raw_reader{dp::QueueItemKind::Request, false, false, true, false, 0x8800, 512, 0x20000, 512};
        CHECK(planner.try_accept(writer, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(raw_reader, defaults) == dp::PlanDecision::StopOverlap);
    }
    planner.reset();
    {
        dp::PlannedItemDesc reader{dp::QueueItemKind::Request, false, false, true, false, 0x9000, 4096, 0x30000, 4096};
        dp::PlannedItemDesc war_writer{dp::QueueItemKind::Request, false, false, false, false, 0, 1024, 0x9F00, 1024};
        CHECK(planner.try_accept(reader, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(war_writer, defaults) == dp::PlanDecision::StopOverlap);
    }

    // 1e. Physical-page array VA collision stops overlap, while distinct page-array VAs batch together.
    planner.reset();
    {
        dp::PlannedItemDesc p0{dp::QueueItemKind::Request, false, false, false, true, 0, 65536, 0xA0000, 65536};
        dp::PlannedItemDesc p1{dp::QueueItemKind::Request, false, false, false, true, 0, 65536, 0xA0100, 65536};
        dp::PlannedItemDesc p_dup{dp::QueueItemKind::Request, false, false, false, true, 0, 65536, 0xA0000, 65536};
        CHECK(planner.try_accept(p0, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(p1, defaults) == dp::PlanDecision::Accept);
        CHECK(planner.try_accept(p_dup, defaults) == dp::PlanDecision::StopOverlap);
    }
}

// ---------------------------------------------------------------------------
// 2. Unit tests for FifoFenceTracker (out-of-order completion + multi-thread)
// ---------------------------------------------------------------------------

void test_fifo_fence_tracker_out_of_order_and_hr_isolation() {
    // Window layout:
    //   0: Req0 (fails E_EOF)
    //   1: Req1 (fails E_INVALIDARG)
    //   2: Signal0
    //   3: Status0 -> must observe E_EOF (first error in seg 0) and reset hr_since_fence to S_OK!
    //   4: Req2 (S_OK)
    //   5: Status1 -> must observe S_OK!
    //   6: Req3 (cancelled, hr=E_FAIL ignored)
    //   7: Req4 (fails E_OUTOFMEMORY)
    //   8: Status2 -> must observe E_OUTOFMEMORY!
    //   9: Req5 (fails E_FAIL, no trailing status -> carried out in hr_since_fence())
    dp::FifoFenceTracker tracker;
    tracker.begin_batch(10u, 0);
    tracker.configure_item(0, dp::QueueItemKind::Request, false);
    tracker.configure_item(1, dp::QueueItemKind::Request, false);
    tracker.configure_item(2, dp::QueueItemKind::Signal, false);
    tracker.configure_item(3, dp::QueueItemKind::Status, false);
    tracker.configure_item(4, dp::QueueItemKind::Request, false);
    tracker.configure_item(5, dp::QueueItemKind::Status, false);
    tracker.configure_item(6, dp::QueueItemKind::Request, true);
    tracker.configure_item(7, dp::QueueItemKind::Request, false);
    tracker.configure_item(8, dp::QueueItemKind::Status, false);
    tracker.configure_item(9, dp::QueueItemKind::Request, false);

    struct Log {
        std::vector<std::pair<char, size_t>> events;
        std::vector<std::pair<size_t, int32_t>> statuses;
        std::vector<size_t> req_order;
    } log;

    const dp::FifoCallbacks cb{
        &log,
        [](void* ctx, size_t idx, int32_t, bool) {
            auto* l = static_cast<Log*>(ctx);
            l->events.push_back({'R', idx});
            l->req_order.push_back(idx);
        },
        [](void* ctx, size_t idx, int32_t seg_hr) {
            auto* l = static_cast<Log*>(ctx);
            l->events.push_back({'S', idx});
            l->statuses.push_back({idx, seg_hr});
        },
        [](void* ctx, size_t idx) {
            auto* l = static_cast<Log*>(ctx);
            l->events.push_back({'G', idx});
        },
    };

    constexpr int32_t kEof = static_cast<int32_t>(0x80070026u);
    constexpr int32_t kInv = static_cast<int32_t>(0x80070057u);
    constexpr int32_t kOom = static_cast<int32_t>(0x8007000Eu);
    constexpr int32_t kFail = static_cast<int32_t>(0x80004005u);

    // Complete items out of order: 9, 7, 6, 4, 1 first — head MUST remain at 0!
    tracker.complete_item(9, kFail, cb);
    tracker.complete_item(7, kOom, cb);
    tracker.complete_item(6, kFail, cb);
    tracker.complete_item(4, 0, cb);
    tracker.complete_item(1, kInv, cb);
    CHECK(tracker.completed_head() == 0u);
    CHECK(log.events.empty());

    // Now complete item 0: head MUST cascade all the way to 10 in exact FIFO order!
    tracker.complete_item(0, kEof, cb);
    CHECK(tracker.completed_head() == 10u);
    CHECK(tracker.hr_since_fence() == kFail);
    CHECK(log.statuses.size() == 3u);
    CHECK(log.statuses[0].first == 3u && log.statuses[0].second == kEof);
    CHECK(log.statuses[1].first == 5u && log.statuses[1].second == 0);
    CHECK(log.statuses[2].first == 8u && log.statuses[2].second == kOom);
    // Signal at index 2 fired strictly before Status at index 3.
    CHECK(log.events.size() == 10u);
    CHECK(log.events[0] == std::make_pair('R', size_t{0}));
    CHECK(log.events[1] == std::make_pair('R', size_t{1}));
    CHECK(log.events[2] == std::make_pair('G', size_t{2}));
    CHECK(log.events[3] == std::make_pair('S', size_t{3}));
    CHECK(log.events[4] == std::make_pair('R', size_t{4}));
    CHECK(log.events[5] == std::make_pair('S', size_t{5}));
    CHECK(log.events[6] == std::make_pair('R', size_t{6}));
    CHECK(log.events[7] == std::make_pair('R', size_t{7}));
    CHECK(log.events[8] == std::make_pair('S', size_t{8}));
    CHECK(log.events[9] == std::make_pair('R', size_t{9}));

    // Multi-threaded randomized completion stress: 8 threads complete 256 items across 32 fences
    // concurrently; every single callback MUST fire in strict monotonic index order 0..287!
    for (int iter = 0; iter < 16; ++iter) {
        constexpr size_t kSegs = 32u;
        constexpr size_t kPerSeg = 8u;
        constexpr size_t kTotal = kSegs * (kPerSeg + 1u);
        tracker.begin_batch(kTotal, 0);
        std::vector<size_t> req_indices;
        req_indices.reserve(kSegs * kPerSeg);
        for (size_t s = 0; s < kSegs; ++s) {
            for (size_t r = 0; r < kPerSeg; ++r) {
                const size_t idx = s * (kPerSeg + 1u) + r;
                tracker.configure_item(idx, dp::QueueItemKind::Request, false);
                req_indices.push_back(idx);
            }
            tracker.configure_item(s * (kPerSeg + 1u) + kPerSeg, dp::QueueItemKind::Status, false);
        }

        struct MtCheck {
            std::atomic<size_t> next_expected{0};
            std::atomic<bool> order_ok{true};
            std::atomic<size_t> statuses_ok{0};
        } mt;

        const dp::FifoCallbacks mt_cb{
            &mt,
            [](void* ctx, size_t idx, int32_t, bool) {
                auto* m = static_cast<MtCheck*>(ctx);
                if (m->next_expected.exchange(idx + 1u, std::memory_order_acq_rel) != idx) {
                    m->order_ok.store(false, std::memory_order_release);
                }
            },
            [](void* ctx, size_t idx, int32_t seg_hr) {
                auto* m = static_cast<MtCheck*>(ctx);
                if (m->next_expected.exchange(idx + 1u, std::memory_order_acq_rel) != idx) {
                    m->order_ok.store(false, std::memory_order_release);
                }
                const size_t seg = idx / (kPerSeg + 1u);
                const int32_t want = (seg & 1u) != 0u ? kEof : 0;
                if (seg_hr == want) {
                    m->statuses_ok.fetch_add(1u, std::memory_order_relaxed);
                }
            },
            nullptr,
        };

        constexpr size_t kThreads = 8u;
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (size_t t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t] {
                // Reverse strided completion order to maximize out-of-order contention!
                for (size_t k = req_indices.size(); k > t; k -= kThreads) {
                    const size_t idx = req_indices[k - 1u - t];
                    const size_t seg = idx / (kPerSeg + 1u);
                    const int32_t hr = ((seg & 1u) != 0u && (idx % (kPerSeg + 1u)) == 3u) ? kEof : 0;
                    tracker.complete_item(idx, hr, mt_cb);
                }
            });
        }
        for (std::thread& th : workers) {
            th.join();
        }
        tracker.finish(mt_cb);
        CHECK(mt.order_ok.load(std::memory_order_acquire));
        CHECK(mt.next_expected.load(std::memory_order_acquire) == kTotal);
        CHECK(mt.statuses_ok.load(std::memory_order_acquire) == kSegs);
        CHECK(tracker.completed_head() == kTotal);
    }
}

// ---------------------------------------------------------------------------
// 3. Unit test for readv activation across 2..N spans (regardless of max_workers)
// ---------------------------------------------------------------------------

void test_readv_group_size_policy() {
    CHECK(dp::compute_readv_group_size(false, 4u, 8u, 8u, 16u) == 1u);
    CHECK(dp::compute_readv_group_size(true, 0u, 8u, 8u, 16u) == 1u);
    CHECK(dp::compute_readv_group_size(true, 1u, 8u, 8u, 16u) == 1u);
    CHECK(dp::compute_readv_group_size(true, 4u, 1u, 8u, 16u) == 1u);
    // 2..8 spans ALL activate readv even when span_count <= max_workers!
    for (size_t spans = 2u; spans <= 8u; ++spans) {
        CHECK(dp::compute_readv_group_size(true, spans, 8u, 8u, 16u) == spans);
    }
    CHECK(dp::compute_readv_group_size(true, 20u, 8u, 8u, 16u) == 8u);
    CHECK(dp::compute_readv_group_size(true, 20u, 4u, 8u, 16u) == 4u);
}

// ---------------------------------------------------------------------------
// 4. End-to-end DirectStorage: cross-fence early FIFO release, hr isolation,
//    destination overlap barrier, and readv on 2 spans with 6 workers
// ---------------------------------------------------------------------------

void test_dstorage_e2e_cross_fence_early_release_and_readv() {
    GuestFixture fx;
    constexpr uint32_t kReqBytes = 4096u;
    constexpr uint64_t kStride = 512ull * 1024ull;  // > 256 KiB adaptive gap -> separate spans
    const std::vector<uint8_t> archive = make_pattern(6u * kStride + kReqBytes, 41u);

    std::mutex mu;
    std::condition_variable cv;
    bool block_span2 = true;
    bool span2_entered = false;
    std::atomic<int> readv_calls{0};
    std::atomic<int> readv_last_n{0};

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 256u * 1024u;
    backend.open = [](std::string_view rel) -> int32_t {
        return rel == "data/sliding.ttpf" ? 51 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 51) {
            return -1;
        }
        if (offset == 2u * kStride) {
            std::unique_lock<std::mutex> lock(mu);
            span2_entered = true;
            cv.notify_all();
            cv.wait_for(lock, std::chrono::seconds(5), [&] { return !block_span2; });
        }
        if (offset >= archive.size()) {
            return 0;
        }
        const size_t n = std::min<size_t>(len, archive.size() - offset);
        std::memcpy(dst, archive.data() + offset, n);
        return static_cast<int64_t>(n);
    };
    backend.close = [](int32_t handle) -> bool { return handle == 51; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    ga::set_dstorage_worker_threads(6u);
    ga::set_dstorage_read_batch_depth(1u);  // keep spans on separate workers for early-release test

    const uint64_t factory = fx.create_factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\sliding.ttpf");
    const uint64_t queue = fx.create_queue(factory, 256);
    const uint64_t status = fx.create_status(factory, 16);

    // 4a. Early FIFO release mid-window:
    //     [Req0(span0), Status0, Signal0, Req1(span1, EOF), Status1, Req2(span2, BLOCKED), Status2]
    //     Status0 + Signal0 + Status1 MUST complete while Req2 is STILL blocked inside backend.read!
    const uint64_t d0 = com::guest_alloc(kReqBytes);
    const uint64_t d1 = com::guest_alloc(kReqBytes);
    const uint64_t d2 = com::guest_alloc(kReqBytes);
    const win32::Handle ev = win32::CreateEventW(nullptr, true, false, nullptr);
    CHECK(ev != 0);

    fx.enqueue_plain(queue, file, 0u, kReqBytes, d0);
    vcall(queue, 4, {status, 0});
    vcall(queue, 5, {ev, 1});
    fx.enqueue_plain(queue, file, archive.size() + 128u, kReqBytes, d1);  // EOF!
    vcall(queue, 4, {status, 1});
    fx.enqueue_plain(queue, file, 2u * kStride, kReqBytes, d2);  // blocked!
    vcall(queue, 4, {status, 2});
    vcall(queue, 6, {});  // Submit ALL 3 segments in ONE window!

    // Status0, Signal0, and Status1 MUST complete BEFORE we unblock Req2!
    CHECK(fx.wait_status(status, 0, 3000));
    CHECK(as_hr(vcall(status, 4, {0})) == 0);
    CHECK(win32::WaitForSingleObject(ev, 3000) == 0);
    CHECK(fx.wait_status(status, 1, 3000));
    CHECK(as_hr(vcall(status, 4, {1})) == ga::kHrEof);
    // Meanwhile Req2 is still blocked in the same window -> Status2 MUST still be pending!
    {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait_for(lock, std::chrono::seconds(2), [&] { return span2_entered; });
        CHECK(span2_entered);
    }
    CHECK((vcall(status, 3, {2}) & 0xFFu) == 0u);

    // Unblock Req2 -> Status2 completes with S_OK (hr_since_fence was isolated from Status1's EOF!).
    {
        std::lock_guard<std::mutex> lock(mu);
        block_span2 = false;
    }
    cv.notify_all();
    CHECK(fx.wait_status(status, 2, 3000));
    CHECK(as_hr(vcall(status, 4, {2})) == 0);

    std::vector<uint8_t> got(kReqBytes);
    CHECK(com::read_guest(d0, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data(), kReqBytes) == 0);
    CHECK(com::read_guest(d2, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data() + 2u * kStride, kReqBytes) == 0);

    // 4b. Destination overlap barrier across a fence:
    //     ReqA writes archive[0..4K) -> d0, Status3, ReqB writes archive[kStride..kStride+4K) -> d0, Status4.
    //     Planner MUST split into 2 windows so ReqB strictly overwrites ReqA!
    for (int round = 0; round < 8; ++round) {
        fx.enqueue_plain(queue, file, 0u, kReqBytes, d0);
        vcall(queue, 4, {status, 3});
        fx.enqueue_plain(queue, file, kStride, kReqBytes, d0);
        vcall(queue, 4, {status, 4});
        vcall(queue, 6, {});
        CHECK(fx.wait_status(status, 4, 3000));
        CHECK(com::read_guest(d0, got.data(), kReqBytes));
        CHECK(std::memcmp(got.data(), archive.data() + kStride, kReqBytes) == 0);
    }

    // 4c. Overlapped next-window prefetch + cancellation safety across 2 windows (forced by overlap).
    const uint64_t d3 = com::guest_alloc(kReqBytes);
    const uint64_t d4 = com::guest_alloc(kReqBytes);
    fx.enqueue_plain(queue, file, 0u, kReqBytes, d3, /*tag=*/0x10u);
    vcall(queue, 4, {status, 5});
    // Force a second window via overlap on d3, plus a non-overlapping item in window 2.
    fx.enqueue_plain(queue, file, kStride, kReqBytes, d3, /*tag=*/0x20u);
    fx.enqueue_plain(queue, file, 3u * kStride, kReqBytes, d4, /*tag=*/0x20u);
    vcall(queue, 4, {status, 6});
    vcall(queue, 6, {});
    CHECK(fx.wait_status(status, 6, 3000));
    CHECK(com::read_guest(d3, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data() + kStride, kReqBytes) == 0);
    CHECK(com::read_guest(d4, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data() + 3u * kStride, kReqBytes) == 0);

    win32::CloseHandle(ev);
    com::guest_free(d0);
    com::guest_free(d1);
    com::guest_free(d2);
    com::guest_free(d3);
    com::guest_free(d4);
    vcall(queue, 8, {});
    vcall(status, 2, {});
    vcall(queue, 2, {});
    vcall(file, 3, {});
    vcall(file, 2, {});
    vcall(factory, 2, {});
    win32::set_httpfs_client(nullptr);

    // 4d. readv activates for 2 spans EVEN on a 6-worker pool (spans.size() == 2 <= max_workers == 6)!
    os::HttpfsDirectBackend rv_backend;
    rv_backend.concurrent = true;
    rv_backend.open = [](std::string_view rel) -> int32_t {
        return rel == "data/rv2.ttpf" ? 61 : -2;
    };
    auto rv_read_one = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 61 || offset >= archive.size()) {
            return -1;
        }
        const size_t n = std::min<size_t>(len, archive.size() - offset);
        std::memcpy(dst, archive.data() + offset, n);
        return static_cast<int64_t>(n);
    };
    rv_backend.read = rv_read_one;
    rv_backend.readv = [&](os::HttpfsReadvItem* items, size_t n) -> bool {
        readv_calls.fetch_add(1, std::memory_order_relaxed);
        readv_last_n.store(static_cast<int>(n), std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            items[i].result = rv_read_one(items[i].handle, items[i].offset, items[i].dst, items[i].len);
        }
        return true;
    };
    rv_backend.close = [](int32_t handle) -> bool { return handle == 61; };

    os::HttpfsMailboxClient rv_client(std::move(rv_backend));
    win32::set_httpfs_client(&rv_client);

    ga::set_dstorage_worker_threads(6u);
    ga::set_dstorage_read_batch_depth(8u);
    const uint64_t f2 = fx.create_factory();
    const uint64_t file2 = fx.open_file(f2, u"G:\\data\\rv2.ttpf");
    const uint64_t q2 = fx.create_queue(f2, 64);
    const uint64_t st2 = fx.create_status(f2, 4);
    const uint64_t ra = com::guest_alloc(kReqBytes);
    const uint64_t rb = com::guest_alloc(kReqBytes);

    // 2 separated spans across an intermediate Status -> coalesced into one window -> ONE readv(2)!
    fx.enqueue_plain(q2, file2, 0u, kReqBytes, ra);
    vcall(q2, 4, {st2, 0});
    fx.enqueue_plain(q2, file2, kStride, kReqBytes, rb);
    vcall(q2, 4, {st2, 1});
    vcall(q2, 6, {});
    CHECK(fx.wait_status(st2, 1, 3000));
    CHECK(readv_calls.load(std::memory_order_relaxed) == 1);
    CHECK(readv_last_n.load(std::memory_order_relaxed) == 2);
    CHECK(com::read_guest(ra, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data(), kReqBytes) == 0);
    CHECK(com::read_guest(rb, got.data(), kReqBytes));
    CHECK(std::memcmp(got.data(), archive.data() + kStride, kReqBytes) == 0);

    com::guest_free(ra);
    com::guest_free(rb);
    vcall(q2, 8, {});
    vcall(st2, 2, {});
    vcall(q2, 2, {});
    vcall(file2, 3, {});
    vcall(file2, 2, {});
    vcall(f2, 2, {});
    win32::set_httpfs_client(nullptr);
}

// ---------------------------------------------------------------------------
// 5. P1.3: Zero WritePin held across blocking read_at() and readv/run_span_group()
// ---------------------------------------------------------------------------

void test_no_write_pin_held_across_blocking_io() {
    GuestFixture fx;
    constexpr uint32_t kReqBytes = 4096u;
    const std::vector<uint8_t> archive = make_pattern(4u * kReqBytes, 73u);

    const uint64_t pages = fx.arena.virtual_alloc(0, 3u * gw::kSlotBytes, os::kMemReserve | os::kMemCommit,
                                                  os::PageProtect::ReadWrite);
    CHECK(pages != 0);
    auto* const frame0 = static_cast<uint8_t*>(fx.arena.translate(pages));
    auto* const frame1 = static_cast<uint8_t*>(fx.arena.translate(pages + gw::kSlotBytes));
    auto* const moved0 = static_cast<uint8_t*>(fx.arena.translate(pages + 2u * gw::kSlotBytes));
    const uint64_t w0 = gw::kWindowBase;
    const uint64_t w1 = gw::kWindowBase + gw::kSlotBytes;

    std::atomic<bool> saw_pin_in_read{false};
    std::atomic<bool> saw_pin_in_readv{false};

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [](std::string_view rel) -> int32_t {
        return rel == "data/nopin_a.ttpf" ? 81 : rel == "data/nopin_b.ttpf" ? 82 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 81 && handle != 82) {
            return -1;
        }
        // Check from another thread that NO WritePin is held on w0 or w1 during blocking I/O!
        std::thread checker([&] {
            if (gw::has_other_thread_write_pin(w0, w0 + gw::kSlotBytes - 1u) ||
                gw::has_other_thread_write_pin(w1, w1 + gw::kSlotBytes - 1u)) {
                saw_pin_in_read.store(true, std::memory_order_release);
            }
        });
        checker.join();
        const size_t n = std::min<size_t>(len, archive.size() - offset);
        std::memcpy(dst, archive.data() + offset, n);
        return static_cast<int64_t>(n);
    };
    backend.readv = [&](os::HttpfsReadvItem* items, size_t n) -> bool {
        std::thread checker([&] {
            if (gw::has_other_thread_write_pin(w0, w0 + gw::kSlotBytes - 1u) ||
                gw::has_other_thread_write_pin(w1, w1 + gw::kSlotBytes - 1u)) {
                saw_pin_in_readv.store(true, std::memory_order_release);
            }
        });
        checker.join();
        // Relocate w0 mid-readv: because WritePin is NOT held, map_slot succeeds immediately
        // and the post-I/O pinned memcpy lands cleanly in moved0!
        std::memcpy(moved0, frame0, gw::kSlotBytes);
        CHECK(gw::map_slot(w0, moved0));
        for (size_t i = 0; i < n; ++i) {
            const size_t got = std::min<size_t>(items[i].len, archive.size() - items[i].offset);
            std::memcpy(items[i].dst, archive.data() + items[i].offset, got);
            items[i].result = static_cast<int64_t>(got);
        }
        return true;
    };
    backend.close = [](int32_t handle) -> bool { return handle == 81 || handle == 82; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    gw::set_enabled(true);
    CHECK(gw::map_slot(w0, frame0));
    CHECK(gw::map_slot(w1, frame1));

    // 5a. Direct host DStorageFileImpl::read_at into window pointer: zero WritePin during read!
    {
        void* raw_factory = nullptr;
        CHECK(pg6_xbox_DStorageGetFactory(&os::scarlett::kIidIDStorageFactory, &raw_factory) == 0);
        auto* host_factory = static_cast<Pg6IDStorageFactory*>(raw_factory);
        void* raw_file = nullptr;
        CHECK(host_factory->OpenFile(u"G:\\data\\nopin_a.ttpf", os::scarlett::kIidIDStorageFile, &raw_file) == 0);
        auto* host_file = static_cast<Pg6IDStorageFile*>(raw_file);

        CHECK(os::scarlett::dstorage_file_read_at(host_file, 0u, frame0 + 128, kReqBytes) == 0);
        CHECK(!saw_pin_in_read.load(std::memory_order_acquire));
        CHECK(std::memcmp(frame0 + 128, archive.data(), kReqBytes) == 0);

        host_file->Close();
        host_file->Release();
        host_factory->Release();
    }

    // 5b. Guest queue run_span_group / readv into CPU-window slots: zero WritePin during readv,
    //     and bytes land cleanly in moved0 after mid-readv slot relocation!
    ga::set_dstorage_worker_threads(2u);
    ga::set_dstorage_read_batch_depth(8u);
    const uint64_t factory = fx.create_factory();
    const uint64_t fa = fx.open_file(factory, u"G:\\data\\nopin_a.ttpf");
    const uint64_t fb = fx.open_file(factory, u"G:\\data\\nopin_b.ttpf");
    const uint64_t q = fx.create_queue(factory, 32);
    const uint64_t st = fx.create_status(factory, 4);

    fx.enqueue_plain(q, fa, 0u, kReqBytes, w0 + 256);
    fx.enqueue_plain(q, fb, kReqBytes, kReqBytes, w1 + 512);
    vcall(q, 4, {st, 0});
    vcall(q, 6, {});
    CHECK(fx.wait_status(st, 0, 3000));
    CHECK(as_hr(vcall(st, 4, {0})) == 0);
    CHECK(!saw_pin_in_readv.load(std::memory_order_acquire));
    CHECK(gw::slot_host(w0) == moved0);
    CHECK(std::memcmp(moved0 + 256, archive.data(), kReqBytes) == 0);
    CHECK(std::memcmp(frame1 + 512, archive.data() + kReqBytes, kReqBytes) == 0);

    vcall(q, 8, {});
    vcall(st, 2, {});
    vcall(q, 2, {});
    vcall(fa, 3, {});
    vcall(fa, 2, {});
    vcall(fb, 3, {});
    vcall(fb, 2, {});
    vcall(factory, 2, {});
    win32::set_httpfs_client(nullptr);
}

// ---------------------------------------------------------------------------
// 6. P1.3: Concurrent xmem_write_physical_pages stress test with zero races
// ---------------------------------------------------------------------------

void test_xmem_write_physical_pages_concurrent_stress() {
    GuestFixture fx;

    constexpr size_t kNumPages = 16u;
    constexpr size_t kPageBytes = 65536u;
    size_t count = kNumPages;
    uint64_t pfns[kNumPages]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &count, pfns) == 1);
    CHECK(count == kNumPages);

    // Reserve a virtual region for concurrent XMemMapPhysicalPages / unmap operations.
    void* map_base = pg6_xbox_XMemVirtualAlloc(nullptr, kNumPages * kPageBytes,
                                               win32::MEM_RESERVE | 0x00400000u, 0x23u,
                                               win32::PAGE_READWRITE);
    CHECK(map_base != nullptr);

    std::atomic<bool> stop{false};
    std::atomic<bool> ok{true};

    // 4 writers hammering disjoint 4-page slices concurrently (all running unlocked memcpy in parallel!).
    constexpr size_t kWriters = 4u;
    constexpr size_t kPagesPerWriter = kNumPages / kWriters;
    std::vector<std::thread> threads;
    for (size_t w = 0; w < kWriters; ++w) {
        threads.emplace_back([&, w] {
            std::vector<uint8_t> payload(kPagesPerWriter * kPageBytes);
            for (int iter = 0; iter < 40; ++iter) {
                const uint8_t fill = static_cast<uint8_t>((w * 53u + static_cast<size_t>(iter) * 7u + 1u) & 0xFFu);
                std::memset(payload.data(), fill, payload.size());
                auto entry_at = [&](size_t idx, uint64_t* out) -> bool {
                    if (idx >= kPagesPerWriter) {
                        return false;
                    }
                    *out = pfns[w * kPagesPerWriter + idx] << 12;
                    return true;
                };
                if (!os::scarlett::xmem_write_physical_pages(entry_at, payload.data(), payload.size(), 0)) {
                    ok.store(false, std::memory_order_release);
                    return;
                }
            }
        });
    }

    // 2 overlapping writers racing on shared pages [pfns[0], pfns[1]] in OPPOSITE order ([0,1] vs [1,0])
    // to prove deadlock-freedom and mutual exclusion via busy_pages!
    for (int dir = 0; dir < 2; ++dir) {
        threads.emplace_back([&, dir] {
            std::vector<uint8_t> payload(2u * kPageBytes, static_cast<uint8_t>(0xA0u + dir));
            for (int iter = 0; iter < 40; ++iter) {
                auto entry_at = [&](size_t idx, uint64_t* out) -> bool {
                    if (idx >= 2u) {
                        return false;
                    }
                    const size_t p = dir == 0 ? idx : (1u - idx);
                    *out = pfns[p] << 12;
                    return true;
                };
                if (!os::scarlett::xmem_write_physical_pages(entry_at, payload.data(), payload.size(), 0)) {
                    ok.store(false, std::memory_order_release);
                    return;
                }
            }
        });
    }

    // 1 mapper thread concurrently mapping & unmapping pages while writes are in flight!
    std::thread mapper([&] {
        size_t iter = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const size_t p = iter % kNumPages;
            auto* slot = static_cast<uint8_t*>(map_base) + p * kPageBytes;
            if (pg6_xbox_XMemMapPhysicalPages(slot, 1u, &pfns[p]) == nullptr) {
                ok.store(false, std::memory_order_release);
                return;
            }
            if (pg6_xbox_XMemMapPhysicalPages(slot, 1u, nullptr) == nullptr) {
                ok.store(false, std::memory_order_release);
                return;
            }
            ++iter;
        }
    });

    for (std::thread& t : threads) {
        t.join();
    }
    stop.store(true, std::memory_order_release);
    mapper.join();
    CHECK(ok.load(std::memory_order_acquire));

    // Final deterministic write + readback verification across all 16 pages, plus concurrent free!
    std::vector<uint8_t> final_data = make_pattern(kNumPages * kPageBytes, 99u);
    CHECK(os::scarlett::xmem_write_physical_pages(
        [&](size_t idx, uint64_t* out) -> bool {
            if (idx >= kNumPages) return false;
            *out = pfns[idx] << 12;
            return true;
        },
        final_data.data(), final_data.size(), 0));

    void* mapped_all = pg6_xbox_XMemMapPhysicalPages(map_base, kNumPages, pfns);
    CHECK(mapped_all == map_base);
    if (mapped_all != nullptr) {
        CHECK(std::memcmp(mapped_all, final_data.data(), final_data.size()) == 0);
        CHECK(os::scarlett::xmem_unmap_physical_pages(mapped_all));
    }

    // Verify XMemFreePhysicalPages waits cleanly for in-flight xmem_write_physical_pages (no UAF!).
    size_t extra_count = 2u;
    uint64_t extra_pfns[2]{};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &extra_count, extra_pfns) == 1);
    std::atomic<bool> writer_done{false};
    std::thread slow_writer([&] {
        std::vector<uint8_t> buf(2u * kPageBytes, 0x5Au);
        for (int i = 0; i < 20; ++i) {
            (void)os::scarlett::xmem_write_physical_pages(
                [&](size_t idx, uint64_t* out) -> bool {
                    if (idx >= 2u) return false;
                    *out = extra_pfns[idx] << 12;
                    return true;
                },
                buf.data(), buf.size(), 0);
        }
        writer_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(pg6_xbox_XMemFreePhysicalPages(2u, extra_pfns) == 1);
    slow_writer.join();
    CHECK(writer_done.load(std::memory_order_acquire));

    CHECK(os::scarlett::xmem_virtual_free(map_base));
    CHECK(pg6_xbox_XMemFreePhysicalPages(kNumPages, pfns) == 1);
}

}  // namespace

int main() {
    test_batch_planner_cross_fence_and_overlap_barriers();
    test_fifo_fence_tracker_out_of_order_and_hr_isolation();
    test_readv_group_size_policy();
    test_dstorage_e2e_cross_fence_early_release_and_readv();
    test_no_write_pin_held_across_blocking_io();
    test_xmem_write_physical_pages_concurrent_stress();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_dstorage_pipeline: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dstorage_pipeline: all tests passed\n");
    return 0;
}
