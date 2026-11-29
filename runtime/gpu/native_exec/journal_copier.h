#pragma once
// The byte work of the executor's device-loss journal (native_executor.cpp "device loss recovery") on a
// worker thread: copying buffer / texture write payloads into the journal, zeroing the gap before a write,
// freeing replaced storage. The executor still makes every journal decision (what is kept, sizes, budget)
// at the packet, so the journal's structure is the same as with inline copies; only the bytes land later.
//
// Rules (tests/test_journal_copier.cpp):
// - Jobs run in submission order, so a later write to the same bytes wins, as inline.
// - A source must stay valid until sync() (the executor syncs before execute() returns: the batch the
//   payloads point into is the caller's).
// - A destination must stay allocated until the jobs writing it are done: storage is never freed or
//   moved by the caller while it may have pending jobs; it goes through release() (freed after every
//   earlier job) and JournalBytes::grow() (the old bytes are copied by a job, the old block released).
// - Bytes are read on the executor only after sync(), except those it wrote itself (a header copied
//   inline at the packet).
// - A job below the inline threshold runs on the calling thread when the worker has nothing pending
//   (every earlier job is done, so the order holds); 0 threads: everything inline.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

namespace playgta6::gpu::native_exec {

class JournalCopier {
public:
    static constexpr size_t kDefaultInlineBytes = 4096;

    explicit JournalCopier(bool threaded = true, size_t inline_bytes = kDefaultInlineBytes)
        : inline_bytes_(inline_bytes) {
        if (threaded) worker_ = std::thread([this] { run(); });
    }
    ~JournalCopier() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        worker_.join();  // after the queue drained: every pending write and free is done
    }
    JournalCopier(const JournalCopier&) = delete;
    JournalCopier& operator=(const JournalCopier&) = delete;

    void copy(uint8_t* dst, const uint8_t* src, size_t n) {
        if (n) submit({dst, src, n, nullptr});
    }
    void zero(uint8_t* dst, size_t n) {
        if (n) submit({dst, nullptr, n, nullptr});
    }
    // Frees `block` once every job submitted before it is done.
    void release(std::unique_ptr<uint8_t[]> block) {
        if (!block) return;
        if (!worker_.joinable() || idle()) return;  // nothing can still write it
        submit({nullptr, nullptr, 0, block.release()});
    }
    // Every submitted job is done (its bytes visible to this thread).
    void sync() {
        if (idle()) return;
        const uint64_t t0 = now_ns();
        std::unique_lock<std::mutex> lock(mu_);
        done_cv_.wait(lock, [this] { return done_.load(std::memory_order_acquire) == queued_; });
        wait_ns_ += now_ns() - t0;
        ++waits_;
    }
    bool idle() const { return done_.load(std::memory_order_acquire) == queued_; }

    uint64_t offloaded_bytes() const { return offloaded_bytes_; }  // bytes copied / zeroed by the worker
    uint64_t sync_wait_ns() const { return wait_ns_; }               // executor time spent waiting in sync()
    uint64_t sync_waits() const { return waits_; }

private:
    struct Job {
        uint8_t* dst;
        const uint8_t* src;  // null: zero dst
        size_t n;
        uint8_t* free_block;  // non-null: a release
    };

    static uint64_t now_ns() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    }
    static void run_job(const Job& j) {
        if (j.free_block) delete[] j.free_block;
        else if (j.src) std::memcpy(j.dst, j.src, j.n);
        else std::memset(j.dst, 0, j.n);
    }

    void submit(const Job& j) {
        if (!worker_.joinable() || (j.n < inline_bytes_ && !j.free_block && idle())) {
            run_job(j);
            return;
        }
        if (!j.free_block) offloaded_bytes_ += j.n;
        bool wake;
        {
            std::lock_guard<std::mutex> lock(mu_);
            jobs_.push_back(j);
            ++queued_;
            wake = sleeping_;
        }
        if (wake) cv_.notify_one();
    }

    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            if (jobs_.empty()) {
                if (stop_) return;
                sleeping_ = true;
                cv_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
                sleeping_ = false;
                continue;
            }
            const Job j = jobs_.front();
            jobs_.pop_front();
            lock.unlock();
            run_job(j);
            lock.lock();
            // Under the lock: sync() checks its predicate under it, so the wakeup cannot be missed.
            done_.fetch_add(1, std::memory_order_release);
            if (done_.load(std::memory_order_relaxed) == queued_) done_cv_.notify_all();
        }
    }

    const size_t inline_bytes_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> jobs_;
    uint64_t queued_ = 0;  // written under mu_ by the submitting thread, which alone also reads it unlocked
    std::atomic<uint64_t> done_{0};
    bool sleeping_ = false;
    bool stop_ = false;
    uint64_t offloaded_bytes_ = 0, wait_ns_ = 0, waits_ = 0;
    std::thread worker_;
};

// A journal payload: an uninitialized heap block (the copier fills it) with its used size. Moving it
// keeps the block's address, so pending jobs stay valid when the journal's containers move entries.
struct JournalBytes {
    std::unique_ptr<uint8_t[]> block;
    size_t used = 0;
    size_t cap = 0;

    uint8_t* data() { return block.get(); }
    const uint8_t* data() const { return block.get(); }
    size_t size() const { return used; }
    bool empty() const { return used == 0; }

    // Sized `n`, contents left to the caller (nothing pending may target the old block).
    void allocate(size_t n) {
        block.reset(n ? new uint8_t[n] : nullptr);
        used = cap = n;
    }
    // Grows to `n` bytes (n > size()); bytes [size(), n) are left to the caller. A new block (capacity
    // doubled, at most `max_cap`) gets the old bytes by a job, after every earlier job writing them.
    void grow(size_t n, size_t max_cap, JournalCopier& c) {
        if (n > cap) {
            const size_t ncap = std::max(n, std::min(max_cap, cap * 2));
            std::unique_ptr<uint8_t[]> nb(new uint8_t[ncap]);
            c.copy(nb.get(), block.get(), used);
            c.release(std::move(block));
            block = std::move(nb);
            cap = ncap;
        }
        used = n;
    }
    // Frees the block after the jobs that may still write it.
    void release(JournalCopier& c) {
        c.release(std::move(block));
        used = cap = 0;
    }
};

}  // namespace playgta6::gpu::native_exec
