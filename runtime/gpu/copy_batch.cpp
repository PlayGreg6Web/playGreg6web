#include "gpu/copy_batch.h"

#include <algorithm>
#include <atomic>
#include <cstdio>

namespace playgta6::gpu {

namespace copy_batch {
namespace {

struct AtomicTotals {
    std::array<std::atomic<uint64_t>, kKinds> copies{};
    std::array<std::atomic<uint64_t>, kKinds> bytes{};
    std::atomic<uint64_t> flushes{0};
    std::atomic<uint64_t> flushes_by_size[4] = {};
    std::atomic<uint64_t> dispatches{0};
    std::atomic<uint64_t> merged{0};
    std::atomic<uint64_t> overlap_splits{0};
    std::atomic<uint64_t> size_splits{0};
    std::atomic<uint64_t> params_writes{0};
    std::atomic<uint64_t> params_reused{0};
    std::atomic<uint64_t> mixed_kind_flushes{0};
};

AtomicTotals& g_totals() {
    static AtomicTotals t;
    return t;
}

void add(std::atomic<uint64_t>& a, uint64_t v) {
    if (v != 0) {
        a.fetch_add(v, std::memory_order_relaxed);
    }
}

uint64_t get(const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); }

size_t size_bucket(uint32_t copies) {
    return copies <= 1u ? 0u : copies <= 3u ? 1u : copies <= 7u ? 2u : 3u;
}

}  // namespace

const char* kind_name(Kind kind) noexcept {
    switch (kind) {
        case Kind::RoPackHeader: return "ro_pack_header";
        case Kind::RoPackEntry: return "ro_pack_entry";
        case Kind::StSpillHeader: return "st_spill_header";
        case Kind::DynHeap: return "dyn_heap";
        case Kind::HomeIn: return "home_in";
        case Kind::HomeOut: return "home_out";
        case Kind::Count: break;
    }
    return "?";
}

Totals totals() noexcept {
    const AtomicTotals& a = g_totals();
    Totals t;
    for (size_t i = 0; i < kKinds; ++i) {
        t.copies[i] = get(a.copies[i]);
        t.bytes[i] = get(a.bytes[i]);
    }
    t.flushes = get(a.flushes);
    for (size_t i = 0; i < 4; ++i) {
        t.flushes_by_size[i] = get(a.flushes_by_size[i]);
    }
    t.dispatches = get(a.dispatches);
    t.merged = get(a.merged);
    t.overlap_splits = get(a.overlap_splits);
    t.size_splits = get(a.size_splits);
    t.params_writes = get(a.params_writes);
    t.params_reused = get(a.params_reused);
    t.mixed_kind_flushes = get(a.mixed_kind_flushes);
    return t;
}

void reset_totals_for_test() noexcept {
    AtomicTotals& a = g_totals();
    for (size_t i = 0; i < kKinds; ++i) {
        a.copies[i] = 0;
        a.bytes[i] = 0;
    }
    a.flushes = 0;
    for (auto& f : a.flushes_by_size) {
        f = 0;
    }
    a.dispatches = 0;
    a.merged = 0;
    a.overlap_splits = 0;
    a.size_splits = 0;
    a.params_writes = 0;
    a.params_reused = 0;
    a.mixed_kind_flushes = 0;
}

std::string WindowReporter::report(uint64_t presents, const Totals& t) {
    if (!armed_) {
        armed_ = true;
        prev_presents_ = presents;
        prev_ = t;
        return {};
    }
    const uint64_t n = presents > prev_presents_ ? presents - prev_presents_ : 0;
    const double div = n != 0 ? static_cast<double>(n) : 1.0;
    auto per = [div](uint64_t cur, uint64_t prev) { return static_cast<double>(cur - prev) / div; };
    uint64_t copies = 0;
    for (size_t i = 0; i < kKinds; ++i) {
        copies += t.copies[i] - prev_.copies[i];
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "[copy_batch] presents %llu-%llu (%llu): %.0f copies/present (",
                  static_cast<unsigned long long>(prev_presents_), static_cast<unsigned long long>(presents),
                  static_cast<unsigned long long>(n), static_cast<double>(copies) / div);
    std::string line = buf;
    for (size_t i = 0; i < kKinds; ++i) {
        std::snprintf(buf, sizeof(buf), "%s%s %.0f/%.1fKB", i == 0 ? "" : " ", kind_name(static_cast<Kind>(i)),
                      per(t.copies[i], prev_.copies[i]), per(t.bytes[i], prev_.bytes[i]) / 1024.0);
        line += buf;
    }
    std::snprintf(buf, sizeof(buf),
                  "), %.0f dispatches, %.0f flushes (1: %.0f, 2-3: %.0f, 4-7: %.0f, 8+: %.0f), merged %.0f, "
                  "overlap splits %.1f, size splits %.0f, params writes %.0f, reused %.0f, mixed-kind flushes %.0f",
                  per(t.dispatches, prev_.dispatches), per(t.flushes, prev_.flushes),
                  per(t.flushes_by_size[0], prev_.flushes_by_size[0]),
                  per(t.flushes_by_size[1], prev_.flushes_by_size[1]),
                  per(t.flushes_by_size[2], prev_.flushes_by_size[2]),
                  per(t.flushes_by_size[3], prev_.flushes_by_size[3]), per(t.merged, prev_.merged),
                  per(t.overlap_splits, prev_.overlap_splits), per(t.size_splits, prev_.size_splits),
                  per(t.params_writes, prev_.params_writes),
                  per(t.params_reused, prev_.params_reused), per(t.mixed_kind_flushes, prev_.mixed_kind_flushes));
    line += buf;
    prev_presents_ = presents;
    prev_ = t;
    return line;
}

}  // namespace copy_batch

namespace {

bool ranges_overlap(uint64_t a, uint32_t a_words, uint64_t b, uint32_t b_words) {
    return a < b + uint64_t{b_words} * 4u && b < a + uint64_t{a_words} * 4u;
}

}  // namespace

CopyBatch::Flush CopyBatch::plan() noexcept {
    Flush f;
    run_count_ = 0;
    for (uint32_t i = 0; i < count_; ++i) {
        const Pending& p = pending_[i];
        const uint32_t groups = ro_pack::copy_dispatch_workgroups(p.op.word_len);
        if (run_count_ != 0) {
            Run& r = runs_[run_count_ - 1];
            if (r.bind_group == p.bind_group && r.entries < copy_batch::kRunEntries &&
                p.op.src_buffer_id != p.op.dst_buffer_id) {
                bool overlap = false;
                for (uint32_t k = r.first; k < r.first + r.entries && !overlap; ++k) {
                    const ro_pack::CopyOp& q = pending_[k].op;
                    overlap = ranges_overlap(q.dst_byte_offset, q.word_len, p.op.dst_byte_offset, p.op.word_len);
                }
                const uint64_t grid = uint64_t{std::max(r.groups, groups)} * (r.entries + 1u);
                const bool even = grid <= 2u * (r.sum_groups + groups);
                if (!overlap && even) {
                    ++r.entries;
                    r.groups = std::max(r.groups, groups);
                    r.sum_groups += groups;
                    ++f.merged;
                    continue;
                }
                ++(overlap ? f.overlap_splits : f.size_splits);
            }
        }
        runs_[run_count_++] = Run{i, 1u, groups, groups, p.bind_group};
    }
    return f;
}

uint32_t CopyBatch::write_params(uint32_t first_run, uint32_t slots) noexcept {
    const Run& last = runs_[first_run + slots - 1];
    const uint32_t bytes = (slots - 1u) * copy_batch::kSlotBytes +
                           last.entries * static_cast<uint32_t>(sizeof(ro_pack::CopyPassParams));
    std::memset(staging_.data(), 0, bytes);
    for (uint32_t r = 0; r < slots; ++r) {
        const Run& run = runs_[first_run + r];
        for (uint32_t e = 0; e < run.entries; ++e) {
            ro_pack::CopyPassParams p = ro_pack::copy_pass_params(pending_[run.first + e].op);
            p.stride = run.groups * ro_pack::kCopyWorkgroupSize;  // the dispatch's x * 64
            std::memcpy(staging_.data() + r * copy_batch::kSlotBytes + e * sizeof(p), &p, sizeof(p));
        }
    }
    return bytes;
}

void CopyBatch::record(const Flush& f) const noexcept {
    copy_batch::AtomicTotals& a = copy_batch::g_totals();
    std::array<uint64_t, copy_batch::kKinds> copies{};
    std::array<uint64_t, copy_batch::kKinds> bytes{};
    for (uint32_t i = 0; i < count_; ++i) {
        const size_t k = static_cast<size_t>(pending_[i].kind);
        ++copies[k];
        bytes[k] += uint64_t{pending_[i].op.word_len} * 4u;
    }
    uint32_t kinds = 0;
    for (size_t k = 0; k < copy_batch::kKinds; ++k) {
        kinds += copies[k] != 0 ? 1u : 0u;
        copy_batch::add(a.copies[k], copies[k]);
        copy_batch::add(a.bytes[k], bytes[k]);
    }
    copy_batch::add(a.flushes, 1);
    copy_batch::add(a.flushes_by_size[copy_batch::size_bucket(count_)], 1);
    copy_batch::add(a.dispatches, run_count_);
    copy_batch::add(a.merged, f.merged);
    copy_batch::add(a.overlap_splits, f.overlap_splits);
    copy_batch::add(a.size_splits, f.size_splits);
    copy_batch::add(a.params_writes, f.params_writes);
    copy_batch::add(a.params_reused, f.params_reused);
    copy_batch::add(a.mixed_kind_flushes, kinds > 1u ? 1u : 0u);
}

}  // namespace playgta6::gpu
