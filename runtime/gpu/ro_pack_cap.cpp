#include "gpu/ro_pack_cap.h"

#include <algorithm>
#include <cstdio>

#include "os/os_shim.h"

namespace playgta6::gpu::ro_pack {

namespace {

std::atomic<bool> g_uncapped{false};

void store_max(std::atomic<uint64_t>& slot, uint64_t value) noexcept {
    uint64_t cur = slot.load(std::memory_order_relaxed);
    while (value > cur && !slot.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}

}  // namespace

void set_uncapped(bool uncapped) noexcept { g_uncapped.store(uncapped, std::memory_order_relaxed); }

bool uncapped() noexcept { return g_uncapped.load(std::memory_order_relaxed); }

uint32_t entry_cap_bytes() noexcept {
    return uncapped() ? static_cast<uint32_t>(kUncappedSetBytes) : kDefaultMaxEntryBytes;
}

uint64_t set_cap_bytes(uint64_t configured_max_slab_bytes) noexcept {
    return uncapped() ? std::max(configured_max_slab_bytes, kUncappedSetBytes) : configured_max_slab_bytes;
}

PoolConfig effective_pool_config(PoolConfig base) noexcept {
    if (uncapped()) {
        base.max_slab_bytes = std::max(base.max_slab_bytes, kUncappedSetBytes);
        base.max_total_bytes = std::max(base.max_total_bytes, kUncappedPoolBytes);
    }
    return base;
}

CapCounters& cap_counters() noexcept {
    static CapCounters c;
    return c;
}

void note_plan(const PackPlan& plan) noexcept {
    CapCounters& c = cap_counters();
    c.sets.fetch_add(1, std::memory_order_relaxed);
    c.entries.fetch_add(plan.non_zero_entries, std::memory_order_relaxed);
    c.copied_bytes.fetch_add(plan.copied_bytes, std::memory_order_relaxed);
    c.truncated.fetch_add(plan.truncated_entries, std::memory_order_relaxed);
    c.truncated_bytes.fetch_add(plan.truncated_bytes, std::memory_order_relaxed);
    c.over_default.fetch_add(plan.over_default_entries, std::memory_order_relaxed);
    c.over_default_bytes.fetch_add(plan.over_default_bytes, std::memory_order_relaxed);
    c.direct.fetch_add(plan.direct_entries, std::memory_order_relaxed);
    c.direct_bytes.fetch_add(plan.direct_bytes, std::memory_order_relaxed);
    c.direct_truncated.fetch_add(plan.direct_truncated_entries, std::memory_order_relaxed);
    store_max(c.max_entry_bytes, plan.max_view_bytes);
    store_max(c.max_set_bytes, plan.view_bytes);
}

std::string report_window(uint64_t presents) {
    static constexpr size_t kFields = 10;
    static bool armed = false;
    static uint64_t prev_presents = 0;
    static uint64_t prev[kFields] = {};
    CapCounters& c = cap_counters();
    const std::atomic<uint64_t>* fields[kFields] = {&c.sets,      &c.entries,         &c.copied_bytes,
                                                    &c.truncated, &c.truncated_bytes, &c.over_default,
                                                    &c.over_default_bytes, &c.direct, &c.direct_bytes,
                                                    &c.direct_truncated};
    uint64_t now[kFields];
    for (size_t i = 0; i < kFields; ++i) {
        now[i] = fields[i]->load(std::memory_order_relaxed);
    }
    const uint64_t max_entry = c.max_entry_bytes.exchange(0, std::memory_order_relaxed);
    const uint64_t max_set = c.max_set_bytes.exchange(0, std::memory_order_relaxed);
    if (!armed || presents <= prev_presents) {
        armed = true;
        prev_presents = presents;
        std::copy(now, now + kFields, prev);
        return {};
    }
    const double n = static_cast<double>(presents - prev_presents);
    auto per = [&](size_t i) { return static_cast<double>(now[i] - prev[i]) / n; };
    auto mb = [&](size_t i) { return per(i) / (1024.0 * 1024.0); };
    char buf[480];
    std::snprintf(buf, sizeof(buf),
                  "[ro_pack] presents=%llu mode=%s per_present: sets=%.0f entries=%.0f copy_mb=%.1f truncated=%.0f "
                  "truncated_mb=%.1f over4m=%.0f over4m_mb=%.1f direct=%.0f direct_mb=%.1f direct_truncated=%.0f window_max_entry_mb=%.1f "
                  "window_max_set_mb=%.1f",
                  static_cast<unsigned long long>(presents - prev_presents), uncapped() ? "uncapped" : "capped",
                  per(0), per(1), mb(2), per(3), mb(4), per(5), mb(6), per(7), mb(8), per(9),
                  static_cast<double>(max_entry) / (1024.0 * 1024.0), static_cast<double>(max_set) / (1024.0 * 1024.0));
    prev_presents = presents;
    std::copy(now, now + kFields, prev);
    return std::string(buf);
}

void log_window(uint64_t presents) {
    if (const std::string line = report_window(presents); !line.empty()) {
        os::log(line);
    }
}

}  // namespace playgta6::gpu::ro_pack
