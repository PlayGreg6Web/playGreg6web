#include "gpu/eager_pso.h"

#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <utility>

#include "gpu/device_generation.h"

namespace playgta6::gpu::eager_pso {

namespace {

std::atomic<bool> g_enabled{false};
std::mutex g_log_mutex;
std::function<void(const std::string&)> g_log;  // under g_log_mutex

std::atomic<uint64_t> g_emitted_graphics{0};
std::atomic<uint64_t> g_emitted_compute{0};
std::atomic<uint64_t> g_shared{0};
std::atomic<uint64_t> g_skipped{0};
std::atomic<uint64_t> g_first_uses{0};
std::atomic<uint64_t> g_hit{0};
std::atomic<uint64_t> g_miss{0};
std::atomic<uint64_t> g_miss_by[MissBits::Count];
std::atomic<uint64_t> g_dropped{0};
std::atomic<uint64_t> g_rerequested{0};
std::atomic<uint64_t> g_outstanding{0};
std::atomic<uint32_t> g_max_outstanding{kDefaultMaxOutstanding};
std::atomic<uint32_t> g_generation{0};

// Window lines: start of the current window, and the totals at the previous line (under g_log_mutex).
std::atomic<uint64_t> g_window_start_ms{0};
uint64_t g_window_prev_sent = 0;
uint64_t g_window_prev_dropped = 0;
uint64_t g_window_prev_hit = 0;
uint64_t g_window_prev_miss = 0;

template <typename T>
bool differs(const T& a, const T& b) noexcept {
    return std::memcmp(&a, &b, sizeof(T)) != 0;
}

uint64_t now_ms() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void log_line(const std::string& line) {
    std::lock_guard lock(g_log_mutex);
    if (g_log) {
        g_log(line);
    }
}

// Logs a window line once kWindowMs passed since the previous one (the first call starts the window).
void maybe_log_window() {
    const uint64_t now = now_ms();
    uint64_t start = g_window_start_ms.load(std::memory_order_relaxed);
    if (start == 0) {
        g_window_start_ms.compare_exchange_strong(start, now, std::memory_order_relaxed);
        return;
    }
    if (now - start < kWindowMs || !g_window_start_ms.compare_exchange_strong(start, now, std::memory_order_relaxed)) {
        return;
    }
    log_line(window_line(now - start));
}

// Logs the counters at first uses 1, 16, 64, 256 and then every 512th.
void note_first_use_done(uint64_t n) {
    if (n == 1 || n == 16 || n == 64 || n == 256 || n % 512 == 0) {
        log_line(stats_line());
    }
    maybe_log_window();
}

// Worker device recovery (gpu/device_generation.h): eager pipelines sent before it are not in its replay log.
void on_device_generation(uint32_t) { note_device_recovered(); }

}  // namespace

void configure(Options options) {
    device_generation::add_listener(on_device_generation);
    {
        std::lock_guard lock(g_log_mutex);
        g_log = std::move(options.log);
    }
    g_max_outstanding.store(options.max_outstanding, std::memory_order_relaxed);
    g_enabled.store(options.enabled, std::memory_order_release);
}

bool enabled() noexcept { return g_enabled.load(std::memory_order_acquire); }

pso::PipelineVariantState predicted_variant(const pso::GraphicsPsoTranslation& t) noexcept {
    pso::PipelineVariantState v{};
    v.flags = pso::VariantFlags::BoundTargets;
    v.num_render_targets = t.num_render_targets;
    for (uint32_t i = 0; i < t.num_render_targets && i < pso::kMaxColorTargets; ++i) {
        v.rtv_formats[i] = t.rtv_formats[i];
    }
    v.dsv_format = t.dsv_format;
    v.sample_count = t.sample_count == 0 ? 1u : t.sample_count;
    return v;
}

uint32_t key_diff(const pso::GraphicsPipelineKey& a, const pso::GraphicsPipelineKey& b) noexcept {
    uint32_t bits = 0;
    if (a.color_target_count != b.color_target_count || differs(a.color_targets, b.color_targets)) {
        bits |= MissBits::Targets;
    }
    if (differs(a.depth_stencil, b.depth_stencil)) {
        bits |= MissBits::Depth;
    }
    if (differs(a.primitive, b.primitive)) {
        bits |= MissBits::Primitive;
    }
    if (differs(a.multisample, b.multisample)) {
        bits |= MissBits::Multisample;
    }
    if (a.vertex_buffer_count != b.vertex_buffer_count || a.vertex_attribute_count != b.vertex_attribute_count ||
        differs(a.vertex_buffers, b.vertex_buffers) || differs(a.vertex_attributes, b.vertex_attributes)) {
        bits |= MissBits::Vertex;
    }
    if (bits == 0 && differs(a, b)) {
        bits |= MissBits::Other;
    }
    return bits;
}

bool try_reserve() noexcept {
    const uint64_t cap = g_max_outstanding.load(std::memory_order_relaxed);
    uint64_t n = g_outstanding.load(std::memory_order_relaxed);
    while (n < cap) {
        if (g_outstanding.compare_exchange_weak(n, n + 1, std::memory_order_relaxed)) {
            return true;
        }
    }
    g_dropped.fetch_add(1, std::memory_order_relaxed);
    maybe_log_window();
    return false;
}

void release() noexcept {
    uint64_t n = g_outstanding.load(std::memory_order_relaxed);
    while (n > 0 && !g_outstanding.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)) {
    }
}

void note_device_recovered() {
    g_generation.fetch_add(1, std::memory_order_acq_rel);
    log_line(stats_line());
}

uint32_t recovery_generation() noexcept { return g_generation.load(std::memory_order_acquire); }

Mark::~Mark() {
    if (outstanding_.load(std::memory_order_relaxed)) {
        release();
    }
}

void Mark::set(uint32_t pipeline_id, const pso::GraphicsPipelineKey* key, bool sent) {
    pipeline_id_ = pipeline_id;
    key_ = key != nullptr ? std::make_unique<pso::GraphicsPipelineKey>(*key) : nullptr;
    generation_.store(recovery_generation(), std::memory_order_relaxed);
    outstanding_.store(sent, std::memory_order_release);
}

bool Mark::first_use() noexcept {
    if (pipeline_id_ == 0 || used_.load(std::memory_order_relaxed) || used_.exchange(true)) {
        return false;
    }
    if (outstanding_.exchange(false)) {
        release();
    }
    return true;
}

bool Mark::claim_rerequest(uint32_t pipeline_id) noexcept {
    if (pipeline_id == 0 || pipeline_id != pipeline_id_ || !outstanding_.load(std::memory_order_acquire)) {
        return false;
    }
    const uint32_t now = recovery_generation();
    uint32_t sent = generation_.load(std::memory_order_relaxed);
    return sent != now && generation_.compare_exchange_strong(sent, now, std::memory_order_relaxed);
}

void note_emitted(bool compute) noexcept {
    (compute ? g_emitted_compute : g_emitted_graphics).fetch_add(1, std::memory_order_relaxed);
    maybe_log_window();
}

void note_shared() noexcept { g_shared.fetch_add(1, std::memory_order_relaxed); }

void note_skipped() noexcept { g_skipped.fetch_add(1, std::memory_order_relaxed); }

void note_rerequested() noexcept { g_rerequested.fetch_add(1, std::memory_order_relaxed); }

void note_graphics_first_use(const Mark& mark, uint32_t pipeline_id, const pso::GraphicsPipelineKey* created_key) {
    if (pipeline_id == mark.pipeline_id()) {
        g_hit.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_miss.fetch_add(1, std::memory_order_relaxed);
        const uint32_t bits = created_key != nullptr && mark.key() != nullptr ? key_diff(*mark.key(), *created_key)
                                                                               : MissBits::Other;
        for (uint32_t i = 0; i < MissBits::Count; ++i) {
            if ((bits & (1u << i)) != 0) {
                g_miss_by[i].fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    note_first_use_done(g_first_uses.fetch_add(1, std::memory_order_relaxed) + 1);
}

void note_compute_first_use(bool hit) {
    (hit ? g_hit : g_miss).fetch_add(1, std::memory_order_relaxed);
    if (!hit) {
        g_miss_by[std::countr_zero(MissBits::Other)].fetch_add(1, std::memory_order_relaxed);
    }
    note_first_use_done(g_first_uses.fetch_add(1, std::memory_order_relaxed) + 1);
}

Stats stats() noexcept {
    Stats s;
    s.emitted_graphics = g_emitted_graphics.load(std::memory_order_relaxed);
    s.emitted_compute = g_emitted_compute.load(std::memory_order_relaxed);
    s.shared = g_shared.load(std::memory_order_relaxed);
    s.skipped = g_skipped.load(std::memory_order_relaxed);
    s.dropped = g_dropped.load(std::memory_order_relaxed);
    s.rerequested = g_rerequested.load(std::memory_order_relaxed);
    s.outstanding = g_outstanding.load(std::memory_order_relaxed);
    s.recoveries = g_generation.load(std::memory_order_relaxed);
    s.first_uses = g_first_uses.load(std::memory_order_relaxed);
    s.hit = g_hit.load(std::memory_order_relaxed);
    s.miss = g_miss.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < MissBits::Count; ++i) {
        s.miss_by[i] = g_miss_by[i].load(std::memory_order_relaxed);
    }
    return s;
}

std::string stats_line() {
    const Stats s = stats();
    char line[448];
    std::snprintf(line, sizeof(line),
                  "[eager_pso] emitted_graphics=%llu emitted_compute=%llu shared=%llu skipped=%llu dropped=%llu "
                  "outstanding=%llu rerequested=%llu recoveries=%llu first_uses=%llu hit=%llu miss=%llu "
                  "miss_targets=%llu miss_depth=%llu miss_primitive=%llu miss_multisample=%llu miss_vertex=%llu "
                  "miss_other=%llu",
                  static_cast<unsigned long long>(s.emitted_graphics),
                  static_cast<unsigned long long>(s.emitted_compute), static_cast<unsigned long long>(s.shared),
                  static_cast<unsigned long long>(s.skipped), static_cast<unsigned long long>(s.dropped),
                  static_cast<unsigned long long>(s.outstanding), static_cast<unsigned long long>(s.rerequested),
                  static_cast<unsigned long long>(s.recoveries), static_cast<unsigned long long>(s.first_uses),
                  static_cast<unsigned long long>(s.hit), static_cast<unsigned long long>(s.miss),
                  static_cast<unsigned long long>(s.miss_by[0]), static_cast<unsigned long long>(s.miss_by[1]),
                  static_cast<unsigned long long>(s.miss_by[2]), static_cast<unsigned long long>(s.miss_by[3]),
                  static_cast<unsigned long long>(s.miss_by[4]), static_cast<unsigned long long>(s.miss_by[5]));
    return line;
}

std::string window_line(uint64_t window_ms) {
    const Stats s = stats();
    const uint64_t sent = s.emitted_graphics + s.emitted_compute;
    char line[256];
    std::lock_guard lock(g_log_mutex);
    std::snprintf(line, sizeof(line),
                  "[eager_pso] window ms=%llu sent=%llu dropped=%llu hit=%llu miss=%llu outstanding=%llu",
                  static_cast<unsigned long long>(window_ms),
                  static_cast<unsigned long long>(sent - g_window_prev_sent),
                  static_cast<unsigned long long>(s.dropped - g_window_prev_dropped),
                  static_cast<unsigned long long>(s.hit - g_window_prev_hit),
                  static_cast<unsigned long long>(s.miss - g_window_prev_miss),
                  static_cast<unsigned long long>(s.outstanding));
    g_window_prev_sent = sent;
    g_window_prev_dropped = s.dropped;
    g_window_prev_hit = s.hit;
    g_window_prev_miss = s.miss;
    return line;
}

void reset_stats() noexcept {
    for (std::atomic<uint64_t>* c : {&g_emitted_graphics, &g_emitted_compute, &g_shared, &g_skipped, &g_first_uses,
                                     &g_hit, &g_miss, &g_dropped, &g_rerequested, &g_outstanding,
                                     &g_window_start_ms}) {
        c->store(0, std::memory_order_relaxed);
    }
    for (std::atomic<uint64_t>& c : g_miss_by) {
        c.store(0, std::memory_order_relaxed);
    }
    std::lock_guard lock(g_log_mutex);
    g_window_prev_sent = g_window_prev_dropped = g_window_prev_hit = g_window_prev_miss = 0;
}

}  // namespace playgta6::gpu::eager_pso
