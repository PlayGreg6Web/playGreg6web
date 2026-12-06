#include "gpu/indirect_writer_trace.h"

#include <cinttypes>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>

namespace playgta6::gpu::writer_trace {

void WriteLog::note(Write w) {
    w.seq = ++count_;
    ring_[(w.seq - 1) % ring_.size()] = w;
}

Verdict WriteLog::classify(uint32_t args_id, uint64_t args_offset, uint64_t args_va, uint64_t bytes,
                           uint64_t min_frame) const {
    Verdict v;
    const uint64_t n = size();
    for (uint64_t i = 0; i < n; ++i) {  // newest first
        const Write& w = ring_[(count_ - 1 - i) % ring_.size()];
        if (w.frame < min_frame) {
            break;
        }
        if (w.resource_id == args_id && !w.relocated) {
            if (w.offset > args_offset || args_offset + bytes > w.offset + w.bytes) {
                ++v.elsewhere;
                continue;
            }
            ++(w.emitted ? v.same : v.dropped);
        } else if (args_va != 0 && w.va != 0 && w.va <= args_va && args_va + bytes <= w.va + w.bytes) {
            ++(w.relocated ? v.relocated : v.alias);
        } else {
            continue;
        }
        if (v.last.seq == 0) {
            v.last = w;
        }
    }
    return v;
}

void RelocationMap::note(uint32_t home_id, uint64_t home_offset, uint64_t va, uint64_t size) {
    if (ranges_.size() >= 65536) {
        ranges_.clear();  // bounded: homes are reused, the recent ones are noted again on their next hit
    }
    ranges_[{home_id, home_offset}] = Range{va, size};
}

uint64_t RelocationMap::va_of(uint32_t home_id, uint64_t offset) const {
    auto it = ranges_.upper_bound({home_id, offset});
    if (it == ranges_.begin()) {
        return 0;
    }
    --it;
    if (it->first.first != home_id || offset - it->first.second >= it->second.size) {
        return 0;
    }
    return it->second.va + (offset - it->first.second);
}

const char* kind_name(WriteKind k) {
    switch (k) {
    case WriteKind::Dispatch: return "dispatch";
    case WriteKind::DispatchIndirect: return "dispatch_indirect";
    case WriteKind::Copy: return "copy";
    default: return "?";
    }
}

static const char* const kBucketNames[kBuckets] = {"none", "same", "alias", "relocated", "dropped", "elsewhere"};

size_t bucket_index(const Verdict& v) {
    if (v.same != 0) return 1;
    if (v.alias != 0) return 2;
    if (v.relocated != 0) return 3;
    if (v.dropped != 0) return 4;
    if (v.elsewhere != 0) return 5;
    return 0;
}

const char* bucket_name(const Verdict& v) {
    return kBucketNames[bucket_index(v)];
}

void Trace::configure(uint32_t samples, LogFn log) {
    std::lock_guard lock(mu_);
    log_ = std::move(log);
    if (samples != 0 && samples_ == nullptr) {
        samples_ = std::make_unique<Sample[]>(samples);  // never freed: read-backs land here
        capacity_ = samples;
        writer_capacity_ = std::min<uint32_t>(256, samples);
        writers_ = std::make_unique<WriterSample[]>(writer_capacity_);
    }
    enabled_.store(samples != 0 && samples_ != nullptr, std::memory_order_relaxed);
}

void Trace::set_present_count(std::function<uint64_t()> fn) {
    std::lock_guard lock(mu_);
    if (!present_count_) {
        present_count_ = std::move(fn);
    }
}

void Trace::set_sample_gate(std::function<bool()> open) {
    std::lock_guard lock(mu_);
    gate_ = std::move(open);
}

void Trace::set_consumers(std::unordered_set<uint64_t> shaders) {
    std::lock_guard lock(mu_);
    consumers_ = std::move(shaders);
}

void Trace::set_new_consumers(bool on) {
    std::lock_guard lock(mu_);
    new_consumers_ = on;
}

void Trace::note_cpu_view(uint32_t args_id, uint64_t args_offset, const uint32_t words[3]) {
    std::lock_guard lock(mu_);
    cpu_view_.args_id = args_id;
    cpu_view_.args_offset = args_offset;
    std::copy(words, words + 3, cpu_view_.words);
    cpu_view_.valid = true;
}

uint64_t Trace::frame() const {
    return present_count_ ? present_count_() : 0;
}

void Trace::note_write(Write w) {
    std::lock_guard lock(mu_);
    w.frame = frame();
    if (const uint64_t va = relocations_.va_of(w.resource_id, w.offset); va != 0) {
        w.relocated = true;
        w.va = va;
    }
    log_ring_.note(w);
}

void Trace::note_relocation(uint32_t home_id, uint64_t home_offset, uint64_t va, uint64_t size) {
    std::lock_guard lock(mu_);
    relocations_.note(home_id, home_offset, va, size);
}

Sample* Trace::begin_sample(uint32_t type, uint32_t args_id, uint64_t args_offset, uint64_t args_va,
                            uint64_t shader) {
    std::lock_guard lock(mu_);
    const CpuView cpu = cpu_view_;
    cpu_view_.valid = false;
    if (args_buffers_.size() < 4096) {
        args_buffers_.insert(args_id);
    }
    if (gate_ && !gate_()) {
        if (new_consumers_ && type == 105 && pre_gate_shaders_.size() < 65536) {
            pre_gate_shaders_.insert(shader);
        }
        return nullptr;  // not counted as seen: the every-7th spread starts when the gate opens
    }
    if (new_consumers_) {
        if (type != 105 || pre_gate_shaders_.contains(shader) || taken_ >= capacity_) {
            return nullptr;
        }
        uint32_t& n = new_per_shader_[shader];
        if (n >= 16) {
            return nullptr;
        }
        ++n;
    }
    const bool gpu_driven = type == 10 || type == 105;
    const uint64_t seen = seen_[gpu_driven ? 0 : 1]++;
    // Spread the samples over the run: every 7th type-105 / mesh command (they are interleaved),
    // every 97th of the others.
    const uint64_t now = frame();
    if (now != sample_frame_) {
        sample_frame_ = now;
        frame_samples_ = 0;
    }
    const bool cpu_match = cpu.valid && cpu.args_id == args_id && cpu.args_offset == args_offset;
    // A record the guest CPU sees as huge (>= 32768 groups) is always sampled (at most 64).
    bool forced = cpu_match && cpu.words[0] >= 0x8000u && forced_ < 64;
    // A consumer filter samples every command of the listed compute shaders (and nothing else).
    if (!consumers_.empty() || new_consumers_) {
        forced = forced || new_consumers_ || consumers_.contains(shader);
        if (!forced) {
            return nullptr;
        }
    }
    // At most 3 per frame, so the samples cover minutes, not the first seconds in-game.
    const bool sampled =
        taken_ < capacity_ && (forced || (frame_samples_ < 3 && seen % (gpu_driven ? 7u : 97u) == 0));
    if (!sampled) {
        return nullptr;
    }
    ++(forced ? forced_ : frame_samples_);  // forced_ bounds the CPU-view path only
    Sample& s = samples_[taken_++];
    s.type = type;
    s.args_id = args_id;
    s.args_offset = args_offset;
    s.shader = shader;
    s.frame = frame();
    s.cpu_visible = cpu_match;
    std::copy(cpu.words, cpu.words + 3, s.cpu_words);
    // This frame and the one before (a reset fill or writer recorded before the last present).
    s.verdict = log_ring_.classify(args_id, args_offset, args_va, 12, s.frame > 0 ? s.frame - 1 : 0);
    return &s;
}

void Trace::report_locked(Sample& s) {
    s.reported = true;
    const bool unwritten = s.words[0] == Sample::kSentinel && s.words[1] == Sample::kSentinel;
    const bool is_dispatch = s.type == 10u || s.type == 105u || s.type == 2u;
    const bool yz_zero =
        !unwritten && s.words[0] != 0u && (is_dispatch ? (s.words[1] == 0u || s.words[2] == 0u) : (s.words[1] == 0u));
    const bool zero_work = !unwritten && (s.words[0] == 0u || yz_zero);
    if (unwritten) {
        ++unwritten_;
    } else {
        const size_t cls = s.words[0] == 0u ? 0u : (yz_zero ? 2u : 1u);
        ++landed_[bucket_index(s.verdict)][cls];
    }
    if (!log_ || (next_report_ > 400 && !unwritten && !zero_work && s.words[0] < 0x8000u)) {
        return;  // the first 400 in full, then only the zero-work / unwritten / huge (>= 32768 groups) ones
    }
    const Verdict& v = s.verdict;
    char cpu[48] = " cpu -";
    if (s.cpu_visible) {
        std::snprintf(cpu, sizeof cpu, " cpu %u %u %u", s.cpu_words[0], s.cpu_words[1], s.cpu_words[2]);
    }
    char line[560];
    std::snprintf(line, sizeof line,
                  "[i105w] type %u abuf %u aoff %" PRIu64 " xyz %s%u %u %u frame %" PRIu64
                  " cs %016" PRIx64 " | %s same %u alias %u relocated %u dropped %u elsewhere %u | last %s buf %u off %" PRIu64
                  " bytes %" PRIu64 " cs %016" PRIx64 " frame %" PRIu64 " %s%s",
                  s.type, s.args_id, s.args_offset, unwritten ? "unwritten " : "", s.words[0], s.words[1],
                  s.words[2], s.frame, s.shader, bucket_name(v), v.same, v.alias, v.relocated, v.dropped,
                  v.elsewhere, v.last.seq == 0 ? "-" : (v.last.relocated ? "home" : "buf"), v.last.resource_id, v.last.offset,
                  v.last.bytes, v.last.shader, v.last.frame,
                  v.last.seq == 0 ? "" : kind_name(v.last.kind), cpu);
    log_(line);
}

uint32_t changed_words(const WriterSample& w) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < w.bytes / 4; ++i) {
        n += w.before[i] != w.after[i] ? 1u : 0u;
    }
    return n;
}

WriterSample* Trace::begin_writer_sample(uint32_t resource_id, uint64_t offset, uint64_t bytes, uint64_t shader,
                                         bool indirect) {
    std::lock_guard lock(mu_);
    if (writers_taken_ >= writer_capacity_ || bytes < 4 || !args_buffers_.contains(resource_id) ||
        (gate_ && !gate_())) {
        return nullptr;
    }
    const uint64_t now = frame();
    if (now == writer_frame_) {
        return nullptr;
    }
    uint32_t& per_shader = writer_per_shader_[shader];
    if (per_shader >= 8) {
        return nullptr;
    }
    ++per_shader;
    writer_frame_ = now;
    WriterSample& w = writers_[writers_taken_++];
    w.resource_id = resource_id;
    w.offset = offset;
    w.bytes = static_cast<uint32_t>(std::min<uint64_t>(bytes, WriterSample::kMaxBytes)) & ~3u;
    w.shader = shader;
    w.frame = now;
    w.indirect = indirect;
    return &w;
}

void Trace::poll() {
    std::lock_guard lock(mu_);
    while (writers_reported_ < writers_taken_ &&
           writers_[writers_reported_].done_before[0].load(std::memory_order_acquire) != 0 &&
           writers_[writers_reported_].done_after[0].load(std::memory_order_acquire) != 0) {
        const WriterSample& w = writers_[writers_reported_++];
        const uint32_t changed = changed_words(w);
        auto& agg = writer_landed_[w.shader];
        ++agg.first;
        agg.second += changed != 0 ? 1u : 0u;
        if (log_) {
            char line[256];
            std::snprintf(line, sizeof line,
                          "[i105w] writer cs %016" PRIx64 " %s buf %u off %" PRIu64 " read %u changed_words %u frame %" PRIu64,
                          w.shader, w.indirect ? "indirect" : "direct", w.resource_id, w.offset, w.bytes, changed,
                          w.frame);
            log_(line);
            if (writers_reported_ % 64 == 0 || writers_reported_ == writer_capacity_) {
                std::string out = "[i105w] writers summary (cs: landed/changed):";
                for (const auto& [cs, a] : writer_landed_) {
                    char b[64];
                    std::snprintf(b, sizeof b, " %016" PRIx64 ":%u/%u", cs, a.first, a.second);
                    out += b;
                }
                log_(out);
            }
        }
    }
    while (next_report_ < taken_ && samples_[next_report_].done[0].load(std::memory_order_acquire) != 0) {
        report_locked(samples_[next_report_]);
        ++next_report_;
        if (log_ && (next_report_ % 200 == 0 || next_report_ == capacity_)) {
            log_(summary());
        }
    }
}

std::string Trace::summary() const {
    uint64_t yz0_total = 0;
    for (size_t b = 0; b < kBuckets; ++b) {
        yz0_total += landed_[b][2];
    }
    std::string out = "[i105w] summary landed " + std::to_string(next_report_) + "/" + std::to_string(taken_) +
                      " unwritten " + std::to_string(unwritten_) + " yz0 " + std::to_string(yz0_total) + " seen " +
                      std::to_string(seen_[0]) + "+" + std::to_string(seen_[1]) + " writes " +
                      std::to_string(log_ring_.size()) + " (x0/xyz>0/yz0):";
    for (size_t b = 0; b < kBuckets; ++b) {
        out += " " + std::string(kBucketNames[b]) + " " + std::to_string(landed_[b][0]) + "/" +
               std::to_string(landed_[b][1]) + "/" + std::to_string(landed_[b][2]);
    }
    return out;
}

Trace& global() {
    static Trace* trace = new Trace();  // outlives late read-back completions at exit
    return *trace;
}

std::unordered_set<uint64_t> parse_consumers(const std::string& csv) {
    std::unordered_set<uint64_t> out;
    for (size_t at = 0; at < csv.size();) {
        const size_t end = std::min(csv.find(',', at), csv.size());
        const std::string item = csv.substr(at, end - at);
        if (const uint64_t h = std::strtoull(item.c_str(), nullptr, 16); h != 0) {
            out.insert(h);
        }
        at = end + 1;
    }
    return out;
}

bool is_new_consumers(const std::string& csv) {
    return csv == "new";
}

void configure_from_boot(uint32_t samples, uint32_t from_ms, std::string consumers_csv, Trace::LogFn log) {
    const auto env_u32 = [](const char* name, uint32_t v) {
        const char* e = std::getenv(name);
        return v == 0 && e != nullptr ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : v;
    };
    samples = env_u32("PG6_INDIRECT_WRITER_TRACE", samples);
    from_ms = env_u32("PG6_INDIRECT_WRITER_TRACE_FROM_MS", from_ms);
    if (const char* e = std::getenv("PG6_INDIRECT_WRITER_TRACE_CS"); consumers_csv.empty() && e != nullptr) {
        consumers_csv = e;
    }
    if (samples == 0) {
        return;
    }
    Trace& t = global();
    t.configure(samples, std::move(log));
    t.set_consumers(parse_consumers(consumers_csv));
    t.set_new_consumers(is_new_consumers(consumers_csv));
    if (from_ms != 0) {
        const auto open_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(from_ms);
        t.set_sample_gate([open_at] { return std::chrono::steady_clock::now() >= open_at; });
    }
}

}  // namespace playgta6::gpu::writer_trace
