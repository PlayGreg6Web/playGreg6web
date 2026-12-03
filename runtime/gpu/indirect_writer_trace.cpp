#include "gpu/indirect_writer_trace.h"

#include <cinttypes>
#include <algorithm>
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
    const bool gpu_driven = type == 10 || type == 105;
    const uint64_t seen = seen_[gpu_driven ? 0 : 1]++;
    // Spread the samples over the run: every 7th type-105 / mesh command (they are interleaved),
    // every 97th of the others.
    if (args_buffers_.size() < 4096) {
        args_buffers_.insert(args_id);
    }
    const uint64_t now = frame();
    if (now != sample_frame_) {
        sample_frame_ = now;
        frame_samples_ = 0;
    }
    // At most 3 per frame, so the samples cover minutes, not the first seconds in-game.
    const bool sampled = taken_ < capacity_ && frame_samples_ < 3 && seen % (gpu_driven ? 7u : 97u) == 0;
    if (!sampled) {
        return nullptr;
    }
    ++frame_samples_;
    Sample& s = samples_[taken_++];
    s.type = type;
    s.args_id = args_id;
    s.args_offset = args_offset;
    s.shader = shader;
    s.frame = frame();
    // This frame and the one before (a reset fill or writer recorded before the last present).
    s.verdict = log_ring_.classify(args_id, args_offset, args_va, 12, s.frame > 0 ? s.frame - 1 : 0);
    return &s;
}

void Trace::report_locked(Sample& s) {
    s.reported = true;
    const bool unwritten = s.words[0] == Sample::kSentinel && s.words[1] == Sample::kSentinel;
    if (unwritten) {
        ++unwritten_;
    } else {
        ++landed_[bucket_index(s.verdict)][s.words[0] == 0 ? 0 : 1];
    }
    if (!log_ || (next_report_ > 400 && !unwritten && s.words[0] != 0)) {
        return;  // the first 400 in full, then only the zero / unwritten ones
    }
    const Verdict& v = s.verdict;
    char line[512];
    std::snprintf(line, sizeof line,
                  "[i105w] type %u abuf %u aoff %" PRIu64 " xyz %s%u %u %u frame %" PRIu64
                  " cs %016" PRIx64 " | %s same %u alias %u relocated %u dropped %u elsewhere %u | last %s buf %u off %" PRIu64
                  " bytes %" PRIu64 " cs %016" PRIx64 " frame %" PRIu64 " %s",
                  s.type, s.args_id, s.args_offset, unwritten ? "unwritten " : "", s.words[0], s.words[1],
                  s.words[2], s.frame, s.shader, bucket_name(v), v.same, v.alias, v.relocated, v.dropped,
                  v.elsewhere, v.last.seq == 0 ? "-" : (v.last.relocated ? "home" : "buf"), v.last.resource_id, v.last.offset,
                  v.last.bytes, v.last.shader, v.last.frame,
                  v.last.seq == 0 ? "" : kind_name(v.last.kind));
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
    if (writers_taken_ >= writer_capacity_ || bytes < 4 || !args_buffers_.contains(resource_id)) {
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
    std::string out = "[i105w] summary landed " + std::to_string(next_report_) + "/" + std::to_string(taken_) +
                      " unwritten " + std::to_string(unwritten_) + " seen " + std::to_string(seen_[0]) + "+" +
                      std::to_string(seen_[1]) + " writes " + std::to_string(log_ring_.size()) + " (x0/x>0):";
    for (size_t b = 0; b < kBuckets; ++b) {
        out += " " + std::string(kBucketNames[b]) + " " + std::to_string(landed_[b][0]) + "/" + std::to_string(landed_[b][1]);
    }
    return out;
}

Trace& global() {
    static Trace* trace = new Trace();  // outlives late read-back completions at exit
    return *trace;
}

}  // namespace playgta6::gpu::writer_trace
