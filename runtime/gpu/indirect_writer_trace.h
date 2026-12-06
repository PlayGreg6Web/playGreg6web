// #2419 debug: who writes the argument records an ExecuteIndirect consumes? (opt-in, off by default)
//
// GPU-driven passes (culling / LOD computes) write the indirect argument records that later
// ExecuteIndirect mesh dispatches (type 10) and compute dispatches (type 105) read. The records were
// found to still hold their reset fill {0, 1, 1, 0} when most commands ran. This trace answers, per
// sampled ExecuteIndirect, whether any compute dispatch bound the record's bytes writable before it:
//   - same:     a writable storage binding of the same buffer id covering the record;
//   - alias:    a writable binding of ANOTHER buffer id whose GPU address range covers the record
//               (overlapping placed resources: the write lands in a different WebGPU buffer);
//   - relocated: a writable binding of a storage relocation home standing in for the record's
//               addresses (a UAV view at an unresolved or non-256-aligned address): the write lands
//               in the home, never in the buffer the ExecuteIndirect reads;
//   - elsewhere: the buffer was bound writable, but on a range that misses the record;
//   - dropped:  a covering binding whose dispatch the bridge did not emit (null writable binding).
// and reads the record back (stream order, right before the clamp pass) so each verdict is paired
// with the X / Y / Z the command actually got. Writers are only seen at recording time: an executor
// that skips an emitted dispatch (pipeline still compiling) shows up as "same" with X == 0.
//
// Enabled with boot option `indirect_writer_trace` / env PG6_INDIRECT_WRITER_TRACE = N (samples).
// `indirect_writer_trace_from_ms` / PG6_INDIRECT_WRITER_TRACE_FROM_MS holds sampling until that many
// ms after boot (late world frames). A record in CPU-visible guest memory also logs what the guest
// CPU sees there at recording time ("cpu x y z"; "cpu -": not CPU-visible), which tells a guest CPU
// write from a GPU writer; a record whose CPU view is >= 32768 groups is always sampled.
// `indirect_writer_trace_cs` / PG6_INDIRECT_WRITER_TRACE_CS = "hex,hex" samples only (every command of)
// those type-105 compute shaders; "new" instead samples the first 16 commands of each type-105 shader
// first seen after the gate opened (rare late consumers whose hashes are not known yet).
// Log lines start with "[i105w]".
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace playgta6::gpu::writer_trace {

// Dispatch / DispatchIndirect: a writable storage binding of a compute dispatch. Copy: a guest
// CopyBufferRegion / CopyResource into the buffer (emitted: as a WriteBuffer of the source's guest
// memory, applied before the list's passes; not emitted: a GPU-to-GPU copy, which has no packet).
enum class WriteKind : uint8_t { Dispatch = 0, DispatchIndirect = 1, Copy = 2, Count };
const char* kind_name(WriteKind k);

// One writable storage buffer binding of a recorded compute dispatch.
struct Write {
    uint64_t seq = 0;          // assigned by WriteLog::note
    uint32_t resource_id = 0;  // the WebGPU buffer bound
    uint64_t offset = 0;       // binding offset in that buffer
    uint64_t bytes = 0;        // binding size (resolved: never 0)
    uint64_t va = 0;           // GPU address of the binding's first byte (0: unknown)
    uint64_t shader = 0;       // compute shader hash
    uint64_t frame = 0;        // present count at recording
    WriteKind kind = WriteKind::Dispatch;
    bool emitted = false;      // false: the bridge dropped the dispatch
    bool relocated = false;    // resource_id is a storage relocation home; va is the guest range it stands for
};

struct Verdict {
    uint32_t same = 0;       // covering bindings of the same buffer, emitted
    uint32_t dropped = 0;    // covering bindings of the same buffer, dispatch dropped by the bridge
    uint32_t alias = 0;      // covering bindings of another buffer over the same GPU addresses
    uint32_t relocated = 0;  // covering bindings of a relocation home standing in for those addresses
    uint32_t elsewhere = 0;  // bindings of the same buffer that miss the record
    Write last{};            // the most recent covering write; seq 0: none
};

// Bounded ring of recent writes (not thread-safe; the global trace locks around it).
class WriteLog {
public:
    explicit WriteLog(size_t capacity = 16384) : ring_(capacity == 0 ? 1 : capacity) {}
    void note(Write w);
    // Writes recorded at or after `min_frame` that touch [args_va, args_va + bytes) of `args_id`
    // (args_offset is the record's offset in that buffer; args_va 0 disables the alias check).
    Verdict classify(uint32_t args_id, uint64_t args_offset, uint64_t args_va, uint64_t bytes,
                     uint64_t min_frame) const;
    uint64_t size() const { return count_ < ring_.size() ? count_ : ring_.size(); }

private:
    std::vector<Write> ring_;
    uint64_t count_ = 0;
};

// Storage relocation homes handed out (home buffer, offset) -> the guest GPU range they copy.
class RelocationMap {
public:
    void note(uint32_t home_id, uint64_t home_offset, uint64_t va, uint64_t size);
    // The guest GPU address of byte `offset` of home `home_id` (0: not a known home range).
    uint64_t va_of(uint32_t home_id, uint64_t offset) const;

private:
    struct Range {
        uint64_t va = 0;
        uint64_t size = 0;
    };
    std::map<std::pair<uint32_t, uint64_t>, Range> ranges_;
};

// The verdict's bucket for the summary: the first that holds of same, alias, relocated, dropped,
// elsewhere; none otherwise.
const char* bucket_name(const Verdict& v);
size_t bucket_index(const Verdict& v);
inline constexpr size_t kBuckets = 6;

// A sampled ExecuteIndirect: the read-back destination (pre-filled with a sentinel) and its verdict.
struct Sample {
    static constexpr uint32_t kSentinel = 0xA5A5A5A5u;
    alignas(16) uint32_t words[4] = {kSentinel, kSentinel, kSentinel, kSentinel};
    // Read-back completion block: count, then zeros (no per-seq slots, see ReadbackGate::DoneBlock).
    alignas(16) std::atomic<uint32_t> done[4] = {0, 0, 0, 0};
    uint32_t type = 0;  // 10 mesh, 105, 2 dispatch, 0 draw, 1 indexed
    uint32_t args_id = 0;
    uint64_t args_offset = 0;
    uint64_t shader = 0;  // the consumer's compute shader hash (0: mesh / draw)
    uint64_t frame = 0;
    Verdict verdict{};
    uint32_t cpu_words[3] = {0, 0, 0};  // guest CPU view of the record at recording time
    bool cpu_visible = false;
    bool reported = false;
};

// A sampled writer: a dispatch whose writable binding is on a buffer an ExecuteIndirect read as
// its arguments. The binding's first bytes are read back right before and right after the dispatch
// in stream order: unchanged means the dispatch did not run on the GPU (an executor skip, e.g. its
// pipeline still compiling) or rewrote the same values (a reset fill over a reset buffer).
struct WriterSample {
    static constexpr uint32_t kMaxBytes = 16u << 10;
    alignas(16) uint32_t before[kMaxBytes / 4] = {};
    alignas(16) std::atomic<uint32_t> done_before[4] = {0, 0, 0, 0};
    alignas(16) uint32_t after[kMaxBytes / 4] = {};
    alignas(16) std::atomic<uint32_t> done_after[4] = {0, 0, 0, 0};
    uint32_t resource_id = 0;
    uint64_t offset = 0;
    uint32_t bytes = 0;  // read back (4-byte multiple, <= kMaxBytes)
    uint64_t shader = 0;
    uint64_t frame = 0;
    bool indirect = false;
};

// How many words of a landed writer sample changed (before vs after).
uint32_t changed_words(const WriterSample& w);

class Trace {
public:
    using LogFn = std::function<void(const std::string&)>;
    void configure(uint32_t samples, LogFn log);
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }
    void set_present_count(std::function<uint64_t()> fn);
    // No samples (records or writers) are taken while `open` returns false (unset: always open).
    void set_sample_gate(std::function<bool()> open);
    // Only commands whose compute shader is listed are sampled, all of them (empty: no filter).
    void set_consumers(std::unordered_set<uint64_t> shaders);
    // Only type-105 shaders first seen after the gate opened are sampled, the first 16 commands of each.
    void set_new_consumers(bool on);
    uint64_t frame() const;
    // The guest CPU view of the record the next begin_sample is for (CPU-visible args buffers only).
    void note_cpu_view(uint32_t args_id, uint64_t args_offset, const uint32_t words[3]);

    void note_write(Write w);  // a home binding is mapped back to its guest range here
    void note_relocation(uint32_t home_id, uint64_t home_offset, uint64_t va, uint64_t size);
    // The ExecuteIndirect at hand: classifies it and, when sampled, returns the slot its record is
    // read back into (nullptr: not sampled). Also reports samples that landed meanwhile.
    Sample* begin_sample(uint32_t type, uint32_t args_id, uint64_t args_offset, uint64_t args_va, uint64_t shader);
    // A writer dispatch about to be emitted: a slot when sampled (its buffer was read as arguments,
    // at most one per frame, 8 per shader), else nullptr.
    WriterSample* begin_writer_sample(uint32_t resource_id, uint64_t offset, uint64_t bytes, uint64_t shader,
                                      bool indirect);
    void poll();  // reports landed samples (and the summary every 200 and when all landed)
    std::string summary() const;

private:
    void report_locked(Sample& s);

    std::atomic<bool> enabled_{false};
    mutable std::mutex mu_;
    LogFn log_;
    std::function<uint64_t()> present_count_;
    std::function<bool()> gate_;
    struct CpuView {
        uint32_t args_id = 0;
        uint64_t args_offset = 0;
        uint32_t words[3] = {0, 0, 0};
        bool valid = false;
    } cpu_view_;
    WriteLog log_ring_;
    RelocationMap relocations_;
    std::unique_ptr<Sample[]> samples_;
    uint32_t capacity_ = 0;
    uint32_t taken_ = 0;
    uint32_t next_report_ = 0;
    uint64_t seen_[2] = {0, 0};  // ExecuteIndirects seen (mesh/105, other)
    // Landed samples per bucket: [bucket][0 = x==0, 1 = active (xyz>0), 2 = x>0 with y==0 or z==0]
    uint64_t landed_[kBuckets][3] = {};
    uint64_t unwritten_ = 0;  // landed with the sentinel still in place (read-back wrote nothing)
    uint64_t sample_frame_ = UINT64_MAX;
    uint32_t frame_samples_ = 0;
    uint32_t forced_ = 0;  // samples taken out of the stride (huge CPU view, listed consumer)
    std::unordered_set<uint64_t> consumers_;  // empty: every consumer
    bool new_consumers_ = false;
    std::unordered_set<uint64_t> pre_gate_shaders_;           // type-105 shaders seen while the gate was closed
    std::unordered_map<uint64_t, uint32_t> new_per_shader_;  // "new" mode: samples per late shader
    std::unordered_set<uint32_t> args_buffers_;  // buffers read as ExecuteIndirect arguments (bounded)
    std::unique_ptr<WriterSample[]> writers_;
    uint32_t writer_capacity_ = 0;
    uint32_t writers_taken_ = 0;
    uint32_t writers_reported_ = 0;
    uint64_t writer_frame_ = UINT64_MAX;
    std::unordered_map<uint64_t, uint32_t> writer_per_shader_;
    // Per writer shader: landed samples and how many changed something.
    std::map<uint64_t, std::pair<uint32_t, uint32_t>> writer_landed_;
};

Trace& global();

// Boot setup of global(): each option falls back to its env var when 0 / empty
// (PG6_INDIRECT_WRITER_TRACE, _FROM_MS, _CS). Nothing happens when no sample count is given.
void configure_from_boot(uint32_t samples, uint32_t from_ms, std::string consumers_csv, Trace::LogFn log);
// "hex,hex" -> shader hashes (zero / unparsable items skipped).
std::unordered_set<uint64_t> parse_consumers(const std::string& csv);
// True when the consumer list is the word "new" (Trace::set_new_consumers).
bool is_new_consumers(const std::string& csv);

}  // namespace playgta6::gpu::writer_trace
