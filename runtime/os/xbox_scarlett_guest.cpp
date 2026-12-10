#include "os/guest_window.h"
#include "os/xbox_scarlett_guest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "guest/guest_runtime.h"
#include "os/bcpack.h"
#include "os/dstorage_pipeline.h"
#include "os/httpfs_mailbox.h"
#include "os/os_shim.h"
#include "os/reader_epochs.h"
#include "os/runtime_thread_counter.h"
#include "os/thread_name.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/win32_sync.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_event_ring.h"

namespace playgta6::os::scarlett::guest_api {

using com::GuestPtr;
using com::Guid;
using com::OutPtr;

namespace {

constexpr HResult kOk = com::S_OK_HR;

std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%" PRIx64, v);
    return buf;
}

std::string hr_text(HResult hr) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08" PRIX32, static_cast<uint32_t>(hr));
    return buf;
}

void diag(const std::string& message) {
    com::detail::diagnostic(message.c_str());
}

int64_t trace_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool path_is_audio(const std::u16string& path) {
    std::string lower;
    for (char16_t c : path) {
        lower.push_back(static_cast<char>(c < 0x80 ? std::tolower(static_cast<int>(c)) : '?'));
    }
    return lower.find("audio") != std::string::npos;
}

// PG6_AUDIO_TRACE=1: every request on a file whose path names audio (at most 2000 lines).
void trace_audio_request(const std::u16string& path, const DStorageRequest& r, HResult hr, int64_t enqueued_ms) {
    static std::atomic<uint32_t> lines{0};
    if (!path_is_audio(path) || lines.fetch_add(1) >= 2000) {
        return;
    }
    std::string name;
    for (char16_t c : path) {
        name.push_back(c < 0x80 ? static_cast<char>(c) : '?');
    }
    char line[400];
    std::snprintf(line, sizeof(line),
                  "audio-trace: XCRDAPI '%s' +0x%" PRIx64 " %u -> %u bytes, options 0x%" PRIx64 ", %s, %" PRId64
                  " ms after enqueue (t=%" PRId64 ")",
                  name.c_str(), r.source_offset, r.source_size, r.destination_size, r.options, hr_text(hr).c_str(),
                  trace_now_ms() - enqueued_ms, trace_now_ms());
    diag(line);
}

// One diagnostic per distinct problem (requests can fail by the thousand).
struct OnceFlags {
    std::atomic<bool> bad_options{false};
    std::atomic<bool> bcpack{false};
    std::atomic<bool> bad_pages{false};
    std::atomic<bool> bad_request{false};
    std::atomic<bool> read_failed{false};
    std::atomic<bool> inflate_failed{false};
    std::atomic<bool> bcpack_failed{false};
    std::atomic<bool> bad_signal{false};
    std::atomic<bool> closed_queue{false};
};
OnceFlags& once() {
    static OnceFlags f;
    return f;
}
std::atomic<DStorageFenceSignalHook> g_fence_signal_hook{nullptr};
void diag_once(std::atomic<bool>& flag, const std::string& message) {
    if (!flag.exchange(true, std::memory_order_relaxed)) {
        diag(message);
    }
}

// Reads a NUL-terminated guest string of up to `max_chars` characters (empty if unreadable).
template <typename Ch>
bool read_guest_string(uint64_t va, size_t max_chars, std::basic_string<Ch>* out) {
    out->clear();
    if (va == 0) {
        return false;
    }
    constexpr size_t kChunk = 64;
    Ch buf[kChunk];
    for (size_t done = 0; done < max_chars;) {
        const size_t n = std::min(kChunk, max_chars - done);
        if (!com::read_guest(va + done * sizeof(Ch), buf, n * sizeof(Ch))) {
            // The chunk may run past the end of mapped memory: fall back to one character.
            Ch c{};
            if (!com::read_guest(va + done * sizeof(Ch), &c, sizeof(Ch))) {
                return false;
            }
            if (c == Ch{}) {
                return true;
            }
            out->push_back(c);
            ++done;
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if (buf[i] == Ch{}) {
                return true;
            }
            out->push_back(buf[i]);
        }
        done += n;
    }
    return false;  // no terminator within max_chars
}

// ---------------------------------------------------------------------------
// Statistics and tuning
// ---------------------------------------------------------------------------

namespace dp = playgta6::os::scarlett::dstorage;

constexpr uint32_t kDefaultDStorageMaxWorkers =
#ifdef __EMSCRIPTEN__
    8u;
#else
    16u;
#endif
constexpr uint32_t kDefaultBurstWorkerLimit =
#ifdef __EMSCRIPTEN__
    dp::kPipelineWasmBurstWorkerLimit;
#else
    0u;
#endif
// Allow up to 20 live runtime helper threads during streaming bursts under __EMSCRIPTEN__
// (up to 8 DStorage workers + non-DStorage helpers such as XMA/MMDevice/fence/XTaskQueue)
// while strictly honoring kBurstTotalWasmThreadSafeCeiling = 64 (#2419 P0.1).
constexpr uint32_t kDefaultBurstRuntimeThreadCeiling =
#ifdef __EMSCRIPTEN__
    dp::kPipelineWasmBurstRuntimeThreadCeiling;
#else
    0u;
#endif
// Total Wasm64-equivalent thread safety ceiling for burst scaling (#2419, #663): burst workers
// above configured_worker_limit() only spawn while total live threads (1 main + live guest
// CreateThread + live runtime helpers + pending spawns) remain below 64 (matching
// BrowserParityLimits::kMaxThreads = 64, keeping 3 threads headroom below Chrome's 67-pthread
// crash wall).
constexpr uint32_t kBurstTotalWasmThreadSafeCeiling = 64u;
// Range reads one DirectStorage worker batches together through HTTPFS readv (#2419 P0.1).
constexpr uint32_t kDefaultReadBatchDepth =
#ifdef __EMSCRIPTEN__
    dp::kPipelineWasmReadBatchDepth;
#else
    1u;
#endif
constexpr uint32_t kMaxReadBatchDepth = dp::kPipelineMaxReadBatchDepth;
// Spans above this keep the ordinary one-read path (and its Level-2 sub-range fan-out): batching
// is for the many small reads, and it bounds the per-worker batch staging to depth x 1 MiB.
constexpr uint64_t kReadBatchMaxSpanBytes = 1024ull * 1024ull;
constexpr size_t kDefaultMaxBatchRequests = dp::kSlidingWindowDefaultMaxRequests;
constexpr uint64_t kDefaultMaxBatchSourceBytes = dp::kSlidingWindowDefaultMaxSourceBytes;
constexpr size_t kHttpfsDefaultMaxBatchRequests = dp::kSlidingWindowDefaultMaxRequests;
constexpr uint64_t kHttpfsDefaultMaxBatchSourceBytes = dp::kSlidingWindowDefaultMaxSourceBytes;
// Default coalescing gap: 128 KiB on native local storage; under active HTTPFS transports, scales
// adaptively up to 512 KiB on Wasm64 (__EMSCRIPTEN__, where HTTPFS range round-trips dominate)
// and 256 KiB on native HTTPFS harnesses, while keeping 64 KiB on smaller 64..256 KiB backends.
constexpr uint64_t kDefaultMaxGapBytes = 128ull * 1024ull;
constexpr uint64_t kMinHttpfsAdaptiveMaxGapBytes = 64ull * 1024ull;
constexpr uint64_t kMaxHttpfsAdaptiveMaxGapBytes =
#ifdef __EMSCRIPTEN__
    512ull * 1024ull;
#else
    256ull * 1024ull;
#endif
// Minimum single contiguous read size to split into parallel 1 MiB sub-range reads across the
// worker pool (1 MiB aligns with kHttpfsPayloadBytes so each sub-range fills one full SAB
// transfer without 4x redundant 256 KiB round-trips). Adapts down when an active HTTPFS client
// exposes a smaller payload_capacity() (down to 64 KiB).
constexpr uint64_t kParallelReadChunkBytes = 1024ull * 1024ull;
constexpr uint64_t kParallelReadMinBytes = 2ull * 1024ull * 1024ull;
constexpr uint64_t kMinAdaptiveParallelReadChunkBytes = 64ull * 1024ull;

struct Counters {
    std::atomic<uint64_t> requests_submitted{0};
    std::atomic<uint64_t> requests_completed{0};
    std::atomic<uint64_t> requests_failed{0};
    std::atomic<uint64_t> requests_cancelled{0};
    std::atomic<uint64_t> bytes_delivered{0};
    std::atomic<uint64_t> file_reads{0};
    std::atomic<uint64_t> coalesced_requests{0};
    std::atomic<uint64_t> decompressed_requests{0};
    std::atomic<uint64_t> submits{0};
    std::atomic<uint64_t> live_queues{0};
    std::atomic<uint64_t> physical_page_requests{0};
    std::atomic<uint64_t> bcpack_requests{0};  // all BCPack requests (option bits 1-4)
    std::atomic<uint64_t> bcpack_decoded{0};   // ... of which unpacked into their destination
    std::atomic<uint64_t> bcpack_placeholder{0};  // ... of which filled with placeholder blocks (no tables)
    std::atomic<uint64_t> stale_window_writes{0};  // direct writes the window no longer showed (#2419)

    std::atomic<uint32_t> worker_threads{1};
    std::atomic<uint32_t> burst_worker_limit{kDefaultBurstWorkerLimit};
    std::atomic<uint32_t> read_batch_depth{kDefaultReadBatchDepth};
    std::atomic<uint32_t> burst_runtime_thread_ceiling{kDefaultBurstRuntimeThreadCeiling};
    std::atomic<size_t> max_batch_requests{kDefaultMaxBatchRequests};
    std::atomic<bool> max_batch_requests_explicit{false};
    std::atomic<uint64_t> max_batch_source_bytes{kDefaultMaxBatchSourceBytes};
    std::atomic<bool> max_batch_source_bytes_explicit{false};
    std::atomic<uint64_t> max_gap{kDefaultMaxGapBytes};
    std::atomic<bool> max_gap_explicit{false};
    std::atomic<uint64_t> max_span{4 * 1024 * 1024};
    std::atomic<uint64_t> staging_size{32 * 1024 * 1024};
};
Counters& counters() {
    static Counters c;
    return c;
}

// Opt-in (PG6_BCPACK_PLACEHOLDER=1), diagnostics only: without BCPack tables, complete BCPack requests with S_OK
// and a destination of uniform mid-grey blocks instead of failing them E_NOTIMPL, to see what the title streams
// when its texture loads succeed. The blocks are all the same, so any tiling of the destination shows the same.
bool bcpack_placeholder_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("PG6_BCPACK_PLACEHOLDER");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// One mid-grey block of BCPack mode `bc` (1 BC1, 3 BC3, 4 BC4, 5 BC5, 6 BC6H, 7 BC7); 0 bytes for other modes.
size_t bcpack_placeholder_block(uint32_t bc, uint8_t out[16]) {
    static constexpr uint8_t kBc1[8] = {0x10, 0x84, 0x10, 0x84, 0, 0, 0, 0};  // both endpoints 0x8410, index 0
    static constexpr uint8_t kBc4[8] = {0x80, 0x80, 0, 0, 0, 0, 0, 0};        // both endpoints 128, index 0
    // Mode 6, colour endpoints 64 (128 with p-bit 0), alpha endpoints 127 (254), all indices 0.
    static constexpr uint8_t kBc7[16] = {0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0xff, 0x7f, 0, 0, 0, 0, 0, 0, 0, 0};
    std::memset(out, 0, 16);
    switch (bc) {
        case 1: std::memcpy(out, kBc1, 8); return 8;
        case 3: out[0] = 0xff; out[1] = 0xff; std::memcpy(out + 8, kBc1, 8); return 16;  // opaque alpha block
        case 4: std::memcpy(out, kBc4, 8); return 8;
        case 5: std::memcpy(out, kBc4, 8); std::memcpy(out + 8, kBc4, 8); return 16;
        case 6: return 16;  // mode 1 with zero endpoints: black
        case 7: std::memcpy(out, kBc7, 16); return 16;
        default: return 0;
    }
}

// How a delivery wrote its destination (xmem_ring DsBegin / DsEnd `d`).
enum DirectWrite : uint64_t {
    kDirectRead = 1,     // a plain read straight into the destination (WritePin held)
    kBatchedRead = 2,    // a batched plain read straight into the destination (dstorage_file_read_batch)
    kInflated = 3,       // decompressed straight into the destination (WritePin held)
    kCopied = 4,         // copied slot by slot (write_guest)
};

// #2419: a delivery wrote `len` bytes straight into `host`, the memory the window showed for guest
// VA `va` when it started. Whether the window still shows that memory there: if the slots were
// remapped or a run relocation (O29) moved them meanwhile, the bytes landed where the title no
// longer looks.
void note_direct_window_write(uint64_t va, const uint8_t* host, size_t len, uint64_t how) {
    if (host == nullptr || len == 0 || !guest_window::translated(va)) {
        return;
    }
    xmem_ring::record(xmem_ring::Kind::DsEnd, va, reinterpret_cast<uintptr_t>(host), len, how, va, len);
    for (uint64_t off = 0; off < len;) {
        const auto* now = static_cast<const uint8_t*>(guest_window::translate(va + off));
        if (now != host + off) {
            const uint64_t n = counters().stale_window_writes.fetch_add(1, std::memory_order_relaxed) + 1;
            xmem_ring::record(xmem_ring::Kind::DsStale, va + off, reinterpret_cast<uintptr_t>(host + off), len - off,
                              reinterpret_cast<uintptr_t>(now), va + off, len - off);
            if ((n & (n - 1)) == 0) {
                diag("XCRDAPI: a delivery into window VA " + hex64(va + off) + " (" + std::to_string(len - off) +
                     " bytes, mode " + std::to_string(how) +
                     ") wrote memory the window no longer shows there (" + std::to_string(n) + " so far, #2419)");
            }
            return;
        }
        off += guest_window::kSlotBytes - ((va + off) & (guest_window::kSlotBytes - 1));
    }
}

bool httpfs_coalescing_active() noexcept {
#ifdef __EMSCRIPTEN__
    return true;
#else
    return win32::get_httpfs_client() != nullptr;
#endif
}

size_t effective_max_batch_requests() noexcept {
    const Counters& c = counters();
    if (!c.max_batch_requests_explicit.load(std::memory_order_relaxed) && httpfs_coalescing_active()) {
        return kHttpfsDefaultMaxBatchRequests;
    }
    return c.max_batch_requests.load(std::memory_order_relaxed);
}

uint64_t effective_max_batch_source_bytes() noexcept {
    const Counters& c = counters();
    if (!c.max_batch_source_bytes_explicit.load(std::memory_order_relaxed) && httpfs_coalescing_active()) {
        return kHttpfsDefaultMaxBatchSourceBytes;
    }
    return c.max_batch_source_bytes.load(std::memory_order_relaxed);
}

// Live status arrays and queues, for dstorage_debug_state() (what a stalled load waits on).
class DStorageStatusArray;
class DStorageQueue;
struct Registry {
    std::mutex mutex;
    std::set<DStorageStatusArray*> arrays;
    std::set<DStorageQueue*> queues;
};
Registry& registry() {
    static Registry* r = new Registry;  // never destroyed: objects may outlive static teardown
    return *r;
}

dp::ActiveBatchTracker g_active_batches;
std::atomic<uint64_t> g_worker_batches{0};

struct ScopedActiveBatch {
    int slot = -1;
    explicit ScopedActiveBatch(int64_t now_ms) noexcept : slot(g_active_batches.acquire(now_ms)) {}
    ~ScopedActiveBatch() noexcept { g_active_batches.release(slot); }
    ScopedActiveBatch(const ScopedActiveBatch&) = delete;
    ScopedActiveBatch& operator=(const ScopedActiveBatch&) = delete;
};

// ---------------------------------------------------------------------------
// Inflate (RFC 1950 / RFC 1951)
// ---------------------------------------------------------------------------

constexpr uint16_t kLengthBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                      2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
                                    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
constexpr uint8_t kCodeLengthOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

constexpr std::array<uint8_t, 256> kByteReverse = [] {
    std::array<uint8_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint8_t r = 0;
        for (int b = 0; b < 8; ++b) {
            r = static_cast<uint8_t>((r << 1) | ((i >> b) & 1u));
        }
        t[i] = r;
    }
    return t;
}();

template <int FastBits, int MaxSyms>
struct HuffmanTable {
    static constexpr int kFastBits = FastBits;
    static constexpr uint32_t kFastSize = 1u << FastBits;
    static constexpr uint32_t kFastMask = kFastSize - 1u;

    uint16_t count[16];
    uint16_t symbol[MaxSyms];
    // Fast table indexed by the next kFastBits input bits (LSB first): (symbol << 4) | length,
    // 0 for codes longer than kFastBits or unused codes.
    uint16_t fast[kFastSize];

    // false for an over-subscribed set of lengths (incomplete sets decode until an unused code).
    bool build(const uint8_t* lengths, int n) {
        std::memset(count, 0, sizeof(count));
        std::memset(fast, 0, sizeof(fast));
        for (int i = 0; i < n; ++i) {
            ++count[lengths[i]];
        }
        if (count[0] == n) {
            return true;  // no codes: decoding anything fails
        }
        int left = 1;
        for (int len = 1; len <= 15; ++len) {
            left <<= 1;
            left -= count[len];
            if (left < 0) {
                return false;
            }
        }
        uint16_t offs[16]{};
        for (int len = 1; len < 15; ++len) {
            offs[len + 1] = static_cast<uint16_t>(offs[len] + count[len]);
        }
        for (int i = 0; i < n; ++i) {
            if (lengths[i] != 0) {
                symbol[offs[lengths[i]]++] = static_cast<uint16_t>(i);
            }
        }
        // Canonical codes, then the reversed (LSB-first) fast entries up to kFastBits.
        uint32_t code = 0;
        int index = 0;
        const int fast_max = std::min(15, kFastBits);
        for (int len = 1; len <= fast_max; ++len) {
            const uint32_t step = 1u << len;
            const int shift = 16 - len;
            for (int k = 0; k < count[len]; ++k, ++code, ++index) {
                const uint32_t rev16 = (static_cast<uint32_t>(kByteReverse[code & 0xFFu]) << 8) |
                                       static_cast<uint32_t>(kByteReverse[(code >> 8) & 0xFFu]);
                const uint32_t rev = rev16 >> shift;
                const uint16_t entry = static_cast<uint16_t>((symbol[index] << 4) | len);
                for (uint32_t fill = rev; fill < kFastSize; fill += step) {
                    fast[fill] = entry;
                }
            }
            code <<= 1;
        }
        return true;
    }
};

// Packed 32-bit 2-level Huffman LUT entries (primary + subtable, fits cleanly in L1 cache).
//
// LitLenEntry (uint32_t):
//   bits  0.. 7: code_len (1..10 primary, 1..5 subtable) OR subtable_bits (1..5) if kLitFlagSubtable
//   bits  8..15: extra_bits (0..5 for length, 0 otherwise)
//   bits 16..27: literal byte (0..255), length base (3..258), or subtable offset (0..kLitSubtableCap-1)
//   bits 28..31: kind flags (0 = invalid/unused code)
constexpr uint32_t kLitFlagLiteral = 1u << 28;
constexpr uint32_t kLitFlagLength = 1u << 29;
constexpr uint32_t kLitFlagEob = 1u << 30;
constexpr uint32_t kLitFlagSubtable = 1u << 31;

// DistEntry (uint32_t):
//   bits  0.. 7: code_len (1..9 primary, 1..6 subtable) OR subtable_bits (1..6) if kDistFlagSubtable
//   bits  8..15: extra_bits (0..13 for valid distance, 0 otherwise)
//   bits 16..30: dist_base (1..24577) or subtable offset (0..kDistSubtableCap-1)
//   bit  31    : kDistFlagSubtable (entry == 0 means invalid/unused code)
constexpr uint32_t kDistFlagSubtable = 1u << 31;

struct LitLenEntryMaker {
    static constexpr uint32_t make_leaf(uint16_t sym, int code_len) noexcept {
        if (sym < 256u) {
            return kLitFlagLiteral | (static_cast<uint32_t>(sym) << 16) | static_cast<uint32_t>(code_len);
        }
        if (sym == 256u) {
            return kLitFlagEob | static_cast<uint32_t>(code_len);
        }
        if (sym <= 285u) {
            const uint32_t idx = static_cast<uint32_t>(sym - 257u);
            return kLitFlagLength | (static_cast<uint32_t>(kLengthBase[idx]) << 16) |
                   (static_cast<uint32_t>(kLengthExtra[idx]) << 8) | static_cast<uint32_t>(code_len);
        }
        return 0u;  // symbols 286..287 are invalid per RFC 1951
    }

    static constexpr uint32_t make_subtable(uint32_t sub_off, uint32_t sub_bits) noexcept {
        return kLitFlagSubtable | (sub_off << 16) | sub_bits;
    }
};

struct DistEntryMaker {
    static constexpr uint32_t make_leaf(uint16_t sym, int code_len) noexcept {
        if (sym < 30u) {
            return (static_cast<uint32_t>(kDistBase[sym]) << 16) |
                   (static_cast<uint32_t>(kDistExtra[sym]) << 8) | static_cast<uint32_t>(code_len);
        }
        return 0u;  // symbols 30..31 are invalid per RFC 1951
    }

    static constexpr uint32_t make_subtable(uint32_t sub_off, uint32_t sub_bits) noexcept {
        return kDistFlagSubtable | (sub_off << 16) | sub_bits;
    }
};

template <int PrimaryBits, int MaxSyms, uint32_t SubtableCap, typename EntryMaker>
struct TwoLevelHuffmanTable {
    static constexpr int kPrimaryBits = PrimaryBits;
    static constexpr uint32_t kPrimarySize = 1u << PrimaryBits;
    static constexpr uint32_t kPrimaryMask = kPrimarySize - 1u;
    static constexpr uint32_t kSubtableCap = SubtableCap;

    uint16_t count[16];
    uint16_t symbol[MaxSyms];
    uint32_t table[kPrimarySize];
    uint32_t subtable[SubtableCap];
    uint32_t sub_used = 0u;
    bool overflowed_subtable = false;

    // false for an over-subscribed set of lengths (incomplete sets decode until an unused code).
    bool build(const uint8_t* lengths, int n) {
        std::memset(count, 0, sizeof(count));
        std::memset(table, 0, sizeof(table));
        sub_used = 0u;
        overflowed_subtable = false;
        for (int i = 0; i < n; ++i) {
            ++count[lengths[i]];
        }
        if (count[0] == n) {
            return true;  // no codes: decoding anything fails
        }
        int left = 1;
        for (int len = 1; len <= 15; ++len) {
            left <<= 1;
            left -= count[len];
            if (left < 0) {
                return false;
            }
        }
        uint16_t offs[16]{};
        for (int len = 1; len < 15; ++len) {
            offs[len + 1] = static_cast<uint16_t>(offs[len] + count[len]);
        }
        for (int i = 0; i < n; ++i) {
            if (lengths[i] != 0) {
                symbol[offs[lengths[i]]++] = static_cast<uint16_t>(i);
            }
        }
        // Level 1: canonical codes with length <= kPrimaryBits.
        uint32_t code = 0;
        int index = 0;
        for (int len = 1; len <= kPrimaryBits; ++len) {
            const uint32_t step = 1u << len;
            const int shift = 16 - len;
            for (int k = 0; k < count[len]; ++k, ++code, ++index) {
                const uint32_t rev16 = (static_cast<uint32_t>(kByteReverse[code & 0xFFu]) << 8) |
                                       static_cast<uint32_t>(kByteReverse[(code >> 8) & 0xFFu]);
                const uint32_t rev = rev16 >> shift;
                const uint32_t entry = EntryMaker::make_leaf(symbol[index], len);
                if (entry != 0u) {
                    for (uint32_t fill = rev; fill < kPrimarySize; fill += step) {
                        table[fill] = entry;
                    }
                }
            }
            code <<= 1;
        }
        // Level 2: canonical codes with length in [kPrimaryBits + 1, 15].
        // Because canonical (code >> (len - kPrimaryBits)) is monotonically non-decreasing across
        // increasing lengths, codes sharing a primary prefix form contiguous runs in `longs`.
        struct LongCode {
            uint16_t sym;
            uint16_t prefix;
            uint16_t rev;
            uint8_t len;
        };
        LongCode longs[MaxSyms];
        int long_count = 0;
        for (int len = kPrimaryBits + 1; len <= 15; ++len) {
            const int shift = 16 - len;
            const int sub_shift = len - kPrimaryBits;
            for (int k = 0; k < count[len]; ++k, ++code, ++index) {
                const uint32_t rev16 = (static_cast<uint32_t>(kByteReverse[code & 0xFFu]) << 8) |
                                       static_cast<uint32_t>(kByteReverse[(code >> 8) & 0xFFu]);
                longs[long_count++] = LongCode{
                    symbol[index],
                    static_cast<uint16_t>(code >> sub_shift),
                    static_cast<uint16_t>(rev16 >> shift),
                    static_cast<uint8_t>(len),
                };
            }
            code <<= 1;
        }
        int i = 0;
        while (i < long_count) {
            const uint16_t pfx = longs[i].prefix;
            int j = i + 1;
            while (j < long_count && longs[j].prefix == pfx) {
                ++j;
            }
            const uint32_t sub_bits = static_cast<uint32_t>(longs[j - 1].len - kPrimaryBits);
            const uint32_t sub_size = 1u << sub_bits;
            const uint32_t rev_primary = static_cast<uint32_t>(longs[i].rev) & kPrimaryMask;
            if (sub_used + sub_size > kSubtableCap) {
                overflowed_subtable = true;
                i = j;
                continue;
            }
            const uint32_t sub_off = sub_used;
            sub_used += sub_size;
            std::memset(subtable + sub_off, 0, sub_size * sizeof(uint32_t));
            table[rev_primary] = EntryMaker::make_subtable(sub_off, sub_bits);
            for (int m = i; m < j; ++m) {
                const int sub_len = static_cast<int>(longs[m].len) - kPrimaryBits;
                const uint32_t entry = EntryMaker::make_leaf(longs[m].sym, sub_len);
                if (entry != 0u) {
                    const uint32_t sub_rev = static_cast<uint32_t>(longs[m].rev) >> kPrimaryBits;
                    const uint32_t sub_step = 1u << sub_len;
                    for (uint32_t fill = sub_rev; fill < sub_size; fill += sub_step) {
                        subtable[sub_off + fill] = entry;
                    }
                }
            }
            i = j;
        }
        return true;
    }
};

using LitLenTable = TwoLevelHuffmanTable<10, 288, 1024u, LitLenEntryMaker>;
using DistTable = TwoLevelHuffmanTable<9, 32, 512u, DistEntryMaker>;

// Per-worker reusable inflate tables (~13.5 KiB, fits cleanly in L1 cache, zero heap allocations).
struct InflateWorkspace {
    HuffmanTable<7, 19> lencode;
    LitLenTable lit;
    DistTable dist;
    uint8_t lengths[320];

    void reset() noexcept { std::memset(lengths, 0, sizeof(lengths)); }
};

class Inflater {
public:
    Inflater(const uint8_t* src, size_t len, uint8_t* dst, size_t cap, InflateWorkspace& ws)
        : src_(src), len_(len), dst_(dst), cap_(cap), ws_(ws) {}

    InflateStatus run() {
        for (;;) {
            uint32_t last = 0;
            uint32_t type = 0;
            if (!bits(1, &last) || !bits(2, &type)) {
                return InflateStatus::Truncated;
            }
            InflateStatus st = InflateStatus::BadData;
            if (type == 0) {
                st = stored();
            } else if (type == 1) {
                st = fixed();
            } else if (type == 2) {
                st = dynamic();
            }
            if (st != InflateStatus::Ok) {
                return st;
            }
            if (last != 0) {
                return InflateStatus::Ok;
            }
        }
    }

    size_t produced() const { return out_; }

    // Discards bits up to the next byte boundary and returns the unread input position.
    size_t byte_position() {
        const int drop = bitcnt_ % 8;
        bitbuf_ >>= drop;
        bitcnt_ -= drop;
        return pos_ - static_cast<size_t>(bitcnt_ / 8);
    }

private:
    bool need(int n) {
        if (bitcnt_ >= n) {
            return true;
        }
        if constexpr (std::endian::native == std::endian::little) {
            if (bitcnt_ < 56 && pos_ + 8 <= len_) {
                uint64_t w = 0;
                std::memcpy(&w, src_ + pos_, sizeof(w));
                const int bytes = (63 - bitcnt_) >> 3;  // 1..7 bytes; keeps bits >= bitcnt_ zero
                const uint64_t mask = (uint64_t{1} << (bytes * 8)) - 1u;
                bitbuf_ |= (w & mask) << bitcnt_;
                pos_ += static_cast<size_t>(bytes);
                bitcnt_ += bytes * 8;
                if (bitcnt_ >= n) {
                    return true;
                }
            } else if (bitcnt_ <= 32 && pos_ + 4 <= len_) {
                uint32_t w = 0;
                std::memcpy(&w, src_ + pos_, sizeof(w));
                bitbuf_ |= static_cast<uint64_t>(w) << bitcnt_;
                bitcnt_ += 32;
                pos_ += 4;
                if (bitcnt_ >= n) {
                    return true;
                }
            }
        }
        while (bitcnt_ < n) {
            if (pos_ >= len_) {
                return false;
            }
            bitbuf_ |= static_cast<uint64_t>(src_[pos_++]) << bitcnt_;
            bitcnt_ += 8;
        }
        return true;
    }

    bool bits(int n, uint32_t* out) {
        if (n == 0) {
            *out = 0;
            return true;
        }
        if (!need(n)) {
            return false;
        }
        *out = static_cast<uint32_t>(bitbuf_ & ((1ull << n) - 1));
        bitbuf_ >>= n;
        bitcnt_ -= n;
        return true;
    }

    // Symbol or -1 (truncated) / -2 (invalid code).
    template <typename Table>
    int decode(const Table& h) {
        if (bitcnt_ < Table::kFastBits) {
            need(Table::kFastBits);  // may come up short at the end of the input
        }
        const uint16_t e = h.fast[bitbuf_ & Table::kFastMask];
        const int elen = e & 15;
        if (e != 0 && elen <= bitcnt_) {
            bitbuf_ >>= elen;
            bitcnt_ -= elen;
            return e >> 4;
        }
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= 15; ++len) {
            uint32_t bit = 0;
            if (!bits(1, &bit)) {
                return -1;
            }
            code |= static_cast<int>(bit);
            const int count = h.count[len];
            if (code - count < first) {
                return h.symbol[index + (code - first)];
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        return -2;
    }

    InflateStatus stored() {
        size_t p = byte_position();
        bitbuf_ = 0;
        bitcnt_ = 0;
        if (len_ - p < 4) {
            return InflateStatus::Truncated;
        }
        const uint32_t n = src_[p] | (src_[p + 1] << 8);
        const uint32_t nn = src_[p + 2] | (src_[p + 3] << 8);
        p += 4;
        if (n != (~nn & 0xFFFFu)) {
            return InflateStatus::BadData;
        }
        if (len_ - p < n) {
            return InflateStatus::Truncated;
        }
        if (cap_ - out_ < n) {
            return InflateStatus::OutputTooSmall;
        }
        std::memcpy(dst_ + out_, src_ + p, n);
        out_ += n;
        pos_ = p + n;
        return InflateStatus::Ok;
    }

    InflateStatus codes(const LitLenTable& lit, const DistTable& dist) {
        // Hoist bit-stream and output cursors into locals so writes through uint8_t* dst do not
        // force strict-aliasing reloads of member fields on every decoded symbol.
        const uint8_t* const src = src_;
        const size_t len = len_;
        uint8_t* const dst = dst_;
        const size_t cap = cap_;
        size_t pos = pos_;
        size_t out = out_;
        uint64_t bitbuf = bitbuf_;
        int bitcnt = bitcnt_;

        auto commit = [&] {
            pos_ = pos;
            out_ = out;
            bitbuf_ = bitbuf;
            bitcnt_ = bitcnt;
        };

        auto refill = [&] {
            if constexpr (std::endian::native == std::endian::little) {
                if (bitcnt < 56 && len - pos >= 8u) [[likely]] {
                    uint64_t w = 0;
                    std::memcpy(&w, src + pos, sizeof(w));
                    const int bytes = (63 - bitcnt) >> 3;
                    const uint64_t mask = (uint64_t{1} << (bytes * 8)) - 1u;
                    bitbuf |= (w & mask) << bitcnt;
                    pos += static_cast<size_t>(bytes);
                    bitcnt += bytes * 8;
                    return;
                }
            }
            while (bitcnt < 56 && pos < len) {
                bitbuf |= static_cast<uint64_t>(src[pos++]) << bitcnt;
                bitcnt += 8;
            }
        };

        auto decode_slow = [&](const auto& h) -> int {
            int code = 0;
            int first = 0;
            int index = 0;
            for (int clen = 1; clen <= 15; ++clen) {
                if (bitcnt == 0) {
                    if (pos >= len) {
                        return -1;
                    }
                    bitbuf = src[pos++];
                    bitcnt = 8;
                }
                const int bit = static_cast<int>(bitbuf & 1u);
                bitbuf >>= 1;
                --bitcnt;
                code |= bit;
                const int count = h.count[clen];
                if (code - count < first) {
                    return h.symbol[index + (code - first)];
                }
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            return -2;
        };

        // Fast loop: branchless 64-bit bit-buffer refill, 2-level packed uint32_t Huffman LUT,
        // multi-literal burst decode per refill, and 8-byte unrolled match copy.
        // Guarded by >= 16 input bytes (2 safe 8-byte refills) and >= 272 output bytes
        // (up to 3 literals + 258-byte max match + 8-byte unrolled write slop).
        if constexpr (std::endian::native == std::endian::little) {
            if (!lit.overflowed_subtable && !dist.overflowed_subtable && bitcnt < 64) {
                while (len - pos >= 16u && cap - out >= 272u) {
                    {
                        uint64_t w;
                        std::memcpy(&w, src + pos, sizeof(w));
                        bitbuf |= w << bitcnt;
                        pos += static_cast<size_t>((63 - bitcnt) >> 3);
                        bitcnt |= 56;
                    }

                    uint32_t entry = lit.table[bitbuf & LitLenTable::kPrimaryMask];

                    // Decode up to 4 consecutive primary literals from a single 56-bit refill
                    // (4 * 10 = 40 <= 56 bits; 4 literals stay well inside the 272-byte margin).
                    if (entry & kLitFlagLiteral) [[likely]] {
                        dst[out++] = static_cast<uint8_t>(entry >> 16);
                        const int n0 = static_cast<int>(entry & 0xFFu);
                        bitbuf >>= n0;
                        bitcnt -= n0;
                        entry = lit.table[bitbuf & LitLenTable::kPrimaryMask];
                        if (entry & kLitFlagLiteral) {
                            dst[out++] = static_cast<uint8_t>(entry >> 16);
                            const int n1 = static_cast<int>(entry & 0xFFu);
                            bitbuf >>= n1;
                            bitcnt -= n1;
                            entry = lit.table[bitbuf & LitLenTable::kPrimaryMask];
                            if (entry & kLitFlagLiteral) {
                                dst[out++] = static_cast<uint8_t>(entry >> 16);
                                const int n2 = static_cast<int>(entry & 0xFFu);
                                bitbuf >>= n2;
                                bitcnt -= n2;
                                entry = lit.table[bitbuf & LitLenTable::kPrimaryMask];
                                if (entry & kLitFlagLiteral) {
                                    dst[out++] = static_cast<uint8_t>(entry >> 16);
                                    const int n3 = static_cast<int>(entry & 0xFFu);
                                    bitbuf >>= n3;
                                    bitcnt -= n3;
                                    continue;
                                }
                            }
                        }
                    }

                    // Level-2 subtable lookup for 11..15-bit literal/length codes (bitcnt >= 26 >= 15).
                    if (entry & kLitFlagSubtable) [[unlikely]] {
                        bitbuf >>= LitLenTable::kPrimaryBits;
                        bitcnt -= LitLenTable::kPrimaryBits;
                        const uint32_t sub_off = (entry >> 16) & 0xFFFu;
                        const uint32_t sub_mask = (1u << (entry & 0xFFu)) - 1u;
                        entry = lit.subtable[sub_off + (bitbuf & sub_mask)];
                        if (entry & kLitFlagLiteral) {
                            dst[out++] = static_cast<uint8_t>(entry >> 16);
                            const int ns = static_cast<int>(entry & 0xFFu);
                            bitbuf >>= ns;
                            bitcnt -= ns;
                            continue;
                        }
                    }

                    if (entry & kLitFlagLength) [[likely]] {
                        // Need at most 10 (llen) + 5 (lextra) + 15 (dist) + 13 (dextra) = 43 bits.
                        // Top-of-loop refill advanced pos by <= 7 bytes, so len - pos >= 9 >= 8.
                        if (bitcnt < 44) {
                            uint64_t w;
                            std::memcpy(&w, src + pos, sizeof(w));
                            bitbuf |= w << bitcnt;
                            pos += static_cast<size_t>((63 - bitcnt) >> 3);
                            bitcnt |= 56;
                        }
                        const int llen = static_cast<int>(entry & 0xFFu);
                        const int lextra = static_cast<int>((entry >> 8) & 0xFFu);
                        const size_t length =
                            static_cast<size_t>((entry >> 16) & 0xFFFu) +
                            static_cast<size_t>((bitbuf >> llen) & ((uint64_t{1} << lextra) - 1u));
                        const int ltotal = llen + lextra;
                        bitbuf >>= ltotal;
                        bitcnt -= ltotal;

                        uint32_t de = dist.table[bitbuf & DistTable::kPrimaryMask];
                        if (de & kDistFlagSubtable) [[unlikely]] {
                            bitbuf >>= DistTable::kPrimaryBits;
                            bitcnt -= DistTable::kPrimaryBits;
                            const uint32_t dsub_off = (de >> 16) & 0x7FFFu;
                            const uint32_t dsub_mask = (1u << (de & 0xFFu)) - 1u;
                            de = dist.subtable[dsub_off + (bitbuf & dsub_mask)];
                        }
                        if (de == 0u) [[unlikely]] {
                            bitbuf &= (uint64_t{1} << bitcnt) - 1u;
                            commit();
                            return InflateStatus::BadData;
                        }
                        const int dlen = static_cast<int>(de & 0xFFu);
                        const int dextra = static_cast<int>((de >> 8) & 0xFFu);
                        const size_t distance =
                            static_cast<size_t>((de >> 16) & 0x7FFFu) +
                            static_cast<size_t>((bitbuf >> dlen) & ((uint64_t{1} << dextra) - 1u));
                        const int dtotal = dlen + dextra;
                        bitbuf >>= dtotal;
                        bitcnt -= dtotal;

                        if (distance > out) [[unlikely]] {
                            bitbuf &= (uint64_t{1} << bitcnt) - 1u;
                            commit();
                            return InflateStatus::BadData;
                        }

                        uint8_t* d = dst + out;
                        const uint8_t* s = d - distance;
                        out += length;
                        if (distance >= 8u) [[likely]] {
                            uint64_t v;
                            std::memcpy(&v, s, 8);
                            std::memcpy(d, &v, 8);
                            if (length > 8u) {
                                uint8_t* const end = d + length;
                                d += 8;
                                s += 8;
                                do {
                                    std::memcpy(&v, s, 8);
                                    std::memcpy(d, &v, 8);
                                    d += 8;
                                    s += 8;
                                } while (d < end);
                            }
                        } else if (distance == 1u) {
                            if (length <= 16u) {
                                const uint64_t fill = static_cast<uint64_t>(s[0]) * 0x0101010101010101ull;
                                std::memcpy(d, &fill, 8);
                                if (length > 8u) {
                                    std::memcpy(d + 8, &fill, 8);
                                }
                            } else {
                                std::memset(d, s[0], length);
                            }
                        } else if (distance == 2u) {
                            uint16_t p16;
                            std::memcpy(&p16, s, 2);
                            const uint64_t fill = static_cast<uint64_t>(p16) * 0x0001000100010001ull;
                            uint8_t* const end = d + length;
                            do {
                                std::memcpy(d, &fill, 8);
                                d += 8;
                            } while (d < end);
                        } else if (distance == 4u) {
                            uint32_t p32;
                            std::memcpy(&p32, s, 4);
                            const uint64_t fill =
                                static_cast<uint64_t>(p32) | (static_cast<uint64_t>(p32) << 32);
                            uint8_t* const end = d + length;
                            do {
                                std::memcpy(d, &fill, 8);
                                d += 8;
                            } while (d < end);
                        } else {
                            // distance in {3, 5, 6, 7}: seed >= 8 bytes of repeating pattern, then 8-byte copy.
                            size_t step = distance;
                            for (size_t k = 0; k < step; ++k) {
                                d[k] = s[k];
                            }
                            while (step < 8u && step < length) {
                                for (size_t k = 0; k < distance; ++k) {
                                    d[step + k] = d[k];
                                }
                                step += distance;
                            }
                            if (step < length) {
                                uint8_t* p = d + step;
                                uint8_t* const end = d + length;
                                const uint8_t* src_p = d;
                                do {
                                    uint64_t v;
                                    std::memcpy(&v, src_p, 8);
                                    std::memcpy(p, &v, 8);
                                    p += 8;
                                    src_p += 8;
                                } while (p < end);
                            }
                        }
                        continue;
                    }

                    if (entry & kLitFlagEob) {
                        const int ne = static_cast<int>(entry & 0xFFu);
                        bitbuf >>= ne;
                        bitcnt -= ne;
                        bitbuf &= (uint64_t{1} << bitcnt) - 1u;
                        commit();
                        return InflateStatus::Ok;
                    }

                    // Invalid/unused Huffman code (entry == 0).
                    bitbuf &= (uint64_t{1} << bitcnt) - 1u;
                    commit();
                    return InflateStatus::BadData;
                }

                // Clear any loaded bits above bitcnt before handing off to the exact tail loop.
                if (bitcnt < 64) {
                    bitbuf &= (uint64_t{1} << bitcnt) - 1u;
                }
            }
        }

        // Exact tail loop (handles final < 16 input bytes, final < 272 output bytes, truncation,
        // exact buffer bounds without any write overshoot, and big-endian hosts).
        for (;;) {
            if (bitcnt < 15) {
                refill();
            }
            uint32_t lentry = lit.table[bitbuf & LitLenTable::kPrimaryMask];
            bool decoded_fast = false;
            if (lentry != 0u) {
                if (!(lentry & kLitFlagSubtable)) {
                    const int nbits = static_cast<int>(lentry & 0xFFu);
                    if (nbits <= bitcnt) [[likely]] {
                        bitbuf >>= nbits;
                        bitcnt -= nbits;
                        decoded_fast = true;
                    }
                } else if (bitcnt > LitLenTable::kPrimaryBits) {
                    const uint32_t sub_off = (lentry >> 16) & 0xFFFu;
                    const uint32_t sub_mask = (1u << (lentry & 0xFFu)) - 1u;
                    const uint32_t sub_e =
                        lit.subtable[sub_off + ((bitbuf >> LitLenTable::kPrimaryBits) & sub_mask)];
                    const int sub_bits = static_cast<int>(sub_e & 0xFFu);
                    const int total_bits = LitLenTable::kPrimaryBits + sub_bits;
                    if (sub_e != 0u && total_bits <= bitcnt) {
                        bitbuf >>= total_bits;
                        bitcnt -= total_bits;
                        lentry = sub_e;
                        decoded_fast = true;
                    }
                }
            }

            size_t length_base = 0;
            int lextra = 0;
            if (decoded_fast) {
                if (lentry & kLitFlagLiteral) [[likely]] {
                    if (out == cap) [[unlikely]] {
                        commit();
                        return InflateStatus::OutputTooSmall;
                    }
                    dst[out++] = static_cast<uint8_t>(lentry >> 16);
                    continue;
                }
                if (lentry & kLitFlagEob) {
                    commit();
                    return InflateStatus::Ok;
                }
                length_base = static_cast<size_t>((lentry >> 16) & 0xFFFu);
                lextra = static_cast<int>((lentry >> 8) & 0xFFu);
            } else {
                const int sym = decode_slow(lit);
                if (sym < 0) {
                    commit();
                    return sym == -1 ? InflateStatus::Truncated : InflateStatus::BadData;
                }
                if (sym < 256) {
                    if (out == cap) [[unlikely]] {
                        commit();
                        return InflateStatus::OutputTooSmall;
                    }
                    dst[out++] = static_cast<uint8_t>(sym);
                    continue;
                }
                if (sym == 256) {
                    commit();
                    return InflateStatus::Ok;
                }
                const int lidx = sym - 257;
                if (lidx >= 29) [[unlikely]] {
                    commit();
                    return InflateStatus::BadData;
                }
                length_base = kLengthBase[lidx];
                lextra = kLengthExtra[lidx];
            }

            if (bitcnt < 28) {
                refill();
            }
            if (bitcnt < lextra) [[unlikely]] {
                commit();
                return InflateStatus::Truncated;
            }
            const size_t length = length_base + static_cast<size_t>(bitbuf & ((uint64_t{1} << lextra) - 1u));
            bitbuf >>= lextra;
            bitcnt -= lextra;

            if (bitcnt < 15) {
                refill();
            }
            uint32_t dentry = dist.table[bitbuf & DistTable::kPrimaryMask];
            bool dist_fast = false;
            if (dentry != 0u) {
                if (!(dentry & kDistFlagSubtable)) {
                    const int dlen = static_cast<int>(dentry & 0xFFu);
                    if (dlen <= bitcnt) [[likely]] {
                        bitbuf >>= dlen;
                        bitcnt -= dlen;
                        dist_fast = true;
                    }
                } else if (bitcnt > DistTable::kPrimaryBits) {
                    const uint32_t dsub_off = (dentry >> 16) & 0x7FFFu;
                    const uint32_t dsub_mask = (1u << (dentry & 0xFFu)) - 1u;
                    const uint32_t sub_de =
                        dist.subtable[dsub_off + ((bitbuf >> DistTable::kPrimaryBits) & dsub_mask)];
                    const int dsub_bits = static_cast<int>(sub_de & 0xFFu);
                    const int total_dbits = DistTable::kPrimaryBits + dsub_bits;
                    if (sub_de != 0u && total_dbits <= bitcnt) {
                        bitbuf >>= total_dbits;
                        bitcnt -= total_dbits;
                        dentry = sub_de;
                        dist_fast = true;
                    }
                }
            }

            size_t dist_base = 0;
            int dextra = 0;
            if (dist_fast) {
                dist_base = static_cast<size_t>((dentry >> 16) & 0x7FFFu);
                dextra = static_cast<int>((dentry >> 8) & 0xFFu);
            } else {
                const int dsym = decode_slow(dist);
                if (dsym < 0) {
                    commit();
                    return dsym == -1 ? InflateStatus::Truncated : InflateStatus::BadData;
                }
                if (dsym >= 30) [[unlikely]] {
                    commit();
                    return InflateStatus::BadData;
                }
                dist_base = kDistBase[dsym];
                dextra = kDistExtra[dsym];
            }

            if (bitcnt < dextra) {
                refill();
                if (bitcnt < dextra) [[unlikely]] {
                    commit();
                    return InflateStatus::Truncated;
                }
            }
            const size_t distance = dist_base + static_cast<size_t>(bitbuf & ((uint64_t{1} << dextra) - 1u));
            bitbuf >>= dextra;
            bitcnt -= dextra;

            if (distance > out) [[unlikely]] {
                commit();
                return InflateStatus::BadData;
            }
            if (cap - out < length) [[unlikely]] {
                commit();
                return InflateStatus::OutputTooSmall;
            }
            uint8_t* const d = dst + out;
            const uint8_t* const s = d - distance;
            if (distance >= length) {
                if (length == 3) {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                } else if (length <= 7) {
                    std::memcpy(d, s, 4);
                    std::memcpy(d + length - 4, s + length - 4, 4);
                } else if (length <= 16) {
                    std::memcpy(d, s, 8);
                    std::memcpy(d + length - 8, s + length - 8, 8);
                } else {
                    std::memcpy(d, s, length);
                }
            } else if (distance == 1) {
                std::memset(d, s[0], length);
            } else {
                size_t copied = distance;
                std::memcpy(d, s, copied);
                while (copied < length) {
                    const size_t chunk = std::min(copied, length - copied);
                    std::memcpy(d + copied, d, chunk);
                    copied += chunk;
                }
            }
            out += length;
        }
    }

    InflateStatus fixed() {
        static const auto tables = [] {
            std::pair<LitLenTable, DistTable> t{};
            uint8_t lengths[288];
            int i = 0;
            for (; i < 144; ++i) lengths[i] = 8;
            for (; i < 256; ++i) lengths[i] = 9;
            for (; i < 280; ++i) lengths[i] = 7;
            for (; i < 288; ++i) lengths[i] = 8;
            t.first.build(lengths, 288);
            for (i = 0; i < 30; ++i) lengths[i] = 5;
            t.second.build(lengths, 30);
            return t;
        }();
        return codes(tables.first, tables.second);
    }

    InflateStatus dynamic() {
        uint32_t nlen = 0;
        uint32_t ndist = 0;
        uint32_t ncode = 0;
        if (!bits(5, &nlen) || !bits(5, &ndist) || !bits(4, &ncode)) {
            return InflateStatus::Truncated;
        }
        nlen += 257;
        ndist += 1;
        ncode += 4;
        if (nlen > 286 || ndist > 30) {
            return InflateStatus::BadData;
        }
        uint8_t* const lengths = ws_.lengths;
        std::memset(lengths, 0, 19);
        for (uint32_t i = 0; i < ncode; ++i) {
            uint32_t v = 0;
            if (!bits(3, &v)) {
                return InflateStatus::Truncated;
            }
            lengths[kCodeLengthOrder[i]] = static_cast<uint8_t>(v);
        }
        if (!ws_.lencode.build(lengths, 19)) {
            return InflateStatus::BadData;
        }
        uint32_t index = 0;
        while (index < nlen + ndist) {
            const int sym = decode(ws_.lencode);
            if (sym < 0) {
                return sym == -1 ? InflateStatus::Truncated : InflateStatus::BadData;
            }
            if (sym < 16) {
                lengths[index++] = static_cast<uint8_t>(sym);
                continue;
            }
            uint8_t value = 0;
            uint32_t repeat = 0;
            if (sym == 16) {
                if (index == 0) {
                    return InflateStatus::BadData;
                }
                value = lengths[index - 1];
                if (!bits(2, &repeat)) {
                    return InflateStatus::Truncated;
                }
                repeat += 3;
            } else if (sym == 17) {
                if (!bits(3, &repeat)) {
                    return InflateStatus::Truncated;
                }
                repeat += 3;
            } else {
                if (!bits(7, &repeat)) {
                    return InflateStatus::Truncated;
                }
                repeat += 11;
            }
            if (index + repeat > nlen + ndist) {
                return InflateStatus::BadData;
            }
            std::memset(lengths + index, value, repeat);
            index += repeat;
        }
        if (lengths[256] == 0) {
            return InflateStatus::BadData;  // no end-of-block code
        }
        if (!ws_.lit.build(lengths, static_cast<int>(nlen)) ||
            !ws_.dist.build(lengths + nlen, static_cast<int>(ndist))) {
            return InflateStatus::BadData;
        }
        return codes(ws_.lit, ws_.dist);
    }

    const uint8_t* src_;
    size_t len_;
    uint8_t* dst_;
    size_t cap_;
    InflateWorkspace& ws_;
    size_t pos_ = 0;
    size_t out_ = 0;
    uint64_t bitbuf_ = 0;
    int bitcnt_ = 0;
};

uint32_t adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1;
    uint32_t b = 0;
#if defined(__wasm_simd128__)
    const v128_t kZero = wasm_i32x4_const_splat(0);
    const v128_t kWeightsLo = wasm_i16x8_const(16, 15, 14, 13, 12, 11, 10, 9);
    const v128_t kWeightsHi = wasm_i16x8_const(8, 7, 6, 5, 4, 3, 2, 1);
    auto hsum_u32x4 = [](v128_t v) noexcept -> uint32_t {
        const v128_t hi64 = wasm_i32x4_shuffle(v, v, 2, 3, 2, 3);
        const v128_t sum2 = wasm_i32x4_add(v, hi64);
        const v128_t hi32 = wasm_i32x4_shuffle(sum2, sum2, 1, 1, 1, 1);
        const v128_t sum1 = wasm_i32x4_add(sum2, hi32);
        return wasm_u32x4_extract_lane(sum1, 0);
    };
    while (len != 0) {
        size_t n = std::min<size_t>(len, 5552u);
        len -= n;
        if (n >= 16u) {
            const size_t blocks = n >> 4;
            v128_t v_ps = kZero;
            v128_t v_s1 = kZero;
            v128_t v_s2 = kZero;
            for (size_t blk = 0; blk < blocks; ++blk) {
                const v128_t bytes = wasm_v128_load(data);
                v_ps = wasm_i32x4_add(v_ps, v_s1);
                const v128_t p16 = wasm_u16x8_extadd_pairwise_u8x16(bytes);
                const v128_t s1_blk = wasm_u32x4_extadd_pairwise_u16x8(p16);
                v_s1 = wasm_i32x4_add(v_s1, s1_blk);
                const v128_t lo = wasm_u16x8_extend_low_u8x16(bytes);
                const v128_t hi = wasm_u16x8_extend_high_u8x16(bytes);
                v_s2 = wasm_i32x4_add(v_s2, wasm_i32x4_dot_i16x8(lo, kWeightsLo));
                v_s2 = wasm_i32x4_add(v_s2, wasm_i32x4_dot_i16x8(hi, kWeightsHi));
                data += 16;
            }
            n &= 15u;
            const uint32_t s1_sum = hsum_u32x4(v_s1);
            const uint32_t ps_sum = hsum_u32x4(v_ps);
            const uint32_t s2_sum = hsum_u32x4(v_s2);
            const uint64_t b_acc =
                static_cast<uint64_t>(b) +
                static_cast<uint64_t>(blocks * 16u) * static_cast<uint64_t>(a) +
                (static_cast<uint64_t>(ps_sum) << 4) +
                static_cast<uint64_t>(s2_sum);
            a = (a + s1_sum) % 65521u;
            b = static_cast<uint32_t>(b_acc % 65521u);
        }
        while (n != 0) {
            a += *data++;
            b += a;
            --n;
        }
        a %= 65521u;
        b %= 65521u;
    }
#else
    while (len != 0) {
        size_t n = std::min<size_t>(len, 5552);
        len -= n;
        while (n >= 16) {
            a += data[0];  b += a;
            a += data[1];  b += a;
            a += data[2];  b += a;
            a += data[3];  b += a;
            a += data[4];  b += a;
            a += data[5];  b += a;
            a += data[6];  b += a;
            a += data[7];  b += a;
            a += data[8];  b += a;
            a += data[9];  b += a;
            a += data[10]; b += a;
            a += data[11]; b += a;
            a += data[12]; b += a;
            a += data[13]; b += a;
            a += data[14]; b += a;
            a += data[15]; b += a;
            data += 16;
            n -= 16;
        }
        while (n != 0) {
            a += *data++;
            b += a;
            --n;
        }
        a %= 65521u;
        b %= 65521u;
    }
#endif
    return (b << 16) | a;
}

InflateStatus inflate_stream_with_workspace(InflateWorkspace& ws,
                                            const uint8_t* src,
                                            size_t src_len,
                                            uint8_t* dst,
                                            size_t dst_cap,
                                            size_t* out_len) {
    *out_len = 0;
    ws.reset();
    const bool zlib = src_len >= 2 && (src[0] & 0x0F) == 8 && (src[0] >> 4) <= 7 &&
                      ((static_cast<uint32_t>(src[0]) << 8) | src[1]) % 31 == 0;
    if (zlib && (src[1] & 0x20) != 0) {
        return InflateStatus::BadHeader;  // preset dictionary
    }
    const size_t skip = zlib ? 2 : 0;
    Inflater inf(src + skip, src_len - skip, dst, dst_cap, ws);
    const InflateStatus st = inf.run();
    *out_len = inf.produced();
    if (st != InflateStatus::Ok || !zlib) {
        return st;
    }
    const size_t p = skip + inf.byte_position();
    if (src_len - p < 4) {
        return InflateStatus::Truncated;
    }
    const uint32_t expected = (static_cast<uint32_t>(src[p]) << 24) | (static_cast<uint32_t>(src[p + 1]) << 16) |
                              (static_cast<uint32_t>(src[p + 2]) << 8) | src[p + 3];
    return adler32(dst, *out_len) == expected ? InflateStatus::Ok : InflateStatus::ChecksumMismatch;
}

// ---------------------------------------------------------------------------
// Host file access (O12 objects)
// ---------------------------------------------------------------------------

Pg6IDStorageFactory* acquire_host_factory() {
    void* p = nullptr;
    if (gdk::failed(pg6_xbox_DStorageGetFactory(&kIidIDStorageFactory, &p))) {
        return nullptr;
    }
    return static_cast<Pg6IDStorageFactory*>(p);
}

using UninitByteBuffer = dp::BoundedStagingBuffer;
template <typename T>
using CircularRing = dp::CircularRing<T>;

// Synchronous reads directly through the O12 host file object, plus bounded per-worker scratch
// buffers and reusable inflate workspace.
class HostReader {
public:
    struct ReadSpan {
        size_t begin = 0;     // start index in file_reads
        size_t end = 0;       // exclusive end index in file_reads
        uint64_t start = 0;   // file byte offset
        uint64_t length = 0;  // total coalesced byte span
    };

    HostReader() = default;
    ~HostReader() = default;
    HostReader(const HostReader&) = delete;
    HostReader& operator=(const HostReader&) = delete;

    HResult read(Pg6IDStorageFile* file, uint64_t offset, void* dst, uint32_t size) {
        counters().file_reads.fetch_add(1, std::memory_order_relaxed);
        return scarlett::dstorage_file_read_at(file, offset, dst, size);
    }

    // Per-worker retained scratch caps during active streaming bursts (#1077 memory budget):
    // staging covers the default 4 MiB coalesced span; scratch covers typical 64 KiB..1 MiB chunks;
    // intermediate is allocated only for combined zlib+BCPack requests.
    static constexpr size_t kMaxRetainedStagingBytes = 4u * 1024u * 1024u;
    static constexpr size_t kMaxRetainedScratchBytes = 1u * 1024u * 1024u;
    static constexpr size_t kMaxRetainedIntermediateBytes = 512u * 1024u;
    static constexpr size_t kMaxRetainedVectorBytes = 1u * 1024u * 1024u;

    UninitByteBuffer staging;
    // One buffer per span of a batched read group (see kDefaultReadBatchDepth).
    std::array<UninitByteBuffer, kMaxReadBatchDepth> batch_staging;
    UninitByteBuffer scratch;
    UninitByteBuffer intermediate;
    InflateWorkspace inflate_ws;

    // Batch-planning vectors (owned exclusively by the queue's owning worker during run_batch).
    std::vector<size_t> mem_reads;
    std::vector<size_t> file_reads;
    std::vector<ReadSpan> spans;

    // Trims only decompression scratch (safe for leaf helpers without touching staging or plan vectors).
    void trim_deliver_buffers() {
        scratch.trim(kMaxRetainedScratchBytes);
        intermediate.trim(kMaxRetainedIntermediateBytes);
    }

    // Trims staging + decompression scratch (safe for span helpers without touching plan vectors).
    void trim_scratch_buffers() {
        staging.trim(kMaxRetainedStagingBytes);
        for (UninitByteBuffer& b : batch_staging) {
            b.trim(kReadBatchMaxSpanBytes);
        }
        trim_deliver_buffers();
    }

    // Clears and trims batch-planning vectors at the end of run_batch().
    void trim_batch_vectors() {
        mem_reads.clear();
        if (mem_reads.capacity() * sizeof(size_t) > kMaxRetainedVectorBytes) {
            std::vector<size_t>().swap(mem_reads);
        }
        file_reads.clear();
        if (file_reads.capacity() * sizeof(size_t) > kMaxRetainedVectorBytes) {
            std::vector<size_t>().swap(file_reads);
        }
        spans.clear();
        if (spans.capacity() * sizeof(ReadSpan) > kMaxRetainedVectorBytes) {
            std::vector<ReadSpan>().swap(spans);
        }
    }

    bool has_retained_buffers() const {
        for (const UninitByteBuffer& b : batch_staging) {
            if (b.capacity() > 0u) {
                return true;
            }
        }
        return staging.capacity() > 0u || scratch.capacity() > 0u || intermediate.capacity() > 0u ||
               mem_reads.capacity() > 0u || file_reads.capacity() > 0u || spans.capacity() > 0u;
    }

    // Releases all retained buffers when a worker goes idle so streaming RAM returns to the OS (#1077).
    void release_all_buffers() {
        staging.release();
        for (UninitByteBuffer& b : batch_staging) {
            b.release();
        }
        scratch.release();
        intermediate.release();
        std::vector<size_t>().swap(mem_reads);
        std::vector<size_t>().swap(file_reads);
        std::vector<ReadSpan>().swap(spans);
    }
};


// ---------------------------------------------------------------------------
// Bridge objects
// ---------------------------------------------------------------------------

class DStorageStatusArray final : public com::ComObject {
public:
    static constexpr const char* kComClassName = "XCRDAPI.IDStorageStatusArray";

    explicit DStorageStatusArray(uint32_t capacity) : capacity_(capacity), entries_(new Entry[capacity]) {
        std::lock_guard<std::mutex> lock(registry().mutex);
        registry().arrays.insert(this);
    }
    ~DStorageStatusArray() override {
        std::lock_guard<std::mutex> lock(registry().mutex);
        registry().arrays.erase(this);
    }

    // slot 3
    bool IsComplete(uint32_t index) {
        if (index >= capacity_) {
            diag("XCRDAPI: IsComplete index " + std::to_string(index) + " out of range (capacity " +
                 std::to_string(capacity_) + ")");
            return false;
        }
        return entries_[index].done.load(std::memory_order_acquire);
    }

    // slot 4
    HResult GetHResult(uint32_t index) {
        if (index >= capacity_) {
            return com::E_INVALIDARG_HR;
        }
        const Entry& e = entries_[index];
        return e.done.load(std::memory_order_acquire) ? e.hr.load(std::memory_order_relaxed) : kHrPending;
    }

    uint32_t capacity() const { return capacity_; }

    void mark_pending(uint32_t index) {
        if (index < capacity_) {
            entries_[index].done.store(false, std::memory_order_relaxed);
            entries_[index].hr.store(kHrPending, std::memory_order_relaxed);
            entries_[index].pending_since_ms.store(trace_now_ms(), std::memory_order_relaxed);
        }
    }

    void complete(uint32_t index, HResult hr) {
        if (index < capacity_) {
            entries_[index].hr.store(hr, std::memory_order_relaxed);
            entries_[index].pending_since_ms.store(0, std::memory_order_relaxed);
            entries_[index].done.store(true, std::memory_order_release);
        }
    }

    // Entries enqueued (EnqueueStatus) and not completed yet, with the oldest one's index and age.
    uint32_t pending_entries(int64_t now_ms, uint32_t* oldest_index, int64_t* oldest_age_ms) const {
        uint32_t n = 0;
        *oldest_age_ms = -1;
        for (uint32_t i = 0; i < capacity_; ++i) {
            const int64_t since = entries_[i].pending_since_ms.load(std::memory_order_relaxed);
            if (since == 0 || entries_[i].done.load(std::memory_order_acquire)) {
                continue;
            }
            ++n;
            if (now_ms - since > *oldest_age_ms) {
                *oldest_age_ms = now_ms - since;
                *oldest_index = i;
            }
        }
        return n;
    }

private:
    struct Entry {
        std::atomic<HResult> hr{kHrPending};
        std::atomic<bool> done{false};
        std::atomic<int64_t> pending_since_ms{0};  // EnqueueStatus time while pending (diagnostics)
    };
    uint32_t capacity_;
    std::unique_ptr<Entry[]> entries_;
};

class DStorageFile final : public com::ComObject {
public:
    static constexpr const char* kComClassName = "XCRDAPI.IDStorageFile";

    DStorageFile(Pg6IDStorageFile* host, std::u16string path) : host_(host), path_(std::move(path)) {}
    ~DStorageFile() override {
        if (host_ != nullptr) {
            host_->Release();
        }
    }

    // slot 3
    void Close() {
        closed_.store(true, std::memory_order_relaxed);
        host_->Close();
    }

    // slot 4
    HResult GetFileInformation(GuestPtr<ByHandleFileInformation> out) {
        if (out.is_null()) {
            return com::E_POINTER_HR;
        }
        Pg6DStorageFileInfo info{};
        const HResult hr = host_->GetFileInformation(&info);
        if (gdk::failed(hr)) {
            return hr;
        }
        ByHandleFileInformation bh{};
        bh.file_attributes = 0x1u | 0x80u;  // FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_NORMAL (game data)
        bh.file_size_high = static_cast<uint32_t>(info.file_size >> 32);
        bh.file_size_low = static_cast<uint32_t>(info.file_size);
        bh.number_of_links = 1;
        uint64_t h = 1469598103934665603ull;  // FNV-1a of the path: stable file index
        for (char16_t c : path_) {
            h = (h ^ static_cast<uint16_t>(c)) * 1099511628211ull;
        }
        bh.file_index_high = static_cast<uint32_t>(h >> 32);
        bh.file_index_low = static_cast<uint32_t>(h);
        return out.write(bh) ? kOk : com::E_POINTER_HR;
    }

    Pg6IDStorageFile* host() const { return host_; }
    const std::u16string& path() const { return path_; }

private:
    Pg6IDStorageFile* host_;
    std::u16string path_;
    std::atomic<bool> closed_{false};
};

class DStorageQueue;


// Worker pool executing submitted queue batches and intra-batch parallel work (one queue's fence
// order is owned by one worker at a time, while independent spans and compressed chunks within a
// batch fan out across idle workers on the same pool).
class Scheduler {
public:
    static constexpr uint32_t kDefaultIdleRetireTimeoutMs =
#ifdef __EMSCRIPTEN__
        dp::kPipelineWasmIdleRetireTimeoutMs;
#else
        dp::kPipelineNativeIdleRetireTimeoutMs;
#endif

    void post(com::Ref<DStorageQueue> queue);
    void shutdown();
    uint32_t active_worker_count() const noexcept {
        return active_worker_count_.load(std::memory_order_acquire);
    }
    bool has_ready_queue() const noexcept {
        return has_ready_queue_.load(std::memory_order_relaxed);
    }
    void set_idle_retire_timeout_ms(uint32_t timeout_ms) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            idle_retire_timeout_ms_ = timeout_ms > 0u ? timeout_ms : kDefaultIdleRetireTimeoutMs;
            ++timeout_gen_;
        }
        cv_.notify_all();
    }

    // Runs `fn(index, worker_reader)` for every index in [0, count) across the worker pool.
    // The calling worker participates directly so progress is guaranteed even when all other
    // workers are busy (or worker_threads == 1).
    // Two-level DAG: `is_leaf == false` (Level 1: spans) may invoke nested `is_leaf == true`
    // (Level 2: per-chunk read or deliver); leaf tasks must never invoke `run_parallel`.
    template <typename Fn>
    void run_parallel(size_t count, HostReader& caller_reader, bool is_leaf, Fn&& fn) {
        if (count == 0u) {
            return;
        }
        if (count == 1u || max_parallel_workers() <= 1u) {
            for (size_t i = 0; i < count; ++i) {
                fn(i, caller_reader);
            }
            return;
        }
        struct Thunk {
            std::remove_reference_t<Fn>* fn;
            static void call(void* ctx, size_t idx, HostReader& r) {
                (*static_cast<Thunk*>(ctx)->fn)(idx, r);
            }
        } thunk{&fn};
        run_parallel_impl(count, caller_reader, is_leaf, &Thunk::call, &thunk);
    }

    // Lock-free upper bound on parallel workers (1 when single-worker mode is active).
    uint32_t max_parallel_workers() const noexcept {
        const uint32_t base = configured_worker_limit();
        if (base <= 1u) {
            return 1u;
        }
        const uint32_t burst_cap =
            std::min<uint32_t>(counters().burst_worker_limit.load(std::memory_order_relaxed), kMaxWorkers);
        return std::max(base, burst_cap);
    }

    ~Scheduler();

private:
    static constexpr uint32_t kMaxWorkers = kDefaultDStorageMaxWorkers;

    struct ParallelJob {
        using Fn = void (*)(void* ctx, size_t index, HostReader& reader);
        Fn fn = nullptr;
        void* ctx = nullptr;
        size_t count = 0;
        bool is_leaf = false;
        std::atomic<size_t> next{0};
        std::atomic<uint32_t> active_helpers{0};
    };

    static uint32_t configured_worker_limit() noexcept {
        return std::clamp<uint32_t>(counters().worker_threads.load(std::memory_order_relaxed), 1u, kMaxWorkers);
    }
    uint32_t effective_worker_limit_locked(bool allow_burst) const noexcept;
    void spawn_workers_locked(size_t target, uint32_t limit);
    com::Ref<DStorageQueue> pop_ready_locked();
    void worker();
    void run_parallel_impl(size_t count,
                           HostReader& caller_reader,
                           bool is_leaf,
                           ParallelJob::Fn fn,
                           void* ctx);
    ParallelJob* claim_job_locked(bool leaf_only);
    void run_helper_job(ParallelJob* job, HostReader& reader, const ParallelJob* stop_when_idle);

    static constexpr auto kIdleTrimTimeout = std::chrono::milliseconds(250);
    static constexpr auto kBurstIdleRetireTimeout = std::chrono::milliseconds(
#ifdef __EMSCRIPTEN__
        dp::kPipelineWasmBurstIdleRetireTimeoutMs
#else
        dp::kPipelineNativeBurstIdleRetireTimeoutMs
#endif
    );

    std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    CircularRing<com::Ref<DStorageQueue>> ready_;
    std::vector<ParallelJob*> active_jobs_;
    std::vector<std::thread> threads_;
    std::vector<std::thread> retired_;
    size_t idle_workers_ = 0;
    uint32_t pending_spawns_ = 0;
    uint32_t fence_boost_streak_ = 0;
    uint32_t idle_retire_timeout_ms_ = kDefaultIdleRetireTimeoutMs;
    uint64_t timeout_gen_ = 0;
    std::atomic<uint32_t> active_worker_count_{0};
    std::atomic<bool> has_ready_queue_{false};
    bool stop_ = false;
};

Scheduler& scheduler() {
    static Scheduler s;
    return s;
}


class DStorageQueue final : public com::ComObject {
public:
    static constexpr const char* kComClassName = "XCRDAPI.IDStorageQueue";

    DStorageQueue(const DStorageQueueDesc& desc, std::string name) : desc_(desc), name_(std::move(name)) {
        capacity_ = desc.capacity;
        const size_t initial_reserve = std::min<size_t>(capacity_, kHttpfsDefaultMaxBatchRequests);
        pending_.reserve(initial_reserve);
        batch_.reserve(initial_reserve);
        planner_.reserve(initial_reserve);
        counters().live_queues.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(registry().mutex);
        registry().queues.insert(this);
    }

    ~DStorageQueue() override {
        {
            std::lock_guard<std::mutex> lock(registry().mutex);
            registry().queues.erase(this);
        }
        // Unsubmitted entries never run: their status entries must not stay pending forever.
        for (Item& item : pending_) {
            abort_item(item);
        }
        for (Item& item : next_prefetch_.items) {
            abort_item(item);
        }
        if (error_event_ != 0) {
            win32::CloseHandle(error_event_);
        }
        counters().live_queues.fetch_sub(1, std::memory_order_relaxed);
    }

    // slot 3
    void EnqueueRequest(GuestPtr<DStorageRequest> request) {
        Item item;
        item.kind = Item::Request;
        if (!request.read(item.req)) {
            diag("XCRDAPI: EnqueueRequest with unreadable request " + hex64(request.va()));
            item.error = com::E_INVALIDARG_HR;
        } else if (!parse_dstorage_options(item.req.options).source_memory) {
            auto file = com::InterfaceArg<DStorageFile>::resolve(item.req.source);
            if (!file) {
                diag_once(once().bad_request, "XCRDAPI: EnqueueRequest source " + hex64(item.req.source) +
                                                  " is not an IDStorageFile");
                item.error = com::E_INVALIDARG_HR;
            } else {
                item.file = std::move(file);
            }
        }
        enqueue(std::move(item));
    }

    // slot 4
    void EnqueueStatus(com::InterfaceArg<DStorageStatusArray> array, uint32_t index) {
        if (!array) {
            diag("XCRDAPI: EnqueueStatus with invalid status array " + hex64(array.va()));
            return;
        }
        if (index >= array->capacity()) {
            diag("XCRDAPI: EnqueueStatus index " + std::to_string(index) + " out of range");
            return;
        }
        Item item;
        item.kind = Item::Status;
        item.status = array;
        item.index = index;
        array->mark_pending(index);
        enqueue(std::move(item));
    }

    // slot 5 (never called by the title): a Win32 event handle is set when every earlier request
    // has completed. The PC API passes an ID3D12Fence* here; anything that is not an event handle
    // is reported and ignored.
    void EnqueueSignal(uint64_t event_or_fence, uint64_t value) {
        Item item;
        item.kind = Item::Signal;
        item.signal = event_or_fence;
        item.value = value;
        enqueue(std::move(item));
    }

    // slot 6
    void Submit() {
        std::lock_guard<std::mutex> lock(mutex_);
        submit_locked();
    }

    // slot 7
    void CancelRequestsWithTag(uint64_t mask, uint64_t value) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto mark = [&](Item& item) {
            if (item.kind == Item::Request && (item.req.cancellation_tag & mask) == value) {
                item.cancelled = true;
            }
        };
        std::for_each(pending_.begin(), pending_.end(), mark);
        submitted_.for_each(mark);
        if (prefetch_active_) {
            prefetch_cancels_.push_back({mask, value});
        }
    }

    // slot 8
    void Close() {
        std::vector<Item> dropped;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (closed_) {
                return;
            }
            closed_ = true;
            dropped.swap(pending_);
            if (waiters_ > 0) {
                cv_.notify_all();
            }
            if (!submitted_.empty() || in_flight_ != 0) {
                ++waiters_;
                {
                    reader_epochs::OfflineScope offline;
                    cv_.wait(lock, [&] { return submitted_.empty() && in_flight_ == 0; });
                }
                --waiters_;
            }
        }
        for (Item& item : dropped) {
            abort_item(item);
        }
    }

    // slot 9
    uint64_t GetErrorEvent() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_event_ == 0) {
            error_event_ = win32::CreateEventW(nullptr, true, error_.failure_count != 0, nullptr);
        }
        return error_event_;
    }

    // slot 10
    void RetrieveErrorRecord(GuestPtr<DStorageErrorRecord> out) {
        DStorageErrorRecord record{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            record = error_;
            error_ = DStorageErrorRecord{};
            if (error_event_ != 0) {
                win32::ResetEvent(error_event_);
            }
        }
        if (!out.is_null() && !out.write(record)) {
            diag("XCRDAPI: RetrieveErrorRecord with unwritable record " + hex64(out.va()));
        }
    }

    // slot 11
    void Query(GuestPtr<DStorageQueueInfo> out) {
        DStorageQueueInfo info{};
        info.desc = desc_;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const size_t used = occupancy_locked();
            info.empty_slot_count = static_cast<uint16_t>(used >= capacity_ ? 0 : capacity_ - used);
            // Auto-submit happens only when an enqueue finds the queue full.
            info.request_count_until_auto_submit = info.empty_slot_count;
        }
        if (!out.is_null()) {
            out.write(info);
        }
    }

    // Worker side: runs one bounded slice of submitted entries (up to the next fence or slice cap).
    // Returns true when more submitted work remains.
    bool run_batch(HostReader& reader);

    // Lock-free scheduling metadata read by Scheduler under its own lock (no queue mutex acquired).
    int8_t priority() const noexcept { return desc_.priority; }
    bool has_submitted_fence() const noexcept {
        return submitted_fences_.load(std::memory_order_acquire) != 0u;
    }
    uint32_t submitted_count() const noexcept {
        return submitted_count_.load(std::memory_order_acquire);
    }

    // "'name' pending P submitted S in flight F scheduled 0|1" (or "busy" if its lock is held).
    std::string debug_state() {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock()) {
            return "'" + name_ + "' busy";
        }
        return "'" + name_ + "' pending " + std::to_string(pending_.size()) + " submitted " +
               std::to_string(submitted_.size()) + " in flight " + std::to_string(in_flight_) + " scheduled " +
               (scheduled_ ? "1" : "0") + (closed_ ? " closed" : "");
    }

private:
    struct Item {
        enum Kind : uint8_t { Request, Status, Signal } kind = Request;
        DStorageRequest req{};
        com::InterfaceArg<DStorageFile> file;  // pins the host object (no COM reference)
        com::InterfaceArg<DStorageStatusArray> status;
        uint32_t index = 0;
        uint64_t signal = 0;
        uint64_t value = 0;
        HResult error = kOk;  // found at enqueue time
        bool cancelled = false;
        int64_t enqueued_ms = 0;  // PG6_AUDIO_TRACE: request latency
    };

    size_t occupancy_locked() const { return pending_.size() + submitted_.size() + in_flight_; }

    void abort_item(Item& item) {
        if (item.kind == Item::Status && item.status) {
            item.status->complete(item.index, kHrAbort);
        } else if (item.kind == Item::Request) {
            counters().requests_cancelled.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Work starts only at Submit: the title fills a request's page list after EnqueueRequest and
    // before its own Submit, so running earlier writes into stale pages. The one exception is an
    // enqueue that finds the queue full, which must submit to make progress.
    void enqueue(Item&& item) {
        item.enqueued_ms = audio_trace_enabled() ? trace_now_ms() : 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (!closed_ && occupancy_locked() >= capacity_) {
            if (!pending_.empty()) {
                submit_locked();  // a full queue must make progress
            }
            ++waiters_;
            {
                reader_epochs::OfflineScope offline;
                cv_.wait(lock);
            }
            --waiters_;
        }
        if (closed_) {
            lock.unlock();
            diag_once(once().closed_queue, "XCRDAPI: enqueue on a closed queue '" + name_ + "'");
            abort_item(item);
            return;
        }
        pending_.push_back(std::move(item));
    }

    void submit_locked() {
        if (closed_ || pending_.empty()) {
            return;
        }
        counters().submits.fetch_add(1, std::memory_order_relaxed);
        uint32_t added_fences = 0u;
        uint64_t added_requests = 0u;
        for (Item& item : pending_) {
            if (item.kind != Item::Request) {
                ++added_fences;
            } else {
                ++added_requests;
            }
            submitted_.push_back(std::move(item));
        }
        counters().requests_submitted.fetch_add(added_requests, std::memory_order_relaxed);
        pending_.clear();
        if (added_fences != 0u) {
            submitted_fences_.fetch_add(added_fences, std::memory_order_release);
        }
        submitted_count_.store(static_cast<uint32_t>(submitted_.size()), std::memory_order_release);
        if (!scheduled_) {
            scheduled_ = true;
            scheduler().post(com::Ref<DStorageQueue>::share(this));
        }
    }

    void record_failure(const Item& item, HResult hr, uint32_t command) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_.failure_count++ == 0) {
            error_.hresult = hr;
            error_.command_type = command;
            if (item.kind == Item::Request) {
                error_.request = item.req;
                if (item.file) {
                    const std::u16string& p = item.file->path();
                    const size_t n = std::min<size_t>(p.size(), 259);
                    std::memcpy(error_.filename, p.data(), n * sizeof(char16_t));
                }
                std::string name;
                read_guest_string<char>(item.req.name, 259, &name);
                std::memcpy(error_.request_name, name.data(), std::min<size_t>(name.size(), 259));
            }
        }
        if (error_event_ != 0) {
            win32::SetEvent(error_event_);
        }
    }

    static dp::QueueItemKind to_pipeline_kind(Item::Kind k) noexcept {
        return k == Item::Request ? dp::QueueItemKind::Request
               : k == Item::Status ? dp::QueueItemKind::Status
                                   : dp::QueueItemKind::Signal;
    }

    static dp::PlannedItemDesc describe_for_plan(const Item& item) noexcept {
        dp::PlannedItemDesc d{};
        d.kind = to_pipeline_kind(item.kind);
        if (item.kind != Item::Request) {
            return d;
        }
        const DStorageRequest& r = item.req;
        const DStorageOptions opts = parse_dstorage_options(r.options);
        const size_t out_size = opts.bcpack_mode != 0 ? r.destination_size
                                : !opts.zlib ? r.source_size
                                : (r.uncompressed_size != 0 ? r.uncompressed_size : r.destination_size);
        d.cancelled = item.cancelled;
        d.has_error = gdk::failed(item.error);
        d.source_memory = opts.source_memory;
        d.physical_pages = opts.physical_pages;
        d.source_va = r.source;
        d.source_size = r.source_size;
        d.dst_va = r.destination;
        d.dst_size = out_size;
        return d;
    }

    struct PrefetchedSpan {
        const DStorageFile* file = nullptr;
        uint64_t start = 0;
        uint64_t length = 0;
        dp::BoundedStagingBuffer buf;
        bool valid = false;
    };
    struct PrefetchedWindow {
        std::vector<Item> items;
        std::array<PrefetchedSpan, dp::kPipelinePrefetchMaxSpans> spans;
        size_t span_count = 0;
        bool valid = false;

        const uint8_t* find(const DStorageFile* file, uint64_t start, uint64_t length) const noexcept {
            for (size_t i = 0; i < span_count; ++i) {
                if (spans[i].valid && spans[i].file == file && spans[i].start == start &&
                    spans[i].length == length) {
                    return spans[i].buf.data();
                }
            }
            return nullptr;
        }
        void invalidate_buffers() noexcept {
            for (size_t i = 0; i < span_count; ++i) {
                spans[i].valid = false;
            }
            span_count = 0;
        }
        void trim() noexcept {
            items.clear();
            for (PrefetchedSpan& s : spans) {
                s.file = nullptr;
                s.start = 0;
                s.length = 0;
                s.valid = false;
                s.buf.trim(dp::kPipelineMaxRetainedBatchSlotBytes);
            }
            span_count = 0;
            valid = false;
        }
    };

    void pop_window_locked(std::vector<Item>& out_batch, dp::DStorageBatchPlanner& planner);
    void try_prefetch_next_window(HostReader& worker_reader, uint64_t max_gap, uint64_t max_span);

    // Executes one sliding window (fanning out across the pool) with exact FIFO fence release.
    void execute(HostReader& reader, std::vector<Item>& items);
    HResult deliver(const Item& item,
                    const uint8_t* data,
                    size_t len,
                    HostReader& reader,
                    const bcpack::Tables* bcpack_tables);
    HResult write_destination(const DStorageRequest& r, const uint8_t* data, size_t len);

    DStorageQueueDesc desc_;
    std::string name_;
    size_t capacity_ = 0;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Item> pending_;
    CircularRing<Item> submitted_;
    std::vector<Item> batch_;  // worker-only reusable batch vector (zero per-batch allocs)
    dp::DStorageBatchPlanner planner_;
    dp::FifoFenceTracker tracker_;
    PrefetchedWindow active_prefetch_;
    PrefetchedWindow next_prefetch_;
    std::vector<std::pair<uint64_t, uint64_t>> prefetch_cancels_;
    bool prefetch_active_ = false;
    std::atomic<uint32_t> submitted_fences_{0u};
    std::atomic<uint32_t> submitted_count_{0u};
    size_t in_flight_ = 0;
    uint32_t waiters_ = 0;
    bool scheduled_ = false;
    bool closed_ = false;
    DStorageErrorRecord error_{};
    uint64_t error_event_ = 0;

    HResult hr_since_fence_ = kOk;  // worker-only (a queue runs on one worker at a time)
};


Scheduler::~Scheduler() {
    shutdown();
}

uint32_t Scheduler::effective_worker_limit_locked(bool allow_burst) const noexcept {
    const uint32_t base = configured_worker_limit();
    if (!allow_burst || base <= 1u) {
        return base;
    }
    const uint32_t burst_cap =
        std::min<uint32_t>(counters().burst_worker_limit.load(std::memory_order_relaxed), kMaxWorkers);
    if (burst_cap <= base) {
        return base;
    }
    uint32_t allowed = burst_cap;
    const uint32_t ceiling = counters().burst_runtime_thread_ceiling.load(std::memory_order_relaxed);
    if (ceiling != 0u) {
        const uint32_t live = playgta6::os::live_runtime_wasm_thread_count() + pending_spawns_;
        const uint32_t headroom = ceiling > live ? (ceiling - live) : 0u;
        const uint32_t max_by_runtime = static_cast<uint32_t>(
            std::min<size_t>(burst_cap, threads_.size() + static_cast<size_t>(headroom)));
        allowed = std::min(allowed, max_by_runtime);
    }
    // Preserve Chrome's 64-pthread browser-parity ceiling using live guest + runtime thread counts
    // so burst workers only scale above `base` while total Wasm64-equivalent threads stay <= 64.
    const uint32_t live_guest = playgta6::os::win32::live_guest_thread_count();
    const uint32_t total_wasm =
        playgta6::os::exact_wasm_equivalent_threads(live_guest) + pending_spawns_;
    const uint32_t total_headroom =
        kBurstTotalWasmThreadSafeCeiling > total_wasm ? (kBurstTotalWasmThreadSafeCeiling - total_wasm) : 0u;
    const uint32_t max_by_total = static_cast<uint32_t>(
        std::min<size_t>(burst_cap, threads_.size() + static_cast<size_t>(total_headroom)));
    allowed = std::min(allowed, max_by_total);
    return std::max(base, allowed);
}

void Scheduler::spawn_workers_locked(size_t target, uint32_t limit) {
    if (target > limit) {
        target = limit;
    }
    while (threads_.size() < target) {
        ++idle_workers_;
        ++pending_spawns_;
        threads_.emplace_back([this] { worker(); });
    }
    active_worker_count_.store(static_cast<uint32_t>(threads_.size()), std::memory_order_release);
}

com::Ref<DStorageQueue> Scheduler::pop_ready_locked() {
    if (ready_.size() <= 1u) {
        com::Ref<DStorageQueue> q = ready_.pop_front();
        has_ready_queue_.store(!ready_.empty(), std::memory_order_relaxed);
        return q;
    }
    const size_t n = ready_.size();
    const size_t max_reqs = effective_max_batch_requests();
    int8_t best_prio = std::numeric_limits<int8_t>::min();
    for (size_t i = 0; i < n; ++i) {
        best_prio = std::max(best_prio, ready_.at(i)->priority());
    }
    size_t first_idx = n;
    size_t best_fence_idx = n;
    uint32_t best_fence_tier = 0u;
    for (size_t i = 0; i < n; ++i) {
        const DStorageQueue* q = ready_.at(i).get();
        if (q->priority() != best_prio) {
            continue;
        }
        if (first_idx == n) {
            first_idx = i;
        }
        if (q->has_submitted_fence()) {
            const uint32_t tier = q->submitted_count() <= max_reqs ? 2u : 1u;
            if (tier > best_fence_tier) {
                best_fence_tier = tier;
                best_fence_idx = i;
            }
        }
    }
    size_t chosen = first_idx;
    if (best_fence_tier > 0u && best_fence_idx != first_idx && fence_boost_streak_ < 2u) {
        chosen = best_fence_idx;
        ++fence_boost_streak_;
    } else {
        fence_boost_streak_ = 0u;
    }
    com::Ref<DStorageQueue> q = ready_.pop_at(chosen);
    has_ready_queue_.store(!ready_.empty(), std::memory_order_relaxed);
    return q;
}

void Scheduler::post(com::Ref<DStorageQueue> queue) {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!retired_.empty()) {
            to_join.swap(retired_);
        }
        ready_.push_back(std::move(queue));
        has_ready_queue_.store(true, std::memory_order_relaxed);
        const uint32_t base = configured_worker_limit();
        // Spawn workers lazily on demand: 1 worker for a lone sequential batch, growing up to
        // `want` (including budget-gated burst workers) when multiple queues or parallel batches
        // need extra lanes.
        size_t spawned = 0u;
        if (threads_.empty()) {
            spawn_workers_locked(1u, base);
            spawned = 1u;
        } else if (ready_.size() > idle_workers_) {
            const uint32_t want = effective_worker_limit_locked(/*allow_burst=*/true);
            if (threads_.size() < want) {
                const size_t before = threads_.size();
                const size_t deficit = ready_.size() - idle_workers_;
                spawn_workers_locked(std::min<size_t>(want, threads_.size() + deficit), want);
                spawned = threads_.size() - before;
            }
        }
        if (spawned > 1u || ready_.size() > 1u) {
            cv_.notify_all();
        } else {
            cv_.notify_one();
        }
    }
    for (std::thread& t : to_join) {
        if (t.joinable()) {
            t.join();
        }
    }
}

Scheduler::ParallelJob* Scheduler::claim_job_locked(bool leaf_only) {
    for (ParallelJob* j : active_jobs_) {
        if (leaf_only && !j->is_leaf) {
            continue;
        }
        if (j->next.load(std::memory_order_relaxed) < j->count) {
            j->active_helpers.fetch_add(1, std::memory_order_relaxed);
            return j;
        }
    }
    return nullptr;
}

void Scheduler::run_helper_job(ParallelJob* job, HostReader& reader, const ParallelJob* stop_when_idle) {
    for (;;) {
        if (stop_when_idle != nullptr &&
            stop_when_idle->active_helpers.load(std::memory_order_acquire) == 0u) {
            break;
        }
        if (stop_when_idle == nullptr && has_ready_queue_.load(std::memory_order_relaxed)) {
            break;  // yield back to a newly submitted queue batch
        }
        const size_t idx = job->next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= job->count) {
            break;
        }
        job->fn(job->ctx, idx, reader);
    }
    reader.trim_scratch_buffers();
    // Never dereference `job` after decrementing active_helpers: the owner may destroy it on the
    // stack as soon as it observes 0.
    if (job->active_helpers.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
        std::lock_guard<std::mutex> lock(mutex_);
        done_cv_.notify_all();
    }
}

void Scheduler::run_parallel_impl(size_t count,
                                  HostReader& caller_reader,
                                  bool is_leaf,
                                  ParallelJob::Fn fn,
                                  void* ctx) {
    ParallelJob job;
    job.fn = fn;
    job.ctx = ctx;
    job.count = count;
    job.is_leaf = is_leaf;

    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!retired_.empty()) {
            to_join.swap(retired_);
        }
        if (active_jobs_.capacity() < 16u) {
            active_jobs_.reserve(16u);
        }
        active_jobs_.push_back(&job);
        const uint32_t want = effective_worker_limit_locked(/*allow_burst=*/true);
        if (want > 1u && count > 1u && threads_.size() < want) {
            const size_t helpers_needed = std::min<size_t>(count - 1u, static_cast<size_t>(want) - 1u);
            if (helpers_needed > idle_workers_) {
                const size_t deficit = helpers_needed - idle_workers_;
                spawn_workers_locked(std::min<size_t>(want, threads_.size() + deficit), want);
            }
        }
    }
    cv_.notify_all();
    if (is_leaf) {
        done_cv_.notify_all();
    }

    for (;;) {
        const size_t idx = job.next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) {
            break;
        }
        fn(ctx, idx, caller_reader);
    }

    {
        std::unique_lock<std::mutex> lock(mutex_);
        auto it = std::find(active_jobs_.begin(), active_jobs_.end(), &job);
        if (it != active_jobs_.end()) {
            active_jobs_.erase(it);
        }
        while (job.active_helpers.load(std::memory_order_acquire) != 0u) {
            if (!is_leaf) {
                if (ParallelJob* leaf = claim_job_locked(/*leaf_only=*/true)) {
                    lock.unlock();
                    run_helper_job(leaf, caller_reader, &job);
                    lock.lock();
                    continue;
                }
            }
            reader_epochs::OfflineScope offline;
            done_cv_.wait(lock);
        }
    }
    for (std::thread& t : to_join) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void Scheduler::worker() {
    playgta6::os::ScopedRuntimeWasmThread wasm_thread_scope;
    playgta6::os::name_this_thread(L"pg6-dstorage");
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_spawns_ > 0u) {
            --pending_spawns_;
        }
    }
    HostReader reader;
    auto idle_since = std::chrono::steady_clock::now();
    for (;;) {
        com::Ref<DStorageQueue> queue;
        ParallelJob* helper_job = nullptr;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto has_work = [&] {
                if (stop_ || !ready_.empty()) {
                    return true;
                }
                for (ParallelJob* j : active_jobs_) {
                    if (j->next.load(std::memory_order_relaxed) < j->count) {
                        return true;
                    }
                }
                return false;
            };
            if (!has_work()) {
                const uint64_t tgen = timeout_gen_;
                const auto base_retire_timeout = std::chrono::milliseconds(idle_retire_timeout_ms_);
                const bool is_excess = threads_.size() > configured_worker_limit();
                auto wake_pred = [&] { return has_work() || timeout_gen_ != tgen; };
                auto wait_until_offline = [&](auto deadline) {
                    reader_epochs::OfflineScope offline;
                    return cv_.wait_until(lock, deadline, wake_pred);
                };
                if (is_excess) {
                    const auto burst_timeout = std::min(kBurstIdleRetireTimeout, base_retire_timeout);
                    const auto burst_deadline = idle_since + burst_timeout;
                    if (!wait_until_offline(burst_deadline)) {
                        if (threads_.size() > configured_worker_limit()) {
                            if (idle_workers_ > 0) {
                                --idle_workers_;
                            }
                            const auto self_id = std::this_thread::get_id();
                            for (auto it = threads_.begin(); it != threads_.end(); ++it) {
                                if (it->get_id() == self_id) {
                                    retired_.push_back(std::move(*it));
                                    threads_.erase(it);
                                    break;
                                }
                            }
                            active_worker_count_.store(static_cast<uint32_t>(threads_.size()),
                                                       std::memory_order_release);
                            return;
                        }
                        if (reader.has_retained_buffers()) {
                            lock.unlock();
                            reader.release_all_buffers();
                        }
                        continue;
                    }
                    if (!has_work()) {
                        continue;
                    }
                } else if (reader.has_retained_buffers()) {
                    const auto trim_timeout = std::min(kIdleTrimTimeout, base_retire_timeout);
                    const auto trim_deadline = idle_since + trim_timeout;
                    if (!wait_until_offline(trim_deadline)) {
                        lock.unlock();
                        reader.release_all_buffers();
                        continue;
                    }
                    if (!has_work()) {
                        continue;
                    }
                } else {
                    const auto retire_deadline = idle_since + base_retire_timeout;
                    if (!wait_until_offline(retire_deadline)) {
                        if (idle_workers_ > 0) {
                            --idle_workers_;
                        }
                        const auto self_id = std::this_thread::get_id();
                        for (auto it = threads_.begin(); it != threads_.end(); ++it) {
                            if (it->get_id() == self_id) {
                                retired_.push_back(std::move(*it));
                                threads_.erase(it);
                                break;
                            }
                        }
                        active_worker_count_.store(static_cast<uint32_t>(threads_.size()),
                                                   std::memory_order_release);
                        return;
                    }
                    if (!has_work()) {
                        continue;
                    }
                }
            }
            if (!ready_.empty()) {
                queue = pop_ready_locked();
                if (idle_workers_ > 0) {
                    --idle_workers_;
                }
            } else if (stop_) {
                if (idle_workers_ > 0) {
                    --idle_workers_;
                }
                return;  // stopping, nothing left
            } else {
                helper_job = claim_job_locked(/*leaf_only=*/false);
                if (helper_job != nullptr && idle_workers_ > 0) {
                    --idle_workers_;
                }
            }
        }
        if (queue) {
            if (queue->run_batch(reader)) {
                std::lock_guard<std::mutex> lock(mutex_);
                ready_.push_back(std::move(queue));
                has_ready_queue_.store(true, std::memory_order_relaxed);
                ++idle_workers_;
                cv_.notify_one();
            } else {
                std::lock_guard<std::mutex> lock(mutex_);
                ++idle_workers_;
            }
            idle_since = std::chrono::steady_clock::now();
            // Dropping the reference here may destroy the queue (outside the scheduler lock).
        } else if (helper_job != nullptr) {
            run_helper_job(helper_job, reader, nullptr);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++idle_workers_;
            }
            idle_since = std::chrono::steady_clock::now();
        }
    }
}

void Scheduler::shutdown() {
    std::vector<std::thread> threads;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        threads.swap(threads_);
        if (!retired_.empty()) {
            for (std::thread& t : retired_) {
                threads.push_back(std::move(t));
            }
            retired_.clear();
        }
        active_worker_count_.store(0u, std::memory_order_release);
    }
    cv_.notify_all();
    done_cv_.notify_all();
    for (std::thread& t : threads) {
        if (t.joinable()) {
            t.join();  // workers drain the ready list first
        }
    }
    CircularRing<com::Ref<DStorageQueue>> left;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        left.swap(ready_);
        idle_workers_ = 0;
        pending_spawns_ = 0;
        fence_boost_streak_ = 0;
        has_ready_queue_.store(false, std::memory_order_relaxed);
        stop_ = false;
    }
}


void DStorageQueue::pop_window_locked(std::vector<Item>& out_batch, dp::DStorageBatchPlanner& planner) {
    out_batch.clear();
    planner.reset();
    const dp::BatchPlanLimits limits{effective_max_batch_requests(), effective_max_batch_source_bytes()};
    uint32_t popped_fences = 0u;
    while (!submitted_.empty()) {
        const Item& front = submitted_.front();
        if (planner.try_accept(describe_for_plan(front), limits) != dp::PlanDecision::Accept) {
            break;
        }
        Item item = submitted_.pop_front();
        if (item.kind != Item::Request) {
            ++popped_fences;
        }
        out_batch.push_back(std::move(item));
    }
    if (popped_fences != 0u) {
        submitted_fences_.fetch_sub(popped_fences, std::memory_order_release);
    }
    submitted_count_.store(static_cast<uint32_t>(submitted_.size()), std::memory_order_release);
    in_flight_ += out_batch.size();
}

void DStorageQueue::try_prefetch_next_window(HostReader& worker_reader, uint64_t max_gap, uint64_t max_span) {
    if (scheduler().has_ready_queue() || next_prefetch_.valid) {
        return;
    }
    dp::DStorageBatchPlanner local_planner;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (submitted_.empty() || next_prefetch_.valid) {
            return;
        }
        prefetch_active_ = true;
        pop_window_locked(next_prefetch_.items, local_planner);
    }
    std::vector<size_t> pf_reads;
    pf_reads.reserve(next_prefetch_.items.size());
    for (size_t i = 0; i < next_prefetch_.items.size(); ++i) {
        const Item& it = next_prefetch_.items[i];
        if (it.kind != Item::Request || it.cancelled || gdk::failed(it.error) || !it.file ||
            it.req.source_size == 0u) {
            continue;
        }
        const DStorageOptions opts = parse_dstorage_options(it.req.options);
        if (opts.unknown_bits == 0 && !opts.source_memory) {
            pf_reads.push_back(i);
        }
    }
    if (!pf_reads.empty()) {
        std::sort(pf_reads.begin(), pf_reads.end(), [&](size_t a, size_t b) {
            const Item& x = next_prefetch_.items[a];
            const Item& y = next_prefetch_.items[b];
            if (x.file.get() != y.file.get()) {
                return x.file.get() < y.file.get();
            }
            return x.req.source_offset < y.req.source_offset;
        });
        std::array<scarlett::DStorageBatchRead, dp::kPipelinePrefetchMaxSpans> batch{};
        std::array<size_t, dp::kPipelinePrefetchMaxSpans> batch_slot{};
        size_t m = 0u;
        uint64_t prefetched_bytes = 0u;
        size_t g = 0u;
        while (g < pf_reads.size() && next_prefetch_.span_count < dp::kPipelinePrefetchMaxSpans) {
            const Item& head = next_prefetch_.items[pf_reads[g]];
            const uint64_t start = head.req.source_offset;
            uint64_t end = start + head.req.source_size;
            size_t h = g + 1u;
            while (h < pf_reads.size() && max_span != 0u) {
                const Item& next = next_prefetch_.items[pf_reads[h]];
                if (next.file.get() != head.file.get() ||
                    (next.req.source_offset > end && (next.req.source_offset - end) > max_gap)) {
                    break;
                }
                const uint64_t new_end = std::max(end, next.req.source_offset + next.req.source_size);
                if (new_end - start > max_span) {
                    break;
                }
                end = new_end;
                ++h;
            }
            const uint64_t span_len = end - start;
            g = h;
            if (span_len == 0u || span_len > kReadBatchMaxSpanBytes ||
                prefetched_bytes + span_len > dp::kPipelinePrefetchMaxBytes) {
                continue;
            }
            const size_t slot = next_prefetch_.span_count;
            PrefetchedSpan& ps = next_prefetch_.spans[slot];
            if (!ps.buf.resize(static_cast<size_t>(span_len))) {
                break;
            }
            ps.file = head.file.get();
            ps.start = start;
            ps.length = span_len;
            ps.valid = false;
            batch[m] = scarlett::DStorageBatchRead{head.file->host(), start, ps.buf.data(),
                                                   static_cast<uint32_t>(span_len), kOk};
            batch_slot[m] = slot;
            ++m;
            ++next_prefetch_.span_count;
            prefetched_bytes += span_len;
        }
        if (m >= 2u) {
            counters().file_reads.fetch_add(m, std::memory_order_relaxed);
            scarlett::dstorage_file_read_batch(batch.data(), m);
            for (size_t j = 0; j < m; ++j) {
                next_prefetch_.spans[batch_slot[j]].valid = gdk::succeeded(batch[j].hr);
            }
        } else if (m == 1u) {
            const HResult hr = worker_reader.read(batch[0].file, batch[0].offset, batch[0].dst, batch[0].size);
            next_prefetch_.spans[batch_slot[0]].valid = gdk::succeeded(hr);
        }
    }
    next_prefetch_.valid = true;
}

bool DStorageQueue::run_batch(HostReader& reader) {
    std::vector<Item>& batch = batch_;
    batch.clear();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (next_prefetch_.valid) {
            batch.swap(next_prefetch_.items);
            std::swap(active_prefetch_.spans, next_prefetch_.spans);
            active_prefetch_.span_count = next_prefetch_.span_count;
            active_prefetch_.valid = true;
            next_prefetch_.span_count = 0u;
            next_prefetch_.valid = false;
            if (!prefetch_cancels_.empty()) {
                for (const auto& [mask, value] : prefetch_cancels_) {
                    for (Item& item : batch) {
                        if (item.kind == Item::Request && (item.req.cancellation_tag & mask) == value) {
                            item.cancelled = true;
                        }
                    }
                }
                prefetch_cancels_.clear();
                active_prefetch_.invalidate_buffers();
            }
            prefetch_active_ = false;
        } else {
            pop_window_locked(batch, planner_);
        }
    }

    const size_t batch_count = batch.size();
    {
        const ScopedActiveBatch active_batch(trace_now_ms());
        g_worker_batches.fetch_add(1, std::memory_order_relaxed);
        execute(reader, batch);
        batch.clear();  // drop file / status references while keeping vector capacity
        active_prefetch_.trim();
        planner_.trim();
        tracker_.trim();
        reader.trim_scratch_buffers();
        reader.trim_batch_vectors();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    in_flight_ -= batch_count;
    const bool more = !submitted_.empty() || next_prefetch_.valid;
    if (!more) {
        scheduled_ = false;
    }
    if (waiters_ > 0) {
        cv_.notify_all();
    }
    return more;
}

// Writes `len` bytes to the request's destination: a guest buffer, or with
// DestinationIsPhysicalPages the physical pages listed by the guest array at `destination`.
HResult DStorageQueue::write_destination(const DStorageRequest& r, const uint8_t* data, size_t len) {
    if (!parse_dstorage_options(r.options).physical_pages) {
        xmem_ring::record(xmem_ring::Kind::DsBegin, r.destination, 0, len, kCopied, r.destination, len);
        const bool ok = com::write_guest(r.destination, data, len);
        xmem_ring::record(xmem_ring::Kind::DsEnd, r.destination, 0, len, kCopied, r.destination, len);
        return ok ? kOk : com::E_INVALIDARG_HR;
    }
    const uint64_t array = r.destination;
    auto entry_at = [array](size_t i, uint64_t* entry) { return com::read_guest(array + i * 8, entry, 8); };
    // destination_reserved: the start offset into the first page (small textures share a page).
    if (!scarlett::xmem_write_physical_pages(entry_at, data, len, r.destination_reserved)) {
        diag_once(once().bad_pages, "XCRDAPI: DestinationIsPhysicalPages request: page array " + hex64(array) +
                                        " names no live physical pages for " + std::to_string(len) + " bytes");
        return com::E_INVALIDARG_HR;
    }
    return kOk;
}

HResult DStorageQueue::deliver(const Item& item,
                               const uint8_t* data,
                               size_t len,
                               HostReader& reader,
                               const bcpack::Tables* bcpack_tables) {
    const DStorageRequest& r = item.req;
    const DStorageOptions opts = parse_dstorage_options(r.options);
    if (!opts.compressed()) {
        const HResult hr = write_destination(r, data, len);
        if (gdk::succeeded(hr)) {
            counters().bytes_delivered.fetch_add(len, std::memory_order_relaxed);
        }
        return hr;
    }
    const bool unpack_bc = opts.bcpack_mode != 0;
    // zlib and BCPack together: the console inflates first (to uncompressed_size bytes, the
    // intermediate size), then unpacks the BC blocks into the destination.
    if (unpack_bc && opts.zlib) {
        size_t produced = 0;
        if (!reader.intermediate.resize(r.uncompressed_size)) {
            return com::E_OUTOFMEMORY_HR;
        }
        const InflateStatus st = r.uncompressed_size == 0
                                     ? InflateStatus::OutputTooSmall
                                     : inflate_stream_with_workspace(reader.inflate_ws, data, len,
                                                                     reader.intermediate.data(),
                                                                     reader.intermediate.size(), &produced);
        if (st != InflateStatus::Ok) {
            diag_once(once().inflate_failed, "XCRDAPI: zlib stage of a zlib+BCPack request failed (status " +
                                                 std::to_string(static_cast<int>(st)) + ", intermediate size " +
                                                 std::to_string(r.uncompressed_size) + ")");
            return kHrInvalidData;
        }
        reader.intermediate.resize(produced);
        data = reader.intermediate.data();
        len = reader.intermediate.size();
    }
    const size_t expected =
        unpack_bc ? r.destination_size : (r.uncompressed_size != 0 ? r.uncompressed_size : r.destination_size);
    guest_window::WritePin window_pin;
    uint8_t* out = nullptr;
    if (!opts.physical_pages) {
        if (guest_window::translated(r.destination)) {
            window_pin = guest_window::WritePin(r.destination, expected);
        }
        out = static_cast<uint8_t*>(com::guest_to_host(r.destination, expected));
        if (out == nullptr) {
            window_pin.release();
        } else {
            xmem_ring::record(xmem_ring::Kind::DsBegin, r.destination, reinterpret_cast<uintptr_t>(out), expected,
                              kInflated, r.destination, expected);
        }
    }
    const bool used_scratch = (out == nullptr);
    if (used_scratch) {
        if (!reader.scratch.resize(expected)) {
            return com::E_OUTOFMEMORY_HR;
        }
        out = reader.scratch.data();
    }
    const os::HostWriteScope host_write(used_scratch ? nullptr : out, used_scratch ? 0u : expected);
    if (unpack_bc) {
        const bcpack::DecodeStatus st = bcpack_tables != nullptr
                                            ? bcpack::decode(*bcpack_tables, opts.bcpack_mode, data, len, out, expected)
                                            : bcpack::DecodeStatus::Unsupported;
        if (st != bcpack::DecodeStatus::Ok) {
            diag_once(once().bcpack_failed, "XCRDAPI: BCPack request (mode " + std::to_string(opts.bcpack_mode) +
                                                ", " + std::to_string(len) + " -> " + std::to_string(expected) +
                                                " bytes) failed: " + bcpack::decode_status_name(st));
            return kHrInvalidData;
        }
        counters().bcpack_decoded.fetch_add(1, std::memory_order_relaxed);
    } else {
        size_t produced = 0;
        const InflateStatus st = inflate_stream_with_workspace(reader.inflate_ws, data, len, out, expected, &produced);
        if (st != InflateStatus::Ok || produced != expected) {
            diag_once(once().inflate_failed, "XCRDAPI: zlib request failed (status " +
                                                 std::to_string(static_cast<int>(st)) + ", produced " +
                                                 std::to_string(produced) + " of " + std::to_string(expected) + ")");
            return kHrInvalidData;
        }
    }
    if (used_scratch) {
        const HResult hr = write_destination(r, out, expected);
        if (gdk::failed(hr)) {
            return hr;
        }
    } else {
        guest_window::mark_written(r.destination, expected);  // O37: inflated in place
        note_direct_window_write(r.destination, out, expected, kInflated);
    }
    counters().decompressed_requests.fetch_add(1, std::memory_order_relaxed);
    counters().bytes_delivered.fetch_add(expected, std::memory_order_relaxed);
    return kOk;
}

void DStorageQueue::execute(HostReader& reader, std::vector<Item>& items) {
    std::vector<size_t>& mem_reads = reader.mem_reads;
    std::vector<size_t>& file_reads = reader.file_reads;
    std::vector<HostReader::ReadSpan>& spans = reader.spans;
    mem_reads.clear();
    file_reads.clear();
    spans.clear();

    tracker_.begin_batch(items.size(), hr_since_fence_);
    struct FifoCtx {
        DStorageQueue* queue;
        std::vector<Item>* items;
    } fifo_ctx{this, &items};
    const dp::FifoCallbacks fifo_cb{
        &fifo_ctx,
        [](void* raw, size_t i, int32_t hr, bool cancelled) {
            auto* c = static_cast<FifoCtx*>(raw);
            Item& item = (*c->items)[i];
            if (cancelled) {
                counters().requests_cancelled.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            Counters& cnt = counters();
            cnt.requests_completed.fetch_add(1, std::memory_order_relaxed);
            if (gdk::failed(hr)) {
                cnt.requests_failed.fetch_add(1, std::memory_order_relaxed);
                c->queue->record_failure(item, hr, kDStorageCommandRequest);
                diag_once(once().read_failed, "XCRDAPI: request failed with " + hr_text(hr));
            }
            if (item.file && audio_trace_enabled()) {
                trace_audio_request(item.file->path(), item.req, hr, item.enqueued_ms);
            }
        },
        [](void* raw, size_t i, int32_t seg_hr) {
            auto* c = static_cast<FifoCtx*>(raw);
            Item& item = (*c->items)[i];
            item.status->complete(item.index, seg_hr);
        },
        [](void* raw, size_t i) {
            auto* c = static_cast<FifoCtx*>(raw);
            Item& item = (*c->items)[i];
            const DStorageFenceSignalHook fence_hook = g_fence_signal_hook.load(std::memory_order_acquire);
            const bool signaled = item.signal != 0 &&
                                  (win32::SetEvent(item.signal) ||
                                   (fence_hook != nullptr && fence_hook(item.signal, item.value)));
            if (!signaled) {
                diag_once(once().bad_signal, "XCRDAPI: EnqueueSignal target " + hex64(item.signal) +
                                                 " is not a Win32 event or registered ID3D12Fence");
            }
        },
    };

    // Fetch active BCPack tables at most once per batch instead of twice per BCPack request.
    std::shared_ptr<const bcpack::Tables> batch_bcpack_tables;
    bool bcpack_tables_loaded = false;
    auto get_bcpack_tables = [&]() -> const bcpack::Tables* {
        if (!bcpack_tables_loaded) {
            batch_bcpack_tables = bcpack::active_tables();
            bcpack_tables_loaded = true;
        }
        return batch_bcpack_tables.get();
    };

    for (size_t i = 0; i < items.size(); ++i) {
        Item& item = items[i];
        tracker_.configure_item(i, to_pipeline_kind(item.kind), item.cancelled);
        if (item.kind != Item::Request) {
            continue;
        }
        if (item.cancelled) {
            tracker_.mark_completed_upfront(i, kOk);
            continue;
        }
        if (gdk::failed(item.error)) {
            tracker_.mark_completed_upfront(i, item.error);
            continue;
        }
        const DStorageRequest& r = item.req;
        const DStorageOptions opts = parse_dstorage_options(r.options);
        if (opts.unknown_bits != 0) {
            diag_once(once().bad_options, "XCRDAPI: request options " + hex64(r.options) + " use unsupported bits " +
                                              hex64(opts.unknown_bits));
            tracker_.mark_completed_upfront(i, com::E_NOTIMPL_HR);
            continue;
        }
        if (opts.bcpack_mode != 0) {
            const uint64_t n = counters().bcpack_requests.fetch_add(1, std::memory_order_relaxed) + 1;
            const bcpack::Tables* tables = get_bcpack_tables();
            if (tables == nullptr || !bcpack::supports(*tables, opts.bcpack_mode)) {
                if ((n & (n - 1)) == 0) {  // the 1st, 2nd, 4th, ... (they fail by the hundred: say which)
                    std::string name;
                    read_guest_string(r.name, 96, &name);
                    const std::string why =
                        tables == nullptr ? "no BCPack tables are loaded: pass --bcpack-tables <file> or set "
                                            "PLAYGTA6_BCPACK_TABLES (the repository does not ship them; docs/BCPACK.md)"
                                          : "the loaded BCPack tables cannot decode mode " + std::to_string(opts.bcpack_mode) +
                                                " (they support: " + bcpack::supported_formats(*tables) +
                                                "; BC2 has no BCPack decoder)";
                    diag("XCRDAPI: request options " + hex64(r.options) + " ask for BCPack (mode " +
                         std::to_string(opts.bcpack_mode) + ", " + std::to_string(r.source_size) + " -> " +
                         std::to_string(r.destination_size) + " bytes, request '" + name + "'); " + why +
                         ", failing with E_NOTIMPL (BCPack request " + std::to_string(n) + ")");
                }
                if (tables == nullptr && bcpack_placeholder_enabled()) {
                    uint8_t block[16];
                    const size_t bb = bcpack_placeholder_block(opts.bcpack_mode, block);
                    if (bb != 0 && r.destination_size != 0 && r.destination_size % bb == 0) {
                        reader.scratch.resize(r.destination_size);
                        uint8_t* fill = reader.scratch.data();
                        for (size_t off = 0; off < r.destination_size; off += bb) {
                            std::memcpy(fill + off, block, bb);
                        }
                        const HResult hr = write_destination(r, fill, r.destination_size);
                        if (!gdk::failed(hr)) {
                            counters().bcpack_placeholder.fetch_add(1, std::memory_order_relaxed);
                            counters().bytes_delivered.fetch_add(r.destination_size, std::memory_order_relaxed);
                        }
                        tracker_.mark_completed_upfront(i, hr);
                        continue;
                    }
                }
                tracker_.mark_completed_upfront(i, com::E_NOTIMPL_HR);
                continue;
            }
        }
        if (opts.physical_pages) {
            counters().physical_page_requests.fetch_add(1, std::memory_order_relaxed);
        }
        const size_t out_size = opts.bcpack_mode != 0 ? r.destination_size
                                : !opts.zlib
                                    ? r.source_size
                                    : (r.uncompressed_size != 0 ? r.uncompressed_size : r.destination_size);
        if ((out_size != 0 && r.destination == 0) || out_size > r.destination_size) {
            diag_once(once().bad_request, "XCRDAPI: request destination " + hex64(r.destination) + " size " +
                                              std::to_string(r.destination_size) + " cannot take " +
                                              std::to_string(out_size) + " bytes");
            tracker_.mark_completed_upfront(i, com::E_INVALIDARG_HR);
            continue;
        }
        if (r.source_size == 0) {
            tracker_.mark_completed_upfront(i, kOk);
            continue;  // nothing to transfer
        }
        if (opts.source_memory) {
            mem_reads.push_back(i);
        } else {
            file_reads.push_back(i);
        }
    }
    tracker_.drain(fifo_cb);

    const bcpack::Tables* const tables = batch_bcpack_tables.get();

    // Memory-source requests: execute in parallel across the worker pool when a batch has multiple.
    if (!mem_reads.empty()) {
        auto run_mem = [&](size_t idx, HostReader& worker_reader) {
            const size_t i = mem_reads[idx];
            const Item& item = items[i];
            const DStorageRequest& r = item.req;
            const DStorageOptions opts = parse_dstorage_options(r.options);
            const size_t out_size = opts.bcpack_mode != 0 ? r.destination_size
                                    : !opts.zlib
                                        ? r.source_size
                                        : (r.uncompressed_size != 0 ? r.uncompressed_size : r.destination_size);
            // Fast path: read directly from contiguous guest memory when source and destination
            // ranges do not overlap (avoids copying megabytes into staging before inflate/copy).
            const bool disjoint =
                !opts.physical_pages &&
                ((r.source <= r.destination && (r.destination - r.source) >= r.source_size) ||
                 (r.destination <= r.source && (r.source - r.destination) >= out_size));
            const auto* direct_src =
                disjoint ? static_cast<const uint8_t*>(com::guest_to_host(r.source, r.source_size)) : nullptr;
            HResult hr = kOk;
            if (direct_src != nullptr) {
                hr = deliver(item, direct_src, r.source_size, worker_reader, tables);
            } else if (!worker_reader.staging.resize(r.source_size)) {
                hr = com::E_OUTOFMEMORY_HR;
            } else if (!com::read_guest(r.source, worker_reader.staging.data(), worker_reader.staging.size())) {
                hr = com::E_INVALIDARG_HR;
            } else {
                hr = deliver(item, worker_reader.staging.data(), worker_reader.staging.size(),
                             worker_reader, tables);
            }
            tracker_.complete_item(i, hr, fifo_cb);
        };
        if (mem_reads.size() >= 2u) {
            scheduler().run_parallel(mem_reads.size(), reader, /*is_leaf=*/true, run_mem);
        } else {
            run_mem(0u, reader);
        }
    }

    // File reads: sorted by (file, offset), nearby ranges of one file coalesced into spans.
    if (!file_reads.empty()) {
        std::sort(file_reads.begin(), file_reads.end(), [&](size_t a, size_t b) {
            const Item& x = items[a];
            const Item& y = items[b];
            if (x.file.get() != y.file.get()) {
                return x.file.get() < y.file.get();
            }
            return x.req.source_offset < y.req.source_offset;
        });
        const os::HttpfsMailboxClient* const httpfs_client = win32::get_httpfs_client();
        const size_t httpfs_payload_cap = httpfs_client != nullptr ? httpfs_client->payload_capacity() : 0u;
        uint64_t max_gap = counters().max_gap.load(std::memory_order_relaxed);
        if (!counters().max_gap_explicit.load(std::memory_order_relaxed) && httpfs_client != nullptr) {
#ifdef __EMSCRIPTEN__
            const uint64_t scaled_gap = static_cast<uint64_t>(httpfs_payload_cap) / 2ull;
#else
            const uint64_t scaled_gap = static_cast<uint64_t>(httpfs_payload_cap) / 4ull;
#endif
            max_gap = std::clamp<uint64_t>(scaled_gap, kMinHttpfsAdaptiveMaxGapBytes,
                                           kMaxHttpfsAdaptiveMaxGapBytes);
        }
        const uint64_t max_span = std::min(counters().max_span.load(std::memory_order_relaxed),
                                           counters().staging_size.load(std::memory_order_relaxed));

        size_t g = 0;
        while (g < file_reads.size()) {
            const Item& head = items[file_reads[g]];
            const uint64_t start = head.req.source_offset;
            uint64_t end = start + head.req.source_size;
            size_t h = g + 1;
            while (h < file_reads.size() && max_span != 0) {
                const Item& next = items[file_reads[h]];
                if (next.file.get() != head.file.get() ||
                    (next.req.source_offset > end && (next.req.source_offset - end) > max_gap)) {
                    break;
                }
                const uint64_t new_end = std::max(end, next.req.source_offset + next.req.source_size);
                if (new_end - start > max_span) {
                    break;
                }
                end = new_end;
                ++h;
            }
            spans.push_back(HostReader::ReadSpan{g, h, start, end - start});
            g = h;
        }

        const uint32_t max_workers = scheduler().max_parallel_workers();
        const bool allow_subrange_split =
            max_workers > 1u && spans.size() < static_cast<size_t>(max_workers);
        uint64_t parallel_chunk_bytes = kParallelReadChunkBytes;
        if (allow_subrange_split && httpfs_payload_cap >= kMinAdaptiveParallelReadChunkBytes &&
            httpfs_payload_cap < kParallelReadChunkBytes) {
            parallel_chunk_bytes = static_cast<uint64_t>(httpfs_payload_cap);
        }
        const uint64_t parallel_min_bytes = parallel_chunk_bytes == kParallelReadChunkBytes
                                                ? kParallelReadMinBytes
                                                : (parallel_chunk_bytes * 2ull);

        auto read_range_maybe_parallel = [&](HostReader& worker_reader,
                                             Pg6IDStorageFile* file,
                                             uint64_t offset,
                                             uint8_t* dst,
                                             uint32_t size) -> HResult {
            if (!allow_subrange_split || static_cast<uint64_t>(size) < parallel_min_bytes) {
                return worker_reader.read(file, offset, dst, size);
            }
            const size_t chunk_count = static_cast<size_t>(
                (static_cast<uint64_t>(size) + parallel_chunk_bytes - 1ull) / parallel_chunk_bytes);
            if (chunk_count < 2u) {
                return worker_reader.read(file, offset, dst, size);
            }
            constexpr size_t kInlineChunks = 32u;
            std::array<HResult, kInlineChunks> inline_hrs{};
            std::vector<HResult> overflow_hrs;
            HResult* chunk_hrs = inline_hrs.data();
            if (chunk_count > kInlineChunks) {
                overflow_hrs.assign(chunk_count, kOk);
                chunk_hrs = overflow_hrs.data();
            } else {
                for (size_t c = 0; c < chunk_count; ++c) {
                    chunk_hrs[c] = kOk;
                }
            }
            std::atomic<bool> failed{false};
            scheduler().run_parallel(
                chunk_count, worker_reader, /*is_leaf=*/true,
                [&](size_t chunk_idx, HostReader& chunk_reader) {
                    if (failed.load(std::memory_order_acquire)) {
                        return;
                    }
                    const uint64_t rel = static_cast<uint64_t>(chunk_idx) * parallel_chunk_bytes;
                    const uint32_t chunk_len = static_cast<uint32_t>(
                        std::min<uint64_t>(parallel_chunk_bytes, static_cast<uint64_t>(size) - rel));
                    const HResult hr = chunk_reader.read(file, offset + rel, dst + rel, chunk_len);
                    chunk_hrs[chunk_idx] = hr;
                    if (gdk::failed(hr)) {
                        failed.store(true, std::memory_order_release);
                    }
                });
            for (size_t c = 0; c < chunk_count; ++c) {
                if (gdk::failed(chunk_hrs[c])) {
                    return chunk_hrs[c];
                }
            }
            return kOk;
        };

        // P1.3 (#2419): PreRead never holds guest_window::WritePin across blocking I/O; CPU-window
        // reads land in staging first and acquire WritePin strictly around the microsecond memcpy.
        struct PreRead {
            HResult hr = kOk;
            const uint8_t* data = nullptr;
        };

        auto write_plain_window_pinned = [&](const DStorageRequest& r, const uint8_t* src, size_t len,
                                             uint64_t how) -> HResult {
            guest_window::WritePin window_pin(r.destination, len);
            void* direct = com::guest_to_host(r.destination, len);
            if (direct != nullptr) {
                xmem_ring::record(xmem_ring::Kind::DsBegin, r.destination, reinterpret_cast<uintptr_t>(direct), len,
                                  how, r.destination, len);
                const os::HostWriteScope host_write(direct, len);
                std::memcpy(direct, src, len);
                guest_window::mark_written(r.destination, len);
                note_direct_window_write(r.destination, static_cast<const uint8_t*>(direct), len, how);
                counters().bytes_delivered.fetch_add(len, std::memory_order_relaxed);
                return kOk;
            }
            window_pin.release();
            const HResult whr = write_destination(r, src, len);
            if (gdk::succeeded(whr)) {
                counters().bytes_delivered.fetch_add(len, std::memory_order_relaxed);
            }
            return whr;
        };

        auto read_single = [&](HostReader& worker_reader, size_t i, const PreRead* pre = nullptr) -> HResult {
            const Item& item = items[i];
            const DStorageRequest& r = item.req;
            const DStorageOptions opts = parse_dstorage_options(r.options);
            const bool plain = !opts.compressed() && !opts.physical_pages;
            if (plain && guest_window::translated(r.destination)) {
                if (pre != nullptr) {
                    return gdk::failed(pre->hr)
                               ? pre->hr
                               : write_plain_window_pinned(r, pre->data, r.source_size, kBatchedRead);
                }
                if (!worker_reader.staging.resize(r.source_size)) {
                    return com::E_OUTOFMEMORY_HR;
                }
                const HResult hr = read_range_maybe_parallel(
                    worker_reader, item.file->host(), r.source_offset, worker_reader.staging.data(), r.source_size);
                return gdk::failed(hr)
                           ? hr
                           : write_plain_window_pinned(r, worker_reader.staging.data(), r.source_size, kDirectRead);
            }
            if (plain) {
                void* direct = com::guest_to_host(r.destination, r.source_size);
                if (direct != nullptr && (pre == nullptr || pre->data == direct)) {
                    const HResult hr = pre != nullptr
                                           ? pre->hr
                                           : read_range_maybe_parallel(worker_reader, item.file->host(),
                                                                       r.source_offset, static_cast<uint8_t*>(direct),
                                                                       r.source_size);
                    if (gdk::succeeded(hr)) {
                        counters().bytes_delivered.fetch_add(r.source_size, std::memory_order_relaxed);
                    }
                    return hr;
                }
            }
            if (pre != nullptr) {
                return gdk::failed(pre->hr) ? pre->hr : deliver(item, pre->data, r.source_size, worker_reader, tables);
            }
            if (!worker_reader.staging.resize(r.source_size)) {
                return com::E_OUTOFMEMORY_HR;
            }
            const HResult hr = read_range_maybe_parallel(
                worker_reader, item.file->host(), r.source_offset, worker_reader.staging.data(), r.source_size);
            return gdk::failed(hr) ? hr
                                   : deliver(item, worker_reader.staging.data(), r.source_size, worker_reader, tables);
        };

        auto run_span = [&](size_t span_idx, HostReader& worker_reader, const PreRead* pre = nullptr) {
            const HostReader::ReadSpan& span = spans[span_idx];
            const size_t span_count = span.end - span.begin;
            const Item& head = items[file_reads[span.begin]];
            PreRead prefetched_pre{};
            if (pre == nullptr && active_prefetch_.span_count > 0u) {
                if (const uint8_t* pf = active_prefetch_.find(head.file.get(), span.start, span.length)) {
                    prefetched_pre = PreRead{kOk, pf};
                    pre = &prefetched_pre;
                }
            }
            if (span_count == 1u) {
                const size_t req_idx = file_reads[span.begin];
                tracker_.complete_item(req_idx, read_single(worker_reader, req_idx, pre), fifo_cb);
                return;
            }
            if (pre == nullptr && !worker_reader.staging.resize(static_cast<size_t>(span.length))) {
                for (size_t k = span.begin; k < span.end; ++k) {
                    tracker_.complete_item(file_reads[k], read_single(worker_reader, file_reads[k]), fifo_cb);
                }
                return;
            }
            const HResult hr = pre != nullptr
                                   ? pre->hr
                                   : read_range_maybe_parallel(worker_reader, head.file->host(), span.start,
                                                               worker_reader.staging.data(),
                                                               static_cast<uint32_t>(span.length));
            if (gdk::failed(hr)) {
                for (size_t k = span.begin; k < span.end; ++k) {
                    tracker_.complete_item(file_reads[k], read_single(worker_reader, file_reads[k]), fifo_cb);
                }
                return;
            }
            counters().coalesced_requests.fetch_add(span_count, std::memory_order_relaxed);
            size_t compressed_in_span = 0;
            for (size_t k = span.begin; k < span.end; ++k) {
                if (parse_dstorage_options(items[file_reads[k]].req.options).compressed()) {
                    ++compressed_in_span;
                }
            }
            const uint8_t* const span_bytes = pre != nullptr ? pre->data : worker_reader.staging.data();
            auto deliver_one = [&](size_t offset_in_span, HostReader& deliver_reader) {
                const size_t req_idx = file_reads[span.begin + offset_in_span];
                const Item& item = items[req_idx];
                const HResult dhr = deliver(item, span_bytes + (item.req.source_offset - span.start),
                                            item.req.source_size, deliver_reader, tables);
                tracker_.complete_item(req_idx, dhr, fifo_cb);
            };
            if (compressed_in_span >= 2u || (span_count >= 8u && span.length >= 256u * 1024u)) {
                scheduler().run_parallel(span_count, worker_reader, /*is_leaf=*/true, deliver_one);
            } else {
                for (size_t k = 0; k < span_count; ++k) {
                    deliver_one(k, worker_reader);
                }
            }
        };

        // P0.1 (#2419): enable readv whenever transport supports it and spans.size() >= 2.
        const size_t group_size = dp::compute_readv_group_size(
            httpfs_client != nullptr && httpfs_client->supports_readv(), spans.size(),
            counters().read_batch_depth.load(std::memory_order_relaxed), kMaxReadBatchDepth, os::kHttpfsMaxReadv);
        auto run_span_group = [&](size_t group_idx, HostReader& worker_reader) {
            const size_t first = group_idx * group_size;
            const size_t last = std::min(first + group_size, spans.size());
            std::array<PreRead, kMaxReadBatchDepth> pre{};
            std::array<bool, kMaxReadBatchDepth> pre_valid{};
            std::array<scarlett::DStorageBatchRead, kMaxReadBatchDepth> batch{};
            std::array<size_t, kMaxReadBatchDepth> batch_slot{};
            size_t m = 0;
            for (size_t k = first; k < last; ++k) {
                const HostReader::ReadSpan& span = spans[k];
                const Item& head = items[file_reads[span.begin]];
                const size_t slot = k - first;
                if (active_prefetch_.span_count > 0u) {
                    if (const uint8_t* pf = active_prefetch_.find(head.file.get(), span.start, span.length)) {
                        pre[slot] = PreRead{kOk, pf};
                        pre_valid[slot] = true;
                        continue;
                    }
                }
                const bool single = span.end - span.begin == 1u;
                const DStorageRequest& r = head.req;
                const uint64_t read_size = single ? r.source_size : span.length;
                if (read_size > kReadBatchMaxSpanBytes) {
                    continue;  // large: the ordinary read keeps its Level-2 sub-range fan-out
                }
                uint8_t* dst = nullptr;
                if (single) {
                    const DStorageOptions opts = parse_dstorage_options(r.options);
                    // P1.3 (#2419): only direct-read flat arena destinations; CPU-window destinations
                    // always stage first so WritePin is never held across blocking readv I/O.
                    if (!opts.compressed() && !opts.physical_pages && !guest_window::translated(r.destination)) {
                        dst = static_cast<uint8_t*>(com::guest_to_host(r.destination, r.source_size));
                    }
                }
                UninitByteBuffer& buf = worker_reader.batch_staging[slot];
                if (dst == nullptr) {
                    if (!buf.resize(static_cast<size_t>(read_size))) {
                        continue;
                    }
                    dst = buf.data();
                }
                batch[m] = scarlett::DStorageBatchRead{head.file->host(), single ? r.source_offset : span.start, dst,
                                                       static_cast<uint32_t>(read_size), kOk};
                batch_slot[m] = slot;
                pre[slot].data = dst;
                ++m;
            }
            if (m >= 2u) {
                counters().file_reads.fetch_add(m, std::memory_order_relaxed);
                scarlett::dstorage_file_read_batch(batch.data(), m);
                for (size_t j = 0; j < m; ++j) {
                    pre[batch_slot[j]].hr = batch[j].hr;
                    pre_valid[batch_slot[j]] = true;
                }
            }
            for (size_t k = first; k < last; ++k) {
                run_span(k, worker_reader, pre_valid[k - first] ? &pre[k - first] : nullptr);
            }
        };

        const size_t work_groups =
            group_size >= 2u ? ((spans.size() + group_size - 1u) / group_size) : spans.size();
        const bool want_prefetch = max_workers > 1u && !next_prefetch_.valid && submitted_count() > 0u &&
                                   !scheduler().has_ready_queue();
        if (want_prefetch) {
            scheduler().run_parallel(work_groups + 1u, reader, /*is_leaf=*/false,
                                     [&](size_t idx, HostReader& worker_reader) {
                                         if (idx == work_groups) {
                                             try_prefetch_next_window(worker_reader, max_gap, max_span);
                                         } else if (group_size >= 2u) {
                                             run_span_group(idx, worker_reader);
                                         } else {
                                             run_span(idx, worker_reader);
                                         }
                                     });
        } else if (group_size >= 2u) {
            scheduler().run_parallel(work_groups, reader, /*is_leaf=*/false, run_span_group);
        } else if (spans.size() >= 2u) {
            scheduler().run_parallel(spans.size(), reader, /*is_leaf=*/false,
                                     [&](size_t span_idx, HostReader& worker_reader) { run_span(span_idx, worker_reader); });
        } else {
            run_span(0u, reader);
        }
    }

    tracker_.finish(fifo_cb);
    hr_since_fence_ = tracker_.hr_since_fence();
}

class DStorageFactory final : public com::ComObject {
public:
    static constexpr const char* kComClassName = "XCRDAPI.IDStorageFactory";

    explicit DStorageFactory(Pg6IDStorageFactory* host) : host_(host) {}
    ~DStorageFactory() override {
        if (host_ != nullptr) {
            host_->Release();
        }
    }

    HResult OpenFile(GuestPtr<char16_t> path, const Guid& riid, OutPtr ppv);
    HResult CreateStatusArray(uint32_t capacity, GuestPtr<char> name, const Guid& riid, OutPtr ppv);
    HResult SetStagingBufferSize(uint32_t size);
    HResult CreateQueue(GuestPtr<DStorageQueueDesc> desc, const Guid& riid, OutPtr ppv);

private:
    Pg6IDStorageFactory* host_;
};

// ---------------------------------------------------------------------------
// Interface declarations (slot tables from the evidence in the header)
// ---------------------------------------------------------------------------


template <size_t N>
struct SlotTable {
    com::MethodDesc slots[N];
};

// Methods for slots 3..3+N-1 from {slot, desc} pairs; gaps are unnamed logging stubs.
template <size_t N>
constexpr SlotTable<N> slot_table(std::initializer_list<std::pair<uint32_t, com::MethodDesc>> entries) {
    SlotTable<N> table{};
    for (const auto& [slot, desc] : entries) {
        table.slots[slot - 3] = desc;
    }
    return table;
}

using FM = com::Methods<DStorageFactory>;
constexpr auto kFactoryTable = slot_table<8>({
    {4, FM::method<&DStorageFactory::OpenFile>("OpenFile")},
    {5, FM::method<&DStorageFactory::CreateStatusArray>("CreateStatusArray")},
    {8, FM::method<&DStorageFactory::SetStagingBufferSize>("SetStagingBufferSize")},
    {10, FM::method<&DStorageFactory::CreateQueue>("CreateQueue")},
});
constexpr auto kIFactory = com::declare_interface<DStorageFactory>("XCRDAPI.IDStorageFactory", kIidDStorageFactory,
                                                                   kFactoryTable.slots, {.slot_count = 24});

using QM = com::Methods<DStorageQueue>;
constexpr com::MethodDesc kQueueMethods[] = {
    QM::method<&DStorageQueue::EnqueueRequest>("EnqueueRequest"),               // 3
    QM::method<&DStorageQueue::EnqueueStatus>("EnqueueStatus"),                 // 4
    QM::method<&DStorageQueue::EnqueueSignal>("EnqueueSignal"),                 // 5
    QM::method<&DStorageQueue::Submit>("Submit"),                               // 6
    QM::method<&DStorageQueue::CancelRequestsWithTag>("CancelRequestsWithTag"), // 7
    QM::method<&DStorageQueue::Close>("Close"),                                 // 8
    QM::method<&DStorageQueue::GetErrorEvent>("GetErrorEvent"),                 // 9
    QM::method<&DStorageQueue::RetrieveErrorRecord>("RetrieveErrorRecord"),     // 10
    QM::method<&DStorageQueue::Query>("Query"),                                 // 11
};
constexpr auto kIQueue = com::declare_interface<DStorageQueue>("XCRDAPI.IDStorageQueue", kIidDStorageQueue,
                                                               kQueueMethods, {.slot_count = 24});

using SM = com::Methods<DStorageStatusArray>;
constexpr com::MethodDesc kStatusMethods[] = {
    SM::method<&DStorageStatusArray::IsComplete>("IsComplete"),  // 3
    SM::method<&DStorageStatusArray::GetHResult>("GetHResult"),  // 4
};
constexpr auto kIStatusArray = com::declare_interface<DStorageStatusArray>(
    "XCRDAPI.IDStorageStatusArray", kIidDStorageStatusArray, kStatusMethods, {.slot_count = 8});

using FiM = com::Methods<DStorageFile>;
constexpr com::MethodDesc kFileMethods[] = {
    FiM::method<&DStorageFile::Close>("Close"),                            // 3
    FiM::method<&DStorageFile::GetFileInformation>("GetFileInformation"),  // 4
};
constexpr auto kIFile =
    com::declare_interface<DStorageFile>("XCRDAPI.IDStorageFile", kIidDStorageFile, kFileMethods, {.slot_count = 8});

bool iid_is(const Guid& riid, const Guid& iid) {
    return riid == iid || riid == com::IID_IUnknown_GUID;
}


HResult DStorageFactory::OpenFile(GuestPtr<char16_t> path, const Guid& riid, OutPtr ppv) {
    if (ppv.is_null() || !ppv.write(0)) {
        return com::E_POINTER_HR;
    }
    if (!iid_is(riid, kIidDStorageFile)) {
        return com::E_NOINTERFACE_HR;
    }
    std::u16string name;
    if (!read_guest_string<char16_t>(path.va(), 32767, &name) || name.empty()) {
        return com::E_INVALIDARG_HR;
    }
    void* raw = nullptr;
    const HResult hr = host_->OpenFile(name.c_str(), scarlett::kIidIDStorageFile, &raw);
    if (audio_trace_enabled()) {
        std::string utf8;
        for (char16_t c : name) {
            utf8.push_back(c < 0x80 ? static_cast<char>(c) : '?');
        }
        diag("audio-trace: XCRDAPI OpenFile '" + utf8 + "' -> " + hr_text(hr));
    }
    if (gdk::failed(hr)) {
        return hr;
    }
    com::Ref<DStorageFile> file =
        com::create_object<DStorageFile>(com::implements(kIFile), static_cast<Pg6IDStorageFile*>(raw), std::move(name));
    if (!file) {
        return com::E_OUTOFMEMORY_HR;
    }
    ppv.write(file.detach(kIFile));
    return kOk;
}

HResult DStorageFactory::CreateStatusArray(uint32_t capacity, GuestPtr<char> name, const Guid& riid, OutPtr ppv) {
    (void)name;
    if (ppv.is_null() || !ppv.write(0)) {
        return com::E_POINTER_HR;
    }
    if (!iid_is(riid, kIidDStorageStatusArray)) {
        return com::E_NOINTERFACE_HR;
    }
    if (capacity == 0 || capacity > (1u << 20)) {
        return com::E_INVALIDARG_HR;
    }
    com::Ref<DStorageStatusArray> array = com::create_object<DStorageStatusArray>(com::implements(kIStatusArray), capacity);
    if (!array) {
        return com::E_OUTOFMEMORY_HR;
    }
    ppv.write(array.detach(kIStatusArray));
    return kOk;
}

HResult DStorageFactory::SetStagingBufferSize(uint32_t size) {
    if (size == 0) {
        return com::E_INVALIDARG_HR;
    }
    counters().staging_size.store(size, std::memory_order_relaxed);
    host_->SetStagingBufferSize(size);  // informational for the host objects; range-checked there
    return kOk;
}

HResult DStorageFactory::CreateQueue(GuestPtr<DStorageQueueDesc> desc_ptr, const Guid& riid, OutPtr ppv) {
    if (ppv.is_null() || !ppv.write(0)) {
        return com::E_POINTER_HR;
    }
    if (!iid_is(riid, kIidDStorageQueue)) {
        return com::E_NOINTERFACE_HR;
    }
    DStorageQueueDesc desc{};
    if (!desc_ptr.read(desc) || desc.capacity == 0 || desc.source_type > 1) {
        return com::E_INVALIDARG_HR;
    }
    std::string name;
    read_guest_string<char>(desc.name, 255, &name);
    com::Ref<DStorageQueue> queue = com::create_object<DStorageQueue>(com::implements(kIQueue), desc, std::move(name));
    if (!queue) {
        return com::E_OUTOFMEMORY_HR;
    }
    ppv.write(queue.detach(kIQueue));
    return kOk;
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------


struct ModuleState {
    std::mutex mutex;
    com::Ref<DStorageFactory> factory;
};
ModuleState& module_state() {
    static ModuleState s;
    return s;
}

HResult dstorage_get_factory(const Guid& riid, OutPtr ppv) {
    if (ppv.is_null() || !ppv.write(0)) {
        return com::E_POINTER_HR;
    }
    if (!iid_is(riid, kIidDStorageFactory)) {
        diag("XCRDAPI: DStorageGetFactory for unknown IID " + com::format_guid(riid));
        return com::E_NOINTERFACE_HR;
    }
    ModuleState& st = module_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.factory) {
        Pg6IDStorageFactory* host = acquire_host_factory();
        if (host == nullptr) {
            return com::E_FAIL_HR;
        }
        st.factory = com::create_object<DStorageFactory>(com::implements(kIFactory), host);
        if (!st.factory) {
            return com::E_OUTOFMEMORY_HR;
        }
    }
    com::Ref<DStorageFactory> ref = st.factory;  // the guest's reference
    ppv.write(ref.detach(kIFactory));
    return kOk;
}

struct GuestExport {
    const char* module;
    const char* name;
    uint32_t ordinal;
    playgta6::guest::HostThunkFn thunk;
};

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

InflateStatus inflate_stream(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap, size_t* out_len) {
    thread_local InflateWorkspace ws;
    return inflate_stream_with_workspace(ws, src, src_len, dst, dst_cap, out_len);
}

DStorageStats dstorage_stats() {
    const Counters& c = counters();
    DStorageStats s;
    s.requests_submitted = c.requests_submitted.load();
    s.requests_completed = c.requests_completed.load();
    s.requests_failed = c.requests_failed.load();
    s.requests_cancelled = c.requests_cancelled.load();
    s.bytes_delivered = c.bytes_delivered.load();
    s.file_reads = c.file_reads.load();
    s.coalesced_requests = c.coalesced_requests.load();
    s.decompressed_requests = c.decompressed_requests.load();
    s.submits = c.submits.load();
    s.live_queues = c.live_queues.load();
    s.physical_page_requests = c.physical_page_requests.load();
    s.bcpack_requests = c.bcpack_requests.load();
    s.bcpack_decoded = c.bcpack_decoded.load();
    s.bcpack_placeholder = c.bcpack_placeholder.load();
    return s;
}

std::string dstorage_debug_state() {
    const int64_t now = trace_now_ms();
    const int64_t oldest = g_active_batches.oldest_start_ms();
    const int64_t busy_ms = oldest > 0 ? std::max<int64_t>(0, now - oldest) : 0;
    std::string o = "worker " + (oldest == 0 ? std::string("idle") : "busy " + std::to_string(busy_ms) + " ms") +
                    " after " + std::to_string(g_worker_batches.load(std::memory_order_relaxed)) + " batches";
    std::unique_lock<std::mutex> lock(registry().mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
        return o + "; registry busy";
    }
    for (DStorageQueue* q : registry().queues) {
        const std::string st = q->debug_state();
        if (st.find(" pending 0 submitted 0 in flight 0 ") == std::string::npos) {
            o += "; queue " + st;
        }
    }
    for (DStorageStatusArray* a : registry().arrays) {
        uint32_t index = 0;
        int64_t age = -1;
        const uint32_t n = a->pending_entries(now, &index, &age);
        if (n != 0) {
            o += "; status array " + hex64(reinterpret_cast<uintptr_t>(a)) + ": " + std::to_string(n) +
                 " pending, oldest index " + std::to_string(index) + " for " + std::to_string(age) + " ms";
        }
    }
    return o;
}

void set_dstorage_fence_signal_hook(DStorageFenceSignalHook hook) {
    g_fence_signal_hook.store(hook, std::memory_order_release);
}

void set_dstorage_worker_threads(uint32_t count) {
    counters().worker_threads.store(std::clamp<uint32_t>(count, 1u, kDefaultDStorageMaxWorkers),
                                    std::memory_order_relaxed);
}

void set_dstorage_burst_worker_threads(uint32_t max_total_workers, uint32_t runtime_thread_ceiling) {
    counters().burst_worker_limit.store(std::min<uint32_t>(max_total_workers, kDefaultDStorageMaxWorkers),
                                        std::memory_order_relaxed);
    counters().burst_runtime_thread_ceiling.store(runtime_thread_ceiling, std::memory_order_relaxed);
}

void set_dstorage_read_batch_depth(uint32_t depth) {
    counters().read_batch_depth.store(std::clamp<uint32_t>(depth, 1u, kMaxReadBatchDepth),
                                      std::memory_order_relaxed);
}

void set_dstorage_batch_limits(size_t max_requests, uint64_t max_source_bytes) {
    counters().max_batch_requests.store(max_requests != 0u ? max_requests : kDefaultMaxBatchRequests,
                                        std::memory_order_relaxed);
    counters().max_batch_requests_explicit.store(max_requests != 0u, std::memory_order_relaxed);
    counters().max_batch_source_bytes.store(
        max_source_bytes != 0u ? max_source_bytes : kDefaultMaxBatchSourceBytes, std::memory_order_relaxed);
    counters().max_batch_source_bytes_explicit.store(max_source_bytes != 0u, std::memory_order_relaxed);
}

void dstorage_parallel_for_tests(size_t count, void (*fn)(size_t index)) {
    HostReader reader;
    scheduler().run_parallel(count, reader, /*is_leaf=*/false, [fn](size_t index, HostReader&) { fn(index); });
}

uint32_t dstorage_active_worker_count() {
    return scheduler().active_worker_count();
}

void set_dstorage_idle_retire_timeout_ms_for_tests(uint32_t timeout_ms) {
    scheduler().set_idle_retire_timeout_ms(timeout_ms);
}

void set_dstorage_coalescing(uint64_t max_gap, uint64_t max_span) {
    counters().max_gap.store(max_gap, std::memory_order_relaxed);
    counters().max_gap_explicit.store(true, std::memory_order_relaxed);
    counters().max_span.store(max_span, std::memory_order_relaxed);
}

void register_xbox_scarlett_guest_exports() {
    static const GuestExport kExports[] = {
        {"XCRDAPI.dll", "DStorageGetFactory", 0, &pg6_gthunk_dstorage_get_factory},
        {"GameInput.dll", "GameInputCreate", 1, &pg6_gthunk_game_input_create},
        {"xg_xs.dll", "XGCreateTextureComputer", 0, &pg6_gthunk_xg_create_texture_computer},
        {"xg_xs.dll", "XGSuggestSwizzleMode", 0, &pg6_gthunk_xg_suggest_swizzle_mode},
        {"AcpHal.dll", "AcpHalCreate", 0, &pg6_gthunk_acp_hal_create},
        {"chad.dll", "XDspActivate", 0, &pg6_gthunk_xdsp_activate},
        {"chad.dll", "XDspConnectWithMaximumStreamLimit", 0, &pg6_gthunk_xdsp_connect_with_maximum_stream_limit},
        {"chad.dll", "XDspDeactivate", 0, &pg6_gthunk_xdsp_deactivate},
        {"chad.dll", "XDspDisconnect", 0, &pg6_gthunk_xdsp_disconnect},
        {"chad.dll", "XDspSubmitCommand", 0, &pg6_gthunk_xdsp_submit_command},
        {"xapu.dll", "XApuConnect", 0, &pg6_gthunk_xapu_connect},
        {"xapu.dll", "XApuDequeueResult", 0, &pg6_gthunk_xapu_dequeue_result},
        {"xapu.dll", "XApuDisconnect", 0, &pg6_gthunk_xapu_disconnect},
        {"xapu.dll", "XApuEnqueueCommand", 0, &pg6_gthunk_xapu_enqueue_command},
        {"xapu.dll", "XApuGetResultCount", 0, &pg6_gthunk_xapu_get_result_count},
        {"combase.dll", "CoCreateInstance", 0, &pg6_gthunk_co_create_instance},
    };
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    for (const GuestExport& e : kExports) {
        const uint64_t proc = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(e.thunk));
        if (playgta6::guest::guest_callable_for_proc(proc) == 0) {
            playgta6::guest::register_host_callable(e.thunk, e.name, proc);
        }
        win32::register_export(e.module, e.name, e.ordinal, proc);
    }
}

void reset_xbox_scarlett_guest() {
    scheduler().shutdown();
    scheduler().set_idle_retire_timeout_ms(0u);
    g_active_batches.reset();
    detail::reset_input_guest();
    reset_audio_endpoint();
    {
        ModuleState& st = module_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        st.factory.reset();
    }
    Counters& c = counters();
    c.requests_submitted = 0;
    c.requests_completed = 0;
    c.requests_failed = 0;
    c.requests_cancelled = 0;
    c.bytes_delivered = 0;
    c.file_reads = 0;
    c.coalesced_requests = 0;
    c.decompressed_requests = 0;
    c.submits = 0;
    c.physical_page_requests = 0;
    c.bcpack_requests = 0;
    c.bcpack_decoded = 0;
    c.bcpack_placeholder = 0;
    c.worker_threads = 1;
    c.burst_worker_limit = kDefaultBurstWorkerLimit;
    c.read_batch_depth = kDefaultReadBatchDepth;
    c.burst_runtime_thread_ceiling = kDefaultBurstRuntimeThreadCeiling;
    c.max_batch_requests = kDefaultMaxBatchRequests;
    c.max_batch_requests_explicit = false;
    c.max_batch_source_bytes = kDefaultMaxBatchSourceBytes;
    c.max_batch_source_bytes_explicit = false;
    c.max_gap = kDefaultMaxGapBytes;
    c.max_gap_explicit = false;
    c.max_span = 4 * 1024 * 1024;
    c.staging_size = 32 * 1024 * 1024;
    OnceFlags& f = once();
    f.bad_options = false;
    f.bcpack = false;
    f.bad_pages = false;
    f.bad_request = false;
    f.read_failed = false;
    f.inflate_failed = false;
    f.bcpack_failed = false;
    f.bad_signal = false;
    f.closed_queue = false;
    g_fence_signal_hook.store(nullptr, std::memory_order_release);
}

}  // namespace playgta6::os::scarlett::guest_api

extern "C" {

void pg6_gthunk_dstorage_get_factory(void* state) {
    playgta6::guest::com::function_thunk<&playgta6::os::scarlett::guest_api::dstorage_get_factory>()(state);
}

}  // extern "C"
