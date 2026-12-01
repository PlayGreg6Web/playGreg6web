// playgta6_host_alloc: registers mimalloc's numbers and forced-reclamation hook with the boot report's
// host memory attribution (os/host_memory.h). Linked into the native harness only, next to the replaced
// operator new / delete.
#include "os/host_memory.h"

#ifndef __EMSCRIPTEN__
#include <mimalloc.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "os/host_alloc_purge.h"
#include "os/host_alloc_tags.h"

namespace {

// mi_stats_print_out hands the text over in pieces; collected in a fixed buffer (no allocation from inside
// the allocator's own printing).
struct TextBuf {
    char data[16384];
    size_t len = 0;
};

void collect(const char* msg, void* arg) {
    auto* t = static_cast<TextBuf*>(arg);
    if (msg == nullptr) return;
    const size_t n = std::strlen(msg);
    const size_t room = sizeof(t->data) - 1 - t->len;
    const size_t take = n < room ? n : room;
    std::memcpy(t->data + t->len, msg, take);
    t->len += take;
    t->data[t->len] = '\0';
}

// Copies the line of `text` that starts (after blanks) with `key` into `dst`: printable ASCII only, so the
// ANSI colour escapes mimalloc may emit do not land in the JSON.
void copy_line(const char* text, const char* key, char* dst, size_t cap) {
    dst[0] = '\0';
    const size_t klen = std::strlen(key);
    for (const char* line = text; *line != '\0';) {
        const char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        const char* end = std::strchr(line, '\n');
        if (std::strncmp(p, key, klen) == 0) {
            size_t o = 0;
            bool in_escape = false;
            for (const char* c = p; c != end && *c != '\0' && o + 1 < cap; ++c) {
                if (*c == '\x1b') {
                    in_escape = true;
                } else if (in_escape) {
                    if (*c == 'm') in_escape = false;
                } else if (static_cast<unsigned char>(*c) >= 0x20 && static_cast<unsigned char>(*c) < 0x7f &&
                           *c != '"' && *c != '\\') {
                    dst[o++] = *c;
                }
            }
            dst[o] = '\0';
            return;
        }
        if (end == nullptr) return;
        line = end + 1;
    }
}

constexpr long kNormalPurgeDelayMs = 10;

void apply_purge_delay(long ms) { mi_option_set(mi_option_purge_delay, ms); }

// PG6_MI_PURGE=burst|always (default off): see os/host_alloc_purge.h. Function-local so it exists before the
// first compile and is never destroyed under a late callback.
playgta6::os::PurgeDelayGovernor& purge_governor() {
    static playgta6::os::PurgeDelayGovernor* g = new (mi_malloc(sizeof(playgta6::os::PurgeDelayGovernor)))
        playgta6::os::PurgeDelayGovernor(playgta6::os::parse_purge_mode(std::getenv("PG6_MI_PURGE")),
                                         mi_option_get(mi_option_purge_delay) > 0 ? mi_option_get(mi_option_purge_delay)
                                                                                  : kNormalPurgeDelayMs,
                                         &apply_purge_delay);
    return *g;
}

void purge_event(int event) {
    playgta6::os::PurgeDelayGovernor& g = purge_governor();
    if (event == 0) g.enter();
    else if (event == 1) g.leave();
    else g.reset();
}

bool provider(playgta6::os::HostAllocStats* out, bool /*with_text*/) {
    // mi_process_info's commit is the process-wide private commit on Windows, so the heap's own numbers come
    // from the stats text (a few KiB of formatting per call).
    static TextBuf text;  // one sampling thread at a time (os/host_memory.cpp)
    text.len = 0;
    text.data[0] = '\0';
    mi_stats_print_out(&collect, &text);
    copy_line(text.data, "reserved:", out->reserved_line, sizeof(out->reserved_line));
    copy_line(text.data, "committed:", out->committed_line, sizeof(out->committed_line));
    uint64_t total = 0;
    const bool r = playgta6::os::parse_mi_stat_line(out->reserved_line, &out->peak_reserved, &total, &out->reserved);
    const bool c = playgta6::os::parse_mi_stat_line(out->committed_line, &out->peak_committed, &total, &out->committed);
    out->valid = r && c;
    if (const playgta6::os::HostAllocTracker* t = playgta6::os::g_host_alloc_tracker.load(std::memory_order_acquire)) {
        out->live_estimate = t->total_live();
    }
    const playgta6::os::PurgeDelayGovernor& g = purge_governor();
    out->purge_mode = playgta6::os::purge_mode_name(g.mode());
    out->purge_transitions = g.transitions();
    return out->valid;
}

void collect_provider(bool force) {
    mi_collect(force);
}

// "module.exe+0xrva" of a return address (the offline symbolizer, tools/minidump_stack.py's dbghelp wrapper,
// resolves it against the harness PDB; nothing is loaded here).
std::string describe_address(uintptr_t addr) {
    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(addr), &mod) ||
        mod == nullptr) {
        return "?";
    }
    char path[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(mod, path, MAX_PATH);
    const char* base = path;
    for (const char* c = path; c < path + n; ++c) {
        if (*c == '\\' || *c == '/') base = c + 1;
    }
    std::string name;
    for (const char* c = base; *c != '\0'; ++c) {
        if (*c != '"' && *c != '\\' && static_cast<unsigned char>(*c) >= 0x20 && static_cast<unsigned char>(*c) < 0x7f) name += *c;
    }
    char off[24];
    std::snprintf(off, sizeof(off), "+0x%llx", static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(mod)));
    return name + off;
}

void* zeroed_alloc(size_t bytes, size_t align) { return mi_zalloc_aligned(bytes, align); }

// PG6_HOST_ALLOC_TAGS=0 turns the attribution off; PG6_HOST_ALLOC_TAG_INTERVAL_KB sets the sampling gap.
void enable_tags() {
    const char* off = std::getenv("PG6_HOST_ALLOC_TAGS");
    if (off != nullptr && off[0] == '0') return;
    uint64_t interval = uint64_t{128} << 10;
    if (const char* kb = std::getenv("PG6_HOST_ALLOC_TAG_INTERVAL_KB")) {
        const unsigned long long v = std::strtoull(kb, nullptr, 10);
        if (v != 0) interval = v << 10;
    }
    void* mem = mi_zalloc_aligned(sizeof(playgta6::os::HostAllocTracker), 64);
    if (mem == nullptr) return;
    auto* t = new (mem) playgta6::os::HostAllocTracker();
    // 2^17 buckets x 4 entries (8 MiB): ~100k live samples of a 12 GiB heap at 128 KiB; a 2^22-bit (512 KiB)
    // filter keeps a free's check in the cache.
    if (!t->init(interval, 17, 22, &zeroed_alloc)) return;
    playgta6::os::g_host_alloc_tracker.store(t, std::memory_order_release);
}

std::string tags_provider(uint64_t mi_committed) {
    const playgta6::os::HostAllocTracker* t = playgta6::os::g_host_alloc_tracker.load(std::memory_order_acquire);
    if (t == nullptr) return std::string();
    return playgta6::os::host_alloc_tags_json(*t, mi_committed, &describe_address);
}

[[maybe_unused]] const bool registered = [] {
    // Return freed shader/Tint/DXC compile segments promptly to Windows instead of holding multi-GiB
    // private commit in mimalloc arenas: keep the 10 ms purge delay, decommit on purge, purge
    // abandoned arena segments immediately on thread exit, and drop the 10x arena purge multiplier.
    // mi_option_set_default still respects explicit MIMALLOC_* environment overrides.
    mi_option_set_default(mi_option_purge_delay, 10);
    mi_option_set_default(mi_option_purge_decommits, 1);
    mi_option_set_default(mi_option_abandoned_page_purge, 1);
    mi_option_set_default(mi_option_arena_purge_mult, 1);
    enable_tags();
    purge_governor().start();
    if (purge_governor().mode() == playgta6::os::PurgeMode::kBurst) {
        playgta6::os::set_host_alloc_purge_provider(&purge_event);
    }
    playgta6::os::set_host_alloc_stats_provider(&provider);
    playgta6::os::set_host_alloc_collect_provider(&collect_provider);
    playgta6::os::set_host_alloc_tags_provider(&tags_provider);
    return true;
}();

}  // namespace
#endif
