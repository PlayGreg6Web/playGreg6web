// playgta6_host_alloc: registers mimalloc's numbers and forced-reclamation hook with the boot report's
// host memory attribution (os/host_memory.h). Linked into the native harness only, next to the replaced
// operator new / delete.
#include "os/host_memory.h"

#ifndef __EMSCRIPTEN__
#include <mimalloc.h>

#include <cstring>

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
    return out->valid;
}

void collect_provider(bool force) {
    mi_collect(force);
}

[[maybe_unused]] const bool registered = [] {
    playgta6::os::set_host_alloc_stats_provider(&provider);
    playgta6::os::set_host_alloc_collect_provider(&collect_provider);
    return true;
}();

}  // namespace
#endif
