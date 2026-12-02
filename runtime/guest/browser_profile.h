#pragma once

// `--browser-profile` / PG6_BROWSER_PROFILE=1 (#2419, #663): one switch that sets every EXISTING native knob that
// serves a Chrome Wasm64 ceiling (guest/browser_parity_limit.h) to its browser-fitting value, so measurements stop
// depending on which subset of knobs a run happened to set. Off by default.
//
// The whole policy is the table `kKnobs` below: one row per knob, the value the profile gives it and the ceiling it
// serves. The profile never beats an explicit setting: a flag or env var the user passed keeps its value and the
// boot report says so (`browser_profile.knobs[].source`).
//
// Registering a knob a later PR adds: append ONE row to `kKnobs` (flag and/or env, mode, value, ceiling), then add
// its `case` to `apply_browser_profile` in guest/boot_main.cpp (read the setting before the profile, write the
// resolved value back). A row without a `case` is reported with source "unwired", so the report never lies about a
// knob the harness does not apply. Rows for knobs that are not on main yet do not exist: no row = no-op.
//
// Pure logic (no platform calls, no exceptions), unit-tested in tests/test_browser_profile.cpp.

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace playgta6::guest::browser_profile {

enum class Mode : uint8_t {
    Set,  // pin the knob to `value`, whatever its native value is
    Cap,  // lower the knob to `value` only when its native value is higher; never raise it
};

struct Knob {
    const char* key;      // report key
    const char* flag;     // harness option ("--x"), nullptr when the knob is env-only
    const char* env;      // environment variable, nullptr when the knob is flag-only
    Mode mode;
    int64_t value;        // the browser-fitting value
    const char* ceiling;  // the browser ceiling this serves (NATIVE_PERF_NOTES.md section 10)
};

// One row per knob on main that serves a browser ceiling. Values with a source are measured or decided; values
// marked "profile choice" have no measured number yet and are the place to tune after an A/B.
inline constexpr Knob kKnobs[] = {
    // DirectStorage worker threads: browser clamp 4, native up to 16 (section 10, ceiling row 1; #2650). Native
    // default is 1, so this only bites when someone passes more than the browser can run.
    {"dstorage_workers", "--dstorage-workers", nullptr, Mode::Cap, 4,
     "threads > 64 (em-pthread workers); DirectStorage worker stall > 30 s"},
    // Shader workers materialize pack shaders (a ~3 MB WGSL parse each): native default is hw/4 in 1..4. Every
    // worker is a thread and holds a parse in flight. 2: a cold-cache A/B found 4 reaches 3D ~30 % sooner but costs 1-3
    // threads against a 62 / 64 margin (NATIVE_PERF_NOTES.md section 10), so it stays 2 until that margin is freed.
    {"shader_workers", nullptr, "PG6_SHADER_WORKERS", Mode::Cap, 2,
     "threads > 64; host private > 12 GiB (compile side of the 21 GiB peak)"},
    // Background pipeline-replay builders each hold a Dawn compile (DXC + driver), the cold-boot memory burst
    // (#663, #2629). Native default is 0 (record only), so this only bites when replay is asked for. 2 matches the
    // <= 16 GiB RAM compile cap of #2629. Profile choice.
    {"pipeline_replay_threads", "--pipeline-replay-threads", nullptr, Mode::Cap, 2,
     "threads > 64; compiles in flight (guard warn > 8); host private > 12 GiB"},
    // Submit size caps (#2639): bound the largest submit so a GPU watchdog / device loss is not the only limit on
    // it. Pinned at the native defaults on purpose: the profile's effective values stay fixed if the native default
    // is ever retuned, which is what keeps profile runs comparable. They are not a claim that 512 / 256 are final.
    {"submit_max_passes", "--submit-max-passes", nullptr, Mode::Set, 512,
     "device loss / watchdog on over-long submits (#663); keeps runs comparable"},
    {"submit_max_indirect", "--submit-max-indirect", nullptr, Mode::Set, 256,
     "device loss / watchdog on over-long submits (#663); keeps runs comparable"},
    // Compile concurrency cap (#2629): shader jobs, the title's async pipelines, replay builders and synchronous
    // creations share one gate. Native default is 4 / 6 / 8 by physical RAM (never above the browser budget 8; 0 =
    // not bounded). 4 is the <= 16 GiB tier: every compile in flight is a thread (Dawn's async compile worker or a
    // shader worker) and a DXC + driver memory burst, so the 4 count toward the 64-thread budget and the 12 GiB
    // private ceiling (the cold-cache boot burst was ~9 GiB). Profile choice, below the guard's warn level of 8.
    {"compile_concurrency", "--compile-concurrency", "PG6_COMPILE_CONCURRENCY", Mode::Cap, 4,
     "compiles in flight (guard warn > 8); threads > 64 (4 compile threads count); host private > 12 GiB (cold-cache burst)"},
    // Dawn slack trim (#2659): hands Dawn's unused pooled heaps back to the OS when the allocator holds >= 512 MiB
    // more than its objects use. Native default is on; the row pins it on so a future default change cannot silently
    // turn it off in profile runs. 1 = on, 0 = off.
    {"dawn_trim", "--dawn-trim", nullptr, Mode::Set, 1,
     "GPU local > 3 GiB (Dawn allocator slack, 1.5 GiB at the 7.9 GiB peak); host private > 12 GiB"},
    // Shared storage-alias copies (#2660): read-only bindings of one buffer in a dispatch share one scratch copy
    // instead of one each. Lossless: the WARP correctness suite is byte-exact against the CPU model and against the
    // option off. Native default is on (#2419); the row pins it on. The alias scratch pool is 866 MiB of the 7.9 GiB GPU local
    // peak and the copies are GPU time. 1 = on.
    {"alias_share", nullptr, "PG6_ALIAS_SHARE", Mode::Set, 1,
     "GPU local > 3 GiB (alias scratch pool, 866 MiB at the peak); frame time"},
};
inline constexpr size_t kKnobCount = sizeof(kKnobs) / sizeof(kKnobs[0]);

enum class Source : uint8_t {
    Profile,      // the profile changed the setting
    Explicit,     // the user set it (flag or env): the profile left it alone
    AlreadyFits,  // Cap row, native value already at or below the cap
    Unwired,      // a row without a case in apply_browser_profile
};

inline const char* source_name(Source s) {
    switch (s) {
        case Source::Profile: return "profile";
        case Source::Explicit: return "explicit";
        case Source::AlreadyFits: return "native_fits";
        case Source::Unwired: return "unwired";
    }
    return "unwired";
}

struct Resolution {
    int64_t before = 0;     // the setting without the profile
    int64_t effective = 0;  // what the run uses
    Source source = Source::Unwired;
};

// `current` is the setting without the profile (the flag as parsed, or the native default when no flag was given);
// `is_explicit` is true when the user passed the flag or set the env var.
inline Resolution resolve(const Knob& k, int64_t current, bool is_explicit) {
    Resolution r;
    r.before = current;
    r.effective = current;
    if (is_explicit) {
        r.source = Source::Explicit;
    } else if (k.mode == Mode::Cap && current <= k.value) {
        r.source = Source::AlreadyFits;
    } else {
        r.effective = k.value;
        r.source = Source::Profile;
    }
    return r;
}

// Switch state: --browser-profile or PG6_BROWSER_PROFILE set to a truthy value ("1", "true", "yes", "on").
inline bool env_truthy(const char* v) {
    if (v == nullptr) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "on") == 0;
}

struct Applied {
    const Knob* knob = nullptr;
    Resolution res;
};

// The report's `browser_profile` block. `from` is "flag", "env" or "" (off).
inline std::string report_json(bool enabled, const char* from, const Applied* applied, size_t n) {
    std::string o;
    o.reserve(1024);
    o.append("{\"enabled\": ");
    o.append(enabled ? "true" : "false");
    o.append(", \"from\": \"");
    o.append(from);
    o.append("\", \"knobs\": [");
    char buf[64];
    for (size_t i = 0; i < n; ++i) {
        const Applied& a = applied[i];
        if (i != 0) o.append(", ");
        o.append("{\"key\": \"");
        o.append(a.knob->key);
        o.append("\", \"flag\": ");
        if (a.knob->flag != nullptr) { o.push_back('"'); o.append(a.knob->flag); o.push_back('"'); } else { o.append("null"); }
        o.append(", \"env\": ");
        if (a.knob->env != nullptr) { o.push_back('"'); o.append(a.knob->env); o.push_back('"'); } else { o.append("null"); }
        o.append(", \"mode\": \"");
        o.append(a.knob->mode == Mode::Set ? "set" : "cap");
        o.append("\"");
        std::snprintf(buf, sizeof(buf), ", \"browser_value\": %" PRId64, a.knob->value);
        o.append(buf);
        std::snprintf(buf, sizeof(buf), ", \"before\": %" PRId64, a.res.before);
        o.append(buf);
        std::snprintf(buf, sizeof(buf), ", \"effective\": %" PRId64, a.res.effective);
        o.append(buf);
        o.append(", \"source\": \"");
        o.append(source_name(a.res.source));
        o.append("\", \"ceiling\": \"");
        o.append(a.knob->ceiling);
        o.append("\"}");
    }
    o.append("]}");
    return o;
}

}  // namespace playgta6::guest::browser_profile
