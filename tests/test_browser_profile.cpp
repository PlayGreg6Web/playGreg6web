// `--browser-profile` table and override rules (guest/browser_profile.h, #2419).
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "guest/browser_profile.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

namespace bp = playgta6::guest::browser_profile;

const bp::Knob& knob(const char* key) {
    for (const bp::Knob& k : bp::kKnobs)
        if (std::strcmp(k.key, key) == 0) return k;
    std::fprintf(stderr, "no knob %s\n", key);
    std::abort();
}

void test_table_is_well_formed() {
    std::set<std::string> keys, flags, envs;
    for (const bp::Knob& k : bp::kKnobs) {
        CHECK(k.key != nullptr && *k.key);
        CHECK(k.flag != nullptr || k.env != nullptr);  // something to set
        CHECK(k.ceiling != nullptr && *k.ceiling);     // every row names the ceiling it serves
        CHECK(k.value >= 0);
        CHECK(keys.insert(k.key).second);
        if (k.flag) {
            CHECK(std::strncmp(k.flag, "--", 2) == 0);
            CHECK(flags.insert(k.flag).second);
        }
        if (k.env) CHECK(envs.insert(k.env).second);
    }
    CHECK(!keys.empty());
}

void test_cap_never_raises() {
    const bp::Knob& k = knob("dstorage_workers");  // Cap 4
    CHECK(k.mode == bp::Mode::Cap && k.value == 4);
    bp::Resolution r = bp::resolve(k, 1, false);  // native default 1: already fits
    CHECK(r.effective == 1 && r.source == bp::Source::AlreadyFits);
    r = bp::resolve(k, 4, false);
    CHECK(r.effective == 4 && r.source == bp::Source::AlreadyFits);
    r = bp::resolve(k, 16, false);  // above the browser clamp: lowered
    CHECK(r.before == 16 && r.effective == 4 && r.source == bp::Source::Profile);
}

void test_set_pins_value() {
    const bp::Knob& k = knob("submit_max_passes");
    CHECK(k.mode == bp::Mode::Set);
    bp::Resolution r = bp::resolve(k, 0, false);  // counts off natively: the profile turns them on
    CHECK(r.before == 0 && r.effective == k.value && r.source == bp::Source::Profile);
    r = bp::resolve(k, 4096, false);
    CHECK(r.effective == k.value && r.source == bp::Source::Profile);
    r = bp::resolve(k, k.value, false);  // already equal: still pinned by the profile
    CHECK(r.effective == k.value && r.source == bp::Source::Profile);
}

void test_explicit_wins() {
    for (const bp::Knob& k : bp::kKnobs) {
        for (const int64_t cur : {int64_t{0}, int64_t{1}, k.value, k.value + 1, int64_t{100000}}) {
            const bp::Resolution r = bp::resolve(k, cur, true);
            CHECK(r.effective == cur);
            CHECK(r.before == cur);
            CHECK(r.source == bp::Source::Explicit);
        }
    }
    // An explicit "0" on a Set knob (counts off) survives the profile.
    CHECK(bp::resolve(knob("submit_max_indirect"), 0, true).effective == 0);
    // An explicit value above a cap survives it too: the user asked for it.
    CHECK(bp::resolve(knob("shader_workers"), 8, true).effective == 8);
}

void test_env_truthy() {
    CHECK(!bp::env_truthy(nullptr));
    CHECK(!bp::env_truthy(""));
    CHECK(!bp::env_truthy("0"));
    CHECK(!bp::env_truthy("off"));
    CHECK(bp::env_truthy("1"));
    CHECK(bp::env_truthy("true"));
    CHECK(bp::env_truthy("yes"));
    CHECK(bp::env_truthy("on"));
}

void test_report_json() {
    const std::string off = bp::report_json(false, "", nullptr, 0);
    CHECK(off == "{\"enabled\": false, \"from\": \"\", \"knobs\": []}");

    bp::Applied a[2];
    a[0].knob = &knob("dstorage_workers");
    a[0].res = bp::resolve(*a[0].knob, 16, false);
    a[1].knob = &knob("shader_workers");
    a[1].res = bp::resolve(*a[1].knob, 8, true);
    const std::string on = bp::report_json(true, "flag", a, 2);
    CHECK(on.find("\"enabled\": true") != std::string::npos);
    CHECK(on.find("\"from\": \"flag\"") != std::string::npos);
    CHECK(on.find("{\"key\": \"dstorage_workers\", \"flag\": \"--dstorage-workers\", \"env\": null, \"mode\": \"cap\", "
                  "\"browser_value\": 4, \"before\": 16, \"effective\": 4, \"source\": \"profile\"") != std::string::npos);
    CHECK(on.find("\"key\": \"shader_workers\", \"flag\": null, \"env\": \"PG6_SHADER_WORKERS\"") != std::string::npos);
    CHECK(on.find("\"before\": 8, \"effective\": 8, \"source\": \"explicit\"") != std::string::npos);
    CHECK(on.back() == '}');
}

}  // namespace

int main() {
    test_table_is_well_formed();
    test_cap_never_raises();
    test_set_pins_value();
    test_explicit_wins();
    test_env_truthy();
    test_report_json();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_browser_profile: ok\n");
    return 0;
}
