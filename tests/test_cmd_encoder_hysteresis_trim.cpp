#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/state_bridge_prune.h"
#include "os/host_memory.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_cmd_encoder_hysteresis_trim.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using playgta6::gpu::CommandEncoder;
namespace os = playgta6::os;
namespace prune = playgta6::gpu::bridge::prune;

constexpr size_t kKiB = 1024u;
constexpr size_t kMiB = 1024u * 1024u;

uint64_t cmd_encoder_owner_bytes() noexcept {
    return os::host_memory_owner_bytes(os::HostOwner::kCmdEncoders);
}

// 1. Fast path: encoders at or below kClearAutoTrimFloor (512 KiB) never shrink or reallocate on clear().
void test_fast_path_at_or_below_floor_never_shrinks() {
    CHECK(CommandEncoder::kClearAutoTrimFloor == 512u * kKiB);
    CHECK(CommandEncoder::kClearAutoTrimStreak == 8u);
    CHECK(prune::kListEncoderByteFloor == 64u * kKiB);

    const std::vector<uint8_t> small_payload(4u * kKiB, 0xAB);
    const uint64_t base_bytes = cmd_encoder_owner_bytes();

    {
        CommandEncoder enc;
        enc.reserve(CommandEncoder::kClearAutoTrimFloor);
        CHECK(enc.capacity() == CommandEncoder::kClearAutoTrimFloor);
        CHECK(cmd_encoder_owner_bytes() == base_bytes + CommandEncoder::kClearAutoTrimFloor);
        const uint8_t* const initial_ptr = enc.data();
        CHECK(initial_ptr != nullptr);

        for (int i = 0; i < 32; ++i) {
            enc.append_raw(small_payload.data(), small_payload.size());
            CHECK(enc.size() == small_payload.size());
            enc.clear();
            CHECK(enc.empty());
            CHECK(enc.capacity() == CommandEncoder::kClearAutoTrimFloor);
            CHECK(enc.data() == initial_ptr);
            CHECK(cmd_encoder_owner_bytes() == base_bytes + CommandEncoder::kClearAutoTrimFloor);
        }
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);
}

// 2. Load spike to 16 MiB: 7 low clears keep capacity (hysteresis), 8th shrinks to 512 KiB and updates HostOwner.
void test_hysteresis_shrink_after_spike_updates_owner_gauge() {
    const std::vector<uint8_t> low_payload(64u * kKiB, 0x3C);
    const uint64_t base_bytes = cmd_encoder_owner_bytes();

    {
        CommandEncoder enc;
        enc.reserve(16u * kMiB);
        CHECK(enc.capacity() == 16u * kMiB);
        CHECK(cmd_encoder_owner_bytes() == base_bytes + 16u * kMiB);
        const uint8_t* const spike_ptr = enc.data();

        // First 7 consecutive low clears (<= 64 KiB <= 16 MiB / 4) must NOT shrink yet.
        for (uint8_t i = 0; i + 1u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            enc.append_raw(low_payload.data(), low_payload.size());
            enc.clear();
            CHECK(enc.empty());
            CHECK(enc.capacity() == 16u * kMiB);
            CHECK(enc.data() == spike_ptr);
            CHECK(cmd_encoder_owner_bytes() == base_bytes + 16u * kMiB);
        }

        // 8th consecutive low clear shrinks cleanly to 512 KiB floor and updates kCmdEncoders gauge.
        enc.append_raw(low_payload.data(), low_payload.size());
        enc.clear();
        CHECK(enc.empty());
        CHECK(enc.capacity() == CommandEncoder::kClearAutoTrimFloor);
        CHECK(enc.data() != nullptr);
        CHECK(cmd_encoder_owner_bytes() == base_bytes + CommandEncoder::kClearAutoTrimFloor);

        // Subsequent steady low usage stays 100% zero-alloc on the 512 KiB buffer.
        const uint8_t* const steady_ptr = enc.data();
        for (int i = 0; i < 20; ++i) {
            enc.append_raw(low_payload.data(), low_payload.size());
            enc.clear();
            CHECK(enc.capacity() == CommandEncoder::kClearAutoTrimFloor);
            CHECK(enc.data() == steady_ptr);
        }
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);
}

// 3. Steady moderate usage (1 MiB on 16 MiB capacity) shrinks once to 2 MiB (2x recent peak), then zero-alloc forever.
void test_moderate_steady_usage_shrinks_once_then_zero_alloc() {
    const std::vector<uint8_t> one_mib(1u * kMiB, 0x5A);
    const std::vector<uint8_t> one_half_mib(1536u * kKiB, 0x7E);
    const uint64_t base_bytes = cmd_encoder_owner_bytes();

    {
        CommandEncoder enc;
        enc.reserve(16u * kMiB);
        CHECK(enc.capacity() == 16u * kMiB);
        const uint8_t* const spike_ptr = enc.data();

        for (uint8_t i = 0; i + 1u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            enc.append_raw(one_mib.data(), one_mib.size());
            enc.clear();
            CHECK(enc.capacity() == 16u * kMiB);
            CHECK(enc.data() == spike_ptr);
        }

        // 8th clear trims to 2x recent peak (2 MiB).
        enc.append_raw(one_mib.data(), one_mib.size());
        enc.clear();
        CHECK(enc.empty());
        CHECK(enc.capacity() == 2u * kMiB);
        CHECK(cmd_encoder_owner_bytes() == base_bytes + 2u * kMiB);

        // 30+ further 1 MiB frames must remain 100% allocation-free (1 MiB > 2 MiB / 4).
        const uint8_t* const steady_ptr = enc.data();
        for (int i = 0; i < 32; ++i) {
            enc.append_raw(one_mib.data(), one_mib.size());
            CHECK(enc.data() == steady_ptr);
            enc.clear();
            CHECK(enc.capacity() == 2u * kMiB);
            CHECK(enc.data() == steady_ptr);
        }
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);

    // Non-power-of-two recent peak (1.5 MiB on 16 MiB) rounds 2x peak (3 MiB) up to 4 MiB, then zero-alloc forever.
    {
        CommandEncoder enc;
        enc.reserve(16u * kMiB);
        for (uint8_t i = 0; i < CommandEncoder::kClearAutoTrimStreak; ++i) {
            // Mix tiny frames with one 1.5 MiB frame inside the window so recent peak tracks the max.
            if (i == 3u) {
                enc.append_raw(one_half_mib.data(), one_half_mib.size());
            } else {
                enc.append_raw(one_mib.data(), 16u * kKiB);
            }
            enc.clear();
        }
        CHECK(enc.capacity() == 4u * kMiB);
        const uint8_t* const steady_ptr = enc.data();
        for (int i = 0; i < 20; ++i) {
            enc.append_raw(one_half_mib.data(), one_half_mib.size());
            enc.clear();
            CHECK(enc.capacity() == 4u * kMiB);
            CHECK(enc.data() == steady_ptr);
        }
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);
}

// 4. Intermittent spike before streak reaches 8 resets the streak and never thrashes.
void test_intermittent_spike_resets_streak_without_thrash() {
    const std::vector<uint8_t> low_payload(64u * kKiB, 0x11);
    const std::vector<uint8_t> spike_payload(5u * kMiB, 0x22);  // > 16 MiB / 4
    const uint64_t base_bytes = cmd_encoder_owner_bytes();

    {
        CommandEncoder enc;
        enc.reserve(16u * kMiB);
        CHECK(enc.capacity() == 16u * kMiB);
        const uint8_t* const initial_ptr = enc.data();

        // Repeat (7 low clears + 1 spike) three times: must never trim or reallocate.
        for (int cycle = 0; cycle < 3; ++cycle) {
            for (uint8_t i = 0; i + 1u < CommandEncoder::kClearAutoTrimStreak; ++i) {
                enc.append_raw(low_payload.data(), low_payload.size());
                enc.clear();
                CHECK(enc.capacity() == 16u * kMiB);
                CHECK(enc.data() == initial_ptr);
            }
            enc.append_raw(spike_payload.data(), spike_payload.size());
            enc.clear();
            CHECK(enc.capacity() == 16u * kMiB);
            CHECK(enc.data() == initial_ptr);
        }

        // After the last spike reset, 8 full consecutive low clears finally shrink to 512 KiB.
        for (uint8_t i = 0; i + 1u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            enc.append_raw(low_payload.data(), low_payload.size());
            enc.clear();
            CHECK(enc.capacity() == 16u * kMiB);
            CHECK(enc.data() == initial_ptr);
        }
        enc.append_raw(low_payload.data(), low_payload.size());
        enc.clear();
        CHECK(enc.capacity() == CommandEncoder::kClearAutoTrimFloor);
        CHECK(cmd_encoder_owner_bytes() == base_bytes + CommandEncoder::kClearAutoTrimFloor);
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);
}

// 5. Move/copy/clear_and_trim reset hysteresis state cleanly and honor explicit clear_and_trim floors.
void test_move_copy_and_explicit_clear_and_trim_floor() {
    const std::vector<uint8_t> low_payload(32u * kKiB, 0x99);
    const uint64_t base_bytes = cmd_encoder_owner_bytes();

    {
        CommandEncoder a;
        a.reserve(16u * kMiB);
        for (uint8_t i = 0; i + 1u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            a.append_raw(low_payload.data(), low_payload.size());
            a.clear();
        }
        CHECK(a.capacity() == 16u * kMiB);

        // Move-constructing transfers buffer but resets streak, so 1st low clear must NOT shrink yet.
        CommandEncoder b(std::move(a));
        CHECK(a.capacity() == 0u);
        CHECK(b.capacity() == 16u * kMiB);
        b.append_raw(low_payload.data(), low_payload.size());
        b.clear();
        CHECK(b.capacity() == 16u * kMiB);

        // Move-assigning also resets streak.
        for (uint8_t i = 0; i + 2u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            b.append_raw(low_payload.data(), low_payload.size());
            b.clear();
        }
        CommandEncoder c;
        c = std::move(b);
        CHECK(c.capacity() == 16u * kMiB);
        c.append_raw(low_payload.data(), low_payload.size());
        c.clear();
        CHECK(c.capacity() == 16u * kMiB);

        // Copy-assigning resets streak on destination.
        for (uint8_t i = 0; i + 2u < CommandEncoder::kClearAutoTrimStreak; ++i) {
            c.append_raw(low_payload.data(), low_payload.size());
            c.clear();
        }
        CommandEncoder empty_src;
        c = empty_src;
        CHECK(c.capacity() == 16u * kMiB);
        c.append_raw(low_payload.data(), low_payload.size());
        c.clear();
        CHECK(c.capacity() == 16u * kMiB);

        // Explicit clear_and_trim(1 MiB) honors its 1 MiB floor even across 16 low clears.
        c.reset_and_shrink(1u * kMiB);
        CHECK(c.capacity() == 1u * kMiB);
        const uint8_t* const floor_ptr = c.data();
        for (int i = 0; i < 16; ++i) {
            c.append_raw(low_payload.data(), low_payload.size());
            c.clear_and_trim(1u * kMiB);
            CHECK(c.capacity() == 1u * kMiB);
            CHECK(c.data() == floor_ptr);
        }
    }
    CHECK(cmd_encoder_owner_bytes() == base_bytes);
}

}  // namespace

int main() {
    test_fast_path_at_or_below_floor_never_shrinks();
    test_hysteresis_shrink_after_spike_updates_owner_gauge();
    test_moderate_steady_usage_shrinks_once_then_zero_alloc();
    test_intermittent_spike_resets_streak_without_thrash();
    test_move_copy_and_explicit_clear_and_trim_floor();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_cmd_encoder_hysteresis_trim: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_cmd_encoder_hysteresis_trim: all checks passed");
    return 0;
}
