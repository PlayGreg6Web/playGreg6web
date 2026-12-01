#include "guest/host_input.h"
#include "os/thread_name.h"
#include "guest/input_record.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <utility>

#include "os/game_input.h"
#include "os/raw_mouse.h"
#include "os/xbox_scarlett.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#if defined(__has_include)
#if __has_include(<roapi.h>) && __has_include(<winstring.h>) && __has_include(<windows.gaming.input.h>) && \
    __has_include(<windows.foundation.collections.h>)
#define PG6_HAVE_WGI 1
#include <roapi.h>
#include <winstring.h>
#include <windows.gaming.input.h>
#include <windows.foundation.collections.h>
#endif
#endif
#endif

namespace playgta6::guest::host_input {

namespace button = playgta6::os::input_button;

namespace {

constexpr float kInv32767 = 1.0f / 32767.0f;
constexpr float kInv255 = 1.0f / 255.0f;

float stick(int16_t v) {
    const float f = static_cast<float>(v) * kInv32767;
    return f < -1.0f ? -1.0f : f;
}

float axis(bool positive, bool negative) {
    return (positive ? 1.0f : 0.0f) - (negative ? 1.0f : 0.0f);
}

template <typename OutT, size_t N, size_t M>
constexpr std::array<OutT, N> build_bit_lut(const std::pair<uint32_t, OutT> (&entries)[M]) {
    std::array<OutT, N> lut{};
    for (size_t mask = 0; mask < N; ++mask) {
        OutT out = 0;
        for (size_t i = 0; i < M; ++i) {
            if ((mask & entries[i].first) != 0) {
                out = static_cast<OutT>(out | entries[i].second);
            }
        }
        lut[mask] = out;
    }
    return lut;
}

constexpr auto kWgiLoLut = build_bit_lut<uint16_t, 256>({
    {0x01u, kXStart},   {0x02u, kXBack},     {0x04u, kXA},       {0x08u, kXB},
    {0x10u, kXX},       {0x20u, kXY},        {0x40u, kXDpadUp},  {0x80u, kXDpadDown},
});
constexpr auto kWgiHiLut = build_bit_lut<uint16_t, 64>({
    {0x01u, kXDpadLeft}, {0x02u, kXDpadRight}, {0x04u, kXLeftShoulder}, {0x08u, kXRightShoulder},
    {0x10u, kXLeftThumb}, {0x20u, kXRightThumb},
});

constexpr auto kBleLoLut = build_bit_lut<uint16_t, 256>({
    {1u << 0, kXA}, {1u << 1, kXB}, {1u << 3, kXX}, {1u << 4, kXY},
    {1u << 6, kXLeftShoulder}, {1u << 7, kXRightShoulder},
});
constexpr auto kBleHiLut = build_bit_lut<uint16_t, 128>({
    {1u << 2, kXBack}, {1u << 3, kXStart}, {1u << 5, kXLeftThumb}, {1u << 6, kXRightThumb},
});

constexpr auto kHidLoLut = build_bit_lut<uint16_t, 256>({
    {1u << 0, kXA}, {1u << 1, kXB}, {1u << 2, kXX}, {1u << 3, kXY},
    {1u << 4, kXLeftShoulder}, {1u << 5, kXRightShoulder}, {1u << 6, kXBack}, {1u << 7, kXStart},
});
constexpr auto kHidHiLut = build_bit_lut<uint16_t, 4>({
    {1u << 0, kXLeftThumb}, {1u << 1, kXRightThumb},
});

constexpr auto kPadLoLut = build_bit_lut<uint32_t, 256>({
    {kXDpadUp, button::kDPadUp},         {kXDpadDown, button::kDPadDown},
    {kXDpadLeft, button::kDPadLeft},     {kXDpadRight, button::kDPadRight},
    {kXStart, button::kMenu},            {kXBack, button::kView},
    {kXLeftThumb, button::kLeftStickPress}, {kXRightThumb, button::kRightStickPress},
});
constexpr auto kPadHiLut = build_bit_lut<uint32_t, 256>({
    {kXLeftShoulder >> 8, button::kLeftBumper}, {kXRightShoulder >> 8, button::kRightBumper},
    {kXA >> 8, button::kGamepadA},              {kXB >> 8, button::kGamepadB},
    {kXX >> 8, button::kGamepadX},              {kXY >> 8, button::kGamepadY},
});

constexpr auto kKbLoLut = build_bit_lut<uint32_t, 256>({
    {kKeyUp >> 8, button::kDPadUp},         {kKeyDown >> 8, button::kDPadDown},
    {kKeyLeft >> 8, button::kDPadLeft},     {kKeyRight >> 8, button::kDPadRight},
    {kKeySpace >> 8, button::kGamepadA},    {kKeyEnter >> 8, button::kGamepadA},
    {kKeyBackspace >> 8, button::kGamepadB},{kKeyF >> 8, button::kGamepadY},
});
constexpr auto kKbHiLut = build_bit_lut<uint32_t, 128>({
    {kKeyR >> 16, button::kGamepadX},       {kKeyQ >> 16, button::kLeftBumper},
    {kKeyE >> 16, button::kRightBumper},    {kKeyEscape >> 16, button::kMenu},
    {kKeyTab >> 16, button::kView},         {kKeyShift >> 16, button::kLeftStickPress},
    {kKeyCtrl >> 16, button::kRightStickPress},
});

int16_t double_to_stick(double v) {
    if (!std::isfinite(v)) return 0;
    const double c = std::clamp(v, -1.0, 1.0);
    if (c <= -1.0) return -32768;
    if (c >= 1.0) return 32767;
    return static_cast<int16_t>(std::lround(c * 32767.0));
}

uint8_t double_to_trigger(double v) {
    if (!std::isfinite(v)) return 0;
    const double c = std::clamp(v, 0.0, 1.0);
    return static_cast<uint8_t>(std::lround(c * 255.0));
}

int16_t joy_axis_to_stick(uint32_t raw, bool invert) {
    const uint32_t clamped = raw > 65535u ? 65535u : raw;
    // Map [0, 65535] with midpoint 32767/32768 to [-32768, 32767].
    int32_t signed_val = static_cast<int32_t>(clamped) - 32767;
    if (clamped == 0) signed_val = -32768;
    else if (signed_val > 32767) signed_val = 32767;
    if (invert) {
        signed_val = (signed_val == -32768) ? 32767 : -signed_val;
    }
    return static_cast<int16_t>(std::clamp<int32_t>(signed_val, -32768, 32767));
}

uint8_t joy_axis_to_trigger(uint32_t raw) {
    const uint32_t clamped = raw > 65535u ? 65535u : raw;
    return static_cast<uint8_t>((clamped * 255u + 32767u) / 65535u);
}

}  // namespace

XPadSample convert_wgi_reading(const WgiReading& reading) {
    XPadSample out{};
    if (reading.buttons != 0) {
        out.buttons = static_cast<uint16_t>(
            kWgiLoLut[reading.buttons & 0xFFu] | kWgiHiLut[(reading.buttons >> 8) & 0x3Fu]);
    }
    out.left_trigger = double_to_trigger(reading.left_trigger);
    out.right_trigger = double_to_trigger(reading.right_trigger);
    out.thumb_lx = double_to_stick(reading.left_thumbstick_x);
    out.thumb_ly = double_to_stick(reading.left_thumbstick_y);
    out.thumb_rx = double_to_stick(reading.right_thumbstick_x);
    out.thumb_ry = double_to_stick(reading.right_thumbstick_y);
    return out;
}

XPadSample convert_winmm_joy(const WinmmJoySample& joy) {
    XPadSample out{};
    // Microsoft Xbox Series/One S Bluetooth LE HID exposes a sparse 15-button layout
    // (0=A, 1=B, 3=X, 4=Y, 6=LB, 7=RB, 10=View, 11=Menu, 13=L3, 14=R3); compact HID pads use 0..9.
    if (joy.buttons != 0) {
        const bool xbox_ble_sparse = (joy.vendor_id == 0x045Eu && joy.num_buttons >= 14u);
        if (xbox_ble_sparse) {
            out.buttons = static_cast<uint16_t>(
                kBleLoLut[joy.buttons & 0xFFu] | kBleHiLut[(joy.buttons >> 8) & 0x7Fu]);
        } else {
            out.buttons = static_cast<uint16_t>(
                kHidLoLut[joy.buttons & 0xFFu] | kHidHiLut[(joy.buttons >> 8) & 0x03u]);
        }
    }
    // POV hat (JOYCAPS_HASPOV = 0x10; centered = 65535; clockwise hundredths of a degree 0..35999).
    if ((joy.caps & 0x10u) != 0 && joy.pov < 36000u) {
        if (joy.pov <= 4500u || joy.pov >= 31500u) out.buttons |= kXDpadUp;
        if (joy.pov >= 4500u && joy.pov <= 13500u) out.buttons |= kXDpadRight;
        if (joy.pov >= 13500u && joy.pov <= 22500u) out.buttons |= kXDpadDown;
        if (joy.pov >= 22500u && joy.pov <= 31500u) out.buttons |= kXDpadLeft;
    }
    out.thumb_lx = joy_axis_to_stick(joy.x, /*invert=*/false);
    out.thumb_ly = joy_axis_to_stick(joy.y, /*invert=*/true);
    if ((joy.caps & 0x01u) != 0) {  // JOYCAPS_HASZ
        out.thumb_rx = joy_axis_to_stick(joy.z, /*invert=*/false);
    }
    if ((joy.caps & 0x02u) != 0) {  // JOYCAPS_HASR
        out.thumb_ry = joy_axis_to_stick(joy.r, /*invert=*/true);
    }
    if ((joy.caps & 0x04u) != 0) {  // JOYCAPS_HASU
        out.left_trigger = joy_axis_to_trigger(joy.u);
    }
    if ((joy.caps & 0x08u) != 0) {  // JOYCAPS_HASV
        out.right_trigger = joy_axis_to_trigger(joy.v);
    }
    return out;
}

InputState convert_pad(const XPadSample& p) {
    InputState s{};
    if (p.buttons != 0) {
        s.buttons = kPadLoLut[p.buttons & 0xFFu] | kPadHiLut[p.buttons >> 8];
    }
    s.left_stick_x = stick(p.thumb_lx);
    s.left_stick_y = stick(p.thumb_ly);
    s.right_stick_x = stick(p.thumb_rx);
    s.right_stick_y = stick(p.thumb_ry);
    s.left_trigger = static_cast<float>(p.left_trigger) * kInv255;
    s.right_trigger = static_cast<float>(p.right_trigger) * kInv255;
    return s;
}

InputState convert_keyboard(uint32_t k) {
    InputState s{};
    if (k == 0) {
        return s;
    }
    auto has = [&](uint32_t key) { return (k & key) != 0; };
    const uint32_t btn_bits = (k >> 8) & 0x7FFFu;
    if (btn_bits != 0) {
        s.buttons = kKbLoLut[btn_bits & 0xFFu] | kKbHiLut[btn_bits >> 8];
    }
    s.left_stick_x = axis(has(kKeyD), has(kKeyA));
    s.left_stick_y = axis(has(kKeyW), has(kKeyS));
    s.right_stick_x = axis(has(kKeyL), has(kKeyJ));
    s.right_stick_y = axis(has(kKeyI), has(kKeyK));
    s.left_trigger = has(kKeyZ) ? 1.0f : 0.0f;
    s.right_trigger = has(kKeyC) ? 1.0f : 0.0f;
    return s;
}

InputState merge(const InputState& pad, const InputState& kb) {
    auto pick = [](float a, float b) { return std::fabs(b) > std::fabs(a) ? b : a; };
    auto pick_stick = [&](float px, float py, float kx, float ky, float& ox, float& oy) {
        // Prevent sub-deadzone pad resting drift (|pad| <= 0.15) from bleeding into an active
        // keyboard/mouse stick axis and defeating radial deadzone downstream.
        constexpr float kPadDriftEps2 = 0.15f * 0.15f;
        const float kb_mag2 = kx * kx + ky * ky;
        const float pad_mag2 = px * px + py * py;
        if (kb_mag2 > 0.0f && pad_mag2 <= kPadDriftEps2) {
            ox = kx;
            oy = ky;
            return;
        }
        ox = pick(px, kx);
        oy = pick(py, ky);
    };
    InputState s{};
    s.buttons = pad.buttons | kb.buttons;
    pick_stick(pad.left_stick_x, pad.left_stick_y, kb.left_stick_x, kb.left_stick_y, s.left_stick_x, s.left_stick_y);
    pick_stick(pad.right_stick_x, pad.right_stick_y, kb.right_stick_x, kb.right_stick_y, s.right_stick_x,
               s.right_stick_y);
    s.left_trigger = pad.left_trigger > kb.left_trigger ? pad.left_trigger : kb.left_trigger;
    s.right_trigger = pad.right_trigger > kb.right_trigger ? pad.right_trigger : kb.right_trigger;
    return s;
}

InputState compose_input(bool have_pad, const XPadSample& pad, bool focused, const InputState& keys) {
    if (!focused) return InputState{};
    return merge(have_pad ? convert_pad(pad) : InputState{}, keys);
}

void RumbleForwarder::send(uint16_t low, uint16_t high, uint64_t now_ms) {
    ++stats_.sends;
    if (fn_(static_cast<uint32_t>(pad_), low, high) != 0) {
        ++stats_.send_failures;
    }
    if (low == 0 && high == 0) {
        ++stats_.stops;
    }
    low_ = low;
    high_ = high;
    last_send_ms_ = now_ms;
    sent_any_ = true;
    running_ = low != 0 || high != 0;
}

void RumbleForwarder::update(const playgta6::os::RumbleTelemetry& t, int pad, bool allowed, uint64_t now_ms) {
    if (pad < 0) {
        // Pad gone: nothing to drive (the motors stop with the device); resume cleanly on reconnect.
        running_ = false;
        low_ = high_ = 0;
        pad_ = -1;
        return;
    }
    if (pad != pad_) {
        if (pad_ >= 0 && running_) {
            fn_(static_cast<uint32_t>(pad_), 0, 0);  // the pad we leave must not keep buzzing
            ++stats_.sends;
            ++stats_.stops;
        }
        pad_ = pad;
        low_ = high_ = 0;
        running_ = false;
    }
    auto motor = [](float v) {
        const float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        return static_cast<uint16_t>(c * 65535.0f + 0.5f);
    };
    const uint16_t low = allowed ? motor(t.last_low_frequency) : 0;
    const uint16_t high = allowed ? motor(t.last_high_frequency) : 0;
    if (allowed && (t.last_left_trigger > 0.0f || t.last_right_trigger > 0.0f)) {
        ++stats_.trigger_unsupported;
    }
    if (low == low_ && high == high_) {
        return;
    }
    const bool stopping = low == 0 && high == 0;
    if (!stopping && sent_any_ && now_ms >= last_send_ms_ && (now_ms - last_send_ms_) < min_interval_ms_) {
        ++stats_.rate_limited;
        return;
    }
    send(low, high, now_ms);
}

void RumbleForwarder::stop() {
    if (running_ && pad_ >= 0) {
        send(0, 0, last_send_ms_);
    }
}

namespace {
std::atomic<XInputSetStateFn> g_silence_fn{nullptr};
std::atomic<int> g_silence_pad{-1};
}  // namespace

void silence_host_rumble() {
    const XInputSetStateFn fn = g_silence_fn.load();
    const int pad = g_silence_pad.load();
    if (fn != nullptr && pad >= 0) {
        fn(static_cast<uint32_t>(pad), 0, 0);
    }
}

void HostInputSource::start() {
#ifdef _WIN32
    if (state_ == nullptr || thread_.joinable()) {
        return;
    }
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
#endif
}

bool PadSelector::is_active(const XPadSample& p) {
    constexpr int kLeftDead = 7849, kRightDead = 8689, kTrigDead = 30;
    auto mag2 = [](int x, int y) { return static_cast<int64_t>(x) * x + static_cast<int64_t>(y) * y; };
    return p.buttons != 0 || p.left_trigger > kTrigDead || p.right_trigger > kTrigDead ||
           mag2(p.thumb_lx, p.thumb_ly) > static_cast<int64_t>(kLeftDead) * kLeftDead ||
           mag2(p.thumb_rx, p.thumb_ry) > static_cast<int64_t>(kRightDead) * kRightDead;
}

bool PadSelector::poll(uint64_t now_ms, int* slot, XPadSample* sample) {
    XPadSample cur[4];
    bool any = false;
    for (int i = 0; i < 4; ++i) {
        const bool due = connected_[i] || !scanned_[i] || !(active_ >= 0 || any) ||
                         (now_ms >= last_scan_ms_[i] && now_ms - last_scan_ms_[i] >= rescan_ms_);
        if (!due) {
            continue;
        }
        scanned_[i] = true;
        last_scan_ms_[i] = now_ms;
        cur[i] = XPadSample{};
        connected_[i] = read_(i, &cur[i]);
        any = any || connected_[i];
    }
    if (active_ >= 0 && !connected_[active_]) {
        active_ = -1;
    }
    // Activity on another pad takes over; the current pad keeps the seat while it is also active.
    if (active_ < 0 || !is_active(cur[active_])) {
        int pick = active_;
        for (int i = 0; i < 4; ++i) {
            if (connected_[i] && i != active_ && is_active(cur[i])) {
                pick = i;
                break;
            }
        }
        if (pick < 0) {
            for (int i = 0; i < 4; ++i) {
                if (connected_[i]) {
                    pick = i;
                    break;
                }
            }
        }
        active_ = pick;
    }
    if (active_ < 0) {
        return false;
    }
    *slot = active_;
    *sample = cur[active_];
    return true;
}

void HostInputSource::stop() {
    stop_.store(true);
    if (thread_.joinable()) {
        thread_.join();
    }
}

#ifdef _WIN32
namespace {
struct RawPad {
    WORD buttons;
    BYTE lt, rt;
    SHORT lx, ly, rx, ry;
};
struct RawState {
    DWORD packet;
    RawPad pad;
};
using GetStateFn = DWORD(WINAPI*)(DWORD, RawState*);
struct RawVibration {
    WORD left, right;
};
using SetStateFn = DWORD(WINAPI*)(DWORD, RawVibration*);
std::atomic<SetStateFn> g_set_state{nullptr};
uint32_t xinput_set_state(uint32_t pad, uint16_t low, uint16_t high) {
    RawVibration v{low, high};
    const SetStateFn fn = g_set_state.load(std::memory_order_acquire);
    return fn != nullptr ? fn(pad, &v) : 1;
}

bool key_down(int vk) { return (GetAsyncKeyState(vk) & 0x8000) != 0; }

bool input_state_payload_equal(const InputState& a, const InputState& b) {
    return a.buttons == b.buttons && a.mouse_dx == b.mouse_dx && a.mouse_dy == b.mouse_dy &&
           std::memcmp(&a.left_stick_x, &b.left_stick_x, sizeof(float) * 6) == 0;
}

// Holds discrete button taps for a minimum window so rapid 16-30 ms keyboard/pad taps are never
// dropped between low-FPS guest polls. Movement bits (WASD) stay unlatched for crisp release.
class ButtonHoldLatch {
public:
    static constexpr uint32_t kMovementMask =
        button::kMoveForward | button::kMoveBackward | button::kMoveLeft | button::kMoveRight;
    static constexpr uint64_t kDefaultHoldMs = 64;

    explicit ButtonHoldLatch(uint64_t hold_ms = kDefaultHoldMs) : hold_ms_(hold_ms) {}

    void reset() {
        prev_raw_ = 0;
        active_latches_ = 0;
        pressed_at_.fill(0);
        latch_until_.fill(0);
    }

    uint32_t apply(uint32_t raw_buttons, uint64_t now_ms) {
        if (hold_ms_ == 0) {
            prev_raw_ = raw_buttons;
            active_latches_ = 0;
            return raw_buttons;
        }
        const uint32_t discrete_raw = raw_buttons & ~kMovementMask;
        const uint32_t discrete_prev = prev_raw_ & ~kMovementMask;
        uint32_t interesting = discrete_raw | discrete_prev | active_latches_;
        if (interesting == 0) {
            prev_raw_ = raw_buttons;
            return raw_buttons;
        }
        uint32_t latched = 0;
        while (interesting != 0) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(interesting));
            interesting &= interesting - 1u;
            const uint32_t mask = 1u << bit;
            const bool is_down = (discrete_raw & mask) != 0;
            const bool was_down = (discrete_prev & mask) != 0;
            if (is_down) {
                if (!was_down) {
                    pressed_at_[bit] = now_ms;
                }
                latch_until_[bit] = 0;
                active_latches_ &= ~mask;
            } else {
                if (was_down && now_ms >= pressed_at_[bit] && (now_ms - pressed_at_[bit]) < hold_ms_) {
                    latch_until_[bit] = pressed_at_[bit] + hold_ms_;
                    active_latches_ |= mask;
                }
                if (latch_until_[bit] != 0) {
                    if (now_ms < latch_until_[bit]) {
                        latched |= mask;
                    } else {
                        latch_until_[bit] = 0;
                        active_latches_ &= ~mask;
                    }
                }
            }
        }
        prev_raw_ = raw_buttons;
        return raw_buttons | latched;
    }

private:
    uint64_t hold_ms_;
    uint32_t prev_raw_ = 0;
    uint32_t active_latches_ = 0;
    std::array<uint64_t, 32> pressed_at_{};
    std::array<uint64_t, 32> latch_until_{};
};

void clamp_look_unit_disk(float& x, float& y) {
    if (!std::isfinite(x) || !std::isfinite(y)) {
        x = 0.0f;
        y = 0.0f;
        return;
    }
    const float mag2 = x * x + y * y;
    if (mag2 <= 1.0f) {
        return;
    }
    const float mag = std::isfinite(mag2) ? std::sqrt(mag2) : std::hypot(x, y);
    if (mag > 1.0f && std::isfinite(mag)) {
        x /= mag;
        y /= mag;
    }
}

#ifdef PG6_HAVE_WGI
class WgiGamepadBackend {
public:
    ~WgiGamepadBackend() { shutdown(); }

    void init() {
        combase_ = LoadLibraryA("combase.dll");
        if (!combase_) return;
        using RoInitFn = HRESULT(WINAPI*)(RO_INIT_TYPE);
        using RoUninitFn = void(WINAPI*)();
        using RoGetActFn = HRESULT(WINAPI*)(HSTRING, REFIID, void**);
        using WinCreateRefFn = HRESULT(WINAPI*)(PCWSTR, UINT32, HSTRING_HEADER*, HSTRING*);
        auto ro_init = reinterpret_cast<RoInitFn>(GetProcAddress(combase_, "RoInitialize"));
        ro_uninit_ = reinterpret_cast<RoUninitFn>(GetProcAddress(combase_, "RoUninitialize"));
        auto ro_get = reinterpret_cast<RoGetActFn>(GetProcAddress(combase_, "RoGetActivationFactory"));
        auto mk_str = reinterpret_cast<WinCreateRefFn>(GetProcAddress(combase_, "WindowsCreateStringReference"));
        if (!ro_init || !ro_get || !mk_str) return;
        const HRESULT hr_init = ro_init(RO_INIT_MULTITHREADED);
        if (hr_init == S_OK || hr_init == S_FALSE) {
            ro_initialized_ = true;
        } else if (hr_init != RPC_E_CHANGED_MODE) {
            return;
        }
        HSTRING_HEADER hdr{};
        HSTRING hs = nullptr;
        const wchar_t* name = RuntimeClass_Windows_Gaming_Input_Gamepad;
        if (FAILED(mk_str(name, static_cast<UINT32>(std::wcslen(name)), &hdr, &hs))) return;
        ABI::Windows::Gaming::Input::IGamepadStatics* s = nullptr;
        if (SUCCEEDED(ro_get(hs, __uuidof(ABI::Windows::Gaming::Input::IGamepadStatics),
                             reinterpret_cast<void**>(&s))) && s != nullptr) {
            statics_ = s;
        }
    }

    void shutdown() {
        end_poll();
        stop_rumble();
        if (statics_) {
            statics_->Release();
            statics_ = nullptr;
        }
        if (ro_initialized_ && ro_uninit_) {
            ro_uninit_();
            ro_initialized_ = false;
        }
        if (combase_) {
            FreeLibrary(combase_);
            combase_ = nullptr;
        }
    }

    bool available() const { return statics_ != nullptr; }

    void begin_poll() {
        end_poll();
        if (!statics_) return;
        if (SUCCEEDED(statics_->get_Gamepads(&poll_list_)) && poll_list_ != nullptr) {
            if (FAILED(poll_list_->get_Size(&poll_count_))) {
                poll_count_ = 0;
            }
        } else {
            poll_list_ = nullptr;
            poll_count_ = 0;
        }
    }

    void end_poll() {
        if (poll_list_) {
            poll_list_->Release();
            poll_list_ = nullptr;
        }
        poll_count_ = 0;
    }

    bool read_slot(int slot, XPadSample* out) {
        if (!statics_ || slot < 0 || slot >= 4 || out == nullptr) return false;
        ABI::Windows::Foundation::Collections::IVectorView<ABI::Windows::Gaming::Input::Gamepad*>* list = poll_list_;
        UINT32 count = poll_count_;
        bool own_list = false;
        if (list == nullptr) {
            if (FAILED(statics_->get_Gamepads(&list)) || list == nullptr) return false;
            own_list = true;
            if (FAILED(list->get_Size(&count))) {
                list->Release();
                return false;
            }
        }
        bool ok = false;
        if (static_cast<UINT32>(slot) < count) {
            ABI::Windows::Gaming::Input::IGamepad* gp = nullptr;
            if (SUCCEEDED(list->GetAt(static_cast<UINT32>(slot), &gp)) && gp != nullptr) {
                ABI::Windows::Gaming::Input::GamepadReading r{};
                if (SUCCEEDED(gp->GetCurrentReading(&r))) {
                    WgiReading wr{};
                    wr.buttons = static_cast<uint32_t>(r.Buttons);
                    wr.left_trigger = r.LeftTrigger;
                    wr.right_trigger = r.RightTrigger;
                    wr.left_thumbstick_x = r.LeftThumbstickX;
                    wr.left_thumbstick_y = r.LeftThumbstickY;
                    wr.right_thumbstick_x = r.RightThumbstickX;
                    wr.right_thumbstick_y = r.RightThumbstickY;
                    *out = convert_wgi_reading(wr);
                    ok = true;
                }
                gp->Release();
            }
        }
        if (own_list) {
            list->Release();
        }
        return ok;
    }

    void update_rumble(const playgta6::os::RumbleTelemetry& t, int slot, bool allowed) {
        if (!statics_) return;
        const double lm = (allowed && slot >= 0) ? std::clamp<double>(t.last_low_frequency, 0.0, 1.0) : 0.0;
        const double rm = (allowed && slot >= 0) ? std::clamp<double>(t.last_high_frequency, 0.0, 1.0) : 0.0;
        const double lt = (allowed && slot >= 0) ? std::clamp<double>(t.last_left_trigger, 0.0, 1.0) : 0.0;
        const double rt = (allowed && slot >= 0) ? std::clamp<double>(t.last_right_trigger, 0.0, 1.0) : 0.0;
        if (slot == rumble_slot_ && lm == last_lm_ && rm == last_rm_ && lt == last_lt_ && rt == last_rt_) {
            return;
        }
        if (rumble_slot_ >= 0 && rumble_slot_ != slot && (last_lm_ != 0.0 || last_rm_ != 0.0 || last_lt_ != 0.0 || last_rt_ != 0.0)) {
            send_vibration(rumble_slot_, 0.0, 0.0, 0.0, 0.0);
        }
        if (slot >= 0) {
            send_vibration(slot, lm, rm, lt, rt);
        }
        rumble_slot_ = slot;
        last_lm_ = lm;
        last_rm_ = rm;
        last_lt_ = lt;
        last_rt_ = rt;
    }

    void stop_rumble() {
        if (statics_ && rumble_slot_ >= 0 && (last_lm_ != 0.0 || last_rm_ != 0.0 || last_lt_ != 0.0 || last_rt_ != 0.0)) {
            send_vibration(rumble_slot_, 0.0, 0.0, 0.0, 0.0);
        }
        rumble_slot_ = -1;
        last_lm_ = last_rm_ = last_lt_ = last_rt_ = 0.0;
    }

private:
    void send_vibration(int slot, double lm, double rm, double lt, double rt) {
        ABI::Windows::Foundation::Collections::IVectorView<ABI::Windows::Gaming::Input::Gamepad*>* list = nullptr;
        if (FAILED(statics_->get_Gamepads(&list)) || list == nullptr) return;
        UINT32 count = 0;
        if (SUCCEEDED(list->get_Size(&count)) && static_cast<UINT32>(slot) < count) {
            ABI::Windows::Gaming::Input::IGamepad* gp = nullptr;
            if (SUCCEEDED(list->GetAt(static_cast<UINT32>(slot), &gp)) && gp != nullptr) {
                ABI::Windows::Gaming::Input::GamepadVibration vib{lm, rm, lt, rt};
                gp->put_Vibration(vib);
                gp->Release();
            }
        }
        list->Release();
    }

    HMODULE combase_ = nullptr;
    void(WINAPI* ro_uninit_)() = nullptr;
    bool ro_initialized_ = false;
    ABI::Windows::Gaming::Input::IGamepadStatics* statics_ = nullptr;
    ABI::Windows::Foundation::Collections::IVectorView<ABI::Windows::Gaming::Input::Gamepad*>* poll_list_ = nullptr;
    UINT32 poll_count_ = 0;
    int rumble_slot_ = -1;
    double last_lm_ = 0.0, last_rm_ = 0.0, last_lt_ = 0.0, last_rt_ = 0.0;
};
#endif

class WinmmJoyBackend {
public:
    ~WinmmJoyBackend() {
        if (winmm_) {
            FreeLibrary(winmm_);
            winmm_ = nullptr;
        }
    }

    void init() {
        winmm_ = LoadLibraryA("winmm.dll");
        if (!winmm_) return;
        get_pos_ex_ = reinterpret_cast<JoyGetPosExFn>(GetProcAddress(winmm_, "joyGetPosEx"));
        get_caps_w_ = reinterpret_cast<JoyGetDevCapsWFn>(GetProcAddress(winmm_, "joyGetDevCapsW"));
    }

    bool available() const { return get_pos_ex_ != nullptr; }

    bool read_slot(int slot, XPadSample* out) {
        if (!get_pos_ex_ || slot < 0 || slot >= 4 || out == nullptr) return false;
        JOYINFOEX ji{};
        ji.dwSize = sizeof(ji);
        ji.dwFlags = JOY_RETURNALL;
        if (get_pos_ex_(static_cast<UINT>(slot), &ji) != JOYERR_NOERROR) {
            caps_valid_[slot] = false;
            return false;
        }
        if (!caps_valid_[slot] && get_caps_w_ != nullptr) {
            JOYCAPSW c{};
            if (get_caps_w_(static_cast<UINT_PTR>(slot), &c, sizeof(c)) == JOYERR_NOERROR) {
                caps_[slot] = c;
                caps_valid_[slot] = true;
            }
        }
        WinmmJoySample s{};
        s.buttons = ji.dwButtons;
        s.pov = ji.dwPOV;
        s.x = ji.dwXpos;
        s.y = ji.dwYpos;
        s.z = ji.dwZpos;
        s.r = ji.dwRpos;
        s.u = ji.dwUpos;
        s.v = ji.dwVpos;
        if (caps_valid_[slot]) {
            s.caps = caps_[slot].wCaps;
            s.vendor_id = caps_[slot].wMid;
            s.product_id = caps_[slot].wPid;
            s.num_buttons = caps_[slot].wNumButtons;
        }
        *out = convert_winmm_joy(s);
        return true;
    }

private:
    using JoyGetPosExFn = MMRESULT(WINAPI*)(UINT, LPJOYINFOEX);
    using JoyGetDevCapsWFn = MMRESULT(WINAPI*)(UINT_PTR, LPJOYCAPSW, UINT);
    HMODULE winmm_ = nullptr;
    JoyGetPosExFn get_pos_ex_ = nullptr;
    JoyGetDevCapsWFn get_caps_w_ = nullptr;
    std::array<JOYCAPSW, 4> caps_{};
    std::array<bool, 4> caps_valid_{};
};
}  // namespace
#endif

void HostInputSource::run() {
    playgta6::os::name_this_thread(L"pg6-host-input");
#ifdef _WIN32
    GetStateFn get_state = nullptr;
    for (const char* dll : {"xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"}) {
        if (HMODULE m = LoadLibraryA(dll)) {
            get_state = reinterpret_cast<GetStateFn>(GetProcAddress(m, "XInputGetState"));
            if (get_state != nullptr) {
                g_set_state.store(reinterpret_cast<SetStateFn>(GetProcAddress(m, "XInputSetState")),
                                  std::memory_order_release);
                break;
            }
        }
    }
    RumbleForwarder rumble(&xinput_set_state);
    if (g_set_state.load(std::memory_order_acquire) != nullptr) {
        g_silence_fn.store(&xinput_set_state);
    }
    int pad_index = -1;
    PadSelector selector([&](int slot, XPadSample* out) {
        RawState raw{};
        if (get_state == nullptr || get_state(static_cast<DWORD>(slot), &raw) != ERROR_SUCCESS) {
            return false;
        }
        out->buttons = raw.pad.buttons;
        out->left_trigger = raw.pad.lt;
        out->right_trigger = raw.pad.rt;
        out->thumb_lx = raw.pad.lx;
        out->thumb_ly = raw.pad.ly;
        out->thumb_rx = raw.pad.rx;
        out->thumb_ry = raw.pad.ry;
        return true;
    });
#ifdef PG6_HAVE_WGI
    WgiGamepadBackend wgi;
    wgi.init();
    PadSelector wgi_selector([&](int slot, XPadSample* out) { return wgi.read_slot(slot, out); });
#endif
    WinmmJoyBackend winmm;
    winmm.init();
    PadSelector winmm_selector([&](int slot, XPadSample* out) { return winmm.read_slot(slot, out); });
    POINT last_cursor{};
    bool have_cursor = false;
    bool prev_kb_enabled = keyboard_enabled_.load(std::memory_order_relaxed);
    ButtonHoldLatch tap_latch;
    ChordKeyFilter chord_filter;
    bool has_published = false;
    InputState last_published{};
    while (!stop_.load(std::memory_order_relaxed)) {
        const uint64_t now_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count());
        XPadSample sample;
        bool have_pad = false;
        bool using_xinput = false;
        int wgi_slot = -1;
        if (get_state != nullptr) {
            int slot = -1;
            have_pad = selector.poll(now_ms, &slot, &sample);
            if (have_pad) {
                pad_index = slot;
                using_xinput = true;
            } else {
                pad_index = -1;
            }
        }
#ifdef PG6_HAVE_WGI
        if (!have_pad && wgi.available()) {
            wgi.begin_poll();
            have_pad = wgi_selector.poll(now_ms, &wgi_slot, &sample);
            wgi.end_poll();
            if (!have_pad) wgi_slot = -1;
        }
#endif
        if (!have_pad && winmm.available()) {
            int joy_slot = -1;
            have_pad = winmm_selector.poll(now_ms, &joy_slot, &sample);
        }
        const bool kb = keyboard_enabled_.load(std::memory_order_relaxed);
        const bool have_xinput_rumble = g_set_state.load(std::memory_order_acquire) != nullptr;
#ifdef PG6_HAVE_WGI
        const bool have_wgi_rumble = wgi.available();
#else
        const bool have_wgi_rumble = false;
#endif
        if (have_xinput_rumble || have_wgi_rumble) {
            const playgta6::os::RumbleTelemetry tel = playgta6::os::game_input_rumble_telemetry();
            if (have_xinput_rumble) {
                // Rumble only while the window has focus (the same gate as the keyboard).
                rumble.update(tel, using_xinput ? pad_index : -1, kb, now_ms);
                g_silence_pad.store(using_xinput ? pad_index : -1, std::memory_order_relaxed);
            }
#ifdef PG6_HAVE_WGI
            if (have_wgi_rumble) {
                wgi.update_rumble(tel, (!using_xinput && wgi_slot >= 0) ? wgi_slot : -1, kb);
            }
#endif
        }
        if (!kb && prev_kb_enabled) {
            tap_latch.reset();
        }
        prev_kb_enabled = kb;

        float look_x = 0.0f, look_y = 0.0f;
        if (keymap_.mouse_look) {
            namespace rm = playgta6::os::raw_mouse;
            const bool win_ready = rm::state().window_ready.load();
            const bool capturing = win_ready ? rm::state().capturing.load() : true;
            if (!kb || !capturing) {
                if (win_ready) {
                    int32_t dx = 0, dy = 0;
                    rm::take(&dx, &dy);
                }
                look_x_ = 0.0f;
                look_y_ = 0.0f;
                have_cursor = false;
            } else {
                float mdx = 0.0f, mdy = 0.0f;
                if (win_ready) {
                    // Live window: relative Raw Input deltas.
                    int32_t dx = 0, dy = 0;
                    rm::take(&dx, &dy);
                    mdx = static_cast<float>(dx);
                    mdy = static_cast<float>(dy);
                } else {
                    // No window to capture the cursor: real cursor movement since the last poll.
                    POINT p{};
                    if (GetCursorPos(&p)) {
                        if (have_cursor) {
                            mdx = static_cast<float>(p.x - last_cursor.x);
                            mdy = static_cast<float>(p.y - last_cursor.y);
                        }
                        last_cursor = p;
                        have_cursor = true;
                    }
                }
                look_x = keymap::mouse_stick_step(look_x_, mdx, keymap_.mouse_sensitivity);
                look_y = keymap::mouse_stick_step(look_y_, keymap_.mouse_invert_y ? mdy : -mdy, keymap_.mouse_sensitivity);
                clamp_look_unit_disk(look_x, look_y);
                look_x_ = look_x;
                look_y_ = look_y;
            }
        }
        InputState keys{};
        if (!kb) {
            chord_filter.reset();
        } else {
            const bool alt_now = key_down(0x12);
            auto chord_down = [&](int vk) { return chord_filter.down(vk, key_down(vk), alt_now); };
            keys = keymap::evaluate_look(keymap_, chord_down, look_x, look_y);
        }
        InputState values = compose_input(have_pad, sample, kb, keys);
        values.buttons = tap_latch.apply(values.buttons, now_ms);
        if (recorder_ != nullptr) {
            recorder_->record(values);
        }
        if (!has_published || !input_state_payload_equal(values, last_published)) {
            playgta6::os::GameInputReader::write_seqlock(*state_, values);
            if (playgta6::os::scarlett::get_game_input_state() == state_) {
                playgta6::os::scarlett::sample_game_input_presses();
            }
            last_published = values;
            has_published = true;
            writes_.fetch_add(1, std::memory_order_relaxed);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    rumble.stop();
#ifdef PG6_HAVE_WGI
    wgi.stop_rumble();
#endif
    g_silence_pad.store(-1, std::memory_order_relaxed);
    const InputState zero{};
    if (!has_published || !input_state_payload_equal(zero, last_published)) {
        playgta6::os::GameInputReader::write_seqlock(*state_, zero);
        if (playgta6::os::scarlett::get_game_input_state() == state_) {
            playgta6::os::scarlett::sample_game_input_presses();
        }
        writes_.fetch_add(1, std::memory_order_relaxed);
    }
#endif
}

}  // namespace playgta6::guest::host_input
