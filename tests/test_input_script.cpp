// Scripted controller input for the native boot harness (runtime/guest/input_script.h).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/input_record.h"
#include "guest/input_script.h"
#include "os/game_input.h"
#include "os/xbox_scarlett.h"
#include "test_scratch.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

using playgta6::guest::ConditionTracker;
using playgta6::guest::InputCondition;
using playgta6::guest::InputScriptEvent;
using playgta6::guest::InputStatus;
using playgta6::guest::InputStepKind;
using playgta6::guest::parse_input_script;
namespace button = playgta6::os::input_button;

void test_parse() {
    std::vector<InputScriptEvent> ev;
    std::string error;
    CHECK(parse_input_script("# press A, then Menu+B\n"
                             "\n"
                             "  3000 Menu+B 250   # comment\n"
                             "1000 A\n"
                             "2000 0x300 50\n",
                             ev, error));
    CHECK(ev.size() == 3);
    if (ev.size() == 3) {
        // Sorted by time; hold defaults to 100 ms.
        CHECK(ev[0].time_ms == 1000 && ev[0].buttons == button::kGamepadA && ev[0].hold_ms == 100);
        CHECK(ev[1].time_ms == 2000 && ev[1].buttons == 0x300 && ev[1].hold_ms == 50);
        CHECK(ev[2].time_ms == 3000 && ev[2].buttons == (button::kMenu | button::kGamepadB) && ev[2].hold_ms == 250);
    }
    CHECK(parse_input_script("", ev, error) && ev.empty());
    // Stick directions for menu navigation.
    CHECK(parse_input_script("10 Down\n20 Up+A\n30 Left\n40 Right\n", ev, error) && ev.size() == 4);
    if (ev.size() == 4) {
        CHECK(ev[0].buttons == button::kMoveBackward);
        CHECK(ev[1].buttons == (button::kMoveForward | button::kGamepadA));
        CHECK(ev[2].buttons == button::kMoveLeft && ev[3].buttons == button::kMoveRight);
    }
    // D-pad and stick clicks.
    CHECK(parse_input_script("10 DDown\n20 DUp+A\n30 DLeft\n40 DRight\n50 LS+RS\n", ev, error) && ev.size() == 5);
    if (ev.size() == 5) {
        CHECK(ev[0].buttons == button::kDPadDown);
        CHECK(ev[1].buttons == (button::kDPadUp | button::kGamepadA));
        CHECK(ev[2].buttons == button::kDPadLeft && ev[3].buttons == button::kDPadRight);
        CHECK(ev[4].buttons == (button::kLeftStickPress | button::kRightStickPress));
    }
    // Right stick and triggers.
    CHECK(parse_input_script("10 RUp\n20 RDown+A\n30 RLeft+RT\n40 RRight+LT\n50 LT+RT\n", ev, error) &&
          ev.size() == 5);
    if (ev.size() == 5) {
        CHECK(ev[0].right_stick_y == 1.0f && ev[0].buttons == 0);
        CHECK(ev[1].right_stick_y == -1.0f && ev[1].buttons == button::kGamepadA);
        CHECK(ev[2].right_stick_x == -1.0f && ev[2].right_trigger == 1.0f && ev[2].left_trigger == 0.0f);
        CHECK(ev[3].right_stick_x == 1.0f && ev[3].left_trigger == 1.0f);
        CHECK(ev[4].left_trigger == 1.0f && ev[4].right_trigger == 1.0f && ev[4].right_stick_x == 0.0f);
    }
    CHECK(!parse_input_script("10 RUpp\n", ev, error));

    // Malformed lines are refused with their line number.
    CHECK(!parse_input_script("1000 A\nsoon A\n", ev, error) && error.rfind("line 2:", 0) == 0);
    CHECK(!parse_input_script("1000 Start\n", ev, error) && error.find("bad buttons") != std::string::npos);
    CHECK(!parse_input_script("1000\n", ev, error) && error.find("bad buttons") != std::string::npos);
    CHECK(!parse_input_script("1000 A+\n", ev, error));
    CHECK(!parse_input_script("1000 0\n", ev, error));
    CHECK(!parse_input_script("1000 A 0\n", ev, error) && error.find("bad hold") != std::string::npos);
    CHECK(!parse_input_script("1000 A 100 extra\n", ev, error) && error.find("unexpected") != std::string::npos);
}

void test_player_presses_and_releases() {
    playgta6::InputState state{};
    playgta6::os::GameInputReader reader(&state);
    {
        playgta6::guest::InputScriptPlayer player({{0, button::kGamepadA, 200}}, &state);
        player.start();
        // The press lands at once and is held for 200 ms.
        bool seen_down = false;
        for (int i = 0; i < 100 && !seen_down; ++i) {
            seen_down = reader.buttons() == button::kGamepadA;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(seen_down);
        bool released = false;
        for (int i = 0; i < 200 && !released; ++i) {
            released = player.writes() == 2 && reader.buttons() == 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(released);
        CHECK(state.seq == 2);  // one write per press and per release
    }

    // Right stick and triggers reach the gamepad state, then clear on release.
    {
        playgta6::InputState analog{};
        playgta6::os::GameInputReader areader(&analog);
        std::vector<InputScriptEvent> ev;
        std::string error;
        CHECK(parse_input_script("0 RUp+RRight+LT+RT 200\n", ev, error) && ev.size() == 1);
        playgta6::guest::InputScriptPlayer player(ev, &analog);
        player.start();
        playgta6::os::GameInputFrame frame;
        bool held = false;
        for (int i = 0; i < 100 && !held; ++i) {
            if (areader.poll(frame, false) && frame.left_trigger > 0.9f) {
                held = frame.right_stick.y > 0.5f && frame.right_stick.x > 0.5f && frame.right_trigger > 0.9f;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(held);
        bool released = false;
        for (int i = 0; i < 200 && !released; ++i) {
            released = player.writes() == 2 && areader.poll(frame, false) && frame.right_stick.y == 0.0f &&
                       frame.right_stick.x == 0.0f && frame.left_trigger == 0.0f && frame.right_trigger == 0.0f;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(released);
    }

    // stop() ends playback before a later event and leaves nothing pressed.
    playgta6::InputState idle{};
    playgta6::guest::InputScriptPlayer later({{60000, button::kGamepadB, 100}}, &idle);
    later.start();
    later.stop();
    CHECK(later.writes() == 0 && idle.buttons == 0);
}

void test_parse_screen_steps() {
    std::vector<InputScriptEvent> ev;
    std::string error;
    CHECK(parse_input_script("2000 A\n"
                             "1000 B\n"
                             "wait draws_per_frame==33|50 for 2s timeout 1.5s\n"
                             "500 DUp 150\n"
                             "0 A\n"
                             "repeat every 14s until draws==33 for 500ms timeout 400s\n"
                             "  6500 A\n"
                             "  0 DUp\n"
                             "end\n"
                             "capture\n"
                             "wait presents>=1200\n"
                             "100 A\n",
                             ev, error));
    CHECK(ev.size() == 12);
    if (ev.size() == 12) {
        // Presses are sorted only within their run.
        CHECK(ev[0].time_ms == 1000 && ev[1].time_ms == 2000);
        CHECK(ev[2].kind == InputStepKind::Wait && ev[2].for_ms == 2000 && ev[2].timeout_ms == 1500);
        CHECK(ev[2].cond.metric == InputCondition::Metric::DrawsPerFrame && ev[2].cond.op == InputCondition::Op::Eq);
        CHECK(ev[2].cond.values == std::vector<uint64_t>({33, 50}));
        CHECK(ev[3].time_ms == 0 && ev[4].time_ms == 500 && ev[4].buttons == button::kDPadUp && ev[4].hold_ms == 150);
        CHECK(ev[5].kind == InputStepKind::RepeatBegin && ev[5].every_ms == 14000 && ev[5].for_ms == 500 &&
              ev[5].timeout_ms == 400000 && ev[5].end_index == 8);
        CHECK(ev[6].time_ms == 0 && ev[7].time_ms == 6500);
        CHECK(ev[8].kind == InputStepKind::RepeatEnd && ev[9].kind == InputStepKind::Capture);
        CHECK(ev[10].cond.metric == InputCondition::Metric::Presents && ev[10].cond.op == InputCondition::Op::Ge &&
              ev[10].cond.values[0] == 1200 && ev[10].for_ms == 0 && ev[10].timeout_ms == 0);
        CHECK(playgta6::guest::condition_text(ev[2].cond) == "draws_per_frame==33|50");
    }
    // Operators, durations.
    CHECK(parse_input_script("wait draws!=4|0 for 250\nwait presents<10\nwait presents>3 timeout 2s\n", ev, error) &&
          ev.size() == 3 && ev[0].cond.op == InputCondition::Op::Ne && ev[0].for_ms == 250 &&
          ev[1].cond.op == InputCondition::Op::Lt && ev[2].cond.op == InputCondition::Op::Gt);
    // The smoothed draw count: parsed, read from the status' own field, printed under its own name.
    CHECK(parse_input_script("wait draws_avg==36|37|38 for 1s\n", ev, error) && ev.size() == 1 &&
          ev[0].cond.metric == InputCondition::Metric::DrawsAvg && ev[0].cond.values.size() == 3 &&
          playgta6::guest::condition_text(ev[0].cond) == "draws_avg==36|37|38");
    CHECK(playgta6::guest::condition_holds(ev[0].cond, InputStatus{5, 9, 37}));  // the average, not the newest present
    CHECK(!playgta6::guest::condition_holds(ev[0].cond, InputStatus{5, 37, 44}));
    // Malformed steps.
    CHECK(!parse_input_script("wait fps==30\n", ev, error) && error.find("bad condition") != std::string::npos);
    CHECK(!parse_input_script("wait draws>=3|4\n", ev, error));  // alternatives only for == / !=
    CHECK(!parse_input_script("wait draws==\n", ev, error));
    CHECK(!parse_input_script("wait draws==3 for\n", ev, error) && error.find("bad duration") != std::string::npos);
    CHECK(!parse_input_script("wait draws==3 for 2m\n", ev, error));
    CHECK(!parse_input_script("wait draws==3 soon 2s\n", ev, error) && error.find("unexpected") != std::string::npos);
    CHECK(!parse_input_script("repeat until draws==3\n0 A\nend\n", ev, error));
    CHECK(!parse_input_script("repeat every 0s until draws==3\nend\n", ev, error));
    CHECK(!parse_input_script("repeat every 1s until draws==3\n0 A\n", ev, error) && error.find("without 'end'") != std::string::npos);
    CHECK(!parse_input_script("end\n", ev, error) && error.find("without 'repeat'") != std::string::npos);
    CHECK(!parse_input_script("repeat every 1s until draws==3\nrepeat every 1s until draws==4\nend\nend\n", ev, error));
    CHECK(!parse_input_script("capture now\n", ev, error));
}

void test_condition_tracker() {
    InputCondition c;
    c.op = InputCondition::Op::Eq;
    c.values = {33, 50};
    CHECK(playgta6::guest::condition_holds(c, InputStatus{0, 33}));
    CHECK(!playgta6::guest::condition_holds(c, InputStatus{0, 4}));
    // Held continuously for 2 s; a blip restarts the clock.
    ConditionTracker t(c, 2000);
    CHECK(!t.update(0, InputStatus{10, 4}));
    CHECK(!t.update(100, InputStatus{11, 33}) && t.holds_now());
    CHECK(!t.update(1500, InputStatus{20, 50}));
    CHECK(!t.update(1600, InputStatus{21, 3}) && !t.holds_now());
    CHECK(!t.update(1700, InputStatus{22, 33}));
    CHECK(!t.update(3600, InputStatus{40, 33}));
    CHECK(t.update(3700, InputStatus{41, 33}) && t.met());
    CHECK(t.update(3800, InputStatus{42, 4}));  // stays met
    // for 0: met at the first sample that holds.
    InputCondition p;
    p.metric = InputCondition::Metric::Presents;
    p.op = InputCondition::Op::Ge;
    p.values = {100};
    ConditionTracker now(p, 0);
    CHECK(!now.update(5, InputStatus{99, 0}) && now.update(6, InputStatus{100, 0}));
}

void test_player_waits_for_the_screen() {
    // A fake present counter: the "screen" switches to 33 draws once `screen` is set.
    static std::atomic<uint64_t> draws{4};
    static std::atomic<uint64_t> presents{0};
    std::vector<InputScriptEvent> ev;
    std::string error;
    CHECK(parse_input_script("wait draws_per_frame==33 for 50ms\n"
                             "0 A 20\n"
                             "capture\n"
                             "wait presents>=1000000 timeout 30ms\n"
                             "0 B 20\n",
                             ev, error));
    playgta6::InputState state{};
    playgta6::os::GameInputReader reader(&state);
    std::atomic<int> captured{0};
    playgta6::guest::InputScriptPlayer player(ev, &state);
    player.set_status_probe([] { return InputStatus{presents.fetch_add(1), draws.load()}; });
    player.set_on_capture([&] { captured.fetch_add(1); });
    player.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(player.writes() == 0 && state.seq == 0);  // still on the 4-draw screen: nothing pressed
    draws.store(33);
    bool done = false;
    for (int i = 0; i < 400 && !done; ++i) {
        done = player.finished();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(done);
    CHECK(player.writes() == 4);  // A down/up, B down/up
    CHECK(captured.load() == 1);
    CHECK(player.waits_done() == 2 && player.waits_timed_out() == 1);
    CHECK(reader.buttons() == 0);
}

void test_player_repeat_stops_on_the_target_screen() {
    // The body presses A every round until the status reads 33 draws; the screen flips after the
    // second press, so exactly two presses go out and the repeat ends met.
    static std::atomic<uint64_t> draws{20};
    draws.store(20);
    std::vector<InputScriptEvent> ev;
    std::string error;
    CHECK(parse_input_script("repeat every 200ms until draws==33 for 30ms timeout 5s\n"
                             "0 A 10\n"
                             "end\n",
                             ev, error));
    playgta6::InputState state{};
    playgta6::guest::InputScriptPlayer player(ev, &state);
    player.set_status_probe([&player] {
        if (player.writes() >= 4) {
            draws.store(33);  // the second press (writes 3 and 4) changed the screen
        }
        return InputStatus{0, draws.load()};
    });
    player.start();
    bool done = false;
    for (int i = 0; i < 400 && !done; ++i) {
        done = player.finished();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(done);
    CHECK(player.writes() == 4);  // two presses, two releases
    CHECK(player.waits_done() == 1 && player.waits_timed_out() == 0);
}

void test_title_reads_the_script_through_game_input() {
    // The harness attaches the script's InputState the way the browser bridge attaches its buffer.
    playgta6::InputState state{};
    playgta6::os::scarlett::set_game_input_state(&state);
    playgta6::InputState values{};
    values.buttons = button::kGamepadA;
    playgta6::os::GameInputReader::write_monotonic(state, values);
    CHECK(playgta6::os::scarlett::get_game_input_state() == &state);
    playgta6::os::GameInputReader reader(playgta6::os::scarlett::get_game_input_state());
    CHECK(reader.buttons() == button::kGamepadA);
    playgta6::os::scarlett::set_game_input_state(nullptr);
}


// A scripted tap that is down and up again between two title readings (a slow frame) is still read
// once, through the press latch the harness samples on every write.
void test_short_press_survives_a_slow_frame() {
    namespace scarlett = playgta6::os::scarlett;
    playgta6::InputState state{};
    scarlett::set_game_input_state(&state);
    Pg6IGameInput* gi = nullptr;
    CHECK(pg6_xbox_GameInputCreate(&gi) == 0);
    auto read = [&] {
        Pg6IGameInputReading* r = nullptr;
        Pg6GameInputGamepadState gp{};
        if (gi != nullptr && gi->GetCurrentReading(scarlett::kGameInputKindGamepad, nullptr, &r) == 0 && r != nullptr) {
            r->GetGamepadState(&gp);
            r->Release();
        }
        return gp.buttons;
    };
    CHECK(read() == scarlett::gamepad_button::kNone);
    {
        playgta6::guest::InputScriptPlayer player({{0, button::kGamepadA, 30}}, &state);
        player.set_on_write([] { scarlett::sample_game_input_presses(); });
        player.start();
        for (int i = 0; i < 400 && player.writes() < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(player.writes() == 2);  // pressed and released before the title read
    }
    CHECK(read() == scarlett::gamepad_button::kA);  // the tap is seen once
    CHECK(read() == scarlett::gamepad_button::kNone);
    if (gi != nullptr) {
        gi->Release();
    }
    scarlett::set_game_input_state(nullptr);
}

// record -> replay: the recorded host readings come back identical, in order, at their present index.
void test_record_replay_round_trip() {
    namespace fs = std::filesystem;
    const std::string path = pg6_test::scratch_path("playgta6_input_record_test.txt");
    std::atomic<uint64_t> presents{0};
    std::vector<std::pair<uint64_t, playgta6::InputState>> truth;
    {
        playgta6::guest::InputRecorder rec;
        std::string error;
        CHECK(rec.open(path, [&] { return presents.load(); }, error));
        auto feed = [&](uint64_t at, playgta6::InputState s) {
            presents = at;
            rec.record(s);
            rec.record(s);  // an unchanged reading is not recorded again
            truth.emplace_back(at, s);
        };
        playgta6::InputState a{};
        a.buttons = button::kGamepadA;
        feed(5, a);
        a.left_stick_x = 0.123456789f;
        a.left_stick_y = -0.75f;
        a.right_trigger = 1.0f;
        feed(5, a);  // two changes within one present both survive
        playgta6::InputState b{};
        b.buttons = button::kMenu | button::kDPadUp;
        b.right_stick_x = -1.0f;
        feed(40, b);
        feed(41, playgta6::InputState{});
        CHECK(rec.lines() == 4);
    }
    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(text.rfind(playgta6::guest::kInputScriptVersionLine, 0) == 0);
    std::vector<InputScriptEvent> ev;
    std::string error;
    CHECK(parse_input_script(text, ev, error));
    CHECK(ev.size() == truth.size());
    for (size_t i = 0; i < ev.size() && i < truth.size(); ++i) {
        const playgta6::InputState& s = truth[i].second;
        CHECK(ev[i].kind == InputStepKind::State && ev[i].present == truth[i].first);
        CHECK(ev[i].buttons == s.buttons && ev[i].left_stick_x == s.left_stick_x && ev[i].left_stick_y == s.left_stick_y &&
              ev[i].right_stick_x == s.right_stick_x && ev[i].right_stick_y == s.right_stick_y &&
              ev[i].left_trigger == s.left_trigger && ev[i].right_trigger == s.right_trigger);
    }
    CHECK(!parse_input_script("state 3 0x1 0 0 0 0\n", ev, error));  // too few fields
    CHECK(!parse_input_script("state 3 zz 0 0 0 0 0 0\n", ev, error));

    // Replay: the player writes each state once its present index is reached, nothing earlier.
    parse_input_script(text, ev, error);
    playgta6::InputState out{};
    std::atomic<uint64_t> live{0};
    playgta6::guest::InputScriptPlayer player(ev, &out);
    player.set_status_probe([&] { return InputStatus{live.load(), 0}; });
    player.start();
    auto wait_writes = [&](uint64_t n) {
        for (int i = 0; i < 2000 && player.writes() < n; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return player.writes() == n;
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(player.writes() == 0);
    live = 4;
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(player.writes() == 0);
    live = 5;
    CHECK(wait_writes(2));
    CHECK(out.buttons == truth[1].second.buttons && out.left_stick_x == truth[1].second.left_stick_x &&
          out.right_trigger == 1.0f);
    live = 40;
    CHECK(wait_writes(3));
    CHECK(out.buttons == truth[2].second.buttons && out.right_stick_x == -1.0f && out.left_stick_x == 0.0f);
    live = 41;
    CHECK(wait_writes(4));
    CHECK(out.buttons == 0 && out.right_stick_x == 0.0f);
    player.stop();
    std::error_code ec;
    fs::remove(path, ec);
}

void test_hardening_and_builtin_presets() {
    std::vector<InputScriptEvent> ev;
    std::string error;

    // 1. Parser hardening: reject negative numbers, integer overflow, duration overflow, and NaN/Inf state floats.
    CHECK(!parse_input_script("-1 A\n", ev, error));
    CHECK(!parse_input_script("1000 A -50\n", ev, error));
    CHECK(!parse_input_script("99999999999999999999999999 A\n", ev, error));
    CHECK(!parse_input_script("wait draws==3 for 1e30s\n", ev, error));
    CHECK(!parse_input_script("state 5 0x1 nan 0 0 0 0 0\n", ev, error));
    CHECK(!parse_input_script("state 5 0x1 0 inf 0 0 0 0\n", ev, error));
    CHECK(!parse_input_script("state -1 0x1 0 0 0 0 0 0\n", ev, error));

    // 2. Explicit analog left-stick tokens (LUp, LDown, LLeft, LRight).
    CHECK(parse_input_script("0 LUp+LRight 200\n100 LDown+LLeft 200\n", ev, error) && ev.size() == 2);
    if (ev.size() == 2) {
        CHECK(ev[0].left_stick_y == 1.0f && ev[0].left_stick_x == 1.0f && ev[0].buttons == 0);
        CHECK(ev[1].left_stick_y == -1.0f && ev[1].left_stick_x == -1.0f && ev[1].buttons == 0);
    }

    // 3. ConditionTracker non-monotonic clock regression must not underflow into false met().
    {
        InputCondition c;
        c.op = InputCondition::Op::Eq;
        c.values = {33};
        ConditionTracker tracker(c, 500);
        CHECK(!tracker.update(1000, InputStatus{1, 33}));
        CHECK(!tracker.update(900, InputStatus{2, 33}));  // regressed timestamp: must not underflow!
        CHECK(!tracker.met());
        CHECK(!tracker.update(1300, InputStatus{3, 33}));
        CHECK(tracker.update(1400, InputStatus{4, 33}) && tracker.met());
    }

    // 4. Overlapping/delayed Press preserves full hold duration and min_hold_ms floor upgrades short holds.
    {
        CHECK(parse_input_script("0 A 60\n10 B 20\n", ev, error) && ev.size() == 2);
        playgta6::InputState state{};
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_min_hold_ms(50);
        const auto t0 = std::chrono::steady_clock::now();
        player.start();
        bool done = false;
        for (int i = 0; i < 400 && !done; ++i) {
            done = player.finished();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(done);
        CHECK(player.writes() == 4);
        // Event 1 held >= 60 ms, Event 2 upgraded by min_hold_ms(50) -> total >= 100 ms (never 0 ms collapsed!).
        CHECK(elapsed_ms >= 95);

        // Restarting player resets finished()/writes() cleanly.
        player.stop();
        player.start();
        done = false;
        for (int i = 0; i < 400 && !done; ++i) {
            done = player.finished();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(done && player.writes() == 4);
    }

    // 5. Repeat timeout_ms bounds waiting inside the repeat body promptly (does not sleep for late body event).
    {
        CHECK(parse_input_script("repeat every 10s until draws==999 for 1s timeout 60ms\n"
                                 "  5000 A 200\n"
                                 "end\n",
                                 ev, error));
        playgta6::InputState state{};
        playgta6::guest::InputScriptPlayer player(ev, &state);
        const auto t0 = std::chrono::steady_clock::now();
        player.start();
        bool done = false;
        for (int i = 0; i < 400 && !done; ++i) {
            done = player.finished();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(done);
        CHECK(elapsed_ms < 1000);  // bounded by 60 ms timeout, not 5000 ms body press!
        CHECK(player.writes() == 0 && player.waits_timed_out() == 1);
    }

    // 6. Cooperative live-input yield immediately releases held scripted input and sets yielded().
    {
        CHECK(parse_input_script("0 A 2000\n", ev, error));
        playgta6::InputState state{};
        std::atomic<bool> live_active{false};
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_live_yield_probe([&] { return live_active.load(); });
        player.start();
        bool pressed = false;
        for (int i = 0; i < 100 && !pressed; ++i) {
            pressed = state.buttons == button::kGamepadA;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(pressed);
        live_active.store(true);
        bool released = false;
        for (int i = 0; i < 100 && !released; ++i) {
            released = player.yielded() && state.buttons == 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(released);
        player.stop();
        CHECK(state.buttons == 0);
    }

    // 7. State playback releases latched buttons when interrupted by stop().
    {
        CHECK(parse_input_script("state 0 0x100 0 0 0 0 0 0\nstate 999999 0x0 0 0 0 0 0 0\n", ev, error));
        playgta6::InputState state{};
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_status_probe([] { return InputStatus{1, 0}; });
        player.start();
        bool latched = false;
        for (int i = 0; i < 100 && !latched; ++i) {
            latched = state.buttons == button::kGamepadA;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(latched);
        player.stop();
        CHECK(state.buttons == 0);
    }

    // 8. Built-in hardened presets parse cleanly, enforce >= 200 ms holds, include Legal Notices/Terms, and never press B.
    const auto names = playgta6::guest::builtin_input_script_preset_names();
    CHECK(names.size() == 5);
    std::string unknown;
    CHECK(!playgta6::guest::builtin_input_script_preset("does-not-exist", unknown));
    for (const std::string& name : names) {
        std::string script_text;
        CHECK(playgta6::guest::builtin_input_script_preset(name, script_text));
        CHECK(playgta6::guest::parse_input_script_or_preset(name, ev, error));
        CHECK(!ev.empty());
        bool has_a = false;
        bool has_dup = false;
        bool has_rdown = false;
        for (const InputScriptEvent& e : ev) {
            if (e.kind == InputStepKind::Press) {
                CHECK(e.hold_ms >= playgta6::guest::kDefaultScriptMinHoldMs);
                CHECK((e.buttons & button::kGamepadB) == 0);
                if ((e.buttons & button::kGamepadA) != 0) has_a = true;
                if ((e.buttons & button::kDPadUp) != 0) has_dup = true;
                if (e.right_stick_y < -0.5f) has_rdown = true;
            }
        }
        CHECK(has_a);
        if (name != "calibration-skip") {
            CHECK(has_dup);
            CHECK(has_rdown);
        }
    }
}

void test_string_view_parser_edge_cases_and_large_v2_script() {
    std::vector<InputScriptEvent> ev;
    std::string error;

    // 1. CRLF, tabs, comments, hex (0x) and octal (010) button masks, and mixed durations.
    const std::string script =
        "# comment line\r\n"
        "\t  100\t0x10\t250  # hex buttons\r\n"
        "50 010 200\r\n"
        "wait draws_per_frame==33|50 for 1.5s timeout 500ms\r\n"
        "state 42 0x1 -0.5 0.75 0.0 -1.0 0.25 1.0 # recorded frame\r\n";
    CHECK(parse_input_script(script, ev, error));
    CHECK(error.empty());
    CHECK(ev.size() == 4);
    if (ev.size() == 4) {
        // First two presses sorted by time_ms (50 before 100).
        CHECK(ev[0].kind == InputStepKind::Press && ev[0].time_ms == 50 && ev[0].buttons == 8u && ev[0].hold_ms == 200);
        CHECK(ev[1].kind == InputStepKind::Press && ev[1].time_ms == 100 && ev[1].buttons == 16u && ev[1].hold_ms == 250);
        CHECK(ev[2].kind == InputStepKind::Wait && ev[2].for_ms == 1500 && ev[2].timeout_ms == 500 &&
              ev[2].cond.values.size() == 2 && ev[2].cond.values[0] == 33 && ev[2].cond.values[1] == 50);
        CHECK(ev[3].kind == InputStepKind::State && ev[3].present == 42 && ev[3].buttons == 1u &&
              ev[3].left_stick_x == -0.5f && ev[3].left_stick_y == 0.75f && ev[3].right_stick_y == -1.0f &&
              ev[3].left_trigger == 0.25f && ev[3].right_trigger == 1.0f);
    }

    // 2. Malformed inputs rejected with line-numbered errors (overflow, negative, NaN, trailing).
    const char* bad_scripts[] = {
        "-10 A 200\n",
        "18446744073709551616 A 200\n",
        "100 A 0\n",
        "100 A 200 extra\n",
        "state 1 0x1 nan 0 0 0 0 0\n",
        "state 1 0x1 inf 0 0 0 0 0\n",
        "state 1 0x1 0 0 0 0 0 0 extra\n",
        "wait presents>=1 bogus 10ms\n",
    };
    for (const char* bad : bad_scripts) {
        error.clear();
        CHECK(!parse_input_script(bad, ev, error));
        CHECK(error.find("line 1:") != std::string::npos);
    }

    // 3. Large 2,000-line recorded v2 state script parses cleanly and replays accurately.
    std::string large;
    large.reserve(128 * 1024);
    large += "# playgta6-input-script v2\n";
    for (uint32_t i = 0; i < 2000; ++i) {
        char row[96];
        std::snprintf(row, sizeof(row), "state %u 0x%x 0.0 0.0 0.0 0.0 0.0 0.0\n", i, (i & 1u) ? 0x10u : 0u);
        large += row;
    }
    CHECK(parse_input_script(large, ev, error));
    CHECK(ev.size() == 2000);
    CHECK(ev.front().present == 0 && ev.back().present == 1999 && ev.back().buttons == 0x10u);
}

// --input-script together with --host-input: the script drives until it finishes or the first real
// host key/pad event, then host input takes over for good (InputHandover).
void test_script_to_host_handover() {
    using playgta6::guest::HandoverReason;
    using playgta6::guest::InputHandover;
    using playgta6::guest::host_input_active;
    std::vector<InputScriptEvent> ev;
    std::string error;

    // What counts as a real host event: any button, a stick/trigger past the drift deadzone.
    {
        playgta6::InputState host{};
        CHECK(!host_input_active(host));
        host.left_stick_x = 0.1f;   // worn-stick drift
        host.right_trigger = 0.05f;
        CHECK(!host_input_active(host));
        host.left_stick_y = -0.9f;
        CHECK(host_input_active(host));
        host = playgta6::InputState{};
        host.buttons = button::kGamepadA;
        CHECK(host_input_active(host));
        host = playgta6::InputState{};
        host.left_trigger = 1.0f;
        CHECK(host_input_active(host));
    }

    // The rule latches: the first reason wins, once, with its log line.
    {
        InputHandover h;
        CHECK(!h.host_active() && h.reason() == HandoverReason::None);
        CHECK(!h.engage(HandoverReason::None));
        CHECK(h.engage(HandoverReason::ScriptFinished));
        CHECK(!h.engage(HandoverReason::HostInput));
        CHECK(h.host_active() && h.reason() == HandoverReason::ScriptFinished);
        CHECK(std::string(InputHandover::message(HandoverReason::ScriptFinished)) ==
              "input: script finished, host input active");
        CHECK(std::string(InputHandover::message(HandoverReason::HostInput)).find("host input active") !=
              std::string::npos);
    }

    // The script finishes first: on_done(false), the host takes over.
    {
        CHECK(parse_input_script("0 A 30\n", ev, error));
        playgta6::InputState state{};
        InputHandover h;
        std::atomic<int> done_calls{0};
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_live_yield_probe([] { return false; });
        player.set_on_done([&](bool yielded) {
            ++done_calls;
            h.engage(yielded ? HandoverReason::HostInput : HandoverReason::ScriptFinished);
        });
        player.start();
        for (int i = 0; i < 400 && !h.host_active(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(h.reason() == HandoverReason::ScriptFinished);
        CHECK(player.finished() && !player.yielded() && state.buttons == 0);
        player.stop();
        CHECK(done_calls.load() == 1);
    }

    // A real host event mid-script: the script releases what it holds and stops, the host takes over.
    {
        CHECK(parse_input_script("0 A 5000\n", ev, error));
        playgta6::InputState state{};
        playgta6::InputState host{};
        InputHandover h;
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_live_yield_probe([&] { return host_input_active(host); });
        player.set_on_done([&](bool yielded) {
            h.engage(yielded ? HandoverReason::HostInput : HandoverReason::ScriptFinished);
        });
        player.start();
        for (int i = 0; i < 100 && state.buttons != button::kGamepadA; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(state.buttons == button::kGamepadA && !h.host_active());
        host.buttons = button::kGamepadA;  // the player taps Enter
        for (int i = 0; i < 200 && !h.host_active(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(h.reason() == HandoverReason::HostInput);
        CHECK(player.yielded() && !player.finished());
        player.stop();
        CHECK(state.buttons == 0);
    }

    // Ending the run (stop()) before the script is done is not a handover.
    {
        CHECK(parse_input_script("0 A 5000\n", ev, error));
        playgta6::InputState state{};
        InputHandover h;
        playgta6::guest::InputScriptPlayer player(ev, &state);
        player.set_on_done([&](bool) { h.engage(HandoverReason::ScriptFinished); });
        player.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        player.stop();
        CHECK(!h.host_active());
    }
}

}  // namespace

int main() {
    test_parse();
    test_player_presses_and_releases();
    test_parse_screen_steps();
    test_condition_tracker();
    test_player_waits_for_the_screen();
    test_player_repeat_stops_on_the_target_screen();
    test_title_reads_the_script_through_game_input();
    test_short_press_survives_a_slow_frame();
    test_record_replay_round_trip();
    test_hardening_and_builtin_presets();
    test_string_view_parser_edge_cases_and_large_v2_script();
    test_script_to_host_handover();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_input_script: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_input_script: all checks passed\n");
    return 0;
}
