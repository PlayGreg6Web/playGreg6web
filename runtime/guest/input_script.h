#pragma once

// Scripted controller input for the native boot harness (`playgta6_boot --input-script <file>`).
//
// A test tool, not an input source of the runtime: it writes timed button states into the same
// playgta6::InputState the browser's input bridge fills, so the title reads them through the
// unchanged GameInput adapter. Without the option nothing is pressed.
//
// Script format, one event per line (blank lines and `#` comments ignored):
//
//     <time_ms> <buttons> [hold_ms]
//
// `time_ms` counts from the start of the player; `buttons` is `+`-separated names (A, B, X, Y,
// LB, RB, Menu, View, LS, RS; DUp, DDown, DLeft, DRight the D-pad; Up, Down, Left, Right push the
// left stick via movement bits; LUp, LDown, LLeft, LRight push the analog left stick directly;
// RUp, RDown, RLeft, RRight push the right stick fully; LT, RT pull a trigger fully)
// or a number (hex with 0x) of
// playgta6::os::input_button bits; `hold_ms`
// (default 100) is how long the buttons stay down before they are released.
//
// Screen-synchronised steps (R40): a run that is slower than usual (a payload GPU capture, a busy
// machine) shifts every screen, so wall-clock presses land on the wrong one. These steps follow the
// live present counters instead (the newest `present_samples` entry, guest::present_status()):
//
//     wait <cond> [for <dur>] [timeout <dur>]
//         Blocks until <cond> has held continuously for <dur> (default 0: once), or <timeout>
//         passed (default none; the script then goes on and logs the timeout). The time of every
//         later press counts from the moment the wait ended.
//     repeat every <dur> until <cond> [for <dur>] [timeout <dur>]
//       <time_ms> <buttons> [hold_ms]   (times from the start of each round)
//       ...
//     end
//         Plays the body every <dur> until <cond> has held for its <dur> (or the timeout). No press
//         is sent while <cond> holds, so the body stops pressing once the target screen is up.
//     state <present> <buttons> <left_x> <left_y> <right_x> <right_y> <lt> <rt>
//         A recorded host reading (`playgta6_boot --record-input`, guest/input_record.h; the file starts
//         with `# playgta6-input-script v2`): written as the whole input state once the present counter
//         has reached <present>, and held until the next state line. <buttons> is a number (hex with
//         0x), axes and triggers are floats (sticks up = +y). Replays by present index, not wall time.
//     capture
//         Starts a deferred GPU capture here (playgta6_boot --gpu-capture-start-at-script).
//
// <cond> is one token `<metric><op><values>`: metric `draws_per_frame` (draws of the newest
// present), `draws_avg` (mean draws per present over the last second, rounded: the steady
// reading of a screen whose single-present count flickers) or `presents` (presents so far); op ==, !=, >=, <=, >, <; `==` and `!=` take
// alternatives separated by `|` (draws_per_frame==33|50: either). <dur> is `500ms`, `2s`, `1.5s`
// or plain milliseconds. Without wait/repeat steps the script plays exactly as before.
//
// Together with --host-input (docs/PLAY_LOCALLY.md) the script drives the title first and the real
// keyboard/pad takes over for the rest of the run, at whichever comes first: the script finished, or
// the first real host key/pad event (the script then releases what it holds and stops). One-way, once
// per run: see InputHandover.

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::guest {

enum class InputStepKind : uint8_t { Press, Wait, RepeatBegin, RepeatEnd, Capture, State };

struct InputCondition {
    enum class Metric : uint8_t { DrawsPerFrame, Presents, DrawsAvg };
    enum class Op : uint8_t { Eq, Ne, Ge, Le, Gt, Lt };
    Metric metric = Metric::DrawsPerFrame;
    Op op = Op::Eq;
    std::vector<uint64_t> values;  // >= 1; several only for Eq / Ne
};

// The live state a condition reads (guest::present_status() in the harness).
struct InputStatus {
    uint64_t presents = 0;
    uint64_t draws_per_frame = 0;
    uint64_t draws_avg = 0;  // mean draws per present over the last second (rounded)
};
using InputStatusProbe = std::function<InputStatus()>;

bool condition_holds(const InputCondition& cond, const InputStatus& status);
std::string condition_text(const InputCondition& cond);

// "Held continuously for `for_ms`": feed it the status at increasing times; met() once the
// condition has held from some sample through `now_ms` for at least `for_ms`.
class ConditionTracker {
public:
    ConditionTracker(const InputCondition& cond, uint64_t for_ms) : cond_(&cond), for_ms_(for_ms) {}
    // Returns met().
    bool update(uint64_t now_ms, const InputStatus& status);
    bool met() const { return met_; }
    bool holds_now() const { return holds_; }

private:
    const InputCondition* cond_;
    uint64_t for_ms_;
    bool holds_ = false;
    bool met_ = false;
    uint64_t since_ms_ = 0;
};

struct InputScriptEvent {
    uint64_t time_ms = 0;
    uint32_t buttons = 0;
    uint64_t hold_ms = 100;
    // Analog axes held for the event (up = +y, like the shared InputState); 0 when not named.
    float left_stick_x = 0.0f;  // State only (recorded readings)
    float left_stick_y = 0.0f;
    float right_stick_x = 0.0f;
    float right_stick_y = 0.0f;
    float left_trigger = 0.0f;
    float right_trigger = 0.0f;
    // Screen-synchronised steps (everything but Press).
    InputStepKind kind = InputStepKind::Press;
    InputCondition cond;      // Wait, RepeatBegin
    uint64_t for_ms = 0;      // Wait, RepeatBegin: the condition must hold this long
    uint64_t timeout_ms = 0;  // Wait, RepeatBegin: 0 = none
    uint64_t every_ms = 0;    // RepeatBegin: round period
    uint64_t present = 0;     // State: written once the present counter reaches this
    size_t end_index = 0;     // RepeatBegin: index of its RepeatEnd
};

// Minimum press hold duration recommended for 5-15 FPS browser/native menu progression.
inline constexpr uint64_t kDefaultScriptMinHoldMs = 200;

// Parses a script. Returns false with `error` set ("line N: ...") on the first malformed line.
// Presses come back sorted by time within each run between two other steps (all of them when the
// script has none).
bool parse_input_script(const std::string& text, std::vector<InputScriptEvent>& out, std::string& error);

// Built-in hardened menu -> in-game presets ("chrome-to-ingame", "menu-to-ingame",
// "chrome-menu-flow-6", "calibration-skip", "legal-notices"). All built-in presets enforce
// >= 200 ms holds, cursor-resetting Legal Notices navigation, Right-Stick Legal Terms scroll +
// checkbox acceptance, and zero unintended Back (B) presses.
std::vector<std::string> builtin_input_script_preset_names();
bool builtin_input_script_preset(const std::string& name, std::string& out_script);
bool parse_input_script_or_preset(const std::string& name_or_text,
                                  std::vector<InputScriptEvent>& out,
                                  std::string& error);

// The script -> host input handover rule (--input-script together with --host-input). The harness
// feeds the title from the script's InputState until the handover, then from the host source's.
// engage() latches the first reason, so the switch (and its log line) happens once.
enum class HandoverReason : uint8_t { None, ScriptFinished, HostInput };

// True when a real host reading (pad merged with keyboard, already focus-gated) shows deliberate
// input: any button, a stick or trigger past a deadzone that stick drift does not reach.
bool host_input_active(const playgta6::InputState& host);

class InputHandover {
public:
    // Returns true only for the call that switched to host input.
    bool engage(HandoverReason reason);
    bool host_active() const { return reason_.load() != static_cast<uint8_t>(HandoverReason::None); }
    HandoverReason reason() const { return static_cast<HandoverReason>(reason_.load()); }
    // The log line for a reason ("input: script finished, host input active").
    static const char* message(HandoverReason reason);

private:
    std::atomic<uint8_t> reason_{static_cast<uint8_t>(HandoverReason::None)};
};

// Plays events into `state` on its own thread. Each event writes its buttons, then clears them
// after its hold time. stop() (or destruction) ends playback early.
class InputScriptPlayer {
public:
    InputScriptPlayer(std::vector<InputScriptEvent> events, playgta6::InputState* state);
    ~InputScriptPlayer();
    InputScriptPlayer(const InputScriptPlayer&) = delete;
    InputScriptPlayer& operator=(const InputScriptPlayer&) = delete;

    // Live counters for wait/repeat (without one they see a zero status); the capture step's action.
    void set_status_probe(InputStatusProbe probe) { probe_ = std::move(probe); }
    void set_on_capture(std::function<void()> on_capture) { on_capture_ = std::move(on_capture); }
    // Called after every write to the state (press, release, recorded reading). The harness samples
    // the GameInput press latch here, so a press shorter than the title's frame is still read once.
    void set_on_write(std::function<void()> on_write) { on_write_ = std::move(on_write); }
    // Optional minimum press hold floor (ms) enforced for every Press step (0 = use event hold_ms).
    void set_min_hold_ms(uint64_t min_hold_ms) { min_hold_ms_ = min_hold_ms; }
    // Optional cooperative yield probe: when it returns true (live user input detected),
    // playback immediately releases any held scripted buttons/axes and stops cleanly.
    void set_live_yield_probe(std::function<bool()> probe) { live_yield_probe_ = std::move(probe); }
    // Called once on the player thread when playback ends by itself: `yielded` false = the script
    // finished, true = live_yield_probe fired. Not called after stop(). The harness switches the title
    // to host input here (InputHandover).
    void set_on_done(std::function<void(bool yielded)> on_done) { on_done_ = std::move(on_done); }
    // Log presses and wait results to stderr ("[input] <ms> ms: ...").
    void set_log(bool log) { log_ = log; }

    void start();
    void stop();
    // Button writes done so far (presses and releases).
    uint64_t writes() const { return writes_.load(); }
    // Wait / repeat steps ended so far, and how many of them by timeout.
    uint64_t waits_done() const { return waits_done_.load(); }
    uint64_t waits_timed_out() const { return waits_timed_out_.load(); }
    // True once playback reached the end of the script.
    bool finished() const { return finished_.load(); }
    // True if playback yielded early due to live_yield_probe_.
    bool yielded() const { return yielded_.load(); }

private:
    void run();
    void write(const InputScriptEvent* held);
    InputStatus status() const { return probe_ ? probe_() : InputStatus{}; }

    std::vector<InputScriptEvent> events_;
    InputStatusProbe probe_;
    std::function<void()> on_capture_;
    std::function<void()> on_write_;
    std::function<bool()> live_yield_probe_;
    std::function<void(bool)> on_done_;
    uint64_t min_hold_ms_ = 0;
    bool log_ = false;
    std::atomic<uint64_t> waits_done_{0};
    std::atomic<uint64_t> waits_timed_out_{0};
    std::atomic<bool> finished_{false};
    std::atomic<bool> yielded_{false};
    playgta6::InputState* state_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> writes_{0};
};

}  // namespace playgta6::guest
