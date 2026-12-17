// Native first-boot harness: runs a recompiled guest executable in an ordinary, debuggable host
// process through the boot sequence of guest/boot.h and writes its report.
//
//   playgta6_boot --pgim <guest.pgim> [options]
//
// tools/build_native_boot.py compiles the lifted shards of a `playgta6-recomp build --target
// native` output for the host, and links them, the generated import bridge and the registration
// table with the host runtime library and this file (defining PG6_BOOT_LINKED_GUEST, PG6_BOOT_MODULE
// and putting the build's stubs/ directory on the include path). Built without
// PG6_BOOT_LINKED_GUEST (the CMake target `playgta6_boot`) it has no lifted code and no imports:
// useful to check an image loads and see the first fault at the entry point.
//
// Options:
//   --pgim <file>        guest image (required)
//   --name <name>        main module name (default game.exe)
//   --game-dir <dir>     serve the guest's file reads (HTTPFS) from this host directory, read-only
//   --cwd <dir>          guest current directory string (default: the --game-dir path)
//   --cmdline <text>     guest command line (default: the module name)
//   --survey             unresolved imports return 0 and are listed (diagnostic, unsafe)
//   --survey-return <n>  value survey mode returns in rax instead of 0 (e.g. 1 = BOOL TRUE)
//   --max-calls <n>      stop after n dispatched calls (0 = unbounded)
//   --max-ms <n>         stop after n ms, checked at dispatches (0 = unbounded)
//   --watchdog-ms <n>    hard limit: report and terminate even without dispatches (default 0)
//   --bink-skip          dev boots: leave the guest Bink2Scarlett.dll out, the shim ends every movie at once (B4)
//   --present-interval honor|min1  title-driven present gap: honor = the title's sync interval (30 fps menus like the console), min1 = 1 vblank (default)
//   --timer-resolution 1ms|default  host timer: 1ms (default) raises the OS tick + high-resolution sleeps; default = OS tick (A/B baseline)
//   --skip-shader <hash>[,<hash>]  native executor: skip every draw / dispatch of these shaders (diagnostic; counted as `quarantined` in the drop table)
//   --watch-pipeline <hash>[,<hash>]  repeatable: always track these shaders (VS / FS / CS; each value is the pack / native hash or the DXIL id) in the boot report's `pipeline_draws` table, even outside its top-K, and log each one's first executed draw / dispatch; the table lists per hash the draws / dispatches executed, skipped by reason (pipeline_failed / pipeline_pending / quarantined / invalid_bind_group) and the first / last present index; every row lists its `dxil_ids`
//   --auto-quarantine <path>  native executor: load <path> as a skip list and append every shader whose pipeline creation failed (pipeline_failed) to it, so later runs of the title skip it; delete the file to reset
//   --skip-shader-file <path>  same, one `<hash> [reason] [issue]` per line; the repo list runtime/gpu/native_exec/shader_quarantine.txt is loaded too when present (--no-quarantine-list skips it)
//   --profile-guest[=hz] opt-in sampling profiler (Windows, default 1000 Hz): suspends each guest thread, maps the host RIP and stack to
//                        lifted functions (sub_<guest VA>) / runtime / OS and writes `guest_profile` (flat + inclusive top-N per thread)
//                        into the boot report plus <report>.guest-profile.collapsed.txt (flamegraph.pl input); with
//                        --live-executor / --window the executor's pump thread is sampled too (thread_id 4294901761)
//   --profile-split-ms <ms>[,<ms>]  with --profile-guest: also write one collapsed file per time window
//                        (<report>.guest-profile.<from>-<to>ms.collapsed.txt, the last one <from>-endms), split at these run
//                        times in ms since launch (window = [from, to); the first starts at --profile-start-ms; at most 64 points)
//   --no-present-pacing  presents do not wait for the 60 Hz vblank (benchmarks; gpu/present_pacing.h)
//   --dynamic-descriptors  boot option `dynamic_descriptors`: per-draw index chains / dyn_heap view (#2419, N4)
//   --flush-full         CPU-visible buffer flush compares every buffer / uniform range at every
//                        submission (the pre-#1963 behaviour; A/B runs)
//   --flush-crosscheck [n]  compare every one and count any the write-tracking index would have
//                        skipped although it changed (gpu_work.flush_crosscheck_misses; diagnostic);
//                        with n, only every n-th flush (the others run indexed and are timed)
//   --no-xmem-shared-pages  physical pages mapped at several addresses get per-address copies
//                        (the pre-O36 behaviour; A/B runs, os/xbox_scarlett.h)
//   --stack <bytes>      guest stack size (default: the image's SizeOfStackReserve)
//   --host-stack-mb <n>  host stack of the boot thread (default 4096: lifted guest calls nest
//                        host calls, so deep guest recursion needs a deep host stack)
//   --report <file>      JSON report path (default boot-report.json)
//   --summary <file>     also write the text summary there (it always goes to stderr)
//   --import-trace <file> write every import call (sequence, thread, DLL!symbol, rcx rdx r8 r9
//                        [rsp+0x28]) there, up to --import-trace-limit calls (default 200000)
//   --browser-profile  (or PG6_BROWSER_PROFILE=1) every knob in guest/browser_profile.h at its browser-fitting value; flags and env vars you set win; report browser_profile
//   --dstorage-workers <n>  DirectStorage (XCRDAPI) worker threads, 1..16 (default 1)
//   --bcpack-tables <file>  BCPack format tables for DirectStorage texture requests (default: the
//                        PLAYGTA6_BCPACK_TABLES environment variable; none = BCPack requests fail
//                        E_NOTIMPL). User-supplied, never shipped: docs/BCPACK.md
//   --console-mode <n>   console-mode registry value the title reads to pick its console type
//                        (default 0x60 = Xbox Series X; 0 = leave it unset)
//   --sandbox-id <text>  Xbox Live sandbox the emulated console reports (default RETAIL, a retail
//                        console; "" = none: XSystemGetXboxLiveSandboxId fails with E_NOTIMPL)
//   --user-age-group <unknown|child|teen|adult>  the local user's age group XUserGetAgeGroup
//                        reports (default unknown: no account data offline)
//   --save-dir <dir>     host directory of the local XGameSave store (default pg6-saves in the
//                        working directory); saves persist there between runs, no cloud sync
//   --gpu-capture <file> write the GPU command stream of the first frames there as a .pg6trace
//                        plus <file>.json (gpu/frame_capture.h); data payloads are omitted
//   --audio-dump <file.wav>  write the stereo float32 48 kHz mix (os/audio_downmix) to a WAV file, max 10 minutes
//   --audio-mmcss <pro-audio|audio|off>  render-thread MMCSS class for --audio-out (env PLAYGTA6_AUDIO_MMCSS;
//                        default pro-audio); the audio_out report block carries mmcss_mode / mmcss_registered
//   --audio-out          play the stereo mix live (Windows WASAPI shared mode, default render endpoint);
//                        off by default; no device = warning only; underruns are counted in the report
//   --gpu-capture-frames <n>  frames to capture (default 10)
//   --gpu-capture-thin-uploads <n>  with payloads: keep only every nth write of a texture/buffer > 4 MiB
//   --gpu-capture-payloads    keep WriteBuffer / WriteTexture / shader payloads in the capture
//   --gpu-capture-start-ms <n>  start the capture's frames late, n ms after boot (gpu/frame_capture.h
//                        "Late start"); objects and the newest writes are kept, commands dropped
//   --gpu-capture-start-at-script  start the capture's frames at the input script's `capture` step
//   --live-digest <file>  (with --window, tools/live_vs_replay.py) per-frame replay digests of the live executor
//   --screenshot-at N[,N...]  with --window / --live-executor: save those present indices (0-based; NOT milliseconds -- a boot
//                presents a few thousand frames, boot-report present_pacing.presents) as PNG; F12 saves the current frame
//   --screenshot-dir <dir>  where the PNGs go (default %LOCALAPPDATA%\playgta6\screenshots; run_native_boot.py uses <run>/screenshots)
//   --dump-targets-at N[,N...] [--dump-targets-dir D]  (with --window / --live-executor) at those presents write every render
//                target and dispatch-written storage texture of the frame as PNG + index.txt (value stats, draws run / skipped
//                per pass) into D/present-N (default <screenshot dir>/targets; gpu/native_exec/target_dump_model.h)
//   --dump-targets-only none|colour|depth|storage|bound|run-end[,...]  with --dump-targets-at: copy only those kinds of
//                targets (default all; a full 3D frame has hundreds, `depth` or `none` keeps the dumped frame light)
//   --dump-probe all|0xHASH[,...]  with --dump-targets-at: occlusion-count those pipelines' draws as run and with
//                depth / stencil Always and no writes (coverage of the vertex stage) into D/present-N/probes.txt
//   --dump-inputs 0xHASH[,...]  with --dump-targets-at: copy what the first draws of those pipelines read (vertex /
//                index / indirect / bind group buffers) into D/present-N/inputs.txt + inputs/ (local files); the item
//                `indirect` reads back the arguments of every indirect draw of the frame (EMPTY when it draws nothing)
//   --present-mode auto|fifo|mailbox|immediate / --max-fps N (0 = off)  with --window: surface present mode, host-side cap
//   --overlay            (with --window) start with the on-screen stats overlay on (F3 toggles it, rebindable [hotkeys] overlay; gpu/native_exec/overlay_model.h)
//   --show-target <selector>  (with --window) present a render target / texture instead of the swapchain image (read-only; Ctrl+F7 mip, Ctrl+F8 layer, Ctrl+F9/F10 target, rebindable in keymap.ini [hotkeys]; gpu/native_exec/show_target_model.h)
//   --window-script <script>  (with --window) timed resize / minimize / restore / fullscreen / probe actions (gpu/native_exec/window_script.h)
//   --no-fragment-binding-shift  (with --window / --live-executor) keep the fragment @group(0) numbering of a
//                        pack translated before #1868 instead of renumbering those stages from @binding(128)
//   --live-executor [--window-size WxH]  the same live path as --window (LivePump + native executor, the guest's GPU stream,
//                        --live-digest / --screenshot-at / --gpu-validation / gpu_time / --gpu-capture / --host-input), but
//                        presenting into the executor's offscreen swapchain texture (same format, size and blit): no window.
//   --gpu-time-per-dispatch  (with --window) SLOW, diagnosis only: end and begin the compute pass around every dispatch (and the render pass at every draw batch of another pipeline) so each shader's GPU time is measured alone; the boot report's gpu_time.top / top_by_max name the heaviest shaders (the TDR suspects). Output unchanged; up to 2048 passes per submit are timed
//   --reorder-measure  (with --window / --live-executor) measurement only, #663: count the compute / render passes a dependency-checked reordering window would remove (gpu/native_exec/reorder_window_model.h); the executor stats' reorder_window block (total and heavy frames). Nothing is reordered
//   --gpu-time-split / --gpu-time-log <file>  (with --window) time each pipeline inside a pass (timestamps at every pipeline change); one cumulative gpu_time line per second (tools/gpu_time_top.py --log ... --phase NAME=A-B)
//   --window [--window-size WxH]  live play: hand the GPU packet stream to the native Dawn executor
//                        (docs/NATIVE_EXECUTOR_DESIGN.md) on its own thread and present to a window.
//                        Only in builds with -DPLAYGTA6_NATIVE_EXECUTOR=ON. Works together with
//                        --gpu-capture and --host-input (keyboard only while the window has focus).
//                        Closing the window stops the boot cleanly (normal report, stop_requested).
//   --dump-on-fault      also write a minidump (<report dir>/guest-fault-*.dmp) on a guest fault; host faults and
//                        the watchdog always write one (Windows). With --watchdog-ms this is the hang dump.
//   --no-dump-guest-memory  minidumps hold host threads only. Default: every guest thread's stack from rsp up
//                        (max 1 MiB each) and +-64 KiB around each saved register that points into the arena
//                        (max 256 MiB in all) are added, so guest frames and heap objects can be read back
//   --arena-log-limit <n>     address-space events kept in the report log (default 4096)
//   --no-tls-callbacks / --no-entry / --quiet
//
// Exit code: the BootStatus (0 = the guest exited; its own exit code is in the report),
// 9 = host fault inside guest code (access violation, illegal instruction, stack overflow, ...),
// 10 = watchdog, 64 = usage error. Host faults and the watchdog write the report like any other
// outcome before the process terminates: execution cannot continue after a host fault.
//
// Address space: lifted code addresses guest memory through __playgta6_guest_base (identity in
// the current lifter). The harness touches the process arena first so it can claim its guest
// address space before anything else maps there, and reports whether the placement is identity.
// The harness executable itself must not sit inside the guest range (the game wants
// 0x1'4000'0000, MSVC's default EXE base): build_native_boot.py links it at a high base.

#include <algorithm>
#include <deque>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include "guest/fault_gate.h"
#include <exception>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <unordered_map>
#include <vector>

#include "gpu/d3d12_guest_resources.h"
#include "os/host_alloc_tags.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/rt_arena.h"
#include "gpu/rt_bvh_builder_bridge.h"
#include "gpu/binding_fallbacks.h"
#include "gpu/descriptor_heap.h"
#include "gpu/drop_table.h"
#include "gpu/indirect_skip_table.h"
#include "gpu/pipeline_draw_table.h"
#include "gpu/pipeline_prewarm_host.h"
#include "gpu/gpu_time.h"
#include "gpu/present_pacing.h"
#include "gpu/d3d12_xs_exports.h"
#include "gpu/d3d12_xs_xbox.h"
#include "gpu/frame_capture.h"
#include "gpu/small_texture_pool.h"
#include "gpu/storage_texture_census.h"
#include "gpu/texture_budget.h"
#include "guest/browser_profile.h"
#include "guest/com_bridge.h"
#include "guest/guest_callbacks.h"
#include "guest/host_input.h"
#include "guest/host_probe.h"
#include "guest/hw_watch.h"
#include "guest/input_record.h"
#include "gpu/native_exec/pipe_budget_model.h"
#include "gpu/native_exec/present_model.h"
#include "gpu/native_exec/screenshot_model.h"
#include "gpu/native_exec/show_target_model.h"
#include "gpu/native_exec/dispatch_watch_model.h"
#include "gpu/native_exec/shader_quarantine.h"
#include "gpu/native_exec/shader_workers.h"
#include "gpu/native_exec/compile_cap_model.h"
#include "os/process_memory.h"
#include "gpu/native_exec/target_dump_model.h"
#ifdef PLAYGTA6_NATIVE_EXECUTOR
#include "gpu/native_exec/blob_cache.h"
#include "gpu/native_exec/live_pump.h"
#include "gpu/native_exec/native_executor.h"
namespace playgta6::gpu::native_exec {
bool prewarm_compile_headroom() noexcept;
}
#endif
#include "guest/input_script.h"
#include "guest/profile_windows.h"
#include "guest/keymap.h"
#include "guest/stop_message.h"
#include "gpu/gpu_va_watch.h"
#include "os/guest_heap.h"
#include "os/host_sleep.h"
#include "guest/boot.h"
#include "guest/minidump.h"
#include "os/httpfs_mailbox.h"
#include "os/image_loader.h"
#include "os/audio_report.h"
#include "os/audio_out.h"
#include "os/audio_out_wasapi.h"
#include "os/audio_wav_dump.h"
#include "os/bcpack.h"
#include "os/os_shim.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_middleware.h"
#include "os/xbox_scarlett.h"
#include "os/xgameruntime_provider.h"
#include "os/xgamesave_local.h"
#include "os/xbox_scarlett_guest.h"
#include "wasm_boot.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#include "guest/minidump_writer.h"
#include "guest/exit_backstop.h"
#include "guest/terminate_hook.h"
#else
#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#endif

#ifdef PG6_BOOT_LINKED_GUEST
#include "pg6_import_thunks.h"
#ifndef PG6_BOOT_MODULE
#define PG6_BOOT_MODULE main
#endif
#define PG6_CAT2(a, b) a##b
#define PG6_CAT(a, b) PG6_CAT2(a, b)
extern "C" const Pg6LiftedFunctionEntry PG6_CAT(__playgta6_lifted_functions_, PG6_BOOT_MODULE)[];
extern "C" const int64_t PG6_CAT(__playgta6_lifted_function_count_, PG6_BOOT_MODULE);
static_assert(sizeof(Pg6ImportThunk) == sizeof(Pg6BootImport), "import table layout");
static_assert(offsetof(Pg6ImportThunk, thunk) == offsetof(Pg6BootImport, thunk), "import table layout");
static_assert(offsetof(Pg6ImportThunk, shim) == offsetof(Pg6BootImport, shim), "import table layout");
#endif

#ifdef PG6_BOOT_PROGRAM
#include "guest/program_loader.h"
extern "C" const Pg6Program pg6_program;  // pg6_program.cpp of the program build
#endif

// Build metadata written by tools/build_native_boot.py beside the harness (build-info.json has the same
// content). Absent when the harness is built by hand.
#if defined(__has_include)
#if __has_include("pg6_build_info.h")
#include "pg6_build_info.h"
#endif
#endif
#ifndef PG6_BUILD_INFO_JSON
#define PG6_BUILD_INFO_JSON "{\"source_commit\": null}"
#endif

namespace {

using namespace playgta6;

constexpr int kExitUsage = 64;
constexpr int kExitHostFault = 9;
constexpr int kExitWatchdog = 10;

struct Options {
    std::string pgim;
    std::string program_dir;  // program builds: <out> of build-program
    std::string name = "game.exe";
    std::string game_dir;
    std::string cwd;
    std::string cmdline;
    bool survey = false;
    uint64_t max_calls = 0;
    uint64_t survey_return = 0;
    uint64_t max_ms = 0;
    uint64_t watchdog_ms = 0;
    uint64_t stack = 0;
    uint64_t host_stack_mb = 4096;
    std::string report = "boot-report.json";
    std::string summary;
    std::string import_trace;  // --import-trace: names + arguments of every import call
    uint64_t import_trace_limit = 200000;
    uint64_t dstorage_workers = 1;  // --dstorage-workers: DirectStorage worker threads (1..16)
    std::string bcpack_tables;      // --bcpack-tables: user-supplied BCPack table file (os/bcpack.h)
    uint64_t arena_log_limit = 4096;  // --arena-log-limit
    uint64_t console_mode = playgta6::guest::kConsoleModeSeriesX;
    std::string sandbox_id = "RETAIL";  // --sandbox-id ("" = no sandbox)
    std::string user_age_group = "unknown";  // --user-age-group
    std::string save_dir;                    // --save-dir
    std::string gpu_capture;          // --gpu-capture: .pg6trace path
    uint64_t gpu_capture_frames = 10;
    bool gpu_capture_payloads = false;
    uint64_t gpu_capture_thin_uploads = 0;
    uint64_t gpu_capture_start_ms = 0;    // --gpu-capture-start-ms: late start (0 = from boot)
    bool gpu_capture_start_at_script = false;  // --gpu-capture-start-at-script
    bool native_pipelines = false;  // d3d12 DeviceOptions::refuse_native_pipelines = false
    bool fence_lag = false;         // d3d12 DeviceOptions::fence_publish_lag = true (#663)
    bool eager_gpu_objects = false; // d3d12 DeviceOptions::defer_gpu_objects = false
    std::string profile;            // --profile: per-thread host PC samples (Windows)
    uint64_t profile_interval_us = 2000;  // --profile-interval-us
    bool profile_guest = false;           // --profile-guest[=hz]: per-function flat + inclusive guest profile (report guest_profile + collapsed stacks)
    uint64_t profile_guest_hz = 1000;
    uint64_t profile_start_ms = 0;        // --profile-start-ms: sample only from this time on (a screen's window)
    std::vector<uint64_t> profile_split_ms;  // --profile-split-ms: extra collapsed-stack files per time window
    std::string audio_dump;         // --audio-dump: WAV of the stereo mix
    std::string audio_mmcss;        // --audio-mmcss / PLAYGTA6_AUDIO_MMCSS (empty = default)
    bool audio_out = false;         // --audio-out: live WASAPI playback of the stereo mix
    std::string dump_pipelines;     // --dump-pipelines: d3d12 DeviceOptions::dump_dir (any dir outside a repo checkout)
    std::string pipeline_warm_list; // --pipeline-warm-list: warm list file ("off" disables; default per title under the cache dir)
    std::string window_script;      // --window-script <script>
    bool reorder_measure = false;  // --reorder-measure: reordering-window census in the executor stats (#663)
    bool gpu_time_per_dispatch = false;  // --gpu-time-per-dispatch: a pass per dispatch / draw batch, per-shader GPU time (slow, diagnosis only)
    bool gpu_time_split = false;    // --gpu-time-split: per-pipeline GPU timing inside a pass (native executor)
    std::string gpu_time_log;       // --gpu-time-log <file>: with --window, a gpu_time snapshot line per second
    std::string live_digest;        // --live-digest <file>: per-frame replay digests from the live executor
    std::string dawn_cache;         // --dawn-cache: Dawn blob cache root ("off" disables; default <PLAYGTA6_DATA_ROOT>/dawn-cache, else %LOCALAPPDATA%/playgta6/dawn-cache)
    uint64_t dawn_cache_max_mb = 8192;  // --dawn-cache-max-mb: LRU cap of the title's cache directory (0 = unbounded)
    std::string pipeline_replay;    // --pipeline-replay <file|off>: pipeline descriptor replay file (default beside the Dawn cache)
    int64_t pipeline_replay_threads = -1;  // --pipeline-replay-threads N: background replay builders (default 2, 0 = record only)
    int64_t compile_concurrency = -1;      // --compile-concurrency N: most pipeline compiles at once (0 = not bounded; default from RAM)
    uint64_t pipeline_wait_ns = playgta6::gpu::native_exec::kDefaultPipeWaitFrameNs;  // --pipeline-wait-ms
    uint64_t pipeline_wait_fullscreen_ns = playgta6::gpu::native_exec::kDefaultPipeWaitFullscreenNs;
    bool no_async_pipelines = false;    // --no-async-pipelines: live executor creates pipelines synchronously
    std::string shader_pack;        // --shader-pack: WGPK whose keys resolve pipeline stages
    bool gpu_validation = false;    // --gpu-validation: strict Dawn validation in the live executor
    int64_t submit_budget_ms = -1;  // --submit-budget-ms N: per-submit GPU time budget (ExecutorOptions::submit_budget_ns; 0 off, -1 default)
    int64_t submit_worst_budget_ms = -1;  // --submit-worst-budget-ms N: per-submit recent-worst-case GPU time budget (ExecutorOptions::submit_worst_budget_ns; 0 off, -1 default)
    int64_t gpu_stall_ms = -1;      // --gpu-stall-ms N: the GPU completed nothing for N ms = a stall (0 off, -1 PG6_GPU_STALL_MS / 10 s default)
    std::string gpu_stall_action;   // --gpu-stall-action stop|recover|report: what a stall does (default stop: fault kind gpu_stall; recover forces the device-loss recovery)
    int64_t compute_pass_max_dispatches = -1;  // --compute-pass-max-dispatches N: end a compute pass after N dispatches (ExecutorOptions::compute_pass_max_dispatches; 0 off, -1 default)
    int64_t submit_max_passes = -1;    // --submit-max-passes N: submit at a pass boundary after N passes (ExecutorOptions::submit_max_passes; 0 off, -1 default)
    int64_t submit_max_dispatches = -1; // --submit-max-dispatches N: ... after N direct dispatches (ExecutorOptions::submit_max_dispatches; 0 off, -1 default)
    int64_t submit_max_indirect = -1;  // --submit-max-indirect N: ... after N indirect dispatches / draws (ExecutorOptions::submit_max_indirect; 0 off, -1 default)
    bool recovery_journal_offthread = false;  // --recovery-journal-offthread / PG6_RECOVERY_JOURNAL_OFFTHREAD=1: journal copies on the stall watcher thread
    int64_t recovery_journal_cap_mb = -1;  // --recovery-journal-cap-mb N / PG6_RECOVERY_JOURNAL_CAP_MB: opt-in cap of the device-loss journal (0 / -1 = off; not in --browser-profile)
    bool dawn_trim = true;          // --dawn-trim on|off: trim Dawn's unused pooled heaps (ExecutorOptions::dawn_trim, on by default)
    bool breadcrumbs = false;       // --breadcrumbs: GPU pass-finished markers, read back at a device loss (ExecutorOptions::breadcrumbs)
    bool split_passes = false;      // --split-passes / --no-split-passes: one command buffer per pass (ExecutorOptions::split_passes, off by default)
    bool usage_snapshots = false;   // --usage-snapshots / --no-usage-snapshots: usage-scope snapshots (ExecutorOptions::usage_snapshots, off by default)
    bool gpu_error_scopes = false;  // --gpu-error-scopes: attribute device errors (phase, present, shader hashes) in the report
    bool live_executor = false;     // --live-executor: --window's live path into the offscreen swapchain (no window)
    // --no-fragment-binding-shift: keep a pre-#1868 pack's fragment @group(0) numbering (see
    // gpu::shift_legacy_fragment_bindings); by default the live executor renumbers those stages.
    bool fragment_binding_shift = true;
    bool window = false;            // --window: live GPU stream to the native executor (PLAYGTA6_NATIVE_EXECUTOR builds)
    std::string show_target;        // --show-target <selector>
    playgta6::gpu::native_exec::ShaderQuarantine quarantine;  // --skip-shader / --skip-shader-file / repo list
    std::string auto_quarantine;  // --auto-quarantine <path>
    bool no_quarantine_list = false;  // --no-quarantine-list
    bool overlay = false;           // --overlay: start with the stats overlay on (F3 toggles)
    uint32_t window_width = 1280, window_height = 720;  // --window-size WxH
    playgta6::gpu::native_exec::PresentChoice present_mode = playgta6::gpu::native_exec::PresentChoice::Auto;  // --present-mode
    uint32_t max_fps = 0;           // --max-fps: host-side present cap (0 = off)
    std::vector<uint64_t> screenshot_at;  // --screenshot-at: present indices saved as PNG (F12 always works)
    std::vector<uint64_t> dump_targets_at;  // --dump-targets-at: presents whose render / storage targets are dumped
    std::string dump_targets_dir;   // --dump-targets-dir
    uint32_t dump_targets_kinds = playgta6::gpu::native_exec::kDumpAll;  // --dump-targets-only
    bool dump_probe_all = false;    // --dump-probe all
    std::vector<uint64_t> dump_probe;  // --dump-probe 0x<hash>,...: draws of the dumped presents to probe
    std::vector<uint64_t> dump_inputs;  // --dump-inputs 0x<hash>,...: draws of the dumped presents whose inputs are copied
    std::string screenshot_dir;           // --screenshot-dir (empty: %LOCALAPPDATA%/playgta6/screenshots)
    bool host_input = false;        // --host-input: real XInput pad + keyboard (guest/host_input.h)
    std::string keymap_file;        // --keymap: key/mouse rebinding file for --host-input (guest/keymap.h)
    std::string record_input;       // --record-input: write the real --host-input readings (guest/input_record.h)
    std::string input_script;      // --input-script: timed controller buttons (guest/input_script.h)
    std::string watch_gpu_va;       // --watch-gpu-va: GPU address ranges to report references to (gpu/gpu_va_watch.h)
    std::vector<uint64_t> watch_pipeline;  // --watch-pipeline <hash|dxil id>[,...] (repeatable): always tracked in `pipeline_draws`
    std::vector<uint64_t> watch_dispatch;  // its cs:0x<hash> entries: dispatches to log (native_exec/dispatch_watch_model.h)
    // --wgpu-features: pso::WgpuFeature bits of the WebGPU device that replays the run. The bridge
    // picks texture formats (and whether guest texels can be uploaded as they are) by them; the
    // default is the browser player's negotiated set (boot::kDefaultWasmWgpuFeatures).
    uint64_t wgpu_features = playgta6::boot::kDefaultWasmWgpuFeatures;
    bool tls_callbacks = true;
    bool entry = true;
    bool quiet = false;
    std::string record_indirect_targets;  // --record-indirect-targets <file>
    bool dump_on_fault = false;  // --dump-on-fault: also write a minidump on a guest fault
    bool dump_guest_memory = true;  // --no-dump-guest-memory: host-only minidumps
    bool fault_record = true;    // --no-fault-record: no fault_record / entry ring (benchmarks)
    std::vector<std::string> probe_specs;  // --probe SPEC (repeatable), --probe-file FILE (one spec per line)
    std::string probe_out;                 // --probe-out FILE (default <report>.probe.jsonl)
    std::vector<playgta6::guest::WatchRange> watch;  // --watch-guest-va <addr>[:len] (repeatable)
    std::vector<playgta6::guest::HwWatchSpec> hw_watch;  // --hw-watch [name=]ADDR[,OFF...][:LEN] (up to 4)
    std::string hw_watch_out;                             // --hw-watch-out FILE (default <report>.hwwatch.jsonl)
    bool present_honor_interval = false;  // --present-interval honor|min1 (default min1)
    bool bink_skip = false;  // --bink-skip: BootConfig::bink_skip (guest/bink_skip.h)
    bool test_stall = false;  // --test-stall: test seam, the boot thread hangs once the boot is active
    bool test_stall_report = false;  // --test-stall-report: also hang the report path (exit backstop, 2 s)
    bool present_pacing = true;  // O36: --no-present-pacing turns it off (benchmarks)
    bool dynamic_descriptors = true;   // --dynamic-descriptors / --no-dynamic-descriptors (default on)
    bool dynamic_descriptors_explicit = false;
    uint32_t dynamic_descriptors_mb = 2048;  // --dynamic-descriptors-mb N (lazy-grown 4x512 MiB cap, 0 = bridge default)
    bool dynamic_descriptors_mb_explicit = false;
    uint32_t gpu_budget_mb = 0;  // --gpu-budget-mb N (0 = native 3 GiB / 60% VRAM default; 768 MiB under --browser-profile)
    bool browser_profile = false;  // --browser-profile / PG6_BROWSER_PROFILE=1: browser-fitting values for the knobs in guest/browser_profile.h
    std::vector<std::string> flags_seen;  // every option as given, so the profile can tell an explicit flag from a default
};

Options g_options;
std::string g_minidump_path;  // set once a fault minidump was written (recorded in fault_record)
std::string g_guest_profile_json;  // --profile-guest: set by finish_profile, injected into the boot report
std::atomic<bool> g_finishing{false};
guest::FaultGate g_report_gate;  // who owns the final report (fault, stop or normal end)
// Claims the report: true for the first caller. Another thread parks (the owner writes the report
// and ends the process; the exit backstop covers an owner that hangs); the owner itself (a fault
// inside its own report path) gets false and must end the process without reporting again.
bool claim_report() {
    if (g_finishing.exchange(true)) return false;
    g_report_gate.try_claim();
    return true;
}
int g_result = 0;

void usage() {
    std::fprintf(stderr,
                 "usage: playgta6_boot --pgim <guest.pgim> [--name <exe>] [--game-dir <dir>] [--cwd <dir>]\n"
                 "                     [--cmdline <text>] [--survey] [--max-calls N] [--max-ms N]\n"
                 "                     [--watchdog-ms N] [--stack BYTES] [--host-stack-mb N]\n"
                 "                     [--report <file>] [--summary <file>] [--no-tls-callbacks]\n"
                 "                     [--profile-guest[=hz]] [--profile-start-ms N] [--profile-split-ms <ms>[,<ms>]]\n"
                 "                     [--no-entry] [--quiet] [--no-fault-record] [--dump-on-fault] [--no-dump-guest-memory] [--watch-guest-va <addr>[:len]] [--probe ADDR[:name][:args=N][:ret][:mem=REG+OFF,LEN][:when=REG+OFF,MIN][:caller=ADDR]] [--probe-file FILE] [--probe-out FILE] [--hw-watch [name=]ADDR[,OFF...][:LEN]] [--hw-watch-out FILE] [--record-indirect-targets <file>] [--no-present-pacing] [--dynamic-descriptors|--no-dynamic-descriptors] [--dynamic-descriptors-mb N] [--no-xmem-shared-pages] [--flush-full|--flush-crosscheck [n]]\n"
                 "                     [--gpu-capture <file> [--gpu-capture-frames N] [--gpu-capture-payloads]\n"
                 "                      [--gpu-capture-start-ms N | --gpu-capture-start-at-script]]\n"
                 "                     [--native-pipelines] [--fence-lag] [--eager-gpu-objects]\n"
                 "                     [--dump-pipelines <dir outside the repo, or under work/>]\n"
                 "                     [--pipeline-warm-list <file|off>] [--watch-pipeline <hash|dxil-id>[,...]]...\n"
                 "                     [--dawn-cache <dir|off>] [--dawn-cache-max-mb N] [--no-async-pipelines]\n"
                 "                     [--pipeline-replay <file|off>] [--pipeline-replay-threads N] [--compile-concurrency N]\n"
                 "                     [--pipeline-wait-ms N|inf] [--pipeline-wait-fullscreen-ms N|inf] [--submit-budget-ms N] [--submit-worst-budget-ms N]\n"
                 "                     [--gpu-stall-ms N] [--gpu-stall-action stop|recover|report]\n"
                 "                     [--compute-pass-max-dispatches N] [--submit-max-passes N] [--submit-max-indirect N] [--submit-max-dispatches N] [--breadcrumbs]\n"
                 "                     [--dawn-trim on|off] [--recovery-journal-cap-mb N] [--recovery-journal-offthread]\n"
                 "                     [--shader-pack <file.wgsl.pack>] [--input-script <file>] [--host-input]\n"
                 "                     [--record-input <file>] [--keymap <file>]\n"
                 "                     [--wgpu-features <mask>] [--audio-dump <file.wav>] [--audio-out]\n"
                 "                     [--audio-mmcss pro-audio|audio|off]\n"
                 "                     [--bcpack-tables <file>] [--browser-profile]\n"
                 "                     [--watch-gpu-va <0xA-0xB|0xA+SIZE|textures:WxH[/WxH]|cs:0xHASH>[,...]]\n");
}

bool read_file_text(const char* path, std::string* out) {
    out->clear();
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
#ifdef _WIN32
    const bool seek_ok = _fseeki64(f, 0, SEEK_END) == 0;
    const int64_t end_pos = seek_ok ? _ftelli64(f) : -1;
    if (end_pos >= 0 && _fseeki64(f, 0, SEEK_SET) == 0) {
#else
    const bool seek_ok = fseeko(f, 0, SEEK_END) == 0;
    const int64_t end_pos = seek_ok ? static_cast<int64_t>(ftello(f)) : -1;
    if (end_pos >= 0 && fseeko(f, 0, SEEK_SET) == 0) {
#endif
        const size_t size = static_cast<size_t>(end_pos);
        out->resize(size);
        const size_t got = size != 0 ? std::fread(out->data(), 1, size, f) : 0;
        const bool ok = got == size && !std::ferror(f);
        std::fclose(f);
        if (!ok) {
            out->clear();
        }
        return ok;
    }
    char chunk[16384];
    while (true) {
        const size_t got = std::fread(chunk, 1, sizeof(chunk), f);
        if (got != 0) {
            out->append(chunk, got);
        }
        if (got < sizeof(chunk)) {
            break;
        }
    }
    const bool ok = !std::ferror(f);
    std::fclose(f);
    if (!ok) {
        out->clear();
    }
    return ok;
}

bool parse_u64(const char* text, uint64_t& out) {
    char* end = nullptr;
    out = std::strtoull(text, &end, 0);
    return end != text && *end == '\0';
}

// guest/browser_profile.h: the effective settings (also the report's `browser_profile` block). Set by parse().
std::string g_browser_profile_json = playgta6::guest::browser_profile::report_json(false, "", nullptr, 0);

void set_env_value(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// --browser-profile / PG6_BROWSER_PROFILE=1: every knob in kKnobs gets its browser-fitting value unless the user set it
// (flag given, env var set). A new knob gets a row there and a branch here.
void apply_browser_profile(Options& o) {
    namespace bp = playgta6::guest::browser_profile;
    const bool from_env = bp::env_truthy(std::getenv("PG6_BROWSER_PROFILE"));
    if (!o.browser_profile && !from_env) return;
    const char* from = o.browser_profile ? "flag" : "env";
#ifdef PLAYGTA6_NATIVE_EXECUTOR
    const playgta6::gpu::native_exec::ExecutorOptions native_defaults{};
#endif
    std::vector<bp::Applied> applied;
    for (const bp::Knob& k : bp::kKnobs) {
        const std::string_view key = k.key;
        const char* env_value = k.env != nullptr ? std::getenv(k.env) : nullptr;
        const bool flag_given = k.flag != nullptr &&
                                std::find(o.flags_seen.begin(), o.flags_seen.end(), k.flag) != o.flags_seen.end();
        const bool is_explicit = flag_given || (env_value != nullptr && *env_value != '\0');
        bp::Applied a;
        a.knob = &k;
        if (key == "dstorage_workers") {
            a.res = bp::resolve(k, static_cast<int64_t>(o.dstorage_workers), is_explicit);
            o.dstorage_workers = static_cast<uint64_t>(a.res.effective);
        } else if (key == "shader_workers") {
            a.res = bp::resolve(
                k, playgta6::gpu::native_exec::shader_worker_count(std::thread::hardware_concurrency(), env_value), is_explicit);
            if (a.res.source == bp::Source::Profile) set_env_value(k.env, std::to_string(a.res.effective));
        } else if (key == "pipeline_replay_threads") {
            a.res = bp::resolve(k, o.pipeline_replay_threads >= 0 ? o.pipeline_replay_threads : 2, is_explicit);
            if (a.res.source == bp::Source::Profile) o.pipeline_replay_threads = a.res.effective;
        } else if (key == "submit_max_passes" || key == "submit_max_indirect") {
            const bool passes = key == "submit_max_passes";
            int64_t& field = passes ? o.submit_max_passes : o.submit_max_indirect;
#ifdef PLAYGTA6_NATIVE_EXECUTOR
            const int64_t native = passes ? native_defaults.submit_max_passes : native_defaults.submit_max_indirect;
#else
            const int64_t native = k.value;
#endif
            a.res = bp::resolve(k, field >= 0 ? field : native, is_explicit);
            if (a.res.source == bp::Source::Profile) field = a.res.effective;
        } else if (key == "compile_concurrency") {
            // 0 = not bounded: above any cap, so it is lowered (reported as `before` 0).
            const uint32_t cap = playgta6::gpu::native_exec::resolve_compile_cap(
                                     o.compile_concurrency, env_value, playgta6::os::total_physical_bytes()).cap;
            a.res = bp::resolve(k, cap == 0 ? playgta6::gpu::native_exec::kCompileCapMax : cap, is_explicit);
            a.res.before = cap;
            if (a.res.source == bp::Source::Profile) o.compile_concurrency = a.res.effective;
        } else if (key == "dawn_trim") {
            a.res = bp::resolve(k, o.dawn_trim ? 1 : 0, is_explicit);
            if (a.res.source == bp::Source::Profile) o.dawn_trim = a.res.effective != 0;
        } else if (key == "alias_share") {
            // The executor reads PG6_ALIAS_SHARE itself (any value but "0" = on), so the profile sets the env var.
#ifdef PLAYGTA6_NATIVE_EXECUTOR
            const int64_t native = native_defaults.alias_share_copies ? 1 : 0;
#else
            const int64_t native = 0;
#endif
            const int64_t current = env_value != nullptr && *env_value != '\0' ? (*env_value == '0' ? 0 : 1) : native;
            a.res = bp::resolve(k, current, is_explicit);
            if (a.res.source == bp::Source::Profile) set_env_value(k.env, std::to_string(a.res.effective));
        } else {
            a.res.source = bp::Source::Unwired;
        }
        applied.push_back(a);
        std::fprintf(stderr, "[harness] browser profile: %s %lld -> %lld (%s)\n", k.key, static_cast<long long>(a.res.before),
                     static_cast<long long>(a.res.effective), bp::source_name(a.res.source));
    }
    g_browser_profile_json = bp::report_json(true, from, applied.data(), applied.size());
}

bool parse(int argc, char** argv, Options& o) {
    struct StringOpt {
        std::string_view flag;
        std::string Options::* member;
    };
    static constexpr StringOpt kStringOpts[] = {
        {"--pgim", &Options::pgim},
        {"--name", &Options::name},
        {"--game-dir", &Options::game_dir},
        {"--cwd", &Options::cwd},
        {"--program-dir", &Options::program_dir},
        {"--cmdline", &Options::cmdline},
        {"--report", &Options::report},
        {"--summary", &Options::summary},
        {"--import-trace", &Options::import_trace},
        {"--gpu-capture", &Options::gpu_capture},
        {"--sandbox-id", &Options::sandbox_id},
        {"--dump-pipelines", &Options::dump_pipelines},
        {"--shader-pack", &Options::shader_pack},
        {"--pipeline-warm-list", &Options::pipeline_warm_list},
        {"--dawn-cache", &Options::dawn_cache},
        {"--pipeline-replay", &Options::pipeline_replay},
        {"--live-digest", &Options::live_digest},
        {"--gpu-time-log", &Options::gpu_time_log},
        {"--window-script", &Options::window_script},
        {"--input-script", &Options::input_script},
        {"--record-input", &Options::record_input},
        {"--keymap", &Options::keymap_file},
        {"--watch-gpu-va", &Options::watch_gpu_va},
        {"--user-age-group", &Options::user_age_group},
        {"--profile", &Options::profile},
        {"--save-dir", &Options::save_dir},
        {"--audio-dump", &Options::audio_dump},
        {"--audio-mmcss", &Options::audio_mmcss},
        {"--bcpack-tables", &Options::bcpack_tables},
        {"--record-indirect-targets", &Options::record_indirect_targets},
    };
    struct U64Opt {
        std::string_view flag;
        uint64_t Options::* member;
    };
    static constexpr U64Opt kU64Opts[] = {
        {"--max-calls", &Options::max_calls},
        {"--max-ms", &Options::max_ms},
        {"--watchdog-ms", &Options::watchdog_ms},
        {"--stack", &Options::stack},
        {"--host-stack-mb", &Options::host_stack_mb},
        {"--survey-return", &Options::survey_return},
        {"--import-trace-limit", &Options::import_trace_limit},
        {"--console-mode", &Options::console_mode},
        {"--gpu-capture-frames", &Options::gpu_capture_frames},
        {"--gpu-capture-thin-uploads", &Options::gpu_capture_thin_uploads},
        {"--arena-log-limit", &Options::arena_log_limit},
        {"--gpu-capture-start-ms", &Options::gpu_capture_start_ms},
        {"--dstorage-workers", &Options::dstorage_workers},
        {"--profile-interval-us", &Options::profile_interval_us},
        {"--profile-start-ms", &Options::profile_start_ms},
        {"--wgpu-features", &Options::wgpu_features},
    };

    for (int i = 1; i < argc; ++i) {
        const char* raw_arg = argv[i];
        const std::string_view a(raw_arg);
        auto value = [&](const char*& out) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", raw_arg);
                return false;
            }
            out = argv[++i];
            return true;
        };
        const char* v = nullptr;
        if (a.size() > 2 && a[0] == '-') o.flags_seen.emplace_back(a);
        if (a == "--browser-profile") {
            o.browser_profile = true;
        } else if (a == "--survey") {
            o.survey = true;
        } else if (a == "--no-tls-callbacks") {
            o.tls_callbacks = false;
        } else if (a == "--no-entry") {
            o.entry = false;
        } else if (a == "--quiet") {
            o.quiet = true;
        } else if (a == "--dump-on-fault") {
            o.dump_on_fault = true;
        } else if (a == "--no-dump-guest-memory") {
            o.dump_guest_memory = false;
        } else if (a == "--no-fault-record") {
            o.fault_record = false;
        } else if (a == "--watch-guest-va" && i + 1 < argc) {
            playgta6::guest::WatchRange r;
            if (!playgta6::guest::parse_watch_spec(argv[++i], &r)) return false;
            o.watch.push_back(r);
        } else if (a == "--probe" && i + 1 < argc) {
            playgta6::guest::ProbeSpec ps;
            std::string perr;
            if (!playgta6::guest::parse_probe_spec(argv[++i], &ps, &perr)) {
                std::fprintf(stderr, "--probe %s: %s\n", argv[i], perr.c_str());
                return false;
            }
            o.probe_specs.push_back(argv[i]);
        } else if (a == "--probe-file" && i + 1 < argc) {
            std::ifstream pf(argv[++i]);
            if (!pf) {
                std::fprintf(stderr, "--probe-file: cannot open %s\n", argv[i]);
                return false;
            }
            std::string line;
            while (std::getline(pf, line)) {
                std::string_view sv(line);
                const size_t hash = sv.find('#');
                if (hash != std::string_view::npos) sv = sv.substr(0, hash);
                while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) sv.remove_suffix(1);
                const size_t b0 = sv.find_first_not_of(" \t");
                if (b0 == std::string_view::npos) continue;
                sv.remove_prefix(b0);
                playgta6::guest::ProbeSpec ps;
                std::string perr;
                if (!playgta6::guest::parse_probe_spec(sv, &ps, &perr)) {
                    std::fprintf(stderr, "--probe-file %s: '%.*s': %s\n", argv[i], static_cast<int>(sv.size()),
                                 sv.data(), perr.c_str());
                    return false;
                }
                o.probe_specs.emplace_back(sv);
            }
        } else if (a == "--probe-out" && i + 1 < argc) {
            o.probe_out = argv[++i];
        } else if (a == "--hw-watch" && i + 1 < argc) {
            playgta6::guest::HwWatchSpec hs;
            std::string herr;
            if (!playgta6::guest::parse_hw_watch_spec(argv[++i], &hs, &herr) ||
                o.hw_watch.size() >= playgta6::guest::kHwWatchSlots) {
                std::fprintf(stderr, "--hw-watch '%s': %s\n", argv[i], herr.empty() ? "at most 4 slots" : herr.c_str());
                return false;
            }
            o.hw_watch.push_back(std::move(hs));
        } else if (a == "--hw-watch-out" && i + 1 < argc) {
            o.hw_watch_out = argv[++i];
        } else if (a == "--bink-skip") {
            o.bink_skip = true;
        } else if (a == "--present-interval" && i + 1 < argc) {
            const std::string_view val(argv[++i]);
            if (val != "honor" && val != "min1") return false;
            o.present_honor_interval = val == "honor";
        } else if (a == "--timer-resolution" && i + 1 < argc) {
            const std::string_view val(argv[++i]);
            if (val != "1ms" && val != "default") return false;
            playgta6::os::host_sleep::set_mode(val == "1ms" ? playgta6::os::host_sleep::Mode::OneMs
                                                            : playgta6::os::host_sleep::Mode::Default);
        } else if (a == "--profile-guest" || a.rfind("--profile-guest=", 0) == 0) {
            o.profile_guest = true;
            if (a.size() > 15) {
                if (!parse_u64(raw_arg + 16, o.profile_guest_hz) || o.profile_guest_hz == 0) return false;
            }
        } else if (a == "--profile-split-ms" && i + 1 < argc) {
            if (!playgta6::guest::parse_profile_splits(argv[++i], o.profile_split_ms)) {
                std::fprintf(stderr, "--profile-split-ms: <ms>[,<ms>] (at most %zu points)\n",
                             playgta6::guest::kMaxProfileSplits);
                return false;
            }
        } else if (a == "--no-present-pacing") {
            o.present_pacing = false;
        } else if (a == "--dynamic-descriptors") {
            o.dynamic_descriptors = true;
            o.dynamic_descriptors_explicit = true;
        } else if (a == "--no-dynamic-descriptors") {
            o.dynamic_descriptors = false;
            o.dynamic_descriptors_explicit = true;
        } else if (a == "--dynamic-descriptors-mb" && i + 1 < argc) {
            uint64_t mb = 0;
            if (!parse_u64(argv[++i], mb) || mb > 4096) return false;
            o.dynamic_descriptors_mb = static_cast<uint32_t>(mb);
            o.dynamic_descriptors_mb_explicit = true;
        } else if (a == "--gpu-budget-mb" && i + 1 < argc) {
            uint64_t mb = 0;
            if (!parse_u64(argv[++i], mb) || mb > 65536) return false;
            o.gpu_budget_mb = static_cast<uint32_t>(mb);
        } else if (a == "--flush-full") {
            playgta6::gpu::d3d12_guest::set_flush_mode(playgta6::gpu::d3d12_guest::FlushMode::Full);
        } else if (a == "--flush-crosscheck") {
            playgta6::gpu::d3d12_guest::set_flush_mode(playgta6::gpu::d3d12_guest::FlushMode::CrossCheck);
            if (i + 1 < argc && argv[i + 1][0] >= '1' && argv[i + 1][0] <= '9') {
                playgta6::gpu::d3d12_guest::set_flush_crosscheck_every(
                    static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
            }
        } else if (a == "--no-xmem-shared-pages") {
            playgta6::os::win32::set_process_shared_zone(false);
        } else if (a == "--gpu-capture-payloads") {
            o.gpu_capture_payloads = true;
        } else if (a == "--gpu-capture-start-at-script") {
            o.gpu_capture_start_at_script = true;
        } else if (a == "--fence-lag") {
            o.fence_lag = true;
        } else if (a == "--no-fence-lag") {
            o.fence_lag = false;  // the default since #663; kept for old command lines
        } else if (a == "--eager-gpu-objects") {
            o.eager_gpu_objects = true;
        } else if (a == "--window") {
            o.window = true;
        } else if (a == "--live-executor") {
            o.live_executor = true;
        } else if (a == "--no-fragment-binding-shift") {
            o.fragment_binding_shift = false;
        } else if (a == "--gpu-validation") {
            o.gpu_validation = true;
        } else if (a == "--gpu-error-scopes") {
            o.gpu_error_scopes = true;
        } else if (a == "--submit-budget-ms" && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0) return false;
            o.submit_budget_ms = val;
        } else if (a == "--submit-worst-budget-ms" && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0) return false;
            o.submit_worst_budget_ms = val;
        } else if (a == "--gpu-stall-ms" && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0) return false;
            o.gpu_stall_ms = val;
        } else if (a == "--gpu-stall-action" && i + 1 < argc) {
            o.gpu_stall_action = argv[++i];
            if (o.gpu_stall_action != "stop" && o.gpu_stall_action != "recover" && o.gpu_stall_action != "report") return false;
        } else if (a == "--compute-pass-max-dispatches" && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0 || val > 0xffffffffll) return false;
            o.compute_pass_max_dispatches = val;
        } else if ((a == "--submit-max-passes" || a == "--submit-max-indirect" || a == "--submit-max-dispatches") && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0 || val > 0xffffffffll) return false;
            (a == "--submit-max-passes" ? o.submit_max_passes
             : a == "--submit-max-indirect" ? o.submit_max_indirect
                                            : o.submit_max_dispatches) = val;
        } else if (a == "--dawn-trim" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v != "on" && v != "off") return false;
            o.dawn_trim = v == "on";
        } else if (a == "--recovery-journal-offthread") {
            o.recovery_journal_offthread = true;
        } else if (a == "--recovery-journal-cap-mb" && i + 1 < argc) {
            char* end = nullptr;
            const long long val = std::strtoll(argv[++i], &end, 10);
            if (!end || *end || val < 0) return false;
            o.recovery_journal_cap_mb = val;
        } else if (a == "--breadcrumbs") {
            o.breadcrumbs = true;
        } else if (a == "--split-passes") {
            o.split_passes = true;
        } else if (a == "--no-split-passes") {
            o.split_passes = false;
        } else if (a == "--usage-snapshots") {
            o.usage_snapshots = true;
        } else if (a == "--no-usage-snapshots") {
            o.usage_snapshots = false;
        } else if (a == "--no-async-pipelines") {
            o.no_async_pipelines = true;
        } else if (a == "--pipeline-wait-ms" && i + 1 < argc) {
            if (!playgta6::gpu::native_exec::parse_pipe_wait_ms(argv[++i], &o.pipeline_wait_ns)) return false;
        } else if (a == "--pipeline-wait-fullscreen-ms" && i + 1 < argc) {
            if (!playgta6::gpu::native_exec::parse_pipe_wait_ms(argv[++i], &o.pipeline_wait_fullscreen_ns)) return false;
        } else if (a == "--compile-concurrency" && i + 1 < argc) {
            o.compile_concurrency = std::strtoll(argv[++i], nullptr, 10);
        } else if (a == "--pipeline-replay-threads" && i + 1 < argc) {
            o.pipeline_replay_threads = std::strtoll(argv[++i], nullptr, 10);
        } else if (a == "--dawn-cache-max-mb" && i + 1 < argc) {
            o.dawn_cache_max_mb = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--present-mode" && i + 1 < argc) {
            if (!playgta6::gpu::native_exec::parse_present_choice(argv[++i], &o.present_mode)) return false;
        } else if (a == "--screenshot-at" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::native_exec::parse_screenshot_at(argv[++i], &o.screenshot_at, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--dump-targets-at" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::native_exec::parse_screenshot_at(argv[++i], &o.dump_targets_at, &err)) {
                std::fprintf(stderr, "--dump-targets-at: %s\n", err.c_str());
                return false;
            }
        } else if (a == "--dump-targets-dir" && i + 1 < argc) {
            o.dump_targets_dir = argv[++i];
        } else if (a == "--dump-targets-only" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::native_exec::parse_dump_kinds(argv[++i], &o.dump_targets_kinds, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--dump-probe" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::native_exec::parse_dump_probe(argv[++i], &o.dump_probe_all, &o.dump_probe, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--dump-inputs" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::native_exec::parse_dump_inputs(argv[++i], &o.dump_inputs, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--test-stall") {
            o.test_stall = true;
        } else if (a == "--test-stall-report") {  // implies --test-stall
            o.test_stall = o.test_stall_report = true;
        } else if (a == "--screenshot-dir" && i + 1 < argc) {
            o.screenshot_dir = argv[++i];
        } else if (a == "--overlay") {
            o.overlay = true;
        } else if (a == "--skip-shader" && i + 1 < argc) {
            std::string err;
            if (!o.quarantine.add_list(argv[++i], &err)) {
                std::fprintf(stderr, "--skip-shader: %s\n", err.c_str());
                return false;
            }
        } else if (a == "--watch-pipeline" && i + 1 < argc) {
            std::string err;
            if (!playgta6::gpu::PipelineDrawTable::parse_hashes(argv[++i], &o.watch_pipeline, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--skip-shader-file" && i + 1 < argc) {
            const std::string path = argv[++i];
            std::string text;
            std::string err;
            const bool read_ok = read_file_text(path.c_str(), &text);
            if (!read_ok || !o.quarantine.add_text(text, false, path, &err)) {
                std::fprintf(stderr, "--skip-shader-file: %s\n", read_ok ? err.c_str() : ("cannot read " + path).c_str());
                return false;
            }
        } else if (a == "--auto-quarantine" && i + 1 < argc) {
            o.auto_quarantine = argv[++i];
            std::string text;
            if (read_file_text(o.auto_quarantine.c_str(), &text)) {  // a missing file is fine: it is created on the first failure
                std::string err;
                if (!o.quarantine.add_text(text, false, o.auto_quarantine, &err)) {
                    std::fprintf(stderr, "--auto-quarantine: %s\n", err.c_str());
                    return false;
                }
            }
        } else if (a == "--no-quarantine-list") {
            o.no_quarantine_list = true;
        } else if (a == "--show-target" && i + 1 < argc) {
            o.show_target = argv[++i];
            playgta6::gpu::native_exec::ShowTargetSpec spec;
            std::string err;
            if (!playgta6::gpu::native_exec::parse_show_target(o.show_target, &spec, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        } else if (a == "--max-fps" && i + 1 < argc) {
            char* end = nullptr;
            const unsigned long val = std::strtoul(argv[++i], &end, 10);
            if (!end || *end || val > 100000) return false;
            o.max_fps = static_cast<uint32_t>(val);
        } else if (a == "--window-size" && i + 1 < argc) {
            unsigned w = 0, h = 0;
            if (std::sscanf(argv[++i], "%ux%u", &w, &h) != 2 || w == 0 || h == 0) return false;
            o.window_width = w;
            o.window_height = h;
        } else if (a == "--gpu-time-per-dispatch") {
            o.gpu_time_per_dispatch = true;
        } else if (a == "--reorder-measure") {
            o.reorder_measure = true;
        } else if (a == "--gpu-time-split") {
            o.gpu_time_split = true;
        } else if (a == "--host-input") {
            o.host_input = true;
        } else if (a == "--native-pipelines") {
            o.native_pipelines = true;
        } else if (a == "--audio-out") {
            o.audio_out = true;
        } else if (a == "-h" || a == "--help") {
            return false;
        } else {
            bool matched = false;
            for (const StringOpt& opt : kStringOpts) {
                if (a == opt.flag) {
                    if (!value(v)) return false;
                    o.*(opt.member) = v;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                for (const U64Opt& opt : kU64Opts) {
                    if (a == opt.flag) {
                        if (!value(v)) return false;
                        if (!parse_u64(v, o.*(opt.member))) {
                            std::fprintf(stderr, "%s needs a number\n", raw_arg);
                            return false;
                        }
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                std::fprintf(stderr, "unknown option %s\n", raw_arg);
                return false;
            }
        }
    }
    if (playgta6::os::gdk::provider::UserAgeGroup group{};
        !playgta6::os::gdk::provider::parse_user_age_group(o.user_age_group, &group)) {
        std::fprintf(stderr, "--user-age-group must be unknown, child, teen or adult\n");
        return false;
    }
#ifdef PG6_BOOT_PROGRAM
    if (o.program_dir.empty()) {
        std::fprintf(stderr, "--program-dir is required (this harness boots a program build)\n");
        return false;
    }
#else
    if (o.pgim.empty()) {
        std::fprintf(stderr, "--pgim is required\n");
        return false;
    }
#endif
    if (o.cmdline.empty()) {
        o.cmdline = o.name;
    }
    if (o.cwd.empty()) {
        o.cwd = o.game_dir;
    }
    if (!o.watch_gpu_va.empty()) {
        std::string rest, err;
        if (!playgta6::gpu::native_exec::take_dispatch_watch(o.watch_gpu_va, &rest, &o.watch_dispatch, &err)) {
            std::fprintf(stderr, "--watch-gpu-va: %s\n", err.c_str());
            return false;
        }
        o.watch_gpu_va = rest;
    }
    apply_browser_profile(o);
    return true;
}

// ---------------------------------------------------------------------------
// Image file reader
// ---------------------------------------------------------------------------

class FileReader final : public os::pgim::ImageReader {
public:
    bool open(const std::string& path) {
        if (file_ != nullptr) {
            std::fclose(file_);
            file_ = nullptr;
        }
        size_ = 0;
        pos_ = 0;
        file_ = std::fopen(path.c_str(), "rb");
        if (file_ == nullptr) {
            return false;
        }
#ifdef _WIN32
        const bool seek_ok = _fseeki64(file_, 0, SEEK_END) == 0;
        const int64_t end_pos = seek_ok ? _ftelli64(file_) : -1;
        if (end_pos < 0 || _fseeki64(file_, 0, SEEK_SET) != 0) {
#else
        const bool seek_ok = fseeko(file_, 0, SEEK_END) == 0;
        const int64_t end_pos = seek_ok ? static_cast<int64_t>(ftello(file_)) : -1;
        if (end_pos < 0 || fseeko(file_, 0, SEEK_SET) != 0) {
#endif
            std::fclose(file_);
            file_ = nullptr;
            return false;
        }
        size_ = static_cast<uint64_t>(end_pos);
        pos_ = 0;
        return true;
    }
    ~FileReader() override {
        if (file_ != nullptr) {
            std::fclose(file_);
        }
    }
    uint64_t size() const override { return size_; }
    bool read(uint64_t offset, void* dst, size_t len) override {
        if (offset > size_ || len > size_ - offset) {
            return false;
        }
        if (len == 0) {
            return true;
        }
        if (offset != pos_) {
#ifdef _WIN32
            if (_fseeki64(file_, static_cast<int64_t>(offset), SEEK_SET) != 0) {
                pos_ = UINT64_MAX;
                return false;
            }
#else
            if (fseeko(file_, static_cast<off_t>(offset), SEEK_SET) != 0) {
                pos_ = UINT64_MAX;
                return false;
            }
#endif
            pos_ = offset;
        }
        const size_t got = std::fread(dst, 1, len, file_);
        if (got != len) {
            pos_ = UINT64_MAX;
            return false;
        }
        pos_ += got;
        return true;
    }

private:
    std::FILE* file_ = nullptr;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
};

// ---------------------------------------------------------------------------
// HTTPFS responder serving a host directory (read-only)
// ---------------------------------------------------------------------------

class DirectoryServer {
public:
    explicit DirectoryServer(std::filesystem::path root) : root_(std::move(root)) {}
    ~DirectoryServer() {
        for (auto& [_, entry] : files_) {
            if (entry.file != nullptr) {
                std::fclose(entry.file);
            }
        }
    }

    void handle(os::HttpfsMailbox& mb) {
        using os::HttpfsMailboxClient;
        using os::HttpfsOp;
        using os::HttpfsStatus;
        std::lock_guard<std::mutex> lock(mutex_);
        switch (static_cast<HttpfsOp>(mb.op)) {
            case HttpfsOp::Open: {
                const size_t raw_len = static_cast<size_t>(std::min<uint64_t>(mb.length, os::kHttpfsPayloadBytes));
                const char* raw_ptr = reinterpret_cast<const char*>(mb.payload);
                const char* nul = static_cast<const char*>(std::memchr(raw_ptr, '\0', raw_len));
                std::string rel(raw_ptr, nul != nullptr ? static_cast<size_t>(nul - raw_ptr) : raw_len);
                std::replace(rel.begin(), rel.end(), '\\', '/');
                const std::filesystem::path path = std::filesystem::path(rel).lexically_normal();
                if (rel.empty() || path.is_absolute() || path.has_root_name() ||
                    (!path.empty() && *path.begin() == "..")) {
                    log_open_failure("path rejected", rel);
                    HttpfsMailboxClient::complete_response(mb, -2, HttpfsStatus::Error);
                    return;
                }
                std::FILE* f = std::fopen((root_ / path).string().c_str(), "rb");
                if (f == nullptr) {
                    if (errno == ENOENT || errno == ENOTDIR) {
                        // The title probes for optional loose/changeset overrides before using the
                        // packed archive, so a miss is expected: a short sample, then silence.
                        if (missed_++ < kMissLogLines) {
                            os::log("[harness] probe miss (not in --game-dir): " + rel);
                        }
                    } else {
                        log_open_failure(std::strerror(errno), rel);
                    }
                    HttpfsMailboxClient::complete_response(mb, -2, HttpfsStatus::Error);
                    return;
                }
                const int32_t handle = next_++;
                files_.emplace(handle, OpenFile{f, 0});
                HttpfsMailboxClient::complete_response(mb, handle, HttpfsStatus::ResponseReady);
                return;
            }
            case HttpfsOp::Read: {
                auto it = files_.find(mb.handle);
                if (it == files_.end()) {
                    HttpfsMailboxClient::complete_response(mb, -9, HttpfsStatus::Error);
                    return;
                }
                const size_t cap = mb.payload_capacity == 0 ? os::kHttpfsPayloadBytes : mb.payload_capacity;
                const size_t len = static_cast<size_t>(std::min<uint64_t>(mb.length, cap));
                OpenFile& entry = it->second;
                if (mb.offset != entry.pos) {
#ifdef _WIN32
                    if (_fseeki64(entry.file, static_cast<int64_t>(mb.offset), SEEK_SET) == 0) {
                        entry.pos = mb.offset;
                    } else {
                        entry.pos = UINT64_MAX;
                    }
#else
                    if (fseeko(entry.file, static_cast<off_t>(mb.offset), SEEK_SET) == 0) {
                        entry.pos = mb.offset;
                    } else {
                        entry.pos = UINT64_MAX;
                    }
#endif
                }
                const size_t n = std::fread(mb.payload, 1, len, entry.file);
                if (entry.pos != UINT64_MAX) {
                    entry.pos += n;
                }
                HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n), HttpfsStatus::ResponseReady);
                return;
            }
            case HttpfsOp::Close: {
                auto it = files_.find(mb.handle);
                if (it == files_.end()) {
                    HttpfsMailboxClient::complete_response(mb, -9, HttpfsStatus::Error);
                    return;
                }
                std::fclose(it->second.file);
                files_.erase(it);
                HttpfsMailboxClient::complete_response(mb, 0, HttpfsStatus::ResponseReady);
                return;
            }
            default:
                HttpfsMailboxClient::complete_response(mb, -1, HttpfsStatus::Error);
        }
    }

private:
    struct OpenFile {
        std::FILE* file = nullptr;
        uint64_t pos = 0;
    };

    std::filesystem::path root_;
    std::mutex mutex_;
    std::unordered_map<int32_t, OpenFile> files_;
    // Real failures (access denied, path rejected, ...) have their own cap, so a flood of expected
    // probe misses can never crowd them out of the log.
    void log_open_failure(const char* why, const std::string& rel) {
        if (failed_ < kFailLogLines) {
            os::log(std::string("[harness] open failed (") + why + "): " + rel);
        } else if (failed_ == kFailLogLines) {
            os::log("[harness] further open failures not logged");
        }
        ++failed_;
    }

    static constexpr uint32_t kMissLogLines = 20;
    static constexpr uint32_t kFailLogLines = 200;
    uint32_t missed_ = 0;
    uint32_t failed_ = 0;
    int32_t next_ = 1;
};

// ---------------------------------------------------------------------------
// Report output and host faults
// ---------------------------------------------------------------------------

void write_text(const std::string& path, const std::string& text) {
    if (path.empty()) {
        return;
    }
    if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(text.data(), 1, text.size(), f);
        std::fclose(f);
    } else {
        std::fprintf(stderr, "[harness] cannot write %s\n", path.c_str());
    }
}

// ---- --profile: where the guest threads spend their time ---------------------------------------
// A sampler thread suspends every guest thread each interval, reads its host instruction pointer
// and resumes it; the PC is classified after the resume (no lock is taken while a thread is
// suspended): a lifted function ("guest sub_X"), a system module ("os <module>", i.e. blocked or
// running in the OS: waits, file I/O, allocation) or the runtime ("runtime"); the last two carry
// the thread's last import, i.e. the shim it is in. Written per thread, by share of samples.
#ifdef _WIN32
struct SampledThread {
    uint32_t id;
    HANDLE handle;
};
std::mutex g_profile_mutex;
std::vector<SampledThread> g_profile_threads;
std::atomic<bool> g_profile_stop{false};
std::thread g_profile_thread;
std::map<uint32_t, std::map<std::string, uint64_t>> g_profile_labels;  // sampler thread, then writer

void profile_thread_started(uint32_t thread_id) {
    if (g_options.test_stall) {  // tests/test_boot_watchdog_e2e.cpp: a stalled run for the watchdog path
        for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
    }
    HANDLE h = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h,
                        THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0)) {
        std::lock_guard<std::mutex> lock(g_profile_mutex);
        g_profile_threads.push_back({thread_id, h});
    }
}

// --profile / --profile-guest also sample one host thread that runs no guest code: the live executor's pump
// (packet translation, Dawn encoding and submits, read-back waits), reported as thread kProfilePumpThreadId.
constexpr uint32_t kProfilePumpThreadId = 0xFFFF0001u;
void profile_host_thread_started(uint32_t thread_id) {
    if (g_options.profile.empty() && !g_options.profile_guest) return;
    HANDLE h = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h,
                        THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0)) {
        std::lock_guard<std::mutex> lock(g_profile_mutex);
        g_profile_threads.push_back({thread_id, h});
    }
}

// Host function containing `pc` from the harness PDB (build_native_boot.py --debug-info) or a
// system module's exports, or "" (no symbols). Only the sampler thread calls it (DbgHelp is
// single-threaded); results are cached per PC (bounded to prevent unbounded growth).
const std::string& profile_symbol(uint64_t pc) {
    static constexpr size_t kMaxSymbolCache = 65536;
    static const std::string kEmpty;
    static bool initialized = false;
    static bool available = false;
    static std::unordered_map<uint64_t, std::string> cache;
    static std::string scratch;
    if (!initialized) {
        initialized = true;
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
        available = SymInitialize(GetCurrentProcess(), nullptr, TRUE) != FALSE;
        cache.reserve(4096);
    }
    if (!available) {
        return kEmpty;
    }
    const auto it = cache.find(pc);
    if (it != cache.end()) {
        return it->second;
    }
    alignas(SYMBOL_INFO) char storage[sizeof(SYMBOL_INFO) + 256] = {};
    auto* info = reinterpret_cast<SYMBOL_INFO*>(storage);
    info->SizeOfStruct = sizeof(SYMBOL_INFO);
    info->MaxNameLen = 255;
    DWORD64 displacement = 0;
    scratch.clear();
    if (SymFromAddr(GetCurrentProcess(), pc, &displacement, info)) {
        scratch.assign(info->Name, info->NameLen);
    }
    if (cache.size() < kMaxSymbolCache) {
        return cache.emplace(pc, scratch).first->second;
    }
    return scratch;
}

// The return address of the function containing `ctx.Rip`: a leaf function (no unwind data) has
// it on top of the stack (`top`, copied while the thread was suspended); otherwise one virtual
// unwind step (on the live stack, after the resume: a statistical answer, not an exact one).
uint64_t profile_caller(const CONTEXT& ctx, uint64_t top) {
    DWORD64 image_base = 0;
    PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(ctx.Rip, &image_base, nullptr);
    if (entry == nullptr) {
        return top;
    }
    CONTEXT unwound = ctx;
    void* handler_data = nullptr;
    DWORD64 establisher = 0;
    bool faulted = false;
    guest::host_probe_enter();  // a stale stack faults into the __except, not the crash handler
    __try {
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, ctx.Rip, entry, &unwound, &handler_data, &establisher,
                         nullptr);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        faulted = true;
    }
    guest::host_probe_leave();
    return faulted ? 0 : unwound.Rip;
}

// Cached host module lookup (sampler thread only): avoids per-frame GetModuleHandleExW /
// GetModuleFileNameA syscalls at 1 kHz.
const std::string& profile_module(uint64_t pc) {
    static const std::string kRuntime("runtime");
    static HMODULE self_mod = GetModuleHandleW(nullptr);
    static uint64_t self_base = 0;
    static uint64_t self_end = 0;
    static std::map<uint64_t, std::pair<uint64_t, std::string>> mods;
    static uint64_t last_base = 0;
    static uint64_t last_end = 0;
    static const std::string* last_name = nullptr;
    if (self_base == 0 && self_mod != nullptr) {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(self_mod);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(reinterpret_cast<const uint8_t*>(self_mod) + dos->e_lfanew);
        self_base = reinterpret_cast<uint64_t>(self_mod);
        self_end = self_base + nt->OptionalHeader.SizeOfImage;
    }
    if (pc >= self_base && pc < self_end) {
        return kRuntime;
    }
    if (last_name != nullptr && pc >= last_base && pc < last_end) {
        return *last_name;
    }
    auto it = mods.upper_bound(pc);
    if (it != mods.begin()) {
        --it;
        if (pc < it->second.first) {
            last_base = it->first;
            last_end = it->second.first;
            last_name = &it->second.second;
            return *last_name;
        }
    }
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(static_cast<uintptr_t>(pc)), &module) &&
        module != self_mod) {
        char path[MAX_PATH] = {};
        GetModuleFileNameA(module, path, MAX_PATH);
        const char* base = std::strrchr(path, '\\');
        std::string label = std::string("os ") + (base != nullptr ? base + 1 : path);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(module);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(reinterpret_cast<const uint8_t*>(module) + dos->e_lfanew);
        const uint64_t b = reinterpret_cast<uint64_t>(module);
        const uint64_t end = b + nt->OptionalHeader.SizeOfImage;
        auto [inserted, _] = mods.insert_or_assign(b, std::make_pair(end, std::move(label)));
        last_base = b;
        last_end = end;
        last_name = &inserted->second.second;
        return *last_name;
    }
    return kRuntime;
}

std::string profile_label(const CONTEXT& ctx, uint64_t top, uint32_t thread_id) {
    const uint64_t pc = ctx.Rip;
    uint64_t offset = 0;
    if (const uint64_t fn = guest::guest_function_for_host_pc(pc, &offset)) {
        char text[40];
        std::snprintf(text, sizeof(text), "guest sub_%" PRIX64, fn);
        return text;
    }
    std::string where = profile_module(pc);
    const std::string& symbol = profile_symbol(pc);
    if (!symbol.empty()) {
        where.push_back(' ');
        where.append(symbol);
    }
    // In a system DLL: name who called it (a memchr or a wait says little without its caller).
    if (where.compare(0, 3, "os ") == 0) {
        if (const uint64_t caller = profile_caller(ctx, top)) {
            uint64_t caller_offset = 0;
            if (const uint64_t fn = guest::guest_function_for_host_pc(caller, &caller_offset)) {
                char text[48];
                std::snprintf(text, sizeof(text), " <- guest sub_%" PRIX64, fn);
                where.append(text);
            } else {
                const std::string& caller_symbol = profile_symbol(caller);
                where.append(" <- ");
                where.append(caller_symbol.empty() ? profile_module(caller) : caller_symbol);
            }
        }
    }
    const std::string last = guest::guest_thread_last_import(thread_id);
    where.append(" (last import ");
    where.append(last.empty() ? "none" : last);
    where.push_back(')');
    return where;
}

// ---- --profile-guest: per-function flat + inclusive counts with collapsed stacks -----------------
struct GuestProfileThread {
    uint64_t samples = 0;
    uint64_t guest = 0, runtime = 0, os = 0;
    std::unordered_map<std::string, uint64_t> flat;
    std::unordered_map<std::string, uint64_t> inclusive;
    std::unordered_map<std::string, uint64_t> os_leaf;
    std::unordered_map<std::string, uint64_t> entry;  // outermost guest function
};
std::map<uint32_t, GuestProfileThread> g_gp_threads;
std::unordered_map<std::string, uint64_t> g_gp_collapsed;
playgta6::guest::ProfileWindows g_gp_windows;  // --profile-split-ms, one collapsed map per window
size_t g_gp_window = 0;
uint64_t g_gp_dropped_stacks = 0;
uint64_t g_gp_rounds = 0;
double g_gp_elapsed_ms = 0;
bool g_profile_timer_raised = false;
constexpr size_t kGpMaxFrames = 40;
constexpr size_t kGpMaxCollapsedKeys = 200000;
constexpr size_t kGpMaxFrameCache = 65536;

struct CachedGpFrame {
    std::string label;
    int kind = 0;  // 0 guest, 1 runtime (our harness), 2 OS
};

// Function-only label of a host PC: sub_<guest VA> for lifted code, else module!symbol or
// runtime+rva. Cached per PC (bounded) on the sampler thread to avoid per-frame syscalls/allocs.
const CachedGpFrame& gp_frame_label(uint64_t pc) {
    static std::unordered_map<uint64_t, CachedGpFrame> cache;
    static CachedGpFrame scratch;
    static const uint64_t self_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr)));
    if (const auto it = cache.find(pc); it != cache.end()) {
        return it->second;
    }
    CachedGpFrame frame;
    uint64_t offset = 0;
    char text[96];
    if (const uint64_t fn = guest::guest_function_for_host_pc(pc, &offset)) {
        std::snprintf(text, sizeof(text), "sub_%" PRIX64, fn);
        frame.label = text;
        frame.kind = 0;
    } else {
        const std::string& module = profile_module(pc);
        frame.kind = module == "runtime" ? 1 : 2;
        const std::string& symbol = profile_symbol(pc);
        if (!symbol.empty()) {
            if (frame.kind == 2 && module.size() > 3) {
                frame.label.reserve(module.size() - 3 + 1 + symbol.size());
                frame.label.append(module, 3, std::string::npos);
                frame.label.push_back('!');
            }
            frame.label.append(symbol);
        } else {
            std::snprintf(text, sizeof(text), "%s+0x%" PRIX64, frame.kind == 2 ? module.c_str() : "runtime",
                          pc - self_base);
            frame.label = text;
        }
    }
    if (cache.size() < kGpMaxFrameCache) {
        return cache.emplace(pc, std::move(frame)).first->second;
    }
    scratch = std::move(frame);
    return scratch;
}

// Walks up to kGpMaxFrames return addresses from the sampled context (virtual unwind on the live
// stack after the resume: statistical, faults are swallowed). No allocations.
size_t gp_unwind(const CONTEXT& start, uint64_t top, uint64_t* pcs) {
    CONTEXT ctx = start;
    size_t n = 0;
    guest::host_probe_enter();  // a stale stack faults into the __except, not the crash handler
    __try {
        while (n < kGpMaxFrames && ctx.Rip != 0) {
            pcs[n++] = ctx.Rip;
            DWORD64 image_base = 0;
            PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(ctx.Rip, &image_base, nullptr);
            if (entry == nullptr) {
                if (n == 1 && top != 0) {  // leaf function: the return address is on top of the stack
                    ctx.Rip = top;
                    ctx.Rsp += 8;
                    continue;
                }
                break;
            }
            void* handler_data = nullptr;
            DWORD64 establisher = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, ctx.Rip, entry, &ctx, &handler_data, &establisher,
                             nullptr);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    guest::host_probe_leave();
    return n;
}

void gp_record(uint32_t thread_id, const CONTEXT& ctx, uint64_t top) {
    uint64_t pcs[kGpMaxFrames];
    const size_t n = gp_unwind(ctx, top, pcs);
    if (n == 0) {
        return;
    }
    GuestProfileThread& t = g_gp_threads[thread_id];
    ++t.samples;
    // Sampler-local reusable buffers: zero per-sample vector/string reallocations.
    static std::string stack;
    static std::vector<std::string_view> seen;
    if (stack.capacity() < 1024) stack.reserve(1024);
    if (seen.capacity() < kGpMaxFrames) seen.reserve(kGpMaxFrames);
    stack.clear();
    seen.clear();
    char tid_buf[32];
    const int tid_len = std::snprintf(tid_buf, sizeof(tid_buf), "thread_%u", thread_id);
    if (tid_len > 0) stack.append(tid_buf, static_cast<size_t>(tid_len));

    const std::string* outer_guest = nullptr;
    for (size_t i = n; i-- > 0;) {  // root first
        const CachedGpFrame& frame = gp_frame_label(pcs[i]);
        const std::string& label = frame.label;
        stack.push_back(';');
        stack.append(label);
        if (frame.kind == 0 && outer_guest == nullptr) {
            outer_guest = &label;
        }
        const std::string_view sv(label);
        bool dup = false;
        for (std::string_view prev : seen) {
            if (prev.data() == sv.data() || prev == sv) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            seen.push_back(sv);
            ++t.inclusive[label];
        }
        if (i == 0) {
            ++t.flat[label];
            (frame.kind == 0 ? t.guest : frame.kind == 1 ? t.runtime : t.os) += 1;
            if (frame.kind == 2) {
                ++t.os_leaf[label];
            }
        }
    }
    if (outer_guest != nullptr) {
        ++t.entry[*outer_guest];
    }
    g_gp_windows.add(g_gp_window, stack);
    auto it = g_gp_collapsed.find(stack);
    if (it != g_gp_collapsed.end()) {
        ++it->second;
    } else if (g_gp_collapsed.size() < kGpMaxCollapsedKeys) {
        g_gp_collapsed.emplace(stack, 1);
    } else {
        ++g_gp_dropped_stacks;
    }
}

void gp_append_json_escaped(std::string& out, const std::string& in) {
    for (char c : in) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
    }
}

std::string gp_top_json(const std::unordered_map<std::string, uint64_t>& m, uint64_t total, size_t limit) {
    std::vector<std::pair<uint64_t, const std::string*>> v;
    v.reserve(m.size());
    for (const auto& [k, n] : m) v.emplace_back(n, &k);
    const size_t keep = std::min(v.size(), limit);
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(keep), v.end(),
                      [](const auto& a, const auto& b) {
                          return a.first != b.first ? a.first > b.first : *a.second > *b.second;
                      });
    std::string o;
    o.reserve(keep * 96 + 4);
    o.push_back('[');
    char buf[64];
    const uint64_t denom = std::max<uint64_t>(1, total);
    for (size_t i = 0; i < keep; ++i) {
        if (i != 0) o.append(", ", 2);
        o.append("{\"fn\": \"", 8);
        gp_append_json_escaped(o, *v[i].second);
        const int len = std::snprintf(buf, sizeof(buf), "\", \"samples\": %" PRIu64 ", \"pct\": %.1f}", v[i].first,
                                      100.0 * static_cast<double>(v[i].first) / static_cast<double>(denom));
        if (len > 0) o.append(buf, static_cast<size_t>(len));
    }
    o.push_back(']');
    return o;
}

void gp_finish() {
    uint64_t total = 0;
    std::string threads;
    threads.reserve(g_gp_threads.size() * 2048);
    char num[192];
    for (const auto& [id, t] : g_gp_threads) {
        total += t.samples;
        const std::string* entry = nullptr;
        uint64_t best = 0;
        for (const auto& [label, n] : t.entry) {
            if (n > best || (n == best && (entry == nullptr || label < *entry))) {
                best = n;
                entry = &label;
            }
        }
        if (!threads.empty()) threads.append(",\n", 2);
        int len = std::snprintf(num, sizeof(num), "    {\"thread_id\": %u, \"entry\": \"", id);
        if (len > 0) threads.append(num, static_cast<size_t>(len));
        if (entry != nullptr) gp_append_json_escaped(threads, *entry);
        len = std::snprintf(num, sizeof(num),
                            "\", \"samples\": %" PRIu64 ", \"in_guest_code\": %" PRIu64 ", \"in_runtime\": %" PRIu64
                            ", \"in_os\": %" PRIu64 ",\n     \"flat\": ",
                            t.samples, t.guest, t.runtime, t.os);
        if (len > 0) threads.append(num, static_cast<size_t>(len));
        threads.append(gp_top_json(t.flat, t.samples, 15));
        threads.append(",\n     \"inclusive\": ");
        threads.append(gp_top_json(t.inclusive, t.samples, 15));
        threads.append(",\n     \"os_leaf\": ");
        threads.append(gp_top_json(t.os_leaf, t.samples, 8));
        threads.push_back('}');
    }
    char head[320];
    const int head_len = std::snprintf(
        head, sizeof(head),
        "{\"requested_hz\": %" PRIu64 ", \"rounds\": %" PRIu64 ", \"elapsed_ms\": %.0f, \"achieved_hz\": %.0f, "
        "\"samples\": %" PRIu64 ", \"dropped_stacks\": %" PRIu64 ",\n",
        g_options.profile_guest_hz, g_gp_rounds, g_gp_elapsed_ms,
        g_gp_elapsed_ms > 0 ? static_cast<double>(g_gp_rounds) * 1000.0 / g_gp_elapsed_ms : 0.0, total,
        g_gp_dropped_stacks);
    g_guest_profile_json.clear();
    g_guest_profile_json.reserve(static_cast<size_t>(head_len > 0 ? head_len : 0) + threads.size() + 32);
    if (head_len > 0) g_guest_profile_json.append(head, static_cast<size_t>(head_len));
    g_guest_profile_json.append("   \"threads\": [\n");
    g_guest_profile_json.append(threads);
    g_guest_profile_json.append("]}");

    std::vector<const std::pair<const std::string, uint64_t>*> sorted_stacks;
    sorted_stacks.reserve(g_gp_collapsed.size());
    size_t collapsed_bytes = 0;
    for (const auto& kv : g_gp_collapsed) {
        sorted_stacks.push_back(&kv);
        collapsed_bytes += kv.first.size() + 24;
    }
    std::sort(sorted_stacks.begin(), sorted_stacks.end(),
              [](const auto* a, const auto* b) { return a->first < b->first; });
    std::string collapsed;
    collapsed.reserve(collapsed_bytes);
    for (const auto* kv : sorted_stacks) {
        collapsed.append(kv->first);
        const int nlen = std::snprintf(num, sizeof(num), " %" PRIu64 "\n", kv->second);
        if (nlen > 0) collapsed.append(num, static_cast<size_t>(nlen));
    }
    const std::string path = g_options.report + ".guest-profile.collapsed.txt";
    write_text(path, collapsed);
    for (size_t w = 0; w < g_gp_windows.size(); ++w) {
        write_text(g_options.report + ".guest-profile." +
                       playgta6::guest::profile_window_label(g_options.profile_split_ms, g_options.profile_start_ms, w) +
                       ".collapsed.txt",
                   g_gp_windows.text(w));
    }
    std::fprintf(stderr, "[harness] guest profile: %" PRIu64 " samples, collapsed stacks in %s\n", total, path.c_str());
}

void profile_loop(uint64_t interval_us, uint64_t start_ms) {
    g_gp_windows.configure(g_options.profile_split_ms.size(), kGpMaxCollapsedKeys);
    const auto begin = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point sampling_begin{};
    std::vector<SampledThread> threads;
    threads.reserve(64);
    while (!g_profile_stop.load(std::memory_order_relaxed)) {
        if (std::chrono::steady_clock::now() - begin < std::chrono::milliseconds(start_ms)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(g_profile_mutex);
            threads.assign(g_profile_threads.begin(), g_profile_threads.end());
        }
        const auto run_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count());
        g_gp_window = playgta6::guest::profile_window_index(g_options.profile_split_ms, run_ms);
        for (const SampledThread& t : threads) {
            if (SuspendThread(t.handle) == static_cast<DWORD>(-1)) {
                continue;
            }
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_FULL;
            const bool ok = GetThreadContext(t.handle, &ctx) != 0;
            uint64_t top = 0;  // a leaf function's return address (profile_caller)
            if (ok && ctx.Rsp != 0) {
                std::memcpy(&top, reinterpret_cast<const void*>(static_cast<uintptr_t>(ctx.Rsp)), sizeof(top));
            }
            ResumeThread(t.handle);
            if (ok) {
                if (g_options.profile_guest) {
                    gp_record(t.id, ctx, top);
                }
                if (!g_options.profile.empty()) {
                    ++g_profile_labels[t.id][profile_label(ctx, top, t.id)];
                }
            }
        }
        if (g_options.profile_guest) {
            if (g_gp_rounds++ == 0) sampling_begin = std::chrono::steady_clock::now();
            g_gp_elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sampling_begin).count();
        }
        std::this_thread::sleep_for(std::chrono::microseconds(interval_us));
    }
}

void start_profile() {
    if (g_options.profile_guest) {
        if (timeBeginPeriod(1) == TIMERR_NOERROR) {  // 1 ms sleeps for a 1 kHz sampler
            g_profile_timer_raised = true;
        }
        g_profile_thread = std::thread(profile_loop, std::max<uint64_t>(100, 1000000 / g_options.profile_guest_hz),
                                       g_options.profile_start_ms);
    } else if (!g_options.profile.empty()) {
        g_profile_thread = std::thread(profile_loop, std::max<uint64_t>(100, g_options.profile_interval_us),
                                       g_options.profile_start_ms);
    }
}

void finish_profile() {
    if ((g_options.profile.empty() && !g_options.profile_guest) || !g_profile_thread.joinable() ||
        g_profile_stop.exchange(true)) {
        return;
    }
    g_profile_thread.join();
    if (g_profile_timer_raised) {
        timeEndPeriod(1);
        g_profile_timer_raised = false;
    }
    if (g_options.profile_guest) {
        gp_finish();
    }
    if (g_options.profile.empty()) {
        return;
    }
    std::string out;
    out.reserve(g_profile_labels.size() * 1024);
    for (const auto& [id, labels] : g_profile_labels) {
        uint64_t total = 0;
        std::map<std::string_view, uint64_t> kinds;
        std::vector<std::pair<uint64_t, const std::string*>> top;
        top.reserve(labels.size());
        for (const auto& [label, n] : labels) {
            total += n;
            const size_t sp = label.find(' ');
            kinds[std::string_view(label.data(), sp == std::string::npos ? label.size() : sp)] += n;
            top.emplace_back(n, &label);
        }
        const size_t keep = std::min<size_t>(top.size(), 12);
        std::partial_sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(keep), top.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : *a.second > *b.second;
                          });
        char line[512];
        const uint64_t denom = std::max<uint64_t>(1, total);
        std::snprintf(line, sizeof(line), "thread %u: %" PRIu64 " samples;", id, total);
        out += line;
        for (const auto& [kind, n] : kinds) {
            std::snprintf(line, sizeof(line), " %.*s %.1f%%", static_cast<int>(kind.size()), kind.data(),
                          100.0 * static_cast<double>(n) / static_cast<double>(denom));
            out += line;
        }
        out += "\n";
        for (size_t i = 0; i < keep; ++i) {
            std::snprintf(line, sizeof(line), "  %5.1f%%  %s\n",
                          100.0 * static_cast<double>(top[i].first) / static_cast<double>(denom),
                          top[i].second->c_str());
            out += line;
        }
    }
    write_text(g_options.profile, out);
    std::fprintf(stderr, "[harness] thread profile written to %s\n", g_options.profile.c_str());
}
#else
constexpr uint32_t kProfilePumpThreadId = 0xFFFF0001u;
void profile_host_thread_started(uint32_t) {}
void profile_thread_started(uint32_t) {}
void start_profile() {}
void finish_profile() {}
#endif

playgta6::os::audio_out::Feed g_audio_feed;
playgta6::os::audio_out::Wasapi g_audio_wasapi;
bool g_audio_out_active = false;  // device opened and feeding
std::string g_audio_out_error;
#ifdef PLAYGTA6_NATIVE_EXECUTOR
namespace ne = playgta6::gpu::native_exec;
ne::LivePump<ne::NativeExecutor> g_live;
std::atomic<bool> g_live_started{false};  // also read by the prewarm thread
std::atomic<bool> g_window_focused{true};
std::atomic<playgta6::guest::host_input::HostInputSource*> g_host_source{nullptr};
std::mutex g_live_final_mutex;
std::string g_live_final_stats = "null";  // the executor's stats_json, captured when the pump stops
std::string g_live_fatal;  // non-empty: the executor stopped on an unrecoverable fault (under g_live_final_mutex)
std::string g_gpu_stall_record;  // the executor's stall record (JSON object) of a gpu_stall stop (under g_live_final_mutex)
std::atomic<bool> g_gpu_stall_stopped{false};
void arm_exit_backstop(int code);
std::atomic<bool> g_live_deadline_active{false};
std::atomic<bool> g_live_stats_active{false};  // the 5 s [live] fps line thread  // the --max-ms watcher thread of a live run
std::atomic<bool> g_guest_faulted{false};  // set before the window is held open on a fault
std::string g_fault_text;                  // one-line fault summary for the overlay, written before g_guest_faulted
std::string g_stop_message;                // the "Stopped: ..." / "Crashed: ..." banner (guest/stop_message.h), same timing

// --auto-quarantine: appends newly failed pipeline hashes to the file as soon as they show up (a hang or
// crash right after must not lose them).
void persist_auto_quarantine(const std::vector<uint64_t>& failed) {
    static size_t written = 0;
    if (g_options.auto_quarantine.empty() || failed.size() <= written) return;
    written = failed.size();
    const int r = playgta6::gpu::native_exec::ShaderQuarantine::persist_auto_file(g_options.auto_quarantine, failed);
    if (r > 0)
        std::fprintf(stderr, "auto-quarantine: %zu failed pipeline hash(es) recorded in %s\n", failed.size(),
                     g_options.auto_quarantine.c_str());
    else if (r < 0)
        std::fprintf(stderr, "auto-quarantine: cannot write %s (failed hashes are not recorded)\n",
                     g_options.auto_quarantine.c_str());
}

// The guest-side counters of the GPU stall record: draws / dispatches recorded with a null binding
// (binding_fallback_table) and HandleOutOfRange descriptor resolves, in total and over the last ~30 s
// (sampled once a second by the live tick, which stops with the pump thread when the GPU stalls).
struct StallCounters {
    uint64_t t_ms = 0, null_binds = 0, out_of_range = 0;
};
std::mutex g_stall_samples_mutex;
std::deque<StallCounters> g_stall_samples;

StallCounters stall_counters_now() {
    StallCounters c;
    c.t_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch()).count());
    c.null_binds = playgta6::gpu::d3d12_guest::binding_fallback_table().total();
    c.out_of_range = playgta6::gpu::d3d12_state::handle_out_of_range_count();
    return c;
}

void stall_counters_sample() {
    const StallCounters c = stall_counters_now();
    std::lock_guard<std::mutex> lock(g_stall_samples_mutex);
    g_stall_samples.push_back(c);
    while (g_stall_samples.size() > 30) g_stall_samples.pop_front();
}

// Thread-safe, never blocks on the pump: read on the executor's stall watcher thread.
std::string gpu_stall_guest_context() {
    const StallCounters now = stall_counters_now();
    StallCounters base;
    {
        std::lock_guard<std::mutex> lock(g_stall_samples_mutex);
        if (!g_stall_samples.empty()) base = g_stall_samples.front();
    }
    const uint64_t span = base.t_ms ? now.t_ms - base.t_ms : 0;
    return "{\"null_binds_total\": " + std::to_string(now.null_binds) +
           ", \"null_binds_recent\": " + std::to_string(now.null_binds - std::min(now.null_binds, base.null_binds)) +
           ", \"handle_out_of_range_total\": " + std::to_string(now.out_of_range) +
           ", \"handle_out_of_range_recent\": " + std::to_string(now.out_of_range - std::min(now.out_of_range, base.out_of_range)) +
           ", \"recent_span_ms\": " + std::to_string(span) + "}";
}

// The executor's stall watcher (its own thread) found the GPU stalled and the action is Stop. The pump thread
// is probably blocked inside Dawn and the guest threads behind it in submit(): end the run as a fault of kind
// gpu_stall so the boot stops at its next dispatch and the report carries the record. abort() frees the
// blocked submits; the exit backstop ends the process if the report path hangs too.
void on_gpu_stall(const std::string& record) {
    {
        std::lock_guard<std::mutex> lock(g_live_final_mutex);
        g_gpu_stall_record = record;
    }
    g_gpu_stall_stopped.store(true, std::memory_order_release);
    std::fprintf(stderr, "[harness] GPU stall: stopping the boot (fault kind gpu_stall)\n");
    guest::request_boot_stop_fault("gpu_stall", "the GPU completed no work for too long (record in the report's gpu_stall)");
    arm_exit_backstop(static_cast<int>(guest::BootStatus::Fault));
    g_live.abort();
}

// sample_type_hints.json next to the report (the run dir), rewritten when a new hint was recorded: the
// integer views bound as a dummy on a texture_*<f32> slot, for `pack-rdna2 --sample-type-hints` (#663).
void write_sample_type_hints(ne::NativeExecutor& exec) {
    if (g_options.report.empty()) return;
    const size_t cut = g_options.report.find_last_of("/\\");
    const std::string dir = cut == std::string::npos ? std::string() : g_options.report.substr(0, cut + 1);
    static uint64_t written = 0;
    if (const uint64_t n = exec.stats().sample_type_hints; n != written) {
        written = n;
        write_text(dir + "sample_type_hints.json", exec.sample_type_hints_json());
    }
    static size_t written_sfh = 0;
    if (const size_t s = gpu::storage_format_hint_count(); s != written_sfh) {
        written_sfh = s;
        write_text(dir + "storage_format_hints.json", gpu::storage_format_hints_pack_json());
    }
}

// Window title on the pump thread, about 4 times a second: fps, frames presented, draws per frame
// of the newest interval, and the fault state.
void live_title_tick(ne::NativeExecutor& exec) {
    struct Sample {
        std::chrono::steady_clock::time_point t{};
        uint64_t presents = 0, draws = 0;
        double fps = 0, draws_per_frame = 0;
    };
    static Sample last;
    static const std::string kEmpty;
    const auto now = std::chrono::steady_clock::now();
    // Recent stats for a report written after a guest fault (the finish hook only runs on a clean stop).
    static auto last_snapshot = std::chrono::steady_clock::time_point{};
    if (now - last_snapshot >= std::chrono::seconds(1)) {
        last_snapshot = now;
        stall_counters_sample();
        write_sample_type_hints(exec);
        std::string json = exec.stats_json();
        std::lock_guard<std::mutex> lock(g_live_final_mutex);
        g_live_final_stats = std::move(json);
    }
    const ne::ExecutorStats& st = exec.stats();
    persist_auto_quarantine(st.failed_pipeline_hashes);
    if (last.t.time_since_epoch().count() != 0) {
        const double dt = std::chrono::duration<double>(now - last.t).count();
        const uint64_t dp = st.present_packets - last.presents;
        if (dt > 0 && dp > 0) {
            last.fps = static_cast<double>(dp) / dt;
            last.draws_per_frame = static_cast<double>(st.draws - last.draws) / static_cast<double>(dp);
        } else if (dt > 1.0) {
            last.fps = 0;
        }
    }
    last.t = now;
    last.presents = st.present_packets;
    last.draws = st.draws;
    const std::string mode = exec.present_mode_name();
    const bool faulted = g_guest_faulted.load(std::memory_order_acquire);
    char buf[240];
    if (faulted) {
        std::snprintf(buf, sizeof buf, "playgta6 | GUEST FAULT - last frame kept, details in the console | frame %llu | close the window to exit",
                      static_cast<unsigned long long>(st.present_packets));
    } else {
        std::snprintf(buf, sizeof buf, "playgta6 | %.0f fps | frame %llu | %.0f draws/frame | %s | cap %u | interval %s | ok | F11 fullscreen",
                      last.fps, static_cast<unsigned long long>(st.present_packets), last.draws_per_frame, mode.empty() ? "?" : mode.c_str(), g_options.max_fps,
                      g_options.present_honor_interval ? "honor" : "min1");
    }
    exec.set_window_title(buf);
    // Overlay extras (F3): live-audio underruns and why the guest stopped.
    exec.set_overlay_extra(g_audio_out_active ? static_cast<int64_t>(g_audio_feed.buffer().stats().underruns) : -1,
                           faulted ? g_fault_text : kEmpty);
    exec.set_overlay_banner(faulted ? g_stop_message : kEmpty);
}

void live_observer(const uint8_t* data, size_t len) {
    if (!g_options.gpu_capture.empty()) {
        gpu::frame_capture_observe(data, len);
    }
    g_live.submit(data, len);  // blocks while the executor is behind (bounded queue, counted)
}

void apply_window_focus(bool focused) {
    g_window_focused.store(focused);
    if (auto* source = g_host_source.load()) {
        source->set_keyboard_enabled(focused);
    }
}

// Starts the pump; false (after printing why) when the executor cannot be created.
bool start_live_window() {
    ne::ExecutorOptions options;
    options.window = g_options.window;  // --live-executor: the offscreen swapchain, same size / format / blit
    options.width = g_options.window_width;
    options.height = g_options.window_height;
    options.present_width = g_options.window_width;
    options.present_height = g_options.window_height;
    options.present_mode = g_options.present_mode;
    options.show_target = g_options.show_target;
    options.quarantine = g_options.quarantine;
    if (!g_options.no_quarantine_list) {
        // The repo list (empty by default): found relative to the working directory (the repo root).
        const char* kList = "runtime/gpu/native_exec/shader_quarantine.txt";
        std::string text;
        if (read_file_text(kList, &text)) {
            std::string err;
            if (!options.quarantine.add_text(text, true, kList, &err))
                std::fprintf(stderr, "shader quarantine list ignored: %s\n", err.c_str());
        }
    }
    if (!options.quarantine.empty())
        std::fprintf(stderr, "shader quarantine: %zu shader(s) skipped (drop table reason \"quarantined\")\n",
                     options.quarantine.size());
    options.overlay = g_options.overlay;
    options.max_fps = g_options.max_fps;
    options.screenshot_at = g_options.screenshot_at;
    options.dump_targets_at = g_options.dump_targets_at;
    options.dump_targets_dir = g_options.dump_targets_dir;
    options.dump_targets_kinds = g_options.dump_targets_kinds;
    options.dump_probe_all = g_options.dump_probe_all;
    options.dump_probe = g_options.dump_probe;
    options.dump_inputs = g_options.dump_inputs;
    options.screenshot_dir = g_options.screenshot_dir;
    // Persistent Dawn blob cache per title / Dawn build / adapter (repeat runs skip the DXC and driver
    // compiles), and pipelines compiled on Dawn's worker threads while the pump keeps consuming packets.
    if (g_options.dawn_cache != "off") {
        options.blob_cache_root = g_options.dawn_cache.empty() ? ne::BlobCache::default_root() : g_options.dawn_cache;
        options.blob_cache_title = g_options.name.empty() ? "title" : g_options.name;
        options.blob_cache_max_bytes = g_options.dawn_cache_max_mb << 20;
    }
    options.async_pipelines = !g_options.no_async_pipelines;
    options.pipeline_replay = g_options.pipeline_replay;
    // Bounded background pipeline replay (default 2, matching browser_profile cap = 2) so pre-recorded
    // gameplay shaders replay during loading screens; explicit --pipeline-replay-threads N (incl. 0) overrides.
    options.pipeline_replay_threads =
        g_options.pipeline_replay_threads >= 0 ? static_cast<uint32_t>(g_options.pipeline_replay_threads) : 2u;
    if (g_options.compile_concurrency >= 0) options.compile_concurrency = static_cast<int32_t>(std::min<int64_t>(g_options.compile_concurrency, 64));
    options.pipeline_wait_frame_ns = g_options.pipeline_wait_ns;
    options.pipeline_wait_fullscreen_ns = g_options.pipeline_wait_fullscreen_ns;
    options.gpu_validation = g_options.gpu_validation;
    options.gpu_error_scopes = g_options.gpu_error_scopes;
    options.watch_dispatch = g_options.watch_dispatch;
    for (uint64_t h : options.watch_dispatch)
        std::fprintf(stderr, "[harness] dispatch watch: cs 0x%016llx\n", static_cast<unsigned long long>(h));
    options.gpu_stall_ms = g_options.gpu_stall_ms;
    options.gpu_stall_action = ne::parse_gpu_stall_action(g_options.gpu_stall_action.c_str());
    options.on_gpu_stall = on_gpu_stall;
    options.gpu_stall_guest_context = gpu_stall_guest_context;
    options.split_passes = g_options.split_passes;
    if (g_options.submit_max_passes >= 0) options.submit_max_passes = static_cast<uint32_t>(g_options.submit_max_passes);
    if (g_options.submit_max_indirect >= 0) options.submit_max_indirect = static_cast<uint32_t>(g_options.submit_max_indirect);
    if (g_options.submit_max_dispatches >= 0) options.submit_max_dispatches = static_cast<uint32_t>(g_options.submit_max_dispatches);
    options.breadcrumbs = g_options.breadcrumbs;
    options.dawn_trim = g_options.dawn_trim;
    {
        int64_t cap_mb = g_options.recovery_journal_cap_mb;
        if (cap_mb < 0)
            if (const char* env = std::getenv("PG6_RECOVERY_JOURNAL_CAP_MB"); env != nullptr && *env != '\0')
                cap_mb = std::strtoll(env, nullptr, 10);
        if (cap_mb > 0) options.recovery_journal_cap_mb = static_cast<uint64_t>(cap_mb);
    }
    {
        const char* env = std::getenv("PG6_RECOVERY_JOURNAL_OFFTHREAD");
        options.recovery_journal_offthread = g_options.recovery_journal_offthread || (env && *env == '1');
    }
    if (g_options.compute_pass_max_dispatches >= 0) options.compute_pass_max_dispatches = static_cast<uint32_t>(g_options.compute_pass_max_dispatches);
    if (g_options.submit_budget_ms >= 0) options.submit_budget_ns = static_cast<uint64_t>(g_options.submit_budget_ms) * 1000000ull;
    if (g_options.submit_worst_budget_ms >= 0) options.submit_worst_budget_ns = static_cast<uint64_t>(g_options.submit_worst_budget_ms) * 1000000ull;
    options.usage_snapshots = g_options.usage_snapshots;
    options.frame_digest_path = g_options.live_digest;
    options.gpu_time_split = g_options.gpu_time_split;
    options.gpu_time_per_dispatch = g_options.gpu_time_per_dispatch;
    options.reorder_measure = g_options.reorder_measure;
    options.window_script = g_options.window_script;
    // The guest renders at a fixed resolution: a window resize letterboxes the stream instead of stretching it.
    options.fixed_stream_size = true;
    g_live.set_tick_hook(&live_title_tick, 250);
    g_live.set_finish_hook([](ne::NativeExecutor& exec) {
        exec.skip_host_teardown();  // the harness exits after the pump: no object-by-object free
        write_sample_type_hints(exec);
        std::lock_guard<std::mutex> lock(g_live_final_mutex);
        g_live_final_stats = exec.stats_json();
        if (exec.faulted() && !exec.gpu_stall_stopped()) {
            const std::string lost = exec.stats().device_lost_message;
            g_live_fatal = "GPU device lost and not recoverable" + (lost.empty() ? std::string() : " (" + lost + ")");
        }
    });
    std::string error;
    const bool ok = g_live.start(
        [options](std::string* err) -> std::unique_ptr<ne::NativeExecutor> {
            profile_host_thread_started(kProfilePumpThreadId);  // the factory runs on the pump thread
            ne::NativeExecutor::CreateStatus status;
            auto exec = ne::NativeExecutor::create(options, &status, err);
            if (exec) {
                // The same WGPK the guest-side index uses (v1 or v2): hash-only shader payloads resolve to WGSL here.
                if (!g_options.shader_pack.empty()) {
                    std::string pack_error;
                    if (exec->load_wgsl_pack(g_options.shader_pack, &pack_error))
                        std::fprintf(stderr, "[harness] native executor shader pack loaded: %s\n", g_options.shader_pack.c_str());
                    else
                        std::fprintf(stderr, "[harness] native executor: shader pack %s: %s\n", g_options.shader_pack.c_str(), pack_error.c_str());
                }
                // The producer's read-back packets carry absolute host addresses (ReadbackGate /
                // CommandList::readback_target), so the results land straight in the running guest.
                ne::GuestMemory mem;
                mem.host_addresses = true;
                exec->attach_guest_memory(mem);
            }
            return exec;
        },
        [] {
            // poll() is false for a closed window and for an executor that cannot continue (a device loss
            // it could not recover from): the latter is a fault, not a clean stop_requested bound.
            std::string fatal;
            {
                std::lock_guard<std::mutex> lock(g_live_final_mutex);
                fatal = g_live_fatal;
            }
            if (g_gpu_stall_stopped.load(std::memory_order_acquire)) return;  // on_gpu_stall already ended the boot
            if (!fatal.empty()) {
                std::fprintf(stderr, "[harness] native executor fatal: %s: stopping the boot\n", fatal.c_str());
                guest::request_boot_stop_fault("gpu_device_lost", fatal);
                return;
            }
            std::fprintf(stderr, "[harness] window closed: stopping the boot\n");
            guest::request_boot_stop();
        },
        [](bool focused) { apply_window_focus(focused); }, &error);
    if (!ok) {
        std::fprintf(stderr, "[harness] --window: %s\n", error.c_str());
        return false;
    }
    g_live_started = true;
    playgta6::os::set_wgpu_submit_observer(&live_observer);
    // The native executor zeroes recycled textures itself (ClearTexture): no CPU zero uploads, and
    // textures over 64 KiB are pooled too. Not with a GPU capture, whose replays may run in a browser
    // worker that does not have the packet.
    playgta6::gpu::set_gpu_texture_clear(g_options.gpu_capture.empty());
    // Likewise CopyTexture: texture-to-texture copies the blit / storage routes cannot serve.
    playgta6::gpu::set_gpu_texture_copy(g_options.gpu_capture.empty());
    playgta6::gpu::set_gpu_texture_copy_transcode(g_options.gpu_capture.empty());  // native executor only
    // Likewise query heaps: occlusion / timestamp queries run on the executor's query sets.
    playgta6::gpu::set_gpu_queries(g_options.gpu_capture.empty());
    // frame_breakdown: the executor's busy time and the packet bytes, sampled at every present.
    guest::set_frame_counter_source([](guest::FrameCounters* out) {
        const ne::LivePumpStats st = g_live.stats();
        out->executor_ns = st.execute_ns;
        out->submitted_bytes = st.submitted_bytes;
        const ne::ExecutorTimeSplit split = ne::executor_time_split();
        out->executor_encode_ns = split.encode_ns;
        out->executor_bind_groups_ns = split.bind_groups_ns;
        out->executor_textures_ns = split.textures_ns;
        out->executor_events_ns = split.events_ns;
    });
    // Every 5 s: where the frame time goes (so a run below 60 fps names its cap): presents/s, the share of
    // wall time the guest's submit() was blocked behind a full executor queue, and the share it slept in
    // the present pacer (title-driven waits). Neither high = the guest's own CPU is the limit.
    g_live_stats_active.store(true);
    std::thread([] {
        namespace gp = playgta6::gpu;
        auto prev_t = std::chrono::steady_clock::now();
        ne::LivePumpStats prev = g_live.stats();
        gp::PresentPacer::Stats prev_p = gp::present_pacer().stats();
        while (g_live_stats_active.load() && !g_live.window_closed()) {
            for (int i = 0; i < 50 && g_live_stats_active.load(); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (!g_live_stats_active.load()) break;
            const auto now = std::chrono::steady_clock::now();
            const ne::LivePumpStats cur = g_live.stats();
            const gp::PresentPacer::Stats cp = gp::present_pacer().stats();
            const double secs = std::chrono::duration<double>(now - prev_t).count();
            std::fprintf(stderr,
                         "[live] %.1f fps, submit blocked %.1f%%, pacer slept %.1f%%, queue max %llu, interval %u\n",
                         static_cast<double>(cur.presents - prev.presents) / secs,
                         100.0 * static_cast<double>(cur.blocked_ns - prev.blocked_ns) / (secs * 1e9),
                         100.0 * static_cast<double>(cp.wait_us - prev_p.wait_us) / (secs * 1e6),
                         static_cast<unsigned long long>(cur.max_queue_depth), cp.last_interval);
            prev_t = now;
            prev = cur;
            prev_p = cp;
        }
    }).detach();
    // --gpu-time-log: one JSON line per second (elapsed ms, presents, the cumulative gpu_time table), so a
    // tool can cut a run into phases by differencing two lines. Counts and nanoseconds only.
    if (!g_options.gpu_time_log.empty()) {
        std::thread([] {
            std::FILE* f = std::fopen(g_options.gpu_time_log.c_str(), "wb");
            if (!f) return;
            const auto t0 = std::chrono::steady_clock::now();
            while (g_live_stats_active.load() && !g_live.window_closed()) {
                for (int i = 0; i < 10 && g_live_stats_active.load(); ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(f, "{\"t_ms\": %lld, \"presents\": %llu, \"gpu_time\": %s}\n", static_cast<long long>(ms),
                             static_cast<unsigned long long>(g_live.stats().presents),
                             playgta6::gpu::d3d12_guest::gpu_time_table().json(1024).c_str());
                std::fflush(f);
            }
            std::fclose(f);
        }).detach();
    }
    // --max-ms must end a live run even while the guest is blocked behind the executor (the boot's own
    // limit is only checked on indirect dispatches, which a thread stuck in submit never reaches).
    if (g_options.max_ms != 0) {
        g_live_deadline_active.store(true);
        std::thread([] {
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(g_options.max_ms);
            while (g_live_deadline_active.load() && std::chrono::steady_clock::now() < end)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (!g_live_deadline_active.load()) return;
            std::fprintf(stderr, "[harness] --max-ms %llu reached: stopping the live run\n",
                         static_cast<unsigned long long>(g_options.max_ms));
            guest::request_boot_stop();
            g_live.abort();
        }).detach();
    }
    return true;
}

// A guest fault must not close the window at once: write the report now (the launcher prints the
// fault report from it), flip the title to the fault state and keep the last frame up until the
// user closes the window (or the watchdog fires).
void hold_window_on_fault(bool faulted, const std::string& summary) {
    if (!faulted || !g_live_started || !g_options.window || g_live.window_closed()) return;
    if (g_gpu_stall_stopped.load(std::memory_order_acquire)) return;  // the pump was aborted: nobody pumps the window
    g_fault_text = summary.substr(0, summary.find('\n'));
    {
        namespace sm = playgta6::guest::stop_message;
        const char* slots = std::getenv("PLAYGTA6_HARD_STOP_SLOTS");
        std::string dir = g_options.report;
        const size_t cut = dir.find_last_of("/\\");
        dir = cut == std::string::npos ? std::string() : dir.substr(0, cut);
        g_stop_message = sm::select(sm::facts_from_report(guest::last_report_json(), dir),
                                    sm::parse_pending(slots != nullptr ? slots : ""));
        std::fprintf(stderr, "[harness] %s\n", g_stop_message.c_str());
    }
    write_text(g_options.report, guest::last_report_json());
    std::fprintf(stderr, "[harness] guest fault: window kept open on the last frame; close it to exit\n");
    std::fflush(stderr);
    g_guest_faulted.store(true, std::memory_order_release);
    while (!g_live.window_closed()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

// After the boot: detach, drain the queue, destroy the executor on its thread.
void stop_live_window() {
    if (!g_live_started) return;
    g_live_deadline_active.store(false);
    g_live_stats_active.store(false);
    playgta6::os::set_wgpu_submit_observer(nullptr);
    g_live.stop();
    const ne::LivePumpStats s = g_live.stats();
    std::fprintf(stderr,
                 "[harness] native executor: %llu batch(es), %llu present(s), submit blocked %llu time(s) / %llu ms\n",
                 static_cast<unsigned long long>(s.executed), static_cast<unsigned long long>(s.presents),
                 static_cast<unsigned long long>(s.blocked_submits), static_cast<unsigned long long>(s.blocked_ns / 1000000));
    {
        std::lock_guard<std::mutex> lock(g_live_final_mutex);
        std::fprintf(stderr, "[harness] native executor stats: %s\n", g_live_final_stats.c_str());
    }
    g_live_started = false;
}
#endif

// The boot logs its summary itself unless --quiet; host faults happen outside its logging.
playgta6::os::audio_wav_dump::Writer g_audio_dump;

// --audio-dump and --audio-out share the single stereo sink slot.
void audio_fanout_sink(void*, const float* stereo, uint32_t frames, uint32_t sample_rate) {
    if (!g_options.audio_dump.empty()) g_audio_dump.append(stereo, frames, sample_rate);
    if (g_audio_out_active) g_audio_feed.push(stereo, frames, sample_rate);
}

#ifdef _WIN32
bool write_minidump(const std::string& path, EXCEPTION_POINTERS* info);
#endif

void write_outputs(bool print_summary) {
    finish_profile();
    gpu::prewarm_host_stop();
    gpu::prewarm_host_save();
    {
        const os::GuestHeapStats heap = os::default_guest_heap().stats();
        std::fprintf(stderr,
                     "[harness] guest heap lock: %llu acquisitions, %llu contended, %.3f ms blocked "
                     "(%llu allocs, %llu frees)\n",
                     static_cast<unsigned long long>(heap.lock_acquisitions),
                     static_cast<unsigned long long>(heap.lock_contended),
                     static_cast<double>(heap.lock_wait_ns) / 1e6,
                     static_cast<unsigned long long>(heap.total_allocs),
                     static_cast<unsigned long long>(heap.total_frees));
    }
    // A title load that waits on a status entry that never completes shows up here.
    std::fprintf(stderr, "[harness] dstorage state: %s\n", os::scarlett::guest_api::dstorage_debug_state().c_str());
    if (!g_options.audio_dump.empty() || g_options.audio_out) {
        playgta6::os::audio_downmix::set_stereo_sink(nullptr, nullptr);
        g_audio_dump.close();
    }
    if (g_options.audio_out) {
        g_audio_wasapi.stop();
        g_audio_out_active = false;
    }
    if (!g_options.watch_gpu_va.empty()) {
        std::fprintf(stderr, "%s", gpu::va_watch::summary().c_str());
    }
    if (!g_options.gpu_capture.empty()) {
        gpu::frame_capture_finish();
        std::fprintf(stderr, "[harness] GPU capture: %u frame(s) written to %s\n", gpu::frame_capture_frames(),
                     g_options.gpu_capture.c_str());
    }
    if (!g_options.dump_pipelines.empty()) {
        if (auto device = gpu::d3d12_xs_exports::current_device()) {
            device->flush_pipeline_dump();
        }
        std::fprintf(stderr, "[harness] pipeline dump written to %s\n", g_options.dump_pipelines.c_str());
    }
    std::string report = guest::last_report_json();
#ifdef _WIN32
    if (g_options.dump_on_fault && g_minidump_path.empty() && report.find("\"fault_record\": {") != std::string::npos) {
        const std::string path = guest::minidump::select_path(g_options.report, "guest", "fault",
                                                              static_cast<uint32_t>(GetCurrentProcessId()));
        if (write_minidump(path, nullptr)) g_minidump_path = path;
    }
#endif
    report = guest::minidump::annotate_report(report, g_minidump_path);
    if (!g_guest_profile_json.empty()) {
        const size_t close = report.rfind('}');
        if (close != std::string::npos) {
            report.resize(close);
            while (!report.empty() && (report.back() == '\n' || report.back() == ' ' || report.back() == '\r')) {
                report.pop_back();
            }
            report.reserve(report.size() + g_guest_profile_json.size() + 32);
            report.append(",\n  \"guest_profile\": ");
            report.append(g_guest_profile_json);
            report.append("\n}\n");
        }
    }
    const std::string summary = guest::last_summary();
    write_text(g_options.report, report);
    write_text(g_options.summary, summary);
    if (!g_options.import_trace.empty()) {
        write_text(g_options.import_trace, guest::import_trace_text());
    }
    if (print_summary) {
        std::fprintf(stderr, "%s", summary.c_str());
    }
    std::fprintf(stderr, "[harness] report written to %s\n", g_options.report.c_str());
    std::fflush(stderr);
}

// Exit backstop (#663): the report path of a fault or watchdog stop runs arbitrary runtime code
// (report building, audio/device shutdown, flushes) while other threads may hold any lock, and a
// hang there used to keep the process alive until the runner's timeout with no report at all. A
// thread created at startup (no thread creation, heap or CRT lock needed when it fires) waits
// kExitBackstopMs after arming, prints every thread's stack through the minidump helper and
// terminates with the armed exit code.
#ifdef _WIN32
using guest::backstop::raw_stderr;

void start_exit_backstop() {
    guest::minidump::Writer::init();
    const std::string path = guest::minidump::select_path(g_options.report, "host", "report_stuck",
                                                          static_cast<uint32_t>(GetCurrentProcessId()));
    guest::backstop::start(path.c_str(), kExitWatchdog, g_options.test_stall_report ? 2000 : 30000);
}

void arm_exit_backstop(int code) { guest::backstop::arm(code); }
#else
std::atomic<int> g_backstop_code{-1};
void start_exit_backstop() {}
void arm_exit_backstop(int code) { g_backstop_code.store(code); }
#endif
[[noreturn]] void terminate_now(int code) {
    playgta6::guest::host_input::silence_host_rumble();
    std::fflush(nullptr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    std::_Exit(code);
}

// A guest thread outliving the finished boot faults (its report is already built; the boot thread
// is tearing the executor down and writes it): park it instead of turning the run into a fault.
void park_late_guest_fault(const char* kind) {
    if (!guest::late_guest_fault(kind)) return;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::hours(1));
    }
}

// Reports a host fault once and terminates; later/concurrent faults just terminate.
[[noreturn]] void host_fault(const char* kind, uint64_t address, uint64_t pc, int code) {
    park_late_guest_fault(kind);
    arm_exit_backstop(code);
    if (claim_report()) {
        if (guest::report_host_fault(kind, address, pc)) write_outputs(true);
        else std::fprintf(stderr, "[harness] host fault %s at 0x%" PRIx64 " (pc 0x%" PRIx64 ") outside a boot\n", kind, address, pc);
    } else if (!g_report_gate.owned_by_me()) {
        guest::FaultGate::park_forever();  // the owner is writing the report and ends the process
    }
    terminate_now(code);
}

// A guest fault unwinds out of the guest with an exception; when that exception crosses a noexcept
// frame (or the CRT aborts), the process would die with 0xC0000409 and no report.
[[noreturn]] void terminate_handler_report() {
    if (const std::exception_ptr ex = std::current_exception(); ex && !g_finishing.load()) {
        try { std::rethrow_exception(ex); }
        catch (const std::exception& e) { std::fprintf(stderr, "[harness] std::terminate: uncaught %s: %s\n", typeid(e).name(), e.what()); }
        catch (...) { std::fprintf(stderr, "[harness] std::terminate: uncaught non-std exception\n"); }
    }
    host_fault("host_terminate", 0, 0, kExitHostFault);
}

void abort_signal_report(int) {
    std::signal(SIGABRT, &abort_signal_report);
    host_fault("host_abort", 0, 0, kExitHostFault);
}

// BootConfig::off_thread_fault: the boot already recorded the fault of a non-boot guest thread.
void off_thread_fault() {
    arm_exit_backstop(static_cast<int>(guest::BootStatus::Fault));
    if (claim_report()) write_outputs(true);
    else if (!g_report_gate.owned_by_me()) guest::FaultGate::park_forever();
    terminate_now(static_cast<int>(guest::BootStatus::Fault));
}

#ifdef _WIN32
bool write_minidump(const std::string& path, EXCEPTION_POINTERS* info) {
    return guest::minidump::Writer::init() && guest::minidump::Writer::dump(path.c_str(), info);
}

__declspec(noinline) void guest_fault_hook(const std::string& fault_record_json) {
    if (!g_options.dump_on_fault || !g_minidump_path.empty()) return;
    CONTEXT ctx;
    RtlCaptureContext(&ctx);
    const std::string path = guest::minidump::select_path(g_options.report, "guest", "fault", static_cast<uint32_t>(GetCurrentProcessId()));
    if (guest::minidump::Writer::init() && guest::minidump::Writer::dump_guest_fault(path.c_str(), &ctx, fault_record_json))
        g_minidump_path = path;
}

uint64_t host_function_start(uint64_t pc) {
    DWORD64 image_base = 0;
    PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(pc, &image_base, nullptr);
    return entry ? image_base + entry->BeginAddress : 0;
}

size_t capture_host_stack(void** frames, size_t max_frames) {
    return RtlCaptureStackBackTrace(0, static_cast<DWORD>(std::min<size_t>(max_frames, 62)), frames, nullptr);
}

// Prints the first return-address-looking words on the faulting thread's stack as module+offset.
void print_host_stack_hint(uint64_t rsp) {
    std::fprintf(stderr, "[host-stack] fault thread %lu, rsp 0x%" PRIx64 ":", GetCurrentThreadId(), rsp);
    int printed = 0;
    guest::host_probe_enter();
    for (int i = 0; i < 256 && printed < 12; ++i) {
        uint64_t word = 0;
        __try { word = *reinterpret_cast<const uint64_t*>(rsp + static_cast<uint64_t>(i) * 8); }
        __except (EXCEPTION_EXECUTE_HANDLER) { break; }
        HMODULE module = nullptr;
        if (word < 0x10000 || !GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                                  reinterpret_cast<LPCSTR>(word), &module)) continue;
        char name[MAX_PATH] = {};
        GetModuleFileNameA(module, name, MAX_PATH);
        const char* base = std::strrchr(name, '\\');
        std::fprintf(stderr, " %s+0x%" PRIx64, base ? base + 1 : name, word - reinterpret_cast<uint64_t>(module));
        ++printed;
    }
    guest::host_probe_leave();
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// Prints narrow _invalid_parameter diagnostics and top 24 symbolized native frames directly to stderr
// (std::fwprintf on narrow stderr is UB/silent no-op on Windows UCRT). Returns top frame PC.
uint64_t print_invalid_parameter_stack(const wchar_t* expr, const wchar_t* func, const wchar_t* file, unsigned line) {
    auto w2a = [](const wchar_t* w, char* dst, size_t cap, bool basename_only) -> const char* {
        if (!w) return "(null)";
        if (basename_only) for (const wchar_t* p = w; *p; ++p) if (*p == L'\\' || *p == L'/') w = p + 1;
        size_t i = 0;
        for (; i + 1 < cap && w[i]; ++i) dst[i] = (w[i] >= 0x20 && w[i] < 0x7f) ? static_cast<char>(w[i]) : '?';
        dst[i] = '\0';
        return dst;
    };
    char ebuf[128], fbuf[128], pbuf[128];
    std::fprintf(stderr, "[harness] _invalid_parameter: expr=%s func=%s file=%s:%u (tid=%lu)\n",
                 w2a(expr, ebuf, sizeof(ebuf), false), w2a(func, fbuf, sizeof(fbuf), false),
                 w2a(file, pbuf, sizeof(pbuf), true), line, static_cast<unsigned long>(GetCurrentThreadId()));
    void* frames[24] = {};
    const USHORT n = CaptureStackBackTrace(1, 24, frames, nullptr);
    const HANDLE proc = GetCurrentProcess();
    SymSetOptions(SymGetOptions() | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
    (void)SymInitialize(proc, nullptr, TRUE);
    alignas(SYMBOL_INFO) char sym_buf[sizeof(SYMBOL_INFO) + 256] = {};
    auto* sym = reinterpret_cast<SYMBOL_INFO*>(sym_buf);
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 255;
    for (USHORT i = 0; i < n; ++i) {
        const DWORD64 pc = static_cast<DWORD64>(reinterpret_cast<uintptr_t>(frames[i]));
        char mod_name[64] = "?";
        DWORD64 rva = 0;
        HMODULE mod = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(frames[i]), &mod) && mod) {
            char mp[MAX_PATH] = {};
            if (GetModuleFileNameA(mod, mp, MAX_PATH) > 0) {
                const char* b = std::strrchr(mp, '\\');
                std::snprintf(mod_name, sizeof(mod_name), "%s", b ? b + 1 : mp);
            }
            rva = pc - static_cast<DWORD64>(reinterpret_cast<uintptr_t>(mod));
        }
        DWORD64 disp = 0;
        const bool has_sym = SymFromAddr(proc, pc, &disp, sym) != FALSE;
        IMAGEHLP_LINE64 li{sizeof(IMAGEHLP_LINE64)};
        DWORD ldisp = 0;
        const bool has_line = SymGetLineFromAddr64(proc, pc, &ldisp, &li) != FALSE && li.FileName != nullptr;
        const char* src = has_line ? (std::strrchr(li.FileName, '\\') ? std::strrchr(li.FileName, '\\') + 1 : li.FileName) : "";
        if (has_sym && has_line)
            std::fprintf(stderr, "[harness]   #%02u 0x%016llx %s+0x%llx %s+0x%llx (%s:%lu)\n", i, pc, mod_name, rva, sym->Name, disp, src, li.LineNumber);
        else if (has_sym)
            std::fprintf(stderr, "[harness]   #%02u 0x%016llx %s+0x%llx %s+0x%llx\n", i, pc, mod_name, rva, sym->Name, disp);
        else
            std::fprintf(stderr, "[harness]   #%02u 0x%016llx %s+0x%llx\n", i, pc, mod_name, rva);
    }
    std::fflush(stderr);
    return n > 0 ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(frames[0])) : 0;
}

LONG CALLBACK vectored_handler(EXCEPTION_POINTERS* info) {
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    if ((code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR) && guest::host_probe_active())
        return EXCEPTION_CONTINUE_SEARCH;  // a probe's own __except handles it (host_probe.h)
    const char* kind = nullptr;
    switch (code) {
        case EXCEPTION_ACCESS_VIOLATION: kind = "host_access_violation"; break;
        case EXCEPTION_IN_PAGE_ERROR: kind = "host_in_page_error"; break;
        case EXCEPTION_ILLEGAL_INSTRUCTION: kind = "host_illegal_instruction"; break;
        case EXCEPTION_PRIV_INSTRUCTION: kind = "host_privileged_instruction"; break;
        case EXCEPTION_INT_DIVIDE_BY_ZERO:
        case EXCEPTION_INT_OVERFLOW: kind = "host_integer_divide"; break;
        case EXCEPTION_STACK_OVERFLOW: kind = "host_stack_overflow"; break;
        case EXCEPTION_BREAKPOINT: kind = "host_breakpoint"; break;
        default: return EXCEPTION_CONTINUE_SEARCH;  // C++ exceptions etc.
    }
    uint64_t address = 0;
    if ((code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR) && info->ExceptionRecord->NumberParameters >= 2)
        address = static_cast<uint64_t>(info->ExceptionRecord->ExceptionInformation[1]);
    const uint64_t pc = reinterpret_cast<uint64_t>(info->ExceptionRecord->ExceptionAddress);
    park_late_guest_fault(kind);  // before the stack hint and minidump of a real fault
    print_host_stack_hint(info->ContextRecord->Rsp);
    if (code != EXCEPTION_BREAKPOINT && !g_finishing.load()) {
        const std::string path = guest::minidump::select_path(g_options.report, "host", kind, static_cast<uint32_t>(GetCurrentProcessId()));
        if (write_minidump(path, info)) {
            g_minidump_path = path;
            std::fprintf(stderr, "[host-stack] minidump written to %s\n", path.c_str());
        }
    }
    host_fault(kind, address, pc, kExitHostFault);
}

// Dump memory provider (guest/minidump_writer.h set_memory_provider; runs on the requesting thread,
// possibly in a fault handler, so no heap): guest stacks and register-referenced guest memory as
// host address ranges, planned by guest::minidump::plan_guest_memory. Serialized by the writer.
size_t guest_dump_ranges(guest::minidump::Writer::MemoryRange* out, size_t max) {
    constexpr size_t kThreads = 256, kPlanned = 1024;
    uint64_t guest_base = 0, space_base = 0, space_size = 0;
    if (!guest::guest_address_space(&guest_base, &space_base, &space_size)) return 0;
    static guest::GuestThreadSnapshot snapshots[kThreads];
    static guest::minidump::GuestThreadRegs regs[kThreads];
    static guest::minidump::VaRange plan[kPlanned];
    const size_t threads = guest::snapshot_guest_threads(snapshots, kThreads);
    for (size_t i = 0; i < threads; ++i) {
        regs[i].rsp = snapshots[i].rsp;
        regs[i].stack_limit = snapshots[i].stack_limit;
        regs[i].stack_top = snapshots[i].stack_top;
        std::memcpy(regs[i].gpr, snapshots[i].gpr, sizeof(regs[i].gpr));
    }
    const size_t planned = guest::minidump::plan_guest_memory(regs, threads, space_base, space_size,
                                                              guest::minidump::GuestMemoryLimits{}, plan, kPlanned);
    size_t n = 0;
    for (size_t i = 0; i < planned && n < max; ++i) out[n++] = {guest_base + plan[i].base, plan[i].size};
    return n;
}

void install_host_fault_handlers() {
    guest::minidump::Writer::init();  // the dump helper process before any fault
    if (g_options.dump_guest_memory) guest::minidump::Writer::set_memory_provider(&guest_dump_ranges);
    guest::set_fault_hook(&guest_fault_hook);
    // Last in the vectored chain: the os layer's handlers (lazy commit-on-first-touch, #1077, and
    // shared-view write tracking) resolve their faults and resume; they are registered on first
    // use, which can come before this point, and a handler added first would take those faults
    // for host crashes.
    AddVectoredExceptionHandler(0, &vectored_handler);
}
#else
constexpr guest::HostFunctionStartFn host_function_start = nullptr;  // heuristic mapping

size_t capture_host_stack(void** frames, size_t max_frames) {
    const int n = backtrace(frames, static_cast<int>(std::min<size_t>(max_frames, 128)));
    return n > 0 ? static_cast<size_t>(n) : 0;
}

void signal_handler(int sig, siginfo_t* info, void* raw_context) {
    const char* kind = sig == SIGSEGV   ? "host_access_violation"
                       : sig == SIGBUS  ? "host_bus_error"
                       : sig == SIGILL  ? "host_illegal_instruction"
                       : sig == SIGFPE  ? "host_integer_divide"
                       : sig == SIGTRAP ? "host_breakpoint"
                                        : "host_signal";
    uint64_t pc = 0;
#if defined(__x86_64__) && defined(__linux__)
    pc = static_cast<uint64_t>(static_cast<ucontext_t*>(raw_context)->uc_mcontext.gregs[REG_RIP]);
#else
    (void)raw_context;
#endif
    host_fault(kind, reinterpret_cast<uint64_t>(info->si_addr), pc, kExitHostFault);
}

void install_host_fault_handlers() {
    static std::vector<uint8_t> alt_stack(1 << 20);
    stack_t ss{};
    ss.ss_sp = alt_stack.data();
    ss.ss_size = alt_stack.size();
    sigaltstack(&ss, nullptr);
    struct sigaction sa{};
    sa.sa_sigaction = &signal_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP}) {
        sigaction(sig, &sa, nullptr);
    }
}
#endif

// ---------------------------------------------------------------------------
// The boot
// ---------------------------------------------------------------------------

void run_boot_thread() {
#ifdef _WIN32
    ULONG guarantee = 256 * 1024;  // room for the report after a stack overflow
    SetThreadStackGuarantee(&guarantee);
#else
    install_host_fault_handlers();  // sigaltstack is per thread
#endif
#ifdef PG6_BOOT_PROGRAM
    // A program build: the executable plus guest DLLs (guest/program_loader.h, R12); every
    // module's image is <program-dir>/<module>/image/guest.pgim.
    guest::ProgramBoot program_boot;
    const std::filesystem::path program_dir(g_options.program_dir);
    const guest::ImageSource source =
        [&](const Pg6ProgramModule& module) -> std::unique_ptr<os::pgim::ImageReader> {
        auto reader = std::make_unique<FileReader>();
        const std::filesystem::path path = program_dir / module.module / "image" / "guest.pgim";
        if (!reader->open(path.string())) {
            std::fprintf(stderr, "[harness] cannot open %s\n", path.string().c_str());
            return nullptr;
        }
        return reader;
    };
    guest::ProgramLoadOptions load_options;
    load_options.module_directory = g_options.cwd.empty() ? std::string() : g_options.cwd + "\\";
    const guest::ProgramError program_error =
        guest::prepare_program_boot(pg6_program, source, load_options, program_boot);
    if (!program_error.ok()) {
        std::fprintf(stderr, "[harness] program not bootable: %s (module %zu) %s\n",
                     guest::program_error_name(program_error.code), program_error.module,
                     program_error.detail.c_str());
        g_result = kExitUsage;
        return;
    }
    guest::BootConfig& cfg = program_boot.config;
#else
    FileReader reader;
    if (!reader.open(g_options.pgim)) {
        std::fprintf(stderr, "[harness] cannot open %s\n", g_options.pgim.c_str());
        g_result = kExitUsage;
        return;
    }
    guest::BootConfig cfg;
    guest::BootModule exe;
    exe.image = &reader;
    exe.name = g_options.name;
#ifdef PG6_BOOT_LINKED_GUEST
    const auto* table = PG6_CAT(__playgta6_lifted_functions_, PG6_BOOT_MODULE);
    const auto count = static_cast<size_t>(PG6_CAT(__playgta6_lifted_function_count_, PG6_BOOT_MODULE));
    exe.lifted_tables.emplace_back(table, count);
    exe.imports = std::span<const Pg6BootImport>(reinterpret_cast<const Pg6BootImport*>(pg6_import_thunks),
                                                 pg6_import_thunk_count);
#endif
    cfg.modules.push_back(std::move(exe));
#endif
    cfg.command_line = g_options.cmdline;
    cfg.working_directory = g_options.cwd;
    cfg.stack_size = g_options.stack;
    cfg.survey = g_options.survey;
    cfg.survey_return = g_options.survey_return;
    cfg.max_dispatches = g_options.max_calls;
    cfg.max_wall_ms = g_options.max_ms;
    cfg.present_pacing = g_options.present_pacing;
    cfg.present_honor_interval = g_options.present_honor_interval;
    cfg.bink_skip = g_options.bink_skip;
    cfg.dynamic_descriptors = g_options.dynamic_descriptors;
    if (!g_options.dynamic_descriptors_explicit) {
        if (const char* v = std::getenv("PG6_DYNAMIC_DESCRIPTORS"); v != nullptr && v[0] != '\0') {
            cfg.dynamic_descriptors = std::strtoul(v, nullptr, 10) != 0;
        }
    }
    cfg.dynamic_descriptors_mb = g_options.dynamic_descriptors_mb;
    if (!g_options.dynamic_descriptors_mb_explicit) {
        if (const char* v = std::getenv("PG6_DYNAMIC_DESCRIPTORS_MB"); v != nullptr && v[0] != '\0') {
            cfg.dynamic_descriptors_mb = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        }
    }
    const bool browser_profile_on =
        g_options.browser_profile || playgta6::guest::browser_profile::env_truthy(std::getenv("PG6_BROWSER_PROFILE"));
    if (g_options.gpu_budget_mb != 0) {
        cfg.gpu_memory_budget_mb = g_options.gpu_budget_mb;
        cfg.gpu_memory_budget_source = "cli";
    } else if (const char* v = std::getenv("PG6_GPU_BUDGET_MB"); v != nullptr && v[0] != '\0') {
        if (const uint32_t mb = static_cast<uint32_t>(std::strtoul(v, nullptr, 10)); mb != 0) {
            cfg.gpu_memory_budget_mb = mb;
            cfg.gpu_memory_budget_source = "env";
        }
    } else if (!browser_profile_on && cfg.gpu_memory_budget_mb == 0) {
        const auto tb = gpu::resolve_texture_budget(0, nullptr, os::dedicated_video_memory_bytes(),
                                                    gpu::kDefaultNativeMaxTextureBudgetBytes);
        cfg.gpu_memory_budget_mb = static_cast<uint32_t>(tb.bytes >> 20);
        cfg.gpu_memory_budget_source = tb.source;
    }
    cfg.fence_publish_lag = g_options.fence_lag;  // run_boot applies it to the device options
    cfg.run_tls_callbacks = g_options.tls_callbacks;
    cfg.call_entry = g_options.entry;
    cfg.log_progress = !g_options.quiet;
    cfg.fault_record = g_options.fault_record;
    cfg.browser_parity_hard_stop = browser_profile_on;
    cfg.watch_guest_va = g_options.watch;
    cfg.probe_specs = g_options.probe_specs;
    cfg.probe_out = g_options.probe_specs.empty() ? std::string()
                    : !g_options.probe_out.empty() ? g_options.probe_out
                                                   : (g_options.report.empty() ? std::string("probe") : g_options.report) + ".probe.jsonl";
    cfg.record_indirect_targets = g_options.record_indirect_targets;
    cfg.capture_host_stack = &capture_host_stack;
    cfg.import_trace_limit = g_options.import_trace.empty() ? 0 : g_options.import_trace_limit;
    cfg.arena_log_limit = static_cast<size_t>(g_options.arena_log_limit);
    cfg.host_function_start = host_function_start;
    cfg.console_mode = static_cast<uint32_t>(g_options.console_mode);
    cfg.sandbox_id = g_options.sandbox_id;
    playgta6::os::gdk::gamesave::set_save_dir(g_options.save_dir);
    playgta6::os::gdk::provider::parse_user_age_group(g_options.user_age_group, &cfg.user_age_group);
    cfg.off_thread_fault = &off_thread_fault;
    cfg.guest_thread_started = &profile_thread_started;
    if (!g_options.hw_watch.empty()) {
        const std::string out = !g_options.hw_watch_out.empty() ? g_options.hw_watch_out
                                : (g_options.report.empty() ? std::string("hwwatch") : g_options.report) + ".hwwatch.jsonl";
        const bool started = guest::start_hw_watch(
            g_options.hw_watch, out,
            // Identity-mapped guest memory: a checked host read (heap pages the arena's protection
            // check refuses, e.g. physical views, still resolve), never a fault.
            [](uint64_t va, void* dst, size_t len) {
#ifdef _WIN32
                SIZE_T got = 0;
                return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(va), dst, len, &got) != 0 &&
                       got == len;
#else
                return os::win32::get_vmem_arena()->read(va, dst, len);
#endif
            },
            [] { return guest::boot_elapsed_ms(); });
        std::fprintf(stderr, "[harness] --hw-watch: %zu slot(s) -> %s%s\n", g_options.hw_watch.size(), out.c_str(),
                     started ? "" : " (not started)");
    }
    const guest::BootResult result = guest::run_boot(cfg);
    guest::stop_hw_watch();
#ifdef PLAYGTA6_NATIVE_EXECUTOR
    hold_window_on_fault(result.status == guest::BootStatus::Fault, result.summary);
    stop_live_window();
#endif
    playgta6::os::gdk::gamesave::flush_all();  // exit: nothing the title saved stays only in cache
    if (!g_finishing.exchange(true)) {
        write_outputs(g_options.quiet);
    }
    g_result = static_cast<int>(result.status);
}

#ifdef _WIN32
DWORD WINAPI boot_thread_entry(void*) {
    playgta6::os::host_alloc_set_thread_tag(playgta6::os::HostAllocTag::GuestShim);
    run_boot_thread();
    return 0;
}
#else
void* boot_thread_entry(void*) {
    playgta6::os::host_alloc_set_thread_tag(playgta6::os::HostAllocTag::GuestShim);
    run_boot_thread();
    return nullptr;
}
#endif

void start_watchdog() {
    if (g_options.watchdog_ms == 0) {
        return;
    }
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(g_options.watchdog_ms));
        arm_exit_backstop(kExitWatchdog);
        if (g_options.test_stall_report) {  // tests/test_boot_watchdog_e2e.cpp: only the backstop can end this
            for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
        }
#ifdef _WIN32
        // First, before touching any runtime state (a hang may hold any lock): every thread's
        // stack on stderr and a dump of all threads, both written by the helper process.
        char line[160];
        std::snprintf(line, sizeof(line), "[harness] watchdog: %llu ms elapsed, the run did not end; thread stacks follow\n",
                      static_cast<unsigned long long>(g_options.watchdog_ms));
        raw_stderr(line);
        const std::string path = guest::minidump::select_path(g_options.report, "host", "host_watchdog_timeout",
                                                              static_cast<uint32_t>(GetCurrentProcessId()));
        if (guest::minidump::Writer::dump_threads(path.c_str(), "watchdog", 20000)) {
            if (g_minidump_path.empty()) g_minidump_path = path;
            raw_stderr(("[harness] watchdog: all-thread dump written to " + path + "\n").c_str());
        }
#endif
        // Reads the boot's state while the guest may still run: diagnostic, racy by nature.
        host_fault("host_watchdog_timeout", 0, 0, kExitWatchdog);
    }).detach();
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    // The out-of-process minidump writer is this executable (guest/minidump_writer.h).
    if (const int helper = guest::minidump::Writer::run_helper_if_requested(argc, argv); helper >= 0) return helper;
#endif
    if (!parse(argc, argv, g_options)) {
        usage();
        return kExitUsage;
    }
    for (uint64_t h : g_options.watch_pipeline) gpu::pipeline_draw_table().watch(h);
    guest::set_build_info_json(PG6_BUILD_INFO_JSON);
    os::host_sleep::raise_timer_resolution();  // guest timed waits otherwise wake on the 15.6 ms tick
    os::scarlett::guest_api::set_dstorage_worker_threads(static_cast<uint32_t>(g_options.dstorage_workers));
    {
        // BCPack tables: user-supplied only (docs/BCPACK.md). A bad --bcpack-tables file is a usage
        // error; a bad PLAYGTA6_BCPACK_TABLES only warns (BCPack requests then fail E_NOTIMPL).
        const char* env = std::getenv("PLAYGTA6_BCPACK_TABLES");
        const bool from_flag = !g_options.bcpack_tables.empty();
        const std::string path = from_flag ? g_options.bcpack_tables : (env != nullptr ? env : "");
        if (!path.empty()) {
            std::string error;
            if (!os::bcpack::load_tables_file(path, &error)) {
                std::fprintf(stderr, "[harness] %s: BCPack tables not loaded: %s\n", from_flag ? "error" : "warning",
                             error.c_str());
                if (from_flag) {
                    return kExitUsage;
                }
            }
        }
        const auto active = os::bcpack::active_tables();
        std::fprintf(stderr, "[harness] %s\n", os::bcpack::tables_status_line(active.get(), path).c_str());
    }
    // Write tracking on the guest address space (Windows): the GPU layer then compares only the
    // written pages of CPU-visible buffers at each ExecuteCommandLists instead of whole buffers.
    os::set_write_tracking(true);
    // Claim the guest address space before anything else can map into it.
    os::VirtualMemoryArena* arena = os::win32::get_vmem_arena();
    std::fprintf(stderr,
                 "[harness] guest address space 0x%" PRIx64 "..0x%" PRIx64 ", %s (guest base 0x%" PRIx64 ")\n",
                 arena->space_base(), arena->space_base() + arena->space_size(),
                 arena->is_identity() ? "identity-mapped" : "NOT identity-mapped", arena->guest_base());
    if (!arena->is_identity()) {
        std::fprintf(stderr,
                     "[harness] warning: lifted code built without the guest-base seam addresses guest "
                     "memory 1:1 and will fault on the first guest memory access\n");
    }

    std::unique_ptr<DirectoryServer> server;
    std::unique_ptr<os::HttpfsMailbox> mailbox;
    std::unique_ptr<os::HttpfsMailboxClient> client;
    if (!g_options.game_dir.empty()) {
        server = std::make_unique<DirectoryServer>(std::filesystem::path(g_options.game_dir));
        mailbox = std::make_unique<os::HttpfsMailbox>();
        os::HttpfsMailboxClient::init_mailbox(*mailbox);
        client = std::make_unique<os::HttpfsMailboxClient>(
            mailbox.get(), [srv = server.get()](os::HttpfsMailbox& mb) { srv->handle(mb); });
        os::httpfs_attach_client(client.get());
        os::win32::set_httpfs_client(client.get());
    }

#ifdef _WIN32
    install_host_fault_handlers();
    guest::terminate_hook::install(&terminate_handler_report);  // every thread, not just this one
    // abort() without a handler fast-fails (0xC0000409, no report, WER): exit with 3 instead.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_invalid_parameter_handler([](const wchar_t* expr, const wchar_t* func, const wchar_t* file, unsigned line, uintptr_t) {
        const uint64_t top_pc = print_invalid_parameter_stack(expr, func, file, line);
        host_fault("host_invalid_parameter", 0, top_pc, kExitHostFault);
    });
#else
    std::set_terminate(&terminate_handler_report);
#endif
    std::signal(SIGABRT, &abort_signal_report);
    {
        gpu::d3d12_guest::DeviceOptions device_options;
        device_options.refuse_native_pipelines = !g_options.native_pipelines;
        device_options.fence_publish_lag = g_options.fence_lag;
        device_options.defer_gpu_objects = !g_options.eager_gpu_objects;
        // The features of the WebGPU device that replays the run (by default the browser player's):
        // without them BC and 16-bit normalized textures get substitute formats and their guest
        // texels are never uploaded.
        device_options.bridge.features = static_cast<uint32_t>(g_options.wgpu_features & gpu::pso::WgpuFeature::All);
        std::fprintf(stderr, "[harness] WebGPU features 0x%x\n", device_options.bridge.features);
        // --dump-inputs: the bridge logs how the listed pipelines' table slots decoded ([slot-trace]).
        device_options.bridge.slot_trace_keys = g_options.dump_inputs;
        device_options.bridge.slot_trace_presents = g_options.dump_targets_at;
        if (!g_options.dump_pipelines.empty()) {
            // The dump is derived from the title: any directory, but never inside a repository
            // checkout (an ancestor holding `.git`) unless it sits under a gitignored `work` dir.
            std::error_code ec;
            const std::filesystem::path dir = std::filesystem::absolute(g_options.dump_pipelines, ec);
            bool under_work = false;
            for (const auto& part : dir) {
                under_work = under_work || part == "work";
            }
            bool in_repo = false;
            for (std::filesystem::path p = dir; !ec && !in_repo && p.has_relative_path();) {
                in_repo = std::filesystem::exists(p / ".git", ec);
                const std::filesystem::path parent = p.parent_path();
                if (parent == p) break;
                p = parent;
            }
            if (ec || (in_repo && !under_work)) {
                std::fprintf(stderr, "[harness] --dump-pipelines must not name a directory inside a repository checkout (use a path outside it, or under a `work` directory)\n");
                return kExitUsage;
            }
            device_options.dump_dir = dir.string();
        }
        if (!g_options.shader_pack.empty()) {
            // Only the header + entry table are read (a merged pack is several GB).
            std::error_code size_ec;
            const uint64_t file_size = std::filesystem::file_size(g_options.shader_pack, size_ec);
            std::ifstream in(g_options.shader_pack, std::ios::binary);
            std::vector<uint8_t> bytes(gpu::kShaderPackHeaderBytes);
            in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            bytes.resize(static_cast<size_t>(in.gcount()));
            uint32_t pack_count = 0, pack_version = 0;
            auto index = std::make_shared<gpu::ShaderPackIndex>();
            auto pack_sizes = std::make_shared<gpu::ShaderPackSizes>();
            std::string error;
            bool pack_ok = gpu::parse_shader_pack_header(bytes.data(), bytes.size(), &pack_count, &error, &pack_version);
            if (pack_ok) {
                const uint64_t entry_bytes = gpu::shader_pack_entry_bytes(pack_version);
                const uint64_t avail = (!size_ec && file_size >= gpu::kShaderPackHeaderBytes)
                                           ? (file_size - gpu::kShaderPackHeaderBytes)
                                           : 0;
                if (size_ec || (entry_bytes != 0 && uint64_t{pack_count} > avail / entry_bytes)) {
                    error = "WGPK entry table exceeds the file";
                    pack_ok = false;
                } else {
                    const size_t toc_bytes = static_cast<size_t>(gpu::kShaderPackHeaderBytes + uint64_t{pack_count} * entry_bytes);
                    bytes.resize(toc_bytes);
                    in.read(reinterpret_cast<char*>(bytes.data() + gpu::kShaderPackHeaderBytes),
                            static_cast<std::streamsize>(toc_bytes - gpu::kShaderPackHeaderBytes));
                    if (static_cast<size_t>(in.gcount()) != toc_bytes - gpu::kShaderPackHeaderBytes) {
                        error = "WGPK entry table exceeds the file";
                        pack_ok = false;
                    } else {
                        pack_ok = gpu::parse_shader_pack_index_toc(bytes.data(), bytes.size(), file_size, index.get(), &error, pack_sizes.get());
                    }
                }
            }
            if (!pack_ok) {
                std::fprintf(stderr, "[harness] --shader-pack %s: %s\n", g_options.shader_pack.c_str(), error.c_str());
                return kExitUsage;
            }
            std::fprintf(stderr, "[harness] shader pack %s: %zu key(s)\n", g_options.shader_pack.c_str(), index->size());
            uint64_t index_bytes = uint64_t{index->bucket_count()} * 8 + uint64_t{index->size()} * 32;
            device_options.shader_pack = std::move(index);
            gpu::pipeline_prewarm().set_pack_sizes(std::move(pack_sizes));
            // Stage reflection sidecar (G62): <pack>.reflect.json next to the pack, when present.
            const std::string sidecar = g_options.shader_pack + ".reflect.json";
            std::string json;
            if (read_file_text(sidecar.c_str(), &json)) {
                auto reflection = std::make_shared<gpu::StageReflectionIndex>();
                if (!gpu::parse_stage_reflection_json(json, reflection.get(), &error)) {
                    std::fprintf(stderr, "[harness] %s: %s\n", sidecar.c_str(), error.c_str());
                    return kExitUsage;
                }
                // The native executor renumbers pack shaders on request (pack_key_code(key, shift)):
                // fragment stages of a pack numbered before #1868 move to @binding(128+) so their
                // bindings never collide with the vertex stage's in the joined layout.
                // Only with that executor attached (--window / --live-executor); a capture replayed in
                // the browser worker keeps the pack's numbering (as does --no-fragment-binding-shift).
                const size_t shifted =
                    (g_options.window || g_options.live_executor) && g_options.fragment_binding_shift
                        ? gpu::shift_legacy_fragment_bindings(reflection.get(), gpu::kLegacyFragmentBindingShift,
                                                              device_options.shader_pack.get())
                        : 0;
                std::fprintf(stderr, "[harness] stage reflection %s: %zu stage(s), %zu legacy fragment stage(s) renumbered\n",
                             sidecar.c_str(), reflection->size(), shifted);
                uint64_t reflection_bytes = uint64_t{reflection->bucket_count()} * 8;
                for (const auto& kv : *reflection) {
                    reflection_bytes += 24 + sizeof(gpu::StageReflection) +
                                        kv.second.vertex_inputs.capacity() * sizeof(gpu::ReflectedVertexInput) +
                                        kv.second.bindings.capacity() * sizeof(gpu::ReflectedBinding) +
                                        kv.second.address_sources.capacity() * sizeof(kv.second.address_sources[0]);
                }
                guest::note_host_table_bytes(index_bytes, reflection_bytes);
                device_options.stage_reflection = std::move(reflection);
            }
        }
        // Pipeline prewarm: warm list from the per-title cache, built ahead of first use in the background.
        if (device_options.shader_pack) {
            gpu::pipeline_prewarm().set_pack_index(device_options.shader_pack);
            const std::string warm_path = g_options.pipeline_warm_list.empty()
                                              ? gpu::default_warm_list_path(g_options.name.empty() ? "title" : g_options.name)
                                              : g_options.pipeline_warm_list;
            std::string message;
            const uint32_t queued = gpu::prewarm_host_configure(warm_path, &message);
            std::fprintf(stderr, "[harness] pipeline warm list %s: %s (%u queued)\n", warm_path.c_str(), message.c_str(), queued);
            if (queued != 0) {
                gpu::prewarm_host_start(
                    {[]() { return static_cast<bool>(gpu::d3d12_xs_exports::current_device()); },
                     [](uint32_t kind, uint64_t k0, uint64_t k1) {
                         auto device = gpu::d3d12_xs_exports::current_device();
                         return device && device->prewarm_pack_modules(kind, k0, k1);
                     },
                     [](uint32_t task, uint32_t kind, uint64_t k0, uint64_t k1, const std::vector<uint8_t>& detail) {
                         auto device = gpu::d3d12_xs_exports::current_device();
                         if (!device) return gpu::PrewarmBuild::Failed;
                         switch (device->prewarm_pipeline(task, kind, k0, k1, detail)) {
                             case gpu::bridge::PrewarmPipelineResult::Built: return gpu::PrewarmBuild::Built;
                             case gpu::bridge::PrewarmPipelineResult::Lost: return gpu::PrewarmBuild::Lost;
                             default: return gpu::PrewarmBuild::Failed;
                         }
                     },
#ifdef PLAYGTA6_NATIVE_EXECUTOR
                     // --live-executor: build only while the pump is idle, so a prewarm compile never
                     // queues ahead of the title's own batches (it starved the menu-to-ingame load).
                     []() { return !g_live_started || g_live.idle(); },
                     // ... but a busy pump still takes one build per interval while the pump queue
                     // has low backlog and the compile gate has headroom, so prewarm is not starved
                     // for hundreds of seconds by a single giant DXC compile in flight.
                     []() { return g_live_started && g_live.low_backlog(2) && ne::prewarm_compile_headroom(); },
                     10u
#else
                     {}
#endif
                    });
            }
        }
        gpu::d3d12_xs_exports::set_device_options(std::move(device_options));
    }
    // R40: the report always carries the D3D12 layer's work totals (draws / dispatches emitted vs
    // skipped by reason), and the capture's per-Present samples when a capture runs.
    {
        const bool with_presents = !g_options.gpu_capture.empty();
        static bool s_with_presents = false;
        s_with_presents = with_presents;
        guest::set_report_extension([]() {
            namespace dg = gpu::d3d12_guest;
            std::string o;
            o.reserve(4096);
            o.append("\"gpu_work\": {");
            char num[32];
            for (size_t i = 0; i < static_cast<size_t>(dg::Work::Count); ++i) {
                const dg::Work w = static_cast<dg::Work>(i);
                if (i != 0) o.append(", ", 2);
                o.push_back('"');
                o.append(dg::work_name(w));
                o.append("\": ", 3);
                const int n = std::snprintf(num, sizeof(num), "%" PRIu64, dg::work_total(w));
                if (n > 0) o.append(num, static_cast<size_t>(n));
            }
            o.append(", \"drops_by_program\": ");
            o.append(dg::drop_table().by_program_json());
            o.push_back('}');
            o.append(",\n  \"browser_profile\": ");
            o.append(g_browser_profile_json);
            o.append(",\n  \"pipeline_prewarm\": ");
            o.append(gpu::prewarm_host_report_json());
            o.append(",\n  \"pipeline_pending\": ");
            o.append(gpu::pipeline_pending_report_json());
            o.append(",\n  \"pipeline_draws\": ");
            o.append(gpu::pipeline_draw_table().json());
#ifdef PLAYGTA6_NATIVE_EXECUTOR
            {
                // stop_live_window() ran before the report: use the stats it captured on the executor thread.
                std::lock_guard<std::mutex> lock(g_live_final_mutex);
                if (g_live_final_stats != "null") {
                    o.append(",\n  \"native_executor\": ");
                    o.append(g_live_final_stats);
                } else if (g_live_started) {
                    o.append(",\n  \"native_executor\": ");
                    o.append(g_live.stats_json());
                }
                if (!g_gpu_stall_record.empty()) {
                    o.append(",\n  \"gpu_stall\": ");
                    o.append(g_gpu_stall_record);
                }
                if (g_live_started) {
                    o.append(",\n  \"live_pump\": ");
                    o.append(g_live.stats_json());
                }
            }
#endif
            o.append(",\n  \"rt\": ");
            o.append(gpu::rt_arena::report_json());
            o.append(",\n  \"rt_bvh_builder\": ");
            o.append(gpu::rt_bvh_bridge::stats_json());
            o.append(",\n  \"dyn_heap\": ");
            o.append(gpu::dyn_heap::report_json());
            // Per-pipeline GPU time (#1608): fed by the native executor's timestamp queries
            // (--window); "available": false with the reason when nothing was measured.
            o.append(",\n  \"gpu_time\": ");
            o.append(dg::gpu_time_table().json());
            o.append(",\n  \"gpu_drop_table\": ");
            o.append(dg::drop_table().detail_json());
            o.append(",\n  \"indirect_skips\": ");
            o.append(gpu::indirect_skip_table().json());
            o.append(",\n  \"binding_fallbacks\": ");
            o.append(dg::binding_fallback_table().detail_json());
            {
                namespace ar = os::audio_report;
                const os::scarlett::guest_api::AudioEndpointStats a = os::scarlett::guest_api::audio_endpoint_stats();
                const os::scarlett::guest_api::XApuStats x = os::scarlett::guest_api::xapu_stats();
                ar::Totals t;
                t.render_frames = a.render_frames;
                t.render_nonzero_frames = a.render_nonzero_frames;
                t.render_silent_releases = a.render_silent_releases;
                t.spatial_passes = a.spatial_passes;
                t.spatial_object_buffers = a.spatial_object_buffers;
                t.spatial_nonzero_buffers = a.spatial_nonzero_buffers;
                t.spatial_nonzero_passes = a.spatial_nonzero_passes;
                t.xapu_decoded_packets = x.decoded_packets;
                t.xapu_failed_packets = x.failed_packets;
                t.xapu_results_posted = x.type3_results;
                t.xapu_commands = x.commands;
                t.xapu_unhandled_commands = x.unhandled_commands;
                t.xapu_type1 = x.type1_commands;
                t.xapu_type2 = x.type2_commands;
                t.xapu_type3 = x.type3_commands;
                t.xapu_type5 = x.type5_commands;
                const Pg6XmaContextCensus xma = pg6_mw_xma_context_census();
                t.xma_contexts = xma.contexts;
                t.xma_contexts_touched = xma.touched;
                t.xma_contexts_input_valid = xma.input_valid;
                t.xma_contexts_output_pending = xma.output_pending;
                const os::scarlett::guest_api::XmaCommandStats xc = os::scarlett::guest_api::xma_command_stats();
                t.xma_contexts_enabled = xc.enabled_now;
                t.xma_enable_commands = xc.enables + xc.mask_enables;
                t.xma_read_advances = xc.read_advances;
                t.xma_frames = xc.frames;
                t.xma_frames_decoded = xc.frames_decoded;
                t.xma_bad_frames = xc.bad_frames;
                t.xma_blocks_written = xc.blocks_written;
                t.xma_input_exhausted = xc.input_exhausted;
                o += ",\n  \"audio\": " + ar::to_json(t, ar::windows().nonsilent_windows(), ar::windows().clamped.load());
                if (g_options.audio_out) {
                    o += ",\n  \"audio_out\": " + playgta6::os::audio_out::report_json(
                                                      g_audio_wasapi.open(), g_audio_wasapi.device_rate(),
                                                      g_audio_feed.buffer().stats(), g_audio_out_error,
                                                      g_audio_wasapi.device_channels(),
                                                      g_audio_wasapi.device_channel_mask(),
                                                      playgta6::os::audio_out::steady_now_us() -
                                                          playgta6::guest::boot_elapsed_ms() * 1000ull,
                                                      g_audio_wasapi.mmcss_mode(),
                                                      g_audio_wasapi.mmcss_registered());
                }
            }
            if (s_with_presents) {
                o += ",\n  \"presents\": " + gpu::frame_capture_presents_json();
            }
            return o;
        });
    }
    if (!g_options.gpu_capture.empty()) {
        gpu::FrameCaptureConfig capture;
        capture.path = g_options.gpu_capture;
        capture.frames = static_cast<uint32_t>(std::max<uint64_t>(1, g_options.gpu_capture_frames));
        capture.keep_payloads = g_options.gpu_capture_payloads;
        capture.thin_uploads = static_cast<uint32_t>(g_options.gpu_capture_thin_uploads);
        capture.start_ms = g_options.gpu_capture_start_ms;
        capture.attach = !(g_options.window || g_options.live_executor);  // with --window / --live-executor the live observer feeds the capture
        capture.deferred = g_options.gpu_capture_start_ms != 0 || g_options.gpu_capture_start_at_script;
        if (capture.deferred) {
            std::fprintf(stderr, "[harness] GPU capture deferred until %s\n",
                         g_options.gpu_capture_start_at_script ? "the input script's capture step"
                                                               : (std::to_string(capture.start_ms) + " ms").c_str());
        }
        if (!gpu::frame_capture_start(capture)) {
            std::fprintf(stderr, "[harness] cannot write the GPU capture %s\n", g_options.gpu_capture.c_str());
            return kExitUsage;
        }
        gpu::frame_capture_set_counters([](gpu::FrameCaptureSample* sample) {
            guest::mark_first_present();  // sampled at every Present; only the first one counts
            const guest::LiveCounters c = guest::live_counters();
            sample->dispatches = c.dispatches;
            sample->import_calls = c.import_calls;
            const os::VirtualMemoryArena* arena = os::win32::get_vmem_arena();
            sample->reserved_bytes = arena->reserved_bytes();
            sample->committed_bytes = arena->committed_bytes();
            // Runtime-side state, to tell growth of the runtime from the title's own.
            const os::win32::KernelHandleCounts h = os::win32::live_kernel_handles();
            const guest::com::BridgeStats com = guest::com::bridge_stats();
            const os::GuestHeapStats heap = os::default_guest_heap().stats();
            const gpu::d3d12_state::DescriptorLiveCounts dcount = gpu::d3d12_state::descriptor_live_counts();
            const gpu::bridge::BridgeLiveCounts bcount = gpu::bridge::bridge_live_counts();
            const gpu::d3d12_guest::xbox::FrameWaitTotals waits = gpu::d3d12_guest::xbox::frame_wait_totals();
            namespace dg = gpu::d3d12_guest;
            sample->counters.clear();
            sample->counters.reserve(35 + static_cast<size_t>(dg::Work::Count));
            sample->counters.insert(sample->counters.end(), {
                {"handles_dispatcher", h.dispatcher},
                {"handles_file", h.file},
                {"handles_opaque", h.opaque},
                {"com_live_objects", com.live_objects},
                {"com_guest_bytes", com.guest_bytes_in_use},
                {"lazy_guest_threads", com.lazy_guest_threads},
                {"async_shadows", static_cast<uint64_t>(guest::callbacks::live_async_shadows())},
                {"heap_live_blocks", heap.live_blocks},
                {"heap_live_bytes", heap.live_bytes},
                {"heap_total_allocs", heap.total_allocs},
                {"heap_lock_acquisitions", heap.lock_acquisitions},
                {"heap_lock_contended", heap.lock_contended},
                {"heap_lock_wait_us", heap.lock_wait_ns / 1000},
                // Live descriptor-side objects (backlog 28): all must plateau over a long run.
                {"descriptor_heaps", dcount.heaps},
                {"descriptor_heap_slots", dcount.heap_slots},
                {"bind_groups_cached", bcount.cached_bind_groups},
                {"interned_views", bcount.interned_views},
                {"samplers_live", bcount.samplers},
                {"command_lists_live", bcount.command_lists},
                {"frame_waits", waits.waits},
                {"frame_wait_us", waits.wait_us},
                {"frame_polls", waits.polls},
                {"arena_events", c.arena_events},
            });
            // Recorded GPU work by outcome (gpu/d3d12_guest_objects.h, Work).
            for (size_t w = 0; w < static_cast<size_t>(dg::Work::Count); ++w) {
                sample->counters.emplace_back(dg::work_name(static_cast<dg::Work>(w)),
                                              dg::work_total(static_cast<dg::Work>(w)));
            }
            // DirectStorage (XCRDAPI): what the title's asset loading gets done.
            const os::scarlett::guest_api::DStorageStats ds = os::scarlett::guest_api::dstorage_stats();
            sample->counters.emplace_back("dstorage_requests_completed", ds.requests_completed);
            sample->counters.emplace_back("dstorage_requests_failed", ds.requests_failed);
            sample->counters.emplace_back("dstorage_bcpack_requests", ds.bcpack_requests);
            sample->counters.emplace_back("dstorage_bcpack_decoded", ds.bcpack_decoded);
            sample->counters.emplace_back("dstorage_bytes_delivered", ds.bytes_delivered);
            sample->counters.emplace_back("dstorage_decompressed_requests", ds.decompressed_requests);
            sample->counters.emplace_back("dstorage_file_reads", ds.file_reads);
            // Textures the title fills by writing their memory (no upload call): resource textures
            // and view-only textures (the streamed ones), with the view-only part on its own too.
            const gpu::d3d12_guest::TextureProbeTotals probe = gpu::d3d12_guest::probe_texture_contents(256);
            sample->counters.emplace_back("textures_with_memory", probe.registered);
            sample->counters.emplace_back("textures_with_data", probe.with_data);
            sample->counters.emplace_back("view_textures_with_memory", probe.views_registered);
            sample->counters.emplace_back("view_textures_with_data", probe.views_with_data);
        });
    }
    if (g_options.window && g_options.live_executor) {
        std::fprintf(stderr, "[harness] --window and --live-executor are exclusive\n");
        return kExitUsage;
    }
    if (g_options.window || g_options.live_executor) {
#ifdef PLAYGTA6_NATIVE_EXECUTOR
        if (!start_live_window()) {
            return kExitUsage;
        }
        playgta6::gpu::ro_pack::set_copy_buffer_packet(true);
#else
        std::fprintf(stderr, "[harness] --window / --live-executor needs a build with -DPLAYGTA6_NATIVE_EXECUTOR=ON\n");
        return kExitUsage;
#endif
    }
    // --input-script: a test tool that presses buttons on a schedule through the same InputState
    // the browser's input bridge writes (the title reads it through the GameInput adapter).
    static playgta6::InputState script_input{};
    static std::unique_ptr<playgta6::guest::InputScriptPlayer> script_player;
    static playgta6::InputState host_state{};
    static playgta6::guest::InputHandover input_handover;
    if (!g_options.watch_gpu_va.empty()) {
        std::string error;
        if (!gpu::va_watch::configure(g_options.watch_gpu_va, &error)) {
            std::fprintf(stderr, "[harness] --watch-gpu-va: %s\n", error.c_str());
            return kExitUsage;
        }
        std::fprintf(stderr, "[harness] watching GPU addresses: %s\n", g_options.watch_gpu_va.c_str());
    }
    if (!g_options.audio_dump.empty()) {
        if (!g_audio_dump.open(g_options.audio_dump)) {
            std::fprintf(stderr, "[harness] cannot write %s\n", g_options.audio_dump.c_str());
            return kExitUsage;
        }
    }
    if (g_options.audio_out) {
        g_audio_feed.set_present_source([]() -> uint64_t { return playgta6::guest::boot_present_count(); });
        {
            std::string mm = g_options.audio_mmcss;
            if (mm.empty()) {
                const char* env = std::getenv("PLAYGTA6_AUDIO_MMCSS");
                if (env) mm = env;
            }
            playgta6::os::audio_out::MmcssMode mode = playgta6::os::audio_out::MmcssMode::ProAudio;
            if (!mm.empty() && !playgta6::os::audio_out::parse_mmcss_mode(mm, &mode)) {
                std::fprintf(stderr, "[harness] --audio-mmcss: unknown mode '%s' (pro-audio|audio|off)\n", mm.c_str());
                return kExitUsage;
            }
            g_audio_wasapi.set_mmcss_mode(mode);
        }
        g_audio_out_active = g_audio_wasapi.start(g_audio_feed, &g_audio_out_error);
        if (!g_audio_out_active) {
            std::fprintf(stderr, "[harness] --audio-out: no audio device, continuing silent (%s)\n",
                         g_audio_out_error.c_str());
        }
    }
    if (!g_options.audio_dump.empty() || g_audio_out_active) {
        playgta6::os::audio_downmix::set_stereo_sink(&audio_fanout_sink, nullptr);
    }
    if (!g_options.input_script.empty()) {
        std::string text;
        if (!read_file_text(g_options.input_script.c_str(), &text)) {
            std::fprintf(stderr, "[harness] cannot read the input script %s\n", g_options.input_script.c_str());
            return kExitUsage;
        }
        std::vector<playgta6::guest::InputScriptEvent> events;
        std::string error;
        if (!playgta6::guest::parse_input_script(text, events, error)) {
            std::fprintf(stderr, "[harness] input script %s: %s\n", g_options.input_script.c_str(), error.c_str());
            return kExitUsage;
        }
        std::fprintf(stderr, "[harness] input script %s: %zu event(s)\n", g_options.input_script.c_str(), events.size());
        playgta6::os::scarlett::set_game_input_state(&script_input);
        const bool has_capture_step =
            std::any_of(events.begin(), events.end(), [](const playgta6::guest::InputScriptEvent& e) {
                return e.kind == playgta6::guest::InputStepKind::Capture;
            });
        if (g_options.gpu_capture_start_at_script && !has_capture_step) {
            std::fprintf(stderr, "[harness] --gpu-capture-start-at-script: the input script has no capture step\n");
            return kExitUsage;
        }
        script_player = std::make_unique<playgta6::guest::InputScriptPlayer>(std::move(events), &script_input);
        // wait / repeat steps follow the live present counters (the report's present_samples).
        script_player->set_status_probe([] {
            const guest::PresentStatus p = guest::present_status();
            return playgta6::guest::InputStatus{p.presents, p.draws_per_frame, p.draws_avg};
        });
        if (g_options.gpu_capture_start_at_script) {
            script_player->set_on_capture([] { gpu::frame_capture_begin(); });
        }
        // A scripted tap is shorter than a slow frame (100 ms vs ~450 ms in the scene): latch every
        // press edge so the title's next GameInput reading still sees it once, as with --host-input.
        script_player->set_on_write([] { playgta6::os::scarlett::sample_game_input_presses(); });
        script_player->set_log(true);
        if (g_options.host_input) {
            // Script first, then the real keyboard/pad: at the end of the script or at the first host event.
            script_player->set_live_yield_probe([] { return playgta6::guest::host_input_active(host_state); });
            script_player->set_on_done([](bool yielded) {
                const auto reason = yielded ? playgta6::guest::HandoverReason::HostInput
                                            : playgta6::guest::HandoverReason::ScriptFinished;
                if (input_handover.engage(reason)) {
                    playgta6::os::scarlett::set_game_input_state(&host_state);
                    playgta6::os::scarlett::sample_game_input_presses();
                    std::fprintf(stderr, "[harness] %s\n", playgta6::guest::InputHandover::message(reason));
                }
            });
        }
        script_player->start();
    }
    if (g_options.host_input) {
        static playgta6::guest::host_input::HostInputSource host_source(&host_state);
        {
            playgta6::guest::keymap::Keymap map;
            std::vector<std::string> errors;
            std::string used;
            if (!playgta6::guest::keymap::load_keymap(g_options.keymap_file, map, errors, used)) {
                for (const std::string& e : errors) {
                    std::fprintf(stderr, "[harness] keymap: %s\n", e.c_str());
                }
                return kExitUsage;
            }
            host_source.set_keymap(map);
            std::fprintf(stderr, "[harness] keymap: %s%s\n", used.empty() ? "built-in table" : used.c_str(),
                         map.mouse_look ? " (mouse look on)" : "");
        }
        if (!script_player) {
            playgta6::os::scarlett::set_game_input_state(&host_state);
        }
        // HostInputSource latches press edges directly on every InputState write (and mmdevice's
        // service thread samples <= 10 ms), so no dedicated `pg6-gameinput` thread is needed.
        static playgta6::guest::InputRecorder recorder;
        if (!g_options.record_input.empty()) {
            std::string error;
            if (!recorder.open(g_options.record_input, [] { return guest::present_status().presents; }, error)) {
                std::fprintf(stderr, "[harness] --record-input: %s\n", error.c_str());
                return kExitUsage;
            }
            host_source.set_recorder(&recorder);
            std::fprintf(stderr, "[harness] recording host input to %s\n", g_options.record_input.c_str());
        }
#ifdef PLAYGTA6_NATIVE_EXECUTOR
        g_host_source.store(&host_source);
#endif
        host_source.start();
        std::fprintf(stderr, "[harness] host input: XInput pad + keyboard%s\n",
                     script_player ? " (after the input script)" : "");
    }
    if (!g_options.record_input.empty() && !g_options.host_input) {
        std::fprintf(stderr, "[harness] --record-input needs --host-input\n");
        return kExitUsage;
    }
    start_exit_backstop();
    start_watchdog();
    start_profile();

    const uint64_t host_stack = g_options.host_stack_mb << 20;
#ifdef _WIN32
    HANDLE thread = CreateThread(nullptr, static_cast<SIZE_T>(host_stack), &boot_thread_entry, nullptr,
                                 STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (thread == nullptr) {
        std::fprintf(stderr, "[harness] cannot create the boot thread (host stack %" PRIu64 " MiB)\n",
                     g_options.host_stack_mb);
        return kExitUsage;
    }
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, static_cast<size_t>(host_stack));
    pthread_t thread;
    if (pthread_create(&thread, &attr, &boot_thread_entry, nullptr) != 0) {
        std::fprintf(stderr, "[harness] cannot create the boot thread\n");
        return kExitUsage;
    }
    pthread_join(thread, nullptr);
#endif
    std::fflush(nullptr);
    // Guest threads created by the boot may still run: do not run static destructors under them.
    std::_Exit(g_result);
}
