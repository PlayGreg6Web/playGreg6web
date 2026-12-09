// pg6_native_exec: replays a .pg6trace (gpu/frame_capture.h) through the native executor, frame by
// frame like tools/replay/replay.html, headless or in a window.
//
//   pg6_native_exec --trace <file.pg6trace> [--pack <file.wgsl.pack>] [--reflection <file.reflect.json|layout-manifest.json>]... [--window] [--size WxH]
//                   [--frames N] [--digest-at 0,10,...] [--report <file.json>]
//
// --pack        WGSL pack for hash-only CreateShaderModule payloads (the replay page's --pack)
// --size        swapchain size (default 3840x2160, the replay page's canvas)
// --frames N    stop after frame N (default: all)
// --digest-at   headless: print the replay page's `digest frame` / `swapchain frame` lines for these
//               frames, so the output compares line by line with tools/replay_capture.py
// --dump-frame 0,10,...  headless: write those frames' swapchain image as <dump-dir>/frame-<N>.png (the screenshot
//               PNG encoder, gpu/native_exec/screenshot_model.h; tools/native_replay_compare.py diffs these)
// --dump-dir D  where --dump-frame writes (default: the current directory)
// --dump-targets-at 0,10,... [--dump-targets-dir D]  write every render / storage target of those presents as PNG +
//               index.txt (value stats, draws run / skipped per pass) into D/present-N (gpu/native_exec/target_dump_model.h)
// --dump-targets-only none|colour|depth|storage|bound|run-end[,...]  with --dump-targets-at: copy only those kinds
// --dump-probe all|0xHASH[,...]  with --dump-targets-at: per draw of those pipelines, occlusion counts as run and with
//               depth / stencil Always and no writes (what the vertex stage covers) into D/present-N/probes.txt
// --dump-inputs 0xHASH[,...]  with --dump-targets-at: copy what the first draws of those pipelines read (vertex /
//               index / indirect / bind group buffers) into D/present-N/inputs.txt + inputs/
// --window      present to a native window (Win32) instead; closing it stops the replay
// --show-target <selector>  present this render target / texture instead of the swapchain image (read-only
//               diagnostic for black / garbled screens): <id>, tex:ID, depth:ID, pass:N[:depth], last, cycle, with
//               @layer=L @mip=M @range=LO:HI (gpu/native_exec/show_target_model.h). --window: Ctrl+F7 mip, Ctrl+F8 layer,
//               Ctrl+F9 / Ctrl+F10 previous / next render target (keymap.ini [hotkeys]); the title names what is shown. Headless it shows in
//               the swapchain that --digest-at reads.
// --adapter warp|gpu  warp: Dawn's software fallback adapter (D3D12 WARP; no GPU needed, for CI smoke tests); gpu (default)
// --dawn-cache <dir|off>  persistent Dawn blob cache root ("off" disables; default %LOCALAPPDATA%/playgta6/dawn-cache
//               on --adapter gpu and in --prewarm-only; disabled on --adapter warp unless explicitly passed)
// --no-dawn-cache  disable the Dawn blob cache (cold compile)
// --title <name>  title subdirectory inside the Dawn blob cache (default "title")
// --async-pipelines / --no-async-pipelines  enable/disable async pipeline creation (default off in --trace, on in --prewarm-only)
// --gpu-validation  strict mode: backend validation + an error scope per packet (stats "validation")
// --report      write executor statistics (packets handled / not yet handled by opcode) as JSON
// --prewarm-only --pack <pack> [--dawn-cache <dir>] [--title <name>] [--pipeline-replay <file>] [--replay-threads N]
//               [--compile-concurrency N]
//               no trace: recreate the pipelines of the pack's pipeline replay file (pipeline_replay_model.h) on the
//               title's Dawn blob cache (default %LOCALAPPDATA%/playgta6/dawn-cache, title "title"), then exit. Fills the
//               blob cache for a new pack without running the game; prints the replay counters. The builders are
//               capped by --compile-concurrency N (0 = not bounded; default from the machine's RAM: <= 16 GiB 4, <= 32 GiB 6,
//               else 8 (the browser budget); env PG6_COMPILE_CONCURRENCY), so --replay-threads 12 runs 12 only when that allows it.
//
// Exit codes: 0 ok, 1 error, 77 no WebGPU adapter.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "gpu/native_exec/blob_cache.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/native_exec/target_dump_model.h"
#include "gpu/native_exec/replay_frames.h"
#include "gpu/native_exec/screenshot_model.h"

using namespace playgta6::gpu::native_exec;

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage: pg6_native_exec --trace <file.pg6trace> [--window] [--size WxH] [--frames N]\n"
                 "                       [--adapter warp|gpu] [--dawn-cache <dir|off>] [--no-dawn-cache] [--title <name>]\n"
                 "                       [--async-pipelines] [--dump-frame 0,10,...] [--dump-dir D] [--digest-at 0,10,...] [--report <file.json>]\n"
                 "                       [--show-target <id|tex:ID|depth:ID|pass:N[:depth]|last|cycle>[@layer=L][@mip=M][@range=LO:HI]]\n");
    return 1;
}

bool parse_list(const std::string& text, std::set<uint64_t>* out) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t comma = text.find(',', pos);
        if (comma == std::string::npos) comma = text.size();
        const std::string part = text.substr(pos, comma - pos);
        if (!part.empty()) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(part.c_str(), &end, 10);
            if (!end || *end) return false;
            out->insert(v);
        }
        pos = comma + 1;
    }
    return true;
}

ShotFormat shot_format_from_name(const std::string& n) {
    if (n == "rgba8unorm" || n == "rgba8unorm-srgb") return ShotFormat::Rgba8;
    if (n == "bgra8unorm" || n == "bgra8unorm-srgb") return ShotFormat::Bgra8;
    if (n == "rgb10a2unorm") return ShotFormat::Rgb10a2;
    if (n == "rgba16float") return ShotFormat::Rgba16Float;
    return ShotFormat::Unsupported;
}

}  // namespace

int main(int argc, char** argv) {
    std::string trace, report, pack;
    ExecutorOptions opts;
    opts.width = 3840;
    opts.height = 2160;
    std::vector<std::string> reflections;
    uint64_t max_frames = UINT64_MAX;
    std::set<uint64_t> digest_at, dump_at;
    std::string dump_dir = ".";
    bool prewarm_only = false;
    bool replay_threads_set = false;
    bool no_dawn_cache = false;
    std::string dawn_cache;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--window") {
            opts.window = true;
        } else if (a == "--show-target" && (v = next())) {
            opts.show_target = v;
        } else if (a == "--adapter" && (v = next())) {
            const std::string w = v;
            if (w != "warp" && w != "gpu") return usage();
            opts.force_fallback_adapter = (w == "warp");
        } else if (a == "--gpu-validation") {
            opts.gpu_validation = true;
        } else if (a == "--gpu-error-scopes") {
            opts.gpu_error_scopes = true;
        } else if (a == "--submit-budget-ms" && (v = next())) {
            opts.submit_budget_ns = std::strtoull(v, nullptr, 10) * 1000000ull;
        } else if (a == "--submit-worst-budget-ms" && (v = next())) {
            opts.submit_worst_budget_ns = std::strtoull(v, nullptr, 10) * 1000000ull;
        } else if (a == "--compute-pass-max-dispatches" && (v = next())) {
            opts.compute_pass_max_dispatches = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--submit-max-passes" && (v = next())) {
            opts.submit_max_passes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--submit-max-indirect" && (v = next())) {
            opts.submit_max_indirect = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--dawn-trim" && (v = next())) {
            opts.dawn_trim = std::string(v) != "off";
        } else if (a == "--recovery-journal-offthread") {
            opts.recovery_journal_offthread = true;
        } else if (a == "--recovery-journal-cap-mb" && (v = next())) {
            opts.recovery_journal_cap_mb = std::strtoull(v, nullptr, 10);
        } else if (a == "--submit-max-dispatches" && (v = next())) {
            opts.submit_max_dispatches = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--breadcrumbs") {
            opts.breadcrumbs = true;
        } else if (a == "--split-passes") {
            opts.split_passes = true;
        } else if (a == "--no-split-passes") {
            opts.split_passes = false;
        } else if (a == "--usage-snapshots") {
            opts.usage_snapshots = true;
        } else if (a == "--no-usage-snapshots") {
            opts.usage_snapshots = false;
        } else if (a == "--prewarm-only") {
            prewarm_only = true;
        } else if (a == "--dawn-cache" && (v = next())) {
            dawn_cache = v;
            no_dawn_cache = (dawn_cache == "off");
        } else if (a == "--no-dawn-cache") {
            no_dawn_cache = true;
            dawn_cache.clear();
        } else if (a == "--async-pipelines") {
            opts.async_pipelines = true;
        } else if (a == "--no-async-pipelines") {
            opts.async_pipelines = false;
        } else if (a == "--title" && (v = next())) {
            opts.blob_cache_title = v;
        } else if (a == "--pipeline-replay" && (v = next())) {
            opts.pipeline_replay = v;
        } else if (a == "--replay-threads" && (v = next())) {
            opts.pipeline_replay_threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            replay_threads_set = true;
        } else if (a == "--compile-concurrency" && (v = next())) {
            opts.compile_concurrency = static_cast<int32_t>(std::strtol(v, nullptr, 10));
        } else if (a == "--trace" && (v = next())) {
            trace = v;
        } else if (a == "--pack" && (v = next())) {
            pack = v;
        } else if (a == "--reflection" && (v = next())) {
            reflections.push_back(v);
        } else if (a == "--report" && (v = next())) {
            report = v;
        } else if (a == "--frames" && (v = next())) {
            max_frames = std::strtoull(v, nullptr, 10);
        } else if (a == "--digest-at" && (v = next())) {
            if (!parse_list(v, &digest_at)) return usage();
        } else if (a == "--dump-frame" && (v = next())) {
            if (!parse_list(v, &dump_at)) return usage();
        } else if (a == "--dump-dir" && (v = next())) {
            dump_dir = v;
        } else if (a == "--dump-targets-at" && (v = next())) {
            std::string err;
            if (!parse_screenshot_at(v, &opts.dump_targets_at, &err)) return usage();
        } else if (a == "--dump-targets-dir" && (v = next())) {
            opts.dump_targets_dir = v;
        } else if (a == "--dump-targets-only" && (v = next())) {
            std::string err;
            if (!parse_dump_kinds(v, &opts.dump_targets_kinds, &err)) return usage();
        } else if (a == "--dump-probe" && (v = next())) {
            std::string err;
            if (!parse_dump_probe(v, &opts.dump_probe_all, &opts.dump_probe, &err)) return usage();
        } else if (a == "--dump-inputs" && (v = next())) {
            std::string err;
            if (!parse_dump_inputs(v, &opts.dump_inputs, &err)) return usage();
        } else if (a == "--size" && (v = next())) {
            unsigned w = 0, h = 0;
            if (std::sscanf(v, "%ux%u", &w, &h) != 2 || !w || !h) return usage();
            opts.width = w;
            opts.height = h;
        } else {
            return usage();
        }
    }
    opts.blob_cache_root =
        resolve_native_exec_blob_cache_root(dawn_cache, no_dawn_cache, prewarm_only, opts.force_fallback_adapter);
    if (prewarm_only) {
        if (pack.empty()) return usage();
        opts.async_pipelines = true;
        opts.pipeline_replay_only = true;
        if (!replay_threads_set) opts.pipeline_replay_threads = 6;
        NativeExecutor::CreateStatus status;
        std::string error;
        auto exec = NativeExecutor::create(opts, &status, &error);
        if (!exec) {
            std::fprintf(stderr, "pg6_native_exec: %s\n", error.c_str());
            return status == NativeExecutor::CreateStatus::NoAdapter ? 77 : 1;
        }
        if (!exec->load_wgsl_pack(pack, &error)) {
            std::fprintf(stderr, "pg6_native_exec: %s\n", error.c_str());
            return 1;
        }
        exec->wait_pipeline_replay();
        const std::string st = exec->stats_json();
        const size_t at = st.find("\"pipeline_replay\": ");
        std::printf("%s\n", at == std::string::npos ? "{}" : st.substr(at, st.find('}', at) - at + 1).c_str());
        return 0;
    }
    if (trace.empty()) return usage();
    if (opts.window && (!digest_at.empty() || !dump_at.empty())) {
        std::fprintf(stderr, "pg6_native_exec: --digest-at / --dump-frame read the headless swapchain; drop --window\n");
        return 1;
    }

    std::ifstream in(trace, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "pg6_native_exec: cannot open the trace\n");
        return 1;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto frames = split_replay_frames(bytes.data(), bytes.size());
    std::printf("trace: %zu frames\n", frames.size());

    NativeExecutor::CreateStatus status;
    std::string error;
    auto exec = NativeExecutor::create(opts, &status, &error);
    if (!exec) {
        std::fprintf(stderr, "pg6_native_exec: %s\n", error.c_str());
        return status == NativeExecutor::CreateStatus::NoAdapter ? 77 : 1;
    }
    if (!pack.empty() && !exec->load_wgsl_pack(pack, &error)) {
        std::fprintf(stderr, "pg6_native_exec: %s\n", error.c_str());
        return 1;
    }
    for (const std::string& r : reflections) {
        if (!exec->load_reflection(r, &error)) {
            std::fprintf(stderr, "pg6_native_exec: %s: %s\n", r.c_str(), error.c_str());
            return 1;
        }
    }
    const AdapterDescription& ad = exec->adapter();
    std::printf("adapter: %s (%s)\n", ad.description.empty() ? ad.device.c_str() : ad.description.c_str(),
                ad.backend.c_str());

    int rc = 0;
    for (uint64_t i = 0; i < frames.size() && i <= max_frames; ++i) {
        exec->execute(frames[i].data(), frames[i].size());
        if (!exec->poll()) break;  // window closed
        if (digest_at.count(i) || dump_at.count(i)) {
            FrameImage img;
            if (!exec->read_last_frame(&img, &error)) {
                std::fprintf(stderr, "pg6_native_exec: frame %llu: %s\n", static_cast<unsigned long long>(i),
                             error.c_str());
                rc = 1;
                continue;
            }
            if (dump_at.count(i)) {
                const ShotFormat sf = shot_format_from_name(img.format);
                const std::vector<uint8_t> rgb =
                    shot_to_rgb8(img.pixels.data(), size_t{img.width} * img.bytes_per_pixel, img.width, img.height, sf);
                const std::string path = dump_dir + "/frame-" + std::to_string(i) + ".png";
                std::ofstream po(path, std::ios::binary);
                const std::vector<uint8_t> png = rgb.empty() ? std::vector<uint8_t>() : png_encode_rgb(rgb.data(), img.width, img.height);
                if (png.empty() || !po.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()))) {
                    std::fprintf(stderr, "pg6_native_exec: frame %llu: cannot write %s (format %s)\n",
                                 static_cast<unsigned long long>(i), path.c_str(), img.format.c_str());
                    rc = 1;
                } else {
                    std::printf("dump frame %llu: %s\n", static_cast<unsigned long long>(i), path.c_str());
                }
            }
            if (!digest_at.count(i)) continue;
            if (img.bytes_per_pixel != 4) {
                std::printf("frame %llu: %s swapchain, no replay digest\n", static_cast<unsigned long long>(i),
                            img.format.c_str());
                continue;
            }
            const SampledStats s = replay_sampled_stats(img.pixels.data(), img.width, img.height);
            std::printf("digest frame %llu: %s\n", static_cast<unsigned long long>(i),
                        replay_digest(img.pixels.data(), img.width, img.height).c_str());
            std::printf("swapchain frame %llu (%ux%u %s): non-black %llu/%llu (%.2f%%), distinct %llu\n",
                        static_cast<unsigned long long>(i), img.width, img.height, img.format.c_str(),
                        static_cast<unsigned long long>(s.non_black), static_cast<unsigned long long>(s.total),
                        s.total ? 100.0 * static_cast<double>(s.non_black) / static_cast<double>(s.total) : 0.0,
                        static_cast<unsigned long long>(s.distinct));
        }
    }
    exec->wait_idle();
    for (const std::string& e : exec->stats().device_error_log) std::printf("VALIDATION: %s\n", e.c_str());
    if (!exec->stats().last_packet_error.empty())
        std::printf("last packet error: %s\n", exec->stats().last_packet_error.c_str());
    const std::string json = exec->stats_json();
    std::printf("stats: %s\n", json.c_str());
    if (!report.empty()) {
        std::ofstream out(report, std::ios::binary);
        out << json << "\n";
        if (!out) rc = 1;
    }
    return rc;
}
