// Unit tests for Wave 6F-2 (R22 P1 #5): Xbox-accurate PresentX HDR10 PQ / scRGB tonemapping
// (ITU-R BT.2390 EETF, exact SDR white 1.0 -> 1.0, scRGB 80/203 normalization, luminance-preserving
// Rec.2020 -> Rec.709 gamut compression, *_UNORM_SRGB + RgbFullG10NoneP709 double-gamma fix, and
// cross-GPU WGSL shader validity).

#include "gpu/presentx_color_wgsl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (false)

namespace xb = playgta6::gpu::d3d12_guest::xbox;
namespace pc = playgta6::gpu::d3d12_guest::xbox::presentx_color;
using D = playgta6::gpu::pso::DxgiFormat;
using F = playgta6::gpu::pso::WgpuTextureFormat;
using CS = xb::PresentColorSpace;
using TM = xb::PresentTransferMode;

bool near(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void test_sdr_exact_white_and_oetf() {
    // Exact 0.0 -> 0.0 and 1.0 -> 1.0 (no 0.976 / RGB 252 white dimming!).
    const pc::Rgb3 black = pc::convert_present_rgb(TM::LinearSdrToSrgb, {0.0f, 0.0f, 0.0f});
    CHECK(black.r == 0.0f && black.g == 0.0f && black.b == 0.0f);

    const pc::Rgb3 white = pc::convert_present_rgb(TM::LinearSdrToSrgb, {1.0f, 1.0f, 1.0f});
    CHECK(white.r == 1.0f && white.g == 1.0f && white.b == 1.0f);

    // Out-of-range SDR values clamp cleanly to [0, 1].
    const pc::Rgb3 clamped = pc::convert_present_rgb(TM::LinearSdrToSrgb, {-0.25f, 1.5f, 1.0f});
    CHECK(clamped.r == 0.0f && clamped.g == 1.0f && clamped.b == 1.0f);

    // Known IEC 61966-2-1 reference points (0.18 middle gray, 0.5 midtone, 0.9 near-white).
    const pc::Rgb3 mid = pc::convert_present_rgb(TM::LinearSdrToSrgb, {0.18f, 0.5f, 0.9f});
    CHECK(near(mid.r, 0.461356f, 1e-4f));
    CHECK(near(mid.g, 0.735357f, 1e-4f));
    CHECK(near(mid.b, 0.954687f, 1e-4f));

    // LinearSdrToSrgb WGSL must NOT invoke HDR tonemapping (preserves exact [0, 1] SDR ramp).
    const std::string wgsl = pc::build_color_present_fs_wgsl(TM::LinearSdrToSrgb, true);
    CHECK(wgsl.find("tonemap_bt2390_eetf") == std::string::npos);
    CHECK(wgsl.find("tonemap_soft_knee") == std::string::npos);
    CHECK(wgsl.find("return linear_to_srgb(rgb);") != std::string::npos);
}

void test_hdr10_pq_bt2390_monotonic_highlights() {
    // 1) ST.2084 PQ round-trip sanity across [1, 10000] nits.
    const float test_nits[] = {1.0f, 10.0f, 36.5f, 100.0f, 203.0f, 284.0f, 500.0f, 1000.0f, 4000.0f, 10000.0f};
    for (float nits : test_nits) {
        const float pq = pc::linear_nits_to_pq(nits);
        const float back = pc::pq_to_linear_nits(pq);
        CHECK(std::fabs(back - nits) <= std::max(0.05f, nits * 1e-3f));
    }
    CHECK(pc::linear_nits_to_pq(0.0f) == 0.0f);
    CHECK(pc::pq_to_linear_nits(0.0f) == 0.0f);

    // 2) Below the BT.2390 knee (~40.2 nits), linear diffuse passes through 1:1 untouched.
    const float gray18_nits = 0.18f * pc::kHdrPaperWhiteNits;  // 36.54 nits
    const float pq_gray18 = pc::linear_nits_to_pq(gray18_nits);
    const pc::Rgb3 lin_gray18 = pc::tonemap_bt2390_eetf(pc::pq_to_linear_sdr({pq_gray18, pq_gray18, pq_gray18}));
    CHECK(near(lin_gray18.r, 0.18f, 1e-3f));

    // 3) Strictly monotonic highlight compression from 10 nits -> 203 -> 284 -> 500 -> 1000 -> 2000 -> 4000 nits.
    const float ramp_nits[] = {0.0f, 10.0f, 50.0f, 100.0f, 150.0f, 203.0f, 284.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f};
    float prev_lin = -1.0f;
    float prev_srgb = -1.0f;
    for (float nits : ramp_nits) {
        const float pq = pc::linear_nits_to_pq(nits);
        const pc::Rgb3 lin = pc::tonemap_bt2390_eetf(pc::rec2020_to_rec709(pc::pq_to_linear_sdr({pq, pq, pq})));
        const pc::Rgb3 srgb = pc::convert_present_rgb(TM::Hdr10PqToSrgb, {pq, pq, pq});
        CHECK(std::isfinite(lin.r) && lin.r >= 0.0f && lin.r <= 1.0f);
        CHECK(std::isfinite(srgb.r) && srgb.r >= 0.0f && srgb.r <= 1.0f);
        CHECK(lin.r > prev_lin);
        CHECK(srgb.r > prev_srgb);
        // Neutral gray stays achromatic.
        CHECK(near(srgb.r, srgb.g, 1e-4f) && near(srgb.g, srgb.b, 1e-4f));
        prev_lin = lin.r;
        prev_srgb = srgb.r;
    }

    // 4) Key highlight checkpoints: NO blowout at 284 nits, clear separation 203 < 284 < 1000 < 4000!
    auto hdr10_srgb = [](float nits) {
        const float pq = pc::linear_nits_to_pq(nits);
        return pc::convert_present_rgb(TM::Hdr10PqToSrgb, {pq, pq, pq}).r;
    };
    const float s203 = hdr10_srgb(203.0f);
    const float s284 = hdr10_srgb(284.0f);
    const float s1000 = hdr10_srgb(1000.0f);
    const float s4000 = hdr10_srgb(4000.0f);
    const float s10000 = hdr10_srgb(10000.0f);

    // 203 nits maps cleanly into upper SDR without clipping; 284 nits stays well below flat white!
    CHECK(s203 > 0.75f && s203 < 0.88f);
    CHECK(s284 > s203 + 0.03f && s284 < 0.91f);
    // 1000 nits is clearly brighter than 284 nits yet still has headroom below 4000 nits.
    CHECK(s1000 > s284 + 0.05f && s1000 < 0.99f);
    // 4000 nits reaches display peak white cleanly, and 10000 nits clamps cleanly to 1.0 without NaN.
    CHECK(s4000 > s1000 + 0.01f && near(s4000, 1.0f, 1e-4f));
    CHECK(near(s10000, 1.0f, 1e-4f));

    // 5) Hue preservation: bright colored highlight keeps exact r:g:b ratio after BT.2390 tonemap.
    const pc::Rgb3 sun_hdr{12.0f, 4.0f, 1.0f};
    const pc::Rgb3 sun_tm = pc::tonemap_bt2390_eetf(sun_hdr);
    CHECK(sun_tm.r > 0.0f && sun_tm.r <= 1.0f);
    CHECK(sun_tm.g > 0.0f && sun_tm.g <= 1.0f);
    CHECK(sun_tm.b > 0.0f && sun_tm.b <= 1.0f);
    CHECK(near(sun_tm.r / sun_tm.g, 3.0f, 1e-4f));
    CHECK(near(sun_tm.g / sun_tm.b, 4.0f, 1e-4f));

    // 6) Studio-range PQ (64..940 / 1023) matches full-range PQ at corresponding code values.
    const float pq_1000 = pc::linear_nits_to_pq(1000.0f);
    const float studio_pq_1000 = (64.0f + pq_1000 * 876.0f) / 1023.0f;
    const pc::Rgb3 studio_out =
        pc::convert_present_rgb(TM::Hdr10StudioPqToSrgb, {studio_pq_1000, studio_pq_1000, studio_pq_1000});
    CHECK(near(studio_out.r, s1000, 1e-3f));
}

void test_scrgb_fp16_80_203_normalization() {
    // Xbox / Windows scRGB defines 1.0 == 80 nits, so SDR paper white (203 nits) is 203/80 = 2.5375.
    // After 80/203 normalization, scRGB must match HDR10 PQ at every matching luminance level!
    auto hdr10_srgb = [](float nits) {
        const float pq = pc::linear_nits_to_pq(nits);
        return pc::convert_present_rgb(TM::Hdr10PqToSrgb, {pq, pq, pq}).r;
    };
    auto scrgb_srgb = [](float nits) {
        const float v = nits / pc::kScRgbReferenceWhiteNits;  // 1.0 == 80 nits
        return pc::convert_present_rgb(TM::LinearHdrToSrgb, {v, v, v}).r;
    };

    const float match_nits[] = {10.0f, 36.5f, 80.0f, 203.0f, 284.0f, 500.0f, 1000.0f, 4000.0f};
    for (float nits : match_nits) {
        const float a = scrgb_srgb(nits);
        const float b = hdr10_srgb(nits);
        CHECK(near(a, b, 2e-3f));
    }

    // Specifically verify scRGB 2.5375 (203 nits) is NOT ~2.5x overexposed / clipped to white!
    const float scrgb_paper_white = pc::convert_present_rgb(TM::LinearHdrToSrgb, {2.5375f, 2.5375f, 2.5375f}).r;
    const float scrgb_1000_nits = pc::convert_present_rgb(TM::LinearHdrToSrgb, {12.5f, 12.5f, 12.5f}).r;
    const float scrgb_4000_nits = pc::convert_present_rgb(TM::LinearHdrToSrgb, {50.0f, 50.0f, 50.0f}).r;
    CHECK(scrgb_paper_white < 0.88f);
    CHECK(scrgb_paper_white < scrgb_1000_nits);
    CHECK(scrgb_1000_nits < scrgb_4000_nits);
    CHECK(near(scrgb_4000_nits, 1.0f, 1e-4f));

    // Wide-gamut scRGB (negative Rec.709 components) preserves luminance via gamut_compress_rec709.
    const pc::Rgb3 scrgb_wide{-0.5f, 2.0f, -0.1f};
    const pc::Rgb3 compressed = pc::gamut_compress_rec709(scrgb_wide);
    CHECK(compressed.r >= 0.0f && compressed.g >= 0.0f && compressed.b >= 0.0f);
    CHECK(near(pc::rec709_luminance(compressed), pc::rec709_luminance(scrgb_wide), 1e-5f));

    // Generated LinearHdrToSrgb WGSL must apply the 80.0 / 203.0 scale before tonemapping.
    const std::string wgsl = pc::build_color_present_fs_wgsl(TM::LinearHdrToSrgb, true);
    CHECK(wgsl.find("80.0 / 203.0") != std::string::npos);
    CHECK(wgsl.find("gamut_compress_rec709") != std::string::npos);
    CHECK(wgsl.find("tonemap_bt2390_eetf") != std::string::npos);
    CHECK(wgsl.find("tonemap_soft_knee") != std::string::npos);
}

void test_rec2020_to_rec709_luminance_preservation() {
    auto raw_2020_to_709 = [](pc::Rgb3 rgb) -> pc::Rgb3 {
        return {
            1.6604910f * rgb.r - 0.5876411f * rgb.g - 0.0728499f * rgb.b,
            -0.1245505f * rgb.r + 1.1328999f * rgb.g - 0.0083494f * rgb.b,
            -0.0181508f * rgb.r - 0.1005789f * rgb.g + 1.1187297f * rgb.b,
        };
    };

    // Saturated Rec.2020 primaries (both unit and HDR intensity): naive clamp inflates Y by 19-36%,
    // whereas luminance-preserving gamut compression matches true Y to float precision!
    const pc::Rgb3 primaries[] = {
        {1.0f, 0.0f, 0.0f},  // Rec.2020 Red
        {0.0f, 1.0f, 0.0f},  // Rec.2020 Green
        {0.0f, 0.0f, 1.0f},  // Rec.2020 Blue
        {5.0f, 0.0f, 0.0f},  // HDR Red
        {0.0f, 5.0f, 0.0f},  // HDR Green
        {0.0f, 0.0f, 5.0f},  // HDR Blue
    };
    for (const pc::Rgb3 p : primaries) {
        const pc::Rgb3 raw = raw_2020_to_709(p);
        const float y_true = pc::rec709_luminance(raw);
        const pc::Rgb3 naive{std::max(raw.r, 0.0f), std::max(raw.g, 0.0f), std::max(raw.b, 0.0f)};
        const float y_naive = pc::rec709_luminance(naive);
        const pc::Rgb3 compressed = pc::rec2020_to_rec709(p);
        const float y_comp = pc::rec709_luminance(compressed);

        // Confirm naive clamp actually exhibits severe brightness distortion (>15% error).
        CHECK(std::fabs(y_naive - y_true) > y_true * 0.15f);
        // Confirm compressed output is non-negative and preserves exact luminance!
        CHECK(compressed.r >= 0.0f && compressed.g >= 0.0f && compressed.b >= 0.0f);
        CHECK(near(y_comp, y_true, std::max(1e-5f, y_true * 1e-5f)));
    }

    // In-gamut achromatic colors (white / mid-gray / black) pass through exact.
    const pc::Rgb3 white = pc::rec2020_to_rec709({1.0f, 1.0f, 1.0f});
    CHECK(near(white.r, 1.0f, 1e-5f) && near(white.g, 1.0f, 1e-5f) && near(white.b, 1.0f, 1e-5f));
    const pc::Rgb3 gray = pc::rec2020_to_rec709({0.5f, 0.5f, 0.5f});
    CHECK(near(gray.r, 0.5f, 1e-5f) && near(gray.g, 0.5f, 1e-5f) && near(gray.b, 0.5f, 1e-5f));
    const pc::Rgb3 black = pc::rec2020_to_rec709({0.0f, 0.0f, 0.0f});
    CHECK(black.r == 0.0f && black.g == 0.0f && black.b == 0.0f);

    // Negative-luminance edge case returns clean zero without NaN/Inf.
    const pc::Rgb3 neg = pc::gamut_compress_rec709({-1.0f, -0.5f, -0.2f});
    CHECK(neg.r == 0.0f && neg.g == 0.0f && neg.b == 0.0f);
}

void test_srgb_plane_with_g10_no_double_gamma() {
    const uint32_t g10 = static_cast<uint32_t>(CS::RgbFullG10NoneP709);

    // All three *_UNORM_SRGB DXGI formats with RgbFullG10NoneP709 must NEVER combine a non-sRGB
    // sample_view_format (HW decode disabled) with LinearSdrToSrgb (second sRGB encode)!
    const struct {
        D dxgi;
        F expected_fmt;
        bool overlay_opaque;
    } srgb_cases[] = {
        {D::R8G8B8A8_UNORM_SRGB, F::Rgba8Unorm, false},
        {D::B8G8R8A8_UNORM_SRGB, F::Bgra8Unorm, false},
        {D::B8G8R8X8_UNORM_SRGB, F::Bgra8Unorm, true},
    };
    for (const auto& tc : srgb_cases) {
        for (bool is_overlay : {false, true}) {
            const auto plan = xb::classify_present_plane_color(static_cast<uint32_t>(tc.dxgi), g10, false, is_overlay);
            CHECK(plan.canvas_format == static_cast<uint8_t>(tc.expected_fmt));
            CHECK(plan.needs_color_compositor);
            // Invariant: if HW sRGB decode is disabled (sample_view_format != 0), transfer must NOT be LinearSdrToSrgb.
            CHECK(!(plan.sample_view_format != 0 && plan.transfer == TM::LinearSdrToSrgb));
            // Specifically, we pass raw sRGB bytes straight through via the linear sibling view.
            CHECK(plan.sample_view_format == static_cast<uint8_t>(tc.expected_fmt));
            CHECK(plan.transfer == TM::PassthroughSrgb);
            CHECK(plan.opaque_alpha == (tc.overlay_opaque || !is_overlay));
        }
    }

    // Non-sRGB UNORM planes with RgbFullG10NoneP709 still apply LinearSdrToSrgb (no HW sRGB view).
    const auto rgba8_lin = xb::classify_present_plane_color(static_cast<uint32_t>(D::R8G8B8A8_UNORM), g10, false, false);
    CHECK(rgba8_lin.sample_view_format == 0);
    CHECK(rgba8_lin.transfer == TM::LinearSdrToSrgb);
    CHECK(rgba8_lin.needs_color_compositor);

    const auto r10_lin = xb::classify_present_plane_color(static_cast<uint32_t>(D::R10G10B10A2_UNORM), g10, false, false);
    CHECK(r10_lin.sample_view_format == 0);
    CHECK(r10_lin.transfer == TM::LinearSdrToSrgb);

    // scRGB FP16 with RgbFullG10NoneP709 selects LinearHdrToSrgb.
    const auto fp16_scrgb =
        xb::classify_present_plane_color(static_cast<uint32_t>(D::R16G16B16A16_FLOAT), g10, false, false);
    CHECK(fp16_scrgb.sample_view_format == 0);
    CHECK(fp16_scrgb.transfer == TM::LinearHdrToSrgb);
    CHECK(fp16_scrgb.needs_color_compositor);
}

bool check_balanced_delimiters(std::string_view code) {
    int braces = 0;
    int parens = 0;
    int brackets = 0;
    for (char ch : code) {
        if (ch == '{') ++braces;
        else if (ch == '}') --braces;
        else if (ch == '(') ++parens;
        else if (ch == ')') --parens;
        else if (ch == '[') ++brackets;
        else if (ch == ']') --brackets;
        if (braces < 0 || parens < 0 || brackets < 0) {
            return false;
        }
    }
    return braces == 0 && parens == 0 && brackets == 0;
}

void test_wgsl_syntax_and_structure() {
    // Vertex shaders.
    CHECK(check_balanced_delimiters(pc::kColorPresentVs));
    CHECK(pc::kColorPresentVs.find("@vertex fn vs_main") != std::string_view::npos);
    CHECK(check_balanced_delimiters(pc::kColorPresentRectVs));
    CHECK(pc::kColorPresentRectVs.find("@vertex fn vs_main") != std::string_view::npos);
    CHECK(pc::kColorPresentRectVs.find("u_rect") != std::string_view::npos);

    // Every transfer mode x opaque_alpha combination (16 fragment shaders).
    const char* helper_names[] = {
        "linear_to_srgb",
        "srgb_to_linear",
        "gamut_compress_rec709",
        "linear_nits_to_pq",
        "pq_to_linear_nits_scalar",
        "tonemap_bt2390_eetf",
        "tonemap_soft_knee",
        "pq_to_linear_sdr",
        "rec2020_to_rec709",
        "convert_rgb",
    };

    for (uint8_t m = 0; m < static_cast<uint8_t>(TM::Count); ++m) {
        const auto mode = static_cast<TM>(m);
        for (bool opaque : {false, true}) {
            const std::string wgsl = pc::build_color_present_fs_wgsl(mode, opaque);
            CHECK(!wgsl.empty());
            CHECK(check_balanced_delimiters(wgsl));
            CHECK(wgsl.find("@group(0) @binding(0) var src: texture_2d<f32>;") != std::string::npos);
            CHECK(wgsl.find("@group(0) @binding(1) var smp: sampler;") != std::string::npos);
            CHECK(wgsl.find("@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32>") !=
                  std::string::npos);

            // Never emit the old broken tanh(peak) saturation knee or naive Rec.2020 clamp.
            CHECK(wgsl.find("tanh(") == std::string::npos);
            CHECK(wgsl.find("return max(vec3<f32>(r, g, b), vec3<f32>(0.0));") == std::string::npos);

            // Every referenced helper function must be defined before its first call.
            for (const char* fn : helper_names) {
                const std::string call_pat = std::string(fn) + "(";
                const std::string def_pat = std::string("fn ") + fn + "(";
                const size_t first_def = wgsl.find(def_pat);
                size_t search_pos = 0;
                while (true) {
                    const size_t hit = wgsl.find(call_pat, search_pos);
                    if (hit == std::string::npos) {
                        break;
                    }
                    const bool is_def = (hit >= 3 && wgsl.compare(hit - 3, 3, "fn ") == 0);
                    if (!is_def) {
                        CHECK(first_def != std::string::npos && first_def < hit);
                    }
                    search_pos = hit + call_pat.size();
                }
            }
        }
    }
}

}  // namespace

int main() {
    test_sdr_exact_white_and_oetf();
    test_hdr10_pq_bt2390_monotonic_highlights();
    test_scrgb_fp16_80_203_normalization();
    test_rec2020_to_rec709_luminance_preservation();
    test_srgb_plane_with_g10_no_double_gamma();
    test_wgsl_syntax_and_structure();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_presentx_hdr_tonemap: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("test_presentx_hdr_tonemap: all checks passed\n");
    return EXIT_SUCCESS;
}
