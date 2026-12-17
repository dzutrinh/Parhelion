// parhelion-diff: compares two EXR renders of the same scene.
//
//   parhelion-diff test.exr reference.exr [--block N] [--max-mean X]
//               [--max-block X] [--heatmap out.png] [--layer NAME]
//               [--ref-layer NAME] [--gltf-to-blender] [--ignore-above X]
//               [--max-abs X] [--json report.json|-]
//
// Two independent Monte Carlo renders never agree per pixel, so per-pixel
// RMSE mostly measures noise. Bias shows up in averages: the image mean and
// the means of N x N blocks (default 16), where noise averages out.
//
//   mean rel     |mean(test) - mean(ref)| / mean(ref), per channel
//   block rel    RMS over blocks of (block mean diff), / mean(ref luminance)
//
//   mean abs     mean |test - ref| per pixel and channel (for signed data
//                such as normals and positions)
//
// --layer A compares the alpha channel A.
// --layer NAME compares a pass layer instead of R, G, B: channels NAME.R/G/B,
// NAME.X/Y/Z or a single NAME.Z / NAME.V (shown as grey). --ref-layer names
// the reference's layer when it differs (Blender: "ViewLayer.Depth"). For
// either option, "-" means the main R, G, B image.
// --gltf-to-blender maps the test's vectors from glTF axes (Y up) to
// Blender's (Z up): (x, y, z) -> (x, -z, y), for Position and Normal.
// --ignore-above X skips pixels where either image has a value above X
// (Depth: Cycles writes 1e10 for the background). --max-abs X fails if
// mean abs exceeds X.
//
// --json PATH writes the numbers as one JSON object ("-": standard output,
// the text then goes to standard error); tools/analysis.py reads it.
//
// Exit status 1 if a threshold is given and exceeded, 2 on bad input.

#include "app/json_writer.h"
#include "film/exr.h"
#include "film/image_io.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace parhelion;

// Reads layer `layer` of an EXR as RGB ("" = the R, G, B channels).
static bool load_layer(const std::string& path, const std::string& layer, ImageRGB& out, std::string& err)
{
    if (layer.empty())
        return read_exr(path, out, &err);
    ExrImage im;
    if (!read_exr_channels(path, im, &err))
        return false;
    // RGB, XYZ, a UV pass's U and V (A: 1 where a UV map was found), Cryptomatte's r, g, b
    // (the first id and its weight, the second id).
    const char* sets[][3] = {{"R", "G", "B"}, {"X", "Y", "Z"}, {"U", "V", "A"}, {"r", "g", "b"}};
    const ExrChannel* c[3] = {nullptr, nullptr, nullptr};
    for (auto& set : sets) {
        for (int k = 0; k < 3; k++)
            c[k] = im.find(layer + "." + set[k]);
        if (c[0] && c[1] && c[2])
            break;
        c[0] = c[1] = c[2] = nullptr;
    }
    if (!c[0] && layer == "A") { // the combined alpha (Film > Transparent, holdouts)
        const ExrChannel* g = im.find("A");
        if (!g) {
            err = path + ": no alpha channel";
            return false;
        }
        c[0] = c[1] = c[2] = g;
    }
    if (!c[0]) {
        const ExrChannel* g = im.find(layer + ".Z");
        if (!g)
            g = im.find(layer + ".V");
        if (!g)
            g = im.find(layer + ".X"); // value passes (Object Index, value AOVs)
        if (!g) {
            err = path + ": no layer " + layer;
            return false;
        }
        c[0] = c[1] = c[2] = g;
    }
    out.width = im.width;
    out.height = im.height;
    out.pixels.resize(size_t(im.width) * im.height);
    for (size_t i = 0; i < out.pixels.size(); i++)
        out.pixels[i] = kernel::float3{c[0]->data[i], c[1]->data[i], c[2]->data[i]};
    return true;
}

int main(int argc, char** argv)
{
    std::string a_path, b_path, heatmap, layer, ref_layer, json_path;
    bool have_ref_layer = false, to_blender = false;
    double ignore_above = -1, max_abs = -1;
    unsigned block = 16;
    double max_mean = -1, max_block = -1;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if (s == "--block" && i + 1 < argc) block = unsigned(std::atoi(argv[++i]));
        else if (s == "--max-mean" && i + 1 < argc) max_mean = std::atof(argv[++i]);
        else if (s == "--max-block" && i + 1 < argc) max_block = std::atof(argv[++i]);
        else if (s == "--heatmap" && i + 1 < argc) heatmap = argv[++i];
        else if (s == "--layer" && i + 1 < argc) {
            layer = argv[++i];
            if (layer == "-")
                layer.clear(); // the main R, G, B image
        }
        else if (s == "--gltf-to-blender") to_blender = true;
        else if (s == "--ignore-above" && i + 1 < argc) ignore_above = std::atof(argv[++i]);
        else if (s == "--max-abs" && i + 1 < argc) max_abs = std::atof(argv[++i]);
        else if (s == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (s == "--ref-layer" && i + 1 < argc) {
            ref_layer = argv[++i];
            if (ref_layer == "-")
                ref_layer.clear(); // the main R, G, B image
            have_ref_layer = true;
        }
        else if (a_path.empty()) a_path = s;
        else if (b_path.empty()) b_path = s;
        else {
            std::fprintf(stderr, "usage: parhelion-diff test.exr ref.exr [--block N] [--max-mean X] [--max-block X] [--heatmap x.png]\n"
                         "                   [--layer NAME] [--ref-layer NAME] [--gltf-to-blender]\n"
                         "                   [--ignore-above X] [--max-abs X] [--json report.json|-]\n");
            return 2;
        }
    }
    JsonSink sink(json_path);
    sink.redirect();
    auto early = [&](const std::string& msg) {
        JsonWriter w;
        w.begin_object().kv("status", "error").kv("error", msg).end_object();
        sink.write(w);
        return 2;
    };
    if (b_path.empty() || block == 0) {
        std::fprintf(stderr, "usage: parhelion-diff test.exr ref.exr [--block N] [--max-mean X] [--max-block X] [--heatmap x.png]\n"
                         "                   [--layer NAME] [--ref-layer NAME] [--gltf-to-blender]\n"
                         "                   [--ignore-above X] [--max-abs X] [--json report.json|-]\n");
        return early("usage");
    }

    ImageRGB a, b;
    std::string err;
    if (!load_layer(a_path, layer, a, err) || !load_layer(b_path, have_ref_layer ? ref_layer : layer, b, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return early(err);
    }
    if (to_blender)
        for (kernel::float3& v : a.pixels)
            v = kernel::float3{v.x, -v.z, v.y};
    if (a.width != b.width || a.height != b.height) {
        std::fprintf(stderr, "size differs: %ux%u vs %ux%u\n", a.width, a.height, b.width, b.height);
        return early("size differs");
    }
    // Cryptomatte layers (CryptoObject00, ...): r and b are hashed ids, compared bit for bit
    // (the fraction of pixels whose first id differs; --max-abs bounds it), g the first weight.
    if (layer.rfind("Crypto", 0) == 0) {
        const size_t np = size_t(a.width) * a.height;
        size_t differ = 0;
        double wdiff = 0.0;
        for (size_t i = 0; i < np; i++) {
            uint32_t ia, ib;
            float fa = a.pixels[i].x, fb = b.pixels[i].x;
            std::memcpy(&ia, &fa, 4);
            std::memcpy(&ib, &fb, 4);
            differ += ia != ib ? 1u : 0u;
            wdiff += std::fabs(double(a.pixels[i].y) - double(b.pixels[i].y));
        }
        const double frac = double(differ) / double(std::max<size_t>(np, 1));
        std::printf("crypto first id differs: %.4f%% of pixels\nmean abs weight: %.5f\n", frac * 100.0,
                    wdiff / double(std::max<size_t>(np, 1)));
        const bool pass = max_abs < 0 || frac <= max_abs;
        if (max_abs >= 0)
            std::printf("%s\n", pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    size_t n = size_t(a.width) * a.height;
    size_t used = n; // pixels in "mean abs"
    size_t kept = n;
    if (ignore_above > 0) {
        kept = 0;
        for (size_t i = 0; i < n; i++) {
            bool skip = false;
            for (int c = 0; c < 3; c++)
                skip = skip || a.pixels[i][c] > ignore_above || b.pixels[i][c] > ignore_above;
            if (skip)
                a.pixels[i] = b.pixels[i] = kernel::float3{0, 0, 0};
            else
                kept++;
        }
        std::printf("pixels compared: %zu of %zu\n", kept, n);
        used = std::max<size_t>(kept, 1);
    }

    double ma[3] = {0, 0, 0}, mb[3] = {0, 0, 0}, se = 0, ad = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        for (int c = 0; c < 3; c++) {
            double va = a.pixels[i][c], vb = b.pixels[i][c];
            if (!std::isfinite(va) && bad++ < 8)
                std::printf("non-finite at (%zu, %zu) channel %d: %g\n", i % a.width, i / a.width, c, va);
            ma[c] += va;
            mb[c] += vb;
            se += (va - vb) * (va - vb);
            ad += std::fabs(va - vb);
        }
    }
    for (int c = 0; c < 3; c++) {
        ma[c] /= double(n);
        mb[c] /= double(n);
    }
    double ref_lum = 0.2126 * mb[0] + 0.7152 * mb[1] + 0.0722 * mb[2];

    unsigned bw = (a.width + block - 1) / block, bh = (a.height + block - 1) / block;
    std::vector<double> bdiff(size_t(bw) * bh);
    double bse = 0;
    for (unsigned by = 0; by < bh; by++) {
        for (unsigned bx = 0; bx < bw; bx++) {
            double sa = 0, sb = 0;
            unsigned cnt = 0;
            for (unsigned y = by * block; y < std::min((by + 1) * block, a.height); y++) {
                for (unsigned x = bx * block; x < std::min((bx + 1) * block, a.width); x++) {
                    size_t i = size_t(y) * a.width + x;
                    sa += kernel::luminance(a.pixels[i]);
                    sb += kernel::luminance(b.pixels[i]);
                    cnt++;
                }
            }
            double d = (sa - sb) / cnt;
            bdiff[size_t(by) * bw + bx] = d;
            bse += d * d;
        }
    }
    double block_rel = std::sqrt(bse / bdiff.size()) / std::max(ref_lum, 1e-12);
    double mean_rel = 0;
    for (int c = 0; c < 3; c++)
        mean_rel = std::max(mean_rel, std::fabs(ma[c] - mb[c]) / std::max(mb[c], 1e-12));

    std::printf("test mean:  %.6f %.6f %.6f\n", ma[0], ma[1], ma[2]);
    std::printf("ref mean:   %.6f %.6f %.6f\n", mb[0], mb[1], mb[2]);
    std::printf("mean rel:   %.4f%% (worst channel)\n", mean_rel * 100);
    std::printf("block rel:  %.4f%% (%ux%u blocks, RMS of luminance mean diff)\n", block_rel * 100, block, block);
    double mean_abs = ad / (3.0 * double(used));
    std::printf("mean abs:   %.5f\n", mean_abs);
    std::printf("pixel RMSE: %.5f\n", std::sqrt(se / (3.0 * n)));
    if (bad)
        std::printf("non-finite values in test: %zu\n", bad);

    if (!heatmap.empty()) {
        // Signed block difference: red = test brighter, blue = test darker,
        // full colour at 10% of the reference mean.
        std::vector<kernel::float3> img(n);
        for (unsigned y = 0; y < a.height; y++) {
            for (unsigned x = 0; x < a.width; x++) {
                double d = bdiff[size_t(y / block) * bw + x / block] / std::max(ref_lum, 1e-12) / 0.10;
                float t = float(std::clamp(std::fabs(d), 0.0, 1.0));
                img[size_t(y) * a.width + x] =
                    d > 0 ? kernel::float3{1, 1 - t, 1 - t} : kernel::float3{1 - t, 1 - t, 1};
            }
        }
        write_png(heatmap, img, a.width, a.height);
    }

    bool ok = !bad && (max_mean < 0 || mean_rel <= max_mean) && (max_block < 0 || block_rel <= max_block) &&
              (max_abs < 0 || mean_abs <= max_abs);
    bool checked = max_mean >= 0 || max_block >= 0 || max_abs >= 0;
    if (checked)
        std::printf("%s\n", ok ? "PASS" : "FAIL");

    JsonWriter w;
    w.begin_object().kv("status", "ok").kv("test", a_path).kv("ref", b_path);
    w.kv("layer", layer).kv("ref_layer", have_ref_layer ? ref_layer : layer);
    w.kv("width", a.width).kv("height", a.height).kv("block", block);
    w.kv("pixels_compared", kept).kv("pixels_total", n);
    w.key("test_mean").begin_array().value(ma[0]).value(ma[1]).value(ma[2]).end_array();
    w.key("ref_mean").begin_array().value(mb[0]).value(mb[1]).value(mb[2]).end_array();
    w.kv("mean_rel", mean_rel).kv("block_rel", block_rel).kv("mean_abs", mean_abs);
    w.kv("pixel_rmse", std::sqrt(se / (3.0 * n))).kv("non_finite", bad);
    if (checked) {
        w.key("limits").begin_object();
        if (max_mean >= 0)
            w.kv("max_mean", max_mean);
        if (max_block >= 0)
            w.kv("max_block", max_block);
        if (max_abs >= 0)
            w.kv("max_abs", max_abs);
        w.end_object();
        w.kv("pass", ok);
    }
    w.end_object();
    if (!sink.write(w)) {
        std::fprintf(stderr, "could not write %s\n", json_path.c_str());
        return 2;
    }
    return ok ? 0 : 1;
}
