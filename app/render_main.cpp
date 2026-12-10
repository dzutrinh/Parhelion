// helios: command-line renderer.
//
//   helios [scene options, see app/cli.h] [--device metal|cpu]
//          [--out image.png] [--exr image.exr]
//   helios --batch a.json b.glb ... --out-dir dir [--png] [scene options]
//
// Batch mode renders each manifest (.json) or glTF file in turn on one
// device, writing dir/<name>.exr (and dir/<name>.png with --png). Options
// after the list apply to every job and override its manifest.
//
// Example, reproducing a Cycles reference:
//   helios --manifest tests/scenes/cornell.json --exr cornell.exr

#include "app/cli.h"
#include "device/device.h"
#include "device/metal/metal_device.h"
#include "film/denoise.h"
#include "film/exr.h"
#include "film/image_io.h"
#include "kernel/passes.h"
#include "scene/pack.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

using namespace helios;
namespace fs = std::filesystem;

static void usage()
{
    std::fprintf(stderr,
                 "usage: helios [scene.glb] [--manifest m.json] [--hdri env.exr] [--hdri-strength x]\n"
                 "              [--world r,g,b] [--width N] [--height N] [--spp N] [--bounces N] [--volume-bounces N]\n"
                 "              [--seed N] [--device metal|cpu] [--out x.png] [--exr x.exr]\n"
                 "              [--view agx|standard] [--exposure x] [--agx-lut file.cube]\n"
                 "              [--distribution ggx|multiggx] [--integrator auto|wavefront|mega]\n"
                 "              [--passes depth,position,normal,denoise|all]\n"
                 "              [--adaptive-threshold X] [--adaptive-min-samples N] [--light-tree]\n"
                 "              [--denoiser oidn[:path]|metalfx|plugin:lib.dylib|cmd:command]\n"
                 "       helios --batch a.json b.glb ... --out-dir dir [--png] [options]\n");
}

static double secs_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Outputs {
    std::string png, exr;
};

// Combined as R, G, B plus the passes in `passes` as Blender-style layers
// ("Depth.Z", "Normal.X", ...), and "Noisy Image" if the frame was
// denoised. Sums are divided by the sample count; Depth and Position hold
// sample 0 (kernel/passes.h).
static ExrImage exr_with_passes(Device& dev, const std::vector<kernel::float4>& accum,
                                const std::vector<kernel::float3>& rgb, const RenderSettings& rs, uint32_t passes,
                                const std::vector<kernel::float3>* noisy)
{
    ExrImage im;
    im.width = rs.width;
    im.height = rs.height;
    size_t n = size_t(rs.width) * rs.height;
    auto add = [&](const char* name, auto get) {
        ExrChannel c{name, std::vector<float>(n)};
        for (size_t i = 0; i < n; i++)
            c.data[i] = get(i);
        im.channels.push_back(std::move(c));
    };
    add("R", [&](size_t i) { return rgb[i].x; });
    add("G", [&](size_t i) { return rgb[i].y; });
    add("B", [&](size_t i) { return rgb[i].z; });
    if (noisy) {
        add("Noisy Image.R", [&](size_t i) { return (*noisy)[i].x; });
        add("Noisy Image.G", [&](size_t i) { return (*noisy)[i].y; });
        add("Noisy Image.B", [&](size_t i) { return (*noisy)[i].z; });
    }
    std::vector<kernel::float4> p;
    if (!dev.read_passes(p))
        return im;
    auto slot = [&](size_t i, uint32_t s) { return p[i * K_PASS_SLOTS + s]; };
    auto avg = [&](size_t i, uint32_t s, int c) {
        float k = accum[i].w > 0.0f ? 1.0f / accum[i].w : 0.0f;
        kernel::float4 v = slot(i, s);
        return (c == 0 ? v.x : c == 1 ? v.y : v.z) * k;
    };
    if (passes & K_PASS_DEPTH)
        add("Depth.Z", [&](size_t i) {
            float z = slot(i, K_PASS_SLOT_POSDEPTH).w;
            return z == 0.0f ? 1e10f : z; // background, as Cycles writes it
        });
    if (passes & K_PASS_POSITION) {
        add("Position.X", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).x; });
        add("Position.Y", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).y; });
        add("Position.Z", [&](size_t i) { return slot(i, K_PASS_SLOT_POSDEPTH).z; });
    }
    if (passes & K_PASS_NORMAL) {
        add("Normal.X", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 0); });
        add("Normal.Y", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 1); });
        add("Normal.Z", [&](size_t i) { return avg(i, K_PASS_SLOT_NORMAL, 2); });
    }
    if (passes & K_PASS_DENOISE) {
        add("Denoising Albedo.R", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 0); });
        add("Denoising Albedo.G", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 1); });
        add("Denoising Albedo.B", [&](size_t i) { return avg(i, K_PASS_SLOT_ALBEDO, 2); });
        add("Denoising Normal.X", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 0); });
        add("Denoising Normal.Y", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 1); });
        add("Denoising Normal.Z", [&](size_t i) { return avg(i, K_PASS_SLOT_DNORMAL, 2); });
    }
    return im;
}

// The denoiser's inputs from the accumulated frame and its passes.
static DenoiseImages denoise_inputs(Device& dev, const std::vector<kernel::float4>& accum,
                                    const std::vector<kernel::float3>& rgb, const RenderSettings& rs,
                                    const kernel::Camera& kc, bool depth)
{
    DenoiseImages im;
    im.width = rs.width;
    im.height = rs.height;
    im.color = rgb;
    std::vector<kernel::float4> p;
    if (!dev.read_passes(p))
        return im;
    size_t n = accum.size();
    im.albedo.resize(n);
    im.normal.resize(n);
    for (size_t i = 0; i < n; i++) {
        float k = accum[i].w > 0.0f ? 1.0f / accum[i].w : 0.0f;
        kernel::float4 a = p[i * K_PASS_SLOTS + K_PASS_SLOT_ALBEDO], nn = p[i * K_PASS_SLOTS + K_PASS_SLOT_DNORMAL];
        im.albedo[i] = kernel::float3{a.x, a.y, a.z} * k;
        im.normal[i] = kernel::float3{nn.x, nn.y, nn.z} * k;
    }
    if (depth) {
        im.depth.resize(n);
        for (size_t i = 0; i < n; i++)
            im.depth[i] = p[i * K_PASS_SLOTS + K_PASS_SLOT_POSDEPTH].w;
        simd_float3 o = simd_make_float3(kc.origin), f = simd_make_float3(kc.forward);
        simd_float3 r = simd_make_float3(kc.right), u = simd_make_float3(kc.up);
        float xs = 1.0f / simd_length(r), ys = 1.0f / simd_length(u);
        r = simd_normalize(r);
        u = simd_normalize(u);
        im.world_to_view = simd_matrix_from_rows(simd_make_float4(r, -simd_dot(r, o)), simd_make_float4(u, -simd_dot(u, o)),
                                                 simd_make_float4(-f, simd_dot(f, o)), simd_make_float4(0, 0, 0, 1));
        float zn = kDenoiseNear, zf = kDenoiseFar;
        im.view_to_clip = simd_matrix_from_rows(simd_make_float4(xs, 0, 0, 0), simd_make_float4(0, ys, 0, 0),
                                                simd_make_float4(0, 0, zf / (zn - zf), zn * zf / (zn - zf)),
                                                simd_make_float4(0, 0, -1, 0));
    }
    return im;
}

// Loads, renders and saves one job. Returns a process exit code.
static int render_job(Device& dev, MetalDevice* mdev, const CliOptions& opts, const Outputs& out)
{
    // The denoiser first: it may fail to load, and it adds passes.
    RenderSettings rs = opts.render;
    std::unique_ptr<Denoiser> denoiser;
    if (!opts.denoiser.empty()) {
        std::string err;
        denoiser = create_denoiser(opts.denoiser, &err);
        if (!denoiser) {
            std::fprintf(stderr, "denoiser: %s\n", err.c_str());
            return 1;
        }
        rs.passes |= K_PASS_DENOISE | (denoiser->needs_depth() ? K_PASS_DEPTH : 0u);
    }

    auto t_load = std::chrono::steady_clock::now();
    Scene scene;
    if (!load_cli_scene(opts, scene))
        return 1;
    PackedScene packed;
    try {
        packed = pack_scene(scene, opts.light_tree);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "scene: %s\n", e.what());
        return 1;
    }
    std::printf("scene: %zu triangles, %zu instances, %zu lights, %zu textures, env %ux%u, load %.0f ms\n",
                scene.triangle_count(), scene.instances.size(), packed.lights.size(), packed.textures.size(),
                packed.env_width, packed.env_height, secs_since(t_load) * 1000.0);
    std::printf("features 0x%x, %u material classes\n", packed.features, packed.num_shade_classes);

    auto t_upload = std::chrono::steady_clock::now();
    try {
        dev.set_scene(packed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    double upload_ms = secs_since(t_upload) * 1000.0;
    dev.reset(rs); // passes choose the kernels' feature set
    if (mdev) {
        // Batch renders time the render loop, so start it on the scene's
        // specialised kernels.
        auto t_spec = std::chrono::steady_clock::now();
        mdev->wait_for_kernels();
        double spec_wait_ms = secs_since(t_spec) * 1000.0;
        MetalDeviceInfo info = mdev->info();
        std::printf("metal: kernel compile %.1f ms, upload + accel build %.1f ms (accel %.1f ms), accel %.2f MB "
                    "(%.2f MB before compaction), specialised kernels %s after %.0f ms\n",
                    info.kernel_compile_ms, upload_ms, info.accel_build_ms, info.accel_bytes / 1e6,
                    info.accel_bytes_uncompacted / 1e6, mdev->kernels_specialised() ? "ready" : "FAILED",
                    spec_wait_ms);
    } else {
        std::printf("cpu: BVH build %.1f ms\n", upload_ms);
    }

    OrbitCamera cam = OrbitCamera::for_scene(scene);
    dev.reset(rs);
    dev.finish();

    auto t0 = std::chrono::steady_clock::now();
    // Several dispatches, so a long render never holds the GPU in one pass.
    const uint32_t chunk = 16;
    for (uint32_t done = 0; done < opts.spp; done += chunk)
        dev.render(cam.to_kernel(rs.width, rs.height), std::min(chunk, opts.spp - done));
    dev.finish();
    double secs = secs_since(t0);

    std::vector<kernel::float4> accum;
    dev.read_accum(accum);
    auto rgb = resolve(accum);

    // Samples actually taken (adaptive sampling stops converged pixels).
    double taken = 0;
    for (const kernel::float4& a : accum)
        taken += a.w;
    double msps = taken / secs / 1e6;
    std::printf("%s: %ux%u, %u spp, %u bounces, %.3f s, %.1f Msamples/s\n", dev.name().c_str(), rs.width,
                rs.height, opts.spp, rs.max_bounces, secs, msps);
    if (rs.adaptive_threshold > 0.0f)
        std::printf("adaptive: threshold %g, min %u spp, average %.1f spp (%.0f%% of %u)\n", rs.adaptive_threshold,
                    adaptive_min_samples(rs), taken / double(accum.size()),
                    100.0 * taken / (double(accum.size()) * opts.spp), opts.spp);

    std::vector<kernel::float3> noisy;
    if (denoiser) {
        auto t_dn = std::chrono::steady_clock::now();
        DenoiseImages in = denoise_inputs(dev, accum, rgb, rs, cam.to_kernel(rs.width, rs.height),
                                          denoiser->needs_depth());
        std::vector<kernel::float3> clean;
        std::string err;
        if (!denoiser->denoise(in, clean, &err)) {
            std::fprintf(stderr, "denoiser: %s\n", err.c_str());
            return 1;
        }
        std::printf("denoised: %s, %.0f ms\n", denoiser->name().c_str(), secs_since(t_dn) * 1000.0);
        noisy = std::move(rgb);
        rgb = std::move(clean);
    }

    if (!out.png.empty() &&
        !write_png(out.png, make_view(opts).apply(rgb, rs.width, rs.height), rs.width, rs.height)) {
        std::fprintf(stderr, "could not write %s\n", out.png.c_str());
        return 1;
    }
    if (!out.exr.empty()) {
        std::string err;
        ExrImage img = exr_with_passes(dev, accum, rgb, rs, opts.render.passes, denoiser ? &noisy : nullptr);
        if (!write_exr_channels(out.exr, img, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
    }
    return 0;
}

int main(int argc, char** argv)
{
    // Split off batch arguments: the job list after --batch, --out-dir, --png.
    std::vector<std::string> jobs, common;
    std::string out_dir;
    bool batch = false, batch_png = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--batch") {
            batch = true;
            while (i + 1 < argc && argv[i + 1][0] != '-')
                jobs.push_back(argv[++i]);
        } else if (a == "--out-dir" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--png") {
            batch_png = true;
        } else {
            common.push_back(a);
        }
    }
    if (batch && (jobs.empty() || out_dir.empty())) {
        usage();
        return 2;
    }
    if (!batch)
        jobs.push_back(""); // one job from the command line as given

    auto parse_job = [&](const std::string& job, CliOptions& opts) {
        std::vector<std::string> args = {argv[0]};
        if (!job.empty()) {
            if (job.ends_with(".json"))
                args.push_back("--manifest");
            args.push_back(job);
        }
        args.insert(args.end(), common.begin(), common.end());
        std::vector<char*> av;
        for (std::string& s : args)
            av.push_back(s.data());
        return parse_cli(int(av.size()), av.data(), opts);
    };

    // Device options come from the common arguments; check them once.
    CliOptions first;
    if (!parse_job(jobs[0], first)) {
        usage();
        return 2;
    }
    std::string device_name = "metal";
    Outputs single;
    for (size_t i = 0; i < first.rest.size(); i++) {
        const std::string& a = first.rest[i];
        bool has_value = i + 1 < first.rest.size();
        if (a == "--device" && has_value) device_name = first.rest[++i];
        else if (a == "--out" && has_value && !batch) single.png = first.rest[++i];
        else if (a == "--exr" && has_value && !batch) single.exr = first.rest[++i];
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (!batch && single.png.empty() && single.exr.empty())
        single.png = "render.png";

    std::unique_ptr<Device> dev;
    MetalDevice* mdev = nullptr;
    if (device_name == "cpu") {
        dev = create_cpu_device();
    } else if (device_name == "metal") {
        std::string err;
        auto m = create_metal_device(&err);
        if (!m) {
            std::fprintf(stderr, "Metal: %s\n", err.c_str());
            return 1;
        }
        mdev = m.get();
        dev = std::move(m);
    } else {
        usage();
        return 2;
    }

    if (!batch)
        return render_job(*dev, mdev, first, single);

    std::error_code ec;
    fs::create_directories(out_dir, ec);
    int failures = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const std::string& job : jobs) {
        CliOptions opts;
        std::printf("== %s\n", job.c_str());
        if (!parse_job(job, opts)) {
            failures++;
            continue;
        }
        std::string stem = fs::path(job).stem().string();
        Outputs out;
        out.exr = (fs::path(out_dir) / (stem + ".exr")).string();
        if (batch_png)
            out.png = (fs::path(out_dir) / (stem + ".png")).string();
        if (render_job(*dev, mdev, opts, out) != 0)
            failures++;
    }
    std::printf("batch: %zu jobs, %d failed, %.1f s\n", jobs.size(), failures, secs_since(t0));
    return failures ? 1 : 0;
}
