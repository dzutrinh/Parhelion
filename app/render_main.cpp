// parhelion: command-line renderer.
//
//   parhelion [scene options, see app/cli.h] [--device metal|cpu]
//          [--out image.png] [--exr image.exr]
//   parhelion --batch a.json b.glb ... --out-dir dir [--png] [scene options]
//
// --json PATH writes a report of each render (settings, timings, samples,
// GPU errors, outputs) as one JSON object; "-" writes it to standard output
// and sends the usual text to standard error. Batch mode reports
// {"jobs": [...], "failed": N, ...}. tools/analysis.py reads it.
//
// Batch mode renders each manifest (.json) or glTF file in turn on one
// device, writing dir/<name>.exr (and dir/<name>.png with --png). Options
// after the list apply to every job and override its manifest.
//
// Example, reproducing a Cycles reference:
//   parhelion --manifest tests/scenes/cornell.json --exr cornell.exr

#include "subd/subd.h"
#include <mach/mach.h>
#include "app/cli.h"
#include "app/json_writer.h"
#include "app/render_output.h"
#include "app/serve.h"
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

using namespace parhelion;
namespace fs = std::filesystem;

static void usage()
{
    std::fprintf(stderr,
                 "usage: parhelion [scene.glb | scene.blend] [--manifest m.json|m.blend] [--reexport] [--hdri env.exr] [--hdri-strength x]\n"
                 "              [--world r,g,b] [--camera-view NAME] [--width N] [--height N] [--spp N] [--bounces N] [--volume-bounces N]\n"
                 "              [--blur-glossy X] [--clamp-direct X] [--clamp-indirect X] [--caustics all|none|reflective|refractive]\n"
                 "              [--seed N] [--sampler sobol|pcg] [--aperture R --focus-distance D [--blades N]\n"
                 "               [--blade-rotation DEG] [--aperture-ratio X]] [--device metal|cpu] [--out x.png] [--exr x.exr]\n"
                 "              [--view agx|standard] [--exposure x] [--agx-lut file.cube]\n"
                 "              [--distribution ggx|multiggx] [--integrator auto|wavefront|mega]\n"
                 "              [--passes depth,position,normal,denoise|all]\n"
                 "              [--adaptive-threshold X] [--adaptive-min-samples N] [--light-tree]\n"
                 "              [--denoiser oidn[:path]|metalfx|plugin:lib.dylib|cmd:command]\n"
                 "              [--json report.json|-]\n"
                 "       parhelion --batch a.json b.glb ... --out-dir dir [--png] [options]\n"
                 "       parhelion --serve socket [--device metal|cpu]   (render server, app/serve.h)\n");
}

static double secs_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Outputs {
    std::string png, exr;
};

// What one render did, for --json.
struct JobReport {
    std::string job, error;
    bool ok = false;
    size_t triangles = 0, instances = 0, lights = 0, textures = 0;
    uint32_t env_width = 0, env_height = 0, features = 0, classes = 0;
    double load_ms = 0.0, upload_ms = 0.0;
    std::string device;
    uint32_t width = 0, height = 0, spp = 0, bounces = 0, volume_bounces = 0, seed = 0;
    bool metal = false, specialised = false;
    MetalDeviceInfo info;
    double spec_wait_ms = 0.0;
    std::vector<std::string> gpu_errors; // one per failed attempt
    double render_s = 0.0, msamples_per_s = 0.0, samples_taken = 0.0;
    bool adaptive = false;
    double adaptive_threshold = 0.0, average_spp = 0.0;
    uint32_t adaptive_min_spp = 0;
    std::string denoiser;
    double denoise_ms = 0.0;
    Outputs out;
};

static void write_report(JsonWriter& w, const JobReport& r)
{
    w.begin_object();
    w.kv("job", r.job).kv("status", r.ok ? "ok" : "error");
    if (!r.ok)
        w.kv("error", r.error);
    w.key("scene").begin_object();
    w.kv("triangles", r.triangles).kv("instances", r.instances).kv("lights", r.lights).kv("textures", r.textures);
    w.key("env").begin_array().value(r.env_width).value(r.env_height).end_array();
    w.kv("features", r.features).kv("material_classes", r.classes).kv("load_ms", r.load_ms);
    w.end_object();
    w.kv("device", r.device);
    w.kv("width", r.width).kv("height", r.height).kv("spp", r.spp).kv("bounces", r.bounces);
    w.kv("volume_bounces", r.volume_bounces).kv("seed", r.seed);
    w.kv("upload_ms", r.upload_ms);
    if (r.metal) {
        w.key("metal").begin_object();
        w.kv("gpu", r.info.gpu_name).kv("kernel_compile_ms", r.info.kernel_compile_ms);
        w.kv("accel_build_ms", r.info.accel_build_ms).kv("accel_bytes", r.info.accel_bytes);
        w.kv("accel_bytes_uncompacted", r.info.accel_bytes_uncompacted);
        w.kv("specialised", r.specialised).kv("specialise_wait_ms", r.spec_wait_ms);
        w.end_object();
    }
    w.key("gpu_errors").begin_array();
    for (const std::string& e : r.gpu_errors)
        w.value(e);
    w.end_array();
    w.kv("render_s", r.render_s).kv("samples_taken", r.samples_taken).kv("msamples_per_s", r.msamples_per_s);
    if (r.adaptive) {
        w.key("adaptive").begin_object();
        w.kv("threshold", r.adaptive_threshold).kv("min_spp", r.adaptive_min_spp).kv("average_spp", r.average_spp);
        w.end_object();
    }
    if (!r.denoiser.empty()) {
        w.key("denoise").begin_object().kv("name", r.denoiser).kv("ms", r.denoise_ms).end_object();
    }
    w.key("outputs").begin_object();
    if (!r.out.png.empty())
        w.kv("png", r.out.png);
    if (!r.out.exr.empty())
        w.kv("exr", r.out.exr);
    w.end_object();
    w.end_object();
}

// Loads, renders and saves one job. Returns a process exit code.
static int render_job(Device& dev, MetalDevice* mdev, const CliOptions& opts, const Outputs& out, JobReport& rep)
{
    rep.out = out;
    rep.device = dev.name();
    rep.spp = opts.spp;
    // Prints an error and keeps it for the report.
    auto fail = [&](const std::string& msg) {
        std::fprintf(stderr, "%s\n", msg.c_str());
        rep.error = msg;
        return 1;
    };
    // The denoiser first: it may fail to load, and it adds passes.
    RenderSettings rs = opts.render;
    std::unique_ptr<Denoiser> denoiser;
    if (!opts.denoiser.empty()) {
        std::string err;
        denoiser = create_denoiser(opts.denoiser, &err);
        if (!denoiser)
            return fail("denoiser: " + err);
        rs.passes |= K_PASS_DENOISE | (denoiser->needs_depth() ? K_PASS_DEPTH : 0u);
    }

    // PARHELION_MEM: the process's memory footprint at each step.
    auto mem = [](const char* at) {
        if (!std::getenv("PARHELION_MEM"))
            return;
        task_vm_info_data_t vi{};
        mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vi), &n) == KERN_SUCCESS)
            std::fprintf(stderr, "mem: %s: footprint %.0f MB\n", at, vi.phys_footprint / 1e6);
    };
    mem("start");
    auto t_load = std::chrono::steady_clock::now();
    Scene scene;
    if (!load_cli_scene(opts, scene)) {
        rep.error = "could not load the scene (see standard error)";
        return 1;
    }
    rs.passes |= alpha_passes(opts, scene);
    if (rs.vector_pass && scene.motion_pass) // the Vector pass's data (scene/pack.cpp motion_pass)
        rs.fpasses |= 1u << K_FP_MOTION;
    mem("loaded");
    PackedScene packed;
    try {
        packed = pack_scene(scene, opts.light_tree, opts.cycles_distribution);
        mem("packed");
    } catch (const std::exception& e) {
        return fail(std::string("scene: ") + e.what());
    }
    rep.triangles = scene.triangle_count();
    rep.instances = scene.instances.size();
    rep.lights = packed.lights.size();
    rep.textures = packed.textures.size();
    rep.env_width = packed.env_width;
    rep.env_height = packed.env_height;
    rep.features = packed.features;
    rep.classes = packed.num_shade_classes;
    rep.load_ms = secs_since(t_load) * 1000.0;
    std::printf("scene: %zu triangles, %zu instances, %zu lights, %zu textures, env %ux%u, load %.0f ms\n",
                scene.triangle_count(), scene.instances.size(), packed.lights.size(), packed.textures.size(),
                packed.env_width, packed.env_height, secs_since(t_load) * 1000.0);
    std::printf("features 0x%x, %u material classes\n", packed.features, packed.num_shade_classes);

    auto t_upload = std::chrono::steady_clock::now();
    try {
        dev.set_scene(packed);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    double upload_ms = secs_since(t_upload) * 1000.0;
    mem("uploaded");
    rep.upload_ms = upload_ms;
    rep.width = rs.width;
    rep.height = rs.height;
    rep.bounces = rs.max_bounces;
    rep.volume_bounces = rs.max_volume_bounces;
    rep.seed = rs.seed;
    dev.reset(rs); // passes choose the kernels' feature set
    if (mdev) {
        // Batch renders time the render loop, so start it on the scene's
        // specialised kernels.
        auto t_spec = std::chrono::steady_clock::now();
        mdev->wait_for_kernels();
        double spec_wait_ms = secs_since(t_spec) * 1000.0;
        MetalDeviceInfo info = mdev->info();
        rep.metal = true;
        rep.info = info;
        rep.specialised = mdev->kernels_specialised();
        rep.spec_wait_ms = spec_wait_ms;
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
    std::vector<kernel::float4> accum;
    double secs = 0.0;
    for (int attempt = 0;; attempt++) {
        try {
            // Several dispatches, so a long render never holds the GPU in one pass.
            const uint32_t chunk = 16;
            for (uint32_t done = 0; done < opts.spp; done += chunk)
                dev.render(cam.to_kernel(rs.width, rs.height), std::min(chunk, opts.spp - done));
            dev.finish();
            secs = secs_since(t0);
            dev.read_accum(accum);
            break;
        } catch (const GpuError& e) { // no image rather than one missing samples
            rep.gpu_errors.push_back(e.what());
            if (!e.retryable || attempt == 1)
                return fail(e.what());
            std::fprintf(stderr, "%s\n", e.what());
            // Usually another process reset the GPU mid-render: start over once.
            std::fprintf(stderr, "metal: rendering again\n");
            dev.reset(rs);
            t0 = std::chrono::steady_clock::now();
        }
    }
    auto rgb = resolve(accum, rs.film_exposure);

    // Samples actually taken (adaptive sampling stops converged pixels).
    double taken = 0;
    for (const kernel::float4& a : accum)
        taken += a.w;
    double msps = taken / secs / 1e6;
    rep.render_s = secs;
    rep.samples_taken = taken;
    rep.msamples_per_s = msps;
    if (rs.adaptive_threshold > 0.0f) {
        rep.adaptive = true;
        rep.adaptive_threshold = rs.adaptive_threshold;
        rep.adaptive_min_spp = adaptive_min_samples(rs);
        rep.average_spp = taken / double(accum.size());
    }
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
        apply_denoise_settings(opts.denoise, in);
        std::vector<kernel::float3> clean;
        std::string err;
        if (!denoiser->denoise(in, clean, &err))
            return fail("denoiser: " + err);
        rep.denoiser = denoiser->name();
        rep.denoise_ms = secs_since(t_dn) * 1000.0;
        std::printf("denoised: %s, %.0f ms\n", rep.denoiser.c_str(), rep.denoise_ms);
        noisy = std::move(rgb);
        rgb = std::move(clean);
    }

    if (!out.png.empty() &&
        !write_png(out.png, make_view(opts).apply(rgb, rs.width, rs.height), rs.width, rs.height))
        return fail("could not write " + out.png);
    if (!out.exr.empty()) {
        std::string err;
        ExrImage img = exr_with_passes(dev, accum, rgb, rs, opts.render.passes | (rs.passes & K_PASS_ALPHA), denoiser ? &noisy : nullptr);
        if (!write_exr_channels(out.exr, img, &err))
            return fail(err);
    }
    rep.ok = true;
    return 0;
}

// parhelion --serve SOCKET [--device metal|cpu] (app/serve.h).
static int serve(const std::string& socket_path, const std::string& device_name)
{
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
    return serve_main(socket_path, *dev, mdev);
}

int main(int argc, char** argv)
{
    // Build features the Blender add-on asks for (export.py renderer_features).
    if (argc == 2 && std::string(argv[1]) == "--features") {
        std::printf("{\"opensubdiv\": %s}\n", parhelion::subd::has_opensubdiv() ? "true" : "false");
        return 0;
    }
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == "--serve") {
            std::string device = "metal";
            bool has_device = false;
            for (int j = 1; j + 1 < argc; j++)
                if (std::string(argv[j]) == "--device") {
                    device = argv[j + 1];
                    has_device = true;
                }
            if (i + 1 >= argc || !(argc == 3 || (argc == 5 && has_device))) {
                usage();
                return 2;
            }
            return serve(argv[i + 1], device);
        }
    // Split off batch arguments: the job list after --batch, --out-dir, --png.
    std::vector<std::string> jobs, common;
    std::string out_dir, json_path;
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
        } else if (a == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else {
            common.push_back(a);
        }
    }
    JsonSink sink(json_path);
    sink.redirect(); // before anything is printed
    // A report for runs that end before rendering.
    auto early = [&](int code, const std::string& msg) {
        JsonWriter w;
        w.begin_object().kv("status", "error").kv("error", msg).end_object();
        sink.write(w);
        return code;
    };
    if (batch && (jobs.empty() || out_dir.empty())) {
        usage();
        return early(2, "usage");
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
        return early(2, "usage");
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
            return early(2, "unknown option " + a);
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
            return early(1, "Metal: " + err);
        }
        mdev = m.get();
        dev = std::move(m);
    } else {
        usage();
        return early(2, "unknown device " + device_name);
    }

    if (!batch) {
        JobReport rep;
        rep.job = first.manifest_path.empty() ? first.scene_path : first.manifest_path;
        int rc = render_job(*dev, mdev, first, single, rep);
        JsonWriter w;
        write_report(w, rep);
        if (!sink.write(w)) {
            std::fprintf(stderr, "could not write %s\n", json_path.c_str());
            return 1;
        }
        return rc;
    }

    std::error_code ec;
    fs::create_directories(out_dir, ec);
    int failures = 0;
    auto t0 = std::chrono::steady_clock::now();
    JsonWriter w;
    w.begin_object().key("jobs").begin_array();
    for (const std::string& job : jobs) {
        CliOptions opts;
        JobReport rep;
        rep.job = job;
        std::printf("== %s\n", job.c_str());
        if (!parse_job(job, opts)) {
            failures++;
            rep.error = "bad options";
            write_report(w, rep);
            continue;
        }
        std::string stem = fs::path(job).stem().string();
        Outputs out;
        out.exr = (fs::path(out_dir) / (stem + ".exr")).string();
        if (batch_png)
            out.png = (fs::path(out_dir) / (stem + ".png")).string();
        if (render_job(*dev, mdev, opts, out, rep) != 0)
            failures++;
        write_report(w, rep);
    }
    double total = secs_since(t0);
    std::printf("batch: %zu jobs, %d failed, %.1f s\n", jobs.size(), failures, total);
    w.end_array();
    w.kv("failed", failures).kv("total_s", total).kv("status", failures ? "error" : "ok").end_object();
    if (!sink.write(w)) {
        std::fprintf(stderr, "could not write %s\n", json_path.c_str());
        return 1;
    }
    return failures ? 1 : 0;
}
