// CPU reference vs. Metal: same scene, same seeds, same sample indices.
//
//   test_cpu_vs_gpu <tests/scenes directory>
//
// Bit-identical images are not expected: sqrt/sin/cos and FMA contraction
// differ between the host and Metal compilers, and Metal's hardware
// traversal and the CPU BVH round hit distances differently, so a path
// grazing an edge can take another branch. Per scene the test requires:
//   - mean relative difference over the image below 0.5%;
//   - at least 99% of pixels within 2% (or 0.01 absolute) of each other;
//   - identical sample counts.

#include "device/device.h"
#include "device/metal/metal_device.h"
#include "film/image_io.h"
#include "scene/gltf.h"
#include "scene/pack.h"

#include <cmath>
#include <cstdio>
#include <string>

using namespace parhelion;

namespace {

struct Case {
    const char* name;
    std::string gltf; // empty = demo scene
    std::string hdri;
    bool light_tree = false;
};

bool run_case(const Case& c, Device& cpu, Device& gpu)
{
    Scene scene;
    std::string err;
    if (c.gltf.empty()) {
        scene = make_demo_scene();
    } else if (!load_gltf(c.gltf, scene, &err)) {
        std::printf("FAIL %s: %s\n", c.name, err.c_str());
        return false;
    }
    if (!c.hdri.empty() && !load_environment(c.hdri, 1.0f, scene.environment, &err)) {
        std::printf("FAIL %s: %s\n", c.name, err.c_str());
        return false;
    }
    PackedScene ps = pack_scene(scene, c.light_tree);

    RenderSettings rs;
    rs.width = 128;
    rs.height = 96;
    rs.max_bounces = 8;
    rs.seed = 7;
    const uint32_t spp = 64;
    OrbitCamera cam = OrbitCamera::for_scene(scene);

    std::vector<kernel::float4> acc[2];
    Device* devs[2] = {&cpu, &gpu};
    for (int d = 0; d < 2; d++) {
        devs[d]->set_scene(ps);
        devs[d]->reset(rs);
        // Uneven chunks on purpose: the result must not depend on how
        // samples are split across dispatches.
        devs[d]->render(cam.to_kernel(rs.width, rs.height), 5);
        devs[d]->render(cam.to_kernel(rs.width, rs.height), spp - 5);
        devs[d]->finish();
        devs[d]->read_accum(acc[d]);
    }
    auto a = resolve(acc[0]);
    auto b = resolve(acc[1]);

    bool counts_ok = true;
    for (size_t i = 0; i < acc[0].size(); i++)
        counts_ok &= acc[0][i].w == float(spp) && acc[1][i].w == float(spp);

    double sum_diff = 0.0, sum_ref = 0.0;
    size_t close = 0, exact = 0, bad = 0;
    for (size_t i = 0; i < a.size(); i++) {
        float la = kernel::luminance(a[i]), lb = kernel::luminance(b[i]);
        if (!std::isfinite(la) || !std::isfinite(lb))
            bad++;
        float d = std::fabs(la - lb);
        sum_diff += d;
        sum_ref += la;
        if (d <= std::max(0.02f * la, 0.01f))
            close++;
        if (simd::all(a[i] == b[i]))
            exact++;
    }
    double mean_rel = sum_diff / std::max(sum_ref, 1e-9);
    double frac_close = double(close) / double(a.size());
    double frac_exact = double(exact) / double(a.size());

    write_png(std::string("cpu_vs_gpu_") + c.name + "_cpu.png", a, rs.width, rs.height);
    write_png(std::string("cpu_vs_gpu_") + c.name + "_gpu.png", b, rs.width, rs.height);

    bool ok = counts_ok && bad == 0 && mean_rel < 0.005 && frac_close >= 0.99;
    std::printf("%s %-13s mean diff %.5f%%  within tol %.3f%%  bit-identical %.3f%%%s%s\n", ok ? "PASS" : "FAIL",
                c.name, mean_rel * 100.0, frac_close * 100.0, frac_exact * 100.0,
                counts_ok ? "" : "  [sample counts differ]", bad ? "  [non-finite pixels]" : "");
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_cpu_vs_gpu <tests/scenes directory>\n");
        return 2;
    }
    std::string dir = argv[1];

    std::string err;
    auto gpu = create_metal_device(&err);
    if (!gpu) {
        std::fprintf(stderr, "FAIL: Metal device: %s\n", err.c_str());
        return 1;
    }
    auto cpu = create_cpu_device();
    std::printf("CPU: %s\nGPU: %s\n", cpu->name().c_str(), gpu->name().c_str());

    const Case cases[] = {
        {"demo", "", ""},
        {"cornell", dir + "/cornell.glb", ""},
        {"hdri_spheres", dir + "/hdri_spheres.glb", dir + "/forest.exr"},
        {"material_grid", dir + "/material_grid.glb", dir + "/forest.exr"},
        {"textures", dir + "/textures.glb", dir + "/forest.exr"},
        {"lights", dir + "/lights.glb", ""},
        {"lights_tree", dir + "/lights.glb", "", true},
        {"many_lights_tree", dir + "/many_lights.glb", "", true},
    };
    bool ok = true;
    for (const Case& c : cases)
        ok &= run_case(c, *cpu, *gpu);
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
