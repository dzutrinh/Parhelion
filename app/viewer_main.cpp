// parhelion-view: interactive progressive viewer.
//
//   parhelion-view [scene options, see app/cli.h] [--smoke]
//
//   left drag   orbit          wheel   dolly
//   R           restart        S       save render.png
//   + / -       exposure       Esc     quit
//   V           AgX / Standard view
//   E           EDR on/off (Standard view, values above 1 on an EDR screen)
//
//   --edr       start with EDR on
//   --smoke     render to 256 spp through the window path, save
//               smoke.png, then time 32 camera moves from input to a
//               finished first frame, print stats and exit (automated check)

#include "app/cli.h"
#include "device/metal/metal_device.h"
#include "film/image_io.h"
#include "scene/pack.h"
#include "scene/scene.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace parhelion;

namespace {

constexpr uint32_t kMaxSamples = 4096;
constexpr double kTargetGpuMs = 12.0; // per dispatch; keeps the UI at ~60 Hz

} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CliOptions opts;
    if (!parse_cli(argc, argv, opts))
        return 2;
    bool smoke = false, edr = false;
    for (const std::string& a : opts.rest) {
        if (a == "--smoke") {
            smoke = true;
        } else if (a == "--edr") {
            edr = true;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    Scene scene;
    if (!load_cli_scene(opts, scene))
        return 1;
    PackedScene packed;
    try {
        packed = pack_scene(scene, opts.light_tree, opts.cycles_distribution);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "scene: %s\n", e.what());
        return 1;
    }
    uint64_t presented = 0, dropped = 0;
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    SDL_Window* win = SDL_CreateWindow("PARHELION", 1280, 720,
                                       SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE |
                                           SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!win) {
        std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        return 1;
    }
    SDL_MetalView metal_view = SDL_Metal_CreateView(win);
    void* layer = SDL_Metal_GetLayer(metal_view);

    std::string err;
    auto dev = create_metal_device(&err);
    if (!dev) {
        std::fprintf(stderr, "Metal: %s\n", err.c_str());
        return 1;
    }
    try {
        dev->set_scene(packed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("%s, kernel compile %.1f ms, %zu triangles, accel build %.1f ms\n", dev->name().c_str(),
                dev->info().kernel_compile_ms, scene.triangle_count(), dev->info().accel_build_ms);

    OrbitCamera cam = OrbitCamera::for_scene(scene);
    RenderSettings rs = opts.render;
    // Load the AgX LUT even when starting in Standard, so V can switch.
    CliOptions view_opts = opts;
    view_opts.view = View::agx;
    ViewTransform view = make_view(view_opts);
    if (opts.view == View::standard)
        view.view = View::standard;
    View chosen_view = view.view;
    auto set_edr = [&](bool on) {
        // EDR shows the Standard view unclipped; AgX is an SDR image.
        view.edr = on;
        view.view = on ? View::standard : chosen_view;
    };
    set_edr(edr);
    uint32_t spp_per_dispatch = 1;

    auto restart = [&] {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(win, &w, &h);
        rs.width = uint32_t(std::max(w, 1));
        rs.height = uint32_t(std::max(h, 1));
        dev->reset(rs);
    };
    restart();

    auto title_time = std::chrono::steady_clock::now();
    uint64_t samples_since_title = 0;
    bool running = true;

    while (running) {
        bool dirty = false;
        SDL_Event e;
        // Block while idle (converged); poll while rendering.
        bool idle = dev->samples() >= kMaxSamples;
        if (idle ? SDL_WaitEventTimeout(&e, 250) : SDL_PollEvent(&e)) {
            do {
                switch (e.type) {
                case SDL_EVENT_QUIT:
                    running = false;
                    break;
                case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    dirty = true;
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    if (e.motion.state & SDL_BUTTON_LMASK) {
                        cam.orbit(-e.motion.xrel * 0.006f, e.motion.yrel * 0.006f);
                        dirty = true;
                    }
                    break;
                case SDL_EVENT_MOUSE_WHEEL:
                    cam.dolly(std::pow(0.9f, e.wheel.y));
                    dirty = true;
                    break;
                case SDL_EVENT_KEY_DOWN:
                    switch (e.key.key) {
                    case SDLK_ESCAPE: running = false; break;
                    case SDLK_R: dirty = true; break;
                    case SDLK_EQUALS:
                    case SDLK_KP_PLUS: view.exposure *= 1.25f; break;
                    case SDLK_MINUS:
                    case SDLK_KP_MINUS: view.exposure /= 1.25f; break;
                    case SDLK_V:
                        if (!view.edr) { // AgX, Standard, Filmic in turn (AgX needs its LUT)
                            chosen_view = view.view == View::agx      ? View::standard
                                          : view.view == View::standard ? View::filmic
                                          : view.lut_size              ? View::agx
                                                                       : View::standard;
                            view.view = chosen_view;
                        }
                        break;
                    case SDLK_E:
                        set_edr(!view.edr);
                        std::printf("EDR %s (headroom %.2fx)\n", view.edr ? "on" : "off", dev->edr_headroom(layer));
                        break;
                    case SDLK_S: {
                        std::vector<kernel::float4> acc;
                        dev->read_accum(acc);
                        bool ok = write_png("render.png", view.apply(resolve(acc), rs.width, rs.height), rs.width,
                                            rs.height);
                        std::printf("%s render.png (%u spp)\n", ok ? "saved" : "could not save",
                                    dev->samples());
                        break;
                    }
                    default: break;
                    }
                    break;
                default:
                    break;
                }
            } while (SDL_PollEvent(&e));
        }
        if (!running)
            break;

        if (dirty) {
            restart();
            spp_per_dispatch = 1;
        }
        if (std::string err; dev->take_gpu_error(err)) {
            // A faulted or discarded command buffer left samples out; start over.
            std::fprintf(stderr, "metal: GPU work failed (%s), restarting the accumulation\n", err.c_str());
            restart();
        }

        if (dev->samples() < kMaxSamples) {
            // Adapt samples per dispatch to the last measured GPU time.
            double ms = dev->last_render_gpu_ms();
            if (ms > 0.0 && !dirty) {
                double scale = std::clamp(kTargetGpuMs / ms, 0.5, 2.0);
                spp_per_dispatch = uint32_t(std::clamp(spp_per_dispatch * scale, 1.0, 64.0));
            }
            uint32_t n = std::min(spp_per_dispatch, kMaxSamples - dev->samples());
            dev->render(cam.to_kernel(rs.width, rs.height), n);
            samples_since_title += n;
        }
        if (dev->present(layer, view))
            presented++;
        else
            dropped++;

        if (smoke && dev->samples() >= 256) {
            std::vector<kernel::float4> acc;
            dev->read_accum(acc);
            bool ok = write_png("smoke.png", view.apply(resolve(acc), rs.width, rs.height), rs.width, rs.height);
            std::printf("smoke: %ux%u, %u spp, %llu frames presented, %llu dropped, %s, view %s\n", rs.width,
                        rs.height, dev->samples(), (unsigned long long)presented,
                        (unsigned long long)dropped, ok ? "saved smoke.png" : "save failed",
                        view_name(view.view));
            // Camera-move latency (hypothesis H5): input -> accumulation
            // cleared, one sample rendered, frame drawn, GPU finished.
            // Excludes waiting for the display's next refresh.
            std::vector<double> lat;
            for (int k = 0; k < 32; k++) {
                auto t0 = std::chrono::steady_clock::now();
                cam.orbit(0.01f, 0.0f);
                dev->reset(rs);
                dev->render(cam.to_kernel(rs.width, rs.height), 1);
                dev->present(layer, view);
                dev->finish();
                lat.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(lat.begin(), lat.end());
            std::printf("smoke: camera move to finished first frame: median %.2f ms, max %.2f ms\n", lat[lat.size() / 2],
                        lat.back());
            running = false;
        }

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - title_time).count();
        if (dt >= 0.5) {
            double msps = double(samples_since_title) * rs.width * rs.height / dt / 1e6;
            char title[160];
            std::snprintf(title, sizeof(title), "PARHELION  |  %ux%u  |  %u spp  |  %.0f Msamples/s  |  %u spp/dispatch  |  %s",
                          rs.width, rs.height, dev->samples(), msps, spp_per_dispatch,
                          view.edr ? "EDR" : view_name(view.view));
            SDL_SetWindowTitle(win, title);
            title_time = now;
            samples_since_title = 0;
        }
    }

    dev->finish();
    dev.reset();
    SDL_Metal_DestroyView(metal_view);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
