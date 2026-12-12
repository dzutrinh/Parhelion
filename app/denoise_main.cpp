// parhelion-denoise: runs a PARHELION denoiser (film/denoise.h) on EXR files.
//
//   parhelion-denoise in.exr out.exr [--denoiser NAME]
//       in.exr as PARHELION or Blender writes it with denoising passes:
//       R, G, B (or "Combined.*"), "Denoising Albedo.*", "Denoising Normal.*"
//   parhelion-denoise --color c.exr [--albedo a.exr] [--normal n.exr] --output o.exr [--denoiser NAME]
//       separate RGB files (the layout `--denoiser cmd:` hands to a command)
//
// The default denoiser is oidn. metalfx needs the camera, which EXR files
// do not carry, so it is not offered here.

#include "film/denoise.h"
#include "film/exr.h"

#include <cstdio>
#include <string>

using namespace parhelion;
using kernel::float3;

static void usage()
{
    std::fprintf(stderr, "usage: parhelion-denoise in.exr out.exr [--denoiser NAME]\n"
                         "       parhelion-denoise --color c.exr [--albedo a.exr] [--normal n.exr] --output o.exr "
                         "[--denoiser NAME]\n"
                         "NAME: oidn[:path] (default), plugin:lib.dylib, cmd:command\n");
}

// Channels prefix + {R,G,B} (or {X,Y,Z}) of an EXR, if present.
static bool layer(const ExrImage& im, const std::string& prefix, const char* names, std::vector<float3>& out)
{
    const ExrChannel* c[3];
    for (int k = 0; k < 3; k++) {
        c[k] = im.find(prefix + names[k]);
        if (!c[k])
            return false;
    }
    out.resize(size_t(im.width) * im.height);
    for (size_t i = 0; i < out.size(); i++)
        out[i] = float3{c[0]->data[i], c[1]->data[i], c[2]->data[i]};
    return true;
}

static bool read_rgb(const std::string& path, unsigned& w, unsigned& h, std::vector<float3>& out)
{
    ImageRGB im;
    std::string err;
    if (!read_exr(path, im, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    if (w && (im.width != w || im.height != h)) {
        std::fprintf(stderr, "%s: size differs from the colour image\n", path.c_str());
        return false;
    }
    w = im.width;
    h = im.height;
    out = std::move(im.pixels);
    return true;
}

int main(int argc, char** argv)
{
    std::string spec = "oidn", in, outp, color, albedo, normal;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](std::string& v) {
            if (i + 1 >= argc)
                return false;
            v = argv[++i];
            return true;
        };
        bool ok = true;
        if (a == "--denoiser") ok = val(spec);
        else if (a == "--color") ok = val(color);
        else if (a == "--albedo") ok = val(albedo);
        else if (a == "--normal") ok = val(normal);
        else if (a == "--output") ok = val(outp);
        else if (!a.empty() && a[0] != '-') pos.push_back(a);
        else ok = false;
        if (!ok) {
            usage();
            return 2;
        }
    }
    DenoiseImages im;
    if (pos.size() == 2 && color.empty()) {
        in = pos[0];
        outp = pos[1];
        ExrImage ex;
        std::string err;
        if (!read_exr_channels(in, ex, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        im.width = ex.width;
        im.height = ex.height;
        if (!layer(ex, "", "RGB", im.color) && !layer(ex, "Combined.", "RGB", im.color)) {
            std::fprintf(stderr, "%s: no R, G, B channels\n", in.c_str());
            return 1;
        }
        layer(ex, "Denoising Albedo.", "RGB", im.albedo);
        layer(ex, "Denoising Normal.", "XYZ", im.normal);
    } else if (pos.empty() && !color.empty() && !outp.empty()) {
        if (!read_rgb(color, im.width, im.height, im.color) ||
            (!albedo.empty() && !read_rgb(albedo, im.width, im.height, im.albedo)) ||
            (!normal.empty() && !read_rgb(normal, im.width, im.height, im.normal)))
            return 1;
    } else {
        usage();
        return 2;
    }
    if (spec == "metalfx") {
        std::fprintf(stderr, "metalfx needs the camera; use parhelion --denoiser metalfx\n");
        return 2;
    }
    std::string err;
    auto d = create_denoiser(spec, &err);
    std::vector<float3> clean;
    if (!d || !d->denoise(im, clean, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    ImageRGB o;
    o.width = im.width;
    o.height = im.height;
    o.pixels = std::move(clean);
    if (!write_exr(outp, o, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("%s: %s\n", d->name().c_str(), outp.c_str());
    return 0;
}
