#pragma once

// Final-frame denoisers, chosen by name (`--denoiser NAME`):
//
//   oidn[:path]    Open Image Denoise, loaded at run time from `path` (a
//                  libOpenImageDenoise.dylib), else $PARHELION_OIDN, else the
//                  installed Blender's copy, else Homebrew's. PARHELION ships
//                  none (docs/PLAN.md, D11). Its default device: Metal on
//                  Apple GPUs. Albedo and normal are prefiltered first, as
//                  Cycles' "Accurate" prefilter does.
//   metalfx        MetalFX temporal denoised scaler (macOS 26), run once on
//                  the frame with no history; needs depth and the camera.
//   plugin:path    a .dylib with the C ABI in film/parhelion_denoise.h (a path
//                  ending in .dylib also selects this).
//   cmd:command    an external program working on EXR files: {color},
//                  {albedo}, {normal} and {output} in the command are
//                  replaced by quoted paths (R, G, B channels; the normal
//                  in R, G, B too); it runs under /bin/sh and must write
//                  {output}.
//
// All take linear HDR colour with optional albedo and normal guides
// (the Denoising Albedo / Normal passes, kernel/passes.h).

#include "kernel/types.h"

#include <simd/simd.h>

#include <cctype>
#include <memory>
#include <string>
#include <vector>

namespace parhelion {

// Cycles' denoising settings (blender/sync.cpp get_denoise_params; the
// enums of its add-on's properties.py).
struct DenoiseSettings {
    enum Quality { High, Balanced, Fast };
    enum Prefilter { None, FastPrefilter, Accurate };
    enum Guides { Color, Albedo, AlbedoNormal }; // Denoising Input Passes
    Quality quality = High;
    Prefilter prefilter = Accurate;
    Guides guides = AlbedoNormal;
};

struct DenoiseImages {
    unsigned width = 0;
    unsigned height = 0;
    DenoiseSettings settings; // apply_denoise_settings
    std::vector<kernel::float3> color;  // row 0 = top
    std::vector<kernel::float3> albedo; // empty if absent
    std::vector<kernel::float3> normal; // world space; empty if absent
    // MetalFX only: planar view depth (0 = background) and the camera.
    std::vector<float> depth;
    simd_float4x4 world_to_view = matrix_identity_float4x4;
    simd_float4x4 view_to_clip = matrix_identity_float4x4;
};

class Denoiser {
public:
    virtual ~Denoiser() = default;
    virtual std::string name() const = 0;
    // Whether denoise() uses DenoiseImages::depth and the camera.
    virtual bool needs_depth() const { return false; }
    virtual bool denoise(const DenoiseImages& in, std::vector<kernel::float3>& out, std::string* error) = 0;
};

// One setting by name: key quality, prefilter or guides; values as
// --denoise-quality etc. (app/cli.h), case-insensitive, or Cycles' enum
// identifiers (HIGH, RGB_ALBEDO, ...). False if unknown.
inline bool set_denoise_setting(DenoiseSettings& s, const std::string& key, std::string v)
{
    for (char& c : v)
        c = char(std::tolower((unsigned char)c));
    if (key == "quality") {
        if (v == "high") s.quality = DenoiseSettings::High;
        else if (v == "balanced") s.quality = DenoiseSettings::Balanced;
        else if (v == "fast") s.quality = DenoiseSettings::Fast;
        else return false;
    } else if (key == "prefilter") {
        if (v == "accurate") s.prefilter = DenoiseSettings::Accurate;
        else if (v == "fast") s.prefilter = DenoiseSettings::FastPrefilter;
        else if (v == "none") s.prefilter = DenoiseSettings::None;
        else return false;
    } else if (key == "guides") {
        if (v == "albedo_normal" || v == "rgb_albedo_normal") s.guides = DenoiseSettings::AlbedoNormal;
        else if (v == "albedo" || v == "rgb_albedo") s.guides = DenoiseSettings::Albedo;
        else if (v == "color" || v == "rgb") s.guides = DenoiseSettings::Color;
        else return false;
    } else {
        return false;
    }
    return true;
}

// Sets in.settings and drops the guides the settings leave out.
inline void apply_denoise_settings(const DenoiseSettings& s, DenoiseImages& in)
{
    in.settings = s;
    if (s.guides != DenoiseSettings::AlbedoNormal)
        in.normal.clear();
    if (s.guides == DenoiseSettings::Color)
        in.albedo.clear();
}

// Null (with *error set) if the name is unknown or the backend cannot load.
std::unique_ptr<Denoiser> create_denoiser(const std::string& spec, std::string* error);

// film/denoise_metalfx.mm
std::unique_ptr<Denoiser> create_metalfx_denoiser(std::string* error);

// Planar view depth -> the [0, 1] depth view_to_clip gives (Metal clip
// space), for DenoiseImages::view_to_clip built with these planes.
constexpr float kDenoiseNear = 1e-3f;
constexpr float kDenoiseFar = 1e4f;

} // namespace parhelion
