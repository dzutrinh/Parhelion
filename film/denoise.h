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

#include <memory>
#include <string>
#include <vector>

namespace parhelion {

struct DenoiseImages {
    unsigned width = 0;
    unsigned height = 0;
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

// Null (with *error set) if the name is unknown or the backend cannot load.
std::unique_ptr<Denoiser> create_denoiser(const std::string& spec, std::string* error);

// film/denoise_metalfx.mm
std::unique_ptr<Denoiser> create_metalfx_denoiser(std::string* error);

// Planar view depth -> the [0, 1] depth view_to_clip gives (Metal clip
// space), for DenoiseImages::view_to_clip built with these planes.
constexpr float kDenoiseNear = 1e-3f;
constexpr float kDenoiseFar = 1e4f;

} // namespace parhelion
