#pragma once

// Display view transforms on the host: loads Blender's AgX LUT and applies
// the same code as the viewer (kernel/display.h) for PNG output.

#include "scene/colorspace.h"
#include "kernel/types.h"

#include <string>
#include <vector>

namespace parhelion {

enum class View { standard, agx, lut, filmic };

inline const char* view_name(View v)
{
    return v == View::agx ? "AgX" : v == View::lut ? "Blender view" : v == View::filmic ? "Filmic" : "Standard";
}

struct ViewTransform {
    View view = View::standard;
    // The render's colour space: converted to Rec.709 before the view (Blender's display
    // transforms start from scene linear).
    WorkingSpace working_space = WorkingSpace::Rec709;
    float exposure = 1.0f;
    bool edr = false;
    std::vector<kernel::float4> lut; // AgX, empty when not loaded
    uint32_t lut_size = 0;
    std::string lut_path;

    // Looks for AgX_Base_sRGB.cube in `path` if given, else $PARHELION_AGX_LUT,
    // else the newest /Applications/Blender*.app. Blender does not ship a
    // licence for its colour-management files, so PARHELION reads them from
    // the installation instead of bundling a copy.
    bool load_agx(const std::string& path, std::string* error);
    // A .cube LUT Blender baked for a scene's view settings (View::lut):
    // input log2(c + 2^lo) over [lo, hi].
    bool load_lut(const std::string& path, float lo, float hi, std::string* error);
    float lut_lo = 0.0f, lut_hi = 1.0f;

    bool read_cube(const std::string& path, std::string* error);

    kernel::DisplayParams params(uint32_t width, uint32_t height) const;

    // Linear render -> display-linear values for write_png.
    std::vector<kernel::float3> apply(const std::vector<kernel::float3>& rgb, uint32_t width,
                                      uint32_t height) const;
};

// "standard" or "agx"; false for anything else.
bool parse_view(const std::string& s, View& v);

} // namespace parhelion
