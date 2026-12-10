#pragma once

// Display view transforms on the host: loads Blender's AgX LUT and applies
// the same code as the viewer (kernel/display.h) for PNG output.

#include "kernel/types.h"

#include <string>
#include <vector>

namespace helios {

enum class View { standard, agx };

struct ViewTransform {
    View view = View::standard;
    float exposure = 1.0f;
    bool edr = false;
    std::vector<kernel::float4> lut; // AgX, empty when not loaded
    uint32_t lut_size = 0;
    std::string lut_path;

    // Looks for AgX_Base_sRGB.cube in `path` if given, else $HELIOS_AGX_LUT,
    // else the newest /Applications/Blender*.app. Blender does not ship a
    // licence for its colour-management files, so HELIOS reads them from
    // the installation instead of bundling a copy.
    bool load_agx(const std::string& path, std::string* error);

    kernel::DisplayParams params(uint32_t width, uint32_t height) const;

    // Linear render -> display-linear values for write_png.
    std::vector<kernel::float3> apply(const std::vector<kernel::float3>& rgb, uint32_t width,
                                      uint32_t height) const;
};

// "standard" or "agx"; false for anything else.
bool parse_view(const std::string& s, View& v);

} // namespace helios
