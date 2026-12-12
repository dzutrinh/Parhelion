#pragma once

// Minimal OpenEXR reader and writer, without third-party code.
//
// Reads:  scanline files, single- or multi-part (Blender's multilayer
//         output; channels of every part, by their full names), NONE /
//         ZIPS / ZIP compression,
//         HALF / FLOAT / UINT channels, by name (read_exr_channels) or as
//         R, G, B (read_exr: A ignored, a single Y channel is grey).
// Writes: single-part scanline, ZIP compression, FLOAT channels with any
//         names, e.g. Blender-style layers "Depth.Z" (write_exr_channels).
//
// Tiled, deep, and the PIZ / PXR24 / B44 / DWA codecs are not
// supported; read_exr() reports them by name. Broader support (tinyexr or
// OpenEXR) is a later decision (docs/PLAN.md section 2).

#include "kernel/types.h"

#include <string>
#include <vector>

namespace parhelion {

struct ImageRGB {
    unsigned width = 0;
    unsigned height = 0;
    std::vector<kernel::float3> pixels; // row 0 = top
};

struct ExrChannel {
    std::string name;
    std::vector<float> data; // width * height, row 0 = top
};

struct ExrImage {
    unsigned width = 0;
    unsigned height = 0;
    std::vector<ExrChannel> channels;
    const ExrChannel* find(const std::string& name) const;
};

bool read_exr_channels(const std::string& path, ExrImage& out, std::string* error = nullptr);
bool write_exr_channels(const std::string& path, const ExrImage& img, std::string* error = nullptr);
bool read_exr(const std::string& path, ImageRGB& out, std::string* error = nullptr);
bool write_exr(const std::string& path, const ImageRGB& img, std::string* error = nullptr);

} // namespace parhelion
