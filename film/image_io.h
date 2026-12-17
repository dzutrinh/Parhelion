#pragma once

#include "kernel/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace parhelion {

// Divides each pixel by its sample count. accum: rgb = sum, a = count.
// The image from the accumulation, times exposure (Cycles' Film > Exposure,
// applied when its passes are read).
std::vector<kernel::float3> resolve(const std::vector<kernel::float4>& accum, float exposure = 1.0f);

// 8-bit sRGB PNG via ImageIO. `exposure` scales linear radiance first.
bool write_png(const std::string& path, const std::vector<kernel::float3>& rgb, unsigned width,
               unsigned height, float exposure = 1.0f);

// Decodes a PNG or JPEG (anything ImageIO reads) to 8-bit RGBA, row 0 = top,
// r in the low byte. Values are returned as stored in the file, with no
// colour management: the caller decides whether they are sRGB. Grey images
// are expanded to RGB, missing alpha is 255, 16-bit samples are rounded to
// 8 bits, premultiplied alpha is undone.
bool decode_image_rgba8(const uint8_t* data, size_t size, uint32_t& width, uint32_t& height,
                        std::vector<uint32_t>& rgba, std::string* error);

// Linear float PFM (Portable Float Map), for diffing.
bool write_pfm(const std::string& path, const std::vector<kernel::float3>& rgb, unsigned width,
               unsigned height);

} // namespace parhelion
