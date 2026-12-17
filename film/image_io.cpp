#include "film/image_io.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

namespace parhelion {

std::vector<kernel::float3> resolve(const std::vector<kernel::float4>& accum, float exposure)
{
    std::vector<kernel::float3> out(accum.size());
    for (size_t i = 0; i < accum.size(); i++) {
        float n = std::max(accum[i].w, 1.0f);
        out[i] = accum[i].xyz * (exposure / n);
    }
    return out;
}

bool decode_image_rgba8(const uint8_t* data, size_t size, uint32_t& width, uint32_t& height,
                        std::vector<uint32_t>& rgba, std::string* error)
{
    auto fail = [&](const char* msg) {
        if (error)
            *error = msg;
        return false;
    };
    CFDataRef cf = CFDataCreate(nullptr, data, CFIndex(size));
    CGImageSourceRef src = CGImageSourceCreateWithData(cf, nullptr);
    CFRelease(cf);
    if (!src)
        return fail("not an image ImageIO can read");
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img)
        return fail("image decode failed");

    // The data provider holds the decoded samples in the file's own colour
    // space; reading them directly avoids any colour conversion.
    size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
    size_t bpc = CGImageGetBitsPerComponent(img), bpp = CGImageGetBitsPerPixel(img);
    size_t row = CGImageGetBytesPerRow(img);
    CGBitmapInfo info = CGImageGetBitmapInfo(img);
    CGImageAlphaInfo alpha = CGImageAlphaInfo(info & kCGBitmapAlphaInfoMask);
    uint32_t order = info & kCGBitmapByteOrderMask;
    CGColorSpaceRef cs = CGImageGetColorSpace(img);
    CGColorSpaceModel model = cs ? CGColorSpaceGetModel(cs) : kCGColorSpaceModelRGB;
    size_t colours = model == kCGColorSpaceModelMonochrome ? 1 : model == kCGColorSpaceModelRGB ? 3 : 0;
    bool has_alpha = alpha != kCGImageAlphaNone && alpha != kCGImageAlphaNoneSkipFirst &&
                     alpha != kCGImageAlphaNoneSkipLast;
    bool skip = alpha == kCGImageAlphaNoneSkipFirst || alpha == kCGImageAlphaNoneSkipLast;
    bool alpha_first = alpha == kCGImageAlphaFirst || alpha == kCGImageAlphaPremultipliedFirst ||
                       alpha == kCGImageAlphaNoneSkipFirst;
    bool premul = alpha == kCGImageAlphaPremultipliedFirst || alpha == kCGImageAlphaPremultipliedLast;
    size_t comps = colours + (has_alpha || skip ? 1 : 0);
    if (colours == 0 || (bpc != 8 && bpc != 16) || bpp != comps * bpc || (info & kCGBitmapFloatComponents)) {
        CGImageRelease(img);
        return fail("unsupported pixel format (need 8- or 16-bit grey or RGB)");
    }
    bool little16 = bpc == 16 && order == kCGBitmapByteOrder16Little;
    // 32-bit little-endian order reverses the component order in memory.
    bool reversed = bpc == 8 && order == kCGBitmapByteOrder32Little;

    CFDataRef pixels = CGDataProviderCopyData(CGImageGetDataProvider(img));
    CGImageRelease(img);
    if (!pixels)
        return fail("cannot read decoded pixels");
    const uint8_t* p = CFDataGetBytePtr(pixels);

    width = uint32_t(w);
    height = uint32_t(h);
    rgba.resize(w * h);
    for (size_t y = 0; y < h; y++) {
        for (size_t x = 0; x < w; x++) {
            const uint8_t* px = p + y * row + x * (bpp / 8);
            float c[4];
            for (size_t k = 0; k < comps; k++) {
                size_t kk = reversed ? comps - 1 - k : k;
                if (bpc == 8) {
                    c[k] = px[kk];
                } else {
                    const uint8_t* q = px + kk * 2;
                    c[k] = float(little16 ? (q[0] | (q[1] << 8)) : ((q[0] << 8) | q[1])) / 257.0f;
                }
            }
            float r, g, b, a = 255.0f;
            size_t first = (alpha_first && comps > colours) ? 1 : 0;
            if (colours == 1)
                r = g = b = c[first];
            else
                r = c[first], g = c[first + 1], b = c[first + 2];
            if (has_alpha)
                a = alpha_first ? c[0] : c[colours];
            if (premul && a > 0.0f) {
                float s = 255.0f / a;
                r *= s, g *= s, b *= s;
            }
            auto q8 = [](float v) { return uint32_t(std::lround(std::clamp(v, 0.0f, 255.0f))); };
            rgba[y * w + x] = q8(r) | (q8(g) << 8) | (q8(b) << 16) | (q8(a) << 24);
        }
    }
    CFRelease(pixels);
    return true;
}

static uint8_t to_srgb8(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::lround(s * 255.0f));
}

bool write_png(const std::string& path, const std::vector<kernel::float3>& rgb, unsigned width,
               unsigned height, float exposure)
{
    std::vector<uint8_t> px(size_t(width) * height * 4);
    for (size_t i = 0; i < size_t(width) * height; i++) {
        px[i * 4 + 0] = to_srgb8(rgb[i].x * exposure);
        px[i * 4 + 1] = to_srgb8(rgb[i].y * exposure);
        px[i * 4 + 2] = to_srgb8(rgb[i].z * exposure);
        px[i * 4 + 3] = 255;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(px.data(), width, height, 8, width * 4, cs,
                                             uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));
    CGImageRef img = ctx ? CGBitmapContextCreateImage(ctx) : nullptr;

    bool ok = false;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), CFIndex(path.size()), false);
    if (img && url) {
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
        if (dst) {
            CGImageDestinationAddImage(dst, img, nullptr);
            ok = CGImageDestinationFinalize(dst);
            CFRelease(dst);
        }
    }
    if (url)
        CFRelease(url);
    if (img)
        CGImageRelease(img);
    if (ctx)
        CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    return ok;
}

bool write_pfm(const std::string& path, const std::vector<kernel::float3>& rgb, unsigned width,
               unsigned height)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
        return false;
    std::fprintf(f, "PF\n%u %u\n-1.0\n", width, height);
    // PFM rows run bottom to top.
    for (unsigned y = height; y-- > 0;) {
        for (unsigned x = 0; x < width; x++) {
            const kernel::float3& c = rgb[size_t(y) * width + x];
            float v[3] = {c.x, c.y, c.z};
            std::fwrite(v, sizeof(float), 3, f);
        }
    }
    return std::fclose(f) == 0;
}

} // namespace parhelion
