// MetalFX temporal denoised scaler as a final-frame denoiser: one frame,
// no history, input and output at the same size. MetalFX is built for
// real-time frames of a few samples; PARHELION has no roughness or specular
// albedo passes, so roughness is 1 and specular albedo 0 (the Denoising
// Albedo pass already carries the specular tint, kernel/passes.h).
//
// Quality (Cornell box, against Cycles at 4096 spp): the image is blotchy
// and small bright regions come out dark (the ceiling light 20-30% too
// dark, at 16 and at 256 spp; view-space normals, other roughness or
// albedo inputs, auto exposure and a reversible tone map did not help).
// Use it for previews; `oidn` is the final-frame denoiser.

#include "film/denoise.h"

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

namespace parhelion {

namespace {

using kernel::float3;

class MetalFxDenoiser final : public Denoiser {
public:
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    std::string name() const override { return "metalfx"; }
    bool needs_depth() const override { return true; }

    id<MTLTexture> texture(MTLPixelFormat f, unsigned w, unsigned h, MTLTextureUsage usage, bool shared)
    {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f
                                                                                     width:w
                                                                                    height:h
                                                                                 mipmapped:NO];
        d.usage = usage;
        d.storageMode = shared ? MTLStorageModeShared : MTLStorageModePrivate;
        return [device newTextureWithDescriptor:d];
    }

    // Writes `channels` halves per pixel from get(i, c).
    template <typename Get> void upload_half(id<MTLTexture> t, unsigned w, unsigned h, int channels, Get get)
    {
        std::vector<__fp16> px(size_t(w) * h * channels);
        for (size_t i = 0; i < size_t(w) * h; i++)
            for (int c = 0; c < channels; c++)
                px[i * channels + c] = __fp16(get(i, c));
        [t replaceRegion:MTLRegionMake2D(0, 0, w, h)
             mipmapLevel:0
               withBytes:px.data()
             bytesPerRow:size_t(w) * channels * sizeof(__fp16)];
    }

    bool denoise(const DenoiseImages& in, std::vector<float3>& out, std::string* error) override
    {
        @autoreleasepool {
            unsigned w = in.width, h = in.height;
            size_t n = size_t(w) * h;
            if (in.albedo.size() != n || in.normal.size() != n || in.depth.size() != n) {
                if (error)
                    *error = "metalfx: needs albedo, normal and depth";
                return false;
            }
            MTLFXTemporalDenoisedScalerDescriptor* d = [MTLFXTemporalDenoisedScalerDescriptor new];
            d.colorTextureFormat = MTLPixelFormatRGBA16Float;
            d.depthTextureFormat = MTLPixelFormatR32Float;
            d.motionTextureFormat = MTLPixelFormatRG16Float;
            d.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
            d.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
            d.normalTextureFormat = MTLPixelFormatRGBA16Float;
            d.roughnessTextureFormat = MTLPixelFormatR16Float;
            d.outputTextureFormat = MTLPixelFormatRGBA16Float;
            d.inputWidth = w;
            d.inputHeight = h;
            d.outputWidth = w;
            d.outputHeight = h;
            d.requiresSynchronousInitialization = YES;
            id<MTLFXTemporalDenoisedScaler> s = [d newTemporalDenoisedScalerWithDevice:device];
            if (!s) {
                if (error)
                    *error = "metalfx: cannot create the denoised scaler for this size or format";
                return false;
            }

            id<MTLTexture> color = texture(s.colorTextureFormat, w, h, s.colorTextureUsage, true);
            id<MTLTexture> depth = texture(s.depthTextureFormat, w, h, s.depthTextureUsage, true);
            id<MTLTexture> motion = texture(s.motionTextureFormat, w, h, s.motionTextureUsage, true);
            id<MTLTexture> diffuse = texture(s.diffuseAlbedoTextureFormat, w, h, s.diffuseAlbedoTextureUsage, true);
            id<MTLTexture> specular = texture(s.specularAlbedoTextureFormat, w, h, s.specularAlbedoTextureUsage, true);
            id<MTLTexture> normal = texture(s.normalTextureFormat, w, h, s.normalTextureUsage, true);
            id<MTLTexture> rough = texture(s.roughnessTextureFormat, w, h, s.roughnessTextureUsage, true);
            id<MTLTexture> output = texture(s.outputTextureFormat, w, h, s.outputTextureUsage, false);
            id<MTLTexture> readback = texture(MTLPixelFormatRGBA16Float, w, h, MTLTextureUsageShaderRead, true);
            if (!color || !depth || !motion || !diffuse || !specular || !normal || !rough || !output || !readback) {
                if (error)
                    *error = "metalfx: cannot allocate textures";
                return false;
            }

            auto comp = [](float3 v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : 1.0f; };
            upload_half(color, w, h, 4, [&](size_t i, int c) { return comp(in.color[i], c); });
            upload_half(diffuse, w, h, 4, [&](size_t i, int c) { return comp(in.albedo[i], c); });
            upload_half(specular, w, h, 4, [&](size_t, int c) { return c == 3 ? 1.0f : 0.0f; });
            upload_half(normal, w, h, 4, [&](size_t i, int c) { return c == 3 ? 0.0f : comp(in.normal[i], c); });
            upload_half(motion, w, h, 2, [&](size_t, int) { return 0.0f; });
            upload_half(rough, w, h, 1, [&](size_t, int) { return 1.0f; });
            // Planar view depth -> Metal clip depth for view_to_clip.
            std::vector<float> z(n);
            const float zn = kDenoiseNear, zf = kDenoiseFar;
            for (size_t i = 0; i < n; i++) {
                float v = in.depth[i];
                z[i] = v > 0.0f ? std::min(1.0f, zf * (v - zn) / ((zf - zn) * v)) : 1.0f;
            }
            [depth replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:z.data() bytesPerRow:w * 4];

            s.colorTexture = color;
            s.depthTexture = depth;
            s.motionTexture = motion;
            s.diffuseAlbedoTexture = diffuse;
            s.specularAlbedoTexture = specular;
            s.normalTexture = normal;
            s.roughnessTexture = rough;
            s.outputTexture = output;
            s.shouldResetHistory = YES;
            s.jitterOffsetX = 0.0f;
            s.jitterOffsetY = 0.0f;
            s.motionVectorScaleX = 1.0f;
            s.motionVectorScaleY = 1.0f;
            s.worldToViewMatrix = in.world_to_view;
            s.viewToClipMatrix = in.view_to_clip;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            [s encodeToCommandBuffer:cb];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:output toTexture:readback];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                if (error)
                    *error = std::string("metalfx: ") + cb.error.localizedDescription.UTF8String;
                return false;
            }
            std::vector<__fp16> px(n * 4);
            [readback getBytes:px.data()
                   bytesPerRow:size_t(w) * 4 * sizeof(__fp16)
                    fromRegion:MTLRegionMake2D(0, 0, w, h)
                   mipmapLevel:0];
            out.resize(n);
            for (size_t i = 0; i < n; i++)
                out[i] = float3{float(px[i * 4]), float(px[i * 4 + 1]), float(px[i * 4 + 2])};
            return true;
        }
    }
};

} // namespace

std::unique_ptr<Denoiser> create_metalfx_denoiser(std::string* error)
{
    auto d = std::make_unique<MetalFxDenoiser>();
    d->device = MTLCreateSystemDefaultDevice();
    if (!d->device || ![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:d->device]) {
        if (error)
            *error = "metalfx: the denoised scaler is not supported on this GPU";
        return nullptr;
    }
    d->queue = [d->device newCommandQueue];
    return d;
}

} // namespace parhelion
