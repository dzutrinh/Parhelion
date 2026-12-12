// parhelion-probe: answers the device questions in docs/PLAN.md section 8 that
// can be settled by querying the running GPU.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include <cstdio>

static const char* yn(BOOL b) { return b ? "yes" : "no"; }

int main()
{
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) {
            std::printf("no Metal device\n");
            return 1;
        }
        NSOperatingSystemVersion v = NSProcessInfo.processInfo.operatingSystemVersion;
        std::printf("GPU:                          %s\n", d.name.UTF8String);
        std::printf("macOS:                        %ld.%ld.%ld\n", long(v.majorVersion),
                    long(v.minorVersion), long(v.patchVersion));
        std::printf("unified memory:               %s\n", yn(d.hasUnifiedMemory));
        std::printf("recommended working set:      %.1f GiB\n",
                    double(d.recommendedMaxWorkingSetSize) / (1u << 30));
        std::printf("max buffer length:            %.1f GiB\n", double(d.maxBufferLength) / (1u << 30));
        std::printf("family Apple9 (HW ray trace): %s\n", yn([d supportsFamily:MTLGPUFamilyApple9]));
        std::printf("family Apple10:               %s\n", yn([d supportsFamily:MTLGPUFamilyApple10]));
        std::printf("family Metal4:                %s\n", yn([d supportsFamily:MTLGPUFamilyMetal4]));
        std::printf("supportsRaytracing:           %s\n", yn(d.supportsRaytracing));
        std::printf("supportsRaytracingFromRender: %s\n", yn(d.supportsRaytracingFromRender));
        std::printf("supportsFunctionPointers:     %s\n", yn(d.supportsFunctionPointers));
        std::printf("supports 32-bit float filter: %s\n", yn(d.supports32BitFloatFiltering));

        BOOL dn = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:d];
        std::printf("MetalFX denoised scaler:      %s\n", yn(dn));
        if (dn) {
            std::printf("  supports Metal4FX:          %s\n",
                        yn([MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:d]));
            std::printf("  input scale range:          %.2f .. %.2f\n",
                        [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:d],
                        [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:d]);
        }
    }
    return 0;
}
