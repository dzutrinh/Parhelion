#pragma once

#include "device/device.h"
#include "film/view.h"

namespace parhelion {

struct MetalDeviceInfo {
    std::string gpu_name;
    bool hardware_ray_tracing = false;
    double kernel_compile_ms = 0.0;
    double accel_build_ms = 0.0;    // last set_scene(), including compaction
    double specialise_ms = 0.0;     // last k_render specialisation (0 if cached)
    size_t accel_bytes = 0;         // compacted acceleration structures
    size_t accel_bytes_uncompacted = 0;
    size_t meshes_rebuilt = 0;      // last set_scene(): mesh structures built,
    size_t meshes_reused = 0;       // and kept from the scene before (keep_mesh_structures)
};

// Metal compute device. Scene arrays and the accumulation live in
// shared-storage buffers (unified memory); triangles are traced with Metal
// ray tracing: one primitive acceleration structure per mesh, one instance
// acceleration structure over them.
class MetalDevice : public Device {
public:
    virtual MetalDeviceInfo info() const = 0;

    // Draws the current accumulation into a CAMetalLayer (passed as void* so
    // this header stays plain C++) through the view transform. With
    // view.edr the layer is switched to extended-linear float16 so values
    // above 1 reach an EDR display. Queued behind earlier render() calls on
    // the same command queue. Returns false if no drawable was available.
    virtual bool present(void* metal_layer, const ViewTransform& view) = 0;

    // Largest display value the layer's screen can show now (1 = SDR).
    virtual float edr_headroom(void* metal_layer) const = 0;

    // GPU time of the most recent completed render() in milliseconds;
    // 0 until one completes. Drives adaptive samples per dispatch.
    virtual double last_render_gpu_ms() const = 0;

    // set_scene() starts rendering with kernels compiled for all features
    // and builds the scene's specialised kernels in the background
    // (PARHELION_SYNC_COMPILE=1: in set_scene). render() switches to them
    // when ready; the images are identical either way. wait_for_kernels()
    // blocks until they are in use.
    virtual void wait_for_kernels() = 0;
    virtual bool kernels_specialised() const = 0;

    // Off by default. On: set_scene() keeps each mesh's acceleration structure for the next
    // set_scene(), which reuses it for a mesh with the same triangles (same vertex positions
    // and indices; a hash of them, so a scene edit that moves objects or changes materials
    // rebuilds only the instance structure). The render server turns it on (app/serve.cpp).
    virtual void keep_mesh_structures(bool on) = 0;
};

// Returns nullptr and fills `error` if Metal or the kernel is unavailable.
std::unique_ptr<MetalDevice> create_metal_device(std::string* error = nullptr);

} // namespace parhelion
