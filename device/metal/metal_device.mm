#include "device/metal/metal_device.h"
#include "kernel/passes.h"

#import <Metal/Metal.h>
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <condition_variable>
#include <mutex>
#include <set>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace helios {

namespace {

// The flattened kernel (cmake/embed_kernel.cmake).
const char* const kKernelSource =
#include "kernel_msl.inc"
    ;

constexpr NSUInteger kWfThreads = 256; // K_WF_TG in kernel/wavefront.h
constexpr size_t kWfPoolTarget = size_t(1) << 21; // paths in flight per pass (about 350 MB of state)

// Mirrors WavefrontParams in kernel/wavefront.h.
struct WavefrontParams {
    uint32_t num_pixels, pool, samples, in_queue, num_keys, sort, pixel_offset, first, adaptive, pad0;
};
constexpr uint32_t kWfMaxKeys = 64;                     // K_WF_MAX_KEYS
constexpr uint32_t kWfNumCounters = 16 + 3 * kWfMaxKeys; // K_WF_NUM_COUNTERS
constexpr uint32_t kWfArgsKey0 = 2;                      // K_WF_ARGS_KEY0
constexpr uint32_t kWfSssRounds = 6;                     // K_WF_SSS_ROUNDS

double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

class MetalDeviceImpl final : public MetalDevice {
public:
    ~MetalDeviceImpl() override
    {
        if (compile_group_)
            dispatch_group_wait(compile_group_, DISPATCH_TIME_FOREVER);
        if (!profile_)
            return;
        finish();
        std::lock_guard<std::mutex> lock(profile_mutex_);
        double total = 0.0;
        for (auto& [k, v] : profile_ms_)
            total += v;
        std::fprintf(stderr, "wavefront GPU time by stage (%.0f ms):\n", total);
        for (auto& [k, v] : profile_ms_)
            std::fprintf(stderr, "  %-10s %8.1f ms  %5.1f%%\n", k.c_str(), v, 100.0 * v / total);
    }

    bool init(std::string* error)
    {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            if (error)
                *error = "no Metal device";
            return false;
        }
        if (!device_.supportsRaytracing) {
            if (error)
                *error = "GPU does not support Metal ray tracing";
            return false;
        }
        queue_ = [device_ newCommandQueue];

        MTLCompileOptions* opts = [MTLCompileOptions new];
        // Safe math keeps results close to the CPU reference (docs/PLAN.md 5.1).
        opts.mathMode = MTLMathModeSafe;
        opts.languageVersion = MTLLanguageVersion3_2;

        auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:@(kKernelSource) options:opts error:&err];
        info_.kernel_compile_ms = ms_since(t0);
        if (!lib) {
            if (error)
                *error = std::string("kernel compile failed: ") + err.localizedDescription.UTF8String;
            return false;
        }

        lib_ = lib;
        generic_ = std::getenv("HELIOS_GENERIC") != nullptr;
        wf_sort_ = std::getenv("HELIOS_WF_SORT") != nullptr;
        if (const char* e = std::getenv("HELIOS_WF_FUSED"))
            wf_fused_ = std::string(e) != "0";
        profile_ = std::getenv("HELIOS_WF_PROFILE") != nullptr;
        if (const char* e = std::getenv("HELIOS_WF_LAYOUT"))
            wf_layout_ = std::string(e) == "aos" ? 1u : 0u;
        if (const char* e = std::getenv("HELIOS_WF_POOL"))
            wf_pool_target_ = std::max<size_t>(size_t(std::atoll(e)), 1);
        std::string perr;
        generic_pipes_ = pipelines(K_FEAT_ALL, &perr);
        if (!generic_pipes_) {
            if (error)
                *error = perr;
            return false;
        }
        pipes_ = generic_pipes_;
        render_pso_ = pipes_->render;
        compile_group_ = dispatch_group_create();

        if (std::getenv("HELIOS_VERBOSE"))
            std::fprintf(stderr, "metal: k_render max threads/group %lu, simd width %lu\n",
                         (unsigned long)render_pso_.maxTotalThreadsPerThreadgroup,
                         (unsigned long)render_pso_.threadExecutionWidth);

        MTLRenderPipelineDescriptor* rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:@"k_display_vs"];
        rd.fragmentFunction = [lib newFunctionWithName:@"k_display_fs"];
        rd.colorAttachments[0].pixelFormat = kDisplayFormat;
        display_pso_ = [device_ newRenderPipelineStateWithDescriptor:rd error:&err];
        rd.colorAttachments[0].pixelFormat = kEdrFormat;
        display_edr_pso_ = display_pso_ ? [device_ newRenderPipelineStateWithDescriptor:rd error:&err] : nil;
        if (!display_pso_ || !display_edr_pso_) {
            if (error)
                *error = std::string("display pipeline: ") + err.localizedDescription.UTF8String;
            return false;
        }

        info_.gpu_name = device_.name.UTF8String;
        info_.hardware_ray_tracing = [device_ supportsFamily:MTLGPUFamilyApple9];
        return true;
    }

    // Every compute kernel specialised for one K_FEAT_* set
    // (kernel/features.h).
    struct Pipelines {
        id<MTLComputePipelineState> render, wf_init, wf_args, wf_intersect, wf_sort_prefix, wf_sort_scatter, wf_shade,
            wf_trace_shade, wf_shadow, wf_sss, wf_accum, render_active, adaptive_check, adaptive_filter_x, adaptive_filter_y,
            adaptive_count, adaptive_prefix, adaptive_scatter;
    };

    id<MTLComputePipelineState> compute_pipeline(NSString* name, MTLFunctionConstantValues* cv, std::string* error) const
    {
        NSError* err = nil;
        id<MTLFunction> fn = [lib_ newFunctionWithName:name constantValues:cv error:&err];
        id<MTLComputePipelineState> pso = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!pso && error)
            *error = std::string(name.UTF8String) + " pipeline: " + err.localizedDescription.UTF8String;
        return pso;
    }

    // k_wf_shade for one feature set, built on first use and kept.
    id<MTLComputePipelineState> shade_pipeline(uint32_t features, std::string* error)
    {
        auto it = shade_psos_.find(features);
        if (it != shade_psos_.end())
            return it->second;
        auto t0 = std::chrono::steady_clock::now();
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        [cv setConstantValue:&features type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&wf_layout_ type:MTLDataTypeUInt atIndex:1];
        id<MTLComputePipelineState> pso = compute_pipeline(@"k_wf_shade", cv, error);
        if (pso && std::getenv("HELIOS_VERBOSE"))
            std::fprintf(stderr, "metal: k_wf_shade for features 0x%x: %.0f ms, max threads/group %lu\n", features,
                         ms_since(t0), (unsigned long)pso.maxTotalThreadsPerThreadgroup);
        if (pso)
            shade_psos_[features] = pso;
        return pso;
    }

    // Compiles every compute kernel for one K_FEAT_* set. Touches no
    // member state, so it can run on a background queue.
    bool build_pipelines(uint32_t features, Pipelines& pl, double& ms, std::string* error) const
    {
        auto t0 = std::chrono::steady_clock::now();
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        uint32_t layout = wf_layout_;
        [cv setConstantValue:&features type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&layout type:MTLDataTypeUInt atIndex:1];
        if (!(pl.render = compute_pipeline(@"k_render", cv, error)) ||
            !(pl.wf_init = compute_pipeline(@"k_wf_init", cv, error)) ||
            !(pl.wf_args = compute_pipeline(@"k_wf_args", cv, error)) ||
            !(pl.wf_intersect = compute_pipeline(@"k_wf_intersect", cv, error)) ||
            !(pl.wf_sort_prefix = compute_pipeline(@"k_wf_sort_prefix", cv, error)) ||
            !(pl.wf_sort_scatter = compute_pipeline(@"k_wf_sort_scatter", cv, error)) ||
            !(pl.wf_shade = compute_pipeline(@"k_wf_shade", cv, error)) ||
            !(pl.wf_trace_shade = compute_pipeline(@"k_wf_trace_shade", cv, error)) ||
            !(pl.wf_shadow = compute_pipeline(@"k_wf_shadow", cv, error)) ||
            !(pl.wf_sss = compute_pipeline(@"k_wf_sss", cv, error)) ||
            !(pl.wf_accum = compute_pipeline(@"k_wf_accum", cv, error)) ||
            !(pl.render_active = compute_pipeline(@"k_render_active", cv, error)) ||
            !(pl.adaptive_check = compute_pipeline(@"k_adaptive_check", cv, error)) ||
            !(pl.adaptive_filter_x = compute_pipeline(@"k_adaptive_filter_x", cv, error)) ||
            !(pl.adaptive_filter_y = compute_pipeline(@"k_adaptive_filter_y", cv, error)) ||
            !(pl.adaptive_count = compute_pipeline(@"k_adaptive_count", cv, error)) ||
            !(pl.adaptive_prefix = compute_pipeline(@"k_adaptive_prefix", cv, error)) ||
            !(pl.adaptive_scatter = compute_pipeline(@"k_adaptive_scatter", cv, error)))
            return false;
        for (id<MTLComputePipelineState> p :
             {pl.wf_intersect, pl.wf_sort_scatter, pl.wf_shade, pl.wf_trace_shade, pl.wf_shadow, pl.wf_sss})
            if (p.maxTotalThreadsPerThreadgroup < kWfThreads) {
                if (error)
                    *error = "wavefront kernel cannot run 256 threads per threadgroup";
                return false;
            }
        ms = ms_since(t0);
        if (std::getenv("HELIOS_VERBOSE"))
            std::fprintf(stderr, "metal: kernels for features 0x%x: %.0f ms; k_render max threads/group %lu, k_wf_shade %lu\n",
                         features, ms, (unsigned long)pl.render.maxTotalThreadsPerThreadgroup,
                         (unsigned long)pl.wf_shade.maxTotalThreadsPerThreadgroup);
        return true;
    }

    // Built now on first use and kept.
    const Pipelines* pipelines(uint32_t features, std::string* error)
    {
        auto it = pipelines_.find(features);
        if (it != pipelines_.end())
            return &it->second;
        Pipelines pl;
        double ms = 0.0;
        if (!build_pipelines(features, pl, ms, error))
            return nullptr;
        info_.specialise_ms = ms;
        return &(pipelines_[features] = pl);
    }

    // Starts building the kernels for `features` on a background queue;
    // adopt_pipelines() picks them up when they are done.
    void request_pipelines(uint32_t features)
    {
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            if (in_flight_.count(features) || ready_.count(features))
                return;
            in_flight_.insert(features);
        }
        dispatch_group_async(compile_group_, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
          Pipelines pl;
          double ms = 0.0;
          std::string err;
          bool ok = build_pipelines(features, pl, ms, &err);
          std::lock_guard<std::mutex> lock(async_mutex_);
          in_flight_.erase(features);
          if (ok)
              ready_[features] = {pl, ms};
          else
              async_error_ = err;
          async_cv_.notify_all();
        });
    }

    // Moves finished background builds into the cache and switches the
    // current scene to its specialised kernels once they exist.
    void adopt_pipelines()
    {
        if (pipes_ && pipes_feature_set_ == wanted_features_)
            return;
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            for (auto& [f, r] : ready_) {
                pipelines_[f] = r.first;
                if (f == wanted_features_)
                    info_.specialise_ms = r.second;
            }
            ready_.clear();
            if (!async_error_.empty()) {
                std::fprintf(stderr, "metal: specialised kernels failed, staying generic: %s\n", async_error_.c_str());
                async_error_.clear();
                wanted_features_ = K_FEAT_ALL;
            }
        }
        auto it = pipelines_.find(wanted_features_);
        if (it != pipelines_.end())
            select_pipelines(wanted_features_, &it->second);
    }

    void wait_for_kernels() override
    {
        {
            std::unique_lock<std::mutex> lock(async_mutex_);
            async_cv_.wait(lock, [&] { return in_flight_.empty(); });
        }
        adopt_pipelines();
    }

    bool kernels_specialised() const override { return pipes_feature_set_ == wanted_features_; }

    void select_pipelines(uint32_t features, const Pipelines* pl)
    {
        pipes_ = pl;
        pipes_feature_set_ = features;
        render_pso_ = pl->render;
        // With HELIOS_WF_SORT: one shade pipeline per sort key, specialised
        // to the class's features plus light features (the last key, a
        // miss, needs light features only). Built synchronously: a
        // measurement mode.
        wf_shade_by_key_.clear();
        uint32_t num_keys = std::min(scene_.num_shade_classes + 1, kWfMaxKeys);
        bool uber = generic_ || features == K_FEAT_ALL || std::getenv("HELIOS_WF_UBERSHADE") != nullptr ||
                    scene_.num_shade_classes + 1 > kWfMaxKeys;
        for (uint32_t k = 0; k < num_keys && wf_sort_; k++) {
            if (uber) {
                wf_shade_by_key_.push_back(pl->wf_shade);
                continue;
            }
            uint32_t f = scene_.light_features | (k + 1 < num_keys ? scene_.shade_class_features[k] : 0u);
            std::string perr;
            id<MTLComputePipelineState> pso = shade_pipeline(f, &perr);
            if (!pso)
                throw std::runtime_error(perr);
            wf_shade_by_key_.push_back(pso);
        }
    }

    std::string name() const override { return "Metal (" + info_.gpu_name + ")"; }
    MetalDeviceInfo info() const override { return info_; }

    template <typename T>
    id<MTLBuffer> upload(const std::vector<T>& v)
    {
        size_t bytes = v.size() * sizeof(T);
        if (bytes == 0) // the kernel binds every slot; give empty arrays a stub
            return [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
        return [device_ newBufferWithBytes:v.data() length:bytes options:MTLResourceStorageModeShared];
    }

    void set_scene(const PackedScene& ps) override
    {
        finish();
        scene_ = ps;
        // One buffer per kernel array; the kernel gets a table of their GPU
        // addresses laid out as KernelScene (pointers are 64-bit in MSL).
        scene_buffers_ = [NSMutableArray array];
        std::vector<uint64_t> table;
#define K_UPLOAD(T, name)                         \
    {                                             \
        id<MTLBuffer> b = upload(ps.name);        \
        [scene_buffers_ addObject:b];             \
        table.push_back(b.gpuAddress);            \
        if ((const void*)&ps.name == &ps.positions)\
            positions_ = b;                       \
        if (&ps.name == (const void*)&ps.indices) \
            indices_ = b;                         \
    }
        K_SCENE_ARRAYS(K_UPLOAD)
#undef K_UPLOAD
        table.push_back(0); // KernelScene::mesh_as, set once the structures are built
        static_assert(sizeof(kernel::KernelScene) == sizeof(uint64_t) * (1 + 0
#define K_COUNT(T, name) +1
            K_SCENE_ARRAYS(K_COUNT)
#undef K_COUNT
        ), "KernelScene must be one pointer per array plus the CPU BVH (MSL: mesh_as) pointer");
        scene_table_ = upload(table);
        scene_features_ = ps.features;
        choose_pipelines();
        build_acceleration_structures();
        // KernelScene::mesh_as: each mesh's own structure, for
        // intersect_local (subsurface walks).
        std::vector<MTLResourceID> ids(std::max<size_t>(scene_.meshes.size(), 1), MTLResourceID{});
        for (size_t m = 0; m < mesh_as_index_.size(); m++)
            if (mesh_as_index_[m] != UINT32_MAX)
                ids[m] = mesh_as_[mesh_as_index_[m]].gpuResourceID;
        id<MTLBuffer> ids_buf = upload(ids);
        [scene_buffers_ addObject:ids_buf];
        static_cast<uint64_t*>(scene_table_.contents)[table.size() - 1] = ids_buf.gpuAddress;
    }

    // Start on the generic kernels (built at init) unless the wanted
    // specialised set is cached; build it in the background otherwise.
    void choose_pipelines()
    {
        wanted_features_ = generic_ ? K_FEAT_ALL
                                    : scene_features_ | (settings_.passes != 0 ? K_FEAT_PASSES : 0u);
        adopt_pipelines();
        if (pipes_feature_set_ != wanted_features_) {
            select_pipelines(K_FEAT_ALL, generic_pipes_);
            if (std::getenv("HELIOS_SYNC_COMPILE")) {
                std::string perr;
                const Pipelines* pl = pipelines(wanted_features_, &perr);
                if (!pl)
                    throw std::runtime_error(perr);
                select_pipelines(wanted_features_, pl);
            } else
                request_pipelines(wanted_features_);
        }
    }

    void build_acceleration_structures()
    {
        auto t0 = std::chrono::steady_clock::now();
        mesh_as_ = [NSMutableArray array];
        instance_as_ = nil;
        mesh_as_index_.clear();
        info_.accel_bytes = info_.accel_bytes_uncompacted = 0;
        if (scene_.instances.empty()) {
            info_.accel_build_ms = ms_since(t0);
            return;
        }

        // One primitive structure per non-empty mesh, built in one command
        // buffer, then compacted.
        mesh_as_index_.assign(scene_.meshes.size(), UINT32_MAX);
        std::vector<uint32_t>& as_index = mesh_as_index_;
        NSMutableArray<MTLPrimitiveAccelerationStructureDescriptor*>* descs = [NSMutableArray array];
        NSMutableArray<id<MTLAccelerationStructure>>* built = [NSMutableArray array];
        std::vector<size_t> scratch_offset;
        size_t scratch_size = 0;
        for (size_t m = 0; m < scene_.meshes.size(); m++) {
            const kernel::KMesh& km = scene_.meshes[m];
            if (km.num_triangles == 0)
                continue;
            MTLAccelerationStructureTriangleGeometryDescriptor* g =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            g.vertexBuffer = positions_;
            g.vertexBufferOffset = size_t(km.first_vertex) * sizeof(kernel::float4);
            g.vertexStride = sizeof(kernel::float4);
            g.vertexFormat = MTLAttributeFormatFloat3;
            g.indexBuffer = indices_;
            g.indexBufferOffset = size_t(km.first_triangle) * 3 * sizeof(uint32_t);
            g.indexType = MTLIndexTypeUInt32;
            g.triangleCount = km.num_triangles;
            g.opaque = YES;

            MTLPrimitiveAccelerationStructureDescriptor* pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            pd.geometryDescriptors = @[ g ];
            MTLAccelerationStructureSizes sz = [device_ accelerationStructureSizesWithDescriptor:pd];
            // Each build gets its own scratch range: builds in one encoder
            // may run concurrently.
            scratch_offset.push_back(scratch_size);
            scratch_size += (sz.buildScratchBufferSize + 255) & ~size_t(255);
            as_index[m] = uint32_t(built.count);
            [descs addObject:pd];
            [built addObject:[device_ newAccelerationStructureWithSize:sz.accelerationStructureSize]];
            info_.accel_bytes_uncompacted += sz.accelerationStructureSize;
        }

        id<MTLBuffer> scratch = [device_ newBufferWithLength:std::max<size_t>(scratch_size, 16)
                                                     options:MTLResourceStorageModePrivate];
        id<MTLBuffer> compacted_sizes = [device_ newBufferWithLength:built.count * sizeof(uint32_t)
                                                             options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        for (NSUInteger i = 0; i < built.count; i++) {
            [enc buildAccelerationStructure:built[i] descriptor:descs[i] scratchBuffer:scratch scratchBufferOffset:scratch_offset[i]];
            [enc writeCompactedAccelerationStructureSize:built[i]
                                                toBuffer:compacted_sizes
                                                  offset:i * sizeof(uint32_t)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("acceleration structure build failed");

        cb = [queue_ commandBuffer];
        enc = [cb accelerationStructureCommandEncoder];
        const uint32_t* sizes = static_cast<const uint32_t*>(compacted_sizes.contents);
        for (NSUInteger i = 0; i < built.count; i++) {
            id<MTLAccelerationStructure> small = [device_ newAccelerationStructureWithSize:sizes[i]];
            [enc copyAndCompactAccelerationStructure:built[i] toAccelerationStructure:small];
            [mesh_as_ addObject:small];
            info_.accel_bytes += sizes[i];
        }
        // The instance build reads the compacted structures' bounds, so it
        // goes in a later encoder, which Metal orders after this one.
        [enc endEncoding];
        enc = [cb accelerationStructureCommandEncoder];

        // Instance structure. Rows of the 3x4 object-to-world matrix become
        // Metal's column-major packed 4x3.
        std::vector<MTLAccelerationStructureInstanceDescriptor> inst(scene_.instances.size());
        for (size_t i = 0; i < scene_.instances.size(); i++) {
            const kernel::KInstance& ki = scene_.instances[i];
            MTLAccelerationStructureInstanceDescriptor& d = inst[i];
            std::memset(&d, 0, sizeof(d));
            for (int c = 0; c < 4; c++)
                for (int r = 0; r < 3; r++)
                    d.transformationMatrix.columns[c].elements[r] = ki.xform[r][c];
            d.options = MTLAccelerationStructureInstanceOptionOpaque |
                        MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
            uint32_t mf = scene_.meshes[ki.mesh].flags;
            d.mask = (mf & K_MESH_HAS_ALPHA) ? K_MASK_ALPHA : K_MASK_OPAQUE;
            if (mf & K_MESH_HAS_VOLUME_BOUND) // shadow rays find these with the closest-hit loop
                d.mask = K_MASK_VOLUME | ((mf & K_MESH_HAS_ALPHA) ? K_MASK_ALPHA : 0u);
            d.intersectionFunctionTableOffset = 0;
            d.accelerationStructureIndex = as_index[ki.mesh];
        }
        id<MTLBuffer> inst_buf = upload(inst);

        MTLInstanceAccelerationStructureDescriptor* idesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        idesc.instancedAccelerationStructures = mesh_as_;
        idesc.instanceCount = inst.size();
        idesc.instanceDescriptorBuffer = inst_buf;
        idesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
        MTLAccelerationStructureSizes isz = [device_ accelerationStructureSizesWithDescriptor:idesc];
        instance_as_ = [device_ newAccelerationStructureWithSize:isz.accelerationStructureSize];
        id<MTLBuffer> iscratch = [device_ newBufferWithLength:std::max<size_t>(isz.buildScratchBufferSize, 16)
                                                      options:MTLResourceStorageModePrivate];
        [enc buildAccelerationStructure:instance_as_ descriptor:idesc scratchBuffer:iscratch scratchBufferOffset:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error("acceleration structure compaction failed");

        info_.accel_bytes += isz.accelerationStructureSize;
        info_.accel_bytes_uncompacted += isz.accelerationStructureSize;
        info_.accel_build_ms = ms_since(t0);
    }

    void reset(const RenderSettings& s) override
    {
        size_t bytes = size_t(s.width) * s.height * sizeof(kernel::float4);
        if (!accum_ || accum_.length < bytes) {
            finish();
            accum_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        size_t pass_bytes = s.passes != 0 ? bytes * K_PASS_SLOTS : 16;
        if (!film_passes_ || film_passes_.length < pass_bytes) {
            finish();
            film_passes_ = [device_ newBufferWithLength:pass_bytes options:MTLResourceStorageModeShared];
        }
        size_t n_pix = size_t(s.width) * s.height;
        bool adaptive = s.adaptive_threshold > 0.0f;
        size_t aux_bytes = adaptive ? bytes : 16;
        if (!aux_ || aux_.length < aux_bytes) {
            finish();
            aux_ = [device_ newBufferWithLength:aux_bytes options:MTLResourceStorageModePrivate];
            active_ = [device_ newBufferWithLength:std::max<size_t>(16, adaptive ? n_pix * 4 : 16)
                                           options:MTLResourceStorageModePrivate];
            size_t tiled = size_t((s.width + 7) / 8) * ((s.height + 3) / 4) * 32;
            block_counts_ = [device_ newBufferWithLength:std::max<size_t>(16, adaptive ? (tiled / 256 + 1) * 4 : 16)
                                                 options:MTLResourceStorageModePrivate];
        }
        if (!active_count_)
            active_count_ = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
        active_pixels_ = uint32_t(n_pix);
        bool passes_changed = (s.passes != 0) != (settings_.passes != 0);
        settings_ = s;
        samples_ = 0;
        if (passes_changed && scene_table_)
            choose_pipelines();

        // Clear on the queue, so frames still in flight finish first.
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:accum_ range:NSMakeRange(0, bytes) value:0];
        [blit fillBuffer:film_passes_ range:NSMakeRange(0, pass_bytes) value:0];
        [blit fillBuffer:aux_ range:NSMakeRange(0, aux_bytes) value:0];
        [blit endEncoding];
        [cb commit];
        last_cb_ = cb;
    }

    void render(const kernel::Camera& cam, uint32_t num_samples) override
    {
        adopt_pipelines();
        kernel::KernelParams kp{};
        kp.cam = cam;
        kp.width = settings_.width;
        kp.height = settings_.height;
        kp.sample_offset = samples_;
        kp.num_samples = num_samples;
        kp.max_bounces = settings_.max_bounces;
        kp.max_transparent_bounces = settings_.max_transparent_bounces;
        kp.max_volume_bounces = settings_.max_volume_bounces;
        kp.seed = settings_.seed;
        kp.passes = settings_.passes;
        kp.adaptive = settings_.adaptive_threshold > 0.0f ? 1u : 0u;
        scene_.fill_params(kp);

        // Adaptive sampling: past the minimum, render only unconverged pixels.
        uint32_t list_pixels = 0;
        if (kp.adaptive && samples_ >= adaptive_min_samples(settings_)) {
            list_pixels = update_active_list(kp);
            active_pixels_ = list_pixels;
            if (list_pixels == 0) { // everything converged
                samples_ += num_samples;
                return;
            }
        }

        cb_ = [queue_ commandBuffer];
        open_encoder(kp);
        if (use_wavefront())
            encode_wavefront(kp, num_samples, list_pixels);
        else if (list_pixels > 0) {
            [enc_ setComputePipelineState:pipes_->render_active];
            [enc_ dispatchThreads:MTLSizeMake(list_pixels, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pipes_->render_active.threadExecutionWidth, 1, 1)];
        } else {
            [enc_ setComputePipelineState:render_pso_];
            NSUInteger w = render_pso_.threadExecutionWidth;
            NSUInteger h = std::max<NSUInteger>(1, render_pso_.maxTotalThreadsPerThreadgroup / w / 4);
            [enc_ dispatchThreads:MTLSizeMake(kp.width, kp.height, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
        }
        [enc_ endEncoding];
        enc_ = nil;

        std::atomic<double>* last_ms = &last_gpu_ms_;
        [cb_ addCompletedHandler:^(id<MTLCommandBuffer> done) {
          if (done.status == MTLCommandBufferStatusCompleted)
              last_ms->store((done.GPUEndTime - done.GPUStartTime) * 1000.0);
        }];
        profile_commit(cb_);
        last_cb_ = cb_;
        cb_ = nil;
        samples_ += num_samples;
    }

    // Runs the convergence check, the neighbour filter and the ordered
    // compaction (kernel.metal, "adaptive"); waits and returns the number of
    // unconverged pixels.
    uint32_t update_active_list(const kernel::KernelParams& kp)
    {
        const uint32_t n = kp.width * kp.height;
        // Compaction threads walk 8x4 tiles (kernel.metal adaptive_tile_pixel).
        const uint32_t tiled = ((kp.width + 7) / 8) * ((kp.height + 3) / 4) * 32;
        const uint32_t tg = 256, blocks = (tiled + tg - 1) / tg;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBytes:&kp length:sizeof(kp) atIndex:0];
        [e setBuffer:accum_ offset:0 atIndex:2];
        [e setBuffer:aux_ offset:0 atIndex:9];
        [e setBuffer:active_ offset:0 atIndex:10];
        [e setBuffer:active_count_ offset:0 atIndex:11];
        [e setBuffer:block_counts_ offset:0 atIndex:13];
        float threshold = settings_.adaptive_threshold;
        [e setBytes:&threshold length:sizeof(threshold) atIndex:12];
        auto run = [&](id<MTLComputePipelineState> p, uint32_t threads, uint32_t group) {
            [e setComputePipelineState:p];
            [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        };
        run(pipes_->adaptive_check, n, 256);
        run(pipes_->adaptive_filter_x, kp.height, 64);
        run(pipes_->adaptive_filter_y, kp.width, 64);
        run(pipes_->adaptive_count, blocks * tg, tg);
        [e setBytes:&blocks length:sizeof(blocks) atIndex:12];
        run(pipes_->adaptive_prefix, 1, 1);
        run(pipes_->adaptive_scatter, blocks * tg, tg);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        last_cb_ = cb;
        return *static_cast<const uint32_t*>(active_count_.contents);
    }

    bool use_wavefront() const
    {
        using I = RenderSettings::Integrator;
        if (!pipes_ || settings_.integrator == I::Megakernel)
            return false;
        // Subsurface walks run in a wavefront stage of their own, which keeps
        // SIMD groups full while walk lengths vary (kernel/wavefront.h).
        return settings_.integrator == I::Wavefront || scene_.num_shade_classes > 1 ||
               (scene_.features & K_FEAT_SSS) != 0u;
    }

    // Starts a compute encoder on cb_ with kp, the scene, the film, the
    // acceleration structure and (if allocated) the wavefront state bound.
    void open_encoder(const kernel::KernelParams& kp)
    {
        enc_ = [cb_ computeCommandEncoder];
        [enc_ setBytes:&kp length:sizeof(kp) atIndex:0];
        [enc_ setBuffer:scene_table_ offset:0 atIndex:1];
        [enc_ setBuffer:accum_ offset:0 atIndex:2];
        [enc_ setBuffer:film_passes_ offset:0 atIndex:8];
        [enc_ setBuffer:aux_ offset:0 atIndex:9];
        [enc_ setBuffer:active_ offset:0 atIndex:10];
        [enc_ setBuffer:active_count_ offset:0 atIndex:11];
        // The scene arrays are reached through addresses in the table, so
        // they must be made resident explicitly.
        for (id<MTLBuffer> b in scene_buffers_)
            [enc_ useResource:b usage:MTLResourceUsageRead];
        if (instance_as_) {
            [enc_ setAccelerationStructure:instance_as_ atBufferIndex:3];
            // The instance structure references the mesh structures
            // indirectly, so they must be made resident explicitly.
            for (id<MTLAccelerationStructure> as in mesh_as_)
                [enc_ useResource:as usage:MTLResourceUsageRead];
        }
        if (wf_table_) {
            [enc_ setBuffer:wf_table_ offset:0 atIndex:4];
            for (id<MTLBuffer> b in wf_buffers_)
                [enc_ useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        }
    }

    // HELIOS_WF_PROFILE: every wavefront stage runs in its own command
    // buffer so its GPU time can be read; totals print when the device is
    // destroyed. Slower; for measurement only.
    void stage(const char* name, const kernel::KernelParams& kp)
    {
        if (!profile_)
            return;
        [enc_ endEncoding];
        profile_commit(cb_);
        cb_ = [queue_ commandBuffer];
        stage_ = name;
        open_encoder(kp);
    }

    void profile_commit(id<MTLCommandBuffer> cb)
    {
        if (profile_) {
            std::string name = stage_;
            auto* prof = &profile_ms_;
            auto* mu = &profile_mutex_;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
              std::lock_guard<std::mutex> lock(*mu);
              (*prof)[name] += (done.GPUEndTime - done.GPUStartTime) * 1000.0;
            }];
        }
        [cb commit];
    }

    // Allocates path state for `pool` paths (kernel/wavefront.h); keeps the
    // buffers if they are already large enough.
    void ensure_wavefront(size_t pool)
    {
        bool sss = (scene_.features & K_FEAT_SSS) != 0u;
        if (wf_pool_ >= pool && (wf_sss_ || !sss))
            return;
        finish();
        wf_buffers_ = [NSMutableArray array];
        std::vector<uint64_t> table;
        // Field order and element sizes of WfState.
        const size_t sizes[] = {wf_layout_ == 1 ? 80u : 16u, 16, 16, 16, 16, 16, 4, 16, 16, 16, 4, 4, 4, 4, 4};
        for (size_t sz : sizes) {
            id<MTLBuffer> b = [device_ newBufferWithLength:pool * sz options:MTLResourceStorageModePrivate];
            [wf_buffers_ addObject:b];
            table.push_back(b.gpuAddress);
        }
        id<MTLBuffer> counters = [device_ newBufferWithLength:kWfNumCounters * sizeof(uint32_t) options:MTLResourceStorageModePrivate];
        [wf_buffers_ addObject:counters];
        table.push_back(counters.gpuAddress);
        // feat, vol, sh_vol: 16 bytes per path each. Then, for subsurface
        // walks only (else stubs): queue_sss_a/b, 4 bytes, and sss0..2, 16.
        const size_t sss_sizes[] = {16, 16, 16, 4, 4, 16, 16, 16};
        for (int k = 0; k < 8; k++) {
            size_t n = k < 3 || sss ? pool * sss_sizes[k] : 16;
            id<MTLBuffer> b = [device_ newBufferWithLength:n options:MTLResourceStorageModePrivate];
            [wf_buffers_ addObject:b];
            table.push_back(b.gpuAddress);
        }
        wf_table_ = upload(table);
        wf_args_ = [device_ newBufferWithLength:(kWfArgsKey0 + kWfMaxKeys) * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                        options:MTLResourceStorageModePrivate];
        wf_pool_ = pool;
        wf_sss_ = sss;
    }

    // Wavefront passes for num_samples samples per pixel (kernel/wavefront.h)
    // into enc_.
    // `list_pixels` > 0: render only the adaptive active list (that many
    // pixels) instead of the whole image.
    void encode_wavefront(kernel::KernelParams kp, uint32_t num_samples, uint32_t list_pixels = 0)
    {
        // Several samples per pass if the image fits the pool, otherwise
        // one sample per pass over pixel ranges.
        const uint32_t image_pixels = list_pixels > 0 ? list_pixels : kp.width * kp.height;
        const uint32_t range = uint32_t(std::min<size_t>(image_pixels, wf_pool_target_));
        const uint32_t per_pass = uint32_t(std::clamp<size_t>(wf_pool_target_ / range, 1, num_samples));
        const bool sss = (scene_.features & K_FEAT_SSS) != 0u;
        if (wf_pool_ < size_t(range) * per_pass || (sss && !wf_sss_)) {
            [enc_ endEncoding]; // ensure_wavefront may wait for the GPU
            enc_ = nil;
            ensure_wavefront(size_t(range) * per_pass);
            open_encoder(kp);
        }
        const uint32_t iterations =
            kp.max_bounces + kp.max_transparent_bounces + 3 + (kp.has_volumes ? K_VOL_MAX_BOUNDS : 0u);
        const NSUInteger args_shadow = sizeof(MTLDispatchThreadgroupsIndirectArguments);
        const MTLSize tg = MTLSizeMake(kWfThreads, 1, 1);
        const MTLSize one = MTLSizeMake(1, 1, 1);

        WavefrontParams wp{range, 0, 0, 0, 0, 0, 0, 0, list_pixels > 0 ? 1u : 0u, 0};
        wp.num_keys = std::min(scene_.num_shade_classes + 1, kWfMaxKeys);
        wp.sort = wf_sort_ && scene_.num_shade_classes > 1 ? 1u : 0u;
        auto params = [&](uint32_t which) {
            [enc_ setBytes:&kp length:sizeof(kp) atIndex:0];
            [enc_ setBytes:&wp length:sizeof(wp) atIndex:5];
            [enc_ setBytes:&which length:sizeof(which) atIndex:6];
        };
        auto args = [&](uint32_t which, NSUInteger offset) {
            params(which);
            [enc_ setBuffer:wf_args_ offset:offset atIndex:7];
            [enc_ setComputePipelineState:pipes_->wf_args];
            [enc_ dispatchThreads:one threadsPerThreadgroup:one];
        };
        auto queued = [&](const char* name, id<MTLComputePipelineState> pso, NSUInteger offset) {
            stage(name, kp);
            params(0);
            [enc_ setComputePipelineState:pso];
            [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:offset threadsPerThreadgroup:tg];
        };

        for (uint32_t done = 0; done < num_samples; done += per_pass)
          for (uint32_t first = 0; first < image_pixels; first += range) {
            wp.pixel_offset = first;
            wp.num_pixels = std::min(range, image_pixels - first);
            wp.samples = std::min(per_pass, num_samples - done);
            wp.pool = wp.num_pixels * wp.samples;
            wp.in_queue = 0;
            kp.sample_offset = samples_ + done;
            stage("init", kp);
            params(0);
            [enc_ setComputePipelineState:pipes_->wf_init];
            [enc_ dispatchThreads:MTLSizeMake(kWfMaxKeys, 1, 1) threadsPerThreadgroup:MTLSizeMake(kWfMaxKeys, 1, 1)];

            for (uint32_t it = 0; it < iterations; it++) {
                wp.in_queue = it & 1u;
                wp.first = it == 0 ? 1u : 0u;
                stage("args", kp);
                args(wp.in_queue, 0); // K_WF_COUNT_A / _B
                if (wf_fused_ && !wp.sort)
                    queued("trace+shade", pipes_->wf_trace_shade, 0);
                else
                    queued("intersect", pipes_->wf_intersect, 0);
                if (wp.sort) {
                    stage("sort", kp);
                    params(0);
                    [enc_ setBuffer:wf_args_ offset:0 atIndex:7];
                    [enc_ setComputePipelineState:pipes_->wf_sort_prefix];
                    [enc_ dispatchThreads:one threadsPerThreadgroup:one];
                    [enc_ setComputePipelineState:pipes_->wf_sort_scatter];
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:0 threadsPerThreadgroup:tg];
                    stage("shade", kp);
                    for (uint32_t k = 0; k < wp.num_keys; k++) {
                        params(k);
                        [enc_ setComputePipelineState:wf_shade_by_key_[k]];
                        [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_
                                                indirectBufferOffset:(kWfArgsKey0 + k) * args_shadow
                                               threadsPerThreadgroup:tg];
                    }
                } else if (!wf_fused_)
                    queued("shade", pipes_->wf_shade, 0);
                stage("args", kp);
                args(2, args_shadow); // K_WF_COUNT_SHADOW
                queued("shadow", pipes_->wf_shadow, args_shadow);
                // Subsurface rounds (K_WF_COUNT_SSS_A / _B alternate), after
                // the shadow rays that add to the walking paths' radiance.
                for (uint32_t r = 0; sss && r < kWfSssRounds; r++) {
                    stage("args", kp);
                    args(r & 1u ? 4u : 3u, args_shadow);
                    stage("sss", kp);
                    params(r);
                    [enc_ setComputePipelineState:pipes_->wf_sss];
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:args_shadow
                                           threadsPerThreadgroup:tg];
                }
            }
            stage("accum", kp);
            params(0);
            [enc_ setComputePipelineState:pipes_->wf_accum];
            [enc_ dispatchThreads:MTLSizeMake(wp.num_pixels, 1, 1) threadsPerThreadgroup:tg];
          }
    }

    float edr_headroom(void* metal_layer) const override
    {
        CAMetalLayer* layer = (__bridge CAMetalLayer*)metal_layer;
        NSScreen* screen = nil;
        for (NSWindow* w in [NSApp windows])
            if (w.contentView.layer == layer || [w.contentView.layer.sublayers containsObject:layer])
                screen = w.screen;
        if (!screen)
            screen = [NSScreen mainScreen];
        return float(screen.maximumExtendedDynamicRangeColorComponentValue);
    }

    bool present(void* metal_layer, const ViewTransform& view) override
    {
        CAMetalLayer* layer = (__bridge CAMetalLayer*)metal_layer;
        if (layer.device != device_) {
            layer.device = device_;
            layer.framebufferOnly = YES;
        }
        MTLPixelFormat want = view.edr ? kEdrFormat : kDisplayFormat;
        if (layer.pixelFormat != want) {
            layer.pixelFormat = want;
            layer.wantsExtendedDynamicRangeContent = view.edr;
            CGColorSpaceRef cs = CGColorSpaceCreateWithName(view.edr ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceSRGB);
            layer.colorspace = cs;
            CGColorSpaceRelease(cs);
        }
        if (view.lut_size && view.lut_path != lut_path_) {
            lut_ = upload(view.lut);
            lut_path_ = view.lut_path;
        }
        if (!lut_)
            lut_ = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable)
            return false;

        kernel::DisplayParams dp = view.params(settings_.width, settings_.height);

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:view.edr ? display_edr_pso_ : display_pso_];
        [enc setFragmentBytes:&dp length:sizeof(dp) atIndex:0];
        [enc setFragmentBuffer:accum_ offset:0 atIndex:1];
        [enc setFragmentBuffer:lut_ offset:0 atIndex:2];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb presentDrawable:drawable];
        [cb commit];
        last_cb_ = cb;
        return true;
    }

    void finish() override
    {
        if (last_cb_) {
            [last_cb_ waitUntilCompleted];
            last_cb_ = nil;
        }
    }

    uint32_t samples() const override { return samples_; }

    bool read_passes(std::vector<kernel::float4>& out) override
    {
        out.clear();
        if (settings_.passes == 0)
            return false;
        finish();
        size_t n = size_t(settings_.width) * settings_.height * K_PASS_SLOTS;
        out.resize(n);
        std::memcpy(out.data(), film_passes_.contents, n * sizeof(kernel::float4));
        return true;
    }

    void read_accum(std::vector<kernel::float4>& out) override
    {
        finish();
        size_t n = size_t(settings_.width) * settings_.height;
        out.resize(n);
        std::memcpy(out.data(), accum_.contents, n * sizeof(kernel::float4));
    }

    double last_render_gpu_ms() const override { return last_gpu_ms_.load(); }

private:
    static constexpr MTLPixelFormat kDisplayFormat = MTLPixelFormatBGRA8Unorm_sRGB;
    static constexpr MTLPixelFormat kEdrFormat = MTLPixelFormatRGBA16Float;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    bool generic_ = false; // HELIOS_GENERIC: never specialise
    bool wf_sort_ = false; // HELIOS_WF_SORT=1: shade sorted by material class
    bool wf_fused_ = false; // HELIOS_WF_FUSED=1: trace and shade in one kernel
    bool profile_ = false; // HELIOS_WF_PROFILE=1
    size_t wf_pool_target_ = kWfPoolTarget; // HELIOS_WF_POOL: paths per pass
    uint32_t wf_layout_ = 0;                // HELIOS_WF_LAYOUT=aos: 1 (kernel/wavefront.h)
    std::string stage_ = "render";
    std::map<std::string, double> profile_ms_;
    std::mutex profile_mutex_;
    id<MTLCommandBuffer> cb_ = nil;           // being encoded by render()
    id<MTLComputeCommandEncoder> enc_ = nil;
    std::map<uint32_t, Pipelines> pipelines_; // node-based: pointers stay valid
    const Pipelines* pipes_ = nullptr;          // for the current scene
    const Pipelines* generic_pipes_ = nullptr;  // K_FEAT_ALL, built at init
    uint32_t pipes_feature_set_ = K_FEAT_ALL;   // what pipes_ was built for
    uint32_t wanted_features_ = K_FEAT_ALL;     // the current scene's set
    uint32_t scene_features_ = K_FEAT_ALL;      // PackedScene::features
    id<MTLBuffer> film_passes_ = nil;           // K_PASS_SLOTS float4 per pixel, or a dummy
    // Adaptive sampling: half-sample sums + converged flag, the unconverged
    // pixel list, its length (shared, read back) and per-block counts.
    id<MTLBuffer> aux_ = nil, active_ = nil, active_count_ = nil, block_counts_ = nil;
    uint32_t active_pixels_ = 0; // pixels still sampling after the last check
    // Background kernel builds (request_pipelines).
    dispatch_group_t compile_group_ = nullptr;
    std::mutex async_mutex_;
    std::condition_variable async_cv_;
    std::set<uint32_t> in_flight_;
    std::map<uint32_t, std::pair<Pipelines, double>> ready_;
    std::string async_error_;
    std::map<uint32_t, id<MTLComputePipelineState>> shade_psos_;
    std::vector<id<MTLComputePipelineState>> wf_shade_by_key_; // current scene
    // Wavefront state (kernel/wavefront.h), sized for wf_pool_ paths.
    NSMutableArray<id<MTLBuffer>>* wf_buffers_ = nil;
    id<MTLBuffer> wf_table_ = nil, wf_args_ = nil;
    size_t wf_pool_ = 0;
    bool wf_sss_ = false; // subsurface state allocated
    id<MTLComputePipelineState> render_pso_ = nil;
    id<MTLRenderPipelineState> display_pso_ = nil;
    id<MTLRenderPipelineState> display_edr_pso_ = nil;
    id<MTLBuffer> lut_ = nil;
    std::string lut_path_;

    NSMutableArray<id<MTLBuffer>>* scene_buffers_ = nil;
    id<MTLBuffer> scene_table_ = nil;
    id<MTLBuffer> positions_ = nil, indices_ = nil; // also in scene_buffers_
    NSMutableArray<id<MTLAccelerationStructure>>* mesh_as_ = nil;
    id<MTLAccelerationStructure> instance_as_ = nil;
    std::vector<uint32_t> mesh_as_index_; // mesh -> index in mesh_as_, UINT32_MAX if none

    id<MTLBuffer> accum_ = nil;
    id<MTLCommandBuffer> last_cb_ = nil;

    PackedScene scene_;
    MetalDeviceInfo info_;
    RenderSettings settings_;
    uint32_t samples_ = 0;
    std::atomic<double> last_gpu_ms_{0.0};
};

} // namespace

std::unique_ptr<MetalDevice> create_metal_device(std::string* error)
{
    @autoreleasepool {
        auto dev = std::make_unique<MetalDeviceImpl>();
        if (!dev->init(error))
            return nullptr;
        return dev;
    }
}

} // namespace helios
