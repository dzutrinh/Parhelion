#include "device/metal/metal_device.h"
#include "kernel/passes.h"
#include "scene/svm_msl.h"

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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

namespace parhelion {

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

// Compiled pipelines kept between runs (M5 step 9): one MTLBinaryArchive
// per library source and specialisation (feature set, data layout), in
// ~/Library/Caches/parhelion/pipelines.
// PARHELION_PIPELINE_CACHE=0 turns it off, or names another directory;
// PARHELION_PIPELINE_CACHE_MB caps the directory (default 4096), oldest
// archives deleted first. macOS keeps its own cache of compiled shaders,
// but evicts it (an hour of tests was enough); the archive keeps a scene's
// kernels until the kernel source changes.
struct PipelineArchive {
    id<MTLBinaryArchive> archive = nil;
    std::string path;
    std::mutex mutex;
    bool dirty = false; // pipelines added since loaded or saved
    int hits = 0, compiled = 0;
};

static std::string pipeline_cache_dir()
{
    const char* e = std::getenv("PARHELION_PIPELINE_CACHE");
    if (e && std::string(e) == "0")
        return {};
    std::string dir;
    if (e && *e)
        dir = e;
    else {
        NSArray<NSString*>* c = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
        if (c.count == 0)
            return {};
        dir = std::string(c[0].UTF8String) + "/parhelion/pipelines";
    }
    if (![[NSFileManager defaultManager] createDirectoryAtPath:@(dir.c_str())
                                   withIntermediateDirectories:YES
                                                    attributes:nil
                                                         error:nil])
        return {};
    return dir;
}

// FNV-1a: a stable name for an archive (std::hash need not be stable).
static uint64_t fnv1a(const std::string& s, uint64_t h = 0xcbf29ce484222325ull)
{
    for (unsigned char c : s)
        h = (h ^ c) * 0x100000001b3ull;
    return h;
}

// Deletes the oldest archives until the directory is under its cap,
// sparing `keep`.
static void prune_pipeline_cache(const std::string& dir, const std::string& keep)
{
    double cap_mb = 4096.0;
    if (const char* e = std::getenv("PARHELION_PIPELINE_CACHE_MB"))
        cap_mb = std::atof(e);
    struct Entry {
        std::string path;
        off_t size;
        time_t mtime;
    };
    std::vector<Entry> entries;
    off_t total = 0;
    for (NSString* name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(dir.c_str()) error:nil]) {
        if (![name hasSuffix:@".bin"])
            continue;
        std::string path = dir + "/" + name.UTF8String;
        struct stat st;
        if (stat(path.c_str(), &st) != 0)
            continue;
        entries.push_back({path, st.st_size, st.st_mtime});
        total += st.st_size;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
    for (const Entry& e : entries) {
        if (double(total) <= cap_mb * 1048576.0)
            break;
        if (e.path == keep)
            continue;
        if (std::remove(e.path.c_str()) == 0)
            total -= e.size;
    }
}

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
        wait_idle();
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

        compile_opts_ = opts;
        auto t0 = std::chrono::steady_clock::now();
        NSError* err = nil;
        // The base library: the kernel plus an svm_gen_run that covers no
        // program (scene/svm_msl.h).
        std::string base_source = std::string(kKernelSource) + kSvmGenStub;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:@(base_source.c_str()) options:opts error:&err];
        info_.kernel_compile_ms = ms_since(t0);
        if (!lib) {
            if (error)
                *error = std::string("kernel compile failed: ") + err.localizedDescription.UTF8String;
            return false;
        }

        lib_ = lib;
        base_hash_ = library_hash(base_source);
        generic_ = std::getenv("PARHELION_GENERIC") != nullptr;
        if (const char* e = std::getenv("PARHELION_SVM_GEN"))
            svm_gen_ = std::string(e) != "0";
        wf_sort_ = std::getenv("PARHELION_WF_SORT") != nullptr;
        if (const char* e = std::getenv("PARHELION_WF_FUSED"))
            wf_fused_ = std::string(e) != "0";
        profile_ = std::getenv("PARHELION_WF_PROFILE") != nullptr;
        if (const char* e = std::getenv("PARHELION_WF_LAYOUT"))
            wf_layout_ = std::string(e) == "aos" ? 1u : 0u;
        if (const char* e = std::getenv("PARHELION_WF_POOL"))
            wf_pool_target_ = std::max<size_t>(size_t(std::atoll(e)), 1);
        std::string perr;
        generic_pipes_ = pipelines(kFeatAll, &perr);
        if (!generic_pipes_) {
            if (error)
                *error = perr;
            return false;
        }
        pipes_ = generic_pipes_;
        render_pso_ = pipes_->render;
        compile_group_ = dispatch_group_create();

        if (std::getenv("PARHELION_VERBOSE"))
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

    // A pipeline's specialisation: K_FEAT_* (function constant 0) in the low
    // half, K_FEAT2_* (function constant 2) in the high half.
    using FeatKey = uint64_t;
    static constexpr FeatKey kFeatAll = ~FeatKey(0);

    // gen: function constant 3, k_svm_gen (kernel/svm/svm.h): run the
    // generated shader code of a per-scene library.
    static MTLFunctionConstantValues* feature_constants(FeatKey features, uint32_t layout, bool gen = false)
    {
        MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
        uint32_t f1 = uint32_t(features), f2 = uint32_t(features >> 32);
        [cv setConstantValue:&f1 type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&layout type:MTLDataTypeUInt atIndex:1];
        [cv setConstantValue:&f2 type:MTLDataTypeUInt atIndex:2];
        [cv setConstantValue:&gen type:MTLDataTypeBool atIndex:3];
        return cv;
    }

    // Every compute kernel specialised for one K_FEAT_* set
    // (kernel/features.h).
    struct Pipelines {
        id<MTLComputePipelineState> render, wf_init, wf_args, wf_intersect, wf_sort_prefix, wf_sort_scatter, wf_shade,
            wf_trace_shade, wf_shadow, wf_sss, wf_accum, render_active, adaptive_check, adaptive_filter_x, adaptive_filter_y,
            adaptive_count, adaptive_prefix, adaptive_scatter;
    };

    // With `ar`, the pipeline comes from the archive, or is compiled into
    // it (to be saved by save_archive).
    id<MTLComputePipelineState> compute_pipeline(NSString* name, MTLFunctionConstantValues* cv, std::string* error,
                                                 id<MTLLibrary> lib = nil, PipelineArchive* ar = nullptr) const
    {
        NSError* err = nil;
        id<MTLFunction> fn = [(lib ? lib : lib_) newFunctionWithName:name constantValues:cv error:&err];
        id<MTLComputePipelineState> pso = nil;
        if (fn && ar && ar->archive) {
            MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
            pd.computeFunction = fn;
            pd.binaryArchives = @[ ar->archive ];
            std::lock_guard<std::mutex> lock(ar->mutex);
            pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                      reflection:nil
                                                           error:nil];
            if (pso)
                ar->hits++;
            else {
                NSError* aerr = nil;
                if ([ar->archive addComputePipelineFunctionsWithDescriptor:pd error:&aerr]) {
                    ar->dirty = true;
                    ar->compiled++;
                } else if (std::getenv("PARHELION_VERBOSE"))
                    std::fprintf(stderr, "metal: pipeline archive: %s\n", aerr.localizedDescription.UTF8String);
                pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&err];
            }
        } else if (fn)
            pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!pso && error)
            *error = std::string(name.UTF8String) + " pipeline: " + err.localizedDescription.UTF8String;
        return pso;
    }

    // Names a library's archives: its source, this GPU and this macOS.
    uint64_t library_hash(const std::string& source) const
    {
        return fnv1a(source + "\n" + device_.name.UTF8String + "\n" +
                     [NSProcessInfo processInfo].operatingSystemVersionString.UTF8String + "\nparhelion-archive-1");
    }

    // The archive for one specialisation of a library (library_hash),
    // loaded if a run saved one; nullptr when the cache is off.
    std::shared_ptr<PipelineArchive> open_archive(uint64_t lib_hash, FeatKey features) const
    {
        std::string dir = pipeline_cache_dir();
        if (dir.empty())
            return nullptr;
        char name[64];
        std::snprintf(name, sizeof name, "%016llx-%016llx-%u.bin", (unsigned long long)lib_hash,
                      (unsigned long long)features, wf_layout_);
        auto ar = std::make_shared<PipelineArchive>();
        ar->path = dir + "/" + name;
        MTLBinaryArchiveDescriptor* d = [MTLBinaryArchiveDescriptor new];
        if (access(ar->path.c_str(), R_OK) == 0) {
            d.url = [NSURL fileURLWithPath:@(ar->path.c_str())];
            ar->archive = [device_ newBinaryArchiveWithDescriptor:d error:nil];
            if (ar->archive)
                utime(ar->path.c_str(), nullptr); // recently used: pruned last
        }
        if (!ar->archive) { // none yet, or unreadable: start empty
            d.url = nil;
            ar->archive = [device_ newBinaryArchiveWithDescriptor:d error:nil];
        }
        return ar->archive ? ar : nullptr;
    }

    // Writes the archive if pipelines were compiled into it.
    static void save_archive(PipelineArchive* ar)
    {
        if (!ar)
            return;
        std::lock_guard<std::mutex> lock(ar->mutex);
        if (std::getenv("PARHELION_VERBOSE"))
            std::fprintf(stderr, "metal: pipeline archive %s: %d from the archive, %d compiled\n", ar->path.c_str(),
                         ar->hits, ar->compiled);
        if (!ar->dirty)
            return;
        std::string tmp = ar->path + ".tmp." + std::to_string(getpid());
        NSError* err = nil;
        if (![ar->archive serializeToURL:[NSURL fileURLWithPath:@(tmp.c_str())] error:&err]) {
            std::fprintf(stderr, "metal: pipeline archive not saved: %s\n", err.localizedDescription.UTF8String);
            std::remove(tmp.c_str());
            return;
        }
        if (std::rename(tmp.c_str(), ar->path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return;
        }
        ar->dirty = false;
        prune_pipeline_cache(ar->path.substr(0, ar->path.rfind('/')), ar->path);
    }

    // k_wf_shade for one feature set, built on first use and kept.
    id<MTLComputePipelineState> shade_pipeline(FeatKey features, std::string* error)
    {
        auto it = shade_psos_.find(features);
        if (it != shade_psos_.end())
            return it->second;
        auto t0 = std::chrono::steady_clock::now();
        MTLFunctionConstantValues* cv = feature_constants(features, wf_layout_);
        id<MTLComputePipelineState> pso = compute_pipeline(@"k_wf_shade", cv, error);
        if (pso && std::getenv("PARHELION_VERBOSE"))
            std::fprintf(stderr, "metal: k_wf_shade for features 0x%llx: %.0f ms, max threads/group %lu\n",
                         (unsigned long long)features,
                         ms_since(t0), (unsigned long)pso.maxTotalThreadsPerThreadgroup);
        if (pso)
            shade_psos_[features] = pso;
        return pso;
    }

    // Compiles every compute kernel for one K_FEAT_* set. Touches no
    // member state, so it can run on a background queue. With `lib` (a
    // per-scene library with generated shader code), from that library with
    // k_svm_gen on.
    bool build_pipelines(FeatKey features, Pipelines& pl, double& ms, std::string* error, id<MTLLibrary> lib = nil,
                         uint64_t lib_hash = 0) const
    {
        auto t0 = std::chrono::steady_clock::now();
        std::shared_ptr<PipelineArchive> archive = open_archive(lib ? lib_hash : base_hash_, features);
        PipelineArchive* ar = archive.get();
        MTLFunctionConstantValues* cv = feature_constants(features, wf_layout_, lib != nil);
        auto make = [&](NSString* name) { return compute_pipeline(name, cv, error, lib, ar); };
        if (!(pl.render = make(@"k_render")) || !(pl.wf_init = make(@"k_wf_init")) ||
            !(pl.wf_args = make(@"k_wf_args")) || !(pl.wf_intersect = make(@"k_wf_intersect")) ||
            !(pl.wf_sort_prefix = make(@"k_wf_sort_prefix")) || !(pl.wf_sort_scatter = make(@"k_wf_sort_scatter")) ||
            !(pl.wf_shade = make(@"k_wf_shade")) || !(pl.wf_trace_shade = make(@"k_wf_trace_shade")) ||
            !(pl.wf_shadow = make(@"k_wf_shadow")) || !(pl.wf_sss = make(@"k_wf_sss")) ||
            !(pl.wf_accum = make(@"k_wf_accum")) || !(pl.render_active = make(@"k_render_active")) ||
            !(pl.adaptive_check = make(@"k_adaptive_check")) ||
            !(pl.adaptive_filter_x = make(@"k_adaptive_filter_x")) ||
            !(pl.adaptive_filter_y = make(@"k_adaptive_filter_y")) ||
            !(pl.adaptive_count = make(@"k_adaptive_count")) ||
            !(pl.adaptive_prefix = make(@"k_adaptive_prefix")) ||
            !(pl.adaptive_scatter = make(@"k_adaptive_scatter")))
            return false;
        for (id<MTLComputePipelineState> p :
             {pl.wf_intersect, pl.wf_sort_scatter, pl.wf_shade, pl.wf_trace_shade, pl.wf_shadow, pl.wf_sss})
            if (p.maxTotalThreadsPerThreadgroup < kWfThreads) {
                if (error)
                    *error = "wavefront kernel cannot run 256 threads per threadgroup";
                return false;
            }
        save_archive(ar);
        ms = ms_since(t0);
        if (std::getenv("PARHELION_VERBOSE"))
            std::fprintf(stderr, "metal: kernels for features 0x%llx: %.0f ms; k_render max threads/group %lu, k_wf_shade %lu\n",
                         (unsigned long long)features, ms, (unsigned long)pl.render.maxTotalThreadsPerThreadgroup,
                         (unsigned long)pl.wf_shade.maxTotalThreadsPerThreadgroup);
        return true;
    }

    // Built now on first use and kept.
    const Pipelines* pipelines(FeatKey features, std::string* error)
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
    void request_pipelines(FeatKey features)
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
        if (gen_ == Gen::pending)
            start_gen();
        if (gen_ == Gen::building)
            collect_gen();
        if (gen_ == Gen::active || gen_ == Gen::building)
            return;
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
                wanted_features_ = kFeatAll;
            }
        }
        auto it = pipelines_.find(wanted_features_);
        if (it != pipelines_.end())
            select_pipelines(wanted_features_, &it->second);
    }

    void wait_for_kernels() override
    {
        // Twice: generated code that fails to build hands over to the
        // interpreter's specialised kernels, which then build in turn.
        adopt_pipelines();
        for (int round = 0; round < 2; round++) {
            {
                std::unique_lock<std::mutex> lock(async_mutex_);
                async_cv_.wait(lock, [&] { return in_flight_.empty() && gen_in_flight_ == 0; });
            }
            adopt_pipelines();
        }
    }

    bool kernels_specialised() const override
    {
        return pipes_feature_set_ == wanted_features_ && gen_ != Gen::pending && gen_ != Gen::building;
    }

    void select_pipelines(FeatKey features, const Pipelines* pl)
    {
        pipes_ = pl;
        pipes_feature_set_ = features;
        render_pso_ = pl->render;
        // With PARHELION_WF_SORT: one shade pipeline per sort key, specialised
        // to the class's features plus light features (the last key, a
        // miss, needs light features only). Built synchronously: a
        // measurement mode.
        wf_shade_by_key_.clear();
        uint32_t num_keys = std::min(scene_.num_shade_classes + 1, kWfMaxKeys);
        bool uber = generic_ || features == kFeatAll || std::getenv("PARHELION_WF_UBERSHADE") != nullptr ||
                    scene_.num_shade_classes + 1 > kWfMaxKeys;
        for (uint32_t k = 0; k < num_keys && wf_sort_; k++) {
            if (uber) {
                wf_shade_by_key_.push_back(pl->wf_shade);
                continue;
            }
            // Render settings (passes, caustics controls) apply to every
            // key, as in the pipeline set.
            FeatKey f = (scene_.light_features | (k + 1 < num_keys ? scene_.shade_class_features[k] : 0u) |
                         (features & (K_FEAT_PASSES | K_FEAT_CAUSTICS))) |
                        (FeatKey(feat2()) << 32);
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
        if (&ps.name == (const void*)&ps.lut)     \
            lut_scene_ = b;                       \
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
        if (lut_scene_.length >= K_LUT_SIZE * sizeof(float))
            write_filter_table(settings_, (float*)lut_scene_.contents);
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

    // M5 step 9, opt-in (PARHELION_SVM_GEN=1): the scene's shader programs
    // as generated code (scene/svm_msl.h) in a library of their own, built
    // with the scene's specialised kernels, k_svm_gen on. It replaces the
    // interpreter's specialised kernels: until it is ready the generic ones
    // run (the images are identical either way), and if it fails to build
    // the interpreter's are built instead.
    //
    // The build starts at the first adopt_pipelines after choose_pipelines
    // (render settings can still change the feature set before it), in the
    // background unless PARHELION_SYNC_COMPILE is set.
    enum class Gen { off, pending, building, active, failed };

    struct GenResult {
        uint64_t request = 0;
        FeatKey features = 0;
        id<MTLLibrary> lib = nil;
        Pipelines pl{};
        double ms = 0.0; // from the request to ready
        std::string error;
        SvmGenStats stats;
    };

    void start_gen()
    {
        gen_ = Gen::building;
        auto t0 = std::chrono::steady_clock::now();
        SvmGenStats st;
        std::string source = std::string(kKernelSource) + svm_generate_msl(scene_, &st);
        if (std::getenv("PARHELION_SVM_GEN_FAIL")) // tests the fall back to the interpreter
            source += "\n#error PARHELION_SVM_GEN_FAIL\n";
        if (const char* dump = std::getenv("PARHELION_SVM_GEN_DUMP")) {
            if (FILE* f = std::fopen(dump, "w")) {
                std::fputs(source.c_str() + std::strlen(kKernelSource), f);
                std::fclose(f);
            }
        }
        FeatKey features = wanted_features_;
        uint64_t request;
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            request = ++gen_request_;
            gen_in_flight_++;
        }
        auto build = [this, source, features, request, st, t0]() {
            GenResult r;
            r.request = request;
            r.features = features;
            r.stats = st;
            NSError* err = nil;
            r.lib = [device_ newLibraryWithSource:@(source.c_str()) options:compile_opts_ error:&err];
            double ms = 0.0;
            if (!r.lib)
                r.error = std::string("compile: ") + err.localizedDescription.UTF8String;
            else if (!build_pipelines(features, r.pl, ms, &r.error, r.lib, library_hash(source)))
                r.lib = nil;
            r.ms = ms_since(t0);
            std::lock_guard<std::mutex> lock(async_mutex_);
            gen_in_flight_--;
            if (request == gen_request_) // else a newer request replaced it
                gen_done_.push_back(std::move(r));
            async_cv_.notify_all();
        };
        if (std::getenv("PARHELION_SYNC_COMPILE")) {
            build();
            collect_gen();
        } else
            dispatch_group_async(compile_group_, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
              build();
            });
    }

    // Switches to the generated code if its build is done.
    void collect_gen()
    {
        std::vector<GenResult> done;
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            done.swap(gen_done_);
        }
        for (GenResult& r : done) {
            if (r.request != gen_request_ || r.features != wanted_features_)
                continue;
            if (!r.lib) {
                std::fprintf(stderr, "metal: generated shader code failed, using the interpreter: %s\n",
                             r.error.c_str());
                gen_ = Gen::failed;
                choose_interpreter_pipelines();
                return;
            }
            gen_lib_ = r.lib;
            gen_pipes_ = r.pl;
            gen_ = Gen::active;
            info_.specialise_ms = r.ms;
            std::fprintf(stderr,
                         "metal: generated shader code for %u of %u programs (%u functions, %u ops), ready after %.0f ms\n",
                         r.stats.generated, r.stats.programs, r.stats.functions, r.stats.ops, r.ms);
            select_pipelines(wanted_features_, &gen_pipes_);
        }
    }

    // Start on the generic kernels (built at init) unless the wanted
    // specialised set is cached; build it in the background otherwise.
    void choose_pipelines()
    {
        wanted_features_ = generic_ ? kFeatAll
                                    : (scene_features_ | (settings_.passes != 0 ? K_FEAT_PASSES : 0u) | caustics_features(settings_)) |
                                          (FeatKey(feat2()) << 32);
        bool gen = svm_gen_ && !generic_ && !scene_.svm_programs.empty();
        gen_ = gen ? Gen::pending : Gen::off;
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            gen_done_.clear(); // builds for an earlier scene or feature set
        }
        if (gen) {
            // Until the generated code is ready: this feature set's
            // interpreter kernels if they exist, else the generic ones.
            auto it = pipelines_.find(wanted_features_);
            if (it != pipelines_.end())
                select_pipelines(wanted_features_, &it->second);
            else
                select_pipelines(kFeatAll, generic_pipes_);
            return;
        }
        choose_interpreter_pipelines();
    }

    void choose_interpreter_pipelines()
    {
        adopt_pipelines();
        if (pipes_feature_set_ != wanted_features_) {
            select_pipelines(kFeatAll, generic_pipes_);
            if (std::getenv("PARHELION_SYNC_COMPILE")) {
                std::string perr;
                const Pipelines* pl = pipelines(wanted_features_, &perr);
                if (!pl)
                    throw std::runtime_error(perr);
                select_pipelines(wanted_features_, pl);
            } else
                request_pipelines(wanted_features_);
        }
    }

    void keep_mesh_structures(bool on) override
    {
        keep_meshes_ = on;
        if (!on)
            kept_.clear();
    }

    // The triangles of mesh m: its vertex positions and (mesh-local) indices.
    uint64_t mesh_hash(const kernel::KMesh& km) const
    {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ km.num_triangles;
        auto add = [&h](const void* p, size_t bytes) {
            const unsigned char* b = static_cast<const unsigned char*>(p);
            size_t n = bytes / 8;
            for (size_t i = 0; i < n; i++) {
                uint64_t w;
                std::memcpy(&w, b + i * 8, 8);
                h = (h ^ w) * 0x100000001B3ull;
                h ^= h >> 29;
            }
            for (size_t i = n * 8; i < bytes; i++)
                h = (h ^ b[i]) * 0x100000001B3ull;
        };
        uint32_t nv = 0;
        const uint32_t* idx = scene_.indices.data() + size_t(km.first_triangle) * 3;
        if (km.flags & K_MESH_CURVES) {
            nv = curve_control_points(km);
            h ^= uint64_t(km.flags) << 48; // shape and basis
            // Segment indices are absolute; hash them relative to the mesh.
            for (size_t i = 0; i < km.num_triangles; i++) {
                uint32_t rel[3] = {idx[i * 3] - km.first_vertex, 0, idx[i * 3 + 2]};
                add(rel, sizeof(rel));
            }
        } else {
            for (size_t i = 0; i < size_t(km.num_triangles) * 3; i++)
                nv = std::max(nv, idx[i] + 1);
            add(idx, size_t(km.num_triangles) * 3 * sizeof(uint32_t));
        }
        add(scene_.positions.data() + km.first_vertex, size_t(nv) * sizeof(kernel::float4));
        return h ^ (uint64_t(nv) << 32);
    }

    // Control points of a K_MESH_CURVES mesh: up to its last segment's
    // repeated end key (scene/pack.cpp pack_curves).
    uint32_t curve_control_points(const kernel::KMesh& km) const
    {
        if (km.num_triangles == 0)
            return 0;
        uint32_t last_k0 = scene_.indices[(size_t(km.first_triangle) + km.num_triangles - 1) * 3];
        return last_k0 + 3 - km.first_vertex;
    }

    // Curve segments for Metal: Catmull-Rom (or linear) control points in
    // the positions buffer with w as the radius, one index per segment to
    // its first control point. The index buffer lives until the build.
    MTLAccelerationStructureGeometryDescriptor* curve_geometry(const kernel::KMesh& km, NSMutableArray* keep)
    {
        bool linear = (km.flags & K_MESH_CURVE_LINEAR) != 0u;
        std::vector<uint32_t> seg(km.num_triangles);
        for (uint32_t s = 0; s < km.num_triangles; s++)
            seg[s] = scene_.indices[(size_t(km.first_triangle) + s) * 3] - km.first_vertex - (linear ? 0u : 1u);
        id<MTLBuffer> ib = [device_ newBufferWithBytes:seg.data()
                                                length:seg.size() * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
        [keep addObject:ib];
        MTLAccelerationStructureCurveGeometryDescriptor* g = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
        g.controlPointBuffer = positions_;
        g.controlPointBufferOffset = size_t(km.first_vertex) * sizeof(kernel::float4);
        g.controlPointCount = curve_control_points(km);
        g.controlPointStride = sizeof(kernel::float4);
        g.controlPointFormat = MTLAttributeFormatFloat3;
        g.radiusBuffer = positions_;
        g.radiusBufferOffset = size_t(km.first_vertex) * sizeof(kernel::float4) + 3 * sizeof(float);
        g.radiusStride = sizeof(kernel::float4);
        g.radiusFormat = MTLAttributeFormatFloat;
        g.indexBuffer = ib;
        g.indexType = MTLIndexTypeUInt32;
        g.segmentCount = km.num_triangles;
        g.segmentControlPointCount = linear ? 2 : 4;
        g.curveBasis = linear ? MTLCurveBasisLinear : MTLCurveBasisCatmullRom;
        bool ribbon = (km.flags & K_MESH_CURVE_RIBBON) != 0u;
        g.curveType = ribbon ? MTLCurveTypeFlat : MTLCurveTypeRound;
        g.curveEndCaps = ribbon ? MTLCurveEndCapsNone : MTLCurveEndCapsDisk;
        g.opaque = YES;
        return g;
    }

    void build_acceleration_structures()
    {
        auto t0 = std::chrono::steady_clock::now();
        mesh_as_ = [NSMutableArray array];
        instance_as_ = nil;
        mesh_as_index_.clear();
        info_.accel_bytes = info_.accel_bytes_uncompacted = 0;
        info_.meshes_rebuilt = info_.meshes_reused = 0;
        if (scene_.num_geometry_instances == 0) {
            kept_.clear();
            info_.accel_build_ms = ms_since(t0);
            return;
        }

        // One primitive structure per non-empty mesh, built in one command
        // buffer, then compacted; with keep_meshes_, the ones the last scene
        // had are reused.
        mesh_as_index_.assign(scene_.meshes.size(), UINT32_MAX);
        std::vector<uint32_t>& as_index = mesh_as_index_;
        std::vector<id<MTLAccelerationStructure>> per_mesh(scene_.meshes.size(), nil);
        std::vector<uint64_t> hashes(scene_.meshes.size(), 0);
        std::vector<size_t> fresh; // meshes built now
        std::map<uint64_t, Kept> kept;
        NSMutableArray<MTLPrimitiveAccelerationStructureDescriptor*>* descs = [NSMutableArray array];
        NSMutableArray<id<MTLAccelerationStructure>>* built = [NSMutableArray array];
        NSMutableArray* curve_index_buffers = [NSMutableArray array]; // alive until the builds finish
        std::vector<size_t> scratch_offset;
        size_t scratch_size = 0;
        for (size_t m = 0; m < scene_.meshes.size(); m++) {
            const kernel::KMesh& km = scene_.meshes[m];
            if (km.num_triangles == 0)
                continue;
            if (keep_meshes_) {
                hashes[m] = mesh_hash(km);
                auto it = kept.find(hashes[m]);
                if (it == kept.end()) {
                    auto old = kept_.find(hashes[m]);
                    if (old != kept_.end())
                        it = kept.insert(*old).first;
                }
                if (it != kept.end()) {
                    per_mesh[m] = it->second.as;
                    info_.accel_bytes += it->second.bytes;
                    info_.meshes_reused++;
                    continue;
                }
            }
            fresh.push_back(m);
            if (km.flags & K_MESH_CURVES) {
                MTLPrimitiveAccelerationStructureDescriptor* pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                pd.geometryDescriptors = @[ curve_geometry(km, curve_index_buffers) ];
                MTLAccelerationStructureSizes sz = [device_ accelerationStructureSizesWithDescriptor:pd];
                scratch_offset.push_back(scratch_size);
                scratch_size += (sz.buildScratchBufferSize + 255) & ~size_t(255);
                [descs addObject:pd];
                [built addObject:[device_ newAccelerationStructureWithSize:sz.accelerationStructureSize]];
                info_.accel_bytes_uncompacted += sz.accelerationStructureSize;
                continue;
            }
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
            [descs addObject:pd];
            [built addObject:[device_ newAccelerationStructureWithSize:sz.accelerationStructureSize]];
            info_.accel_bytes_uncompacted += sz.accelerationStructureSize;
        }

        id<MTLBuffer> scratch = [device_ newBufferWithLength:std::max<size_t>(scratch_size, 16)
                                                     options:MTLResourceStorageModePrivate];
        id<MTLBuffer> compacted_sizes = [device_ newBufferWithLength:std::max<size_t>(built.count, 1) * sizeof(uint32_t)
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
            per_mesh[fresh[i]] = small;
            info_.accel_bytes += sizes[i];
            if (keep_meshes_)
                kept[hashes[fresh[i]]] = Kept{small, sizes[i]};
        }
        info_.meshes_rebuilt = built.count;
        for (size_t m = 0; m < per_mesh.size(); m++)
            if (per_mesh[m] != nil) {
                as_index[m] = uint32_t(mesh_as_.count);
                [mesh_as_ addObject:per_mesh[m]];
            }
        kept_ = std::move(kept); // only what this scene uses
        // The instance build reads the compacted structures' bounds, so it
        // goes in a later encoder, which Metal orders after this one.
        [enc endEncoding];
        enc = [cb accelerationStructureCommandEncoder];

        // Instance structure. Rows of the 3x4 object-to-world matrix become
        // Metal's column-major packed 4x3.
        std::vector<MTLAccelerationStructureInstanceDescriptor> inst(scene_.num_geometry_instances);
        for (size_t i = 0; i < scene_.num_geometry_instances; i++) { // light frames follow (not geometry)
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
        bool features_changed = (s.passes != 0) != (settings_.passes != 0) ||
                                caustics_features(s) != caustics_features(settings_) ||
                                bounce_limit_features(s) != bounce_limit_features(settings_);
        bool filter_changed = s.filter != settings_.filter || s.filter_width != settings_.filter_width;
        settings_ = s;
        if (filter_changed && lut_scene_ && lut_scene_.length >= K_LUT_SIZE * sizeof(float)) {
            finish(); // the table is read by work in flight
            write_filter_table(settings_, (float*)lut_scene_.contents);
        }
        samples_ = 0;
        if (features_changed && scene_table_)
            choose_pipelines();

        // Clear on the queue, so frames still in flight finish first.
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:accum_ range:NSMakeRange(0, bytes) value:0];
        [blit fillBuffer:film_passes_ range:NSMakeRange(0, pass_bytes) value:0];
        [blit fillBuffer:aux_ range:NSMakeRange(0, aux_bytes) value:0];
        [blit endEncoding];
        clear_gpu_error(); // failures in the accumulation being cleared no longer matter
        watch(cb);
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
        fill_caustics_params(settings_, kp);
        fill_sampler_params(settings_, kp);
        fill_lens_params(settings_, kp);
        fill_filter_params(settings_, kp);
        fill_bounce_params(settings_, kp);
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
        watch(cb);
        [cb commit];
        [cb waitUntilCompleted];
        last_cb_ = cb;
        throw_if_gpu_error();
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

    // PARHELION_WF_PROFILE: every wavefront stage runs in its own command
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
        watch(cb);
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

    // The ctx array (K_FEAT2_CTX) is read and written for every path by a
    // pipeline built with those features, the generic one included (it
    // renders the first samples while specialised kernels compile), so it
    // follows the pipeline in use as well as the scene.
    // The scene's second feature word plus what the render settings add.
    uint32_t feat2() const { return scene_.features2 | bounce_limit_features(settings_); }

    bool wf_needs_ctx() const
    {
        return ((feat2() | uint32_t(pipes_feature_set_ >> 32)) & K_FEAT2_CTX) != 0u;
    }

    // The lamp array (K_FEAT2_LIGHTS), likewise.
    bool wf_needs_lamp() const
    {
        return ((feat2() | uint32_t(pipes_feature_set_ >> 32)) & K_FEAT2_LIGHTS) != 0u;
    }

    // Allocates path state for `pool` paths (kernel/wavefront.h); keeps the
    // buffers if they are already large enough.
    void ensure_wavefront(size_t pool)
    {
        bool sss = (scene_.features & K_FEAT_SSS) != 0u;
        bool ctx = wf_needs_ctx();
        bool lamp = wf_needs_lamp();
        if (wf_pool_ >= pool && (wf_sss_ || !sss) && (wf_ctx_ || !ctx) && (wf_lamp_ || !lamp))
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
        // Then ctx, 16 bytes, for K_FEAT2_CTX only, and lamp, 4 bytes, for
        // K_FEAT2_LIGHTS only.
        const size_t sss_sizes[] = {16, 16, 16, 4, 4, 16, 16, 16, 16, 4};
        for (int k = 0; k < 10; k++) {
            size_t n = k < 3 || (k < 8 && sss) || (k == 8 && ctx) || (k == 9 && lamp) ? pool * sss_sizes[k] : 16;
            id<MTLBuffer> b = [device_ newBufferWithLength:n options:MTLResourceStorageModePrivate];
            [wf_buffers_ addObject:b];
            table.push_back(b.gpuAddress);
        }
        wf_table_ = upload(table);
        wf_args_ = [device_ newBufferWithLength:(kWfArgsKey0 + kWfMaxKeys) * sizeof(MTLDispatchThreadgroupsIndirectArguments)
                                        options:MTLResourceStorageModePrivate];
        wf_pool_ = pool;
        wf_sss_ = sss;
        wf_ctx_ = ctx;
        wf_lamp_ = lamp;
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
        const bool ctx = wf_needs_ctx();
        const bool lamp = wf_needs_lamp();
        if (wf_pool_ < size_t(range) * per_pass || (sss && !wf_sss_) || (ctx && !wf_ctx_) || (lamp && !wf_lamp_)) {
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

    void wait_idle()
    {
        if (last_cb_) {
            [last_cb_ waitUntilCompleted];
            last_cb_ = nil;
        }
    }

    void finish() override
    {
        wait_idle();
        throw_if_gpu_error();
    }

    // A command buffer that faults, or is discarded because another
    // process's work reset the GPU, leaves the accumulation short of
    // samples. Record it so finish() can fail the render instead of
    // returning a wrong image.
    void watch(id<MTLCommandBuffer> cb)
    {
        auto* mu = &gpu_error_mutex_;
        auto* msg = &gpu_error_;
        auto* cur = &gpu_error_gen_;
        auto* retryable = &gpu_error_retryable_;
        uint64_t gen = gpu_error_gen_;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
          if (done.status == MTLCommandBufferStatusCompleted)
              return;
          std::lock_guard<std::mutex> lock(*mu);
          if (gen != *cur || !msg->empty())
              return;
          *msg = done.error ? done.error.localizedDescription.UTF8String
                            : "command buffer did not complete (status " + std::to_string(long(done.status)) + ")";
          // Our own kernels faulting would fault again; a discarded buffer
          // (MTLCommandBufferErrorInternal, "victim of GPU error") or a
          // timeout under load need not.
          NSInteger code = done.error ? done.error.code : MTLCommandBufferErrorInternal;
          *retryable = code != MTLCommandBufferErrorPageFault && code != MTLCommandBufferErrorStackOverflow;
        }];
    }

    void clear_gpu_error()
    {
        std::lock_guard<std::mutex> lock(gpu_error_mutex_);
        gpu_error_gen_++;
        gpu_error_.clear();
    }

    bool take_gpu_error(std::string& msg) override
    {
        std::lock_guard<std::mutex> lock(gpu_error_mutex_);
        if (gpu_error_.empty())
            return false;
        msg = std::move(gpu_error_);
        gpu_error_.clear();
        return true;
    }

    void throw_if_gpu_error()
    {
        bool retryable;
        {
            std::lock_guard<std::mutex> lock(gpu_error_mutex_);
            retryable = gpu_error_retryable_;
        }
        std::string msg;
        if (take_gpu_error(msg))
            throw GpuError("metal: GPU work failed, the image is incomplete: " + msg, retryable);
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
    bool generic_ = false; // PARHELION_GENERIC: never specialise
    bool wf_sort_ = false; // PARHELION_WF_SORT=1: shade sorted by material class
    bool wf_fused_ = false; // PARHELION_WF_FUSED=1: trace and shade in one kernel
    bool profile_ = false; // PARHELION_WF_PROFILE=1
    size_t wf_pool_target_ = kWfPoolTarget; // PARHELION_WF_POOL: paths per pass
    uint32_t wf_layout_ = 0;                // PARHELION_WF_LAYOUT=aos: 1 (kernel/wavefront.h)
    std::string stage_ = "render";
    std::map<std::string, double> profile_ms_;
    std::mutex profile_mutex_;
    id<MTLCommandBuffer> cb_ = nil;           // being encoded by render()
    id<MTLComputeCommandEncoder> enc_ = nil;
    std::map<FeatKey, Pipelines> pipelines_; // node-based: pointers stay valid
    const Pipelines* pipes_ = nullptr;          // for the current scene
    const Pipelines* generic_pipes_ = nullptr;  // K_FEAT_ALL, built at init
    FeatKey pipes_feature_set_ = kFeatAll;      // what pipes_ was built for
    MTLCompileOptions* compile_opts_ = nil;
    uint64_t base_hash_ = 0; // library_hash of the base library (its archives)
    bool svm_gen_ = false;     // PARHELION_SVM_GEN: generated shader code (M5 step 9)
    Gen gen_ = Gen::off;
    id<MTLLibrary> gen_lib_ = nil; // the per-scene library gen_pipes_ come from
    Pipelines gen_pipes_{};
    uint64_t gen_request_ = 0;           // latest build started (async_mutex_)
    int gen_in_flight_ = 0;              // builds running (async_mutex_)
    std::vector<GenResult> gen_done_;    // finished builds (async_mutex_)
    FeatKey wanted_features_ = kFeatAll;        // the current scene's set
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
    std::set<FeatKey> in_flight_;
    std::map<FeatKey, std::pair<Pipelines, double>> ready_;
    std::string async_error_;
    std::map<FeatKey, id<MTLComputePipelineState>> shade_psos_;
    std::vector<id<MTLComputePipelineState>> wf_shade_by_key_; // current scene
    // Wavefront state (kernel/wavefront.h), sized for wf_pool_ paths.
    NSMutableArray<id<MTLBuffer>>* wf_buffers_ = nil;
    id<MTLBuffer> wf_table_ = nil, wf_args_ = nil;
    size_t wf_pool_ = 0;
    bool wf_sss_ = false; // subsurface state allocated
    bool wf_ctx_ = false; // K_FEAT2_CTX state allocated
    bool wf_lamp_ = false; // K_FEAT2_LIGHTS state allocated
    id<MTLComputePipelineState> render_pso_ = nil;
    id<MTLRenderPipelineState> display_pso_ = nil;
    id<MTLRenderPipelineState> display_edr_pso_ = nil;
    id<MTLBuffer> lut_ = nil;
    id<MTLBuffer> lut_scene_ = nil; // the scene's tables (K_LUT_FILTER is written per render settings)
    std::string lut_path_;

    NSMutableArray<id<MTLBuffer>>* scene_buffers_ = nil;
    id<MTLBuffer> scene_table_ = nil;
    id<MTLBuffer> positions_ = nil, indices_ = nil; // also in scene_buffers_
    NSMutableArray<id<MTLAccelerationStructure>>* mesh_as_ = nil;
    id<MTLAccelerationStructure> instance_as_ = nil;
    std::vector<uint32_t> mesh_as_index_; // mesh -> index in mesh_as_, UINT32_MAX if none
    struct Kept {
        id<MTLAccelerationStructure> as = nil;
        size_t bytes = 0;
    };
    bool keep_meshes_ = false;
    std::map<uint64_t, Kept> kept_; // keep_mesh_structures: triangle hash -> structure

    id<MTLBuffer> accum_ = nil;
    id<MTLCommandBuffer> last_cb_ = nil;
    std::mutex gpu_error_mutex_;
    std::string gpu_error_;      // first failure since reset(); see watch()
    uint64_t gpu_error_gen_ = 0; // bumped by reset(); guarded by gpu_error_mutex_
    bool gpu_error_retryable_ = false;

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

} // namespace parhelion
