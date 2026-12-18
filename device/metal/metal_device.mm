#include "device/metal/metal_device.h"

#include <objc/runtime.h>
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
// The same, preprocessed with K_MOTION (cmake/embed_kernel.cmake runs the C
// preprocessor at build time, so the variant cannot be a run-time #define).
const char* const kKernelSourceMotion =
#include "kernel_msl_motion.inc"
    ;

constexpr NSUInteger kWfThreads = 256; // K_WF_TG in kernel/wavefront.h

// PARHELION_GPU_CAPTURE=<path>.gputrace: the first render() call (one batch of samples) as
// a GPU trace for Xcode (shader cost, occupancy). Metal records only with MTL_CAPTURE_ENABLED=1
// in the environment; the trace is written when the call returns.
struct GpuCapture {
    bool on = false;
    GpuCapture(id<MTLDevice> device, bool& done)
    {
        const char* path = std::getenv("PARHELION_GPU_CAPTURE");
        if (!path || done)
            return;
        done = true;
        MTLCaptureManager* cm = [MTLCaptureManager sharedCaptureManager];
        if (![cm supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
            std::fprintf(stderr, "metal: no GPU capture (run with MTL_CAPTURE_ENABLED=1)\n");
            return;
        }
        MTLCaptureDescriptor* d = [MTLCaptureDescriptor new];
        d.captureObject = device;
        d.destination = MTLCaptureDestinationGPUTraceDocument;
        d.outputURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        NSError* err = nil;
        on = [cm startCaptureWithDescriptor:d error:&err];
        if (!on)
            std::fprintf(stderr, "metal: GPU capture failed: %s\n", err ? err.localizedDescription.UTF8String : "?");
        else
            std::fprintf(stderr, "metal: capturing the first render call to %s\n", path);
    }
    ~GpuCapture()
    {
        if (on)
            [[MTLCaptureManager sharedCaptureManager] stopCapture];
    }
};
constexpr uint32_t kWfMinSplitRange = 1u << 18; // set_dispatch_splits: pixels per range, at least
constexpr size_t kWfPoolTarget = size_t(1) << 21; // paths in flight per pass (about 350 MB of state)

// Mirrors WavefrontParams in kernel/wavefront.h.
struct WavefrontParams {
    uint32_t num_pixels, pool, samples, in_queue, num_keys, sort, pixel_offset, first, adaptive, shadow_rounds;
};
constexpr uint32_t kWfMaxKeys = 64;                     // K_WF_MAX_KEYS
constexpr uint32_t kWfNumCounters = 16 + 3 * kWfMaxKeys; // K_WF_NUM_COUNTERS
constexpr uint32_t kWfArgsKey0 = 2;                      // K_WF_ARGS_KEY0
constexpr uint32_t kWfSssRounds = 6;                     // K_WF_SSS_ROUNDS
constexpr uint32_t kWfShHits = 4;                        // K_WF_SH_HITS
constexpr uint32_t kWfShMaxRounds = 16; // shadow rounds per iteration at most; the last finishes every ray

// Compiled pipelines kept between runs (M5 step 9): one MTLBinaryArchive
// per library source and specialisation (feature set, data layout), in
// ~/Library/Caches/parhelion/pipelines.
// PARHELION_PIPELINE_CACHE=0 turns it off, or names another directory;
// PARHELION_PIPELINE_CACHE_MB caps the directory (default 1024), the least
// recently used archives deleted first; archives unused for 14 days go too (each
// kernel change leaves the old source's archives behind).
// clean_cache.sh empties it. macOS keeps its own cache of compiled shaders,
// but evicts it (an hour of tests was enough); the archive keeps a scene's
// kernels until the kernel source changes.
struct PipelineArchive {
    id<MTLBinaryArchive> archive = nil;
    std::string path;
    std::mutex mutex;
    bool dirty = false; // pipelines added since loaded or saved
    int hits = 0, compiled = 0;
};

// Associated-object key: a pipeline's intersection function table, and the
// scene table last bound into it (set_pso).
static char kIftKey;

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
    double cap_mb = 1024.0;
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
    const time_t stale = time(nullptr) - 14 * 24 * 3600;
    for (const Entry& e : entries) {
        if (double(total) <= cap_mb * 1048576.0 && e.mtime >= stale)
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
        // Safe math keeps results close to the CPU reference.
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
        // Cycles' kernel.mm: as many compiles at once as the Metal compiler
        // service takes, less one for the GPU's own work, at least 2.
        int slots = 2;
        if (@available(macOS 13.3, *))
            slots = std::max(2, int(device_.maximumConcurrentCompilationTaskCount) - 1);
        compile_slots_ = dispatch_semaphore_create(slots);
        if (std::getenv("PARHELION_VERBOSE"))
            std::fprintf(stderr, "metal: %d kernel compiles at once\n", slots);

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
    // Every feature but motion blur: the generic kernels, from the base
    // library. Sets with K_FEAT2_MOTION come from the motion library.
    // Nor K_FEAT2_PTABLE: the generic kernels test points in intersection queries, so
    // they link no intersection function.
    static constexpr FeatKey kFeatAll = ~(FeatKey(K_FEAT2_MOTION | K_FEAT2_PTABLE) << 32);
    static bool is_motion(FeatKey f) { return ((f >> 32) & K_FEAT2_MOTION) != 0u; }
    // Tracing kernels linked with k_isect_point: the motion library's, and point clouds'.
    static bool is_linked(FeatKey f) { return ((f >> 32) & (K_FEAT2_MOTION | K_FEAT2_PTABLE)) != 0u; }

    // The library a feature set's interpreter kernels come from, and the
    // hash naming its archives.
    id<MTLLibrary> base_lib(FeatKey f) const { return is_motion(f) ? lib_motion_ : lib_; }
    uint64_t base_hash(FeatKey f) const { return is_motion(f) ? motion_hash_ : base_hash_; }

    // Cycles' __METALRT_MOTION__ kernels: a motion instance structure,
    // intersected at each ray's time (kernel/intersect_metal.h K_MOTION).
    // Compiled on first use by a scene with moving instances.
    static const char* kernel_source(FeatKey f) { return is_motion(f) ? kKernelSourceMotion : kKernelSource; }
    bool ensure_motion_library(std::string* error)
    {
        if (lib_motion_)
            return true;
        auto t0 = std::chrono::steady_clock::now();
        std::string source = std::string(kKernelSourceMotion) + kSvmGenStub;
        NSError* err = nil;
        lib_motion_ = [device_ newLibraryWithSource:@(source.c_str()) options:compile_opts_ error:&err];
        if (!lib_motion_) {
            if (error)
                *error = std::string("motion kernel compile failed: ") + err.localizedDescription.UTF8String;
            return false;
        }
        motion_hash_ = library_hash(source);
        if (std::getenv("PARHELION_VERBOSE"))
            std::fprintf(stderr, "metal: motion blur kernel library: %.0f ms\n", ms_since(t0));
        return true;
    }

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
            wf_trace_shade, wf_shadow_isect, wf_shadow_shade, wf_sss, wf_accum, render_active, adaptive_check, adaptive_filter_x, adaptive_filter_y,
            adaptive_count, adaptive_prefix, adaptive_scatter, wf_mnee;
    };

    // With `ar`, the pipeline comes from the archive, or is compiled into
    // it (to be saved by save_archive).
    // The kernels that trace rays: in the motion library they take an
    // intersection function table (kernel/intersect_metal.h K_ACCEL_PARAM).
    static bool traces(NSString* name)
    {
        static NSSet<NSString*>* const set = [NSSet setWithArray:@[
            @"k_render", @"k_render_active", @"k_wf_intersect", @"k_wf_shade", @"k_wf_trace_shade", @"k_wf_sss",
            @"k_wf_shadow_isect", @"k_wf_shadow_shade", @"k_wf_mnee"
        ]];
        return [set containsObject:name];
    }

    // A tracing kernel linked with the point clouds' intersection function
    // (kernel.metal k_isect_point; Cycles links its __intersection__*
    // functions the same way), and its table, kept with the pipeline
    // (set_pso binds it). With `ar`, archived as compute_pipeline does.
    id<MTLComputePipelineState> linked_pipeline(id<MTLFunction> fn, id<MTLLibrary> lib, NSString* name,
                                                std::string* error, PipelineArchive* ar = nullptr) const
    {
        NSError* err = nil;
        id<MTLFunction> isect = [lib newFunctionWithName:@"k_isect_point"];
        if (!isect) {
            if (error)
                *error = "k_isect_point is missing from the kernel library";
            return nil;
        }
        MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
        pd.computeFunction = fn;
        MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
        lf.functions = @[ isect ];
        pd.linkedFunctions = lf;
        id<MTLComputePipelineState> pso = nil;
        if (ar && ar->archive) {
            pd.binaryArchives = @[ ar->archive ];
            std::lock_guard<std::mutex> lock(ar->mutex);
            pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                      reflection:nil
                                                           error:nil];
            if (pso)
                ar->hits++;
            pd.binaryArchives = nil;
        }
        if (!pso) {
            pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                         options:MTLPipelineOptionNone
                                                      reflection:nil
                                                           error:&err];
            if (pso && ar && ar->archive) {
                std::lock_guard<std::mutex> lock(ar->mutex);
                NSError* aerr = nil;
                if ([ar->archive addComputePipelineFunctionsWithDescriptor:pd error:&aerr]) {
                    ar->dirty = true;
                    ar->compiled++;
                } else if (std::getenv("PARHELION_VERBOSE"))
                    std::fprintf(stderr, "metal: pipeline archive (linked): %s\n", aerr.localizedDescription.UTF8String);
            }
        }
        if (!pso) {
            if (error)
                *error = std::string(name.UTF8String) + " pipeline: " + err.localizedDescription.UTF8String;
            return nil;
        }
        MTLIntersectionFunctionTableDescriptor* td = [MTLIntersectionFunctionTableDescriptor new];
        td.functionCount = 1;
        id<MTLIntersectionFunctionTable> table = [pso newIntersectionFunctionTableWithDescriptor:td];
        [table setFunction:[pso functionHandleWithFunction:isect] atIndex:0];
        objc_setAssociatedObject(pso, &kIftKey, table, OBJC_ASSOCIATION_RETAIN);
        return pso;
    }

    // Selects a pipeline; a motion tracing kernel also gets its intersection
    // function table (buffer 14), whose buffer 1 is the scene table.
    void set_pso(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p)
    {
        [e setComputePipelineState:p];
        id<MTLIntersectionFunctionTable> t = objc_getAssociatedObject(p, &kIftKey);
        if (!t)
            return;
        if (objc_getAssociatedObject(t, &kIftKey) != scene_table_) {
            [t setBuffer:scene_table_ offset:0 atIndex:1];
            objc_setAssociatedObject(t, &kIftKey, scene_table_, OBJC_ASSOCIATION_RETAIN);
        }
        [e setIntersectionFunctionTable:t atBufferIndex:14];
    }

    id<MTLComputePipelineState> compute_pipeline(NSString* name, MTLFunctionConstantValues* cv, std::string* error,
                                                 id<MTLLibrary> lib = nil, PipelineArchive* ar = nullptr,
                                                 bool motion = false) const // motion: linked (is_linked)
    {
        NSError* err = nil;
        id<MTLFunction> fn = [(lib ? lib : lib_) newFunctionWithName:name constantValues:cv error:&err];
        if (fn && motion && traces(name))
            return linked_pipeline(fn, lib ? lib : lib_, name, error, ar);
        id<MTLComputePipelineState> pso = nil;
        if (fn && ar && ar->archive) {
            MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
            pd.computeFunction = fn;
            pd.binaryArchives = @[ ar->archive ];
            {
                std::lock_guard<std::mutex> lock(ar->mutex);
                pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                          reflection:nil
                                                               error:nil];
                if (pso)
                    ar->hits++;
            }
            if (!pso) {
                // A miss: compile (outside the lock, so other kernels compile
                // at the same time), then add it to the archive. Cycles'
                // order: the archive then takes the compiler's cached result
                // instead of compiling the function a second time.
                pd.binaryArchives = nil;
                pso = [device_ newComputePipelineStateWithDescriptor:pd
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&err];
                if (pso) {
                    std::lock_guard<std::mutex> lock(ar->mutex);
                    NSError* aerr = nil;
                    if ([ar->archive addComputePipelineFunctionsWithDescriptor:pd error:&aerr]) {
                        ar->dirty = true;
                        ar->compiled++;
                    } else if (std::getenv("PARHELION_VERBOSE"))
                        std::fprintf(stderr, "metal: pipeline archive: %s\n", aerr.localizedDescription.UTF8String);
                }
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
        id<MTLComputePipelineState> pso = compute_pipeline(@"k_wf_shade", cv, error, base_lib(features), nullptr,
                                                           is_linked(features));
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
        const bool gen = lib != nil;
        std::shared_ptr<PipelineArchive> archive = open_archive(gen ? lib_hash : base_hash(features), features);
        PipelineArchive* ar = archive.get();
        MTLFunctionConstantValues* cv = feature_constants(features, wf_layout_, gen);
        id<MTLLibrary> from = gen ? lib : base_lib(features);
        const bool motion = is_linked(features);
        if (!from) {
            if (error)
                *error = "motion blur kernels are not compiled";
            return false;
        }
        // Every kernel compiled at the same time, compile_slots_ at once
        // across all builds (Cycles' compile threads); the big ones first.
        static NSString* const jobs[] = {
            @"k_render",
            @"k_wf_shade",
            @"k_wf_trace_shade",
            @"k_render_active",
            @"k_wf_sss",
            @"k_wf_shadow_shade",
            @"k_wf_shadow_isect",
            @"k_wf_intersect",
            @"k_wf_init",
            @"k_wf_args",
            @"k_wf_sort_prefix",
            @"k_wf_sort_scatter",
            @"k_wf_accum",
            @"k_adaptive_check",
            @"k_adaptive_filter_x",
            @"k_adaptive_filter_y",
            @"k_adaptive_count",
            @"k_adaptive_prefix",
            @"k_adaptive_scatter",
            @"k_wf_mnee",
        };
        constexpr size_t n_jobs = sizeof(jobs) / sizeof(jobs[0]);
        static_assert(n_jobs == sizeof(Pipelines) / sizeof(id), "every Pipelines member has a job");
        id<MTLComputePipelineState> built[n_jobs] = {};
        std::string errs[n_jobs];
        __strong id<MTLComputePipelineState>* built_p = built;
        std::string* errs_p = errs;
        dispatch_semaphore_t slots = compile_slots_;
        dispatch_apply(n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
          dispatch_semaphore_wait(slots, DISPATCH_TIME_FOREVER);
          built_p[i] = compute_pipeline(jobs[i], cv, &errs_p[i], from, ar, motion);
          dispatch_semaphore_signal(slots);
        });
        for (size_t i = 0; i < n_jobs; i++)
            if (!built[i]) {
                if (error)
                    *error = errs[i];
                return false;
            }
        // Plain assignments (ARC retains them; a pointer to member would not).
        pl.render = built[0];
        pl.wf_shade = built[1];
        pl.wf_trace_shade = built[2];
        pl.render_active = built[3];
        pl.wf_sss = built[4];
        pl.wf_shadow_shade = built[5];
        pl.wf_shadow_isect = built[6];
        pl.wf_intersect = built[7];
        pl.wf_init = built[8];
        pl.wf_args = built[9];
        pl.wf_sort_prefix = built[10];
        pl.wf_sort_scatter = built[11];
        pl.wf_accum = built[12];
        pl.adaptive_check = built[13];
        pl.adaptive_filter_x = built[14];
        pl.adaptive_filter_y = built[15];
        pl.adaptive_count = built[16];
        pl.adaptive_prefix = built[17];
        pl.adaptive_scatter = built[18];
        pl.wf_mnee = built[19];
        for (id<MTLComputePipelineState> p : {pl.wf_intersect, pl.wf_sort_scatter, pl.wf_shade, pl.wf_trace_shade,
                                              pl.wf_shadow_isect, pl.wf_shadow_shade, pl.wf_sss, pl.wf_mnee})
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
        for (uint32_t k = 0; k < num_keys && wf_sorts(); k++) {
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
        // Only what is read after the upload: the info, meshes, instances,
        // lights (fill_params) and shader bytecode (svm_generate_msl); vertex and index data are
        // read from the shared buffers.
        scene_ = PackedScene{};
        static_cast<PackedSceneInfo&>(scene_) = ps;
        scene_.meshes = ps.meshes;
        scene_.instances = ps.instances;
        scene_.svm = ps.svm;
        scene_.lights = ps.lights; // fill_params counts them
        scene_.lamps = ps.lamps;
        scene_.motion = ps.motion; // the motion instance structure's keys
        scene_.inst_motion = ps.inst_motion;
        scene_.mesh_motion = ps.mesh_motion; // deforming meshes' motion triangle structures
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
        if (&ps.name == (const void*)&ps.motion_verts) \
            motion_verts_ = b;                    \
        if (&ps.name == (const void*)&ps.lut)     \
            lut_scene_ = b;                       \
    }
        K_SCENE_ARRAYS(K_UPLOAD)
#undef K_UPLOAD
        if (std::getenv("PARHELION_MEM")) {
            std::vector<std::pair<size_t, const char*>> sizes;
#define K_SIZE(T, name) sizes.push_back({ps.name.size() * sizeof(ps.name[0]), #name});
            K_SCENE_ARRAYS(K_SIZE)
#undef K_SIZE
            std::sort(sizes.rbegin(), sizes.rend());
            size_t total = 0;
            for (auto& [b, n] : sizes)
                total += b;
            std::fprintf(stderr, "mem: scene arrays %.0f MB:", total / 1e6);
            for (size_t i = 0; i < std::min<size_t>(10, sizes.size()); i++)
                std::fprintf(stderr, " %s %.0f", sizes[i].second, sizes[i].first / 1e6);
            std::fprintf(stderr, "\n");
        }
        table.push_back(0); // KernelScene::mesh_as, set once the structures are built
        table.push_back(film_passes_ ? film_passes_.gpuAddress : 0); // KernelScene::film (update_film_pointer)
        film_table_index_ = table.size() - 1;
        static_assert(sizeof(kernel::KernelScene) == sizeof(uint64_t) * (2 + 0
#define K_COUNT(T, name) +1
            K_SCENE_ARRAYS(K_COUNT)
#undef K_COUNT
        ), "KernelScene must be one pointer per array plus the CPU BVH (MSL: mesh_as) and film pointers");
        scene_table_ = upload(table);
        if (lut_scene_.length >= K_LUT_SIZE * sizeof(float))
            write_filter_table(settings_, (float*)lut_scene_.contents);
        scene_features_ = ps.features;
        cam_steps_ = !ps.cam_motion.empty();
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
        static_cast<uint64_t*>(scene_table_.contents)[table.size() - 2] = ids_buf.gpuAddress;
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
        std::string source = std::string(kernel_source(wanted_features_)) + svm_generate_msl(scene_, &st);
        if (std::getenv("PARHELION_SVM_GEN_FAIL")) // tests the fall back to the interpreter
            source += "\n#error PARHELION_SVM_GEN_FAIL\n";
        if (const char* dump = std::getenv("PARHELION_SVM_GEN_DUMP")) {
            if (FILE* f = std::fopen(dump, "w")) {
                std::fputs(source.c_str() + std::strlen(kernel_source(wanted_features_)), f);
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
        const bool motion = (feat2() & K_FEAT2_MOTION) != 0u;
        wanted_features_ = generic_ ? kFeatAll | (motion ? FeatKey(K_FEAT2_MOTION) << 32 : 0u)
                                    : (scene_features_ | (settings_.passes != 0 ? K_FEAT_PASSES : 0u) | caustics_features(settings_)) |
                                          (FeatKey(feat2()) << 32);
        if (motion) {
            // No generic kernels to start on (they are built without
            // motion): this set's interpreter kernels, built now.
            std::string perr;
            const Pipelines* pl = ensure_motion_library(&perr) ? pipelines(wanted_features_, &perr) : nullptr;
            if (!pl)
                throw std::runtime_error(perr);
            select_pipelines(wanted_features_, pl);
        }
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
        const uint32_t* idx = host_indices() + size_t(km.first_triangle) * 3;
        if (km.flags & K_MESH_CURVES) {
            nv = curve_control_points(km);
            h ^= uint64_t(km.flags) << 48; // shape and basis
            // Segment indices are absolute; hash them relative to the mesh.
            for (size_t i = 0; i < km.num_triangles; i++) {
                uint32_t rel[3] = {idx[i * 3] - km.first_vertex, 0, idx[i * 3 + 2]};
                add(rel, sizeof(rel));
            }
        } else {
            if (km.flags & K_MESH_POINTS)
                h ^= uint64_t(km.flags) << 48; // boxes, not triangles
            for (size_t i = 0; i < size_t(km.num_triangles) * 3; i++)
                nv = std::max(nv, idx[i] + 1);
            add(idx, size_t(km.num_triangles) * 3 * sizeof(uint32_t));
        }
        add(host_positions() + km.first_vertex, size_t(nv) * sizeof(kernel::float4));
        return h ^ (uint64_t(nv) << 32);
    }

    // Control points of a K_MESH_CURVES mesh: up to its last segment's
    // repeated end key (scene/pack.cpp pack_curves).
    uint32_t curve_control_points(const kernel::KMesh& km) const
    {
        if (km.num_triangles == 0)
            return 0;
        uint32_t last_k0 = host_indices()[(size_t(km.first_triangle) + km.num_triangles - 1) * 3];
        return last_k0 + 3 - km.first_vertex;
    }

    // Curve segments for Metal: Catmull-Rom (or linear) control points in
    // the positions buffer with w as the radius, one index per segment to
    // its first control point. The index buffer lives until the build.
    // A deforming curves mesh (K_MESH_MOTION) gets Cycles' motion curve
    // geometry (bvh.mm build_BLAS_hair): one control point and radius
    // keyframe per motion step, from motion_verts (scene/pack.cpp).
    MTLAccelerationStructureGeometryDescriptor* curve_geometry(const kernel::KMesh& km, size_t mesh_index,
                                                               NSMutableArray* keep)
    {
        bool linear = (km.flags & K_MESH_CURVE_LINEAR) != 0u;
        std::vector<uint32_t> seg(km.num_triangles);
        for (uint32_t s = 0; s < km.num_triangles; s++)
            seg[s] = host_indices()[(size_t(km.first_triangle) + s) * 3] - km.first_vertex - (linear ? 0u : 1u);
        id<MTLBuffer> ib = [device_ newBufferWithBytes:seg.data()
                                                length:seg.size() * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
        [keep addObject:ib];
        bool ribbon = (km.flags & K_MESH_CURVE_RIBBON) != 0u;
        if ((km.flags & K_MESH_MOTION) != 0u && !scene_.mesh_motion.empty()) {
            const uint32_t first = scene_.mesh_motion[mesh_index * 4], steps = scene_.mesh_motion[mesh_index * 4 + 1],
                           nk = scene_.mesh_motion[mesh_index * 4 + 2];
            NSMutableArray<MTLMotionKeyframeData*>* cps = [NSMutableArray array];
            NSMutableArray<MTLMotionKeyframeData*>* radii = [NSMutableArray array];
            for (uint32_t st = 0; st < steps; st++) {
                const size_t off = (size_t(first) + size_t(st) * nk) * sizeof(kernel::float4);
                MTLMotionKeyframeData* k = [MTLMotionKeyframeData data];
                k.buffer = motion_verts_;
                k.offset = off;
                [cps addObject:k];
                k = [MTLMotionKeyframeData data];
                k.buffer = motion_verts_;
                k.offset = off + 3 * sizeof(float);
                [radii addObject:k];
            }
            MTLAccelerationStructureMotionCurveGeometryDescriptor* g =
                [MTLAccelerationStructureMotionCurveGeometryDescriptor descriptor];
            g.controlPointBuffers = cps;
            g.controlPointCount = curve_control_points(km); // per step
            g.controlPointStride = sizeof(kernel::float4);
            g.controlPointFormat = MTLAttributeFormatFloat3;
            g.radiusBuffers = radii;
            g.radiusStride = sizeof(kernel::float4);
            g.radiusFormat = MTLAttributeFormatFloat;
            g.indexBuffer = ib;
            g.indexType = MTLIndexTypeUInt32;
            g.segmentCount = km.num_triangles;
            g.segmentControlPointCount = linear ? 2 : 4;
            g.curveBasis = linear ? MTLCurveBasisLinear : MTLCurveBasisCatmullRom;
            g.curveType = ribbon ? MTLCurveTypeFlat : MTLCurveTypeRound;
            g.curveEndCaps = linear ? MTLCurveEndCapsSphere : MTLCurveEndCapsDisk;
            g.opaque = YES;
            return g;
        }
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
        g.curveType = ribbon ? MTLCurveTypeFlat : MTLCurveTypeRound;
        // As Cycles (device/metal/bvh.mm): spheres on linear curves, disks on
        // Catmull-Rom ones (whose cap hits the kernel then passes).
        g.curveEndCaps = linear ? MTLCurveEndCapsSphere : MTLCurveEndCapsDisk;
        g.opaque = YES;
        return g;
    }

    // A point cloud (K_MESH_POINTS): one bounding box per point (Cycles'
    // bvh.mm build_BLAS_pointcloud), its sphere tested by the kernel
    // (kernel/intersect_metal.h point_query). The box buffer lives until the
    // build. A deforming cloud (mesh m with K_MESH_MOTION) gets one box per
    // point and motion step, as a motion bounding-box geometry (Cycles'
    // build_BLAS_pointcloud with motion steps); k_isect_point tests the
    // sphere at the ray's time.
    MTLAccelerationStructureGeometryDescriptor* point_geometry(const kernel::KMesh& km, size_t m, bool deforming,
                                                               NSMutableArray* keep)
    {
        const uint32_t steps = deforming ? scene_.mesh_motion[m * 4 + 1] : 1u;
        const uint32_t first = deforming ? scene_.mesh_motion[m * 4] : 0u;
        const uint32_t nv = deforming ? scene_.mesh_motion[m * 4 + 2] : 0u;
        const size_t n = km.num_triangles;
        id<MTLBuffer> bb = [device_ newBufferWithLength:size_t(steps) * n * sizeof(MTLAxisAlignedBoundingBox)
                                                options:MTLResourceStorageModeShared];
        auto* box = static_cast<MTLAxisAlignedBoundingBox*>([bb contents]);
        const auto* mv = deforming ? static_cast<const kernel::float4*>(motion_verts_.contents) : nullptr;
        for (uint32_t s = 0; s < steps; s++)
            for (uint32_t i = 0; i < n; i++) {
                uint32_t pi = host_indices()[(size_t(km.first_triangle) + i) * 3];
                kernel::float4 c = deforming ? mv[size_t(first) + size_t(s) * nv + pi] : host_positions()[km.first_vertex + pi];
                box[s * n + i].min = MTLPackedFloat3Make(c.x - c.w, c.y - c.w, c.z - c.w);
                box[s * n + i].max = MTLPackedFloat3Make(c.x + c.w, c.y + c.w, c.z + c.w);
            }
        [keep addObject:bb];
        if (deforming) {
            NSMutableArray<MTLMotionKeyframeData*>* keys = [NSMutableArray array];
            for (uint32_t s = 0; s < steps; s++) {
                MTLMotionKeyframeData* k = [MTLMotionKeyframeData data];
                k.buffer = bb;
                k.offset = size_t(s) * n * sizeof(MTLAxisAlignedBoundingBox);
                [keys addObject:k];
            }
            MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor* g =
                [MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor descriptor];
            g.boundingBoxBuffers = keys;
            g.boundingBoxCount = n;
            g.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
            g.allowDuplicateIntersectionFunctionInvocation = NO;
            g.opaque = YES;
            return g;
        }
        MTLAccelerationStructureBoundingBoxGeometryDescriptor* g =
            [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
        g.boundingBoxBuffer = bb;
        g.boundingBoxBufferOffset = 0;
        g.boundingBoxCount = km.num_triangles;
        g.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
        // As Cycles: one any-hit call per box, opaque.
        g.allowDuplicateIntersectionFunctionInvocation = NO;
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
            // A deforming mesh's motion steps change with every export: built anew.
            const bool deforming = (km.flags & K_MESH_MOTION) != 0u && !scene_.mesh_motion.empty();
            if (keep_meshes_ && !deforming) {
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
            if (km.flags & (K_MESH_CURVES | K_MESH_POINTS)) {
                MTLPrimitiveAccelerationStructureDescriptor* pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                pd.geometryDescriptors = @[ (km.flags & K_MESH_POINTS) ? point_geometry(km, m, deforming, curve_index_buffers)
                                                                        : curve_geometry(km, m, curve_index_buffers) ];
                if (deforming) {
                    pd.motionStartTime = 0.0f;
                    pd.motionEndTime = 1.0f;
                    pd.motionStartBorderMode = MTLMotionBorderModeClamp;
                    pd.motionEndBorderMode = MTLMotionBorderModeClamp;
                    pd.motionKeyframeCount = scene_.mesh_motion[m * 4 + 1];
                }
                MTLAccelerationStructureSizes sz = [device_ accelerationStructureSizesWithDescriptor:pd];
                scratch_offset.push_back(scratch_size);
                scratch_size += (sz.buildScratchBufferSize + 255) & ~size_t(255);
                [descs addObject:pd];
                [built addObject:[device_ newAccelerationStructureWithSize:sz.accelerationStructureSize]];
                info_.accel_bytes_uncompacted += sz.accelerationStructureSize;
                continue;
            }
            if (deforming) {
                // Cycles' bvh.mm: a motion triangle structure, one vertex
                // buffer per motion step, times 0 to 1, clamped.
                const uint32_t first = scene_.mesh_motion[m * 4], steps = scene_.mesh_motion[m * 4 + 1],
                               nv = scene_.mesh_motion[m * 4 + 2];
                NSMutableArray<MTLMotionKeyframeData*>* keys = [NSMutableArray array];
                for (uint32_t s = 0; s < steps; s++) {
                    MTLMotionKeyframeData* k = [MTLMotionKeyframeData data];
                    k.buffer = motion_verts_;
                    k.offset = (size_t(first) + size_t(s) * nv) * sizeof(kernel::float4);
                    [keys addObject:k];
                }
                MTLAccelerationStructureMotionTriangleGeometryDescriptor* g =
                    [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
                g.vertexBuffers = keys;
                g.vertexStride = sizeof(kernel::float4);
                g.vertexFormat = MTLAttributeFormatFloat3;
                g.indexBuffer = indices_;
                g.indexBufferOffset = size_t(km.first_triangle) * 3 * sizeof(uint32_t);
                g.indexType = MTLIndexTypeUInt32;
                g.triangleCount = km.num_triangles;
                g.opaque = YES;
                MTLPrimitiveAccelerationStructureDescriptor* pd = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                pd.geometryDescriptors = @[ g ];
                pd.motionStartTime = 0.0f;
                pd.motionEndTime = 1.0f;
                pd.motionStartBorderMode = MTLMotionBorderModeClamp;
                pd.motionEndBorderMode = MTLMotionBorderModeClamp;
                pd.motionKeyframeCount = steps;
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
            if (keep_meshes_ && hashes[fresh[i]] != 0)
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
        MTLInstanceAccelerationStructureDescriptor* idesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        idesc.instancedAccelerationStructures = mesh_as_;
        idesc.instanceCount = scene_.num_geometry_instances;
        if (!scene_.motion.empty()) {
            // Cycles' motion TLAS (device/metal/bvh.mm, use_pcmi): motion
            // instances over shutter times 0 to 1, each key a component
            // transform from its decomposition (decomposed_to_component_
            // transform); still instances get one key.
            std::vector<MTLAccelerationStructureMotionInstanceDescriptor> inst(scene_.num_geometry_instances);
            std::vector<MTLComponentTransform> keys;
            for (size_t i = 0; i < scene_.num_geometry_instances; i++) {
                const kernel::KInstance& ki = scene_.instances[i];
                MTLAccelerationStructureMotionInstanceDescriptor& d = inst[i];
                std::memset(&d, 0, sizeof(d));
                d.options = MTLAccelerationStructureInstanceOptionOpaque |
                            MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                d.mask = kernel::instance_mask(scene_.meshes[ki.mesh].flags, ki.pad2);
                d.intersectionFunctionTableOffset = 0;
                d.accelerationStructureIndex = as_index[ki.mesh];
                d.motionStartTime = 0.0f;
                d.motionEndTime = 1.0f;
                d.motionStartBorderMode = MTLMotionBorderModeVanish;
                d.motionEndBorderMode = MTLMotionBorderModeVanish;
                d.motionTransformsStartIndex = uint32_t(keys.size());
                const uint32_t first = scene_.inst_motion[i * 2], n = scene_.inst_motion[i * 2 + 1];
                {
                    d.motionTransformsCount = n; // a still instance: one key (scene/pack.cpp)
                    for (uint32_t k = 0; k < n; k++) {
                        const kernel::float4* dk = &scene_.motion[size_t(first + k) * 4];
                        MTLComponentTransform t{};
                        t.scale = MTLPackedFloat3Make(dk[1].w, dk[2].w, dk[3].w);
                        t.shear = MTLPackedFloat3Make(dk[2].x, dk[2].y, dk[3].x);
                        t.pivot = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
                        t.rotation = MTLPackedFloatQuaternionMake(dk[0].x, dk[0].y, dk[0].z, dk[0].w);
                        t.translation = MTLPackedFloat3Make(dk[1].x, dk[1].y, dk[1].z);
                        keys.push_back(t);
                    }
                }
            }
            id<MTLBuffer> inst_buf = upload(inst);
            idesc.instanceDescriptorBuffer = inst_buf;
            idesc.instanceDescriptorStride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
            idesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
            idesc.motionTransformBuffer = upload(keys);
            idesc.motionTransformCount = keys.size();
            idesc.motionTransformStride = sizeof(MTLComponentTransform);
            idesc.motionTransformType = MTLTransformTypeComponent;
        } else {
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
            d.mask = kernel::instance_mask(mf, ki.pad2);
            d.intersectionFunctionTableOffset = 0;
            d.accelerationStructureIndex = as_index[ki.mesh];
        }
        id<MTLBuffer> inst_buf = upload(inst);
        idesc.instanceDescriptorBuffer = inst_buf;
        idesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
        }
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
        const PassLayout layout = pass_layout(s);
        size_t pass_bytes = s.passes != 0 || has_extended_passes(s) ? bytes * layout.stride : 16;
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
        update_film_pointer();
        bool features_changed = (s.passes != 0) != (settings_.passes != 0) ||
                                caustics_features(s) != caustics_features(settings_) ||
                                settings_features2(s) != settings_features2(settings_);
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
        // Split: the megakernel and the active list run all their samples in
        // each band, so a batch goes one sample at a time (the wavefront
        // already does, encode_wavefront).
        if (splits_ > 1 && num_samples > 1 && !use_wavefront()) {
            for (uint32_t i = 0; i < num_samples; i++)
                render(cam, 1);
            return;
        }
        GpuCapture capture(device_, capture_done_);
        adopt_pipelines();
        kernel::KernelParams kp{};
        kp.cam = cam;
        kp.width = settings_.width;
        kp.height = settings_.height;
        kp.sample_offset = settings_.sample_subset_offset + samples_;
        kp.num_samples = num_samples;
        kp.max_bounces = settings_.max_bounces;
        kp.max_transparent_bounces = settings_.max_transparent_bounces;
        kp.max_volume_bounces = settings_.max_volume_bounces;
        kp.seed = settings_.seed;
        kp.passes = settings_.passes;
        if ((kp.passes & K_PASS_DENOISE) != 0u)
            kp.passes |= (settings_.denoise_follow_reflections ? 0u : K_PASS_DN_NO_FOLLOW) |
                         (settings_.denoise_roughness_weighting ? 0u : K_PASS_DN_NO_ROUGH_WEIGHT);
        fill_pass_params(settings_, kp);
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

        max_cb_ms_.store(0.0);
        cb_ = [queue_ commandBuffer];
        open_encoder(kp);
        if (use_wavefront())
            encode_wavefront(kp, num_samples, list_pixels);
        else if (list_pixels > 0) {
            // Bands of the active list, each its own command buffer (set_dispatch_splits).
            uint32_t band = (list_pixels + splits_ - 1) / splits_;
            for (uint32_t s = 0; s < list_pixels; s += band) {
                if (s > 0)
                    next_command_buffer(kp);
                kp.dispatch_offset = s;
                [enc_ setBytes:&kp length:sizeof(kp) atIndex:0];
                set_pso(enc_, pipes_->render_active);
                [enc_ dispatchThreads:MTLSizeMake(std::min(band, list_pixels - s), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(pipes_->render_active.threadExecutionWidth, 1, 1)];
            }
        } else {
            NSUInteger w = render_pso_.threadExecutionWidth;
            NSUInteger h = std::max<NSUInteger>(1, render_pso_.maxTotalThreadsPerThreadgroup / w / 4);
            uint32_t rows = (kp.height + splits_ - 1) / splits_;
            for (uint32_t y = 0; y < kp.height; y += rows) {
                if (y > 0)
                    next_command_buffer(kp);
                kp.dispatch_offset = y;
                [enc_ setBytes:&kp length:sizeof(kp) atIndex:0];
                set_pso(enc_, render_pso_);
                [enc_ dispatchThreads:MTLSizeMake(kp.width, std::min(rows, kp.height - y), 1)
                    threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
            }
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
        float threshold = adaptive_kernel_threshold(settings_);
        [e setBytes:&threshold length:sizeof(threshold) atIndex:12];
        auto run = [&](id<MTLComputePipelineState> p, uint32_t threads, uint32_t group) {
            set_pso(e, p);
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

    // Shade sorted by material class (PARHELION_WF_SORT). Not for shadow caustics either
    // (18-Dec-26, terrarium 480x360 128 spp: 16.8 s sorted with per-class kernels, 14.4 s not).
    bool wf_sorts() const { return wf_sort_; }

    bool use_wavefront() const
    {
        using I = RenderSettings::Integrator;
        // Wavefront unless the megakernel is asked for, as Cycles runs on
        // Metal (it has no megakernel). Measured 13-Dec-26 (M4 Pro, 1024 spp,
        // Msamples/s, megakernel vs wavefront): cornell 58 vs 105,
        // hdri_spheres 179 vs 241, lights 46 vs 66, dense 21 vs 50; at 1 to
        // 16 spp wavefront is ahead or level too. Before, auto picked the
        // megakernel for one material class without subsurface.
        // Shadow catchers split paths in the single render kernel only (render_sample), which
        // also has light/shadow linking and Fast GI (its extra shadow rays per vertex).
        // The camera's motion steps past three: path_init reads them in render_sample only.
        // So do the extended passes (written from anywhere in the path: kernel/passes.h).
        return pipes_ && settings_.integrator != I::Megakernel && (settings_.passes & K_PASS_CATCHER) == 0u &&
               (feat2() & (K_FEAT2_LINKING | K_FEAT2_FAST_GI | K_FEAT2_PASSES | K_FEAT2_BAKE)) == 0u && !cam_steps_;
    }

    // Starts a compute encoder on cb_ with kp, the scene, the film, the
    // acceleration structure and (if allocated) the wavefront state bound.
    // Ends the current command buffer (committed now, so the GPU can run
    // other processes' work after it) and opens the next.
    // As Cycles' Metal queue (device/metal/queue.mm synchronize, called
    // after every kernel step): commit and wait, so nothing of ours waits
    // queued on the GPU and macOS's drawing gets it between our command
    // buffers. Costs San Miguel 12% in the Retina viewport, 6% in final
    // renders, against keeping one buffer queued.
    void next_command_buffer(const kernel::KernelParams& kp)
    {
        [enc_ endEncoding];
        enc_ = nil;
        profile_commit(cb_);
        [cb_ waitUntilCompleted];
        cb_ = nil;
        if (abort_check_ && abort_check_())
            throw RenderAborted{};
        cb_ = [queue_ commandBuffer];
        open_encoder(kp);
    }

    // The scene's index and vertex arrays, in their shared Metal buffers.
    const uint32_t* host_indices() const { return static_cast<const uint32_t*>(indices_.contents); }
    const kernel::float4* host_positions() const { return static_cast<const kernel::float4*>(positions_.contents); }

    void set_abort_check(std::function<bool()> f) override { abort_check_ = std::move(f); }

    void set_dispatch_splits(uint32_t n) override { splits_ = std::clamp<uint32_t>(n, 1u, 256u); }
    double last_max_command_buffer_ms() const override { return max_cb_ms_.load(); }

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
        // KernelScene::film: the extended passes write through the table's pointer, which keeps
        // nothing resident (a kernel specialised without the fixed passes drops buffer 8).
        [enc_ useResource:film_passes_ usage:MTLResourceUsageRead | MTLResourceUsageWrite];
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
        cb_.label = [NSString stringWithUTF8String:name]; // the stage, in GPU traces
        stage_ = name;
        open_encoder(kp);
    }

    void profile_commit(id<MTLCommandBuffer> cb)
    {
        watch(cb);
        std::atomic<double>* longest = &max_cb_ms_;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
          double ms = (done.GPUEndTime - done.GPUStartTime) * 1000.0;
          for (double cur = longest->load(); ms > cur && !longest->compare_exchange_weak(cur, ms);)
              ;
        }];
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
    uint32_t feat2() const { return scene_.features2 | settings_features2(settings_); }

    bool wf_needs_ctx() const
    {
        return ((feat2() | uint32_t(pipes_feature_set_ >> 32)) & K_FEAT2_CTX) != 0u;
    }

    // The lamp array (K_FEAT2_LIGHTS), likewise.
    bool wf_needs_lamp() const
    {
        return ((feat2() | uint32_t(pipes_feature_set_ >> 32)) & K_FEAT2_LIGHTS) != 0u;
    }

    // The self arrays (K_FEAT2_HAIR; with K_FEAT2_MOTION they hold the ray's time), likewise.
    bool wf_needs_self() const
    {
        return ((feat2() | uint32_t(pipes_feature_set_ >> 32)) & K_FEAT2_SELF) != 0u;
    }

    // Allocates path state for `pool` paths (kernel/wavefront.h); keeps the
    // buffers if they are already large enough.
    void ensure_wavefront(size_t pool, bool shadow)
    {
        bool sss = (scene_.features & K_FEAT_SSS) != 0u;
        bool ctx = wf_needs_ctx();
        bool lamp = wf_needs_lamp();
        bool ray_self = wf_needs_self();
        bool mnee = wf_needs_mnee();
        if (wf_pool_ >= pool && (wf_sss_ || !sss) && (wf_ctx_ || !ctx) && (wf_lamp_ || !lamp) && (wf_self_ || !ray_self) &&
            (wf_shadow_ || !shadow) && (wf_mnee_ || !mnee))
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
        // K_FEAT2_LIGHTS only; then self and sh_self, 16 bytes each, for
        // K_FEAT2_HAIR or K_FEAT2_MOTION only. Then, for transparent shadows
        // only (alpha or media): sh_hit (kWfShHits x 16 bytes), sh_hit_prim
        // (kWfShHits x 4), sh_t (16), queue_sh_shade and queue_sh_cont (4).
        const size_t sss_sizes[] = {16, 16, 16, 4, 4, 16, 16, 16, 16, 4, 16, 16, kWfShHits * 16, kWfShHits * 4, 16, 4, 4};
        for (int k = 0; k < 17; k++) {
            size_t n = k < 3 || (k < 8 && sss) || (k == 8 && ctx) || (k == 9 && lamp) || (k >= 10 && k < 12 && ray_self) ||
                               (k >= 12 && shadow)
                           ? pool * sss_sizes[k] : 16;
            id<MTLBuffer> b = [device_ newBufferWithLength:n options:MTLResourceStorageModePrivate];
            [wf_buffers_ addObject:b];
            table.push_back(b.gpuAddress);
        }
        // mn0..mn4, 16 bytes each, and queue_mnee, 4, for shadow caustics only (k_wf_mnee).
        for (int k = 0; k < 6; k++) {
            id<MTLBuffer> b = [device_ newBufferWithLength:mnee ? pool * (k < 5 ? 16 : 4) : 16
                                                   options:MTLResourceStorageModePrivate];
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
        wf_self_ = ray_self;
        wf_shadow_ = shadow;
        wf_mnee_ = mnee;
    }

    // The walks ahead of shading (k_wf_mnee) and their state: scenes with shadow caustics.
    bool wf_needs_mnee() const { return (feat2() & K_FEAT2_MNEE) != 0u; }

    // Wavefront passes for num_samples samples per pixel (kernel/wavefront.h)
    // into enc_.
    // `list_pixels` > 0: render only the adaptive active list (that many
    // pixels) instead of the whole image.
    void encode_wavefront(kernel::KernelParams kp, uint32_t num_samples, uint32_t list_pixels = 0)
    {
        // Several samples per pass if the image fits the pool, otherwise
        // one sample per pass over pixel ranges.
        const uint32_t image_pixels = list_pixels > 0 ? list_pixels : kp.width * kp.height;
        // set_dispatch_splits: a command buffer per bounce iteration, over
        // ranges of image / splits pixels but no fewer than kWfMinSplitRange
        // (smaller ranges leave the GPU idle: 140 ranges per sample made San
        // Miguel's viewport sample 1.9x slower).
        const uint32_t split_range =
            splits_ > 1 ? std::max<uint32_t>(kWfMinSplitRange, (image_pixels + splits_ - 1) / splits_) : image_pixels;
        const uint32_t range = uint32_t(std::min<size_t>({size_t(image_pixels), wf_pool_target_, size_t(split_range)}));
        const uint32_t per_pass =
            splits_ > 1 ? 1u : uint32_t(std::clamp<size_t>(wf_pool_target_ / range, 1, num_samples));
        const bool sss = (scene_.features & K_FEAT_SSS) != 0u;
        const bool ctx = wf_needs_ctx();
        const bool lamp = wf_needs_lamp();
        const bool ray_self = wf_needs_self();
        const bool mnee = wf_needs_mnee();
        const bool shadow = kp.has_alpha != 0u || kp.has_volumes != 0u; // transparent shadows
        if (wf_pool_ < size_t(range) * per_pass || (sss && !wf_sss_) || (ctx && !wf_ctx_) || (lamp && !wf_lamp_) ||
            (ray_self && !wf_self_) || (shadow && !wf_shadow_) || (mnee && !wf_mnee_)) {
            [enc_ endEncoding]; // ensure_wavefront may wait for the GPU
            enc_ = nil;
            ensure_wavefront(size_t(range) * per_pass, shadow);
            open_encoder(kp);
        }
        // Volume boundaries take a wavefront step each: up to two per volume object on each bounce's
        // segment (more only with concave boundaries), within K_VOL_MAX_BOUNDS.
        const uint32_t vol_steps =
            kp.has_volumes ? std::min<uint32_t>(K_VOL_MAX_BOUNDS, std::max<uint32_t>(16u, uint32_t(scene_.volume_bounds.size()) *
                                                                                          (kp.max_bounces + 1u)))
                           : 0u;
        const uint32_t iterations = kp.max_bounces + kp.max_transparent_bounces + 3 + vol_steps;
        const NSUInteger args_shadow = sizeof(MTLDispatchThreadgroupsIndirectArguments);
        const MTLSize tg = MTLSizeMake(kWfThreads, 1, 1);
        const MTLSize one = MTLSizeMake(1, 1, 1);

        WavefrontParams wp{range, 0, 0, 0, 0, 0, 0, 0, list_pixels > 0 ? 1u : 0u, 0};
        wp.num_keys = std::min(scene_.num_shade_classes + 1, kWfMaxKeys);
        wp.sort = wf_sorts() && scene_.num_shade_classes > 1 ? 1u : 0u;
        // Shadow rounds: enough for a ray's every hit (its transparent budget,
        // the media's boundaries, the hit that ends it), kWfShHits a round, at
        // most kWfShMaxRounds (the last round finishes the rest in place).
        // Without transparent shadows, round 0's search ends every ray.
        {
            const uint32_t hits = kp.max_transparent_bounces +
                                  (kp.has_volumes ? std::min<uint32_t>(K_VOL_MAX_BOUNDS, uint32_t(scene_.volume_bounds.size()) + 16u) : 0u) + 2u;
            wp.shadow_rounds = shadow ? std::min((hits + kWfShHits - 1u) / kWfShHits, kWfShMaxRounds) : 1u;
        }
        auto params = [&](uint32_t which) {
            [enc_ setBytes:&kp length:sizeof(kp) atIndex:0];
            [enc_ setBytes:&wp length:sizeof(wp) atIndex:5];
            [enc_ setBytes:&which length:sizeof(which) atIndex:6];
        };
        auto args = [&](uint32_t which, NSUInteger offset) {
            params(which);
            [enc_ setBuffer:wf_args_ offset:offset atIndex:7];
            set_pso(enc_, pipes_->wf_args);
            [enc_ dispatchThreads:one threadsPerThreadgroup:one];
        };
        auto queued = [&](const char* name, id<MTLComputePipelineState> pso, NSUInteger offset) {
            stage(name, kp);
            params(0);
            set_pso(enc_, pso);
            [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:offset threadsPerThreadgroup:tg];
        };

        for (uint32_t done = 0; done < num_samples; done += per_pass)
          for (uint32_t first = 0; first < image_pixels; first += range) {
            if (splits_ > 1 && (done > 0 || first > 0))
                next_command_buffer(kp);
            wp.pixel_offset = first;
            wp.num_pixels = std::min(range, image_pixels - first);
            wp.samples = std::min(per_pass, num_samples - done);
            wp.pool = wp.num_pixels * wp.samples;
            wp.in_queue = 0;
            kp.sample_offset = settings_.sample_subset_offset + samples_ + done;
            stage("init", kp);
            params(0);
            set_pso(enc_, pipes_->wf_init);
            [enc_ dispatchThreads:MTLSizeMake(kWfMaxKeys, 1, 1) threadsPerThreadgroup:MTLSizeMake(kWfMaxKeys, 1, 1)];

            for (uint32_t it = 0; it < iterations; it++) {
                if (splits_ > 1 && it > 0)
                    next_command_buffer(kp);
                wp.in_queue = it & 1u;
                wp.first = it == 0 ? 1u : 0u;
                stage("args", kp);
                args(wp.in_queue, 0); // K_WF_COUNT_A / _B
                if (wf_fused_ && !wp.sort)
                    queued("trace+shade", pipes_->wf_trace_shade, 0); // walks inline there
                else {
                    queued("intersect", pipes_->wf_intersect, 0);
                    if (mnee) { // K_WF_COUNT_MNEE, in the shadow rounds' args slot (free until then)
                        stage("args", kp);
                        args(7u, args_shadow);
                        queued("mnee", pipes_->wf_mnee, args_shadow);
                    }
                }
                if (wp.sort) {
                    stage("sort", kp);
                    params(0);
                    [enc_ setBuffer:wf_args_ offset:0 atIndex:7];
                    set_pso(enc_, pipes_->wf_sort_prefix);
                    [enc_ dispatchThreads:one threadsPerThreadgroup:one];
                    set_pso(enc_, pipes_->wf_sort_scatter);
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:0 threadsPerThreadgroup:tg];
                    stage("shade", kp);
                    for (uint32_t k = 0; k < wp.num_keys; k++) {
                        params(k);
                        set_pso(enc_, wf_shade_by_key_[k]);
                        [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_
                                                indirectBufferOffset:(kWfArgsKey0 + k) * args_shadow
                                               threadsPerThreadgroup:tg];
                    }
                } else if (!wf_fused_) {
                    if (splits_ > 1)
                        next_command_buffer(kp);
                    queued("shade", pipes_->wf_shade, 0);
                }
                if (splits_ > 1)
                    next_command_buffer(kp);
                stage("args", kp);
                // Shadow rounds (K_WF_COUNT_SHADOW, then _SH_CONT; each search
                // feeds _SH_SHADE).
                for (uint32_t r = 0; r < wp.shadow_rounds; r++) {
                    stage("args", kp);
                    args(r == 0 ? 2u : 6u, args_shadow); // K_WF_COUNT_SHADOW / K_WF_COUNT_SH_CONT
                    stage("shadow", kp);
                    params(r);
                    set_pso(enc_, pipes_->wf_shadow_isect);
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:args_shadow
                                           threadsPerThreadgroup:tg];
                    if (!shadow)
                        break;
                    stage("args", kp);
                    args(5u, args_shadow); // K_WF_COUNT_SH_SHADE
                    stage("shadow shade", kp);
                    params(r);
                    set_pso(enc_, pipes_->wf_shadow_shade);
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:args_shadow
                                           threadsPerThreadgroup:tg];
                }
                // Subsurface rounds (K_WF_COUNT_SSS_A / _B alternate), after
                // the shadow rays that add to the walking paths' radiance.
                for (uint32_t r = 0; sss && r < kWfSssRounds; r++) {
                    stage("args", kp);
                    args(r & 1u ? 4u : 3u, args_shadow);
                    stage("sss", kp);
                    params(r);
                    set_pso(enc_, pipes_->wf_sss);
                    [enc_ dispatchThreadgroupsWithIndirectBuffer:wf_args_ indirectBufferOffset:args_shadow
                                           threadsPerThreadgroup:tg];
                }
            }
            stage("accum", kp);
            params(0);
            set_pso(enc_, pipes_->wf_accum);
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

    // The film's fixed slots as K_PASS_SLOTS per pixel (the film has stride slots).
    void copy_fixed_slots(std::vector<kernel::float4>& out)
    {
        const uint32_t stride = pass_layout(settings_).stride;
        const size_t n_pix = size_t(settings_.width) * settings_.height;
        out.resize(n_pix * K_PASS_SLOTS);
        const kernel::float4* f = static_cast<const kernel::float4*>(film_passes_.contents);
        if (stride == K_PASS_SLOTS) {
            std::memcpy(out.data(), f, out.size() * sizeof(kernel::float4));
            return;
        }
        for (size_t i = 0; i < n_pix; i++)
            std::memcpy(&out[i * K_PASS_SLOTS], f + i * stride, K_PASS_SLOTS * sizeof(kernel::float4));
    }

    bool read_passes(std::vector<kernel::float4>& out) override
    {
        out.clear();
        if (settings_.passes == 0)
            return false;
        finish();
        copy_fixed_slots(out);
        if ((settings_.passes & K_PASS_CATCHER) != 0u) {
            std::vector<kernel::float4> a;
            read_raw_accum(a);
            compose_shadow_catcher(settings_, a, out);
        }
        return true;
    }

    bool read_film(std::vector<kernel::float4>& out, uint32_t& stride) override
    {
        out.clear();
        if (settings_.passes == 0 && !has_extended_passes(settings_))
            return false;
        finish();
        stride = pass_layout(settings_).stride;
        const size_t n_pix = size_t(settings_.width) * settings_.height;
        out.resize(n_pix * stride);
        std::memcpy(out.data(), film_passes_.contents, out.size() * sizeof(kernel::float4));
        if ((settings_.passes & K_PASS_CATCHER) != 0u) {
            std::vector<kernel::float4> fixed, a;
            copy_fixed_slots(fixed);
            read_raw_accum(a);
            compose_shadow_catcher(settings_, a, fixed);
            for (size_t i = 0; i < n_pix; i++)
                std::memcpy(&out[i * stride], &fixed[i * K_PASS_SLOTS], K_PASS_SLOTS * sizeof(kernel::float4));
        }
        return true;
    }

    // KernelScene::film: the pass buffer's address, in the scene table's last entry.
    void update_film_pointer()
    {
        if (scene_table_ && film_passes_)
            static_cast<uint64_t*>(scene_table_.contents)[film_table_index_] = film_passes_.gpuAddress;
    }

    void read_raw_accum(std::vector<kernel::float4>& out)
    {
        finish();
        size_t n = size_t(settings_.width) * settings_.height;
        out.resize(n);
        std::memcpy(out.data(), accum_.contents, n * sizeof(kernel::float4));
    }

    void read_accum(std::vector<kernel::float4>& out) override
    {
        read_raw_accum(out);
        if ((settings_.passes & K_PASS_CATCHER) != 0u) {
            std::vector<kernel::float4> p;
            copy_fixed_slots(p);
            compose_shadow_catcher(settings_, out, p);
        }
    }

    bool write_display(void* dst, size_t capacity, float exposure) override
    {
        const uint32_t w = settings_.width, h = settings_.height;
        if (!dst || !accum_ || size_t(w) * h * 8 > capacity || (settings_.passes & K_PASS_CATCHER) != 0u)
            return false; // shadow catchers: composed on the CPU (compose_shadow_catcher)
        if (!film_convert_pso_) {
            // Its own small library: the path tracing kernels' cache stays.
            static const char* src = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct FilmConvert { uint width, height, alpha_slot, pass_slots; float exposure; };
// Cycles' film_convert half-float kernel (kernel/device/gpu/kernel.h) for the
// combined pass: rows bottom first, as Cycles' display buffer.
kernel void k_film_convert_half(uint i [[thread_position_in_grid]],
                                constant FilmConvert& p [[buffer(0)]],
                                device const float4* accum [[buffer(1)]],
                                device const float4* passes [[buffer(2)]],
                                device half4* out [[buffer(3)]])
{
    if (i >= p.width * p.height)
        return;
    const uint x = i % p.width, y = i / p.width;
    const float4 a = accum[i];
    const float n = max(a.w, 1.0f);
    float alpha = 1.0f;
    if (p.alpha_slot != 0xffffffffu)
        alpha = clamp(1.0f - passes[i * p.pass_slots + p.alpha_slot].w / n, 0.0f, 1.0f);
    const float4 px = clamp(float4(a.xyz * (p.exposure / n), alpha), float4(0.0f), float4(65504.0f));
    out[(p.height - 1u - y) * p.width + x] = half4(px);
}
)MSL";
            NSError* err = nil;
            id<MTLLibrary> lib = [device_ newLibraryWithSource:@(src) options:nil error:&err];
            id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"k_film_convert_half"] : nil;
            film_convert_pso_ = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!film_convert_pso_) {
                std::fprintf(stderr, "metal: film convert: %s\n", err ? err.localizedDescription.UTF8String : "?");
                return false;
            }
        }
        id<MTLBuffer> out = [device_ newBufferWithBytesNoCopy:dst
                                                       length:capacity
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (!out)
            return false;
        struct {
            uint32_t width, height, alpha_slot, pass_slots;
            float exposure;
        } p{w, h, (settings_.passes & K_PASS_ALPHA) ? K_PASS_SLOT_ALBEDO : 0xffffffffu, pass_layout(settings_).stride,
            exposure};
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:film_convert_pso_];
        [enc setBytes:&p length:sizeof p atIndex:0];
        [enc setBuffer:accum_ offset:0 atIndex:1];
        [enc setBuffer:film_passes_ offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        const NSUInteger n = NSUInteger(w) * h, tg = film_convert_pso_.threadExecutionWidth * 4;
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(tg, film_convert_pso_.maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc endEncoding];
        watch(cb);
        [cb commit];
        last_cb_ = cb;
        finish();
        return true;
    }

    double last_render_gpu_ms() const override { return last_gpu_ms_.load(); }

private:
    static constexpr MTLPixelFormat kDisplayFormat = MTLPixelFormatBGRA8Unorm_sRGB;
    static constexpr MTLPixelFormat kEdrFormat = MTLPixelFormatRGBA16Float;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> lib_ = nil;
    id<MTLLibrary> lib_motion_ = nil; // ensure_motion_library
    uint64_t motion_hash_ = 0;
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
    bool capture_done_ = false;               // PARHELION_GPU_CAPTURE taken (GpuCapture)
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
    bool cam_steps_ = false;                     // the camera has motion steps past three (KernelScene::cam_motion)
    id<MTLBuffer> film_passes_ = nil;           // pass_layout().stride float4 per pixel, or a dummy
    size_t film_table_index_ = 0;               // KernelScene::film in scene_table_
    id<MTLComputePipelineState> film_convert_pso_ = nil; // write_display (k_film_convert_half)
    // Adaptive sampling: half-sample sums + converged flag, the unconverged
    // pixel list, its length (shared, read back) and per-block counts.
    id<MTLBuffer> aux_ = nil, active_ = nil, active_count_ = nil, block_counts_ = nil;
    uint32_t active_pixels_ = 0; // pixels still sampling after the last check
    // Background kernel builds (request_pipelines).
    dispatch_group_t compile_group_ = nullptr;
    dispatch_semaphore_t compile_slots_ = nullptr; // kernel compiles at once (Cycles' compile threads)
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
    bool wf_self_ = false; // K_FEAT2_HAIR state allocated
    bool wf_shadow_ = false; // transparent-shadow state allocated (kp.has_alpha or has_volumes)
    bool wf_mnee_ = false;   // shadow-caustics state allocated (K_FEAT2_MNEE)
    std::function<bool()> abort_check_; // set_abort_check
    uint32_t splits_ = 1;  // set_dispatch_splits
    std::atomic<double> max_cb_ms_{0.0}; // last_max_command_buffer_ms
    id<MTLComputePipelineState> render_pso_ = nil;
    id<MTLRenderPipelineState> display_pso_ = nil;
    id<MTLRenderPipelineState> display_edr_pso_ = nil;
    id<MTLBuffer> lut_ = nil;
    id<MTLBuffer> lut_scene_ = nil; // the scene's tables (K_LUT_FILTER is written per render settings)
    std::string lut_path_;

    NSMutableArray<id<MTLBuffer>>* scene_buffers_ = nil;
    id<MTLBuffer> scene_table_ = nil;
    id<MTLBuffer> positions_ = nil, indices_ = nil, motion_verts_ = nil; // also in scene_buffers_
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
