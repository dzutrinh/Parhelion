// Wavefront integrator (MSL only). The path stages of
// integrator.h run as separate dispatches over queues of path indices:
//
//   k_wf_init                    one path per (pixel, sample) in the pool
//   repeat max_iterations times:
//     k_wf_args                  queue length -> indirect dispatch size
//     k_wf_intersect             closest hit of each queued path's ray, and
//                                a histogram of sort keys
//     k_wf_sort_prefix           key counts -> key ranges      } if sorting
//     k_wf_sort_scatter          queue -> queue_sorted by key  }
//     k_wf_shade                 path_shade; appends live paths to the
//                                other queue and shadow rays to their queue.
//                                With sorting: one dispatch per key, each
//                                with a pipeline specialised to that key's
//                                material features
//     shadow rounds (Cycles' intersect_shadow / shade_shadow), each:
//       k_wf_args (shadow)
//       k_wf_shadow_isect        the opaque test, then the next K_WF_SH_HITS
//                                transparent hits of each queued shadow ray,
//                                unshaded; rays with none left add their light
//       k_wf_args (shadow shade)
//       k_wf_shadow_shade        evaluates the hits in order (and the media
//                                between them); finished rays add their light,
//                                the others go to the next round
//     K_WF_SSS_ROUNDS times, if the scene has subsurface:
//       k_wf_args (subsurface)
//       k_wf_sss                 continues the subsurface walks path_shade
//                                started, a few bounces each; finished
//                                walks join the live queue, the others the
//                                next round's queue
//   k_wf_accum                   adds each pixel's paths to the film
//
// Path p belongs to pixel pixel_offset + p % num_pixels and sample
// sample_offset + p / num_pixels, so the result is the same as the single
// kernel up to the order of floating-point sums. Images with more pixels
// than the pool are done in ranges of pixels, one sample per pass.
//
// Sort key: the hit material's shade_class (its K_FEAT_* set), or
// num_keys - 1 for a miss. Paths with one key run the same branches of
// principled_setup and the BSDF code, so sorting keeps SIMD groups
// coherent. Order within a key is arbitrary; results do not depend on it.
//
// Path state is stored as float4 arrays (structure of arrays):
//   ro_pdf   ray origin, prev_pdf
//   rd_rng   ray direction, rng state (bits)
//   tp_info  throughput, bounce | transparent << 12 (11 bits) | flags 0-7 << 23 |
//            K_PATH_TRANSPARENT_BG << 31 (bits)
//   rad      radiance so far, min_ray_pdf (Filter Glossy)
//   mis      mis_origin
//   hit      t, u, v, instance (bits); hit_prim: primitive, ~0 for a miss
//   sh_o / sh_d / sh_c   shadow ray: origin + tmax, direction + budget | indirect << 31,
//                        contribution + ratio-tracking seed
//   vol      volume stack (3 words), vbounce | vbounds << 15 | K_PATH_VOL_DONE << 31 (volumes only)
//   sh_vol   shadow ray's volume stack (volumes only)
//   ctx      dP, dD (bits), depths, lp | tofs (K_FEAT2_CTX only: Light Path, differentials;
//            lp in the low 8 bits, K_PATH_SPECTRAL in bit 8, tofs with its low 9 mantissa bits dropped above)
//   lamp     flags >> K_PATH_LAMP_SHIFT (K_FEAT2_LIGHTS only), which tp_info has no room for
//   sh_hit / sh_hit_prim   a shadow ray's next transparent hits (K_WF_SH_HITS, hit-major),
//                          as hit / hit_prim; sh_t: its transmittance so far + hits found
//                          | no more hits << 3 | alpha surfaces crossed << 4 | hits done << 18
//                          (ShadowWalk; sh_o, sh_self, sh_vol and the seed in sh_c hold the rest)
//   while K_PATH_SSS_WALK is set (subsurface walk, SssWalk), hit holds
//   P + opposite_distance, hit_prim bounce | have_opposite_interface << 16,
//   and sss0 / sss1 / sss2 N + anisotropy, sigma_t + instance (bits),
//   alpha + disk (bits). The walk's position, direction and throughput are ro, rd and
//   the throughput (kernel/integrator.h).
//
// Why a stage for the walk: walk lengths have a long tail (kernel/
// subsurface.h), and in the shade kernel every SIMD group waits for its
// longest walk while its other lanes idle. Rounds with compaction between
// them keep the groups full.

#ifndef PARHELION_KERNEL_WAVEFRONT_H
#define PARHELION_KERNEL_WAVEFRONT_H

#include "integrator.h"

#define K_WF_TG 256u        // threads per threadgroup in queue kernels
#define K_WF_COUNT_A 0u     // counters[]: length of queue A
#define K_WF_COUNT_B 1u     //             length of queue B
#define K_WF_COUNT_SHADOW 2u
#define K_WF_COUNT_SSS_A 3u // subsurface walks; shade kernels append to A,
#define K_WF_COUNT_SSS_B 4u // then rounds alternate A -> B -> A ...
#define K_WF_COUNT_SH_SHADE 5u // shadow rays with hits to shade (k_wf_shadow_isect -> _shade)
#define K_WF_COUNT_SH_CONT 6u  // shadow rays that go on (k_wf_shadow_shade -> next round's _isect)
#define K_WF_COUNT_MNEE 7u     // hits on caustic receivers (k_wf_intersect -> k_wf_mnee)
#define K_WF_NO_HIT 0xFFFFFFFFu
#define K_WF_MAX_KEYS 64u
#define K_WF_KEY_COUNTS 16u                     // counters[]: per-key counts
#define K_WF_KEY_OFFSETS (16u + K_WF_MAX_KEYS)  //             per-key write offsets
#define K_WF_KEY_START (16u + 2u * K_WF_MAX_KEYS) //           per-key range start
#define K_WF_NUM_COUNTERS (16u + 3u * K_WF_MAX_KEYS)
#define K_WF_ARGS_KEY0 2u // indirect args: 0 queue, 1 shadow, 2 + k key k

struct WavefrontParams {
    uint num_pixels;
    uint pool;        // paths in this pass = num_pixels * samples
    uint samples;     // samples per pixel in this pass
    uint in_queue;    // 0: A -> B, 1: B -> A
    uint num_keys;    // shade classes + 1 (miss), at most K_WF_MAX_KEYS
    uint sort;        // 1: shade in key order
    uint pixel_offset; // first pixel of this pass's range of num_pixels
    uint first;        // 1 in a pass's first iteration: every path is
                       // queued in order and starts at the camera
    uint adaptive;     // 1: "pixels" index the active list (adaptive sampling)
    uint shadow_rounds; // shadow rounds per iteration (the last finishes every ray)
};

struct WfState {
    device float4* ro_pdf;
    device float4* rd_rng;
    device float4* tp_info;
    device float4* rad;
    device float4* mis;
    device float4* hit;
    device uint* hit_prim;
    device float4* sh_o;
    device float4* sh_d;
    device float4* sh_c;
    device uint* queue_a;
    device uint* queue_b;
    device uint* queue_shadow;
    device uint* key;
    device uint* queue_sorted;
    device atomic_uint* counters;
    device float4* feat; // denoising feature throughput; used only while K_PATH_FEATURES is set
    device uint4* vol;    // volumes only (K_FEAT_VOLUME)
    device uint4* sh_vol;
    device uint* queue_sss_a; // subsurface only (K_FEAT_SSS)
    device uint* queue_sss_b;
    device float4* sss0;
    device float4* sss1;
    device float4* sss2;
    device uint4* ctx; // K_FEAT2_CTX only
    device uint* lamp; // K_FEAT2_LIGHTS only: 1 + the light the ray just went through (K_PATH_LAMP_SHIFT)
    device uint4* self;    // K_FEAT2_HAIR or K_FEAT2_MOTION only: PathState::self (inst, prim, time bits)
    device uint4* sh_self; // likewise: ShadowRay::self
    // Transparent shadows (kp.has_alpha or kp.has_volumes; else stubs):
    device float4* sh_hit;  // K_WF_SH_HITS per ray, index hit * pool + p
    device uint* sh_hit_prim;
    device float4* sh_t;
    device uint* queue_sh_shade;
    device uint* queue_sh_cont;
    // Shadow caustics (K_FEAT2_MNEE; else stubs): k_wf_mnee's walk for the path's hit
    // (MneePre): mn0 wo + sh_tmax, mn1 throughput + light, mn2 sh_o + info, mn3 sh_dir,
    // mn4 sh_self (inst, prim, time bits).
    device float4* mn0;
    device float4* mn1;
    device float4* mn2;
    device float4* mn3;
    device uint4* mn4;
    device uint* queue_mnee; // the paths k_wf_mnee walks (Cycles' INTERSECT_MNEE queue)
};

// Transparent hits a shadow ray records per round (Cycles'
// INTEGRATOR_SHADOW_ISECT_SIZE_GPU).
#define K_WF_SH_HITS 4u

// Subsurface rounds per iteration and each round's bounce budget. The
// budgets add up to K_SSS_MAX_BOUNCES, so every walk ends within an
// iteration. Small rounds first: most walks are short.
#define K_WF_SSS_ROUNDS 6u
inline uint wf_sss_budget(uint round)
{
    return round + 1u >= K_WF_SSS_ROUNDS ? K_SSS_MAX_BOUNCES : (round < 2u ? 8u : 8u << (round - 1u));
}

// Path state layout (function constant 1, for measuring H3):
//   0  structure of arrays: one float4 array per field (default)
//   1  array of structures: the five state float4s of a path are
//      contiguous in ro_pdf (which is then 5x larger)
constant uint k_wf_layout [[function_constant(1)]];
#define K_WF_AOS (is_function_constant_defined(k_wf_layout) && k_wf_layout == 1u)

inline device float4* wf_field(WfState w, uint field, uint p)
{
    if (K_WF_AOS)
        return w.ro_pdf + p * 5u + field;
    device float4* f[5] = {w.ro_pdf, w.rd_rng, w.tp_info, w.rad, w.mis};
    return f[field] + p;
}

inline PathState wf_load(WfState w, uint p)
{
    PathState ps;
    float4 a = *wf_field(w, 0u, p);
    float4 b = *wf_field(w, 1u, p);
    float4 c = *wf_field(w, 2u, p);
    ps.ro = a.xyz;
    ps.prev_pdf = a.w;
    ps.rd = b.xyz;
    ps.rng.state = as_type<uint>(b.w);
    ps.sobol = 0u; // wf_load_or_init sets it
    ps.throughput = c.xyz;
    uint info = as_type<uint>(c.w);
    ps.bounce = info & 0xFFFu;
    ps.transparent = (info >> 12u) & 0x7FFu;
    ps.flags = ((info >> 23u) & 0xFFu) | ((info & (1u << 31u)) != 0u ? K_PATH_TRANSPARENT_BG : 0u);
    if (K_HAS2(K_FEAT2_LIGHTS))
        ps.flags |= w.lamp[p] << K_PATH_LAMP_SHIFT;
    ps.feat_tp = K_HAS(K_FEAT_PASSES) && (ps.flags & K_PATH_FEATURES) != 0u ? w.feat[p].xyz : one3();
    ps.feat_d = K_HAS(K_FEAT_PASSES) && (ps.flags & K_PATH_FEATURES) != 0u ? w.feat[p].w : 0.0f;
    float4 rad = *wf_field(w, 3u, p);
    ps.radiance = rad.xyz;
    ps.min_ray_pdf = rad.w;
    float4 m = *wf_field(w, 4u, p);
    ps.mis_origin = m.xyz;
    ps.mis_n = as_type<uint>(m.w);
    ps.vs0 = K_VOL_STACK_EMPTY;
    ps.vs1 = K_VOL_STACK_EMPTY;
    ps.vs2 = K_VOL_STACK_EMPTY;
    ps.vbounce = 0u;
    ps.vbounds = 0u;
    if (K_HAS(K_FEAT_VOLUME)) {
        uint4 v = w.vol[p];
        ps.vs0 = v.x;
        ps.vs1 = v.y;
        ps.vs2 = v.z;
        ps.vbounce = v.w & 0x7FFFu;
        ps.vbounds = (v.w >> 15u) & 0x7FFFu;
        ps.flags |= (v.w >> 31u) != 0u ? K_PATH_VOL_DONE : 0u;
    }
    ps.depths = 0u;
    ps.lp = K_LP_CAMERA;
    ps.dP = 0.0f;
    ps.dD = 0.0f;
    ps.tofs = 0.0f;
    if (K_HAS2(K_FEAT2_CTX)) {
        uint4 c = w.ctx[p];
        ps.dP = as_type<float>(c.x);
        ps.dD = as_type<float>(c.y);
        ps.depths = c.z;
        ps.lp = c.w & 0xFFu;
        ps.flags |= (c.w & 0x100u) != 0u ? K_PATH_SPECTRAL : 0u;
        ps.tofs = as_type<float>(c.w & ~0x1FFu);
    }
    ps.self = ray_self_none(0.5f);
    ps.link = 0u; // linking runs on the single-kernel integrator
    ps.pflags = 0u; // the extended passes run on the single-kernel integrator
    if (K_HAS2(K_FEAT2_SELF)) {
        uint4 v = w.self[p];
        ps.self.inst = v.x;
        ps.self.prim = v.y;
        ps.self.time = as_type<float>(v.z);
        ps.pflags = v.w; // the MNEE flags (K_PP_MNEE_*)
    }
    return ps;
}

inline void wf_store(WfState w, uint p, PathState ps)
{
    uint info = min(ps.bounce, 0xFFFu) | (min(ps.transparent, 0x7FFu) << 12u) | ((ps.flags & 0xFFu) << 23u) |
                ((ps.flags & K_PATH_TRANSPARENT_BG) != 0u ? 1u << 31u : 0u);
    *wf_field(w, 0u, p) = float4(ps.ro, ps.prev_pdf);
    *wf_field(w, 1u, p) = float4(ps.rd, as_type<float>(ps.rng.state));
    *wf_field(w, 2u, p) = float4(ps.throughput, as_type<float>(info));
    *wf_field(w, 3u, p) = float4(ps.radiance, ps.min_ray_pdf);
    *wf_field(w, 4u, p) = float4(ps.mis_origin, as_type<float>(ps.mis_n));
    if (K_HAS(K_FEAT_PASSES) && (ps.flags & K_PATH_FEATURES) != 0u)
        w.feat[p] = float4(ps.feat_tp, ps.feat_d);
    if (K_HAS(K_FEAT_VOLUME))
        w.vol[p] = uint4(ps.vs0, ps.vs1, ps.vs2,
                         min(ps.vbounce, 0x7FFFu) | (min(ps.vbounds, 0x7FFFu) << 15u) |
                             ((ps.flags & K_PATH_VOL_DONE) != 0u ? 0x80000000u : 0u));
    if (K_HAS2(K_FEAT2_LIGHTS))
        w.lamp[p] = ps.flags >> K_PATH_LAMP_SHIFT;
    if (K_HAS2(K_FEAT2_CTX))
        w.ctx[p] = uint4(as_type<uint>(ps.dP), as_type<uint>(ps.dD), ps.depths,
                         (as_type<uint>(ps.tofs) & ~0x1FFu) | (ps.lp & 0xFFu) |
                             ((ps.flags & K_PATH_SPECTRAL) != 0u ? 0x100u : 0u));
    if (K_HAS2(K_FEAT2_SELF))
        w.self[p] = uint4(ps.self.inst, ps.self.prim, as_type<uint>(ps.self.time),
                          ps.pflags & (K_PP_MNEE_VALID | K_PP_MNEE_RECV | K_PP_MNEE_CULL));
}

inline void wf_store_shadow(WfState w, uint p, ShadowRay sh)
{
    w.sh_o[p] = float4(sh.o, sh.tmax);
    w.sh_d[p] = float4(sh.dir, as_type<float>(sh.budget | (sh.indirect << 31u)));
    w.sh_c[p] = float4(sh.contrib, as_type<float>(sh.seed));
    if (K_HAS(K_FEAT_VOLUME))
        w.sh_vol[p] = uint4(sh.vs0, sh.vs1, sh.vs2, 0u);
    if (K_HAS2(K_FEAT2_SELF))
        w.sh_self[p] = uint4(sh.self.inst, sh.self.prim, as_type<uint>(sh.self.time), 0u);
}

inline ShadowRay wf_load_shadow(WfState w, uint p)
{
    ShadowRay sh;
    sh.catcher = 0u; // shadow catchers, linking and Fast GI run on the single-kernel integrator
    sh.link = 0u;
    float4 o = w.sh_o[p];
    float4 d = w.sh_d[p];
    float4 c = w.sh_c[p];
    sh.o = o.xyz;
    sh.tmax = o.w;
    sh.dir = d.xyz;
    uint bi = as_type<uint>(d.w);
    sh.budget = bi & 0x7FFFFFFFu;
    sh.indirect = bi >> 31u;
    sh.contrib = c.xyz;
    sh.seed = as_type<uint>(c.w);
    sh.vs0 = K_VOL_STACK_EMPTY;
    sh.vs1 = K_VOL_STACK_EMPTY;
    sh.vs2 = K_VOL_STACK_EMPTY;
    if (K_HAS(K_FEAT_VOLUME)) {
        uint4 v = w.sh_vol[p];
        sh.vs0 = v.x;
        sh.vs1 = v.y;
        sh.vs2 = v.z;
    }
    sh.self = ray_self_none(0.5f);
    if (K_HAS2(K_FEAT2_SELF)) {
        uint4 v = w.sh_self[p];
        sh.self.inst = v.x;
        sh.self.prim = v.y;
        sh.self.time = as_type<float>(v.z);
    }
    return sh;
}

// The hit k_wf_intersect stored for path p (prim K_WF_NO_HIT: none).
inline Hit wf_load_hit(WfState w, uint p, float time)
{
    float4 hv = w.hit[p];
    Hit h;
    h.time = time;
    h.t = hv.x;
    h.u = hv.y;
    h.v = hv.z;
    h.instance = as_type<uint>(hv.w);
    h.prim = w.hit_prim[p];
    return h;
}

// Whether path p's next vertex is a subsurface exit whose hit is already
// stored (kernel/integrator.h, K_PATH_SSS_EXIT).
inline bool wf_sss_exit(WfState w, constant WavefrontParams& wp, uint p)
{
    if (!K_HAS(K_FEAT_SSS) || wp.first != 0u)
        return false;
    return ((as_type<uint>(wf_field(w, 2u, p)->w) >> 23u) & K_PATH_SSS_EXIT) != 0u; // wf_store's flags 0-7
}

// After a subsurface walk (k_wf_sss): stores the exit hit for the next
// iteration, which shades it without tracing.
inline void wf_store_sss_exit(WfState w, uint p, PathState ps, bool alive, Hit h)
{
    if (K_HAS(K_FEAT_SSS) && alive && (ps.flags & K_PATH_SSS_EXIT) != 0u) {
        w.hit[p] = float4(h.t, h.u, h.v, as_type<float>(h.instance));
        w.hit_prim[p] = h.prim;
    }
}

// A subsurface walk's state outside the path state (K_PATH_SSS_WALK).
// wf_store_walk_start stores it after path_shade if a walk started there,
// and says whether one did.
inline void wf_store_walk(WfState w, uint p, SssWalk s)
{
    w.hit[p] = float4(s.P, s.opposite_distance);
    w.hit_prim[p] = s.bounce | (s.have_opposite_interface << 16u);
    w.sss0[p] = float4(s.N, s.anisotropy);
    w.sss1[p] = float4(s.sigma_t, as_type<float>(s.instance));
    w.sss2[p] = float4(s.alpha, as_type<float>(s.disk));
}

inline bool wf_store_walk_start(WfState w, uint p, PathState ps, bool alive, SssWalk s)
{
    if (!K_HAS(K_FEAT_SSS) || !alive || (ps.flags & K_PATH_SSS_WALK) == 0u)
        return false;
    wf_store_walk(w, p, s);
    return true;
}

inline SssWalk wf_load_walk(WfState w, uint p)
{
    SssWalk s;
    float4 a = w.hit[p];
    uint b = w.hit_prim[p];
    float4 c = w.sss0[p];
    float4 d = w.sss1[p];
    s.P = a.xyz;
    s.opposite_distance = a.w;
    s.bounce = b & 0xFFFFu;
    s.have_opposite_interface = b >> 16u;
    s.N = c.xyz;
    s.anisotropy = c.w;
    s.sigma_t = d.xyz;
    s.instance = as_type<uint>(d.w);
    float4 e = w.sss2[p];
    s.alpha = e.xyz;
    s.disk = as_type<uint>(e.w);
    return s;
}

// After path_shade: a path that ended keeps only its radiance (read by
// k_wf_shadow and k_wf_accum).
inline void wf_store_shaded(WfState w, uint p, PathState ps, bool alive)
{
    if (alive)
        wf_store(w, p, ps);
    else
        *wf_field(w, 3u, p) = float4(ps.radiance, 0.0f);
}

// Appends `p` to `queue` if `want`, one atomic per SIMD group. Every thread
// of the group must call this.
inline void wf_append(device uint* queue, device atomic_uint* counter, bool want, uint p)
{
    uint n = simd_sum(want ? 1u : 0u);
    if (n == 0u)
        return;
    uint offset = simd_prefix_exclusive_sum(want ? 1u : 0u);
    uint base = 0u;
    if (simd_is_first())
        base = atomic_fetch_add_explicit(counter, n, memory_order_relaxed);
    base = simd_broadcast_first(base);
    if (want)
        queue[base + offset] = p;
}


// Path index of queue entry i. In the first iteration the input queue holds
// every path in order, so it is not read.
inline uint wf_queued_path(constant WfState& w, constant WavefrontParams& wp, uint i)
{
    if (wp.first != 0u)
        return i;
    return (wp.in_queue == 0u ? w.queue_a : w.queue_b)[i];
}

// Path p's state. In the first iteration it is the camera path, computed
// here rather than stored by k_wf_init and loaded back; path_init is a
// pure function of the pixel and sample, so this is the same state.
// Image pixel of pass pixel i (pixel_offset + i); with adaptive sampling
// the pass covers the list of unconverged pixels instead of the image.
inline uint wf_pixel(constant WavefrontParams& wp, device const uint* active, uint i)
{
    uint j = wp.pixel_offset + i;
    return wp.adaptive != 0u ? active[j] : j;
}

inline PathState wf_load_or_init(thread KernelParams& kp, const device float* lut, constant WfState& w,
                                 constant WavefrontParams& wp, device const uint* active, uint p)
{
    if (wp.first == 0u && kp.sobol_length == 0u)
        return wf_load(w, p);
    uint pix = wf_pixel(wp, active, p % wp.num_pixels);
    uint sample = kp.sample_offset + p / wp.num_pixels;
    if (wp.first == 0u) {
        PathState ps = wf_load(w, p);
        ps.sobol = path_sobol_index(kp, pix % kp.width, pix / kp.width, sample);
        ps.flags = (ps.flags & ~K_PATH_SOBOL_FIRST) | path_sobol_flags(kp, sample);
        return ps;
    }
    return path_init(kp, lut, pix % kp.width, pix / kp.width, sample, nullptr);
}


// Adds path p's pass values to its pixel. Several samples of one pixel can
// be in flight, so the sums are atomic; position/depth come from sample 0
// only, which one path owns.
inline void wf_add_pass(device float4* slot, float3 v)
{
    if (v.x == 0.0f && v.y == 0.0f && v.z == 0.0f)
        return;
    device atomic_float* a = (device atomic_float*)slot;
    atomic_fetch_add_explicit(a + 0, v.x, memory_order_relaxed);
    atomic_fetch_add_explicit(a + 1, v.y, memory_order_relaxed);
    atomic_fetch_add_explicit(a + 2, v.z, memory_order_relaxed);
}

inline void wf_write_passes(constant KernelParams& kp, constant WavefrontParams& wp, device float4* film_passes,
                            device const uint* active, uint p, PassSample po)
{
    if (!K_HAS(K_FEAT_PASSES) || kp.passes == 0u)
        return;
    uint pix = wf_pixel(wp, active, p % wp.num_pixels);
    uint sample = kp.sample_offset + p / wp.num_pixels;
    device float4* fp = film_passes + pix * K_PASS_SLOTS;
    wf_add_pass(fp + K_PASS_SLOT_ALBEDO, po.albedo);
    if (po.transparent != 0.0f)
        atomic_fetch_add_explicit((device atomic_float*)(fp + K_PASS_SLOT_ALBEDO) + 3, po.transparent,
                                  memory_order_relaxed);
    wf_add_pass(fp + K_PASS_SLOT_DNORMAL, po.dnormal);
    wf_add_pass(fp + K_PASS_SLOT_NORMAL, po.normal);
    if (sample == 0u && po.has_pos_depth != 0u)
        fp[K_PASS_SLOT_POSDEPTH] = po.pos_depth;
}

// A shadow ray between rounds (k_wf_shadow_isect / k_wf_shadow_shade):
// ShadowWalk without what the ray itself holds.
inline ShadowWalk wf_load_walk_shadow(WfState w, uint p, ShadowRay sh, K_OUT(uint) found, K_OUT(bool) miss)
{
    ShadowWalk sw = shadow_walk_begin(sh); // o, tmax, self, the stack and the seed: sh_* as stored
    float4 t = w.sh_t[p];
    uint b = as_type<uint>(t.w);
    sw.T = t.xyz;
    found = b & 7u;
    miss = ((b >> 3u) & 1u) != 0u;
    sw.crossed = (b >> 4u) & 0x3FFFu;
    sw.i = b >> 18u;
    return sw;
}

inline void wf_store_walk_shadow(WfState w, uint p, ShadowWalk sw, uint found, bool miss)
{
    w.sh_t[p] = float4(sw.T, as_type<float>(min(found, 7u) | (miss ? 8u : 0u) | (min(sw.crossed, 0x3FFFu) << 4u) |
                                            (min(sw.i, 0x3FFFu) << 18u)));
}

// Where the next round's search starts (k_wf_shadow_shade, for a ray that goes on).
inline void wf_store_mnee(WfState w, uint p, MneePre m)
{
    w.mn2[p].w = as_type<float>(m.info);
    if ((m.info & K_MNEE_PRE_OK) == 0u)
        return;
    w.mn0[p] = float4(m.res.wo, m.res.sh_tmax);
    w.mn1[p] = float4(m.res.throughput, as_type<float>(m.light));
    w.mn2[p] = float4(m.res.sh_o, as_type<float>(m.info));
    w.mn3[p] = float4(m.res.sh_dir, 0.0f);
    w.mn4[p] = uint4(m.res.sh_self.inst, m.res.sh_self.prim, as_type<uint>(m.res.sh_self.time), 0u);
}

inline MneePre wf_load_mnee(WfState w, uint p)
{
    MneePre m = mnee_pre_none();
    float4 c = w.mn2[p];
    m.info = as_type<uint>(c.w);
    if ((m.info & K_MNEE_PRE_OK) == 0u)
        return m;
    float4 a = w.mn0[p], b = w.mn1[p], d = w.mn3[p];
    uint4 e = w.mn4[p];
    m.res.wo = a.xyz;
    m.res.sh_tmax = a.w;
    m.res.throughput = b.xyz;
    m.light = as_type<uint>(b.w);
    m.res.sh_o = c.xyz;
    m.res.sh_dir = d.xyz;
    m.res.sh_self.inst = e.x;
    m.res.sh_self.prim = e.y;
    m.res.sh_self.time = as_type<float>(e.z);
    return m;
}

inline void wf_store_shadow_resume(WfState w, uint p, ShadowWalk sw)
{
    w.sh_o[p] = float4(sw.o, sw.tmax);
    w.sh_c[p].w = as_type<float>(sw.rng);
    if (K_HAS(K_FEAT_VOLUME))
        w.sh_vol[p] = uint4(sw.s0, sw.s1, sw.s2, 0u);
    if (K_HAS2(K_FEAT2_SELF))
        w.sh_self[p] = uint4(sw.self.inst, sw.self.prim, as_type<uint>(sw.self.time), 0u);
}

#endif
