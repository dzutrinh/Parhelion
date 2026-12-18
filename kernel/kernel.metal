// Metal entry points. Everything above this file is shared with the CPU
// device; only the functions here and intersect_metal.h are MSL-specific.

#include "intersect_metal.h"
#include "integrator.h"
#include "wavefront.h"
#include "display.h"

// Point clouds through the intersection function table (the motion library,
// and K_FEAT2_PTABLE kernels; Cycles' kernel.metal
// __intersection__point): Metal calls this for each point's bounding box;
// the ray is in the instance's object space, with the same t. Bound through
// each pipeline's intersection function table (device/metal: kept with the
// pipeline), whose buffer 1 is the scene table.
struct KBoxResult {
    bool accept [[accept_intersection]];
    bool continue_search [[continue_search]];
    float distance [[distance]];
};

#ifdef K_MOTION
#define K_ISECT_POINT_TIME , float time [[time]]
#else
#define K_ISECT_POINT_TIME
#endif
[[intersection(bounding_box, triangle_data, curve_data, K_ISECT_TAGS)]]
KBoxResult k_isect_point(constant KernelScene& scene [[buffer(1)]], ray_data KPointPayload& pl [[payload]],
                         uint inst [[instance_id]], uint prim [[primitive_id]], float3 o [[origin]],
                         float3 d [[direction]], float tmin [[min_distance]], float tmax [[max_distance]]
                         K_ISECT_POINT_TIME)
{
#ifndef K_MOTION
    const float time = 0.5f;
#endif
    KBoxResult r;
    r.accept = false;
    r.continue_search = true;
    r.distance = tmax;
    if (inst == pl.inst && prim == pl.prim)
        return r; // the point the ray leaves (Cycles' intersection_skip_self)
    if ((pl.excl & K_RAY_SKIP_POINTS) != 0u)
        return r;
    // Hidden from this ray type (Cycles' metalrt_visibility_test): never reported.
    if ((scene.instances[inst].pad2 & pl.excl & K_EXCL_ALL) != 0u)
        return r;
    const uint mi = scene.instances[inst].mesh;
    KMesh m = scene.meshes[mi];
    // At the ray's time: a deforming cloud's centre and radius move (motion boxes, Cycles' motion_point).
    const uint pi = scene.indices[(m.first_triangle + prim) * 3u];
    float4 c = point_at(scene, m, mi, time, m.first_vertex + pi, true);
    float t;
    if ((m.flags & K_MESH_GSPLAT) != 0u ? gsplat_hit(scene, mi, pi, c, o, d, tmin, tmax, t)
                                        : point_sphere_hit(c, o, d, tmin, tmax, t)) {
        r.accept = true;
        r.distance = t;
    }
    return r;
}

// All of this dispatch's samples for pixel (x, y). With adaptive sampling,
// samples with an even global index also go to `aux` (times 2): Cycles'
// half buffer for the noise estimate (kernel/film/adaptive_sampling.h).
inline void render_pixel(KernelParams p, KernelScene sc, K_ACCEL_T accel, uint x, uint y,
                         device float4* accum, device float4* film_passes, device float4* aux)
{
    float3 sum = float3(0.0f, 0.0f, 0.0f), half_sum = float3(0.0f, 0.0f, 0.0f);
    PassSample total;
    pass_clear(total);
    for (uint s = 0u; s < p.num_samples; s++) {
        PassSample ps;
        float3 L = render_sample(p, sc, accel, x, y, p.sample_offset + s, ps);
        sum += L;
        if (((p.sample_offset + s) & 1u) == 0u)
            half_sum += L;
        if (K_HAS(K_FEAT_PASSES) && p.passes != 0u) {
            total.albedo += ps.albedo;
            total.transparent += ps.transparent;
            total.dnormal += ps.dnormal;
            total.normal += ps.normal;
            if (p.sample_offset + s == 0u && ps.has_pos_depth != 0u) {
                total.pos_depth = ps.pos_depth;
                total.has_pos_depth = 1u;
            }
            if (K_HAS2(K_FEAT2_CATCHER)) {
                total.matte += ps.matte;
                total.catcher += ps.catcher;
                total.background += ps.background;
            }
        }
    }

    // rgb = sum of radiance, a = sample count.
    uint idx = y * p.width + x;
    accum[idx] += float4(sum, float(p.num_samples));
    if (p.adaptive != 0u)
        aux[idx] += float4(half_sum * 2.0f, 0.0f);
    if (K_HAS(K_FEAT_PASSES) && p.passes != 0u) {
        device float4* fp = film_passes + idx * p.pass_stride;
        fp[K_PASS_SLOT_ALBEDO] += float4(total.albedo, total.transparent);
        fp[K_PASS_SLOT_DNORMAL] += float4(total.dnormal, 0.0f);
        fp[K_PASS_SLOT_NORMAL] += float4(total.normal, 0.0f);
        if (total.has_pos_depth != 0u)
            fp[K_PASS_SLOT_POSDEPTH] = total.pos_depth;
        if (K_HAS2(K_FEAT2_CATCHER) && (p.passes & K_PASS_CATCHER) != 0u) {
            fp[K_PASS_SLOT_MATTE] += total.matte;
            fp[K_PASS_SLOT_CATCHER] += total.catcher;
            fp[K_PASS_SLOT_BACKGROUND] += float4(total.background, 0.0f); // MSL float4(float3, float)
        }
    }
}

kernel void k_render(uint2 gid [[thread_position_in_grid]],
                     constant KernelParams& kp [[buffer(0)]],
                     constant KernelScene& scene [[buffer(1)]], // table of array addresses
                     device float4* accum [[buffer(2)]],
                     K_ACCEL_PARAM,
                     device float4* film_passes [[buffer(8)]],
                     device float4* aux [[buffer(9)]])
{
    K_ACCEL_INIT
    gid.y += kp.dispatch_offset;
    if (gid.x >= kp.width || gid.y >= kp.height)
        return;
    render_pixel(kp, scene, accel, gid.x, gid.y, accum, film_passes, aux);
}

// Adaptive sampling: one thread per pixel of the active list.
kernel void k_render_active(uint i [[thread_position_in_grid]],
                            constant KernelParams& kp [[buffer(0)]],
                            constant KernelScene& scene [[buffer(1)]],
                            device float4* accum [[buffer(2)]],
                            K_ACCEL_PARAM,
                            device float4* film_passes [[buffer(8)]],
                            device float4* aux [[buffer(9)]],
                            device const uint* active_list [[buffer(10)]],
                            device const uint* active_count [[buffer(11)]])
{
    K_ACCEL_INIT
    i += kp.dispatch_offset;
    if (i >= active_count[0])
        return;
    uint pix = active_list[i];
    render_pixel(kp, scene, accel, pix % kp.width, pix / kp.width, accum, film_passes, aux);
}

// ---------------------------------------------------------------- adaptive
// Cycles' scheme (kernel/film/adaptive_sampling.h): the error is the
// difference between the full estimate I and twice the even-sample half A,
// normalised by sqrt(intensity) (or intensity above 1). aux.w = 1 marks a
// converged pixel; unconverged pixels then unconverge their row and column
// neighbours, and the rest are listed in pixel order for the next samples.

kernel void k_adaptive_check(uint pix [[thread_position_in_grid]],
                             constant KernelParams& kp [[buffer(0)]],
                             device float4* accum [[buffer(2)]],
                             device float4* aux [[buffer(9)]],
                             constant float& threshold [[buffer(12)]])
{
    if (pix >= kp.width * kp.height)
        return;
    float4 A = aux[pix];
    if (A.w != 0.0f)
        return; // converged pixels stay converged unless a neighbour reopens them
    float4 I = accum[pix];
    if (!(I.w > 0.0f))
        return;
    float scale = kp.film_exposure / I.w; // Cycles: kernel_data.film.exposure / sample
    float err = (fabs(I.x - A.x) + fabs(I.y - A.y) + fabs(I.z - A.z)) * scale;
    float intensity = (I.x + I.y + I.z) * scale;
    float norm = intensity < 1.0f ? sqrt(intensity) : intensity;
    aux[pix].w = err / (0.0001f + norm) < threshold ? 1.0f : 0.0f;
}

kernel void k_adaptive_filter_x(uint y [[thread_position_in_grid]],
                                constant KernelParams& kp [[buffer(0)]],
                                device float4* aux [[buffer(9)]])
{
    if (y >= kp.height)
        return;
    bool prev = false;
    for (uint x = 0u; x < kp.width; x++) {
        uint i = y * kp.width + x;
        if (aux[i].w == 0.0f) {
            if (x > 0u && !prev)
                aux[i - 1u].w = 0.0f;
            prev = true;
        } else {
            if (prev)
                aux[i].w = 0.0f;
            prev = false;
        }
    }
}

kernel void k_adaptive_filter_y(uint x [[thread_position_in_grid]],
                                constant KernelParams& kp [[buffer(0)]],
                                device float4* aux [[buffer(9)]])
{
    if (x >= kp.width)
        return;
    bool prev = false;
    for (uint y = 0u; y < kp.height; y++) {
        uint i = y * kp.width + x;
        if (aux[i].w == 0.0f) {
            if (y > 0u && !prev)
                aux[i - kp.width].w = 0.0f;
            prev = true;
        } else {
            if (prev)
                aux[i].w = 0.0f;
            prev = false;
        }
    }
}

// Ordered compaction of unconverged pixels, in three steps: count per
// threadgroup, prefix over threadgroups (one thread), scatter. The list is
// in 8x4 tile order, so a SIMD group of consecutive entries covers a
// compact block of pixels (coherent rays), not part of a row.
#define K_ADAPTIVE_TG 256u

inline bool adaptive_tile_pixel(uint t, uint width, uint height, thread uint& pix)
{
    uint tiles_x = (width + 7u) / 8u;
    uint tile = t / 32u, in_tile = t % 32u;
    uint x = (tile % tiles_x) * 8u + in_tile % 8u;
    uint y = (tile / tiles_x) * 4u + in_tile / 8u;
    pix = y * width + x;
    return x < width && y < height;
}

inline uint adaptive_tg_prefix(bool want, uint lid, uint simd_lane, uint simd_id, threadgroup uint* simd_counts,
                               thread uint& total)
{
    uint v = want ? 1u : 0u;
    uint local = simd_prefix_exclusive_sum(v);
    uint n = simd_sum(v);
    if (simd_lane == 0u)
        simd_counts[simd_id] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0u;
    total = 0u;
    for (uint g = 0u; g < K_ADAPTIVE_TG / 32u; g++) {
        uint c = simd_counts[g];
        if (g < simd_id)
            before += c;
        total += c;
    }
    return before + local;
}

kernel void k_adaptive_count(uint pix [[thread_position_in_grid]],
                             uint lid [[thread_index_in_threadgroup]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sid [[simdgroup_index_in_threadgroup]],
                             constant KernelParams& kp [[buffer(0)]],
                             device float4* aux [[buffer(9)]],
                             device uint* block_counts [[buffer(13)]])
{
    threadgroup uint simd_counts[K_ADAPTIVE_TG / 32u];
    if (lid < K_ADAPTIVE_TG / 32u)
        simd_counts[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint img;
    bool want = adaptive_tile_pixel(pix, kp.width, kp.height, img) && aux[img].w == 0.0f;
    uint total;
    adaptive_tg_prefix(want, lid, lane, sid, simd_counts, total);
    if (lid == 0u)
        block_counts[tg] = total;
}

kernel void k_adaptive_prefix(constant uint& num_blocks [[buffer(12)]],
                              device uint* block_counts [[buffer(13)]],
                              device uint* active_count [[buffer(11)]])
{
    uint sum = 0u;
    for (uint b = 0u; b < num_blocks; b++) {
        uint n = block_counts[b];
        block_counts[b] = sum;
        sum += n;
    }
    active_count[0] = sum;
}

kernel void k_adaptive_scatter(uint pix [[thread_position_in_grid]],
                               uint lid [[thread_index_in_threadgroup]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sid [[simdgroup_index_in_threadgroup]],
                               constant KernelParams& kp [[buffer(0)]],
                               device float4* aux [[buffer(9)]],
                               device uint* active [[buffer(10)]],
                               device uint* block_counts [[buffer(13)]])
{
    threadgroup uint simd_counts[K_ADAPTIVE_TG / 32u];
    if (lid < K_ADAPTIVE_TG / 32u)
        simd_counts[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint img;
    bool want = adaptive_tile_pixel(pix, kp.width, kp.height, img) && aux[img].w == 0.0f;
    uint total;
    uint slot = adaptive_tg_prefix(want, lid, lane, sid, simd_counts, total);
    if (want)
        active[block_counts[tg] + slot] = img;
}

// ---------------------------------------------------------------- wavefront
// See kernel/wavefront.h. Buffers: 0 kp, 1 scene, 3 accel, 4 state table,
// 5 WavefrontParams.

kernel void k_wf_init(uint p [[thread_position_in_grid]],
                      constant KernelParams& kp [[buffer(0)]],
                      constant WfState& w [[buffer(4)]],
                      constant WavefrontParams& wp [[buffer(5)]])
{
    if (p == 0u) {
        atomic_store_explicit(&w.counters[K_WF_COUNT_A], wp.pool, memory_order_relaxed);
        atomic_store_explicit(&w.counters[K_WF_COUNT_B], 0u, memory_order_relaxed);
    }
    if (p < K_WF_MAX_KEYS)
        atomic_store_explicit(&w.counters[K_WF_KEY_COUNTS + p], 0u, memory_order_relaxed);
    // Camera paths are made where they are first used (wf_load_or_init).
}

// Indirect dispatch size for queue `which` (K_WF_COUNT_*). Also clears the
// queue the next stage appends to.
kernel void k_wf_args(constant WfState& w [[buffer(4)]],
                      constant WavefrontParams& wp [[buffer(5)]],
                      constant uint& which [[buffer(6)]],
                      device MTLDispatchThreadgroupsIndirectArguments* args [[buffer(7)]])
{
    uint n = atomic_load_explicit(&w.counters[which], memory_order_relaxed);
    args->threadgroupsPerGrid[0] = (n + K_WF_TG - 1u) / K_WF_TG;
    args->threadgroupsPerGrid[1] = 1u;
    args->threadgroupsPerGrid[2] = 1u;
    // A shadow round's search clears the queue of rays to shade, its shading
    // the queue of rays that go on.
    if (which == K_WF_COUNT_SHADOW || which == K_WF_COUNT_SH_CONT) {
        atomic_store_explicit(&w.counters[K_WF_COUNT_SH_SHADE], 0u, memory_order_relaxed);
        return;
    }
    if (which == K_WF_COUNT_SH_SHADE) {
        atomic_store_explicit(&w.counters[K_WF_COUNT_SH_CONT], 0u, memory_order_relaxed);
        return;
    }
    if (which == K_WF_COUNT_MNEE)
        return;
    // A subsurface round clears the queue it appends to.
    if (which == K_WF_COUNT_SSS_A || which == K_WF_COUNT_SSS_B) {
        uint out = which == K_WF_COUNT_SSS_A ? K_WF_COUNT_SSS_B : K_WF_COUNT_SSS_A;
        atomic_store_explicit(&w.counters[out], 0u, memory_order_relaxed);
        return;
    }
    uint out = wp.in_queue == 0u ? K_WF_COUNT_B : K_WF_COUNT_A;
    atomic_store_explicit(&w.counters[out], 0u, memory_order_relaxed);
    atomic_store_explicit(&w.counters[K_WF_COUNT_SHADOW], 0u, memory_order_relaxed);
    atomic_store_explicit(&w.counters[K_WF_COUNT_SSS_A], 0u, memory_order_relaxed);
    atomic_store_explicit(&w.counters[K_WF_COUNT_MNEE], 0u, memory_order_relaxed);
}

kernel void k_wf_intersect(uint i [[thread_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]],
                           constant KernelParams& kp [[buffer(0)]],
                           constant KernelScene& scene [[buffer(1)]],
                           K_ACCEL_PARAM,
                           constant WfState& w [[buffer(4)]],
                           constant WavefrontParams& wp [[buffer(5)]],
                           device const uint* active_list [[buffer(10)]])
{
    K_ACCEL_INIT
    threadgroup atomic_uint hist[K_WF_MAX_KEYS];
    if (wp.sort != 0u) {
        if (lid < K_WF_MAX_KEYS)
            atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint qin = wp.in_queue == 0u ? K_WF_COUNT_A : K_WF_COUNT_B;
    if (i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed)) {
        uint p = wf_queued_path(w, wp, i);
        KernelScene sc = scene;
        float3 ro, rd;
        uint bounce;
        RaySelf self = ray_self_none(0.5f);
        uint excl = 0u; // the ray's type (ray_excl)
        if (wp.first != 0u) {
            KernelParams lp = kp;
            PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
            ro = ps.ro;
            rd = ps.rd;
            bounce = ps.bounce;
            self = ps.self;
        } else {
            ro = wf_field(w, 0u, p)->xyz;
            rd = wf_field(w, 1u, p)->xyz;
            bounce = as_type<uint>(wf_field(w, 2u, p)->w) & 0xFFFu; // wf_store's info
            if (K_HAS2(K_FEAT2_LIGHT_PATH)) { // the Light Path bits, in ctx (wf_load)
                PathState t;
                t.bounce = bounce;
                t.lp = w.ctx[p].w & 0xFFu;
                excl = ray_excl(t);
            }
            if (K_HAS2(K_FEAT2_SELF)) {
                uint4 v = w.self[p];
                self.inst = v.x;
                self.prim = v.y;
                self.time = as_type<float>(v.z);
            }
        }
        Hit h;
        bool found;
        if (wf_sss_exit(w, wp, p)) {
            // Subsurface exit: k_wf_shade stored the hit.
            h = wf_load_hit(w, p, self.time);
            found = true;
        } else {
            found = kp.num_instances > 0u &&
                    intersect_closest(sc, accel, ro, rd, bounce == 0u ? camera_clip_tmax(kp.cam, ro, rd) : K_RAY_INF,
                                      bounce == 0u ? K_MASK_CAMERA : bounce_mask(excl), h, self);
            w.hit[p] = float4(h.t, h.u, h.v, as_type<float>(h.instance));
            w.hit_prim[p] = found ? h.prim : K_WF_NO_HIT;
        }
        // A caustic receiver's walk runs in k_wf_mnee, over these paths only (Cycles'
        // intersect_closest queues DEVICE_KERNEL_INTEGRATOR_INTERSECT_MNEE): walks are long and
        // rare, and alone in their SIMD groups they keep them busy.
        if (K_HAS2(K_FEAT2_MNEE) && kp.use_caustics != 0u && found &&
            (sc.instances[h.instance].pad2 & K_VIS_CAUSTIC_RECEIVER) != 0u)
            w.queue_mnee[atomic_fetch_add_explicit(&w.counters[K_WF_COUNT_MNEE], 1u, memory_order_relaxed)] = p;
        if (wp.sort != 0u) {
            uint key = wp.num_keys - 1u;
            if (found) {
                KMesh mesh = sc.meshes[sc.instances[h.instance].mesh];
                key = min(sc.materials[sc.tri_material[mesh.first_triangle + h.prim]].shade_class, wp.num_keys - 2u);
            }
            w.key[p] = key;
            atomic_fetch_add_explicit(&hist[key], 1u, memory_order_relaxed);
        }
    }
    if (wp.sort != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < wp.num_keys) {
            uint n = atomic_load_explicit(&hist[lid], memory_order_relaxed);
            if (n > 0u)
                atomic_fetch_add_explicit(&w.counters[K_WF_KEY_COUNTS + lid], n, memory_order_relaxed);
        }
    }
}

// Exclusive prefix sum of the key counts into key ranges, and each key's
// indirect dispatch size; clears the counts for the next iteration. One
// thread: there are few keys.
kernel void k_wf_sort_prefix(constant WfState& w [[buffer(4)]],
                             constant WavefrontParams& wp [[buffer(5)]],
                             device MTLDispatchThreadgroupsIndirectArguments* args [[buffer(7)]])
{
    uint sum = 0u;
    for (uint k = 0u; k < wp.num_keys; k++) {
        uint n = atomic_load_explicit(&w.counters[K_WF_KEY_COUNTS + k], memory_order_relaxed);
        atomic_store_explicit(&w.counters[K_WF_KEY_OFFSETS + k], sum, memory_order_relaxed);
        atomic_store_explicit(&w.counters[K_WF_KEY_START + k], sum, memory_order_relaxed);
        atomic_store_explicit(&w.counters[K_WF_KEY_COUNTS + k], 0u, memory_order_relaxed);
        device MTLDispatchThreadgroupsIndirectArguments& a = args[K_WF_ARGS_KEY0 + k];
        a.threadgroupsPerGrid[0] = (n + K_WF_TG - 1u) / K_WF_TG;
        a.threadgroupsPerGrid[1] = 1u;
        a.threadgroupsPerGrid[2] = 1u;
        sum += n;
    }
}

// Writes the input queue to queue_sorted grouped by key: each threadgroup
// counts its keys, reserves one range per key, then fills it.
kernel void k_wf_sort_scatter(uint i [[thread_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]],
                              constant WfState& w [[buffer(4)]],
                              constant WavefrontParams& wp [[buffer(5)]])
{
    threadgroup atomic_uint local_count[K_WF_MAX_KEYS];
    threadgroup uint base[K_WF_MAX_KEYS];
    if (lid < K_WF_MAX_KEYS)
        atomic_store_explicit(&local_count[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint qin = wp.in_queue == 0u ? K_WF_COUNT_A : K_WF_COUNT_B;
    bool active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
    uint p = 0u, key = 0u, slot = 0u;
    if (active) {
        p = wf_queued_path(w, wp, i);
        key = w.key[p];
        slot = atomic_fetch_add_explicit(&local_count[key], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < wp.num_keys) {
        uint n = atomic_load_explicit(&local_count[lid], memory_order_relaxed);
        base[lid] = n > 0u ? atomic_fetch_add_explicit(&w.counters[K_WF_KEY_OFFSETS + lid], n, memory_order_relaxed) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active)
        w.queue_sorted[base[key] + slot] = p;
}

// Unsorted: the whole input queue. Sorted: the range of key `key`.
kernel void k_wf_shade(uint i [[thread_position_in_grid]],
                       constant KernelParams& kp [[buffer(0)]],
                       constant KernelScene& scene [[buffer(1)]],
                       K_ACCEL_PARAM,
                       constant WfState& w [[buffer(4)]],
                       constant WavefrontParams& wp [[buffer(5)]],
                       constant uint& key [[buffer(6)]],
                       device float4* film_passes [[buffer(8)]],
                       device const uint* active_list [[buffer(10)]])
{
    K_ACCEL_INIT
    uint out = wp.in_queue == 0u ? K_WF_COUNT_B : K_WF_COUNT_A;
    bool active;
    uint p = 0u;
    if (wp.sort != 0u) {
        uint start = atomic_load_explicit(&w.counters[K_WF_KEY_START + key], memory_order_relaxed);
        uint end = atomic_load_explicit(&w.counters[K_WF_KEY_OFFSETS + key], memory_order_relaxed);
        active = i < end - start;
        if (active)
            p = w.queue_sorted[start + i];
    } else {
        uint qin = wp.in_queue == 0u ? K_WF_COUNT_A : K_WF_COUNT_B;
        active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
        if (active)
            p = wf_queued_path(w, wp, i);
    }
    bool alive = false, shadow = false, walk = false;
    if (active) {
        KernelScene sc = scene;
        KernelParams lp = kp;
        PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
        if (wp.first != 0u)
            path_volume_stack_init(lp, sc, accel, ps); // a new camera path's media
        Hit h = wf_load_hit(w, p, ps.self.time);
        ShadowRay sh, sh2; // sh2: Fast GI only, which runs on render_sample
        PassSample po;
        SssWalk sw;
        const MneePre pre = K_HAS2(K_FEAT2_MNEE) && lp.use_caustics != 0u && h.prim != K_WF_NO_HIT &&
                                    (sc.instances[h.instance].pad2 & K_VIS_CAUSTIC_RECEIVER) != 0u
                                ? wf_load_mnee(w, p)
                                : mnee_pre_none();
        alive = path_shade<false>(lp, sc, accel, ps, h.prim != K_WF_NO_HIT, h, sh, sh2, po, sw, pre);
        walk = wf_store_walk_start(w, p, ps, alive, sw);
        wf_write_passes(kp, wp, film_passes, active_list, p, po);
        wf_store_shaded(w, p, ps, alive);
        shadow = shadow_ray_valid(sh);
        if (shadow)
            wf_store_shadow(w, p, sh);
    }
    wf_append(wp.in_queue == 0u ? w.queue_b : w.queue_a, &w.counters[out], alive && !walk, p);
    wf_append(w.queue_shadow, &w.counters[K_WF_COUNT_SHADOW], shadow, p);
    if (K_HAS(K_FEAT_SSS))
        wf_append(w.queue_sss_a, &w.counters[K_WF_COUNT_SSS_A], walk, p);
}

// Shadow caustics ahead of shading (Cycles' integrator_intersect_mnee, its own kernel so the
// walk's code and registers stay out of k_wf_shade): each path k_wf_intersect queued (a hit
// on a caustic receiver) gets its light sample and manifold walk (mnee_precompute), stored
// for k_wf_shade.
kernel void k_wf_mnee(uint i [[thread_position_in_grid]],
                      constant KernelParams& kp [[buffer(0)]],
                      constant KernelScene& scene [[buffer(1)]],
                      K_ACCEL_PARAM,
                      constant WfState& w [[buffer(4)]],
                      constant WavefrontParams& wp [[buffer(5)]],
                      device const uint* active_list [[buffer(10)]])
{
    K_ACCEL_INIT
    if (i >= atomic_load_explicit(&w.counters[K_WF_COUNT_MNEE], memory_order_relaxed))
        return;
    uint p = w.queue_mnee[i];
    KernelScene sc = scene;
    KernelParams lp = kp;
    PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
    Hit h = wf_load_hit(w, p, ps.self.time);
    wf_store_mnee(w, p, mnee_precompute(lp, sc, accel, ps, h));
}

// Fused variant of k_wf_intersect + k_wf_shade (no sorting): traces the
// queued path's ray and shades the hit in one thread.
kernel void k_wf_trace_shade(uint i [[thread_position_in_grid]],
                             constant KernelParams& kp [[buffer(0)]],
                             constant KernelScene& scene [[buffer(1)]],
                             K_ACCEL_PARAM,
                             constant WfState& w [[buffer(4)]],
                             constant WavefrontParams& wp [[buffer(5)]],
                             device float4* film_passes [[buffer(8)]],
                             device const uint* active_list [[buffer(10)]])
{
    K_ACCEL_INIT
    uint qin = wp.in_queue == 0u ? K_WF_COUNT_A : K_WF_COUNT_B;
    uint out = wp.in_queue == 0u ? K_WF_COUNT_B : K_WF_COUNT_A;
    bool active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
    uint p = active ? wf_queued_path(w, wp, i) : 0u;
    bool alive = false, shadow = false, walk = false;
    if (active) {
        KernelScene sc = scene;
        KernelParams lp = kp;
        PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
        if (wp.first != 0u)
            path_volume_stack_init(lp, sc, accel, ps); // a new camera path's media
        Hit h;
        bool found;
        if (K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u) {
            h = wf_load_hit(w, p, ps.self.time);
            found = true;
        } else {
            found = kp.num_instances > 0u && intersect_closest(sc, accel, ps.ro, ps.rd, path_tmax(kp, ps),
                                                               ps.bounce == 0u ? K_MASK_CAMERA : bounce_mask(ray_excl(ps)), h, ps.self);
        }
        ShadowRay sh, sh2; // sh2: Fast GI only, which runs on render_sample
        PassSample po;
        SssWalk sw;
        alive = path_shade(lp, sc, accel, ps, found, h, sh, sh2, po, sw);
        walk = wf_store_walk_start(w, p, ps, alive, sw);
        wf_write_passes(kp, wp, film_passes, active_list, p, po);
        wf_store_shaded(w, p, ps, alive);
        shadow = shadow_ray_valid(sh);
        if (shadow)
            wf_store_shadow(w, p, sh);
    }
    wf_append(wp.in_queue == 0u ? w.queue_b : w.queue_a, &w.counters[out], alive && !walk, p);
    wf_append(w.queue_shadow, &w.counters[K_WF_COUNT_SHADOW], shadow, p);
    if (K_HAS(K_FEAT_SSS))
        wf_append(w.queue_sss_a, &w.counters[K_WF_COUNT_SSS_A], walk, p);
}

// One subsurface round (kernel/wavefront.h): continues each queued walk
// for wf_sss_budget(round) bounces. Runs after k_wf_shadow, which may add
// to the radiance stored with the path.
kernel void k_wf_sss(uint i [[thread_position_in_grid]],
                     constant KernelParams& kp [[buffer(0)]],
                     constant KernelScene& scene [[buffer(1)]],
                     K_ACCEL_PARAM,
                     constant WfState& w [[buffer(4)]],
                     constant WavefrontParams& wp [[buffer(5)]],
                     constant uint& round [[buffer(6)]])
{
    K_ACCEL_INIT
    bool from_a = (round & 1u) == 0u;
    uint qin = from_a ? K_WF_COUNT_SSS_A : K_WF_COUNT_SSS_B;
    bool active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
    uint p = active ? (from_a ? w.queue_sss_a : w.queue_sss_b)[i] : 0u;
    bool alive = false, walking = false;
    if (active) {
        KernelScene sc = scene;
        PathState ps = wf_load(w, p);
        SssWalk sw = wf_load_walk(w, p);
        Hit h;
        alive = path_subsurface(sc, accel, ps, sw, wf_sss_budget(round), h);
        walking = alive && (ps.flags & K_PATH_SSS_WALK) != 0u;
        if (walking) {
            wf_store(w, p, ps);
            w.hit[p].w = sw.opposite_distance;
            w.hit_prim[p] = sw.bounce | (sw.have_opposite_interface << 16u);
        } else if (alive) {
            wf_store(w, p, ps);
            wf_store_sss_exit(w, p, ps, true, h);
        }
        // A walk that ended its path leaves the stored radiance as it is.
    }
    uint out = wp.in_queue == 0u ? K_WF_COUNT_B : K_WF_COUNT_A;
    wf_append(wp.in_queue == 0u ? w.queue_b : w.queue_a, &w.counters[out], alive && !walking, p);
    wf_append(from_a ? w.queue_sss_b : w.queue_sss_a, &w.counters[from_a ? K_WF_COUNT_SSS_B : K_WF_COUNT_SSS_A],
              walking, p);
}

// Adds a finished shadow ray's light to its path.
inline void wf_shadow_add(KernelParams kp, WfState w, uint p, ShadowRay sh, float3 T)
{
    float3 add = shadow_ray_add(kp, sh, T);
    if (max3(add) > 0.0f)
        *wf_field(w, 3u, p) += float4(add, 0.0f);
}

// Shadow round `round` (kernel/wavefront.h), first half: Cycles'
// intersect_shadow. Round 0 takes the rays path_shade queued and tests
// them against opaque geometry; rays without transparent surfaces or media
// to cross end here. Then the next K_WF_SH_HITS transparent hits are found
// and stored, unshaded, for k_wf_shadow_shade.
kernel void k_wf_shadow_isect(uint i [[thread_position_in_grid]],
                              constant KernelParams& kp [[buffer(0)]],
                              constant KernelScene& scene [[buffer(1)]],
                              K_ACCEL_PARAM,
                              constant WfState& w [[buffer(4)]],
                              constant WavefrontParams& wp [[buffer(5)]],
                              constant uint& round [[buffer(6)]])
{
    K_ACCEL_INIT
    uint qin = round == 0u ? K_WF_COUNT_SHADOW : K_WF_COUNT_SH_CONT;
    bool active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
    uint p = active ? (round == 0u ? w.queue_shadow : w.queue_sh_cont)[i] : 0u;
    bool shade = false;
    if (active) {
        KernelScene sc = scene;
        KernelParams lp = kp;
        ShadowRay sh = wf_load_shadow(w, p);
        const bool vols = has_volumes(lp);
        const bool alpha = (K_HAS(K_FEAT_ALPHA) || K_HAS(K_FEAT_CL_EXTRA)) && lp.has_alpha != 0u;
        ShadowWalk sw;
        uint found;
        bool miss, go = true;
        if (round == 0u) {
            // shadow_ray_T's first query.
            if (intersect_any(sc, accel, sh.o, sh.dir, sh.tmax, vols || alpha ? K_MASK_SHADOW_OPAQUE : K_MASK_SHADOW_ALL,
                              sh.self))
                go = false;
            else if (!vols && !alpha) {
                wf_shadow_add(lp, w, p, sh, one3());
                go = false;
            }
            sw = shadow_walk_begin(sh);
        } else {
            sw = wf_load_walk_shadow(w, p, sh, found, miss);
        }
        if (go) {
            // The hits from sw.o on, as shadow_transmittance's loop finds them.
            float3 o = sw.o;
            float tmax = sw.tmax;
            RaySelf self = sw.self;
            const uint mask = shadow_walk_mask(vols);
            found = 0u;
            miss = false;
            for (uint k = 0u; k < K_WF_SH_HITS; k++) {
                Hit h;
                if (!intersect_closest(sc, accel, o, sh.dir, tmax, mask, h, self)) {
                    miss = true;
                    break;
                }
                w.sh_hit[k * wp.pool + p] = float4(h.t, h.u, h.v, as_type<float>(h.instance));
                w.sh_hit_prim[k * wp.pool + p] = h.prim;
                found++;
                Surface s = surface_from_hit(sc, h, o, sh.dir);
                o = offset_surface(s, -s.ng);
                self = ray_self_of(s);
                tmax -= h.t;
                if (!(tmax > 0.0f))
                    break;
            }
            if (found == 0u && !vols) {
                wf_shadow_add(lp, w, p, sh, sw.T); // nothing more to cross
            } else {
                wf_store_walk_shadow(w, p, sw, found, miss);
                shade = true;
            }
        }
    }
    wf_append(w.queue_sh_shade, &w.counters[K_WF_COUNT_SH_SHADE], shade, p);
}

// Second half: Cycles' shade_shadow. Crosses the stored hits in order (and
// the media between them); a ray with more to cross goes to the next
// round, except in the last, which finishes it here.
kernel void k_wf_shadow_shade(uint i [[thread_position_in_grid]],
                              constant KernelParams& kp [[buffer(0)]],
                              constant KernelScene& scene [[buffer(1)]],
                              K_ACCEL_PARAM,
                              constant WfState& w [[buffer(4)]],
                              constant WavefrontParams& wp [[buffer(5)]],
                              constant uint& round [[buffer(6)]])
{
    K_ACCEL_INIT
    bool active = i < atomic_load_explicit(&w.counters[K_WF_COUNT_SH_SHADE], memory_order_relaxed);
    uint p = active ? w.queue_sh_shade[i] : 0u;
    bool more = false;
    if (active) {
        KernelScene sc = scene;
        KernelParams lp = kp;
        ShadowRay sh = wf_load_shadow(w, p);
        const bool vols = has_volumes(lp);
        uint found;
        bool miss;
        ShadowWalk sw = wf_load_walk_shadow(w, p, sh, found, miss);
        uint r = K_SHW_CONTINUE;
        for (uint k = 0u; k < found && r == K_SHW_CONTINUE; k++) {
            float4 hv = w.sh_hit[k * wp.pool + p];
            Hit h;
            h.t = hv.x;
            h.u = hv.y;
            h.v = hv.z;
            h.instance = as_type<uint>(hv.w);
            h.prim = w.sh_hit_prim[k * wp.pool + p];
            h.time = sh.self.time;
            r = shadow_walk_hit<K_NODE_MASK_SHADOW>(sc, accel, lp.cam, sh, vols, sw, h);
        }
        if (r == K_SHW_CONTINUE && miss) {
            shadow_walk_miss(sc, accel, lp.cam, sh, vols, sw);
            r = K_SHW_DONE;
        }
        if (r == K_SHW_CONTINUE && round + 1u >= wp.shadow_rounds) {
            // Out of rounds: the rest of the ray here, as shadow_transmittance.
            const uint mask = shadow_walk_mask(vols);
            while (r == K_SHW_CONTINUE) {
                Hit h;
                if (!intersect_closest(sc, accel, sw.o, sh.dir, sw.tmax, mask, h, sw.self)) {
                    shadow_walk_miss(sc, accel, lp.cam, sh, vols, sw);
                    r = K_SHW_DONE;
                } else
                    r = shadow_walk_hit<K_NODE_MASK_SHADOW>(sc, accel, lp.cam, sh, vols, sw, h);
            }
        }
        if (r == K_SHW_DONE) {
            wf_shadow_add(lp, w, p, sh, sw.T);
        } else {
            wf_store_shadow_resume(w, p, sw);
            wf_store_walk_shadow(w, p, sw, 0u, false);
            more = true;
        }
    }
    wf_append(w.queue_sh_cont, &w.counters[K_WF_COUNT_SH_CONT], more, p);
}

kernel void k_wf_accum(uint pix [[thread_position_in_grid]],
                       constant KernelParams& kp [[buffer(0)]],
                       device float4* accum [[buffer(2)]],
                       constant WfState& w [[buffer(4)]],
                       constant WavefrontParams& wp [[buffer(5)]],
                       device float4* aux [[buffer(9)]],
                       device const uint* active_list [[buffer(10)]])
{
    if (pix >= wp.num_pixels)
        return;
    float3 sum = float3(0.0f), half_sum = float3(0.0f);
    for (uint k = 0u; k < wp.samples; k++) {
        float3 L = wf_field(w, 3u, k * wp.num_pixels + pix)->xyz;
        sum += L;
        if (((kp.sample_offset + k) & 1u) == 0u)
            half_sum += L;
    }
    uint out = wf_pixel(wp, active_list, pix);
    accum[out] += float4(sum, float(wp.samples));
    if (kp.adaptive != 0u)
        aux[out] += float4(half_sum * 2.0f, 0.0f);
}

struct DisplayVertex {
    float4 position [[position]];
    float2 uv;
};

vertex DisplayVertex k_display_vs(uint vid [[vertex_id]])
{
    float2 p = float2(float((vid << 1u) & 2u), float(vid & 2u));
    DisplayVertex o;
    o.position = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = float2(p.x, 1.0f - p.y);
    return o;
}

// Display-linear output (kernel/display.h). The drawable is either an sRGB
// format, which encodes on write, or extended-linear float16 for EDR.
fragment float4 k_display_fs(DisplayVertex in [[stage_in]],
                             constant DisplayParams& dp [[buffer(0)]],
                             const device float4* accum [[buffer(1)]],
                             const device float4* lut [[buffer(2)]])
{
    uint x = min(uint(in.uv.x * float(dp.width)), dp.width - 1u);
    uint y = min(uint(in.uv.y * float(dp.height)), dp.height - 1u);
    float4 a = accum[y * dp.width + x];
    float3 c = view_transform(dp, lut, a.xyz / max(a.w, 1.0f));
    return float4(c, 1.0f);
}
