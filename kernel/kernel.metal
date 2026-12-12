// Metal entry points. Everything above this file is shared with the CPU
// device; only the functions here and intersect_metal.h are MSL-specific.

#include "intersect_metal.h"
#include "integrator.h"
#include "wavefront.h"
#include "display.h"

// All of this dispatch's samples for pixel (x, y). With adaptive sampling,
// samples with an even global index also go to `aux` (times 2): Cycles'
// half buffer for the noise estimate (kernel/film/adaptive_sampling.h).
inline void render_pixel(KernelParams p, KernelScene sc, instance_acceleration_structure accel, uint x, uint y,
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
            total.dnormal += ps.dnormal;
            total.normal += ps.normal;
            if (p.sample_offset + s == 0u && ps.has_pos_depth != 0u) {
                total.pos_depth = ps.pos_depth;
                total.has_pos_depth = 1u;
            }
        }
    }

    // rgb = sum of radiance, a = sample count.
    uint idx = y * p.width + x;
    accum[idx] += float4(sum, float(p.num_samples));
    if (p.adaptive != 0u)
        aux[idx] += float4(half_sum * 2.0f, 0.0f);
    if (K_HAS(K_FEAT_PASSES) && p.passes != 0u) {
        device float4* fp = film_passes + idx * K_PASS_SLOTS;
        fp[K_PASS_SLOT_ALBEDO] += float4(total.albedo, 0.0f);
        fp[K_PASS_SLOT_DNORMAL] += float4(total.dnormal, 0.0f);
        fp[K_PASS_SLOT_NORMAL] += float4(total.normal, 0.0f);
        if (total.has_pos_depth != 0u)
            fp[K_PASS_SLOT_POSDEPTH] = total.pos_depth;
    }
}

kernel void k_render(uint2 gid [[thread_position_in_grid]],
                     constant KernelParams& kp [[buffer(0)]],
                     constant KernelScene& scene [[buffer(1)]], // table of array addresses
                     device float4* accum [[buffer(2)]],
                     instance_acceleration_structure accel [[buffer(3)]],
                     device float4* film_passes [[buffer(8)]],
                     device float4* aux [[buffer(9)]])
{
    if (gid.x >= kp.width || gid.y >= kp.height)
        return;
    render_pixel(kp, scene, accel, gid.x, gid.y, accum, film_passes, aux);
}

// Adaptive sampling: one thread per pixel of the active list.
kernel void k_render_active(uint i [[thread_position_in_grid]],
                            constant KernelParams& kp [[buffer(0)]],
                            constant KernelScene& scene [[buffer(1)]],
                            device float4* accum [[buffer(2)]],
                            instance_acceleration_structure accel [[buffer(3)]],
                            device float4* film_passes [[buffer(8)]],
                            device float4* aux [[buffer(9)]],
                            device const uint* active_list [[buffer(10)]],
                            device const uint* active_count [[buffer(11)]])
{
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
    float scale = 1.0f / I.w;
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
    if (which == K_WF_COUNT_SHADOW)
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
}

kernel void k_wf_intersect(uint i [[thread_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]],
                           constant KernelParams& kp [[buffer(0)]],
                           constant KernelScene& scene [[buffer(1)]],
                           instance_acceleration_structure accel [[buffer(3)]],
                           constant WfState& w [[buffer(4)]],
                           constant WavefrontParams& wp [[buffer(5)]],
                           device const uint* active_list [[buffer(10)]])
{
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
        if (wp.first != 0u) {
            KernelParams lp = kp;
            PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
            ro = ps.ro;
            rd = ps.rd;
        } else {
            ro = wf_field(w, 0u, p)->xyz;
            rd = wf_field(w, 1u, p)->xyz;
        }
        Hit h;
        bool found;
        if (wf_sss_exit(w, wp, p)) {
            // Subsurface exit: k_wf_shade stored the hit.
            h = wf_load_hit(w, p);
            found = true;
        } else {
            found = kp.num_instances > 0u && intersect_closest(sc, accel, ro, rd, K_RAY_INF, K_MASK_ALL, h);
            w.hit[p] = float4(h.t, h.u, h.v, as_type<float>(h.instance));
            w.hit_prim[p] = found ? h.prim : K_WF_NO_HIT;
        }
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
                       instance_acceleration_structure accel [[buffer(3)]],
                       constant WfState& w [[buffer(4)]],
                       constant WavefrontParams& wp [[buffer(5)]],
                       constant uint& key [[buffer(6)]],
                       device float4* film_passes [[buffer(8)]],
                       device const uint* active_list [[buffer(10)]])
{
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
        Hit h = wf_load_hit(w, p);
        ShadowRay sh;
        PassSample po;
        SssWalk sw;
        alive = path_shade(lp, sc, accel, ps, h.prim != K_WF_NO_HIT, h, sh, po, sw);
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

// Fused variant of k_wf_intersect + k_wf_shade (no sorting): traces the
// queued path's ray and shades the hit in one thread.
kernel void k_wf_trace_shade(uint i [[thread_position_in_grid]],
                             constant KernelParams& kp [[buffer(0)]],
                             constant KernelScene& scene [[buffer(1)]],
                             instance_acceleration_structure accel [[buffer(3)]],
                             constant WfState& w [[buffer(4)]],
                             constant WavefrontParams& wp [[buffer(5)]],
                             device float4* film_passes [[buffer(8)]],
                             device const uint* active_list [[buffer(10)]])
{
    uint qin = wp.in_queue == 0u ? K_WF_COUNT_A : K_WF_COUNT_B;
    uint out = wp.in_queue == 0u ? K_WF_COUNT_B : K_WF_COUNT_A;
    bool active = i < atomic_load_explicit(&w.counters[qin], memory_order_relaxed);
    uint p = active ? wf_queued_path(w, wp, i) : 0u;
    bool alive = false, shadow = false, walk = false;
    if (active) {
        KernelScene sc = scene;
        KernelParams lp = kp;
        PathState ps = wf_load_or_init(lp, sc.lut, w, wp, active_list, p);
        Hit h;
        bool found;
        if (K_HAS(K_FEAT_SSS) && (ps.flags & K_PATH_SSS_EXIT) != 0u) {
            h = wf_load_hit(w, p);
            found = true;
        } else {
            found = kp.num_instances > 0u && intersect_closest(sc, accel, ps.ro, ps.rd, K_RAY_INF, K_MASK_ALL, h);
        }
        ShadowRay sh;
        PassSample po;
        SssWalk sw;
        alive = path_shade(lp, sc, accel, ps, found, h, sh, po, sw);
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
                     instance_acceleration_structure accel [[buffer(3)]],
                     constant WfState& w [[buffer(4)]],
                     constant WavefrontParams& wp [[buffer(5)]],
                     constant uint& round [[buffer(6)]])
{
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

kernel void k_wf_shadow(uint i [[thread_position_in_grid]],
                        constant KernelParams& kp [[buffer(0)]],
                        constant KernelScene& scene [[buffer(1)]],
                        instance_acceleration_structure accel [[buffer(3)]],
                        constant WfState& w [[buffer(4)]])
{
    if (i >= atomic_load_explicit(&w.counters[K_WF_COUNT_SHADOW], memory_order_relaxed))
        return;
    uint p = w.queue_shadow[i];
    KernelScene sc = scene;
    KernelParams lp = kp;
    ShadowRay sh = wf_load_shadow(w, p);
    float3 add = shadow_ray_trace(lp, sc, accel, sh);
    if (max3(add) > 0.0f)
        *wf_field(w, 3u, p) += float4(add, 0.0f);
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
