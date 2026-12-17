// Random-walk subsurface scattering, ported from Cycles 5.2
// (closure/bssrdf.h, integrator/subsurface.h, subsurface_random_walk.h).
//
// The Principled BSDF's subsurface lobe (Bsdf::sss_*) is picked like any
// other lobe. When it is, the path refracts into the object through a GGX
// interface (subsurface_entry_bounce, kernel/bssrdf.h), random-walks through a homogeneous
// medium whose coefficients come from the surface albedo and radius
// (Christensen / van de Hulst remaps; Dwivedi guiding towards the entry
// surface and, when found, the opposite one), and leaves at the first
// surface of the same object it reaches. The exit vertex is shaded as a
// white Lambert surface (kernel/integrator.h, K_PATH_SSS_EXIT).
//
// Walk rays see only the object walked in (intersect_local, like Cycles'
// local BVH query). Difference from Cycles: the entry ray starts at an
// offset point instead of excluding the entry triangle.
//
// Walk lengths have a long tail (`subsurface` scene: 14 bounces on
// average, 5% over 64, some at the 256 cap), so the wavefront integrator
// walks in a stage of its own, k_wf_sss, a few bounces per round with the
// unfinished walks compacted between rounds; the megakernel walks in one
// go. Both run subsurface_walk_steps, so the results are the same.
//
// Requires KG_PARAMS / KG_ARGS and intersect_local (scene_data.h).

#ifndef PARHELION_KERNEL_SUBSURFACE_H
#define PARHELION_KERNEL_SUBSURFACE_H

#include "bssrdf.h"
#include "rng.h"

K_NAMESPACE_BEGIN

#define K_SSS_MAX_BOUNCES 256u
#define K_SSS_SIMILARITY_LEVEL 9u
#define K_SSS_THROUGHPUT_EPSILON 1e-6f

K_INLINE float3 exp3(float3 v) { return make_float3(exp(v.x), exp(v.y), exp(v.z)); }

// ---------------------------------------------------------------- medium

// Christensen 2015 / Chiang 2016 fit: surface albedo -> single-scattering
// albedo for anisotropy g, and extinction from the mean free path d.
K_INLINE void subsurface_remap_christensen(float albedo, float d, float g, K_OUT(float) sigma_t,
                                           K_OUT(float) alpha)
{
    float g2 = g * g, g3 = g2 * g, g4 = g3 * g, g5 = g4 * g, g6 = g5 * g, g7 = g6 * g;
    float A = 1.8260523782f + -1.28451056436f * g + -1.79904629312f * g2 + 9.19393289202f * g3 +
              -22.8215585862f * g4 + 32.0234874259f * g5 + -23.6264803333f * g6 + 7.21067002658f * g7;
    float B = 4.98511194385f +
              0.127355959438f * exp(31.1491581433f * g + -201.847017512f * g2 + 841.576016723f * g3 +
                                    -2018.09288505f * g4 + 2731.71560286f * g5 + -1935.41424244f * g6 +
                                    559.009054474f * g7);
    float C = 1.09686102424f + -0.394704063468f * g + 1.05258115941f * g2 + -8.83963712726f * g3 +
              28.8643230661f * g4 + -46.8802913581f * g5 + 38.5402837518f * g6 + -12.7181042538f * g7;
    float D = 0.496310210422f + 0.360146581622f * g + -2.15139309747f * g2 + 17.8896899217f * g3 +
              -55.2984010333f * g4 + 82.065982243f * g5 + -58.5106008578f * g6 + 15.8478295021f * g7;
    float E = 4.23190299701f +
              0.00310603949088f * exp(76.7316253952f * g + -594.356773233f * g2 + 2448.8834203f * g3 +
                                      -5576.68528998f * g4 + 7116.60171912f * g5 + -4763.54467887f * g6 +
                                      1303.5318055f * g7);
    float F = 2.40602999408f + -2.51814844609f * g + 9.18494908356f * g2 + -79.2191708682f * g3 +
              259.082868209f * g4 + -403.613804597f * g5 + 302.85712436f * g6 + -87.4370473567f * g7;
    float blend = pow(albedo, 0.25f);
    float a = (1.0f - blend) * A * pow(atan(B * albedo), C) + blend * D * pow(atan(E * albedo), F);
    alpha = kclamp(a, 0.0f, 0.999999f);
    sigma_t = (1.0f / max(d, 1e-16f)) / (1.0f - g);
}

// d'Eon, "A Hitchhiker's Guide to Multiple Scattering", eq. 53.7.
K_INLINE void subsurface_remap_van_de_hulst(float color, float radius, float g, K_OUT(float) sigma_t,
                                            K_OUT(float) alpha)
{
    float s = 4.20863f * color - sqrt(9.59217f + 41.6808f * color + 17.7126f * color * color) + 4.09712f;
    float s_sq = s * s;
    float den = 1.0f - g * s_sq;
    float a = den != 0.0f ? (1.0f - s_sq) / den : 0.0f;
    alpha = kclamp(a, 0.0f, 0.999999f);
    sigma_t = 1.0f / max(radius, 1e-16f);
}

K_INLINE void subsurface_remap(float albedo, float radius, float g, bool van_de_hulst, K_OUT(float) sigma_t,
                               K_OUT(float) alpha)
{
    if (van_de_hulst)
        subsurface_remap_van_de_hulst(albedo, radius, g, sigma_t, alpha);
    else
        subsurface_remap_christensen(albedo, radius, g, sigma_t, alpha);
}

K_INLINE float eval_phase_dwivedi(float v, float phase_log, float cos_theta)
{
    return 1.0f / ((v - cos_theta) * phase_log);
}

K_INLINE float sample_phase_dwivedi(float v, float phase_log, float u)
{
    return v - (v + 1.0f) * exp(-u * phase_log);
}

K_INLINE float diffusion_length_dwivedi(float alpha)
{
    return 1.0f / sqrt(1.0f - pow(alpha, 2.44294f - 0.0215813f * alpha + 0.578637f / alpha));
}

// Direction at angle acos(cos_theta) around D, azimuth 2 pi u.
K_INLINE float3 direction_from_cosine(float3 D, float cos_theta, float u)
{
    float sin_theta = sqrt(max(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * K_PI * u;
    float3 T, B;
    make_basis(D, T, B);
    return T * (sin_theta * cos(phi)) + B * (sin_theta * sin(phi)) + D * cos_theta;
}

K_INLINE float phase_hg(float cos_theta, float g)
{
    if (fabs(g) < 1e-3f)
        return 0.25f * K_INV_PI;
    float fac = 1.0f + g * (g - 2.0f * cos_theta);
    return (1.0f - g * g) / (4.0f * K_PI * fac * sqrt(max(fac, 0.0f)));
}

K_INLINE float3 phase_hg_sample(float3 D, float g, float u1, float u2, K_OUT(float) pdf)
{
    float cos_theta = 1.0f - 2.0f * u1;
    if (fabs(g) >= 1e-3f) {
        float k = (1.0f - g * g) / (1.0f - g * cos_theta);
        cos_theta = (1.0f + g * g - k * k) / (2.0f * g);
    }
    pdf = phase_hg(cos_theta, g);
    return direction_from_cosine(D, cos_theta, u2);
}

K_INLINE float3 subsurface_walk_pdf(float3 sigma_t, float t, bool hit, K_OUT(float3) transmittance)
{
    float3 T = exp3(sigma_t * -t);
    transmittance = T;
    return hit ? T : sigma_t * T;
}

// Walk state that is not in the path state. The walk runs in the path's
// own fields: ps.ro is the walk position, ps.rd its direction,
// ps.throughput its throughput and ps.rng its random numbers, so the
// wavefront integrator can stop a walk after some bounces, store it and
// resume it in another dispatch (kernel/wavefront.h, k_wf_sss) with the
// same result as walking in one go.
struct SssWalk {
    float3 P;          // entry point
    float3 N;          // entry normal (Cycles' sd->N, the guiding axis)
    float3 sigma_t;
    float3 alpha;      // single-scattering albedo, at least 0.2
    float anisotropy;
    float opposite_distance;
    uint bounce;       // bounces done
    uint have_opposite_interface;
    uint instance;     // the object walked in
    uint disk;         // Christensen-Burley disk probe instead of a walk: 1, or 2 if the entry was backfacing
    float time;        // the path's shutter time (set by path_subsurface from RaySelf::time)
};

#define K_SSS_RUNNING 0u // bounce budget used up, walk not finished
#define K_SSS_EXIT 1u    // reached the surface: `exit_hit`
#define K_SSS_LOST 2u    // absorbed, or out of bounces: the path ends

// Starts the walk. `P` is the entry point, `o` the ray origin just inside
// it, `D` the entry direction. `throughput` is the path throughput times
// the lobe weight. Returns false if the walk cannot start. Sets ps-style
// walk fields pos = o and dir = D, and turns `throughput` into the walk's.
K_INLINE bool subsurface_walk_setup(Bsdf b, float3 P, float3 o, float3 D, uint inst, K_OUT(float3) pos,
                                    K_OUT(float3) dir, K_OUT(float3) throughput, K_OUT(SssWalk) w)
{
    float anisotropy = b.sss_aniso;
    // Cycles' Random Walk always uses the van de Hulst remap; skin and
    // legacy use Christensen's unless the anisotropy is negative.
    bool van_de_hulst = b.sss_method == K_SSS_METHOD_RANDOM_WALK || anisotropy < 0.0f;

    float st0, st1, st2, a0, a1, a2;
    subsurface_remap(b.sss_albedo.x, b.sss_radius.x, anisotropy, van_de_hulst, st0, a0);
    subsurface_remap(b.sss_albedo.y, b.sss_radius.y, anisotropy, van_de_hulst, st1, a1);
    subsurface_remap(b.sss_albedo.z, b.sss_radius.z, anisotropy, van_de_hulst, st2, a2);
    float3 alpha = make_float3(a0, a1, a2);
    // The throughput holds the lobe weight, which includes the albedo; the
    // walk adds it back through scattering.
    throughput = make_float3(b.sss_albedo.x != 0.0f ? throughput.x / b.sss_albedo.x : 0.0f,
                             b.sss_albedo.y != 0.0f ? throughput.y / b.sss_albedo.y : 0.0f,
                             b.sss_albedo.z != 0.0f ? throughput.z / b.sss_albedo.z : 0.0f);
    const float min_alpha = 0.2f;
    if (alpha.x < min_alpha) { throughput.x *= alpha.x / min_alpha; alpha.x = min_alpha; }
    if (alpha.y < min_alpha) { throughput.y *= alpha.y / min_alpha; alpha.y = min_alpha; }
    if (alpha.z < min_alpha) { throughput.z *= alpha.z / min_alpha; alpha.z = min_alpha; }
    if (diffusion_length_dwivedi(max3(alpha)) == 1.0f)
        return false;

    w.P = P;
    w.N = b.N_smooth;
    w.sigma_t = make_float3(st0, st1, st2);
    w.alpha = alpha;
    w.anisotropy = anisotropy;
    w.opposite_distance = 0.0f;
    w.bounce = 0u;
    w.have_opposite_interface = 0u;
    w.instance = inst;
    w.disk = 0u;
    pos = o;
    dir = D;
    return true;
}

// Runs at most `budget` bounces of the walk (all of them with
// K_SSS_MAX_BOUNCES). Returns K_SSS_RUNNING, K_SSS_EXIT (`exit_hit` is the
// exit, reached along `D`) or K_SSS_LOST.
K_INLINE uint subsurface_walk_steps(KG_PARAMS, K_OUT(Rng) rng, K_OUT(SssWalk) w, K_OUT(float3) pos,
                                    K_OUT(float3) D, K_OUT(float3) throughput, uint budget, K_OUT(Hit) exit_hit)
{
    // Derived from the stored state: the same values in every dispatch.
    float3 N = w.N, P = w.P;
    float3 sigma_t = w.sigma_t, alpha = w.alpha;
    float anisotropy = w.anisotropy;
    float3 sigma_s = sigma_t * alpha;
    float diffusion_length = diffusion_length_dwivedi(max3(alpha));
    float phase_log = log((diffusion_length + 1.0f) / (diffusion_length - 1.0f));
    float guided_fraction_org = 1.0f - max(0.5f, pow(fabs(anisotropy), 0.125f));
    // Similarity theory: past a few bounces, an isotropic medium with the
    // reduced scattering coefficient.
    float3 sigma_s_star = sigma_s * (1.0f - anisotropy);
    float3 sigma_t_star = sigma_t - sigma_s + sigma_s_star;
    bool have_opposite_interface = w.have_opposite_interface != 0u;
    float opposite_distance = w.opposite_distance;

    Hit h;
    h.t = 0.0f;
    h.u = 0.0f;
    h.v = 0.0f;
    h.instance = 0u;
    h.prim = 0u;
    uint end = min(w.bounce + budget, K_SSS_MAX_BOUNCES);
    uint bounce = w.bounce;
    uint status = K_SSS_LOST;
    for (; bounce < end; bounce++) {
        float g = anisotropy, guided_fraction = guided_fraction_org;
        float3 st = sigma_t, ss = sigma_s;
        if (bounce > K_SSS_SIMILARITY_LEVEL) {
            g = 0.0f;
            guided_fraction = 0.75f;
            st = sigma_t_star;
            ss = sigma_s_star;
        }

        // Colour channel, in proportion to throughput * albedo (MIS over
        // the three channels below).
        float3 cw = make_float3(fabs(throughput.x * alpha.x), fabs(throughput.y * alpha.y),
                                fabs(throughput.z * alpha.z));
        float csum = cw.x + cw.y + cw.z;
        float3 channel_pdf = (1.0f - csum) < 1.0f ? cw * (1.0f / csum) : make_float3(1.0f, 1.0f, 1.0f) * (1.0f / 3.0f);
        float rc = rng_next(rng);
        int channel = rc < channel_pdf.x ? 0 : (rc < channel_pdf.x + channel_pdf.y ? 1 : 2);
        float sample_sigma_t = f3_get(st, channel);
        float randt = rng_next(rng);

        float backward_fraction = 0.0f;
        float forward_pdf_factor = 0.0f, forward_stretching = 1.0f;
        float backward_pdf_factor = 0.0f, backward_stretching = 1.0f;

        if (bounce > 0u) {
            bool guided = rng_next(rng) < guided_fraction;
            bool guide_backward = false;
            if (have_opposite_interface) {
                float x = kclamp(dot(pos - P, -N), 0.0f, opposite_distance);
                backward_fraction = 1.0f / (1.0f + exp((opposite_distance - 2.0f * x) / diffusion_length));
                guide_backward = rng_next(rng) < backward_fraction;
            }
            float u1 = rng_next(rng);
            float u2 = rng_next(rng);
            float cos_theta, hg_pdf;
            if (guided) {
                cos_theta = sample_phase_dwivedi(diffusion_length, phase_log, u1);
                if (guide_backward)
                    cos_theta = -cos_theta;
                float3 newD = direction_from_cosine(N, cos_theta, u2);
                hg_pdf = phase_hg(dot(D, newD), g);
                D = newD;
            } else {
                float3 newD = phase_hg_sample(D, g, u1, u2, hg_pdf);
                cos_theta = dot(newD, N);
                D = newD;
            }
            float inv_2pi = 0.5f * K_INV_PI;
            forward_pdf_factor = inv_2pi * eval_phase_dwivedi(diffusion_length, phase_log, cos_theta) / hg_pdf;
            backward_pdf_factor = inv_2pi * eval_phase_dwivedi(diffusion_length, phase_log, -cos_theta) / hg_pdf;
            forward_stretching = 1.0f - cos_theta / diffusion_length;
            backward_stretching = 1.0f + cos_theta / diffusion_length;
            if (guided)
                sample_sigma_t *= guide_backward ? backward_stretching : forward_stretching;
        }

        float t = -log(1.0f - randt) / sample_sigma_t;
        // The first ray also looks for a nearby opposite side, to guide
        // later bounces towards it.
        float tmax = bounce == 0u ? max(t, 10.0f / min(st.x, min(st.y, st.z))) : t;
        bool hit = intersect_local(KG_ARGS, pos, D, tmax, w.instance, w.time, h);
        if (hit)
            tmax = h.t;
        if (bounce == 0u) {
            if (hit) {
                have_opposite_interface = true;
                opposite_distance = dot(pos + D * tmax - P, -N);
            }
            hit = tmax < t;
        }
        if (hit)
            t = tmax;
        pos += D * t;

        float3 transmittance;
        float3 pdf = subsurface_walk_pdf(st, t, hit, transmittance);
        if (bounce > 0u) {
            float3 unused;
            float3 guided_pdf = subsurface_walk_pdf(st * forward_stretching, t, hit, unused);
            if (have_opposite_interface) {
                float3 back_pdf = subsurface_walk_pdf(st * backward_stretching, t, hit, unused);
                guided_pdf = mix3(guided_pdf * forward_pdf_factor, back_pdf * backward_pdf_factor, backward_fraction);
            } else {
                guided_pdf *= forward_pdf_factor;
            }
            pdf = mix3(pdf, guided_pdf, guided_fraction);
        }
        throughput *= (hit ? transmittance : ss * transmittance) * (1.0f / dot(channel_pdf, pdf));

        if (hit) {
            status = K_SSS_EXIT;
            exit_hit = h;
            break;
        }
        if (max3(throughput) < K_SSS_THROUGHPUT_EPSILON)
            break;
        if (bounce + 1u == end && end < K_SSS_MAX_BOUNCES)
            status = K_SSS_RUNNING;
    }
    w.bounce = end; // read only when RUNNING
    w.have_opposite_interface = have_opposite_interface ? 1u : 0u;
    w.opposite_distance = opposite_distance;
    return status;
}

// ---------------------------------------------------------------- Christensen-Burley

// Christensen-Burley subsurface (Cycles' subsurface_disk.h, Apache-2.0):
// BSSRDF importance sampling by disk projection (King et al. 2013). One
// probe ray crosses a disk around the entry point along one of the three
// axes of its frame; a hit on the same object is the exit. Runs as a
// one-step walk (path_subsurface), so the wavefront stage handles it too.
// The SssWalk fields hold: N the entry's geometric normal (facing the
// incoming ray), sigma_t the profile radius (bssrdf_burley_radius).
K_INLINE void subsurface_disk_setup(float3 P, float3 Ng, float3 radius, uint inst, bool backfacing,
                                    K_OUT(SssWalk) w)
{
    w.P = P;
    w.N = Ng;
    w.sigma_t = radius;
    w.alpha = make_float3(0.0f, 0.0f, 0.0f);
    w.anisotropy = 0.0f;
    w.opposite_distance = 0.0f;
    w.bounce = 0u;
    w.have_opposite_interface = 0u;
    w.instance = inst;
    w.disk = backfacing ? 2u : 1u;
}

#define K_BSSRDF_MAX_HITS 4u

// Returns K_SSS_EXIT (`exit_hit`, reached at `pos` along `D`, which is the
// exit's outward geometric normal) or K_SSS_LOST. `throughput` gets the
// profile over its pdf; it already holds the lobe weight (with the albedo).
K_INLINE uint subsurface_disk(KG_PARAMS, K_OUT(Rng) rng, SssWalk w, K_OUT(float3) pos, K_OUT(float3) D,
                              K_OUT(float3) throughput, K_OUT(Hit) exit_hit)
{
    float u0 = rng_next(rng), u1 = rng_next(rng);
    // A random axis of the local frame, half the time the normal.
    float3 disk_N = w.N, disk_T, disk_B;
    make_basis(disk_N, disk_T, disk_B);
    float pick_N, pick_T, pick_B;
    if (u1 < 0.5f) {
        pick_N = 0.5f; pick_T = 0.25f; pick_B = 0.25f;
        u1 *= 2.0f;
    } else if (u1 < 0.75f) {
        float3 t = disk_N; disk_N = disk_T; disk_T = t;
        pick_N = 0.25f; pick_T = 0.5f; pick_B = 0.25f;
        u1 = (u1 - 0.5f) * 4.0f;
    } else {
        float3 t = disk_N; disk_N = disk_B; disk_B = t;
        pick_N = 0.25f; pick_T = 0.25f; pick_B = 0.5f;
        u1 = (u1 - 0.75f) * 4.0f;
    }
    float phi = 2.0f * K_PI * u1;
    float disk_r, disk_h;
    bssrdf_sample(w.sigma_t, u0, disk_r, disk_h);
    float3 o = w.P + disk_N * disk_h + (disk_T * cos(phi) + disk_B * sin(phi)) * disk_r;
    float3 rd = -disk_N;
    float tmax = 2.0f * disk_h;

    // Every hit on the object along the chord, keeping a uniform random
    // subset of at most K_BSSRDF_MAX_HITS (reservoir), as Cycles' local
    // query does. Each query restarts just past the previous hit.
    Hit hits[K_BSSRDF_MAX_HITS];
    uint num_hits = 0u;
    float t0 = 0.0f;
    float eps = 1e-5f * (max3(abs3(o)) + tmax);
    for (uint i = 0u; i < 16u && t0 < tmax; i++) {
        Hit h;
        if (!intersect_local(KG_ARGS, o + rd * t0, rd, tmax - t0, w.instance, w.time, h))
            break;
        h.t += t0;
        uint slot = num_hits < K_BSSRDF_MAX_HITS ? num_hits : uint(rng_next(rng) * float(num_hits + 1u));
        if (slot < K_BSSRDF_MAX_HITS)
            hits[slot] = h;
        num_hits++;
        t0 = h.t + eps;
    }
    uint n = min(num_hits, K_BSSRDF_MAX_HITS);
    if (n == 0u)
        return K_SSS_LOST;

    float pdf_disk = bssrdf_pdf(w.sigma_t, disk_r);
    float3 weights[K_BSSRDF_MAX_HITS];
    float3 ngs[K_BSSRDF_MAX_HITS];
    float sum_weights = 0.0f;
    for (uint k = 0u; k < n; k++) {
        Surface s = surface_from_hit(sc, hits[k], make_float3(0.0f, 0.0f, 0.0f), rd);
        float3 ng = s.backfacing ? -s.ng : s.ng; // the authored side
        if (w.disk == 2u)
            ng = -ng;
        // MIS over the three axes (power heuristic; pdf_N cancels).
        float pdf_N = pick_N * fabs(dot(disk_N, ng));
        float pdf_T = pick_T * fabs(dot(disk_T, ng));
        float pdf_B = pick_B * fabs(dot(disk_B, ng));
        float mis = pdf_N / (sqr(pdf_N) + sqr(pdf_T) + sqr(pdf_B));
        if (num_hits > K_BSSRDF_MAX_HITS)
            mis *= float(num_hits) / float(K_BSSRDF_MAX_HITS);
        float r = length(o + rd * hits[k].t - w.P);
        float3 wt = pdf_disk > 0.0f ? bssrdf_eval(w.sigma_t, r) * (mis / pdf_disk) : make_float3(0.0f, 0.0f, 0.0f);
        weights[k] = wt;
        ngs[k] = ng;
        sum_weights += avg3(abs3(wt));
    }
    if (sum_weights == 0.0f)
        return K_SSS_LOST;

    // One hit, in proportion to its weight.
    float rr = rng_next(rng) * sum_weights;
    float partial = 0.0f;
    for (uint k = 0u; k < n; k++) {
        float sw = avg3(abs3(weights[k]));
        float next = partial + sw;
        if (rr < next) {
            throughput *= weights[k] * (sum_weights / sw);
            exit_hit = hits[k];
            pos = o + rd * hits[k].t;
            D = ngs[k];
            return K_SSS_EXIT;
        }
        partial = next;
    }
    return K_SSS_LOST;
}

K_NAMESPACE_END

#endif
