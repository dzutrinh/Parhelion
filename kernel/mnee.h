// Manifold next event estimation: Cycles' kernel/integrator/mnee.h (v5.3.1, Apache-2.0),
// ported to Parhelion's scene and closure layout. Shadow caustics: direct light from a
// caustic light (Light > Shadow Caustics, World > Shadow Caustics) reaches a caustic
// receiver (Object > Receive Shadow Caustics) through up to MNEE_MAX_CAUSTIC_CASTERS
// refractive surfaces of caustic casters (Object > Cast Shadow Caustics): the seed path
// along the light sample is walked on the specular manifold with a Newton solver until
// each interface satisfies the (microfacet-perturbed) refraction constraint.
//
//   [1] Hanika, Droske, Fascione 2015, Manifold Next Event Estimation.
//   [2] Jakob, Marschner 2012, Manifold Exploration.
//   [3] Kaplanyan, Hanika, Dachsbacher 2014, The Natural-Constraint Representation of the
//       Path Space for Efficient Light Transport Simulation.
//
// Included by kernel/integrator.h (needs LightSample, Surface, material_eval,
// principled_setup, intersect_closest). Under K_FEAT2_MNEE and kp.use_caustics.
#ifndef PARHELION_KERNEL_MNEE_H
#define PARHELION_KERNEL_MNEE_H

// Inside kernel/integrator.h's namespace.

#define MNEE_MAX_ITERATIONS 64
#define MNEE_MAX_INTERSECTION_COUNT 10
#define MNEE_SOLVER_THRESHOLD 0.001f
#define MNEE_MINIMUM_STEP_SIZE 0.0001f
#define MNEE_MAX_CAUSTIC_CASTERS 6
#define MNEE_MIN_DISTANCE 0.001f
#define MNEE_MIN_PROGRESS_DISTANCE 0.0001f
#define MNEE_MIN_DETERMINANT 0.0001f
#define MNEE_PROJECTION_DISTANCE_MULTIPLIER 2.0f

// A 2x2 matrix, row-major (Cycles packs it in a float4: x y / z w).
struct Mat22 {
    float x, y, z, w;
};

K_INLINE Mat22 mat22(float x, float y, float z, float w)
{
    Mat22 m;
    m.x = x;
    m.y = y;
    m.z = z;
    m.w = w;
    return m;
}
K_INLINE float2 mat22_mul(Mat22 a, float2 b) { return make_float2(a.x * b.x + a.y * b.y, a.z * b.x + a.w * b.y); }
K_INLINE Mat22 mat22_mul(Mat22 a, Mat22 b)
{
    return mat22(a.x * b.x + a.y * b.z, a.x * b.y + a.y * b.w, a.z * b.x + a.w * b.z, a.z * b.y + a.w * b.w);
}
K_INLINE Mat22 mat22_sub(Mat22 a, Mat22 b) { return mat22(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
K_INLINE Mat22 mat22_neg(Mat22 a) { return mat22(-a.x, -a.y, -a.z, -a.w); }
K_INLINE float mat22_det(Mat22 m) { return m.x * m.w - m.y * m.z; }
// Cycles' mat22_inverse: the determinant, 0 (and inv untouched) when near singular.
K_INLINE float mat22_inverse(Mat22 m, K_OUT(Mat22) inv)
{
    float det = mat22_det(m);
    if (fabs(det) < MNEE_MIN_DETERMINANT)
        return 0.0f;
    float r = 1.0f / det;
    inv = mat22(m.w * r, -m.y * r, -m.z * r, m.x * r);
    return det;
}

// Cycles' ManifoldVertex: the local differential geometry at a caster vertex.
struct MnVertex {
    float3 p, dp_du, dp_dv; // position and tangent frame (orthonormal, about ng)
    float3 n, ng;           // interpolated (smooth) normal, geometric normal (authored side)
    float3 dn_du, dn_dv;    // normal derivatives in the tangent frame
    float p_err;            // Surface::p_err: ray origin offset for the triangle's size
    uint inst, prim;
    float u, v;             // barycentrics
    float eta;              // the closure's IOR on the authored side
    float2 n_offset;        // the sampled microfacet normal's slope (half-vector constraint offset)
    float2 constraint;
    Mat22 a, b, c;          // constraint derivatives w.r.t. the previous, this and the next vertex
};

// Cycles' mnee_setup_manifold_vertex, from a triangle hit. False if the hit is not a
// triangle of a mesh with smooth (vertex) normals: manifold walks need the differential
// geometry (Cycles' SHADER_SMOOTH_NORMAL test).
K_INLINE bool mnee_setup_vertex(KernelScene sc, Hit h, float eta, float2 n_offset, K_OUT(MnVertex) vtx)
{
    KInstance inst = instance_at(sc, h.instance, h.time);
    KMesh mesh = sc.meshes[inst.mesh];
    if ((mesh.flags & (K_MESH_CURVES | K_MESH_POINTS)) != 0u || (mesh.flags & K_MESH_HAS_NORMALS) == 0u)
        return false;
    uint tri = mesh.first_triangle + h.prim;
    uint i0 = sc.indices[tri * 3u + 0u] + mesh.first_vertex;
    uint i1 = sc.indices[tri * 3u + 1u] + mesh.first_vertex;
    uint i2 = sc.indices[tri * 3u + 2u] + mesh.first_vertex;
    const MeshTime mt = mesh_time(sc, mesh, inst.mesh, h.time);
    float3 o0 = vertex_at(sc, mt, i0), o1 = vertex_at(sc, mt, i1), o2 = vertex_at(sc, mt, i2);
    float3 p0 = xform_point(inst, o0), p1 = xform_point(inst, o1), p2 = xform_point(inst, o2);
    float3 n0 = normal_at(sc, mt, i0), n1 = normal_at(sc, mt, i1), n2 = normal_at(sc, mt, i2);
    if (!(dot(n0, n0) > 0.0f && dot(n1, n1) > 0.0f && dot(n2, n2) > 0.0f))
        return false;
    n0 = normalize(xform_normal(inst, n0));
    n1 = normalize(xform_normal(inst, n1));
    n2 = normalize(xform_normal(inst, n2));
    float w = 1.0f - h.u - h.v;

    float3 dp_du = p1 - p0;
    float3 dp_dv = p2 - p0;
    // Geometric normal; the object-space cross product carries a negative scale's flip
    // (Cycles' SD_OBJECT_NEGATIVE_SCALE).
    vtx.ng = normalize(xform_normal(inst, cross(o1 - o0, o2 - o0)));

    float3 nsum = n0 * w + n1 * h.u + n2 * h.v;
    float n_len = length(nsum);
    if (!(n_len > 0.0f))
        return false;
    vtx.n = nsum / n_len;
    // d/du [f(u)/|f(u)|] = [d/du f(u)]/|f(u)| - f(u)/|f(u)|^3 <f(u), d/du f(u)>.
    float inv_n_len = 1.0f / n_len;
    float3 dn_du = (n1 - n0) * inv_n_len;
    float3 dn_dv = (n2 - n0) * inv_n_len;
    dn_du -= vtx.n * dot(vtx.n, dn_du);
    dn_dv -= vtx.n * dot(vtx.n, dn_dv);

    // Orthonormalise (dp_du, dp_dv) by a linear map, applied to (dn_du, dn_dv) too.
    float inv_len_dp_du = 1.0f / length(dp_du);
    dp_du *= inv_len_dp_du;
    dn_du *= inv_len_dp_du;
    float dpdu_dot_dpdv = dot(dp_du, dp_dv);
    dp_dv -= dpdu_dot_dpdv * dp_du;
    dn_dv -= dpdu_dot_dpdv * dn_du;
    float inv_len_dp_dv = 1.0f / length(dp_dv);
    dp_dv *= inv_len_dp_dv;
    dn_dv *= inv_len_dp_dv;

    // A tangent frame consistent over the surface, and the same rotation of the normal
    // derivatives.
    lamp_orthonormals(vtx.ng, vtx.dp_du, vtx.dp_dv);
    float cos_theta = dot(dp_du, vtx.dp_du);
    float sin_theta = -dot(dp_dv, vtx.dp_du);
    vtx.dn_du = cos_theta * dn_du - sin_theta * dn_dv;
    vtx.dn_dv = sin_theta * dn_du + cos_theta * dn_dv;

    vtx.p = p0 * w + p1 * h.u + p2 * h.v;
    vtx.p_err = K_TRI_ERR_SCALE * max(max3(abs3(p0)), max(max3(abs3(p1)), max3(abs3(p2))));
    vtx.a = mat22(0.0f, 0.0f, 0.0f, 0.0f);
    vtx.c = vtx.a;
    vtx.b = mat22(1.0f, 0.0f, 0.0f, 1.0f);
    vtx.constraint = make_float2(0.0f, 0.0f);
    vtx.n_offset = n_offset;
    vtx.eta = eta;
    vtx.u = h.u;
    vtx.v = h.v;
    vtx.inst = h.instance;
    vtx.prim = h.prim;
    return true;
}

// A ray origin leaving vertex v on the side of direction d.
K_INLINE float3 mnee_offset(MnVertex v, float3 d)
{
    float3 n = dot(d, v.ng) >= 0.0f ? v.ng : -v.ng;
    return offset_ray(v.p + n * v.p_err, n);
}

// Cycles' mnee_compute_constraint_derivatives.
K_INLINE bool mnee_constraint_derivatives(uint count, K_THREAD MnVertex* vs, float3 surface_p, bool fixed_dir,
                                          float3 light_sample)
{
    for (uint vi = 0u; vi < count; vi++) {
        MnVertex v = vs[vi];

        float3 wi = (vi == 0u) ? surface_p - v.p : vs[vi - 1u].p - v.p;
        float ili = length(wi);
        if (ili < MNEE_MIN_DISTANCE)
            return false;
        ili = 1.0f / ili;
        wi *= ili;

        float3 wo = (vi == count - 1u) ? (fixed_dir ? light_sample : light_sample - v.p) : vs[vi + 1u].p - v.p;
        float ilo = length(wo);
        if (ilo < MNEE_MIN_DISTANCE)
            return false;
        ilo = 1.0f / ilo;
        wo *= ilo;

        // From inside: the inverse IOR.
        float eta = v.eta;
        if (dot(wi, v.ng) < 0.0f)
            eta = 1.0f / eta;

        float3 H = -(wi + eta * wo);
        float ilh = 1.0f / length(H);
        H *= ilh;
        ilo *= eta * ilh;
        ili *= ilh;

        // Local shading frame.
        float dp_du_dot_n = dot(v.dp_du, v.n);
        float3 s = v.dp_du - dp_du_dot_n * v.n;
        float inv_len_s = 1.0f / length(s);
        s *= inv_len_s;
        float3 t = cross(v.n, s);

        float3 dH_du, dH_dv;
        // With respect to the previous vertex.
        if (vi > 0u) {
            MnVertex vp = vs[vi - 1u];
            dH_du = (vp.dp_du - wi * dot(wi, vp.dp_du)) * ili;
            dH_dv = (vp.dp_dv - wi * dot(wi, vp.dp_dv)) * ili;
            dH_du -= H * dot(dH_du, H);
            dH_dv -= H * dot(dH_dv, H);
            dH_du = -dH_du;
            dH_dv = -dH_dv;
            v.a = mat22(dot(dH_du, s), dot(dH_dv, s), dot(dH_du, t), dot(dH_dv, t));
        }

        // With respect to this vertex.
        if (vi == count - 1u && fixed_dir) {
            dH_du = ili * (-v.dp_du + wi * dot(wi, v.dp_du));
            dH_dv = ili * (-v.dp_dv + wi * dot(wi, v.dp_dv));
        } else {
            dH_du = -v.dp_du * (ili + ilo) + wi * (dot(wi, v.dp_du) * ili) + wo * (dot(wo, v.dp_du) * ilo);
            dH_dv = -v.dp_dv * (ili + ilo) + wi * (dot(wi, v.dp_dv) * ili) + wo * (dot(wo, v.dp_dv) * ilo);
        }
        dH_du -= H * dot(dH_du, H);
        dH_dv -= H * dot(dH_dv, H);
        dH_du = -dH_du;
        dH_dv = -dH_dv;

        float3 ds_du = -inv_len_s * (dot(v.dp_du, v.dn_du) * v.n + dp_du_dot_n * v.dn_du);
        float3 ds_dv = -inv_len_s * (dot(v.dp_du, v.dn_dv) * v.n + dp_du_dot_n * v.dn_dv);
        ds_du -= s * dot(s, ds_du);
        ds_dv -= s * dot(s, ds_dv);
        float3 dt_du = cross(v.dn_du, s) + cross(v.n, ds_du);
        float3 dt_dv = cross(v.dn_dv, s) + cross(v.n, ds_dv);

        v.b = mat22(dot(dH_du, s) + dot(H, ds_du), dot(dH_dv, s) + dot(H, ds_dv), dot(dH_du, t) + dot(H, dt_du),
                    dot(dH_dv, t) + dot(H, dt_dv));

        // With respect to the next vertex.
        if (vi < count - 1u) {
            MnVertex vn = vs[vi + 1u];
            dH_du = (vn.dp_du - wo * dot(wo, vn.dp_du)) * ilo;
            dH_dv = (vn.dp_dv - wo * dot(wo, vn.dp_dv)) * ilo;
            dH_du -= H * dot(dH_du, H);
            dH_dv -= H * dot(dH_dv, H);
            dH_du = -dH_du;
            dH_dv = -dH_dv;
            v.c = mat22(dot(dH_du, s), dot(dH_dv, s), dot(dH_du, t), dot(dH_dv, t));
        }

        // The constraint in the local shading frame.
        v.constraint = make_float2(dot(s, H) - v.n_offset.x, dot(t, H) - v.n_offset.y);
        vs[vi] = v;
    }
    return true;
}

// Cycles' mnee_solve_matrix_h_to_x: the block-tridiagonal solve dx = A^-1 dh.
K_INLINE bool mnee_solve_h_to_x(uint count, K_THREAD MnVertex* vs, K_THREAD float2* dx)
{
    Mat22 Li[MNEE_MAX_CAUSTIC_CASTERS];
    float2 C[MNEE_MAX_CAUSTIC_CASTERS];
    if (mat22_inverse(vs[0].b, Li[0]) == 0.0f)
        return false;
    C[0] = vs[0].constraint;
    for (uint k = 1u; k < count; k++) {
        Mat22 A = mat22_mul(vs[k].a, Li[k - 1u]);
        Mat22 Lk = mat22_sub(vs[k].b, mat22_mul(A, vs[k - 1u].c));
        if (mat22_inverse(Lk, Li[k]) == 0.0f)
            return false;
        C[k] = vs[k].constraint - mat22_mul(A, C[k - 1u]);
    }
    dx[count - 1u] = mat22_mul(Li[count - 1u], C[count - 1u]);
    for (int k = int(count) - 2; k > -1; k--)
        dx[k] = mat22_mul(Li[k], C[k] - mat22_mul(vs[k].c, dx[k + 1]));
    return true;
}

// The receiving point of a manifold walk.
struct MneeReceiver {
    float3 p;    // shading point
    float3 ng;   // its geometric normal, facing the incoming ray (Cycles' sd->Ng)
    float3 o_up; // ray origins off the receiver, on the ng side and the other
    float3 o_dn;
    float time;
    float rand_wavelength; // the path's wavelength number (Cycles' sd->rand_wavelength)
    bool spectral;         // the path is one wavelength already (K_PATH_SPECTRAL)
};

K_INLINE float3 mnee_receiver_origin(MneeReceiver r, float3 d) { return dot(d, r.ng) >= 0.0f ? r.o_up : r.o_dn; }

// Cycles' projection in mnee_newton_solver: the first hit on object `inst` along the ray
// The nearest surface a walk's ray meets. Cycles traces these rays with
// PATH_RAY_VISIBILITY_TRANSMIT: objects hidden from transmission rays (K_EXCL_TRANSMIT) are
// never reported: K_MASK_TRANSMIT culls them in traversal (point clouds' tests drop them too,
// by K_EXCL_TRANSMIT). The loop steps past any that still report (at most MNEE_MAX_HIDDEN).
// h.t is from o.
#define MNEE_MAX_HIDDEN 64u
K_INLINE bool mnee_intersect(KG_PARAMS, float3 o, float3 d, float tmax, K_OUT(Hit) h, RaySelf self, uint skip = 0u)
{
    const float3 o0 = o;
    float t0 = 0.0f;
    for (uint i = 0u; i < MNEE_MAX_HIDDEN; i++) {
        if (!intersect_closest(KG_ARGS, o, d, tmax - t0,
                               K_MASK_TRANSMIT | skip | (K_HAS2(K_FEAT2_LIGHT_PATH) ? K_EXCL_TRANSMIT : 0u), h, self))
            return false;
        if (!K_HAS2(K_FEAT2_LIGHT_PATH) || (sc.instances[h.instance].pad2 & K_EXCL_TRANSMIT) == 0u) {
            h.t += t0;
            return true;
        }
        // On past it, as a path does (path_shade's hidden objects).
        Surface s = surface_from_hit(sc, h, o, d);
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        t0 = dot(o - o0, d);
    }
    return false;
}

// from o towards target, up to twice the distance, past at most
// MNEE_MAX_INTERSECTION_COUNT other surfaces.
K_INLINE bool mnee_project(KG_PARAMS, float3 o, float3 target, uint inst, float time, K_OUT(Hit) h)
{
    float3 d = target - o;
    float tmax = length(d);
    if (!(tmax > 0.0f))
        return false;
    d /= tmax;
    tmax *= MNEE_PROJECTION_DISTANCE_MULTIPLIER;
    RaySelf self = ray_self_none(time);
    // Points in the way would only be stepped past (below): unless the target is one, drop them.
    const uint skip = (sc.meshes[sc.instances[inst].mesh].flags & K_MESH_POINTS) != 0u ? 0u : K_RAY_SKIP_POINTS;
    for (uint i = 0u; i < MNEE_MAX_INTERSECTION_COUNT; i++) {
        if (!mnee_intersect(KG_ARGS, o, d, tmax, h, self, skip))
            return false;
        if (h.instance == inst)
            return true;
        Surface s = surface_from_hit(sc, h, o, d);
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            return false;
    }
    return false;
}

// Cycles' mnee_newton_solver.
K_INLINE bool mnee_newton_solver(KG_PARAMS, MneeReceiver rc, bool fixed_dir, float3 light_sample, uint count,
                                 K_THREAD MnVertex* vs)
{
    float2 dx[MNEE_MAX_CAUSTIC_CASTERS];
    MnVertex tentative[MNEE_MAX_CAUSTIC_CASTERS];
    // Gently at first: the linearisation holds only near the seed path.
    float beta = 0.1f;
    bool reduce = false;
    bool resolve = true;
    for (int it = 0; it < MNEE_MAX_ITERATIONS; it++) {
        if (resolve) {
            if (!mnee_constraint_derivatives(count, vs, rc.p, fixed_dir, light_sample))
                return false;
            float norm = 0.0f;
            for (uint vi = 0u; vi < count; vi++)
                norm = max(norm, length(vs[vi].constraint));
            if (norm < MNEE_SOLVER_THRESHOLD)
                return true;
            if (!mnee_solve_h_to_x(count, vs, dx))
                return false;
        }

        // Tentative vertices on the tangent planes, projected back onto the surfaces.
        for (uint vi = 0u; vi < count; vi++) {
            MnVertex mv = vs[vi];
            float3 step = beta * (dx[vi].x * mv.dp_du + dx[vi].y * mv.dp_dv);
            float3 tp = mv.p - step;
            // The first solve can land below the receiver: the other way.
            if (vi == 0u && dot(rc.ng, tp - rc.p) <= 0.0f)
                tp = mv.p + step;
            // Other surfaces are ignored: an occluded tentative path may still lead to a
            // valid one.
            float3 o = vi == 0u ? mnee_receiver_origin(rc, tp - rc.p) : mnee_offset(vs[vi - 1u], tp - vs[vi - 1u].p);
            Hit h;
            if (!mnee_project(KG_ARGS, o, tp, mv.inst, rc.time, h)) {
                reduce = true;
                break;
            }
            MnVertex tv;
            if (!mnee_setup_vertex(sc, h, mv.eta, mv.n_offset, tv)) {
                reduce = true;
                break;
            }
            // No progress: probably stuck at the edge of the mesh.
            if (length(tv.p - mv.p) < MNEE_MIN_PROGRESS_DISTANCE)
                return false;
            tentative[vi] = tv;
        }

        // The tentative path must still refract at every vertex.
        if (!reduce)
            for (uint vi = 0u; vi < count; vi++) {
                MnVertex tv = tentative[vi];
                float3 wi = (vi == 0u ? rc.p : tentative[vi - 1u].p) - tv.p;
                float3 wo = (vi == count - 1u) ? (fixed_dir ? light_sample : light_sample - tv.p)
                                               : tentative[vi + 1u].p - tv.p;
                if (dot(tv.n, wi) * dot(tv.n, wo) >= 0.0f) {
                    reduce = true;
                    break;
                }
            }

        if (reduce) {
            reduce = false;
            resolve = false;
            beta *= 0.5f;
            if (beta < MNEE_MINIMUM_STEP_SIZE)
                return false;
            continue;
        }
        for (uint vi = 0u; vi < count; vi++)
            vs[vi] = tentative[vi];
        resolve = true;
        beta = min(1.0f, 2.0f * beta);
    }
    return false;
}

// Cycles' mnee_sample_bsdf_dh: a microfacet normal's slope in half-vector measure.
K_INLINE float2 mnee_sample_bsdf_dh(uint dist, float ax, float ay, float u, float v)
{
    float alpha2, cos_phi, sin_phi;
    if (ax == ay) {
        float phi = v * K_2PI;
        cos_phi = cos(phi);
        sin_phi = sin(phi);
        alpha2 = ax * ax;
    } else {
        float phi = atan(ay / ax * tan(K_2PI * v + 0.5f * K_PI));
        if (v > 0.5f)
            phi += K_PI;
        cos_phi = cos(phi);
        sin_phi = sin(phi);
        alpha2 = 1.0f / (cos_phi * cos_phi / (ax * ax) + sin_phi * sin_phi / (ay * ay));
    }
    float tan2_theta = alpha2;
    if (dist_beckmann(dist))
        tan2_theta *= -log(1.0f - u);
    else
        tan2_theta *= u / (1.0f - u);
    float cos2_theta = 1.0f / (1.0f + tan2_theta);
    float sin_theta = sqrt(max(1.0f - cos2_theta, 0.0f));
    return make_float2(cos_phi * sin_theta, sin_phi * sin_theta);
}

// Cycles' mnee_eval_bsdf_contribution: the refractive closure's
// fr / pdf_dh * |do/dh| * |n.wo / n.h| = (1 - F) G |h.wi / (n.wi (n.h)^2)|.
K_INLINE float3 mnee_bsdf_contribution(const K_GLOBAL float* lut, Closure c, float3 wi, float3 wo)
{
    float cosNI = dot(c.N, wi);
    float cosNO = dot(c.N, wo);
    float3 Ht = normalize(-(c.ior * wo + wi));
    float cosHI = dot(Ht, wi);
    float alpha2 = c.alpha * c.alpha_y;
    float cosThetaM = dot(c.N, Ht);
    float G = 1.0f / (1.0f + mf_lambda(c.dist, alpha2, cosNI) + mf_lambda(c.dist, alpha2, cosNO));
    float cosHO;
    float3 R, T;
    microfacet_fresnel(lut, c, cosHI, cosHO, R, T);
    // Cycles: no energy compensation for multi-GGX here (its TODO).
    float d = cosNI * sqr(cosThetaM);
    if (!(fabs(d) > 0.0f))
        return zero3();
    return c.weight * T * (G * fabs(cosHI / d));
}

// Cycles' CLOSURE_IS_REFRACTION || CLOSURE_IS_GLASS.
K_INLINE bool mnee_refractive(Closure c)
{
    return (c.type == K_CL_GGX_GLASS || c.type == K_CL_GGX_REFRACTION) && max3(abs3(c.weight)) > 0.0f;
}

// The caster's shader at s, seen along -wi: its first refractive closure (Cycles takes the
// first in sd->closure). sp: the Light Path state for the nodes. A call: one copy of the
// shader for the seed path and the solution (material_eval_call's compile-time reason).
// dispersion: set when the caster's glass is dispersive (Cycles' SR_BSDF_HAS_DISPERSION).
K_NOINLINE bool mnee_closure(KG_PARAMS, Camera cam, Surface s, float3 wi, SvmPath sp, K_OUT(Closure) out,
                             K_OUT(bool) dispersion)
{
    KMaterial m = sc.materials[s.material];
    SvmNormals svn = svm_normals_none();
    SvmClosureOut co = svm_closure_out_none();
    ClosureList L;
    L.n = 0u;
    if (K_HAS(K_FEAT_SVM) && (m.flags & K_MATF_SVM) != 0u)
        m = material_eval(KG_ARGS, cam, s, wi, sp, svn, co, L, true, 0u);
    Bsdf b;
    principled_setup(sc, m, s, wi, svn, b, L, 0u, material_is_closure_tree(m) ? co.pw : 1.0f, false);
    dispersion = b.dispersion || co.dispersion;
    for (uint k = 0u; k < K_NUM_LOBES; k++) {
        Closure c = bsdf_lobe(b, k);
        if (mnee_refractive(c)) {
            out = c;
            return true;
        }
    }
    if (K_HAS(K_FEAT_CLOSURE_LIST))
        for (uint k = 0u; k < L.n; k++)
            if (mnee_refractive(L.cl[k])) {
                out = L.cl[k];
                return true;
            }
    return false;
}

// Cycles' mnee_compute_transfer_matrix: |T1| = |dx1/dx_light| and |dh/dx|.
// light_ng: the light's normal at the sample (Cycles' ls->Ng); light_d: the fixed
// direction towards the light; light_p: the point on it.
K_INLINE bool mnee_transfer_matrix(float3 surface_p, bool fixed_dir, float3 light_p, float3 light_d, float3 light_ng,
                                   uint count, K_THREAD MnVertex* vs, K_OUT(float) dx1_dxlight, K_OUT(float) dh_dx)
{
    Mat22 Li;
    Mat22 U[MNEE_MAX_CAUSTIC_CASTERS - 1];
    float Lk_det = mat22_inverse(vs[0].b, Li);
    if (Lk_det == 0.0f)
        return false;
    float det_dh_dx = Lk_det;
    for (uint k = 1u; k < count; k++) {
        U[k - 1u] = mat22_mul(Li, vs[k - 1u].c);
        Mat22 Lk = mat22_sub(vs[k].b, mat22_mul(vs[k].a, U[k - 1u]));
        Lk_det = mat22_inverse(Lk, Li);
        if (Lk_det == 0.0f)
            return false;
        det_dh_dx *= Lk_det;
    }

    // Constraint derivatives with respect to the light vertex.
    uint mi = count - 1u;
    MnVertex m = vs[mi];
    float3 s = normalize(m.dp_du - dot(m.dp_du, m.n) * m.n);
    float3 t = cross(m.n, s);
    float3 dp_du, dp_dv;
    lamp_orthonormals(light_ng, dp_du, dp_dv);

    float3 wi = count == 1u ? surface_p - m.p : vs[mi - 1u].p - m.p;
    float ili = 1.0f / length(wi);
    wi *= ili;
    float eta = m.eta;
    if (dot(wi, m.ng) < 0.0f)
        eta = 1.0f / eta;

    float dxn_dwn;
    Mat22 dc_dlight;
    if (fixed_dir) {
        float3 wo = light_d;
        float3 H = -(wi + eta * wo);
        float ilh = 1.0f / length(H);
        H *= ilh;
        float ilo = -eta * ilh;
        float cos_theta = dot(wo, m.n);
        float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
        float cos_phi = dot(wo, s);
        float sin_phi = sqrt(max(1.0f - cos_phi * cos_phi, 0.0f));
        // wo = (cos_phi sin_theta) s + (sin_phi sin_theta) t + cos_theta n.
        float3 dH_dtheta = ilo * (cos_theta * (cos_phi * s + sin_phi * t) - sin_theta * m.n);
        float3 dH_dphi = ilo * sin_theta * (-sin_phi * s + cos_phi * t);
        dH_dtheta -= H * dot(dH_dtheta, H);
        dH_dphi -= H * dot(dH_dphi, H);
        dc_dlight = mat22(dot(dH_dtheta, s), dot(dH_dphi, s), dot(dH_dtheta, t), dot(dH_dphi, t));
        // dtheta dphi to solid angle.
        dxn_dwn = 1.0f / max(MNEE_MIN_DISTANCE, fabs(sin_theta));
    } else {
        float3 wo = light_p - m.p;
        float ilo = 1.0f / length(wo);
        wo *= ilo;
        float3 H = -(wi + eta * wo);
        float ilh = 1.0f / length(H);
        H *= ilh;
        ilo *= eta * ilh;
        float3 dH_du = (dp_du - wo * dot(wo, dp_du)) * ilo;
        float3 dH_dv = (dp_dv - wo * dot(wo, dp_dv)) * ilo;
        dH_du -= H * dot(dH_du, H);
        dH_dv -= H * dot(dH_dv, H);
        dH_du = -dH_du;
        dH_dv = -dH_dv;
        dc_dlight = mat22(dot(dH_du, s), dot(dH_dv, s), dot(dH_du, t), dot(dH_dv, t));
        dxn_dwn = 1.0f; // already in the light vertex's area measure
    }

    Mat22 Tp = mat22_neg(mat22_mul(Li, dc_dlight));
    for (int k = int(count) - 2; k > -1; k--)
        Tp = mat22_neg(mat22_mul(U[k], Tp));
    dx1_dxlight = fabs(mat22_det(Tp)) * dxn_dwn;
    dh_dx = fabs(det_dh_dx);
    return true;
}

// The light end of a manifold walk (Cycles' LightSample as light_sample_update leaves it).
struct MneeLight {
    uint type;     // K_LIGHT_* of a lamp; K_LIGHT_TRIANGLE for the world (unused)
    bool fixed;    // distant light, the world, or an area light with zero spread: a fixed direction
    bool sphere;
    float3 q;      // point on the light (fixed: unused)
    float3 ng;     // the light's normal at q (Cycles' ls->Ng)
    float3 d;      // fixed: the direction towards the light
    float3 L;      // emission over eval_fac (fixed: the sample's le, pdf folded in below)
    float p_select;
    float pdf_fixed; // fixed: the sample's pdf (with selection)
};

// Cycles' light_sample_update for the walk's last vertex (p, n): eval_fac / pdf, the pdf in
// the light's area measure for lights with a position, times the light's emission (Cycles'
// light_shader_eval), with the selection pdf. Also the direction and distance there.
K_INLINE float3 mnee_light_update(KLight l, uint lflags, K_OUT(MneeLight) ml, float3 p, float3 n,
                                  bool transmits, K_OUT(float3) d, K_OUT(float) t)
{
    if (ml.fixed && ml.type != K_LIGHT_AREA) {
        d = ml.d;
        t = K_RAY_INF;
        return ml.pdf_fixed > 0.0f ? ml.L / ml.pdf_fixed : zero3();
    }
    if (ml.type == K_LIGHT_AREA) {
        LampSample tmp;
        tmp.eval_fac = 0.0f;
        tmp.pdf = 0.0f;
        float3 lp = l.p0.xyz;
        if (ml.fixed) {
            // Cycles: a new point on the light, keeping the direction.
            if (!lamp_area_eval(l, lflags, p, lp, tmp, make_float2(0.0f, 0.0f), true))
                return zero3();
            ml.q = lp;
            d = tmp.wi;
            t = tmp.t;
            ml.d = d;
            return tmp.pdf > 0.0f ? ml.L * (tmp.eval_fac / (tmp.pdf * ml.p_select)) : zero3();
        }
        float3 dq = ml.q - p;
        t = length(dq);
        if (!(t > 0.0f))
            return zero3();
        d = dq / t;
        tmp.wi = d;
        tmp.t = t;
        if (!lamp_area_eval(l, lflags, p, lp, tmp, make_float2(0.0f, 0.0f), false))
            return zero3();
        float j = lamp_area_to_solid_angle(ml.ng, -d, t);
        if (!(j > 0.0f) || !(tmp.pdf > 0.0f))
            return zero3();
        return ml.L * (tmp.eval_fac / ((tmp.pdf / j) * ml.p_select));
    }
    // Point and spot lights.
    float3 dq = ml.q - p;
    t = length(dq);
    if (!(t > 0.0f))
        return zero3();
    d = dq / t;
    bool spot = ml.type == K_LIGHT_SPOT;
    float r = l.e2.y;
    if (ml.sphere) {
        float3 co = l.p0.xyz;
        float3 pc = p - co;
        float d_sq = dot(pc, pc), r_sq = r * r, t_sq = t * t;
        // The pdf in area measure.
        float jac = 0.5f * fabs(d_sq - r_sq - t_sq) / (r * t * t_sq);
        float pdf = lamp_sphere_pdf(l, spot, d_sq, r_sq, n, d, transmits) * jac;
        float eval_fac = lamp_point_invarea(r);
        if (spot && d_sq > r_sq)
            eval_fac *= lamp_spot_atten(l, -d);
        ml.ng = normalize(ml.q - co);
        return pdf > 0.0f ? ml.L * (eval_fac / (pdf * ml.p_select)) : zero3();
    }
    // Cycles: pdf = eval_fac 4 pi, so eval_fac / pdf is the strength over 4 pi (times the
    // spot's attenuation): Parhelion's point emission (L, with the light's shader).
    ml.ng = -d;
    float atten = spot ? lamp_spot_atten(l, -d) : 1.0f;
    return ml.L * (atten / ml.p_select);
}

// Cycles' kernel_path_mnee_sample (and mnee_path_contribution): the caustic path from the
// receiver rc through the casters on the light sample's line to the light. On success: the
// direction towards the first caster (wo), the throughput of the path past the receiver's
// BSDF (light emission, eval_fac / pdf, the generalised geometry term and the casters'
// BSDFs), and the shadow ray from the last caster to the light.
// pflags' K_PP_MNEE_VALID follows Cycles' PATH_MNEE_VALID: after a seed path is built,
// set when it met casters within the bounce limits (Filter Glossy then stays off for the
// rest of the path), else cleared.
struct MneeResult {
    float3 wo;
    float3 throughput;
    float3 sh_o, sh_dir;
    float sh_tmax;
    RaySelf sh_self;
};

K_INLINE bool mnee_sample(KG_PARAMS, KernelParams kp, MneeReceiver rc, K_THREAD_REF(MneeLight) ml0, KLight l,
                          uint lflags, float2 u_bsdf, SvmPath sp, uint trans_bounce, uint diffuse_bounce, uint bounce,
                          bool per_type, bool transmits, K_OUT(uint) pflags, K_OUT(MneeResult) res)
{
    MneeLight ml = ml0;
    // 1. The seed path: casters on the line towards the light, other surfaces ignored.
    // Distant lights and the world along the sample's direction; the others (an area light
    // with zero spread too) towards the point on the light.
    const bool distant = ml.fixed && ml.type != K_LIGHT_AREA;
    float3 o, dir;
    float tmax;
    if (distant) {
        dir = ml.d;
        tmax = K_RAY_INF;
    } else {
        dir = ml.q - rc.p;
        tmax = length(dir);
        if (!(tmax > 0.0f))
            return false;
        dir /= tmax;
    }
    o = mnee_receiver_origin(rc, dir);
    MnVertex vs[MNEE_MAX_CAUSTIC_CASTERS];
    uint count = 0u;
    bool has_dispersion = false;
    RaySelf self = ray_self_none(rc.time);
    for (uint i = 0u; i < MNEE_MAX_INTERSECTION_COUNT; i++) {
        Hit h;
        if (!mnee_intersect(KG_ARGS, o, dir, tmax, h, self))
            break;
        Surface s = surface_from_hit(sc, h, o, dir);
        if ((sc.instances[h.instance].pad2 & K_VIS_CAUSTIC_CASTER) != 0u) {
            if (count >= MNEE_MAX_CAUSTIC_CASTERS || s.curve)
                return false;
            Closure c;
            SvmPath vsp = sp;
            vsp.ray_length = h.t;
            s.rand_wavelength = rc.rand_wavelength; // Cycles' shader_setup_wavelength
            bool disp = false;
            if (!mnee_closure(KG_ARGS, kp.cam, s, -dir, vsp, c, disp))
                return false;
            has_dispersion = has_dispersion || disp;
            // The closure's IOR is inverted on backfaces: back to the authored side.
            float eta = s.backfacing ? 1.0f / c.ior : c.ior;
            float2 hs = make_float2(0.0f, 0.0f);
            if (c.alpha > 0.0f && c.alpha_y > 0.0f)
                hs = mnee_sample_bsdf_dh(c.dist, c.alpha, c.alpha_y, u_bsdf.x, u_bsdf.y);
            if (!mnee_setup_vertex(sc, h, eta, hs, vs[count]))
                return false;
            count++;
        }
        o = offset_surface(s, -s.ng);
        self = ray_self_of(s);
        tmax -= h.t;
        if (!(tmax > 0.0f))
            break;
    }
    pflags &= ~K_PP_MNEE_VALID;
    if (count == 0u)
        return false;
    // Cycles' depth limits (its maxima include the +1 its host adds).
    if (per_type) {
        if (trans_bounce + count - 1u > ((kp.bounce_limits >> 20u) & 0x3FFu) ||
            diffuse_bounce + 1u > (kp.bounce_limits & 0x3FFu))
            return false;
    }
    if (bounce + count > kp.max_bounces)
        return false;
    // Mollification (Filter Glossy) off from here, whatever the walk gives.
    pflags |= K_PP_MNEE_VALID;

    // 2. The walk on the specular manifold.
    float3 light_sample = ml.fixed ? ml.d : ml.q;
    if (!mnee_newton_solver(KG_ARGS, rc, ml.fixed, light_sample, count, vs))
        return false;

    // 3. The path's contribution (Cycles' mnee_path_contribution).
    float3 wo = vs[0].p - rc.p;
    float wo_len = length(wo);
    wo /= wo_len;
    res.wo = wo;
    MnVertex last = vs[count - 1u];
    float3 ld;
    float lt;
    float3 tp = mnee_light_update(l, lflags, ml, last.p, last.n, transmits, ld, lt);
    if (!(max3(tp) > 0.0f))
        return false;

    float dh_dx, dx1_dxlight;
    if (!mnee_transfer_matrix(rc.p, ml.fixed, ml.q, ml.d, ml.ng, count, vs, dx1_dxlight, dh_dx))
        return false;
    // The receiver's BSDF already has |n.wo|.
    float dw0_dx1 = fabs(dot(wo, vs[0].n)) / sqr(wo_len);
    // Clamped: it tends to be unstable.
    tp *= min(dw0_dx1 * dx1_dxlight, 2.0f);

    // The casters' BSDFs, and the path's visibility.
    float3 po = rc.p;
    float3 pd = wo;
    float plen = wo_len;
    float3 porig = mnee_receiver_origin(rc, wo);
    RaySelf pself = ray_self_none(rc.time);
    for (uint vi = 0u; vi < count; vi++) {
        MnVertex v = vs[vi];
        Hit h;
        float3 to = v.p - porig;
        float tl = length(to);
        if (!(tl > 0.0f))
            return false;
        to /= tl;
        if (mnee_intersect(KG_ARGS, porig, to, tl * 1.01f + MNEE_MIN_DISTANCE, h, pself)) {
            // The intended object at the intended place.
            if (h.instance != v.inst || fabs(tl - h.t) > MNEE_MIN_DISTANCE)
                return false;
        }
        // The shader at the solution, seen from the previous vertex.
        Hit hv;
        hv.t = plen;
        hv.instance = v.inst;
        hv.prim = v.prim;
        hv.u = v.u;
        hv.v = v.v;
        hv.time = rc.time;
        Surface s = surface_from_hit(sc, hv, po, pd);
        s.rand_wavelength = rc.rand_wavelength;
        SvmPath vsp = sp;
        vsp.bounce = bounce + 1u + vi;
        vsp.depths = sp.depths + (vi << 16u) + 1u;
        vsp.ray_length = plen;
        Closure c;
        bool disp_eval = false;
        if (!mnee_closure(KG_ARGS, kp.cam, s, -pd, vsp, c, disp_eval))
            return false;
        float3 nwo = vi == count - 1u ? (ml.fixed ? ml.d : ml.q - v.p) : vs[vi + 1u].p - v.p;
        float nlen = length(nwo);
        if (!(nlen > 0.0f))
            return false;
        nwo /= nlen;
        tp *= mnee_bsdf_contribution(sc.lut, c, -pd, nwo);
        po = v.p;
        pd = nwo;
        plen = nlen;
        porig = mnee_offset(v, nwo);
        pself.inst = v.inst;
        pself.prim = v.prim;
    }
    if (!(max3(tp) > 0.0f))
        return false;
    // Cycles' kernel_path_mnee_sample: a dispersive caster on a path not yet spectral weighs
    // the caustic as the glass BSDF weighs a spectral path.
    if (K_HAS2(K_FEAT2_DISPERSION) && has_dispersion && !rc.spectral)
        tp *= dispersion_throughput_weight(sc.lut, rc.rand_wavelength);
    res.throughput = tp;
    // The shadow ray from the last caster towards the light.
    res.sh_dir = distant ? ml.d : ld;
    res.sh_o = mnee_offset(last, res.sh_dir);
    res.sh_tmax = distant ? K_RAY_INF : lt;
    res.sh_self.inst = last.inst;
    res.sh_self.prim = last.prim;
    res.sh_self.time = rc.time;
    return true;
}

#endif
