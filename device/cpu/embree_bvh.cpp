#include "device/cpu/embree_bvh.h"

#include "device/cpu/curve_intersect.h"

#include <embree4/rtcore.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace parhelion {

using kernel::float3;

struct EmbreeBvh::Impl {
    RTCDevice device = nullptr;
    RTCScene top = nullptr;
    std::vector<RTCScene> mesh_scenes; // per mesh; nullptr for curves or empty meshes
    std::vector<uint32_t> inst_mesh;   // per geometry instance
    std::vector<float> inv_xform;      // per geometry instance: world -> object, 3x4 row-major
    std::vector<EmbreeCurveSeg> curves;
    uint32_t curve_geom = RTC_INVALID_GEOMETRY_ID;
    int ribbon_steps = 4;

    ~Impl()
    {
        for (RTCScene s : mesh_scenes)
            if (s)
                rtcReleaseScene(s);
        if (top)
            rtcReleaseScene(top);
        if (device)
            rtcReleaseDevice(device);
    }

    bool curve_hit(const EmbreeCurveSeg& sg, float3 ro, float3 rd, float tmin, float tmax, curve::CurveHit& ch) const
    {
        kernel::float4 c[4] = {sg.c[0], sg.c[1], sg.c[2], sg.c[3]};
        bool ok = curve::segment_intersect(sg.flags, ro, rd, tmin, tmax, ribbon_steps, c, &ch);
        return ok && ch.t > 0.0f && ch.t < tmax;
    }
};

namespace {

void embree_error(void*, RTCError code, const char* str)
{
    std::fprintf(stderr, "embree: error %d: %s\n", int(code), str ? str : "");
}

void curve_bounds(const RTCBoundsFunctionArguments* args)
{
    const auto* impl = static_cast<const EmbreeBvh::Impl*>(args->geometryUserPtr);
    const EmbreeCurveSeg& sg = impl->curves[args->primID];
    RTCBounds* b = args->bounds_o;
    b->lower_x = sg.lo.x;
    b->lower_y = sg.lo.y;
    b->lower_z = sg.lo.z;
    b->upper_x = sg.hi.x;
    b->upper_y = sg.hi.y;
    b->upper_z = sg.hi.z;
}

// The query's context carries the curve the ray leaves (RaySelf).
struct SelfContext {
    RTCRayQueryContext ctx;
    uint32_t inst;
    uint32_t curve;
};

bool is_self(const RTCRayQueryContext* c, const EmbreeCurveSeg& sg)
{
    const auto* s = reinterpret_cast<const SelfContext*>(c);
    return s && s->curve != UINT32_MAX && sg.curve == s->curve && sg.instance == s->inst;
}

// Rays reach user geometry one at a time (rtcIntersect1 / rtcOccluded1).
void curve_intersect(const RTCIntersectFunctionNArguments* args)
{
    if (!args->valid[0])
        return;
    const auto* impl = static_cast<const EmbreeBvh::Impl*>(args->geometryUserPtr);
    const EmbreeCurveSeg& sg = impl->curves[args->primID];
    RTCRayHit* rh = reinterpret_cast<RTCRayHit*>(args->rayhit);
    RTCRay& r = rh->ray;
    if ((r.mask & sg.mask) == 0u || is_self(args->context, sg))
        return;
    curve::CurveHit ch;
    float3 ro{r.org_x, r.org_y, r.org_z}, rd{r.dir_x, r.dir_y, r.dir_z};
    if (!impl->curve_hit(sg, ro, rd, r.tnear, r.tfar, ch))
        return;
    r.tfar = ch.t;
    rh->hit.u = ch.u;
    rh->hit.v = ch.v;
    rh->hit.Ng_x = rh->hit.Ng_y = 0.0f;
    rh->hit.Ng_z = 1.0f;
    rh->hit.primID = args->primID;
    rh->hit.geomID = args->geomID;
    rh->hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
}

void curve_occluded(const RTCOccludedFunctionNArguments* args)
{
    if (!args->valid[0])
        return;
    const auto* impl = static_cast<const EmbreeBvh::Impl*>(args->geometryUserPtr);
    const EmbreeCurveSeg& sg = impl->curves[args->primID];
    RTCRay* r = reinterpret_cast<RTCRay*>(args->ray);
    if ((r->mask & sg.mask) == 0u || is_self(args->context, sg))
        return;
    curve::CurveHit ch;
    if (impl->curve_hit(sg, float3{r->org_x, r->org_y, r->org_z}, float3{r->dir_x, r->dir_y, r->dir_z}, r->tnear,
                        r->tfar, ch))
        r->tfar = -INFINITY;
}

// Inverse of a 3x4 row-major affine transform.
void invert_affine(const kernel::float4 x[3], float out[12])
{
    float a = x[0].x, b = x[0].y, c = x[0].z, d = x[1].x, e = x[1].y, f = x[1].z, g = x[2].x, h = x[2].y, i = x[2].z;
    float A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    float det = a * A + b * B + c * C;
    float s = det != 0.0f ? 1.0f / det : 0.0f;
    float m[9] = {A * s, -(b * i - c * h) * s, (b * f - c * e) * s,
                  B * s, (a * i - c * g) * s,  -(a * f - c * d) * s,
                  C * s, -(a * h - b * g) * s, (a * e - b * d) * s};
    float t[3] = {x[0].w, x[1].w, x[2].w};
    for (int r = 0; r < 3; r++) {
        out[r * 4 + 0] = m[r * 3 + 0];
        out[r * 4 + 1] = m[r * 3 + 1];
        out[r * 4 + 2] = m[r * 3 + 2];
        out[r * 4 + 3] = -(m[r * 3 + 0] * t[0] + m[r * 3 + 1] * t[1] + m[r * 3 + 2] * t[2]);
    }
}

RTCRayHit make_rayhit(float3 ro, float3 rd, float tmax, uint32_t mask)
{
    RTCRayHit rh;
    rh.ray.org_x = ro.x;
    rh.ray.org_y = ro.y;
    rh.ray.org_z = ro.z;
    rh.ray.tnear = 0.0f;
    rh.ray.dir_x = rd.x;
    rh.ray.dir_y = rd.y;
    rh.ray.dir_z = rd.z;
    rh.ray.time = 0.0f;
    rh.ray.tfar = tmax;
    rh.ray.mask = mask;
    rh.ray.id = 0;
    rh.ray.flags = 0;
    rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rh.hit.primID = RTC_INVALID_GEOMETRY_ID;
    rh.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    return rh;
}

} // namespace

EmbreeBvh::EmbreeBvh() : impl_(std::make_unique<Impl>()) {}
EmbreeBvh::~EmbreeBvh() = default;

std::string EmbreeBvh::version() { return RTC_VERSION_STRING; }

void EmbreeBvh::build(const PackedScene& ps, std::vector<EmbreeCurveSeg> curves, int ribbon_steps)
{
    impl_ = std::make_unique<Impl>();
    Impl& im = *impl_;
    im.ribbon_steps = ribbon_steps;
    im.curves = std::move(curves);
    im.device = rtcNewDevice(nullptr);
    if (!im.device)
        throw std::runtime_error("embree: rtcNewDevice failed");
    rtcSetDeviceErrorFunction(im.device, embree_error, nullptr);

    // Bottom level: one scene per triangle mesh that an instance uses. The
    // vertex (float4, so 16-byte padded) and index arrays are shared.
    im.mesh_scenes.assign(ps.meshes.size(), nullptr);
    for (uint32_t i = 0; i < ps.num_geometry_instances; i++) {
        uint32_t mi = ps.instances[i].mesh;
        const kernel::KMesh& m = ps.meshes[mi];
        if (im.mesh_scenes[mi] || (m.flags & (K_MESH_CURVES | K_MESH_POINTS)) || m.num_triangles == 0)
            continue;
        RTCScene s = rtcNewScene(im.device);
        rtcSetSceneFlags(s, RTC_SCENE_FLAG_ROBUST);
        rtcSetSceneBuildQuality(s, RTC_BUILD_QUALITY_HIGH);
        RTCGeometry g = rtcNewGeometry(im.device, RTC_GEOMETRY_TYPE_TRIANGLE);
        rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, ps.positions.data() + m.first_vertex,
                                   0, sizeof(kernel::float4), ps.positions.size() - m.first_vertex);
        rtcSetSharedGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                                   ps.indices.data() + size_t(m.first_triangle) * 3, 0, 3 * sizeof(uint32_t),
                                   m.num_triangles);
        rtcSetGeometryMask(g, 0xFFFFFFFFu); // the instance's mask decides
        rtcCommitGeometry(g);
        rtcAttachGeometryByID(s, g, 0);
        rtcReleaseGeometry(g);
        rtcCommitScene(s);
        im.mesh_scenes[mi] = s;
    }

    // Top level: an instance per geometry instance (its index is the
    // geometry ID, so instID[0] is hit.instance), and the curves.
    im.top = rtcNewScene(im.device);
    rtcSetSceneFlags(im.top, RTC_SCENE_FLAG_ROBUST);
    rtcSetSceneBuildQuality(im.top, RTC_BUILD_QUALITY_HIGH);
    im.inst_mesh.resize(ps.num_geometry_instances);
    im.inv_xform.assign(size_t(ps.num_geometry_instances) * 12, 0.0f);
    for (uint32_t i = 0; i < ps.num_geometry_instances; i++) {
        const kernel::KInstance& in = ps.instances[i];
        im.inst_mesh[i] = in.mesh;
        invert_affine(in.xform, &im.inv_xform[size_t(i) * 12]);
        RTCScene ms = im.mesh_scenes[in.mesh];
        if (!ms)
            continue;
        RTCGeometry g = rtcNewGeometry(im.device, RTC_GEOMETRY_TYPE_INSTANCE);
        rtcSetGeometryInstancedScene(g, ms);
        float xf[12];
        for (int r = 0; r < 3; r++) {
            xf[r * 4 + 0] = in.xform[r].x;
            xf[r * 4 + 1] = in.xform[r].y;
            xf[r * 4 + 2] = in.xform[r].z;
            xf[r * 4 + 3] = in.xform[r].w;
        }
        rtcSetGeometryTransform(g, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, xf);
        rtcSetGeometryMask(g, kernel::instance_mask(ps.meshes[in.mesh].flags, in.pad2));
        rtcCommitGeometry(g);
        rtcAttachGeometryByID(im.top, g, i);
        rtcReleaseGeometry(g);
    }
    if (!im.curves.empty()) {
        RTCGeometry g = rtcNewGeometry(im.device, RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(g, unsigned(im.curves.size()));
        rtcSetGeometryUserData(g, &im);
        rtcSetGeometryBoundsFunction(g, curve_bounds, &im);
        rtcSetGeometryIntersectFunction(g, curve_intersect);
        rtcSetGeometryOccludedFunction(g, curve_occluded);
        rtcSetGeometryMask(g, 0xFFFFFFFFu); // each segment's mask is tested in the callbacks
        rtcCommitGeometry(g);
        im.curve_geom = ps.num_geometry_instances;
        rtcAttachGeometryByID(im.top, g, im.curve_geom);
        rtcReleaseGeometry(g);
    }
    rtcCommitScene(im.top);
}

bool EmbreeBvh::intersect(float3 ro, float3 rd, float tmax, uint32_t mask, kernel::Hit& hit, uint32_t self_inst,
                          uint32_t self_curve) const
{
    RTCRayHit rh = make_rayhit(ro, rd, tmax, mask);
    SelfContext q;
    rtcInitRayQueryContext(&q.ctx);
    q.inst = self_inst;
    q.curve = self_curve;
    RTCIntersectArguments a;
    rtcInitIntersectArguments(&a);
    a.context = &q.ctx;
    rtcIntersect1(impl_->top, &rh, &a);
    if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID || !(rh.ray.tfar > 0.0f))
        return false;
    hit.t = rh.ray.tfar;
    hit.u = rh.hit.u;
    hit.v = rh.hit.v;
    if (rh.hit.instID[0] != RTC_INVALID_GEOMETRY_ID) {
        hit.instance = rh.hit.instID[0];
        hit.prim = rh.hit.primID;
    } else {
        const EmbreeCurveSeg& sg = impl_->curves[rh.hit.primID];
        hit.instance = sg.instance;
        hit.prim = sg.prim;
    }
    return true;
}

bool EmbreeBvh::occluded(float3 ro, float3 rd, float tmax, uint32_t mask, uint32_t self_inst, uint32_t self_curve) const
{
    RTCRayHit rh = make_rayhit(ro, rd, tmax, mask);
    SelfContext q;
    rtcInitRayQueryContext(&q.ctx);
    q.inst = self_inst;
    q.curve = self_curve;
    RTCOccludedArguments a;
    rtcInitOccludedArguments(&a);
    a.context = &q.ctx;
    rtcOccluded1(impl_->top, &rh.ray, &a);
    return rh.ray.tfar < 0.0f;
}

bool EmbreeBvh::intersect_instance(float3 ro, float3 rd, float tmax, uint32_t instance, kernel::Hit& hit) const
{
    const Impl& im = *impl_;
    if (instance >= im.inst_mesh.size())
        return false;
    RTCScene ms = im.mesh_scenes[im.inst_mesh[instance]];
    if (!ms)
        return false; // local queries (subsurface) see triangles only
    // The ray in object space, direction not renormalised, so t carries over.
    const float* w = &im.inv_xform[size_t(instance) * 12];
    float3 o{w[0] * ro.x + w[1] * ro.y + w[2] * ro.z + w[3], w[4] * ro.x + w[5] * ro.y + w[6] * ro.z + w[7],
             w[8] * ro.x + w[9] * ro.y + w[10] * ro.z + w[11]};
    float3 d{w[0] * rd.x + w[1] * rd.y + w[2] * rd.z, w[4] * rd.x + w[5] * rd.y + w[6] * rd.z,
             w[8] * rd.x + w[9] * rd.y + w[10] * rd.z};
    RTCRayHit rh = make_rayhit(o, d, tmax, 0xFFFFFFFFu);
    rtcIntersect1(ms, &rh);
    if (rh.hit.geomID == RTC_INVALID_GEOMETRY_ID || !(rh.ray.tfar > 0.0f))
        return false;
    hit.t = rh.ray.tfar;
    hit.instance = instance;
    hit.prim = rh.hit.primID;
    hit.u = rh.hit.u;
    hit.v = rh.hit.v;
    return true;
}

} // namespace parhelion
