#include "scene/scene.h"

#include <algorithm>
#include <bit>
#include <cmath>

namespace parhelion {

Environment Environment::constant(float3 color)
{
    Environment e;
    e.width = 1;
    e.height = 1;
    e.pixels = {color};
    return e;
}

static float3 xform_point(const simd_float4x4& m, float3 p)
{
    simd_float4 r = simd_mul(m, simd_make_float4(p.x, p.y, p.z, 1.0f));
    return float3{r.x, r.y, r.z};
}

Bounds Scene::world_bounds() const
{
    Bounds b;
    for (const Instance& inst : instances) {
        for (const float3& p : meshes[inst.mesh].positions) {
            float3 w = xform_point(inst.xform, p);
            b.lo = simd::min(b.lo, w);
            b.hi = simd::max(b.hi, w);
        }
    }
    return b;
}

size_t Scene::triangle_count() const
{
    size_t n = 0;
    for (const Instance& inst : instances)
        n += meshes[inst.mesh].indices.size() / 3;
    return n;
}

// ---- Camera ----------------------------------------------------------------

OrbitCamera OrbitCamera::look(float3 origin, float3 forward, float pivot_distance, float fov_y)
{
    OrbitCamera c;
    forward = simd::normalize(forward);
    c.distance = std::max(pivot_distance, 1e-3f);
    c.target = origin + forward * c.distance;
    float3 offset = -forward;
    c.pitch = std::asin(std::clamp(offset.y, -1.0f, 1.0f));
    c.yaw = std::atan2(offset.x, offset.z);
    c.fov_y = fov_y;
    return c;
}

OrbitCamera OrbitCamera::for_scene(const Scene& scene)
{
    Bounds b = scene.world_bounds();
    if (scene.camera) {
        OrbitCamera c = from_xform(scene.camera->xform, scene.camera->yfov, b);
        c.pano = scene.camera->pano;
        return c;
    }
    OrbitCamera c;
    if (b.valid()) {
        c.target = b.center();
        c.distance = std::max(b.radius(), 1e-2f) / std::tan(0.5f * c.fov_y) * 1.1f;
    }
    return c;
}

OrbitCamera OrbitCamera::from_xform(const simd_float4x4& m, float yfov, const Bounds& b)
{
    {
        float3 origin{m.columns[3].x, m.columns[3].y, m.columns[3].z};
        float3 forward = -simd::normalize(float3{m.columns[2].x, m.columns[2].y, m.columns[2].z});
        // Pivot at the scene centre's depth along the view direction.
        float pivot = b.valid() ? simd::dot(b.center() - origin, forward) : 5.0f;
        if (pivot <= 1e-3f)
            pivot = b.valid() ? std::max(b.radius(), 1.0f) : 5.0f;
        OrbitCamera c = look(origin, forward, pivot, yfov);
        // A camera rolled about its view axis (its right vector leaves the
        // horizontal plane) keeps its own up; a level one keeps +Y, so its
        // image is unchanged to the bit.
        float3 right = simd::normalize(float3{m.columns[0].x, m.columns[0].y, m.columns[0].z});
        if (std::fabs(right.y) > 1e-4f)
            c.up = simd::normalize(float3{m.columns[1].x, m.columns[1].y, m.columns[1].z});
        return c;
    }
}

void OrbitCamera::orbit(float dyaw, float dpitch)
{
    yaw += dyaw;
    pitch = std::clamp(pitch + dpitch, -1.55f, 1.55f);
    up = float3{0.0f, 1.0f, 0.0f}; // orbiting levels the view
}

void OrbitCamera::dolly(float factor)
{
    distance = std::clamp(distance * factor, 1e-3f, 1e5f);
}

float3 OrbitCamera::origin() const
{
    float3 offset{std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw)};
    return target + offset * distance;
}

kernel::Camera OrbitCamera::to_kernel(uint32_t width, uint32_t height) const
{
    float3 o = origin();
    float3 forward = simd::normalize(target - o);
    float3 right = simd::normalize(simd::cross(forward, up));
    float3 cam_up = simd::cross(right, forward);

    float th = std::tan(0.5f * fov_y);
    float aspect = float(width) / float(std::max(height, 1u)) * pano.pixel_aspect;

    kernel::Camera c{};
    c.origin = float4{o.x, o.y, o.z, 0.0f};
    c.forward = float4{forward.x, forward.y, forward.z, 0.0f};
    c.right = float4{right.x, right.y, right.z, 0.0f} * (th * aspect);
    c.up = float4{cam_up.x, cam_up.y, cam_up.z, 0.0f} * th;
    if (pano.type == K_CAM_ORTHO) {
        // Half the view's extent in scene units (kernel/camera.h).
        float hh = 0.5f * pano.ortho_height;
        c.right = float4{right.x, right.y, right.z, 0.0f} * (hh * aspect);
        c.up = float4{cam_up.x, cam_up.y, cam_up.z, 0.0f} * hh;
        c.pano = float4{std::bit_cast<float>(uint32_t(K_CAM_ORTHO)), 0.0f, 0.0f, 0.0f};
    } else if (pano.type != K_PANO_NONE) {
        // A panorama takes the camera's axes only (kernel/camera.h).
        c.right = float4{right.x, right.y, right.z, 0.0f};
        c.up = float4{cam_up.x, cam_up.y, cam_up.z, 0.0f};
        c.pano = float4{std::bit_cast<float>(pano.type), pano.fov, pano.lens, pano.k0};
        c.pano_range = pano.range;
        c.pano_sensor = float4{pano.sensor_w, pano.sensor_h, 0.0f, 0.0f};
    }
    c.pano_sensor.z = pano.clip_start;
    c.pano_sensor.w = pano.clip_end;
    bool unset = pano.window.x == 0.0f && pano.window.y == 0.0f && pano.window.z == 0.0f && pano.window.w == 0.0f;
    c.window = !unset ? pano.window
               : pano.type != K_PANO_NONE && pano.type != K_CAM_ORTHO ? float4{0.0f, 1.0f, 0.0f, 1.0f}
                                                                       : float4{-1.0f, 1.0f, -1.0f, 1.0f};
    c.stereo = pano.stereo;
    const CameraMotion& m = pano.motion;
    c.motion_q_pre = m.q_pre;
    c.motion_q_post = m.q_post;
    c.motion_t_pre = m.t_pre;
    c.motion_t_post = m.t_post;
    c.shutter = float4{m.on ? 1.0f : 0.0f, m.rolling ? 1.0f : 0.0f, m.rolling_duration,
                       m.steps.size() > 6 ? float(m.steps.size() / 2) : 0.0f};
    return c;
}

// ---- Mesh helpers ----------------------------------------------------------

simd_float4x4 translation(float3 t)
{
    simd_float4x4 m = matrix_identity_float4x4;
    m.columns[3] = simd_make_float4(t.x, t.y, t.z, 1.0f);
    return m;
}

simd_float4x4 scaling(float3 s)
{
    return simd_diagonal_matrix(simd_make_float4(s.x, s.y, s.z, 1.0f));
}

Mesh make_uv_sphere(float radius, uint32_t segments, uint32_t rings, uint32_t material)
{
    Mesh m;
    m.name = "sphere";
    for (uint32_t r = 0; r <= rings; r++) {
        float theta = float(M_PI) * float(r) / float(rings);
        for (uint32_t s = 0; s <= segments; s++) {
            float phi = 2.0f * float(M_PI) * float(s) / float(segments);
            float3 n{std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi)};
            m.positions.push_back(n * radius);
            m.normals.push_back(n);
        }
    }
    uint32_t stride = segments + 1;
    for (uint32_t r = 0; r < rings; r++) {
        for (uint32_t s = 0; s < segments; s++) {
            uint32_t a = r * stride + s, b = a + stride, c = b + 1, d = a + 1;
            if (r != 0) {
                m.indices.insert(m.indices.end(), {a, d, b});
                m.tri_material.push_back(material);
            }
            if (r != rings - 1) {
                m.indices.insert(m.indices.end(), {d, c, b});
                m.tri_material.push_back(material);
            }
        }
    }
    return m;
}

Mesh make_quad(float half_x, float half_z, uint32_t material)
{
    Mesh m;
    m.name = "quad";
    m.positions = {v3(-half_x, 0, -half_z), v3(half_x, 0, -half_z), v3(half_x, 0, half_z), v3(-half_x, 0, half_z)};
    m.indices = {0, 2, 1, 0, 3, 2};
    m.tri_material = {material, material};
    return m;
}

bool Material::can_be_transparent() const
{
    if (alpha_mode == AlphaMode::opaque)
        return false;
    if (!svm.empty())
        return true;
    if (alpha_mode == AlphaMode::mask)
        return tex_base_color != kNoTexture || alpha < alpha_cutoff;
    return tex_base_color != kNoTexture || alpha < 1.0f;
}

Scene make_demo_scene()
{
    Scene s;
    auto material = [&](const char* name, float3 base, float metallic, float roughness,
                        float3 emission = float3{0, 0, 0}) {
        Material m;
        m.name = name;
        m.base_color = base;
        m.metallic = metallic;
        m.roughness = roughness;
        m.emission = emission;
        s.materials.push_back(m);
        return uint32_t(s.materials.size() - 1);
    };
    uint32_t ground = material("ground", v3(0.5f, 0.5f, 0.5f), 0.0f, 0.8f);
    uint32_t red = material("red", v3(0.8f, 0.25f, 0.2f), 0.0f, 0.3f);
    uint32_t mirror = material("mirror", v3(0.9f, 0.9f, 0.9f), 1.0f, 0.0f);
    uint32_t blue = material("blue", v3(0.2f, 0.45f, 0.8f), 0.0f, 0.6f);
    uint32_t yellow = material("yellow", v3(0.85f, 0.8f, 0.3f), 1.0f, 0.35f);
    uint32_t light = material("light", v3(0, 0, 0), 0.0f, 1.0f, v3(12.0f, 10.5f, 8.5f));

    auto add = [&](Mesh m, simd_float4x4 xform) {
        s.meshes.push_back(std::move(m));
        s.instances.push_back(Instance{xform, uint32_t(s.meshes.size() - 1), {}});
    };
    add(make_quad(50.0f, 50.0f, ground), matrix_identity_float4x4);

    // One unit-sphere mesh per material, placed by instance transforms.
    auto sphere = [&](uint32_t mat, float3 c, float r) {
        add(make_uv_sphere(1.0f, 96, 48, mat), simd_mul(translation(c), scaling(v3(r, r, r))));
    };
    sphere(red, v3(0.0f, 1.0f, 0.0f), 1.0f);
    sphere(mirror, v3(-2.2f, 1.0f, -0.6f), 1.0f);
    sphere(blue, v3(2.2f, 0.7f, 0.4f), 0.7f);
    sphere(yellow, v3(0.9f, 0.35f, 1.8f), 0.35f);
    sphere(light, v3(-0.8f, 3.6f, 1.5f), 0.6f);

    // Vertical sky gradient (M0's sky) as a small environment map.
    Environment env;
    env.width = 8;
    env.height = 64;
    for (uint32_t y = 0; y < env.height; y++) {
        float v = 1.0f - (float(y) + 0.5f) / float(env.height);
        float dy = std::sin((v - 0.5f) * float(M_PI));
        float t = 0.5f * (dy + 1.0f);
        float3 c = float3{0.75f, 0.75f, 0.75f} + (float3{0.35f, 0.5f, 0.8f} - float3{0.75f, 0.75f, 0.75f}) * t;
        for (uint32_t x = 0; x < env.width; x++)
            env.pixels.push_back(c);
    }
    s.environment = std::move(env);

    SceneCamera cam;
    OrbitCamera oc; // M0's default view
    float3 o = oc.origin();
    float3 f = simd::normalize(oc.target - o);
    float3 r = simd::normalize(simd::cross(f, float3{0, 1, 0}));
    float3 u = simd::cross(r, f);
    cam.xform.columns[0] = simd_make_float4(r.x, r.y, r.z, 0);
    cam.xform.columns[1] = simd_make_float4(u.x, u.y, u.z, 0);
    cam.xform.columns[2] = simd_make_float4(-f.x, -f.y, -f.z, 0);
    cam.xform.columns[3] = simd_make_float4(o.x, o.y, o.z, 1);
    cam.yfov = oc.fov_y;
    s.camera = cam;
    return s;
}

} // namespace parhelion
