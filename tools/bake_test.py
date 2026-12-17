"""Baking (engine.bake, the server's --bake): Parhelion's bakes against Cycles' of the same scene.

    blender -b --factory-startup --python-exit-code 1 --python tools/bake_test.py \\
        -- --parhelion build/parhelion [--samples N] [--only CASE,...]

A sphere with a checker Principled material (and emission) on a floor with a cube, a sun, an
area light and a coloured world; a bumped sphere and a half transparent one. Each case bakes the
same target with Cycles (Metal) and with Parhelion (this add-on) and compares the images: their
means within 2 % (or 0.002), and the mean absolute difference within the noise bound, 1.5 times
Cycles' own (a second Cycles bake with another seed) or 2 % of the mean. The cases:
every bake type, Combined's and the light passes' Contributions, a bumped normal (the non-fast
Normal path), View From Active Camera, a half transparent target (alpha) and vertex colours
(Blender's per-vertex seeds).
"""

import os
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
import parhelion  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
os.environ["PARHELION_BINARY"] = str(Path(argv[argv.index("--parhelion") + 1]).resolve())
SAMPLES = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else 64
ONLY = set(argv[argv.index("--only") + 1].split(",")) if "--only" in argv else None
R = 96
failures = []


def check(cond, what):
    print("@@CHECK", "ok  " if cond else "FAIL", what, flush=True)
    if not cond:
        failures.append(what)


parhelion.register()
sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
cs = sc.cycles
cs.device = "GPU"
cs.samples = SAMPLES
cs.use_denoising = False
cs.use_adaptive_sampling = False
sc.render.bake.margin = 0


def material(name, color, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m, b


def target_image(m):
    """The bake's image, the material's active Image Texture node."""
    img = bpy.data.images.new("T_" + m.name, R, R, float_buffer=True, alpha=True)
    n = m.node_tree.nodes.new("ShaderNodeTexImage")
    n.image = img
    m.node_tree.nodes.active = n
    return img


bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0, 0, 1))
sphere = bpy.context.object
sphere.name = "Sphere"
bpy.ops.object.shade_smooth()
m, b = material("Checker", (0.8, 0.3, 0.1), 0.35)
nt = m.node_tree
ck = nt.nodes.new("ShaderNodeTexChecker")
ck.inputs["Scale"].default_value = 6
nt.links.new(ck.outputs[0], b.inputs["Base Color"])
b.inputs["Emission Color"].default_value = (0.2, 1.0, 0.3, 1)
b.inputs["Emission Strength"].default_value = 0.3
b.inputs["Transmission Weight"].default_value = 0.2
sphere.data.materials.append(m)
images = {"Sphere": target_image(m)}

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(-1.8, 0.4, 0.6))
bumpy = bpy.context.object
bumpy.name = "Bumpy"
bpy.ops.object.shade_smooth()
m, b = material("Bumped", (0.5, 0.6, 0.7), 0.25)
noise = m.node_tree.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 8
bump = m.node_tree.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.6
m.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
m.node_tree.links.new(bump.outputs["Normal"], b.inputs["Normal"])
bumpy.data.materials.append(m)
images["Bumpy"] = target_image(m)

bpy.ops.mesh.primitive_cube_add(size=0.8, location=(1.6, -1.2, 0.4))
glassy = bpy.context.object
glassy.name = "Glassy"
m, b = material("HalfClear", (0.2, 0.5, 0.9), 0.4)
b.inputs["Alpha"].default_value = 0.5
glassy.data.materials.append(m)
images["Glassy"] = target_image(m)
glassy.data.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
glassy.data.attributes.active_color = glassy.data.color_attributes["Col"]

bpy.ops.mesh.primitive_plane_add(size=8)
floor = bpy.context.object
mf, _ = material("Floor", (0.6, 0.6, 0.6))
floor.data.materials.append(mf)
bpy.ops.object.light_add(type="SUN", rotation=(0.6, 0.2, 0.3))
bpy.context.object.data.energy = 3
bpy.ops.object.light_add(type="AREA", location=(-2, -2, 3))
bpy.context.object.data.energy = 300
w = bpy.data.worlds.new("W")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.2, 0.3, 0.5, 1)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.location = (5, -5, 4)
cam.rotation_euler = (1.1, 0, 0.785)

# (name, target object, bake type, pass filter or None for the default, extra settings)
F = lambda *s: set(s)  # noqa: E731
CASES = [(t.lower(), "Sphere", t, None, {}) for t in
         ("COMBINED", "AO", "SHADOW", "POSITION", "NORMAL", "UV", "ROUGHNESS", "EMIT",
          "ENVIRONMENT", "DIFFUSE", "GLOSSY", "TRANSMISSION")] + [
    ("combined_emit", "Sphere", "COMBINED", F("EMIT"), {}),
    ("combined_direct_diffuse", "Sphere", "COMBINED", F("DIRECT", "DIFFUSE"), {}),
    ("combined_indirect_glossy", "Sphere", "COMBINED", F("INDIRECT", "GLOSSY", "DIFFUSE"), {}),
    ("diffuse_color", "Sphere", "DIFFUSE", F("COLOR"), {}),
    ("diffuse_direct", "Sphere", "DIFFUSE", F("DIRECT"), {}),
    ("diffuse_indirect_color", "Sphere", "DIFFUSE", F("INDIRECT", "COLOR"), {}),
    ("glossy_direct_color", "Sphere", "GLOSSY", F("DIRECT", "COLOR"), {}),
    ("normal_bump", "Bumpy", "NORMAL", None, {}),
    ("normal_bump_object", "Bumpy", "NORMAL", None, {"normal_space": "OBJECT"}),
    ("combined_bump", "Bumpy", "COMBINED", None, {}),
    ("combined_camera", "Sphere", "COMBINED", None, {"view_from": "ACTIVE_CAMERA"}),
    ("combined_alpha", "Glassy", "COMBINED", None, {}),
    ("combined_vertex_colors", "Glassy", "COMBINED", None, {"target": "VERTEX_COLORS"}),
]


def bake(engine, ob_name, kind, pass_filter, extra):
    sc.render.engine = engine
    bs = sc.render.bake
    saved = {k: getattr(bs, k) for k in extra}
    for k, v in extra.items():
        setattr(bs, k, v)
    ob = bpy.data.objects[ob_name]
    for o in sc.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    vc = extra.get("target") == "VERTEX_COLORS"
    if vc:
        data = ob.data.color_attributes["Col"].data
        data.foreach_set("color", np.zeros(len(data) * 4, np.float32))
    else:
        img = images[ob_name]
        img.pixels.foreach_set(np.zeros(R * R * 4, np.float32))
    kw = {"type": kind}
    if pass_filter is not None:
        kw["pass_filter"] = pass_filter
    try:
        bpy.ops.object.bake(**kw)
    finally:
        for k, v in saved.items():
            setattr(bs, k, v)
    if vc:
        a = np.empty(len(data) * 4, np.float32)
        data.foreach_get("color", a)
        return a.reshape(-1, 4)
    a = np.empty(R * R * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(-1, 4)


for name, ob_name, kind, pass_filter, extra in CASES:
    if ONLY and name not in ONLY:
        continue
    try:
        c = bake("CYCLES", ob_name, kind, pass_filter, extra)
        cs.seed = 1
        c2 = bake("CYCLES", ob_name, kind, pass_filter, extra)
        cs.seed = 0
        p = bake("PARHELION", ob_name, kind, pass_filter, extra)
    except RuntimeError as e:
        check(False, f"{name}: {e}")
        continue
    cm, pm = c[:, :3].mean(), p[:, :3].mean()
    scale = max(np.abs(c[:, :3]).mean(), 1e-3)
    diff = np.abs(c[:, :3] - p[:, :3]).mean() / scale
    bound = max(1.5 * np.abs(c[:, :3] - c2[:, :3]).mean() / scale, 0.02)
    adiff = np.abs(c[:, 3] - p[:, 3]).mean()
    print(f"{name}: Cycles mean {cm:.5f}, Parhelion {pm:.5f}, mean |diff| {diff:.4f} of the mean, "
          f"(bound {bound:.4f}), alpha {c[:, 3].mean():.3f} / {p[:, 3].mean():.3f}", flush=True)
    check(abs(cm - pm) <= max(0.02 * abs(cm), 0.002), f"{name}: means agree")
    check(diff <= bound, f"{name}: texels agree (noise bound)")
    check(adiff <= 0.02, f"{name}: alpha agrees")

print("@@BAKE", "FAIL " + ", ".join(failures) if failures else "OK", flush=True)
