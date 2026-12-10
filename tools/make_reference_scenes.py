"""Build HELIOS reference scenes, export them to glTF and render Cycles ground truth.

Run (headless, Blender 5.2):
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python-exit-code 1 --python tools/make_reference_scenes.py -- [--no-render] \
        [--scenes cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint] [--blend-only | --pass-refs]

Outputs (tests/scenes/):
    forest.exr                 HDRI converted from Blender's DWAB studio light (scanline, ZIP, f32 RGB);
                               (re)written only when hdri_spheres is built or the file is missing
    textures/*.png             procedural 8-bit textures of the `textures` scene
    <name>.glb                 scene geometry, materials, camera (+Y up)
    <name>_cycles.exr          Cycles reference (f32 RGB, ZIP), unless --no-render
    <name>.json                everything HELIOS needs to reproduce the render
    blend/<name>.blend         the Blender scene with its Cycles settings, paths relative
                               (--blend-only writes just these and leaves the files above alone)
    <name>_cycles_passes.exr   --pass-refs only: Cycles' Depth, Position, Normal and denoising
                               passes (multilayer EXR, PASS_REF_SAMPLES spp); writes nothing else

Every Cycles setting below is chosen so Cycles computes the plain unbiased path-traced
integral (no clamping, no filter-glossy, no light threshold, no denoise, no adaptive
sampling, box pixel filter of width 1).

Coordinate conventions: geometry is specified in glTF (Y-up) coordinates and converted to
Blender (Z-up) as blender = (x, -z, y); the glTF exporter with +Y up applies the inverse.
"""

import json
import math
import random
import struct
import sys
import time
import zlib
from pathlib import Path

import bpy
import bmesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_scene  # noqa: E402
import numpy as np
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "scenes"
HDRI_SRC = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "studiolights" / "world" / "forest.exr"
HDRI_DST = OUT / "forest.exr"

TEX_DIR = OUT / "textures"
BLEND_DIR = OUT / "blend"

# export_lights / export_tangents are False for the two original scenes (their .glb files were
# produced that way and are kept byte-for-byte); the newer scenes export both.
SCENES = {
    "cornell": dict(res=(512, 512), samples=4096),
    "hdri_spheres": dict(res=(640, 360), samples=2048),
    "material_grid": dict(res=(960, 540), samples=2048, export_lights=True, export_tangents=True),
    "textures": dict(res=(800, 600), samples=2048, export_lights=True, export_tangents=True),
    "lights": dict(res=(640, 480), samples=4096, export_lights=True, export_tangents=True),
    "dense": dict(res=(960, 540), samples=2048, export_lights=True, export_tangents=False),
    "advanced": dict(res=(960, 640), samples=2048, export_lights=True, export_tangents=True),
    "sheen": dict(res=(960, 320), samples=2048, export_lights=True, export_tangents=True),
    "carpaint": dict(res=(960, 400), samples=2048, export_lights=True, export_tangents=True),
    "subsurface": dict(res=(960, 400), samples=2048, export_lights=True, export_tangents=True),
    "many_lights": dict(res=(960, 540), samples=2048, export_lights=True, export_tangents=False),
    "volumes": dict(res=(960, 540), samples=4096, export_lights=True, export_tangents=False,
                    volume_bounces=4),
    "volume_grid": dict(res=(800, 600), samples=4096, export_lights=True, export_tangents=False,
                        volume_bounces=2),
    "production": dict(res=(1280, 720), samples=1024, export_lights=True, export_tangents=True,
                       volume_bounces=1),
    # M5 step 3: node graph inputs; exports mesh attributes for the graphs (export_scene.prepare_attributes)
    "nodes_inputs": dict(res=(1800, 800), samples=256, export_lights=False, export_tangents=True,
                         attributes=True),
    # Ray Tracing in One Weekend series (raytracing.github.io), final scene of each book
    "rtiow_cover": dict(res=(960, 540), samples=2048, export_lights=True, export_tangents=False),
    "rtnw_final": dict(res=(800, 800), samples=4096, export_lights=True, export_tangents=False,
                       volume_bounces=8),
    "rtrol_cornell": dict(res=(600, 600), samples=4096, export_lights=True, export_tangents=False),
}
HDRI_SCENES = ("hdri_spheres", "material_grid", "textures", "advanced", "sheen", "carpaint", "subsurface",
               "production")
MAX_BOUNCES = 8


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def gl2bl(p):
    """glTF (Y-up) point -> Blender (Z-up) point."""
    x, y, z = p
    return Vector((x, -z, y))


def bl2gl(p):
    """Blender (Z-up) point/direction -> glTF (Y-up)."""
    x, y, z = p
    return Vector((x, z, -y))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    no_render = "--no-render" in argv
    scenes = list(SCENES)
    if "--scenes" in argv:
        i = argv.index("--scenes") + 1
        scenes = []
        while i < len(argv) and not argv[i].startswith("--"):
            scenes.append(argv[i])
            i += 1
    for s in scenes:
        if s not in SCENES:
            raise SystemExit(f"unknown scene {s!r}; choose from {list(SCENES)}")
    return no_render, scenes


def new_empty_file():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    return sc


def make_material(name, base=(0.8, 0.8, 0.8), emission=None, strength=0.0):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    i = bsdf.inputs
    i["Base Color"].default_value = (*base, 1.0)
    i["Metallic"].default_value = 0.0
    i["Roughness"].default_value = 1.0
    i["Diffuse Roughness"].default_value = 0.0      # Lambert, not Oren-Nayar
    i["Specular IOR Level"].default_value = 0.0     # no dielectric specular layer
    i["Specular Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    i["Anisotropic"].default_value = 0.0
    i["Alpha"].default_value = 1.0
    i["Coat Weight"].default_value = 0.0
    i["Sheen Weight"].default_value = 0.0
    i["Transmission Weight"].default_value = 0.0
    i["Subsurface Weight"].default_value = 0.0
    i["Thin Film Thickness"].default_value = 0.0
    if emission is not None:
        i["Emission Color"].default_value = (*emission, 1.0)
        i["Emission Strength"].default_value = strength
        m.cycles.emission_sampling = "FRONT_BACK"    # two-sided emitter, light-sampled both sides
    else:
        i["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        i["Emission Strength"].default_value = 0.0
        m.cycles.emission_sampling = "NONE"
    m.diffuse_color = (*base, 1.0)
    return m


def oriented(face_pts, want_normal):
    """Order 4 glTF points so the right-hand normal points along want_normal."""
    a, b, c = (Vector(p) for p in face_pts[:3])
    n = (b - a).cross(c - a)
    return list(face_pts) if n.dot(Vector(want_normal)) > 0 else list(reversed(face_pts))


def add_mesh_object(sc, name, quads_gl, mat, smooth=False):
    """quads_gl: list of 4-point faces in glTF coords (already correctly wound)."""
    verts, faces, index = [], [], {}
    for q in quads_gl:
        f = []
        for p in q:
            key = tuple(round(c, 9) for c in p)
            if key not in index:
                index[key] = len(verts)
                verts.append(gl2bl(p))
            f.append(index[key])
        faces.append(f)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.validate()
    me.update()
    (me.shade_smooth if smooth else me.shade_flat)()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def add_uv_sphere(sc, name, center_gl, radius, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=radius)
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl(center_gl))   # bake into vertices
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def add_camera(sc, eye_gl, target_gl, vfov_deg):
    cam = bpy.data.cameras.new("Camera")
    cam.type = "PERSP"
    cam.sensor_fit = "VERTICAL"     # glTF yfov == cam.angle_y == the FOV Cycles renders
    cam.sensor_height = 24.0
    cam.lens = cam.sensor_height / (2.0 * math.tan(math.radians(vfov_deg) / 2.0))
    cam.shift_x = cam.shift_y = 0.0
    cam.clip_start = 0.01
    cam.clip_end = 1000.0
    cam.dof.use_dof = False
    ob = bpy.data.objects.new("Camera", cam)
    sc.collection.objects.link(ob)
    eye, tgt = gl2bl(eye_gl), gl2bl(target_gl)
    ob.location = eye
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (tgt - eye).to_track_quat("-Z", "Y")
    sc.camera = ob
    return ob


def zero_terminator_offsets(sc):
    """Cycles shadow-terminator offsets bias smooth-shaded shading; force them off."""
    for ob in sc.objects:
        if ob.type != "MESH":
            continue
        for owner in (ob, ob.cycles):
            for p in ("shadow_terminator_offset", "shadow_terminator_geometry_offset",
                      "shadow_terminator_normal_offset", "shadow_terminator_shading_offset"):
                if hasattr(owner, p):
                    setattr(owner, p, 0.0)


def check_normals(ob, expected_gl):
    """Assert every face normal of ob points along expected_gl (glTF coords)."""
    want = gl2bl(expected_gl)
    for p in ob.data.polygons:
        assert p.normal.dot(want) > 0.999, (ob.name, tuple(p.normal), tuple(want))


# --------------------------------------------------------------------------------------
# scene 1: Cornell box
# --------------------------------------------------------------------------------------

def build_cornell():
    sc = new_empty_file()
    white = make_material("White", (0.73, 0.73, 0.73))
    red = make_material("Red", (0.63, 0.065, 0.05))
    green = make_material("Green", (0.14, 0.45, 0.091))
    light = make_material("Light", (0.0, 0.0, 0.0), emission=(1.0, 12.0 / 17.0, 4.0 / 17.0), strength=17.0)

    def wall(name, pts, n, mat):
        ob = add_mesh_object(sc, name, [oriented(pts, n)], mat)
        check_normals(ob, n)
        return ob

    wall("Floor", [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], (0, 1, 0), white)
    wall("Ceiling", [(-1, 2, -1), (1, 2, -1), (1, 2, 1), (-1, 2, 1)], (0, -1, 0), white)
    wall("BackWall", [(-1, 0, -1), (1, 0, -1), (1, 2, -1), (-1, 2, -1)], (0, 0, 1), white)
    wall("LeftWall", [(-1, 0, -1), (-1, 0, 1), (-1, 2, 1), (-1, 2, -1)], (1, 0, 0), red)
    wall("RightWall", [(1, 0, -1), (1, 0, 1), (1, 2, 1), (1, 2, -1)], (-1, 0, 0), green)

    ly = 2.0 - 0.005
    wall("Light", [(-0.25, ly, -0.2), (0.25, ly, -0.2), (0.25, ly, 0.2), (-0.25, ly, 0.2)], (0, -1, 0), light)

    def box(name, cx, cz, sx, h, sz, deg):
        # rotation about glTF +Y; glTF->Blender is a proper rotation so this equals Blender +Z
        rot = Matrix.Rotation(math.radians(deg), 3, "Y")
        c = Vector((cx, 0.0, cz))
        x0, x1, z0, z1 = -sx / 2, sx / 2, -sz / 2, sz / 2
        corners = {
            (i, j, k): tuple(c + rot @ Vector((x, y, z)))
            for i, x in enumerate((x0, x1)) for j, y in enumerate((0.0, h)) for k, z in enumerate((z0, z1))
        }
        centre = c + Vector((0, h / 2, 0))
        faces = []
        for axis in range(3):
            for side in (0, 1):
                pts = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    idx = [0, 0, 0]
                    idx[axis] = side
                    others = [d for d in range(3) if d != axis]
                    idx[others[0]], idx[others[1]] = a, b
                    pts.append(corners[tuple(idx)])
                fc = sum((Vector(p) for p in pts), Vector()) / 4
                faces.append(oriented(pts, tuple(fc - centre)))
        ob = add_mesh_object(sc, name, faces, white)
        # closed + outward
        for p in ob.data.polygons:
            assert p.normal.dot(p.center - gl2bl(tuple(centre))) > 0, name
        return ob

    box("ShortBox", 0.33, 0.37, 0.6, 0.6, 0.6, -17.0)
    box("TallBox", -0.34, -0.28, 0.6, 1.2, 0.6, 17.0)

    add_camera(sc, (0.0, 1.0, 3.9), (0.0, 1.0, 0.0), 39.3077)

    w = bpy.data.worlds.new("World")
    sc.world = w
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0)


# --------------------------------------------------------------------------------------
# scene 2: spheres under an HDRI
# --------------------------------------------------------------------------------------

def build_hdri_spheres():
    sc = new_empty_file()
    grey = make_material("Ground", (0.5, 0.5, 0.5))
    red = make_material("Red", (0.8, 0.25, 0.2))
    blue = make_material("Blue", (0.2, 0.45, 0.8))
    yellow = make_material("Yellow", (0.85, 0.8, 0.3))

    g = add_mesh_object(sc, "Ground", [oriented([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)],
                                                 (0, 1, 0))], grey)
    check_normals(g, (0, 1, 0))
    add_uv_sphere(sc, "SphereRed", (0.0, 1.0, 0.0), 1.0, red)
    add_uv_sphere(sc, "SphereBlue", (1.9, 0.7, -0.3), 0.7, blue)
    add_uv_sphere(sc, "SphereYellow", (-1.4, 0.4, 0.9), 0.4, yellow)

    add_camera(sc, (0.3, 2.0, 7.0), (0.3, 0.6, 0.0), 40.0)

    img = bpy.data.images.load(str(HDRI_DST), check_existing=False)
    img.colorspace_settings.name = "Linear Rec.709"   # scene linear: no transform on load
    w = bpy.data.worlds.new("World")
    sc.world = w
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    env.interpolation = "Linear"
    env.projection = "EQUIRECTANGULAR"
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=1.0)


# --------------------------------------------------------------------------------------
# shared helpers of the newer scenes (material_grid, textures, lights)
# --------------------------------------------------------------------------------------

# Every Principled input of the newer scenes starts from this table (Blender socket names);
# per-material overrides are applied on top and the merged table is recorded in the JSON.
PRINCIPLED_BASE = {
    "Base Color": (0.8, 0.8, 0.8, 1.0),
    "Metallic": 0.0,
    "Roughness": 0.5,
    "IOR": 1.5,
    "Alpha": 1.0,
    "Thin Wall": False,
    "Diffuse Roughness": 0.0,
    "Subsurface Weight": 0.0,
    "Subsurface Radius": (1.0, 0.2, 0.1),
    "Subsurface Scale": 0.05,
    "Subsurface IOR": 1.4,
    "Subsurface Anisotropy": 0.0,
    "Specular IOR Level": 0.5,
    "Specular Tint": (1.0, 1.0, 1.0, 1.0),
    "Anisotropic": 0.0,
    "Anisotropic Rotation": 0.0,
    "Transmission Weight": 0.0,
    "Coat Weight": 0.0,
    "Coat Roughness": 0.03,
    "Coat IOR": 1.5,
    "Coat Tint": (1.0, 1.0, 1.0, 1.0),
    "Sheen Weight": 0.0,
    "Sheen Roughness": 0.5,
    "Sheen Tint": (1.0, 1.0, 1.0, 1.0),
    "Emission Color": (0.0, 0.0, 0.0, 1.0),
    "Emission Strength": 0.0,
    "Thin Film Thickness": 0.0,
    "Thin Film IOR": 1.33,
}

MAT_RECORDS = {}     # material name -> record (reset per scene)
LIGHT_RECORDS = {}   # light object name -> record (reset per scene)


def _jsonable(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    return [float(x) for x in v]


def rgba(c):
    return tuple(c) if len(c) == 4 else (*c, 1.0)


def socket(node, name):
    """Input socket by name, including ones hidden by a node option (Subsurface IOR outside
    Random Walk (Skin)), which name lookup does not find."""
    return next(i for i in node.inputs if i.name == name)


def principled(name, emission_sampling="NONE", subsurface_method="RANDOM_WALK", **over):
    """New material with a GGX Principled BSDF; kwargs override PRINCIPLED_BASE (spaces -> '_')."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.distribution = "GGX"
    bsdf.subsurface_method = subsurface_method
    vals = dict(PRINCIPLED_BASE)
    for k, v in over.items():
        key = k.replace("_", " ")
        assert key in vals, key
        vals[key] = rgba(v) if key in ("Base Color", "Specular Tint", "Coat Tint", "Sheen Tint",
                                       "Emission Color") else v
    for k, v in vals.items():
        socket(bsdf, k).default_value = v
    m.cycles.emission_sampling = emission_sampling
    m.use_backface_culling = False      # Cycles never culls; the exporter then writes doubleSided: true
    m.diffuse_color = vals["Base Color"]
    MAT_RECORDS[name] = dict(
        distribution=bsdf.distribution, subsurface_method=bsdf.subsurface_method,
        cycles_emission_sampling=emission_sampling,
        inputs_set={k: _jsonable(v) for k, v in vals.items()},
        inputs_read_back={k: _jsonable(socket(bsdf, k).default_value) for k in vals},
        links=[], unrepresentable_in_gltf=[])
    return m, bsdf


def link(m, from_socket, to_socket, note):
    m.node_tree.links.new(from_socket, to_socket)
    MAT_RECORDS[m.name]["links"].append(note)


def add_uv_sphere_uv(sc, name, center_gl, radius, mat, u=64, v=32):
    """UV sphere with a UV map (needed for tangents), vertices baked in, smooth shaded."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")      # calc_uvs writes into an existing UV layer
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius, calc_uvs=True)
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl(center_gl))
    bm.to_mesh(me)
    bm.free()
    assert me.uv_layers[0].name == "UVMap"
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def quad_gl(center, right, up, half_w, half_h):
    """4 glTF points (CCW seen from the front = right x up) + UVs (0,0)..(1,1), u along right, v along up."""
    c, r, u = Vector(center), Vector(right).normalized(), Vector(up).normalized()
    pts = [c - r * half_w - u * half_h, c + r * half_w - u * half_h,
           c + r * half_w + u * half_h, c - r * half_w + u * half_h]
    return [tuple(p) for p in pts], [(0, 0), (1, 0), (1, 1), (0, 1)]


def add_uv_mesh(sc, name, faces, mat, smooth=False):
    """faces: list of (pts_gl, uvs) with pts already wound CCW from the front; one UV island per face."""
    verts, polys, uvs = [], [], []
    for pts, fuv in faces:
        polys.append(list(range(len(verts), len(verts) + len(pts))))
        verts.extend(gl2bl(p) for p in pts)
        uvs.extend(fuv)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], polys)
    me.validate()
    # faces are not welded: flat shading and per-face UV islands split every corner in glTF anyway
    uvl = me.uv_layers.new(name="UVMap")
    assert len(uvl.data) == len(uvs)
    for li, uv in enumerate(uvs):
        uvl.data[li].uv = uv
    me.update()
    (me.shade_smooth if smooth else me.shade_flat)()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def box_faces(center, size, deg_y):
    """6 outward faces of an axis-aligned cube rotated about glTF +Y; each face UV 0..1."""
    rot = Matrix.Rotation(math.radians(deg_y), 3, "Y")
    c, h = Vector(center), size / 2
    faces = []
    for n in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        n = Vector(n)
        u = Vector((0, 0, -1)) if n.y > 0.5 else Vector((0, 0, 1)) if n.y < -0.5 else Vector((0, 1, 0))
        r = u.cross(n)
        faces.append(quad_gl(c + rot @ (n * h), rot @ r, rot @ u, h, h))
    return faces


def hdri_world(sc, strength):
    """World exactly as hdri_spheres sets it up, with a given Background strength."""
    img = bpy.data.images.load(str(HDRI_DST), check_existing=False)
    img.colorspace_settings.name = "Linear Rec.709"
    w = bpy.data.worlds.new("World")
    sc.world = w
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    env.interpolation = "Linear"
    env.projection = "EQUIRECTANGULAR"
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def black_world(sc):
    w = bpy.data.worlds.new("World")
    sc.world = w
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0


def add_light(sc, name, kind, pos_gl, dir_gl, energy, color, **props):
    """Light whose -Z axis points along dir_gl (glTF coords). Blender 5.2 gives every new light a
    node tree (Emission: Color white, Strength 1 -> Light Output) that Cycles always evaluates
    (light.use_nodes cannot be switched off any more, and an emptied tree renders black); it is
    kept unchanged, so the Cycles emission is exactly energy x color. See export_glb for the SUN
    export workaround."""
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    ld.use_temperature = False
    ld.exposure = 0.0
    ld.normalize = True
    ld.use_custom_distance = False
    ld.use_shadow = True
    ld.diffuse_factor = ld.specular_factor = ld.transmission_factor = ld.volume_factor = 1.0
    em = [n for n in ld.node_tree.nodes if n.type == "EMISSION"]
    assert len(em) == 1 and em[0].inputs["Strength"].default_value == 1.0
    assert tuple(em[0].inputs["Color"].default_value) == (1.0, 1.0, 1.0, 1.0)
    assert em[0].outputs[0].links[0].to_node.type == "OUTPUT_LIGHT"
    ld.cycles.use_multiple_importance_sampling = True
    ld.cycles.max_bounces = 1024
    ld.cycles.is_caustics_light = False
    if hasattr(ld, "use_soft_falloff"):
        ld.use_soft_falloff = False
    for k, v in props.items():
        setattr(ld, k, v)
    ob = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(ob)
    ob.location = gl2bl(pos_gl)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = gl2bl(dir_gl).normalized().to_track_quat("-Z", "Y")
    rec = dict(blender_type=kind, energy=energy,
               energy_unit="W/m^2 (irradiance)" if kind == "SUN" else "W",
               color=list(color), shadow_soft_size=ld.shadow_soft_size,
               position_gl=list(pos_gl), direction_gl=list(Vector(dir_gl).normalized()),
               use_temperature=ld.use_temperature, exposure=ld.exposure, normalize=ld.normalize,
               node_tree="default 5.2 light tree: Emission (Color (1,1,1,1), Strength 1) -> Light Output; "
                         "Cycles emission = energy x color x 1",
               use_custom_distance=ld.use_custom_distance,
               use_soft_falloff=getattr(ld, "use_soft_falloff", None),
               cycles=dict(use_multiple_importance_sampling=ld.cycles.use_multiple_importance_sampling,
                           max_bounces=ld.cycles.max_bounces, is_caustics_light=ld.cycles.is_caustics_light))
    if kind == "SPOT":
        rec.update(spot_size=ld.spot_size, spot_size_deg=math.degrees(ld.spot_size),
                   spot_blend=ld.spot_blend, use_square=ld.use_square)
    if kind == "SUN":
        rec.update(angle=ld.angle)
    LIGHT_RECORDS[name] = rec
    return ob


# --------------------------------------------------------------------------------------
# procedural textures (8-bit PNG via Blender's image API)
# --------------------------------------------------------------------------------------

def srgb_encode(lin):
    lin = np.clip(np.asarray(lin, np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def srgb_decode(enc):
    enc = np.asarray(enc, np.float64)
    return np.where(enc <= 0.04045, enc / 12.92, np.power((enc + 0.055) / 1.055, 2.4))


def to_u8(x):
    return np.clip(np.round(np.asarray(x, np.float64) * 255.0), 0, 255).astype(np.uint8)


def uv_grid(w, h):
    """Texel-centre coordinates in glTF convention: u right, t down (row 0 = top of the PNG)."""
    u = (np.arange(w) + 0.5) / w
    t = (np.arange(h) + 0.5) / h
    return np.meshgrid(u, t)


def save_png_u8(fname, u8, colorspace):
    """u8: H x W x C uint8, row 0 = top of the image. Written with Image.save (no colour transform
    for byte images) and verified by reading the file back with OpenImageIO."""
    h, w, c = u8.shape
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = TEX_DIR / fname
    img = bpy.data.images.new(fname, w, h, alpha=(c == 4), float_buffer=False)
    img.colorspace_settings.name = colorspace
    px = np.ones((h, w, 4), np.float32)
    px[..., :c] = u8.astype(np.float32) / 255.0
    img.pixels.foreach_set(px[::-1].ravel())          # Blender pixel rows are bottom-up
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    import OpenImageIO as oiio
    cfg = oiio.ImageSpec()
    cfg.attribute("oiio:UnassociatedAlpha", 1)       # read the stored (straight) RGB, not premultiplied
    buf = oiio.ImageBuf(str(path), 0, 0, cfg)
    spec = buf.spec()
    back = buf.get_pixels(oiio.UINT8)
    assert spec.nchannels == c and spec.format == oiio.UINT8, (fname, spec.nchannels, spec.format)
    assert np.array_equal(back.reshape(h, w, c), u8), f"{fname}: PNG round trip changed pixels"
    import hashlib
    return dict(file=f"textures/{fname}", size=[w, h], channels=c, bits=8, colorspace=colorspace,
                sha1=hashlib.sha1(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)


def load_tex_node(m, fname, colorspace, x=-600, y=0):
    img = bpy.data.images.load(str(TEX_DIR / fname), check_existing=True)
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "STRAIGHT"
    n = m.node_tree.nodes.new("ShaderNodeTexImage")
    n.image = img
    n.interpolation = "Linear"
    n.projection = "FLAT"
    n.extension = "REPEAT"
    n.location = (x, y)
    return n


def make_textures():
    tex = {}
    # ground checker: 512x512, 8x8 checks, linear (0.8,0.8,0.8) / (0.2,0.2,0.25) stored sRGB
    u, t = uv_grid(512, 512)
    a, b = np.array([0.8, 0.8, 0.8]), np.array([0.2, 0.2, 0.25])
    even = ((np.floor(u * 8) + np.floor(t * 8)) % 2 == 0)[..., None]
    u8 = to_u8(srgb_encode(np.where(even, a, b)))
    rec = save_png_u8("checker.png", u8, "sRGB")
    rec.update(content="8x8 checks; texel (u,t) with floor(8u)+floor(8t) even (incl. the top-left check) "
                       "= colour A, else colour B",
               colour_A_linear=a.tolist(), colour_B_linear=b.tolist(),
               colour_A_u8=u8[0, 0].tolist(), colour_B_u8=u8[0, 64].tolist(),
               colour_A_decoded_linear=srgb_decode(u8[0, 0] / 255.0).tolist(),
               colour_B_decoded_linear=srgb_decode(u8[0, 64] / 255.0).tolist())
    tex["checker"] = rec

    # sphere base colour: 12 longitude hue bands x 8 latitude bands (odd latitude bands at 45 %)
    u, t = uv_grid(512, 256)
    pal = np.array([[0.8, 0.1, 0.08], [0.85, 0.4, 0.05], [0.8, 0.75, 0.1], [0.15, 0.6, 0.12],
                    [0.08, 0.3, 0.8], [0.5, 0.12, 0.7]])
    col = pal[(np.floor(u * 12).astype(int)) % 6]
    col = col * np.where((np.floor(t * 8).astype(int) % 2) == 1, 0.45, 1.0)[..., None]
    rec = save_png_u8("stripes_basecolor.png", to_u8(srgb_encode(col)), "sRGB")
    rec.update(content="12 longitude bands cycling 6 linear colours " + json.dumps(pal.tolist()) +
                       ", odd latitude bands (of 8, counted from the top) scaled by 0.45 (linear)")
    tex["stripes_basecolor"] = rec

    # sphere metallic-roughness (glTF packing: R unused = 0, G = roughness, B = metallic), Non-Color
    u, t = uv_grid(256, 128)
    rough = np.where((np.floor(u * 16).astype(int) % 2) == 0, 0.15, 0.7)
    metal = np.where((np.floor(t * 6).astype(int) % 2) == 1, 1.0, 0.0)
    mr = np.stack([np.zeros_like(u), rough, metal], -1)
    u8 = to_u8(mr)
    rec = save_png_u8("sphere_metal_rough.png", u8, "Non-Color")
    rec.update(content="R = 0 (unused); G = roughness: 16 longitude bands alternating 0.15 / 0.7 "
                       "(stored %d / %d); B = metallic: 6 latitude bands (from the top) 0,1,0,1,0,1"
                       % (u8[0, 0, 1], u8[0, 8, 1]))
    tex["sphere_metal_rough"] = rec

    # tangent-space normal map: 4x4 round bumps (raised), OpenGL convention (+Y = +v = up in image)
    n_px = 512
    u, t = uv_grid(n_px, n_px)
    x = (u * 4) % 1.0 - 0.5            # cell-local coordinates, x right
    y = -((t * 4) % 1.0 - 0.5)          # y up (towards the top of the image = +v)
    r = np.hypot(x, y)
    R = 0.42                            # bump radius in cell units
    # height h = A cos^2(pi r / 2R) for r < R; slopes in cell units, max tilt ~ 55 deg
    A = 1.4 / (math.pi / (2 * R))
    s = np.where(r < R, -A * (math.pi / (2 * R)) * np.sin(math.pi * r / R), 0.0)  # dh/dr
    with np.errstate(invalid="ignore", divide="ignore"):
        dhdx = np.where(r > 0, s * x / r, 0.0)
        dhdy = np.where(r > 0, s * y / r, 0.0)
    nrm = np.stack([-dhdx, -dhdy, np.ones_like(r)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    u8 = to_u8(nrm * 0.5 + 0.5)
    rec = save_png_u8("bumps_normal.png", u8, "Non-Color")
    rec.update(content="4x4 raised round bumps, radius 0.42 cell, height A cos^2(pi r/(2R)), max tilt "
                       "%.1f deg; tangent-space, OpenGL/glTF convention (+X = +u, +Y = +v = towards the "
                       "top of the PNG); encoding byte = round((n*0.5+0.5)*255); flat = %s"
                       % (math.degrees(math.atan(1.4)), u8[0, 0].tolist()))
    tex["bumps_normal"] = rec

    # alpha cut-out (RGBA, sRGB colour, alpha exactly 0 or 1): ring + centre disc.
    # RGB is defined everywhere (also where alpha = 0) so premultiplied and straight filtering agree.
    u, t = uv_grid(512, 512)
    rr = np.hypot(u - 0.5, t - 0.5)
    alpha = (((rr >= 0.25) & (rr <= 0.45)) | (rr <= 0.1)).astype(np.float64)
    rgb = np.stack([0.15 + 0.6 * u, np.full_like(u, 0.55), 0.1 + 0.3 * t], -1)
    u8 = np.concatenate([to_u8(srgb_encode(rgb)), to_u8(alpha)[..., None]], -1)
    assert set(np.unique(u8[..., 3]).tolist()) == {0, 255}
    rec = save_png_u8("cutout_rgba.png", u8, "sRGB")
    rec.update(content="alpha = 1 for 0.25 <= r <= 0.45 or r <= 0.1 (r = distance of the texel centre from "
                       "(0.5,0.5) in uv), else 0 (bytes are exactly 0 / 255); RGB everywhere = sRGB(linear "
                       "(0.15+0.6u, 0.55, 0.1+0.3t)), t measured from the top row")
    tex["cutout_rgba"] = rec

    # emissive: 4x4 cells alternating orange / cyan with black 8-px grid lines, sRGB
    u, t = uv_grid(256, 256)
    cell = (np.floor(u * 4) + np.floor(t * 4)) % 2 == 0
    col = np.where(cell[..., None], np.array([1.0, 0.45, 0.08]), np.array([0.1, 0.55, 1.0]))
    px_u, px_t = (u * 256) % 64, (t * 256) % 64
    line = (px_u < 4) | (px_u > 60) | (px_t < 4) | (px_t > 60)
    col = np.where(line[..., None], 0.0, col)
    rec = save_png_u8("emissive.png", to_u8(srgb_encode(col)), "sRGB")
    rec.update(content="4x4 cells, linear orange (1,0.45,0.08) / cyan (0.1,0.55,1) checker, black 8-px "
                       "grid lines (4 px each side of every cell border, incl. the outer border)")
    tex["emissive"] = rec
    return tex


# --------------------------------------------------------------------------------------
# scene 3: material grid under the HDRI
# --------------------------------------------------------------------------------------

def build_material_grid():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    rough6 = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    rows.append([("dielectric_r%.2f" % r, dict(Base_Color=(0.8, 0.2, 0.2), Metallic=0.0, Roughness=r,
                                                IOR=1.5, Specular_IOR_Level=0.5)) for r in rough6])
    rows.append([("metal_r%.2f" % r, dict(Base_Color=(0.95, 0.64, 0.54), Metallic=1.0, Roughness=r))
                 for r in rough6])
    row3 = []
    for lv in (0.0, 0.25, 0.5, 0.75, 1.0):
        row3.append(("speclevel_%.2f" % lv, dict(Base_Color=(0.2, 0.4, 0.8), Roughness=0.3, Metallic=0.0,
                                                  Specular_IOR_Level=lv)))
    row3.append(("speclevel_0.50_tint", dict(Base_Color=(0.2, 0.4, 0.8), Roughness=0.3, Metallic=0.0,
                                              Specular_IOR_Level=0.5, Specular_Tint=(1.0, 0.5, 0.2))))
    rows.append(row3)
    rows.append([("glass_r%.2f" % r, dict(Base_Color=(1.0, 1.0, 1.0), Transmission_Weight=1.0, IOR=1.45,
                                           Roughness=r)) for r in (0.0, 0.05, 0.2, 0.4, 0.7, 1.0)])
    rows.append([("coat_w%.2f_cr%.2f" % (w, cr), dict(Base_Color=(0.1, 0.3, 0.1), Roughness=0.6, Coat_Weight=w,
                                                      Coat_Roughness=cr, Coat_IOR=1.5,
                                                      Coat_Tint=(1.0, 1.0, 1.0)))
                 for w, cr in zip([0, 0.25, 0.5, 1, 1, 1], [0.03, 0.03, 0.03, 0.03, 0.3, 0.7])])
    row6 = [("mixed_metallic%.2f" % mv, dict(Base_Color=(0.9, 0.6, 0.2), Roughness=0.3, Metallic=mv))
            for mv in (0.25, 0.5, 0.75)]
    row6 += [("mixed_transmission%.2f" % tv, dict(Base_Color=(0.9, 0.9, 0.9), Roughness=0.1, Transmission_Weight=tv))
             for tv in (0.25, 0.5)]
    row6.append(("mixed_ior2.0", dict(Base_Color=(0.05, 0.05, 0.05), Roughness=0.05, IOR=2.0)))
    rows.append(row6)

    layout = {}
    for ri, row in enumerate(rows):
        for ci, (mname, over) in enumerate(row):
            name = "R%dC%d_%s" % (ri + 1, ci + 1, mname)
            m, _ = principled(name, **over)
            centre = (-2.5 + ci * 1.0, 2.5 - ri * 1.0, 0.0)
            add_uv_sphere_uv(sc, "Sphere_" + name, centre, 0.4, m)
            MAT_RECORDS[name]["object"] = "Sphere_" + name
            MAT_RECORDS[name]["row"], MAT_RECORDS[name]["column"] = ri + 1, ci + 1
            MAT_RECORDS[name]["sphere_center_gl"] = list(centre)
            layout[name] = centre

    add_camera(sc, (0.0, 0.0, 10.0), (0.0, 0.0, 0.0), 35.0)
    hdri_world(sc, 1.0)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=1.0,
                    materials_note="Principled BSDF, distribution GGX, one material per sphere; see "
                                   "material_records (inputs set + exported glTF material)",
                    extra=dict(layout=dict(
                        grid="6 rows x 6 columns of UV spheres (64 x 32 segments, radius 0.4, smooth shaded, "
                             "UV map from bmesh calc_uvs), spacing 1.0, centres x = -2.5 + col, y = 2.5 - row "
                             "(row/col 0-based), z = 0 (glTF coords); no ground; camera at (0,0,10) looking -Z",
                        rows=["1 dielectric roughness sweep", "2 metal roughness sweep",
                              "3 specular IOR level sweep (+ specular tint)", "4 glass roughness sweep",
                              "5 coat sweep", "6 mixed"])))


# --------------------------------------------------------------------------------------
# scenes 3b / 3c: advanced Principled inputs (thin film, anisotropy, sheen) under the HDRI
# --------------------------------------------------------------------------------------

def sphere_grid(sc, rows, radius=0.4, spacing=1.0, tangent_rows=()):
    """One UV sphere per material, rows top to bottom; rows in tangent_rows get a UV-map
    Tangent node linked to the Principled Tangent input (glTF anisotropy uses mesh tangents)."""
    ncols = max(len(r) for r in rows)
    for ri, row in enumerate(rows):
        for ci, (mname, over) in enumerate(row):
            name = "R%dC%d_%s" % (ri + 1, ci + 1, mname)
            m, bsdf = principled(name, **over)
            if ri in tangent_rows:
                t = m.node_tree.nodes.new("ShaderNodeTangent")
                t.direction_type = "UV_MAP"
                t.uv_map = "UVMap"
                t.location = (-300, -400)
                link(m, t.outputs["Tangent"], bsdf.inputs["Tangent"], "Tangent (UV_MAP, UVMap) -> Tangent")
            centre = (spacing * (ci - (ncols - 1) / 2.0), spacing * ((len(rows) - 1) / 2.0 - ri), 0.0)
            add_uv_sphere_uv(sc, "Sphere_" + name, centre, radius, m)
            MAT_RECORDS[name]["object"] = "Sphere_" + name
            MAT_RECORDS[name]["row"], MAT_RECORDS[name]["column"] = ri + 1, ci + 1
            MAT_RECORDS[name]["sphere_center_gl"] = list(centre)


def build_advanced():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    dark = (0.03, 0.03, 0.03)
    rows = [
        # 1: thin film on a dark dielectric
        [("film_diel_%d" % t, dict(Base_Color=dark, Roughness=0.1, Thin_Film_Thickness=float(t),
                                   Thin_Film_IOR=1.33)) for t in (150, 300, 450, 600, 900)]
        + [("film_diel_400_ior2", dict(Base_Color=dark, Roughness=0.1, Thin_Film_Thickness=400.0,
                                        Thin_Film_IOR=2.0))],
        # 2: thin film on metal (F82 -> n, k)
        [("film_metal_%d" % t, dict(Base_Color=(0.9, 0.9, 0.9), Metallic=1.0, Roughness=0.15,
                                    Thin_Film_Thickness=float(t), Thin_Film_IOR=1.5)) for t in (200, 350, 500, 700)]
        + [("film_gold_300", dict(Base_Color=(1.0, 0.71, 0.29), Metallic=1.0, Roughness=0.15,
                                  Thin_Film_Thickness=300.0, Thin_Film_IOR=1.4)),
           ("film_metal_tint_400", dict(Base_Color=(0.9, 0.9, 0.9), Metallic=1.0, Roughness=0.15,
                                        Specular_Tint=(1.0, 0.6, 0.3), Thin_Film_Thickness=400.0,
                                        Thin_Film_IOR=1.5))],
        # 3: thin film on glass, and coat over a filmed metal
        [("film_glass_r%.2f_%d" % (r, t), dict(Base_Color=(1.0, 1.0, 1.0), Transmission_Weight=1.0, IOR=1.45,
                                               Roughness=r, Thin_Film_Thickness=float(t), Thin_Film_IOR=1.33))
         for r, t in ((0.0, 300), (0.1, 500), (0.0, 800), (0.3, 400))]
        + [("coat_film_metal", dict(Base_Color=(0.6, 0.1, 0.1), Metallic=1.0, Roughness=0.35, Coat_Weight=1.0,
                                    Coat_Roughness=0.03, Thin_Film_Thickness=350.0, Thin_Film_IOR=1.5)),
           ("coat_metal", dict(Base_Color=(0.1, 0.2, 0.6), Metallic=1.0, Roughness=0.4, Coat_Weight=1.0,
                               Coat_Roughness=0.03))],
        # 4: anisotropy (mesh tangent)
        [("aniso_metal_%.2f_rot%.2f" % (a, rot), dict(Base_Color=(0.9, 0.9, 0.9), Metallic=1.0, Roughness=0.35,
                                                      Anisotropic=a, Anisotropic_Rotation=rot))
         for a, rot in ((0.5, 0.0), (1.0, 0.0), (1.0, 0.25), (1.0, 0.125))]
        + [("aniso_diel_1.00", dict(Base_Color=(0.1, 0.1, 0.4), Roughness=0.3, Anisotropic=1.0)),
           ("aniso_film_metal", dict(Base_Color=(0.9, 0.9, 0.9), Metallic=1.0, Roughness=0.3, Anisotropic=0.8,
                                     Thin_Film_Thickness=450.0, Thin_Film_IOR=1.5))],
    ]
    sphere_grid(sc, rows, tangent_rows=(3,))
    add_camera(sc, (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), 35.0)
    hdri_world(sc, 1.0)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=1.0,
                    materials_note="Principled BSDF, GGX; thin film, anisotropy (UV-map tangent), coat",
                    extra=dict(layout=dict(grid="4 rows x 6 UV spheres, radius 0.4, spacing 1.0, centred; "
                                                "camera at (0,0,9) looking -Z",
                                           rows=["1 thin film on dielectric", "2 thin film on metal",
                                                 "3 thin film on glass; coat over (filmed) metal",
                                                 "4 anisotropic metal / dielectric"])))


def build_sheen():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    base = (0.25, 0.02, 0.04)
    rows = [[("sheen_r%.2f" % r, dict(Base_Color=base, Roughness=0.6, Sheen_Weight=1.0, Sheen_Roughness=r,
                                      Sheen_Tint=(1.0, 1.0, 1.0))) for r in (0.1, 0.3, 0.5, 0.8)]
            + [("sheen_tint", dict(Base_Color=(0.02, 0.05, 0.2), Roughness=0.6, Sheen_Weight=1.0,
                                   Sheen_Roughness=0.4, Sheen_Tint=(0.9, 0.7, 0.3))),
               ("sheen_half_coat", dict(Base_Color=base, Roughness=0.6, Sheen_Weight=0.5, Sheen_Roughness=0.5,
                                        Coat_Weight=1.0, Coat_Roughness=0.1))]]
    sphere_grid(sc, rows)
    add_camera(sc, (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), 35.0)
    hdri_world(sc, 1.0)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=1.0,
                    materials_note="Principled BSDF, GGX, sheen",
                    extra=dict(layout=dict(grid="1 row x 6 UV spheres, radius 0.4, spacing 1.0, centred; "
                                                "camera at (0,0,9) looking -Z")))


def build_subsurface():
    """Random-walk subsurface: 2 rows x 5 UV spheres (radius 0.4) in the forest HDRI plus a
    sun from behind (translucency). Row 1 Random Walk, row 2 Random Walk (Skin)."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    skin = (0.8, 0.45, 0.35)
    common = dict(Base_Color=skin, Roughness=0.4, Subsurface_Weight=1.0, Subsurface_Radius=(1.0, 0.2, 0.1),
                  Subsurface_Scale=0.1)
    def v(**kw):
        d = dict(common); d.update(kw); return d
    rows = [
        ("RANDOM_WALK", [("rw", v()),
                         ("rw_aniso", v(Subsurface_Anisotropy=0.8)),
                         ("rw_half", v(Subsurface_Weight=0.5, Roughness=0.2)),
                         ("rw_deep", v(Base_Color=(0.9, 0.9, 0.9), Subsurface_Radius=(1.0, 1.0, 1.0),
                                       Subsurface_Scale=0.5)),
                         ("rw_jade", v(Base_Color=(0.3, 0.7, 0.4), Subsurface_Radius=(0.5, 1.0, 0.6),
                                       Subsurface_Scale=0.2, Roughness=0.1))]),
        ("RANDOM_WALK_SKIN", [("skin", v()),
                              ("skin_back", v(Subsurface_Anisotropy=-0.5)),
                              ("skin_ior", v(Subsurface_IOR=1.2, Subsurface_Anisotropy=0.6)),
                              ("skin_deep", v(Base_Color=(0.9, 0.9, 0.9), Subsurface_Radius=(1.0, 1.0, 1.0),
                                              Subsurface_Scale=0.5)),
                              ("rw_no_blue", v(Subsurface_Radius=(1.0, 0.2, 0.0)))]),
    ]
    ncols = max(len(r) for _, r in rows)
    for ri, (method, row) in enumerate(rows):
        for ci, (mname, over) in enumerate(row):
            name = "R%dC%d_%s" % (ri + 1, ci + 1, mname)
            m, bsdf = principled(name, subsurface_method="RANDOM_WALK" if mname.startswith("rw") else method,
                                 **over)
            centre = (1.0 * (ci - (ncols - 1) / 2.0), 1.0 * ((len(rows) - 1) / 2.0 - ri), 0.0)
            add_uv_sphere_uv(sc, "Sphere_" + name, centre, 0.4, m)
            MAT_RECORDS[name]["object"] = "Sphere_" + name
            MAT_RECORDS[name]["row"], MAT_RECORDS[name]["column"] = ri + 1, ci + 1
            MAT_RECORDS[name]["sphere_center_gl"] = list(centre)
    add_camera(sc, (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), 22.0)
    hdri_world(sc, 0.6)
    add_light(sc, "Sun_back", "SUN", (0.0, 3.0, -5.0), (0.0, -0.4, 1.0), 3.0, (1.0, 0.95, 0.9), angle=0.0)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=0.6,
                    materials_note="Principled BSDF, GGX, random-walk subsurface",
                    extra=dict(layout=dict(grid="2 rows x 5 UV spheres, radius 0.4, spacing 1.0, centred; "
                                                "camera at (0,0,9) looking -Z; sun from behind")))


def build_many_lights():
    """Light-tree test: a 12 m floor lit by 160 small emissive quads (8 colours, strengths 5..80,
    two-sided) in a 16 x 10 grid 1.5 m up, 16 point lights and 2 spots of random colours, over
    a few grey and glossy objects; black world."""
    import random
    rnd = random.Random(7)
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    lam = dict(Roughness=1.0, Specular_IOR_Level=0.0)
    floor, _ = principled("Floor", Base_Color=(0.6, 0.6, 0.6), **lam)
    grey, _ = principled("Grey", Base_Color=(0.5, 0.5, 0.5), **lam)
    gloss, _ = principled("Glossy", Base_Color=(0.2, 0.25, 0.4), Roughness=0.15)
    metal, _ = principled("Metal", Base_Color=(0.9, 0.7, 0.4), Metallic=1.0, Roughness=0.25)
    add_mesh_object(sc, "Floor", [oriented([(-6, 0, -6), (6, 0, -6), (6, 0, 6), (-6, 0, 6)], (0, 1, 0))], floor)
    for i, (x, z, r, m) in enumerate([(-2.0, -1.0, 0.6, grey), (0.0, 0.5, 0.7, gloss), (2.2, -0.5, 0.6, metal),
                                      (-0.8, 2.0, 0.4, gloss), (1.2, 2.4, 0.45, grey)]):
        add_uv_sphere_uv(sc, "Sphere%d" % i, (x, r, z), r, m)
    add_uv_mesh(sc, "Box", box_faces((-3.2, 0.5, 1.5), 1.0, 30.0), grey)
    palette = []
    for k in range(8):
        hue = k / 8.0
        col = tuple(0.5 + 0.5 * math.cos(2 * math.pi * (hue + o)) for o in (0.0, 1 / 3, 2 / 3))
        strength = 5.0 * (2.0 ** (k % 5))
        m, _ = principled("Emit%d" % k, emission_sampling="FRONT_BACK", Base_Color=(0.0, 0.0, 0.0),
                          Emission_Color=col, Emission_Strength=strength, **lam)
        palette.append(m)
    n = 0
    for gx in range(16):
        for gz in range(10):
            x = -5.25 + 0.7 * gx + rnd.uniform(-0.15, 0.15)
            z = -4.5 + 0.9 * gz + rnd.uniform(-0.2, 0.2)
            h = 0.12
            q = [(x - h, 1.5, z - h), (x + h, 1.5, z - h), (x + h, 1.5, z + h), (x - h, 1.5, z + h)]
            add_mesh_object(sc, "Emitter%03d" % n, [oriented(q, (0, -1, 0))], rnd.choice(palette))
            n += 1
    for i in range(16):
        pos = (rnd.uniform(-5, 5), rnd.uniform(0.3, 1.2), rnd.uniform(-5, 5))
        col = (rnd.uniform(0.3, 1.0), rnd.uniform(0.3, 1.0), rnd.uniform(0.3, 1.0))
        add_light(sc, "Point%02d" % i, "POINT", pos, (0.0, -1.0, 0.0), rnd.uniform(5.0, 40.0), col,
                  shadow_soft_size=0.0)
    for i, (pos, tgt) in enumerate([((-4.0, 3.0, 3.0), (-2.0, 0.0, -1.0)), ((4.0, 3.5, 2.0), (2.2, 0.0, -0.5))]):
        d = tuple(t - p for p, t in zip(pos, tgt))
        add_light(sc, "Spot%d" % i, "SPOT", pos, d, 300.0, (1.0, 0.95, 0.9), shadow_soft_size=0.0,
                  spot_size=math.radians(40.0), spot_blend=0.2, use_square=False, show_cone=False)
    add_camera(sc, (0.0, 4.5, 8.0), (0.0, 0.3, 0.0), 45.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX); emitters two-sided (FRONT_BACK)",
                    extra=dict(layout=dict(floor="12 m quad at y = 0",
                                           emitters="160 quads 0.24 m, y = 1.5, facing down, 8 materials",
                                           lights="16 point, 2 spot")))


def volume_material(name, color=(0.5, 0.5, 0.5), density=1.0, absorption_color=(0.0, 0.0, 0.0),
                    anisotropy=0.0, emission_color=(1.0, 1.0, 1.0), emission_strength=0.0, surface=None):
    """Material with a Principled Volume (Cycles svm_node_principled_volume); `surface`: None for
    a volume-only material (no surface shader), else Principled BSDF overrides as for principled().
    The volume inputs go into MAT_RECORDS[name]["helios_volume"], which HELIOS reads (glTF has
    no participating media)."""
    m, bsdf = principled(name, **(surface or {}))
    nt = m.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vals = {"Color": rgba(color), "Density": density, "Absorption Color": rgba(absorption_color),
            "Anisotropy": anisotropy, "Emission Color": rgba(emission_color),
            "Emission Strength": emission_strength, "Blackbody Intensity": 0.0}
    for k, v in vals.items():
        vol.inputs[k].default_value = v
    vol.inputs["Density Attribute"].default_value = "density"
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    if surface is None:
        nt.nodes.remove(bsdf)
    MAT_RECORDS[name]["helios_volume"] = dict(
        no_surface=surface is None, color=list(color), density=density,
        absorption_color=list(absorption_color), anisotropy=anisotropy,
        emission_color=list(emission_color), emission_strength=emission_strength,
        inputs_read_back={k: _jsonable(vol.inputs[k].default_value) for k in vals})
    if surface is None:
        MAT_RECORDS[name]["unrepresentable_in_gltf"].append(
            "volume-only material (no surface shader): the glTF material is a placeholder; HELIOS reads "
            "helios_volume and treats the mesh as the boundary of the medium")
    m.cycles.volume_interpolation = "LINEAR"
    return m


def build_volumes():
    """Homogeneous media: a scattering fog cube (volume only), an absorbing glass sphere (Principled
    BSDF glass + absorbing volume), an emissive smoke sphere (volume only) and a milky glass sphere
    (glass + scattering volume) on a floor before a wall, lit by an emissive quad, a point light and
    a spot shining through the fog; black world, 4 volume bounces."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    lam = dict(Roughness=1.0, Specular_IOR_Level=0.0)
    grey, _ = principled("Grey", Base_Color=(0.5, 0.5, 0.5), **lam)
    add_mesh_object(sc, "Floor", [oriented([(-5, 0, -3), (5, 0, -3), (5, 0, 4), (-5, 0, 4)], (0, 1, 0))], grey)
    add_mesh_object(sc, "Wall", [oriented([(-5, 0, -3), (5, 0, -3), (5, 4, -3), (-5, 4, -3)], (0, 0, 1))], grey)
    fog = volume_material("Fog", color=(0.8, 0.8, 0.8), density=1.5, anisotropy=0.4)
    add_uv_mesh(sc, "FogCube", box_faces((-1.7, 0.61, 0.0), 1.2, 20.0), fog)
    glass = dict(Base_Color=(1.0, 1.0, 1.0), Roughness=0.0, IOR=1.45, Transmission_Weight=1.0)
    amber = volume_material("AmberGlass", color=(0.0, 0.0, 0.0), density=2.0, absorption_color=(0.9, 0.5, 0.2),
                            surface=glass)
    add_uv_sphere_uv(sc, "AmberSphere", (0.0, 0.6, 0.2), 0.6, amber)
    smoke = volume_material("Smoke", color=(0.6, 0.6, 0.6), density=0.8, anisotropy=-0.3,
                            emission_color=(1.0, 0.4, 0.1), emission_strength=1.5)
    add_uv_sphere_uv(sc, "SmokeSphere", (1.7, 0.6, 0.0), 0.55, smoke)
    milky = volume_material("MilkyGlass", color=(0.9, 0.9, 0.9), density=6.0, anisotropy=0.0, surface=glass)
    add_uv_sphere_uv(sc, "MilkySphere", (0.9, 0.35, 1.4), 0.35, milky)
    emit, _ = principled("Emitter", emission_sampling="FRONT_BACK", Base_Color=(0.0, 0.0, 0.0),
                         Emission_Color=(1.0, 0.95, 0.9), Emission_Strength=6.0, **lam)
    q = [(-0.5, 3.0, -0.5), (0.5, 3.0, -0.5), (0.5, 3.0, 0.5), (-0.5, 3.0, 0.5)]
    add_mesh_object(sc, "Lamp", [oriented(q, (0, -1, 0))], emit)
    add_light(sc, "Point", "POINT", (2.5, 2.2, 2.0), (0.0, -1.0, 0.0), 120.0, (0.9, 0.95, 1.0),
              shadow_soft_size=0.0)
    pos, tgt = (-3.8, 2.6, 1.2), (-1.7, 0.4, 0.0)
    add_light(sc, "Spot", "SPOT", pos, tuple(t - p for p, t in zip(pos, tgt)), 400.0, (1.0, 0.9, 0.7),
              shadow_soft_size=0.0, spot_size=math.radians(25.0), spot_blend=0.15, use_square=False,
              show_cone=False)
    add_camera(sc, (0.0, 1.7, 5.6), (0.0, 0.6, 0.0), 40.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX) surfaces; Principled Volume media (helios_volume)",
                    extra=dict(layout=dict(fog="volume-only cube 1.2 m at (-1.7, 0.61, 0)",
                                           amber="glass sphere r 0.6 + absorbing volume",
                                           smoke="volume-only emissive sphere r 0.55",
                                           milky="glass sphere r 0.35 + scattering volume")))


VOLUME_GRID_DIMS = (20, 16, 20)   # x, y, z (Blender axes; z up)
VOLUME_GRID_VOXEL = 0.1


def volume_grid_values():
    """Coarse cloud on purpose: a soft blob times a 3-voxel checker (sharp steps show any
    misalignment between HELIOS's and Cycles' voxel positions). numpy array [x, y, z]."""
    import numpy as np
    nx, ny, nz = VOLUME_GRID_DIMS
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    c = (np.array(VOLUME_GRID_DIMS) - 1) / 2.0
    r = np.sqrt(((i - c[0]) / c[0]) ** 2 + ((j - c[1]) / c[1]) ** 2 + ((k - c[2]) / c[2]) ** 2)
    blob = np.clip(1.0 - r, 0.0, 1.0) ** 0.7
    checker = np.where(((i // 3) + (j // 3) + (k // 3)) % 2 == 0, 1.0, 0.25)
    return (blob * checker).astype(np.float32)


def add_grid_volume(sc, name, mat, vals, voxel, location_bl, stem):
    """OpenVDB density grid `vals` (numpy [x, y, z], Blender axes, voxel size `voxel`, index (0,0,0) at
    location_bl): writes OUT/<stem>.vdb for Cycles and OUT/<stem>_density.raw (float32, x fastest)
    for HELIOS, adds the Volume object, and a box mesh hidden in Cycles that carries `mat` as the
    medium's boundary in glTF. Records the grid in MAT_RECORDS[mat.name]["helios_volume"]["grid"]."""
    import openvdb
    vals = vals.astype("float32")
    vdb_path = OUT / f"{stem}.vdb"
    g = openvdb.FloatGrid()
    g.copyFromArray(vals)
    g.name = "density"
    g.transform = openvdb.createLinearTransform(voxelSize=voxel)
    openvdb.write(str(vdb_path), grids=[g])
    raw_path = OUT / f"{stem}_density.raw"
    vals.transpose(2, 1, 0).astype("<f4").tofile(str(raw_path))   # x fastest

    vd = bpy.data.volumes.new(name)
    vd.filepath = str(vdb_path)
    vd.materials.append(mat)
    ob = bpy.data.objects.new(name, vd)
    sc.collection.objects.link(ob)
    nx, ny, nz = vals.shape
    ob.location = location_bl
    bpy.context.view_layer.update()
    vd.grids.load()
    grid = vd.grids["density"]
    grid.load()
    index_to_world_bl = ob.matrix_world @ grid.matrix_object
    G = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # glTF point -> Blender point
    world_to_index_gl = index_to_world_bl.inverted() @ G

    # HELIOS boundary: the index box [-1, n] (values are zero outside [0, n-1]).
    lo = index_to_world_bl @ Vector((-1.0, -1.0, -1.0))
    hi = index_to_world_bl @ Vector((nx, ny, nz))
    lo_gl, hi_gl = bl2gl(lo), bl2gl(hi)
    centre = [(a + b) / 2 for a, b in zip(lo_gl, hi_gl)]
    size = [abs(b - a) for a, b in zip(lo_gl, hi_gl)]
    faces = []
    for axis in range(3):
        for sgn in (1, -1):
            n = [0.0, 0.0, 0.0]; n[axis] = sgn
            a1, a2 = [x for x in range(3) if x != axis]
            pts = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = list(centre)
                p[axis] += sgn * size[axis] / 2
                p[a1] += du * size[a1] / 2
                p[a2] += dv * size[a2] / 2
                pts.append(tuple(p))
            faces.append(oriented(pts, tuple(n)))
    bounds = add_mesh_object(sc, name + "Bounds", faces, mat)
    bounds.hide_render = True     # Cycles renders the volume object; glTF gets the box
    MAT_RECORDS[mat.name]["helios_volume"]["grid"] = dict(
        file=raw_path.name, vdb=vdb_path.name, dims=[int(d) for d in vals.shape], format="float32 little-endian, x fastest",
        world_to_index=[list(r) for r in world_to_index_gl],
        note="world_to_index maps glTF world coordinates to index space; value (i, j, k) sits at index "
             "coordinates (i, j, k) (Blender's VolumeGrid.matrix_object), trilinear between")
    return ob, bounds


def build_volume_grid():
    """Heterogeneous medium: a 20 x 16 x 20 OpenVDB density grid (voxel 0.1 m) above a floor, lit
    by a sun and an emissive quad; black world, 2 volume bounces. Cycles reads the .vdb; HELIOS
    reads the same values as raw float32 (x fastest) through helios_volume.grid, with a box mesh
    (hidden in Cycles) carrying the volume-only material as the medium's boundary."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    lam = dict(Roughness=1.0, Specular_IOR_Level=0.0)
    grey, _ = principled("Grey", Base_Color=(0.5, 0.5, 0.5), **lam)
    add_mesh_object(sc, "Floor", [oriented([(-4, 0, -4), (4, 0, -4), (4, 0, 4), (-4, 0, 4)], (0, 1, 0))], grey)
    cloud = volume_material("Cloud", color=(0.9, 0.85, 0.8), density=6.0, anisotropy=0.3)

    nx, ny, nz = VOLUME_GRID_DIMS
    add_grid_volume(sc, "Cloud", cloud, volume_grid_values(), VOLUME_GRID_VOXEL,
                    Vector((-(nx - 1) * VOLUME_GRID_VOXEL / 2, -(ny - 1) * VOLUME_GRID_VOXEL / 2, 0.3)),
                    "volume_grid")

    emit, _ = principled("Emitter", emission_sampling="FRONT_BACK", Base_Color=(0.0, 0.0, 0.0),
                         Emission_Color=(0.6, 0.8, 1.0), Emission_Strength=4.0, **lam)
    q = [(1.5, 2.6, -1.5), (2.5, 2.6, -1.5), (2.5, 2.6, -0.5), (1.5, 2.6, -0.5)]
    add_mesh_object(sc, "Lamp", [oriented(q, (0, -1, 0))], emit)
    add_light(sc, "Sun", "SUN", (0.0, 5.0, 0.0), (-0.5, -1.0, -0.3), 3.0, (1.0, 0.95, 0.85), angle=0.0)
    add_camera(sc, (0.0, 1.6, 4.5), (0.0, 1.0, 0.0), 40.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX) surfaces; Principled Volume on an OpenVDB grid",
                    extra=dict(layout=dict(cloud="20 x 16 x 20 voxels of 0.1 m, centred above the floor",
                                           lights="sun + emissive quad")))


# --------------------------------------------------------------------------------------
# production still (M4): every M4 feature in one shot
# --------------------------------------------------------------------------------------

PRODUCTION_SMOKE_DIMS = (18, 18, 30)   # x, y, z (Blender axes; z up)
PRODUCTION_SMOKE_VOXEL = 0.04


def production_smoke_values():
    """Soft plume: widens and fades upwards, modulated by smooth sine noise. numpy [x, y, z]."""
    nx, ny, nz = PRODUCTION_SMOKE_DIMS
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    x = (i - (nx - 1) / 2) / ((nx - 1) / 2)
    y = (j - (ny - 1) / 2) / ((ny - 1) / 2)
    z = k / (nz - 1)
    width = 0.3 + 0.7 * z
    radial = np.clip(1.0 - np.sqrt(x * x + y * y) / width, 0.0, 1.0)
    vertical = np.sin(np.pi * z) ** 0.8
    noise = 0.6 + 0.4 * np.sin(5.1 * x + 13.0 * z) * np.sin(4.3 * y - 8.0 * z + 1.0)
    return (radial * vertical * noise).astype(np.float32)


def box_quads(lo, hi):
    """6 outward faces of the glTF box [lo, hi], each with UVs 0..1 (quad_gl)."""
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    h = [(b - a) / 2 for a, b in zip(lo, hi)]
    faces = []
    for axis in range(3):
        for sgn in (1, -1):
            n = [0.0, 0.0, 0.0]; n[axis] = sgn
            ua = 2 if axis == 1 else 1
            u = [0.0, 0.0, 0.0]; u[ua] = 1.0
            r = Vector(u).cross(Vector(n))
            ra = max(range(3), key=lambda a: abs(r[a]))
            centre = list(c); centre[axis] += sgn * h[axis]
            faces.append(quad_gl(centre, r, u, h[ra], h[ua]))
    return faces


def wall_quad(x0, x1, y0, y1, z0, z1, normal):
    """Axis-aligned quad (one of the extents is flat) facing `normal`, UVs = extents / 2 m."""
    pts = {(0, 1, 0): [(x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)],
           (1, 0, 0): [(x0, y0, z1), (x0, y0, z0), (x0, y1, z0), (x0, y1, z1)],
           (0, -1, 0): [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
           (0, 0, 1): [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]}[normal]
    a, b, c = (Vector(p) for p in pts[:3])
    assert (b - a).cross(c - a).dot(Vector(normal)) > 0
    if normal in ((0, 1, 0), (0, -1, 0)):
        uvs = [(p[0] / 2, -p[2] / 2) for p in pts]
    elif normal == (1, 0, 0):
        uvs = [(-p[2] / 2, p[1] / 2) for p in pts]
    else:
        uvs = [(p[0] / 2, p[1] / 2) for p in pts]
    return pts, uvs


def build_production():
    """M4 production still: a hazy studio corner with a sun shaft through a window. Car-paint
    Suzanne on a plinth, a wax candle (random-walk SSS) with a flame and a VDB smoke plume, an
    amber glass ball (absorbing volume), a thin-film metal ball, a brushed (anisotropic) metal
    ball, a string of 18 small emissive bulbs, a checker floor; HDRI fill at 0.15. A volume-only
    box of thin haze fills the set (not the camera)."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    make_textures()
    lam = dict(Roughness=1.0, Specular_IOR_Level=0.0)

    # floor (checker, 0.25 m checks) and walls; the left wall has a window
    m, bsdf = principled("Floor", Roughness=0.35)
    n = load_tex_node(m, "checker.png", "sRGB")
    link(m, n.outputs["Color"], bsdf.inputs["Base Color"], "checker.png (sRGB) Color -> Base Color")
    add_uv_mesh(sc, "Floor", [wall_quad(-3.0, 4.0, 0.0, 0.0, -2.5, 6.0, (0, 1, 0))], m)
    wall, _ = principled("Wall", Base_Color=(0.55, 0.52, 0.48), **lam)
    add_uv_mesh(sc, "BackWall", [wall_quad(-3.0, 4.0, 0.0, 3.6, -2.5, -2.5, (0, 0, 1))], wall)
    add_uv_mesh(sc, "Ceiling", [wall_quad(-3.0, 4.0, 3.6, 3.6, -2.5, 6.0, (0, -1, 0))], wall)
    add_uv_mesh(sc, "LeftWall", [wall_quad(-3.0, -3.0, y0, y1, z0, z1, (1, 0, 0)) for y0, y1, z0, z1 in
                                 ((0.0, 1.2, -2.5, 3.0), (2.8, 3.6, -2.5, 3.0),
                                  (1.2, 2.8, -2.5, -1.6), (1.2, 2.8, 0.2, 3.0))], wall)

    # car-paint Suzanne (Catmull-Clark level 2, baked) on a glossy black plinth
    plinth, _ = principled("Plinth", Base_Color=(0.02, 0.02, 0.02), Roughness=0.2)
    add_uv_mesh(sc, "Plinth", box_faces((-1.0, 0.25, 0.4), 0.5, 21.0), plinth)
    paint, bsdf = principled("CarPaint", Base_Color=(0.5, 0.02, 0.02), Roughness=0.4, Coat_Weight=1.0,
                             Coat_Roughness=0.03)
    add_flakes(paint, bsdf, scale=250.0, density=0.15, spread=0.25, roughness=0.15, color=(0.9, 0.9, 0.9))
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_monkey(bm, calc_uvs=True)
    bmesh.ops.scale(bm, verts=bm.verts, vec=(0.5, 0.5, 0.5))
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(21.0), 3, "Z"))
    zmin = min(v.co.z for v in bm.verts)
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl((-1.0, 0.501 - zmin, 0.4)))
    me = bpy.data.meshes.new("SuzanneCage")
    bm.to_mesh(me)
    bm.free()
    cage = bpy.data.objects.new("SuzanneCage", me)
    sc.collection.objects.link(cage)
    sub = cage.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = sub.render_levels = 2
    me2 = bpy.data.meshes.new_from_object(cage.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(cage)
    me2.name = "Suzanne"
    me2.shade_smooth()
    me2.materials.clear()
    me2.materials.append(paint)
    sc.collection.objects.link(bpy.data.objects.new("Suzanne", me2))

    # wax candle (random-walk subsurface), flame, smoke plume (VDB)
    wax, _ = principled("Wax", Base_Color=(0.9, 0.78, 0.6), Roughness=0.35, Subsurface_Weight=1.0,
                        Subsurface_Radius=(1.0, 0.5, 0.25), Subsurface_Scale=0.05)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=0.2, radius2=0.2, depth=0.6)
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl((0.9, 0.301, -0.9)))
    me = bpy.data.meshes.new("Candle")
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(40.0))
    me.materials.append(wax)
    sc.collection.objects.link(bpy.data.objects.new("Candle", me))
    flame, _ = principled("Flame", emission_sampling="FRONT", Base_Color=(0.0, 0.0, 0.0),
                          Emission_Color=(1.0, 0.55, 0.2), Emission_Strength=60.0, **lam)
    add_uv_sphere_uv(sc, "Flame", (0.9, 0.655, -0.9), 0.03, flame, u=24, v=12)
    smoke = volume_material("Smoke", color=(0.7, 0.7, 0.72), density=15.0, anisotropy=0.2)
    nx, ny, nz = PRODUCTION_SMOKE_DIMS
    add_grid_volume(sc, "SmokePlume", smoke, production_smoke_values(), PRODUCTION_SMOKE_VOXEL,
                    gl2bl((0.9, 0.72, -0.9)) - Vector(((nx - 1) * PRODUCTION_SMOKE_VOXEL / 2,
                                                       (ny - 1) * PRODUCTION_SMOKE_VOXEL / 2, 0.0)),
                    "production_smoke")

    # glass, thin-film and brushed-metal balls
    glass = dict(Base_Color=(1.0, 1.0, 1.0), Roughness=0.0, IOR=1.45, Transmission_Weight=1.0)
    amber = volume_material("AmberGlass", color=(0.0, 0.0, 0.0), density=2.0, absorption_color=(0.9, 0.5, 0.2),
                            surface=glass)
    add_uv_sphere_uv(sc, "AmberBall", (0.15, 0.381, 0.9), 0.38, amber)
    film, _ = principled("FilmMetal", Base_Color=(0.8, 0.8, 0.8), Metallic=1.0, Roughness=0.12,
                         Thin_Film_Thickness=380.0, Thin_Film_IOR=1.8)
    add_uv_sphere_uv(sc, "FilmBall", (1.75, 0.281, 0.4), 0.28, film)
    brushed, bsdf = principled("BrushedMetal", Base_Color=(0.9, 0.9, 0.9), Metallic=1.0, Roughness=0.35,
                               Anisotropic=1.0)
    t = brushed.node_tree.nodes.new("ShaderNodeTangent")
    t.direction_type = "UV_MAP"
    t.uv_map = "UVMap"
    link(brushed, t.outputs["Tangent"], bsdf.inputs["Tangent"], "Tangent (UV_MAP, UVMap) -> Tangent")
    add_uv_sphere_uv(sc, "BrushedBall", (-1.9, 0.261, 1.5), 0.26, brushed)

    # string of bulbs on the back wall
    bulbs = [principled("Bulb%d" % k, emission_sampling="FRONT", Base_Color=(0.0, 0.0, 0.0),
                        Emission_Color=c, Emission_Strength=60.0, **lam)[0]
             for k, c in enumerate(((1.0, 0.75, 0.4), (1.0, 0.45, 0.3)))]
    for k in range(18):
        t_ = k / 17.0
        add_uv_sphere_uv(sc, "Bulb%02d" % k, (-2.4 + 4.8 * t_, 2.7 - 0.45 * math.sin(math.pi * t_), -2.38), 0.035,
                         bulbs[k % 2], u=16, v=8)

    # haze over the set (camera outside it)
    haze = volume_material("Haze", color=(0.9, 0.9, 0.9), density=0.12, anisotropy=0.5)
    add_uv_mesh(sc, "HazeBox", box_quads((-3.02, -0.02, -2.52), (3.5, 3.4, 3.2)), haze)

    add_light(sc, "Sun", "SUN", (-5.0, 4.0, 0.0), (1.0, -0.7, 0.35), 6.0, (1.0, 0.9, 0.75),
              angle=0.0, shadow_soft_size=0.0)
    add_camera(sc, (0.6, 1.45, 5.0), (-0.2, 0.75, -0.6), 38.0)
    hdri_world(sc, 0.15)
    zero_terminator_offsets(sc)
    for ob in sc.objects:
        if ob.type == "MESH" and ob.data.materials:
            MAT_RECORDS[ob.data.materials[0].name].setdefault("object", ob.name)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=0.15,
                    materials_note="Principled BSDF (GGX): car paint with flakes (add_flakes), random-walk "
                                   "subsurface, thin film, anisotropy, glass with an absorbing volume; "
                                   "Principled Volume haze and a VDB smoke plume (helios_volume)",
                    extra=dict(layout=dict(
                        set="floor 7 x 8.5 m (checker), ceiling y = 3.6, back wall z = -2.5, left wall x = -3 with a window "
                            "y 1.2..2.8, z -1.6..0.2; sun through the window",
                        haze="volume-only box (-3.02, -0.02, -2.52)..(3.5, 3.4, 3.2), density 0.12",
                        smoke="18 x 18 x 30 voxels of 0.04 m above the candle")))


def add_flakes(m, bsdf, scale, density, spread, roughness, color):
    """HELIOS car-paint flakes as Cycles nodes (kernel/shading.h): Voronoi F1 (3D, Euclidean,
    randomness 1) of Object coordinates * scale; cells with random red < density are metal
    flakes with normal normalize(N + spread * (2 * cell colour - 1)); the coat keeps N."""
    nt = m.node_tree
    nodes = nt.nodes
    pig = dict(base=tuple(bsdf.inputs["Base Color"].default_value), rough=bsdf.inputs["Roughness"].default_value)
    tc = nodes.new("ShaderNodeTexCoord")
    geo = nodes.new("ShaderNodeNewGeometry")
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.voronoi_dimensions = "3D"
    vor.feature = "F1"
    vor.distance = "EUCLIDEAN"
    vor.inputs["Scale"].default_value = scale
    vor.inputs["Randomness"].default_value = 1.0
    vor.inputs["Detail"].default_value = 0.0
    sep = nodes.new("ShaderNodeSeparateColor")
    lt = nodes.new("ShaderNodeMath")
    lt.operation = "LESS_THAN"
    lt.inputs[1].default_value = density
    ma = nodes.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = (2.0, 2.0, 2.0)
    ma.inputs[2].default_value = (-1.0, -1.0, -1.0)
    sc_ = nodes.new("ShaderNodeVectorMath")
    sc_.operation = "SCALE"
    sc_.inputs["Scale"].default_value = spread
    add = nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    nrm = nodes.new("ShaderNodeVectorMath")
    nrm.operation = "NORMALIZE"
    mixn = nodes.new("ShaderNodeMix")
    mixn.data_type = "VECTOR"
    mixc = nodes.new("ShaderNodeMix")
    mixc.data_type = "RGBA"
    mixc.inputs["A"].default_value = rgba(pig["base"])
    mixc.inputs["B"].default_value = rgba(color)
    mixr = nodes.new("ShaderNodeMix")
    mixr.data_type = "FLOAT"
    mixr.inputs["A"].default_value = pig["rough"]
    mixr.inputs["B"].default_value = roughness
    L = lambda a, b, note: link(m, a, b, note)
    L(tc.outputs["Object"], vor.inputs["Vector"], "Texture Coordinate Object -> Voronoi Vector")
    L(vor.outputs["Color"], sep.inputs["Color"], "Voronoi Color -> Separate Color")
    L(sep.outputs["Red"], lt.inputs[0], "Separate Color Red -> Less Than")
    L(vor.outputs["Color"], ma.inputs[0], "Voronoi Color -> Multiply Add (x2 - 1)")
    L(ma.outputs["Vector"], sc_.inputs[0], "-> Scale (spread)")
    L(sc_.outputs["Vector"], add.inputs[0], "-> Add")
    L(geo.outputs["Normal"], add.inputs[1], "Geometry Normal -> Add")
    L(add.outputs["Vector"], nrm.inputs[0], "-> Normalize")
    L(lt.outputs["Value"], mixn.inputs["Factor"], "flake mask -> Mix (vector) Factor")
    L(geo.outputs["Normal"], mixn.inputs[4], "Geometry Normal -> Mix A")
    L(nrm.outputs["Vector"], mixn.inputs[5], "flake normal -> Mix B")
    L(mixn.outputs[1], bsdf.inputs["Normal"], "Mix -> Normal")
    L(lt.outputs["Value"], bsdf.inputs["Metallic"], "flake mask -> Metallic")
    L(lt.outputs["Value"], mixc.inputs["Factor"], "flake mask -> Mix (colour) Factor")
    L(mixc.outputs[2], bsdf.inputs["Base Color"], "Mix -> Base Color")
    L(lt.outputs["Value"], mixr.inputs["Factor"], "flake mask -> Mix (float) Factor")
    L(mixr.outputs[0], bsdf.inputs["Roughness"], "Mix -> Roughness")
    L(geo.outputs["Normal"], bsdf.inputs["Coat Normal"], "Geometry Normal -> Coat Normal")
    MAT_RECORDS[m.name]["helios_flakes"] = dict(scale=scale, density=density, spread=spread,
                                                roughness=roughness, color=list(color))


def build_carpaint():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    paints = [
        ("paint_red_silver", dict(Base_Color=(0.5, 0.02, 0.02), Roughness=0.4, Coat_Weight=1.0, Coat_Roughness=0.03),
         dict(scale=60.0, density=0.3, spread=0.3, roughness=0.15, color=(0.95, 0.95, 0.95))),
        ("paint_blue_gold", dict(Base_Color=(0.02, 0.05, 0.3), Roughness=0.5, Coat_Weight=1.0, Coat_Roughness=0.05),
         dict(scale=120.0, density=0.5, spread=0.5, roughness=0.25, color=(1.0, 0.75, 0.35))),
        ("paint_black_pearl", dict(Base_Color=(0.01, 0.01, 0.01), Roughness=0.3, Coat_Weight=1.0,
                                   Coat_Roughness=0.02, Coat_Tint=(0.9, 0.95, 1.0)),
         dict(scale=40.0, density=0.15, spread=0.2, roughness=0.1, color=(0.8, 0.85, 0.9))),
    ]
    for i, (name, over, fl) in enumerate(paints):
        m, bsdf = principled(name, **over)
        add_flakes(m, bsdf, **fl)
        centre = (2.4 * (i - 1), 0.0, 0.0)
        add_uv_sphere_uv(sc, "Sphere_" + name, centre, 1.0, m, u=128, v=64)
        MAT_RECORDS[name]["object"] = "Sphere_" + name
        MAT_RECORDS[name]["sphere_center_gl"] = list(centre)
    add_camera(sc, (0.0, 0.0, 9.0), (0.0, 0.0, 0.0), 35.0)
    hdri_world(sc, 1.0)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=1.0,
                    materials_note="Principled BSDF + coat; HELIOS flakes built from Voronoi nodes (add_flakes)",
                    extra=dict(layout=dict(grid="3 UV spheres (128 x 64), radius 1, centres x = -2.4, 0, 2.4; "
                                                "camera at (0,0,9) looking -Z")))


# --------------------------------------------------------------------------------------
# scene 4: textures (HDRI at 0.5 + sun)
# --------------------------------------------------------------------------------------

SUN_DIR_TO_LIGHT_GL = (-1.0, 1.5, 0.6)   # direction from the scene towards the sun (upper left, front)


def build_textures():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    tex = make_textures()

    # ground: 6 x 6 m, checker, roughness 0.8
    m, bsdf = principled("Ground_checker", Roughness=0.8)
    n = load_tex_node(m, "checker.png", "sRGB")
    link(m, n.outputs["Color"], bsdf.inputs["Base Color"], "checker.png (sRGB) Color -> Base Color")
    add_uv_mesh(sc, "Ground", [quad_gl((0, 0, 0), (1, 0, 0), (0, 0, -1), 3.0, 3.0)], m)

    # sphere: stripes base colour + packed metallic/roughness
    m, bsdf = principled("Sphere_stripes_mr")
    n = load_tex_node(m, "stripes_basecolor.png", "sRGB", y=200)
    link(m, n.outputs["Color"], bsdf.inputs["Base Color"], "stripes_basecolor.png (sRGB) Color -> Base Color")
    nmr = load_tex_node(m, "sphere_metal_rough.png", "Non-Color", y=-200)
    sep = m.node_tree.nodes.new("ShaderNodeSeparateColor")
    sep.mode = "RGB"
    sep.location = (-300, -200)
    link(m, nmr.outputs["Color"], sep.inputs["Color"], "sphere_metal_rough.png (Non-Color) Color -> Separate Color (RGB)")
    link(m, sep.outputs["Green"], bsdf.inputs["Roughness"], "Separate Color Green -> Roughness")
    link(m, sep.outputs["Blue"], bsdf.inputs["Metallic"], "Separate Color Blue -> Metallic")
    add_uv_sphere_uv(sc, "Sphere", (-1.6, 0.65, 0.2), 0.65, m)

    # normal-mapped quad: 1.5 x 1.5, upright, tilted 30 deg back so its normal points up towards the camera
    m, bsdf = principled("Quad_normalmap", Base_Color=(0.7, 0.7, 0.7), Roughness=0.35)
    n = load_tex_node(m, "bumps_normal.png", "Non-Color")
    nm = m.node_tree.nodes.new("ShaderNodeNormalMap")
    nm.space = "TANGENT"
    nm.uv_map = "UVMap"
    nm.inputs["Strength"].default_value = 1.0
    nm.location = (-300, -300)
    link(m, n.outputs["Color"], nm.inputs["Color"], "bumps_normal.png (Non-Color) Color -> Normal Map (TANGENT, UVMap) Color")
    link(m, nm.outputs["Normal"], bsdf.inputs["Normal"], "Normal Map (Strength 1) Normal -> Normal")
    MAT_RECORDS[m.name]["normal_map_node"] = dict(space=nm.space, uv_map=nm.uv_map,
                                                  strength=nm.inputs["Strength"].default_value)
    tilt = math.radians(30.0)
    nrm = Vector((0.0, math.sin(tilt), math.cos(tilt)))
    up = nrm.cross(Vector((1, 0, 0)))
    add_uv_mesh(sc, "Quad_normalmap", [quad_gl((0.1, 0.9, -1.2), (1, 0, 0), up, 0.75, 0.75)], m)

    # alpha cut-out quad, double-sided, turned 25 deg about +Y towards the sun
    m, bsdf = principled("Quad_cutout", Roughness=0.5)
    n = load_tex_node(m, "cutout_rgba.png", "sRGB")
    link(m, n.outputs["Color"], bsdf.inputs["Base Color"], "cutout_rgba.png (sRGB, straight alpha) Color -> Base Color")
    link(m, n.outputs["Alpha"], bsdf.inputs["Alpha"], "cutout_rgba.png Alpha -> Alpha (direct)")
    th = math.radians(25.0)
    add_uv_mesh(sc, "Quad_cutout", [quad_gl((1.75, 0.8, -0.1), (math.cos(th), 0, math.sin(th)), (0, 1, 0),
                                            0.6, 0.6)], m)

    # emissive cube (0.4 m), emissive texture, Emission Strength 4
    m, bsdf = principled("Cube_emissive", emission_sampling="FRONT", Base_Color=(0.05, 0.05, 0.05),
                         Roughness=0.5, Emission_Color=(1.0, 1.0, 1.0), Emission_Strength=4.0)
    n = load_tex_node(m, "emissive.png", "sRGB")
    link(m, n.outputs["Color"], bsdf.inputs["Emission Color"], "emissive.png (sRGB) Color -> Emission Color")
    add_uv_mesh(sc, "Cube_emissive", box_faces((0.35, 0.2, 1.1), 0.4, 30.0), m)

    add_light(sc, "Sun", "SUN", (0.0, 5.0, 0.0), tuple(-c for c in SUN_DIR_TO_LIGHT_GL), 3.0,
              (1.0, 0.92, 0.8), angle=0.0, shadow_soft_size=0.0)

    add_camera(sc, (0.0, 2.6, 5.8), (0.0, 0.55, -0.2), 40.0)
    hdri_world(sc, 0.5)
    zero_terminator_offsets(sc)
    for ob in sc.objects:
        if ob.type == "MESH":
            MAT_RECORDS[ob.data.materials[0].name]["object"] = ob.name
    return sc, dict(hdri=HDRI_DST.name, world_color=None, world_strength=0.5,
                    materials_note="Principled BSDF, distribution GGX; textures under textures/; see "
                                   "material_records and textures",
                    extra=dict(textures=tex, texture_sampling=dict(
                        cycles="Image Texture nodes: interpolation Linear (bilinear, no mipmaps: texture cache "
                               "off), extension REPEAT, projection FLAT, image alpha_mode STRAIGHT",
                        uv="UV (0,0) = Blender bottom-left = glTF TEXCOORD (0,1); the exporter writes "
                           "t = 1 - v. Quads: u along the quad's right edge, v along its up edge; cube: each "
                           "face its own 0..1 square; sphere: bmesh create_uvsphere calc_uvs")))


# --------------------------------------------------------------------------------------
# scene 5: closed white room lit by a point and a spot light
# --------------------------------------------------------------------------------------

def build_lights():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    white, _ = principled("White", Base_Color=(0.7, 0.7, 0.7), Roughness=1.0, Specular_IOR_Level=0.0)
    red, _ = principled("SphereRed", Base_Color=(0.75, 0.2, 0.15), Roughness=1.0, Specular_IOR_Level=0.0)
    blue, _ = principled("CubeBlue", Base_Color=(0.2, 0.35, 0.7), Roughness=1.0, Specular_IOR_Level=0.0)
    for m in (white, red, blue):
        MAT_RECORDS[m.name]["note"] = "pure Lambert: roughness 1, Specular IOR Level 0, diffuse roughness 0"

    x0, x1, y0, y1, z0, z1 = -1.0, 1.0, 0.0, 2.0, -1.0, 2.2

    def wall(name, pts, n):
        ob = add_mesh_object(sc, name, [oriented(pts, n)], white)
        check_normals(ob, n)

    wall("Floor", [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, 1, 0))
    wall("Ceiling", [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, -1, 0))
    wall("BackWall", [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, 1))
    wall("FrontWall", [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, -1))
    wall("LeftWall", [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (1, 0, 0))
    wall("RightWall", [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (-1, 0, 0))

    add_uv_sphere_uv(sc, "Sphere", (-0.4, 0.35, -0.35), 0.35, red)
    cube = add_uv_mesh(sc, "Cube", box_faces((0.45, 0.25, -0.2), 0.5, 20.0), blue)
    for p in cube.data.polygons:   # closed + outward
        assert p.normal.dot(p.center - gl2bl((0.45, 0.25, -0.2))) > 0

    add_light(sc, "PointLight", "POINT", (-0.45, 1.65, 0.3), (0.0, -1.0, 0.0), 60.0, (1.0, 0.9, 0.8),
              shadow_soft_size=0.0)
    spot_pos, spot_tgt = Vector((0.55, 1.9, 0.6)), Vector((0.4, 0.0, -0.3))
    add_light(sc, "SpotLight", "SPOT", tuple(spot_pos), tuple(spot_tgt - spot_pos), 150.0, (1.0, 1.0, 1.0),
              shadow_soft_size=0.0, spot_size=math.radians(45.0), spot_blend=0.3, use_square=False,
              show_cone=False)
    LIGHT_RECORDS["SpotLight"]["aim_point_gl"] = list(spot_tgt)

    add_camera(sc, (0.0, 1.0, 2.1), (0.0, 0.75, 0.0), 55.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX) as pure Lambert (metallic 0, roughness 1, specular "
                                   "IOR level 0, diffuse roughness 0); no emissive meshes",
                    extra=dict(layout=dict(
                        room="closed box x in [-1,1], y in [0,2], z in [-1,2.2] (glTF), six single quads with "
                             "normals pointing inwards, all material White; the camera is inside the box "
                             "(z = 2.1)",
                        sphere="UV sphere 64x32, centre (-0.4,0.35,-0.35), radius 0.35, smooth, SphereRed",
                        cube="0.5 m cube, centre (0.45,0.25,-0.2), rotated 20 deg about +Y, flat, CubeBlue")))


# --------------------------------------------------------------------------------------
# scene 6: dense (closed room, ~100 objects, 18 materials in 8 feature classes)
# --------------------------------------------------------------------------------------

def add_bm_object(sc, name, bm, center_gl, deg_y, mat):
    """bmesh (built around the origin, Blender coords) -> object rotated about glTF +Y and moved."""
    bmesh.ops.rotate(bm, verts=bm.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.radians(deg_y), 3, "Z"))
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl(center_gl))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def build_dense():
    """Performance scene for the wavefront integrator (docs/benchmarks.md): many materials of
    different feature sets mixed on screen, closed room so paths run long. Deterministic."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    lam = dict(Roughness=1.0, Specular_IOR_Level=0.0)
    defs = [
        ("lambert_red", dict(Base_Color=(0.7, 0.15, 0.1), **lam)),
        ("lambert_green", dict(Base_Color=(0.15, 0.55, 0.15), **lam)),
        ("lambert_blue", dict(Base_Color=(0.15, 0.25, 0.7), **lam)),
        ("lambert_yellow", dict(Base_Color=(0.8, 0.7, 0.15), **lam)),
        ("plastic_white", dict(Base_Color=(0.8, 0.8, 0.8), Roughness=0.4)),
        ("plastic_orange", dict(Base_Color=(0.9, 0.35, 0.05), Roughness=0.25)),
        ("plastic_teal", dict(Base_Color=(0.05, 0.5, 0.5), Roughness=0.6)),
        ("gold_r0.10", dict(Base_Color=(1.0, 0.78, 0.34), Metallic=1.0, Roughness=0.1)),
        ("copper_r0.30", dict(Base_Color=(0.95, 0.64, 0.54), Metallic=1.0, Roughness=0.3)),
        ("steel_r0.60", dict(Base_Color=(0.56, 0.57, 0.58), Metallic=1.0, Roughness=0.6)),
        ("glass_r0.00", dict(Base_Color=(1.0, 1.0, 1.0), Transmission_Weight=1.0, IOR=1.45, Roughness=0.0)),
        ("glass_r0.20", dict(Base_Color=(0.8, 0.95, 0.9), Transmission_Weight=1.0, IOR=1.5, Roughness=0.2)),
        ("coat_red", dict(Base_Color=(0.6, 0.05, 0.05), Roughness=0.7, Coat_Weight=1.0, Coat_Roughness=0.05,
                          Coat_IOR=1.5)),
        ("coat_blue", dict(Base_Color=(0.05, 0.1, 0.5), Roughness=0.5, Coat_Weight=0.6, Coat_Roughness=0.2,
                           Coat_IOR=1.5)),
        ("coat_metal", dict(Base_Color=(0.9, 0.9, 0.95), Metallic=1.0, Roughness=0.4, Coat_Weight=1.0,
                            Coat_Roughness=0.02, Coat_IOR=1.5)),
        ("mixed_metallic0.50", dict(Base_Color=(0.9, 0.6, 0.2), Metallic=0.5, Roughness=0.3)),
        ("mixed_transmission0.50", dict(Base_Color=(0.9, 0.9, 0.9), Transmission_Weight=0.5, Roughness=0.1)),
        ("plastic_black_ior2.0", dict(Base_Color=(0.03, 0.03, 0.03), Roughness=0.05, IOR=2.0)),
    ]
    mats = [principled(n, **o)[0] for n, o in defs]
    white, _ = principled("Walls", Base_Color=(0.7, 0.7, 0.7), **lam)
    floor, _ = principled("Floor", Base_Color=(0.35, 0.33, 0.3), Roughness=0.5)
    panel, _ = principled("CeilingPanel", emission_sampling="FRONT_BACK", Base_Color=(0.0, 0.0, 0.0),
                          Emission_Color=(1.0, 0.95, 0.85), Emission_Strength=3.0, **lam)

    x0, x1, y0, y1, z0, z1 = -3.5, 3.5, 0.0, 3.0, -3.5, 2.5

    def wall(name, pts, n, mat):
        ob = add_mesh_object(sc, name, [oriented(pts, n)], mat)
        check_normals(ob, n)

    wall("Floor", [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, 1, 0), floor)
    wall("Ceiling", [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, -1, 0), white)
    wall("BackWall", [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], (0, 0, 1), white)
    wall("FrontWall", [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, -1), white)
    wall("LeftWall", [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (1, 0, 0), white)
    wall("RightWall", [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], (-1, 0, 0), white)
    ly = y1 - 0.005
    wall("CeilingPanel", [(-2.5, ly, -2.5), (2.5, ly, -2.5), (2.5, ly, 0.5), (-2.5, ly, 0.5)], (0, -1, 0),
         panel)

    rng = random.Random(20261210)
    shapes = ("sphere", "ico", "box", "cylinder")
    placed = []
    cols, rows = 12, 8
    # Objects float 1 mm above the floor: a face coplanar with the floor makes the hit order
    # inside glass implementation-defined (the two renderers break the tie differently).
    lift = 0.001
    for r in range(rows):
        for c in range(cols):
            mat = mats[rng.randrange(len(mats))]
            shape = shapes[rng.randrange(len(shapes))]
            size = rng.uniform(0.17, 0.24)
            cx = -2.75 + c * 0.5 + rng.uniform(-0.08, 0.08)
            cz = -3.0 + r * 0.5 + rng.uniform(-0.08, 0.08)
            deg = rng.uniform(0.0, 90.0)
            name = "%s_%d_%d" % (shape, r, c)
            if shape == "sphere":
                add_uv_sphere_uv(sc, name, (cx, size + lift, cz), size, mat, u=32, v=16)
            elif shape == "ico":
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=3, radius=size)
                add_bm_object(sc, name, bm, (cx, size + lift, cz), deg, mat)
            elif shape == "box":
                ob = add_uv_mesh(sc, name, box_faces((cx, size + lift, cz), 2.0 * size, deg), mat)
            else:
                bm = bmesh.new()
                bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=size, radius2=size,
                                      depth=3.0 * size)
                add_bm_object(sc, name, bm, (cx, 1.5 * size + lift, cz), deg, mat)
            placed.append(dict(object=name, shape=shape, material=mat.name, centre_gl=[cx, cz], size=size))

    add_light(sc, "PointLight", "POINT", (2.2, 2.4, 1.0), (0.0, -1.0, 0.0), 250.0, (1.0, 0.85, 0.7),
              shadow_soft_size=0.0)
    add_camera(sc, (0.0, 2.0, 2.35), (0.0, 0.2, -1.2), 60.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX), 18 object materials in 8 feature classes, assigned "
                                   "at random (seeded); Lambert walls, rough dielectric floor, two-sided "
                                   "emissive ceiling panel",
                    extra=dict(layout=dict(
                        room="closed box x in [-3.5,3.5], y in [0,3], z in [-3.5,2.5] (glTF), normals inwards; "
                             "camera inside (z = 2.35)",
                        objects="12 x 8 grid, spacing 0.5, jittered, 1 mm above the floor; UV spheres 32x16, icospheres (3 "
                                "subdivisions), boxes, 48-segment cylinders; random.Random(20261210)",
                        placed=placed)))


# --------------------------------------------------------------------------------------
# post-export records (exported glTF material / light JSON next to the Blender values)
# --------------------------------------------------------------------------------------

def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(b))


def gltf_material_gaps(rec, g):
    """What the exporter dropped or could not express, for one material."""
    s = rec["inputs_set"]
    ext = g.get("extensions", {})
    linked = " ".join(rec["links"])
    gaps = []
    if s["Transmission Weight"] > 0 and "KHR_materials_volume" not in ext:
        gaps.append("solid refracting body: exported as KHR_materials_transmission without KHR_materials_volume "
                    "(glTF reads that as thin-walled); Cycles refracts into a closed solid (Thin Wall off)")
    if not _close(s["IOR"], 1.5) and "KHR_materials_ior" not in ext and s["Metallic"] < 1.0:
        gaps.append("IOR %.3g dropped: the exporter writes KHR_materials_ior only together with "
                    "KHR_materials_transmission / _volume / _specular (ior.py), so a glTF reader assumes 1.5"
                    % s["IOR"])
    if s["Coat Weight"] > 0:
        gaps.append("Coat IOR %.3g not written (KHR_materials_clearcoat has a fixed IOR 1.5%s)"
                    % (s["Coat IOR"], ", equal here" if _close(s["Coat IOR"], 1.5) else ""))
        cc = ext.get("KHR_materials_clearcoat", {})
        if not _close(cc.get("clearcoatRoughnessFactor", 0.0), s["Coat Roughness"]) and "Coat Roughness" not in linked:
            gaps.append("Coat Roughness %.3g written as %.3g: the exporter omits clearcoatRoughnessFactor when it "
                        "equals Blender's default (0.03), and glTF's default is 0"
                        % (s["Coat Roughness"], cc.get("clearcoatRoughnessFactor", 0.0)))
        if tuple(s["Coat Tint"][:3]) != (1.0, 1.0, 1.0):
            gaps.append("Coat Tint not representable")
        else:
            gaps.append("Coat Tint white: no glTF field, matches the implicit untinted clearcoat")
    elif s["Coat Roughness"] != PRINCIPLED_BASE["Coat Roughness"]:
        gaps.append("Coat Roughness not exported because Coat Weight = 0 (no effect in Cycles either)")
    lvl = s["Specular IOR Level"]
    if s["Metallic"] < 1.0 and "Specular IOR Level" not in linked:
        if lvl > 0.5:
            gaps.append("Specular IOR Level %.3g > 0.5: glTF specularFactor <= 1, so the exporter folds 2*level "
                        "= %.3g into specularColorFactor (specular.py) and omits specularFactor; Blender instead "
                        "rescales the IOR-derived F0 (grazing reflectance stays 1)" % (lvl, 2 * lvl))
        elif lvl == 0.0:
            gaps.append("Specular IOR Level 0 -> specularFactor 0: no dielectric specular lobe in either model "
                        "(exact)")
        elif lvl < 0.5:
            gaps.append("Specular IOR Level %.3g -> specularFactor %.3g; glTF scales F0 AND F90 by specularFactor, "
                        "Blender rescales only the IOR-derived F0 (F90 stays 1 unless level = 0)" % (lvl, 2 * lvl))
    if s["Metallic"] > 0 and tuple(s["Specular Tint"][:3]) != (1.0, 1.0, 1.0):
        gaps.append("Specular Tint on the metallic part (Blender F82 edge tint) has no glTF equivalent")
    if s["Metallic"] > 0:
        gaps.append("metal Fresnel: Blender uses F82-tint Schlick with Specular Tint as the F82 colour; "
                    "with white tint this reduces to plain Schlick with F0 = base colour, as in glTF")
    return gaps


def resolve_gltf_material(gltf, gmat, glb_bytes):
    """Collect every texture/image/sampler a material refers to."""
    out = {}

    def walk(o):
        if isinstance(o, dict):
            if "index" in o and isinstance(o["index"], int) and set(o) <= {"index", "texCoord", "scale",
                                                                          "strength", "extensions"}:
                t = gltf["textures"][o["index"]]
                img = gltf["images"][t["source"]]
                entry = dict(texture=t, image={k: v for k, v in img.items()},
                             sampler=gltf.get("samplers", [{}])[t["sampler"]] if "sampler" in t else None)
                bv = gltf["bufferViews"][img["bufferView"]]
                blob = glb_bin(glb_bytes)[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
                import hashlib
                entry["embedded_sha1"] = hashlib.sha1(blob).hexdigest()
                entry["embedded_bytes"] = len(blob)
                src = TEX_DIR / (img.get("name", "") + ".png")
                if src.exists():
                    entry["identical_to_source_png"] = src.read_bytes() == blob
                out["texture %d" % o["index"]] = entry
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(gmat)
    return out


def light_records_after_export(gltf):
    lights = gltf.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])
    out = {}
    for node in gltf["nodes"]:
        li = node.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")
        if li is None:
            continue
        L = lights[li]
        rec = dict(LIGHT_RECORDS[L["name"]])
        q = node.get("rotation", [0, 0, 0, 1])
        from mathutils import Quaternion
        d = Quaternion((q[3], q[0], q[1], q[2])) @ Vector((0, 0, -1))
        rec["gltf_light"] = L
        rec["gltf_node"] = {k: node[k] for k in ("name", "translation", "rotation") if k in node}
        rec["gltf_node_direction_minus_z"] = [round(c, 7) for c in d]
        e = rec["energy"]
        if rec["blender_type"] == "SUN":
            exp_int = e * 683.0
            rec["expected_intensity_formula"] = "lux = strength[W/m^2] * 683"
        else:
            exp_int = e / (4 * math.pi) * 683.0
            rec["expected_intensity_formula"] = "candela = P[W] / (4 pi) * 683"
        rec["expected_intensity"] = exp_int
        rec["exported_matches_formula"] = _close(L.get("intensity", 1.0), exp_int, 1e-5)
        if rec["blender_type"] == "SPOT":
            half = rec["spot_size"] / 2
            rec["expected_outerConeAngle"] = half
            rec["expected_innerConeAngle"] = half - half * rec["spot_blend"]
        out[L["name"]] = rec
    return out


def post_export_records(name, gltf, glb_path):
    glb_bytes = Path(glb_path).read_bytes()
    out = {"gltf_export_options": dict(GLTF_EXPORT_OPTIONS, export_lights=True, export_tangents=True,
                                       export_import_convert_lighting_mode="SPEC", export_image_format="AUTO"),
           "gltf_extensions_used": gltf.get("extensionsUsed", [])}
    gmats = {m["name"]: m for m in gltf.get("materials", [])}
    recs = {}
    for mname, rec in MAT_RECORDS.items():
        g = gmats.get(mname)
        r = dict(rec)
        r["gltf_material"] = g
        r["gltf_textures"] = resolve_gltf_material(gltf, g, glb_bytes) if g else {}
        r["unrepresentable_in_gltf"] = rec["unrepresentable_in_gltf"] + (gltf_material_gaps(rec, g) if g else
                                                                         ["material not exported"])
        recs[mname] = r
    if name == "textures":
        out["gltf_export_log_note"] = (
            "the exporter logs 'More than one shader node tex image used for a texture' for the cut-out "
            "(Color + Alpha) and metal-rough (Green + Blue) textures: both sockets come from the same Image "
            "Texture node, so the sampler is unambiguous")
        r = recs["Quad_cutout"]
        r["gltf_alphaMode"] = r["gltf_material"].get("alphaMode", "OPAQUE")
        r["unrepresentable_in_gltf"].append(
            "alpha wired directly (no Round / compare node) -> the exporter writes alphaMode %s (search_node_tree."
            "gather_alpha_info); Cycles blends stochastically with the transparent BSDF using the bilinearly "
            "filtered alpha, so fractional alpha appears only at the ring edges" % r["gltf_alphaMode"])
        r2 = recs["Sphere_stripes_mr"]
        r2["unrepresentable_in_gltf"].append(
            "Metallic and Roughness both come from one Separate Color node; glTF reads B = metallic, "
            "G = roughness of metallicRoughnessTexture (see gltf_textures for whether the exporter "
            "re-packed the image)")
    out["material_records"] = recs
    if LIGHT_RECORDS:
        out["light_records"] = light_records_after_export(gltf)
    return out


EXP = "scripts/addons_core/io_scene_gltf2/blender/exp/"
LIGHT_CONVERSION_NOTE = {
    "mode": "export_import_convert_lighting_mode = 'SPEC' (UI name 'Standard', the default: __init__.py:198-207)",
    "constant": "PBR_WATTS_TO_LUMENS = 683 (blender/com/conversion.py:10)",
    "point_spot_candela": "I[cd] = P[W] / (4 pi) * 683 * 2**exposure (" + EXP + "lights.py:133 energy (light with a node "
                          "tree, as here; :148 for a light without one), :171 /4pi, "
                          ":173 *683, :179 exposure); a spot uses the same formula as a point (cone size does "
                          "not enter); normalize=False would additionally multiply by light.area() (:149)",
    "sun_lux": "E[lux] = S[W/m^2] * 683 * 2**exposure (" + EXP + "lights.py:137 strength = Emission-node "
              "Strength (= energy during our export, see node_tree_quirk; :148 energy for a light without a node "
              "tree), :165-166 no 4pi, :173 *683, :179 exposure)",
    "colour": "glTF color = light.color (x Emission-node Color if the light has a node tree, x temperature colour "
              "if use_temperature) (" + EXP + "lights.py:47-90)",
    "node_tree_quirk": "Blender 5.2 gives every new light a node tree (Emission Strength 1 -> Light Output) and "
                       "Cycles always uses it. When such an Emission node exists the exporter takes a SUN's "
                       "intensity from the node's Strength socket and ignores light.energy (" + EXP +
                       "lights.py:102-103, :136-137): a 3 W/m^2 sun would be written as 1 * 683 = 683 lux. "
                       "Point/spot lights look for a Light Falloff node instead (:103-122); there is none, so they "
                       "fall back to light.energy (:124-135, energy at :133, logs a warning). Workaround used here (export_glb): "
                       "during the export only, each SUN's Emission Strength is set to light.energy (node "
                       "Strength 1 x energy), then restored to 1 before rendering, so the glTF intensity is "
                       "energy * 683.",
    "outerConeAngle": "spot_size / 2 (" + EXP + "light_spots.py:47)",
    "innerConeAngle": "spot_size / 2 * (1 - spot_blend) (" + EXP + "light_spots.py:29, :37)",
    "range": "written only if use_custom_distance (lights.py:192-201); off here, so no range",
    "importer_inverse": "blender/imp/light.py:58-75 (W = cd*4pi/683, W/m^2 = lux/683), :138-143 (spot_size = "
                        "2*outer, spot_blend = 1 - inner/outer)",
    "inverse_for_helios": "point/spot radiant intensity [W/sr] = I_cd / 683 (= P/(4 pi)); sun irradiance [W/m^2] "
                          "= E_lux / 683; spot_size = 2*outer, spot_blend = 1 - inner/outer",
}


GLTF_MODEL_NOTES = [
    "Cycles Principled dielectric Fresnel is the exact dielectric Fresnel of IOR (scaled via Specular IOR "
    "Level / tinted via Specular Tint at normal incidence); glTF KHR_materials_specular/ior use Schlick with "
    "F0 = ((ior-1)/(ior+1))^2. Distribution is GGX in Cycles here (not multiscatter), matching glTF.",
    "doubleSided: every material has use_backface_culling = False, so the exporter writes doubleSided: true; "
    "Cycles shades both sides of every face regardless.",
    "Thin Wall (5.2 Principled input) is False everywhere; glTF transmission without KHR_materials_volume "
    "is thin-walled by spec, so a reader must treat these objects as solid refractors to match Cycles.",
]


# --------------------------------------------------------------------------------------
# HDRI conversion (DWAB -> scanline ZIP float RGB) and EXR inspection
# --------------------------------------------------------------------------------------

def exr_header(path):
    """Minimal OpenEXR single-part header parser: returns (attrs, header_end_offset)."""
    f = Path(path).read_bytes()
    assert f[:4] == b"\x76\x2f\x31\x01", "not an EXR"
    version = struct.unpack("<I", f[4:8])[0]
    p, attrs = 8, {"version": version & 0xFF, "flags": version >> 8}
    while f[p] != 0:
        e = f.index(b"\0", p); name = f[p:e].decode(); p = e + 1
        e = f.index(b"\0", p); typ = f[p:e].decode(); p = e + 1
        size = struct.unpack("<i", f[p:p + 4])[0]; p += 4
        val = f[p:p + size]; p += size
        if typ == "chlist":
            q, chans = 0, []
            while val[q] != 0:
                e = val.index(b"\0", q); n = val[q:e].decode(); q = e + 1
                ptype, _, xs, ys = struct.unpack("<iiii", val[q:q + 16]); q += 16
                chans.append((n, {0: "uint", 1: "half", 2: "float"}[ptype], xs, ys))
            attrs[name] = chans
        elif typ == "box2i":
            attrs[name] = struct.unpack("<4i", val)
        elif typ in ("compression", "lineOrder"):
            attrs[name] = val[0]
        elif typ == "float":
            attrs[name] = struct.unpack("<f", val)[0]
        elif typ == "v2f":
            attrs[name] = struct.unpack("<2f", val)
        else:
            attrs[name] = f"<{typ}, {size} bytes>"
    return attrs, p + 1, f


def check_layout(path, expect_channels=("B", "G", "R")):
    a, _, _ = exr_header(path)
    problems = []
    if a["flags"] & 0x2:
        problems.append("tiled")
    if a["flags"] & 0x10 or a["flags"] & 0x8:
        problems.append("multipart/deep")
    if a["compression"] != 3:
        problems.append(f"compression {a['compression']} (want 3 = ZIP, 16 lines)")
    if tuple(c[0] for c in a["channels"]) != expect_channels:
        problems.append(f"channels {a['channels']}")
    if any(c[1] != "float" or c[2] != 1 or c[3] != 1 for c in a["channels"]):
        problems.append(f"channel types {a['channels']}")
    if a.get("lineOrder", 0) != 0:
        problems.append("lineOrder != INCREASING_Y")
    return a, problems


def decode_first_zip_block(path):
    """Independent decode of chunk 0 (zlib + byte de-interleave + predictor). Returns rows x W x RGB."""
    a, off, f = exr_header(path)
    x0, y0, x1, y1 = a["dataWindow"]
    W = x1 - x0 + 1
    first = struct.unpack("<Q", f[off:off + 8])[0]
    y, size = struct.unpack("<ii", f[first:first + 8])
    raw = zlib.decompress(f[first + 8:first + 8 + size])
    d = np.frombuffer(raw, np.uint8).astype(np.int64)
    d[1:] -= 128
    t = (np.cumsum(d) & 0xFF).astype(np.uint8)        # undo predictor: t[i] = t[i-1] + d[i] - 128
    half = (len(t) + 1) // 2
    out = np.empty_like(t)
    out[0::2] = t[:half]
    out[1::2] = t[half:]
    nch = len(a["channels"])
    lines = len(out) // (W * nch * 4)
    data = np.frombuffer(out.tobytes(), "<f4").reshape(lines, nch, W)
    order = [c[0] for c in a["channels"]]
    rgb = np.stack([data[:, order.index(c), :] for c in "RGB"], axis=-1)
    return y, lines, rgb


def blender_pixels(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    bpy.data.images.remove(im)
    return px.reshape(h, w, 4)      # bottom-up rows


def convert_hdri():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = new_empty_file()
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    src = bpy.data.images.load(str(HDRI_SRC), check_existing=False)
    src.colorspace_settings.name = "Linear Rec.709"
    s = sc.render.image_settings
    s.media_type = "IMAGE"
    s.file_format = "OPEN_EXR"
    s.color_management = "FOLLOW_SCENE"
    s.color_depth = "32"
    s.exr_codec = "ZIP"
    s.color_mode = "RGB"
    s.use_preview = False
    src.save_render(str(HDRI_DST), scene=sc)
    bpy.data.images.remove(src)

    attrs, problems = check_layout(HDRI_DST)
    if problems:
        raise RuntimeError(f"Blender did not write the required EXR layout: {problems}")

    # 1) Blender load of source vs Blender load of copy
    a = blender_pixels(HDRI_SRC)
    b = blender_pixels(HDRI_DST)
    d_blender = float(np.abs(a[..., :3] - b[..., :3]).max())
    # 2) raw (no colour management) read with the OpenImageIO module bundled in Blender
    d_oiio = None
    try:
        import OpenImageIO as oiio
        ra = oiio.ImageBuf(str(HDRI_SRC)).get_pixels(oiio.FLOAT)
        rb = oiio.ImageBuf(str(HDRI_DST)).get_pixels(oiio.FLOAT)
        d_oiio = float(np.abs(ra[..., :3] - rb[..., :3]).max())
        d_oiio_vs_blender = float(np.abs(ra[::-1, :, :3] - b[..., :3]).max())
    except ImportError:
        ra = None
        d_oiio_vs_blender = None
    # 3) independent decode of first ZIP block (verifies zlib/predictor/interleave/16-line layout)
    y, lines, blk = decode_first_zip_block(HDRI_DST)
    top = b[::-1][:lines, :, :3]
    d_block = float(np.abs(blk - top).max())
    info = dict(
        method="Blender Image.save_render (scene image settings: OPEN_EXR, 32-bit, ZIP, RGB)",
        source=str(HDRI_SRC), dest=str(HDRI_DST),
        header={k: attrs[k] for k in ("channels", "compression", "dataWindow", "lineOrder")},
        zip_block0=dict(y=y, lines=lines, max_abs_diff_vs_blender=d_block),
        max_abs_diff_blender_load=d_blender,
        max_abs_diff_oiio_raw=d_oiio,
        max_abs_diff_oiio_src_vs_blender_copy=d_oiio_vs_blender,
        mean_rgb=[float(v) for v in b[..., :3].reshape(-1, 3).mean(0)],
    )
    print("@@HDRI", json.dumps(info))
    return info


# --------------------------------------------------------------------------------------
# render settings / device / export
# --------------------------------------------------------------------------------------

def configure_cycles(sc, res, samples):
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_preview_denoising = False
    c.seed = 0
    c.use_animated_seed = False
    c.time_limit = 0.0
    c.use_layer_samples = "IGNORE"
    c.max_bounces = MAX_BOUNCES
    c.diffuse_bounces = MAX_BOUNCES
    c.glossy_bounces = MAX_BOUNCES
    c.transmission_bounces = MAX_BOUNCES
    c.volume_bounces = 0
    c.transparent_max_bounces = MAX_BOUNCES
    c.min_light_bounces = 0
    c.min_transparent_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.blur_glossy = 0.0
    c.light_sampling_threshold = 0.0
    c.caustics_reflective = True
    c.caustics_refractive = True
    c.pixel_filter_type = "BOX"
    c.filter_width = 1.0
    c.use_pixel_jitter = False          # False = normal filter-table pixel sampling (debug override off)
    c.film_exposure = 1.0
    c.use_fast_gi = False
    c.use_guiding = False
    c.use_camera_cull = False
    c.use_distance_cull = False
    c.texture_limit_render = "OFF"
    c.direct_light_sampling_type = "MULTIPLE_IMPORTANCE_SAMPLING"
    c.volume_biased = False

    r = sc.render
    r.resolution_x, r.resolution_y = res
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.use_border = False
    r.film_transparent = False
    r.use_motion_blur = False
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0.0
    r.use_simplify = False
    r.use_persistent_data = False
    r.use_texture_cache = False          # 5.2 .tx mip cache would filter the HDRI
    r.use_auto_generate_texture_cache = False
    sc.compositing_node_group = None

    v = sc.view_settings
    v.view_transform = "Standard"
    v.look = "None"
    v.exposure = 0.0
    v.gamma = 1.0
    v.use_curve_mapping = False
    sc.display_settings.display_device = "sRGB"

    for vl in sc.view_layers:
        vl.use_pass_combined = True
        vl.cycles.denoising_store_passes = False
        vl.samples = 0

    s = r.image_settings
    s.media_type = "IMAGE"
    s.file_format = "OPEN_EXR"
    s.color_management = "FOLLOW_SCENE"
    s.color_depth = "32"
    s.exr_codec = "ZIP"
    s.color_mode = "RGB"
    s.use_preview = False
    r.use_file_extension = False


def setup_device(sc, force_cpu=False):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if not force_cpu:
        try:
            prefs.compute_device_type = "METAL"
            prefs.refresh_devices()
            metal = [d for d in prefs.devices if d.type == "METAL"]
        except Exception as e:  # noqa: BLE001
            print("Metal setup failed:", e)
            metal = []
        if metal:
            for d in prefs.devices:
                d.use = d.type == "METAL"
            sc.cycles.device = "GPU"
            return "GPU / METAL: " + ", ".join(d.name for d in metal)
    prefs.compute_device_type = "NONE"
    sc.cycles.device = "CPU"
    return "CPU"


def dump_settings(sc, extended=False):
    c, r, v, s = sc.cycles, sc.render, sc.view_settings, sc.render.image_settings
    pick = lambda o, names: {n: (getattr(o, n) if not hasattr(getattr(o, n), "__len__") or isinstance(getattr(o, n), str)
                                 else list(getattr(o, n))) for n in names}
    out = {
        "engine": r.engine,
        "cycles": pick(c, [
            "device", "samples", "use_adaptive_sampling", "use_denoising", "seed", "use_animated_seed",
            "time_limit", "use_layer_samples", "max_bounces", "diffuse_bounces", "glossy_bounces",
            "transmission_bounces", "volume_bounces", "transparent_max_bounces", "min_light_bounces",
            "min_transparent_bounces", "sample_clamp_direct", "sample_clamp_indirect", "blur_glossy",
            "light_sampling_threshold", "caustics_reflective", "caustics_refractive", "pixel_filter_type",
            "filter_width", "use_pixel_jitter", "film_exposure", "use_fast_gi", "use_guiding",
            "use_light_tree", "direct_light_sampling_type", "sampling_pattern", "texture_limit_render"]),
        "render": pick(r, [
            "resolution_x", "resolution_y", "resolution_percentage", "pixel_aspect_x", "pixel_aspect_y",
            "film_transparent", "use_motion_blur", "use_compositing", "use_sequencer", "dither_intensity",
            "use_simplify", "use_texture_cache", "use_border"]),
        "compositing_node_group": None if sc.compositing_node_group is None else sc.compositing_node_group.name,
        "view": pick(v, ["view_transform", "look", "exposure", "gamma", "use_curve_mapping"]),
        "display_device": sc.display_settings.display_device,
        "image_settings": pick(s, ["media_type", "file_format", "color_depth", "exr_codec", "color_mode"]),
        "world": {},
        "materials": {m.name: {"emission_sampling": m.cycles.emission_sampling} for m in bpy.data.materials},
        "objects_terminator_offsets": {
            ob.name: [getattr(ob, p) for p in ("shadow_terminator_normal_offset",
                                               "shadow_terminator_geometry_offset",
                                               "shadow_terminator_shading_offset") if hasattr(ob, p)]
            for ob in sc.objects if ob.type == "MESH"},
    }
    w = sc.world
    for n in w.node_tree.nodes:
        if n.type == "BACKGROUND":
            out["world"]["background_strength"] = n.inputs["Strength"].default_value
            out["world"]["background_color_linked"] = n.inputs["Color"].is_linked
            out["world"]["background_color"] = list(n.inputs["Color"].default_value)
        if n.type == "TEX_ENVIRONMENT":
            out["world"]["env"] = dict(image=n.image.filepath, colorspace=n.image.colorspace_settings.name,
                                       interpolation=n.interpolation, projection=n.projection,
                                       mapping_linked=n.inputs["Vector"].is_linked)
    lights = [ob for ob in sc.objects if ob.type == "LIGHT"]
    if lights:
        out["lights"] = {}
        for ob in lights:
            ld = ob.data
            d = dict(type=ld.type, energy=ld.energy, color=list(ld.color), shadow_soft_size=ld.shadow_soft_size,
                     use_nodes=ld.use_nodes, node_count=len(ld.node_tree.nodes) if ld.node_tree else 0,
                     use_soft_falloff=getattr(ld, "use_soft_falloff", None), use_shadow=ld.use_shadow,
                     exposure=ld.exposure, normalize=ld.normalize, use_temperature=ld.use_temperature,
                     mis=ld.cycles.use_multiple_importance_sampling, max_bounces=ld.cycles.max_bounces,
                     location=list(ob.matrix_world.translation),
                     direction_gl=list(bl2gl(ob.matrix_world.to_3x3() @ Vector((0, 0, -1)))))
            if ld.type == "SPOT":
                d.update(spot_size=ld.spot_size, spot_blend=ld.spot_blend, use_square=ld.use_square)
            if ld.type == "SUN":
                d.update(angle=ld.angle)
            out["lights"][ob.name] = d
    if extended:   # newer scenes: also read back the Principled distribution
        out["materials"] = {m.name: {"emission_sampling": m.cycles.emission_sampling,
                                     "distribution": next((n.distribution for n in m.node_tree.nodes
                                                           if n.type == "BSDF_PRINCIPLED"), None)}
                            for m in bpy.data.materials}
    cam = sc.camera.data
    out["camera"] = dict(sensor_fit=cam.sensor_fit, lens=cam.lens, sensor_height=cam.sensor_height,
                         angle_y=cam.angle_y, angle_x=cam.angle_x)
    return out


GLTF_EXPORT_OPTIONS = dict(
    export_format="GLB", export_yup=True, export_cameras=True, export_apply=True, export_normals=True,
    export_materials="EXPORT", export_animations=False, export_morph=False, export_skins=False,
    export_extras=False, export_texcoords=True, export_attributes=False, use_selection=False,
    use_visible=False, use_renderable=False, use_active_collection=False, use_active_scene=True,
    export_draco_mesh_compression_enable=False)


def export_glb(sc, path, lights=False, tangents=False, attributes=False):
    """Returns the glTF JSON, and with attributes=True also the "meshes" record of the attributes
    written for node graphs (export_scene.prepare_attributes)."""
    for ob in sc.objects:
        ob.select_set(False)
    opts = dict(GLTF_EXPORT_OPTIONS, export_lights=lights, export_tangents=tangents)
    meshes, cleanup = (None, None)
    if attributes:
        meshes, cleanup = export_scene.prepare_attributes(sc)
        opts["export_attributes"] = True
    if lights or tangents:   # newer scenes: also pin the light-unit mode and image handling
        opts.update(export_import_convert_lighting_mode="SPEC", export_image_format="AUTO")
    # SUN workaround (LIGHT_CONVERSION_NOTE["node_tree_quirk"]): the exporter reads a sun's intensity
    # from its Emission node Strength, so put energy x Strength there for the duration of the export.
    patched = []
    if lights:
        for ob in sc.objects:
            if ob.type == "LIGHT" and ob.data.type == "SUN" and ob.data.node_tree is not None:
                for n in ob.data.node_tree.nodes:
                    if n.type == "EMISSION":
                        sock = n.inputs["Strength"]
                        patched.append((sock, sock.default_value))
                        sock.default_value = sock.default_value * ob.data.energy
    try:
        res = bpy.ops.export_scene.gltf(filepath=str(path), **opts)
    finally:
        for sock, v in patched:
            sock.default_value = v
        if cleanup:
            cleanup()
    assert res == {"FINISHED"}, res
    data = Path(path).read_bytes()
    return (glb_json(data), meshes) if attributes else glb_json(data)


def glb_json(data):
    jlen = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + jlen])


def glb_bin(data):
    jlen = struct.unpack("<I", data[12:16])[0]
    p = 20 + jlen
    blen = struct.unpack("<I", data[p:p + 4])[0]
    return data[p + 8:p + 8 + blen]


def mean_rgb(path):
    px = blender_pixels(path)
    return [float(x) for x in px[..., :3].reshape(-1, 3).astype(np.float64).mean(0)]


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

ENV_MAPPING_NOTE = {
    "blender": "Cycles direction_to_equirectangular: u = (atan2(d.y, d.x) - pi) / (-2 pi), "
               "v = 1 - acos(d.z)/pi with v measured from the BOTTOM row (Blender Z-up world coords)",
    "gltf": "for a direction d in glTF Y-up coords: u = 0.5 + atan2(d.z, d.x) / (2 pi); "
            "t = acos(d.y) / pi where t = 0 is the FIRST scanline in the EXR (top, +Y) "
            "and u = 0 is the left column (direction -X), u = 0.25 is -Z, u = 0.5 is +X, u = 0.75 is +Z",
    "filtering": "bilinear, texel centres at (i + 0.5) / W, (j + 0.5) / H, wraps (REPEAT) in BOTH u and v "
                 "(verified empirically: at the poles Cycles blends the top and bottom rows)",
}


PASS_REF_SAMPLES = 1024


def render_pass_reference(sc, name):
    """Cycles data and denoising passes for HELIOS' pass test (kernel/passes.h)."""
    cfg = SCENES[name]
    configure_cycles(sc, cfg["res"], PASS_REF_SAMPLES)
    setup_device(sc)
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_position = True
    vl.cycles.denoising_store_passes = True
    s = sc.render.image_settings
    s.media_type = "MULTI_LAYER_IMAGE"
    s.file_format = "OPEN_EXR_MULTILAYER"
    s.color_depth = "32"
    s.exr_codec = "ZIP"
    sc.render.filepath = str(OUT / f"{name}_cycles_passes.exr")
    bpy.ops.render.render(write_still=True)


def save_blend(sc, name):
    """Saves the built scene for later use (opening in Blender, the M5 add-on)."""
    BLEND_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_DIR / f"{name}.blend"), relative_remap=True, compress=True,
                                copy=True)


# --------------------------------------------------------------------------------------
# scene: nodes_inputs (M5 step 3) - one emission probe per input/utility node output
# --------------------------------------------------------------------------------------

def S(coll, key):
    """Socket by identifier (e.g. "A_Color", "Fac"), else by name or index: Blender 5.2 socket
    collections index by name only, and the Mix node has several sockets named "A"."""
    if isinstance(key, int):
        return coll[key]
    for sk in coll:
        if sk.identifier == key:
            return sk
    return coll[key]


PROBE_COLS, PROBE_ROWS = 18, 8
PROBE_HALF = 0.45


def _probe_attributes(me, uvs):
    """UV maps UVMap + UVAlt and the generic/colour attributes the probes read, from per-corner UVs."""
    uv0 = me.uv_layers.new(name="UVMap")
    uv1 = me.uv_layers.new(name="UVAlt")
    col = me.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
    col2 = me.color_attributes.new("Col2", "FLOAT_COLOR", "POINT")
    fl = me.attributes.new("myfloat", "FLOAT", "POINT")
    vec = me.attributes.new("myvec", "FLOAT_VECTOR", "POINT")
    for li, (u, v) in enumerate(uvs):
        uv0.data[li].uv = (u, v)
        uv1.data[li].uv = (v * 2.0, (1.0 - u) * 2.0)
        col.data[li].color = (u, v, 1.0 - u, 0.25 + 0.5 * u)
    vuv = {}
    for li, loop in enumerate(me.loops):
        vuv[loop.vertex_index] = uvs[li]
    for vi in range(len(me.vertices)):
        u, v = vuv[vi]
        col2.data[vi].color = (1.0 - v, 0.5 * u + 0.25, v, 1.0 - 0.5 * v)
        fl.data[vi].value = u * v
        vec.data[vi].vector = (u, 1.0 - v, 0.5 * (u + v))
    me.uv_layers.active = uv0
    uv0.active_render = True
    me.color_attributes.active_color = col2
    me.color_attributes.render_color_index = me.color_attributes.find("Col2")


def probe_quad_mesh(name, n=4):
    """n x n grid of triangles in the local XZ plane facing -Y (towards the camera), u along +X, v along +Z."""
    me = bpy.data.meshes.new(name)
    verts, faces, uvs = [], [], []
    for j in range(n + 1):
        for i in range(n + 1):
            verts.append((-PROBE_HALF + 2 * PROBE_HALF * i / n, 0.0, -PROBE_HALF + 2 * PROBE_HALF * j / n))
    for j in range(n):
        for i in range(n):
            a, b, c, d = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            faces += [(a, b, c), (a, c, d)]
    me.from_pydata(verts, [], faces)
    for f in faces:
        for vi in f:
            x, _, z = verts[vi]
            uvs.append(((x + PROBE_HALF) / (2 * PROBE_HALF), (z + PROBE_HALF) / (2 * PROBE_HALF)))
    _probe_attributes(me, uvs)
    me.shade_flat()
    return me


def probe_sphere_mesh(name):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("tmp")
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=PROBE_HALF * 0.95, calc_uvs=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    uvs = [tuple(l[uvl].uv) for f in bm.faces for l in f.loops]
    bm.loops.layers.uv.remove(uvl)
    bm.to_mesh(me)
    bm.free()
    _probe_attributes(me, uvs)
    me.shade_smooth()
    return me


class _P:
    """Node-building shorthands for one probe material."""

    def __init__(self, m):
        self.nt = m.node_tree
        self._tc = None

    def node(self, t, **props):
        n = self.nt.nodes.new(t)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def set(self, sock, v):
        if hasattr(v, "is_output"):
            self.nt.links.new(v, sock)
        else:
            if isinstance(v, (int, float)) and hasattr(sock.default_value, "__len__"):
                v = (v,) * len(sock.default_value)
            elif isinstance(v, (tuple, list)) and len(v) == 3 and len(sock.default_value) == 4:
                v = tuple(v) + (1.0,)
            sock.default_value = v

    def tc(self, out="UV"):
        if self._tc is None:
            self._tc = self.node("ShaderNodeTexCoord")
        return S(self._tc.outputs, out)

    def uv(self):
        s = self.node("ShaderNodeSeparateXYZ")
        self.set(S(s.inputs, 0), self.tc("UV"))
        return S(s.outputs, "X"), S(s.outputs, "Y")

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            self.set(S(n.inputs, i), v)
        return S(n.outputs, 0)

    def vmath(self, op, a, b=(0.0, 0.0, 0.0), c=(0.0, 0.0, 0.0), scale=1.0, out="Vector"):
        n = self.node("ShaderNodeVectorMath", operation=op)
        for i, v in enumerate((a, b, c)):
            self.set(S(n.inputs, i), v)
        self.set(S(n.inputs, "Scale"), scale)
        return S(n.outputs, out)

    def combine(self, r, g, b, mode=None):
        n = self.node("ShaderNodeCombineColor", mode=mode) if mode else self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((r, g, b)):
            self.set(S(n.inputs, i), v)
        return S(n.outputs, 0)

    def show(self, v, scale=0.5, offset=0.5):
        """|v * scale + offset|: maps signed vectors into visible, non-negative colours."""
        return self.vmath("ABSOLUTE", self.vmath("MULTIPLY_ADD", v, (scale,) * 3, (offset,) * 3))


def _probe_image(name, colorspace, alpha_mode="STRAIGHT"):
    img = bpy.data.images.load(str(TEX_DIR / name), check_existing=False)
    img.colorspace_settings.name = colorspace
    img.alpha_mode = alpha_mode
    return img


def make_probe_textures(sc):
    """Small images so that filtering, extension and projection differences are many pixels wide."""
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, (8, 8, 4), dtype=np.uint8)
    rgba[..., 3] = np.clip(rgba[..., 3], 40, 255)
    rgba[0, :, 3] = 0                       # a transparent top row
    out = {"rgba": save_png_u8("nodes_probe.png", rgba, "sRGB")}
    h, w = 16, 32
    env = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        for x in range(w):
            env[y, x] = (int(255 * x / (w - 1)), int(255 * y / (h - 1)), 255 if (x // 4 + y // 4) % 2 else 40)
    out["env"] = save_png_u8("nodes_env.png", env, "sRGB")
    nrm = np.zeros((16, 16, 3), np.uint8)
    for y in range(16):
        for x in range(16):
            dx, dy = math.sin(x / 15 * 2 * math.pi) * 0.6, math.cos(y / 15 * 2 * math.pi) * 0.6
            n = Vector((dx, dy, 1.0)).normalized()
            nrm[y, x] = [int(round((c * 0.5 + 0.5) * 255)) for c in n]
    out["normal"] = save_png_u8("nodes_normal.png", nrm, "Non-Color")
    # float image with values above 1 (Linear Rec.709), written as a ZIP float EXR
    fimg = bpy.data.images.new("nodes_float", 8, 8, alpha=True, float_buffer=True)
    px = np.zeros((8, 8, 4), np.float32)
    for y in range(8):
        for x in range(8):
            px[y, x] = (x / 7 * 3.0, y / 7 * 0.5, ((x + y) % 2) * 1.5, 1.0)
    fimg.pixels.foreach_set(px.ravel())    # bottom-up rows
    s = sc.render.image_settings
    saved = (s.file_format, s.color_depth, s.exr_codec, s.color_mode)
    s.file_format, s.color_depth, s.exr_codec, s.color_mode = "OPEN_EXR", "32", "ZIP", "RGBA"
    path = TEX_DIR / "nodes_float.exr"
    fimg.save_render(str(path), scene=sc)
    s.file_format, s.color_depth, s.exr_codec, s.color_mode = saved
    bpy.data.images.remove(fimg)
    out["float"] = dict(file="textures/nodes_float.exr", size=[8, 8], colorspace="Linear Rec.709")
    return out


def _probes():
    """(name, shape, setup(p) -> socket for the Emission Color). Shapes: quad or sphere."""
    P = []

    def add(name, shape="quad"):
        def deco(f):
            P.append((name, shape, f))
            return f
        return deco

    # ---- constants and Math
    @add("value_rgb")
    def _(p):
        rgb = p.node("ShaderNodeRGB")
        S(rgb.outputs, 0).default_value = (0.2, 0.5, 0.8, 1.0)
        val = p.node("ShaderNodeValue")
        S(val.outputs, 0).default_value = 0.7
        mix = p.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
        p.set(S(mix.inputs, "Factor"), S(val.outputs, 0))
        p.set(S(mix.inputs, "A_Color"), S(rgb.outputs, 0))
        p.set(S(mix.inputs, "B_Color"), (0.5, 1.0, 1.0))
        return S(mix.outputs, "Result_Color")

    math_sets = [
        ("math_trig1", lambda p, u, v: (p.math("MULTIPLY_ADD", p.math("SINE", p.math("MULTIPLY", u, 6.0)), 0.5, 0.5),
                                        p.math("MULTIPLY_ADD", p.math("COSINE", p.math("MULTIPLY", v, 3.0)), 0.5, 0.5),
                                        p.math("MULTIPLY", p.math("TANGENT", u), 0.5))),
        ("math_trig2", lambda p, u, v: (p.math("MULTIPLY_ADD", p.math("ARCSINE", p.math("MULTIPLY_ADD", u, 2.0, -1.0)), 0.3, 0.5),
                                        p.math("MULTIPLY", p.math("ARCCOSINE", p.math("MULTIPLY_ADD", v, 2.0, -1.0)), 0.3),
                                        p.math("MULTIPLY_ADD", p.math("ARCTAN2", p.math("SUBTRACT", v, 0.5), p.math("SUBTRACT", u, 0.5)), 0.15, 0.5))),
        ("math_trig3", lambda p, u, v: (p.math("MULTIPLY_ADD", p.math("TANH", p.math("MULTIPLY_ADD", u, 4.0, -2.0)), 0.5, 0.5),
                                        p.math("SUBTRACT", p.math("COSH", v), 1.0),
                                        p.math("MULTIPLY", p.math("SINH", u), 0.5))),
        ("math_trig4", lambda p, u, v: (p.math("MULTIPLY", p.math("ARCTANGENT", p.math("MULTIPLY", u, 4.0)), 0.5),
                                        p.math("RADIANS", p.math("MULTIPLY", v, 50.0)),
                                        p.math("DEGREES", p.math("MULTIPLY", u, 0.01)))),
        ("math_pow", lambda p, u, v: (p.math("POWER", u, 2.2), p.math("LOGARITHM", p.math("ADD", v, 1.0), 2.0),
                                      p.math("SQRT", p.math("MULTIPLY", u, v)))),
        ("math_exp", lambda p, u, v: (p.math("INVERSE_SQRT", p.math("ADD", u, 1.0)),
                                      p.math("EXPONENT", p.math("SUBTRACT", v, 1.0)),
                                      p.math("ABSOLUTE", p.math("SUBTRACT", u, v)))),
        ("math_compare", lambda p, u, v: (p.math("LESS_THAN", u, v), p.math("GREATER_THAN", u, 0.5),
                                          p.math("COMPARE", u, v, 0.1))),
        ("math_round", lambda p, u, v: (p.math("MULTIPLY_ADD", p.math("SIGN", p.math("SUBTRACT", u, 0.5)), 0.5, 0.5),
                                        p.math("DIVIDE", p.math("ROUND", p.math("MULTIPLY", v, 4.0)), 4.0),
                                        p.math("DIVIDE", p.math("TRUNC", p.math("MULTIPLY", u, 3.0)), 3.0))),
        ("math_floor", lambda p, u, v: (p.math("DIVIDE", p.math("CEIL", p.math("MULTIPLY", v, 3.0)), 3.0),
                                        p.math("SNAP", u, 0.2),
                                        p.math("ABSOLUTE", p.math("MODULO", p.math("MULTIPLY_ADD", u, 5.0, -2.0), 1.0)))),
        ("math_wrap", lambda p, u, v: (p.math("PINGPONG", p.math("MULTIPLY", u, 3.0), 1.0),
                                       p.math("WRAP", p.math("MULTIPLY", v, 5.0), 0.9, 0.2),
                                       p.math("MULTIPLY", p.math("FLOORED_MODULO", p.math("SUBTRACT", u, 0.3), 0.25), 4.0))),
        ("math_minmax", lambda p, u, v: (p.math("MINIMUM", u, v), p.math("MAXIMUM", p.math("MULTIPLY", u, 2.0), v, clamp=True),
                                         p.math("FRACT", p.math("MULTIPLY", v, 3.0)))),
        ("math_smooth", lambda p, u, v: (p.math("SMOOTH_MIN", u, v, 0.3),
                                         p.math("MULTIPLY", p.math("SMOOTH_MAX", u, v, 0.4), 0.8),
                                         p.math("FLOOR", p.math("MULTIPLY", u, 2.0)))),
    ]
    for name, f in math_sets:
        def mk(f):
            def setup(p):
                u, v = p.uv()
                return p.combine(*f(p, u, v))
            return setup
        P.append((name, "quad", mk(f)))

    # ---- Vector Math on the UV vector a, with constant b and c
    vm = [
        ("vm_cross", lambda p, a: p.show(p.vmath("CROSS_PRODUCT", a, (0.3, 0.7, 0.2)), 1.0, 0.3)),
        ("vm_project", lambda p, a: p.vmath("PROJECT", a, (0.3, 0.7, 0.2))),
        ("vm_reflect", lambda p, a: p.show(p.vmath("REFLECT", a, (0.0, 1.0, 1.0)))),
        ("vm_refract", lambda p, a: p.show(p.vmath("REFRACT", p.vmath("SUBTRACT", a, (0.5, 0.5, 1.0)), (0.0, 0.0, 1.0), scale=1.3))),
        ("vm_faceforward", lambda p, a: p.show(p.vmath("FACEFORWARD", p.vmath("SUBTRACT", a, (0.5, 0.2, 0.1)), (0.2, 0.5, 0.3),
                                                       p.vmath("SUBTRACT", a, (0.6, 0.6, 0.6))))),
        ("vm_scalar", lambda p, a: p.combine(p.vmath("DOT_PRODUCT", a, (0.3, 0.7, 0.2), out="Value"),
                                             p.vmath("DISTANCE", a, (0.3, 0.7, 0.2), out="Value"),
                                             p.vmath("LENGTH", a, out="Value"))),
        ("vm_arith", lambda p, a: p.vmath("DIVIDE", p.vmath("ADD", p.vmath("MULTIPLY", a, (0.6, 0.9, 0.3)), (0.1, 0.2, 0.3)),
                                          p.vmath("SUBTRACT", (2.0, 2.0, 2.0), a))),
        ("vm_madd_scale", lambda p, a: p.vmath("FRACTION", p.vmath("SCALE", p.vmath("MULTIPLY_ADD", a, (1.0, 2.0, 0.5), (0.1, 0.3, 0.2)), scale=1.7))),
        ("vm_normalize", lambda p, a: p.show(p.vmath("NORMALIZE", p.vmath("SUBTRACT", a, (0.5, 0.5, 0.2))))),
        ("vm_snap", lambda p, a: p.vmath("SNAP", a, (0.2, 0.3, 0.25))),
        ("vm_modulo", lambda p, a: p.vmath("MODULO", p.vmath("SCALE", a, scale=3.0), (0.7, 0.5, 0.9))),
        ("vm_wrap", lambda p, a: p.vmath("WRAP", p.vmath("SCALE", a, scale=3.0), (0.9, 0.8, 1.0), (0.1, 0.2, 0.0))),
        ("vm_power", lambda p, a: p.vmath("POWER", p.vmath("ADD", a, (0.0, 0.0, 0.4)), (2.0, 0.5, 1.5))),
        ("vm_sign_abs", lambda p, a: p.show(p.vmath("SIGN", p.vmath("SUBTRACT", a, (0.5, 0.3, 0.0))), 0.4, 0.5)),
        ("vm_minmax", lambda p, a: p.vmath("MAXIMUM", p.vmath("MINIMUM", a, (0.7, 0.4, 0.9)), (0.2, 0.1, 0.3))),
        ("vm_round", lambda p, a: p.vmath("SCALE", p.vmath("ADD", p.vmath("ROUND", p.vmath("SCALE", a, scale=3.0)),
                                                       p.vmath("CEIL", p.vmath("SCALE", a, scale=2.0))), scale=0.15)),
        ("vm_floor", lambda p, a: p.vmath("SCALE", p.vmath("FLOOR", p.vmath("SCALE", a, scale=4.0)), scale=0.25)),
        ("vm_trig", lambda p, a: p.show(p.vmath("ADD", p.vmath("SINE", p.vmath("SCALE", a, scale=6.0)),
                                                p.vmath("MULTIPLY", p.vmath("COSINE", p.vmath("SCALE", a, scale=4.0)),
                                                        p.vmath("TANGENT", a))), 0.3, 0.5)),
    ]
    for name, f in vm:
        def mk(f):
            return lambda p: f(p, p.tc("UV"))
        P.append((name, "quad", mk(f)))

    # ---- Mix
    @add("mix_float")
    def _(p):
        u, v = p.uv()
        n = p.node("ShaderNodeMix", data_type="FLOAT", clamp_factor=True)
        p.set(S(n.inputs, "Factor"), p.math("MULTIPLY_ADD", u, 1.4, -0.2))
        p.set(S(n.inputs, "A_Float"), v)
        p.set(S(n.inputs, "B_Float"), p.math("SUBTRACT", 1.0, v))
        return S(n.outputs, "Result_Float")

    @add("mix_vector")
    def _(p):
        u, v = p.uv()
        n = p.node("ShaderNodeMix", data_type="VECTOR", clamp_factor=False)
        p.set(S(n.inputs, "Factor"), p.math("MULTIPLY", v, 1.5))
        p.set(S(n.inputs, "A_Vector"), p.tc("UV"))
        p.set(S(n.inputs, "B_Vector"), (0.9, 0.1, 0.6))
        return S(n.outputs, "Result_Vector")

    @add("mix_vector_nonuniform")
    def _(p):
        u, v = p.uv()
        n = p.node("ShaderNodeMix", data_type="VECTOR", factor_mode="NON_UNIFORM")
        p.set(S(n.inputs, "Factor_Vector"), p.combine(u, v, 0.5))
        p.set(S(n.inputs, "A_Vector"), (0.1, 0.8, 0.2))
        p.set(S(n.inputs, "B_Vector"), (0.9, 0.1, 0.6))
        return S(n.outputs, "Result_Vector")

    blends = ["MIX", "DARKEN", "MULTIPLY", "BURN", "LIGHTEN", "SCREEN", "DODGE", "ADD", "OVERLAY", "SOFT_LIGHT",
              "LINEAR_LIGHT", "DIFFERENCE", "EXCLUSION", "SUBTRACT", "DIVIDE", "HUE", "SATURATION", "COLOR", "VALUE"]
    for bt in blends:
        def mk(bt):
            def setup(p):
                u, v = p.uv()
                n = p.node("ShaderNodeMix", data_type="RGBA", blend_type=bt, clamp_result=(bt == "ADD"))
                p.set(S(n.inputs, "Factor"), p.math("MULTIPLY_ADD", u, 0.5, 0.4))
                p.set(S(n.inputs, "A_Color"), p.combine(u, v, 0.4))
                # B stays >= 0.2 so that Divide is well conditioned
                p.set(S(n.inputs, "B_Color"), p.combine(p.math("MULTIPLY_ADD", v, -0.7, 0.9), 0.6,
                                                        p.math("MULTIPLY_ADD", u, 0.6, 0.2)))
                return S(n.outputs, "Result_Color")
            return setup
        P.append(("mix_" + bt.lower(), "quad", mk(bt)))

    @add("mixrgb_legacy")
    def _(p):
        u, v = p.uv()
        n = p.node("ShaderNodeMixRGB", blend_type="OVERLAY", use_clamp=True)
        p.set(S(n.inputs, "Fac"), p.math("MULTIPLY", v, 1.3))
        p.set(S(n.inputs, "Color1"), p.combine(u, 0.3, v))
        p.set(S(n.inputs, "Color2"), (0.9, 0.7, 0.1, 1.0))
        return S(n.outputs, "Color")

    # ---- Clamp, Map Range, colour spaces, conversions
    @add("clamp")
    def _(p):
        u, v = p.uv()
        a = p.node("ShaderNodeClamp", clamp_type="MINMAX")
        p.set(S(a.inputs, "Value"), p.math("MULTIPLY_ADD", u, 2.0, -0.5))
        p.set(S(a.inputs, "Min"), 0.1)
        p.set(S(a.inputs, "Max"), 0.9)
        b = p.node("ShaderNodeClamp", clamp_type="RANGE")
        p.set(S(b.inputs, "Value"), v)
        p.set(S(b.inputs, "Min"), 0.8)
        p.set(S(b.inputs, "Max"), 0.2)
        return p.combine(S(a.outputs, 0), S(b.outputs, 0), 0.2)

    def map_range(p, value, interp, clamp=True, fmin=0.2, fmax=0.8, tmin=0.0, tmax=1.0, steps=4.0):
        n = p.node("ShaderNodeMapRange", data_type="FLOAT", interpolation_type=interp, clamp=clamp)
        p.set(S(n.inputs, "Value"), value)
        for k, v in (("From Min", fmin), ("From Max", fmax), ("To Min", tmin), ("To Max", tmax), ("Steps", steps)):
            p.set(S(n.inputs, k), v)
        return S(n.outputs, "Result")

    @add("maprange_float")
    def _(p):
        u, v = p.uv()
        return p.combine(map_range(p, u, "LINEAR"), map_range(p, v, "STEPPED"), map_range(p, u, "SMOOTHSTEP"))

    @add("maprange_float2")
    def _(p):
        u, v = p.uv()
        return p.combine(map_range(p, v, "SMOOTHERSTEP"), map_range(p, u, "LINEAR", clamp=False, fmin=0.9, fmax=0.1,
                                                                     tmin=0.1, tmax=0.7),
                         map_range(p, v, "SMOOTHSTEP", fmin=0.8, fmax=0.1))

    def map_range_v(p, interp, clamp):
        n = p.node("ShaderNodeMapRange", data_type="FLOAT_VECTOR", interpolation_type=interp, clamp=clamp)
        p.set(S(n.inputs, "Vector"), p.tc("UV"))
        p.set(S(n.inputs, "From_Min_FLOAT3"), (0.2, 0.1, 0.0))
        p.set(S(n.inputs, "From_Max_FLOAT3"), (0.8, 0.6, 1.0))
        p.set(S(n.inputs, "To_Min_FLOAT3"), (0.0, 0.1, 0.3))
        p.set(S(n.inputs, "To_Max_FLOAT3"), (1.0, 0.9, 0.5))
        p.set(S(n.inputs, "Steps_FLOAT3"), (3.0, 5.0, 2.0))
        return S(n.outputs, "Vector")

    P.append(("maprange_vector_linear", "quad", lambda p: map_range_v(p, "LINEAR", True)))
    P.append(("maprange_vector_stepped", "quad", lambda p: map_range_v(p, "STEPPED", False)))
    P.append(("maprange_vector_smooth", "quad", lambda p: map_range_v(p, "SMOOTHERSTEP", True)))

    for mode in ("HSV", "HSL"):
        def mk_c(mode):
            def setup(p):
                u, v = p.uv()
                return p.combine(u, p.math("MULTIPLY_ADD", v, 0.8, 0.1), 0.8, mode=mode)
            return setup

        def mk_s(mode):
            def setup(p):
                u, v = p.uv()
                s = p.node("ShaderNodeSeparateColor", mode=mode)
                p.set(S(s.inputs, 0), p.combine(u, v, 0.3))
                return p.combine(S(s.outputs, 0), S(s.outputs, 1), S(s.outputs, 2))
            return setup
        P.append(("combine_" + mode.lower(), "quad", mk_c(mode)))
        P.append(("separate_" + mode.lower(), "quad", mk_s(mode)))

    @add("rgb_to_bw")
    def _(p):
        u, v = p.uv()
        n = p.node("ShaderNodeRGBToBW")
        p.set(S(n.inputs, 0), p.combine(u, v, 0.5, mode="RGB"))
        return S(n.outputs, 0)

    @add("convert")
    def _(p):
        # vector -> float (average) and colour -> float (luminance) through Math inputs
        u, v = p.uv()
        c = p.combine(u, 0.2, v, mode="RGB")
        return p.combine(p.math("ADD", p.tc("UV"), 0.0), p.math("ADD", c, 0.0), 0.3)

    # ---- Texture Coordinate
    for out, shape, sc_, off in (("Generated", "quad", 1.0, 0.0), ("Normal", "sphere", 0.5, 0.5), ("UV", "quad", 1.0, 0.0),
                                 ("Object", "quad", 0.8, 0.5), ("Camera", "quad", 0.05, 0.5), ("Window", "quad", 1.0, 0.0),
                                 ("Reflection", "sphere", 0.5, 0.5), ("Generated", "sphere", 1.0, 0.0)):
        def mk(out, s_, o_):
            return lambda p: p.show(p.tc(out), s_, o_)
        P.append(("texco_%s_%s" % (out.lower(), shape), shape, mk(out, sc_, off)))

    @add("texco_object_transform")
    def _(p):
        p.tc()
        p._tc.object = bpy.data.objects["ProbeEmpty"]
        return p.show(p.tc("Object"), 0.3, 0.5)

    # ---- Geometry
    for out, shape, sc_, off in (("Position", "quad", 0.1, 0.5), ("Normal", "sphere", 0.5, 0.5), ("Tangent", "sphere", 0.5, 0.5),
                                 ("True Normal", "sphere", 0.5, 0.5), ("Incoming", "sphere", 0.5, 0.5),
                                 ("Parametric", "quad", 1.0, 0.0)):
        def mk(out, s_, o_):
            def setup(p):
                g = p.node("ShaderNodeNewGeometry")
                return p.show(S(g.outputs, out), s_, o_)
            return setup
        P.append(("geometry_" + out.lower().replace(" ", "_"), shape, mk(out, sc_, off)))

    @add("geometry_backfacing")
    def _(p):
        g = p.node("ShaderNodeNewGeometry")
        u, v = p.uv()
        return p.combine(S(g.outputs, "Backfacing"), u, 0.2)

    # ---- attributes
    def attr(p, name, out):
        n = p.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=name)
        return S(n.outputs, out)

    P.append(("attribute_float", "quad", lambda p: p.combine(attr(p, "myfloat", "Fac"), attr(p, "myfloat", "Alpha"), 0.2)))
    P.append(("attribute_vector", "quad", lambda p: attr(p, "myvec", "Vector")))
    P.append(("attribute_color", "quad", lambda p: attr(p, "Col", "Color")))
    P.append(("attribute_color_alpha", "quad", lambda p: p.combine(attr(p, "Col", "Alpha"), attr(p, "Col", "Fac"),
                                                                    attr(p, "Col2", "Alpha"))))
    P.append(("attribute_uv", "quad", lambda p: p.vmath("FRACTION", attr(p, "UVAlt", "Vector"))))
    P.append(("attribute_missing", "quad", lambda p: p.combine(attr(p, "nope", "Fac"), 0.3, attr(p, "", "Fac"))))

    @add("uv_map_node")
    def _(p):
        n = p.node("ShaderNodeUVMap", uv_map="UVAlt")
        return p.vmath("FRACTION", S(n.outputs, "UV"))

    @add("color_attribute_default")
    def _(p):
        n = p.node("ShaderNodeVertexColor", layer_name="")
        return p.vmath("MULTIPLY", S(n.outputs, "Color"), p.combine(1.0, 1.0, S(n.outputs, "Alpha")))

    @add("color_attribute_named")
    def _(p):
        n = p.node("ShaderNodeVertexColor", layer_name="Col")
        return p.vmath("MULTIPLY", S(n.outputs, "Color"), p.combine(S(n.outputs, "Alpha"), 1.0, 1.0))

    # ---- Object Info
    def info(p, out):
        return p.node("ShaderNodeObjectInfo").outputs[out]

    P.append(("object_info_location", "quad", lambda p: p.show(info(p, "Location"), 0.08, 0.5)))
    P.append(("object_info_color", "quad", lambda p: info(p, "Color")))
    P.append(("object_info_values", "quad", lambda p: p.combine(info(p, "Alpha"), p.math("MULTIPLY", info(p, "Object Index"), 0.1),
                                                               p.math("MULTIPLY", info(p, "Material Index"), 0.1))))
    P.append(("object_info_random", "quad", lambda p: p.combine(info(p, "Random"), info(p, "Random"), 0.2)))

    # ---- Image Texture
    def image(p, fname, cs, vector=None, out="Color", alpha_mode="STRAIGHT", **props):
        n = p.node("ShaderNodeTexImage", **props)
        n.image = _probe_image(fname, cs, alpha_mode)
        if vector is not None:
            p.set(S(n.inputs, "Vector"), vector)
        return S(n.outputs, out)

    for interp in ("Linear", "Closest", "Cubic", "Smart"):
        def mk(interp):
            return lambda p: image(p, "nodes_probe.png", "sRGB", interpolation=interp)
        P.append(("image_" + interp.lower(), "quad", mk(interp)))
    for ext in ("REPEAT", "EXTEND", "CLIP", "MIRROR"):
        def mk(ext):
            return lambda p: image(p, "nodes_probe.png", "sRGB", p.vmath("MULTIPLY_ADD", p.tc("UV"), (2.5, 2.5, 1.0),
                                                                             (-0.8, -0.7, 0.0)),
                                   interpolation="Linear", extension=ext)
        P.append(("image_" + ext.lower(), "quad", mk(ext)))
    P.append(("image_alpha", "quad", lambda p: p.combine(image(p, "nodes_probe.png", "sRGB", out="Alpha"), 0.2,
                                                         p.math("ADD", image(p, "nodes_probe.png", "sRGB"), 0.0))))
    P.append(("image_unassociated", "quad", lambda p: p.vmath(
        "MULTIPLY", image(p, "nodes_probe.png", "sRGB"),
        p.combine(1.0, image(p, "nodes_probe.png", "sRGB", out="Alpha", interpolation="Closest"), 1.0))))
    P.append(("image_non_color", "quad", lambda p: image(p, "nodes_probe.png", "Non-Color")))
    P.append(("image_alpha_ignore", "quad", lambda p: p.combine(image(p, "nodes_probe.png", "sRGB", out="Alpha", alpha_mode="NONE"),
                                                               image(p, "nodes_probe.png", "sRGB", out="Alpha", alpha_mode="CHANNEL_PACKED"),
                                                               0.1)))
    P.append(("image_float", "quad", lambda p: p.vmath("SCALE", image(p, "nodes_float.exr", "Linear Rec.709", interpolation="Cubic"), scale=0.4)))
    P.append(("image_box", "sphere", lambda p: image(p, "nodes_probe.png", "sRGB", p.tc("Object"), projection="BOX",
                                                     projection_blend=0.3)))
    P.append(("image_box_hard", "sphere", lambda p: image(p, "nodes_probe.png", "sRGB", p.tc("Generated"), projection="BOX")))
    P.append(("image_sphere", "sphere", lambda p: image(p, "nodes_probe.png", "sRGB", p.tc("Generated"), projection="SPHERE")))
    P.append(("image_tube", "sphere", lambda p: image(p, "nodes_probe.png", "sRGB", p.tc("Generated"), projection="TUBE")))

    # ---- Environment Texture
    def env(p, vector, proj):
        n = p.node("ShaderNodeTexEnvironment", projection=proj)
        n.image = _probe_image("nodes_env.png", "sRGB")
        if vector is not None:
            p.set(S(n.inputs, "Vector"), vector)
        return S(n.outputs, "Color")

    P.append(("environment_equirect", "sphere", lambda p: env(p, p.tc("Reflection"), "EQUIRECTANGULAR")))
    P.append(("environment_mirror_ball", "sphere", lambda p: env(p, p.tc("Normal"), "MIRROR_BALL")))
    P.append(("environment_default", "quad", lambda p: env(p, None, "EQUIRECTANGULAR")))

    # ---- Mapping
    for vt in ("POINT", "TEXTURE", "VECTOR", "NORMAL"):
        def mk(vt):
            def setup(p):
                n = p.node("ShaderNodeMapping", vector_type=vt)
                p.set(S(n.inputs, "Vector"), p.vmath("SUBTRACT", p.tc("UV"), (0.4, 0.5, -0.3)))
                if "Location" in n.inputs and S(n.inputs, "Location").enabled:
                    p.set(S(n.inputs, "Location"), (0.1, -0.2, 0.3))
                p.set(S(n.inputs, "Rotation"), (0.3, -0.5, 0.8))
                p.set(S(n.inputs, "Scale"), (1.5, 0.7, 2.0))
                return p.show(S(n.outputs, 0), 0.6, 0.5)
            return setup
        P.append(("mapping_" + vt.lower(), "quad", mk(vt)))

    # ---- Normal Map, Normal, Tangent
    def nmap(p, space, color=None, strength=1.0, uv_map="", convention="OPENGL"):
        n = p.node("ShaderNodeNormalMap", space=space, uv_map=uv_map)
        n.convention = convention
        p.set(S(n.inputs, "Color"), color if color is not None else image(p, "nodes_normal.png", "Non-Color"))
        p.set(S(n.inputs, "Strength"), strength)
        return p.show(S(n.outputs, "Normal"))

    def coloured(p):
        u, v = p.uv()
        return p.combine(p.math("MULTIPLY_ADD", u, 0.6, 0.2), p.math("MULTIPLY_ADD", v, 0.5, 0.3), 0.85, mode="RGB")

    P.append(("normal_map_tangent", "sphere", lambda p: nmap(p, "TANGENT")))
    P.append(("normal_map_tangent_uvmap", "sphere", lambda p: nmap(p, "TANGENT", uv_map="UVMap", strength=1.7)))
    P.append(("normal_map_tangent_uvalt", "sphere", lambda p: nmap(p, "TANGENT", uv_map="UVAlt")))
    P.append(("normal_map_directx", "sphere", lambda p: nmap(p, "TANGENT", strength=0.5, convention="DIRECTX")))
    P.append(("normal_map_object", "sphere", lambda p: nmap(p, "OBJECT", coloured(p))))
    P.append(("normal_map_world", "sphere", lambda p: nmap(p, "WORLD", coloured(p), strength=0.6)))
    P.append(("normal_map_blender_object", "sphere", lambda p: nmap(p, "BLENDER_OBJECT", coloured(p))))
    P.append(("normal_map_blender_world", "sphere", lambda p: nmap(p, "BLENDER_WORLD", coloured(p), strength=1.4)))

    @add("normal_node", "sphere")
    def _(p):
        n = p.node("ShaderNodeNormal")
        S(n.outputs, "Normal").default_value = (0.3, -0.5, 0.8)
        g = p.node("ShaderNodeNewGeometry")
        p.set(S(n.inputs, "Normal"), S(g.outputs, "Normal"))
        return p.combine(p.math("MULTIPLY_ADD", S(n.outputs, "Dot"), 0.5, 0.5), 0.2, 0.3)

    for dt, axis, uvm in (("RADIAL", "X", ""), ("RADIAL", "Y", ""), ("RADIAL", "Z", ""), ("UV_MAP", "Z", "UVMap"),
                          ("UV_MAP", "Z", "UVAlt")):
        def mk(dt, axis, uvm):
            def setup(p):
                n = p.node("ShaderNodeTangent", direction_type=dt, axis=axis)
                if uvm:
                    n.uv_map = uvm
                return p.show(S(n.outputs, "Tangent"))
            return setup
        P.append(("tangent_%s_%s" % (dt.lower(), (uvm or axis).lower()), "sphere", mk(dt, axis, uvm)))
    return P


def build_nodes_inputs():
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    tex = make_probe_textures(sc)
    empty = bpy.data.objects.new("ProbeEmpty", None)
    sc.collection.objects.link(empty)
    empty.location = (1.0, 2.0, -0.5)
    empty.rotation_euler = (0.4, -0.3, 0.9)
    empty.scale = (1.5, 0.8, 1.2)
    probes = _probes()
    assert len(probes) <= PROBE_COLS * PROBE_ROWS, len(probes)
    layout = []
    for i, (name, shape, setup) in enumerate(probes):
        col, row = i % PROBE_COLS, i // PROBE_COLS
        m = bpy.data.materials.new(name)
        m.pass_index = 5
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        S(em.inputs, "Strength").default_value = 1.0
        nt.links.new(S(em.outputs, 0), S(out.inputs, "Surface"))
        p = _P(m)
        nt.links.new(setup(p), S(em.inputs, "Color"))
        me = probe_sphere_mesh(name) if shape == "sphere" else probe_quad_mesh(name)
        me.materials.append(m)
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
        x, y = col - (PROBE_COLS - 1) / 2, (PROBE_ROWS - 1) / 2 - row
        ob.location = gl2bl((x, y, 0.0))
        if shape == "sphere":
            ob.rotation_euler = (0.5, 0.3, 0.7)
            ob.scale = (1.0, 0.85, 1.1)
        else:
            ob.rotation_euler = (0.0, 0.25, 0.0)       # about the view axis: still facing the camera
            ob.scale = (1.0, 1.0, 0.9)
        if name == "geometry_backfacing":
            ob.rotation_euler = (0.0, 0.0, math.pi)    # the camera sees the back
        ob.color = (0.2 + 0.6 * col / PROBE_COLS, 0.9 - 0.7 * row / PROBE_ROWS, 0.4, 0.3 + 0.05 * row)
        ob.pass_index = i % 7
        layout.append(dict(name=name, shape=shape, col=col, row=row))
    add_camera(sc, (0.0, 0.0, 16.5), (0.0, 0.0, 0.0), 30.0)
    black_world(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="One Emission (Strength 1) material per probe; its Color is the node output "
                                   "under test, mapped to non-negative values. See probes.",
                    extra=dict(probe_textures=tex, probes=layout))


# --------------------------------------------------------------------------------------
# Ray Tracing in One Weekend (Peter Shirley et al., raytracing.github.io, CC0): the final
# scenes of the three books, rebuilt from their descriptions. Lambertian = Principled with
# roughness 1 and no specular layer; metal = metallic Principled with roughness = fuzz (the
# books' fuzz is a sphere jitter, not GGX, so this is an approximation); dielectric = clear
# glass. Not reproduced: defocus blur and motion blur (HELIOS has neither), book 2's global
# fog sphere and its image-mapped Earth and Perlin textures (replaced by generated PNGs).
# Books 2 and 3 use units of 1 cm (the books' 555-unit Cornell box is 5.55 m here).
# --------------------------------------------------------------------------------------

RTIOW_SKY = OUT / "rtiow_sky.exr"
RT_LAM = dict(Roughness=1.0, Specular_IOR_Level=0.0)
RT_GLASS = dict(Base_Color=(1.0, 1.0, 1.0), Roughness=0.0, IOR=1.5, Transmission_Weight=1.0)


def rt_metal(albedo, fuzz):
    return dict(Base_Color=tuple(albedo), Metallic=1.0, Roughness=float(fuzz))


def write_sky_exr(path, w=512, h=256):
    """The books' sky as an equirectangular EXR: lerp(white, (0.5, 0.7, 1.0), 0.5 (y + 1)) for a
    unit direction with glTF y up (= Blender z). It depends only on elevation, so only the rows
    vary: Cycles maps v to elevation as z = cos(pi (1 - v)) (direction_to_equirectangular)."""
    sc = new_empty_file()
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    v = (np.arange(h) + 0.5) / h                      # Blender rows are bottom-up
    t = 0.5 * (np.cos(math.pi * (1.0 - v)) + 1.0)
    col = (1.0 - t)[:, None] * np.ones(3) + t[:, None] * np.array([0.5, 0.7, 1.0])
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = col[:, None, :]
    img = bpy.data.images.new("rtiow_sky", w, h, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    img.pixels.foreach_set(px.ravel())
    st = sc.render.image_settings
    st.media_type = "IMAGE"
    st.file_format = "OPEN_EXR"
    st.color_management = "FOLLOW_SCENE"
    st.color_depth = "32"
    st.exr_codec = "ZIP"
    st.color_mode = "RGB"
    img.save_render(str(path), scene=sc)
    bpy.data.images.remove(img)
    _, problems = check_layout(path)
    if problems:
        raise RuntimeError(f"{path}: unexpected EXR layout {problems}")


def exr_world(sc, path, strength=1.0):
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Linear Rec.709"
    w = bpy.data.worlds.new("World")
    sc.world = w
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    env.interpolation = "Linear"
    env.projection = "EQUIRECTANGULAR"
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def sphere_bm(center_gl, radius, u=32, v=16, uvs=False):
    bm = bmesh.new()
    if uvs:
        bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius, calc_uvs=uvs)
    bmesh.ops.translate(bm, verts=bm.verts, vec=gl2bl(center_gl))
    return bm


def add_bm(sc, name, bm, mat, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    (me.shade_smooth if smooth else me.shade_flat)()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def build_rtiow_cover():
    """Book 1's final render: ~480 small random spheres (80% Lambertian, 15% metal, 5% glass)
    and three large ones (glass, brown Lambertian, polished metal) on a grey ground under the
    books' blue-white sky. The ground is a 200 m square instead of the book's r = 1000 sphere
    (which a mesh cannot tessellate finely enough). Camera from (13, 2, 3) at the origin,
    vertical FOV 20 degrees, no defocus blur."""
    write_sky_exr(RTIOW_SKY)     # first: it starts its own empty file
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    rng = random.Random(1)
    ground, _ = principled("Ground", Base_Color=(0.5, 0.5, 0.5), **RT_LAM)
    add_mesh_object(sc, "Ground", [oriented([(-100, 0, -100), (100, 0, -100), (100, 0, 100), (-100, 0, 100)],
                                            (0, 1, 0))], ground)
    counts = dict(diffuse=0, metal=0, glass=0)
    glass, _ = principled("Glass", **RT_GLASS)
    for a in range(-11, 11):
        for b in range(-11, 11):
            choose = rng.random()
            c = (a + 0.9 * rng.random(), 0.2, b + 0.9 * rng.random())
            if (Vector(c) - Vector((4, 0.2, 0))).length <= 0.9:
                continue
            name = f"S{a + 11:02d}_{b + 11:02d}"
            if choose < 0.8:
                alb = tuple(rng.random() * rng.random() for _ in range(3))
                m, _ = principled(name, Base_Color=alb, **RT_LAM)
                counts["diffuse"] += 1
            elif choose < 0.95:
                alb = tuple(0.5 + 0.5 * rng.random() for _ in range(3))
                m, _ = principled(name, **rt_metal(alb, 0.5 * rng.random()))
                counts["metal"] += 1
            else:
                m = glass
                counts["glass"] += 1
            add_bm(sc, name, sphere_bm(c, 0.2), m)
    add_bm(sc, "BigGlass", sphere_bm((0, 1, 0), 1.0, 96, 48), glass)
    brown, _ = principled("Brown", Base_Color=(0.4, 0.2, 0.1), **RT_LAM)
    add_bm(sc, "BigDiffuse", sphere_bm((-4, 1, 0), 1.0, 96, 48), brown)
    steel, _ = principled("Steel", **rt_metal((0.7, 0.6, 0.5), 0.0))
    add_bm(sc, "BigMetal", sphere_bm((4, 1, 0), 1.0, 96, 48), steel)
    add_camera(sc, (13, 2, 3), (0, 0, 0), 20.0)
    exr_world(sc, RTIOW_SKY)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=RTIOW_SKY.name, world_color=None, world_strength=1.0,
                    materials_note="Principled BSDF (GGX): Lambertian (roughness 1, specular 0), metal "
                                   "(roughness = book fuzz), glass (IOR 1.5)",
                    extra=dict(source="Ray Tracing in One Weekend, final scene (CC0)", sphere_counts=counts))


def make_rt_textures():
    """Stand-ins for book 2's earthmap.jpg and Perlin marble: a banded planet and a marble
    turbulence, both procedural, 512 x 256, sRGB."""
    w, h = 512, 256
    u, t = uv_grid(w, h)
    lat = (0.5 - t) * math.pi
    rng = np.random.default_rng(7)
    noise = np.zeros_like(u)
    for k in range(1, 7):        # sum of random sine waves (periodic in u)
        fx, fy = rng.integers(1, 6 * k), rng.uniform(1, 6 * k)
        ph = rng.uniform(0, 2 * math.pi, 2)
        noise += np.sin(2 * math.pi * fx * u + ph[0]) * np.sin(fy * lat * 2 + ph[1]) / k
    land = noise > 0.35
    ocean = np.stack([0.05 + 0.1 * (lat * 0 + 1), 0.15 + 0.1 * np.cos(lat), 0.45 + 0.1 * np.cos(lat)], -1)
    green = np.stack([0.25 + 0.2 * noise, 0.45 + 0.1 * noise, 0.15 + 0.0 * noise], -1)
    planet = np.where(land[..., None], green, ocean)
    ice = np.abs(lat) > 1.25
    planet[ice] = 0.9
    marble_t = np.sin(2 * math.pi * 6 * u + 6 * noise) * 0.5 + 0.5
    marble = np.repeat(marble_t[..., None], 3, -1) * 0.9 + 0.05
    return dict(planet=save_png_u8("rt_planet.png", to_u8(srgb_encode(planet)), "sRGB"),
                marble=save_png_u8("rt_marble.png", to_u8(srgb_encode(marble)), "sRGB"))


def textured(name, fname, **over):
    m, bsdf = principled(name, **over)
    n = load_tex_node(m, fname, "sRGB")
    link(m, n.outputs["Color"], bsdf.inputs["Base Color"], f"{fname} (sRGB) Color -> Base Color")
    return m


def build_rtnw_final():
    """Book 2's final scene in cm: 400 random-height green ground boxes, a ceiling area light, an
    orange sphere (static: no motion blur), glass and rough metal spheres, a glass sphere filled
    with a blue scattering medium, a textured planet and marble sphere, and a rotated cluster
    of 1000 small white spheres. Black world."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    S = 0.01
    rng = random.Random(2)
    green, _ = principled("GroundGreen", Base_Color=(0.48, 0.83, 0.53), **RT_LAM)
    faces = []
    for i in range(20):
        for j in range(20):
            x0, z0 = -1000 + i * 100.0, -1000 + j * 100.0
            y1 = 1 + 100 * rng.random()
            faces += [f[0] for f in box_quads((x0 * S, 0.0, z0 * S), ((x0 + 100) * S, y1 * S, (z0 + 100) * S))]
    add_mesh_object(sc, "GroundBoxes", faces, green)
    lamp, _ = principled("Lamp", emission_sampling="FRONT_BACK", Base_Color=(0, 0, 0),
                         Emission_Color=(1.0, 1.0, 1.0), Emission_Strength=7.0, **RT_LAM)
    q = [(123 * S, 554 * S, 147 * S), (423 * S, 554 * S, 147 * S), (423 * S, 554 * S, 412 * S),
         (123 * S, 554 * S, 412 * S)]
    add_mesh_object(sc, "Light", [oriented(q, (0, -1, 0))], lamp)
    orange, _ = principled("Orange", Base_Color=(0.7, 0.3, 0.1), **RT_LAM)
    add_bm(sc, "Orange", sphere_bm((400 * S, 400 * S, 200 * S), 50 * S, 64, 32), orange)
    glass, _ = principled("Glass", **RT_GLASS)
    add_bm(sc, "Glass", sphere_bm((260 * S, 150 * S, 45 * S), 50 * S, 64, 32), glass)
    rough, _ = principled("RoughMetal", **rt_metal((0.8, 0.8, 0.9), 1.0))
    add_bm(sc, "RoughMetal", sphere_bm((0, 150 * S, 145 * S), 50 * S, 64, 32), rough)
    # constant_medium(boundary, 0.2, (0.2, 0.4, 0.9)): extinction 0.2 per book unit, albedo the colour
    blue = volume_material("BlueMedium", color=(0.2, 0.4, 0.9), density=0.2 / S, surface=RT_GLASS)
    add_bm(sc, "BlueMedium", sphere_bm((360 * S, 150 * S, 145 * S), 70 * S, 64, 32), blue)
    tex = make_rt_textures()
    planet = textured("Planet", "rt_planet.png", **RT_LAM)
    add_bm(sc, "Planet", sphere_bm((400 * S, 200 * S, 400 * S), 100 * S, 64, 32, uvs=True), planet)
    marble = textured("Marble", "rt_marble.png", **RT_LAM)
    add_bm(sc, "Marble", sphere_bm((220 * S, 280 * S, 300 * S), 80 * S, 64, 32, uvs=True), marble)
    white, _ = principled("White", Base_Color=(0.73, 0.73, 0.73), **RT_LAM)
    rot = Matrix.Rotation(math.radians(15.0), 3, "Y")
    cluster = bmesh.new()
    for _ in range(1000):
        p = Vector([165 * rng.random() for _ in range(3)])
        c = rot @ p + Vector((-100, 270, 395))
        b = sphere_bm(tuple(c * S), 10 * S, 12, 6)
        tmp = bpy.data.meshes.new("tmp")
        b.to_mesh(tmp)
        b.free()
        cluster.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    add_bm(sc, "SphereCluster", cluster, white)
    add_camera(sc, (478 * S, 278 * S, -600 * S), (278 * S, 278 * S, 0), 40.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX) as in rtiow_cover; Principled Volume medium "
                                   "inside a glass sphere (helios_volume)",
                    extra=dict(source="Ray Tracing: The Next Week, final scene (CC0)", textures=tex,
                               omitted=["motion blur", "global fog sphere (r 5000, density 1e-4)",
                                        "earthmap.jpg and Perlin noise (generated PNGs instead)"]))


def build_rtrol_cornell():
    """Book 3's final Cornell box in cm: red, white and green walls, a 130 x 105 ceiling light
    facing down, a polished aluminium box (165 x 330 x 165, turned 15 degrees) and a glass
    sphere (r 90). Black world."""
    sc = new_empty_file()
    MAT_RECORDS.clear(); LIGHT_RECORDS.clear()
    S = 0.01
    red, _ = principled("Red", Base_Color=(0.65, 0.05, 0.05), **RT_LAM)
    white, _ = principled("White", Base_Color=(0.73, 0.73, 0.73), **RT_LAM)
    green, _ = principled("Green", Base_Color=(0.12, 0.45, 0.15), **RT_LAM)
    L = 555 * S
    add_mesh_object(sc, "Green", [oriented([(L, 0, 0), (L, L, 0), (L, L, L), (L, 0, L)], (-1, 0, 0))], green)
    add_mesh_object(sc, "Red", [oriented([(0, 0, 0), (0, L, 0), (0, L, L), (0, 0, L)], (1, 0, 0))], red)
    add_mesh_object(sc, "White", [
        oriented([(0, 0, 0), (L, 0, 0), (L, 0, L), (0, 0, L)], (0, 1, 0)),
        oriented([(0, L, 0), (L, L, 0), (L, L, L), (0, L, L)], (0, -1, 0)),
        oriented([(0, 0, L), (L, 0, L), (L, L, L), (0, L, L)], (0, 0, -1))], white)
    lamp, _ = principled("Lamp", emission_sampling="FRONT_BACK", Base_Color=(0, 0, 0),
                         Emission_Color=(1.0, 1.0, 1.0), Emission_Strength=15.0, **RT_LAM)
    y = 554 * S
    q = [(213 * S, y, 227 * S), (343 * S, y, 227 * S), (343 * S, y, 332 * S), (213 * S, y, 332 * S)]
    add_mesh_object(sc, "Light", [oriented(q, (0, -1, 0))], lamp)
    alu, _ = principled("Aluminium", **rt_metal((0.8, 0.85, 0.88), 0.0))
    rot = Matrix.Rotation(math.radians(15.0), 3, "Y")
    quads = []
    for f, _ in box_quads((0, 0, 0), (165 * S, 330 * S, 165 * S)):
        quads.append([tuple(rot @ Vector(p) + Vector((265 * S, 0, 295 * S))) for p in f])
    add_mesh_object(sc, "AluminiumBox", quads, alu)
    glass, _ = principled("Glass", **RT_GLASS)
    add_bm(sc, "GlassSphere", sphere_bm((190 * S, 90 * S, 190 * S), 90 * S, 96, 48), glass)
    add_camera(sc, (278 * S, 278 * S, -800 * S), (278 * S, 278 * S, 0), 40.0)
    black_world(sc)
    zero_terminator_offsets(sc)
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Principled BSDF (GGX) as in rtiow_cover",
                    extra=dict(source="Ray Tracing: The Rest of Your Life, final Cornell box (CC0)"))


def all_builders():
    return {"cornell": build_cornell, "hdri_spheres": build_hdri_spheres,
            "material_grid": build_material_grid, "textures": build_textures, "lights": build_lights,
            "dense": build_dense, "advanced": build_advanced, "sheen": build_sheen,
            "carpaint": build_carpaint, "subsurface": build_subsurface,
            "many_lights": build_many_lights, "volumes": build_volumes, "volume_grid": build_volume_grid,
            "production": build_production, "nodes_inputs": build_nodes_inputs,
            "rtiow_cover": build_rtiow_cover, "rtnw_final": build_rtnw_final,
            "rtrol_cornell": build_rtrol_cornell}


def main():
    no_render, scenes = parse_args()
    blend_only = "--blend-only" in sys.argv
    pass_refs = "--pass-refs" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    if pass_refs:
        assert HDRI_DST.exists(), "run once without --pass-refs first"
        builders = all_builders()
        for name in scenes:
            sc, _ = builders[name]()
            render_pass_reference(sc, name)
            print("@@PASSREF", name)
        return
    if blend_only:
        # Build and save only; inputs the scenes read (HDRI, textures) must already exist.
        assert HDRI_DST.exists(), "run once without --blend-only first"
        builders = all_builders()
        for name in scenes:
            cfg = SCENES[name]
            sc, _ = builders[name]()
            configure_cycles(sc, cfg["res"], cfg["samples"])
            sc.cycles.volume_bounces = cfg.get("volume_bounces", 0)
            save_blend(sc, name)
            print("@@BLEND", name, BLEND_DIR / f"{name}.blend")
        return
    # forest.exr is only rewritten when hdri_spheres itself is rebuilt (or the file is missing), so
    # building the newer HDRI scenes never touches the existing copy.
    need_hdri = any(s in HDRI_SCENES for s in scenes)
    hdri_info = convert_hdri() if ("hdri_spheres" in scenes or (need_hdri and not HDRI_DST.exists())) else None
    builders = all_builders()
    summary = {}
    for name in scenes:
        cfg = SCENES[name]
        sc, world = builders[name]()
        configure_cycles(sc, cfg["res"], cfg["samples"])
        sc.cycles.volume_bounces = cfg.get("volume_bounces", 0)
        save_blend(sc, name)
        glb = OUT / f"{name}.glb"
        newer = cfg.get("export_lights", False)
        meshes = None
        if cfg.get("attributes"):
            gltf, meshes = export_glb(sc, glb, lights=cfg.get("export_lights", False),
                                      tangents=cfg.get("export_tangents", False), attributes=True)
        else:
            gltf = export_glb(sc, glb, lights=cfg.get("export_lights", False),
                              tangents=cfg.get("export_tangents", False))
        persp = gltf["cameras"][0]["perspective"]
        jpath = OUT / f"{name}.json"
        prev = json.loads(jpath.read_text()) if jpath.exists() else {}
        meta = {
            "scene": name,
            "gltf": glb.name,
            "reference": f"{name}_cycles.exr",
            "resolution": list(cfg["res"]),
            "samples": cfg["samples"],
            "max_bounces": MAX_BOUNCES,
            "volume_bounces": cfg.get("volume_bounces", 0),
            "max_bounces_semantics": "Cycles: max_bounces = 0 means direct lighting only (camera hit + "
                                     "emission/NEE at first hit); N allows N indirect bounces after the "
                                     "first surface hit. Per-type limits: diffuse/glossy/transmission/"
                                     "transparent = 8, volume = 0. Russian roulette is used (unbiased).",
            "hdri": world["hdri"],
            "hdri_strength": world["world_strength"] if world["hdri"] else None,
            "hdri_mapping": ENV_MAPPING_NOTE if world["hdri"] else None,
            "world_color": world["world_color"],
            "world_strength": world["world_strength"],
            "camera": {"yfov": persp["yfov"], "aspectRatio": persp.get("aspectRatio"),
                       "znear": persp.get("znear"), "zfar": persp.get("zfar"),
                       "yfov_blender_angle_y": sc.camera.data.angle_y},
            "pixel_filter": {"type": "box", "width": 1.0},
            "seed": 0,
            "materials": world.get("materials_note",
                                   "Principled BSDF as pure Lambert (metallic 0, roughness 1, specular IOR level 0, "
                                   "diffuse roughness 0); emitters black base + two-sided emission"),
            "blender_version": bpy.app.version_string,
        }
        if newer:
            meta["materials"] = world["materials_note"]
            meta["camera"]["eye_gl"] = list(bl2gl(sc.camera.matrix_world.translation))
            meta["camera"]["forward_gl"] = list(bl2gl(sc.camera.matrix_world.to_3x3() @ Vector((0, 0, -1))))
            meta.update(world.get("extra", {}))
            meta.update(post_export_records(name, gltf, glb))
            meta["gltf_model_notes"] = GLTF_MODEL_NOTES
            meta["light_unit_conversion"] = LIGHT_CONVERSION_NOTE
        else:
            meta.update(world.get("extra", {}))
        # Node graphs of every material, the world and lights (tools/export_scene.py).
        meta["graphs"] = export_scene.export_graphs(sc, OUT, meshes)
        for k in ("render_time_s", "device", "mean_rgb", "cycles_settings"):
            if k in prev:
                meta[k] = prev[k]
        if no_render:
            print("@@SETTINGS", name, json.dumps(dump_settings(sc, newer)))
        else:
            dev = setup_device(sc)
            meta["cycles_settings"] = dump_settings(sc, newer)
            print("@@SETTINGS", name, json.dumps(meta["cycles_settings"]))
            out = OUT / f"{name}_cycles.exr"
            sc.render.filepath = str(out)
            t0 = time.time()
            try:
                bpy.ops.render.render(write_still=True)
            except Exception as e:  # noqa: BLE001
                print("GPU render failed, falling back to CPU:", e)
                dev = setup_device(sc, force_cpu=True) + " (Metal failed: %s)" % e
                t0 = time.time()
                bpy.ops.render.render(write_still=True)
            meta["render_time_s"] = round(time.time() - t0, 2)
            meta["device"] = dev
            _, problems = check_layout(out)
            if problems:
                raise RuntimeError(f"{out}: unexpected EXR layout {problems}")
            meta["mean_rgb"] = mean_rgb(out)
        jpath.write_text(json.dumps(meta, indent=2) + "\n")
        summary[name] = meta
        print("@@SCENE", name, json.dumps({k: meta.get(k) for k in
                                           ("camera", "render_time_s", "device", "mean_rgb")}))
    if hdri_info:
        summary["hdri_conversion"] = hdri_info
    return summary


if __name__ == "__main__":
    main()
