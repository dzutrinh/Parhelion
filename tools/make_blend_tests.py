"""Cycles references for test scenes that exist only as .blend files: what the glTF path
cannot carry (panoramic cameras) and Blender light settings checked through the .blend
wrapper (a light with Multiple Importance off).

Run (headless, Blender 5.3):
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python-exit-code 1 --python tools/make_blend_tests.py -- [scene ...]

For each scene this builds it, saves tests/scenes/blend/<name>.blend with every Cycles
setting of the reference (tools/make_reference_scenes.py configure_cycles), and renders
<name>_cycles.exr and the half-size <name>_cycles_half.exr the tests compare with
(cmake/blend_test.cmake, as tools/make_test_references.py). Without names: every scene.

Scenes (docs/PLAN.md 3.14):
  pano_*        one per panoramic projection, Cycles' camera_sample_panorama: a tiled floor
                and coloured spheres in every direction, the camera pitched, rolled and
                turned so a wrong axis shows. pano_cubeface and pano_cylindrical colour two
                spheres by Window and Camera texture coordinates.
  pano_dof      a narrow equirectangular view with depth of field: 6 blades, rotated, ratio 2
                (anamorphic), bright spheres behind the focus for the bokeh shapes.
  pano_clip     the clip planes of a panorama: spheres around the camera.
  ortho*        orthographic cameras from outside the spheres, rolled: Orthographic Scale with
                the sensor fit (Auto landscape, Horizontal portrait), the clip planes, Window
                coordinates on a sphere and the world (ortho); depth of field with 5 blades and
                ratio 1.6 (ortho_dof).
  clip_persp    a perspective camera's clip planes, from the same place.
  terminator    the shadow terminator geometry offset: coarse smooth spheres at offsets 0.1
                (Cycles' default), 0 and 1 under a low sun.
  film_world    Film > Exposure 1.6 and a world hidden from the camera (ray visibility).
  simplify      camera cull, texture limit, shading terminator offset (Simplify on).
  film_alpha    Film > Transparent: Transparent Glass, a Holdout shader, an object holdout.
  ray_visibility  ray visibility by ray type on objects, lights and the world.
  light_nomis   area lights with Multiple Importance off (one with Cast Shadow off too) among
                small point lights: their light samples must take the whole weight.
  cam_shift*    lens shift with the sensor fit (perspective Auto, orthographic Vertical) and
                non-square pixels (cam_pixel_aspect), Window coordinates on a sphere and the
                world.
  dof_bone      depth of field focused on a bone's head.
  stereo_*      stereo 3D: off-axis and toe-in eyes around the centre, spherical stereo for a
                perspective camera and for a panorama with the pole merge.
  multiview     multi-view: each view renders the camera with its suffix.
  motion*       camera motion blur: the camera moves, turns and zooms over the shutter; with a
                rolling shutter, Motion Position Start and a shaped shutter curve.
  motion_object object motion blur: a rotating cube, a ball on a curved path (more motion
                steps), a scaling cylinder, a moving emitter, a moving collection instance and
                an object with motion blur off.
  motion_deform deformation motion blur: a Wave grid, shape-keyed spheres (one with deformation
                off), a bending and moving cylinder (more motion steps), a stretching emitter.
  motion_curves deformation motion blur on Curves objects: swaying strands, strands growing in
                radius (Geometry Nodes driven by the frame), and swaying strands with deformation off.
  motion_points point clouds under object motion blur: sliding, spinning and still clouds.
  motion_points_deform point clouds under deformation motion blur (Geometry Nodes on the frame):
                sliding points, points growing in radius, sliding points with Deformation off.
  vector_displacement  Vector Displacement node: tangent, object and world space.
  displacement  true displacement: Displacement Only (diced and plain meshes), and Both.
  subdivision_adaptive  Cycles' adaptive subdivision: Catmull-Clark with UVs and creases, Simple.
  points        point clouds as spheres: Point Info, scattered points with random radii and a
                stored attribute, glass points.
  generated_orco Generated coordinates from the undeformed mesh: a bent cube, a shape-keyed
                sphere, a waved and subdivided grid with Add Rest Position, an undeformed sphere.
  motion_particle_hair  deformation motion blur on particle hair: hair riding a Wave modifier,
                curled children with an animated kink amplitude, and wave hair with deformation off.
  eevee_nodes   EEVEE-only nodes (Shader to RGB, Specular) dropped with their links, as Cycles.
  image_sources Image Textures of generated images (UV grid, float colour grid, blank) and of a
                missing file and no image (Cycles' missing-image magenta).
  node_inlining what Blender inlines before Cycles syncs a tree: Integer and Boolean Math, Get
                Vector Component, a Switch on a varying condition (Mix nodes), constant Switch,
                Index Switch on a varying index, Menu Switch, Enable Output, a repeat zone,
                a closure, bundles, a group with integer and boolean sockets, a Warning.
  world_volume  the world's Volume output: constant Principled Volume; world_volume_graph:
                Volume Scatter + Absorption.
  emission_sampling material Emission Sampling: every mode, a mirrored one-sided panel.
  light_linking  receiver sets: Include, Exclude, an emissive mesh's; glossy floor.
  shadow_linking blocker sets: an area light, a sun and an emissive ball, each ignoring some blockers.
  fast_gi       Fast GI Replace (AO bounces, world AO Factor and Distance, an object's own);
                fast_gi_add: method Add.
  world_override a view layer's World Override; environment_off: its Environment filter off.
  camera_motion_steps the camera's Motion Steps (nine transforms); camera_motion_off: its
                Motion Blur off while objects blur.
  velocity_blur motion blur from "velocity" attributes on a mesh and Curves.
  curve_attributes Curves attributes: per point, per curve, a curve 2D vector as the UV map.
  particle_hair_attributes particle hair's UV maps, colour and Generated from its emitter.
  shadow_nodes  shadow rays evaluate graphs without the tracing nodes (Cycles'
                KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW): casters made transparent by AO and
                Raycast outputs, which shadow rays read as no occlusion and no hit.
  mnee          shadow caustics (CA5): MNEE through a smooth and a rough glass sphere onto a floor
  passes_motion Vector (motion blur off), Shadow Catcher and Render Time passes
  passes        render passes (CA3): light, colour and data passes, AOVs, Cryptomatte and light
                groups, against a multilayer EXR of Cycles' passes.
  mesh_attribute_domains edge float and boolean, quaternion, 2D integer attributes.
  tangent_uvmaps Normal Map and Tangent on a UV map other than the render one.
  smoke_domain  a baked smoke domain's density, flame and temperature grids.
  image_colorspaces images in wide-gamut, gamma and log colour spaces (byte and float).
  image_tiles   UDIM tiles (one missing), a cyclic image sequence and a movie
                (tests/scenes/images).
  texture_mapping the texture nodes' Texture Mapping panel: every type, axis remaps,
                procedural and image textures.
  instancer_info From Instancer coordinates, Particle Info and Volume Info: particle-
                instanced balls, a collection instance and a volume object.
  dispersion    Principled dispersion: glass spheres (constant, weak, linked and rough)
                over an emissive checker.
  shadow_catcher shadow catcher floor and box under coloured objects; _alpha with Film >
                Transparent (shadows in the alpha).
  volume_objects volume objects as object geometry: transform, Object Info, Object coordinates,
                pass index, camera visibility.
  material_settings Cycles' material settings: Transparent Shadows off on alpha and Transparent
                BSDF quads, Bump Map Correction off on bumped spheres, Linear and Cubic Volume
                Interpolation on a VDB density grid, Distance and Equiangular Volume Sampling.
  attribute_types Attribute nodes of type Object (custom properties, RNA paths, mesh data,
                missing), Instancer (collection instances, Geometry Nodes instance attributes)
                and View Layer (view layer, scene and world properties).
  hair_huang    Principled Hair's Huang model: elliptical curly strands (curve normals), thick
                near-field strands, lobe weights and particle hair; as 3D curves and as ribbons
                (hair_huang_ribbons).
  particle_hair two Hair particle systems on a sphere (interpolated curled children with a
                radius shape and closed tips in Principled Hair; parents coloured by Curves Info
                Random), as ribbons and as 3D curves (particle_hair_thick).

Multi-view scenes write one image per view: <name>_cycles_<view>.exr and
<name>_cycles_half_<view>.exr.
"""

import importlib.util
import math
from math import radians as math_radians
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent / "tests" / "scenes"

spec = importlib.util.spec_from_file_location("mrs", Path(__file__).resolve().parent / "make_reference_scenes.py")
mrs = importlib.util.module_from_spec(spec)
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
sys.argv = [sys.argv[0]]  # make_reference_scenes.py parses its own arguments at import
spec.loader.exec_module(mrs)

SAMPLES = 2048
BOUNCES = 2


def material(name, color, emit=0.0, texco=None):
    """Diffuse (the floor: a checker), an emitter, or an emission coloured by a texture
    coordinate (Window as is; Camera folded into 0..1 so every axis shows)."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if texco is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        e = nt.nodes.new("ShaderNodeEmission")
        if texco == "Camera":
            s = nt.nodes.new("ShaderNodeVectorMath")
            s.operation = "SCALE"
            s.inputs["Scale"].default_value = 0.37
            f = nt.nodes.new("ShaderNodeVectorMath")
            f.operation = "FRACTION"
            nt.links.new(tc.outputs["Camera"], s.inputs[0])
            nt.links.new(s.outputs[0], f.inputs[0])
            nt.links.new(f.outputs[0], e.inputs["Color"])
        else:
            nt.links.new(tc.outputs[texco], e.inputs["Color"])
        nt.links.new(e.outputs[0], out.inputs["Surface"])
        return m
    if emit > 0.0:
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*color, 1.0)
        e.inputs["Strength"].default_value = emit
        nt.links.new(e.outputs[0], out.inputs["Surface"])
        return m
    b = nt.nodes.new("ShaderNodeBsdfDiffuse")
    b.inputs["Color"].default_value = (*color, 1.0)
    if name == "Floor":
        ch = nt.nodes.new("ShaderNodeTexChecker")
        ch.inputs["Scale"].default_value = 24.0
        ch.inputs["Color1"].default_value = (0.8, 0.8, 0.8, 1.0)
        ch.inputs["Color2"].default_value = (0.1, 0.1, 0.1, 1.0)
        nt.links.new(ch.outputs["Color"], b.inputs["Color"])
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m


def sphere(name, loc, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc, segments=48, ring_count=24)
    ob = bpy.context.object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def world(sc, color):
    sc.world = bpy.data.worlds.new("World")
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*color, 1.0)


def finish(sc, res, samples=SAMPLES):
    mrs.configure_cycles(sc, res, samples)
    c = sc.cycles
    c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = BOUNCES
    c.use_light_tree = False
    sc.view_settings.view_transform = "Standard"
    return sc


SPHERES = [((4, 0, 0), (0.9, 0.1, 0.1)), ((-4, 0, 0), (0.1, 0.8, 0.8)), ((0, 4, 0), (0.1, 0.8, 0.1)),
           ((0, -4, 0), (0.8, 0.1, 0.8)), ((0, 0, 4), (0.9, 0.8, 0.1)), ((2.5, 2.5, 1.5), (0.2, 0.3, 0.9)),
           ((-2.5, 2.5, -0.5), (0.9, 0.5, 0.1)), ((2.5, -2.5, 0.5), (0.6, 0.6, 0.6)),
           ((-2, -3, 2.5), (0.5, 0.9, 0.3)), ((1, 6, -0.8), (0.9, 0.9, 0.9))]


def world_window(sc):
    """A world coloured by its Window coordinates, folded into 0..1: an orthographic camera's
    rays take their origin's, other rays their direction's as a point (Cycles' quirk)."""
    sc.world = bpy.data.worlds.new("World")
    nt = sc.world.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    f = nt.nodes.new("ShaderNodeVectorMath")
    f.operation = "FRACTION"
    s = nt.nodes.new("ShaderNodeVectorMath")
    s.operation = "MULTIPLY_ADD"
    s.inputs[1].default_value = (0.4, 0.4, 0.4)
    s.inputs[2].default_value = (0.05, 0.05, 0.1)
    nt.links.new(tc.outputs["Window"], f.inputs[0])
    nt.links.new(f.outputs[0], s.inputs[0])
    nt.links.new(s.outputs[0], nt.nodes["Background"].inputs["Color"])


def spheres(sc, texco=False, window_world=False):
    """The floor, coloured spheres all around the origin, a sun; with texco two spheres coloured
    by Window and Camera coordinates."""
    bpy.ops.mesh.primitive_plane_add(size=24, location=(0, 0, -1.5))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))
    for i, (p, col) in enumerate(SPHERES):
        if texco and i in (2, 6):
            m = material(f"Sphere{i}", col, texco="Window" if i == 2 else "Camera")
        else:
            m = material(f"Sphere{i}", col, emit=2.0 if i == 9 else 0.0)
        sphere(f"Sphere{i}", p, 0.9 if i < 5 else 0.6, m)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), math.radians(10), math.radians(30)))
    bpy.context.object.data.energy = 3.0
    if window_world:
        world_window(sc)
    else:
        world(sc, (0.05, 0.08, 0.15))


def build_pano(kind, res, texco=False, clip=None, **settings):
    sc = mrs.new_empty_file()
    spheres(sc, texco)
    bpy.ops.object.camera_add(location=(0.2, -0.3, 0.1), rotation=(math.radians(80), math.radians(7), math.radians(30)))
    cam = bpy.context.object
    sc.camera = cam
    cd = cam.data
    cd.type = "PANO"
    cd.panorama_type = kind
    for k, v in settings.items():
        setattr(cd, k, v)
    if clip:
        cd.clip_start, cd.clip_end = clip
    return finish(sc, res)


def outside_camera(sc, kind, clip):
    """A camera outside the spheres, looking down at them, rolled 10 degrees. clip: the near
    plane cuts the nearest two spheres open, the far one the back of the floor."""
    from mathutils import Quaternion, Vector
    bpy.ops.object.camera_add(location=(7, -10, 8))
    cam = bpy.context.object
    q = (Vector((0, 0, 0.5)) - cam.location).to_track_quat("-Z", "Y")
    cam.rotation_euler = (q @ Quaternion((0, 0, 1), math.radians(10))).to_euler()
    sc.camera = cam
    cd = cam.data
    cd.type = kind
    cd.clip_start, cd.clip_end = clip
    return cd


def build_ortho(res, scale, fit="AUTO", texco=False, dof=False, clip=(11.5, 19.0)):
    """Cycles' camera_sample_orthographic: Orthographic Scale across the fitted side, rays from
    the near-clip plane; with texco Window coordinates on a sphere and the world."""
    sc = mrs.new_empty_file()
    spheres(sc, texco, window_world=texco)
    cd = outside_camera(sc, "ORTHO", clip)
    cd.ortho_scale = scale
    cd.sensor_fit = fit
    if dof:
        # Cycles: an orthographic aperture's radius is 1 / (2 f-stop) scene units.
        d = cd.dof
        d.use_dof = True
        d.focus_distance = 14.0
        d.aperture_fstop = 1.0
        d.aperture_blades = 5
        d.aperture_rotation = math.radians(15)
        d.aperture_ratio = 1.6
        return finish(sc, res, 8192)
    return finish(sc, res)


def build_clip_persp():
    """A perspective camera's near and far clip planes (Cycles' camera_sample_perspective)."""
    sc = mrs.new_empty_file()
    spheres(sc)
    outside_camera(sc, "PERSP", (11.5, 19.0)).lens = 30.0
    return finish(sc, (320, 200))


def build_pano_dof():
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 10, -1.5))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))
    sphere("Near", (0.6, 4.0, -0.6), 0.5, material("Near", (0.8, 0.2, 0.1)))
    lamp = material("Bokeh", (1.0, 0.85, 0.6), emit=4.0)
    for i, (x, z) in enumerate(((-6, 3), (0, 0), (6, -3), (-3, -2), (3, 2.5))):
        sphere(f"Bokeh{i}", (x, 20, z), 0.5, lamp)
    world(sc, (0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0, 0, 0), rotation=(math.radians(90), 0, 0))
    cam = bpy.context.object
    sc.camera = cam
    cd = cam.data
    cd.type = "PANO"
    cd.panorama_type = "EQUIRECTANGULAR"
    cd.longitude_min, cd.longitude_max = math.radians(-30), math.radians(30)
    cd.latitude_min, cd.latitude_max = math.radians(-20), math.radians(20)
    d = cd.dof
    d.use_dof = True
    d.focus_distance = 4.0
    d.aperture_fstop = 0.1
    d.aperture_blades = 6
    d.aperture_rotation = math.radians(20)
    d.aperture_ratio = 2.0
    return finish(sc, (360, 240), 8192)  # defocus noise: 2048 samples left 1.2% block noise


def build_light_nomis():
    """A box room lit only by area lights with Multiple Importance off (one aimed at the ceiling,
    one with Cast Shadow off through a blocker) and four small point lights, so each light's pick
    probability is small: an MIS weight on their light samples would lose most of their light."""
    sc = mrs.new_empty_file()
    grey = material("Grey", (0.7, 0.7, 0.7))
    for name, loc, rot, size in (("Floor", (0, 0, 0), (0, 0, 0), 8), ("Ceiling", (0, 0, 3), (math.pi, 0, 0), 8),
                                 ("Back", (0, 3, 1.5), (math.radians(90), 0, 0), 8),
                                 ("Left", (-3, 0, 1.5), (0, math.radians(90), 0), 8)):
        bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot)
        bpy.context.object.name = name
        bpy.context.object.data.materials.append(grey)
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.8, 1.0, 0.8))
    bpy.context.object.name = "Blocker"
    bpy.context.object.data.materials.append(material("Red", (0.7, 0.1, 0.08)))
    sphere("Ball", (-1.0, 0.5, 0.5), 0.5, grey)

    def area(name, loc, rot, sx, sy, power, shadow=True):
        bpy.ops.object.light_add(type="AREA", location=loc, rotation=rot)
        L = bpy.context.object.data
        bpy.context.object.name = name
        L.shape, L.size, L.size_y, L.energy = "RECTANGLE", sx, sy, power
        L.cycles.use_multiple_importance_sampling = False
        L.use_shadow = shadow
        return L
    area("Uplight", (0.0, 2.2, 2.4), (math.pi, 0, 0), 3.0, 0.5, 400.0)
    area("NoShadow", (0.8, 1.0, 2.0), (0, 0, 0), 0.6, 0.6, 150.0, shadow=False)
    for i, p in enumerate(((-2, -1, 2.5), (2, -1, 2.5), (-2, 2, 0.5), (2, 2, 2.5))):
        bpy.ops.object.light_add(type="POINT", location=p)
        bpy.context.object.data.energy = 10.0
        bpy.context.object.data.shadow_soft_size = 0.05
    world(sc, (0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(1.8, -4.5, 1.6), rotation=(math.radians(82), 0, math.radians(22)))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 22.0
    return finish(sc, (400, 300), 8192)  # light samples only: 2048 samples left 0.7% block noise


def build_ca1_lights():
    """Cycles coverage batch CA1 (docs/PLAN.md 3.15): a spot light whose object is scaled
    non-uniformly (Z 2.5, so a narrower cone) and a point light with Temperature on. (The
    world's Max Bounces and Cast Shadow follow Cycles' rules, but the image they give depends
    on how the world is sampled: CA5, world sampling.)"""
    sc = mrs.new_empty_file()
    grey = material("Grey", (0.7, 0.7, 0.7))
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    bpy.context.object.data.materials.append(grey)
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 4, 3), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(grey)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.6, 1.0, 0.5))
    bpy.context.object.data.materials.append(material("Red", (0.7, 0.1, 0.08)))
    sphere("Ball", (1.4, 0.6, 0.6), 0.6, grey)
    bpy.ops.object.light_add(type="SPOT", location=(0.0, 0.5, 4.0))
    spot = bpy.context.object
    spot.scale = (1.0, 1.0, 2.5)
    spot.data.energy, spot.data.spot_size, spot.data.spot_blend = 800.0, math.radians(70), 0.3
    spot.data.shadow_soft_size = 0.1
    bpy.ops.object.light_add(type="POINT", location=(-2.5, -0.5, 1.5))
    pt = bpy.context.object.data
    pt.energy, pt.shadow_soft_size = 200.0, 0.1
    pt.use_temperature, pt.temperature = True, 2700.0
    world(sc, (0.05, 0.08, 0.15))
    bpy.ops.object.camera_add(location=(0.0, -6.5, 2.6), rotation=(math.radians(75), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 26.0
    return finish(sc, (400, 300), 4096)


def build_terminator():
    """Cycles' shadow terminator geometry offset (kernel/light/sample.h shadow_ray_offset):
    coarse smooth-shaded spheres under a low sun, the left at the default offset (0.1), the
    middle at 0 (the faceted shadow terminator), the right at 1 (offset on every lit ray)."""
    sc = mrs.new_empty_file()
    grey = material("Grey", (0.7, 0.7, 0.7))
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(grey)
    for x, off in ((-2.3, 0.1), (0.0, 0.0), (2.3, 1.0)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=5, radius=1.0, location=(x, 0, 0))
        ob = bpy.context.object
        bpy.ops.object.shade_smooth()
        ob.shadow_terminator_geometry_offset = off
        ob.data.materials.append(grey)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(62), math.radians(-25), math.radians(20)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.02, 0.025, 0.03))
    bpy.ops.object.camera_add(location=(0, -7.5, 1.2), rotation=(math.radians(84), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (400, 200), 1024)


def build_simplify():
    """Simplify's culling and texture limit, and the shading terminator offset: a red wall
    behind the camera with Camera Cull on (Cycles leaves it out, so the mirror sphere does not
    show it), a floor with a 512-pixel one-pixel checker under a 128-pixel Texture Limit (box
    filtered to grey), and a coarse smooth sphere with Shadow Terminator Shading Offset 0.5."""
    import numpy as np
    sc = mrs.new_empty_file()
    img = bpy.data.images.new("Checker512", 512, 512)
    yy, xx = np.mgrid[0:512, 0:512]
    on = ((xx + yy) & 1).astype(np.float32)
    px = np.stack([on, on, on, np.ones_like(on)], -1)
    img.pixels.foreach_set(px.ravel())
    img.pack()
    floor = bpy.data.materials.new("CheckerFloor")
    nt = floor.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image, tex.interpolation = img, "Closest"
    # x^2: the checker averages 0.5, the box-filtered (limited) image 0.5^2.
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation, pw.inputs[1].default_value = "POWER", 2.0
    nt.links.new(tex.outputs["Color"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], bsdf.inputs["Base Color"])
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(floor)
    mirror = bpy.data.materials.new("Mirror")
    b = mirror.node_tree.nodes["Principled BSDF"]
    b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = 1.0, 0.2
    sphere("Mirror", (1.3, 0, 0), 0.9, mirror)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=5, radius=0.9, location=(-1.3, 0, 0))
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.shadow_terminator_shading_offset = 0.5
    ob.data.materials.append(material("Grey", (0.7, 0.7, 0.7)))
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, -9.0, 1.0), rotation=(math.radians(90), 0, 0))
    wall = bpy.context.object
    wall.data.materials.append(material("Red", (0.9, 0.05, 0.05)))
    wall.cycles.use_camera_cull = True
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(62), math.radians(-25), math.radians(20)))
    bpy.context.object.data.energy = 3.0
    bpy.context.object.data.angle = math.radians(5.0)   # few caustic fireflies via the mirror
    world(sc, (0.15, 0.17, 0.2))
    bpy.ops.object.camera_add(location=(0, -6.0, 1.0), rotation=(math.radians(82), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 4096)   # (turns Simplify off); 4096: the rough mirror's sun highlight
    sc.render.use_simplify = True
    sc.cycles.use_camera_cull = True
    sc.cycles.texture_limit_render = "128"
    sc.cycles.caustics_reflective = False   # no sun caustics from the mirror onto the floor (noise)
    return sc


def build_film_alpha():
    """Film > Transparent (Cycles' transparent background, written as alpha): a smooth glass
    sphere with Transparent Glass (the world behind it stays transparent), a rough glass one
    (above the threshold: opaque), a plane whose material mixes a Holdout shader in at 0.6, and
    a holdout object in front of a red sphere."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Grey", (0.7, 0.7, 0.7)))
    for name, x, rough in (("Smooth", -2.0, 0.02), ("Rough", -0.2, 0.2)):
        g = bpy.data.materials.new(name)
        nt = g.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        gl = nt.nodes.new("ShaderNodeBsdfGlass")
        gl.inputs["Roughness"].default_value = rough
        nt.links.new(gl.outputs[0], out.inputs["Surface"])
        sphere(name, (x, 0, 0), 0.8, g)
    h = bpy.data.materials.new("HalfHoldout")
    nt = h.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.6
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.1, 0.5, 0.9, 1.0)
    nt.links.new(d.outputs[0], mix.inputs[1])
    nt.links.new(nt.nodes.new("ShaderNodeHoldout").outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=1.4, location=(1.6, 0, 0.9), rotation=(math.radians(80), 0, 0))
    bpy.context.object.data.materials.append(h)
    sphere("Red", (2.0, 1.5, -0.3), 0.7, material("Red", (0.8, 0.1, 0.1)))
    held = sphere("Held", (1.5, -0.5, -0.5), 0.45, material("Green", (0.1, 0.8, 0.1)))
    held.is_holdout = True
    world(sc, (0.8, 0.85, 0.9))   # world light only: a sun through the glass is noisy
    bpy.ops.object.camera_add(location=(0, -6.0, 1.0), rotation=(math.radians(82), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 4096)
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False   # sun caustics: noise
    sc.render.film_transparent = True
    sc.cycles.film_transparent_glass = True
    sc.render.image_settings.color_mode = "RGBA"
    return sc


def _bsdf_material(name, kind, color, **inputs):
    """A material of one BSDF node (ShaderNodeBsdf<kind>) with the given inputs."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdf" + kind)
    b.inputs["Color"].default_value = (*color, 1.0)
    for k, v in inputs.items():
        b.inputs[k].default_value = v
    nt.links.new(b.outputs[0], out.inputs["Surface"])
    return m


def build_ray_visibility():
    """Ray visibility by ray type (Cycles' PATH_RAY_VISIBILITY_* on objects, SHADER_EXCLUDE_*
    on lights and the world): a red wall hidden from diffuse rays (no red bounce light), a
    green cube hidden from glossy rays (not in the mirror), a blue cube hidden from
    transmission (not through the glass), an emissive panel hidden from diffuse rays (no
    light on the floor), an area light hidden from glossy rays (no highlight), a point light
    hidden from diffuse rays (highlights only), and a world hidden from transmission."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(_bsdf_material("Floor", "Diffuse", (0.6, 0.6, 0.6)))
    sphere("Mirror", (-1.6, 0, 0), 0.8, _bsdf_material("Mirror", "Glossy", (0.9, 0.9, 0.9), Roughness=0.1))
    sphere("Glass", (0.4, 0, 0), 0.8, _bsdf_material("Glass", "Glass", (1.0, 1.0, 1.0), Roughness=0.0))

    def cube(name, loc, size, color, **off):
        bpy.ops.mesh.primitive_cube_add(size=size, location=loc)
        ob = bpy.context.object
        ob.name = name
        ob.data.materials.append(_bsdf_material(name, "Diffuse", color))
        for k in off:
            setattr(ob, "visible_" + k, False)
        return ob
    cube("Green", (-2.4, -1.9, -0.55), 0.9, (0.1, 0.7, 0.1), glossy=True)
    cube("Blue", (0.4, 1.9, 0.0), 1.0, (0.1, 0.2, 0.8), transmission=True)
    bpy.ops.mesh.primitive_plane_add(size=2.5, location=(2.6, 0.6, 0.2), rotation=(0, math.radians(90), 0))
    wall = bpy.context.object
    wall.data.materials.append(_bsdf_material("Red", "Diffuse", (0.8, 0.05, 0.05)))
    wall.visible_diffuse = False
    bpy.ops.mesh.primitive_plane_add(size=0.7, location=(1.6, -1.4, -0.6), rotation=(math.radians(60), 0, 0))
    panel = bpy.context.object
    panel.data.materials.append(material("Panel", (1.0, 0.5, 0.1), emit=6.0))
    panel.visible_diffuse = False
    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, 3.0))
    area = bpy.context.object
    area.data.energy = 250.0
    area.data.size = 2.0
    area.visible_glossy = False
    bpy.ops.object.light_add(type="POINT", location=(-2.5, -2.5, 2.0))
    pt = bpy.context.object
    pt.data.energy = 300.0
    pt.data.shadow_soft_size = 0.3
    pt.visible_diffuse = False
    world(sc, (0.3, 0.35, 0.4))
    sc.world.cycles_visibility.transmission = False
    bpy.ops.object.camera_add(location=(0, -7.0, 1.6), rotation=(math.radians(80), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 2048)
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False   # caustics: noise
    return sc


def build_motion_object():
    """Cycles' object motion blur (shutter 1 frame around frame 1, camera still): a cube
    spinning (rotation keys), a sphere on a curved path with Motion Steps 2 (five transforms),
    a cylinder growing (scale), a moving emissive panel lighting the floor (light samples at
    the ray's time), a moving collection instance (the instancer's motion), and a moving
    sphere with Motion Blur off (sharp, at the frame)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))

    def keys(ob, path, values, frames=(0, 2), linear=True):
        for f, v in zip(frames, values):
            setattr(ob, path, v)
            ob.keyframe_insert(path, frame=f)
        if linear:
            for fc in ob.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-2.2, 0.6, -0.4))
    cube = bpy.context.object
    cube.data.materials.append(_bsdf_material("Red", "Diffuse", (0.8, 0.1, 0.1)))
    keys(cube, "rotation_euler", [(0, 0, 0), (0, 0, math.radians(90))])
    ball = sphere("Ball", (0, 0, 0), 0.5, _bsdf_material("Blue", "Diffuse", (0.1, 0.2, 0.8)))
    keys(ball, "location", [(-0.9, -1.2, -0.5), (0.0, -0.4, -0.5), (0.9, -1.2, -0.5)], frames=(0, 1, 2), linear=False)
    ball.cycles.motion_steps = 2
    bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=1.2, location=(2.2, 0.8, -0.4))
    cyl = bpy.context.object
    cyl.data.materials.append(_bsdf_material("Yellow", "Diffuse", (0.8, 0.7, 0.1)))
    keys(cyl, "scale", [(0.5, 0.5, 0.5), (1.5, 1.5, 1.5)])
    bpy.ops.mesh.primitive_plane_add(size=0.8, location=(0, 1.8, 0.2))
    panel = bpy.context.object
    panel.data.materials.append(material("Panel", (1.0, 0.6, 0.2), emit=12.0))
    keys(panel, "location", [(-1.5, 1.8, 0.2), (1.5, 1.8, 0.2)])
    # A collection instance moved by its instancer.
    col = bpy.data.collections.new("Cones")
    bpy.ops.mesh.primitive_cone_add(radius1=0.35, depth=0.8, location=(0, 0, 0))
    cone = bpy.context.object
    cone.data.materials.append(_bsdf_material("Green", "Diffuse", (0.1, 0.7, 0.2)))
    for c in list(cone.users_collection):
        c.objects.unlink(cone)
    col.objects.link(cone)
    inst = bpy.data.objects.new("ConeInstance", None)
    inst.instance_type = "COLLECTION"
    inst.instance_collection = col
    sc.collection.objects.link(inst)
    keys(inst, "location", [(1.4, -2.2, -0.6), (1.4, -0.6, -0.6)])
    still = sphere("NoBlur", (0, 0, 0), 0.35, _bsdf_material("White", "Diffuse", (0.8, 0.8, 0.8)))
    keys(still, "location", [(-2.4, -1.6, -0.65), (-1.0, -1.6, -0.65)])
    still.cycles.use_motion_blur = False
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(30), math.radians(20), 0))
    bpy.context.object.data.energy = 2.5
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -7.5, 4.0), rotation=(math.radians(62), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    sc.frame_set(1)
    finish(sc, (320, 200), 2048)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_motion_points():
    """Point clouds under object motion blur (Cycles' motion BVH and __intersection__point;
    shutter 1 frame around frame 1, camera still): a sphere's vertices as points sliding
    sideways, a disc of points spinning, and a still cloud beside them."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def keys(ob, path, values, frames=(0, 2)):
        for f, v in zip(frames, values):
            setattr(ob, path, v)
            ob.keyframe_insert(path, frame=f)
        for fc in ob.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    def points(ob, radius, color):
        m = bpy.data.materials.new(f"Points{ob.name}")
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = 0.4
        ng = bpy.data.node_groups.new(f"ToPoints{ob.name}", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n, ln = ng.nodes, ng.links
        gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        mp = n.new("GeometryNodeMeshToPoints")
        mp.inputs["Radius"].default_value = radius
        sm = n.new("GeometryNodeSetMaterial")
        sm.inputs["Material"].default_value = m
        ln.new(gi.outputs[0], mp.inputs["Mesh"])
        ln.new(mp.outputs[0], sm.inputs["Geometry"])
        ln.new(sm.outputs[0], go.inputs[0])
        ob.modifiers.new("GN", "NODES").node_group = ng

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.6, location=(0, 0, -0.3))
    slide = bpy.context.object
    points(slide, 0.08, (0.85, 0.2, 0.1))
    keys(slide, "location", [(-2.4, -0.3, -0.3), (-0.6, -0.3, -0.3)])
    bpy.ops.mesh.primitive_circle_add(vertices=24, radius=0.8, fill_type="NGON", location=(1.6, 0.4, -0.1),
                                      rotation=(math.radians(90), 0, 0))
    disc = bpy.context.object
    points(disc, 0.1, (0.1, 0.35, 0.9))
    keys(disc, "rotation_euler", [(math.radians(90), 0, 0), (math.radians(90), math.radians(60), 0)])
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.45, location=(0.3, 1.6, -0.45))
    points(bpy.context.object, 0.1, (0.2, 0.75, 0.25))
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(30), math.radians(20), 0))
    bpy.context.object.data.energy = 2.5
    bpy.context.object.data.angle = math.radians(10)
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -7.5, 4.0), rotation=(math.radians(62), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    sc.frame_set(1)
    finish(sc, (320, 200), 1024)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_motion_points_deform():
    """Point clouds under deformation motion blur (Cycles' export_pointcloud_motion, motion
    bounding boxes and motion_point; shutter 1 frame around frame 1, camera still), Geometry
    Nodes driven by the frame: a grid of points sliding sideways, a ring of points growing in
    radius, and the sliding grid with Deformation off (sharp)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def cloud(ob, color, slide, grow, deform=True):
        m = bpy.data.materials.new(f"Points{ob.name}")
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = 0.4
        ng = bpy.data.node_groups.new(f"Deform{ob.name}", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n, ln = ng.nodes, ng.links
        gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        frame = n.new("GeometryNodeInputSceneTime").outputs["Frame"]
        mp = n.new("GeometryNodeMeshToPoints")
        mp.inputs["Radius"].default_value = 0.07
        ln.new(gi.outputs[0], mp.inputs["Mesh"])
        geo = mp.outputs[0]
        if slide:
            mul = n.new("ShaderNodeVectorMath")
            mul.operation = "SCALE"
            mul.inputs[0].default_value = (0.9, 0.0, 0.0)
            ln.new(frame, mul.inputs["Scale"])
            sp = n.new("GeometryNodeSetPosition")
            ln.new(geo, sp.inputs["Geometry"])
            ln.new(mul.outputs[0], sp.inputs["Offset"])
            geo = sp.outputs[0]
        if grow:
            r = n.new("ShaderNodeMath")
            r.operation = "MULTIPLY_ADD"
            r.inputs[1].default_value = 0.05
            r.inputs[2].default_value = 0.03
            ln.new(frame, r.inputs[0])
            spr = n.new("GeometryNodeSetPointRadius")
            ln.new(geo, spr.inputs["Points"])
            ln.new(r.outputs[0], spr.inputs["Radius"])
            geo = spr.outputs[0]
        sm = n.new("GeometryNodeSetMaterial")
        sm.inputs["Material"].default_value = m
        ln.new(geo, sm.inputs["Geometry"])
        ln.new(sm.outputs[0], go.inputs[0])
        ob.modifiers.new("GN", "NODES").node_group = ng
        ob.cycles.use_deform_motion = deform

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=1.4, location=(-2.6, -0.2, -0.6))
    cloud(bpy.context.object, (0.85, 0.2, 0.1), slide=True, grow=False)
    bpy.ops.mesh.primitive_circle_add(vertices=20, radius=0.8, location=(1.4, 0.0, -0.5))
    cloud(bpy.context.object, (0.1, 0.35, 0.9), slide=False, grow=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=1.4, location=(-2.6, 2.0, -0.6))
    cloud(bpy.context.object, (0.2, 0.75, 0.25), slide=True, grow=False, deform=False)
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(30), math.radians(20), 0))
    bpy.context.object.data.energy = 2.5
    bpy.context.object.data.angle = math.radians(10)
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -7.5, 4.0), rotation=(math.radians(62), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    sc.frame_set(1)
    finish(sc, (320, 200), 1024)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_subdivision_adaptive():
    """Cycles' adaptive subdivision (DiagSplit dicing of OpenSubdiv patches at the Dicing Rate in
    pixels): Suzanne (triangles and quads) with a UV checker (UVs subdivided smoothly), a cube
    with creased edges and a Generated gradient (subdivided smoothly), and a flat-shaded
    cylinder with n-gon caps under Simple (linear) subdivision. Coarse cages, so plain
    triangles would show."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))

    def adaptive(ob, kind="CATMULL_CLARK", creases=False):
        md = ob.modifiers.new("Subdivision", "SUBSURF")
        md.subdivision_type = kind
        md.levels = md.render_levels = 1
        md.use_adaptive_subdivision = True
        md.use_creases = creases
        return md

    m = bpy.data.materials.new("UVChecker")
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    ck = nt.nodes.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 12.0
    ck.inputs["Color1"].default_value = (0.9, 0.5, 0.1, 1.0)
    ck.inputs["Color2"].default_value = (0.1, 0.2, 0.6, 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["UV"], ck.inputs["Vector"])
    nt.links.new(ck.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.35
    bpy.ops.mesh.primitive_monkey_add(size=1.6, location=(-1.9, 0.2, 0.0), rotation=(0, 0, math.radians(-20)))
    monkey = bpy.context.object
    bpy.ops.object.shade_smooth()
    monkey.data.materials.append(m)
    adaptive(monkey)

    g = bpy.data.materials.new("Generated")
    nt = g.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ramp = nt.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(tc.outputs["Generated"], ramp.inputs[0])
    nt.links.new(ramp.outputs["X"], comb.inputs["X"])
    nt.links.new(ramp.outputs["Z"], comb.inputs["Y"])
    comb.inputs["Z"].default_value = 0.4
    nt.links.new(comb.outputs[0], bsdf.inputs["Base Color"])
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0.4, 0.6, -0.25), rotation=(0, 0, math.radians(30)))
    cube = bpy.context.object
    bpy.ops.object.shade_smooth()
    cube.data.materials.append(g)
    crease = cube.data.attributes.new("crease_edge", "FLOAT", "EDGE")
    for i, e in enumerate(cube.data.edges):
        crease.data[i].value = 1.0 if i in (0, 1, 2, 3) else (0.6 if i in (4, 5) else 0.0)
    adaptive(cube, creases=True)

    bpy.ops.mesh.primitive_cylinder_add(vertices=7, radius=0.6, depth=1.2, location=(2.3, 0.3, -0.4))
    cyl = bpy.context.object
    cyl.data.materials.append(_bsdf_material("Yellow", "Diffuse", (0.8, 0.7, 0.1)))
    adaptive(cyl, "SIMPLE")

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(35), math.radians(20), 0))
    bpy.context.object.data.energy = 3.0
    bpy.context.object.data.angle = math.radians(5)
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -6.5, 2.6), rotation=(math.radians(70), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 512)
    sc.cycles.dicing_rate = 1.0
    return sc


def build_displacement():
    """Cycles' true displacement (mesh_displace.cpp): an adaptively diced plane with
    Displacement Only from a Wave texture (object space, Generated), a smooth UV sphere with
    Displacement Only from Noise (world space, the normal moves with it), and Suzanne with Auto
    Smooth (corner normals: sharp edges kept) and Displacement and Bump."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))

    def displaced(name, method, color, tex, scale, space="OBJECT"):
        m = bpy.data.materials.new(name)
        m.displacement_method = method
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.4
        t = nt.nodes.new(tex)
        d = nt.nodes.new("ShaderNodeDisplacement")
        d.space = space
        d.inputs["Scale"].default_value = scale
        d.inputs["Midlevel"].default_value = 0.5
        nt.links.new(t.outputs[0], d.inputs["Height"])
        nt.links.new(d.outputs[0], nt.nodes["Material Output"].inputs["Displacement"])
        return m, t

    bpy.ops.mesh.primitive_plane_add(size=2.4, location=(-2.2, 0.6, -0.6), rotation=(math.radians(20), 0, 0))
    plane = bpy.context.object
    m, t = displaced("Waves", "DISPLACEMENT", (0.2, 0.5, 0.8), "ShaderNodeTexWave", 0.25)
    t.inputs["Scale"].default_value = 2.0
    t.inputs["Distortion"].default_value = 3.0
    plane.data.materials.append(m)
    bpy.ops.object.shade_smooth()
    md = plane.modifiers.new("Subdivision", "SUBSURF")
    md.subdivision_type = "SIMPLE"
    md.use_adaptive_subdivision = True

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(0.2, 0.4, -0.1), segments=96, ring_count=48)
    sphere = bpy.context.object
    bpy.ops.object.shade_smooth()
    m, t = displaced("Lumpy", "DISPLACEMENT", (0.8, 0.35, 0.15), "ShaderNodeTexNoise", 0.3, "WORLD")
    t.inputs["Scale"].default_value = 3.0
    t.inputs["Detail"].default_value = 3.0
    sphere.data.materials.append(m)

    bpy.ops.mesh.primitive_monkey_add(size=1.4, location=(2.3, 0.4, -0.2), rotation=(0, 0, math.radians(-25)))
    monkey = bpy.context.object
    sub = monkey.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = sub.render_levels = 2
    bpy.ops.object.shade_auto_smooth(angle=math.radians(40))
    m, t = displaced("Dented", "BOTH", (0.7, 0.7, 0.2), "ShaderNodeTexVoronoi", 0.06)
    t.inputs["Scale"].default_value = 8.0
    nt = m.node_tree
    nt.links.new(t.outputs["Distance"], nt.nodes["Displacement"].inputs["Height"])
    monkey.data.materials.append(m)

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(40), math.radians(25), 0))
    bpy.context.object.data.energy = 3.0
    bpy.context.object.data.angle = math.radians(3)
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -6.5, 2.2), rotation=(math.radians(72), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 512)
    sc.cycles.dicing_rate = 1.0
    return sc


def build_vector_displacement():
    """Cycles' Vector Displacement node with true displacement: tangent space on a UV sphere
    (its UV map's tangents), object space on a diced plane and world space on a subdivided cube,
    each driven by a Noise texture's colour."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))

    def vdisp(name, space, color, scale, noise_scale):
        m = bpy.data.materials.new(name)
        m.displacement_method = "DISPLACEMENT"
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.4
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = noise_scale
        t.inputs["Detail"].default_value = 2.0
        d = nt.nodes.new("ShaderNodeVectorDisplacement")
        d.space = space
        d.inputs["Scale"].default_value = scale
        d.inputs["Midlevel"].default_value = 0.5
        nt.links.new(t.outputs["Color"], d.inputs["Vector"])
        nt.links.new(d.outputs[0], nt.nodes["Material Output"].inputs["Displacement"])
        return m

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, location=(-2.2, 0.4, -0.1), segments=128, ring_count=64)
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(vdisp("Tangent", "TANGENT", (0.8, 0.35, 0.15), 0.4, 4.0))

    bpy.ops.mesh.primitive_plane_add(size=2.2, location=(0.1, 0.6, -0.6), rotation=(math.radians(25), 0, math.radians(15)))
    plane = bpy.context.object
    bpy.ops.object.shade_smooth()
    plane.data.materials.append(vdisp("Object", "OBJECT", (0.2, 0.5, 0.8), 0.5, 3.0))
    md = plane.modifiers.new("Subdivision", "SUBSURF")
    md.subdivision_type = "SIMPLE"
    md.use_adaptive_subdivision = True

    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(2.3, 0.4, -0.3), rotation=(0, 0, math.radians(30)))
    cube = bpy.context.object
    bpy.ops.object.shade_smooth()
    sub = cube.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = sub.render_levels = 5
    cube.data.materials.append(vdisp("World", "WORLD", (0.7, 0.7, 0.2), 0.3, 2.5))

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(40), math.radians(25), 0))
    bpy.context.object.data.energy = 3.0
    bpy.context.object.data.angle = math.radians(3)
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -6.5, 2.2), rotation=(math.radians(72), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    finish(sc, (320, 200), 512)
    sc.cycles.dicing_rate = 1.0
    return sc


def build_motion_deform():
    """Cycles' deformation motion blur (shutter 1 frame around frame 1, camera still): a grid
    under a Wave modifier (smooth normals), a sphere squashed by an animated shape key, a
    cylinder twisted by an animated Simple Deform while it also moves (Motion Steps 2), an
    emissive panel stretched by a shape key (light samples on the deformed triangles), and a
    shape-keyed sphere with Deformation off (sharp, at the frame)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (1, 1, 1)))

    def linear(idb):
        ad = idb.animation_data
        for fc in ad.action.layers[0].strips[0].channelbags[0].fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    def shape_key(ob, fn):
        ob.shape_key_add(name="Basis")
        k = ob.shape_key_add(name="Deform")
        for v in k.data:
            v.co = fn(v.co)
        for f, val in ((0, 0.0), (2, 1.0)):
            k.value = val
            k.keyframe_insert("value", frame=f)
        linear(ob.data.shape_keys)
        return ob

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=48, y_subdivisions=48, size=3.0, location=(-2.0, 0.6, -0.7))
    grid = bpy.context.object
    bpy.ops.object.shade_smooth()
    grid.data.materials.append(_bsdf_material("Red", "Diffuse", (0.8, 0.15, 0.1)))
    wave = grid.modifiers.new("Wave", "WAVE")
    wave.height, wave.width, wave.speed, wave.narrowness = 0.25, 0.9, 0.35, 1.5
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, segments=32, ring_count=16, location=(0.2, -0.4, -0.35))
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(_bsdf_material("Blue", "Diffuse", (0.1, 0.2, 0.8)))
    shape_key(ball, lambda c: c.__class__((c.x * 1.6, c.y * 1.6, c.z * 0.45)))
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.3, depth=1.6, location=(2.2, 0.7, -0.2))
    cyl = bpy.context.object
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=12)
    bpy.ops.object.mode_set(mode="OBJECT")
    cyl.data.materials.append(_bsdf_material("Yellow", "Diffuse", (0.8, 0.7, 0.1)))
    tw = cyl.modifiers.new("Twist", "SIMPLE_DEFORM")
    tw.deform_method, tw.deform_axis = "BEND", "Y"
    for f, ang in ((0, 0.0), (2, math.radians(120))):
        tw.angle = ang
        tw.keyframe_insert("angle", frame=f)
    for f, x in ((0, 1.8), (2, 2.6)):
        cyl.location.x = x
        cyl.keyframe_insert("location", index=0, frame=f)
    linear(cyl)
    cyl.cycles.motion_steps = 2
    bpy.ops.mesh.primitive_plane_add(size=0.6, location=(0, 1.8, 0.3))
    panel = bpy.context.object
    panel.data.materials.append(material("Panel", (1.0, 0.6, 0.2), emit=12.0))
    shape_key(panel, lambda c: c.__class__((c.x * 4.0, c.y, c.z)))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, segments=24, ring_count=12, location=(-1.6, -1.7, -0.65))
    still = bpy.context.object
    still.name = "NoDeform"
    still.data.materials.append(_bsdf_material("White", "Diffuse", (0.8, 0.8, 0.8)))
    shape_key(still, lambda c: c.__class__((c.x * 2.2, c.y, c.z)))
    still.cycles.use_deform_motion = False
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(30), math.radians(20), 0))
    bpy.context.object.data.energy = 2.5
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -7.5, 4.0), rotation=(math.radians(62), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    sc.frame_set(1)
    finish(sc, (320, 200), 2048)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_motion_curves():
    """Cycles' deformation motion blur on Curves objects (motion curve keys, shutter 1 frame
    around frame 1, camera still): strands swaying under a Geometry Nodes Set Position driven
    by the scene frame, strands whose radius grows with the frame (Set Curve Radius), and the
    swaying strands again with Deformation off (sharp, at the frame)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def deform_group(name, sway, grow):
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n, ln = ng.nodes, ng.links
        gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        frame = n.new("GeometryNodeInputSceneTime").outputs["Frame"]

        def math(op, a, b):
            m = n.new("ShaderNodeMath")
            m.operation = op
            for i, v in enumerate((a, b)):
                if isinstance(v, (int, float)):
                    m.inputs[i].default_value = v
                else:
                    ln.new(v, m.inputs[i])
            return m.outputs[0]
        geo = gi.outputs[0]
        if sway:
            sep = n.new("ShaderNodeSeparateXYZ")
            ln.new(n.new("GeometryNodeInputPosition").outputs[0], sep.inputs[0])
            z = sep.outputs["Z"]
            # Offset x = sway * z * sin(1.2 frame + 2 z): bends grow along each strand.
            phase = math("ADD", math("MULTIPLY", frame, 1.2), math("MULTIPLY", z, 2.0))
            off = math("MULTIPLY", math("MULTIPLY", math("SINE", phase, 0.0), z), sway)
            comb = n.new("ShaderNodeCombineXYZ")
            ln.new(off, comb.inputs["X"])
            sp = n.new("GeometryNodeSetPosition")
            ln.new(geo, sp.inputs["Geometry"])
            ln.new(comb.outputs[0], sp.inputs["Offset"])
            geo = sp.outputs[0]
        if grow:
            sr = n.new("GeometryNodeSetCurveRadius")
            ln.new(geo, sr.inputs["Curve"])
            ln.new(math("ADD", math("MULTIPLY", frame, 0.03), 0.015), sr.inputs["Radius"])
            geo = sr.outputs[0]
        ln.new(geo, go.inputs[0])
        return ng

    def strands(name, x0, mat, ng, deform=True):
        rows, per = 6, 8
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves([per] * (rows * rows))
        pos = cv.attributes["position"].data
        k = 0
        for i in range(rows):
            for j in range(rows):
                for p in range(per):
                    pos[k].vector = (x0 + (i - 2.5) * 0.22, (j - 2.5) * 0.22, 0.05 + 1.6 * p / (per - 1))
                    k += 1
        rad = cv.attributes.new("radius", "FLOAT", "POINT")
        for d in rad.data:
            d.value = 0.03
        cv.materials.append(mat)
        ob = bpy.data.objects.new(name, cv)
        sc.collection.objects.link(ob)
        ob.modifiers.new("Deform", "NODES").node_group = ng
        ob.cycles.use_deform_motion = deform
        return ob

    sway = deform_group("Sway", 0.35, False)
    strands("Sway", -1.8, _bsdf_material("Red", "Diffuse", (0.8, 0.15, 0.1)), sway)
    strands("Grow", 0.0, _bsdf_material("Blue", "Diffuse", (0.1, 0.25, 0.8)), deform_group("Grow", 0.0, True))
    strands("NoDeform", 1.8, _bsdf_material("Yellow", "Diffuse", (0.8, 0.7, 0.1)), sway, deform=False)
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 5), rotation=(math.radians(35), math.radians(-25), 0))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.25, 0.28, 0.32))
    bpy.ops.object.camera_add(location=(0, -6.0, 2.2), rotation=(math.radians(78), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    sc.frame_set(1)
    finish(sc, (320, 200), 2048)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_film_world():
    """Cycles' Film > Exposure (1.6) and the world's ray visibility Camera off: a bright world
    lights the spheres and is reflected by the glossy one, but camera rays see black."""
    sc = mrs.new_empty_file()
    grey = material("Grey", (0.7, 0.7, 0.7))
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(grey)
    sphere("Matte", (-1.2, 0, 0), 0.9, material("Red", (0.7, 0.15, 0.1)))
    gl = bpy.data.materials.new("Glossy")
    gl.use_nodes = True
    b = gl.node_tree.nodes["Principled BSDF"]
    b.inputs["Metallic"].default_value, b.inputs["Roughness"].default_value = 1.0, 0.15
    sphere("Glossy", (1.2, 0, 0), 0.9, gl)
    world(sc, (0.5, 0.6, 0.8))
    sc.world.cycles_visibility.camera = False
    sc.cycles.film_exposure = 1.6
    bpy.ops.object.camera_add(location=(0, -6.0, 1.0), rotation=(math.radians(82), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (320, 200), 1024)


def build_shift(kind, res, fit="AUTO", shift=(0.2, -0.12), pixel_aspect=None):
    """Lens shift (Cycles' blender_camera_viewplane) with the sensor fit, Window coordinates on a
    sphere and the world; pixel_aspect: (x, y), non-square pixels."""
    sc = mrs.new_empty_file()
    spheres(sc, texco=True, window_world=True)
    cd = outside_camera(sc, kind, (0.1, 100.0))
    if kind == "ORTHO":
        cd.ortho_scale = 14.0
    else:
        cd.lens = 35.0
    cd.sensor_fit = fit
    cd.shift_x, cd.shift_y = shift
    finish(sc, res)
    if pixel_aspect:
        sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = pixel_aspect
    return sc


def build_dof_bone():
    """Depth of field focused on a bone's head (Cycles' blender_camera_focal_distance), far from
    its armature's origin."""
    from mathutils import Matrix, Vector
    sc = mrs.new_empty_file()
    spheres(sc)
    bpy.ops.object.armature_add(location=(3.0, -3.0, 0.0))
    arm = bpy.context.object
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm.pose.bones[0]
    pb.matrix = Matrix.Translation(Vector((-2.5, 2.5, -0.5)) - arm.location)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    assert ((arm.matrix_world @ pb.matrix).translation - Vector((-2.5, 2.5, -0.5))).length < 1e-4
    cd = outside_camera(sc, "PERSP", (0.1, 100.0))
    cd.lens = 50.0
    d = cd.dof
    d.use_dof = True
    d.focus_object = arm
    d.focus_subtarget = pb.name
    d.aperture_fstop = 0.8
    return finish(sc, (300, 200), 8192)


def build_stereo(mode, pivot, kind="PERSP", spherical=False, pole=None, io=0.6, conv=14.0):
    """Stereo 3D (Blender's camera_stereo3d_model_matrix and shift, or Cycles' spherical stereo
    per ray with the pole merge); Window coordinates on a sphere show each eye's shift."""
    sc = mrs.new_empty_file()
    spheres(sc, texco=True)
    if kind == "PANO":
        bpy.ops.object.camera_add(location=(0.2, -0.3, 0.1), rotation=(math.radians(80), math.radians(7),
                                                                      math.radians(30)))
        sc.camera = bpy.context.object
        cd = sc.camera.data
        cd.type = "PANO"
        cd.panorama_type = "EQUIRECTANGULAR"
        res = (320, 160)
    else:
        cd = outside_camera(sc, "PERSP", (0.1, 100.0))
        cd.lens = 35.0
        res = (320, 200)
    sc.render.use_multiview = True
    sc.render.views_format = "STEREO_3D"
    st = cd.stereo
    st.convergence_mode, st.pivot = mode, pivot
    st.interocular_distance, st.convergence_distance = io, conv
    st.use_spherical_stereo = spherical
    if pole:
        st.use_pole_merge = True
        st.pole_merge_angle_from, st.pole_merge_angle_to = (math.radians(a) for a in pole)
    return finish(sc, res)


def build_multiview():
    """Multi-view: each view renders the camera with its suffix (BKE_camera_multiview_render)."""
    sc = mrs.new_empty_file()
    spheres(sc)
    cd = outside_camera(sc, "PERSP", (0.1, 100.0))
    cd.lens = 35.0
    left = sc.camera
    left.name = "Cam_L"
    bpy.ops.object.camera_add(location=(-9, -8, 5), rotation=(math.radians(70), 0, math.radians(-45)))
    right = bpy.context.object
    right.name = "Cam_R"
    right.data.lens = 28.0
    sc.render.use_multiview = True
    sc.render.views_format = "MULTIVIEW"
    v = sc.render.views
    v["left"].camera_suffix = "_L"
    v["right"].camera_suffix = "_R"
    return finish(sc, (320, 200))


def build_motion(rolling=False, position="CENTER", curve=False):
    """Camera motion blur (Cycles' camera motion: three steps over the shutter, slerp): the camera
    turns, moves and zooms (perspective motion) over the frame; rolling: a top-down rolling
    shutter with Motion Position Start and a shaped shutter curve."""
    from mathutils import Vector
    sc = mrs.new_empty_file()
    spheres(sc, texco=True)
    cd = outside_camera(sc, "PERSP", (0.1, 100.0))
    cam = sc.camera
    sc.frame_set(1)
    base_loc, base_rot = cam.location.copy(), cam.rotation_euler.copy()
    for f, dx, dz, lens in ((0, -0.8, -5.0, 30.0), (2, 0.8, 5.0, 42.0)):
        cam.location = base_loc + Vector((dx, 0.4 * dx, 0.2 * dx))
        cam.rotation_euler = (base_rot[0], base_rot[1], base_rot[2] + math.radians(dz))
        cd.lens = lens
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        cd.keyframe_insert("lens", frame=f)
    sc.frame_set(1)   # both renderers take the camera at the same three times: any interpolation
    finish(sc, (320, 200), 8192)   # turns motion blur off: set it after
    r = sc.render
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.8
    r.motion_blur_position = position
    if rolling:
        sc.cycles.rolling_shutter_type = "TOP"
        sc.cycles.rolling_shutter_duration = 0.25
    if curve:
        c = r.motion_blur_shutter_curve
        pts = c.curves[0].points
        pts[0].location = (0.0, 0.1)
        pts[-1].location = (1.0, 1.0)
        pts.new(0.3, 0.9)
        c.update()
    return sc


def build_particle_hair(shape="RIBBONS"):
    """Particle hair (Cycles' ObtainCacheParticleData): a sphere with two Hair systems. One has
    curled interpolated children, a radius shape and closed tips, in Principled Hair (melanin);
    the other parents only, coloured by Curves Info Random through a colour ramp, in slot 3."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -1.2))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=48, ring_count=24)
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(material("Skin", (0.7, 0.45, 0.35)))
    hair = bpy.data.materials.new("HairChiang")
    nt = hair.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "MELANIN"
    h.inputs["Melanin"].default_value = 0.6
    nt.links.new(h.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    ob.data.materials.append(hair)
    rnd = bpy.data.materials.new("HairRandom")
    nt = rnd.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    ci = nt.nodes.new("ShaderNodeHairInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.9, 0.1, 0.1, 1)
    ramp.color_ramp.elements[1].color = (0.1, 0.3, 0.9, 1)
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    nt.links.new(ci.outputs["Random"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], d.inputs["Color"])
    nt.links.new(d.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    ob.data.materials.append(rnd)
    for i, (count, length, mat, children) in enumerate(((120, 0.7, 2, "INTERPOLATED"), (60, 0.5, 3, "NONE"))):
        ob.modifiers.new(f"Hair{i}", "PARTICLE_SYSTEM")
        st = ob.particle_systems[i].settings
        st.type = "HAIR"
        st.count = count
        st.hair_length = length
        st.material = mat
        st.display_step = st.render_step = 4
        st.child_type = children
        st.child_percent = st.rendered_child_count = 12
        st.root_radius, st.tip_radius, st.radius_scale = 1.0, 0.25, 0.02
        st.shape = 0.4 if i == 0 else -0.3
        st.use_close_tip = i == 0
        if children != "NONE":
            st.kink = "CURL"
            st.kink_amplitude = 0.08
            st.kink_frequency = 3.0
        ob.particle_systems[i].seed = 7 + i
    sc.cycles_curves.shape = shape
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), math.radians(15), math.radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.15, 0.17, 0.2))
    bpy.ops.object.camera_add(location=(0, -4.2, 1.4), rotation=(math.radians(75), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (320, 240), 4096)


def build_hair_huang(shape="THICK"):
    """Principled Hair, Huang model: a Curves object of curly strands (elliptical, aspect 0.85,
    so the curves' minimum-twist normals orient the ellipse; thick strands near the camera
    take the near-field model), a second Curves object with circular strands and lobe weights,
    and particle hair (no curve normals: Cycles' arbitrary frame) in melanin."""
    import numpy as np
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def huang(name, param, aspect=0.85, lobes=(1.0, 1.0, 1.0), rough=0.3):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
        h.model = "HUANG"
        h.parametrization = param
        if param == "COLOR":
            h.inputs["Color"].default_value = (0.6, 0.3, 0.1, 1.0)
        else:
            h.inputs["Melanin"].default_value = 0.5
        h.inputs["Aspect Ratio"].default_value = aspect
        h.inputs["Roughness"].default_value = rough
        for k, v in zip(("R lobe", "TT lobe", "TRT lobe"), lobes):
            next(i for i in h.inputs if i.identifier == k).default_value = v
        nt.links.new(h.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        return m

    def strands(name, origin, n, npts, length, radius, curl, mat, seed):
        rng = np.random.default_rng(seed)
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves([npts] * n)
        t = np.linspace(0.0, 1.0, npts)
        base = rng.uniform(-0.5, 0.5, (n, 1, 2)) * (0.9, 0.5)
        ph = rng.uniform(0, 2 * math.pi, (n, 1))
        x = base[..., 0] + curl * np.cos(ph + 10 * t)
        y = base[..., 1] + curl * np.sin(ph + 10 * t)
        z = length * t[None, :] + 0.0 * ph
        P = np.stack([x, y, np.broadcast_to(z, x.shape)], -1).astype(np.float32)
        cv.attributes["position"].data.foreach_set("vector", P.ravel())
        r = cv.attributes.new("radius", "FLOAT", "POINT")
        r.data.foreach_set("value", np.tile(np.linspace(radius, radius * 0.4, npts), n).astype(np.float32))
        cv.materials.append(mat)
        ob = bpy.data.objects.new(name, cv)
        sc.collection.objects.link(ob)
        ob.location = origin
        return ob

    strands("Curly", (-1.1, 0.0, -1.0), 60, 12, 1.6, 0.012, 0.12, huang("HuangMelanin", "MELANIN"), 1)
    strands("Thick", (0.15, -1.6, -0.9), 6, 8, 1.2, 0.035, 0.08, huang("HuangColor", "COLOR"), 2)
    strands("Lobes", (1.2, 0.3, -1.0), 50, 10, 1.4, 0.01, 0.05,
            huang("HuangLobes", "COLOR", aspect=1.0, lobes=(0.4, 1.5, 0.6), rough=0.15), 3)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, location=(0.2, 1.4, -0.3), segments=32, ring_count=16)
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(material("Skin", (0.7, 0.45, 0.35)))
    ob.data.materials.append(huang("HuangParticles", "MELANIN", rough=0.25))
    ob.modifiers.new("Hair", "PARTICLE_SYSTEM")
    st = ob.particle_systems[0].settings
    st.type = "HAIR"
    st.count, st.hair_length, st.material = 150, 0.5, 2
    st.display_step = st.render_step = 3
    st.root_radius, st.tip_radius, st.radius_scale = 1.0, 0.3, 0.01
    ob.particle_systems[0].seed = 4
    sc.cycles_curves.shape = shape
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(35)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.2, 0.22, 0.26))
    bpy.ops.object.camera_add(location=(0, -4.6, 0.6), rotation=(math.radians(86), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (320, 200), 1024)


def build_eevee_nodes():
    """EEVEE-only nodes, which Cycles' sync never creates, so every link from them is dropped:
    Shader to RGB into a Principled Base Color (the socket keeps its value), a Specular BSDF in
    one half of a Mix Shader (that half is empty), a Specular BSDF straight into Surface and a
    Material Output with nothing linked (both black: no surface closure)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def mat(name, build):
        m = bpy.data.materials.new(name)
        build(m.node_tree)
        return m

    def to_rgb(nt):
        p = nt.nodes["Principled BSDF"]
        p.inputs["Base Color"].default_value = (0.2, 0.6, 0.3, 1.0)
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (0.9, 0.1, 0.1, 1.0)
        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        nt.links.new(d.outputs[0], s2r.inputs[0])
        nt.links.new(s2r.outputs["Color"], p.inputs["Base Color"])

    def mixed(nt):
        out = nt.nodes["Material Output"]
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (0.8, 0.2, 0.1, 1.0)
        sp = nt.nodes.new("ShaderNodeEeveeSpecular")
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs["Fac"].default_value = 0.4
        nt.links.new(d.outputs[0], mx.inputs[1])
        nt.links.new(sp.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])

    def specular(nt):
        out = nt.nodes["Material Output"]
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        nt.links.new(nt.nodes.new("ShaderNodeEeveeSpecular").outputs[0], out.inputs["Surface"])

    def empty(nt):
        nt.nodes.remove(nt.nodes["Principled BSDF"])

    for i, (name, fn) in enumerate((("ToRGB", to_rgb), ("MixSpecular", mixed), ("Specular", specular),
                                    ("Empty", empty))):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(-2.4 + 1.6 * i, 0, -0.3), segments=48,
                                             ring_count=24)
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(mat(name, fn))
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), math.radians(15), math.radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.3, 0.33, 0.38))
    bpy.ops.object.camera_add(location=(0, -6.5, 1.5), rotation=(math.radians(80), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (320, 160), 256)


def build_image_sources():
    """Images Cycles reads from Blender rather than from a file (generated: a byte UV grid, a
    float colour grid, a blank colour), whose colour space Blender sets only when it builds
    the pixels; and an image whose file is missing and an Image Texture with no image, both
    Cycles' missing-image colour (magenta, alpha 1)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def generated(name, kind, flt=False, color=(0, 0, 0, 1)):
        im = bpy.data.images.new(name, 256, 256, float_buffer=flt)
        im.generated_type = kind
        im.generated_color = color
        return im

    missing = bpy.data.images.new("missing.png", 4, 4)
    missing.source = "FILE"
    missing.filepath = "//textures/does_not_exist.png"
    images = (("UVGrid", generated("uv_grid", "UV_GRID")),
              ("ColorGridFloat", generated("color_grid_float", "COLOR_GRID", True)),
              ("Blank", generated("blank", "BLANK", color=(0.2, 0.5, 0.8, 1.0))),
              ("Missing", missing), ("NoImage", None))
    for i, (name, im) in enumerate(images):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = im
        nt.links.new(tex.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(-2.8 + 1.4 * i, 0, -0.4), segments=48,
                                             ring_count=24)
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(m)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), math.radians(15), math.radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.3, 0.33, 0.38))
    bpy.ops.object.camera_add(location=(0, -6.5, 1.2), rotation=(math.radians(82), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (320, 160), 256)


def build_material_settings():
    """Cycles' material settings (blender/shader.cpp: use_transparent_shadow,
    use_bump_map_correction, volume_interpolation, volume_sampling), each beside its default."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def principled(name, **inputs):
        m = bpy.data.materials.new(name)
        b = m.node_tree.nodes["Principled BSDF"]
        for k, v in inputs.items():
            b.inputs[k].default_value = v
        return m, m.node_tree

    def quad(name, x, mat):
        bpy.ops.mesh.primitive_plane_add(size=1.2, location=(x, 2.0, 1.6), rotation=(math_radians(60), 0, 0))
        ob = bpy.context.object
        ob.name = name
        ob.data.materials.append(mat)

    # Transparent Shadows: an alpha quad and a Transparent BSDF quad, on and off.
    for i, ts in enumerate((True, False)):
        m, _ = principled(f"Alpha{int(ts)}", **{"Base Color": (0.9, 0.3, 0.1, 1.0), "Alpha": 0.3})
        m.use_transparent_shadow = ts
        quad(f"AlphaQuad{int(ts)}", -6.0 + 1.5 * i, m)
        t = bpy.data.materials.new(f"Transp{int(ts)}")
        nt = t.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        tb = nt.nodes.new("ShaderNodeBsdfTransparent")
        tb.inputs["Color"].default_value = (0.2, 0.7, 0.9, 1.0)
        nt.links.new(tb.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        t.use_transparent_shadow = ts
        quad(f"TranspQuad{int(ts)}", -3.0 + 1.5 * i, t)

    # Bump Map Correction: a strongly bumped diffuse and glossy sphere, on and off.
    for i, bc in enumerate((True, False)):
        m, nt = principled(f"Bump{int(bc)}", **{"Base Color": (0.6, 0.6, 0.65, 1.0), "Roughness": 0.25})
        m.cycles.use_bump_map_correction = bc
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 6.0
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 1.0
        bp.inputs["Distance"].default_value = 0.3
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
        sphere(f"Bump{int(bc)}", (-5.2 + 1.9 * i, -2.0, 0.85), 0.85, m)

    # Volume Interpolation: the 20 x 16 x 20 VDB density grid (voxel 0.1 m), Linear and Cubic.
    for i, interp in enumerate(("LINEAR", "CUBIC")):
        m = bpy.data.materials.new(f"Grid{interp}")
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 6.0
        pv.inputs["Color"].default_value = (0.9, 0.85, 0.8, 1.0)
        nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
        m.cycles.volume_interpolation = interp
        vd = bpy.data.volumes.new(f"Grid{interp}")
        vd.filepath = "//../volume_grid.vdb"
        vd.materials.append(m)
        ob = bpy.data.objects.new(f"Grid{interp}", vd)
        ob.location = (-1.2 + 2.4 * i, -2.8, 0.3)
        sc.collection.objects.link(ob)

    # Volume Sampling: two homogeneous boxes by a point light, Distance and Equiangular.
    for i, smp in enumerate(("DISTANCE", "EQUIANGULAR")):
        m = bpy.data.materials.new(f"Fog{smp}")
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 1.5
        nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
        m.cycles.volume_sampling = smp
        bpy.ops.mesh.primitive_cube_add(size=1.6, location=(3.6 + 3.0 * i, -1.6, 0.9))  # bottom above the floor: no coplanar faces
        bpy.context.object.data.materials.append(m)
    bpy.ops.object.light_add(type="POINT", location=(5.1, -1.6, 1.0))
    bpy.context.object.data.energy = 300.0
    bpy.context.object.data.shadow_soft_size = 0.05

    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(25), math_radians(12), 0))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.15, 0.17, 0.2))
    bpy.ops.object.camera_add(location=(0.0, -13.0, 8.0), rotation=(math_radians(58), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 30.0
    sc.cycles.volume_bounces = 2
    return finish(sc, (480, 300), 256)


def build_volume_objects():
    """Volume objects as Cycles' object geometry (blender/volume.cpp, object.cpp): a rotated
    grid whose shader reads Object Info and Object coordinates, one by pass index, and one
    hidden from the camera that still casts its shadow."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def grid(name, loc, rot, color, pass_index, camera=True):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        oi = nt.nodes.new("ShaderNodeObjectInfo")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sx = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeMath")       # 4 + 3 * object x (the grid spans 0..2 m)
        ramp.operation = "MULTIPLY_ADD"
        ramp.inputs[1].default_value = 3.0
        ramp.inputs[2].default_value = 1.0
        idx = nt.nodes.new("ShaderNodeMath")        # times 1 + pass index / 2
        idx.operation = "MULTIPLY_ADD"
        idx.inputs[1].default_value = 0.5
        idx.inputs[2].default_value = 1.0
        dens = nt.nodes.new("ShaderNodeMath")
        dens.operation = "MULTIPLY"
        nt.links.new(tc.outputs["Object"], sx.inputs[0])
        nt.links.new(sx.outputs["X"], ramp.inputs[0])
        nt.links.new(oi.outputs["Object Index"], idx.inputs[0])
        nt.links.new(ramp.outputs[0], dens.inputs[0])
        nt.links.new(idx.outputs[0], dens.inputs[1])
        nt.links.new(dens.outputs[0], pv.inputs["Density"])
        nt.links.new(oi.outputs["Color"], pv.inputs["Color"])
        nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
        vd = bpy.data.volumes.new(name)
        vd.filepath = "//../volume_grid.vdb"
        vd.materials.append(m)
        ob = bpy.data.objects.new(name, vd)
        ob.location = loc
        ob.rotation_euler = rot
        ob.color = color
        ob.pass_index = pass_index
        ob.visible_camera = camera
        sc.collection.objects.link(ob)

    grid("Rotated", (-3.0, -0.5, 0.3), (0, 0, math_radians(35)), (0.9, 0.4, 0.2, 1.0), 0)
    grid("Indexed", (0.0, -0.5, 0.3), (0, 0, 0), (0.3, 0.6, 0.95, 1.0), 2)
    grid("NoCamera", (2.6, 0.6, 0.3), (0, 0, 0), (0.9, 0.9, 0.9, 1.0), 0, camera=False)
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(35), math_radians(-25), 0))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.15, 0.17, 0.2))
    bpy.ops.object.camera_add(location=(0.0, -11.0, 6.0), rotation=(math_radians(62), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    sc.cycles.volume_bounces = 2
    return finish(sc, (400, 250), 256)


def build_shadow_catcher(transparent):
    """Cycles' shadow catcher (kernel/integrator/shadow_catcher.h, film/read.h): a catcher floor
    and a catcher box under coloured objects, a sun and a world colour; Combined is the matte
    with the shadows composited over the background, or in the alpha with Film > Transparent."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(material("Floor", (0.7, 0.7, 0.7)))
    floor.is_shadow_catcher = True
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.2, 0.6, 0.5))
    box = bpy.context.object
    box.data.materials.append(material("CatcherBox", (0.2, 0.5, 0.9)))
    box.is_shadow_catcher = True
    sphere("Red", (-1.2, 0.0, 1.0), 1.0, material("Red", (0.9, 0.15, 0.1)))
    glossy = bpy.data.materials.new("Glossy")
    glossy.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.15
    glossy.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1.0
    sphere("Glossy", (0.9, -0.9, 0.6), 0.6, glossy)
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(40), math_radians(25), 0))
    bpy.context.object.data.energy = 4.0
    bpy.context.object.data.angle = math_radians(4)
    world(sc, (0.25, 0.35, 0.5))
    bpy.ops.object.camera_add(location=(0.0, -9.0, 4.5), rotation=(math_radians(66), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    # 2048 samples: with its constant world sampled by BSDF rays alone (Cycles samples only a
    # varying world as a light), the catcher's sky shadow is noisy at 256.
    finish(sc, (400, 250), 2048)
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False   # sun caustics: noise
    sc.render.film_transparent = transparent   # after finish: configure_cycles resets it
    if transparent:
        sc.render.image_settings.color_mode = "RGBA"
    return sc


def build_dispersion():
    """Principled dispersion (Cycles' bsdf_glass_ior, update_path_throughput_for_dispersion):
    smooth and rough glass spheres with constant and linked Dispersion Scale and two Abbe
    numbers, in front of an emissive black and white checker, which their edges fringe."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 3.0, 2.0), rotation=(math_radians(90), 0, 0))
    wall = bpy.context.object
    mw = bpy.data.materials.new("Checker")
    nt = mw.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = nt.nodes.new("ShaderNodeEmission")
    ck = nt.nodes.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 40.0
    ck.inputs["Color1"].default_value = (1, 1, 1, 1)
    ck.inputs["Color2"].default_value = (0, 0, 0, 1)
    nt.links.new(ck.outputs["Color"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 2.0
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    wall.data.materials.append(mw)

    def glass(name, scale, abbe, rough, linked=False):
        m = bpy.data.materials.new(name)
        p = m.node_tree.nodes["Principled BSDF"]
        p.inputs["Base Color"].default_value = (1, 1, 1, 1)
        p.inputs["Transmission Weight"].default_value = 1.0
        p.inputs["Roughness"].default_value = rough
        p.inputs["IOR"].default_value = 1.5
        p.inputs["Transmission Dispersion Scale"].default_value = scale
        p.inputs["Transmission Dispersion Abbe Number"].default_value = abbe
        if linked:   # scale from the object's X: varies, so the compiler emits it
            nt = m.node_tree
            oi = nt.nodes.new("ShaderNodeObjectInfo")
            sx = nt.nodes.new("ShaderNodeSeparateXYZ")
            mt = nt.nodes.new("ShaderNodeMath")
            mt.operation = "MULTIPLY"
            mt.inputs[1].default_value = scale
            nt.links.new(oi.outputs["Location"], sx.inputs[0])
            nt.links.new(sx.outputs["X"], mt.inputs[0])
            nt.links.new(mt.outputs[0], p.inputs["Transmission Dispersion Scale"])
        return m
    sphere("Strong", (-2.3, 0.0, 1.2), 1.1, glass("Strong", 1.0, 5.0, 0.0))
    sphere("Weak", (0.0, 0.0, 1.2), 1.1, glass("Weak", 0.5, 12.0, 0.0))
    sphere("Linked", (2.3, 0.0, 1.2), 1.1, glass("Linked", 0.4, 6.0, 0.08, linked=True))
    world(sc, (0.02, 0.02, 0.02))
    bpy.ops.object.camera_add(location=(0.0, -7.5, 1.3), rotation=(math_radians(89), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (400, 200), 512)


def build_instancer_info():
    """Per-instance coordinates and particles (Cycles' dupli_generated, dupli_uv and
    sync_dupli_particle): balls instanced by two particle systems (their materials read Texture
    Coordinate From Instancer UV and Generated, a UV Map From Instancer and every Particle Info
    output), a collection instance of a ball (Cycles' zero dupli coordinates and dummy
    particle), and a volume object whose density is Volume Info's."""
    sc = mrs.new_empty_file()
    nodes_ = lambda m: m.node_tree.nodes
    def emit_mat(name, build):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        em = nt.nodes.new("ShaderNodeEmission")
        build(nt, em)
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        return m

    def uv_info(nt, em):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.from_instancer = True
        sx = nt.nodes.new("ShaderNodeSeparateXYZ")
        pi = nt.nodes.new("ShaderNodeParticleInfo")
        cmb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(tc.outputs["UV"], sx.inputs[0])
        nt.links.new(sx.outputs["X"], cmb.inputs["X"])
        nt.links.new(sx.outputs["Y"], cmb.inputs["Y"])
        nt.links.new(pi.outputs["Random"], cmb.inputs["Z"])
        nt.links.new(cmb.outputs[0], em.inputs["Color"])
        # Strength: 0.4 + Age * 0.05 + Size * 2 + Index * 0.01 + Lifetime * 0.001
        acc = None
        for out, k in (("Age", 0.05), ("Size", 2.0), ("Index", 0.01), ("Lifetime", 0.001)):
            mm = nt.nodes.new("ShaderNodeMath")
            mm.operation = "MULTIPLY_ADD"
            nt.links.new(pi.outputs[out], mm.inputs[0])
            mm.inputs[1].default_value = k
            if acc is None:
                mm.inputs[2].default_value = 0.4
            else:
                nt.links.new(acc.outputs[0], mm.inputs[2])
            acc = mm
        nt.links.new(acc.outputs[0], em.inputs["Strength"])

    def gen_info(nt, em):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.from_instancer = True
        uvm = nt.nodes.new("ShaderNodeUVMap")
        uvm.from_instancer = True
        pi = nt.nodes.new("ShaderNodeParticleInfo")
        a = nt.nodes.new("ShaderNodeVectorMath")
        a.operation = "MULTIPLY_ADD"         # Generated * 0.8 + 0.5
        nt.links.new(tc.outputs["Generated"], a.inputs[0])
        a.inputs[1].default_value = (0.8, 0.8, 0.8)
        a.inputs[2].default_value = (0.5, 0.5, 0.5)
        b = nt.nodes.new("ShaderNodeVectorMath")
        b.operation = "MULTIPLY_ADD"         # + Location * 0.1
        nt.links.new(pi.outputs["Location"], b.inputs[0])
        b.inputs[1].default_value = (0.1, 0.1, 0.1)
        nt.links.new(a.outputs[0], b.inputs[2])
        c = nt.nodes.new("ShaderNodeVectorMath")
        c.operation = "MULTIPLY_ADD"         # + UV Map * 0.3 + Velocity + Angular Velocity (0 here)
        nt.links.new(uvm.outputs["UV"], c.inputs[0])
        c.inputs[1].default_value = (0.3, 0.3, 0.3)
        nt.links.new(b.outputs[0], c.inputs[2])
        d = nt.nodes.new("ShaderNodeVectorMath")
        d.operation = "ADD"
        nt.links.new(pi.outputs["Velocity"], d.inputs[0])
        nt.links.new(pi.outputs["Angular Velocity"], d.inputs[1])
        e = nt.nodes.new("ShaderNodeVectorMath")
        e.operation = "ADD"
        nt.links.new(c.outputs[0], e.inputs[0])
        nt.links.new(d.outputs[0], e.inputs[1])
        nt.links.new(e.outputs[0], em.inputs["Color"])

    def ball(name, mat, loc):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=loc, segments=24, ring_count=12)
        ob = bpy.context.object
        ob.name = name
        ob.data.materials.append(mat)
        return ob
    ball_uv = ball("BallUV", emit_mat("UVInfo", uv_info), (0, 0, -60))
    ball_gen = ball("BallGen", emit_mat("GenInfo", gen_info), (0, 0, -70))

    def emitter(name, loc, inst, seed, kind="plane"):
        if kind == "plane":
            bpy.ops.mesh.primitive_plane_add(size=3.0, location=loc)
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(radius=1.0, subdivisions=2, location=loc)
        em = bpy.context.object
        em.name = name
        em.data.materials.append(material(name + "Mat", (0.2, 0.2, 0.2)))
        mod = em.modifiers.new("Particles", "PARTICLE_SYSTEM")
        ps = mod.particle_system
        ps.seed = seed
        st = ps.settings
        st.count = 40
        st.frame_start = 1
        st.frame_end = 20
        st.lifetime = 200
        st.emit_from = "FACE"
        st.physics_type = "NO"
        st.render_type = "OBJECT"
        st.instance_object = inst
        st.particle_size = 0.12
        st.size_random = 0.6
        return em
    emitter("EmitUV", (-2.0, 0.0, 0.0), ball_uv, 3)
    emitter("EmitGen", (2.0, 0.0, 0.8), ball_gen, 5, kind="ico")
    # A collection instance: zero dupli coordinates, Cycles' dummy particle.
    coll = bpy.data.collections.new("Inst")
    b3 = bpy.data.objects.new("BallInst", ball_uv.data)
    coll.objects.link(b3)
    b3.scale = (0.35, 0.35, 0.35)
    emp = bpy.data.objects.new("CollInst", None)
    emp.instance_type = "COLLECTION"
    emp.instance_collection = coll
    emp.location = (0.0, -1.2, 0.4)
    sc.collection.objects.link(emp)
    # Volume Info: density from the grid through Volume Info.
    m = bpy.data.materials.new("VolInfo")
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    vi = nt.nodes.new("ShaderNodeVolumeInfo")
    mm = nt.nodes.new("ShaderNodeMath")
    mm.operation = "MULTIPLY"
    mm.inputs[1].default_value = 3.0
    nt.links.new(vi.outputs["Density"], mm.inputs[0])
    nt.links.new(mm.outputs[0], pv.inputs["Density"])
    nt.links.new(vi.outputs["Density"], pv.inputs["Emission Strength"])
    pv.inputs["Emission Color"].default_value = (0.9, 0.5, 0.2, 1.0)
    nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    vd = bpy.data.volumes.new("VolInfo")
    vd.filepath = "//../volume_grid.vdb"
    vd.materials.append(m)
    vo = bpy.data.objects.new("VolInfo", vd)
    vo.location = (-0.9, 1.4, 0.0)
    sc.collection.objects.link(vo)
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(35), math_radians(-25), 0))
    bpy.context.object.data.energy = 2.0
    world(sc, (0.05, 0.05, 0.06))
    bpy.ops.object.camera_add(location=(0.0, -7.5, 6.0), rotation=(math_radians(50), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 30.0
    sc.frame_set(25)
    sc.cycles.volume_bounces = 1
    return finish(sc, (400, 250), 256)


def build_texture_mapping():
    """The texture nodes' Texture Mapping panel (Cycles' TextureMapping, as blender/shader.cpp
    get_tex_mapping syncs it): Point, Texture, Vector and Normal types with translation,
    rotation and scale, remapped and dropped axes, on procedural and image textures, as
    emission on six tiles."""
    sc = mrs.new_empty_file()
    grid = bpy.data.images.new("Grid", 256, 256)
    grid.generated_type = "COLOR_GRID"

    def tile(name, loc, setup):
        bpy.ops.mesh.primitive_plane_add(size=1.8, location=loc)
        ob = bpy.context.object
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        em = nt.nodes.new("ShaderNodeEmission")
        tex = setup(nt)
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        ob.data.materials.append(m)

    def checker(nt):
        t = nt.nodes.new("ShaderNodeTexChecker")
        t.inputs["Scale"].default_value = 3.0
        tm = t.texture_mapping
        tm.vector_type = "POINT"
        tm.translation = (0.2, 0.1, 0.0)
        tm.rotation = (0.0, 0.0, math_radians(25))
        tm.scale = (1.5, 0.7, 1.0)
        return t

    def gradient(nt):
        t = nt.nodes.new("ShaderNodeTexGradient")
        t.gradient_type = "LINEAR"
        tm = t.texture_mapping
        tm.mapping_x = "Y"        # the gradient runs along Y
        tm.mapping_y = "NONE"
        return t

    def wave(nt):
        t = nt.nodes.new("ShaderNodeTexWave")
        t.inputs["Scale"].default_value = 4.0
        tm = t.texture_mapping
        tm.vector_type = "TEXTURE"
        tm.translation = (0.3, 0.0, 0.0)
        tm.rotation = (0.0, 0.0, math_radians(-40))
        tm.scale = (2.0, 2.0, 2.0)
        return t

    def noise_vec(nt):
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = 3.0
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], t.inputs["Vector"])
        tm = t.texture_mapping
        tm.vector_type = "VECTOR"
        tm.translation = (5.0, 5.0, 5.0)   # ignored for vectors
        tm.rotation = (math_radians(30), 0.0, math_radians(60))
        tm.scale = (1.0, 3.0, 1.0)
        return t

    def normal_magic(nt):
        t = nt.nodes.new("ShaderNodeTexMagic")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Normal"], t.inputs["Vector"])
        tm = t.texture_mapping
        tm.vector_type = "NORMAL"
        tm.rotation = (math_radians(50), math_radians(20), 0.0)
        tm.scale = (0.5, 2.0, 1.0)
        return t

    def image(nt):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = grid
        t.interpolation = "Closest"
        tm = t.texture_mapping
        tm.vector_type = "POINT"
        tm.rotation = (0.0, 0.0, math_radians(15))
        tm.scale = (2.0, 1.5, 1.0)
        tm.mapping_z = "NONE"
        return t

    for i, (name, f) in enumerate((("Checker", checker), ("Gradient", gradient), ("Wave", wave),
                                   ("NoiseVec", noise_vec), ("MagicNormal", normal_magic), ("Image", image))):
        tile(name, ((i % 3 - 1) * 2.0, (1 - i // 3) * 2.0 - 1.0, 0.0), f)
    world(sc, (0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0.0, 0.0, 6.0), rotation=(0, 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = 6.4
    return finish(sc, (400, 270), 64)


def _write_png(path, w, h, fn):
    """A small RGB PNG of pixel colours fn(x, y) in 0..1 (rows from the top)."""
    import struct
    import zlib
    raw = b"".join(b"\0" + bytes(int(round(255 * c)) for x in range(w) for c in fn(x, y)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def build_image_tiles():
    """UDIM tiles, image sequences and movies (Cycles' kernel_image_udim_map and
    image_user_file_path): a plane over tiles 1001, 1002 and a missing 1003 (magenta), a
    cyclic three-frame sequence at scene frame 5 (its frame 2), and a movie at its frame 1."""
    sc = mrs.new_empty_file()
    d = ROOT / "images"
    def checker(c):
        return lambda x, y: c if (x // 4 + y // 4) % 2 == 0 else (1.0, 1.0, 1.0)
    _write_png(d / "tiles.1001.png", 16, 16, checker((0.9, 0.1, 0.1)))
    _write_png(d / "tiles.1002.png", 16, 16, checker((0.1, 0.8, 0.2)))
    for i, c in enumerate(((0.9, 0.6, 0.1), (0.2, 0.3, 0.9), (0.7, 0.1, 0.8))):
        _write_png(d / f"seq_{i + 1:03d}.png", 16, 16, checker(c))
    movie = d / "movie.mkv"
    if not movie.exists():   # Blender's own encoder: three frames, the first a cyan checker
        tmp = bpy.data.scenes.new("movie")
        tmp.render.resolution_x, tmp.render.resolution_y, tmp.render.resolution_percentage = 16, 16, 100
        tmp.frame_start, tmp.frame_end = 1, 3
        tmp.view_settings.view_transform = "Standard"
        frames = []
        for i, c in enumerate(((0.1, 0.8, 0.8), (0.9, 0.9, 0.1), (0.5, 0.5, 0.5))):
            f = d / f"movie_src{i + 1}.png"
            _write_png(f, 16, 16, checker(c))
            frames.append(f)
        st = tmp.sequence_editor_create().strips.new_image("s", str(frames[0]), channel=1, frame_start=1)
        for f in frames[1:]:
            st.elements.append(f.name)
        st.frame_final_duration = 3
        tmp.render.image_settings.media_type = "VIDEO"
        tmp.render.image_settings.file_format = "FFMPEG"
        tmp.render.ffmpeg.format = "MKV"
        tmp.render.ffmpeg.codec = "FFV1"
        tmp.render.filepath = str(d / "movie_")
        bpy.ops.render.render(animation=True, scene=tmp.name)
        (d / "movie_0001-0003.mkv").rename(movie)
        for f in frames:
            f.unlink()
        bpy.data.scenes.remove(tmp)

    def plane(name, loc, img, setup_user=None, u_scale=1.0):
        bpy.ops.mesh.primitive_plane_add(size=1.8, location=loc)
        ob = bpy.context.object
        if u_scale != 1.0:
            # Vertices inside every tile: Cycles loads only the UDIM tiles the mesh's UV
            # corners fall in (Attribute::get_uv_tiles in final renders).
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.subdivide(number_cuts=5)
            bpy.ops.object.mode_set(mode="OBJECT")
            for l in ob.data.uv_layers.active.data:
                l.uv = (l.uv[0] * u_scale, l.uv[1])
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        em = nt.nodes.new("ShaderNodeEmission")
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        t.interpolation = "Closest"
        if setup_user:
            setup_user(t.image_user)
        nt.links.new(t.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        ob.data.materials.append(m)

    # Blender's own UDIM detection (Image > Open), which finds tiles 1001 and 1002 on disk.
    bpy.ops.image.open(filepath=str(d / "tiles.1001.png"), use_udim_detecting=True)
    tiles = bpy.data.images["tiles.<UDIM>.png"]
    assert tiles.source == "TILED" and len(tiles.tiles) == 2, (tiles.source, len(tiles.tiles))
    plane("Tiles", (-2.0, 0.0, 0.0), tiles, u_scale=3.0)

    seq = bpy.data.images.load(str(d / "seq_001.png"))
    seq.source = "SEQUENCE"
    seq.filepath = "//../images/seq_001.png"
    def seq_user(u):
        u.frame_duration = 3
        u.frame_start = 1
        u.use_cyclic = True
    plane("Sequence", (0.0, 0.0, 0.0), seq, seq_user)

    mov = bpy.data.images.load(str(movie))
    mov.source = "MOVIE"
    mov.filepath = "//../images/movie.mkv"
    def mov_user(u):
        u.frame_duration = 3
        u.frame_start = 5       # scene frame 5 is the movie's frame 1
    plane("Movie", (2.0, 0.0, 0.0), mov, mov_user)
    world(sc, (0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0.0, 0.0, 6.0))
    sc.camera = bpy.context.object
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = 6.2
    sc.frame_set(5)
    return finish(sc, (400, 140), 16)


def build_image_colorspaces():
    """Image colour spaces other than sRGB/Linear Rec.709/Non-Color (Cycles converts the
    pixels to scene linear through OCIO as it loads them): byte PNGs in wide-gamut, gamma and
    log spaces and a float EXR in ACEScg, each on an emissive tile."""
    sc = mrs.new_empty_file()
    d = ROOT / "images"

    def palette(x, y):   # saturated hues across, value down
        import colorsys
        return colorsys.hsv_to_rgb(x / 16.0, 1.0 if y < 8 else 0.5, 1.0 - (y % 8) / 10.0)
    _write_png(d / "palette.png", 16, 16, palette)
    exr = d / "palette_float.exr"
    if not exr.exists():
        import numpy as np
        import OpenEXR
        px = np.array([[(*palette(x, y), 1.0) for x in range(16)] for y in range(16)], np.float32) * 1.5
        with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage},
                          {"RGBA": px}) as f:
            f.write(str(exr))
    spaces = ("Display P3", "Linear Rec.2020", "ACEScg", "Gamma 2.2 Encoded Rec.709", "Filmic Log",
              "Linear Adobe RGB", "ACEScg")
    for i, cs in enumerate(spaces):
        f = exr if i == len(spaces) - 1 else d / "palette.png"
        img = bpy.data.images.load(str(f), check_existing=False)
        img.name = f"pal_{i}"
        img.colorspace_settings.name = cs
        bpy.ops.mesh.primitive_plane_add(size=1.4, location=((i % 4 - 1.5) * 1.6, (0.5 - i // 4) * 1.6, 0.0))
        ob = bpy.context.object
        m = bpy.data.materials.new(f"CS{i}")
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        em = nt.nodes.new("ShaderNodeEmission")
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        t.interpolation = "Closest"
        nt.links.new(t.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        ob.data.materials.append(m)
    world(sc, (0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0.0, 0.0, 6.0))
    sc.camera = bpy.context.object
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = 6.6
    return finish(sc, (400, 200), 256)  # texel edges up to 16x bright: AA noise


def build_emission_sampling():
    """Material Emission Sampling (Cycles' emission_sampling): standing panels that emit from
    both sides onto a floor, each sampled differently - Front, Back, None, Front and Back,
    Automatic strong and weak (0.4: not a light) - and a mirrored Front panel. Only the noise
    may differ; a wrong side would bias one side of a panel."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14.0)
    floor = bpy.context.object
    fm = bpy.data.materials.new("Floor")
    fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1.0)
    fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1.0
    floor.data.materials.append(fm)
    modes = (("FRONT", 3.0), ("BACK", 3.0), ("NONE", 3.0), ("FRONT_BACK", 3.0), ("AUTO", 3.0), ("AUTO", 0.4),
             ("FRONT", 3.0))
    for i, (mode, strength) in enumerate(modes):
        bpy.ops.mesh.primitive_plane_add(size=0.8, location=((i - 3) * 1.5, 0.0, 0.6),
                                         rotation=(math_radians(90), 0.0, math_radians(20 * i)))
        ob = bpy.context.object
        if i == len(modes) - 1:
            ob.scale = (-1.0, 1.0, 1.0)   # mirrored: the world winding is reversed
        m = bpy.data.materials.new(f"Emit{i}_{mode}")
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (1.0, 0.6 + 0.05 * i, 0.3, 1.0)
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        m.cycles.emission_sampling = mode
        ob.data.materials.append(m)
    world(sc, (0.02, 0.02, 0.02))
    bpy.ops.object.camera_add(location=(0.0, -11.0, 6.0), rotation=(math_radians(60), 0.0, 0.0))
    sc.camera = bpy.context.object
    return finish(sc, (400, 224), 1024)   # even: a half-size render keeps the aspect


def build_world_volume(graph):
    """The world's Volume output (Cycles' background volume shader): every camera path starts
    in the medium and the background behind it is lost. graph False: a constant Principled
    Volume (the homogeneous path); True: Volume Scatter plus Volume Absorption (a node-graph
    medium). An area and a spot light, two diffuse objects on a floor."""
    sc = mrs.new_empty_file()
    def diffuse(name, color):
        m = bpy.data.materials.new(name)
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*color, 1.0)
        b.inputs["Roughness"].default_value = 0.8
        return m
    bpy.ops.mesh.primitive_plane_add(size=12.0)
    bpy.context.object.data.materials.append(diffuse("Floor", (0.6, 0.6, 0.6)))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(-1.0, 0.5, 0.7))
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(diffuse("Red", (0.8, 0.15, 0.1)))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.2, 1.2, 0.5), rotation=(0, 0, math_radians(30)))
    bpy.context.object.data.materials.append(diffuse("Blue", (0.1, 0.3, 0.8)))
    bpy.ops.object.light_add(type="AREA", location=(-2.0, -1.0, 3.5), rotation=(math_radians(30), 0, 0))
    bpy.context.object.data.energy = 300.0
    bpy.context.object.data.size = 1.0
    bpy.ops.object.light_add(type="SPOT", location=(2.5, -1.5, 3.0), rotation=(math_radians(35), math_radians(25), 0))
    bpy.context.object.data.energy = 600.0
    bpy.context.object.data.spot_size = math_radians(35)
    world(sc, (0.3, 0.4, 0.6))   # lost behind the medium, as in Cycles
    nt = sc.world.node_tree
    out = nt.nodes["World Output"]
    if graph:
        scat = nt.nodes.new("ShaderNodeVolumeScatter")
        scat.inputs["Color"].default_value = (0.9, 0.85, 0.8, 1.0)
        scat.inputs["Density"].default_value = 0.06
        scat.inputs["Anisotropy"].default_value = 0.4
        absn = nt.nodes.new("ShaderNodeVolumeAbsorption")
        absn.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1.0)
        absn.inputs["Density"].default_value = 0.02
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(scat.outputs[0], add.inputs[0])
        nt.links.new(absn.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Volume"])
    else:
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Color"].default_value = (0.8, 0.8, 0.9, 1.0)
        pv.inputs["Density"].default_value = 0.05
        pv.inputs["Anisotropy"].default_value = 0.2
        pv.inputs["Absorption Color"].default_value = (0.2, 0.2, 0.2, 1.0)
        nt.links.new(pv.outputs[0], out.inputs["Volume"])
    bpy.ops.object.camera_add(location=(0.0, -7.0, 2.6), rotation=(math_radians(76), 0.0, 0.0))
    sc.camera = bpy.context.object
    out_sc = finish(sc, (400, 240), 512)
    sc.cycles.volume_bounces = 2
    return out_sc


def _diffuse(name, color, roughness=0.8):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = roughness
    return m


def _emitter(name, color, strength):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    b.inputs["Emission Color"].default_value = (*color, 1.0)
    b.inputs["Emission Strength"].default_value = strength
    return m


def _link_collection(name, members):
    """A light/shadow linking collection: members are (object, "INCLUDE" or "EXCLUDE")."""
    coll = bpy.data.collections.new(name)
    for ob, state in members:
        coll.objects.link(ob)
    states = dict((o.name, st) for o, st in members)
    for co, ob in zip(coll.collection_objects, coll.objects):
        co.light_linking.link_state = states[ob.name]
    return coll


def build_light_linking():
    """Light linking (Cycles' receiver sets): an area light that lights only the sphere
    (Include), a point light that lights all but the cube (Exclude), and an emissive panel
    that lights all but the floor; a glossy floor, so BSDF-sampled rays meet the lights too."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14.0)
    floor = bpy.context.object
    floor.data.materials.append(_diffuse("Floor", (0.6, 0.6, 0.6), 0.35))
    ball = sphere("Ball", (-1.4, 0.3, 0.7), 0.7, _diffuse("Red", (0.8, 0.15, 0.1)))
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(1.4, 0.5, 0.6), rotation=(0, 0, math_radians(25)))
    cube = bpy.context.object
    cube.data.materials.append(_diffuse("Blue", (0.1, 0.3, 0.8)))
    bpy.ops.mesh.primitive_cylinder_add(radius=0.4, depth=1.4, location=(0.0, -0.6, 0.7))
    bpy.context.object.data.materials.append(_diffuse("Green", (0.2, 0.7, 0.25)))
    bpy.ops.object.light_add(type="AREA", location=(-1.5, -1.0, 3.5), rotation=(math_radians(20), 0, 0))
    area = bpy.context.object
    area.data.energy = 400.0
    area.data.color = (1.0, 0.8, 0.6)
    area.light_linking.receiver_collection = _link_collection("AreaReceivers", [(ball, "INCLUDE")])
    bpy.ops.object.light_add(type="POINT", location=(2.0, -1.5, 3.0))
    point = bpy.context.object
    point.data.energy = 500.0
    point.data.shadow_soft_size = 0.25
    point.data.color = (0.6, 0.8, 1.0)
    point.light_linking.receiver_collection = _link_collection("PointReceivers", [(cube, "EXCLUDE")])
    bpy.ops.mesh.primitive_plane_add(size=1.6, location=(0.0, 2.6, 1.2), rotation=(math_radians(90), 0, 0))
    panel = bpy.context.object
    panel.data.materials.append(_emitter("Panel", (0.5, 1.0, 0.6), 6.0))
    panel.light_linking.receiver_collection = _link_collection("PanelReceivers", [(floor, "EXCLUDE")])
    world(sc, (0.03, 0.03, 0.04))
    bpy.ops.object.camera_add(location=(0.0, -7.5, 3.4), rotation=(math_radians(72), 0.0, 0.0))
    sc.camera = bpy.context.object
    return finish(sc, (400, 240), 1024)


def build_shadow_linking():
    """Shadow linking (Cycles' blocker sets): an area light that only plane B shadows (Include:
    plane A and the sphere let its light through), a sun the sphere does not shadow (Exclude),
    and an emissive ball plane A does not shadow. A glossy floor, so BSDF-sampled rays reach the
    shadow-linked emitters (Cycles' dedicated light pass)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14.0)
    bpy.context.object.data.materials.append(_diffuse("Floor", (0.6, 0.6, 0.6), 0.3))
    ball = sphere("Ball", (0.0, 0.6, 0.6), 0.6, _diffuse("Red", (0.8, 0.15, 0.1)))
    bpy.ops.mesh.primitive_plane_add(size=1.6, location=(-1.1, 0.0, 2.0))
    plane_a = bpy.context.object
    plane_a.name = "PlaneA"
    plane_a.data.materials.append(_diffuse("PlaneA", (0.7, 0.7, 0.2)))
    bpy.ops.mesh.primitive_plane_add(size=1.6, location=(1.1, 0.0, 2.0))
    plane_b = bpy.context.object
    plane_b.name = "PlaneB"
    plane_b.data.materials.append(_diffuse("PlaneB", (0.2, 0.7, 0.7)))
    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, 4.0))
    area = bpy.context.object
    area.data.energy = 500.0
    area.data.size = 1.0
    area.light_linking.blocker_collection = _link_collection("AreaBlockers", [(plane_b, "INCLUDE")])
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(40), 0.0, math_radians(-30)))
    sun = bpy.context.object
    sun.data.energy = 1.5
    sun.data.angle = math_radians(6)
    sun.light_linking.blocker_collection = _link_collection("SunBlockers", [(ball, "EXCLUDE")])
    glow = sphere("Glow", (-1.1, 0.2, 3.0), 0.25, _emitter("Glow", (1.0, 0.6, 0.3), 30.0))
    glow.light_linking.blocker_collection = _link_collection("GlowBlockers", [(plane_a, "EXCLUDE")])
    world(sc, (0.02, 0.02, 0.03))
    bpy.ops.object.camera_add(location=(0.0, -7.0, 4.5), rotation=(math_radians(62), 0.0, 0.0))
    sc.camera = bpy.context.object
    return finish(sc, (400, 240), 1024)


def build_fast_gi(method):
    """Fast GI (Cycles' AO bounces): method REPLACE ends paths after one bounce with AO-distance
    rays that see the world scaled by the AO Factor; ADD adds an AO ray's world-coloured light at
    every diffuse vertex. A corner of two walls and a floor, a sun, two objects (one with its own
    AO Distance)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=10.0)
    bpy.context.object.data.materials.append(_diffuse("Floor", (0.7, 0.7, 0.7)))
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 3.0, 5.0), rotation=(math_radians(90), 0, 0))
    bpy.context.object.data.materials.append(_diffuse("Back", (0.75, 0.6, 0.5)))
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(-3.0, 0.0, 5.0), rotation=(0, math_radians(90), 0))
    bpy.context.object.data.materials.append(_diffuse("Side", (0.5, 0.65, 0.75)))
    sphere("Ball", (-1.2, 1.0, 0.8), 0.8, _diffuse("Red", (0.8, 0.2, 0.15)))
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(1.0, 0.5, 0.6), rotation=(0, 0, math_radians(20)))
    bpy.context.object.data.materials.append(_diffuse("White", (0.85, 0.85, 0.85)))
    bpy.context.object.cycles.ao_distance = 0.4
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(50), 0.0, math_radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.4, 0.5, 0.7))
    sc.world.light_settings.ao_factor = 0.8
    sc.world.light_settings.distance = 1.5
    bpy.ops.object.camera_add(location=(1.5, -6.0, 3.0), rotation=(math_radians(72), 0.0, math_radians(12)))
    sc.camera = bpy.context.object
    out = finish(sc, (400, 240), 512)
    sc.cycles.use_fast_gi = True
    sc.cycles.fast_gi_method = method
    sc.cycles.ao_bounces_render = 1
    return out


def build_world_override(sky):
    """A view layer's World Override (sky True), or its Environment filter off (sky False: no
    world light, background or medium at all; Cycles' default_empty background)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12.0)
    bpy.context.object.data.materials.append(_diffuse("Floor", (0.6, 0.6, 0.6)))
    sphere("Ball", (0.0, 0.0, 0.8), 0.8, _diffuse("Red", (0.8, 0.2, 0.15)))
    bpy.ops.object.light_add(type="AREA", location=(1.5, -1.5, 3.0), rotation=(math_radians(30), math_radians(20), 0))
    bpy.context.object.data.energy = 200.0
    world(sc, (0.9, 0.5, 0.2))  # the scene's world: never seen
    vl = sc.view_layers[0]
    if sky:
        w2 = bpy.data.worlds.new("Override")
        w2.node_tree.nodes["Background"].inputs["Color"].default_value = (0.2, 0.45, 0.8, 1.0)
        vl.world_override = w2
    else:
        vl.use_sky = False
    bpy.ops.object.camera_add(location=(0.0, -6.0, 2.5), rotation=(math_radians(75), 0.0, 0.0))
    sc.camera = bpy.context.object
    return finish(sc, (320, 192), 256)


def build_attribute_types():
    """Attribute nodes of type Object, Instancer and View Layer (Cycles' object attributes,
    blender/object.cpp lookup_instance_property, and resolve_view_layer_attributes): each sphere's
    base colour reads Color, its roughness Fac and its alpha Alpha."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def attr_material(name, kind, attr):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = kind
        a.attribute_name = attr
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
        nt.links.new(a.outputs["Fac"], b.inputs["Roughness"])
        nt.links.new(a.outputs["Alpha"], b.inputs["Alpha"])
        return m

    def ball(name, x, y, mat, r=0.55):
        return sphere(name, (x, y, r), r, mat)

    # Object: a custom colour, an RNA path (the object colour), a mesh data property, a custom
    # property by its RNA path, an integer, and a name nothing has (alpha 0: invisible).
    o = ball("CustomTint", -5.0, 0.0, attr_material("ObjTint", "OBJECT", "tint"))
    o["tint"] = [0.9, 0.4, 0.1]
    o = ball("ObjColor", -3.6, 0.0, attr_material("ObjColor", "OBJECT", "color"))
    o.color = (0.1, 0.6, 0.9, 0.7)
    o = ball("DataTint", -2.2, 0.0, attr_material("DataTint", "OBJECT", "data_tint"))
    o.data["data_tint"] = [0.2, 0.8, 0.3, 1.0]
    o = ball("PathTint", -0.8, 0.0, attr_material("PathTint", "OBJECT", '["path_tint"]'))
    o["path_tint"] = 0.35
    o = ball("Missing", 0.6, 0.0, attr_material("Missing", "OBJECT", "nothing"))

    # Instancer: two collection instances of one sphere (each empty has its own tint; the
    # sphere's own tint is under them), and a sphere instanced by nobody (its own tint).
    m = attr_material("InstTint", "INSTANCER", "itint")
    src = ball("InstSrc", 0, 0, m, 0.45)
    src["itint"] = [0.5, 0.5, 0.5]
    coll = bpy.data.collections.new("InstColl")
    sc.collection.objects.unlink(src)
    coll.objects.link(src)
    src.location = (0, 0, 0.45)
    for i, tint in enumerate(([0.95, 0.2, 0.2], [0.2, 0.3, 0.95])):
        e = bpy.data.objects.new(f"Instancer{i}", None)
        e.instance_type = "COLLECTION"
        e.instance_collection = coll
        e.location = (2.0 + 1.2 * i, 0.0, 0.0)
        e["itint"] = tint
        sc.collection.objects.link(e)
    alone = ball("NotInstanced", 4.6, 0.0, m, 0.45)
    alone["itint"] = [0.9, 0.9, 0.2]

    # Instancer: Geometry Nodes instances with a random colour per instance ("ia", instance
    # domain), on a line of five points; the instancer's own "ia" property is shadowed by it.
    me = bpy.data.meshes.new("GNBase")
    me.from_pydata([(0, 0, 0)], [], [])
    g = bpy.data.objects.new("GNInstancer", me)
    g["ia"] = [0.0, 1.0, 0.0]
    g.location = (-4.0, 2.4, 0.4)
    sc.collection.objects.link(g)
    t = bpy.data.node_groups.new("GNInst", "GeometryNodeTree")
    t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = t.nodes, t.links
    go = N.new("NodeGroupOutput")
    line = N.new("GeometryNodeMeshLine")
    line.inputs["Count"].default_value = 6
    line.inputs["Offset"].default_value = (1.4, 0.0, 0.0)
    pts = N.new("GeometryNodeMeshToPoints")
    ico = N.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 0.4
    ico.inputs["Subdivisions"].default_value = 3
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = attr_material("GNTint", "INSTANCER", "ia")
    sh = N.new("GeometryNodeSetShadeSmooth")
    iop = N.new("GeometryNodeInstanceOnPoints")
    rnd = N.new("FunctionNodeRandomValue")
    rnd.data_type = "FLOAT_VECTOR"
    rnd.inputs["Seed"].default_value = 3
    st = N.new("GeometryNodeStoreNamedAttribute")
    st.data_type = "FLOAT_COLOR"
    st.domain = "INSTANCE"
    st.inputs["Name"].default_value = "ia"
    L.new(line.outputs[0], pts.inputs[0])
    L.new(ico.outputs["Mesh"], sh.inputs[0])
    L.new(sh.outputs[0], sm.inputs[0])
    L.new(pts.outputs[0], iop.inputs["Points"])
    L.new(sm.outputs[0], iop.inputs["Instance"])
    L.new(iop.outputs[0], st.inputs[0])
    L.new(rnd.outputs["Value"], st.inputs["Value"])
    L.new(st.outputs[0], go.inputs[0])
    g.modifiers.new("GN", "NODES").node_group = t

    # View Layer: a colour on the view layer, one on the scene, one on the world, and a scene
    # RNA path (the frame, folded to a constant), each on its own sphere.
    sc.view_layers[0]["vl_tint"] = [0.8, 0.2, 0.6]
    sc["sc_tint"] = [0.3, 0.9, 0.7, 0.8]
    world(sc, (0.2, 0.22, 0.25))
    sc.world["wo_tint"] = 0.45
    for i, nm in enumerate(("vl_tint", "sc_tint", "wo_tint")):
        ball(f"VL{i}", -4.0 + 1.5 * i, -2.2, attr_material(f"VL_{nm}", "VIEW_LAYER", nm), 0.5)
    m = bpy.data.materials.new("VLFrame")
    nt = m.node_tree
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_type = "VIEW_LAYER"
    a.attribute_name = "frame_current"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.1
    nt.links.new(a.outputs["Fac"], mul.inputs[0])
    nt.links.new(mul.outputs[0], nt.nodes["Principled BSDF"].inputs["Metallic"])
    ball("VLFrame", 0.5, -2.2, m, 0.5)
    sc.frame_set(7)

    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(40), math_radians(-20), math_radians(30)))
    bpy.context.object.data.energy = 3.0
    bpy.ops.object.camera_add(location=(0.0, -12.0, 5.5), rotation=(math_radians(70), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (480, 270), 256)


def build_node_inlining():
    """Nodes Blender's inliner resolves before Cycles syncs a tree (inline_shader_node_tree)
    and the function nodes Cycles runs: one sphere each."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=16, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def new(name):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        return m, nt, nt.nodes, nt.links, nt.nodes["Principled BSDF"], nt.nodes["Material Output"]

    def noise(N, L, scale=4.0):
        tc = N.new("ShaderNodeTexCoord")
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        return tc, nz

    def math(N, L, op, a, b=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    def imath(N, L, op, a, b=None):
        n = N.new("FunctionNodeIntegerMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, int):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]

    mats = []

    # Integer, Boolean Math and Get Vector Component on varying values; a Switch on a varying
    # condition (two Mix nodes in Cycles).
    m, nt, N, L, bsdf, out = new("IntBool")
    tc, nz = noise(N, L)
    r = imath(N, L, "FLOORED_MODULO", math(N, L, "MULTIPLY", nz.outputs["Fac"], 10.0), 3)
    gvc = N.new("FunctionNodeGetVectorComponent")
    L.new(tc.outputs["Generated"], gvc.inputs["Vector"])
    L.new(r, gvc.inputs["Index"])
    bm = N.new("FunctionNodeBooleanMath")
    bm.operation = "XOR"
    L.new(math(N, L, "SUBTRACT", nz.outputs["Fac"], 0.5), bm.inputs[0])
    L.new(imath(N, L, "SUBTRACT", r, 1), bm.inputs[1])
    sw = N.new("GeometryNodeSwitch")
    sw.input_type = "RGBA"
    sw.inputs["False"].default_value = (0.9, 0.2, 0.1, 1)
    sw.inputs["True"].default_value = (0.1, 0.3, 0.9, 1)
    L.new(bm.outputs[0], sw.inputs["Switch"])
    L.new(sw.outputs[0], bsdf.inputs["Base Color"])
    L.new(math(N, L, "MULTIPLY", gvc.outputs[0], 0.8, clamp=True), bsdf.inputs["Roughness"])
    mats.append(m)

    # A constant Switch between shaders; a Warning (reported, not rendered).
    m, nt, N, L, bsdf, out = new("ConstSwitch")
    b = N.new("FunctionNodeInputBool")
    b.boolean = True
    d = N.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.9, 0.1, 0.1, 1)
    g = N.new("ShaderNodeBsdfMetallic")
    g.inputs["Roughness"].default_value = 0.3
    sw = N.new("GeometryNodeSwitch")
    sw.input_type = "SHADER"
    L.new(b.outputs[0], sw.inputs["Switch"])
    L.new(d.outputs[0], sw.inputs["False"])
    L.new(g.outputs[0], sw.inputs["True"])
    L.new(sw.outputs[0], out.inputs["Surface"])
    w = N.new("GeometryNodeWarning")
    w.warning_type = "INFO"
    w.inputs["Message"].default_value = "inlining test"
    L.new(b.outputs[0], w.inputs["Show"])
    mats.append(m)

    # Index Switch on a varying index (a chain of Mix nodes).
    m, nt, N, L, bsdf, out = new("IndexSwitch")
    tc, nz = noise(N, L, 3.0)
    isw = N.new("GeometryNodeIndexSwitch")
    isw.data_type = "RGBA"
    isw.index_switch_items.new()
    isw.index_switch_items.new()
    cols = ((0.9, 0.1, 0.1, 1), (0.1, 0.9, 0.1, 1), (0.1, 0.1, 0.9, 1), (0.9, 0.9, 0.1, 1))
    items = [s for s in isw.inputs if s.type == "RGBA"]
    for s, c in zip(items, cols):
        s.default_value = c
    L.new(imath(N, L, "MODULO", math(N, L, "MULTIPLY", nz.outputs["Fac"], 8.0), 5), isw.inputs["Index"])
    L.new(isw.outputs[0], bsdf.inputs["Base Color"])
    mats.append(m)

    # Menu Switch (constant menu) and Enable Output on a varying condition.
    m, nt, N, L, bsdf, out = new("MenuEnable")
    tc, nz = noise(N, L, 5.0)
    ms = N.new("GeometryNodeMenuSwitch")
    ms.data_type = "RGBA"
    ms.enum_items.new("C")
    ms.inputs["Menu"].default_value = "B"
    for s, c in zip([s for s in ms.inputs if s.type == "RGBA"], cols):
        s.default_value = c
    en = N.new("NodeEnableOutput")
    en.data_type = "RGBA"
    L.new(math(N, L, "GREATER_THAN", nz.outputs["Fac"], 0.5), en.inputs["Enable"])
    L.new(ms.outputs[0], en.inputs["Value"])
    L.new(en.outputs[0], bsdf.inputs["Base Color"])
    L.new(ms.outputs[2], bsdf.inputs["Metallic"])  # the B item's Boolean
    mats.append(m)

    # A repeat zone: 2*3 iterations of colour = colour * 0.8 + iteration * 0.04.
    m, nt, N, L, bsdf, out = new("Repeat")
    ck = N.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 6.0
    ck.inputs["Color1"].default_value = (0.1, 0.5, 0.9, 1)
    ck.inputs["Color2"].default_value = (0.05, 0.05, 0.05, 1)
    ri = N.new("GeometryNodeRepeatInput")
    ro = N.new("GeometryNodeRepeatOutput")
    ri.pair_with_output(ro)
    ro.repeat_items.new("RGBA", "Color")
    L.new(imath(N, L, "MULTIPLY", 2, 3), ri.inputs["Iterations"])
    L.new(ck.outputs["Color"], ri.inputs["Color"])
    ma = N.new("ShaderNodeVectorMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = (0.8, 0.8, 0.8)
    L.new(ri.outputs["Color"], ma.inputs[0])
    L.new(math(N, L, "MULTIPLY", ri.outputs["Iteration"], 0.04), ma.inputs[2])
    L.new(ma.outputs["Vector"], ro.inputs["Color"])
    L.new(ro.outputs["Color"], bsdf.inputs["Base Color"])
    mats.append(m)

    # A closure (tint in, BSDF out) evaluated with a varying tint.
    m, nt, N, L, bsdf, out = new("Closure")
    tc, nz = noise(N, L, 6.0)
    ci = N.new("NodeClosureInput")
    co = N.new("NodeClosureOutput")
    ci.pair_with_output(co)
    co.input_items.new("RGBA", "Tint")
    co.output_items.new("SHADER", "BSDF")
    dif = N.new("ShaderNodeBsdfDiffuse")
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    mix.inputs["B"].default_value = (0.3, 0.9, 0.4, 1)
    L.new(ci.outputs["Tint"], mix.inputs["A"])
    L.new(mix.outputs["Result"], dif.inputs["Color"])
    L.new(dif.outputs[0], co.inputs["BSDF"])
    ev = N.new("NodeEvaluateClosure")
    ev.input_items.new("RGBA", "Tint")
    ev.output_items.new("SHADER", "BSDF")
    L.new(co.outputs[0], ev.inputs["Closure"])
    L.new(nz.outputs["Color"], ev.inputs["Tint"])
    L.new(ev.outputs["BSDF"], out.inputs["Surface"])
    mats.append(m)

    # Bundles: colour and roughness packed and unpacked.
    m, nt, N, L, bsdf, out = new("Bundle")
    ck = N.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 4.0
    cb = N.new("NodeCombineBundle")
    cb.bundle_items.new("RGBA", "Color")
    cb.bundle_items.new("FLOAT", "Rough")
    L.new(ck.outputs["Color"], cb.inputs["Color"])
    cb.inputs["Rough"].default_value = 0.25
    sb = N.new("NodeSeparateBundle")
    sb.bundle_items.new("RGBA", "Color")
    sb.bundle_items.new("FLOAT", "Rough")
    L.new(cb.outputs[0], sb.inputs[0])
    L.new(sb.outputs["Color"], bsdf.inputs["Base Color"])
    L.new(sb.outputs["Rough"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.6
    mats.append(m)

    # A group with Integer and Boolean sockets: Integer Math, a Switch on a group input,
    # Get Vector Component of an Integer-driven index.
    grp = bpy.data.node_groups.new("IntGroup", "ShaderNodeTree")
    grp.interface.new_socket("Count", in_out="INPUT", socket_type="NodeSocketInt")
    grp.interface.new_socket("Flip", in_out="INPUT", socket_type="NodeSocketBool")
    grp.interface.new_socket("Rough", in_out="OUTPUT", socket_type="NodeSocketFloat")
    grp.interface.new_socket("Value", in_out="OUTPUT", socket_type="NodeSocketFloat")
    GN, GL = grp.nodes, grp.links
    gi, go = GN.new("NodeGroupInput"), GN.new("NodeGroupOutput")
    sq = imath(GN, GL, "POWER", gi.outputs["Count"], 2)
    q = math(GN, GL, "DIVIDE", sq, 20.0)
    sw = GN.new("GeometryNodeSwitch")
    sw.input_type = "FLOAT"
    L2 = GL
    L2.new(gi.outputs["Flip"], sw.inputs["Switch"])
    L2.new(q, sw.inputs["False"])
    L2.new(math(GN, GL, "SUBTRACT", 1.0, q), sw.inputs["True"])
    L2.new(sw.outputs[0], go.inputs["Rough"])
    gv = GN.new("FunctionNodeGetVectorComponent")
    gv.inputs["Vector"].default_value = (0.1, 0.6, 0.9)
    L2.new(imath(GN, GL, "MODULO", gi.outputs["Count"], 3), gv.inputs["Index"])
    L2.new(gv.outputs[0], go.inputs["Value"])
    m, nt, N, L, bsdf, out = new("GroupInt")
    gn = N.new("ShaderNodeGroup")
    gn.node_tree = grp
    gn.inputs["Count"].default_value = 2
    gn.inputs["Flip"].default_value = True
    L.new(gn.outputs["Rough"], bsdf.inputs["Roughness"])
    L.new(gn.outputs["Value"], bsdf.inputs["Metallic"])
    bsdf.inputs["Base Color"].default_value = (0.8, 0.5, 0.2, 1)
    mats.append(m)

    for i, m in enumerate(mats):
        x, y = -2.4 + 1.6 * (i % 4), 0.9 - 1.8 * (i // 4)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(x, 0, y), segments=48, ring_count=24)
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(m)
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(50), 0, math_radians(25)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.3, 0.33, 0.38))
    bpy.ops.object.camera_add(location=(0, -8.0, 0), rotation=(math_radians(90), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 40.0
    return finish(sc, (400, 240), 256)


def build_motion_particle_hair():
    """Cycles' deformation motion blur on particle hair (motion curve keys from the particle
    cache at each step, shutter 1 frame around frame 1, camera still): hair on a grid riding an
    animated Wave modifier, hair whose curled children's kink amplitude is animated, and the
    wave grid's twin with Deformation off (sharp, at the frame)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -0.6))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def emitter(name, x, mat, deform=True):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24, size=1.6, location=(x, 0, -0.4))
        ob = bpy.context.object
        ob.name = name
        ob.data.materials.append(material(name + "Skin", (0.6, 0.6, 0.6)))
        ob.data.materials.append(_bsdf_material(name + "Hair", "Diffuse", mat))
        ob.cycles.use_deform_motion = deform
        return ob

    def hair(ob, children):
        ob.modifiers.new("Hair", "PARTICLE_SYSTEM")
        st = ob.particle_systems[0].settings
        st.type = "HAIR"
        st.count = 80
        st.hair_length = 0.6
        st.material = 2
        st.display_step = st.render_step = 3
        st.root_radius, st.tip_radius, st.radius_scale = 1.0, 0.4, 0.03
        st.child_type = children
        if children != "NONE":
            st.child_percent = st.rendered_child_count = 6
            st.kink = "CURL"
            st.kink_frequency = 2.0
        ob.particle_systems[0].seed = 11
        return st

    def wave(ob):
        w = ob.modifiers.new("Wave", "WAVE")
        w.height, w.width, w.speed, w.narrowness = 0.3, 0.8, 0.4, 1.5
        ob.modifiers.move(len(ob.modifiers) - 1, 0)   # before the particle system: hair rides it

    a = emitter("Wave", -1.9, (0.8, 0.15, 0.1))
    hair(a, "NONE")
    wave(a)
    b = emitter("Kink", 0.0, (0.1, 0.25, 0.8))
    st = hair(b, "INTERPOLATED")
    for f, amp in ((0, 0.0), (2, 0.25)):
        st.kink_amplitude = amp
        st.keyframe_insert("kink_amplitude", frame=f)
    for fc in st.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    c = emitter("NoDeform", 1.9, (0.8, 0.7, 0.1), deform=False)
    hair(c, "NONE")
    wave(c)
    sc.cycles_curves.shape = "THICK"
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), math.radians(-20), math.radians(20)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.2, 0.22, 0.26))
    bpy.ops.object.camera_add(location=(0, -5.5, 2.4), rotation=(math.radians(70), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    sc.frame_set(1)
    finish(sc, (320, 200), 2048)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_generated_orco():
    """Cycles' Generated coordinates from the undeformed mesh (ORCO): a cube bent by Simple
    Deform with a checker on Generated, a sphere stretched by a shape key with a noise texture
    (no Vector link: Generated), a grid under a Wave modifier then Subdivision Surface with Add
    Rest Position on (the vertex count changes), and an undeformed sphere for reference."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -1.0))
    bpy.context.object.data.materials.append(material("Floor", (0.7, 0.7, 0.7)))

    def checker_mat(name, scale, generated_link=True):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        ck = nt.nodes.new("ShaderNodeTexChecker")
        ck.inputs["Scale"].default_value = scale
        ck.inputs["Color1"].default_value = (0.9, 0.2, 0.1, 1)
        ck.inputs["Color2"].default_value = (0.1, 0.2, 0.8, 1)
        if generated_link:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nt.links.new(tc.outputs["Generated"], ck.inputs["Vector"])
        nt.links.new(ck.outputs["Color"], b.inputs["Base Color"])
        return m

    def noise_mat(name):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        nz = nt.nodes.new("ShaderNodeTexNoise")       # Vector unlinked: Generated
        nz.inputs["Scale"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.05, 0.4, 0.1, 1)
        ramp.color_ramp.elements[1].color = (0.95, 0.9, 0.3, 1)
        nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        return m

    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(-2.4, 0, -0.2))
    cube = bpy.context.object
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=10)
    bpy.ops.object.mode_set(mode="OBJECT")
    cube.data.materials.append(checker_mat("CubeChecker", 4.0))
    bend = cube.modifiers.new("Bend", "SIMPLE_DEFORM")
    bend.deform_method, bend.deform_axis, bend.angle = "BEND", "Y", math.radians(70)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, segments=48, ring_count=24, location=(-0.6, 0.4, -0.3))
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(noise_mat("BallNoise"))
    ball.shape_key_add(name="Basis")
    k = ball.shape_key_add(name="Stretch")
    for v in k.data:
        v.co = v.co.__class__((v.co.x * 1.7, v.co.y * 0.8, v.co.z * 1.2))
    k.value = 1.0

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=1.8, location=(1.3, 0.2, -0.5))
    grid = bpy.context.object
    grid.data.materials.append(checker_mat("GridChecker", 5.0, generated_link=False))
    wave = grid.modifiers.new("Wave", "WAVE")
    wave.height, wave.width, wave.narrowness = 0.4, 1.0, 1.5
    grid.modifiers.new("Subsurf", "SUBSURF").render_levels = 2
    grid.add_rest_position_attribute = True

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, segments=48, ring_count=24, location=(3.1, -0.3, -0.4))
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(noise_mat("RefNoise"))

    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), math.radians(15), math.radians(25)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.2, 0.22, 0.26))
    bpy.ops.object.camera_add(location=(0.2, -7.0, 3.0), rotation=(math.radians(68), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (360, 220), 1024)


def build_points():
    """Point clouds rendered as spheres (Cycles' PointCloud): a sphere's vertices as points
    (Mesh to Points) coloured by Point Info Random with roughness from Point Info Position, points
    scattered on a scaled, rotated grid with random radii (Set Point Radius) coloured by a stored
    point attribute and Point Info Radius, and glass points (rays leaving a point skip it)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.7, 0.7, 0.7)))

    def points_group(name, scatter, mat):
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        n, ln = ng.nodes, ng.links
        gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        if scatter:
            d = n.new("GeometryNodeDistributePointsOnFaces")
            d.inputs["Density"].default_value = 70.0
            d.inputs["Seed"].default_value = 3
            ln.new(gi.outputs[0], d.inputs["Mesh"])
            rv = n.new("FunctionNodeRandomValue")
            rv.data_type = "FLOAT"
            rv.inputs["Min"].default_value = 0.015
            rv.inputs["Max"].default_value = 0.07
            sr = n.new("GeometryNodeSetPointRadius")
            ln.new(d.outputs["Points"], sr.inputs["Points"])
            ln.new(rv.outputs["Value"], sr.inputs["Radius"])
            st = n.new("GeometryNodeStoreNamedAttribute")
            st.data_type = "FLOAT_VECTOR"
            st.domain = "POINT"
            st.inputs["Name"].default_value = "tint"
            ln.new(sr.outputs[0], st.inputs["Geometry"])
            ln.new(n.new("GeometryNodeInputPosition").outputs[0], st.inputs["Value"])
            out = st.outputs[0]
        else:
            mp = n.new("GeometryNodeMeshToPoints")
            mp.inputs["Radius"].default_value = 0.09 if name == "SpherePoints" else 0.16
            ln.new(gi.outputs[0], mp.inputs["Mesh"])
            out = mp.outputs[0]
        sm = n.new("GeometryNodeSetMaterial")   # points carry no material from the mesh
        sm.inputs["Material"].default_value = mat
        ln.new(out, sm.inputs["Geometry"])
        ln.new(sm.outputs[0], go.inputs[0])
        return ng

    def random_mat():
        m = bpy.data.materials.new("PointRandom")
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        pi = nt.nodes.new("ShaderNodePointInfo")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.9, 0.15, 0.05, 1)
        ramp.color_ramp.elements[1].color = (0.05, 0.3, 0.9, 1)
        nt.links.new(pi.outputs["Random"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(pi.outputs["Position"], sep.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.2, 1.6
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.1, 0.8
        nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
        return m

    def tint_mat():
        m = bpy.data.materials.new("PointTint")
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = "tint"
        pi = nt.nodes.new("ShaderNodePointInfo")
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 12.0
        nt.links.new(pi.outputs["Radius"], mul.inputs[0])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["B"].default_value = (0.95, 0.85, 0.2, 1)
        nt.links.new(mul.outputs[0], mix.inputs["Factor"])
        nt.links.new(at.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
        return m

    def glass_mat():
        m = bpy.data.materials.new("PointGlass")
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = 0.0
        b.inputs["IOR"].default_value = 1.45
        return m

    def gn(ob, ng):
        md = ob.modifiers.new("GN", "NODES")
        md.node_group = ng

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.75, location=(-2.2, 0.2, 0.9))
    ob = bpy.context.object
    gn(ob, points_group("SpherePoints", False, random_mat()))

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=1.6, location=(0.2, 0.3, 0.6),
                                    rotation=(math.radians(-35), math.radians(10), 0))
    ob = bpy.context.object
    ob.scale = (1.3, 1.3, 1.3)
    gn(ob, points_group("Scatter", True, tint_mat()))

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.6, location=(2.3, 0.0, 0.8))
    ob = bpy.context.object
    gn(ob, points_group("GlassPoints", False, glass_mat()))

    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), math.radians(20), math.radians(30)))
    bpy.context.object.data.energy = 3.0
    bpy.context.object.data.angle = math.radians(12)   # a wide sun: its glints in the glass converge
    world(sc, (0.25, 0.27, 0.3))
    bpy.ops.object.camera_add(location=(0.0, -7.5, 3.2), rotation=(math.radians(68), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (360, 220), 1024)



def _attr_emission(name, attr, kind="GEOMETRY", output="Color", strength=1.0):
    """An emission coloured by an Attribute node's output (flat colour, nothing else in it)."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    a = nt.nodes.new("ShaderNodeAttribute")
    a.attribute_type = kind
    a.attribute_name = attr
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = strength
    nt.links.new(a.outputs[output], e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return m


def _vec_emission(name, make):
    """An emission coloured by make(nt): a vector socket."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(make(nt), e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return m


def build_camera_motion(mode):
    """The camera's own motion settings (Cycles' object_motion_steps(camera, camera)): mode
    "steps": a camera swinging on Bezier keys with Motion Steps 3 (nine transforms over the
    shutter, which three would cut short); "off": the camera's Motion Blur off while it moves
    (sharp), a sphere still blurring."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=16, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))
    for i, (x, col) in enumerate(((-2.4, (0.9, 0.2, 0.1)), (0.0, (0.2, 0.7, 0.2)), (2.4, (0.2, 0.3, 0.9)))):
        sphere(f"Ball{i}", (x, 1.0, 0.7), 0.7, _bsdf_material(f"B{i}", "Diffuse", col))
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(40), 0, math_radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.3, 0.35, 0.45))
    bpy.ops.object.camera_add(location=(0, -8.0, 3.5), rotation=(math_radians(72), 0, 0))
    cam = bpy.context.object
    sc.camera = cam
    # A swing out and back within the shutter (frames 0.5 to 1.5): Bezier keys at 0, 1, 2.
    for f, z in ((0, -14.0), (1, 0.0), (2, -14.0)):
        cam.rotation_euler = (math_radians(72), 0, math_radians(z))
        cam.keyframe_insert("rotation_euler", frame=f)
    if mode == "steps":
        cam.cycles.motion_steps = 3
    else:
        cam.cycles.use_motion_blur = False
        ball = bpy.data.objects["Ball1"]
        for f, x in ((0, -0.8), (2, 0.8)):
            ball.location = (x, 1.0, 0.7)
            ball.keyframe_insert("location", frame=f)
    sc.frame_set(1)
    finish(sc, (320, 200), 1024)   # turns motion blur off: set it after
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_velocity_blur():
    """Motion blur from a "velocity" attribute (Cycles' attr_create_motion_from_velocity: three
    steps, the velocity in units per second over the shutter): a grid sheet whose points fly
    apart, a Curves object's strands sweeping sideways, and the sheet's twins with Deformation
    off and with Motion Blur off (both sharp: Cycles uses geometry motion only with both on)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.8, 0.8, 0.8)))

    def sheet(name, x, blur, deform=True):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=1.4, location=(x, 0.0, 1.2),
                                        rotation=(math_radians(70), 0, 0))
        ob = bpy.context.object
        ob.name = name
        ob.data.materials.append(_bsdf_material(name, "Diffuse", (0.85, 0.3, 0.1)))
        me = ob.data
        a = me.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
        for v, d in zip(me.vertices, a.data):
            d.vector = (8.0 * v.co.x, 0.0, 10.0 * v.co.y)
        ob.cycles.use_deform_motion = deform
        ob.cycles.use_motion_blur = blur
        return ob
    sheet("Sheet", -2.4, True)
    sheet("SheetNoDeform", 1.8, True, False)
    sheet("SheetSharp", 3.6, False)
    cv = bpy.data.hair_curves.new("Sweep")
    rows, per = 5, 6
    cv.add_curves([per] * (rows * rows))
    pos = cv.attributes["position"].data
    vel = cv.attributes.new("velocity", "FLOAT_VECTOR", "POINT").data
    k = 0
    for i in range(rows):
        for j in range(rows):
            for p in range(per):
                pos[k].vector = (-0.6 + 0.3 * i, -0.6 + 0.3 * j, 0.25 * p)
                vel[k].vector = (6.0 * p * 0.25, 0.0, 0.0)
                k += 1
    rad = cv.attributes.new("radius", "FLOAT", "POINT").data
    for r in rad:
        r.value = 0.03
    ob = bpy.data.objects.new("Sweep", cv)
    ob.location = (-0.3, -0.5, 0.0)
    ob.data.materials.append(_bsdf_material("Strands", "Diffuse", (0.2, 0.4, 0.9)))
    sc.collection.objects.link(ob)
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(35), 0, math_radians(20)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.3, 0.35, 0.45))
    bpy.ops.object.camera_add(location=(0, -7.5, 3.0), rotation=(math_radians(72), 0, 0))
    sc.camera = bpy.context.object
    sc.frame_set(1)
    finish(sc, (320, 200), 1024)
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 1.0
    return sc


def build_curve_attributes():
    """Attributes on Curves objects (Cycles' attr_create_generic, blender/curves.cpp): a colour
    per point (interpolated along each segment), a value per curve, and a 2D vector per curve
    read as the default UV map (UV Map node, Texture Coordinate UV) and by name."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.5, 0.5, 0.5)))

    def strands(name, x, mats):
        rows, per = 7, 6
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves([per] * (rows * rows))
        pos = cv.attributes["position"].data
        col = cv.attributes.new("pcol", "FLOAT_COLOR", "POINT").data
        val = cv.attributes.new("cval", "FLOAT", "CURVE").data
        suv = cv.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE").data
        rad = cv.attributes.new("radius", "FLOAT", "POINT").data
        k = 0
        for i in range(rows):
            for j in range(rows):
                c = i * rows + j
                val[c].value = c / (rows * rows - 1)
                suv[c].vector = (i / (rows - 1), j / (rows - 1))
                for p in range(per):
                    pos[k].vector = (-0.9 + 0.3 * i, -0.9 + 0.3 * j, 0.3 * p)
                    t = p / (per - 1)
                    col[k].color = (t, 0.2, 1.0 - t, 1.0)
                    rad[k].value = 0.05
                    k += 1
        ob = bpy.data.objects.new(name, cv)
        ob.location = (x, 0.0, 0.0)
        for m in mats:
            ob.data.materials.append(m)
        sc.collection.objects.link(ob)
        return ob
    strands("PointColour", -3.0, [_attr_emission("PCol", "pcol")])
    strands("CurveValue", -1.0, [_attr_emission("CVal", "cval", output="Fac")])

    def uv_node(nt):
        n = nt.nodes.new("ShaderNodeUVMap")
        return n.outputs["UV"]
    strands("DefaultUV", 1.0, [_vec_emission("UVMap", uv_node)])
    strands("NamedUV", 3.0, [_attr_emission("SUV", "surface_uv_coordinate", output="Vector")])
    world(sc, (0.05, 0.05, 0.05))
    bpy.ops.object.camera_add(location=(0, -7.0, 3.2), rotation=(math_radians(70), 0, 0))
    sc.camera = bpy.context.object
    finish(sc, (320, 200), 256)
    return sc


def build_particle_hair_attributes():
    """Particle hair reading its emitter (Cycles' sync_particle_hair): per strand, the default
    UV map, a second UV map by name, a byte colour attribute (sRGB decoded) and Generated (the
    strand's first key in the emitter's texture space); parents on one grid, children on
    another (their UVs and colours from where each child grows)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -0.6))
    bpy.context.object.data.materials.append(material("Floor", (0.4, 0.4, 0.4)))

    def tc_node(out):
        def make(nt):
            return nt.nodes.new("ShaderNodeTexCoord").outputs[out]
        return make

    def uv_named(nt):
        n = nt.nodes.new("ShaderNodeUVMap")
        n.uv_map = "Second"
        return n.outputs["UV"]
    hair_mats = [("UV", _vec_emission("HUV", tc_node("UV"))),
                 ("Second", _vec_emission("HSecond", uv_named)),
                 ("Col", _attr_emission("HCol", "Col")),
                 ("Gen", _vec_emission("HGen", tc_node("Generated")))]

    def emitter(name, x, y, mat, children):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=1.4, location=(x, y, -0.5))
        ob = bpy.context.object
        ob.name = name
        me = ob.data
        second = me.uv_layers.new(name="Second")
        for l in second.data:
            l.uv = (l.uv[1], 1.0 - l.uv[0])
        me.uv_layers[0].active_render = True
        ca = me.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
        for li, loop in enumerate(me.loops):
            co = me.vertices[loop.vertex_index].co
            ca.data[li].color = (0.5 + co.x / 1.4, 0.2, 0.5 + co.y / 1.4, 1.0)
        me.materials.append(material(name + "Skin", (0.3, 0.3, 0.3)))
        me.materials.append(mat)
        ob.modifiers.new("Hair", "PARTICLE_SYSTEM")
        st = ob.particle_systems[0].settings
        st.type = "HAIR"
        st.count = 60
        st.hair_length = 0.5
        st.material = 2
        st.display_step = st.render_step = 2
        st.root_radius, st.tip_radius, st.radius_scale = 1.0, 0.6, 0.05
        st.child_type = children
        if children != "NONE":
            st.child_percent = st.rendered_child_count = 4
        ob.particle_systems[0].seed = 5
        return ob
    for i, (nm, m) in enumerate(hair_mats):
        emitter(nm + "Parents", -3.3 + 2.2 * i, 0.9, m, "NONE")
        emitter(nm + "Children", -3.3 + 2.2 * i, -1.1, m, "INTERPOLATED")
    world(sc, (0.05, 0.05, 0.05))
    bpy.ops.object.camera_add(location=(0, -8.5, 4.5), rotation=(math_radians(62), 0, 0))
    sc.camera = bpy.context.object
    finish(sc, (400, 240), 256)
    return sc


def build_mesh_attribute_domains():
    """Mesh attributes Cycles reads in other ways (blender/mesh.cpp attr_create_generic): an edge
    float and an edge boolean (on the vertices, by Blender's domain interpolation), a quaternion
    (w, x, y, z as a colour), and a 2D integer vector and a matrix (no converter: none)."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.4, 0.4, 0.4)))

    def ball(name, x, mat):
        ob = sphere(name, (x, 0.0, 0.8), 0.8, mat)
        ob.data.materials[0] = mat
        return ob
    a = ball("EdgeFloat", -3.0, _attr_emission("EF", "ef", output="Fac"))
    me = a.data
    ef = me.attributes.new("ef", "FLOAT", "EDGE")
    for e, d in zip(me.edges, ef.data):
        z = 0.5 * (me.vertices[e.vertices[0]].co.z + me.vertices[e.vertices[1]].co.z)
        d.value = 0.5 + 0.6 * z
    b = ball("EdgeBool", -1.0, _attr_emission("EB", "eb", output="Fac"))
    me = b.data
    eb = me.attributes.new("eb", "BOOLEAN", "EDGE")
    for e, d in zip(me.edges, eb.data):
        d.value = (e.index % 7) == 0
    c = ball("Quat", 1.0, _attr_emission("Q", "q"))
    me = c.data
    q = me.attributes.new("q", "QUATERNION", "POINT")
    for v, d in zip(me.vertices, q.data):
        d.value = (0.5 + 0.5 * v.co.z, 0.5 + 0.5 * v.co.x, 0.5 + 0.5 * v.co.y, 0.3)
    d4 = ball("Int2", 3.0, _attr_emission("I2", "i2"))
    me = d4.data
    i2 = me.attributes.new("i2", "INT32_2D", "POINT")
    for d in i2.data:
        d.value = (1, 1)
    world(sc, (0.05, 0.05, 0.05))
    bpy.ops.object.camera_add(location=(0, -7.0, 2.8), rotation=(math_radians(75), 0, 0))
    sc.camera = bpy.context.object
    finish(sc, (320, 160), 256)
    return sc


def build_tangent_uvmaps():
    """Tangents of a UV map other than the render one (Cycles' MikkTSpace per map): a Normal
    Map in tangent space on the second map, and a Tangent node along it, on a sphere and a
    beveled cube whose second map is the first turned a quarter."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.6, 0.6, 0.6)))

    def nmap_material():
        m = bpy.data.materials.new("NMap")
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        b.inputs["Roughness"].default_value = 0.35
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "Second"
        w = nt.nodes.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = 4.0
        nt.links.new(uv.outputs["UV"], w.inputs["Vector"])
        cc = nt.nodes.new("ShaderNodeCombineColor")
        nt.links.new(w.outputs["Fac"], cc.inputs["Red"])
        cc.inputs["Green"].default_value = 0.5
        cc.inputs["Blue"].default_value = 1.0
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.space = "TANGENT"
        nm.uv_map = "Second"
        nm.inputs["Strength"].default_value = 1.0
        nt.links.new(cc.outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], b.inputs["Normal"])
        return m

    def tangent(nt):
        t = nt.nodes.new("ShaderNodeTangent")
        t.direction_type = "UV_MAP"
        t.uv_map = "Second"
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        vm.inputs[1].default_value = (0.5, 0.5, 0.5)
        vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(t.outputs[0], vm.inputs[0])
        return vm.outputs[0]

    def second_map(ob):
        me = ob.data
        s = me.uv_layers.new(name="Second")
        for l in s.data:
            l.uv = (l.uv[1], 1.0 - l.uv[0])
        me.uv_layers[0].active_render = True
    nm = nmap_material()
    tg = _vec_emission("Tangent", tangent)
    second_map(sphere("NMapBall", (-2.2, 0.0, 0.9), 0.9, nm))
    second_map(sphere("TangentBall", (2.2, 0.0, 0.9), 0.9, tg))
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(0.0, 0.3, 0.7))
    cube = bpy.context.object
    cube.data.materials.append(nm)
    second_map(cube)
    bpy.ops.object.light_add(type="AREA", location=(-2.0, -3.0, 4.0), rotation=(math_radians(40), 0, math_radians(-30)))
    bpy.context.object.data.energy = 400.0
    bpy.context.object.data.size = 2.0
    world(sc, (0.1, 0.1, 0.12))
    bpy.ops.object.camera_add(location=(0, -7.0, 3.0), rotation=(math_radians(72), 0, 0))
    sc.camera = bpy.context.object
    finish(sc, (320, 200), 512)
    return sc



def build_smoke_domain():
    """A smoke domain (Cycles' sync_smoke_volume: the Mantaflow grids at the domain's resolution
    in its mesh's texture space): smoke and fire from a sphere, baked for twelve frames into
    tests/scenes/blend/smoke_cache and rendered at frame 12; its material reads density,
    flame (emission) and temperature (blackbody). A second domain sits outside its cache's
    frames (Cycles: empty)."""
    import shutil
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.7, 0.7, 0.7)))
    cache = ROOT / "blend" / "smoke_cache"
    if cache.exists():
        shutil.rmtree(cache)

    def domain(name, x, frames):
        bpy.ops.mesh.primitive_cube_add(size=3.0, location=(x, 0, 1.5))
        dom = bpy.context.object
        dom.name = name
        m = dom.modifiers.new("Fluid", "FLUID")
        m.fluid_type = "DOMAIN"
        d = m.domain_settings
        d.domain_type = "GAS"
        d.resolution_max = 32
        d.cache_type = "ALL"
        d.cache_frame_start, d.cache_frame_end = frames
        d.cache_directory = str(cache / name)
        mat = bpy.data.materials.new(name + "Smoke")
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 4.0
        pv.inputs["Color"].default_value = (0.7, 0.7, 0.75, 1.0)
        pv.inputs["Density Attribute"].default_value = "density"
        pv.inputs["Temperature Attribute"].default_value = "temperature"
        pv.inputs["Blackbody Intensity"].default_value = 0.05
        pv.inputs["Emission Color"].default_value = (1.0, 0.45, 0.1, 1.0)
        fl = nt.nodes.new("ShaderNodeAttribute")
        fl.attribute_name = "flame"
        mm = nt.nodes.new("ShaderNodeMath")
        mm.operation = "MULTIPLY"
        mm.inputs[1].default_value = 3.0
        nt.links.new(fl.outputs["Fac"], mm.inputs[0])
        nt.links.new(mm.outputs[0], pv.inputs["Emission Strength"])
        nt.links.new(pv.outputs[0], out.inputs["Volume"])
        dom.data.materials.append(mat)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.4, location=(x, 0, 0.6))
        fo = bpy.context.object
        fo.name = name + "Flow"
        fm = fo.modifiers.new("Fluid", "FLUID")
        fm.fluid_type = "FLOW"
        fm.flow_settings.flow_type = "BOTH"
        fm.flow_settings.flow_behavior = "INFLOW"
        fo.hide_render = True
        with bpy.context.temp_override(object=dom, active_object=dom, selected_objects=[dom]):
            bpy.ops.fluid.bake_all()
        return dom
    domain("Smoke", -1.6, (1, 12))
    domain("Late", 1.8, (20, 30))   # frame 12 is outside its cache: nothing renders
    bpy.ops.object.light_add(type="SUN", rotation=(math_radians(40), 0, math_radians(30)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.2, 0.25, 0.35))
    bpy.ops.object.camera_add(location=(0, -8.0, 2.5), rotation=(math_radians(82), 0, 0))
    sc.camera = bpy.context.object
    sc.frame_end = 30
    sc.frame_set(12)
    finish(sc, (320, 200), 512)
    return sc


def build_passes():
    """Cycles coverage batch CA3 (docs/PLAN.md 3.15): render passes. Diffuse, glossy, glass and
    emissive objects, a volume cube, lights and the world in light groups, AOV Output nodes
    (colour and value), object and material indices, mist, and every Cycles pass Parhelion
    writes; the reference also renders a multilayer EXR with them (<name>_cycles_half_passes.exr)."""
    sc = mrs.new_empty_file()
    floor = material("Floor", (0.7, 0.7, 0.7))
    floor.pass_index = 3
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, 0))
    bpy.context.object.data.materials.append(floor)
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 5, 3), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(material("Wall", (0.5, 0.55, 0.6)))
    red = material("Red", (0.7, 0.1, 0.08))
    red.pass_index = 7
    nt = red.node_tree
    aov_c = nt.nodes.new("ShaderNodeOutputAOV")
    aov_c.aov_name = "tint"
    aov_c.inputs["Color"].default_value = (0.2, 0.4, 0.6, 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    aov_v = nt.nodes.new("ShaderNodeOutputAOV")
    aov_v.aov_name = "height"
    nt.links.new(sep.outputs["Z"], aov_v.inputs["Value"])
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-2.0, 1.0, 0.6))
    cube = bpy.context.object
    cube.name = "RedCube"
    cube.pass_index = 2
    cube.data.materials.append(red)
    metal = bpy.data.materials.new("Metal")
    pb = metal.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.9, 0.7, 0.4, 1.0)
    pb.inputs["Metallic"].default_value = 1.0
    pb.inputs["Roughness"].default_value = 0.25
    ball = sphere("MetalBall", (0.0, 1.2, 0.8), 0.8, metal)
    ball.pass_index = 4
    glass = bpy.data.materials.new("Glass")
    pg = glass.node_tree.nodes["Principled BSDF"]
    pg.inputs["Transmission Weight"].default_value = 1.0
    pg.inputs["Roughness"].default_value = 0.05
    pg.inputs["IOR"].default_value = 1.45
    sphere("GlassBall", (1.9, -0.2, 0.6), 0.6, glass)
    child = sphere("Child", (0.0, 0.0, 1.0), 0.25, material("Green", (0.1, 0.7, 0.15)))
    child.parent = ball                    # Cryptomatte asset: its parent's name
    glow = sphere("Glow", (-0.9, -1.2, 0.3), 0.3, material("Glow", (1.0, 0.6, 0.2), emit=8.0))
    glow.lightgroup = "lamps"
    vol = bpy.data.materials.new("Fog")
    vnt = vol.node_tree
    for n in list(vnt.nodes):
        vnt.nodes.remove(n)
    vout = vnt.nodes.new("ShaderNodeOutputMaterial")
    pv = vnt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Density"].default_value = 0.6
    vnt.links.new(pv.outputs[0], vout.inputs["Volume"])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.6, 1.6, 0.5))
    bpy.context.object.name = "FogCube"
    bpy.context.object.data.materials.append(vol)
    bpy.ops.object.light_add(type="POINT", location=(1.5, -1.5, 3.5))
    key = bpy.context.object
    key.data.energy, key.data.shadow_soft_size = 600.0, 0.3
    key.lightgroup = "key"
    bpy.ops.object.light_add(type="AREA", location=(-3.0, -2.0, 2.5), rotation=(math.radians(60), 0, math.radians(-50)))
    fill = bpy.context.object
    fill.data.energy, fill.data.size = 200.0, 1.5
    fill.lightgroup = "key"
    world(sc, (0.05, 0.07, 0.12))
    sc.world.lightgroup = "sky"
    ms = sc.world.mist_settings
    ms.start, ms.depth, ms.falloff = 2.0, 12.0, "QUADRATIC"
    bpy.ops.object.camera_add(location=(0.0, -7.0, 2.8), rotation=(math.radians(73), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 30.0
    finish(sc, (400, 300), 1024)
    vl = sc.view_layers[0]
    for prop in ("use_pass_z", "use_pass_mist", "use_pass_normal", "use_pass_uv", "use_pass_object_index",
                 "use_pass_material_index", "use_pass_diffuse_direct", "use_pass_diffuse_indirect",
                 "use_pass_diffuse_color", "use_pass_glossy_direct", "use_pass_glossy_indirect",
                 "use_pass_glossy_color", "use_pass_transmission_direct", "use_pass_transmission_indirect",
                 "use_pass_transmission_color", "use_pass_emit", "use_pass_environment",
                 "use_pass_ambient_occlusion", "use_pass_cryptomatte_object", "use_pass_cryptomatte_material",
                 "use_pass_cryptomatte_asset"):
        setattr(vl, prop, True)
    vl.cycles.use_pass_volume_direct = vl.cycles.use_pass_volume_indirect = True
    for name, kind in (("tint", "COLOR"), ("height", "VALUE")):
        a = vl.aovs.add()
        a.name, a.type = name, kind
    for g in ("key", "lamps", "sky"):
        vl.lightgroups.add(name=g)
    sc["parhelion_passes_reference"] = True   # render(): also a multilayer EXR with every pass
    return sc


def build_mnee():
    """Cycles coverage batch CA5 (docs/PLAN.md 3.15): shadow caustics (MNEE, kernel/mnee.h). A
    floor receiving shadow caustics from a smooth Glass BSDF sphere (two refractions, one
    walk of two vertices) and a rough Principled glass sphere (sampled microfacet normals),
    lit by caustic lights: a sphere point light and an area light with a 40 degree spread; a
    non-caustic spot light as a fill, so both kinds of light meet the casters."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.data.materials.append(material("Floor", (0.75, 0.75, 0.75)))
    floor.cycles.is_caustics_receiver = True
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 4, 3), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(material("Wall", (0.5, 0.55, 0.6)))
    glass = _bsdf_material("Glass", "Glass", (1.0, 1.0, 1.0), Roughness=0.0, IOR=1.5)
    ball = sphere("GlassBall", (-1.0, 0.3, 1.0), 0.8, glass)
    ball.cycles.is_caustics_caster = True
    rough = bpy.data.materials.new("RoughGlass")
    pg = rough.node_tree.nodes["Principled BSDF"]
    pg.inputs["Base Color"].default_value = (0.8, 0.9, 1.0, 1.0)
    pg.inputs["Transmission Weight"].default_value = 1.0
    pg.inputs["Roughness"].default_value = 0.15
    pg.inputs["IOR"].default_value = 1.45
    rb = sphere("RoughBall", (1.3, -0.2, 0.7), 0.6, rough)
    rb.cycles.is_caustics_caster = True
    bpy.ops.object.light_add(type="POINT", location=(0.0, -0.5, 4.0))
    key = bpy.context.object
    key.data.energy, key.data.shadow_soft_size = 500.0, 0.1
    key.data.cycles.is_caustics_light = True
    bpy.ops.object.light_add(type="AREA", location=(2.5, -1.5, 3.5), rotation=(math.radians(25), math.radians(30), 0))
    side = bpy.context.object
    side.data.energy, side.data.size, side.data.spread = 300.0, 0.4, math.radians(40)
    side.data.cycles.is_caustics_light = True
    bpy.ops.object.light_add(type="SPOT", location=(-3.0, -3.0, 4.0), rotation=(math.radians(40), 0, math.radians(-45)))
    fill = bpy.context.object
    fill.data.energy, fill.data.shadow_soft_size, fill.data.spot_size = 150.0, 0.2, math.radians(70)
    world(sc, (0.03, 0.035, 0.05))
    bpy.ops.object.camera_add(location=(0.0, -7.5, 3.4), rotation=(math.radians(68), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 32.0
    finish(sc, (400, 300), 1024)
    return sc


def build_shadow_nodes():
    """Cycles' shadow node mask (KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW: no RAYTRACE nodes):
    two spheres over a floor under a sun, each a Mix of a red Principled and a Transparent BSDF.
    The left mixes by Ambient Occlusion (AO 1 is Transparent): camera rays see it partly red
    (the floor occludes it), shadow rays read AO 1 and pass. The right mixes by 1 - Raycast Is
    Hit (straight down, onto the floor): camera rays see it red, shadow rays read no hit and
    pass. Tracing those nodes for shadow rays would cast both shadows."""
    sc = mrs.new_empty_file()
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    bpy.context.object.data.materials.append(material("Floor", (0.75, 0.75, 0.75)))

    def caster(name, fac):
        m = bpy.data.materials.new(name)
        nt = m.node_tree
        pr = nt.nodes["Principled BSDF"]
        pr.inputs["Base Color"].default_value = (0.8, 0.1, 0.08, 1.0)
        pr.inputs["Roughness"].default_value = 0.5
        t = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(fac(nt), mix.inputs[0])
        nt.links.new(pr.outputs[0], mix.inputs[1])
        nt.links.new(t.outputs[0], mix.inputs[2])
        out = nt.nodes["Material Output"]
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        return m

    def ao(nt):
        a = nt.nodes.new("ShaderNodeAmbientOcclusion")
        a.samples = 8
        a.inputs["Distance"].default_value = 1.5
        return a.outputs["AO"]

    def no_hit(nt):
        r = nt.nodes.new("ShaderNodeRaycast")
        r.inputs["Direction"].default_value = (0.0, 0.0, -1.0)
        r.inputs["Length"].default_value = 10.0
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        sub.inputs[0].default_value = 1.0
        nt.links.new(r.outputs["Is Hit"], sub.inputs[1])
        return sub.outputs[0]

    sphere("AOBall", (-1.4, 0.0, 0.9), 0.8, caster("AOMix", ao))
    sphere("RaycastBall", (1.4, 0.0, 0.9), 0.8, caster("RaycastMix", no_hit))
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(35), math.radians(-20), math.radians(15)))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.05, 0.06, 0.08))
    bpy.ops.object.camera_add(location=(0.0, -7.0, 3.6), rotation=(math.radians(66), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 35.0
    return finish(sc, (400, 240), 1024)


def build_passes_motion():
    """The passes CA3 left (docs/PLAN.md 3.15): Vector with motion blur off (Cycles' MOTION_PASS:
    a cube moving, a monkey turning, a sphere deforming by an animated shape key, the camera
    panning), Shadow Catcher (the floor is a catcher) and Render Time (zero on GPU devices). The
    reference also renders a multilayer EXR with them (<name>_cycles_half_passes.exr)."""
    sc = mrs.new_empty_file()
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    sc.frame_start, sc.frame_end = 1, 10
    sc.frame_set(1)   # mid-animation (keys at -4 and 6): the add-on test renders frame 1
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, 0))
    floor = bpy.context.object
    floor.data.materials.append(material("Floor", (0.7, 0.7, 0.7)))
    floor.is_shadow_catcher = True
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 5, 3), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(material("Wall", (0.5, 0.55, 0.6)))
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-2.0, 0.5, 0.6))
    cube = bpy.context.object
    cube.data.materials.append(material("Red", (0.7, 0.1, 0.08)))
    for f, x in ((-4, -3.0), (6, -0.6)):
        cube.location.x = x
        cube.keyframe_insert("location", index=0, frame=f)
    bpy.ops.mesh.primitive_monkey_add(size=1.2, location=(0.6, 1.2, 0.9))
    monkey = bpy.context.object
    bpy.ops.object.shade_smooth()
    monkey.data.materials.append(material("Gold", (0.8, 0.6, 0.2)))
    for f, r in ((-4, -0.6), (6, 0.9)):
        monkey.rotation_euler.z = r
        monkey.keyframe_insert("rotation_euler", index=2, frame=f)
    ball = sphere("Ball", (2.3, -0.4, 0.7), 0.7, material("Blue", (0.1, 0.3, 0.8)))
    ball.shape_key_add(name="Basis")
    sk = ball.shape_key_add(name="Stretch")
    for v in sk.data:
        v.co.z = v.co.z * 1.8 + 0.3 * v.co.x
    for f, val in ((-4, 0.0), (6, 1.0)):
        sk.value = val
        sk.keyframe_insert("value", frame=f)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(35), math.radians(20), 0))
    bpy.context.object.data.energy = 3.0
    world(sc, (0.15, 0.18, 0.25))
    bpy.ops.object.camera_add(location=(0.0, -7.0, 2.8), rotation=(math.radians(73), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.data.lens = 30.0
    for f, x in ((-4, -0.8), (6, 0.8)):
        sc.camera.location.x = x
        sc.camera.keyframe_insert("location", index=0, frame=f)
    finish(sc, (400, 300), 256)
    sc.render.use_motion_blur = False
    vl = sc.view_layers[0]
    vl.use_pass_vector = True
    vl.cycles.use_pass_shadow_catcher = True
    vl.cycles.pass_render_time = True
    sc["parhelion_passes_reference"] = True   # render(): also a multilayer EXR with every pass
    return sc


BUILDERS = {
    "passes_motion": build_passes_motion,
    "ca1_lights": build_ca1_lights,
    "passes": build_passes,
    "mnee": build_mnee,
    "shadow_nodes": build_shadow_nodes,
    "terminator": build_terminator,
    "film_world": build_film_world,
    "simplify": build_simplify,
    "film_alpha": build_film_alpha,
    "ray_visibility": build_ray_visibility,
    "pano_equirect": lambda: build_pano("EQUIRECTANGULAR", (320, 200),
                                        latitude_min=math.radians(-30), latitude_max=math.radians(60),
                                        longitude_min=math.radians(-90), longitude_max=math.radians(120)),
    "pano_equidistant": lambda: build_pano("FISHEYE_EQUIDISTANT", (320, 200), fisheye_fov=math.radians(200)),
    "pano_equisolid": lambda: build_pano("FISHEYE_EQUISOLID", (200, 300), fisheye_lens=8.0, sensor_fit="VERTICAL"),
    "pano_polynomial": lambda: build_pano("FISHEYE_LENS_POLYNOMIAL", (320, 200)),
    "pano_mirrorball": lambda: build_pano("MIRRORBALL", (256, 256)),
    "pano_cubeface": lambda: build_pano("EQUIANGULAR_CUBEMAP_FACE", (256, 256), texco=True),
    "pano_cylindrical": lambda: build_pano("CENTRAL_CYLINDRICAL", (320, 200), texco=True,
                                           central_cylindrical_range_u_min=math.radians(-100),
                                           central_cylindrical_range_u_max=math.radians(80),
                                           central_cylindrical_range_v_min=-0.5,
                                           central_cylindrical_range_v_max=1.2,
                                           central_cylindrical_radius=1.5),
    "pano_dof": build_pano_dof,
    "pano_clip": lambda: build_pano("EQUIRECTANGULAR", (320, 160), clip=(3.5, 7.0)),
    "ortho": lambda: build_ortho((320, 200), 14.0, texco=True),
    "ortho_fit": lambda: build_ortho((200, 300), 11.0, fit="HORIZONTAL"),
    "ortho_dof": lambda: build_ortho((360, 240), 12.0, dof=True),
    "clip_persp": build_clip_persp,
    "light_nomis": build_light_nomis,
    "cam_shift": lambda: build_shift("PERSP", (320, 200)),
    "cam_shift_ortho": lambda: build_shift("ORTHO", (320, 200), fit="VERTICAL", shift=(-0.15, 0.1)),
    "cam_pixel_aspect": lambda: build_shift("PERSP", (200, 200), shift=(0.1, 0.15), pixel_aspect=(2.0, 1.0)),
    "dof_bone": build_dof_bone,
    "stereo_offaxis": lambda: build_stereo("OFFAXIS", "CENTER"),
    "stereo_toe": lambda: build_stereo("TOE", "CENTER"),
    "stereo_spherical": lambda: build_stereo("OFFAXIS", "CENTER", spherical=True),
    "stereo_pano": lambda: build_stereo("OFFAXIS", "LEFT", kind="PANO", pole=(40.0, 70.0), io=0.3, conv=5.0),
    "multiview": build_multiview,
    "motion": build_motion,
    "motion_rolling": lambda: build_motion(rolling=True, position="START", curve=True),
    "motion_object": build_motion_object,
    "motion_deform": build_motion_deform,
    "motion_curves": build_motion_curves,
    "motion_particle_hair": build_motion_particle_hair,
    "hair_huang": build_hair_huang,
    "eevee_nodes": build_eevee_nodes,
    "image_sources": build_image_sources,
    "node_inlining": build_node_inlining,
    "material_settings": build_material_settings,
    "volume_objects": build_volume_objects,
    "shadow_catcher": lambda: build_shadow_catcher(False),
    "shadow_catcher_alpha": lambda: build_shadow_catcher(True),
    "dispersion": build_dispersion,
    "instancer_info": build_instancer_info,
    "texture_mapping": build_texture_mapping,
    "image_tiles": build_image_tiles,
    "image_colorspaces": build_image_colorspaces,
    "emission_sampling": build_emission_sampling,
    "world_volume": lambda: build_world_volume(False),
    "world_volume_graph": lambda: build_world_volume(True),
    "light_linking": build_light_linking,
    "shadow_linking": build_shadow_linking,
    "fast_gi": lambda: build_fast_gi("REPLACE"),
    "fast_gi_add": lambda: build_fast_gi("ADD"),
    "world_override": lambda: build_world_override(True),
    "environment_off": lambda: build_world_override(False),
    "camera_motion_steps": lambda: build_camera_motion("steps"),
    "camera_motion_off": lambda: build_camera_motion("off"),
    "velocity_blur": build_velocity_blur,
    "curve_attributes": build_curve_attributes,
    "particle_hair_attributes": build_particle_hair_attributes,
    "mesh_attribute_domains": build_mesh_attribute_domains,
    "tangent_uvmaps": build_tangent_uvmaps,
    "smoke_domain": build_smoke_domain,
    "attribute_types": build_attribute_types,
    "hair_huang_ribbons": lambda: build_hair_huang("RIBBONS"),
    "generated_orco": build_generated_orco,
    "points": build_points,
    "subdivision_adaptive": build_subdivision_adaptive,
    "displacement": build_displacement,
    "vector_displacement": build_vector_displacement,
    "motion_points": build_motion_points,
    "motion_points_deform": build_motion_points_deform,
    "particle_hair": build_particle_hair,
    "particle_hair_thick": lambda: build_particle_hair("THICK"),
}


def render(sc, out):
    """Renders to `out`; with multi-view, each view to <out stem>_<view><ext> instead (its
    own file, Individual views)."""
    sc.render.filepath = str(out)
    t0 = time.time()
    views = [(v.name, v.file_suffix) for v in sc.render.views if v.use] if sc.render.use_multiview else []
    if views:
        sc.render.image_settings.views_format = "INDIVIDUAL"
    bpy.ops.render.render(write_still=True)
    stem = out.name[:-len(out.suffix)]
    for path in ([out] if not views else [out.with_name(f"{stem}_{v}{out.suffix}") for v, _ in views]):
        if views:
            written = out.with_name(f"{stem}{dict(views)[path.name[len(stem) + 1:-len(out.suffix)]]}{out.suffix}")
            written.replace(path)
        rgba = sc.render.image_settings.color_mode == "RGBA"   # Film > Transparent scenes keep alpha
        _, problems = mrs.check_layout(path, ("A", "B", "G", "R") if rgba else ("B", "G", "R"))
        if problems:
            raise RuntimeError(f"{path}: unexpected EXR layout {problems}")
    return round(time.time() - t0, 1)


def main():
    names = argv or list(BUILDERS)
    for name in names:
        if name not in BUILDERS:
            raise SystemExit(f"unknown scene {name!r}; choose from {list(BUILDERS)}")
    for name in names:
        sc = BUILDERS[name]()
        mrs.save_blend(sc, name)
        bpy.ops.wm.open_mainfile(filepath=str(ROOT / "blend" / f"{name}.blend"))
        sc = bpy.context.scene
        dev = mrs.setup_device(sc)
        full = render(sc, ROOT / f"{name}_cycles.exr")
        sc.render.resolution_percentage = 50
        half = render(sc, ROOT / f"{name}_cycles_half.exr")
        if sc.get("parhelion_passes_reference"):
            # Every pass, as Blender writes them (ViewLayer.<pass>.<channel>), at the size
            # the tests render (cmake/blend_test.cmake PASSES).
            sc.render.image_settings.media_type = "MULTI_LAYER_IMAGE"   # Blender 5: multilayer OpenEXR
            sc.render.filepath = str(ROOT / f"{name}_cycles_half_passes.exr")
            bpy.ops.render.render(write_still=True)
        if sc.render.use_multiview:
            print("@@BLENDTEST views", [v.name for v in sc.render.views if v.use], flush=True)
        print("@@BLENDTEST", name, sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples, "spp",
              full, "s +", half, "s", dev, flush=True)


if __name__ == "__main__":
    main()
