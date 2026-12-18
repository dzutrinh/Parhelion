"""Scene geometry from an evaluated depsgraph.

export_geometry() writes Blender's own arrays, as foreach_get reads them, to one
binary file and returns its JSON index; scene/blend_data.cpp turns them into a
PARHELION scene. Nothing is converted here: positions, normals, tangents and
matrices stay in Blender's axes, UVs keep v up, and per-corner data is not
welded. The loader does all of that in C++, so this side stays a list of
foreach_get calls.

Binary file: little-endian arrays, each starting on a 16-byte boundary; the
index gives each array's byte offset. float32 for real values, uint32 for
indices (int32 from Blender, never negative).

Index (format 1):
  materials  [{name, color, metallic, roughness}]   viewport values, the fallback
             when the material's node graph cannot be compiled
  meshes     [{name, vertices V, corners C, triangles T, faces F,
               positions (3V), corner_verts (C),
               normals (3 per value) and normals_domain: POINT (V values: smooth
               shading everywhere), FACE (F: flat everywhere) or CORNER (C), as
               Blender's Mesh.normals_domain says,
               tri_corners (3T), tri_faces (T), face_materials (F, slot index),
               materials [index into materials per slot, -1 = none],
               uv {name, data (2C)} or null (the active render UV map),
               tangents (3C) and tangent_signs (C) or null (MikkTSpace on that map),
               color_render, texspace_location, texspace_size,
               attributes [{name, type, domain, comps, data}]}]
             Boxes the exporter adds (volume boundaries, scene_export.py) are meshes too.
             type: FLOAT, FLOAT2, FLOAT_VECTOR or FLOAT_COLOR (ints and booleans as
             FLOAT); domain POINT (V), CORNER (C) or FACE (F) values
  instances  {count N, names [N], mesh (N), matrices (16N, row-major),
              colors (4N), pass_index (N), random (N),
              attributes {names [K] ("object:NAME", "instancer:NAME"), data (4NK)}:
              Attribute node values of type Object and Instancer (object_attributes.py),
              instancer [N] (the instancer's name, "" for none; absent without instances)}
  camera     {name, matrix [16, row-major], yfov} (vertical field of view, as the
             glTF exporter computes it)

A mesh is one evaluated mesh with one set of slot materials: objects sharing
mesh data and materials share it. Instances are flattened (every depsgraph
instance becomes one entry; multi-level instancing is step 6).
"""

import json
import math
import os
import subprocess
import time

import bpy
import numpy as np

from .curve_normals import curve_normals
from . import graphs, object_attributes, passes
from .graphs import (GEOMETRY_EXTRAS, _tree_geometry_extras, _tree_reads_attributes, object_random,
                     tree_needs_curve_normals, tree_reads_generated)

FORMAT = 1

# A mesh whose materials read attributes by name (graphs._ATTRIBUTE_NODES) gets its UV
# maps, colour attributes and generic attributes exported.
# Blender attribute type -> (exported type, components, foreach_get property).
_ATTRIBUTE_TYPES = {
    "FLOAT": ("FLOAT", 1, "value"), "INT": ("FLOAT", 1, "value"), "INT8": ("FLOAT", 1, "value"),
    "BOOLEAN": ("FLOAT", 1, "value"), "FLOAT2": ("FLOAT2", 2, "vector"),
    "FLOAT_VECTOR": ("FLOAT_VECTOR", 3, "vector"), "FLOAT_COLOR": ("FLOAT_COLOR", 4, "color"),
    "BYTE_COLOR": ("FLOAT_COLOR", 4, "color"), "QUATERNION": ("FLOAT4", 4, "value"),
    "FLOAT4": ("FLOAT4", 4, "vector"),
}
# Cycles' AttributeConverter (blender/attribute_convert.h): no converter for 2D integer vectors
# (INT32_2D, INT16_2D) or matrices (FLOAT4X4), so Cycles leaves those attributes out, as here;
# quaternions are float4 (w, x, y, z), interpolated as such.
_SKIP_ATTRIBUTES = {"position", "sharp_face", "sharp_edge", "material_index"}


class _DefaultGsplat:
    """Cycles' default_gsplat shader (scene/shader.cpp): Emission of the Attribute "radiance",
    for splat clouds' empty slots. scene_export adds its graph (DEFAULT_GSPLAT_GRAPH)."""
    name = "\x1fdefault_gsplat"
    diffuse_color = (0.8, 0.8, 0.8, 1.0)
    metallic = 0.0
    roughness = 0.5
    pass_index = 0
    crypto_name = "default_gsplat"
    use_nodes = True
    node_tree = None


DEFAULT_GSPLAT_MATERIAL = _DefaultGsplat()
DEFAULT_GSPLAT_GRAPH = {
    "nodes": [{"id": 0, "type": "ShaderNodeAttribute", "name": "Attribute",
               "props": {"attribute_type": "GEOMETRY", "attribute_name": "radiance"}, "inputs": {}},
              {"id": 1, "type": "ShaderNodeEmission", "name": "Emission", "props": {},
               "inputs": {"Color": [1.0, 1.0, 1.0, 1.0], "Strength": 1.0}},
              {"id": 2, "type": "ShaderNodeOutputMaterial", "name": "Material Output",
               "props": {"is_active_output": True, "target": "ALL"}, "inputs": {}}],
    "links": [[0, "Color", 1, "Color"], [1, "Emission", 2, "Surface"]], "output": 2}
_ATTRIBUTE_DTYPES = {"INT": np.int32, "INT8": np.int32, "BOOLEAN": bool}
# Prefix + UV map name: that map's MikkTSpace tangents (scene/svm_compiler.h kSvmTangentPrefix).
_TANGENT_PREFIX = "\x02tangent:"


def _edge_to_point(me, V, E, vals, comps, boolean):
    """An edge attribute on the vertices, as Blender's domain interpolation that Cycles asks for
    (blender/mesh.cpp: Edge read as Point): the mean of a vertex's edges (booleans: true if any
    is), loose vertices zero."""
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2)
    v = vals.reshape(E, comps).astype(np.float64)
    acc = np.zeros((V, comps))
    cnt = np.zeros(V)
    np.add.at(acc, ev[:, 0], v)
    np.add.at(acc, ev[:, 1], v)
    np.add.at(cnt, ev.ravel(), 1.0)
    if boolean:
        return (acc > 0.0).astype(np.float32).reshape(-1)
    return (acc / np.maximum(cnt, 1.0)[:, None]).astype(np.float32).reshape(-1)


def _tangent_uv_maps(tree, seen=None):
    """UV maps whose tangents a node tree reads by name (Normal Map in tangent space, Tangent
    along a UV map), through node groups."""
    seen = set() if seen is None else seen
    if tree is None or tree.name in seen:
        return set()
    seen.add(tree.name)
    out = set()
    for n in tree.nodes:
        if n.type == "NORMAL_MAP" and n.space == "TANGENT" and n.uv_map:
            out.add(n.uv_map)
        elif n.type == "TANGENT" and n.direction_type == "UV_MAP" and n.uv_map:
            out.add(n.uv_map)
        elif n.type == "GROUP" and n.node_tree is not None:
            out |= _tangent_uv_maps(n.node_tree, seen)
    return out


# The 3D view a viewport export is for (scene_export.export_scene's shading's space), else None.
VIEW_SPACE = None


def viewport_hidden(inst):
    """Cycles' sync_objects: in a 3D view, objects not visible in it (local view, hidden in the
    viewport) are left out; an instance follows its instancer, whose base it copies."""
    if VIEW_SPACE is None:
        return False
    ob = inst.parent if inst.is_instance and inst.parent is not None else inst.object
    try:
        return not ob.original.visible_in_viewport_get(VIEW_SPACE)
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# Linear Rec.709 to the working space (Blender 5.3's OCIO config; scene/colorspace.h).
_REC709_TO_WS = {
    "Linear Rec.2020": ((0.6274039, 0.32928306, 0.043313064), (0.06909725, 0.91954035, 0.011362221),
                        (0.016391458, 0.08801335, 0.89559525)),
    "ACEScg": ((0.6130974, 0.33952317, 0.047379464), (0.07019371, 0.9163539, 0.013452359),
               (0.020615593, 0.109569795, 0.86981463)),
}


def _rec709_to_working_space(rgb):
    """Rec.709 rows (n x 3) into the file's working space (Cycles' rec709_to_rgb)."""
    m = _REC709_TO_WS.get(graphs.working_space())
    return rgb if m is None else rgb @ np.array(m, np.float64).T


_SURFACE_READS = {"UVMAP", "TEX_COORD", "ATTRIBUTE", "VERTEX_COLOR", "TEX_IMAGE", "NORMAL_MAP", "TANGENT"}


def _reads_surface_data(mats):
    """Whether a material may read UVs, colours or other attributes (top-level nodes and node
    groups)."""
    def walk(tree, seen):
        if tree is None or tree.name in seen:
            return False
        seen.add(tree.name)
        for n in tree.nodes:
            if n.type in _SURFACE_READS:
                return True
            if n.type == "GROUP" and walk(n.node_tree, seen):
                return True
        return False
    return any(m is not None and m.use_nodes and walk(m.node_tree, set()) for m in mats)


def yfov(angle, width, height, sensor_fit):
    """The glTF exporter's vertical field of view (io_scene_gltf2 yfov_blender_to_gltf)."""
    import math
    aspect = width / height
    if width >= height:
        return 2.0 * math.atan(math.tan(angle * 0.5) / aspect) if sensor_fit != "VERTICAL" else angle
    return angle if sensor_fit != "HORIZONTAL" else 2.0 * math.atan(math.tan(angle * 0.5) / aspect)


def ortho_height(cd, width, height):
    """An orthographic camera's view height in scene units, as Cycles' blender_camera_viewplane:
    Orthographic Scale spans the fitted side (Auto: the wider one)."""
    horizontal = cd.sensor_fit == "HORIZONTAL" or (cd.sensor_fit == "AUTO" and width > height)
    return cd.ortho_scale * height / width if horizontal else cd.ortho_scale


# Blender's panorama_type -> kernel/types.h K_PANO_*.
PANORAMA_TYPES = {"EQUIRECTANGULAR": 1, "FISHEYE_EQUIDISTANT": 2, "FISHEYE_EQUISOLID": 3, "MIRRORBALL": 4,
                  "FISHEYE_LENS_POLYNOMIAL": 5, "EQUIANGULAR_CUBEMAP_FACE": 6, "CENTRAL_CYLINDRICAL": 7}


def panorama(cd, width, height):
    """A panoramic camera's settings in the kernel's terms (kernel/camera.h), computed as
    Cycles' camera sync does; None for other cameras. width, height: the render size times
    the pixel aspect, for the fisheyes' sensor fit."""
    import math
    if cd.type != "PANO":
        return None
    t = cd.panorama_type
    rec = {"type": PANORAMA_TYPES.get(t, PANORAMA_TYPES["FISHEYE_EQUISOLID"]), "fov": cd.fisheye_fov,
           "lens": cd.fisheye_lens, "k0": 0.0, "range": [0.0, 0.0, 0.0, 0.0],
           "sensor_w": cd.sensor_width, "sensor_h": cd.sensor_height}
    if t == "EQUIRECTANGULAR":
        # longitude increases to the right, latitude upwards (phi = -longitude)
        rec["range"] = [cd.longitude_min - cd.longitude_max, -cd.longitude_min,
                        cd.latitude_min - cd.latitude_max, -cd.latitude_min + 0.5 * math.pi]
    elif t == "CENTRAL_CYLINDRICAL":
        r = cd.central_cylindrical_radius if cd.central_cylindrical_radius != 0.0 else 1.0
        rec["range"] = [-cd.central_cylindrical_range_u_min, -cd.central_cylindrical_range_u_max,
                        cd.central_cylindrical_range_v_min / r, cd.central_cylindrical_range_v_max / r]
    elif t == "FISHEYE_LENS_POLYNOMIAL":
        rec["k0"] = cd.fisheye_polynomial_k0
        rec["range"] = [cd.fisheye_polynomial_k1, cd.fisheye_polynomial_k2, cd.fisheye_polynomial_k3,
                        cd.fisheye_polynomial_k4]
    if t in ("FISHEYE_EQUISOLID", "FISHEYE_LENS_POLYNOMIAL"):
        # The sensor fitted to the image, as for a perspective camera.
        if cd.sensor_fit == "AUTO":
            horizontal, size = width > height, cd.sensor_width
        elif cd.sensor_fit == "HORIZONTAL":
            horizontal, size = True, cd.sensor_width
        else:
            horizontal, size = False, cd.sensor_height
        if horizontal:
            rec["sensor_w"], rec["sensor_h"] = size, size * height / width
        else:
            rec["sensor_w"], rec["sensor_h"] = size * width / height, size
    return rec


def camera_window(cd, width, height, shift_x=None):
    """The image window of a shifted lens (kernel/types.h Camera::window) in units of the view's
    half extents, as Cycles' blender_camera_viewplane moves its viewplane: a shift of 1 is the
    fitted side's width. None when unshifted. width, height: the render size times the pixel
    aspect. shift_x: a stereo view's own (stereo_shift_x)."""
    if cd.type == "PANO":
        return None
    sx = cd.shift_x if shift_x is None else shift_x
    horizontal = cd.sensor_fit == "HORIZONTAL" or (cd.sensor_fit == "AUTO" and width > height)
    a = width / height
    ox, oy = (2.0 * sx, 2.0 * cd.shift_y * a) if horizontal else (2.0 * sx / a, 2.0 * cd.shift_y)
    if ox == 0.0 and oy == 0.0:
        return None
    return [-1.0 + ox, 1.0 + ox, -1.0 + oy, 1.0 + oy]


def _flat(m):
    return [float(m[i][j]) for i in range(4) for j in range(4)]


def stereo_model_matrix(cam, is_left):
    """A stereo eye's camera matrix, as Blender's camera_stereo3d_model_matrix (what
    RenderEngine.camera_model_matrix gives Cycles), normalised."""
    import math
    from mathutils import Matrix
    st = cam.data.stereo
    io, conv, mode, pivot = st.interocular_distance, st.convergence_distance, st.convergence_mode, st.pivot
    m = cam.matrix_world
    if (pivot == "LEFT" and is_left) or (pivot == "RIGHT" and not is_left):
        return m.normalized()
    size = m.to_scale()
    sizemat = Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    fac = 0.5 if pivot == "CENTER" else 1.0
    fac_signed = fac if is_left else -fac
    if mode == "TOE":
        if pivot == "CENTER":
            fac, fac_signed = -fac, -fac_signed
        angle = math.atan(io * 0.5 / conv) / fac
        c, s = math.cos(angle * fac_signed), math.sin(angle * fac_signed)
        rot = Matrix.Identity(4)
        rot[0][0], rot[0][2], rot[2][0], rot[2][2] = c, -s, s, c
        if pivot == "CENTER":
            toein = rot.copy()
            toein[0][3] = io * fac_signed
            out = m.normalized() @ toein @ sizemat
        else:
            t = Matrix.Identity(4)
            t[0][3] = -io * fac_signed
            out = m.normalized() @ rot @ t @ rot @ sizemat
    else:   # OFFAXIS, PARALLEL: a sideways step only
        out = m.normalized() @ Matrix.Translation((-io * fac_signed, 0.0, 0.0)) @ sizemat
    return out.normalized()


def stereo_shift_x(cd, is_left):
    """A stereo eye's lens shift, as Blender's camera_stereo3d_shift_x: off-axis convergence
    shifts each eye towards the convergence plane."""
    st = cd.stereo
    if st.convergence_mode != "OFFAXIS" or (st.pivot == "LEFT" and is_left) or (st.pivot == "RIGHT" and not is_left):
        return cd.shift_x
    fac = 0.5 if st.pivot == "CENTER" else 1.0
    return cd.shift_x + (st.interocular_distance / cd.sensor_width) * (cd.lens / st.convergence_distance) * \
        (fac if is_left else -fac)


def render_views(scene):
    """The views a render makes: [(name, eye, camera object)]; eye is "left" or "right" for
    stereo 3D (Blender's left and right views), None for a multi-view camera found by its
    suffix (BKE_camera_multiview_render); [] without multi-view."""
    r = scene.render
    cam = scene.camera
    if not r.use_multiview or cam is None:
        return []
    if r.views_format == "STEREO_3D":
        return [(v.name, v.name, cam) for v in r.views if v.use and v.name in ("left", "right")]
    out = []
    name = cam.name
    for v in r.views:
        if not v.use:
            continue
        best, ob = -1, cam
        for w in r.views:
            n = len(w.camera_suffix)
            if n >= best and n <= len(name) and name.endswith(w.camera_suffix):
                found = scene.objects.get(name[:len(name) - n] + v.camera_suffix)
                if found is not None:
                    best, ob = n, found
        out.append((v.name, None, ob))
    return out


def spherical_stereo(scene, cam):
    """Whether Cycles renders this camera's stereo per ray (BKE_camera_multiview_spherical_stereo
    with an engine that supports it): stereo 3D, perspective or panoramic, Spherical Stereo on."""
    r = scene.render
    return (r.use_multiview and r.views_format == "STEREO_3D" and cam.data.type in ("PERSP", "PANO")
            and cam.data.stereo.use_spherical_stereo)


def camera_record(scene, cam, width, height, eye=None):
    """The camera as the renderer takes it (scene/blend_data.h parse_camera_record), at the
    current frame: matrix (row-major), vertical field of view, projection (panorama,
    orthographic), clip planes, lens shift (window) and pixel aspect; eye: a stereo eye
    ("left", "right"), by camera matrix and shift or, for spherical stereo, per ray. width,
    height: the render size times the pixel aspect."""
    cd = cam.data
    m, shift_x = cam.matrix_world, None
    rec = {"name": cam.name, "yfov": yfov(cd.angle, width, height, cd.sensor_fit)}
    if eye is not None:
        if spherical_stereo(scene, cam):
            st = cd.stereo
            rec["stereo"] = [(-0.5 if eye == "left" else 0.5) * st.interocular_distance,
                             0.0 if st.convergence_mode == "PARALLEL" else st.convergence_distance,
                             st.pole_merge_angle_from if st.use_pole_merge else 0.0,
                             st.pole_merge_angle_to if st.use_pole_merge else 0.0]
        else:
            m = stereo_model_matrix(cam, eye == "left")
            shift_x = stereo_shift_x(cd, eye == "left")
    rec["matrix"] = _flat(m)
    pano = panorama(cd, width, height)
    if pano is not None:
        rec["panorama"] = pano
    elif cd.type == "ORTHO":
        rec["ortho_height"] = ortho_height(cd, width, height)
    rec["clip_start"], rec["clip_end"] = cd.clip_start, cd.clip_end
    win = camera_window(cd, width, height, shift_x)
    if win is not None:
        rec["window"] = win
    r = scene.render
    if r.pixel_aspect_x != r.pixel_aspect_y:
        rec["pixel_aspect"] = r.pixel_aspect_x / r.pixel_aspect_y
    return rec


def render_size(scene):
    """The render size times the pixel aspect: Cycles frames the camera with the size
    Blender renders at, the percentage applied and truncated (render_resolution_x)."""
    r = scene.render
    return (r.pixel_aspect_x * max(1, r.resolution_x * r.resolution_percentage // 100),
            r.pixel_aspect_y * max(1, r.resolution_y * r.resolution_percentage // 100))


def camera_records(scene, cam):
    """The camera record at the current frame: with multi-view, the plain camera plus "views",
    each view's own record."""
    w, h = render_size(scene)
    rec = camera_record(scene, cam, w, h)
    views = render_views(scene)
    if views:
        rec["views"] = {name: camera_record(scene, ob, w, h, eye) for name, eye, ob in views}
    return rec


def _relative_motion(c, t, fov_scale):
    """The camera at time t relative to c (both normalised camera matrices), in c's own axes:
    rotation quaternion (x, y, z, w, w >= 0) and translation with the field of view's scale."""
    r = c.to_3x3().transposed() @ t.to_3x3()
    q = r.to_quaternion()
    if q.w < 0.0:
        q.negate()
    d = c.to_3x3().transposed() @ (t.translation - c.translation)
    return [q.x, q.y, q.z, q.w], [d.x, d.y, d.z, fov_scale]


def shutter_times(scene):
    """(frame of the camera's centre, shutter open, close) as Cycles' sync_motion: the shutter
    is Shutter frames long, centred on the frame, or starting or ending there."""
    r = scene.render
    frame = scene.frame_current + scene.frame_subframe
    half = 0.5 * r.motion_blur_shutter
    centre = frame + {"START": half, "END": -half}.get(r.motion_blur_position, 0.0)
    return centre, centre - half, centre + half


def set_frame(frame_set, t):
    import math
    f = math.floor(t)
    frame_set(int(f), t - f)


def camera_motion(depsgraph, rec, frame_set, times, warn=print):
    """Adds Cycles' camera motion blur to the camera record `rec` made at the shutter's centre:
    the camera (and each view's) at shutter open and close, the field of view's scale for a
    perspective camera, the rolling shutter and the shutter curve. frame_set(frame, subframe)
    evaluates the scene at another time (the engine's, or Scene.frame_set); the caller puts
    the frame back. times: shutter_times before the scene moved to the shutter's centre. Objects'
    motion is export_geometry's."""
    import math
    from mathutils import Matrix
    scene = depsgraph.scene
    r = scene.render
    centre, t_open, t_close = times
    w, h = render_size(scene)
    names = [rec["name"]] + [v["name"] for v in rec.get("views", {}).values()]

    def state():
        cams = {}
        for name in set(names):
            ob = scene.objects[name].evaluated_get(depsgraph)
            cams[name] = ob
        recs = {"": camera_record(scene, cams[rec["name"]], w, h)}
        for vname, eye, ob in render_views(scene):
            recs[vname] = camera_record(scene, ob.evaluated_get(depsgraph), w, h, eye)
        return recs

    cam_ob = scene.objects[rec["name"]]
    n_steps = object_motion_steps(cam_ob, cam_ob)
    rels = [2.0 * j / (n_steps - 1) - 1.0 for j in range(n_steps)] if n_steps > 3 else []
    if n_steps == 0:   # the camera's Motion Blur off: it stands still, objects still blur
        pre = post = state()
        sampled = {}
    else:
        set_frame(frame_set, t_open)
        pre = state()
        set_frame(frame_set, t_close)
        post = state()
        sampled = {}
        for rel in rels:
            if rel in (-1.0, 0.0, 1.0):
                continue
            set_frame(frame_set, centre + rel * 0.5 * (t_close - t_open))
            sampled[rel] = state()
    curve = r.motion_blur_shutter_curve
    curve.initialize()
    samples = [curve.evaluate(curve.curves[0], i / 255.0) for i in range(256)]
    cs = scene.cycles

    def add(target, key):
        def mat(x):
            return Matrix([x["matrix"][i * 4:i * 4 + 4] for i in range(4)]).normalized()
        c = mat(target)
        persp = "panorama" not in target and "ortho_height" not in target
        th = math.tan(0.5 * target["yfov"])
        mo = {}
        if n_steps == 0:
            pre_k, post_k = target, target
        else:
            pre_k, post_k = pre[key], post[key]
        for side, other in (("pre", pre_k), ("post", post_k)):
            k = math.tan(0.5 * other["yfov"]) / th if persp else 1.0
            mo["q_" + side], mo["t_" + side] = _relative_motion(c, mat(other), k)
        if rels:   # Steps past one: every step, open to close (Cycles' camera motion array)
            steps = []
            for rel in rels:
                other = pre_k if rel == -1.0 else post_k if rel == 1.0 else target if rel == 0.0 else sampled[rel][key]
                k = math.tan(0.5 * other["yfov"]) / th if persp else 1.0
                q, t = _relative_motion(c, mat(other), k)
                steps.append({"q": q, "t": t})
            mo["steps"] = steps
        mo["rolling"] = cs.rolling_shutter_type == "TOP"
        mo["rolling_duration"] = cs.rolling_shutter_duration
        if any(abs(v - 1.0) > 1e-6 for v in samples):
            mo["shutter_curve"] = samples
        target["motion"] = mo

    add(rec, "")
    for vname, v in rec.get("views", {}).items():
        add(v, vname)


class _Blob:
    """Arrays appended to one file, each 16-byte aligned."""

    def __init__(self, path):
        self.f = open(path, "wb")
        self.pos = 0

    def add(self, a):
        a = np.ascontiguousarray(a)
        pad = (-self.pos) % 16
        if pad:
            self.f.write(b"\0" * pad)
            self.pos += pad
        off = self.pos
        self.f.write(memoryview(a).cast("B"))
        self.pos += a.nbytes
        return off

    def close(self):
        self.f.close()


def _get(coll, prop, n, comps, dtype=np.float32):
    buf = np.empty(n * comps, dtype)
    if n:
        coll.foreach_get(prop, buf)
    return buf


def _normals(me, V, F, C):
    d = me.normals_domain
    if d == "POINT":
        return _get(me.vertex_normals, "vector", V, 3)
    if d == "FACE":
        return _get(me.polygon_normals, "vector", F, 3)
    return _get(me.corner_normals, "vector", C, 3)


def _box(lo, hi):
    """Positions, face corner lists and face normals of the box [lo, hi] (Blender axes),
    faces wound outward."""
    pos = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    idx = lambda x, y, z: x * 4 + y * 2 + z  # noqa: E731
    faces, normals = [], []
    for axis in range(3):
        for side in (0, 1):
            corners = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]
                c[axis] = side
                c[(axis + 1) % 3], c[(axis + 2) % 3] = a, b
                corners.append(idx(*c))
            n = [0.0, 0.0, 0.0]
            n[axis] = 1.0 if side else -1.0
            if not side:
                corners.reverse()
            faces.append(corners)
            normals.append(n)
    return pos, faces, normals


class MeshFiles:
    """Meshes kept in files of their own between exports of one depsgraph (the viewport): a mesh whose geometry did not change is not written again,
    and the server (BlendMeshCache, its "edit") does not read it again.

    A mesh is known by the session_uid of its data: the original mesh's for an object
    without modifiers (edited in place, so forget() drops it on a geometry update), else the
    evaluated mesh's, which Blender makes anew whenever it evaluates the object again.
    Generated instances and curve, text and metaball objects are not kept."""

    def __init__(self, directory):
        self.dir = directory
        self.entries = {}   # key -> (file, record without "materials", data uids)
        self.serial = 0
        self.used = set()
        self.written = self.reused = 0

    @staticmethod
    def key(ob, mats, attrs):
        if ob.type != "MESH" or ob.data is None:
            return None
        orig = ob.original
        d = ob.data
        if orig is not None and orig.data is not None and d.original == orig.data:
            uid = ("mesh", orig.data.session_uid)
        elif d.session_uid:
            uid = ("eval", d.session_uid)
        else:
            return None
        return uid, tuple(m.name if m else None for m in mats), attrs

    def forget(self, updates):
        """Drops the meshes depsgraph updates say changed (view_update's depsgraph.updates)."""
        uids = set()
        for u in updates:
            if not u.is_updated_geometry:
                continue
            idb = u.id.original if u.id.original is not None else u.id
            uids.add(idb.session_uid)
            data = getattr(idb, "data", None)
            if data is not None:
                uids.add(data.session_uid)
        for k in [k for k in self.entries if k[0][1] in uids]:
            del self.entries[k]

    def begin(self):
        self.used = set()
        self.written = self.reused = 0

    def end(self):
        """Deletes the files of meshes this export did not use."""
        for k in [k for k in self.entries if k not in self.used]:
            try:
                (self.dir / self.entries[k][0]).unlink()
            except OSError:
                pass
            del self.entries[k]


class _Exporter:
    def __init__(self, depsgraph, blob, warn, files=None, dicing=None):
        self.dg = depsgraph
        self.dicing = dicing  # dicing_record; None: made for the first adaptive object
        self.blob = blob
        self.warn = warn
        self.files = files
        self.materials, self.material_index = [], {}
        self.meshes, self.mesh_index = [], {}
        self.reads_attributes = {}
        self.reads_generated = {}

    def material(self, mat):
        if mat is None:
            return -1
        i = self.material_index.get(mat.name)
        if i is None:
            i = self.material_index[mat.name] = len(self.materials)
            self.materials.append({"name": mat.name, "color": list(mat.diffuse_color),
                                   "metallic": mat.metallic, "roughness": mat.roughness,
                                   # Material Index and Cryptomatte (Cycles' shader pass_id, cryptomatte_id)
                                   "pass_index": mat.pass_index, "crypto": passes.crypto_id(getattr(mat, "crypto_name", mat.name))})
        return i

    def wants_attributes(self, mats):
        for m in mats:
            if m is None or not m.use_nodes or m.node_tree is None:
                continue
            r = self.reads_attributes.get(m.name)
            if r is None:
                r = self.reads_attributes[m.name] = _tree_reads_attributes(m.node_tree, set())
            if r:
                return True
        return False

    def wants_generated(self, mats):
        for m in mats:
            if m is None or not m.use_nodes or m.node_tree is None:
                continue
            r = self.reads_generated.get(m.name)
            if r is None:
                r = self.reads_generated[m.name] = tree_reads_generated(m.node_tree)
            if r:
                return True
        return False

    def orco(self, ob, me, mats):
        """Cycles' Generated coordinates come from Blender's ORCO layer: the vertex positions
        before shape keys and modifiers, carried through the modifier stack (blender/mesh.cpp,
        CD_ORCO; the Texture Mesh's when set). For a deformed mesh whose materials read
        Generated: the evaluated mesh's rest_position attribute (Blender's copy of the same,
        with the object's Add Rest Position on), else the original vertices when the vertex count
        is unchanged; else None with a warning. None when nothing deforms the mesh."""
        if ob is None or ob.type != "MESH" or not self.wants_generated(mats):
            return None
        orig = ob.original
        render = self.dg.mode == "RENDER"
        mods = [md for md in orig.modifiers if (md.show_render if render else md.show_viewport)]
        keys = getattr(orig.data, "shape_keys", None)
        if keys is None and all(md.type == "SUBSURF" for md in mods):
            return None  # subdividing the undeformed cage: the positions are the ORCO
        V = len(me.vertices)
        rest = me.attributes.get("rest_position")
        if rest is not None and rest.domain == "POINT" and rest.data_type == "FLOAT_VECTOR" and len(rest.data) == V:
            return _get(rest.data, "vector", V, 3)
        base = orig.data
        tex = base.texco_mesh
        if tex is not None and len(tex.vertices) == len(base.vertices):   # BKE_mesh_orco_verts_get
            base = tex
        if len(base.vertices) == V:
            return _get(base.vertices, "co", V, 3)
        self.warn(f"mesh {ob.name}: its modifiers change the vertex count, so Generated texture coordinates "
                  "follow the deformed surface (Cycles uses the undeformed one); turn on the object's "
                  "Add Rest Position to match")
        return None

    def mesh(self, ob):
        """Index of the evaluated object's mesh, exported at first use; None if it has none."""
        data = ob.data
        if data is None:
            return None
        mats = object_materials(ob, self.dg.view_layer)
        key = (data.as_pointer(), tuple(m.name if m else None for m in mats))
        i = self.mesh_index.get(key)
        if i is not None:
            return i
        if ob.type in {"CURVES", "POINTCLOUD"}:
            rec = (self.write_curves if ob.type == "CURVES" else self.write_points)(data, data.name, mats)
            if rec is None:
                self.mesh_index[key] = -1
                return -1
            self.meshes.append(rec)
            i = self.mesh_index[key] = len(self.meshes) - 1
            return i
        viewport = self.dg.mode == "VIEWPORT"
        md = adaptive_subsurf(ob, viewport)
        if md is not None:
            return self._adaptive_mesh(ob, md, key, mats, viewport)
        fk = MeshFiles.key(ob, mats, self.wants_attributes(mats)) if self.files is not None else None
        if fk is not None:
            return self._mesh_file(ob, key, fk, mats)
        if ob.type == "MESH":
            me, temp = evaluated_mesh(ob, self.dg.mode == "VIEWPORT")
        else:
            try:
                me = ob.to_mesh()
            except RuntimeError:
                me = None
            temp = True
        try:
            rec = (self.write_mesh(me, data.name, mats, self.orco(ob, me, mats))
                   if me is not None and len(me.polygons) else None)
        finally:
            if temp:
                ob.to_mesh_clear()
        if rec is None:
            self.mesh_index[key] = -1
            return -1
        self.meshes.append(rec)
        i = self.mesh_index[key] = len(self.meshes) - 1
        return i

    def _adaptive_mesh(self, ob, md, key, mats, viewport):
        """An object with Adaptive Subdivision (Cycles' create_subd_mesh): its cage with the
        subdivision settings, diced by the renderer (subd/subd.cpp); without OpenSubdiv in the
        renderer, Blender's own subdivision at one level from the dicing rate, warned."""
        scene = self.dg.scene_eval
        settings = subd_settings(scene, md, viewport)
        if self.dicing is None:
            self.dicing = dicing_record(self.dg) or {}
        try:
            cage = mesh_at_level(ob, self.dg, 0)
        except RuntimeError:
            cage = None
        if cage is None or not len(cage.polygons):
            ob.to_mesh_clear()
            self.mesh_index[key] = -1
            return -1
        try:
            if renderer_features().get("opensubdiv", True) or settings["type"] == "LINEAR":
                subd = dict(settings, objecttoworld=_flat(ob.matrix_world))
                rec = self.write_mesh(cage, ob.data.name, mats, self.orco(ob, cage, mats), subd=subd)
            else:
                level = uniform_level(ob, cage, settings, self.dicing or None)
                ob.to_mesh_clear()
                cage = None
                self.warn(f"mesh {ob.name}: this Parhelion build has no OpenSubdiv, so Adaptive Subdivision is "
                          f"approximated by uniform subdivision at level {level} (Cycles dices to the "
                          "Dicing Rate per edge)")
                me = mesh_at_level(ob, self.dg, level)
                rec = self.write_mesh(me, ob.data.name, mats, self.orco(ob, me, mats))
        finally:
            ob.to_mesh_clear()
        self.meshes.append(rec)
        i = self.mesh_index[key] = len(self.meshes) - 1
        return i

    def _mesh_file(self, ob, key, fk, mats):
        files = self.files
        entry = files.entries.get(fk)
        if entry is None:
            me, temp = evaluated_mesh(ob, self.dg.mode == "VIEWPORT")
            try:
                if not len(me.polygons):
                    self.mesh_index[key] = -1
                    return -1
                files.serial += 1
                name = f"meshes/m{files.serial}.bin"
                (files.dir / "meshes").mkdir(parents=True, exist_ok=True)
                blob, self.blob = self.blob, _Blob(files.dir / name)
                try:
                    rec = self.write_mesh(me, ob.data.name, mats, self.orco(ob, me, mats))
                finally:
                    self.blob.close()
                    self.blob = blob
            finally:
                if temp:
                    ob.to_mesh_clear()
            rec["file"] = name
            entry = files.entries[fk] = (name, {k: v for k, v in rec.items() if k != "materials"})
            files.written += 1
        else:
            files.reused += 1
        files.used.add(fk)
        rec = dict(entry[1], materials=[self.material(m) for m in mats])
        self.meshes.append(rec)
        i = self.mesh_index[key] = len(self.meshes) - 1
        return i

    def _subd_record(self, me, settings):
        """The cage's subdivision data (scene/blend_data.cpp tessellate_mesh): face sizes and
        smooth flags, creases (Use Creases), UV map names (smooth face-varying) and settings."""
        b = self.blob
        F, E, V = len(me.polygons), len(me.edges), len(me.vertices)
        rec = {k: v for k, v in settings.items() if k != "use_creases"}
        rec["face_sizes"] = b.add(_get(me.polygons, "loop_total", F, 1, np.int32))
        smooth = _get(me.polygons, "use_smooth", F, 1, bool).astype(np.uint32)
        rec["face_smooth"] = b.add(smooth)
        rec["uv_maps"] = [u.name for u in me.uv_layers]
        if settings.get("use_creases"):
            ce = me.attributes.get("crease_edge")
            if ce is not None and ce.domain == "EDGE" and E:
                w = _get(ce.data, "value", E, 1).reshape(-1)
                sel = np.nonzero(w)[0]
                if len(sel):
                    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2)[sel]
                    rec["edge_creases"] = {"count": int(len(sel)), "verts": b.add(ev.astype(np.uint32)),
                                           "weights": b.add(w[sel].astype(np.float32))}
            cv = me.attributes.get("crease_vert")
            if cv is not None and cv.domain == "POINT" and V:
                w = _get(cv.data, "value", V, 1).reshape(-1)
                sel = np.nonzero(w)[0]
                if len(sel):
                    rec["vert_creases"] = {"count": int(len(sel)), "verts": b.add(sel.astype(np.uint32)),
                                           "weights": b.add(w[sel].astype(np.float32))}
        return rec

    def write_box(self, name, lo, hi, mat):
        """A box mesh with one material (a volume's boundary); returns its index."""
        b = self.blob
        pos, faces, normals = _box(lo, hi)
        corner_verts = [v for f in faces for v in f]
        tris, tri_faces = [], []
        for fi in range(len(faces)):
            c = fi * 4
            tris += [c, c + 1, c + 2, c, c + 2, c + 3]
            tri_faces += [fi, fi]
        rec = {"name": name, "vertices": 8, "corners": 24, "triangles": 12, "faces": 6,
               "positions": b.add(np.array(pos, np.float32)),
               "corner_verts": b.add(np.array(corner_verts, np.int32)),
               "normals_domain": "FACE", "normals": b.add(np.array(normals, np.float32)),
               "tri_corners": b.add(np.array(tris, np.int32)), "tri_faces": b.add(np.array(tri_faces, np.int32)),
               "face_materials": b.add(np.zeros(6, np.int32)), "materials": [self.material(mat)],
               "uv": None, "tangents": None, "tangent_signs": None,
               "texspace_location": [(l + h) / 2 for l, h in zip(lo, hi)],
               "texspace_size": [(h - l) / 2 for l, h in zip(lo, hi)], "color_render": "", "attributes": []}
        self.meshes.append(rec)
        return len(self.meshes) - 1

    def write_curves(self, cv, name, mats):
        """A Curves datablock (hair) as Cycles syncs it (blender/curves.cpp): control points
        with their radius (0.005 without a radius attribute), Catmull-Rom unless every curve
        is poly, the scene's curve shape, material per curve, Curves Info Random per curve."""
        b = self.blob
        K, N = len(cv.points), len(cv.curves)
        if K == 0 or N == 0:
            return None
        attrs = cv.attributes
        pos, rad = _curve_keys(cv)
        first = _get(cv.curves, "first_point_index", N, 1, np.int32).astype(np.uint32)
        mi = attrs.get("material_index")
        cmat = (_get(mi.data, "value", N, 1, np.int32) if mi is not None and mi.domain == "CURVE"
                else np.zeros(N, np.int32))
        cmat = np.clip(cmat, 0, max(len(mats) - 1, 0)).astype(np.uint32)
        ct = attrs.get("curve_type")
        types = _get(ct.data, "value", N, 1, np.int32) if ct is not None and ct.domain == "CURVE" else np.zeros(N, np.int32)
        # Cycles (blender/curves.cpp): the first curve's type decides; poly makes the whole
        # object linear 3D curves, whatever the scene's curve shape.
        linear = bool(N) and int(types[0]) == 1  # POLY
        if np.any((types == 2) | (types == 3)):
            self.warn(f"curves {name}: Bezier or NURBS curves rendered through their control points as Catmull-Rom")
        cs = self.dg.scene_eval.cycles_curves if hasattr(self.dg.scene_eval, "cycles_curves") else None
        shape = "THICK" if linear else (cs.shape if cs is not None else "RIBBONS")
        # Cycles' hash_uint2_to_float(curve, 0) (measured against Cycles 5.3 on 16 curves).
        rnd = (_hash_uint(np.arange(N, dtype=np.uint32), 0).astype(np.float64) * (1.0 / 0xFFFFFFFF)).astype(np.float32)
        rec = {"name": name, "kind": "curves", "keys": K, "curves": N,
               "positions": b.add(pos), "radius": b.add(rad.astype(np.float32, copy=False)),
               "curve_first": b.add(first), "curve_materials": b.add(cmat), "random": b.add(rnd),
               "shape": shape, "linear": linear, "materials": [self.material(m) for m in mats]}
        # Blender's curve normals, for the Huang hair model's elliptical cross-section (Cycles
        # exports them only when a shader asks, blender/curves.cpp).
        if any(m is not None and m.use_nodes and tree_needs_curve_normals(m.node_tree) for m in mats):
            def curve_attr(nm, comps, default, dtype):
                a = attrs.get(nm)
                if a is None or a.domain != "CURVE":
                    return np.full(N, default, dtype)
                return _get(a.data, "value", N, comps, dtype)
            cyc = curve_attr("cyclic", 1, False, np.bool_)
            res = curve_attr("resolution", 1, 12, np.int32)
            mode = curve_attr("normal_mode", 1, 0, np.int32)
            ta = attrs.get("tilt")
            tilt = _get(ta.data, "value", K, 1) if ta is not None and ta.domain == "POINT" else None
            na = attrs.get("custom_normal")
            custom = _get(na.data, "vector", K, 3) if na is not None and na.domain == "POINT" else None
            rec["normals"] = b.add(curve_normals(pos, first, cyc, res, mode, types == 1, tilt, custom))
        # Attributes (Cycles' attr_create_generic, blender/curves.cpp): point and curve domains;
        # the first 2D vector on curves is the default UV map (Surface UV of hair on a mesh);
        # velocity makes motion blur (_object_motion), not an attribute.
        rec["attributes"], rec["uv_render"], rec["color_render"] = [], "", ""
        if self.wants_attributes(mats) or _reads_surface_data(mats):
            counts = {"POINT": K, "CURVE": N}
            for a in attrs:
                if (a.name.startswith(".") or a.name in _SKIP_ATTRIBUTES or a.name in ("radius", "velocity")
                        or a.domain not in counts):
                    continue
                t = _ATTRIBUTE_TYPES.get(a.data_type)
                n = counts[a.domain]
                if t is None or len(a.data) != n:
                    continue
                vals = _get(a.data, t[2], n, t[1], _ATTRIBUTE_DTYPES.get(a.data_type, np.float32))
                rec["attributes"].append({"name": a.name, "type": t[0], "domain": a.domain, "comps": t[1],
                                          "data": b.add(vals.astype(np.float32, copy=False))})
                if not rec["uv_render"] and a.data_type == "FLOAT2" and a.domain == "CURVE":
                    rec["uv_render"] = a.name
            ca = getattr(cv, "color_attributes", None)
            if ca is not None and 0 <= getattr(ca, "render_color_index", -1) < len(ca):
                rec["color_render"] = ca[ca.render_color_index].name
        return rec

    def write_points(self, pc, name, mats):
        """A point cloud as Cycles syncs it (blender/pointcloud.cpp export_pointcloud): spheres
        at the positions with the radius attribute (0.01 without one), every point in the first
        material slot, and the point attributes."""
        b = self.blob
        attrs = pc.attributes
        pa = attrs.get("position")
        N = len(pa.data) if pa is not None else 0
        if N == 0:
            return None
        gsplat = getattr(pc, "type", "POINTS") == "GAUSSIAN_SPLAT"
        if gsplat:
            # Cycles' default_gsplat for empty slots (blender/geometry.cpp get_default_shader).
            mats = [m if m is not None else DEFAULT_GSPLAT_MATERIAL for m in mats] or [DEFAULT_GSPLAT_MATERIAL]
        pos = _get(pa.data, "vector", N, 3)
        ra = attrs.get("radius")
        rad = (_get(ra.data, "value", N, 1) if ra is not None and ra.domain == "POINT" and ra.data_type == "FLOAT"
               else np.full(N, 0.01, np.float32))
        rec = {"name": name, "kind": "points", "points": N, "positions": b.add(pos), "radius": b.add(rad),
               "materials": [self.material(m) for m in mats[:1]], "color_render": "", "attributes": []}
        if gsplat:
            rec["gsplat"] = self.gsplat_attributes(attrs, N)
        if len(mats) > 1 and attrs.get("material_index") is not None:
            self.warn(f"point cloud {name}: every point uses the first material slot, as in Cycles")
        if self.wants_attributes(mats):
            for a in attrs:
                if a.name.startswith(".") or a.name in _SKIP_ATTRIBUTES or a.name == "radius" or a.domain != "POINT":
                    continue
                t = _ATTRIBUTE_TYPES.get(a.data_type)
                if t is None or len(a.data) != N:
                    continue
                vals = _get(a.data, t[2], N, t[1], _ATTRIBUTE_DTYPES.get(a.data_type, np.float32))
                rec["attributes"].append({"name": a.name, "type": t[0], "domain": "POINT", "comps": t[1],
                                          "data": b.add(vals.astype(np.float32, copy=False))})
            ca = getattr(pc, "color_attributes", None)
            if ca is not None and 0 <= getattr(ca, "render_color_index", -1) < len(ca):
                rec["color_render"] = ca[ca.render_color_index].name
        return rec

    def gsplat_attributes(self, attrs, N):
        """A splat cloud's own data as Cycles reads them (blender/pointcloud.cpp
        export_pointcloud_gsplat_attributes; scene/pointcloud.cpp create_missing_gsplat_attributes
        for the defaults): radiance:base (rgb, opacity), scale, rotation (written x y z w) and
        the spherical harmonics radiance:sh_0, sh_1, ... up to the first missing one."""
        b = self.blob

        def read(name, comps, prop, default, types):
            a = attrs.get(name)
            if a is None or a.domain != "POINT" or len(a.data) != N or a.data_type not in types:
                return np.tile(np.asarray(default, np.float32), N)
            return _get(a.data, prop, N, comps)

        base = read("radiance:base", 4, "vector", (0.0, 0.0, 0.0, 0.5), {"FLOAT4"})
        if attrs.get("radiance:base") is not None and attrs["radiance:base"].data_type == "FLOAT_COLOR":
            base = _get(attrs["radiance:base"].data, "color", N, 4)
        scale = read("scale", 3, "vector", (1e-3, 1e-3, 1e-3), {"FLOAT_VECTOR"})
        rot = read("rotation", 4, "value", (1.0, 0.0, 0.0, 0.0), {"QUATERNION"}).reshape(N, 4)
        rot = np.ascontiguousarray(rot[:, [1, 2, 3, 0]])  # w x y z -> x y z w
        sh = []
        for k in range(15):
            a = attrs.get(f"radiance:sh_{k}")
            if a is None or a.domain != "POINT" or a.data_type != "FLOAT_VECTOR" or len(a.data) != N:
                break
            sh.append(b.add(_get(a.data, "vector", N, 3)))
        return {"radiance_base": b.add(base), "scale": b.add(scale), "rotation": b.add(rot.astype(np.float32)),
                "sh": sh}

    def particle_hair(self, ob):
        """Index of the evaluated object's particle hair (its hair systems drawn as paths, as one
        curves record), exported at first use; -1 when it has none."""
        key = ("particle hair", ob.name)
        i = self.mesh_index.get(key)
        if i is None:
            rec = self.write_particle_hair(ob)
            if rec is not None:
                self.meshes.append(rec)
            i = self.mesh_index[key] = len(self.meshes) - 1 if rec is not None else -1
        return i

    def particle_hair_systems(self, ob):
        """The hair systems Cycles renders as curves (blender/curves.cpp
        object_has_particle_hair): Hair type, rendered as Path, their modifier enabled for render
        (final) or the viewport; none in particle-edit or edit mode."""
        if getattr(ob, "mode", "OBJECT") in {"PARTICLE_EDIT", "EDIT"}:
            return []
        render = self.dg.mode == "RENDER"
        out = []
        for md in getattr(ob, "modifiers", ()):
            if md.type != "PARTICLE_SYSTEM" or not (md.show_render if render else md.show_viewport):
                continue
            st = md.particle_system.settings
            if st.type == "HAIR" and st.render_type == "PATH":
                out.append(md.particle_system)
        return out

    def write_particle_hair(self, ob):
        """Cycles' particle hair sync (blender/curves.cpp ObtainCacheParticleData and
        ExportCurveSegments, Blender 5.3.1): each system of particle_hair_systems, its strands
        from Blender's path cache (co_hair: (2^steps) + 1 keys, the render or viewport steps,
        more for spiral kink, every key kept), children instead of parents when there are
        children (in the viewport, Display Amount of them), in object space; radius by the
        strand's length so far (shape, root and tip times half the radius scale, 0 at a closed
        tip); the system's material slot. All systems of the object make one curves record,
        its curves numbered on for Curves Info Random, as Cycles' one Hair geometry. Not
        exported (warned): the per-strand UV, vertex colour and Generated attributes Cycles
        takes from the emitter."""
        k = self.particle_hair_keys(ob)
        if k is None:
            return None
        P, R, counts, cmat, mats = k
        used = sorted({int(c) for c in np.unique(cmat)})
        used_mats = [mats[i] for i in used if i < len(mats)]
        K, N = len(P), len(counts)
        first = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.uint32)
        cs = self.dg.scene_eval.cycles_curves if hasattr(self.dg.scene_eval, "cycles_curves") else None
        rnd = (_hash_uint(np.arange(N, dtype=np.uint32), 0).astype(np.float64) * (1.0 / 0xFFFFFFFF)).astype(np.float32)
        b = self.blob
        rec = {"name": ob.name + " particle hair", "kind": "curves", "keys": K, "curves": N,
               "positions": b.add(P), "radius": b.add(R),
               "curve_first": b.add(first), "curve_materials": b.add(cmat), "random": b.add(rnd),
               "shape": cs.shape if cs is not None else "RIBBONS", "linear": False,
               "materials": [self.material(m) for m in mats], "attributes": [], "uv_render": "",
               "color_render": ""}
        me = ob.data if ob.type == "MESH" else None
        if me is None:
            return rec
        if self.wants_generated(used_mats):
            # Generated: each strand's first key in the emitter's texture space.
            rec["texspace_location"] = list(me.texspace_location)
            rec["texspace_size"] = list(me.texspace_size)
            rec["attributes"].append({"name": ".parhelion_orco", "type": "FLOAT_VECTOR", "domain": "CURVE",
                                      "comps": 3, "data": b.add(np.ascontiguousarray(P[first], np.float32))})
        if self.wants_attributes(used_mats) or _reads_surface_data(used_mats):
            self._particle_hair_emitter_attributes(ob, me, N, rec)
        return rec

    def _particle_hair_emitter_attributes(self, ob, me, N, rec):
        """Cycles' ObtainCacheParticleUV and ObtainCacheParticleVcol: per strand, every UV map
        (the active render one is the default) and every byte colour on corners (sRGB decoded)
        of the emitter where the strand grows, in particle_hair_keys' strand order."""
        render = self.dg.mode == "RENDER"
        uv_names = [u.name for u in me.uv_layers]
        default_uv = next((u.name for u in me.uv_layers if u.active_render), "")
        vcols = [a.name for a in me.color_attributes if a.data_type == "BYTE_COLOR" and a.domain == "CORNER"]
        if not uv_names and not vcols:
            return
        mods = {md.particle_system.name: md for md in ob.modifiers if md.type == "PARTICLE_SYSTEM"}
        uvs = [[] for _ in uv_names]
        cols = [[] for _ in vcols]
        for ps in self.particle_hair_systems(ob):
            md = mods.get(ps.name)
            st = ps.settings
            parents, children = len(ps.particles), len(ps.child_particles)
            if not render:
                children = int(float(children) * st.display_percentage / 100.0)
            start = parents if st.child_type != "NONE" and children else 0
            if parents + children - start <= 0 or md is None:
                continue
            for pa_no in range(start, parents + children):
                # Cycles passes the strand's particle, or the first for children.
                pa = ps.particles[pa_no if pa_no < parents else 0] if parents else None
                for j in range(len(uv_names)):
                    uvs[j].append(tuple(ps.uv_on_emitter(md, pa, particle_no=pa_no, uv_no=j)) if pa else (0.0, 0.0))
                for j in range(len(vcols)):
                    c = tuple(ps.mcol_on_emitter(md, pa, particle_no=pa_no, vcol_no=j)) if pa else (0.0, 0.0, 0.0)
                    cols[j].append(c)
        b = self.blob
        for name, vals in zip(uv_names, uvs):
            if len(vals) != N:
                continue
            rec["attributes"].append({"name": name, "type": "FLOAT2", "domain": "CURVE", "comps": 2,
                                      "data": b.add(np.array(vals, np.float32))})
            if name == default_uv:
                rec["uv_render"] = name
        for name, vals in zip(vcols, cols):
            if len(vals) != N:
                continue
            rgb = _rec709_to_working_space(_srgb_to_linear(np.array(vals, np.float64)[:, :3]))
            rgba = np.concatenate([rgb, np.ones((N, 1))], axis=1).astype(np.float32)
            rec["attributes"].append({"name": name, "type": "FLOAT_COLOR", "domain": "CURVE", "comps": 4,
                                      "data": b.add(rgba)})
        ca = me.color_attributes
        if 0 <= ca.render_color_index < len(ca) and ca[ca.render_color_index].name in vcols:
            rec["color_render"] = ca[ca.render_color_index].name

    def particle_hair_keys(self, ob):
        """The particle hair of write_particle_hair at the current frame: (keys (K, 3), radii,
        keys per strand, material slot per strand, material slots), float32 keys and radii in
        object space; None without strands."""
        render = self.dg.mode == "RENDER"
        mats = object_materials(ob, self.dg.view_layer)
        im = np.array(ob.matrix_world.inverted(), np.float64)
        pos, rad, counts, cmat = [], [], [], []
        for ps in self.particle_hair_systems(ob):
            st = ps.settings
            parents, children = len(ps.particles), len(ps.child_particles)
            if not render:
                children = int(float(children) * st.display_percentage / 100.0)
            start = parents if st.child_type != "NONE" and children else 0
            n = parents + children - start
            if n <= 0:
                continue
            steps = (1 << (st.render_step if render else st.display_step)) + 1
            if st.kink == "SPIRAL":
                steps += st.kink_extra_steps
            co = np.empty((n, steps, 3), np.float64)
            hair = ps.co_hair
            for i in range(n):
                row = co[i]
                for k in range(steps):
                    c = hair(ob, particle_no=start + i, step=k)
                    # BKE_particle_co_hair writes nothing past the strand's cached segments;
                    # Cycles passes the previous point in, so the strand stops there. Python
                    # gets zeros instead.
                    row[k] = row[k - 1] if k > 0 and c[0] == 0.0 and c[1] == 0.0 and c[2] == 0.0 else c
            co = co @ im[:3, :3].T + im[:3, 3]
            seg = np.linalg.norm(np.diff(co, axis=1), axis=2)            # (n, steps - 1)
            t = np.concatenate([np.zeros((n, 1)), np.cumsum(seg, axis=1)], axis=1)
            length = t[:, -1:]
            # shaperadius(shape, root, tip, time), time = length so far / curve length
            x = 1.0 - np.divide(t, length, out=np.zeros_like(t), where=length > 0)
            sh = st.shape
            if sh < 0.0:
                x = x ** (1.0 + sh)
            elif sh > 0.0:
                x = x ** (1.0 / (1.0 - sh))
            half = st.radius_scale * 0.5          # Cycles: Radius Scale is a diameter
            root, tip = half * st.root_radius, half * st.tip_radius
            r = x * (root - tip) + tip
            if st.use_close_tip:
                r[:, -1] = 0.0
            pos.append(co.reshape(-1, 3))
            rad.append(r.reshape(-1))
            counts.append(np.full(n, steps, np.int64))
            cmat.append(np.full(n, min(max(st.material - 1, 0), max(len(mats) - 1, 0)), np.uint32))
        if not counts:
            return None
        return (np.concatenate(pos).astype(np.float32), np.concatenate(rad).astype(np.float32),
                np.concatenate(counts), np.concatenate(cmat), mats)

    def write_mesh(self, me, name, mats, orco=None, subd=None):
        b = self.blob
        V, C, F = len(me.vertices), len(me.loops), len(me.polygons)
        tris = me.loop_triangles
        T = len(tris)
        rec = {"name": name, "vertices": V, "corners": C, "triangles": T, "faces": F,
               "positions": b.add(_get(me.vertices, "co", V, 3)),
               "corner_verts": b.add(_get(me.loops, "vertex_index", C, 1, np.int32)),
               "normals_domain": me.normals_domain,
               "normals": b.add(_normals(me, V, F, C)),
               "tri_corners": b.add(_get(tris, "loops", T, 3, np.int32)),
               "tri_faces": b.add(_get(tris, "polygon_index", T, 1, np.int32)),
               "face_materials": b.add(_get(me.polygons, "material_index", F, 1, np.int32)),
               "materials": [self.material(m) for m in mats],
               "uv": None, "tangents": None, "tangent_signs": None,
               "texspace_location": list(me.texspace_location), "texspace_size": list(me.texspace_size),
               "color_render": "", "attributes": []}
        if subd is None and me.normals_domain == "CORNER" and \
                any(m is not None and m.displacement_method != "BUMP" for m in mats):
            # True displacement keeps sharp edges' corner normals and gives flat
            # faces their new face normal (scene/displace.cpp; Cycles' smooth flags).
            rec["face_smooth"] = b.add(_get(me.polygons, "use_smooth", F, 1, bool).astype(np.uint32))
        uv = next((u for u in me.uv_layers if u.active_render), None)
        if subd is not None:
            rec["subd"] = self._subd_record(me, subd)
        if uv is not None:
            rec["uv"] = {"name": uv.name, "data": b.add(_get(uv.uv, "vector", C, 2))}
        if uv is not None and subd is None:  # diced meshes get their tangents in the renderer
            try:
                me.calc_tangents(uvmap=uv.name)
            except RuntimeError as e:  # n-gons: the loader makes per-vertex tangents
                self.warn(f"mesh {name}: no MikkTSpace tangents ({e})")
            else:
                rec["tangents"] = b.add(_get(me.loops, "tangent", C, 3))
                rec["tangent_signs"] = b.add(_get(me.loops, "bitangent_sign", C, 1))
                me.free_tangents()
        if subd is None:
            # MikkTSpace tangents of the other UV maps the materials name (Cycles' mikk_compute_tangents
            # per map; the renderer's per-vertex tangents only when Blender cannot make them).
            names = set()
            for m in mats:
                if m is not None and m.use_nodes:
                    names |= _tangent_uv_maps(m.node_tree)
            for uvn in sorted(names):
                if (uv is not None and uvn == uv.name) or uvn not in me.uv_layers:
                    continue
                try:
                    me.calc_tangents(uvmap=uvn)
                except RuntimeError:
                    continue
                tg = np.concatenate([_get(me.loops, "tangent", C, 3).reshape(C, 3),
                                     _get(me.loops, "bitangent_sign", C, 1).reshape(C, 1)], axis=1)
                me.free_tangents()
                rec["attributes"].append({"name": _TANGENT_PREFIX + uvn, "type": "FLOAT4", "domain": "CORNER",
                                          "comps": 4, "data": b.add(np.ascontiguousarray(tg, np.float32))})
        ca = me.color_attributes
        if 0 <= ca.render_color_index < len(ca):
            rec["color_render"] = ca[ca.render_color_index].name
        if self.wants_attributes(mats):
            E = len(me.edges)
            counts = {"POINT": V, "CORNER": C, "FACE": F, "EDGE": E}
            for a in me.attributes:
                if a.name.startswith(".") or a.name in _SKIP_ATTRIBUTES:
                    continue
                t = _ATTRIBUTE_TYPES.get(a.data_type)
                if t is None or a.domain not in counts:
                    continue
                n = counts[a.domain]
                if len(a.data) != n:
                    continue
                vals = _get(a.data, t[2], n, t[1], _ATTRIBUTE_DTYPES.get(a.data_type, np.float32))
                domain = a.domain
                if domain == "EDGE":
                    vals, domain = _edge_to_point(me, V, E, vals, t[1], a.data_type == "BOOLEAN"), "POINT"
                rec["attributes"].append({"name": a.name, "type": t[0], "domain": domain, "comps": t[1],
                                          "data": b.add(vals.astype(np.float32, copy=False))})
            extras = set()
            for m in mats:
                if m is not None and m.use_nodes:
                    extras |= _tree_geometry_extras(m.node_tree)
            if extras:
                cv = _get(me.loops, "vertex_index", C, 1, np.int32)
                if "Pointiness" in extras:
                    vals = _pointiness(me, V, _get(me.vertices, "co", V, 3))
                    rec["attributes"].append({"name": GEOMETRY_EXTRAS["Pointiness"], "type": "FLOAT",
                                              "domain": "POINT", "comps": 1, "data": b.add(vals)})
                if "Random Per Island" in extras:
                    vals = _random_per_island(me, V, F, cv)
                    rec["attributes"].append({"name": GEOMETRY_EXTRAS["Random Per Island"], "type": "FLOAT",
                                              "domain": "FACE", "comps": 1, "data": b.add(vals)})
        if orco is not None:
            # Undeformed positions for Generated (scene/svm_compiler.h kOrcoAttribute).
            rec["attributes"].append({"name": ".parhelion_orco", "type": "FLOAT_VECTOR", "domain": "POINT",
                                      "comps": 3, "data": b.add(np.ascontiguousarray(orco, np.float32))})
        return rec


def _hash_uint(k, ky=None):
    """Cycles' hash_uint (util/hash.h: lookup3's final mix), vectorised over uint32 arrays;
    with ky, hash_uint2(k, ky)."""
    with np.errstate(over="ignore"):
        k = np.asarray(k, np.uint32)
        n = 1 if ky is None else 2
        a = np.full(k.shape, (0xdeadbeef + (n << 2) + 13) & 0xFFFFFFFF, np.uint32)
        b = a.copy()
        c = a.copy()
        if ky is not None:
            b = b + np.asarray(ky, np.uint32)
        a = a + k

        def rot(x, s):
            return (x << np.uint32(s)) | (x >> np.uint32(32 - s))
        c ^= b; c -= rot(b, 14)
        a ^= c; a -= rot(c, 11)
        b ^= a; b -= rot(a, 25)
        c ^= b; c -= rot(b, 16)
        a ^= c; a -= rot(c, 4)
        b ^= a; b -= rot(a, 14)
        c ^= b; c -= rot(b, 24)
    return c


def _random_per_island(me, V, F, corner_verts):
    """Cycles' attr_create_random_per_island (blender/mesh.cpp): a union-find over the edges in
    their order (util/disjoint_set.h: union by rank, path compression), then each face's
    hash_uint_to_float of its first vertex's root. Per face here (Cycles stores it per
    triangle from the triangle's first corner, the same island)."""
    E = len(me.edges)
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2).tolist()
    parent = list(range(V))
    rank = [0] * V

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r
    for v0, v1 in ev:
        x, y = find(v0), find(v1)
        if x == y:
            continue
        if rank[x] < rank[y]:
            x, y = y, x
        parent[y] = x
        if rank[x] == rank[y]:
            rank[x] += 1
    roots = np.array([find(v) for v in range(V)], np.uint32) if V else np.zeros(0, np.uint32)
    loop_start = _get(me.polygons, "loop_start", F, 1, np.int32)
    first = corner_verts[loop_start] if F else np.zeros(0, np.int32)
    return (_hash_uint(roots[first]).astype(np.float64) * (1.0 / 0xFFFFFFFF)).astype(np.float32)


def _pointiness(me, V, pos):
    """Cycles' attr_create_pointiness (blender/mesh.cpp): vertices closer than sqrt(FLT_EPSILON)
    count as one (here: equal after rounding to 1e-4); the angle between the welded vertex
    normal and the mean of its unit edges, over pi, then averaged with its one-ring."""
    if V == 0:
        return np.zeros(0, np.float32)
    E = len(me.edges)
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2)
    vn = _get(me.vertices, "normal", V, 3).astype(np.float64).reshape(-1, 3)
    pos = pos.reshape(-1, 3)
    _, orig = np.unique(np.round(pos.astype(np.float64) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    orig = orig.ravel()
    G = int(orig.max()) + 1
    n = np.zeros((G, 3))
    np.add.at(n, orig, vn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    gpos = np.zeros((G, 3))
    gpos[orig] = pos
    e = np.sort(orig[ev], axis=1)
    e = np.unique(e[e[:, 0] != e[:, 1]], axis=0) if E else np.zeros((0, 2), np.int64)
    d = gpos[e[:, 1]] - gpos[e[:, 0]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    acc = np.zeros((G, 3))
    cnt = np.zeros(G)
    np.add.at(acc, e[:, 0], d)
    np.add.at(acc, e[:, 1], -d)
    np.add.at(cnt, e[:, 0], 1)
    np.add.at(cnt, e[:, 1], 1)
    raw = np.zeros(G)
    has = cnt > 0
    cosang = np.einsum("ij,ij->i", n[has], acc[has] / cnt[has, None])
    raw[has] = np.arccos(np.clip(cosang, -1.0, 1.0)) / np.pi
    blur = raw.copy()
    np.add.at(blur, e[:, 0], raw[e[:, 1]])
    np.add.at(blur, e[:, 1], raw[e[:, 0]])
    blur /= cnt + 1
    return blur[orig].astype(np.float32)


class ObjectCulling:
    """Cycles' camera and distance culling (blender/object_cull.cpp): with Simplify on, objects
    flagged for it (object.cycles.use_camera_cull / use_distance_cull) whose bounding box is
    outside the camera's view (plus Camera Cull margin) or farther than Distance Cull margin are
    left out. Perspective and orthographic cameras only, not multi-view. The scene camera is used
    (Cycles' viewport uses the view at its last object sync)."""

    def __init__(self, scene, camera):
        self.camera_cull = self.distance_cull = False
        r, c = scene.render, scene.cycles
        if not r.use_simplify or camera is None or camera.type != "CAMERA":
            return
        cd = camera.data
        if cd.type not in ("PERSP", "ORTHO") or r.use_multiview:
            return
        self.camera_cull = bool(c.use_camera_cull)
        self.distance_cull = bool(c.use_distance_cull) and c.distance_cull_margin != 0.0
        self.cmargin, self.dmargin = c.camera_cull_margin, c.distance_cull_margin
        m = camera.matrix_world.normalized()
        self.cam_pos = m.translation.copy()
        self.to_cam = m.inverted()
        frame = cd.view_frame(scene=scene)          # (top right, bottom right, bottom left, top left)
        self.ortho = cd.type == "ORTHO"
        self.d = -frame[0].z                         # the frame's distance (perspective)
        self.min_x, self.max_x = frame[2].x, frame[1].x
        self.min_y, self.max_y = frame[1].y, frame[0].y
        self.near, self.far = cd.clip_start, cd.clip_end

    def active(self):
        return self.camera_cull or self.distance_cull

    def test(self, ob, matrix):
        """True when the object instance (matrix: its world matrix) is culled."""
        cc = self.camera_cull and ob.cycles.use_camera_cull
        dc = self.distance_cull and ob.cycles.use_distance_cull
        if not cc and not dc:
            return False
        from mathutils import Vector
        bb = [matrix @ Vector(v) for v in ob.bound_box]
        camera_culled = cc and self._test_camera(bb)
        distance_culled = dc and self._test_distance(bb)
        return (camera_culled and distance_culled) or (camera_culled and not dc) or (distance_culled and not cc)

    def _test_camera(self, bb):
        # Cycles' worldtondc: x, y in [0, 1] over the camera's view; c.z the depth mapped by the
        # projection (perspective: far (z - near) / (far - near) over w = z; orthographic:
        # (z - near) / (far - near), w = 1).
        n, f, m = self.near, self.far, self.cmargin
        lo, hi = [1e30, 1e30], [-1e30, -1e30]
        all_behind = True
        for p in bb:
            q = self.to_cam @ p
            z = -q.z
            if self.ortho:
                x, y = q.x, q.y
                cz = (z - n) / (f - n)
            else:
                w = z if z != 0.0 else 1e-30
                x, y = q.x * self.d / w, q.y * self.d / w
                cz = f * (z - n) / (f - n)
            px = (x - self.min_x) / (self.max_x - self.min_x)
            py = (y - self.min_y) / (self.max_y - self.min_y)
            if cz < 0.0:
                px, py = 1.0 - px, 1.0 - py
            if cz >= -m:
                all_behind = False
            lo = [min(lo[0], px), min(lo[1], py)]
            hi = [max(hi[0], px), max(hi[1], py)]
        if all_behind:
            return True
        return lo[0] >= 1.0 + m or lo[1] >= 1.0 + m or hi[0] <= -m or hi[1] <= -m

    def _test_distance(self, bb):
        c = self.cam_pos
        lo = [min(p[i] for p in bb) for i in range(3)]
        hi = [max(p[i] for p in bb) for i in range(3)]
        d2 = sum((c[i] - max(min(hi[i], c[i]), lo[i])) ** 2 for i in range(3))
        return d2 > self.dmargin * self.dmargin


# Cycles' ray visibility bits as the renderer packs them (kernel/types.h):
# K_VIS_CAMERA, K_VIS_SHADOW, and K_EXCL_* for the ray types turned off.
_VIS_EXCL = (("diffuse", 256), ("glossy", 512), ("transmission", 1024), ("volume_scatter", 2048))


def ray_visibility(ob):
    """Cycles' object_ray_visibility (blender/object.cpp) in the renderer's bits, with the
    Shadow Catcher flag (8192, ORed with an instancer's as Cycles' set_is_shadow_catcher) and
    the shadow caustics caster and receiver flags (16384, 32768; Cycles' object.cpp)."""
    v = (1 if ob.visible_camera else 0) | (2 if ob.visible_shadow else 0)
    if getattr(ob, "is_shadow_catcher", False):
        v |= 8192
    cy = getattr(ob, "cycles", None)
    if cy is not None:
        v |= (16384 if getattr(cy, "is_caustics_caster", False) else 0) | \
             (32768 if getattr(cy, "is_caustics_receiver", False) else 0)
    for k, bit in _VIS_EXCL:
        if not getattr(ob, "visible_" + k, True):
            v |= bit
    return v


def layer_filters(view_layer):
    """Cycles' view-layer filters (blender/sync.cpp sync_view_layer): (Surfaces, Curves,
    Volumes). A bake keeps surfaces, as Cycles does (there is nothing to bake to otherwise)."""
    if view_layer is None:
        return True, True, True
    return (bool(getattr(view_layer, "use_solid", True)) or BAKING,
            bool(getattr(view_layer, "use_strand", True)), bool(getattr(view_layer, "use_volumes", True)))


def material_override(view_layer):
    """The view layer's Material Override (Cycles' find_used_shaders), else None."""
    return getattr(view_layer, "material_override", None) if view_layer is not None else None


def object_materials(ob, view_layer):
    """An object's materials as Cycles uses them (blender/geometry.cpp find_used_shaders): its
    slots (else its data's), every one the view layer's Material Override when there is one (at
    least one slot then)."""
    mats = [s.material for s in getattr(ob, "material_slots", ())]
    if not mats and hasattr(ob.data, "materials"):
        mats = list(ob.data.materials)
    ov = material_override(view_layer)
    if ov is not None and ob.type != "LIGHT":
        return [ov] * max(len(mats), 1)
    return mats


def _indirect_only_objects(view_layer, flag="indirect_only"):
    """Names of the objects in view-layer collections set to Indirect Only (BASE_INDIRECT_ONLY),
    or with flag "holdout" to Holdout (BASE_HOLDOUT)."""
    names = set()

    def walk(lc, on):
        on = on or getattr(lc, flag)
        if on:
            names.update(o.name for o in lc.collection.all_objects)
        for c in lc.children:
            walk(c, on)
    if view_layer is not None:
        walk(view_layer.layer_collection, False)
    return names


# Cycles' object motion blur (blender/util.h object_motion_steps, object_use_deform_motion;
# scene/object.cpp Object::update_motion). Object::MAX_MOTION_STEPS.
_MAX_MOTION_STEPS = 129


def _cycles_prop(ob, name, default):
    c = getattr(ob, "cycles", None)
    return getattr(c, name, default) if c is not None else default


def object_motion_steps(parent, ob):
    """Cycles' object_motion_steps: 0 without motion blur, else 2^steps + 1 transforms, the
    instancer's Motion Blur and Steps counting too."""
    if not _cycles_prop(ob, "use_motion_blur", True):
        return 0
    steps = max(1, _cycles_prop(ob, "motion_steps", 1))
    if parent is not None and parent != ob:
        if not _cycles_prop(parent, "use_motion_blur", True):
            return 0
        steps = max(steps, _cycles_prop(parent, "motion_steps", 1))
    return min((2 << (steps - 1)) + 1, _MAX_MOTION_STEPS)


def fluid_gas_domain(ob):
    """The smoke (gas) domain settings of a mesh object's Fluid modifier, or None: Cycles renders
    such a mesh as a volume of its grids, not as a surface (blender/volume.cpp,
    object_fluid_gas_domain_find)."""
    if ob is None or ob.type != "MESH":
        return None
    for md in ob.modifiers:
        if md.type == "FLUID" and md.fluid_type == "DOMAIN" and md.domain_settings.domain_type == "GAS":
            return md.domain_settings
    return None


def object_use_deform_motion(parent, ob):
    use = _cycles_prop(ob, "use_deform_motion", True)
    if use and parent is not None and parent != ob:
        use = _cycles_prop(parent, "use_deform_motion", True)
    return use


def _motion_key(inst, ob):
    """Cycles' ObjectKey without the particle-hair flag (an emitter and its hair move together):
    instancer, persistent id, object."""
    if inst.is_instance:
        return (inst.parent.name if inst.parent else "", tuple(inst.persistent_id), ob.name)
    return ("", (), ob.name)


def _update_motion(keys, centre, hide_on_missing):
    """Cycles' Object::update_motion: keys (None where the object was missing) with the centre
    copied in; the last key dropped if missing after a real one; None for no motion; [] to hide
    (a particle missing at some step)."""
    keys = list(keys)
    have = False
    for i, k in enumerate(keys):
        if k is None:
            if hide_on_missing:
                return []
            if have and i == len(keys) - 1:
                return keys[:-1]
            keys[i] = centre
        have = have or keys[i] != centre
    return keys if have else None


def _curve_keys(cv):
    """A Curves datablock's control points and radii (0.005 without a radius attribute), as
    Cycles reads them (blender/curves.cpp)."""
    K = len(cv.points)
    attrs = cv.attributes
    pos = _get(attrs["position"].data, "vector", K, 3)
    ra = attrs.get("radius")
    rad = (_get(ra.data, "value", K, 1) if ra is not None and ra.domain == "POINT" and ra.data_type == "FLOAT"
           else np.full(K, 0.005, np.float32))
    return pos, rad.astype(np.float32, copy=False)


def gpu_subdivided(ob, viewport):
    """Whether Blender may have left a mesh object's last Subdivision Surface modifier to the GPU
    (Preferences > Viewport > GPU Subdivision, viewport depsgraphs only): its evaluated data is
    then the unsubdivided cage and to_mesh() applies the subdivision, as Cycles'
    BKE_mesh_wrapper_ensure_subdivision (blender/util.h object_get_data)."""
    if not viewport or ob is None or ob.type != "MESH":
        return False
    mods = [md for md in ob.original.modifiers if md.show_viewport]
    if not mods or mods[-1].type != "SUBSURF":
        return False
    try:
        return bool(bpy.context.preferences.system.use_gpu_subdivision)
    except AttributeError:
        return True


_FEATURES = None


def renderer_features():
    """The renderer build's features ({"opensubdiv": bool}): $PARHELION_OPENSUBDIV (the
    renderer sets it for the Blender it runs), else `parhelion --features`, asked once."""
    global _FEATURES
    v = os.environ.get("PARHELION_OPENSUBDIV")
    if v in ("0", "1"):
        return {"opensubdiv": v == "1"}
    if _FEATURES is None:
        try:
            from .engine import binary_path
            out = subprocess.run([binary_path(), "--features"], capture_output=True, text=True, timeout=20)
            _FEATURES = json.loads(out.stdout)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            _FEATURES = {}
    return _FEATURES


# Baking (engine.bake): Cycles turns adaptive subdivision off for the whole scene while it bakes
# (blender/sync.cpp: use_adaptive_subdivision = !b_bake_target), so meshes are Blender's own
# subdivided meshes, the triangles Blender's bake texels refer to.
BAKING = False


def adaptive_subsurf(ob, viewport):
    """Cycles' object_subdivision_modifier (blender/util.h): the object's last modifier when it is
    a Subdivision Surface modifier with Adaptive Subdivision, enabled for this kind of render;
    else None. Cycles then subdivides the cage itself (scene/mesh_subdivision.cpp)."""
    if ob is None or ob.type != "MESH" or BAKING:
        return None
    mods = ob.original.modifiers
    if not len(mods):
        return None
    md = mods[-1]
    if md.type != "SUBSURF" or not (md.show_viewport if viewport else md.show_render):
        return None
    return md if md.use_adaptive_subdivision else None


def mesh_at_level(ob, depsgraph, level):
    """The evaluated object's mesh with its last (Subdivision Surface) modifier at `level`
    (0: the cage Cycles dices). Blender subdivides that modifier lazily and every Python
    accessor applies it, so the level is set on the render's own evaluated copy for one
    re-evaluation (to_mesh with all data layers) and put back. Free with ob.to_mesh_clear()."""
    md = ob.modifiers[-1]
    levels = (md.levels, md.render_levels)
    md.levels = md.render_levels = level
    try:
        return ob.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        md.levels, md.render_levels = levels


_BOUNDARY = {"ALL": "EDGE_ONLY", "PRESERVE_CORNERS": "EDGE_AND_CORNER"}
_FVAR = {"NONE": "LINEAR_ALL", "PRESERVE_CORNERS": "LINEAR_CORNERS_ONLY",
         "PRESERVE_CORNERS_AND_JUNCTIONS": "LINEAR_CORNERS_PLUS1",
         "PRESERVE_CORNERS_JUNCTIONS_AND_CONCAVE": "LINEAR_CORNERS_PLUS2",
         "PRESERVE_BOUNDARIES": "LINEAR_BOUNDARIES", "SMOOTH_ALL": "LINEAR_NONE"}


def subd_settings(scene, md, viewport):
    """Cycles' create_subd_mesh settings (blender/mesh.cpp): dicing rate in pixels (at least
    0.1) or scene units, Max Subdivisions, the scheme, boundary and UV smoothing."""
    c = scene.cycles
    rate = c.preview_dicing_rate if viewport else c.dicing_rate
    pixel = md.adaptive_space != "OBJECT"
    return {"type": "CATMULL_CLARK" if md.subdivision_type == "CATMULL_CLARK" else "LINEAR",
            "boundary": _BOUNDARY.get(md.boundary_smooth, "EDGE_AND_CORNER"),
            "fvar": _FVAR.get(md.uv_smooth, "LINEAR_CORNERS_ONLY"),
            "space": "PIXEL" if pixel else "OBJECT",
            "dicing_rate": max(0.1, md.adaptive_pixel_size * rate) if pixel else md.adaptive_object_edge_length * rate,
            "max_level": c.max_subdivisions, "use_creases": md.use_creases}


def dicing_record(depsgraph, size=None):
    """Cycles' dicing camera (blender/camera.cpp): the scene's Dicing Camera, else its camera, at
    the full render size (or `size`, the viewport's): its matrix (normalised), the image plane
    at unit depth (perspective) or in scene units (orthographic) from Camera.view_frame, which
    includes lens shift and sensor fit, and Offscreen Dicing Scale. None without a camera."""
    scene = depsgraph.scene_eval
    cam = getattr(scene.cycles, "dicing_camera", None) or scene.camera
    if cam is None or cam.type != "CAMERA":
        return None
    cam = cam.evaluated_get(depsgraph)
    cd, r = cam.data, scene.render
    w = max(1, int(r.resolution_x * r.resolution_percentage / 100))
    h = max(1, int(r.resolution_y * r.resolution_percentage / 100))
    if size is not None:
        w, h = max(1, int(size[0])), max(1, int(size[1]))
    view = size is not None
    corners = cd.view_frame(scene=scene)
    if cd.type == "PERSP":
        xs = [v.x / -v.z for v in corners]
        ys = [v.y / -v.z for v in corners]
    else:
        xs = [v.x for v in corners]
        ys = [v.y for v in corners]
    rec = {"type": {"PERSP": "PERSP", "ORTHO": "ORTHO"}.get(cd.type, "PANO"),
           "matrix": _flat(cam.matrix_world.normalized()), "frame": [min(xs), max(xs), min(ys), max(ys)],
           "width": w, "height": h, "offscreen_scale": float(scene.cycles.offscreen_dicing_scale)}
    if view:
        rec["view"] = True  # the viewport's size: the renderer keeps it (blend_data.cpp)
    if cd.type == "PANO":
        pt = getattr(cd, "panorama_type", "")
        rec["pano_fov"] = (cd.longitude_max - cd.longitude_min if pt == "EQUIRECTANGULAR"
                           else getattr(cd, "fisheye_fov", math.pi))
    return rec


def view_dicing_record(depsgraph, region_data, size):
    """The viewport's dicing camera (Cycles' BlenderSync::sync_view): the scene's Dicing Camera
    at the viewport's size if it has one, else the 3D view itself as the viewport renders it,
    at the region's full size (`size`), in dicing_record's form. The image plane comes from the
    view's window matrix (zoom and offset of a camera view included): perspective
    ndc = w00 x / -z - w02, orthographic ndc = w00 x + w03. A panoramic camera view dices
    with the camera (dicing_record)."""
    scene = depsgraph.scene_eval
    if getattr(scene.cycles, "dicing_camera", None) is not None:
        return dicing_record(depsgraph, size)
    if region_data.view_perspective == "CAMERA" and scene.camera is not None \
            and scene.camera.type == "CAMERA" and scene.camera.data.type == "PANO":
        return dicing_record(depsgraph, size)
    w = region_data.window_matrix
    m = region_data.view_matrix.inverted().normalized()
    if region_data.is_perspective:
        frame = [(-1.0 + w[0][2]) / w[0][0], (1.0 + w[0][2]) / w[0][0],
                 (-1.0 + w[1][2]) / w[1][1], (1.0 + w[1][2]) / w[1][1]]
    else:
        frame = [(-1.0 - w[0][3]) / w[0][0], (1.0 - w[0][3]) / w[0][0],
                 (-1.0 - w[1][3]) / w[1][1], (1.0 - w[1][3]) / w[1][1]]
    return {"type": "PERSP" if region_data.is_perspective else "ORTHO", "matrix": _flat(m),
            "frame": [float(x) for x in frame], "width": max(1, int(size[0])),
            "height": max(1, int(size[1])), "offscreen_scale": float(scene.cycles.offscreen_dicing_scale),
            "view": True}


def uniform_level(ob, me, settings, dicing):
    """The fallback without OpenSubdiv: one subdivision level that brings every cage edge to the
    dicing rate (pixels at its midpoint on the dicing camera, or scene units), at most Max
    Subdivisions. Each level halves an edge."""
    E = len(me.edges)
    if E == 0:
        return 0
    V = len(me.vertices)
    pos = _get(me.vertices, "co", V, 3).reshape(-1, 3).astype(np.float64)
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2)
    m = np.array(ob.matrix_world, np.float64)
    wp = pos @ m[:3, :3].T + m[:3, 3]
    a, b = wp[ev[:, 0]], wp[ev[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    if settings["space"] == "PIXEL" and dicing is not None:
        cm = np.array(dicing["matrix"], np.float64).reshape(4, 4)
        mid = (a + b) * 0.5 - cm[:3, 3]
        l, rgt = dicing["frame"][0], dicing["frame"][1]
        px = (rgt - l) / dicing["width"]
        if dicing["type"] == "PERSP":
            px = px * np.linalg.norm(mid, axis=1)
        length = length / np.maximum(px, 1e-12)
    n = float(np.max(length)) / max(settings["dicing_rate"], 1e-6)
    return int(min(max(math.ceil(math.log2(n)) if n > 1.0 else 0, 0), settings["max_level"]))


def evaluated_mesh(ob, viewport):
    """(mesh, temporary) of an evaluated mesh object with every modifier applied; a temporary
    mesh is freed with ob.to_mesh_clear()."""
    if gpu_subdivided(ob, viewport):
        try:
            return ob.to_mesh(), True
        except RuntimeError:
            pass
    return ob.data, False


def _deform_state(ob, domain=None, viewport=False):
    """A deforming mesh at the current frame: (positions, normals in domain, or the mesh's own
    normals domain, domain, (vertices, corners, faces)); for a Curves object (positions, radii,
    "CURVES", keys per curve); None without either."""
    if ob is not None and ob.type == "CURVES":
        cv = ob.data
        pos, rad = _curve_keys(cv)
        K, N = len(cv.points), len(cv.curves)
        first = _get(cv.curves, "first_point_index", N, 1, np.int32).reshape(-1).astype(np.int64)
        return pos.reshape(-1, 3), rad, "CURVES", np.diff(np.append(first, K))
    if ob is None or ob.type != "MESH":
        me, temp = (ob.data if ob is not None else None), False
    else:
        me, temp = evaluated_mesh(ob, viewport)
    try:
        if me is None or not hasattr(me, "vertices"):
            return None
        V, C, F = len(me.vertices), len(me.loops), len(me.polygons)
        d = domain or me.normals_domain
        n = (_get(me.vertex_normals, "vector", V, 3) if d == "POINT" else
             _get(me.polygon_normals, "vector", F, 3) if d == "FACE" else
             _get(me.corner_normals, "vector", C, 3))
        return _get(me.vertices, "co", V, 3), n, d, (V, C, F)
    finally:
        if temp:
            ob.to_mesh_clear()


def _cage_state(ob, depsgraph):
    """An adaptively subdivided mesh's cage at the current frame, as _deform_state with no
    normals (the renderer takes them from the limit surface at each step, as Cycles'
    subdivision motion position attribute) and the domain "CAGE"."""
    if ob is None or ob.type != "MESH":
        return None
    try:
        me = mesh_at_level(ob, depsgraph, 0)
    except RuntimeError:
        return None
    try:
        if me is None:
            return None
        V, C, F = len(me.vertices), len(me.loops), len(me.polygons)
        return _get(me.vertices, "co", V, 3), np.zeros(0, np.float32), "CAGE", (V, C, F)
    finally:
        ob.to_mesh_clear()


def export_geometry(depsgraph, bin_path, warn=print, boxes=(), files=None, motion=None, motion_pass=False,
                    dicing=None):
    """Writes the geometry of depsgraph's scene to bin_path; returns the JSON index.
    boxes: (name, lo, hi, material[, object name, matrix]) of box meshes to add, in Blender
    axes: with an object, in its space under the matrix, as an instance of that object. files: a
    MeshFiles for meshes in files of their own, kept between exports. motion: (frame_set,
    shutter_times) for Cycles' object motion blur, with the scene at the shutter's centre;
    the scene is back there on return. motion_pass: the motion is the Vector pass's (Cycles'
    MOTION_PASS: shutter_times one frame either side, three steps for every object, deformation
    whatever the objects' Motion Blur settings). dicing: the dicing camera (dicing_record's
    form; the viewport's view_dicing_record), else the scene's."""
    t0 = time.perf_counter()
    blob = _Blob(bin_path)
    ex = _Exporter(depsgraph, blob, warn, files, dicing)
    if files is not None:
        files.begin()
    names, meshes, matrices, colors, pass_index, random, visibility = [], [], [], [], [], [], []
    crypto, lightgroup, lightgroups = [], [], {}   # Cryptomatte ids, light group indices (passes.py)
    # Attribute nodes of type Object and Instancer: one RGBA per instance and name.
    attr_used = [(t, n) for t, n in object_attributes.used_attributes() if t != "VIEW_LAYER"]
    attr_values, attr_gn = [], object_attributes.InstanceAttributes()
    motion_info = []  # per instance: (key, Cycles' motion steps, particle, deform candidate)
    indirect_only = _indirect_only_objects(depsgraph.view_layer)
    held = _indirect_only_objects(depsgraph.view_layer, "holdout")
    use_surfaces, use_curves, _ = layer_filters(depsgraph.view_layer)
    instancer = []   # per instance: its instancer's name (Cycles' base_parent), "" for none
    scene = depsgraph.scene_eval
    culling = ObjectCulling(scene, scene.camera.evaluated_get(depsgraph) if scene.camera else None)
    culled = 0
    try:
        def add_instance(inst, ob, mi, hair=False):
            # Particle hair is part of its object in Cycles: the object's flags and random.
            names.append(ob.name + (" particle hair" if hair else ""))
            meshes.append(mi)
            m = inst.matrix_world
            matrices.extend((*m[0], *m[1], *m[2], *m[3]))
            colors.extend(ob.color)
            pass_index.append(ob.pass_index)
            crypto.extend((passes.crypto_id(ob.name), passes.crypto_id(passes.asset_name(ob))))
            # Cycles' object light group: the object's, else its instancer's (blender/object.cpp).
            lg = getattr(ob, "lightgroup", "") or (getattr(inst.parent, "lightgroup", "")
                                                   if inst.is_instance and inst.parent is not None else "")
            lightgroup.append(lightgroups.setdefault(lg, len(lightgroups)) if lg else -1)
            # Cycles' ray visibility (blender/object.cpp): the object's, and its
            # instancer's for an instance; Indirect Only collections hide it
            # from the camera unless it is a holdout.
            v = ray_visibility(ob)
            if inst.is_instance and inst.parent is not None:
                p = ray_visibility(inst.parent)
                v = (v & p & 3) | ((v | p) & ~3)
            # Holdout and Indirect Only come from the base in the view layer: an instance's
            # instancer (Cycles' base_parent flags), or OB_HOLDOUT of the object itself.
            base = inst.parent if inst.is_instance and inst.parent is not None else ob
            instancer.append(base.name if base is not ob else "")
            if base.name in indirect_only and not (ob.is_holdout or base.name in held):
                v &= ~1
            visibility.append(v)
            random.append((inst.random_id & 0xFFFFFFFF) / float(0xFFFFFFFF) if inst.is_instance
                          else object_random(ob.name))
            for t, n in attr_used:
                attr_values.extend(object_attributes.object_rgba(ob, n) if t == "OBJECT"
                                   else object_attributes.dupli_rgba(inst, n) if t == "DUPLI"
                                   else object_attributes.particle_rgba(inst, n, scene) if t == "PARTICLE"
                                   else object_attributes.instancer_rgba(inst, ob, n, attr_gn))
            parent = inst.parent if inst.is_instance else None
            steps = (3 if motion_pass else object_motion_steps(parent, ob)) if motion is not None else 0
            # Deformation candidates: particle hair (its strands are sampled per step, as
            # Cycles' sync_particle_hair), meshes and Curves objects with modifiers, shape keys
            # or a velocity attribute (_velocity_motion).
            deform = (steps and (motion_pass or object_use_deform_motion(parent, ob))
                      and (hair or (ob.type in {"MESH", "CURVES"}
                                    and (bool(ob.original.modifiers)
                                         or getattr(ob.original.data, "shape_keys", None) is not None
                                         or _velocity_attribute(ob) is not None))))
            if deform and not hair and adaptive_subsurf(ob, depsgraph.mode == "VIEWPORT") is not None:
                deform = "cage"     # the cage sampled per step, diced by the renderer (_cage_state)
            if steps and ob.type == "POINTCLOUD" and (motion_pass or object_use_deform_motion(parent, ob)):
                deform = "points"   # sampled for their deformation motion (_point_motion_steps)
                if getattr(ob.data, "type", "POINTS") == "GAUSSIAN_SPLAT" and not motion_pass:
                    warn(f"point cloud {ob.name}: splat centres move with motion blur, their scale, "
                         "rotation and opacity hold the frame's (Cycles blurs them too)")
            motion_info.append((_motion_key(inst, ob), steps,
                                inst.is_instance and inst.particle_system is not None,
                                deform if deform in ("points", "cage") else ("hair" if hair else "obj") if deform
                                else False))

        for inst in depsgraph.object_instances:
            ob = inst.object
            if viewport_hidden(inst):
                continue
            if culling.active() and ob.type not in {"LIGHT", "CAMERA", "EMPTY"} and culling.test(ob, inst.matrix_world):
                culled += 1
                continue
            # Particle hair, drawn whether or not the emitter is (Show Emitter); the view layer's
            # Curves filter takes it and Curves objects out, its Surfaces filter meshes.
            hair = (ex.particle_hair(ob) if use_curves and inst.show_particles and ex.particle_hair_systems(ob)
                    else -1)
            if hair >= 0:
                add_instance(inst, ob, hair, hair=True)
            if not inst.show_self:
                continue
            if ob.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD"}:
                continue
            if (ob.type == "CURVES" and not use_curves) or (ob.type not in {"CURVES", "POINTCLOUD"} and not use_surfaces):
                continue
            if fluid_gas_domain(ob) is not None:   # a smoke domain: a volume (scene_export.volumes)
                continue
            mi = ex.mesh(ob)
            if mi is None or mi < 0:
                continue
            add_instance(inst, ob, mi)
        for box in boxes:
            name, lo, hi, mat = box[:4]
            ob = depsgraph.objects.get(box[4]) if len(box) > 4 else None
            if ob is None:   # a box in world space with no object
                names.append(name)
                instancer.append("")
                meshes.append(ex.write_box(name, lo, hi, mat))
                matrices.extend((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
                colors.extend((1.0, 1.0, 1.0, 1.0))
                pass_index.append(0)
                crypto.extend((0.0, 0.0))
                lightgroup.append(-1)
                visibility.append(3)
                random.append(object_random(name))
                attr_values.extend(object_attributes.NONE * len(attr_used))
                motion_info.append((None, 0, False, False))
                continue
            # A volume object's boundary: the object's transform, flags and properties
            # (Cycles' volume mesh is the object's geometry).
            class _Inst:
                is_instance, parent, particle_system, random_id = False, None, None, 0
                matrix_world = box[5]
                object = ob
            n0 = len(names)
            add_instance(_Inst, ob, ex.write_box(name, lo, hi, mat))
            names[n0] = name
            motion_info[-1] = (None, 0, False, False)
        if culled:
            print(f"PARHELION: {culled} object instance(s) culled (Simplify > Culling)")
        N = len(names)
        motion_steps, motion_keys = _object_motion(depsgraph, motion, motion_info, matrices, warn,
                                                   (blob, ex.meshes, meshes, ex))
        instances = {"count": N, "names": names,
                     "mesh": blob.add(np.array(meshes, np.uint32)),
                     "matrices": blob.add(np.array(matrices, np.float32)),
                     "colors": blob.add(np.array(colors, np.float32)),
                     "pass_index": blob.add(np.array(pass_index, np.float32)),
                     "random": blob.add(np.array(random, np.float32)),
                     "visibility": blob.add(np.array(visibility, np.uint32)),
                     "crypto": blob.add(np.array(crypto, np.float32))}
        if any(instancer):
            instances["instancer"] = instancer
        if lightgroups:
            instances["lightgroup"] = blob.add(np.array(lightgroup, np.int32))
            instances["lightgroups"] = list(lightgroups)
        if attr_used:
            instances["attributes"] = {"names": object_attributes.instance_keys(attr_used),
                                       "data": blob.add(np.array(attr_values, np.float32))}
        if motion_keys:
            instances["motion_steps"] = blob.add(np.array(motion_steps, np.uint32))
            instances["motion"] = blob.add(np.array(motion_keys, np.float32))
    finally:
        blob.close()
    if files is not None:
        files.end()

    camera = None
    if scene.camera is not None:
        camera = camera_records(scene, scene.camera.evaluated_get(depsgraph))
    return {"format": FORMAT, "file": bin_path.name if hasattr(bin_path, "name") else str(bin_path),
            "materials": ex.materials, "meshes": ex.meshes, "instances": instances, "camera": camera,
            **({"dicing": ex.dicing} if ex.dicing else {}),
            **({"motion_pass": True} if motion_pass and motion is not None else {}),
            "export_seconds": time.perf_counter() - t0,
            **({"meshes_written": files.written, "meshes_kept": files.reused} if files is not None else {})}


def _object_motion(depsgraph, motion, info, matrices, warn, deform=None):
    """Cycles' object motion blur (blender/object.cpp sync_objects_and_motion): each instance's
    transform at its motion steps, at times centre + t * shutter / 2 for t = 2 i / (steps - 1) - 1.
    Returns (steps per instance, 0 without motion; their matrices, 16 floats each, in instance
    order). An instance missing at a step gets the centre transform; a particle missing at some
    step is hidden (a zero matrix, as Cycles' hide_on_missing_motion).

    deform: (blob, mesh records, mesh index per instance, exporter). Cycles' deformation motion blur
    (blender/mesh.cpp sync_mesh_motion, blender/curves.cpp export_hair_curves_motion): a deforming
    mesh's positions and normals, or a Curves object's keys and radii, at its object's motion
    steps go to its record's "motion" (offsets in blob); none if nothing moved, or with a warning
    if the topology changes."""
    steps_out = [0] * len(info)
    if motion is None or not any(st for _, st, _, _ in info):
        return steps_out, []
    frame_set, (centre, t_open, t_close) = motion
    half = 0.5 * (t_close - t_open)
    smax = max(st for _, st, _, _ in info)
    # Point clouds from Geometry Nodes are instances of their object: sampled too.
    candidates = {(k[2], d): i for i, (k, st, _, d) in enumerate(info) if d and (not k[0] or d == "points")}
    ex = deform[3] if deform is not None else None
    # A velocity attribute moves the geometry instead (Cycles: no frame sampling then).
    velocity = _velocity_objects(depsgraph, info, deform) if deform is not None else {}
    candidates = {key: i for key, i in candidates.items() if deform is None or deform[2][i] not in velocity}

    def state(key, domain=None):
        name, kind = key
        if kind == "points":   # a point cloud (often a Geometry Nodes result): its instance
            for inst in depsgraph.object_instances:
                o = inst.object
                if o.type == "POINTCLOUD" and o.name == name and inst.show_self:
                    pa = o.data.attributes.get("position")
                    n = len(pa.data) if pa is not None else 0
                    if not n:
                        return None
                    ra = o.data.attributes.get("radius")
                    rad = (_get(ra.data, "value", n, 1) if ra is not None and ra.domain == "POINT"
                           and ra.data_type == "FLOAT" else np.full(n, 0.01, np.float32))
                    return (_get(pa.data, "vector", n, 3), rad, "POINTS", n)
            return None
        ob = depsgraph.objects.get(name)
        if kind == "cage":
            return _cage_state(ob, depsgraph)
        if kind != "hair":
            return _deform_state(ob, domain, depsgraph.mode == "VIEWPORT")
        k = ex.particle_hair_keys(ob) if ex is not None and ob is not None else None
        return None if k is None else (k[0], k[1], "HAIR", k[2])
    rest = {}
    for name in candidates:
        st = state(name)
        if st is not None:
            rest[name] = st
    at, dat = {}, {name: {} for name in rest}
    try:
        for j in range(smax):
            rel = 2.0 * j / (smax - 1) - 1.0
            if rel == 0.0:
                continue
            set_frame(frame_set, centre + rel * half)
            d = {}
            for inst in depsgraph.object_instances:
                m = inst.matrix_world
                d[_motion_key(inst, inst.object)] = (*m[0], *m[1], *m[2], *m[3])
            at[rel] = d
            for name, r in rest.items():
                dat[name][rel] = state(name, r[2])
    finally:
        set_frame(frame_set, centre)
    if deform is not None:
        _deform_motion(info, candidates, rest, dat, deform, warn)
        _velocity_motion(depsgraph, velocity, deform, half)
    keys_out = []
    for i, (key, st, particle, _) in enumerate(info):
        if not st:
            continue
        c = tuple(matrices[i * 16:i * 16 + 16])
        keys = [c if (rel := 2.0 * j / (st - 1) - 1.0) == 0.0 else at[rel].get(key) for j in range(st)]
        r = _update_motion(keys, c, particle)
        if r is None:
            continue
        if not r:
            matrices[i * 16:i * 16 + 16] = [0.0] * 16
            continue
        steps_out[i] = len(r)
        for k in r:
            keys_out.extend(k)
    return steps_out, keys_out


def _velocity_objects(depsgraph, info, deform):
    """Cycles' attr_create_generic's velocity: per mesh record, the evaluated object of an instance
    with deformation motion (Motion Blur and Deformation on: geometry motion is used only then,
    blender/object.cpp sync_object_motion_init) whose mesh or Curves carry a point "velocity"
    vector."""
    _blob, records, mesh_of = deform[:3]
    out = {}
    for i, (key, st, _particle, d) in enumerate(info):
        if not st or d != "obj" or key is None or not (0 <= mesh_of[i] < len(records)) or mesh_of[i] in out:
            continue
        ob = depsgraph.objects.get(key[2])
        if ob is not None and _velocity_attribute(ob) is not None:
            out[mesh_of[i]] = ob
    return out


def _velocity_attribute(ob):
    """A mesh's or Curves object's point "velocity" vector (Cycles' u_velocity), or None."""
    if ob.type not in ("MESH", "CURVES"):
        return None
    a = ob.data.attributes.get("velocity")
    return a if a is not None and a.domain == "POINT" and a.data_type == "FLOAT_VECTOR" else None


def _velocity_motion(depsgraph, velocity, deform, half):
    """Cycles' attr_create_motion_from_velocity: three steps, the positions moved by the
    velocity (per second) over half the shutter before and after; normals and radii kept."""
    blob, records = deform[:2]
    r = depsgraph.scene.render
    dt = half / (r.fps / r.fps_base)
    for mi, ob in velocity.items():
        rec = records[mi]
        a = ob.data.attributes["velocity"]
        if rec.get("kind") == "curves":
            K = rec.get("keys", 0)
            if len(a.data) != K or "random" not in rec:
                continue
            p0, rad = _curve_keys(ob.data)
            v = _get(a.data, "vector", K, 3).reshape(K, 3)
            p0 = p0.reshape(K, 3)
            rec["motion"] = {"steps": 3,
                             "positions": [blob.add(np.ascontiguousarray(p0 + s * dt * v, np.float32))
                                           for s in (-1.0, 0.0, 1.0)],
                             "radius": [blob.add(rad)] * 3}
            continue
        if rec.get("subd") is not None or rec.get("vertices") != len(a.data):
            continue
        st = _deform_state(ob, rec.get("normals_domain"), depsgraph.mode == "VIEWPORT")
        V = rec["vertices"]
        if st is None or st[0].size != V * 3:
            continue
        p0 = st[0].reshape(V, 3)
        v = _get(a.data, "vector", V, 3).reshape(V, 3)
        n0 = blob.add(np.ascontiguousarray(st[1], np.float32))
        rec["motion"] = {"steps": 3,
                         "positions": [blob.add(np.ascontiguousarray(p0 + s * dt * v, np.float32))
                                       for s in (-1.0, 0.0, 1.0)],
                         "normals": [n0] * 3}


def _point_motion_steps(p0, r0, sampled):
    """Cycles' export_pointcloud_motion over the non-centre steps in order (each a _deform_state
    tuple: positions, radii, "POINTS", count; or None): motion starts at the first step with the
    centre's point count whose positions differ (earlier steps take the centre's); after that, a
    step with another count copies the points both have and keeps the centre's for the rest.
    Returns the (positions, radii) of those steps, or None without motion."""
    n = p0.size // 3
    out, moving = [], False
    for s in sampled:
        if s is not None and s[3] == n and not moving:
            if not np.array_equal(s[0], p0):
                moving = True
                out = [(p0, r0)] * len(out)
                out.append((s[0], s[1]))
                continue
        if not moving or s is None:
            out.append((p0, r0))
            continue
        if s[3] == n:
            out.append((s[0], s[1]))
            continue
        k = min(n, s[3])
        p, r = p0.copy(), r0.copy()
        p[:k * 3] = s[0][:k * 3]
        r[:k] = s[1][:k]
        out.append((p, r))
    return out if moving else None


def _deform_motion(info, candidates, rest, dat, deform, warn):
    """Cycles' sync_mesh_motion over the sampled steps: rest[name] is the centre's
    _deform_state, dat[name][rel] each other step's."""
    blob, records, mesh_of = deform[:3]
    done = set()
    for key, (p0, n0, _dom, topo) in rest.items():
        name = key[0]
        i = candidates[key]
        st = info[i][1]
        mi = mesh_of[i]
        if mi in done or not (0 <= mi < len(records)):
            continue
        rels = [2.0 * j / (st - 1) - 1.0 for j in range(st)]
        if _dom == "POINTS":
            rec = records[mi]
            if rec.get("kind") != "points" or rec.get("points") != topo:
                continue
            out = _point_motion_steps(p0, n0, [dat[key].get(rel) for rel in rels if rel != 0.0])
            if out is None:
                continue
            out.insert(rels.index(0.0), (p0, n0))
            rec["motion"] = {"steps": st,
                             "positions": [blob.add(np.ascontiguousarray(p, np.float32)) for p, _ in out],
                             "radius": [blob.add(np.ascontiguousarray(r, np.float32)) for _, r in out]}
            done.add(mi)
            continue
        if _dom in ("CURVES", "HAIR"):
            rec = records[mi]
            if rec.get("kind") != "curves" or rec.get("keys") != len(p0):
                continue
            sampled = [dat[key].get(rel) for rel in rels if rel != 0.0]
            out = _curve_motion_steps((p0, n0, topo), [None if v is None else (v[0], v[1], v[3]) for v in sampled],
                                      1e-5 if _dom == "HAIR" else 0.0)
            if out is None:
                continue
            out.insert(rels.index(0.0), (p0, n0))
            rec["motion"] = {"steps": st,
                             "positions": [blob.add(np.ascontiguousarray(p, np.float32)) for p, _ in out],
                             "radius": [blob.add(np.ascontiguousarray(q, np.float32)) for _, q in out]}
            done.add(mi)
            continue
        steps, changed, moved = [], False, False
        for rel in rels:
            s = (p0, n0, _dom, topo) if rel == 0.0 else dat[key].get(rel)
            if s is None or s[3] != topo or s[0].shape != p0.shape or s[1].shape != n0.shape:
                changed = True
                break
            moved = moved or not np.array_equal(s[0], p0)
            steps.append(s)
        if changed:
            warn(f"motion blur: {name}: the mesh's topology changes over the shutter; its deformation "
                 "does not blur (as Cycles)")
            continue
        if not moved:
            continue
        rec = records[mi]
        if _dom == "CAGE":
            if rec.get("subd") is None:
                warn(f"motion blur: {name}: without OpenSubdiv in the renderer the adaptive subdivision is "
                     "uniform, and its deformation does not blur")
                continue
            if rec.get("vertices") != topo[0]:
                continue
            rec["motion"] = {"steps": st, "positions": [blob.add(s[0]) for s in steps]}
            done.add(mi)
            continue
        if rec.get("kind") == "curves" or rec.get("vertices") != topo[0]:
            continue
        rec["motion"] = {"steps": st,
                         "positions": [blob.add(s[0]) for s in steps],
                         "normals": [blob.add(s[1]) for s in steps]}
        done.add(mi)


def _curve_motion_steps(centre, steps, eps):
    """Cycles' curve motion keys over the non-centre steps in time order (blender/curves.cpp:
    export_hair_curves_motion for Curves objects, eps 0; ExportCurveSegmentsMotion for particle
    hair, eps 1e-5). centre and each step: (keys (K, 3), radii, keys per curve); a step may be
    None (nothing sampled: the centre). A curve whose key count changed is resampled along its
    keys to the centre's count; curves past the step's keep the centre. The motion starts at
    the first step with all K keys and a change (earlier steps get the centre), as Cycles'
    export_hair_motion_validate_attribute; None if no step qualifies. Returns (keys, radii) per
    step."""
    P0, R0, c0 = centre
    K = len(P0)
    first0 = np.concatenate([[0], np.cumsum(c0)[:-1]]).astype(np.int64)

    def changed(P, R, Q, S):
        if eps > 0.0:   # Cycles: len_squared(cv - key) > eps^2 on (position, radius)
            return bool(np.any(np.sum((P - Q) ** 2, axis=1) + (R - S) ** 2 > eps * eps))
        return not (np.array_equal(P, Q) and np.array_equal(R, S))
    out, have = [], False
    for sv in steps:
        if sv is None:
            mP, mR, n, moved = P0, R0, K, False
        else:
            P, R, cs = sv
            if len(cs) == len(c0) and np.array_equal(cs, c0):
                mP, mR, n, moved = P, R, K, changed(P, R, P0, R0)
            else:
                mP, mR, n, moved = P0.copy(), R0.copy(), 0, False
                first = np.concatenate([[0], np.cumsum(cs)[:-1]]).astype(np.int64)
                for c in range(min(len(cs), len(c0))):
                    a0, nc, a, ns = int(first0[c]), int(c0[c]), int(first[c]), int(cs[c])
                    if ns == nc:
                        mP[a0:a0 + nc], mR[a0:a0 + nc] = P[a:a + ns], R[a:a + ns]
                        moved = moved or changed(P[a:a + ns], R[a:a + ns], P0[a0:a0 + nc], R0[a0:a0 + nc])
                    elif ns > 0:
                        # Cycles' interpolate_curve_points at step i / (nc - 1).
                        t = np.arange(nc, dtype=np.float64) * ((1.0 / (nc - 1)) if nc > 1 else 0.0) * (ns - 1)
                        pa = np.clip(t.astype(np.int64), 0, ns - 1)
                        pb = np.minimum(pa + 1, ns - 1)
                        f = t - pa
                        mP[a0:a0 + nc] = P[a + pa] * (1.0 - f)[:, None] + P[a + pb] * f[:, None]
                        mR[a0:a0 + nc] = R[a + pa] * (1.0 - f) + R[a + pb] * f
                        moved = True
                    n += nc
        if not have:
            if n == K and moved:
                have = True
                out = [None] * len(out)
                out.append((mP, mR))
            else:
                out.append(None)
        else:
            out.append((mP, mR))
    if not have:
        return None
    return [(P0, R0) if o is None else o for o in out]


class _ExportEngine(bpy.types.RenderEngine):
    """Final render with no image: hands the render depsgraph (render visibility,
    render modifier levels) to the job run_in_render was given."""
    bl_idname = "PARHELION_EXPORT"
    bl_label = "Parhelion export"
    job = None

    def render(self, depsgraph):
        job = _ExportEngine.job
        try:
            job["result"] = job["fn"](depsgraph, self)
        except Exception as e:  # noqa: BLE001 - re-raised by run_in_render
            job["error"] = e


def render_engine(scene):
    """The scene's render engine; the user's own while run_in_render has swapped in its own."""
    job = _ExportEngine.job
    return job["engine"] if job is not None and scene.render.engine == _ExportEngine.bl_idname else scene.render.engine


def run_in_render(scene, fn):
    """fn(depsgraph, engine) with the scene evaluated for final render, from a script (no render
    engine of ours is running): renders the scene once with an engine that only calls fn.
    Restores the scene's engine and settings afterwards; returns fn's result."""
    bpy.utils.register_class(_ExportEngine)
    r = scene.render
    saved = (r.engine, r.use_compositing, r.use_sequencer)
    _ExportEngine.job = job = {"fn": fn, "engine": r.engine}
    try:
        r.engine, r.use_compositing, r.use_sequencer = "PARHELION_EXPORT", False, False
        with bpy.context.temp_override(scene=scene):
            bpy.ops.render.render(scene=scene.name)
    finally:
        r.engine, r.use_compositing, r.use_sequencer = saved
        _ExportEngine.job = None
        bpy.utils.unregister_class(_ExportEngine)
    if "error" in job:
        raise job["error"]
    if "result" not in job:
        raise RuntimeError("the export render did not run")
    return job["result"]
