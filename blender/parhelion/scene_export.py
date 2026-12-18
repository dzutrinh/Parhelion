"""A whole PARHELION scene from an evaluated depsgraph:
OUT/scene.json (the manifest the app reads: Cycles' settings, the world, the geometry's
index, the node graphs) and the files beside it (geometry.bin, volume grids, images).

Safe inside a render callback: it reads Blender's data and writes files, never makes
datablocks or starts renders (graphs.py's render_safe). Used by the add-on's engine and,
through export.run_in_render, by blender/parhelion/blend_export.py.

Settings PARHELION cannot follow are passed to warn() and listed under "blend_warnings".
"""

import itertools
import os
import json
import math
import re
from pathlib import Path

import bpy

from . import export, graphs, passes


def background(world):
    """The Background node linked straight to the world's active output and what feeds its
    Color, or (None, None) for any other world shader."""
    if world is None or world.node_tree is None:
        return None, None
    out = world.node_tree.get_output_node("CYCLES")
    if out is None or not out.inputs["Surface"].is_linked:
        return None, None
    link = out.inputs["Surface"].links[0]
    bg = link.from_node
    if bg.type != "BACKGROUND" or bg.mute or link.is_muted:
        return None, None
    src = bg.inputs["Color"].links[0].from_node if bg.inputs["Color"].is_linked else None
    if src is not None and (src.mute or bg.inputs["Color"].links[0].is_muted or src.type == "REROUTE"):
        return None, None
    return bg, src


def render_world(scene, view_layer):
    """(the world Cycles shades, the world it reads its settings from) for a view layer: the
    layer's World Override, else the scene's (blender/shader.cpp sync_world). With the layer's
    Environment filter off Cycles shades no world at all (default_empty: no light, no medium);
    Fast GI still reads the world's AO settings."""
    w = getattr(view_layer, "world_override", None) if view_layer is not None else None
    w = w or scene.world
    sky = view_layer is None or getattr(view_layer, "use_sky", True)
    return (w if sky else None), w


def world_keys(world):
    """Manifest keys for the world: a constant colour, an equirectangular linear EXR on disk,
    or neither, so the app compiles the world's node graph (graphs.world, M5 step 7)."""
    graph = dict(hdri=None, world_color=None, world_strength=1.0)
    if world is None:
        return dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0)
    if world.node_tree is None:
        return dict(hdri=None, world_color=list(world.color), world_strength=1.0)
    bg, src = background(world)
    if bg is None or bg.inputs["Strength"].is_linked:
        return graph  # several Background nodes, a shader mix, a linked Strength, no output
    strength = bg.inputs["Strength"].default_value
    if src is None:
        return dict(hdri=None, world_color=list(bg.inputs["Color"].default_value)[:3], world_strength=strength)
    if src.type == "RGB":
        return dict(hdri=None, world_color=list(src.outputs[0].default_value)[:3], world_strength=strength)
    if (src.type == "TEX_ENVIRONMENT" and src.image is not None and src.projection == "EQUIRECTANGULAR"
            and not src.inputs["Vector"].is_linked):
        img = src.image
        path = Path(bpy.path.abspath(img.filepath, library=img.library)) if img.filepath else None
        if path and path.suffix.lower() == ".exr" and path.is_file() and not img.packed_file \
                and img.colorspace_settings.name in ("Linear Rec.709", "Linear", "Non-Color") \
                and graphs.working_space() == "Linear Rec.709":
            return dict(hdri=str(path), hdri_strength=strength, world_color=None, world_strength=strength)
    # Anything else (an image that is not a linear EXR file, a mapped or mirror-ball
    # Environment Texture, a Sky Texture, any other graph): the app compiles the graph.
    return graph


def camera_dof(cam, matrix=None):
    """The evaluated camera's depth of field as manifest keys, computed as Cycles' camera sync
    does: aperture radius = focal length / (2 f-stop) in scene units, focus distance along the
    view axis (to the focus object's origin, or its bone's head, when there is one). Empty
    without depth of field. An orthographic camera's aperture radius is 1 / (2 f-stop), as in
    Cycles. matrix: the view's camera matrix (a stereo eye's), else the camera's."""
    d = cam.data.dof
    if not d.use_dof:
        return {}
    size = (1.0 if cam.data.type == "ORTHO" else cam.data.lens * 1e-3) / (2.0 * max(d.aperture_fstop, 1e-5))
    focus = d.focus_distance
    if d.focus_object is not None:
        m = (cam.matrix_world if matrix is None else matrix).normalized()
        z = m.col[2].xyz.normalized()
        target = d.focus_object.matrix_world
        if d.focus_object.pose is not None and d.focus_subtarget:
            bone = d.focus_object.pose.bones.get(d.focus_subtarget)
            if bone is not None:
                target = target @ bone.matrix
        focus = abs((m.translation - target.translation).dot(z))
    return {"dof_aperture_size": size, "dof_focus_distance": focus, "dof_blades": d.aperture_blades,
            "dof_rotation": d.aperture_rotation, "dof_ratio": d.aperture_ratio}


# glTF (PARHELION) point -> Blender point, for world_to_index.
def _gl_to_blender():
    from mathutils import Matrix
    return Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


# Cycles' default volume shader (scene/shader.cpp): a Principled Volume at its defaults, for
# volume objects with no material.
DEFAULT_VOLUME = "\x1fdefault_volume"
DEFAULT_VOLUME_GRAPH = {
    "nodes": [{"id": 0, "type": "ShaderNodeVolumePrincipled", "name": "Principled Volume", "props": {},
               "inputs": {"Color": [0.5, 0.5, 0.5, 1.0], "Color Attribute": "", "Density": 1.0,
                          "Density Attribute": "density", "Anisotropy": 0.0,
                          "Absorption Color": [0.0, 0.0, 0.0, 1.0], "Emission Strength": 0.0,
                          "Emission Color": [1.0, 1.0, 1.0, 1.0], "Blackbody Intensity": 0.0,
                          "Blackbody Tint": [1.0, 1.0, 1.0, 1.0], "Temperature": 1000.0,
                          "Temperature Attribute": "temperature"}},
              {"id": 1, "type": "ShaderNodeOutputMaterial", "name": "Material Output",
               "props": {"is_active_output": True, "target": "ALL"}, "inputs": {}}],
    "links": [[0, "Volume", 1, "Volume"]], "output": 1}


class _VolumeMaterial:
    """A volume object's own material name, when its grids cannot go under the material's:
    the material is shared with another volume, the object is an instance, or it has none
    (Cycles' default volume shader). The renderer compiles the graph of `graph_of`."""

    def __init__(self, name, mat):
        self.name = name
        self.graph_of = mat.name if mat is not None else DEFAULT_VOLUME
        self.diffuse_color = tuple(mat.diffuse_color) if mat is not None else (0.8, 0.8, 0.8, 1.0)
        self.metallic = getattr(mat, "metallic", 0.0)
        self.roughness = getattr(mat, "roughness", 0.5)
        self.pass_index = getattr(mat, "pass_index", 0)
        self.crypto_name = mat.name if mat is not None else "default_volume"
        self.cycles = getattr(mat, "cycles", None)


def _volume_material(mat, records, owner):
    """The material a volume's box carries (mat, or a _VolumeMaterial for owner)."""
    if mat is not None and mat.name not in records:
        return mat
    base = mat.name if mat is not None else DEFAULT_VOLUME
    name, k = f"{base}\x1f{owner}", 1
    while name in records:
        k += 1
        name = f"{base}\x1f{owner}.{k}"
    return _VolumeMaterial(name, mat)


def _volume_record(mat, grids):
    rec = dict(unrepresentable_in_gltf=[], gltf_material={"name": mat.name},
               parhelion_volume=dict(no_surface=True, grids=grids))
    if isinstance(mat, _VolumeMaterial):
        rec["graph_of"] = mat.graph_of
    return rec


def volumes(depsgraph, out, warn):
    """Each visible volume object's float grids as OUT/volume_<object>_<grid>.raw (float32,
    x fastest, over the grid's active box). Returns (material records, boxes): the grids keyed
    by material name, and a box around them per object carrying its material, the medium's
    boundary in the object's space (export.export_geometry's boxes)."""
    import numpy as np
    import openvdb
    from mathutils import Matrix, Vector

    G = _gl_to_blender()
    records, boxes = {}, []
    if not export.layer_filters(depsgraph.view_layer)[2]:
        return records, boxes   # the view layer's Volumes filter is off
    override = export.material_override(depsgraph.view_layer)
    for inst in depsgraph.object_instances:
        ob = inst.object
        if export.viewport_hidden(inst):
            continue
        if inst.show_self and export.fluid_gas_domain(ob) is not None:
            _smoke_domain(depsgraph, inst, out, warn, records, boxes)
            continue
        if ob.type != "VOLUME" or not inst.show_self:
            continue
        vd = ob.data
        owner = f"{inst.parent.name}/{ob.name}" if inst.is_instance and inst.parent is not None else ob.name
        mat = _volume_material(override or (vd.materials[0] if len(vd.materials) else None), records,
                               owner if inst.is_instance else ob.name)
        mw = inst.matrix_world.copy()
        sc_ = mw.to_scale()
        if vd.render.space == "OBJECT" and max(abs(abs(x) - 1.0) for x in sc_) > 1e-4:
            warn(f"volume object {ob.name}: Object space on a scaled object ({tuple(round(x, 4) for x in sc_)}): "
                 "Cycles rescales its density by the scale, PARHELION does not (use World space)")
        path = bpy.path.abspath(vd.filepath, library=vd.library) if vd.filepath else ""
        if len(ob.original.modifiers) or vd.is_sequence or not path or not os.path.isfile(path):
            # The evaluated grids (modifiers, Geometry Nodes, a sequence's frame), as Cycles
            # reads them from the evaluated volume (blender/volume.cpp): saved by Blender.
            safe_ob = re.sub(r"[^A-Za-z0-9_.-]", "_", owner)
            path = str(out / f"volume_{safe_ob}_evaluated.vdb")
            try:
                vd.grids.load()
                if not vd.grids.save(path):
                    raise RuntimeError("no grids")
            except Exception as e:  # noqa: BLE001
                warn(f"volume object {ob.name}: cannot save its evaluated grids ({e}); skipped")
                continue
        try:
            in_file = {g.name: g for g in openvdb.readAll(path)[0]}
        except Exception as e:  # noqa: BLE001
            warn(f"volume object {ob.name}: cannot read {path} ({e}); skipped")
            continue
        vd.grids.load()
        if (depsgraph.mode == "RENDER" and depsgraph.scene.render.use_motion_blur
                and getattr(getattr(ob, "cycles", None), "use_motion_blur", True)
                and any(g.name in (vd.velocity_grid, "velocity") for g in vd.grids)):
            warn(f"volume object {ob.name}: velocity motion blur of volumes is not supported yet; the volume is still")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", mat.name if isinstance(mat, _VolumeMaterial) else ob.name)
        rec, corners = {}, []
        for bg in vd.grids:
            g = in_file.get(bg.name)
            channels = {"FLOAT": 1, "DOUBLE": 1, "INT": 1, "BOOLEAN": 1, "MASK": 1,
                        "VECTOR_FLOAT": 3, "VECTOR_DOUBLE": 3, "VECTOR_INT": 3}.get(bg.data_type)
            if channels is None or g is None:
                warn(f"volume object {ob.name}: grid {bg.name} ({bg.data_type}) is not supported; skipped")
                continue
            lo, hi = g.evalActiveVoxelBoundingBox()
            dims = [int(h - l + 1) for l, h in zip(lo, hi)]
            if min(dims) <= 0:
                continue
            a = np.zeros(dims + ([3] if channels == 3 else []),
                         np.float32 if bg.data_type in ("FLOAT", "VECTOR_FLOAT") else np.float64)
            try:
                g.copyToArray(a, ijk=lo)
            except Exception as e:  # noqa: BLE001
                warn(f"volume object {ob.name}: cannot read grid {bg.name} ({e}); skipped")
                continue
            bg.load()
            index_to_world = mw @ bg.matrix_object @ Matrix.Translation(Vector(lo))
            w2i = [list(r) for r in index_to_world.inverted() @ G]
            gname = re.sub(r'[^A-Za-z0-9_.-]', '_', bg.name)
            # A vector grid by channel ("name\x1f0".."\x1f2"), as the renderer's Attribute reads it.
            for c in range(channels):
                key = bg.name if channels == 1 else f"{bg.name}\x1f{c}"
                raw = out / (f"volume_{safe}_{gname}.raw" if channels == 1 else f"volume_{safe}_{gname}_{c}.raw")
                ch = a if channels == 1 else a[..., c]
                ch.transpose(2, 1, 0).astype("<f4").tofile(str(raw))   # x fastest
                rec[key] = dict(file=raw.name, dims=dims, format="float32 little-endian, x fastest",
                                world_to_index=w2i)
            # Values are zero outside the index box [0, n-1]; the boundary takes [-1, n], or
            # [-2, n + 1] with cubic interpolation (Cycles' VolumeMeshBuilder pad_size).
            pad = 2.0 if getattr(getattr(mat, "cycles", None), "volume_interpolation", "LINEAR") == "CUBIC" else 1.0
            index_to_object = bg.matrix_object @ Matrix.Translation(Vector(lo))
            for c in itertools.product(*[(-pad, n - 1.0 + pad) for n in dims]):
                corners.append(index_to_object @ Vector(c))
        if not rec:
            warn(f"volume object {ob.name}: no float grids; skipped")
            continue
        lo = [min(c[k] for c in corners) for k in range(3)]
        hi = [max(c[k] for c in corners) for k in range(3)]
        # In object space under the object's transform, as Cycles' volume mesh: Object Info,
        # Object coordinates, ray visibility and the object's properties are the volume object's.
        if inst.is_instance:   # a world-space box at the instance's transform
            boxes.append((f"{owner}_parhelion_bounds", *_world_box(lo, hi, mw), mat))
        else:
            boxes.append((f"{ob.name}_parhelion_bounds", lo, hi, mat, ob.name, mw))
        records[mat.name] = _volume_record(mat, rec)
    return records, boxes


def _world_box(lo, hi, mw):
    """An object-space box's world-space bounds under mw."""
    from mathutils import Vector
    pts = [mw @ Vector(c) for c in itertools.product(*zip(lo, hi))]
    return [min(p[k] for p in pts) for k in range(3)], [max(p[k] for p in pts) for k in range(3)]


# Smoke domain grids as Cycles names them (Attribute::standard_name), with their channels; heat
# is always at the base resolution (blender/volume.cpp BlenderSmokeLoader).
_SMOKE_GRIDS = (("density", "density_grid", 1), ("flame", "flame_grid", 1), ("heat", "heat_grid", 1),
                ("temperature", "temperature_grid", 1), ("color", "color_grid", 4), ("velocity", "velocity_grid", 3))


def _smoke_domain(depsgraph, inst, out, warn, records, boxes):
    """A smoke domain as Cycles' sync_smoke_volume: its scalar grids (density, flame, heat,
    temperature) at the domain's current resolution (times the noise scale), each voxel at the
    centre of its cell in the mesh's texture space, values within the domain's Clipping of zero
    left out; nothing outside the cache's frame range. Adds to volumes()' records and boxes."""
    import numpy as np
    from mathutils import Matrix, Vector

    ob = inst.object
    dom = export.fluid_gas_domain(ob)
    if inst.is_instance:
        warn(f"smoke domain {ob.name}: instanced domains are not supported yet; skipped")
        return
    mat = export.material_override(depsgraph.view_layer) or (
        ob.material_slots[0].material if len(ob.material_slots) else None)
    if mat is None:
        return   # Cycles' default surface shader has no volume: nothing renders
    mat = _volume_material(mat, records, ob.name)
    scene = depsgraph.scene
    frame = scene.frame_current
    if not (dom.cache_frame_start <= frame <= dom.cache_frame_end):
        return   # Cycles clears the grids outside the cache's frames
    if scene.render.use_motion_blur and getattr(getattr(ob, "cycles", None), "use_motion_blur", True):
        warn(f"smoke domain {ob.name}: velocity motion blur of smoke is not supported yet; the smoke is still")
    res = [int(x) for x in dom.domain_resolution]
    amp = dom.noise_scale if dom.use_noise else 1
    me = ob.data
    L, S = Vector(me.texspace_location), Vector(me.texspace_size)
    if min(abs(x) for x in S) == 0.0 or min(res) <= 0:
        return
    mw = inst.matrix_world.copy()
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", ob.name)
    pad = 2.0 if getattr(getattr(mat, "cycles", None), "volume_interpolation", "LINEAR") == "CUBIC" else 1.0
    G = _gl_to_blender()
    rec, corners = {}, []
    for name, prop, ch in _SMOKE_GRIDS:
        a_ = 1 if name == "heat" else amp
        dims = [r * a_ for r in res]
        vals = np.asarray(getattr(dom, prop), np.float32)
        if vals.size != dims[0] * dims[1] * dims[2] * ch:
            continue
        vals = vals.reshape(-1, ch).copy()
        if ch == 1:
            vals[np.abs(vals) <= dom.clipping] = 0.0   # copyFromDense with the clipping as tolerance
        index_to_object = (Matrix.Translation(L - S)
                           @ Matrix.Diagonal(Vector([2.0 * S[k] / dims[k] for k in range(3)] + [1.0]))
                           @ Matrix.Translation(Vector((0.5, 0.5, 0.5))))
        w2i = [list(r) for r in (mw @ index_to_object).inverted() @ G]
        # Colour (RGBA) and velocity by channel, "name\x1f0".., as the renderer's Attribute reads them.
        for c in range(ch):
            key = name if ch == 1 else f"{name}\x1f{c}"
            raw = out / (f"volume_{safe}_{name}.raw" if ch == 1 else f"volume_{safe}_{name}_{c}.raw")
            np.ascontiguousarray(vals[:, c]).astype("<f4").tofile(str(raw))   # Mantaflow's order: x fastest
            rec[key] = dict(file=raw.name, dims=dims, format="float32 little-endian, x fastest", world_to_index=w2i)
        for c in itertools.product(*[(-pad, n - 1.0 + pad) for n in dims]):
            corners.append(index_to_object @ Vector(c))
    if not rec:
        return
    lo = [min(c[k] for c in corners) for k in range(3)]
    hi = [max(c[k] for c in corners) for k in range(3)]
    boxes.append((f"{ob.name}_parhelion_bounds", lo, hi, mat, ob.name, mw))
    records[mat.name] = _volume_record(mat, rec)


# Cycles settings Parhelion does not follow yet that change the image (or its noise), with
# Cycles' defaults; a changed one warns.
UNFOLLOWED_SCENE = {
    "volume_biased": False,
    "use_pixel_jitter": False, "shading_system": False,
}
UNFOLLOWED_LIGHT = {}
UNFOLLOWED_WORLD = {"volume_interpolation": "LINEAR"}
UNFOLLOWED_WORLD_VISIBILITY = ()   # all followed
UNFOLLOWED_MATERIAL = {}
UNFOLLOWED_OBJECT = {}


def _changed(props, defaults):
    out = []
    for k, d in defaults.items():
        v = getattr(props, k, d)
        if (abs(v - d) > 1e-6) if isinstance(d, float) else (v != d):
            out.append(f"{k} = {v!r}")
    return out


def warn_unfollowed(scene, depsgraph, warn):
    """One warning per data block whose Cycles settings Parhelion ignores (not at default)."""
    ch = _changed(scene.cycles, UNFOLLOWED_SCENE)
    if getattr(scene, "cycles_curves", None) is not None and scene.cycles_curves.subdivisions != 2:
        ch.append(f"curve subdivisions = {scene.cycles_curves.subdivisions}")
    if ch:
        warn("Cycles settings not followed yet: " + ", ".join(ch))
    w = render_world(scene, depsgraph.view_layer if depsgraph is not None else None)[0]
    if w is not None:
        ch = _changed(getattr(w, "cycles", None), UNFOLLOWED_WORLD) if getattr(w, "cycles", None) else []
        vis = getattr(w, "cycles_visibility", None)
        if vis is not None:
            ch += [f"ray visibility {k} off" for k in UNFOLLOWED_WORLD_VISIBILITY if not getattr(vis, k, True)]
        if ch:
            warn(f"world {w.name}: not followed yet: " + ", ".join(ch))
    seen = set()
    for ob in scene.objects:
        if ob.hide_render:
            continue
        ch = _changed(ob.cycles, UNFOLLOWED_OBJECT) if getattr(ob, "cycles", None) else []
        if ch:
            warn(f"object {ob.name}: not followed yet: " + ", ".join(ch))
        if ob.type == "LIGHT" and ob.data.name not in seen:
            seen.add(ob.data.name)
            ch = _changed(ob.data.cycles, UNFOLLOWED_LIGHT) if getattr(ob.data, "cycles", None) else []
            if ch:
                warn(f"light {ob.data.name}: not followed yet: " + ", ".join(ch))
        for slot in getattr(ob, "material_slots", []):
            m = slot.material
            if m is None or ("m", m.name) in seen:
                continue
            seen.add(("m", m.name))
            ch = _changed(m.cycles, UNFOLLOWED_MATERIAL) if getattr(m, "cycles", None) else []
            if ch:
                warn(f"material {m.name}: not followed yet: " + ", ".join(ch))


def hash_uint2(kx, ky):
    """Cycles' hash_uint2 (util/hash.h, Bob Jenkins' lookup3 final mix), 32-bit unsigned."""
    M = 0xFFFFFFFF

    def rot(x, k):
        return ((x << k) | (x >> (32 - k))) & M
    a = b = c = (0xdeadbeef + (2 << 2) + 13) & M
    b = (b + ky) & M
    a = (a + kx) & M
    c ^= b; c = (c - rot(b, 14)) & M
    a ^= c; a = (a - rot(c, 11)) & M
    b ^= a; b = (b - rot(a, 25)) & M
    c ^= b; c = (c - rot(b, 16)) & M
    a ^= c; a = (a - rot(c, 4)) & M
    b ^= a; b = (b - rot(a, 14)) & M
    c ^= b; c = (c - rot(b, 24)) & M
    return c


def render_seed(scene):
    """Cycles' seed (blender/sync.cpp sync_integrator): Use Animated Seed hashes the frame."""
    c, r = scene.cycles, scene.render
    seed = c.seed & 0xFFFFFFFF
    if c.use_animated_seed:
        seed = hash_uint2(scene.frame_current & 0xFFFFFFFF, c.seed & 0xFFFFFFFF)
        if scene.frame_subframe != 0.0:
            seed = (seed + hash_uint2(int(scene.frame_subframe * 2147483647) & 0xFFFFFFFF,
                                      c.seed & 0xFFFFFFFF)) & 0xFFFFFFFF
    return seed


def view_seed(seed, view_index):
    """Cycles' seed for multi-view view `view_index` (> 0) after the previous view's
    (blender/session.cpp: every view its own noise)."""
    return (seed + hash_uint2(seed, hash_uint2((view_index * 0xdeadbeef) & 0xFFFFFFFF, 0))) & 0xFFFFFFFF


def render_samples(scene, view_layer):
    """Cycles' final-render samples with the view layer's override (blender/sync.cpp
    sync_view_layer, session.cpp): Use (the layer's when set), Bounded (at most it), Ignore."""
    n, c = scene.cycles.samples, scene.cycles
    k = getattr(view_layer, "samples", 0) if view_layer is not None else 0
    if k and c.use_layer_samples != "IGNORE" and (c.use_layer_samples != "BOUNDED" or k < n):
        return k
    return n


def texture_limit(scene, final=True):
    """Cycles' Simplify texture settings (blender/sync.cpp get_scene_params): (limit in pixels,
    0 = none; resolution scale), the final render's or the viewport's; none without Simplify."""
    c = scene.cycles
    if not scene.render.use_simplify:
        return 0, 1.0
    lim = c.texture_limit_render if final else c.texture_limit
    res = getattr(c, "texture_resolution_render" if final else "texture_resolution", 1.0)
    return (0 if lim == "OFF" else int(lim)), min(float(res), 1.0)


def sample_subset(scene, samples):
    """Cycles' Sample Subset (final render; render_scheduler.cpp set_sample_params):
    (first sample index, number of samples)."""
    c = scene.cycles
    if not c.use_sample_subset:
        return 0, samples
    return c.sample_offset, max(min(c.sample_offset + c.sample_subset_length, samples) - c.sample_offset, 0)


def adaptive_min_samples(c, final, aa_samples, first, subset):
    """Cycles' Integrator::get_adaptive_sampling min_samples (scene/integrator.cpp): the set
    value, or from the threshold (scaled for a Sample Subset), at least 4."""
    thr = c.adaptive_threshold if final else c.preview_adaptive_threshold
    mn = c.adaptive_min_samples if final else c.preview_adaptive_min_samples
    if aa_samples > 0 and thr == 0.0:
        thr = max(0.001, 1.0 / aa_samples)
    if final and c.use_sample_subset and aa_samples > 0:
        thr *= math.sqrt(subset / aa_samples)
    if thr > 0.0 and mn == 0:
        return max(4, math.ceil(16.0 / thr ** 0.3))
    return max(4, mn)


def scrambling_distance(scene, final, first, subset):
    """Cycles' Scrambling Distance as blender/sync.cpp sets it: Automatic scales it by
    4 / sqrt(samples) (the adaptive minimum when adaptive); only for Tabulated Sobol, and in the
    viewport only with its Viewport option."""
    c = scene.cycles
    if c.sampling_pattern != "TABULATED_SOBOL" or (not final and not c.preview_scrambling_distance):
        return 1.0
    d = c.scrambling_distance
    if c.auto_scrambling_distance:
        n = c.samples if final else c.preview_samples
        if n == 0:
            n = 4096
        if c.use_adaptive_sampling if final else c.use_preview_adaptive_sampling:
            n = min(n, adaptive_min_samples(c, final, c.samples if final else c.preview_samples, first, subset))
        d *= 4.0 / math.sqrt(n)
    return d


def settings(scene, warn, view_layer=None, final=True):
    """Cycles' render settings as manifest keys (the add-on reads Cycles' own).
    final: the final render's (else the viewport's) texture limit and sample subset."""
    c, r = scene.cycles, scene.render
    tex_limit, tex_res = texture_limit(scene, final)
    first, samples = sample_subset(scene, render_samples(scene, view_layer)) if final else \
        (0, render_samples(scene, view_layer))
    if samples == 0:
        warn("Sample Subset: no samples in range; 1 sample rendered")
        samples = 1
    # The view for parhelion's own PNGs and window (Blender applies its own to
    # the add-on's render result). Settings beyond plain AgX or Standard are
    # baked into a LUT by blender/parhelion/blend_export.py (bake_view_lut).
    if scene.camera is not None and getattr(scene.camera.data, "type", "") == "CUSTOM":
        # Cycles runs a Custom camera's OSL script (CPU and OptiX only); Parhelion has no OSL.
        warn(f"camera {scene.camera.name}: a Custom (OSL) camera is not supported; "
             "rendered as a perspective camera")
    vs = scene.view_settings
    view = {"AgX": "agx", "Standard": "standard"}.get(vs.view_transform, "agx")
    res = [int(r.resolution_x * r.resolution_percentage / 100), int(r.resolution_y * r.resolution_percentage / 100)]
    keys = {
        "resolution": res,
        "samples": samples,
        "sample_offset": first,
        "min_light_bounces": c.min_light_bounces,
        "texture_limit": tex_limit,
        "texture_resolution": tex_res,
        "max_bounces": c.max_bounces,
        "volume_bounces": c.volume_bounces,
        "diffuse_bounces": c.diffuse_bounces,
        "glossy_bounces": c.glossy_bounces,
        "transmission_bounces": c.transmission_bounces,
        "transparent_max_bounces": c.transparent_max_bounces,
        "seed": render_seed(scene),
        "blur_glossy": c.blur_glossy,
        "sample_clamp_direct": c.sample_clamp_direct,
        "use_light_tree": c.use_light_tree,
        "sample_clamp_indirect": c.sample_clamp_indirect,
        "caustics_reflective": c.caustics_reflective,
        "caustics_refractive": c.caustics_refractive,
        "view_transform": view,
        "pixel_filter": c.pixel_filter_type,
        "filter_width": c.filter_width,
        "exposure": vs.exposure,
        "sampling_pattern": c.sampling_pattern,
        "film_exposure": c.film_exposure,
        "film_transparent": r.film_transparent,
        "working_space": graphs.working_space(),
        # Cycles shows the matte alone for Combined when the Shadow Catcher pass is on.
        "use_pass_shadow_catcher": bool(getattr(getattr(view_layer, "cycles", None), "use_pass_shadow_catcher", False)),
        "denoising_pass_follow_reflections": bool(getattr(getattr(view_layer, "cycles", None),
                                                          "denoising_pass_follow_reflections", True)),
        "denoising_pass_use_albedo_roughness_weighting": bool(getattr(
            getattr(view_layer, "cycles", None), "denoising_pass_use_albedo_roughness_weighting", True)),
        "film_transparent_glass": c.film_transparent_glass,
        "film_transparent_roughness": c.film_transparent_roughness,
        "scrambling_distance": scrambling_distance(scene, final, first, samples),
        "min_transparent_bounces": c.min_transparent_bounces,
        # Cycles' Light Threshold (used without the light tree).
        "light_sampling_threshold": c.light_sampling_threshold,
    }
    if final and c.use_sample_subset:
        # The whole render's samples: the subset is a part of their sequence (and scales the
        # adaptive threshold, scene/integrator.cpp).
        keys["samples_total"] = render_samples(scene, view_layer)
    if c.use_adaptive_sampling:
        # 0 is Cycles' automatic threshold, max(0.001, 1 / samples) (scene/integrator.cpp:494)
        keys["adaptive_threshold"] = c.adaptive_threshold or max(0.001, 1.0 / max(c.samples, 1))
        keys["adaptive_min_samples"] = c.adaptive_min_samples
    keys["fast_gi"] = fast_gi(scene, view_layer, final)
    if view_layer is not None and final:
        pp = passes.manifest_passes(scene, view_layer, warn)
        if pp is not None:
            keys["passes"] = pp
    return keys


def fast_gi(scene, view_layer, final=True):
    """Cycles' Fast GI as its Blender sync sets it (blender/sync.cpp, blender/shader.cpp): AO
    bounces (final render or viewport) when on, the method, and the world's AO Factor and
    Distance (no world: factor 0, distance 10)."""
    c = scene.cycles
    w = render_world(scene, view_layer)[1]
    ls = getattr(w, "light_settings", None) if w is not None else None
    on = bool(getattr(c, "use_fast_gi", False))
    return {"bounces": (c.ao_bounces_render if final else c.ao_bounces) if on else 0,
            "method": getattr(c, "fast_gi_method", "REPLACE"),
            "ao_factor": ls.ao_factor if (on and ls is not None) else 0.0,
            "ao_distance": ls.distance if ls is not None else 10.0}


def view_needs_lut(scene):
    """Whether parhelion needs Blender's view baked into a LUT for this scene."""
    vs = scene.view_settings
    return (vs.view_transform not in ("AgX", "Standard") or vs.look not in ("None", "")
            or abs(vs.gamma - 1.0) > 1e-6 or vs.use_curve_mapping
            or scene.display_settings.display_device != "sRGB")


def bake_view_lut(scene, path, n=49):
    """Bakes the scene's view transform, look, exposure, gamma and curves into a
    .cube LUT at `path` with Blender's own colour management (Image.save_render).
    Input: log2(c + 2^lo) over [lo, hi] per channel, c linear Rec.709; output
    sRGB-encoded. Returns (lo, hi). Not from inside a render (it sets the
    scene's output format for the save and restores it)."""
    import numpy as np
    vs = scene.view_settings
    lo, hi = -12.0 - vs.exposure, 6.5 - vs.exposure   # 18.5 stops around the exposed range
    g = np.linspace(0.0, 1.0, n, dtype=np.float64)
    lin = (np.exp2(lo + g * (hi - lo)) - 2.0 ** lo).astype(np.float32)
    b, gg, r = np.meshgrid(lin, lin, lin, indexing="ij")            # red fastest
    px = np.stack([r.ravel(), gg.ravel(), b.ravel(), np.ones(n ** 3, np.float32)], 1)
    tmp = Path(path).with_suffix(".png")
    img = bpy.data.images.new("parhelion_view_lut", n * n, n, float_buffer=True, alpha=False)
    try:
        img.colorspace_settings.name = "Linear Rec.709"
        img.pixels.foreach_set(px.ravel())
        s = scene.render.image_settings
        saved = (s.file_format, s.color_depth, s.color_mode, s.color_management)
        try:
            s.file_format, s.color_depth, s.color_mode, s.color_management = "PNG", "16", "RGB", "FOLLOW_SCENE"
            img.save_render(str(tmp), scene=scene)
        finally:
            s.file_format, s.color_depth, s.color_mode, s.color_management = saved
    finally:
        bpy.data.images.remove(img)
    out = bpy.data.images.load(str(tmp))
    try:
        out.colorspace_settings.name = "Non-Color"
        v = np.empty(n ** 3 * 4, np.float32)
        out.pixels.foreach_get(v)
    finally:
        bpy.data.images.remove(out)
        tmp.unlink()
    v = v.reshape(-1, 4)[:, :3]
    with open(path, "w") as f:
        f.write(f"# parhelion: Blender view {vs.view_transform}, look {vs.look}, exposure {vs.exposure:g}, "
                f"gamma {vs.gamma:g}, curves {vs.use_curve_mapping}; input log2(c + 2^lo) over [{lo:g}, {hi:g}]\n")
        f.write(f"LUT_3D_SIZE {n}\n")
        f.write("\n".join(f"{a:.6f} {b:.6f} {c:.6f}" for a, b, c in v.tolist()))
        f.write("\n")
    return lo, hi


def _views_dof(depsgraph, camera):
    """Each view's depth of field into its camera record (a multi-view camera's own, a stereo
    eye's focus distance from that eye)."""
    from mathutils import Matrix
    scene = depsgraph.scene
    for name, eye, ob in export.render_views(scene):
        v = camera.get("views", {}).get(name)
        if v is not None:
            m = Matrix([v["matrix"][i * 4:i * 4 + 4] for i in range(4)])
            v.update(camera_dof(ob.evaluated_get(depsgraph), m))


def _image_files(rec, out):
    """Every image file a graphs record names (image props' "file")."""
    if isinstance(rec, dict):
        f = rec.get("file")
        if isinstance(f, str) and "source" in rec:
            out.add(f)
        for v in rec.values():
            _image_files(v, out)
    elif isinstance(rec, list):
        for v in rec:
            _image_files(v, out)
    return out


def _is_mipmapped(path):
    """A tiled, mip-mapped file (.tx, tiled EXR or TIFF): Cycles' ImageMetaData::is_tx_file."""
    if Path(path).suffix.lower() not in {".tx", ".exr", ".tif", ".tiff"}:
        return False
    try:
        import OpenImageIO as oiio
    except ImportError:
        return False
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        return False
    try:
        levels = 1
        while inp.seek_subimage(0, levels):
            levels += 1
        return inp.spec().tile_width > 0 and levels > 1
    finally:
        inp.close()


def texture_cache_notes(scene, graph_rec, base, note):
    """Cycles' texture cache (Render > Performance > Texture Cache, on by default): images with a
    tiled, mip-mapped version (a .tx in blender_tx beside them or in the cache directory, or a
    tiled mip-mapped file itself) are sampled at the mip level of the ray's footprint, which
    the renderer does not do (it reads the full resolution)."""
    r = scene.render
    if not getattr(r, "use_texture_cache", False):
        return
    if getattr(r, "use_auto_generate_texture_cache", False):
        note("Texture Cache with Auto Generate: Cycles samples generated mip maps; full-resolution "
             "images are used")
        return
    prefs = getattr(bpy.context, "preferences", None)
    cachedir = getattr(getattr(prefs, "filepaths", None), "texture_cachedir", "") if prefs else ""
    for f in sorted(_image_files(graph_rec, set())):
        p = Path(f) if Path(f).is_absolute() else Path(base) / f
        dirs = [p.parent / "blender_tx"]
        if cachedir:
            c = Path(bpy.path.abspath(cachedir))
            dirs.append(c if c.is_absolute() else p.parent / c)
        tx = any(d.is_dir() and any(x.name.startswith(p.name) and x.suffix == ".tx" for x in d.iterdir())
                 for d in dirs)
        if tx or (p.is_file() and _is_mipmapped(p)):
            note(f"image {p.name}: Cycles samples its mip-mapped texture cache version; the "
                 "full resolution is used")


def studio_world_graph(shading, world):
    """Cycles' viewport world with Scene World off (blender/shader.cpp sync_world): the
    studio light's image, rotated about Z and scaled by its intensity, lights the scene;
    camera rays see it blended over the world's viewport colour by World Opacity."""
    color = list(world.color) + [1.0] if world is not None else [0.0, 0.0, 0.0, 1.0]
    k = shading.studiolight_intensity
    path = shading.selected_studio_light.path

    def mix(i, blend, fac, a, b):
        return {"id": i, "type": "ShaderNodeMix", "name": f"Mix{i}",
                "props": {"data_type": "RGBA", "factor_mode": "UNIFORM", "blend_type": blend,
                          "clamp_factor": True, "clamp_result": False},
                "inputs": {"Factor_Float": fac, "A_Color": a, "B_Color": b}}
    mapping = {"vector_type": "VECTOR", "translation": [0.0, 0.0, 0.0],
               "rotation": [0.0, 0.0, shading.studiolight_rotate_z], "scale": [1.0, 1.0, 1.0],
               "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0], "use_min": False, "use_max": False,
               "mapping_x": "X", "mapping_y": "Y", "mapping_z": "Z", "mapping": "FLAT"}
    image = {"name": Path(path).name, "source": "FILE", "colorspace": graphs.scene_linear_name(),
             "alpha_mode": "PREMUL", "packed": False, "file": path}
    nodes = [
        {"id": 0, "type": "ShaderNodeLightPath", "name": "Light Path", "props": {}, "inputs": {}},
        {"id": 1, "type": "ShaderNodeTexCoord", "name": "Texture Coordinate", "props": {"from_instancer": False},
         "inputs": {}},
        {"id": 2, "type": "ShaderNodeTexEnvironment", "name": "Environment Texture",
         "props": {"image": image, "texture_mapping": mapping, "projection": "EQUIRECTANGULAR",
                   "interpolation": "Linear"}, "inputs": {"Vector": [0.0, 0.0, 0.0]}},
        mix(3, "MULTIPLY", 1.0, [0.0, 0.0, 0.0, 1.0], [k, k, k, 1.0]),
        mix(4, "MIX", shading.studiolight_background_alpha, color, [0.0, 0.0, 0.0, 1.0]),
        mix(5, "MIX", 0.0, [0.0, 0.0, 0.0, 1.0], color),
        {"id": 6, "type": "ShaderNodeBackground", "name": "Background", "props": {},
         "inputs": {"Color": [0.0, 0.0, 0.0, 1.0], "Strength": 1.0}},
        {"id": 7, "type": "ShaderNodeOutputWorld", "name": "World Output",
         "props": {"is_active_output": True, "target": "ALL"}, "inputs": {}},
    ]
    links = [[1, "Generated", 2, "Vector"], [2, "Color", 3, "A_Color"], [3, "Result_Color", 4, "B_Color"],
             [0, "Is Camera Ray", 5, "Factor_Float"], [3, "Result_Color", 5, "A_Color"],
             [4, "Result_Color", 5, "B_Color"], [5, "Result_Color", 6, "Color"], [6, "Background", 7, "Surface"]]
    return {"nodes": nodes, "links": links, "output": 7}


def export_scene(depsgraph, out, warn=print, progress=None, files=None, engine=None, dicing=None,
                 shading=None, space=None):
    """See _export_scene. space: the 3D view (a viewport export), whose visibility (local
    view, objects hidden in the viewport) filters the objects as Cycles' viewport does."""
    export.VIEW_SPACE = space
    try:
        return _export_scene(depsgraph, out, warn, progress, files, engine, dicing, shading)
    finally:
        export.VIEW_SPACE = None


def _export_scene(depsgraph, out, warn=print, progress=None, files=None, engine=None, dicing=None,
                  shading=None):
    """Writes the scene of `depsgraph` to the directory `out`; returns the manifest's path.
    files: an export.MeshFiles (in `out`) keeping meshes between exports (the viewport).
    engine: the final render's RenderEngine, for camera motion blur (its frame_set); the
    viewport has none, as Cycles' viewport has no motion blur. dicing: the viewport's dicing
    camera (export.view_dicing_record); else the scene's. shading: the 3D view's shading in
    Rendered mode (Cycles' BlenderViewportParameters): Scene Lights off drops the lights,
    Scene World off puts the studio light in the world's place."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda pct, stage: None)
    warnings = []

    def note(msg):
        warnings.append(msg)
        warn(msg)

    scene = depsgraph.scene
    if scene.camera is None:
        raise RuntimeError("the scene has no active camera")
    cam = scene.camera.evaluated_get(depsgraph)
    eng = export.render_engine(scene)
    if eng not in {"CYCLES", "PARHELION"}:
        note(f"render engine is {eng}; Cycles settings are used anyway")
    warn_unfollowed(scene, depsgraph, note)

    # Motion blur: as Cycles, the scene at the shutter's centre (moved by Motion Position),
    # the camera also at shutter open and close, objects at their motion steps.
    # The view layer's Motion Blur toggle turns it off too (Cycles' sync_view_layer).
    blur = (engine is not None and scene.render.use_motion_blur
            and (depsgraph.view_layer is None or getattr(depsgraph.view_layer, "use_motion_blur", True)))
    frame = (scene.frame_current, scene.frame_subframe)
    # The Vector pass without motion blur (Cycles' MOTION_PASS): the frame before and after.
    mpass = (engine is not None and not blur and depsgraph.view_layer is not None
             and depsgraph.view_layer.use_pass_vector)
    if blur:
        times = export.shutter_times(scene)
        export.set_frame(engine.frame_set, times[0])
        cam = scene.camera.evaluated_get(depsgraph)
    elif mpass:
        f = frame[0] + frame[1]
        times = (f, f - 1.0, f + 1.0)
    progress(12, "exporting volumes")
    records, boxes = volumes(depsgraph, out, note)
    progress(15, "exporting geometry")
    geometry = export.export_geometry(depsgraph, out / "geometry.bin", note, boxes, files,
                                      motion=(engine.frame_set, times) if blur or mpass else None,
                                      motion_pass=mpass, dicing=dicing)
    if geometry.get("camera") is not None:
        _views_dof(depsgraph, geometry["camera"])
    dof = camera_dof(cam)
    if blur or mpass:
        export.camera_motion(depsgraph, geometry["camera"], engine.frame_set, times, note)
        engine.frame_set(*frame)
    progress(70, "exporting world")
    manifest = {
        "scene": Path(bpy.data.filepath).stem,
        "source_blend": bpy.data.filepath,
        "blend_data": geometry,
        **settings(scene, note, depsgraph.view_layer, final=depsgraph.mode == "RENDER"),
        **dof,
        **world_keys(render_world(scene, depsgraph.view_layer)[0]),
        "blender_version": bpy.app.version_string,
    }
    progress(80, "exporting node graphs")
    manifest["material_records"] = records
    graph_of = {r["graph_of"] for r in records.values() if r.get("graph_of")}
    manifest["graphs"] = graphs.export_graphs(scene, out, None, depsgraph, render_safe=True,
                                              materials=[m["name"] for m in geometry["materials"]] + sorted(graph_of))
    if DEFAULT_VOLUME in graph_of:
        manifest["graphs"]["materials"][DEFAULT_VOLUME] = {"use_nodes": True, "graph": DEFAULT_VOLUME_GRAPH}
    if any(m["name"] == export.DEFAULT_GSPLAT_MATERIAL.name for m in geometry["materials"]):
        manifest["graphs"]["materials"][export.DEFAULT_GSPLAT_MATERIAL.name] = {
            "use_nodes": True, "graph": export.DEFAULT_GSPLAT_GRAPH}
    texture_cache_notes(scene, manifest["graphs"], out, note)
    if shading is not None and shading.type == "RENDERED":
        g = manifest["graphs"]
        if not shading.use_scene_lights_render:
            g["light_objects"] = []   # Cycles' sync_objects: show_lights (emissive meshes stay)
        if not shading.use_scene_world_render:
            world = render_world(scene, depsgraph.view_layer)[0]
            w = g.get("world") or {"use_nodes": True, "color": list(world.color) if world else [0.0, 0.0, 0.0]}
            w["use_nodes"] = True
            w["graph"] = studio_world_graph(shading, world)
            g["world"] = w
            manifest.update(hdri=None, world_color=None, world_strength=1.0)
    manifest["blend_warnings"] = warnings
    path = out / "scene.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    progress(100, "done")
    return path
