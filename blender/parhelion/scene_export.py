"""A whole PARHELION scene from an evaluated depsgraph (docs/PLAN.md 3.14 steps 1 and 3):
OUT/scene.json (the manifest the app reads: Cycles' settings, the world, the geometry's
index, the node graphs) and the files beside it (geometry.bin, volume grids, images).

Safe inside a render callback: it reads Blender's data and writes files, never makes
datablocks or starts renders (graphs.py's render_safe). Used by the add-on's engine and,
through export.run_in_render, by tools/blend_to_parhelion.py.

Settings PARHELION cannot follow are passed to warn() and listed under "blend_warnings".
"""

import itertools
import json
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
                and img.colorspace_settings.name in ("Linear Rec.709", "Linear", "Non-Color"):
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
    for inst in depsgraph.object_instances:
        ob = inst.object
        if inst.show_self and export.fluid_gas_domain(ob) is not None:
            _smoke_domain(depsgraph, inst, out, warn, records, boxes)
            continue
        if ob.type != "VOLUME" or not inst.show_self:
            continue
        if inst.is_instance:
            warn(f"volume object {ob.name}: instanced volumes are not supported yet; skipped")
            continue
        vd = ob.data
        mat = vd.materials[0] if len(vd.materials) else None
        if mat is None:
            warn(f"volume object {ob.name}: no material; skipped")
            continue
        if mat.name in records:
            warn(f"volume object {ob.name}: material {mat.name} is shared with another volume; skipped")
            continue
        if len(ob.original.modifiers):
            warn(f"volume object {ob.name}: modifiers are ignored")
        mw = inst.matrix_world.copy()
        sc_ = mw.to_scale()
        if vd.render.space == "OBJECT" and max(abs(abs(x) - 1.0) for x in sc_) > 1e-4:
            warn(f"volume object {ob.name}: Object space on a scaled object ({tuple(round(x, 4) for x in sc_)}): "
                 "Cycles rescales its density by the scale, PARHELION does not (use World space)")
        if vd.is_sequence:
            warn(f"volume object {ob.name}: a VDB sequence; the file as named is used")
        path = bpy.path.abspath(vd.filepath, library=vd.library)
        try:
            in_file = {g.name: g for g in openvdb.readAll(path)[0]}
        except Exception as e:  # noqa: BLE001
            warn(f"volume object {ob.name}: cannot read {path} ({e}); skipped")
            continue
        vd.grids.load()
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", ob.name)
        rec, corners = {}, []
        for bg in vd.grids:
            g = in_file.get(bg.name)
            if bg.data_type != "FLOAT" or g is None:
                warn(f"volume object {ob.name}: grid {bg.name} ({bg.data_type}) is not a float grid; skipped")
                continue
            lo, hi = g.evalActiveVoxelBoundingBox()
            dims = [int(h - l + 1) for l, h in zip(lo, hi)]
            if min(dims) <= 0:
                continue
            a = np.zeros(dims, np.float32)
            g.copyToArray(a, ijk=lo)
            raw = out / f"volume_{safe}_{re.sub(r'[^A-Za-z0-9_.-]', '_', bg.name)}.raw"
            a.transpose(2, 1, 0).astype("<f4").tofile(str(raw))   # x fastest
            bg.load()
            index_to_world = mw @ bg.matrix_object @ Matrix.Translation(Vector(lo))
            rec[bg.name] = dict(file=raw.name, dims=dims, format="float32 little-endian, x fastest",
                                world_to_index=[list(r) for r in index_to_world.inverted() @ G])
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
        boxes.append((f"{ob.name}_parhelion_bounds", lo, hi, mat, ob.name, mw))
        records[mat.name] = dict(unrepresentable_in_gltf=[], gltf_material={"name": mat.name},
                                 parhelion_volume=dict(no_surface=True, grids=rec))
    return records, boxes


# Smoke domain grids as Cycles names them (Attribute::standard_name), with their channels; heat
# is always at the base resolution (blender/volume.cpp BlenderSmokeLoader).
_SMOKE_GRIDS = (("density", "density_grid", 1), ("flame", "flame_grid", 1), ("heat", "heat_grid", 1),
                ("temperature", "temperature_grid", 1), ("color", "color_grid", 4), ("velocity", "velocity_grid", 3))


def _volume_grid_reads(tree, seen=None):
    """Grid names a volume material reads (Attribute nodes, Principled Volume attributes)."""
    seen = set() if seen is None else seen
    if tree is None or tree.name in seen:
        return set()
    seen.add(tree.name)
    out = set()
    for n in tree.nodes:
        if n.type == "ATTRIBUTE" and n.attribute_type == "GEOMETRY":
            out.add(n.attribute_name)
        elif n.type == "PRINCIPLED_VOLUME":
            for k in ("Density Attribute", "Color Attribute", "Temperature Attribute"):
                sock = n.inputs.get(k)
                if sock is not None and getattr(sock, "default_value", ""):
                    out.add(sock.default_value)
        elif n.type == "GROUP" and n.node_tree is not None:
            out |= _volume_grid_reads(n.node_tree, seen)
    return out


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
    mat = ob.material_slots[0].material if len(ob.material_slots) else None
    if mat is None:
        return   # Cycles' default surface shader has no volume: nothing renders
    if mat.name in records:
        warn(f"smoke domain {ob.name}: material {mat.name} is shared with another volume; skipped")
        return
    scene = depsgraph.scene
    frame = scene.frame_current
    if not (dom.cache_frame_start <= frame <= dom.cache_frame_end):
        return   # Cycles clears the grids outside the cache's frames
    reads = _volume_grid_reads(mat.node_tree) if mat.use_nodes else set()
    vector = sorted(reads & {"color", "velocity"})
    if vector:
        warn(f"smoke domain {ob.name}: material {mat.name} reads the {', '.join(vector)} grid; "
             "vector and colour grids are not supported yet (zero)")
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
        if ch != 1:
            continue
        a_ = 1 if name == "heat" else amp
        dims = [r * a_ for r in res]
        vals = np.asarray(getattr(dom, prop), np.float32)
        if vals.size != dims[0] * dims[1] * dims[2]:
            continue
        vals = vals.copy()
        vals[np.abs(vals) <= dom.clipping] = 0.0   # copyFromDense with the clipping as tolerance
        raw = out / f"volume_{safe}_{name}.raw"
        vals.astype("<f4").tofile(str(raw))   # Mantaflow's order: x fastest
        index_to_object = (Matrix.Translation(L - S)
                           @ Matrix.Diagonal(Vector([2.0 * S[k] / dims[k] for k in range(3)] + [1.0]))
                           @ Matrix.Translation(Vector((0.5, 0.5, 0.5))))
        rec[name] = dict(file=raw.name, dims=dims, format="float32 little-endian, x fastest",
                         world_to_index=[list(r) for r in (mw @ index_to_object).inverted() @ G])
        for c in itertools.product(*[(-pad, n - 1.0 + pad) for n in dims]):
            corners.append(index_to_object @ Vector(c))
    if not rec:
        return
    lo = [min(c[k] for c in corners) for k in range(3)]
    hi = [max(c[k] for c in corners) for k in range(3)]
    boxes.append((f"{ob.name}_parhelion_bounds", lo, hi, mat, ob.name, mw))
    records[mat.name] = dict(unrepresentable_in_gltf=[], gltf_material={"name": mat.name},
                             parhelion_volume=dict(no_surface=True, grids=rec))


# Cycles settings Parhelion does not follow yet that change the image (or its noise), with
# Cycles' defaults (docs/CYCLES_SETTINGS.md); a changed one warns.
UNFOLLOWED_SCENE = {
    "direct_light_sampling_type": "MULTIPLE_IMPORTANCE_SAMPLING",
    "min_transparent_bounces": 0, "volume_biased": False,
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


def settings(scene, warn, view_layer=None, final=True):
    """Cycles' render settings as manifest keys (D23: the add-on reads Cycles' own).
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
    # baked into a LUT by tools/blend_to_parhelion.py (bake_view_lut).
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
        # Cycles shows the matte alone for Combined when the Shadow Catcher pass is on.
        "use_pass_shadow_catcher": bool(getattr(getattr(view_layer, "cycles", None), "use_pass_shadow_catcher", False)),
        "film_transparent_glass": c.film_transparent_glass,
        "film_transparent_roughness": c.film_transparent_roughness,
    }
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


def export_scene(depsgraph, out, warn=print, progress=None, files=None, engine=None, dicing=None):
    """Writes the scene of `depsgraph` to the directory `out`; returns the manifest's path.
    files: an export.MeshFiles (in `out`) keeping meshes between exports (the viewport).
    engine: the final render's RenderEngine, for camera motion blur (its frame_set); the
    viewport has none, as Cycles' viewport has no motion blur. dicing: the viewport's dicing
    camera (export.view_dicing_record); else the scene's."""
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
    blur = engine is not None and scene.render.use_motion_blur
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
    manifest["graphs"] = graphs.export_graphs(scene, out, None, depsgraph, render_safe=True,
                                              materials=[m["name"] for m in geometry["materials"]])
    manifest["blend_warnings"] = warnings
    path = out / "scene.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    progress(100, "done")
    return path
