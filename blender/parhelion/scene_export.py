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

from . import export, graphs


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


def camera_dof(cam):
    """The evaluated camera's depth of field as manifest keys, computed as Cycles' camera sync
    does: aperture radius = focal length / (2 f-stop) in scene units, focus distance along the
    view axis (to the focus object's origin when there is one). Empty without depth of field."""
    d = cam.data.dof
    if not d.use_dof:
        return {}
    size = cam.data.lens * 1e-3 / (2.0 * max(d.aperture_fstop, 1e-5))
    focus = d.focus_distance
    if d.focus_object is not None:
        m = cam.matrix_world.normalized()
        z = m.col[2].xyz.normalized()
        focus = abs((m.translation - d.focus_object.matrix_world.translation).dot(z))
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
    boundary (export.export_geometry's boxes)."""
    import numpy as np
    import openvdb
    from mathutils import Matrix, Vector

    G = _gl_to_blender()
    records, boxes = {}, []
    for inst in depsgraph.object_instances:
        ob = inst.object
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
            # Values are zero outside the index box [0, n-1]; the boundary takes [-1, n].
            for c in itertools.product(*[(-1.0, float(n)) for n in dims]):
                corners.append(index_to_world @ Vector(c))
        if not rec:
            warn(f"volume object {ob.name}: no float grids; skipped")
            continue
        lo = [min(c[k] for c in corners) for k in range(3)]
        hi = [max(c[k] for c in corners) for k in range(3)]
        boxes.append((f"{ob.name}_parhelion_bounds", lo, hi, mat))
        records[mat.name] = dict(unrepresentable_in_gltf=[], gltf_material={"name": mat.name},
                                 parhelion_volume=dict(no_surface=True, grids=rec))
    return records, boxes


def settings(scene, warn):
    """Cycles' render settings as manifest keys (D23: the add-on reads Cycles' own)."""
    c, r = scene.cycles, scene.render
    # The view for parhelion's own PNGs and window (Blender applies its own to
    # the add-on's render result). Settings beyond plain AgX or Standard are
    # baked into a LUT by tools/blend_to_parhelion.py (bake_view_lut).
    vs = scene.view_settings
    view = {"AgX": "agx", "Standard": "standard"}.get(vs.view_transform, "agx")
    res = [int(r.resolution_x * r.resolution_percentage / 100), int(r.resolution_y * r.resolution_percentage / 100)]
    keys = {
        "resolution": res,
        "samples": c.samples,
        "max_bounces": c.max_bounces,
        "volume_bounces": c.volume_bounces,
        "diffuse_bounces": c.diffuse_bounces,
        "glossy_bounces": c.glossy_bounces,
        "transmission_bounces": c.transmission_bounces,
        "transparent_max_bounces": c.transparent_max_bounces,
        "seed": c.seed,
        "blur_glossy": c.blur_glossy,
        "sample_clamp_direct": c.sample_clamp_direct,
        "sample_clamp_indirect": c.sample_clamp_indirect,
        "caustics_reflective": c.caustics_reflective,
        "caustics_refractive": c.caustics_refractive,
        "view_transform": view,
        "pixel_filter": c.pixel_filter_type,
        "filter_width": c.filter_width,
        "exposure": vs.exposure,
    }
    if c.use_adaptive_sampling:
        keys["adaptive_threshold"] = c.adaptive_threshold
        keys["adaptive_min_samples"] = c.adaptive_min_samples
    return keys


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


def export_scene(depsgraph, out, warn=print, progress=None, files=None):
    """Writes the scene of `depsgraph` to the directory `out`; returns the manifest's path.
    files: an export.MeshFiles (in `out`) keeping meshes between exports (the viewport)."""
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
    if cam.data.type != "PERSP":
        note(f"camera {cam.name}: {cam.data.type} projection is not supported; rendered as perspective")
    eng = export.render_engine(scene)
    if eng not in {"CYCLES", "PARHELION"}:
        note(f"render engine is {eng}; Cycles settings are used anyway")
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type == "POINTCLOUD":
            note(f"point cloud {ob.name}: not supported yet; skipped")
        for ps in getattr(ob, "particle_systems", []):
            st = ps.settings
            if st.type == "HAIR" and st.render_type == "PATH":
                note(f"{ob.name}: particle hair ({ps.name}) is not supported yet (M6); skipped")

    progress(12, "exporting volumes")
    records, boxes = volumes(depsgraph, out, note)
    progress(15, "exporting geometry")
    geometry = export.export_geometry(depsgraph, out / "geometry.bin", note, boxes, files)
    progress(70, "exporting world")
    manifest = {
        "scene": Path(bpy.data.filepath).stem,
        "source_blend": bpy.data.filepath,
        "blend_data": geometry,
        **settings(scene, note),
        **camera_dof(cam),
        **world_keys(scene.world),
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
