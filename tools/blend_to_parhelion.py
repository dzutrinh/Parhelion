"""Exports the active scene of an opened .blend as a PARHELION scene: <out>/geometry.bin and
<out>/scene.json (manifest with the geometry's index and the node graphs), using the scene's
own Cycles settings. The geometry comes straight from the depsgraph evaluated for final
render (blender/parhelion/export.py, docs/PLAN.md 3.14 step 1); with --gltf it goes through
the glTF exporter instead (<out>/scene.glb), as before M6.

`parhelion scene.blend` runs this through headless Blender and caches the result
(app/cli.cpp, blend_to_manifest). By hand:
    Blender -b --factory-startup --disable-autoexec scene.blend --python-exit-code 1 \\
        --python tools/blend_to_parhelion.py -- --out DIR [--gltf]

Volume objects (OpenVDB files) become raw float32 grids beside scene.json, read
by the volume material's node graph through parhelion_volume.grids, with an
axis-aligned box around the grids as the medium's boundary (as
make_reference_scenes.add_named_grid_volume does for the test scenes).

The world is a constant colour or an equirectangular image when it is only that;
any other world shader goes to the app as its node graph (graphs.world), which
the app compiles (M5 step 7).

Nothing is saved back to the .blend. Settings PARHELION cannot follow yet (pixel filters
other than a 1 px box, per-type bounce limits) are reported as "@@WARN" lines and recorded
in the manifest under "blend_warnings"; the render goes ahead without them.
"@@PROGRESS <percent> <stage>" lines drive the progress bar parhelion draws meanwhile.
"""

import itertools
import json
import re
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
import export_scene  # noqa: E402
import make_reference_scenes as mrs  # noqa: E402
from parhelion import export as direct_export  # noqa: E402
from parhelion import scene_export  # noqa: E402
from parhelion import passes  # noqa: E402


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--out" not in argv:
        raise SystemExit("blend_to_parhelion.py: needs -- --out DIR [--gltf]")
    return Path(argv[argv.index("--out") + 1]).resolve(), "--gltf" in argv


def _progress(pct, stage):
    print(f"@@PROGRESS {pct} {stage}", flush=True)


def _background(sc):
    """The Background node linked straight to the world's active output and what feeds its
    Color, or (None, None) for any other world shader."""
    w = sc.world
    if w is None or w.node_tree is None:
        return None, None
    out = w.node_tree.get_output_node("CYCLES")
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


def _save_exr(img, path, sc):
    """Writes img as a linear 32-bit EXR through the scene's render settings, restored afterwards
    (as make_reference_scenes.convert_hdri)."""
    vs, s = sc.view_settings, sc.render.image_settings
    saved_v = (vs.view_transform, vs.look, vs.exposure, vs.gamma)
    saved_s = (s.media_type, s.file_format, s.color_management, s.color_depth, s.exr_codec, s.color_mode)
    try:
        vs.view_transform, vs.look, vs.exposure, vs.gamma = "Standard", "None", 0.0, 1.0
        s.media_type, s.file_format, s.color_management = "IMAGE", "OPEN_EXR", "FOLLOW_SCENE"
        s.color_depth, s.exr_codec, s.color_mode = "32", "ZIP", "RGB"
        img.save_render(str(path), scene=sc)
    finally:
        vs.view_transform, vs.look, vs.exposure, vs.gamma = saved_v
        (s.media_type, s.file_format, s.color_management, s.color_depth, s.exr_codec,
         s.color_mode) = saved_s


def _export_volumes(sc, out, vols, warn):
    """Each volume object's float grids as OUT/volume_<object>_<grid>.raw (float32, x fastest,
    over the grid's active box), and a box mesh around them carrying the volume material, so
    that the material's graph is exported and PARHELION has the medium's boundary. Records the
    grids in make_reference_scenes.MAT_RECORDS. Returns the box objects."""
    import numpy as np
    import openvdb
    from mathutils import Matrix, Vector

    G = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # glTF point -> Blender point
    boxes = []
    for ob in vols:
        vd = ob.data
        mat = vd.materials[0] if len(vd.materials) else None
        if mat is None:
            warn(f"volume object {ob.name}: no material; skipped")
            continue
        if mat.name in mrs.MAT_RECORDS:
            warn(f"volume object {ob.name}: material {mat.name} is shared with another volume; skipped")
            continue
        if len(ob.modifiers):
            warn(f"volume object {ob.name}: modifiers are ignored")
        sc_ = ob.matrix_world.to_scale()
        if vd.render.space == "OBJECT" and max(abs(abs(x) - 1.0) for x in sc_) > 1e-4:
            warn(f"volume object {ob.name}: Object space on a scaled object ({tuple(round(x, 4) for x in sc_)}): "
                 "Cycles rescales its density by the scale, PARHELION does not (use World space)")
        if vd.is_sequence:
            warn(f"volume object {ob.name}: a VDB sequence; the file as named is used")
        path = bpy.path.abspath(vd.filepath)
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
            index_to_world = ob.matrix_world @ bg.matrix_object @ Matrix.Translation(Vector(lo))
            rec[bg.name] = dict(file=raw.name, dims=dims, format="float32 little-endian, x fastest",
                                world_to_index=[list(r) for r in index_to_world.inverted() @ G])
            # Values are zero outside the index box [0, n-1]; the boundary takes [-1, n].
            for c in itertools.product(*[(-1.0, float(n)) for n in dims]):
                corners.append(mrs.bl2gl(index_to_world @ Vector(c)))
        if not rec:
            warn(f"volume object {ob.name}: no float grids; skipped")
            continue
        blo = [min(c[k] for c in corners) for k in range(3)]
        bhi = [max(c[k] for c in corners) for k in range(3)]
        boxes.append(mrs.add_uv_mesh(sc, f"{ob.name}_parhelion_bounds", mrs.box_quads(blo, bhi), mat))
        mrs.MAT_RECORDS[mat.name] = dict(unrepresentable_in_gltf=[],
                                         parhelion_volume=dict(no_surface=True, grids=rec))
    return boxes


def _world(sc, out, warn):
    """Manifest keys for the world: a constant colour, an equirectangular image, or neither,
    so the app compiles the world's node graph (graphs.world, M5 step 7)."""
    graph = dict(hdri=None, world_color=None, world_strength=1.0)
    if sc.world is None:
        return dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0)
    if sc.world.node_tree is None:
        return dict(hdri=None, world_color=list(sc.world.color), world_strength=1.0)
    bg, src = _background(sc)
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
        path = Path(bpy.path.abspath(img.filepath)) if img.filepath else None
        if path and path.suffix.lower() == ".exr" and path.is_file() and not img.packed_file \
                and img.colorspace_settings.name in ("Linear Rec.709", "Linear", "Non-Color"):
            hdri = path
        else:
            hdri = out / "world.exr"
            _save_exr(img, hdri, sc)
        return dict(hdri=str(hdri), hdri_strength=strength, world_color=None, world_strength=strength)
    # Anything else (a mapped or mirror-ball Environment Texture, a Sky Texture, any other
    # graph): the app compiles the world's node graph.
    return graph


def _view_lut(sc, manifest_path):
    """Blender's view settings beyond plain AgX or Standard, baked into a LUT next to
    the manifest (scene_export.bake_view_lut); the exposure is baked in too."""
    if not scene_export.view_needs_lut(sc):
        return
    lo, hi = scene_export.bake_view_lut(sc, manifest_path.parent / "view_lut.cube")
    m = json.loads(manifest_path.read_text())
    m.update(view_lut="view_lut.cube", view_lut_range=[lo, hi], exposure=0.0)
    manifest_path.write_text(json.dumps(m, indent=1))


def main():
    out, use_gltf = _args()
    out.mkdir(parents=True, exist_ok=True)
    _progress(10, "reading settings")
    sc = bpy.context.scene
    warnings = []

    def warn(msg):
        warnings.append(msg)
        print("@@WARN", msg, flush=True)

    if not use_gltf:
        # The add-on's exporter (blender/parhelion/scene_export.py), on the scene evaluated for
        # final render as the add-on's engine gets it.
        if sc.camera is None:
            raise SystemExit("blend_to_parhelion.py: the scene has no active camera")
        path = direct_export.run_in_render(sc, lambda dg, eng: scene_export.export_scene(dg, out, warn, _progress, engine=eng))
        _view_lut(sc, Path(path))
        print("@@PARHELION_MANIFEST", path, flush=True)
        return

    cam = sc.camera
    if cam is None:
        raise SystemExit("blend_to_parhelion.py: the scene has no active camera")
    if cam.data.type != "PERSP":
        warn(f"camera {cam.name}: {cam.data.type} projection is not supported; exported as perspective")

    c, r = sc.cycles, sc.render
    if sc.render.engine != "CYCLES":
        warn(f"render engine is {sc.render.engine}; Cycles settings are used anyway")
    # The view for parhelion's own PNGs and window (Blender applies its own to
    # the add-on's render result). Settings beyond plain AgX or Standard are
    # baked into a LUT by tools/blend_to_parhelion.py (bake_view_lut).
    vs = sc.view_settings
    view = {"AgX": "agx", "Standard": "standard"}.get(vs.view_transform, "agx")
    res = [int(r.resolution_x * r.resolution_percentage / 100), int(r.resolution_y * r.resolution_percentage / 100)]

    vols = []
    for o in sc.objects:
        if o.hide_render:
            continue
        if o.type == "VOLUME":
            vols.append(o)
        elif o.type in ("CURVES", "POINTCLOUD"):
            warn(f"{o.type.lower()} object {o.name}: not supported yet (hair is M6); skipped")
        for ps in getattr(o, "particle_systems", []):
            st = ps.settings
            if st.type == "HAIR" and st.render_type == "PATH":
                warn(f"{o.name}: particle hair ({ps.name}) is not supported yet (M6); skipped")

    if vols:
        _progress(12, "exporting volumes")
        _export_volumes(sc, out, vols, warn)

    _progress(15, "exporting geometry")
    if use_gltf:
        # Only the scene camera, and only objects enabled for rendering, go into the glTF.
        others = [o for o in sc.objects if o.type == "CAMERA" and o != cam and not o.hide_render]
        for o in others:
            o.hide_render = True
        mrs.GLTF_EXPORT_OPTIONS = dict(mrs.GLTF_EXPORT_OPTIONS, use_renderable=True)
        glb = out / "scene.glb"
        try:
            gltf, meshes = mrs.export_glb(sc, glb, lights=True, tangents=True, attributes=True)
        finally:
            for o in others:
                o.hide_render = False
        geometry = {"gltf": glb.name}
    else:
        meshes = None
        geometry = {"blend_data": direct_export.export_render_geometry(sc, out / "geometry.bin", warn)}

    _progress(70, "exporting world")
    manifest = {
        "scene": Path(bpy.data.filepath).stem,
        "source_blend": bpy.data.filepath,
        **geometry,
        "resolution": res,
        "samples": scene_export.render_samples(sc, bpy.context.view_layer),
        "max_bounces": c.max_bounces,
        "volume_bounces": c.volume_bounces,
        "diffuse_bounces": c.diffuse_bounces,
        "glossy_bounces": c.glossy_bounces,
        "transmission_bounces": c.transmission_bounces,
        "transparent_max_bounces": c.transparent_max_bounces,
        "seed": scene_export.render_seed(sc),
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
        **mrs.camera_dof(sc),
        **_world(sc, out, warn),
        "blender_version": bpy.app.version_string,
        "sampling_pattern": sc.cycles.sampling_pattern,
        "film_exposure": sc.cycles.film_exposure,
    }
    if c.use_adaptive_sampling:
        # 0 is Cycles' automatic threshold, max(0.001, 1 / samples) (scene/integrator.cpp:494)
        manifest["adaptive_threshold"] = c.adaptive_threshold or max(0.001, 1.0 / max(c.samples, 1))
        manifest["adaptive_min_samples"] = c.adaptive_min_samples
    pp = passes.manifest_passes(sc, bpy.context.view_layer, warn)   # passes beyond Combined (CA3)
    if pp is not None:
        manifest["passes"] = pp
    _progress(80, "exporting node graphs")
    if use_gltf:
        manifest.update(mrs.post_export_records("blend", gltf, glb))  # "blend": not a reference scene name
    else:  # the volume grids (_export_volumes), keyed by material name as the app reads them
        manifest["material_records"] = {name: dict(rec, gltf_material={"name": name})
                                        for name, rec in mrs.MAT_RECORDS.items()}
    manifest["graphs"] = export_scene.export_graphs(sc, out, meshes)
    manifest["blend_warnings"] = warnings
    path = out / "scene.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    _progress(100, "done")
    print("@@PARHELION_MANIFEST", path, flush=True)


if __name__ == "__main__":
    main()
