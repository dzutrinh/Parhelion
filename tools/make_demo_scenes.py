"""Convert downloaded third-party demo scenes into PARHELION scenes with a Cycles reference.

The raw downloads live in external/scenes/ (git-ignored; sources and licences in
docs/scene-sources.md). Each scene is opened (.blend) or imported (glTF) in Blender 5.2,
given the same Cycles settings as the reference scenes (tools/make_reference_scenes.py:
plain path tracing, box filter of width 1, no clamping, no Filter Glossy, 8 bounces) and
written to tests/scenes/demo/ as <name>.glb, <name>.json (manifest with node graphs),
<name>_cycles.exr and blend/<name>.blend.

Run (headless):
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python-exit-code 1 --python tools/make_demo_scenes.py -- [--no-render] [--scenes spaceship ...]

Changes made to the originals so PARHELION can follow them (recorded in each manifest under
"demo_changes"): depth of field off (PARHELION has a pinhole camera), Cycles' clamping, Filter
Glossy and Gaussian/Blackman-Harris pixel filter replaced by the reference settings, and
the resolution set below. Everything else is the scene as published.

Scenes whose materials need shader nodes PARHELION does not have yet (bmw27, classroom: Mix
Shader, Anisotropic/Glass/Diffuse BSDFs, Bump, Displacement, procedural textures, area
lights) are converted for later M5 steps; PARHELION renders them with glTF materials until then.
"""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_reference_scenes as mrs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXT = REPO / "external" / "scenes"
DEMO = REPO / "tests" / "scenes" / "demo"


def _scene_after_load():
    sc = bpy.context.scene
    mrs.MAT_RECORDS.clear()
    mrs.LIGHT_RECORDS.clear()
    return sc


def _import_gltf(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    sc = _scene_after_load()
    cams = [o for o in sc.objects if o.type == "CAMERA"]
    assert cams, f"{path}: no camera"
    sc.camera = cams[0]
    return sc


def _open_converted(name):
    """The glTF originals (gltf-research-scenes, extended variant) were deleted on
    12-Dec-2026 to save space; external/scenes/<name>/<name>.blend is this script's
    earlier output from them (blend/<name>.blend), so it is opened instead."""
    bpy.ops.wm.open_mainfile(filepath=str(EXT / name / f"{name}.blend"))
    return _scene_after_load()


def _set_world_color(sc, rgb):
    w = bpy.data.worlds.new("World")
    sc.world = w
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (*rgb, 1.0)
    bg.inputs["Strength"].default_value = 1.0


def _world_color(sc):
    """Constant world colour x strength (Background fed by nothing or an RGB node), else None."""
    w = sc.world
    if w is None:
        return [0.0, 0.0, 0.0]
    if not w.use_nodes:
        return list(w.color)
    bgs = [n for n in w.node_tree.nodes if n.type == "BACKGROUND"]
    if len(bgs) != 1:
        return None
    bg = bgs[0]
    c = bg.inputs["Color"]
    if c.is_linked:
        src = c.links[0].from_node
        if src.type != "RGB":
            return None
        col = list(src.outputs[0].default_value)[:3]
    else:
        col = list(c.default_value)[:3]
    if bg.inputs["Strength"].is_linked:
        return None
    s = bg.inputs["Strength"].default_value
    return [v * s for v in col]


def _no_dof(sc):
    changes = []
    for o in sc.objects:
        if o.type == "CAMERA" and o.data.dof.use_dof:
            o.data.dof.use_dof = False
            changes.append(f"camera {o.name}: depth of field off")
    return changes


def build_spaceship():
    sc = _open_converted("spaceship")
    _set_world_color(sc, (0.3, 0.3, 0.3))     # pbrt infinite light, radiance 0.3 (conversion.yaml)
    return sc, dict(hdri=None, world_color=[0.3, 0.3, 0.3], world_strength=1.0,
                    materials_note="Blender glTF importer: Principled BSDF; glass with Volume Absorption "
                                   "(KHR_materials_volume); emissive meshes for pbrt area lights",
                    extra=dict(source="4060.b Spaceship by thecali (CC0), via Bitterli's rendering resources "
                                      "and github.com/ErfanMo77/gltf-research-scenes",
                               demo_changes=["world: constant 0.3 grey (the pbrt infinite light)"]))


def build_coffee_maker():
    sc = _open_converted("coffee_maker")
    _set_world_color(sc, (0.0, 0.0, 0.0))
    return sc, dict(hdri=None, world_color=[0.0, 0.0, 0.0], world_strength=0.0,
                    materials_note="Blender glTF importer: Principled BSDF; glass with Volume Absorption "
                                   "(KHR_materials_volume); emissive meshes for pbrt area lights",
                    extra=dict(source="Coffee Maker by cekuhnen (CC BY 3.0, "
                                      "https://creativecommons.org/licenses/by/3.0/), via Bitterli's rendering "
                                      "resources and github.com/ErfanMo77/gltf-research-scenes",
                               demo_changes=["world: black (no environment in the source)"]))


def _open_blend(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    sc = _scene_after_load()
    changes = _no_dof(sc)
    wc = _world_color(sc)
    return sc, changes, wc


def build_bmw27():
    sc, changes, wc = _open_blend(EXT / "bmw27" / "main.blend")
    return sc, dict(hdri=None, world_color=wc, world_strength=1.0,
                    materials_note="original Cycles node graphs (needs M5 steps 4-8 for PARHELION)",
                    extra=dict(source="BMW27 by Mike Pan, Blender Benchmark 2.0 (CC0)", demo_changes=changes))


def build_classroom():
    sc, changes, wc = _open_blend(EXT / "classroom" / "main.blend")
    return sc, dict(hdri=None, world_color=wc, world_strength=1.0,
                    materials_note="original Cycles node graphs (needs M5 steps 4-8 for PARHELION)",
                    extra=dict(source="Classroom by Christophe Seux, Blender Benchmark 2.0 (CC0)",
                               demo_changes=changes))


DEMOS = {
    "spaceship": (build_spaceship, dict(res=(1280, 720), samples=2048, export_lights=True, export_tangents=False)),
    "coffee_maker": (build_coffee_maker, dict(res=(800, 1000), samples=2048, export_lights=True,
                                              export_tangents=False)),
    "bmw27": (build_bmw27, dict(res=(960, 540), samples=1024, export_lights=True, export_tangents=True)),
    "classroom": (build_classroom, dict(res=(960, 540), samples=1024, export_lights=True, export_tangents=True)),
}


def main():
    # Reuse the reference-scene driver with the demo scenes and output folder.
    mrs.OUT = DEMO
    mrs.BLEND_DIR = DEMO / "blend"
    mrs.TEX_DIR = DEMO / "textures"
    mrs.SCENES.clear()
    mrs.SCENES.update({k: v[1] for k, v in DEMOS.items()})
    mrs.all_builders = lambda: {k: v[0] for k, v in DEMOS.items()}
    mrs.HDRI_SCENES = ()
    return mrs.main()


if __name__ == "__main__":
    main()
