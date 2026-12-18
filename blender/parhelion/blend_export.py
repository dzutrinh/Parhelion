"""Exports the active scene of an opened .blend as a Parhelion scene: <out>/geometry.bin and
<out>/scene.json (the manifest), using the scene's own Cycles settings. The scene is evaluated
for final render as the add-on's render engine gets it (scene_export.export_scene).

`parhelion scene.blend` runs this through headless Blender and caches the result
(app/blend.cpp). By hand:
    Blender -b --factory-startup --disable-autoexec scene.blend --python-exit-code 1 \\
        --python blender/parhelion/blend_export.py -- --out DIR

Nothing is saved back to the .blend. Settings Parhelion cannot follow are reported as
"@@WARN" lines and recorded in the manifest; the render goes ahead without them.
"@@PROGRESS <percent> <stage>" lines drive the progress bar parhelion draws meanwhile, and
"@@PARHELION_MANIFEST <path>" ends a successful export.
"""

import json
import sys
from pathlib import Path

if __name__ == "__main__":
    # Run as a script: the package is importable from the folder holding it.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bpy  # noqa: E402

from parhelion import export, scene_export  # noqa: E402


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--out" not in argv:
        raise SystemExit("blend_export.py: needs -- --out DIR")
    return Path(argv[argv.index("--out") + 1]).resolve()


def _progress(pct, stage):
    print(f"@@PROGRESS {pct} {stage}", flush=True)


def _view_lut(sc, manifest_path):
    """Blender's view settings beyond plain AgX or Standard, baked into a LUT next to the
    manifest (scene_export.bake_view_lut); the exposure is baked in too."""
    if not scene_export.view_needs_lut(sc):
        return
    lo, hi = scene_export.bake_view_lut(sc, manifest_path.parent / "view_lut.cube")
    m = json.loads(manifest_path.read_text())
    m.update(view_lut="view_lut.cube", view_lut_range=[lo, hi], exposure=0.0)
    manifest_path.write_text(json.dumps(m, indent=1))


def main():
    out = _args()
    out.mkdir(parents=True, exist_ok=True)
    _progress(10, "reading settings")
    sc = bpy.context.scene
    if sc.camera is None:
        raise SystemExit("blend_export.py: the scene has no active camera")

    def warn(msg):
        print("@@WARN", msg, flush=True)

    path = export.run_in_render(sc, lambda dg, eng: scene_export.export_scene(dg, out, warn, _progress, engine=eng))
    _view_lut(sc, Path(path))
    print("@@PARHELION_MANIFEST", path, flush=True)


if __name__ == "__main__":
    main()
