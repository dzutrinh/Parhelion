"""Half-size Cycles references for the test suite.

Run (headless, Blender 5.2):
    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
        --python-exit-code 1 --python tools/make_test_references.py -- [scene ...]

The Cycles comparison tests (CMakeLists.txt) render at --resolution-percentage 50:
a quarter of the pixels at the same samples per pixel. The block metric of
parhelion-diff averages 16x16-pixel blocks, so its noise floor, and with it every
threshold, is unchanged; only detail finer than two pixels is no longer checked.

For each scene this opens the .blend saved with its full-size reference
(tests/scenes/blend/<name>.blend or tests/scenes/demo/blend/<name>.blend, written by
tools/make_reference_scenes.py and tools/make_demo_scenes.py with every Cycles
setting of the reference), sets Blender's resolution percentage to 50 and writes
<name>_cycles_half.exr next to <name>_cycles.exr. Nothing else is touched; the
full-size references stay for the benchmarks. Without scene names it renders every
scene that has both a .blend and a full-size reference.
"""

import importlib.util
import sys
import time
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent / "tests" / "scenes"
PERCENT = 50

spec = importlib.util.spec_from_file_location("mrs", Path(__file__).resolve().parent / "make_reference_scenes.py")
mrs = importlib.util.module_from_spec(spec)
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
sys.argv = [sys.argv[0]]  # make_reference_scenes.py parses its own arguments at import
spec.loader.exec_module(mrs)


def scenes():
    found = {}
    for d in (ROOT, ROOT / "demo"):
        for blend in sorted((d / "blend").glob("*.blend")):
            if (d / f"{blend.stem}_cycles.exr").exists():
                found[blend.stem] = (blend, d)
    return found


def main():
    available = scenes()
    names = argv or list(available)
    for name in names:
        if name not in available:
            raise SystemExit(f"{name}: no .blend with a full-size reference")
    for name in names:
        blend, d = available[name]
        bpy.ops.wm.open_mainfile(filepath=str(blend))
        sc = bpy.context.scene
        dev = mrs.setup_device(sc)
        sc.render.resolution_percentage = PERCENT
        out = d / f"{name}_cycles_half.exr"
        sc.render.filepath = str(out)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        _, problems = mrs.check_layout(out)
        if problems:
            raise RuntimeError(f"{out}: unexpected EXR layout {problems}")
        print("@@HALF", name, sc.render.resolution_x * PERCENT // 100, sc.render.resolution_y * PERCENT // 100,
              sc.cycles.samples, "spp", round(time.time() - t0, 1), "s", dev, flush=True)


if __name__ == "__main__":
    main()
