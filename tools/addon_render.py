"""Registers the add-on from this checkout (blender/parhelion) for a headless render, and sets
the output to a 32-bit RGB EXR (docs/PLAN.md 3.14 step 3; cmake/addon_test.cmake):

    Blender -b scene.blend --python tools/addon_render.py -E PARHELION -o OUT/frame_#### -f 1 \\
        -- [--percentage 50] [--samples N] [--denoise] [--passes] [--check-passes CLI.exr STATUS]
           [--move-camera] [--border X0 Y0 X1 Y1 [--crop]]

Blender runs the script before -E and -f, so the engine exists when the render starts.

  --denoise       keep Cycles' denoising on (else off: the CLI renders without it)
  --passes        turn on the Depth, Normal, Position and denoising passes
  --check-passes  compare those passes and the view layer's extended passes (passes.py: light,
                  data, Cryptomatte, AOV and light-group passes), as the engine fills them into the render result,
                  with the CLI's EXR of the same scene (`--passes depth,normal,position,
                  denoise`): equal, Normal and the denoising passes within 1e-3; writes "ok" or the
                  differences to STATUS. Blender 5.3 writes
                  only Combined to the output file, even for Cycles, so the file cannot
                  show them.
  --move-camera   keyframe the camera 0.5 units along its x axis between frames 1 and 2
                  (the animation test: each frame is exported from its own depsgraph)
  --border        a render region, in fractions of the frame (Blender's border_min_x, min_y,
                  max_x, max_y); --crop: Crop to Render Region (else pasted into the frame)
"""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
import parhelion  # noqa: E402
from parhelion import engine  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def _arg(name, n=1):
    i = argv.index(name)
    return argv[i + 1:i + 1 + n]


parhelion.register()
for sc in bpy.data.scenes:
    s = sc.render.image_settings
    s.media_type = "IMAGE"
    s.file_format = "OPEN_EXR"
    s.color_depth = "32"
    s.exr_codec = "ZIP"
    s.color_mode = "RGB"
    sc.render.use_file_extension = True
    if "--percentage" in argv:
        sc.render.resolution_percentage = int(_arg("--percentage")[0])
    if "--samples" in argv:
        sc.cycles.samples = int(_arg("--samples")[0])
    sc.cycles.use_denoising = "--denoise" in argv
    if "--passes" in argv or "--check-passes" in argv:
        for vl in sc.view_layers:
            vl.use_pass_z = vl.use_pass_normal = vl.use_pass_position = True
            vl.cycles.denoising_store_passes = True
    if "--border" in argv:
        r = sc.render
        r.use_border = True
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = map(float, _arg("--border", 4))
        r.use_crop_to_border = "--crop" in argv
    if "--move-camera" in argv and sc.camera is not None:
        cam = sc.camera
        cam.keyframe_insert("location", frame=1)
        cam.location += cam.matrix_world.to_3x3().col[0].normalized() * 0.5
        cam.keyframe_insert("location", frame=2)

if "--check-passes" in argv:
    import numpy as np
    import OpenEXR

    cli, status = _arg("--check-passes", 2)
    read = engine.ParhelionRenderEngine._read_passes

    def check(self, srv, result, want):
        read(self, srv, result, want)
        msgs = []
        try:
            with OpenEXR.File(cli, separate_channels=True) as f:
                ch = {k: v.pixels for k, v in f.channels().items()}
            layer = result.layers[0]
            for name, n, chans, _, prefix in engine._PASSES:
                if name not in layer.passes:
                    msgs.append(f"{name}: not in the render result")
                    continue
                got = np.array(layer.passes[name].rect, np.float32)
                exp = np.stack([ch[f"{prefix}.{c}"] for c in chans], -1)[::-1].reshape(-1, n)
                if got.shape != exp.shape:
                    msgs.append(f"{name}: shape {got.shape} != {exp.shape}")
                elif name == "Normal" or name.startswith("Denoising"):
                    # Sums over samples that vary in the last bits run to run, even in the CLI
                    # (docs/PLAN.md, M6 step 3); Depth and Position (sample 0) do not.
                    err = (np.abs(got - exp) / np.maximum(1.0, np.abs(exp))).max()
                    if err > 1e-3:
                        msgs.append(f"{name}: max relative difference {err}")
                elif not np.array_equal(got, exp):
                    msgs.append(f"{name}: max difference {np.abs(got - exp).max()}")
            # The extended passes (CA3, blender/parhelion/passes.py): bit for bit.
            from parhelion import passes as extended
            for name, chans, _ in extended.pass_list(bpy.context.view_layer):
                if name not in layer.passes:
                    msgs.append(f"{name}: not in the render result")
                    continue
                keys = [f"{name}.{c}" for c in chans]
                if not all(k in ch for k in keys):
                    msgs.append(f"{name}: not in the CLI's EXR")
                    continue
                got = np.array(layer.passes[name].rect, np.float32)
                exp = np.stack([ch[k] for k in keys], -1)[::-1].reshape(-1, len(chans))
                if got.shape != exp.shape or not np.array_equal(got.view(np.uint32), exp.view(np.uint32)):
                    msgs.append(f"{name}: differs from the CLI's")
        except Exception as e:  # noqa: BLE001 - reported through STATUS
            msgs.append(f"error: {e}")
        Path(status).write_text("\n".join(msgs) if msgs else "ok")

    engine.ParhelionRenderEngine._read_passes = check

print("@@ADDON registered", flush=True)
