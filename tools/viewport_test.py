"""The viewport's update path without a 3D view (docs/PLAN.md 3.14 step 4;
cmake/viewport_test.cmake). Run by headless Blender:

    Blender -b scene.blend --factory-startup --python-exit-code 1 --python tools/viewport_test.py \\
        -- --parhelion build/parhelion --out DIR [--object NAME] [--material NAME]

A ViewportSession (blender/parhelion/viewport.py) renders the scene's camera at 160x90, then
in turn: another camera, an orthographic view, a moved object (transform edit), a mesh edited in place (its
geometry, forget() told as view_update would), a material colour changed, and a resized
film. After each, its film must equal what a fresh server renders for the same export and
camera, and the "edit" must have kept what did not change: the untouched meshes' files
(not written again, not read again) and their acceleration structures. The times from each
post to its first frame are printed (@@TIMING), with the exports' times. Those renders use
16 samples per dispatch like the fresh server; a last one uses the add-on's adaptive
dispatches (target_ms), which round differently, and must be within 1e-5.
"""

import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
from parhelion import export, scene_export  # noqa: E402
from parhelion.server import Server  # noqa: E402
from parhelion.viewport import ViewportSession, camera_message  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
exe = argv[argv.index("--parhelion") + 1]
out = Path(argv[argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
SAMPLES = 16
SIZE = (160, 90)
failures = []


def check(cond, what):
    print("@@CHECK", "ok  " if cond else "FAIL", what, flush=True)
    if not cond:
        failures.append(what)


class Update:  # what depsgraph.updates holds, for MeshFiles.forget
    def __init__(self, idb, geometry):
        self.id, self.is_updated_geometry = idb, geometry


sc = bpy.context.scene
cam = sc.camera
work = Path(tempfile.mkdtemp(prefix="vp_", dir=out))
files = export.MeshFiles(work)


def do_export():
    dg = bpy.context.evaluated_depsgraph_get()
    t0 = time.perf_counter()
    path = scene_export.export_scene(dg, work, lambda m: None, files=files)
    return path, time.perf_counter() - t0


def camera(m, yfov, ortho_height=None, clip=(0.0, 0.0)):
    """A view as viewport.view_camera gives it (no depth of field)."""
    rec = {"matrix": [float(m[r][c]) for r in range(4) for c in range(4)], "dof_aperture_size": 0.0,
           "clip_start": clip[0], "clip_end": clip[1]}
    if yfov is not None:
        rec["yfov"] = yfov
    if ortho_height is not None:
        rec["ortho_height"] = ortho_height
    return rec


def scene_camera():
    r = sc.render
    return camera(cam.matrix_world, export.yfov(cam.data.angle, r.resolution_x, r.resolution_y, cam.data.sensor_fit))


def fresh(path, cam_state, size, interactive=False):
    """The same state rendered by a new server: load, camera and size, SAMPLES. interactive: as
    the viewport (Cycles' scheduler and Sampling Pattern Automatic's Blue-Noise (first))."""
    s = Server(exe, log_path=str(out / "fresh.log"))
    try:
        s.load(["--manifest", str(path)])
        s.request({"cmd": "update", "camera": camera_message(cam_state), "width": size[0], "height": size[1]})
        if interactive:
            s.request({"cmd": "render", "samples": SAMPLES, "progress_ms": 10000, "target_ms": 20,
                       "interactive": True, "pixel_size": 1})
        else:
            s.render(samples=SAMPLES, progress_ms=10000)
        return s.film()
    finally:
        s.close()


def frame(vp):
    assert vp.wait_idle(120), "the viewport did not finish"
    r = vp.film.read()
    assert r is not None
    return r[1]


def same(vp, path, cam_state, size, what):
    a = frame(vp)
    b = fresh(path, cam_state, size)
    check(a.shape == b.shape and np.array_equal(a, b),
          f"{what}: film equals a fresh server's" + ("" if a.shape != b.shape or np.array_equal(a, b)
                                                      else f" (max difference {np.abs(a - b).max():g})"))


path, t_export = do_export()
print(f"@@TIMING export (first, {len(files.entries)} meshes) {t_export * 1000:.0f} ms", flush=True)
# target_ms=0: 16 samples per dispatch, as the fresh server, so the images are equal to the
# bit; the adaptive dispatches the add-on uses are checked at the end.
vp = ViewportSession(exe, log_path=str(out / "viewport.log"), progress_ms=20, target_ms=0)
try:
    cam0 = scene_camera()
    vp.post(load=["--manifest", str(path)], camera=cam0, size=SIZE, samples=SAMPLES)
    same(vp, path, cam0, SIZE, "load")
    first = vp.last_reply

    # Camera: orbit a little, as navigation does.
    from mathutils import Matrix
    m1 = Matrix.Rotation(0.15, 4, "Z") @ cam.matrix_world
    cam1 = camera(m1, cam0["yfov"] * 0.9)
    vp.post(camera=cam1)
    same(vp, path, cam1, SIZE, "camera")
    persp = frame(vp)

    # An orthographic view, clipped as Blender's (its start behind the view point).
    cam_o = camera(m1, None, 6.0, (-20.0, 20.0))
    vp.post(camera=cam_o)
    same(vp, path, cam_o, SIZE, "orthographic view")
    check(not np.array_equal(frame(vp), persp), "orthographic view: differs from the perspective one")
    vp.post(camera=cam1)

    # Transform edit: move the first mesh object.
    meshes = [o for o in sc.objects if o.type == "MESH" and o.visible_get() and not o.modifiers]
    name = argv[argv.index("--object") + 1] if "--object" in argv else meshes[0].name
    ob = bpy.data.objects[name]
    ob.location.x += 0.3
    path, t = do_export()
    vp.post(edit=["--manifest", str(path)])
    same(vp, path, cam1, SIZE, f"transform ({ob.name})")
    r = vp.last_reply
    check(files.written == 0, f"transform: no mesh written again (written {files.written})")
    check(r["meshes_read"] == 0 and r["meshes_cached"] == first["meshes_read"],
          f"transform: no mesh read again (read {r['meshes_read']}, cached {r['meshes_cached']})")
    check(r.get("structures_built", 0) == 0, f"transform: no structure rebuilt (built {r.get('structures_built')})")
    print(f"@@TIMING export after a transform {t * 1000:.0f} ms; edit {r['load_ms']:.0f} ms (read {r['read_ms']:.0f}), "
          f"upload {r['upload_ms']:.0f} ms", flush=True)

    # Geometry edit in place (as edit mode does): forget() hears of it.
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_set("co", co * 1.1)
    me.update()
    files.forget([Update(me, True)])
    path, t = do_export()
    vp.post(edit=["--manifest", str(path)])
    same(vp, path, cam1, SIZE, f"mesh edit ({me.name})")
    r = vp.last_reply
    users = sum(1 for o in sc.objects if o.type == "MESH" and o.data == me and o.visible_get())
    check(files.written == 1, f"mesh edit: one mesh written (written {files.written})")
    check(r["meshes_read"] == 1, f"mesh edit: one mesh read (read {r['meshes_read']})")
    check(r.get("structures_built", 1) == 1, f"mesh edit: one structure rebuilt (built {r.get('structures_built')}, "
          f"{users} object(s) use it)")
    print(f"@@TIMING export after a mesh edit {t * 1000:.0f} ms; edit {r['load_ms']:.0f} ms, upload {r['upload_ms']:.0f} ms",
          flush=True)

    # Material edit: a node colour (or the viewport colour without nodes).
    mat = bpy.data.materials[argv[argv.index("--material") + 1]] if "--material" in argv else \
        next(m for m in bpy.data.materials if m.users and m.use_nodes)
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and not bsdf.inputs["Base Color"].is_linked:
        bsdf.inputs["Base Color"].default_value = (0.9, 0.1, 0.1, 1.0)
    else:
        mat.diffuse_color = (0.9, 0.1, 0.1, 1.0)
    path, t = do_export()
    vp.post(edit=["--manifest", str(path)])
    same(vp, path, cam1, SIZE, f"material ({mat.name})")
    r = vp.last_reply
    check(files.written == 0 and r["meshes_read"] == 0 and r.get("structures_built", 0) == 0,
          "material: no mesh written, read or rebuilt")

    # Resize.
    size2 = (120, 120)
    vp.post(size=size2)
    same(vp, path, cam1, size2, "resize")

    # Latency: a long render, then a camera move: the new frame comes within a few dispatches.
    vp.post(samples=1 << 20)
    time.sleep(0.3)
    vp.post(camera=cam0)
    t0 = time.monotonic()
    while not (vp.timings and vp.timings[-1][0] == "camera"):
        time.sleep(0.001)
        if time.monotonic() - t0 > 10:
            break
    check(bool(vp.timings) and vp.timings[-1][0] == "camera", "a camera move during a long render shows")
    for what, secs in vp.timings:
        print(f"@@TIMING post -> first frame: {what} {secs * 1000:.1f} ms", flush=True)
finally:
    vp.close()

# The add-on's dispatches (Cycles' viewport scheduler: batches from 1 sample): the same image
# as a fresh interactive render but for rounding; Blue-Noise (first) differs from the pure
# pattern of final renders.
vp = ViewportSession(exe, log_path=str(out / "viewport_adaptive.log"))
try:
    vp.post(load=["--manifest", str(path)], camera=cam1, size=size2, samples=SAMPLES)
    a, b = frame(vp), fresh(path, cam1, size2, interactive=True)
    err = float((np.abs(a - b) / np.maximum(1.0, np.abs(b))).max())
    check(err < 1e-5, f"adaptive dispatches: film within 1e-5 of a fresh server's ({err:g})")
    pure = fresh(path, cam1, size2)
    diff = float(np.abs(a - pure).mean())
    check(diff > 1e-4, f"viewport sampling: Blue-Noise (first), not the final render's pure pattern ({diff:g})")
finally:
    vp.close()

# The add-on's display path (Cycles' display driver): half floats in the display buffer, rows
# bottom first, converted on the GPU; then Blender's side (display.GpuDisplay: storage buffer,
# compute unpack into a texture) gives the same pixels.
vp = ViewportSession(exe, log_path=str(out / "viewport_display.log"), display=True)
try:
    vp.post(load=["--manifest", str(path)], camera=cam1, size=size2, samples=SAMPLES)
    assert vp.wait_idle(120), "the viewport did not finish"
    got = vp.display.array()
    check(got is not None and got[0]["samples"] == SAMPLES and got[1].shape == (size2[1], size2[0], 4),
          "display: a whole frame in the display buffer")
    if got is not None:
        d = got[1]
        ref = np.clip(b, 0.0, 65504.0)
        err = float((np.abs(d - ref) / np.maximum(1e-3, np.abs(ref))).max())
        check(err < 2e-3, f"display: half floats of a fresh server's film ({err:g})")
        import gpu
        gpu.init()
        from parhelion.display import GpuDisplay
        gd = GpuDisplay()
        hdr = vp.display.read(None, lambda h, px: gd.update(h["width"], h["height"], px))
        t = np.array(gd.texture.read(), np.float32).reshape(size2[1], size2[0], 4)[::-1]
        check(hdr is not None and np.array_equal(t, d), "display: Blender's texture holds the frame "
              f"(max difference {float(np.abs(t - d).max()):g})")
finally:
    vp.close()

if failures:
    print("@@FAILED", len(failures), flush=True)
    sys.exit(1)
print("@@PASSED", flush=True)
