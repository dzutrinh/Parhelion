"""The PARHELION render engine (docs/PLAN.md 3.14 step 3): final renders through the render
server (server.py, `parhelion --serve`).

render() exports the depsgraph Blender hands it (scene_export.py) to a directory of its own,
loads it into the server (started on first use, restarted if it died), renders with the
image updated every progress event (test_break cancels), and writes Combined and the passes
the view layer asks for (Depth, Normal, Position, Denoising Albedo and Normal) into the
render result. Settings come from Cycles (D23); those PARHELION cannot follow are reported
as warnings.

The renderer binary: the add-on preferences' path, else $PARHELION_BINARY, else bin/parhelion
inside the add-on.
"""

import os
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

from . import export, scene_export
from .server import Server, ServerDied, ServerError
from .viewport import STATS, ViewportSession, view_camera

_server = None
_server_key = None


def binary_path():
    prefs = bpy.context.preferences.addons.get(__package__)
    p = getattr(prefs.preferences, "binary_path", "") if prefs else ""
    for cand in (bpy.path.abspath(p) if p else "", os.environ.get("PARHELION_BINARY", ""),
                 str(Path(__file__).with_name("bin") / "parhelion")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("the Parhelion renderer was not found: set its path in the add-on's preferences "
                       "or $PARHELION_BINARY")


def server(device):
    """The running server for this device, started if needed."""
    global _server, _server_key
    exe = binary_path()
    key = (exe, device)
    if _server is not None and (_server_key != key or not _server.alive()):
        _server.close()
        _server = None
    if _server is None:
        log = Path(tempfile.gettempdir()) / "parhelion_server.log"
        _server = Server(exe, device=device, log_path=str(log))
        _server_key = key
    return _server


def shutdown():
    global _server
    if _server is not None:
        _server.close()
        _server = None


def _export_dir():
    d = Path(bpy.app.tempdir or tempfile.gettempdir()) / f"parhelion_render_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Render passes PARHELION fills: (Blender pass name, channels, chan ids, type, EXR prefix).
_PASSES = (
    ("Depth", 1, "Z", "VALUE", "Depth"),
    ("Normal", 3, "XYZ", "VECTOR", "Normal"),
    ("Position", 3, "XYZ", "VECTOR", "Position"),
    ("Denoising Normal", 3, "XYZ", "VECTOR", "Denoising Normal"),
    ("Denoising Albedo", 3, "RGB", "COLOR", "Denoising Albedo"),
)


def _wanted_passes(view_layer):
    want = []
    if view_layer.use_pass_z:
        want.append("Depth")
    if view_layer.use_pass_normal:
        want.append("Normal")
    if getattr(view_layer, "use_pass_position", False):
        want.append("Position")
    cy = getattr(view_layer, "cycles", None)
    if cy is not None and getattr(cy, "denoising_store_passes", False):
        want += ["Denoising Normal", "Denoising Albedo"]
    return want


class ParhelionRenderEngine(bpy.types.RenderEngine):
    bl_idname = "PARHELION"
    bl_label = "Parhelion"
    bl_use_preview = False            # Blender draws material previews itself
    bl_use_postprocess = True
    bl_use_shading_nodes_custom = False
    bl_use_eevee_viewport = True      # Material Preview stays EEVEE, as for Cycles

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        for name, n, chans, kind, _ in _PASSES:
            if name in _wanted_passes(renderlayer):
                self.register_pass(scene, renderlayer, name, n, chans, kind)

    # -- viewport (docs/PLAN.md 3.14 step 4) -------------------------------------------
    _vp = None
    _vp_files = None
    _vp_dir = None
    _vp_tex = None
    _vp_gen = None
    _vp_warned = None

    def __del__(self):
        vp = getattr(self, "_vp", None)
        if vp is not None:
            try:
                vp.close()
            except Exception:  # noqa: BLE001 - Blender is freeing the engine
                pass
        d = getattr(self, "_vp_dir", None)
        if d is not None:
            import shutil
            shutil.rmtree(d, ignore_errors=True)

    def _vp_stat(self, secs, uploaded, size):
        """Every 2 s: draws and new frames per second, mean film read + upload time."""
        st = getattr(self, "_vp_stats", None)
        now = time.monotonic()
        if st is None:
            st = self._vp_stats = {"t": now, "draws": 0, "frames": 0, "upload": 0.0}
        st["draws"] += 1
        if uploaded:
            st["frames"] += 1
            st["upload"] += secs
        dt = now - st["t"]
        if dt >= 2.0:
            up = st["upload"] / st["frames"] * 1000 if st["frames"] else 0.0
            print(f"Parhelion viewport: {size[0]}x{size[1]}, {st['draws'] / dt:.0f} draws/s, "
                  f"{st['frames'] / dt:.0f} new frames/s, read + upload {up:.1f} ms each", flush=True)
            self._vp_stats = None

    def _vp_args(self, manifest):
        return ["--manifest", str(manifest)]

    def _vp_export(self, depsgraph):
        t0 = time.monotonic()
        warned = set()

        def warn(msg):
            if msg not in (self._vp_warned or set()):
                print("Parhelion: viewport:", msg, flush=True)
            warned.add(msg)

        path = scene_export.export_scene(depsgraph, self._vp_dir, warn, files=self._vp_files)
        self._vp_warned = warned
        self._vp_export_s = time.monotonic() - t0
        if STATS:
            f = self._vp_files
            print(f"Parhelion viewport: export {self._vp_export_s * 1000:.0f} ms "
                  f"({f.written} meshes written, {f.reused} kept)", flush=True)
        return path

    def view_update(self, context, depsgraph):
        scene = depsgraph.scene
        samples = scene.cycles.preview_samples or 1 << 20
        try:
            if self._vp is None:
                device = getattr(getattr(scene, "parhelion", None), "device", "METAL").lower()
                self._vp_dir = Path(tempfile.mkdtemp(prefix="parhelion_view_"))
                self._vp_files = export.MeshFiles(self._vp_dir)
                path = self._vp_export(depsgraph)
                self._vp = ViewportSession(binary_path(), device=device,
                                           log_path=str(self._vp_dir / "server.log"))
                self._vp.post(load=self._vp_args(path), samples=samples)
                return
            kinds = (bpy.types.Material, bpy.types.World, bpy.types.Light, bpy.types.NodeTree,
                     bpy.types.Image, bpy.types.Texture, bpy.types.Mesh, bpy.types.Collection)
            updates = list(depsgraph.updates)
            if not any(u.is_updated_geometry or u.is_updated_transform or u.is_updated_shading
                       or isinstance(u.id, kinds) for u in updates):
                self._vp.post(samples=samples)
                return
            self._vp_files.forget(updates)
            path = self._vp_export(depsgraph)
            self._vp.post(edit=self._vp_args(path), samples=samples)
        except Exception as e:  # noqa: BLE001 - shown in the viewport's stats
            self.update_stats("", f"Parhelion: {e}")
            print("Parhelion: viewport:", e, flush=True)

    def view_draw(self, context, depsgraph):
        import gpu
        from gpu_extras.presets import draw_texture_2d
        vp = self._vp
        if vp is None:
            return
        region, rv3d = context.region, context.region_data
        cam = view_camera(rv3d)
        if cam is None:
            self.update_stats("", "Parhelion: orthographic views are not supported yet")
            return
        # Render Properties > Performance > Pixel Size, as Cycles: Automatic follows the UI
        # scale, so a Retina view renders at half resolution in each axis.
        ps = depsgraph.scene.render.preview_pixel_size
        ps = max(1, int(round(context.preferences.system.pixel_size))) if ps == "AUTO" else int(ps)
        size = (max(1, region.width // ps), max(1, region.height // ps))
        vp.post(camera=cam, size=size)
        t0 = time.perf_counter()
        res = vp.film.read(self._vp_gen)
        uploaded = False
        if res is not None:
            hdr, a = res
            if (hdr["width"], hdr["height"]) == size:
                n = hdr["width"] * hdr["height"] * 4
                buf = gpu.types.Buffer("FLOAT", n, np.ascontiguousarray(a[::-1]).reshape(-1))
                self._vp_tex = gpu.types.GPUTexture(size, format="RGBA16F", data=buf)
                self._vp_gen = hdr["generation"]
                uploaded = True
        if STATS:
            self._vp_stat(time.perf_counter() - t0, uploaded, size)
        if self._vp_tex is not None:
            gpu.state.blend_set("ALPHA_PREMULT")
            self.bind_display_space_shader(depsgraph.scene)
            draw_texture_2d(self._vp_tex, (0, 0), region.width, region.height)
            self.unbind_display_space_shader()
            gpu.state.blend_set("NONE")
        if vp.error:
            self.update_stats("", f"Parhelion: {vp.error}")
        else:
            self.update_stats("", f"Parhelion: {vp.stats}")
        if not vp.idle():
            self.tag_redraw()

    def _warn(self, msg):
        print("Parhelion: warning:", msg, flush=True)
        self.report({"WARNING"}, msg)

    def render(self, depsgraph):
        if self.is_preview:
            return
        scene = depsgraph.scene
        view_layer = depsgraph.view_layer
        r = scene.render
        w = int(r.resolution_x * r.resolution_percentage / 100)
        h = int(r.resolution_y * r.resolution_percentage / 100)
        if r.use_border:
            self._warn("render region is not supported; the whole frame is rendered")
        t0 = time.monotonic()
        try:
            self.update_stats("", "Parhelion: exporting the scene")
            manifest = scene_export.export_scene(
                depsgraph, _export_dir(), self._warn,
                lambda pct, stage: self.update_stats("", f"Parhelion: {stage}"))
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, f"Parhelion: export failed: {e}")
            return
        t_export = time.monotonic() - t0
        if self.test_break():
            return

        want = _wanted_passes(view_layer)
        args = ["--manifest", str(manifest)]
        passes = [p for p in ("depth", "normal", "position") if p.capitalize() in want]
        if "Denoising Normal" in want:
            passes.append("denoise")
        if passes:
            args += ["--passes", ",".join(passes)]
        cs = scene.cycles
        if cs.use_denoising:
            if cs.denoiser == "OPENIMAGEDENOISE":
                args += ["--denoiser", "oidn"]
            else:
                self._warn(f"denoiser {cs.denoiser} is not supported; the image is not denoised")
        device = getattr(getattr(scene, "parhelion", None), "device", "METAL").lower()

        try:
            srv = server(device)
            self.update_stats("", "Parhelion: loading the scene")
            try:
                info = srv.load(args)
            except ServerDied:   # it died since the last render: once more with a new one
                info = srv.restart()
        except (RuntimeError, ServerError, ServerDied) as e:
            self.report({"ERROR"}, f"Parhelion: {e}")
            return
        if (info["width"], info["height"]) != (w, h):
            self.report({"ERROR"}, f"Parhelion: the export is {info['width']}x{info['height']}, Blender wants {w}x{h}")
            return

        result = self.begin_result(0, 0, w, h)
        combined = result.layers[0].passes["Combined"]

        def show(film):
            combined.rect = film[::-1].reshape(-1, 4)   # Blender's rows run bottom-up

        def on_progress(ev):
            show(srv.film())
            self.update_result(result)
            self.update_progress(ev["samples"] / max(ev["of"], 1))
            self.update_stats("", f"Parhelion: sample {ev['samples']} / {ev['of']}")
            if self.test_break() or _test_break_requested(ev):
                srv.cancel()

        try:
            # With Blender's window open, dispatches of about 100 ms: one of 16 samples over a
            # large image can take seconds, and macOS kills it while Blender's own drawing
            # waits for the GPU. Headless (-b), the CLI's 16 samples, so the image is the
            # CLI's to the bit.
            rr = srv.render(on_progress=on_progress, target_ms=None if bpy.app.background else 100)
            show(srv.film())
            if want:
                self._read_passes(srv, result, want)
        except (ServerDied, ServerError) as e:
            self.end_result(result, cancel=True)
            self.report({"ERROR"}, f"Parhelion: {e}")
            return
        self.end_result(result)
        msg = (f"Parhelion: {rr['samples']} samples in {rr['seconds']:.2f} s (export {t_export:.2f} s, "
               f"load {info['load_ms'] + info['upload_ms']:.0f} ms)")
        if rr.get("cancelled"):
            msg += ", cancelled"
        if "denoiser" in rr:
            msg += f", denoised ({rr['denoiser']}, {rr['denoise_ms']:.0f} ms)"
        print(msg, flush=True)
        self.update_stats("", msg)

    def _read_passes(self, srv, result, want):
        import OpenEXR
        path = _export_dir() / "passes.exr"
        srv.save(exr=path)
        with OpenEXR.File(str(path), separate_channels=True) as f:   # pixels: read while open
            ch = {k: np.array(v.pixels, np.float32) for k, v in f.channels().items()}
        layer = result.layers[0]
        for name, n, chans, _, prefix in _PASSES:
            if name not in want or name not in layer.passes:
                continue
            keys = [f"{prefix}.{c}" for c in chans]
            if not all(k in ch for k in keys):
                continue
            a = np.stack([ch[k] for k in keys], -1)[::-1]
            layer.passes[name].rect = a.reshape(-1, n)


def _test_break_requested(ev):
    """PARHELION_TEST_BREAK_AT=N: behave as if the user cancelled once N samples are done
    (the headless tests cannot press Esc)."""
    n = os.environ.get("PARHELION_TEST_BREAK_AT")
    return bool(n) and ev["samples"] >= int(n)
