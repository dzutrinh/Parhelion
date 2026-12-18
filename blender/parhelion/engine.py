"""The PARHELION render engine: final renders through the render
server (server.py, `parhelion --serve`).

render() exports the depsgraph Blender hands it (scene_export.py) to a directory of its own,
loads it into the server (started on first use, restarted if it died), renders with the
image updated every progress event (test_break cancels), and writes Combined and the passes
the view layer asks for (Depth, Normal, Position, Denoising Albedo and Normal) into the
render result. Settings come from Cycles; those PARHELION cannot follow are reported
as warnings.

The renderer binary: the add-on preferences' path, else $PARHELION_BINARY, else the path
tools/install_addon.sh recorded in install.json, else bin/parhelion inside the add-on
(tools/package_addon.sh puts it there; Blender's installer unzips without file modes, so its
executable bit is restored here).
"""

import json
import os
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

from . import export, passes, scene_export
from .server import Server, ServerDied, ServerError
from .viewport import STATS, ViewportSession, view_camera, view_render_border, viewport_adaptive, viewport_denoise

_server = None
_server_key = None


def installed_path():
    """The renderer path tools/install_addon.sh found, or ""."""
    try:
        return json.loads(Path(__file__).with_name("install.json").read_text()).get("renderer", "")
    except (OSError, ValueError, AttributeError):
        return ""


def binary_path():
    prefs = bpy.context.preferences.addons.get(__package__)
    p = getattr(prefs.preferences, "binary_path", "") if prefs else ""
    bundled = Path(__file__).with_name("bin") / "parhelion"
    if bundled.is_file() and not os.access(bundled, os.X_OK):
        try:
            bundled.chmod(bundled.stat().st_mode | 0o755)
        except OSError:
            pass
    for cand in (bpy.path.abspath(p) if p else "", os.environ.get("PARHELION_BINARY", ""),
                 installed_path(), str(bundled)):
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


def _crypto_names(depsgraph, view_layer):
    """(Cryptomatte type, names) for the view layer's Cryptomatte passes: the names Cycles
    lists in each manifest (scene/object.cpp, scene/shader.cpp)."""
    types = passes.crypto_types(view_layer)
    if not types:
        return []
    objects, assets, materials = set(), set(), set()
    for inst in depsgraph.object_instances:
        ob = inst.object
        objects.add(ob.name)
        assets.add(passes.asset_name(ob))
        for m in export.object_materials(ob, view_layer):
            if m is not None:
                materials.add(m.name)
    names = {"object": objects, "material": materials, "asset": assets}
    return [(t, names[t]) for t in types]


class ParhelionRenderEngine(bpy.types.RenderEngine):
    bl_idname = "PARHELION"
    bl_label = "Parhelion"
    bl_use_preview = False            # Blender draws material previews itself
    bl_use_postprocess = True
    bl_use_shading_nodes_custom = False
    bl_use_eevee_viewport = True      # Material Preview stays EEVEE, as for Cycles
    bl_use_spherical_stereo = True    # stereo per ray (export.camera_record), as Cycles

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        for name, n, chans, kind, _ in _PASSES:
            if name in _wanted_passes(renderlayer):
                self.register_pass(scene, renderlayer, name, n, chans, kind)
        for name, chans, kind in passes.pass_list(renderlayer):   # Cycles' list_render_passes
            self.register_pass(scene, renderlayer, name, len(chans), chans.upper(), kind)

    # -- viewport -------------------------------------------
    _vp = None
    _vp_files = None
    _vp_dir = None
    _vp_disp = None   # display.GpuDisplay
    _vp_gen = None
    _vp_warned = None
    _vp_dicing_key = None
    _vp_shading_key = None
    _vp_hidden = frozenset()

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

    @staticmethod
    def _dicing_settings(scene):
        """The settings whose change dices again (Cycles' sync_data: preview dicing rate, Max
        Subdivisions; here also the Dicing Camera and Offscreen Dicing Scale)."""
        c = scene.cycles
        cam = getattr(c, "dicing_camera", None)
        return (c.preview_dicing_rate, c.max_subdivisions, cam.name if cam else "", c.offscreen_dicing_scale)

    @staticmethod
    def _hidden_in_view(context, scene):
        """The scene's objects the 3D view does not show (local view, hidden in the viewport):
        a change exports again, as Cycles syncs the objects again."""
        space = getattr(context, "space_data", None)
        if space is None or getattr(space, "type", "") != "VIEW_3D":
            return frozenset()
        return frozenset(o.name for o in scene.objects if not o.visible_in_viewport_get(space))

    @staticmethod
    def _shading_settings(context):
        """The 3D view's Rendered shading settings Cycles' viewport reads
        (BlenderViewportParameters::shader_modified): a change exports again."""
        sh = getattr(getattr(context, "space_data", None), "shading", None)
        if sh is None or sh.type != "RENDERED":
            return None
        if sh.use_scene_world_render:
            return (True, sh.use_scene_lights_render)
        return (False, sh.use_scene_lights_render, sh.selected_studio_light.path, sh.studiolight_rotate_z,
                sh.studiolight_intensity, sh.studiolight_background_alpha)

    def _vp_export(self, depsgraph, context=None):
        """The viewport's export. Adaptive subdivision dices for the view (Cycles' sync_view sets
        the dicing camera from the 3D view, at the region's full size, on every draw): the view
        at this export, as Cycles dices again only when geometry is synced again, not while the
        view moves."""
        t0 = time.monotonic()
        dicing = None
        region = getattr(context, "region", None)
        rv3d = getattr(context, "region_data", None)
        if region is not None and rv3d is not None:
            dicing = export.view_dicing_record(depsgraph, rv3d, (region.width, region.height))
        self._vp_dicing_key = self._dicing_settings(depsgraph.scene)
        warned = set()

        def warn(msg):
            if msg not in (self._vp_warned or set()):
                print("Parhelion: viewport:", msg, flush=True)
            warned.add(msg)

        space = getattr(context, "space_data", None)
        shading = getattr(space, "shading", None)
        rp = getattr(getattr(shading, "cycles", None), "render_pass", "COMBINED")
        if rp != "COMBINED":
            warn(f"the viewport's Render Pass {rp} is not supported; Combined is shown")
        self._vp_shading_key = self._shading_settings(context)
        self._vp_hidden = self._hidden_in_view(context, depsgraph.scene)
        path = scene_export.export_scene(depsgraph, self._vp_dir, warn, files=self._vp_files, dicing=dicing,
                                         shading=shading, space=space if shading is not None else None)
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
            dn = viewport_denoise(scene, lambda m: print("Parhelion: viewport:", m, flush=True))
            if self._vp is None:
                device = getattr(getattr(scene, "parhelion", None), "device", "METAL").lower()
                self._vp_dir = Path(tempfile.mkdtemp(prefix="parhelion_view_"))
                self._vp_files = export.MeshFiles(self._vp_dir)
                path = self._vp_export(depsgraph, context)
                self._vp = ViewportSession(binary_path(), device=device,
                                           log_path=str(self._vp_dir / "server.log"), display=True)
                self._vp.post(load=self._vp_args(path), samples=samples, denoise=dn, adaptive=viewport_adaptive(scene))
                return
            kinds = (bpy.types.Material, bpy.types.World, bpy.types.Light, bpy.types.NodeTree,
                     bpy.types.Image, bpy.types.Texture, bpy.types.Mesh, bpy.types.Collection)
            updates = list(depsgraph.updates)
            dicing_changed = (self._vp_dicing_key != self._dicing_settings(scene)
                              or self._vp_shading_key != self._shading_settings(context)
                              or self._vp_hidden != self._hidden_in_view(context, scene))
            if not dicing_changed and not any(u.is_updated_geometry or u.is_updated_transform or u.is_updated_shading
                                              or isinstance(u.id, kinds) for u in updates):
                self._vp.post(samples=samples, denoise=dn, adaptive=viewport_adaptive(scene))
                return
            self._vp_files.forget(updates)
            path = self._vp_export(depsgraph, context)
            self._vp.post(edit=self._vp_args(path), samples=samples, denoise=dn, adaptive=viewport_adaptive(scene))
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
        if getattr(self, "_vp_shading_key", None) != self._shading_settings(context):
            self.tag_update()   # Scene World/Lights or the studio light changed: export again
        cam = view_camera(rv3d, depsgraph)
        # Render Properties > Performance > Pixel Size, as Cycles (blender/sync.cpp): Automatic
        # is 2 above a UI scale of 1.5 (Retina), so it renders at half resolution in each axis.
        ps = depsgraph.scene.render.preview_pixel_size
        ps = (2 if context.preferences.system.pixel_size > 1.5 else 1) if ps == "AUTO" else int(ps)
        size = (max(1, region.width // ps), max(1, region.height // ps))
        vp.pixel_size = ps
        border = view_render_border(context, depsgraph, size)
        vp.post(camera=cam, size=size, region=border, paused=depsgraph.scene.cycles.preview_pause)
        bx, by, bw, bh = border or (0, 0) + size
        t0 = time.perf_counter()
        if self._vp_disp is None:
            from .display import GpuDisplay
            self._vp_disp = GpuDisplay()
        disp = self._vp_disp

        def upload(hdr, pixels):
            # Any size: navigation frames are smaller (Cycles' resolution divider) and are
            # drawn stretched over the view.
            fw, fh = hdr["width"], hdr["height"]
            if abs(fw * bh - fh * bw) > max(fw, fh, bw, bh):   # not the region's aspect
                return False
            disp.update(fw, fh, pixels)
            return True

        hdr = vp.display.read(self._vp_gen, upload)
        uploaded = hdr is not None
        if uploaded:
            self._vp_gen = hdr["generation"]
        if STATS:
            self._vp_stat(time.perf_counter() - t0, uploaded, size)
        tex = disp.texture
        if tex is not None:
            gpu.state.blend_set("ALPHA_PREMULT")
            self.bind_display_space_shader(depsgraph.scene)
            if border:   # the render region only, as Cycles' display (the rest: Blender's background)
                draw_texture_2d(tex, (bx * ps, by * ps), bw * ps, bh * ps)
            else:
                draw_texture_2d(tex, (0, 0), region.width, region.height)
            self.unbind_display_space_shader()
            gpu.state.blend_set("NONE")
        if vp.error:
            self.update_stats("", f"Parhelion: {vp.error}")
        else:
            self.update_stats("", f"Parhelion: {vp.stats}{vp.notice}")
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
        # Blender's result is only the render region (pixels as Cycles' get_buffer_params,
        # blender/camera.cpp); the server renders only those pixels ("update" region).
        self._region = None
        if r.use_border:
            c = lambda v: min(max(v, 0.0), 1.0)
            x0, y0 = int(c(r.border_min_x) * w), int(c(r.border_min_y) * h)
            rw = max(int(c(r.border_max_x) * w) - x0, 1)
            rh = max(int(c(r.border_max_y) * h) - y0, 1)
            if (x0, y0, rw, rh) != (0, 0, w, h):
                self._region = (x0, y0, rw, rh)
        t0 = time.monotonic()
        try:
            self.update_stats("", "Parhelion: exporting the scene")
            manifest = scene_export.export_scene(
                depsgraph, _export_dir(), self._warn,
                lambda pct, stage: self.update_stats("", f"Parhelion: {stage}"), engine=self)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, f"Parhelion: export failed: {e}")
            return
        t_export = time.monotonic() - t0
        if self.test_break():
            return

        self._pass_chans = {name: chans for name, chans, _ in passes.pass_list(view_layer)}
        want = _wanted_passes(view_layer) + list(self._pass_chans)
        self._crypto = [(t, sorted(names)) for t, names in _crypto_names(depsgraph, view_layer)]
        args = ["--manifest", str(manifest)]
        # Stereo and multi-view: one image per view, the first loaded with the scene, the
        # others by sending the server that view's camera.
        mf = json.loads(Path(manifest).read_text())
        cam_rec = mf["blend_data"].get("camera") or {}
        seed = int(mf.get("seed", 0))
        views = list((cam_rec.get("views") or {}).items())
        if views:
            args += ["--camera-view", views[0][0]]
        fixed = [p for p in ("depth", "normal", "position") if p.capitalize() in want]
        if "Denoising Normal" in want:
            fixed.append("denoise")
        if fixed:
            args += ["--passes", ",".join(fixed)]
        cs = scene.cycles
        self._time_limit = cs.time_limit   # Cycles: final renders only
        if cs.use_denoising and getattr(view_layer.cycles, "use_denoising", True):
            args += self._denoise_args(cs)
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
        for note in info.get("warnings", []):   # materials it could not compile
            self._warn(note)
        if (info["width"], info["height"]) != (w, h):
            self.report({"ERROR"}, f"Parhelion: the export is {info['width']}x{info['height']}, Blender wants {w}x{h}")
            return
        if self._region:   # rows from the top for the server
            x0, y0, rw, rh = self._region
            srv.request({"cmd": "update", "region": [x0, h - y0 - rh, rw, rh]})

        for i, (view, view_rec) in enumerate(views or [("", None)]):
            if i > 0:   # each view its own noise, as Cycles (blender/session.cpp)
                seed = scene_export.view_seed(seed, i)
                srv.update(camera=view_rec, seed=seed)
            rr = self._render_view(srv, w, h, view, want, (i, len(views or [0])))
            if rr is None:
                return
            if rr.get("cancelled"):
                break
        msg = (f"Parhelion: {rr['samples']} samples in {rr['seconds']:.2f} s (export {t_export:.2f} s, "
               f"load {info['load_ms'] + info['upload_ms']:.0f} ms)")
        if rr.get("cancelled"):
            msg += ", cancelled"
        elif rr.get("time_limited"):
            msg += f", time limit ({self._time_limit:g} s)"
        if "denoiser" in rr:
            msg += f", denoised ({rr['denoiser']}, {rr['denoise_ms']:.0f} ms)"
        print(msg, flush=True)
        self.update_stats("", msg)

    def _denoise_args(self, cs):
        """The server's denoiser arguments for the scene's render denoiser settings (Cycles'
        Quality, Prefilter and Passes, blender/sync.cpp get_denoise_params)."""
        if cs.denoiser == "OPENIMAGEDENOISE":
            return ["--denoiser", "oidn", "--denoise-quality", cs.denoising_quality.lower(),
                    "--denoise-prefilter", cs.denoising_prefilter.lower(),
                    "--denoise-guides", cs.denoising_input_passes.lower()]
        self._warn(f"denoiser {cs.denoiser} is not supported; the image is not denoised")
        return []

    def bake(self, depsgraph, obj, pass_type, pass_filter, width, height):
        """Cycles' bake (blender/session.cpp BlenderSession::bake): Blender gives each texel of the
        images (or each vertex colour) as a triangle of `obj` and barycentrics in the render
        result's BakePrimitive, BakeDifferential and BakeSeed passes; the server starts a path there
        for each one (--bake, kernel bake_start) and its image is the bake's Combined."""
        import OpenEXR
        scene = depsgraph.scene
        # A layer name: Blender 5.3 crashes in begin_result without one while baking.
        result = self.begin_result(0, 0, width, height, layer="bake")
        try:
            passes_ = result.layers[0].passes
            n = width * height
            texels = np.zeros((n, 8), np.float32)
            buf = np.empty(n * 3, np.float32)
            passes_["BakePrimitive"].rect.foreach_get(buf)
            texels[:, 0:3] = buf.reshape(n, 3)
            buf = np.empty(n * 4, np.float32)
            passes_["BakeDifferential"].rect.foreach_get(buf)
            texels[:, 4:8] = buf.reshape(n, 4)
            seed = passes_.get("BakeSeed")
            if seed is not None:   # vertex colours: each texel's own random numbers
                buf = np.empty(n * seed.channels, np.float32)
                seed.rect.foreach_get(buf)
                texels[:, 3] = buf.reshape(n, seed.channels)[:, 0]
            if not (texels[:, 2].view(np.int32) >= 0).any():
                self.end_result(result)
                return

            self.update_stats("", "Parhelion: exporting the scene")
            export.BAKING = True
            try:
                manifest = scene_export.export_scene(
                    depsgraph, _export_dir(), self._warn,
                    lambda pct, stage: self.update_stats("", f"Parhelion: {stage}"), engine=self)
            finally:
                export.BAKING = False
            path = _export_dir() / "bake_texels.bin"
            texels.tofile(path)
            args = ["--manifest", str(manifest), "--bake", str(path), "--bake-type", pass_type,
                    "--bake-filter", str(pass_filter & 0xFFFFFFFF), "--bake-object", obj.name,
                    "--bake-size", str(width), str(height)]
            if scene.render.bake.view_from == "ACTIVE_CAMERA":
                args.append("--bake-camera")
            if seed is not None:
                args.append("--bake-seed")
            cs = scene.cycles
            # Cycles denoises a bake whose pass supports it (BlenderSession::bake_pass: of the
            # bakeable passes only Combined), with the render's denoiser settings and the
            # baked surfaces' albedo and normal as guides, over the bake image.
            vl = depsgraph.view_layer
            if (cs.use_denoising and pass_type == "COMBINED"
                    and getattr(getattr(vl, "cycles", None), "use_denoising", True)):
                args += self._denoise_args(cs)
            device = getattr(getattr(scene, "parhelion", None), "device", "METAL").lower()
            if device != "metal":
                self.report({"ERROR"}, "Parhelion: baking needs the Metal device")
                self.end_result(result, cancel=True)
                return
            srv = server(device)
            self.update_stats("", "Parhelion: loading the scene")
            try:
                info = srv.load(args)
            except ServerDied:
                info = srv.restart()
                info = srv.load(args)
            for note in info.get("warnings", []):
                self._warn(note)

            def on_progress(ev):
                self.update_progress(ev["samples"] / max(ev["of"], 1))
                self.update_stats("", f"Parhelion: baking, sample {ev['samples']} / {ev['of']}")
                if self.test_break():
                    srv.cancel()

            rr = srv.render(on_progress=on_progress, target_ms=None if bpy.app.background else 100,
                            batch_updates=True)
            out = _export_dir() / "bake.exr"
            srv.save(exr=out)
            with OpenEXR.File(str(out), separate_channels=True) as f:
                ch = {k: np.array(v.pixels, np.float32).reshape(-1) for k, v in f.channels().items()}
            rgba = np.stack([ch["R"], ch["G"], ch["B"], ch["A"]], -1)
            _set_rect(passes_["Combined"], rgba)
            print(f"Parhelion: baked {pass_type} for {obj.name}, {rr['samples']} samples in {rr['seconds']:.2f} s",
                  flush=True)
        except (RuntimeError, ServerError, ServerDied) as e:
            self.report({"ERROR"}, f"Parhelion: {e}")
            self.end_result(result, cancel=True)
            return
        self.end_result(result)

    def _render_view(self, srv, w, h, view, want, nth):
        """Renders the server's scene into the render result's view `view` ("" without
        multi-view); returns the render reply, None on failure or cancel. nth: (index, count)."""
        rw, rh = self._region[2:] if self._region else (w, h)
        result = self.begin_result(0, 0, rw, rh, view=view)
        combined = result.layers[0].passes["Combined"]
        label = f" ({view})" if view else ""

        def show(film):
            _set_rect(combined, film[::-1])   # Blender's rows run bottom-up

        def on_progress(ev):
            show(srv.film())
            self.update_result(result)
            self.update_progress((nth[0] + ev["samples"] / max(ev["of"], 1)) / nth[1])
            self.update_stats("", f"Parhelion: sample {ev['samples']} / {ev['of']}{label}")
            if self.test_break() or _test_break_requested(ev):
                srv.cancel()

        try:
            # With Blender's window open, dispatches of about 100 ms: one of 16 samples over a
            # large image can take seconds, and macOS kills it while Blender's own drawing
            # waits for the GPU. Headless (-b), the CLI's 16 samples, so the image is the
            # CLI's to the bit.
            rr = srv.render(on_progress=on_progress, target_ms=None if bpy.app.background else 100,
                            batch_updates=True, time_limit=self._time_limit)
            show(srv.film())
            if want:
                self._read_passes(srv, result, want)
            for t, names in getattr(self, "_crypto", ()):
                # Cycles' Cryptomatte metadata (blender/session.cpp add_cryptomatte_layer)
                layer = f"{result.layers[0].name}.Crypto{t.capitalize()}"
                prefix = f"cryptomatte/{passes.murmur3(layer.encode('utf-8')):08x}"[:len('cryptomatte/') + 7] + "/"
                result.stamp_data_add_field(prefix + "name", layer)
                result.stamp_data_add_field(prefix + "hash", "MurmurHash3_32")
                result.stamp_data_add_field(prefix + "conversion", "uint32_to_float32")
                result.stamp_data_add_field(prefix + "manifest", passes.manifest_json(names))
        except (ServerDied, ServerError) as e:
            self.end_result(result, cancel=True)
            self.report({"ERROR"}, f"Parhelion: {e}")
            return None
        self.end_result(result)
        return rr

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
            _set_rect(layer.passes[name], np.stack([ch[k] for k in keys], -1)[::-1])
        for name in want:   # the extended passes (passes.py): every channel of the pass's layer
            rp = layer.passes.get(name)
            if rp is None or any(name == p[0] for p in _PASSES):
                continue
            order = self._pass_chans.get(name, "").upper()
            keys = sorted((k for k in ch if k.rsplit(".", 1)[0] == name),
                          key=lambda k: order.find(k.rsplit(".", 1)[1].upper()))
            if len(keys) != rp.channels:
                continue
            _set_rect(rp, np.stack([ch[k] for k in keys], -1)[::-1])



def _set_rect(render_pass, a):
    """Fills a render pass from an array of its size. foreach_set copies the buffer at once;
    `rect = a` converts it value by value (1.8 s for 1080x1920 RGBA, so the render fell
    behind its progress events and closing its window waited minutes)."""
    render_pass.rect.foreach_set(np.ascontiguousarray(a, dtype=np.float32).reshape(-1))


def _test_break_requested(ev):
    """PARHELION_TEST_BREAK_AT=N: behave as if the user cancelled once N samples are done
    (the headless tests cannot press Esc)."""
    n = os.environ.get("PARHELION_TEST_BREAK_AT")
    return bool(n) and ev["samples"] >= int(n)
