"""The viewport (docs/PLAN.md 3.14 step 4): a render session per 3D view in Rendered shading.

ViewportSession owns a server of its own (a final render can run beside it) and a worker
thread that renders whatever the main thread asked for last:

- the scene: "load" for the first export, "edit" after an edit (scene_export.py with an
  export.MeshFiles, so unchanged meshes are neither written nor read again, nor their
  acceleration structures rebuilt);
- the camera and film size, from view_draw (the 3D view's matrices), sent as "update".

The main thread never waits for the server: post() records the newest state and cancels the
render in flight, and the worker applies it and starts the next render. view_draw shows the
newest film (the server's shared-memory file, mapped here by FilmView).

No bpy here, so tools/viewport_test.py drives a session without a 3D view.
"""

import mmap
import os
import struct
import threading
import time

from .server import HEADER, HEADER_SIZE, Server, ServerDied, ServerError

# PARHELION_VIEWPORT_STATS=1: timings on stdout (the owner's GUI check, docs/PLAN.md 3.14 step 4).
STATS = os.environ.get("PARHELION_VIEWPORT_STATS") == "1"


class FilmView:
    """Read-only mapping of a server's film file (which grows but never shrinks)."""

    def __init__(self, path):
        self.path = path
        self.map = None
        self.size = 0

    def close(self):
        if self.map is not None:
            self.map.close()
        self.map = None

    def read(self, last_generation=None):
        """(header dict, (h, w, 4) float32 array, top row first), or None when there is no
        film yet or it is still at last_generation."""
        import numpy as np
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return None
        if size < HEADER_SIZE:
            return None
        if self.map is None or size != self.size:
            self.close()
            with open(self.path, "rb") as f:
                self.map = mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ)
            self.size = size
        magic, version, w, h, ch, samples, target, gen = HEADER.unpack_from(self.map, 0)
        if magic != b"PHXFILM\0" or not w or not h or HEADER_SIZE + w * h * 16 > self.size:
            return None
        if gen == last_generation:
            return None
        a = np.frombuffer(self.map, np.float32, w * h * 4, HEADER_SIZE).copy().reshape(h, w, 4)
        return {"width": w, "height": h, "samples": samples, "target": target, "generation": gen}, a


DISPLAY_PAGE = 16384                                 # app/serve.cpp Display::kPage
DISPLAY_HEADER = struct.Struct("<8s8I")              # magic, version, width, height, samples, target, generation, slot, slot_bytes


class DisplayView:
    """Read-only mapping of a server's display buffer (app/serve.cpp Display): half4 frames,
    rows bottom first, in two slots that frames alternate between."""

    def __init__(self, path):
        self.path = path
        self.map = None
        self.size = 0

    def close(self):
        if self.map is not None:
            self.map.close()
        self.map = None

    def _header(self):
        magic, version, w, h, samples, target, gen, slot, slot_bytes = DISPLAY_HEADER.unpack_from(self.map, 0)
        return magic, {"width": w, "height": h, "samples": samples, "target": target, "generation": gen,
                       "slot": slot, "slot_bytes": slot_bytes}

    def read(self, last_generation=None, consume=None):
        """The newest frame's header, after consume(header, pixels) took its pixels (a
        memoryview of the slot, valid only during the call; it returns False to refuse the
        frame); None when there is no new frame, or the server overwrote it meanwhile."""
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return None
        if size < DISPLAY_PAGE:
            return None
        if self.map is None or size != self.size:
            self.close()
            with open(self.path, "rb") as f:
                self.map = mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ)
            self.size = size
        magic, hdr = self._header()
        g = hdr["generation"]
        if magic != b"PHXDISP\0" or not hdr["width"] or not hdr["height"] or g == last_generation:
            return None
        off = DISPLAY_PAGE + hdr["slot"] * hdr["slot_bytes"]
        n = hdr["width"] * hdr["height"] * 8
        if self._header()[1]["generation"] != g or n > hdr["slot_bytes"] or off + hdr["slot_bytes"] > self.size:
            return None   # being published: the next draw takes it
        mv = memoryview(self.map)[off:off + hdr["slot_bytes"]]
        try:
            ok = consume(hdr, mv) if consume is not None else True
        finally:
            mv.release()
        # The slot is written again only after the next frame is published.
        if self._header()[1]["generation"] > g + 1 or ok is False:
            return None
        return hdr

    def array(self, last_generation=None):
        """(header, (h, w, 4) float32 array, top row first), or None (tests)."""
        import numpy as np
        got = []

        def take(hdr, px):
            w, h = hdr["width"], hdr["height"]
            got.append(np.frombuffer(px, np.float16, w * h * 4).reshape(h, w, 4)[::-1].astype(np.float32))

        hdr = self.read(last_generation, take)
        return (hdr, got[0]) if hdr is not None else None


class ViewportSession:
    """One viewport's renders through its own server (exe, device; log_path: its log)."""

    def __init__(self, exe, device="metal", log_path=None, progress_ms=33, target_ms=20.0, display=False):
        """display: frames as half floats in the server's display buffer (self.display, a
        DisplayView), as Cycles' display driver, instead of the float film (self.film)."""
        self.server = Server(exe, device=device, log_path=log_path)
        self.film = FilmView(self.server.path + ".film")
        self.display = DisplayView(self.server.path + ".display") if display else None
        self.progress_ms = progress_ms
        self.target_ms = target_ms
        self.pixel_size = 1     # window pixels per film pixel (Pixel Size), set by view_draw
        self.gpu_retries = 0
        self.cv = threading.Condition()
        self.want = {}          # the newest state asked for (under cv)
        self.have = {}          # what the server has (worker only)
        self.rendering = False  # a render request is in flight (under cv)
        self.busy = False       # the worker is applying a state (under cv)
        self.error = None
        self.stats = ""
        self.last_reply = None  # the last load or edit reply
        self.notice = ""        # materials the renderer could not compile, for the stats line
        self._noted = set()
        self.timings = []       # (what changed, seconds from post() to its first frame)
        self.on_frame = None    # called from the worker when the film changes or work ends
        self.stop = False
        self.worker = threading.Thread(target=self._run, name="parhelion-viewport", daemon=True)
        self.worker.start()

    # -- main thread -------------------------------------------------------------------
    def post(self, **state):
        """Asks for a state: load=args or edit=args (the scene options; each is a request),
        paused=True/False (Cycles' viewport Pause), camera=view_camera(...) (a dict), size=(w, h), region=(x, y, w, h) (film pixels, rows from
        the bottom; None: all of it), samples=n, denoise=viewport_denoise(...) (None: off). Cancels the render in flight if
        anything changed."""
        with self.cv:
            changed = False
            for k, v in state.items():
                if k == "load" or (k == "edit" and "load" in self.want):  # a load not yet done
                    self.want.pop("edit", None)
                    self.want["load"] = list(v)
                    changed = True
                elif k == "edit":
                    self.want["edit"] = list(v)
                    changed = True
                elif self.want.get(k) != v:
                    self.want[k] = v
                    changed = True
            if not changed:
                return
            self.want.setdefault("posted", time.monotonic())
            if self.rendering and (set(state) != {"paused"} or self.want.get("paused")):
                self.server.cancel()   # sent under cv, so never before the render request
            self.cv.notify()

    def idle(self):
        """True when the last state asked for is rendered to its end (tests)."""
        with self.cv:
            return not self.busy and not self._pending()

    def wait_idle(self, timeout=60.0):
        t = time.monotonic() + timeout
        while time.monotonic() < t:
            if self.error:
                raise RuntimeError(self.error)
            if self.idle():
                return True
            time.sleep(0.005)
        return False

    def close(self):
        with self.cv:
            self.stop = True
            if self.rendering:
                try:
                    self.server.cancel()
                except (ServerDied, OSError):
                    pass
            self.cv.notify()
        self.worker.join(timeout=10)
        self.film.close()
        if self.display is not None:
            self.display.close()
        self.server.close()

    # -- worker ------------------------------------------------------------------------
    def _pending(self):
        w, h = self.want, self.have
        if "load" in w or "edit" in w:
            return True
        if "args" not in h or w.get("paused"):   # Cycles' Pause: nothing renders, the image stays
            return False
        # region and denoise may change to None (off)
        return any(w.get(k) is not None and w.get(k) != h.get(k) for k in ("camera", "size", "samples")) \
            or any(k in w and w[k] != h.get(k) for k in ("region", "denoise", "adaptive")) or not h.get("done")

    def _run(self):
        while True:
            with self.cv:
                while not self.stop and not self._pending():
                    self.cv.wait()
                if self.stop:
                    return
                want = dict(self.want)
                for k in ("load", "edit", "posted"):
                    self.want.pop(k, None)
                self.busy = True
            try:
                self._apply(want)
            except (ServerError, ServerDied, OSError) as e:
                self.error = str(e)
                if isinstance(e, ServerDied):
                    with self.cv:
                        self.busy = False
                    if self.on_frame:
                        self.on_frame()
                    return
                self.have["done"] = True   # don't retry the failed state until a new post
            finally:
                with self.cv:
                    self.busy = False
            if self.on_frame:
                self.on_frame()

    def _apply(self, want):
        h = self.have
        what = []
        if "load" in want or "edit" in want:
            kind = "load" if "load" in want or "args" not in h else "edit"
            args = want.get("load") or want.get("edit")
            self.last_reply = self.server.request({"cmd": kind, "args": args})
            notes = self.last_reply.get("warnings", [])
            for n in notes:
                if n not in self._noted:
                    print("Parhelion: viewport:", n, flush=True)
            self._noted = set(notes)
            self.notice = (f", {len(notes)} material(s) in viewport colours (see the console)"
                           if notes else "")
            for k in list(h):
                if k not in ("camera", "size", "region") or kind == "load":
                    del h[k]
            h["args"] = args
            what.append(kind)
        if "args" not in h:
            return
        upd = {}
        if want.get("camera") is not None and want["camera"] != h.get("camera"):
            upd["camera"] = camera_message(want["camera"])
            what.append("camera")
        if want.get("size") is not None and want["size"] != h.get("size"):
            upd["width"], upd["height"] = int(want["size"][0]), int(want["size"][1])
            what.append("size")
        if want.get("region") != h.get("region") or ("size" in what and want.get("region")):
            r, fh = want.get("region"), int((want.get("size") or (0, 0))[1])
            upd["region"] = [int(r[0]), fh - int(r[1]) - int(r[3]), int(r[2]), int(r[3])] if r else None
            what.append("region")
        if upd:
            self.server.request(dict(upd, cmd="update"))
            h["camera"], h["size"], h["region"] = want.get("camera"), want.get("size"), want.get("region")
        if want.get("paused"):   # applied (the next render waits for the pause to end)
            h["done"] = False
            return
        elif h.get("done") and want.get("samples") == h.get("samples") and \
                want.get("denoise") == h.get("denoise") and want.get("adaptive") == h.get("adaptive") \
                and not what:
            return
        h["samples"] = want.get("samples")
        h["denoise"] = want.get("denoise")
        h["adaptive"] = want.get("adaptive")
        h["done"] = False

        t0 = want.get("posted")
        # About 20 ms per command buffer: Blender draws on the same GPU, and macOS kills a
        # long one while another app waits ("GPU Hang Error").
        # interactive: Cycles' viewport scheduler (app/serve.cpp): a reduced-resolution frame
        # first, then batches of samples sized for the display's update interval.
        msg = {"cmd": "render", "progress_ms": self.progress_ms, "target_ms": self.target_ms,
               "interactive": True, "pixel_size": int(self.pixel_size)}
        if self.display is not None:
            msg["display"] = True
        if h["samples"]:
            msg["samples"] = int(h["samples"])
        if h["denoise"]:
            msg["denoise"] = h["denoise"]
        if "adaptive" in want:   # None: off
            msg["adaptive"] = h["adaptive"]
        with self.cv:   # a later post() cancels this request, never one not yet sent
            if self._changed_since(want):
                return
            self.server.send(msg)
            self.rendering = True
        first = True
        try:
            while True:
                m = self.server.read()
                if "event" in m:
                    if first and t0 is not None and what:
                        self.timings.append(("+".join(what), time.monotonic() - t0))
                        if STATS:
                            print(f"Parhelion viewport: {'+'.join(what)} -> first frame "
                                  f"{(time.monotonic() - t0) * 1000:.0f} ms", flush=True)
                    first = False
                    self.stats = f"sample {m['samples']} / {m['of']}"
                    if self.on_frame:
                        self.on_frame()
                    continue
                if not m.get("ok") and m.get("gpu_error") and self.gpu_retries < 3:
                    # The server cleared the samples; render this state again.
                    self.gpu_retries += 1
                    print("Parhelion viewport:", m.get("error"), "- rendering again", flush=True)
                    return
                if not m.get("ok"):
                    raise ServerError(m.get("error", "error"))
                break
        finally:
            with self.cv:
                self.rendering = False
        self.gpu_retries = 0
        if not m.get("cancelled"):
            h["done"] = True
            self.stats = f"{m['samples']} samples, {m['seconds']:.2f} s"

    def _changed_since(self, want):
        w = self.want
        return "load" in w or "edit" in w or \
            any(w.get(k) != want.get(k) for k in ("camera", "size", "region", "samples", "denoise", "adaptive"))


def view_camera(region_data, depsgraph=None):
    """A 3D view's camera as the app's "update" camera (app/serve.h: a camera record and the
    dof_* keys), as Cycles' viewport sees it. The inverse view matrix is the camera's
    matrix_world, as for a camera object. The window matrix (OpenGL's) holds 1 / tan(yfov / 2),
    or 2 / the view's height, the clip planes, which Cycles' viewport clips at too (an
    orthographic view's start is behind the view point), and the camera view's zoom and offset
    (off-centre terms: the image window). With `depsgraph`, the camera view of the scene camera
    has its depth of field and a panoramic camera its projection, the window then the view's part
    of the camera's frame (Cycles' pano_viewplane); other views have no depth of field."""
    import math
    m = region_data.view_matrix.inverted()
    w = region_data.window_matrix
    m22, m23 = w[2][2], w[2][3]
    rec = {"matrix": [float(m[r][c]) for r in range(4) for c in range(4)], "dof_aperture_size": 0.0}
    if region_data.is_perspective:
        rec["yfov"] = 2.0 * math.atan(1.0 / w[1][1])
        clip = (m23 / (m22 - 1.0), m23 / (m22 + 1.0))
        win = (-1.0 + w[0][2], 1.0 + w[0][2], -1.0 + w[1][2], 1.0 + w[1][2])
    else:
        rec["ortho_height"] = 2.0 / w[1][1]
        clip = ((m23 + 1.0) / m22, (m23 - 1.0) / m22)
        win = (-1.0 - w[0][3], 1.0 - w[0][3], -1.0 - w[1][3], 1.0 - w[1][3])
    rec["clip_start"], rec["clip_end"] = float(clip[0]), float(clip[1])
    if any(abs(a - b) > 1e-6 for a, b in zip(win, (-1.0, 1.0, -1.0, 1.0))):
        rec["window"] = [float(x) for x in win]
    scene = depsgraph.scene if depsgraph is not None else None
    if scene is None or region_data.view_perspective != "CAMERA" or scene.camera is None:
        return rec
    from . import export, scene_export
    cam = scene.camera.evaluated_get(depsgraph)
    rec.update(scene_export.camera_dof(cam))
    if cam.data.type == "PANO" and region_data.is_perspective:
        r = scene.render
        pano = export.panorama(cam.data, r.pixel_aspect_x * r.resolution_x, r.pixel_aspect_y * r.resolution_y)
        p = cam.calc_matrix_camera(depsgraph, x=r.resolution_x, y=r.resolution_y,
                                   scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)

        def edge(n, k):   # a view edge's place in the camera's frame, 0..1
            return float(((n + w[k][2]) / w[k][k] * p[k][k] - p[k][2] + 1.0) * 0.5)

        rec.pop("yfov")
        rec["panorama"] = pano
        rec["window"] = [edge(-1.0, 0), edge(1.0, 0), edge(-1.0, 1), edge(1.0, 1)]
        rec["clip_start"], rec["clip_end"] = cam.data.clip_start, cam.data.clip_end
    return rec


def viewport_denoise(scene, warn):
    """Render Properties > Sampling > Viewport > Denoise as the server's "denoise", None when
    off, as Cycles' get_denoise_params (blender/sync.cpp, the viewport): Automatic is
    OpenImageDenoise on a GPU."""
    cs = scene.cycles
    if not cs.use_preview_denoising:
        return None
    if cs.preview_denoiser not in ("AUTO", "OPENIMAGEDENOISE"):
        warn(f"viewport denoiser {cs.preview_denoiser} is not supported; the viewport is not denoised")
        return None
    return {"denoiser": "oidn", "quality": cs.preview_denoising_quality,
            "prefilter": cs.preview_denoising_prefilter, "guides": cs.preview_denoising_input_passes,
            "start_sample": int(cs.preview_denoising_start_sample)}


def viewport_adaptive(scene):
    """Render Properties > Sampling > Viewport > Noise Threshold as the server's "adaptive"
    (None: off), as Cycles' sync (blender/sync.cpp, !background); a threshold of 0 is Cycles'
    automatic one, max(0.001, 1 / samples) (scene/integrator.cpp)."""
    cs = scene.cycles
    if not cs.use_preview_adaptive_sampling:
        return None
    n = cs.preview_samples or 1 << 20
    return {"threshold": cs.preview_adaptive_threshold or max(0.001, 1.0 / n),
            "min_samples": int(cs.preview_adaptive_min_samples)}


def view_render_border(context, depsgraph, size):
    """The 3D view's render region in film pixels (x, y, w, h; rows from the bottom), None for
    all of it, as Blender's BKE_camera_view_render_border, which Cycles renders
    (blender/camera.cpp blender_camera_border): in the camera view the scene's Render Region
    within the camera frame, else the view's own (Ctrl B)."""
    region, rv3d, space = context.region, context.region_data, context.space_data
    scene = depsgraph.scene
    if rv3d.view_perspective == "CAMERA" and scene.camera is not None:
        r = scene.render
        if not r.use_border:
            return None
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        cam = scene.camera.evaluated_get(depsgraph)
        pts = [location_3d_to_region_2d(region, rv3d, cam.matrix_world @ v)
               for v in cam.data.view_frame(scene=scene)]
        if any(p is None for p in pts):
            return None
        fx0, fx1 = min(p.x for p in pts), max(p.x for p in pts)
        fy0, fy1 = min(p.y for p in pts), max(p.y for p in pts)
        nb = [(fx0 + (fx1 - fx0) * r.border_min_x) / region.width,
              (fx0 + (fx1 - fx0) * r.border_max_x) / region.width,
              (fy0 + (fy1 - fy0) * r.border_min_y) / region.height,
              (fy0 + (fy1 - fy0) * r.border_max_y) / region.height]
    elif getattr(space, "use_render_border", False):
        nb = [space.render_border_min_x, space.render_border_max_x,
              space.render_border_min_y, space.render_border_max_y]
    else:
        return None
    w, h = size
    c = lambda v: min(max(v, 0.0), 1.0)   # noqa: E731
    x0, x1 = int(c(nb[0]) * w), int(c(nb[1]) * w)
    y0, y1 = int(c(nb[2]) * h), int(c(nb[3]) * h)
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return None
    x0, y0 = min(x0, w - 1), min(y0, h - 1)
    return (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))


def camera_message(cam):
    """The app's "update" camera for view_camera's record (already one)."""
    return dict(cam)
