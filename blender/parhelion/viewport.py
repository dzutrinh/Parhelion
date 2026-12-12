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


class ViewportSession:
    """One viewport's renders through its own server (exe, device; log_path: its log)."""

    def __init__(self, exe, device="metal", log_path=None, progress_ms=33, target_ms=20.0):
        self.server = Server(exe, device=device, log_path=log_path)
        self.film = FilmView(self.server.path + ".film")
        self.progress_ms = progress_ms
        self.target_ms = target_ms
        self.gpu_retries = 0
        self.cv = threading.Condition()
        self.want = {}          # the newest state asked for (under cv)
        self.have = {}          # what the server has (worker only)
        self.rendering = False  # a render request is in flight (under cv)
        self.busy = False       # the worker is applying a state (under cv)
        self.error = None
        self.stats = ""
        self.last_reply = None  # the last load or edit reply
        self.timings = []       # (what changed, seconds from post() to its first frame)
        self.on_frame = None    # called from the worker when the film changes or work ends
        self.stop = False
        self.worker = threading.Thread(target=self._run, name="parhelion-viewport", daemon=True)
        self.worker.start()

    # -- main thread -------------------------------------------------------------------
    def post(self, **state):
        """Asks for a state: load=args or edit=args (the scene options; each is a request),
        camera=(matrix16, yfov), size=(w, h), samples=n. Cancels the render in flight if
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
            if self.rendering:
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
        self.server.close()

    # -- worker ------------------------------------------------------------------------
    def _pending(self):
        w, h = self.want, self.have
        if "load" in w or "edit" in w:
            return True
        if "args" not in h:
            return False
        return any(w.get(k) is not None and w.get(k) != h.get(k) for k in ("camera", "size", "samples")) \
            or not h.get("done")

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
            for k in list(h):
                if k not in ("camera", "size") or kind == "load":
                    del h[k]
            h["args"] = args
            what.append(kind)
        if "args" not in h:
            return
        upd = {}
        if want.get("camera") is not None and want["camera"] != h.get("camera"):
            upd["camera"] = {"matrix": [float(x) for x in want["camera"][0]], "yfov": float(want["camera"][1])}
            what.append("camera")
        if want.get("size") is not None and want["size"] != h.get("size"):
            upd["width"], upd["height"] = int(want["size"][0]), int(want["size"][1])
            what.append("size")
        if upd:
            self.server.request(dict(upd, cmd="update"))
            h["camera"], h["size"] = want.get("camera"), want.get("size")
        elif h.get("done") and want.get("samples") == h.get("samples") and not what:
            return
        h["samples"] = want.get("samples")
        h["done"] = False

        t0 = want.get("posted")
        # About 20 ms per command buffer: Blender draws on the same GPU, and macOS kills a
        # long one while another app waits ("GPU Hang Error").
        msg = {"cmd": "render", "progress_ms": self.progress_ms, "target_ms": self.target_ms}
        if h["samples"]:
            msg["samples"] = int(h["samples"])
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
            any(w.get(k) != want.get(k) for k in ("camera", "size", "samples"))


def view_camera(region_data):
    """(matrix16 row-major, yfov) of a perspective 3D view, or None (orthographic views are
    not supported). The inverse view matrix is the camera's matrix_world, as for a camera
    object; the window matrix holds 1 / tan(yfov / 2)."""
    import math
    if not region_data.is_perspective:
        return None
    m = region_data.view_matrix.inverted()
    yfov = 2.0 * math.atan(1.0 / region_data.window_matrix[1][1])
    return tuple(float(m[r][c]) for r in range(4) for c in range(4)), yfov
