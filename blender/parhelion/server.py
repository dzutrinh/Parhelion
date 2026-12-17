"""Client for the render server, `parhelion --serve` (app/serve.h, docs/PLAN.md 3.14 step 2).

No bpy here: the add-on (step 3) and the tests (tools/server_test.py) both use it.

    srv = Server("/path/to/parhelion")
    srv.load(["--manifest", "scene.json", "--spp", "64"])
    srv.render(on_progress=lambda ev: ...)
    rgba = srv.film()          # numpy (height, width, 4) float32, top row first
    srv.close()

A server that dies (killed, crashed) raises ServerDied from the request in
flight; restart() starts a new one and loads the last scene again.
"""

import json
import mmap
import os
import socket
import struct
import subprocess
import tempfile
import time

HEADER = struct.Struct("<8s7I")   # magic, version, width, height, channels, samples, target, generation
HEADER_SIZE = 64


class ServerError(RuntimeError):
    """The server answered {"ok": false}."""


class ServerDied(RuntimeError):
    """The connection broke: the server process is gone or hung up."""


class Server:
    def __init__(self, exe, device="metal", log_path=None, start_timeout=60.0):
        self.exe = exe
        self.device = device
        self.log_path = log_path
        self.start_timeout = start_timeout
        self.proc = None
        self.sock = None
        self.buf = b""
        self.last_load = None
        self._film = None   # (mmap, path, size)
        self.dir = tempfile.mkdtemp(prefix="phx")   # short: socket paths are limited to 103 bytes
        self.path = os.path.join(self.dir, "s")
        self.start()

    # -- process -------------------------------------------------------------------------
    def start(self):
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        try:
            self.proc = subprocess.Popen([self.exe, "--serve", self.path, "--device", self.device],
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        finally:
            if self.log_path:
                log.close()
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise ServerDied(f"the server exited at start (code {self.proc.returncode})")
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.path)
                self.sock = s
                break
            except OSError:
                s.close()
                if time.monotonic() - t0 > self.start_timeout:
                    self.kill()
                    raise ServerDied("the server did not start listening")
                time.sleep(0.01)
        self.buf = b""

    def alive(self):
        return self.proc is not None and self.proc.poll() is None and self.sock is not None

    def kill(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._drop_connection()

    def restart(self):
        """A new server, with the last scene loaded again."""
        self.kill()
        self.start()
        if self.last_load is not None:
            return self.load(self.last_load)
        return None

    def close(self):
        if self.alive():
            try:
                self.request({"cmd": "quit"})
            except (ServerDied, ServerError):
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.kill()
        self._unmap()
        for name in os.listdir(self.dir):
            try:
                os.unlink(os.path.join(self.dir, name))
            except OSError:
                pass
        try:
            os.rmdir(self.dir)
        except OSError:
            pass

    def _drop_connection(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    # -- protocol ------------------------------------------------------------------------
    def send(self, msg):
        if self.sock is None:
            raise ServerDied("not connected")
        try:
            self.sock.sendall((json.dumps(msg) + "\n").encode())
        except OSError as e:
            self._drop_connection()
            raise ServerDied(str(e)) from e

    def read(self):
        while b"\n" not in self.buf:
            try:
                chunk = self.sock.recv(65536) if self.sock is not None else b""
            except OSError:
                chunk = b""
            if not chunk:
                self._drop_connection()
                code = self.proc.poll() if self.proc else None
                raise ServerDied("the server closed the connection" +
                                 (f" (exit code {code})" if code is not None else ""))
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def request(self, msg, on_event=None):
        """Sends one request; passes events to on_event; returns the reply."""
        self.send(msg)
        while True:
            m = self.read()
            if "event" in m:
                # A progress event with a newer line already read is stale: only the
                # latest is passed on, so a slow on_event never falls behind the server.
                stale = m.get("event") == "progress" and b"\n" in self.buf
                if on_event is not None and not stale:
                    on_event(m)
                continue
            if not m.get("ok"):
                raise ServerError(m.get("error", "error"))
            return m

    # -- commands ------------------------------------------------------------------------
    def ping(self):
        return self.request({"cmd": "ping"})

    def load(self, args):
        self.last_load = list(args)
        r = self.request({"cmd": "load", "args": list(args)})
        self._unmap()
        return r

    def update(self, camera_matrix=None, yfov=None, width=None, height=None, seed=None, camera=None):
        """camera: a whole camera record (scene/blend_data.h parse_camera_record, with dof_*
        keys); or camera_matrix and yfov alone."""
        msg = {"cmd": "update"}
        if camera is not None:
            msg["camera"] = camera
        elif camera_matrix is not None:
            msg["camera"] = {"matrix": [float(x) for x in camera_matrix]}
            if yfov is not None:
                msg["camera"]["yfov"] = float(yfov)
        for k, v in (("width", width), ("height", height), ("seed", seed)):
            if v is not None:
                msg[k] = int(v)
        r = self.request(msg)
        self._unmap()
        return r

    def render(self, samples=None, progress_ms=250, on_progress=None, chunk=None, target_ms=None,
               batch_updates=False, time_limit=0.0):
        """batch_updates (with target_ms): samples per dispatch as Cycles' final render, 1
        first, then about one display update's worth (1 s, after 32 samples 2 s)."""
        msg = {"cmd": "render", "progress_ms": progress_ms}
        if target_ms:
            msg["target_ms"] = float(target_ms)
            if batch_updates:
                msg["batch_updates"] = True
        if chunk is not None:
            msg["chunk"] = int(chunk)
        if time_limit:   # seconds (Cycles' Time Limit)
            msg["time_limit"] = float(time_limit)
        if samples is not None:
            msg["samples"] = int(samples)
        return self.request(msg, on_progress)

    def cancel(self):
        """Stops the render in flight (call from on_progress, or another thread)."""
        self.send({"cmd": "cancel"})

    def save(self, exr=None, png=None):
        msg = {"cmd": "save"}
        if exr:
            msg["exr"] = str(exr)
        if png:
            msg["png"] = str(png)
        return self.request(msg)

    # -- film ----------------------------------------------------------------------------
    def _unmap(self):
        if self._film is not None:
            self._film[0].close()
        self._film = None

    def film_header(self):
        m = self._map()
        magic, version, w, h, ch, samples, target, gen = HEADER.unpack_from(m, 0)
        return {"width": w, "height": h, "channels": ch, "samples": samples, "target": target, "generation": gen}

    def _map(self):
        path = self.path + ".film"
        size = os.path.getsize(path)
        if self._film is None or self._film[2] != size:
            self._unmap()
            with open(path, "rb") as f:
                m = mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ)
            if m[:8] != b"PHXFILM\0":
                m.close()
                raise ServerError("not a film file: " + path)
            self._film = (m, path, size)
        return self._film[0]

    def film(self):
        """A copy of the film as a (height, width, 4) float32 array, top row first."""
        import numpy as np
        m = self._map()
        h = self.film_header()
        n = h["width"] * h["height"] * 4
        a = np.frombuffer(m, np.float32, n, HEADER_SIZE).copy()
        return a.reshape(h["height"], h["width"], 4)
