"""Render server test (docs/PLAN.md 3.14 step 2), run by cmake/server_test.cmake with Blender's
Python (numpy, OpenEXR):

    python3.13 -I tools/server_test.py --parhelion build/parhelion --out DIR -- <scene options>

1. Loads the scene with the given options, renders, writes DIR/server.exr (cmake compares it
   with the CLI's image byte for byte) and checks the film holds the same pixels.
2. For a .blend: sends its camera through "update", which must give the same image. Resizes
   the film through "update" and renders into it.
3. Cancels a long render at its first progress event: the reply must come within about one
   dispatch.
4. Kills the server (SIGKILL) during a render: the client must notice, restart it (which loads
   the scene again) and render the image again: DIR/server_restarted.exr.
"""

import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
from parhelion.server import Server, ServerDied  # noqa: E402


def main():
    argv = sys.argv[1:]
    scene_args = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    exe = argv[argv.index("--parhelion") + 1]
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import OpenEXR

    srv = Server(exe, log_path=str(out / "server.log"))
    try:
        assert srv.ping()["version"] == 1
        info = srv.load(scene_args)
        print("loaded:", info)

        # 1. The CLI's image.
        events = []
        r = srv.render(on_progress=events.append)
        print("render:", r, len(events), "progress events")
        assert r["samples"] == info["spp"] and not r["cancelled"]
        srv.save(exr=out / "server.exr")
        film = srv.film()
        hdr = srv.film_header()
        assert hdr["samples"] == info["spp"] and hdr["width"] == info["width"], hdr
        with OpenEXR.File(str(out / "server.exr"), separate_channels=True) as f:
            ch = f.channels()
            rgb = np.stack([ch[c].pixels for c in "RGB"], -1)
        assert rgb.shape == film[..., :3].shape, (rgb.shape, film.shape)
        assert np.array_equal(rgb, film[..., :3]), "the film differs from the saved image"
        print("film matches the saved image:", film.shape)

        # 2a. The camera through "update": for a .blend, its exported camera must give the image again.
        blend = next((a for a in scene_args if a.endswith(".blend")), None)
        if blend:
            import glob
            import json
            cache = os.environ.get("PARHELION_CACHE", "")
            stem = Path(blend).stem
            manifests = [m for m in glob.glob(os.path.join(cache, "blend", stem + "-*", "scene.json"))
                         if not m.endswith("-gltf/scene.json")]
            assert len(manifests) == 1, manifests
            cam = json.loads(Path(manifests[0]).read_text())["blend_data"]["camera"]
            srv.update(camera_matrix=cam["matrix"], yfov=cam["yfov"])
            srv.render()
            assert np.array_equal(srv.film(), film), "the camera sent through update gives another image"
            print("camera update reproduces the image")

        # 2. A resized film.
        u = srv.update(width=64, height=48)
        assert (u["width"], u["height"]) == (64, 48)
        srv.render(samples=4)
        small = srv.film()
        assert small.shape == (48, 64, 4) and srv.film_header()["samples"] == 4, small.shape
        assert np.isfinite(small).all() and small[..., :3].mean() > 0
        srv.update(width=info["width"], height=info["height"])
        print("resized film ok")

        # 3. Cancel.
        sent = {}

        def cancel_once(ev):
            if not sent:
                sent["t"] = time.monotonic()
                srv.cancel()

        r = srv.render(samples=1000000, progress_ms=0, on_progress=cancel_once)
        latency = (time.monotonic() - sent["t"]) * 1000.0
        print(f"cancel: {r['samples']} samples, reply {latency:.1f} ms after the cancel, "
              f"dispatch {r['dispatch_ms']:.1f} ms")
        assert r["cancelled"] and r["samples"] < 1000000
        assert latency < 2.0 * r["dispatch_ms"] + 100.0, "the cancel took longer than a dispatch"

        # 4. A killed server.
        def kill_once(ev):
            if "killed" not in sent:
                sent["killed"] = True
                os.kill(srv.proc.pid, signal.SIGKILL)

        try:
            srv.render(samples=1000000, progress_ms=0, on_progress=kill_once)
            raise AssertionError("the render survived its server")
        except ServerDied as e:
            print("noticed:", e)
        assert not srv.alive()
        srv.restart()
        r = srv.render()
        assert r["samples"] == info["spp"]
        srv.save(exr=out / "server_restarted.exr")
        print("restarted and rendered again")
    finally:
        srv.close()
    print("server test: ok")


if __name__ == "__main__":
    main()
