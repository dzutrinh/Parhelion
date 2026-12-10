# Steady-state Cycles speed on the reference scenes (docs/benchmarks.md).
#
#   Blender -b --factory-startup --python tools/bench_cycles.py -- [--scenes a b ...] [--samples N]
#
# Builds each scene with tools/make_reference_scenes.py (same settings as the
# reference renders), warms Cycles up, then renders at N/4 and N samples
# without writing files. The difference of the two times divided by the
# sample difference is Cycles' path-tracing cost alone: scene sync, BVH
# build and kernel load cancel out. --samples caps N (the per-sample cost
# does not depend on it; long scenes such as the volumes take minutes at
# their reference count). Prints one JSON line per scene, prefixed with
# @@BENCH.

import importlib.util
import json
import sys
import time
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mrs", HERE / "make_reference_scenes.py")
mrs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mrs)


def timed_render(sc, samples):
    sc.cycles.samples = samples
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    return time.perf_counter() - t0


def main():
    _, scenes = mrs.parse_args()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cap = int(argv[argv.index("--samples") + 1]) if "--samples" in argv else None
    builders = mrs.all_builders()
    for name in scenes:
        cfg = mrs.SCENES[name]
        sc, _ = builders[name]()
        mrs.configure_cycles(sc, cfg["res"], cfg["samples"])
        sc.cycles.volume_bounces = cfg.get("volume_bounces", 0)
        dev = mrs.setup_device(sc)
        n = min(cfg["samples"], cap) if cap else cfg["samples"]
        timed_render(sc, 16)  # kernel load and caches
        # Cycles' Metal backend compiles scene-specialised kernels in the
        # background and switches to them when ready, so repeat until two
        # rounds agree within 3% and keep the faster.
        best = None
        for _ in range(4):
            t_lo = timed_render(sc, n // 4)
            t_hi = timed_render(sc, n)
            if best is not None and abs((t_hi - t_lo) - (best[1] - best[0])) < 0.03 * (best[1] - best[0]):
                best = min(best, (t_lo, t_hi), key=lambda b: b[1] - b[0])
                break
            best = (t_lo, t_hi) if best is None else min(best, (t_lo, t_hi), key=lambda b: b[1] - b[0])
        t_lo, t_hi = best
        w, h = cfg["res"]
        per_sample = (t_hi - t_lo) / (n - n // 4)
        rec = {
            "scene": name, "device": dev, "res": [w, h], "samples": n,
            "time_s": round(t_hi, 3),
            "overhead_s": round(t_hi - per_sample * n, 3),
            "msamples_per_s": round(w * h / per_sample / 1e6, 2),
            "optimization": bpy.context.preferences.addons["cycles"].preferences.kernel_optimization_level,
            "blender": bpy.app.version_string,
        }
        print("@@BENCH", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
