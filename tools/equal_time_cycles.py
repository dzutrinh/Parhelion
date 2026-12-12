# Cycles side and error metrics of tools/equal_time.py. Run by it:
#   Blender -b --factory-startup --disable-autoexec --python tools/equal_time_cycles.py -- --plan plan.json
# For each scene in the plan: opens tests/scenes/blend/<name>.blend (saved with the reference
# settings), measures Cycles' steady-state time per sample as tools/bench_cycles.py does, renders
# each budget's worth of samples (seed 1), then computes the relMSE of the PARHELION and Cycles
# renders against the two PARHELION references. Writes results.json next to the plan.
import importlib.util
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mrs", HERE / "make_reference_scenes.py")
mrs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mrs)


def load(path):
    px = oiio.ImageBuf(str(path)).get_pixels(oiio.FLOAT)
    return np.nan_to_num(np.asarray(px, dtype=np.float64)[..., :3])


def timed_render(sc, samples, path=None):
    sc.cycles.samples = samples
    if path:
        sc.render.filepath = str(path)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=path is not None)
    return time.perf_counter() - t0


def cycles_seconds_per_sample(sc, n):
    """Steady-state seconds per sample from renders of n/4 and n samples (bench_cycles.py)."""
    timed_render(sc, 16)
    best = None
    for _ in range(4):
        lo, hi = timed_render(sc, max(1, n // 4)), timed_render(sc, n)
        d = (hi - lo) / (n - max(1, n // 4))
        if d <= 0.0:   # timing noise larger than the difference: fall back to the mean
            d = hi / n
        if best is not None and abs(d - best) < 0.03 * best:
            return min(best, d)
        best = d if best is None else min(best, d)
    return best


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    plan_path = Path(argv[argv.index("--plan") + 1])
    no_cycles = "--no-cycles" in argv
    plan = json.loads(plan_path.read_text())
    out = plan_path.parent
    results = {}
    for name, rec in plan["scenes"].items():
        a, b = load(rec["ref_a"]), load(rec["ref_b"])
        den = ((a + b) / 2) ** 2 + 0.01
        v_ref = float(np.mean((a - b) ** 2 / den) / 2)   # variance of one reference

        def relmse(x):
            return float(np.mean(((x - a) ** 2 + (x - b) ** 2) / 2 / den)) - v_ref

        r = {"ref_relmse": v_ref, "budgets": {}}
        for t, h in rec["parhelion"].items():
            r["budgets"][t] = {"parhelion_spp": h["spp"], "parhelion_relmse": relmse(load(h["exr"]))}
        if not no_cycles:
            bpy.ops.wm.open_mainfile(filepath=rec["blend"])
            sc = bpy.context.scene
            mrs.setup_device(sc)
            sc.cycles.seed = 1
            sc.cycles.use_adaptive_sampling = False
            # Probe at about a third of PARHELION's largest budget (Cycles is usually slower).
            probe = max(64, max(h["spp"] for h in rec["parhelion"].values()) // 3)
            sps = cycles_seconds_per_sample(sc, probe)
            r["cycles_s_per_sample"] = sps
            for t in rec["parhelion"]:
                spp = max(1, round(float(t) / sps))
                exr = out / f"{name}_cycles_{t}s.exr"
                timed_render(sc, spp, exr)
                r["budgets"][t].update(cycles_spp=spp, cycles_relmse=relmse(load(exr)))
        results[name] = r
        print("@@EQ", name, json.dumps(r), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
