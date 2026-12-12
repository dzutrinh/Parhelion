#!/usr/bin/env python3
"""Equal-time error: PARHELION vs. Cycles at the same render-loop time (docs/performance-roadmap.md, step 0).

    tools/equal_time.py [--scenes a b ...] [--budgets 1 4] [--ref-mult 16] [--parhelion build/parhelion]
                        [--out build/equal_time] [--no-cycles] [--parhelion-args '--sampler pcg']

Samples per second alone overstate a renderer whose samples are noisier, so this measures what a
user sees: the error left after the same time. Per scene (tests/scenes/<name>.json and
blend/<name>.blend):
1. PARHELION's render-loop rate is measured, and each budget T (seconds) becomes a sample count.
   PARHELION renders that many samples (seed 1).
2. Two independent PARHELION references (seeds 101 and 202), each ref-mult/2 times the largest
   budget's samples, give the reference and an estimate of its own noise.
3. In headless Blender (tools/equal_time_cycles.py), Cycles' steady-state rate is measured as in
   tools/bench_cycles.py (scene sync, BVH build and kernel load excluded, like PARHELION's rate),
   each budget becomes a sample count, and Cycles renders it (seed 1).
4. Error is relMSE, mean((x - r)^2 / (r^2 + 0.01)) over pixels and channels, with the
   references' own noise removed: for references A and B with equal variance,
   E[((x-A)^2 + (x-B)^2) / 2] - E[(A-B)^2] / 2 = Var(x) (+ the squared bias).

The PARHELION references stand in for the true image: PARHELION matches Cycles' expected image within
the parhelion-diff test limits, far below the noise at these budgets. "Equal quality" is the ratio
of the two relMSEs at the same time: Monte Carlo error falls as 1/time, so it is also how much
longer Cycles needs to reach PARHELION's error (> 1: PARHELION is ahead).
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SCENES = ["cornell", "hdri_spheres", "material_grid", "textures", "lights", "dense", "many_lights",
          "subsurface", "volumes", "production", "caustics"]
RATE = re.compile(r"([0-9.]+) s, ([0-9.]+) Msamples/s")


EXTRA = []   # --parhelion-args


def parhelion(binary, scene, spp, seed, exr):
    cmd = [binary, "--manifest", str(REPO / f"tests/scenes/{scene}.json"), "--spp", str(spp), "--seed", str(seed),
           *EXTRA]
    if exr:
        cmd += ["--exr", str(exr)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = RATE.search(out)
    if not m:
        raise SystemExit(f"no rate in parhelion output for {scene}:\n{out}")
    return float(m.group(1)), float(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--budgets", nargs="+", type=float, default=[1.0, 4.0])
    ap.add_argument("--ref-mult", type=float, default=16.0)
    ap.add_argument("--parhelion", default=str(REPO / "build/parhelion"))
    ap.add_argument("--out", default=str(REPO / "build/equal_time"))
    ap.add_argument("--no-cycles", action="store_true")
    ap.add_argument("--parhelion-args", default="", help="extra parhelion arguments, e.g. '--sampler pcg'")
    a = ap.parse_args()
    EXTRA[:] = a.parhelion_args.split()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    plan = {"budgets": a.budgets, "scenes": {}}
    for s in a.scenes:
        m = json.loads((REPO / f"tests/scenes/{s}.json").read_text())
        w, h = m["resolution"]
        # Rate from a short run that is long enough for the specialised kernels to be in use.
        parhelion(a.parhelion, s, 16, 1, None)
        _, rate = parhelion(a.parhelion, s, max(16, min(256, m["samples"] // 4)), 1, None)
        rec = {"res": [w, h], "parhelion_rate": rate, "blend": str(REPO / f"tests/scenes/blend/{s}.blend"),
               "parhelion": {}}
        for t in a.budgets:
            spp = max(1, round(t * rate * 1e6 / (w * h)))
            exr = out / f"{s}_parhelion_{t:g}s.exr"
            secs, _ = parhelion(a.parhelion, s, spp, 1, exr)
            rec["parhelion"][f"{t:g}"] = {"spp": spp, "time_s": secs, "exr": str(exr)}
        ref_spp = max(2, round(a.ref_mult * rec["parhelion"][f"{max(a.budgets):g}"]["spp"] / 2))
        for k, seed in (("ref_a", 101), ("ref_b", 202)):
            exr = out / f"{s}_{k}.exr"
            parhelion(a.parhelion, s, ref_spp, seed, exr)
            rec[k] = str(exr)
        rec["ref_spp_each"] = ref_spp
        plan["scenes"][s] = rec
        print(f"parhelion {s}: {rate:.1f} Msamples/s, budgets "
              + ", ".join(f"{t}s={v['spp']} spp" for t, v in rec["parhelion"].items())
              + f", references 2 x {ref_spp} spp", flush=True)
    plan_path = out / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))

    cmd = [BLENDER, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
           "--python", str(REPO / "tools/equal_time_cycles.py"), "--", "--plan", str(plan_path)]
    if a.no_cycles:
        cmd.append("--no-cycles")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout[-4000:] + res.stderr[-2000:])
        raise SystemExit("Blender step failed")
    results = json.loads((out / "results.json").read_text())

    print()
    print("| Scene | Budget | PARHELION spp | PARHELION relMSE | Cycles spp | Cycles relMSE | Equal quality |")
    print("|---|---|---|---|---|---|---|")
    for s, r in results.items():
        for t, v in r["budgets"].items():
            c_spp = v.get("cycles_spp", "-")
            c_err = f"{v['cycles_relmse']:.3g}" if "cycles_relmse" in v else "-"
            ratio = f"{v['cycles_relmse'] / v['parhelion_relmse']:.2f}x" if "cycles_relmse" in v else "-"
            print(f"| `{s}` | {t} s | {v['parhelion_spp']} | {v['parhelion_relmse']:.3g} | {c_spp} | {c_err} | {ratio} |")
    print(f"\nreference noise (relMSE of one reference, should be well below the errors): "
          + ", ".join(f"{s} {r['ref_relmse']:.2g}" for s, r in results.items()))


if __name__ == "__main__":
    main()
