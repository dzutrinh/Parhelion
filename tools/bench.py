#!/usr/bin/env python3
"""HELIOS vs. Cycles speed on the reference scenes (docs/benchmarks.md).

    tools/bench.py [--scenes a b ...] [--runs 3] [--samples N] [--cycles] [--helios-arg X ...]

Runs build/helios on each tests/scenes/<name>.json and takes the median
render-loop rate (M samples/s, as helios prints it) over --runs runs. With
--cycles it also runs tools/bench_cycles.py in headless Blender, which
reports Cycles' steady-state rate (scene sync and BVH build excluded).
--samples N caps both renderers' sample count (rates do not depend on
it). Prints a Markdown table.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCENES = ["cornell", "hdri_spheres", "material_grid", "textures", "lights", "dense"]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
RATE = re.compile(r"([0-9.]+) s, ([0-9.]+) Msamples/s")


def helios_rate(scene, extra):
    cmd = [str(REPO / "build/helios"), "--manifest", str(REPO / f"tests/scenes/{scene}.json"), *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = RATE.search(out)
    if not m:
        raise SystemExit(f"no rate in helios output for {scene}:\n{out}")
    return float(m.group(1)), float(m.group(2))


def cycles_rates(scenes, samples):
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", str(REPO / "tools/bench_cycles.py"), "--", "--scenes", *scenes]
    if samples:
        cmd += ["--samples", str(samples)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    recs = [json.loads(l.split(" ", 1)[1]) for l in out.splitlines() if l.startswith("@@BENCH ")]
    return {r["scene"]: r for r in recs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--samples", type=int)
    ap.add_argument("--cycles", action="store_true")
    ap.add_argument("--helios-arg", action="append", default=[])
    a = ap.parse_args()

    cyc = cycles_rates(a.scenes, a.samples) if a.cycles else {}
    print("| Scene | HELIOS time | HELIOS M samples/s | Cycles M samples/s | Ratio |")
    print("|---|---|---|---|---|")
    for s in a.scenes:
        extra = a.helios_arg + (["--spp", str(a.samples)] if a.samples else [])
        runs = [helios_rate(s, extra) for _ in range(a.runs)]
        t = statistics.median(r[0] for r in runs)
        rate = statistics.median(r[1] for r in runs)
        c = cyc.get(s, {}).get("msamples_per_s")
        ratio = f"{rate / c:.2f}x" if c else "-"
        print(f"| `{s}` | {t:.1f} s | {rate:.1f} | {c if c else '-'} | {ratio} |", flush=True)


if __name__ == "__main__":
    sys.exit(main())
