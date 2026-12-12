#!/usr/bin/env python3
"""PARHELION vs. Cycles speed on the reference scenes (docs/benchmarks.md).

    tools/bench.py [--scenes a b ...] [--runs 3] [--samples N] [--cycles] [--parhelion-arg X ...]
    tools/bench.py --blend [NAME|PATH ...] [--percentage P] [--runs 3] [--samples N] [--cycles]

Runs build/parhelion on each tests/scenes/<name>.json and takes the median
render-loop rate (M samples/s, as parhelion prints it) over --runs runs. With
--cycles it also runs tools/bench_cycles.py in headless Blender, which
reports Cycles' steady-state rate (scene sync and BVH build excluded).
--samples N caps both renderers' sample count (rates do not depend on
it). Prints a Markdown table.

--blend times .blend files instead (BLENDS below by name, or any path; all
of BLENDS when no name is given): parhelion renders the file through
headless Blender, Cycles opens it with its own settings. Both run with
adaptive sampling (and Cycles' denoising) off and the resolution scaled to
--percentage; the table adds the export (first run, uncached) and load
times. docs/benchmarks.md lists where these scenes come from.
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
EXPORT = re.compile(r"blend: exported in ([0-9.]+) s")
LOAD = re.compile(r"load ([0-9]+) ms")
EXT = "external/scenes"
BLENDS = {  # the .blend benchmark set (docs/benchmarks.md), git-ignored
    "bmw27": f"{EXT}/bmw27/main.blend",
    "classroom": f"{EXT}/classroom/main.blend",
    "spaceship": f"{EXT}/spaceship/spaceship.blend",
    "coffee_maker": f"{EXT}/coffee_maker/coffee_maker.blend",
    "junkshop": f"{EXT}/junkshop/main.blend",
    "barcelona_pavilion": f"{EXT}/barcelona_pavilion/main.blend",
    "monster": f"{EXT}/monster/monster_under_the_bed_sss_demo_by_metin_seven.blend",
    "san_miguel": f"{EXT}/san_miguel/san_miguel.blend",
    "bugatti": f"{EXT}/bugatti/bugatti.blend",
    "contemporary-bathroom": f"{EXT}/contemporary-bathroom/contemporary-bathroom.blend",
    "crown": f"{EXT}/crown/crown.blend",
    "dragon_50": f"{EXT}/dragon_50/dragon_50.blend",
    "head": f"{EXT}/head/head.blend",
    "explosion": f"{EXT}/explosion/explosion.blend",
}


def blend_path(item):
    p = Path(BLENDS[item]) if item in BLENDS else Path(item)
    p = p if p.is_absolute() else REPO / p
    if not p.exists():
        raise SystemExit(f"no such .blend: {p}")
    return p


def blend_name(item):
    return item if item in BLENDS else Path(item).stem


def parhelion_blend(path, extra):
    """(render time s, M samples/s, export s or None, load ms or None) of one run."""
    cmd = [str(REPO / "build/parhelion"), str(path), "--adaptive-threshold", "0", *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = p.stdout + p.stderr
    m = RATE.search(out)
    if not m:
        raise SystemExit(f"no rate in parhelion output for {path}:\n{out}")
    e, l = EXPORT.search(out), LOAD.search(out)
    return float(m.group(1)), float(m.group(2)), float(e.group(1)) if e else None, int(l.group(1)) if l else None


def parhelion_rate(scene, extra):
    cmd = [str(REPO / "build/parhelion"), "--manifest", str(REPO / f"tests/scenes/{scene}.json"), *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = RATE.search(out)
    if not m:
        raise SystemExit(f"no rate in parhelion output for {scene}:\n{out}")
    return float(m.group(1)), float(m.group(2))


def cycles_rates(scenes, samples, blends=None, percentage=100):
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", str(REPO / "tools/bench_cycles.py"), "--"]
    if blends:
        cmd += ["--blend", *(f"{n}={p}" for n, p in blends), "--percentage", str(percentage)]
    else:
        cmd += ["--scenes", *scenes]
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
    ap.add_argument("--parhelion-arg", action="append", default=[])
    ap.add_argument("--blend", nargs="*", metavar="NAME|PATH",
                    help=f"time .blend files instead; names: {', '.join(BLENDS)}")
    ap.add_argument("--percentage", type=int, default=100, help="resolution percentage for --blend")
    a = ap.parse_args()
    if a.blend is not None:
        return bench_blends(a)

    cyc = cycles_rates(a.scenes, a.samples) if a.cycles else {}
    print("| Scene | PARHELION time | PARHELION M samples/s | Cycles M samples/s | Ratio |")
    print("|---|---|---|---|---|")
    for s in a.scenes:
        extra = a.parhelion_arg + (["--spp", str(a.samples)] if a.samples else [])
        runs = [parhelion_rate(s, extra) for _ in range(a.runs)]
        t = statistics.median(r[0] for r in runs)
        rate = statistics.median(r[1] for r in runs)
        c = cyc.get(s, {}).get("msamples_per_s")
        ratio = f"{rate / c:.2f}x" if c else "-"
        print(f"| `{s}` | {t:.1f} s | {rate:.1f} | {c if c else '-'} | {ratio} |", flush=True)


def bench_blends(a):
    items = a.blend or list(BLENDS)
    blends = [(blend_name(i), blend_path(i)) for i in items]
    cyc = cycles_rates(None, a.samples, blends, a.percentage) if a.cycles else {}
    extra = a.parhelion_arg + ["--resolution-percentage", str(a.percentage)]
    extra += ["--spp", str(a.samples)] if a.samples else []
    print("| Scene | Export | Load | PARHELION time | PARHELION M samples/s | Cycles M samples/s | Ratio |")
    print("|---|---|---|---|---|---|---|")
    for name, path in blends:
        first = parhelion_blend(path, extra)  # exports unless cached; Metal kernels warm up
        runs = [parhelion_blend(path, extra) for _ in range(a.runs)]
        t = statistics.median(r[0] for r in runs)
        rate = statistics.median(r[1] for r in runs)
        load = statistics.median(r[3] for r in runs if r[3] is not None) if any(r[3] for r in runs) else None
        exp = f"{first[2]:.1f} s" if first[2] is not None else "cached"
        c = cyc.get(name, {}).get("msamples_per_s")
        ratio = f"{rate / c:.2f}x" if c else "-"
        load_s = f"{load / 1000:.1f} s" if load is not None else "-"
        print(f"| `{name}` | {exp} | {load_s} | {t:.1f} s | {rate:.1f} | {c if c else '-'} | {ratio} |", flush=True)


if __name__ == "__main__":
    sys.exit(main())
