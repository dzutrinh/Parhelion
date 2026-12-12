#!/usr/bin/env python3
"""Noise, bias and speed analysis of PARHELION renders.

Run it with a Python that has numpy and OpenImageIO, such as Blender's:

    PY=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
    $PY -I tools/analysis.py <command> ...

Commands:

  noise REF A1 A2 [--vs B1 B2] [--spp N] [--grid RxC] [--clip K] [--regions r.json] [--json]
      Variance and bias of a renderer from two renders that differ only in
      their seed (A1, A2), against a reference REF (ideally many more
      samples). With --vs, a second pair (another build, or Cycles) gets the
      same numbers and the ratio. Error is relative, as tools/equal_time.py:
      per pixel and channel (x - y)^2 / (ref^2 + 0.01), averaged.
        var        variance of one image: E[(A1 - A2)^2] / 2
        var/spp    var times --spp: the variance of one sample
        bias2      squared bias: E[(mean(A1, A2) - ref)^2] - var / 2
                   (includes the reference's own variance)
        top 0.1%   share of var in the 0.1% (and 1%) noisiest pixels:
                   near 1 means a few fireflies
      --grid RxC prints var per block of the image; --regions a JSON file
      {"name": [x0, y0, x1, y1], ...} prints var per named rectangle; --clip K
      also reports var with each pixel clamped to K * (ref + 0.05), which
      leaves fireflies out.

  pairs MANIFEST --build NAME=BINARY [--build ...] --out-dir D [--spp N] [--seeds S1 S2]
        [--ref REF] [--device cpu|metal] [--args "..."] [--json]
      Renders a seed pair per build (parhelion --json), then reports each
      build's time and Msamples/s, the noise numbers above against REF
      (default: the manifest's Cycles reference), and how far the builds'
      same-seed images differ next to the seed-to-seed difference.

  fireflies REF IMG [-n N]
      The N pixels furthest above the reference.

  png IMG OUT [--crop x0,y0,x1,y1]
      Writes IMG tone-mapped (x / (1 + x), gamma 2.2) as an 8-bit image.

  selftest
      Checks the estimators on synthetic images (numpy only).

As a module (sys.path.insert(0, "tools")): load, render, diff, noise_stats,
block_map, region_stats, top_pixels, write_png.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EPS = 0.01  # relative error denominator: ref^2 + EPS, as tools/equal_time.py


# ---- Images ---------------------------------------------------------------

def load(path, layer=None):
    """An EXR's R, G, B (or a layer's NAME.R/G/B or X/Y/Z) as an H x W x 3 float64 array."""
    import OpenImageIO as oiio
    buf = oiio.ImageBuf(str(path))
    if buf.has_error:
        raise SystemExit(f"{path}: {buf.geterror()}")
    names = list(buf.spec().channelnames)
    if layer:
        for s in ("RGB", "XYZ"):
            want = [f"{layer}.{c}" for c in s]
            if all(w in names for w in want):
                break
        else:
            raise SystemExit(f"{path}: no layer {layer}")
    else:
        want = ["R", "G", "B"]
    px = np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float64)
    out = np.stack([px[..., names.index(w)] for w in want], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def write_png(img, out, crop=None):
    """Writes img (H x W x 3, linear) tone-mapped as an 8-bit image."""
    import OpenImageIO as oiio
    if crop:
        x0, y0, x1, y1 = crop
        img = img[y0:y1, x0:x1]
    t = np.clip((np.maximum(img, 0) / (1 + np.maximum(img, 0))) ** (1 / 2.2), 0, 1).astype(np.float32)
    buf = oiio.ImageBuf(oiio.ImageSpec(t.shape[1], t.shape[0], 3, oiio.UINT8))
    buf.set_pixels(oiio.ROI(), t)
    if not buf.write(str(out)):
        raise SystemExit(f"{out}: {buf.geterror()}")


# ---- Running the tools ----------------------------------------------------

def _run_json(cmd):
    p = subprocess.run(cmd + ["--json", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        rep = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"{shlex.join(cmd)}: no JSON report (exit {p.returncode})\n{p.stderr[-2000:]}")
    rep["exit_code"] = p.returncode
    rep["stderr"] = p.stderr
    return rep


def _render_text(cmd):
    """A report for builds without --json: device, time and rate from the summary line."""
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    m = re.search(r"^(.+?): (\d+)x(\d+), (\d+) spp, (\d+) bounces, ([\d.]+) s, ([\d.]+) Msamples/s", p.stdout, re.M)
    rep = {"status": "ok" if p.returncode == 0 and m else "error", "exit_code": p.returncode, "stderr": p.stderr,
           "error": None if m else "no summary line", "from_text": True}
    if m:
        rep.update(device=m[1], width=int(m[2]), height=int(m[3]), spp=int(m[4]), bounces=int(m[5]),
                   render_s=float(m[6]), msamples_per_s=float(m[7]))
    return rep


def render(manifest, exr, binary=None, spp=None, seed=None, device=None, args=()):
    """Runs parhelion and returns its --json report (plus exit_code and stderr). Builds from
    before --json get a smaller report read from their text output."""
    cmd = [str(binary or ROOT / "build/parhelion"), "--manifest", str(manifest), "--exr", str(exr)]
    if spp is not None:
        cmd += ["--spp", str(spp)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if device:
        cmd += ["--device", device]
    cmd += list(args)
    try:
        return _run_json(cmd)
    except SystemExit as e:
        if "unknown option --json" not in str(e):
            raise
        return _render_text(cmd)


def diff(test, ref, binary=None, args=()):
    """Runs parhelion-diff and returns its --json report."""
    return _run_json([str(binary or ROOT / "build/parhelion-diff"), str(test), str(ref)] + list(args))


# ---- Estimators -----------------------------------------------------------

def _den(ref):
    return ref ** 2 + EPS


def var_map(a1, a2, ref):
    """Per-pixel relative variance of one image from a seed pair (mean over channels)."""
    return ((a1 - a2) ** 2 / _den(ref) / 2).mean(-1)


def noise_stats(a1, a2, ref, spp=None, clip=None):
    """Variance, bias and firefly shares of a seed pair against ref (see the module doc)."""
    if clip:
        cap = clip * (ref + 0.05)
        a1, a2 = np.minimum(a1, cap), np.minimum(a2, cap)
    v = var_map(a1, a2, ref)
    var = float(v.mean())
    mse = float((((a1 + a2) / 2 - ref) ** 2 / _den(ref)).mean())
    f = np.sort(v.ravel())[::-1]
    tot = f.sum()
    share = lambda frac: float(f[:max(1, int(len(f) * frac))].sum() / tot) if tot > 0 else 0.0
    return {"var": var, "var_per_sample": var * spp if spp else None, "bias2": mse - var / 2,
            "top_0.1%": share(0.001), "top_1%": share(0.01)}


def block_map(v, rows, cols):
    """Means of a per-pixel map over a rows x cols grid."""
    h, w = v.shape
    return [[float(v[i * h // rows:(i + 1) * h // rows, j * w // cols:(j + 1) * w // cols].mean())
             for j in range(cols)] for i in range(rows)]


def region_stats(v, regions):
    """Means of a per-pixel map over named rectangles {name: [x0, y0, x1, y1]}."""
    return {n: float(v[y0:y1, x0:x1].mean()) for n, (x0, y0, x1, y1) in regions.items()}


def top_pixels(img, ref, n=10):
    """The n pixels where img exceeds ref the most: (x, y, img sum, ref sum)."""
    e = (img - ref).sum(-1)
    idx = np.argsort(e.ravel())[::-1][:n]
    w = img.shape[1]
    return [(int(i % w), int(i // w), float(img.reshape(-1, 3)[i].sum()), float(ref.reshape(-1, 3)[i].sum()))
            for i in idx]


# ---- Commands -------------------------------------------------------------

def _grid(s):
    r, c = s.lower().split("x")
    return int(r), int(c)


def _noise_report(sets, ref, spp, grid=None, clip=None, regions=None):
    """sets: [(name, img1, img2)] -> report dict."""
    rep = {"spp": spp, "builds": {}}
    vmaps = {}
    for name, a1, a2 in sets:
        st = noise_stats(a1, a2, ref, spp)
        if clip:
            st["clipped"] = noise_stats(a1, a2, ref, spp, clip)
        vmaps[name] = var_map(a1, a2, ref)
        if grid:
            st["grid"] = block_map(vmaps[name], *grid)
        if regions:
            st["regions"] = region_stats(vmaps[name], regions)
        rep["builds"][name] = st
    names = [s[0] for s in sets]
    if len(names) == 2:
        a, b = (rep["builds"][n]["var"] for n in names)
        rep["var_ratio"] = a / b if b > 0 else None
    return rep


def _print_noise(rep):
    names = list(rep["builds"])
    print(f"{'':12s}" + "".join(f"{n:>12s}" for n in names))
    rows = [("var", "var"), ("var/spp", "var_per_sample"), ("bias2", "bias2"), ("top 0.1%", "top_0.1%"),
            ("top 1%", "top_1%")]
    for label, k in rows:
        vals = [rep["builds"][n].get(k) for n in names]
        if any(v is not None for v in vals):
            print(f"{label:12s}" + "".join(f"{v:12.4g}" if v is not None else f"{'-':>12s}" for v in vals))
    if "clipped" in rep["builds"][names[0]]:
        print(f"{'var clipped':12s}" + "".join(f"{rep['builds'][n]['clipped']['var']:12.4g}" for n in names))
    if rep.get("var_ratio") is not None:
        print(f"var ratio {names[0]}/{names[1]}: {rep['var_ratio']:.3f}")
    for n in names:
        b = rep["builds"][n]
        if "grid" in b:
            print(f"{n}: var per block")
            for row in b["grid"]:
                print("  " + " ".join(f"{x:8.3g}" for x in row))
        if "regions" in b:
            print(f"{n}: var per region")
            for k, x in b["regions"].items():
                print(f"  {k:20s} {x:10.4g}")


def cmd_noise(a):
    ref = load(a.ref)
    sets = [("A", load(a.a1), load(a.a2))]
    if a.vs:
        sets.append(("B", load(a.vs[0]), load(a.vs[1])))
    regions = json.loads(Path(a.regions).read_text()) if a.regions else None
    rep = _noise_report(sets, ref, a.spp, a.grid, a.clip, regions)
    print(json.dumps(rep)) if a.json else _print_noise(rep)


def cmd_pairs(a):
    manifest = Path(a.manifest)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref_path = Path(a.ref) if a.ref else manifest.with_name(manifest.stem + "_cycles.exr")
    builds = [b.split("=", 1) for b in a.build]
    extra = shlex.split(a.args) if a.args else []
    renders = {}
    for name, binary in builds:
        for s in a.seeds:
            exr = out / f"{manifest.stem}_{name}_{s}.exr"
            r = render(manifest, exr, binary, a.spp, s, a.device, extra)
            if r.get("status") != "ok":
                raise SystemExit(f"{name} seed {s}: {r.get('error')}\n{r['stderr'][-2000:]}")
            renders[(name, s)] = (exr, r)
    ref = load(ref_path)
    if ref.shape != load(renders[(builds[0][0], a.seeds[0])][0]).shape:
        raise SystemExit(f"{ref_path}: size differs from the renders (use --ref, or the manifest's size)")
    sets = [(n, load(renders[(n, a.seeds[0])][0]), load(renders[(n, a.seeds[1])][0])) for n, _ in builds]
    rep = _noise_report(sets, ref, a.spp)
    rep["ref"] = str(ref_path)
    for n, _ in builds:
        rr = [renders[(n, s)][1] for s in a.seeds]
        rep["builds"][n]["render_s"] = [r["render_s"] for r in rr]
        rep["builds"][n]["msamples_per_s"] = [r["msamples_per_s"] for r in rr]
        rep["builds"][n]["device"] = rr[0]["device"]
        rep["builds"][n]["vs_ref"] = diff(renders[(n, a.seeds[0])][0], ref_path)
    if len(builds) == 2:
        (n0, _), (n1, _) = builds
        rep["same_seed_diff"] = diff(renders[(n0, a.seeds[0])][0], renders[(n1, a.seeds[0])][0])["block_rel"]
        rep["seed_diff"] = diff(renders[(n0, a.seeds[0])][0], renders[(n0, a.seeds[1])][0])["block_rel"]
    if a.json:
        print(json.dumps(rep))
        return
    for n, _ in builds:
        b = rep["builds"][n]
        print(f"{n}: {b['device']}, render {', '.join(f'{x:.2f}' for x in b['render_s'])} s, "
              f"{', '.join(f'{x:.1f}' for x in b['msamples_per_s'])} Msamples/s, "
              f"vs ref: mean {b['vs_ref']['mean_rel'] * 100:.4f}%, block {b['vs_ref']['block_rel'] * 100:.4f}%")
    _print_noise(rep)
    if "same_seed_diff" in rep:
        print(f"block diff, same seed across builds: {rep['same_seed_diff'] * 100:.4f}%; "
              f"across seeds: {rep['seed_diff'] * 100:.4f}%")


def cmd_fireflies(a):
    for x, y, v, r in top_pixels(load(a.img), load(a.ref), a.n):
        print(f"({x:5d}, {y:5d})  {v:12.4g}  ref {r:10.4g}")


def cmd_png(a):
    crop = [int(v) for v in a.crop.split(",")] if a.crop else None
    write_png(load(a.img), a.out, crop)


def cmd_selftest(_):
    rng = np.random.default_rng(1)
    h, w, spp = 200, 300, 16
    ref = rng.uniform(0.1, 2.0, (h, w, 3))
    sigma = 0.3  # per-sample standard deviation, relative to ref
    bias = 0.05
    mk = lambda b: ref * (1 + b) + ref * sigma / np.sqrt(spp) * rng.standard_normal((h, w, 3))
    a1, a2 = mk(0), mk(0)
    st = noise_stats(a1, a2, ref, spp)
    den = _den(ref)
    want_var = float((ref ** 2 * sigma ** 2 / spp / den).mean())
    assert abs(st["var"] / want_var - 1) < 0.02, (st, want_var)
    assert abs(st["var_per_sample"] / (want_var * spp) - 1) < 0.02
    assert abs(st["bias2"]) < 0.02 * want_var, st
    b1, b2 = mk(bias), mk(bias)
    sb = noise_stats(b1, b2, ref, spp)
    want_b2 = float(((ref * bias) ** 2 / den).mean())
    assert abs(sb["bias2"] / want_b2 - 1) < 0.1, (sb, want_b2)
    f1 = a1.copy()
    f1[10, 10] += 1000.0
    sf = noise_stats(f1, a2, ref, spp)
    assert sf["top_0.1%"] > 0.9 and st["top_0.1%"] < 0.05, (sf, st)
    sc = noise_stats(f1, a2, ref, spp, clip=5)
    assert sc["var"] < 1.5 * st["var"], sc
    g = block_map(var_map(a1, a2, ref), 4, 6)
    assert len(g) == 4 and len(g[0]) == 6
    assert top_pixels(f1, ref, 1)[0][:2] == (10, 10)
    rep = _noise_report([("A", a1, a2), ("B", b1, b2)], ref, spp, (2, 2), 5, {"all": [0, 0, w, h]})
    assert abs(rep["var_ratio"] - 1) < 0.05 and json.dumps(rep)
    print("selftest: ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("noise")
    n.add_argument("ref")
    n.add_argument("a1")
    n.add_argument("a2")
    n.add_argument("--vs", nargs=2, metavar=("B1", "B2"))
    n.add_argument("--spp", type=int)
    n.add_argument("--grid", type=_grid)
    n.add_argument("--clip", type=float)
    n.add_argument("--regions")
    n.add_argument("--json", action="store_true")
    n.set_defaults(fn=cmd_noise)
    q = sub.add_parser("pairs")
    q.add_argument("manifest")
    q.add_argument("--build", action="append", required=True, help="NAME=BINARY (repeat)")
    q.add_argument("--out-dir", required=True)
    q.add_argument("--spp", type=int, default=64)
    q.add_argument("--seeds", type=int, nargs=2, default=[1, 2])
    q.add_argument("--ref")
    q.add_argument("--device")
    q.add_argument("--args", help="more parhelion options, as one string")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_pairs)
    f = sub.add_parser("fireflies")
    f.add_argument("ref")
    f.add_argument("img")
    f.add_argument("-n", type=int, default=10)
    f.set_defaults(fn=cmd_fireflies)
    g = sub.add_parser("png")
    g.add_argument("img")
    g.add_argument("out")
    g.add_argument("--crop")
    g.set_defaults(fn=cmd_png)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
