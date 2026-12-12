"""Converts a pbrt-v4 scene (.pbrt) into a .blend, so Cycles and PARHELION can both
render it (docs/PLAN.md 5.2). Runs inside headless Blender:

    Blender -b --factory-startup --python-exit-code 1 --python tools/pbrt_to_blend.py \\
        -- SCENE.pbrt OUT.blend [--max-spp N]

Then `build/parhelion OUT.blend` (or Cycles on the same file) renders it. Images the
scene uses stay where they are (absolute paths); environment maps are resampled from
pbrt's equal-area square to equirectangular and written next to OUT.blend.

The mapping aims at a fair Cycles-vs-PARHELION comparison, not at matching pbrt's
image: both renderers see the same converted scene. What is approximate or skipped
is reported as "@@WARN" lines (once per kind):
  - geometry: trianglemesh, plymesh (.ply, .ply.gz), bilinearmesh, loopsubdiv
    (Catmull-Clark modifier), sphere, disk; curves are skipped; true displacement on
    plymesh becomes nothing (material "displacement" becomes a Bump node).
  - materials: diffuse, coateddiffuse, coatedconductor, conductor (physical
    conductor, named metal spectra as RGB), dielectric (no dispersion: eta at
    550 nm), thindielectric, diffusetransmission, mix, subsurface (random walk),
    interface; measured and hair fall back to a grey Principled BSDF.
  - lights: area lights (one-sided unless "twosided"), infinite (image or
    constant), distant; point and spot as Blender lights (intensity converted).
  - media: homogeneous (Volume Coefficients); nanovdb as a Blender volume object
    reading an OpenVDB copy of the grids (see _grid_volume; Blender and
    Cycles read .vdb, not .nvdb); uniformgrid, rgbgrid and cloud are skipped.
  - camera: perspective (fov on the shorter axis, depth of field), orthographic,
    spherical (equirectangular); realistic becomes perspective. Film ISO becomes
    the view exposure; cropwindow is ignored.

pbrt is left-handed: when the camera's frame is right-handed the whole scene is
mirrored in x (and kept as is otherwise), and face winding follows pbrt's rule for
the facing of geometric normals, so glass, one-sided lights and media see the same
inside and outside.

Scene files are data: nothing in them is executed.
"""

import gzip
import math
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

WARNED = set()


def warn(kind, detail=""):
    if kind not in WARNED:
        WARNED.add(kind)
        print(f"@@WARN {kind}{': ' + detail if detail else ''}", flush=True)


# ---------------------------------------------------------------- tokens and parameters

TOKEN = re.compile(r'"[^"]*"|\[|\]|#[^\n]*|[^\s\[\]"#]+')

# Positional arguments before the parameter list.
POSITIONAL = {
    "Identity": 0, "WorldBegin": 0, "WorldEnd": 0, "AttributeBegin": 0, "AttributeEnd": 0,
    "TransformBegin": 0, "TransformEnd": 0, "ReverseOrientation": 0, "ObjectEnd": 0,
    "Translate": 3, "Scale": 3, "Rotate": 4, "LookAt": 9, "Transform": 16, "ConcatTransform": 16,
    "CoordinateSystem": 1, "CoordSysTransform": 1, "ObjectBegin": 1, "ObjectInstance": 1,
    "Include": 1, "Import": 1, "NamedMaterial": 1, "ColorSpace": 1, "ActiveTransform": 1,
    "TransformTimes": 2, "Camera": 1, "Film": 1, "Sampler": 1, "Integrator": 1, "PixelFilter": 1,
    "Accelerator": 1, "Shape": 1, "Material": 1, "LightSource": 1, "AreaLightSource": 1,
    "MakeNamedMaterial": 1, "MakeNamedMedium": 1, "Texture": 3, "Attribute": 1, "Option": 0,
    "MediumInterface": -1,
}


def tokenize(text):
    for t in TOKEN.findall(text):
        if not t.startswith("#"):
            yield t


def is_string(t):
    return len(t) >= 2 and t[0] == '"' and t[-1] == '"'


def unq(t):
    return t[1:-1] if is_string(t) else t


def number(t):
    try:
        return float(t)
    except ValueError:
        warn("bad number in scene file", t)
        return None


class Params(dict):
    """name -> (type, [values]); values are floats, strings or bools."""

    def get(self, name, default=None):
        v = dict.get(self, name)
        if v is None:
            return default
        typ, vals = v
        if typ in ("float", "integer", "bool", "string", "texture") and len(vals) == 1:
            return vals[0]
        return vals

    def typ(self, name):
        v = dict.get(self, name)
        return v[0] if v else None


def parse_value(typ, raw):
    out = []
    for t in raw:
        if typ in ("string", "texture"):
            out.append(unq(t))
        elif typ == "bool":
            out.append(unq(t) == "true")
        elif typ == "spectrum" and is_string(t):
            out.append(unq(t))
        else:
            x = number(t)
            if x is not None:
                out.append(x)
    return out


class Reader:
    """Directives of a scene file and the files it includes, as
    (name, positional args, Params), relative paths resolved against the main
    file's directory (pbrt-v4's search directory)."""

    def __init__(self, path):
        self.base = Path(path).resolve().parent

    def directives(self, path):
        toks = list(tokenize(Path(path).read_text(errors="replace")))
        i, n = 0, len(toks)
        while i < n:
            name = toks[i]
            i += 1
            if is_string(name) or name in "[]":
                warn("stray token in scene file", name)
                continue
            npos = POSITIONAL.get(name)
            if npos is None:
                warn(f"unknown directive {name}")
                npos = 0
            args = []
            if name == "Option":
                args = [toks[i], toks[i + 1]]
                i += 2
                yield name, args, Params()
                continue
            if npos < 0:  # MediumInterface: one or two names
                while i < n and is_string(toks[i]) and len(args) < 2:
                    args.append(unq(toks[i]))
                    i += 1
            else:
                bracket = i < n and toks[i] == "[" and npos > 1
                if bracket:
                    i += 1
                while len(args) < npos and i < n:
                    t = toks[i]
                    i += 1
                    if t in "[]":
                        continue
                    args.append(unq(t) if is_string(t) else number(t))
                if bracket and i < n and toks[i] == "]":
                    i += 1
            params = Params()
            while i < n and is_string(toks[i]) and " " in unq(toks[i]).strip():
                typ, pname = unq(toks[i]).split()[:2]
                i += 1
                raw = []
                if i < n and toks[i] == "[":
                    i += 1
                    while i < n and toks[i] != "]":
                        raw.append(toks[i])
                        i += 1
                    i += 1
                elif i < n:
                    raw.append(toks[i])
                    i += 1
                params[pname] = (typ, parse_value(typ, raw))
            if name in ("Include", "Import"):
                yield from self.directives(self.base / args[0])
            else:
                yield name, args, params


# ---------------------------------------------------------------- transforms

def translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def scale(x, y, z):
    return np.diag([x, y, z, 1.0])


def rotate(deg, x, y, z):
    a = np.array([x, y, z], float)
    a /= np.linalg.norm(a)
    s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
    x, y, z = a
    m = np.eye(4)
    m[:3, :3] = [[x * x + (1 - x * x) * c, x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                 [x * y * (1 - c) + z * s, y * y + (1 - y * y) * c, y * z * (1 - c) - x * s],
                 [x * z * (1 - c) - y * s, y * z * (1 - c) + x * s, z * z + (1 - z * z) * c]]
    return m


def look_at(e, l, u):
    """pbrt-v4 LookAt: camera-from-world."""
    e, l, u = (np.array(v, float) for v in (e, l, u))
    d = l - e
    d /= np.linalg.norm(d)
    r = np.cross(u / np.linalg.norm(u), d)
    r /= np.linalg.norm(r)
    nu = np.cross(d, r)
    w = np.eye(4)
    w[:3, 0], w[:3, 1], w[:3, 2], w[:3, 3] = r, nu, d, e
    return np.linalg.inv(w)


# ---------------------------------------------------------------- colours and spectra

# RGB approximations of pbrt's named spectra (metals: eta, k at roughly 650, 550,
# 450 nm; glasses: index at 550 nm).
NAMED = {
    "metal-Au-eta": (0.143, 0.374, 1.442), "metal-Au-k": (3.983, 2.385, 1.603),
    "metal-Ag-eta": (0.155, 0.117, 0.138), "metal-Ag-k": (4.828, 3.122, 2.147),
    "metal-Cu-eta": (0.200, 0.924, 1.102), "metal-Cu-k": (3.912, 2.452, 2.142),
    "metal-Al-eta": (1.657, 0.880, 0.521), "metal-Al-k": (9.224, 6.270, 4.837),
    "metal-CuZn-eta": (0.444, 0.527, 1.094), "metal-CuZn-k": (3.695, 2.765, 1.829),
    "metal-MgO-eta": (1.732, 1.739, 1.756), "metal-MgO-k": (0.0, 0.0, 0.0),
    "metal-TiO2-eta": (2.739, 2.902, 3.183), "metal-TiO2-k": (0.0, 0.0, 0.0),
    "glass-BK7": (1.5168,) * 3, "glass-BAF10": (1.6700,) * 3, "glass-FK51A": (1.4866,) * 3,
    "glass-LASF9": (1.8503,) * 3, "glass-F5": (1.6034,) * 3, "glass-F10": (1.6200,) * 3,
    "glass-F11": (1.6211,) * 3, "glass-SF5": (1.6727,) * 3, "glass-SF10": (1.7283,) * 3,
    "glass-SF11": (1.7847,) * 3,
}

# Jensen et al. 2001 (pbrt's named media), sigma'_s and sigma_a in mm^-1.
NAMED_MEDIA = {
    "Apple": ((2.29, 2.39, 1.97), (0.0030, 0.0034, 0.046)),
    "Chicken1": ((0.15, 0.21, 0.38), (0.015, 0.077, 0.19)),
    "Chicken2": ((0.19, 0.25, 0.32), (0.018, 0.088, 0.20)),
    "Cream": ((7.38, 5.47, 3.15), (0.0002, 0.0028, 0.0163)),
    "Ketchup": ((0.18, 0.07, 0.03), (0.061, 0.97, 1.45)),
    "Marble": ((2.19, 2.62, 3.00), (0.0021, 0.0041, 0.0071)),
    "Potato": ((0.68, 0.70, 0.55), (0.0024, 0.0090, 0.12)),
    "Skimmilk": ((0.70, 1.22, 1.90), (0.0014, 0.0025, 0.0142)),
    "Skin1": ((0.74, 0.88, 1.01), (0.032, 0.17, 0.48)),
    "Skin2": ((1.09, 1.59, 1.79), (0.013, 0.070, 0.145)),
    "Spectralon": ((11.6, 20.4, 14.9), (0.00, 0.00, 0.00)),
    "Wholemilk": ((2.55, 3.21, 3.77), (0.0011, 0.0024, 0.014)),
}


def spectrum_rgb(vals, default=(0.5, 0.5, 0.5)):
    """RGB of a pbrt "spectrum" value: a named spectrum, one constant, or
    wavelength-value pairs (averaged over 600-700, 500-600, 400-500 nm)."""
    if not vals:
        return default
    if isinstance(vals[0], str):
        if vals[0] in NAMED:
            return NAMED[vals[0]]
        warn("unknown named spectrum", vals[0])
        return default
    if len(vals) == 1:
        return (vals[0],) * 3
    lam, v = np.array(vals[0::2]), np.array(vals[1::2])
    out = []
    for lo, hi in ((600, 700), (500, 600), (400, 500)):
        xs = np.linspace(lo, hi, 21)
        out.append(float(np.interp(xs, lam, v).mean()))
    return tuple(out)


def value_rgb(params, name, default):
    """A colour parameter given as rgb, spectrum or blackbody (blackbody: None and
    the temperature separately, see blackbody_of)."""
    t = params.typ(name)
    if t is None:
        return default
    v = params.get(name)
    if t in ("rgb", "color"):
        return tuple(v[:3])
    if t == "spectrum":
        return spectrum_rgb(v if isinstance(v, list) else [v], default)
    if t == "float":
        return (v,) * 3
    if t == "blackbody":
        return None
    return default


def spectrum_at_550(params, name, default):
    t = params.typ(name)
    if t is None:
        return default
    v = params.get(name)
    if t == "float":
        return v
    v = v if isinstance(v, list) else [v]
    if isinstance(v[0], str):
        return NAMED.get(v[0], (default,) * 3)[1]
    if len(v) == 1:
        return v[0]
    if len(v) > 2:
        warn("dispersion dropped (eta taken at 550 nm)")
    return float(np.interp(550.0, v[0::2], v[1::2]))


# ---------------------------------------------------------------- PLY

PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4",
             "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path):
    """Vertices (n,3), faces (list of index arrays by size), normals or None, uv or None."""
    data = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        data = gzip.decompress(data)
    end = data.index(b"end_header") + len(b"end_header")
    while data[end:end + 1] in (b"\r", b"\n"):
        end += 1
        if data[end - 1:end] == b"\n":
            break
    header = data[:end].decode("ascii", "replace").splitlines()
    fmt, elements = None, []
    for line in header:
        w = line.split()
        if not w:
            continue
        if w[0] == "format":
            fmt = w[1]
        elif w[0] == "element":
            elements.append([w[1], int(w[2]), []])
        elif w[0] == "property":
            if w[1] == "list":
                elements[-1][2].append((w[4], "list", PLY_TYPES[w[2]], PLY_TYPES[w[3]]))
            else:
                elements[-1][2].append((w[2], PLY_TYPES[w[1]]))
    body = data[end:]
    if fmt == "ascii":
        return _ply_ascii(body.decode("ascii", "replace").split(), elements)
    bo = "<" if fmt == "binary_little_endian" else ">"
    off = 0
    verts = faces = None
    for name, count, props in elements:
        if all(len(p) == 2 for p in props):
            dt = np.dtype([(p[0], bo + p[1]) for p in props])
            arr = np.frombuffer(body, dt, count, off)
            off += dt.itemsize * count
            if name == "vertex":
                verts = arr
            continue
        # A list property (faces): fast path when every list has the same length.
        lp = next(p for p in props if len(p) == 4)
        before = [p for p in props[:props.index(lp)]]
        after = [p for p in props[props.index(lp) + 1:]]
        pre = sum(np.dtype(p[1]).itemsize for p in before)
        ct = np.dtype(bo + lp[2])
        k = int(np.frombuffer(body, ct, 1, off + pre)[0]) if count else 0
        dt = np.dtype([(f"b{i}", bo + p[1]) for i, p in enumerate(before)] + [("n", bo + lp[2]),
                      ("idx", bo + lp[3], (k,))] + [(f"a{i}", bo + p[1]) for i, p in enumerate(after)])
        arr = np.frombuffer(body, dt, count, off) if count * dt.itemsize <= len(body) - off else None
        if arr is not None and np.all(arr["n"] == k):
            off += dt.itemsize * count
            if name == "face":
                faces = {k: arr["idx"].astype(np.int64)}
            continue
        # Mixed sizes: walk the records.
        it = np.dtype(bo + lp[3])
        by = {}
        for _ in range(count):
            off += pre
            m = int(np.frombuffer(body, ct, 1, off)[0])
            off += ct.itemsize
            by.setdefault(m, []).append(np.frombuffer(body, it, m, off))
            off += it.itemsize * m + sum(np.dtype(p[1]).itemsize for p in after)
        if name == "face":
            faces = {m: np.array(v, np.int64) for m, v in by.items()}
    return _ply_arrays(verts, faces)


def _ply_ascii(words, elements):
    pos, verts, faces = 0, None, None
    for name, count, props in elements:
        if all(len(p) == 2 for p in props):
            k = len(props)
            arr = np.array(words[pos:pos + k * count], float).reshape(count, k)
            pos += k * count
            if name == "vertex":
                verts = np.zeros(count, [(p[0], "f8") for p in props])
                for j, p in enumerate(props):
                    verts[p[0]] = arr[:, j]
            continue
        by = {}
        li = next(i for i, p in enumerate(props) if len(p) == 4)
        for _ in range(count):
            for i, p in enumerate(props):
                if i == li:
                    m = int(words[pos])
                    by.setdefault(m, []).append([int(x) for x in words[pos + 1:pos + 1 + m]])
                    pos += 1 + m
                else:
                    pos += 1
        if name == "face":
            faces = {m: np.array(v, np.int64) for m, v in by.items()}
    return _ply_arrays(verts, faces)


def _ply_arrays(verts, faces):
    names = verts.dtype.names
    P = np.stack([verts["x"], verts["y"], verts["z"]], 1).astype(np.float64)
    N = np.stack([verts["nx"], verts["ny"], verts["nz"]], 1).astype(np.float64) if "nx" in names else None
    uv = None
    for a, b in (("u", "v"), ("s", "t"), ("texture_u", "texture_v"), ("texture_s", "texture_t")):
        if a in names and b in names:
            uv = np.stack([verts[a], verts[b]], 1).astype(np.float64)
            break
    return P, faces or {}, N, uv


# ---------------------------------------------------------------- scene state

class State:
    def __init__(self):
        self.ctm = np.eye(4)
        self.material = ("anon", 0)
        self.area = None
        self.reverse = False
        self.inside = ""
        self.outside = ""

    def copy(self):
        s = State()
        s.__dict__.update(self.__dict__)
        s.ctm = self.ctm.copy()
        return s


class Converter:
    def __init__(self, path, out, max_spp, vdb_dir=None):
        self.path = Path(path).resolve()
        self.vdb_dir = Path(vdb_dir).resolve() if vdb_dir else None
        self.grid_volumes = {}        # medium name -> Blender volume object
        self.out = Path(out).resolve()
        self.max_spp = max_spp
        self.base = self.path.parent
        self.st = State()
        self.stack = []
        self.tstack = []
        self.named_coords = {}
        self.textures = {}            # name -> (class, kind, Params)
        self.named_materials = {}     # name -> Params
        self.anon_materials = {0: Params({"type": ("string", ["diffuse"])})}
        self.media = {}               # name -> (Params, ctm)
        self.objects = {}             # instance name -> list of (mesh, material)
        self.current_object = None
        self.camera = None            # (Params, camera-from-world, type)
        self.film = Params()
        self.sampler = Params()
        self.integrator = Params()
        self.lights = []              # (type, Params, ctm)
        self.shapes = []              # (type, Params, State)
        self.mat_cache = {}
        self.G = np.eye(4)

    # -- parsing

    def run(self):
        for name, args, params in Reader(self.path).directives(self.path):
            getattr(self, "d_" + name, self.d_unknown)(name, args, params)

    def d_unknown(self, name, args, params):
        warn(f"directive {name} ignored")

    def d_Identity(self, *_):
        self.st.ctm = np.eye(4)

    def d_Translate(self, n, a, p):
        self.st.ctm = self.st.ctm @ translate(*a)

    def d_Scale(self, n, a, p):
        self.st.ctm = self.st.ctm @ scale(*a)

    def d_Rotate(self, n, a, p):
        self.st.ctm = self.st.ctm @ rotate(*a)

    def d_LookAt(self, n, a, p):
        self.st.ctm = self.st.ctm @ look_at(a[0:3], a[3:6], a[6:9])

    def d_Transform(self, n, a, p):
        self.st.ctm = np.array(a, float).reshape(4, 4).T

    def d_ConcatTransform(self, n, a, p):
        self.st.ctm = self.st.ctm @ np.array(a, float).reshape(4, 4).T

    def d_CoordinateSystem(self, n, a, p):
        self.named_coords[a[0]] = self.st.ctm.copy()

    def d_CoordSysTransform(self, n, a, p):
        if a[0] in self.named_coords:
            self.st.ctm = self.named_coords[a[0]].copy()
        else:
            warn("unknown coordinate system", a[0])

    def d_ActiveTransform(self, *_):
        warn("motion blur (ActiveTransform) ignored")

    def d_TransformTimes(self, *_):
        pass

    def d_ReverseOrientation(self, *_):
        self.st.reverse = not self.st.reverse

    def d_AttributeBegin(self, *_):
        self.stack.append(self.st.copy())

    def d_AttributeEnd(self, *_):
        if self.stack:
            self.st = self.stack.pop()

    def d_TransformBegin(self, *_):
        self.tstack.append(self.st.ctm.copy())

    def d_TransformEnd(self, *_):
        if self.tstack:
            self.st.ctm = self.tstack.pop()

    def d_Camera(self, n, a, p):
        self.camera = (p, self.st.ctm.copy(), a[0])
        self.named_coords["camera"] = np.linalg.inv(self.st.ctm)

    def d_Film(self, n, a, p):
        self.film = p

    def d_Sampler(self, n, a, p):
        self.sampler = p

    def d_Integrator(self, n, a, p):
        self.integrator = p
        if a[0] not in ("volpath", "path", "bdpt", "sppm", "mlt", "simplepath"):
            warn(f"integrator {a[0]}: Cycles path tracing used")

    def d_PixelFilter(self, *_):
        pass

    def d_Accelerator(self, *_):
        pass

    def d_ColorSpace(self, *_):
        warn("ColorSpace ignored (sRGB primaries assumed)")

    def d_Option(self, *_):
        pass

    def d_Attribute(self, *_):
        warn("Attribute defaults ignored")

    def d_WorldBegin(self, *_):
        self.st.ctm = np.eye(4)
        self.named_coords["world"] = np.eye(4)

    def d_WorldEnd(self, *_):
        pass

    def d_MakeNamedMaterial(self, n, a, p):
        self.named_materials[a[0]] = p

    def d_NamedMaterial(self, n, a, p):
        self.st.material = ("named", a[0])

    def d_Material(self, n, a, p):
        q = Params(p)
        q["type"] = ("string", [a[0]])
        k = len(self.anon_materials)
        self.anon_materials[k] = q
        self.st.material = ("anon", k)

    def d_Texture(self, n, a, p):
        self.textures[a[0]] = (a[2], a[1], p)

    def d_MakeNamedMedium(self, n, a, p):
        self.media[a[0]] = (p, self.st.ctm.copy())

    def d_MediumInterface(self, n, a, p):
        self.st.inside = a[0] if a else ""
        self.st.outside = a[1] if len(a) > 1 else self.st.inside

    def d_LightSource(self, n, a, p):
        self.lights.append((a[0], p, self.st.ctm.copy()))

    def d_AreaLightSource(self, n, a, p):
        if a[0] != "diffuse":
            warn(f"area light {a[0]} treated as diffuse")
        self.st.area = p

    def d_Shape(self, n, a, p):
        rec = (a[0], p, self.st.copy())
        if self.current_object is not None:
            self.objects[self.current_object].append(rec)
        else:
            self.shapes.append(rec)

    def d_ObjectBegin(self, n, a, p):
        self.stack.append(self.st.copy())
        self.current_object = a[0]
        self.objects[a[0]] = []

    def d_ObjectEnd(self, *_):
        self.current_object = None
        if self.stack:
            self.st = self.stack.pop()

    def d_ObjectInstance(self, n, a, p):
        for typ, sp, s in self.objects.get(a[0], []):
            s2 = s.copy()
            s2.ctm = self.st.ctm @ s.ctm
            self.shapes.append((typ, sp, s2))

    # -- building

    def build(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        self.scene = sc
        sc.render.engine = "CYCLES"
        self._camera(sc)
        self._render_settings(sc)
        self._world(sc)
        for i, (typ, p, s) in enumerate(self.shapes):
            self._shape(sc, i, typ, p, s)
        for typ, p, ctm in self.lights:
            if typ != "infinite":
                self._light(sc, typ, p, ctm)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(self.out))
        print(f"@@DONE {len(self.shapes)} shapes, {len(bpy.data.materials)} materials -> {self.out}")

    def _camera(self, sc):
        if self.camera is None:
            raise SystemExit("pbrt_to_blend: no Camera directive")
        p, cfw, typ = self.camera
        c2w = np.linalg.inv(cfw)
        R = c2w[:3, :3]
        self.G = np.diag([-1.0, 1.0, 1.0, 1.0]) if np.linalg.det(R) > 0 else np.eye(4)
        G3 = self.G[:3, :3]
        cols = [G3 @ R[:, 0], G3 @ R[:, 1], -(G3 @ R[:, 2])]
        M = np.eye(4)
        for j in range(3):
            M[:3, j] = cols[j] / np.linalg.norm(cols[j])
        M[:3, 3] = G3 @ c2w[:3, 3]
        cam = bpy.data.cameras.new("Camera")
        ob = bpy.data.objects.new("Camera", cam)
        sc.collection.objects.link(ob)
        sc.camera = ob
        ob.matrix_world = Matrix(M.tolist())
        xres = int(self.film.get("xresolution", 1280))
        yres = int(self.film.get("yresolution", 720))
        sc.render.resolution_x, sc.render.resolution_y = xres, yres
        sc.render.resolution_percentage = 100
        if typ == "realistic":
            warn("realistic camera: perspective used")
        if typ == "orthographic":
            cam.type = "ORTHO"
            sw = p.get("screenwindow", None)
            cam.ortho_scale = 2.0 * max(xres, yres) / min(xres, yres) if sw is None else max(
                sw[1] - sw[0], sw[3] - sw[2])
        elif typ == "spherical":
            cam.type = "PANO"
            try:
                cam.panorama_type = "EQUIRECTANGULAR"
            except (AttributeError, TypeError):
                cam.cycles.panorama_type = "EQUIRECTANGULAR"
        else:
            fov = math.radians(p.get("fov", 90.0))
            cam.lens_unit = "FOV"
            if xres >= yres:
                cam.sensor_fit = "VERTICAL"
                cam.angle_y = fov
            else:
                cam.sensor_fit = "HORIZONTAL"
                cam.angle_x = fov
            r = p.get("lensradius", 0.0)
            if r > 0.0:
                cam.dof.use_dof = True
                cam.dof.focus_distance = p.get("focaldistance", 1e6)
                cam.dof.aperture_fstop = 0.5 * cam.lens * 1e-3 / r
        if self.film.get("cropwindow") is not None:
            warn("cropwindow ignored (full frame rendered)")
        cam.clip_start = 1e-3
        cam.clip_end = 1e6

    def _render_settings(self, sc):
        cy = sc.cycles
        spp = int(self.sampler.get("pixelsamples", 16))
        cy.samples = min(spp, self.max_spp) if self.max_spp else spp
        cy.use_adaptive_sampling = False
        cy.use_denoising = False
        d = int(self.integrator.get("maxdepth", 5))
        cy.max_bounces = d
        cy.diffuse_bounces = cy.glossy_bounces = cy.transmission_bounces = cy.volume_bounces = d
        cy.transparent_max_bounces = 64
        cy.caustics_reflective = cy.caustics_refractive = True
        cy.blur_glossy = 0.0
        cy.sample_clamp_direct = 0.0
        mc = self.film.get("maxcomponentvalue")
        cy.sample_clamp_indirect = float(mc) if mc else 0.0
        iso = self.film.get("iso", 100.0)
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = math.log2(iso / 100.0) + math.log2(self.film.get("exposuretime", 1.0))
        for k in ("sensor", "whitebalance"):
            if self.film.get(k) is not None:
                warn(f"film {k} ignored")

    # -- world and lights

    def _world(self, sc):
        w = bpy.data.worlds.new("World")
        sc.world = w
        w.use_nodes = True
        nt = w.node_tree
        bg = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0, 0, 0, 1)
        infinite = [l for l in self.lights if l[0] == "infinite"]
        if len(infinite) > 1:
            warn("several infinite lights: the first is used")
        if not infinite:
            return
        _, p, ctm = infinite[0]
        s = p.get("scale", 1.0)
        if p.get("illuminance") is not None:
            warn("infinite light illuminance ignored (scale used)")
        fn = p.get("filename") or p.get("mapname")
        if fn:
            img = self._equirect(self.base / fn, ctm)
            tex = nt.nodes.new("ShaderNodeTexEnvironment")
            tex.image = img
            nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        else:
            L = value_rgb(p, "L", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0)
            bg.inputs["Color"].default_value = (*L, 1.0)
        bg.inputs["Strength"].default_value = s

    def _equirect(self, src, ctm):
        """pbrt's equal-area octahedral square map resampled to an equirectangular
        image in the converted (Blender) world, written next to the .blend."""
        import OpenImageIO as oiio
        inp = oiio.ImageInput.open(str(src))
        if inp is None:
            raise SystemExit(f"pbrt_to_blend: cannot read {src}")
        spec = inp.spec()
        sq = np.asarray(inp.read_image(0, 0, 0, 3, oiio.FLOAT), np.float32).reshape(spec.height, spec.width, 3)
        inp.close()
        n = spec.width
        if spec.width != spec.height:
            warn("infinite light image is not square: treated as equirectangular")
            img = bpy.data.images.load(str(src))
            return img
        W, H = 2 * n, n
        u = (np.arange(W) + 0.5) / W
        v = 1.0 - (np.arange(H) + 0.5) / H
        phi = math.pi - 2.0 * math.pi * u
        el = math.pi * (v - 0.5)
        ce = np.cos(el)[:, None]
        d = np.stack([ce * np.cos(phi)[None, :], ce * np.sin(phi)[None, :],
                      np.broadcast_to(np.sin(el)[:, None], (H, W))], -1)
        dw = d @ self.G[:3, :3].T                     # pbrt world
        Linv = np.linalg.inv(ctm[:3, :3])
        dl = dw @ Linv.T
        dl /= np.linalg.norm(dl, axis=-1, keepdims=True)
        x, y, z = np.abs(dl[..., 0]), np.abs(dl[..., 1]), np.abs(dl[..., 2])
        r = np.sqrt(np.maximum(1.0 - z, 0.0))
        a, b = np.maximum(x, y), np.minimum(x, y)
        b = np.where(a == 0, 0.0, b / np.where(a == 0, 1.0, a))
        ph = np.arctan(b) * 2.0 / math.pi
        ph = np.where(x < y, 1.0 - ph, ph)
        vv = ph * r
        uu = r - vv
        neg = dl[..., 2] < 0
        uu, vv = np.where(neg, 1.0 - vv, uu), np.where(neg, 1.0 - uu, vv)
        uu = np.copysign(uu, dl[..., 0])
        vv = np.copysign(vv, dl[..., 1])
        px = 0.5 * (uu + 1.0) * n - 0.5
        py = 0.5 * (vv + 1.0) * n - 0.5
        x0 = np.clip(np.floor(px).astype(int), 0, n - 1)
        y0 = np.clip(np.floor(py).astype(int), 0, n - 1)
        x1, y1 = np.clip(x0 + 1, 0, n - 1), np.clip(y0 + 1, 0, n - 1)
        fx = np.clip(px - x0, 0.0, 1.0)[..., None]
        fy = np.clip(py - y0, 0.0, 1.0)[..., None]
        out = ((sq[y0, x0] * (1 - fx) + sq[y0, x1] * fx) * (1 - fy) +
               (sq[y1, x0] * (1 - fx) + sq[y1, x1] * fx) * fy).astype(np.float32)
        dst = self.out.parent / "textures" / (Path(src).stem + "_equirect.exr")
        dst.parent.mkdir(parents=True, exist_ok=True)
        o = oiio.ImageOutput.create(str(dst))
        o.open(str(dst), oiio.ImageSpec(W, H, 3, oiio.FLOAT))  # half would turn a bright sun into inf
        o.write_image(np.ascontiguousarray(out))
        o.close()
        img = bpy.data.images.load(str(dst))
        img.colorspace_settings.name = "Linear Rec.709"
        return img

    def _light(self, sc, typ, p, ctm):
        T = self.G @ ctm
        s = p.get("scale", 1.0)
        col = value_rgb(p, "L" if typ == "distant" else "I", (1.0, 1.0, 1.0))
        if col is None:
            warn("blackbody on a lamp: white used")
            col = (1.0, 1.0, 1.0)
        m = max(col) or 1.0
        if typ == "distant":
            fr = np.array(p.get("from", [0, 0, 0]), float)
            to = np.array(p.get("to", [0, 0, 1]), float)
            d = T[:3, :3] @ (to - fr)
            ld = bpy.data.lights.new("Sun", "SUN")
            ld.angle = 0.0
            ld.energy = s * m
            rot = _frame_from_z(-d / np.linalg.norm(d))
            pos = np.zeros(3)
        elif typ in ("point", "spot"):
            fr = np.array(p.get("from", [0, 0, 0]), float)
            pos = (T @ np.append(fr, 1.0))[:3]
            # Cycles: radiant intensity of a point light of power P is P / (4 pi).
            ld = bpy.data.lights.new(typ, "SPOT" if typ == "spot" else "POINT")
            ld.energy = s * m * 4.0 * math.pi
            ld.shadow_soft_size = 0.0
            rot = np.eye(3)
            if typ == "spot":
                to = np.array(p.get("to", [0, 0, 1]), float)
                d = T[:3, :3] @ (to - fr)
                rot = _frame_from_z(-d / np.linalg.norm(d))
                cone = p.get("coneangle", 30.0)
                delta = p.get("conedelta", 5.0)
                ld.spot_size = math.radians(2.0 * cone)
                ld.spot_blend = min(max(delta / cone, 0.0), 1.0)
            warn("point/spot light units are approximate")
        else:
            warn(f"light {typ} skipped")
            return
        ld.color = tuple(c / m for c in col)
        ob = bpy.data.objects.new(ld.name, ld)
        M = np.eye(4)
        M[:3, :3] = rot
        M[:3, 3] = pos
        ob.matrix_world = Matrix(M.tolist())
        sc.collection.objects.link(ob)

    # -- shapes

    def _grid_volume(self, sc, name, p, ctm):
        """A nanovdb medium as a Blender volume object. Cycles reads OpenVDB,
        so the grids come from <stem>.vdb next to the .nvdb (or in --vdb DIR).
        pbrt's medium is sigma_a d, sigma_s d and emission sigma_a Le(T) with
        Le = Lescale * blackbody(T) normalised to its peak, T = (temperature
        - offset) * scale (no emission at or below 100 K). A Blender volume
        shader cannot reproduce pbrt's peak-normalised blackbody, so the
        emission coefficients are baked per voxel into three float grids
        (emission_r/g/b, linear Rec.709) of a new OpenVDB file beside the
        .blend; Attribute nodes read them. Baking the product of density and
        temperature per voxel differs from pbrt (which interpolates the two
        grids separately and multiplies) by the interpolation of a product.
        Returns the object, or None."""
        import openvdb
        src = Path(p.get("filename", ""))
        stem = src.stem
        cands = [self.base / src.with_suffix(".vdb")]
        if self.vdb_dir:
            cands.insert(0, self.vdb_dir / (stem + ".vdb"))
        vdb = next((c for c in cands if c.is_file()), None)
        if vdb is None:
            warn("nanovdb medium skipped", f"no OpenVDB copy of {src.name} (looked for "
                 + ", ".join(str(c) for c in cands) + "; pass --vdb DIR)")
            return None
        dname = p.get("gridname", "density")
        tname = p.get("temperaturename", "temperature")
        grids = {g.name: g for g in openvdb.readAll(str(vdb))[0]}
        if dname not in grids:
            warn("nanovdb medium skipped", f"{vdb.name} has no {dname} grid")
            return None

        def dense(g):
            lo, hi = g.evalActiveVoxelBoundingBox()
            a = np.zeros([h - l + 1 for l, h in zip(lo, hi)], np.float32)
            g.copyToArray(a, ijk=lo)
            return a, tuple(lo)

        scale = p.get("scale", 1.0)
        sa = [scale * x for x in value_rgb(p, "sigma_a", (1.0, 1.0, 1.0))]
        ss = [scale * x for x in value_rgb(p, "sigma_s", (1.0, 1.0, 1.0))]
        dg = grids[dname]
        out_grids = [dg]
        les = p.get("Lescale", 1.0)
        emissive = tname in grids and les > 0
        if emissive:
            d, dlo = dense(dg)
            t, tlo = dense(grids[tname])
            # Temperature on the density's index box (zero where inactive).
            tb = np.zeros_like(d)
            o = [b - a for a, b in zip(dlo, tlo)]
            src_sl, dst_sl = [], []
            for k in range(3):
                a0, a1 = max(o[k], 0), min(o[k] + t.shape[k], d.shape[k])
                dst_sl.append(slice(a0, a1))
                src_sl.append(slice(a0 - o[k], a1 - o[k]))
            tb[tuple(dst_sl)] = t[tuple(src_sl)]
            off = p.get("temperatureoffset", p.get("temperaturecutoff", 0.0))
            T = (tb - off) * p.get("temperaturescale", 1.0)
            ts = np.linspace(100.0, max(float(T.max()), 101.0), 2048)
            rgb = blackbody_rgb_peak(ts)
            hot = T > 100.0
            for c, cname in enumerate("rgb"):
                e = np.zeros_like(d)
                e[hot] = sa[c] * les * d[hot] * np.interp(T[hot], ts, rgb[:, c])
                g = openvdb.FloatGrid()
                g.copyFromArray(e, ijk=dlo, tolerance=0.0)
                g.name = "emission_" + cname
                g.transform = dg.transform
                out_grids.append(g)
            warn("nanovdb emission baked per voxel", "density times temperature emission is "
                 "interpolated as one grid; pbrt interpolates the two and multiplies")
        dst = self.out.parent / "volumes" / (stem + "_cycles.vdb")
        dst.parent.mkdir(parents=True, exist_ok=True)
        openvdb.write(str(dst), grids=out_grids)

        vd = bpy.data.volumes.new(f"{name}")
        vd.filepath = str(dst)
        # pbrt's coefficients are per unit of render-space length: World
        # space (Object space would rescale them by the object's scale).
        vd.render.space = "WORLD"
        ob = bpy.data.objects.new(vd.name, vd)
        sc.collection.objects.link(ob)
        ob.matrix_world = Matrix((self.G @ ctm).tolist())
        mat = bpy.data.materials.new(f"medium_{name}")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        b = NodeBuilder(self, nt)
        out = b.node("ShaderNodeOutputMaterial")
        vc = b.node("ShaderNodeVolumeCoefficients")
        da = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name=dname)
        for sock, coef in (("Absorption Coefficients", sa), ("Scatter Coefficients", ss)):
            m = b.node("ShaderNodeVectorMath", operation="SCALE")
            m.inputs[0].default_value = coef
            b.link(da.outputs["Fac"], m.inputs["Scale"])
            b.link(m.outputs[0], vc.inputs[sock])
        if "Anisotropy" in vc.inputs:
            vc.inputs["Anisotropy"].default_value = p.get("g", 0.0)
        if emissive:
            cx = b.node("ShaderNodeCombineXYZ")
            for k, cname in enumerate("rgb"):
                a = b.node("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="emission_" + cname)
                b.link(a.outputs["Fac"], cx.inputs[k])
            b.link(cx.outputs[0], vc.inputs["Emission Coefficients"])
        b.link(vc.outputs[0], out.inputs["Volume"])
        vd.materials.append(mat)
        return ob

    def _material_params(self, s):
        kind, key = s.material
        params = self.named_materials.get(key) if kind == "named" else self.anon_materials.get(key)
        return params

    def _shape(self, sc, i, typ, p, s):
        mp = self._material_params(s)
        if mp is not None and mp.get("type") == "interface" and s.area is None:
            med = self.media.get(s.inside)
            if med is not None and med[0].get("type") == "nanovdb":
                # The grid is the medium; its boundary shape is not needed
                # (density is zero outside the grid in Cycles and pbrt alike).
                if s.inside not in self.grid_volumes:
                    self.grid_volumes[s.inside] = self._grid_volume(sc, s.inside, *med)
                return
            if med is None or med[0].get("type", "homogeneous") != "homogeneous":
                # Only a medium boundary, and its medium is not converted: an
                # empty material would be an opaque black surface in Cycles.
                warn("interface shape without a converted medium skipped")
                return
        geo = self._geometry(typ, p, s)
        if geo is None:
            return
        P, faces, N, uv, smooth = geo
        T = self.G @ s.ctm
        swaps = np.linalg.det(s.ctm[:3, :3]) < 0
        Pw = (np.c_[P, np.ones(len(P))] @ T.T)[:, :3]
        Nw = None
        if N is not None:
            Nw = N @ np.linalg.inv(T[:3, :3])     # inverse transpose, applied to rows
            Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-20)
            if s.reverse:
                Nw = -Nw
        flip_all = (np.linalg.det(self.G[:3, :3]) * (-1.0 if (s.reverse != swaps) else 1.0)) < 0
        polys = []
        for k, F in faces.items():
            F = F.copy()
            if Nw is not None:
                a, b, c = Pw[F[:, 0]], Pw[F[:, 1]], Pw[F[:, 2]]
                fn = np.cross(b - a, c - a)
                ns = Nw[F].sum(1)
                flip = (fn * ns).sum(1) < 0
            else:
                flip = np.full(len(F), flip_all)
            F[flip] = F[flip][:, ::-1]
            polys.append(F)
        me = _mesh(f"{typ}.{i}", Pw, polys, Nw, uv, smooth)
        mat = self._material(s)
        if mat is not None:
            me.materials.append(mat)
        ob = bpy.data.objects.new(me.name, me)
        sc.collection.objects.link(ob)
        if typ == "loopsubdiv":
            mod = ob.modifiers.new("Subdivision", "SUBSURF")
            mod.levels = mod.render_levels = int(p.get("levels", 3))
            warn("loopsubdiv: Catmull-Clark subdivision used")

    def _geometry(self, typ, p, s):
        if typ in ("trianglemesh", "loopsubdiv"):
            P = np.array(p.get("P"), float).reshape(-1, 3)
            idx = p.get("indices")
            idx = np.arange(len(P)) if idx is None else np.array(idx if isinstance(idx, list) else [idx], np.int64)
            N = np.array(p.get("N"), float).reshape(-1, 3) if p.typ("N") else None
            uv = p.get("uv") if p.typ("uv") else (p.get("st") if p.typ("st") else None)
            uv = np.array(uv, float).reshape(-1, 2) if uv is not None else None
            return P, {3: idx.reshape(-1, 3)}, N, uv, N is not None or typ == "loopsubdiv"
        if typ == "bilinearmesh":
            P = np.array(p.get("P"), float).reshape(-1, 3)
            idx = np.array(p.get("indices"), np.int64).reshape(-1, 4)
            uv = np.array(p.get("uv"), float).reshape(-1, 2) if p.typ("uv") else None
            # pbrt's bilinear patch corners are p00 p10 p01 p11: as a polygon 0 1 3 2.
            return P, {4: idx[:, [0, 1, 3, 2]]}, None, uv, False
        if typ == "plymesh":
            if p.get("displacement") is not None:
                warn("plymesh displacement ignored")
            P, faces, N, uv = read_ply(self.base / p.get("filename"))
            if 4 in faces:
                warn("PLY quads kept as quads (pbrt: bilinear patches)")
            return P, faces, N, uv, N is not None
        if typ == "sphere":
            r = p.get("radius", 1.0)
            if p.get("zmin") is not None or p.get("phimax") is not None:
                warn("partial sphere converted as a full sphere")
            nu, nv = 128, 64
            th = np.linspace(0, math.pi, nv + 1)
            ph = np.linspace(0, 2 * math.pi, nu, endpoint=False)
            T, Ph = np.meshgrid(th, ph, indexing="ij")
            P = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3) * r
            quads = []
            for i in range(nv):
                for j in range(nu):
                    a, b = i * nu + j, i * nu + (j + 1) % nu
                    quads.append([a, a + nu, b + nu, b])
            N = P / r
            uv = np.stack([Ph / (2 * math.pi), 1 - T / math.pi], -1).reshape(-1, 2)
            return P, {4: np.array(quads, np.int64)}, N, uv, True
        if typ == "disk":
            r, h = p.get("radius", 1.0), p.get("height", 0.0)
            if p.get("innerradius", 0.0):
                warn("disk innerradius ignored")
            k = 128
            a = np.linspace(0, 2 * math.pi, k, endpoint=False)
            P = np.r_[[[0.0, 0.0, h]], np.stack([r * np.cos(a), r * np.sin(a), np.full(k, h)], 1)]
            F = np.array([[0, 1 + j, 1 + (j + 1) % k] for j in range(k)], np.int64)
            return P, {3: F}, np.tile([0.0, 0.0, 1.0], (k + 1, 1)), None, True
        warn(f"shape {typ} skipped")
        return None

    # -- materials

    def _material(self, s):
        kind, key = s.material
        params = self._material_params(s)
        if params is None:
            warn("unknown named material", str(key))
            params = Params({"type": ("string", ["diffuse"])})
        area = s.area
        inside = s.inside if s.inside in self.media else ""
        ck = (kind, key, id(area) if area is not None else None, inside)
        if ck in self.mat_cache:
            return self.mat_cache[ck]
        mat = bpy.data.materials.new(f"{key}" if kind == "named" else f"material.{key}")
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        b = NodeBuilder(self, nt)
        surf = b.material(params)
        if area is not None:
            em = b.emission(area)
            surf = b.add(surf, em) if surf is not None else em
        if surf is not None:
            nt.links.new(surf, out.inputs["Surface"])
        if inside:
            vol = b.medium(*self.media[inside])
            if vol is not None:
                nt.links.new(vol, out.inputs["Volume"])
        self.mat_cache[ck] = mat
        return mat


def _frame_from_z(z):
    """A rotation (columns x, y, z) whose local z axis is z. Blender lamps shine
    along their local -z."""
    z = np.asarray(z, float)
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _mesh(name, P, polys, N, uv, smooth):
    me = bpy.data.meshes.new(name)
    sizes = np.concatenate([np.full(len(F), F.shape[1]) for F in polys]) if polys else np.zeros(0, int)
    loops = np.concatenate([F.ravel() for F in polys]) if polys else np.zeros(0, int)
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops.astype(np.int32))
    me.polygons.add(len(sizes))
    starts = np.r_[0, np.cumsum(sizes)[:-1]] if len(sizes) else np.zeros(0, int)
    me.polygons.foreach_set("loop_start", starts.astype(np.int32))
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv[loops].astype(np.float32).ravel())
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(sizes), bool))
    if N is not None:
        me.normals_split_custom_set_from_vertices(N.astype(np.float32).tolist())
    me.update()
    return me


class NodeBuilder:
    """pbrt materials, textures and media as nodes in one material's tree."""

    def __init__(self, conv, nt):
        self.c = conv
        self.nt = nt
        self.tex = {}
        self.uv = None

    def node(self, kind, **props):
        n = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, src, dst):
        self.nt.links.new(src, dst)

    def add(self, a, b):
        n = self.node("ShaderNodeAddShader")
        self.link(a, n.inputs[0])
        self.link(b, n.inputs[1])
        return n.outputs[0]

    def set_input(self, sock, value):
        """value: a node output, a float or an RGB tuple."""
        if hasattr(value, "is_output"):
            self.link(value, sock)
        elif isinstance(value, tuple):
            if sock.type == "RGBA":
                sock.default_value = (*value[:3], 1.0)
            elif sock.type == "VECTOR":
                sock.default_value = value[:3]
            else:
                sock.default_value = sum(value[:3]) / 3.0
        else:
            if sock.type == "RGBA":
                sock.default_value = (value, value, value, 1.0)
            elif sock.type == "VECTOR":
                sock.default_value = (value, value, value)
            else:
                sock.default_value = value

    # -- textures

    def uvmap(self):
        if self.uv is None:
            self.uv = self.node("ShaderNodeUVMap").outputs["UV"]
        return self.uv

    def texture(self, name, want):
        """Output socket of named texture `name` (want: 'color' or 'float')."""
        key = (name, want)
        if key in self.tex:
            return self.tex[key]
        t = self.c.textures.get(name)
        if t is None:
            warn("unknown texture", name)
            return 0.5 if want == "float" else (0.5, 0.5, 0.5)
        cls, kind, p = t
        out = self._texture(cls, kind, p, want)
        self.tex[key] = out
        return out

    def value(self, params, pname, default, want="color"):
        """A material parameter: texture output, float or RGB tuple."""
        t = params.typ(pname)
        if t is None:
            return default
        if t == "texture":
            return self.texture(params.get(pname), want)
        if t == "blackbody":
            n = self.node("ShaderNodeBlackbody")
            n.inputs["Temperature"].default_value = params.get(pname)[0] if isinstance(
                params.get(pname), list) else params.get(pname)
            return n.outputs[0]
        if want == "float":
            v = params.get(pname)
            return float(v[0] if isinstance(v, list) else v) if t == "float" else sum(
                value_rgb(params, pname, (0.5,) * 3)) / 3.0
        return value_rgb(params, pname, default if isinstance(default, tuple) else (default,) * 3)

    def _texture(self, cls, kind, p, want):
        if cls == "imagemap":
            fn = p.get("filename")
            path = (self.c.base / fn).resolve()
            img = bpy.data.images.load(str(path), check_existing=True)
            enc = p.get("encoding", "sRGB")
            ext = path.suffix.lower()
            if ext in (".exr", ".pfm", ".hdr"):
                img.colorspace_settings.name = "Linear Rec.709"
            elif enc == "linear":
                img.colorspace_settings.name = "Non-Color"
            elif isinstance(enc, str) and enc.startswith("gamma"):
                img.colorspace_settings.name = "Non-Color"
                warn("gamma image encoding approximated as linear")
            else:
                img.colorspace_settings.name = "sRGB"
            n = self.node("ShaderNodeTexImage", image=img)
            wrap = p.get("wrap", "repeat")
            n.extension = {"repeat": "REPEAT", "black": "CLIP", "clamp": "EXTEND"}.get(wrap, "REPEAT")
            su, sv = p.get("uscale", 1.0), p.get("vscale", 1.0)
            du, dv = p.get("udelta", 0.0), p.get("vdelta", 0.0)
            vec = self.uvmap()
            if (su, sv, du, dv) != (1.0, 1.0, 0.0, 0.0):
                m = self.node("ShaderNodeMapping")
                m.inputs["Scale"].default_value = (su, sv, 1.0)
                m.inputs["Location"].default_value = (du, dv, 0.0)
                self.link(vec, m.inputs["Vector"])
                vec = m.outputs["Vector"]
            self.link(vec, n.inputs["Vector"])
            out = n.outputs["Color"]
            if want == "float":
                bw = self.node("ShaderNodeRGBToBW")
                self.link(out, bw.inputs[0])
                out = bw.outputs[0]
            sc = p.get("scale", 1.0)
            if p.get("invert", False):
                out = self._invert(out, want)
            if sc != 1.0:
                out = self._mul(out, sc, want)
            return out
        if cls == "scale":
            a = self.value(p, "tex", 1.0, want)
            b = self.value(p, "scale", 1.0, "float" if p.typ("scale") in ("float", None) else want)
            return self._mul(a, b, want)
        if cls == "mix":
            a = self.value(p, "tex1", 0.0, want)
            b = self.value(p, "tex2", 1.0, want)
            f = self.value(p, "amount", 0.5, "float")
            n = self.node("ShaderNodeMix", data_type="RGBA" if want == "color" else "FLOAT")
            ins = [s for s in n.inputs if s.enabled]
            self.set_input(ins[0], f)
            self.set_input(ins[1], a)
            self.set_input(ins[2], b)
            return next(s for s in n.outputs if s.enabled)
        if cls == "constant":
            return self.value(p, "value", 1.0, want)
        if cls == "checkerboard":
            n = self.node("ShaderNodeTexChecker")
            n.inputs["Scale"].default_value = 1.0
            m = self.node("ShaderNodeMapping")
            m.inputs["Scale"].default_value = (p.get("uscale", 1.0), p.get("vscale", 1.0), 1.0)
            self.link(self.uvmap(), m.inputs["Vector"])
            self.link(m.outputs["Vector"], n.inputs["Vector"])
            self.set_input(n.inputs["Color1"], self.value(p, "tex1", 1.0))
            self.set_input(n.inputs["Color2"], self.value(p, "tex2", 0.0))
            return n.outputs["Fac" if want == "float" else "Color"]
        warn(f"texture class {cls}: constant 0.5 used")
        return 0.5 if want == "float" else (0.5, 0.5, 0.5)

    def _mul(self, a, b, want):
        if want == "float":
            n = self.node("ShaderNodeMath", operation="MULTIPLY")
            self.set_input(n.inputs[0], a)
            self.set_input(n.inputs[1], b)
            return n.outputs[0]
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
        ins = [s for s in n.inputs if s.enabled]
        self.set_input(ins[0], 1.0)
        self.set_input(ins[1], a)
        self.set_input(ins[2], b)
        return next(s for s in n.outputs if s.enabled)

    def _invert(self, a, want):
        if want == "float":
            n = self.node("ShaderNodeMath", operation="SUBTRACT")
            n.inputs[0].default_value = 1.0
            self.link(a, n.inputs[1])
            return n.outputs[0]
        n = self.node("ShaderNodeInvert")
        self.link(a, n.inputs["Color"])
        return n.outputs[0]

    def roughness(self, p, name):
        """Blender roughness from pbrt's `name` ("roughness", "conductor.roughness",
        ...; or its u/v pair). Blender's alpha is roughness^2; pbrt's is
        sqrt(roughness) when remaproughness (the default), else roughness."""
        prefix = name[:-len("roughness")]
        e = 0.25 if p.get("remaproughness", True) else 0.5
        if p.typ(name) is not None:
            v = self.value(p, name, 0.0, "float")
        elif p.typ(prefix + "uroughness") is not None or p.typ(prefix + "vroughness") is not None:
            u = self.value(p, prefix + "uroughness", 0.0, "float")
            w = self.value(p, prefix + "vroughness", 0.0, "float")
            if isinstance(u, float) and isinstance(w, float):
                if u != w:
                    warn("anisotropic roughness averaged")
                v = 0.5 * (u + w)
            else:
                warn("textured anisotropic roughness: u used")
                v = u
        else:
            v = 0.0
        if isinstance(v, float):
            return max(v, 0.0) ** e
        n = self.node("ShaderNodeMath", operation="POWER")
        self.link(v, n.inputs[0])
        n.inputs[1].default_value = e
        return n.outputs[0]

    def bump(self, params):
        if params.typ("displacement") is None and params.get("normalmap") is None:
            return None
        nrm = None
        if params.get("normalmap") is not None:
            img = bpy.data.images.load(str((self.c.base / params.get("normalmap")).resolve()), check_existing=True)
            img.colorspace_settings.name = "Non-Color"
            t = self.node("ShaderNodeTexImage", image=img)
            self.link(self.uvmap(), t.inputs["Vector"])
            nm = self.node("ShaderNodeNormalMap")
            self.link(t.outputs["Color"], nm.inputs["Color"])
            nrm = nm.outputs["Normal"]
        if params.typ("displacement") is not None:
            h = self.value(params, "displacement", 0.0, "float")
            if not isinstance(h, float):
                b = self.node("ShaderNodeBump")
                b.inputs["Strength"].default_value = 1.0
                b.inputs["Distance"].default_value = 1.0
                self.link(h, b.inputs["Height"])
                if nrm is not None:
                    self.link(nrm, b.inputs["Normal"])
                nrm = b.outputs["Normal"]
        return nrm

    def material(self, p):
        typ = p.get("type", "diffuse")
        nrm = self.bump(p)
        before = {n.name for n in self.nt.nodes}
        out = self._bsdf(typ, p)
        if nrm is not None and out is not None:
            for n in self.nt.nodes:
                if (n.name not in before and n.bl_idname.startswith("ShaderNodeBsdf") and "Normal" in n.inputs
                        and not n.inputs["Normal"].is_linked):
                    self.link(nrm, n.inputs["Normal"])
        return out

    def _bsdf(self, typ, p):
        if typ == "interface":
            return None
        if typ == "diffuse":
            n = self.node("ShaderNodeBsdfDiffuse")
            self.set_input(n.inputs["Color"], self.value(p, "reflectance", (0.5, 0.5, 0.5)))
            n.inputs["Roughness"].default_value = 0.0
            return n.outputs[0]
        if typ == "coateddiffuse":
            n = self.node("ShaderNodeBsdfPrincipled")
            self.set_input(n.inputs["Base Color"], self.value(p, "reflectance", (0.5, 0.5, 0.5)))
            n.inputs["Specular IOR Level"].default_value = 0.0
            n.inputs["Coat Weight"].default_value = 1.0
            self.set_input(n.inputs["Coat Roughness"], self.roughness(p, "roughness"))
            n.inputs["Coat IOR"].default_value = spectrum_at_550(p, "eta", 1.5)
            if p.get("albedo") is not None or p.get("thickness") is not None:
                warn("coated layer albedo and thickness ignored")
            return n.outputs[0]
        if typ == "conductor":
            return self._conductor(p, "")
        if typ == "coatedconductor":
            n = self.node("ShaderNodeBsdfPrincipled")
            n.inputs["Metallic"].default_value = 1.0
            eta, k = self._eta_k(p, "conductor.")
            if eta is not None:
                f0, tint = _f0_f82(eta, k)
                n.inputs["Base Color"].default_value = (*f0, 1.0)
                n.inputs["Specular Tint"].default_value = (*tint, 1.0)
            else:
                self.set_input(n.inputs["Base Color"], self.value(p, "reflectance", (0.8, 0.8, 0.8)))
            self.set_input(n.inputs["Roughness"], self.roughness(p, "conductor.roughness"))
            n.inputs["Coat Weight"].default_value = 1.0
            self.set_input(n.inputs["Coat Roughness"], self.roughness(p, "interface.roughness"))
            n.inputs["Coat IOR"].default_value = spectrum_at_550(p, "interface.eta", 1.5)
            return n.outputs[0]
        if typ == "dielectric":
            eta = spectrum_at_550(p, "eta", 1.5)
            if eta == 1.0:
                return self.node("ShaderNodeBsdfTransparent").outputs[0]
            n = self.node("ShaderNodeBsdfGlass", distribution="GGX")
            n.inputs["IOR"].default_value = eta
            self.set_input(n.inputs["Roughness"], self.roughness(p, "roughness"))
            return n.outputs[0]
        if typ == "thindielectric":
            eta = spectrum_at_550(p, "eta", 1.5)
            fr = self.node("ShaderNodeFresnel")
            fr.inputs["IOR"].default_value = eta
            # Reflectance with the inter-reflections of a thin slab: 2R / (1 + R).
            num = self.node("ShaderNodeMath", operation="MULTIPLY")
            self.link(fr.outputs[0], num.inputs[0])
            num.inputs[1].default_value = 2.0
            den = self.node("ShaderNodeMath", operation="ADD")
            self.link(fr.outputs[0], den.inputs[0])
            den.inputs[1].default_value = 1.0
            div = self.node("ShaderNodeMath", operation="DIVIDE")
            self.link(num.outputs[0], div.inputs[0])
            self.link(den.outputs[0], div.inputs[1])
            mix = self.node("ShaderNodeMixShader")
            self.link(div.outputs[0], mix.inputs[0])
            self.link(self.node("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
            g = self.node("ShaderNodeBsdfAnisotropic", distribution="GGX")
            g.inputs["Roughness"].default_value = 0.0
            self.link(g.outputs[0], mix.inputs[2])
            return mix.outputs[0]
        if typ == "diffusetransmission":
            d = self.node("ShaderNodeBsdfDiffuse")
            t = self.node("ShaderNodeBsdfTranslucent")
            sc = p.get("scale", 1.0)
            r = self.value(p, "reflectance", (0.25, 0.25, 0.25))
            tr = self.value(p, "transmittance", (0.25, 0.25, 0.25))
            self.set_input(d.inputs["Color"], self._mul(r, sc, "color") if sc != 1.0 else r)
            self.set_input(t.inputs["Color"], self._mul(tr, sc, "color") if sc != 1.0 else tr)
            return self.add(d.outputs[0], t.outputs[0])
        if typ == "mix":
            names = p.get("materials")
            names = names if isinstance(names, list) else [names]
            subs = []
            for nm in names[:2]:
                q = self.c.named_materials.get(nm)
                if q is None:
                    warn("unknown material in mix", nm)
                    q = Params({"type": ("string", ["diffuse"])})
                subs.append(self.material(q))
            m = self.node("ShaderNodeMixShader")
            self.set_input(m.inputs[0], self.value(p, "amount", 0.5, "float"))
            for j, s in enumerate(subs):
                if s is None:
                    s = self.node("ShaderNodeBsdfTransparent").outputs[0]
                self.link(s, m.inputs[1 + j])
            return m.outputs[0]
        if typ == "subsurface":
            return self._subsurface(p)
        warn(f"material {typ}: grey Principled BSDF used")
        n = self.node("ShaderNodeBsdfPrincipled")
        n.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        n.inputs["Roughness"].default_value = 0.3
        return n.outputs[0]

    def _eta_k(self, p, prefix):
        if p.typ(prefix + "eta") is None and p.typ(prefix + "k") is None:
            if p.typ(prefix + "reflectance") is not None or p.typ("reflectance") is not None:
                return None, None
            return NAMED["metal-Cu-eta"], NAMED["metal-Cu-k"]  # pbrt's default conductor
        eta = value_rgb(p, prefix + "eta", NAMED["metal-Cu-eta"])
        k = value_rgb(p, prefix + "k", NAMED["metal-Cu-k"])
        return eta, k

    def _conductor(self, p, prefix):
        n = self.node("ShaderNodeBsdfMetallic", distribution="GGX")
        eta, k = self._eta_k(p, prefix)
        if eta is not None:
            n.fresnel_type = "PHYSICAL_CONDUCTOR"
            self.set_input(n.inputs["IOR"], tuple(eta))
            self.set_input(n.inputs["Extinction"], tuple(k))
        else:
            n.fresnel_type = "F82"
            self.set_input(n.inputs["Base Color"], self.value(p, prefix + "reflectance", (0.8, 0.8, 0.8)))
            self.set_input(n.inputs["Edge Tint"], (1.0, 1.0, 1.0))
        self.set_input(n.inputs["Roughness"], self.roughness(p, prefix + "roughness"))
        return n.outputs[0]

    def _subsurface(self, p):
        n = self.node("ShaderNodeBsdfPrincipled", subsurface_method="RANDOM_WALK")
        n.inputs["Subsurface Weight"].default_value = 1.0
        n.inputs["Subsurface Scale"].default_value = 1.0
        n.inputs["IOR"].default_value = p.get("eta", 1.33)
        self.set_input(n.inputs["Roughness"], self.roughness(p, "roughness"))
        sc = p.get("scale", 1.0)
        g = p.get("g", 0.0)
        if g:
            n.inputs["Subsurface Anisotropy"].default_value = g
        if p.get("name") is not None or p.typ("sigma_a") is not None:
            if p.get("name") is not None:
                if p.get("name") not in NAMED_MEDIA:
                    warn("unknown named medium", p.get("name"))
                ss, sa = NAMED_MEDIA.get(p.get("name"), NAMED_MEDIA["Skin1"])
            else:
                sa = value_rgb(p, "sigma_a", (0.0011, 0.0024, 0.014))
                ss = value_rgb(p, "sigma_s", (2.55, 3.21, 3.77))
            st = [sc * (a + s) for a, s in zip(sa, ss)]
            alb = [s / (a + s) if a + s > 0 else 0.0 for a, s in zip(sa, ss)]
            n.inputs["Base Color"].default_value = (*[_color_from_albedo(x, g) for x in alb], 1.0)
            n.inputs["Subsurface Radius"].default_value = [1.0 / max(x, 1e-12) for x in st]
        else:
            mfp = value_rgb(p, "mfp", (1.0, 1.0, 1.0))
            self.set_input(n.inputs["Base Color"], self.value(p, "reflectance", (1.0, 1.0, 1.0)))
            n.inputs["Subsurface Radius"].default_value = [sc * x for x in mfp]
        return n.outputs[0]

    def emission(self, area):
        n = self.node("ShaderNodeEmission")
        col = self.value(area, "L", (1.0, 1.0, 1.0))
        self.set_input(n.inputs["Color"], col)
        n.inputs["Strength"].default_value = area.get("scale", 1.0)
        if area.get("filename") is not None:
            warn("image area lights: constant used")
        if area.get("twosided", False):
            return n.outputs[0]
        # One-sided: no emission from the back.
        geo = self.node("ShaderNodeNewGeometry")
        mix = self.node("ShaderNodeMixShader")
        self.link(geo.outputs["Backfacing"], mix.inputs[0])
        self.link(n.outputs[0], mix.inputs[1])
        return mix.outputs[0]

    def medium(self, p, ctm):
        typ = p.get("type", "homogeneous")
        if typ != "homogeneous":
            warn(f"medium {typ} skipped")
            return None
        sc = p.get("scale", 1.0)
        if p.get("preset") is not None:
            ss, sa = NAMED_MEDIA.get(p.get("preset"), NAMED_MEDIA["Skin1"])
        else:
            sa = value_rgb(p, "sigma_a", (1.0, 1.0, 1.0))
            ss = value_rgb(p, "sigma_s", (1.0, 1.0, 1.0))
        n = self.node("ShaderNodeVolumeCoefficients")
        n.inputs["Absorption Coefficients"].default_value = [sc * x for x in sa]
        n.inputs["Scatter Coefficients"].default_value = [sc * x for x in ss]
        if "Anisotropy" in n.inputs:
            n.inputs["Anisotropy"].default_value = p.get("g", 0.0)
        Le = value_rgb(p, "Le", (0.0, 0.0, 0.0))
        if Le is not None and max(Le) > 0:
            les = p.get("Lescale", 1.0)
            # pbrt emits sigma_a Le per unit length.
            n.inputs["Emission Coefficients"].default_value = [les * x * sc * a for x, a in zip(Le, sa)]
        return n.outputs[0]


def _cie_table():
    """CIE 1931 colour-matching functions, 380-780 nm in 5 nm steps, from
    PARHELION's scene/cie_table.h."""
    txt = (Path(__file__).resolve().parent.parent / "scene" / "cie_table.h").read_text()
    body = txt[txt.index("kCieColorMatch"):]
    nums = [float(x) for x in re.findall(r"\{([^{}]*)\}", body[body.index("{") + 1:])
            for x in x.replace("f", "").split(",")]
    return np.array(nums, dtype=np.float64).reshape(-1, 3)


XYZ_TO_REC709 = np.array([[3.2404542, -1.5371385, -0.4985314],
                          [-0.9692660, 1.8760108, 0.0415560],
                          [0.0556434, -0.2040259, 1.0572252]])


def blackbody_rgb_peak(T):
    """Linear Rec.709 of pbrt-v4's BlackbodySpectrum(T) (Planck's law
    normalised to 1 at its peak), as pbrt's film turns radiance into colour:
    XYZ by the colour-matching functions over the integral of y-bar. T: array
    of temperatures in K; returns [len(T), 3]."""
    cmf = _cie_table()
    lam = (380.0 + 5.0 * np.arange(len(cmf))) * 1e-9
    T = np.asarray(T, dtype=np.float64)[:, None]
    c, h, kb = 299792458.0, 6.62606957e-34, 1.3806488e-23

    def planck(l):
        return 2.0 * h * c * c / (l ** 5 * (np.expm1(h * c / (l * kb * T))))

    lmax = 2.8977721e-3 / T
    B = planck(lam[None, :]) / planck(lmax)
    xyz = B @ cmf / cmf[:, 1].sum()
    return xyz @ XYZ_TO_REC709.T


def _color_from_albedo(alpha, g=0.0):
    """Inverse of Cycles' random-walk remap (d'Eon, van de Hulst): the colour
    whose single-scattering albedo is alpha."""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        c = 0.5 * (lo + hi)
        s2 = (4.20863 * c - math.sqrt(9.59217 + 41.6808 * c + 17.7126 * c * c) + 4.09712) ** 2
        a = (1.0 - s2) / (1.0 - g * s2)
        if a < alpha:
            lo = c
        else:
            hi = c
    return 0.5 * (lo + hi)


def _fresnel_conductor(cos_i, eta, k):
    c2 = cos_i * cos_i
    s2 = 1.0 - c2
    t0 = eta * eta - k * k - s2
    a2b2 = math.sqrt(max(t0 * t0 + 4.0 * eta * eta * k * k, 0.0))
    t1 = a2b2 + c2
    a = math.sqrt(max(0.5 * (a2b2 + t0), 0.0))
    t2 = 2.0 * cos_i * a
    rs = (t1 - t2) / (t1 + t2)
    t3 = c2 * a2b2 + s2 * s2
    t4 = t2 * s2
    rp = rs * (t3 - t4) / (t3 + t4)
    return 0.5 * (rp + rs)


def _f0_f82(eta, k):
    """Principled metal colours for a conductor: F0 and the F82 tint (the
    reflectance at 82 degrees relative to Schlick's from F0)."""
    c82 = math.cos(math.radians(82.0))
    f0, tint = [], []
    for e, kk in zip(eta, k):
        r0 = _fresnel_conductor(1.0, e, kk)
        r82 = _fresnel_conductor(c82, e, kk)
        schlick = r0 + (1.0 - r0) * (1.0 - c82) ** 5
        f0.append(min(r0, 1.0))
        tint.append(min(r82 / schlick if schlick > 0 else 1.0, 1.0))
    return tuple(f0), tuple(tint)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("usage: Blender -b --factory-startup --python tools/pbrt_to_blend.py -- "
                         "SCENE.pbrt OUT.blend [--max-spp N] [--vdb DIR]")
    max_spp = int(argv[argv.index("--max-spp") + 1]) if "--max-spp" in argv else 0
    vdb_dir = argv[argv.index("--vdb") + 1] if "--vdb" in argv else None
    conv = Converter(argv[0], argv[1], max_spp, vdb_dir)
    conv.run()
    conv.build()


if __name__ == "__main__":
    main()
