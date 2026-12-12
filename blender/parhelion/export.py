"""Scene geometry from an evaluated depsgraph (docs/PLAN.md 3.14 step 1, D22).

export_geometry() writes Blender's own arrays, as foreach_get reads them, to one
binary file and returns its JSON index; scene/blend_data.cpp turns them into a
PARHELION scene. Nothing is converted here: positions, normals, tangents and
matrices stay in Blender's axes, UVs keep v up, and per-corner data is not
welded. The loader does all of that in C++, so this side stays a list of
foreach_get calls.

Binary file: little-endian arrays, each starting on a 16-byte boundary; the
index gives each array's byte offset. float32 for real values, uint32 for
indices (int32 from Blender, never negative).

Index (format 1):
  materials  [{name, color, metallic, roughness}]   viewport values, the fallback
             when the material's node graph cannot be compiled
  meshes     [{name, vertices V, corners C, triangles T, faces F,
               positions (3V), corner_verts (C),
               normals (3 per value) and normals_domain: POINT (V values: smooth
               shading everywhere), FACE (F: flat everywhere) or CORNER (C), as
               Blender's Mesh.normals_domain says,
               tri_corners (3T), tri_faces (T), face_materials (F, slot index),
               materials [index into materials per slot, -1 = none],
               uv {name, data (2C)} or null (the active render UV map),
               tangents (3C) and tangent_signs (C) or null (MikkTSpace on that map),
               color_render, texspace_location, texspace_size,
               attributes [{name, type, domain, comps, data}]}]
             Boxes the exporter adds (volume boundaries, scene_export.py) are meshes too.
             type: FLOAT, FLOAT2, FLOAT_VECTOR or FLOAT_COLOR (ints and booleans as
             FLOAT); domain POINT (V), CORNER (C) or FACE (F) values
  instances  {count N, names [N], mesh (N), matrices (16N, row-major),
              colors (4N), pass_index (N), random (N)}
  camera     {name, matrix [16, row-major], yfov} (vertical field of view, as the
             glTF exporter computes it)

A mesh is one evaluated mesh with one set of slot materials: objects sharing
mesh data and materials share it. Instances are flattened (every depsgraph
instance becomes one entry; multi-level instancing is step 6).
"""

import time

import bpy
import numpy as np

from .graphs import GEOMETRY_EXTRAS, _tree_geometry_extras, _tree_reads_attributes, object_random

FORMAT = 1

# A mesh whose materials read attributes by name (graphs._ATTRIBUTE_NODES) gets its UV
# maps, colour attributes and generic attributes exported.
# Blender attribute type -> (exported type, components, foreach_get property).
_ATTRIBUTE_TYPES = {
    "FLOAT": ("FLOAT", 1, "value"), "INT": ("FLOAT", 1, "value"), "INT8": ("FLOAT", 1, "value"),
    "BOOLEAN": ("FLOAT", 1, "value"), "FLOAT2": ("FLOAT2", 2, "vector"), "INT32_2D": ("FLOAT2", 2, "value"),
    "FLOAT_VECTOR": ("FLOAT_VECTOR", 3, "vector"), "FLOAT_COLOR": ("FLOAT_COLOR", 4, "color"),
    "BYTE_COLOR": ("FLOAT_COLOR", 4, "color"),
}
_SKIP_ATTRIBUTES = {"position", "sharp_face", "sharp_edge", "material_index"}
_ATTRIBUTE_DTYPES = {"INT": np.int32, "INT8": np.int32, "INT32_2D": np.int32, "BOOLEAN": bool}


def yfov(angle, width, height, sensor_fit):
    """The glTF exporter's vertical field of view (io_scene_gltf2 yfov_blender_to_gltf)."""
    import math
    aspect = width / height
    if width >= height:
        return 2.0 * math.atan(math.tan(angle * 0.5) / aspect) if sensor_fit != "VERTICAL" else angle
    return angle if sensor_fit != "HORIZONTAL" else 2.0 * math.atan(math.tan(angle * 0.5) / aspect)


class _Blob:
    """Arrays appended to one file, each 16-byte aligned."""

    def __init__(self, path):
        self.f = open(path, "wb")
        self.pos = 0

    def add(self, a):
        a = np.ascontiguousarray(a)
        pad = (-self.pos) % 16
        if pad:
            self.f.write(b"\0" * pad)
            self.pos += pad
        off = self.pos
        self.f.write(memoryview(a).cast("B"))
        self.pos += a.nbytes
        return off

    def close(self):
        self.f.close()


def _get(coll, prop, n, comps, dtype=np.float32):
    buf = np.empty(n * comps, dtype)
    if n:
        coll.foreach_get(prop, buf)
    return buf


def _normals(me, V, F, C):
    d = me.normals_domain
    if d == "POINT":
        return _get(me.vertex_normals, "vector", V, 3)
    if d == "FACE":
        return _get(me.polygon_normals, "vector", F, 3)
    return _get(me.corner_normals, "vector", C, 3)


def _box(lo, hi):
    """Positions, face corner lists and face normals of the box [lo, hi] (Blender axes),
    faces wound outward."""
    pos = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    idx = lambda x, y, z: x * 4 + y * 2 + z  # noqa: E731
    faces, normals = [], []
    for axis in range(3):
        for side in (0, 1):
            corners = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]
                c[axis] = side
                c[(axis + 1) % 3], c[(axis + 2) % 3] = a, b
                corners.append(idx(*c))
            n = [0.0, 0.0, 0.0]
            n[axis] = 1.0 if side else -1.0
            if not side:
                corners.reverse()
            faces.append(corners)
            normals.append(n)
    return pos, faces, normals


class MeshFiles:
    """Meshes kept in files of their own between exports of one depsgraph (the viewport,
    docs/PLAN.md 3.14 step 4): a mesh whose geometry did not change is not written again,
    and the server (BlendMeshCache, its "edit") does not read it again.

    A mesh is known by the session_uid of its data: the original mesh's for an object
    without modifiers (edited in place, so forget() drops it on a geometry update), else the
    evaluated mesh's, which Blender makes anew whenever it evaluates the object again.
    Generated instances and curve, text and metaball objects are not kept."""

    def __init__(self, directory):
        self.dir = directory
        self.entries = {}   # key -> (file, record without "materials", data uids)
        self.serial = 0
        self.used = set()
        self.written = self.reused = 0

    @staticmethod
    def key(ob, mats, attrs):
        if ob.type != "MESH" or ob.data is None:
            return None
        orig = ob.original
        d = ob.data
        if orig is not None and orig.data is not None and d.original == orig.data:
            uid = ("mesh", orig.data.session_uid)
        elif d.session_uid:
            uid = ("eval", d.session_uid)
        else:
            return None
        return uid, tuple(m.name if m else None for m in mats), attrs

    def forget(self, updates):
        """Drops the meshes depsgraph updates say changed (view_update's depsgraph.updates)."""
        uids = set()
        for u in updates:
            if not u.is_updated_geometry:
                continue
            idb = u.id.original if u.id.original is not None else u.id
            uids.add(idb.session_uid)
            data = getattr(idb, "data", None)
            if data is not None:
                uids.add(data.session_uid)
        for k in [k for k in self.entries if k[0][1] in uids]:
            del self.entries[k]

    def begin(self):
        self.used = set()
        self.written = self.reused = 0

    def end(self):
        """Deletes the files of meshes this export did not use."""
        for k in [k for k in self.entries if k not in self.used]:
            try:
                (self.dir / self.entries[k][0]).unlink()
            except OSError:
                pass
            del self.entries[k]


class _Exporter:
    def __init__(self, depsgraph, blob, warn, files=None):
        self.dg = depsgraph
        self.blob = blob
        self.warn = warn
        self.files = files
        self.materials, self.material_index = [], {}
        self.meshes, self.mesh_index = [], {}
        self.reads_attributes = {}

    def material(self, mat):
        if mat is None:
            return -1
        i = self.material_index.get(mat.name)
        if i is None:
            i = self.material_index[mat.name] = len(self.materials)
            self.materials.append({"name": mat.name, "color": list(mat.diffuse_color),
                                   "metallic": mat.metallic, "roughness": mat.roughness})
        return i

    def wants_attributes(self, mats):
        for m in mats:
            if m is None or not m.use_nodes:
                continue
            r = self.reads_attributes.get(m.name)
            if r is None:
                r = self.reads_attributes[m.name] = _tree_reads_attributes(m.node_tree, set())
            if r:
                return True
        return False

    def mesh(self, ob):
        """Index of the evaluated object's mesh, exported at first use; None if it has none."""
        data = ob.data
        if data is None:
            return None
        mats = [s.material for s in ob.material_slots]
        if not mats and hasattr(data, "materials"):
            mats = list(data.materials)
        key = (data.as_pointer(), tuple(m.name if m else None for m in mats))
        i = self.mesh_index.get(key)
        if i is not None:
            return i
        if ob.type == "CURVES":
            rec = self.write_curves(data, data.name, mats)
            if rec is None:
                self.mesh_index[key] = -1
                return -1
            self.meshes.append(rec)
            i = self.mesh_index[key] = len(self.meshes) - 1
            return i
        fk = MeshFiles.key(ob, mats, self.wants_attributes(mats)) if self.files is not None else None
        if fk is not None:
            return self._mesh_file(ob, key, fk, mats)
        if ob.type == "MESH":
            me, temp = data, False
        else:
            try:
                me = ob.to_mesh()
            except RuntimeError:
                me = None
            temp = True
        try:
            rec = self.write_mesh(me, data.name, mats) if me is not None and len(me.polygons) else None
        finally:
            if temp:
                ob.to_mesh_clear()
        if rec is None:
            self.mesh_index[key] = -1
            return -1
        self.meshes.append(rec)
        i = self.mesh_index[key] = len(self.meshes) - 1
        return i

    def _mesh_file(self, ob, key, fk, mats):
        files = self.files
        entry = files.entries.get(fk)
        if entry is None:
            me = ob.data
            if not len(me.polygons):
                self.mesh_index[key] = -1
                return -1
            files.serial += 1
            name = f"meshes/m{files.serial}.bin"
            (files.dir / "meshes").mkdir(parents=True, exist_ok=True)
            blob, self.blob = self.blob, _Blob(files.dir / name)
            try:
                rec = self.write_mesh(me, me.name, mats)
            finally:
                self.blob.close()
                self.blob = blob
            rec["file"] = name
            entry = files.entries[fk] = (name, {k: v for k, v in rec.items() if k != "materials"})
            files.written += 1
        else:
            files.reused += 1
        files.used.add(fk)
        rec = dict(entry[1], materials=[self.material(m) for m in mats])
        self.meshes.append(rec)
        i = self.mesh_index[key] = len(self.meshes) - 1
        return i

    def write_box(self, name, lo, hi, mat):
        """A box mesh with one material (a volume's boundary); returns its index."""
        b = self.blob
        pos, faces, normals = _box(lo, hi)
        corner_verts = [v for f in faces for v in f]
        tris, tri_faces = [], []
        for fi in range(len(faces)):
            c = fi * 4
            tris += [c, c + 1, c + 2, c, c + 2, c + 3]
            tri_faces += [fi, fi]
        rec = {"name": name, "vertices": 8, "corners": 24, "triangles": 12, "faces": 6,
               "positions": b.add(np.array(pos, np.float32)),
               "corner_verts": b.add(np.array(corner_verts, np.int32)),
               "normals_domain": "FACE", "normals": b.add(np.array(normals, np.float32)),
               "tri_corners": b.add(np.array(tris, np.int32)), "tri_faces": b.add(np.array(tri_faces, np.int32)),
               "face_materials": b.add(np.zeros(6, np.int32)), "materials": [self.material(mat)],
               "uv": None, "tangents": None, "tangent_signs": None,
               "texspace_location": [(l + h) / 2 for l, h in zip(lo, hi)],
               "texspace_size": [(h - l) / 2 for l, h in zip(lo, hi)], "color_render": "", "attributes": []}
        self.meshes.append(rec)
        return len(self.meshes) - 1

    def write_curves(self, cv, name, mats):
        """A Curves datablock (hair) as Cycles syncs it (blender/curves.cpp): control points
        with their radius (0.005 without a radius attribute), Catmull-Rom unless every curve
        is poly, the scene's curve shape, material per curve, Curves Info Random per curve."""
        b = self.blob
        K, N = len(cv.points), len(cv.curves)
        if K == 0 or N == 0:
            return None
        attrs = cv.attributes
        pos = _get(attrs["position"].data, "vector", K, 3)
        ra = attrs.get("radius")
        rad = (_get(ra.data, "value", K, 1) if ra is not None and ra.domain == "POINT" and ra.data_type == "FLOAT"
               else np.full(K, 0.005, np.float32))
        first = _get(cv.curves, "first_point_index", N, 1, np.int32).astype(np.uint32)
        mi = attrs.get("material_index")
        cmat = (_get(mi.data, "value", N, 1, np.int32) if mi is not None and mi.domain == "CURVE"
                else np.zeros(N, np.int32))
        cmat = np.clip(cmat, 0, max(len(mats) - 1, 0)).astype(np.uint32)
        ct = attrs.get("curve_type")
        types = _get(ct.data, "value", N, 1, np.int32) if ct is not None and ct.domain == "CURVE" else np.zeros(N, np.int32)
        linear = bool(N) and bool(np.all(types == 1))  # POLY
        if np.any((types == 2) | (types == 3)):
            self.warn(f"curves {name}: Bezier or NURBS curves rendered through their control points as Catmull-Rom")
        cs = self.dg.scene_eval.cycles_curves if hasattr(self.dg.scene_eval, "cycles_curves") else None
        shape = cs.shape if cs is not None else "RIBBONS"
        rnd = (_hash_uint(np.arange(N, dtype=np.uint32)).astype(np.float64) * (1.0 / 0xFFFFFFFF)).astype(np.float32)
        return {"name": name, "kind": "curves", "keys": K, "curves": N,
                "positions": b.add(pos), "radius": b.add(rad.astype(np.float32, copy=False)),
                "curve_first": b.add(first), "curve_materials": b.add(cmat), "random": b.add(rnd),
                "shape": shape, "linear": linear, "materials": [self.material(m) for m in mats]}

    def write_mesh(self, me, name, mats):
        b = self.blob
        V, C, F = len(me.vertices), len(me.loops), len(me.polygons)
        tris = me.loop_triangles
        T = len(tris)
        rec = {"name": name, "vertices": V, "corners": C, "triangles": T, "faces": F,
               "positions": b.add(_get(me.vertices, "co", V, 3)),
               "corner_verts": b.add(_get(me.loops, "vertex_index", C, 1, np.int32)),
               "normals_domain": me.normals_domain,
               "normals": b.add(_normals(me, V, F, C)),
               "tri_corners": b.add(_get(tris, "loops", T, 3, np.int32)),
               "tri_faces": b.add(_get(tris, "polygon_index", T, 1, np.int32)),
               "face_materials": b.add(_get(me.polygons, "material_index", F, 1, np.int32)),
               "materials": [self.material(m) for m in mats],
               "uv": None, "tangents": None, "tangent_signs": None,
               "texspace_location": list(me.texspace_location), "texspace_size": list(me.texspace_size),
               "color_render": "", "attributes": []}
        uv = next((u for u in me.uv_layers if u.active_render), None)
        if uv is not None:
            rec["uv"] = {"name": uv.name, "data": b.add(_get(uv.uv, "vector", C, 2))}
            try:
                me.calc_tangents(uvmap=uv.name)
            except RuntimeError as e:  # n-gons: the loader makes per-vertex tangents
                self.warn(f"mesh {name}: no MikkTSpace tangents ({e})")
            else:
                rec["tangents"] = b.add(_get(me.loops, "tangent", C, 3))
                rec["tangent_signs"] = b.add(_get(me.loops, "bitangent_sign", C, 1))
                me.free_tangents()
        ca = me.color_attributes
        if 0 <= ca.render_color_index < len(ca):
            rec["color_render"] = ca[ca.render_color_index].name
        if self.wants_attributes(mats):
            counts = {"POINT": V, "CORNER": C, "FACE": F}
            for a in me.attributes:
                if a.name.startswith(".") or a.name in _SKIP_ATTRIBUTES:
                    continue
                t = _ATTRIBUTE_TYPES.get(a.data_type)
                if t is None or a.domain not in counts:
                    continue
                n = counts[a.domain]
                if len(a.data) != n:
                    continue
                vals = _get(a.data, t[2], n, t[1], _ATTRIBUTE_DTYPES.get(a.data_type, np.float32))
                rec["attributes"].append({"name": a.name, "type": t[0], "domain": a.domain, "comps": t[1],
                                          "data": b.add(vals.astype(np.float32, copy=False))})
            extras = set()
            for m in mats:
                if m is not None and m.use_nodes:
                    extras |= _tree_geometry_extras(m.node_tree)
            if extras:
                cv = _get(me.loops, "vertex_index", C, 1, np.int32)
                if "Pointiness" in extras:
                    vals = _pointiness(me, V, _get(me.vertices, "co", V, 3))
                    rec["attributes"].append({"name": GEOMETRY_EXTRAS["Pointiness"], "type": "FLOAT",
                                              "domain": "POINT", "comps": 1, "data": b.add(vals)})
                if "Random Per Island" in extras:
                    vals = _random_per_island(me, V, F, cv)
                    rec["attributes"].append({"name": GEOMETRY_EXTRAS["Random Per Island"], "type": "FLOAT",
                                              "domain": "FACE", "comps": 1, "data": b.add(vals)})
        return rec


def _hash_uint(k):
    """Cycles' hash_uint (util/hash.h: lookup3's final mix), vectorised over uint32 arrays."""
    with np.errstate(over="ignore"):
        k = np.asarray(k, np.uint32)
        a = np.full(k.shape, (0xdeadbeef + (1 << 2) + 13) & 0xFFFFFFFF, np.uint32)
        b = a.copy()
        c = a.copy()
        a = a + k

        def rot(x, s):
            return (x << np.uint32(s)) | (x >> np.uint32(32 - s))
        c ^= b; c -= rot(b, 14)
        a ^= c; a -= rot(c, 11)
        b ^= a; b -= rot(a, 25)
        c ^= b; c -= rot(b, 16)
        a ^= c; a -= rot(c, 4)
        b ^= a; b -= rot(a, 14)
        c ^= b; c -= rot(b, 24)
    return c


def _random_per_island(me, V, F, corner_verts):
    """Cycles' attr_create_random_per_island (blender/mesh.cpp): a union-find over the edges in
    their order (util/disjoint_set.h: union by rank, path compression), then each face's
    hash_uint_to_float of its first vertex's root. Per face here (Cycles stores it per
    triangle from the triangle's first corner, the same island)."""
    E = len(me.edges)
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2).tolist()
    parent = list(range(V))
    rank = [0] * V

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r
    for v0, v1 in ev:
        x, y = find(v0), find(v1)
        if x == y:
            continue
        if rank[x] < rank[y]:
            x, y = y, x
        parent[y] = x
        if rank[x] == rank[y]:
            rank[x] += 1
    roots = np.array([find(v) for v in range(V)], np.uint32) if V else np.zeros(0, np.uint32)
    loop_start = _get(me.polygons, "loop_start", F, 1, np.int32)
    first = corner_verts[loop_start] if F else np.zeros(0, np.int32)
    return (_hash_uint(roots[first]).astype(np.float64) * (1.0 / 0xFFFFFFFF)).astype(np.float32)


def _pointiness(me, V, pos):
    """Cycles' attr_create_pointiness (blender/mesh.cpp): vertices closer than sqrt(FLT_EPSILON)
    count as one (here: equal after rounding to 1e-4); the angle between the welded vertex
    normal and the mean of its unit edges, over pi, then averaged with its one-ring."""
    if V == 0:
        return np.zeros(0, np.float32)
    E = len(me.edges)
    ev = _get(me.edges, "vertices", E, 2, np.int32).reshape(-1, 2)
    vn = _get(me.vertices, "normal", V, 3).astype(np.float64).reshape(-1, 3)
    pos = pos.reshape(-1, 3)
    _, orig = np.unique(np.round(pos.astype(np.float64) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    orig = orig.ravel()
    G = int(orig.max()) + 1
    n = np.zeros((G, 3))
    np.add.at(n, orig, vn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    gpos = np.zeros((G, 3))
    gpos[orig] = pos
    e = np.sort(orig[ev], axis=1)
    e = np.unique(e[e[:, 0] != e[:, 1]], axis=0) if E else np.zeros((0, 2), np.int64)
    d = gpos[e[:, 1]] - gpos[e[:, 0]]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    acc = np.zeros((G, 3))
    cnt = np.zeros(G)
    np.add.at(acc, e[:, 0], d)
    np.add.at(acc, e[:, 1], -d)
    np.add.at(cnt, e[:, 0], 1)
    np.add.at(cnt, e[:, 1], 1)
    raw = np.zeros(G)
    has = cnt > 0
    cosang = np.einsum("ij,ij->i", n[has], acc[has] / cnt[has, None])
    raw[has] = np.arccos(np.clip(cosang, -1.0, 1.0)) / np.pi
    blur = raw.copy()
    np.add.at(blur, e[:, 0], raw[e[:, 1]])
    np.add.at(blur, e[:, 1], raw[e[:, 0]])
    blur /= cnt + 1
    return blur[orig].astype(np.float32)


def export_geometry(depsgraph, bin_path, warn=print, boxes=(), files=None):
    """Writes the geometry of depsgraph's scene to bin_path; returns the JSON index.
    boxes: (name, lo, hi, material) of box meshes to add, in Blender axes. files: a
    MeshFiles for meshes in files of their own, kept between exports."""
    t0 = time.perf_counter()
    blob = _Blob(bin_path)
    ex = _Exporter(depsgraph, blob, warn, files)
    if files is not None:
        files.begin()
    names, meshes, matrices, colors, pass_index, random = [], [], [], [], [], []
    skipped = {}
    try:
        for inst in depsgraph.object_instances:
            if not inst.show_self:
                continue
            ob = inst.object
            if ob.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES"}:
                if ob.type in {"POINTCLOUD", "GREASEPENCIL"}:
                    skipped[ob.type] = skipped.get(ob.type, 0) + 1
                continue
            mi = ex.mesh(ob)
            if mi is None or mi < 0:
                continue
            names.append(ob.name)
            meshes.append(mi)
            m = inst.matrix_world
            matrices.extend((*m[0], *m[1], *m[2], *m[3]))
            colors.extend(ob.color)
            pass_index.append(ob.pass_index)
            random.append((inst.random_id & 0xFFFFFFFF) / float(0xFFFFFFFF) if inst.is_instance
                          else object_random(ob.name))
        for name, lo, hi, mat in boxes:
            names.append(name)
            meshes.append(ex.write_box(name, lo, hi, mat))
            matrices.extend((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1))
            colors.extend((1.0, 1.0, 1.0, 1.0))
            pass_index.append(0)
            random.append(object_random(name))
        for kind, n in skipped.items():
            warn(f"{n} {kind.lower()} object(s) skipped: not supported yet (M6)")
        N = len(names)
        instances = {"count": N, "names": names,
                     "mesh": blob.add(np.array(meshes, np.uint32)),
                     "matrices": blob.add(np.array(matrices, np.float32)),
                     "colors": blob.add(np.array(colors, np.float32)),
                     "pass_index": blob.add(np.array(pass_index, np.float32)),
                     "random": blob.add(np.array(random, np.float32))}
    finally:
        blob.close()
    if files is not None:
        files.end()

    scene = depsgraph.scene_eval
    camera = None
    if scene.camera is not None:
        cam = scene.camera.evaluated_get(depsgraph)
        r = scene.render
        w, h = r.pixel_aspect_x * r.resolution_x, r.pixel_aspect_y * r.resolution_y
        m = cam.matrix_world
        camera = {"name": cam.name, "matrix": [m[i][j] for i in range(4) for j in range(4)],
                  "yfov": yfov(cam.data.angle, w, h, cam.data.sensor_fit)}
    return {"format": FORMAT, "file": bin_path.name if hasattr(bin_path, "name") else str(bin_path),
            "materials": ex.materials, "meshes": ex.meshes, "instances": instances, "camera": camera,
            "export_seconds": time.perf_counter() - t0,
            **({"meshes_written": files.written, "meshes_kept": files.reused} if files is not None else {})}


class _ExportEngine(bpy.types.RenderEngine):
    """Final render with no image: hands the render depsgraph (render visibility,
    render modifier levels) to the job run_in_render was given."""
    bl_idname = "PARHELION_EXPORT"
    bl_label = "Parhelion export"
    job = None

    def render(self, depsgraph):
        job = _ExportEngine.job
        try:
            job["result"] = job["fn"](depsgraph)
        except Exception as e:  # noqa: BLE001 - re-raised by run_in_render
            job["error"] = e


def render_engine(scene):
    """The scene's render engine; the user's own while run_in_render has swapped in its own."""
    job = _ExportEngine.job
    return job["engine"] if job is not None and scene.render.engine == _ExportEngine.bl_idname else scene.render.engine


def run_in_render(scene, fn):
    """fn(depsgraph) with the scene evaluated for final render, from a script (no render
    engine of ours is running): renders the scene once with an engine that only calls fn.
    Restores the scene's engine and settings afterwards; returns fn's result."""
    bpy.utils.register_class(_ExportEngine)
    r = scene.render
    saved = (r.engine, r.use_compositing, r.use_sequencer)
    _ExportEngine.job = job = {"fn": fn, "engine": r.engine}
    try:
        r.engine, r.use_compositing, r.use_sequencer = "PARHELION_EXPORT", False, False
        with bpy.context.temp_override(scene=scene):
            bpy.ops.render.render(scene=scene.name)
    finally:
        r.engine, r.use_compositing, r.use_sequencer = saved
        _ExportEngine.job = None
        bpy.utils.unregister_class(_ExportEngine)
    if "error" in job:
        raise job["error"]
    if "result" not in job:
        raise RuntimeError("the export render did not run")
    return job["result"]
