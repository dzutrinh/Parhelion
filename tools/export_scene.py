"""Exports Blender shader node trees as HELIOS graph JSON (docs/PLAN.md 3.10).

Run inside Blender. As a script it adds the graphs of an opened .blend to a
manifest (tests/scenes/*.json), under "graphs":

  Blender -b scene.blend --factory-startup --python tools/export_scene.py -- \
      --manifest tests/scenes/scene.json

As a module (tools/make_reference_scenes.py, the M6 add-on), call
export_graphs(scene, base_dir).

A graph is the part of a node tree that reaches the active Cycles output:

  {"nodes": [{"id": 3, "type": "ShaderNodeTexNoise", "name": "Noise Texture",
              "props": {...}, "inputs": {"Scale": 5.0}, "outputs": {...}}],
   "links": [[from_id, from_socket, to_id, to_socket]],
   "output": id}

Node types are Blender's bl_idname and sockets are socket identifiers (unique
per node, unlike names: the Mix node has A_Float, A_Vector and A_Color).
"inputs" holds the value of every enabled input, linked or not; "outputs"
only for nodes whose value lives on an output (Value, RGB, Normal).

On export, node groups are flattened, reroutes removed, and muted nodes
replaced by their internal links (an output with no internal link is left
unlinked, so the input it fed keeps its own value). Links that are muted,
invalid or attached to a disabled socket are dropped. Values that reach a
node through a muted node or an unlinked group input are written into its
"inputs" unchanged, so their type can differ from the socket's (the loader
converts them as Blender does).

Color Ramp and curve mappings also carry the 256-entry tables Cycles bakes
from them (RAMP_TABLE_SIZE), evaluated through Blender's own API.
Images record their file (written next to the manifest when packed or
generated), colour space and alpha mode.
"""

import json
import os
import sys
from pathlib import Path

import bpy

RAMP_TABLE_SIZE = 256
VALUE_ON_OUTPUT = {"ShaderNodeValue", "ShaderNodeRGB", "ShaderNodeNormal"}
_BASE_PROPS = None


def _base_props():
    global _BASE_PROPS
    if _BASE_PROPS is None:
        _BASE_PROPS = {p.identifier for p in bpy.types.ShaderNode.bl_rna.properties} | {"rna_type"}
    return _BASE_PROPS


def _plain(v):
    """A JSON value for an RNA value (numbers, strings, arrays)."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    try:
        return [_plain(x) for x in v]
    except TypeError:
        return str(v)


def _simple_props(obj, skip=()):
    """The simple (non-pointer, non-collection) RNA properties of obj."""
    out = {}
    for p in obj.bl_rna.properties:
        if p.identifier in skip or p.identifier == "rna_type":
            continue
        if p.type in {"POINTER", "COLLECTION"}:
            continue
        out[p.identifier] = _plain(getattr(obj, p.identifier))
    return out


class _Images:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir) if base_dir else None
        self.saved = {}

    def record(self, img):
        rec = {
            "name": img.name,
            "source": img.source,
            "colorspace": img.colorspace_settings.name,
            "alpha_mode": img.alpha_mode,
            "size": list(img.size),
            "file_format": img.file_format,
            "packed": img.packed_file is not None,
        }
        path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
        if (img.packed_file is not None or img.source == "GENERATED" or not path or
                not os.path.exists(path)) and self.base_dir is not None:
            path = self.saved.get(img.name) or self._save(img)
        if path:
            p = Path(path).resolve()
            if self.base_dir is not None:
                try:
                    p = Path(os.path.relpath(p, self.base_dir.resolve()))
                except ValueError:
                    pass
            rec["file"] = str(p)
        return rec

    def _save(self, img):
        ext = ".exr" if img.is_float else ".png"
        d = self.base_dir / "images"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / (bpy.path.clean_name(img.name) + ext)
        copy = img.copy()
        try:
            copy.filepath_raw = str(dst)
            copy.file_format = "OPEN_EXR" if img.is_float else "PNG"
            copy.save()
        finally:
            bpy.data.images.remove(copy)
        self.saved[img.name] = str(dst)
        return str(dst)


def _ramp(r):
    rec = {"color_mode": r.color_mode, "interpolation": r.interpolation,
           "hue_interpolation": r.hue_interpolation,
           "elements": [{"position": e.position, "color": list(e.color)} for e in r.elements]}
    n = RAMP_TABLE_SIZE
    rec["table"] = [list(r.evaluate(i / (n - 1))) for i in range(n)]
    return rec


def _curves(m, kind):
    """CurveMapping plus the table Cycles bakes from it (Blender's curvemapping_*_to_array):
    x runs from the smallest to the largest point x over the curves used, and RGB curves apply
    the combined curve (curves[3]) first, then each channel's."""
    m.initialize()
    rec = _simple_props(m)
    rec["curves"] = [{"points": [[p.location[0], p.location[1], p.handle_type] for p in c.points]}
                     for c in m.curves]
    used = {"rgb": 4, "vector": 3}.get(kind, 1)
    pts = [p.location[0] for c in list(m.curves)[:used] for p in c.points]
    lo, hi = (min(pts), max(pts)) if pts else (0.0, 1.0)
    rec["table_range"] = [lo, hi]
    n = RAMP_TABLE_SIZE
    xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    if kind == "rgb":
        rec["table"] = [[m.evaluate(m.curves[c], m.evaluate(m.curves[3], x)) for c in range(3)] for x in xs]
    elif kind == "vector":
        rec["table"] = [[m.evaluate(m.curves[c], x) for c in range(3)] for x in xs]
    else:
        rec["table"] = [m.evaluate(m.curves[0], x) for x in xs]
    return rec


def _socket_value(s):
    if not hasattr(s, "default_value"):
        return None
    v = s.default_value
    if isinstance(v, bpy.types.ID):
        return {"id": v.name}
    return _plain(v)


class _Flattener:
    def __init__(self, images):
        self.images = images
        self.ids = {}
        self.nodes = []
        self.links = []

    # ---- props
    def _props(self, node):
        out = {}
        base = _base_props()
        for p in node.bl_rna.properties:
            k = p.identifier
            if k in base:
                continue
            v = getattr(node, k)
            if p.type == "POINTER":
                if v is None:
                    continue
                if isinstance(v, bpy.types.Image):
                    out[k] = self.images.record(v)
                elif isinstance(v, bpy.types.ColorRamp):
                    out[k] = _ramp(v)
                elif isinstance(v, bpy.types.CurveMapping):
                    kind = {"ShaderNodeRGBCurve": "rgb", "ShaderNodeVectorCurve": "vector"}.get(
                        node.bl_idname, "float")
                    out[k] = _curves(v, kind)
                elif isinstance(v, bpy.types.ID):
                    out[k] = {"id": v.name, "type": type(v).__name__}
                else:
                    out[k] = _simple_props(v)
            elif p.type == "COLLECTION":
                continue
            else:
                out[k] = _plain(v)
        return out

    # ---- graph walk
    def node_id(self, path, node):
        key = tuple(n.name for n in path) + (node.name,)
        if key in self.ids:
            return self.ids[key]
        nid = len(self.ids)
        self.ids[key] = nid
        name = "/".join(key)
        rec = {"id": nid, "type": node.bl_idname, "name": name, "props": self._props(node), "inputs": {}}
        self.nodes.append(rec)
        for inp in node.inputs:
            if not inp.enabled:
                continue
            v = _socket_value(inp)
            if v is not None:
                rec["inputs"][inp.identifier] = v
            src = self.resolve_input(path, node, inp)
            if src is None:
                continue
            if src[0] == "const":
                if src[1] is not None:
                    rec["inputs"][inp.identifier] = src[1]
            else:
                self.links.append([src[1], src[2], nid, inp.identifier])
        if node.bl_idname in VALUE_ON_OUTPUT:
            rec["outputs"] = {o.identifier: _socket_value(o) for o in node.outputs if o.enabled}
        return nid

    def resolve_input(self, path, node, inp):
        for l in inp.links:
            if l.is_muted or not l.is_valid or not l.from_socket.enabled:
                continue
            return self.resolve_output(path, l.from_node, l.from_socket)
        return None

    def resolve_output(self, path, node, out):
        if node.bl_idname == "NodeReroute":
            return self.resolve_input(path, node, node.inputs[0])
        if node.mute:
            for il in node.internal_links:
                if il.to_socket == out:
                    r = self.resolve_input(path, node, il.from_socket)
                    return r if r is not None else ("const", _socket_value(il.from_socket))
            return None
        if node.bl_idname in {"ShaderNodeGroup", "NodeCustomGroup"}:
            tree = node.node_tree
            if tree is None:
                return None
            go = next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput" and n.is_active_output), None)
            go = go or next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
            if go is None:
                return None
            sock = next((s for s in go.inputs if s.identifier == out.identifier), None)
            if sock is None:
                return None
            r = self.resolve_input(path + (node,), go, sock)
            return r if r is not None else ("const", _socket_value(sock))
        if node.bl_idname == "NodeGroupInput":
            if not path:
                return None
            outer = path[-1]
            sock = next((s for s in outer.inputs if s.identifier == out.identifier), None)
            if sock is None:
                return None
            r = self.resolve_input(path[:-1], outer, sock)
            return r if r is not None else ("const", _socket_value(sock))
        return ("node", self.node_id(path, node), out.identifier)


def export_tree(tree, images, target="CYCLES"):
    """Graph JSON for a node tree (material, world or light), or None without an output."""
    if tree is None:
        return None
    out = tree.get_output_node(target)
    if out is None:
        return None
    f = _Flattener(images)
    oid = f.node_id((), out)
    return {"nodes": f.nodes, "links": f.links, "output": oid}


def _owner_settings(idblock):
    rec = {}
    cy = getattr(idblock, "cycles", None)
    if cy is not None:
        rec["cycles"] = _simple_props(cy)
    return rec


# Node types whose graphs read mesh attributes by name.
_ATTRIBUTE_NODES = {"ShaderNodeAttribute", "ShaderNodeUVMap", "ShaderNodeVertexColor", "ShaderNodeNormalMap",
                    "ShaderNodeTangent"}
_GENERIC_TYPES = {"FLOAT": "FLOAT", "INT": "FLOAT", "INT8": "FLOAT", "BOOLEAN": "FLOAT", "FLOAT2": "FLOAT2",
                  "INT32_2D": "FLOAT2", "FLOAT_VECTOR": "FLOAT_VECTOR", "FLOAT_COLOR": "FLOAT_COLOR",
                  "BYTE_COLOR": "FLOAT_COLOR"}


def _tree_reads_attributes(tree, seen=None):
    seen = seen if seen is not None else set()
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.bl_idname in _ATTRIBUTE_NODES:
            return True
        if n.bl_idname == "ShaderNodeGroup" and _tree_reads_attributes(n.node_tree, seen):
            return True
    return False


def prepare_attributes(scene):
    """Copies the attributes node graphs can read into float "_HX_<n>" attributes, which the glTF
    exporter writes as they are (export_attributes=True): every UV map, colour attribute and user
    attribute of meshes whose materials read attributes by name. Returns (meshes, cleanup): the
    "meshes" record for export_graphs and a function that removes the copies after the export."""
    meshes, added = {}, []
    for ob in scene.objects:
        if ob.type != "MESH" or ob.data.name in meshes:
            continue
        me = ob.data
        rec = {"texspace_location": list(me.texspace_location), "texspace_size": list(me.texspace_size),
               "uv_render": "", "color_render": "", "attributes": {}}
        meshes[me.name] = rec
        if not any(s.material and s.material.use_nodes and _tree_reads_attributes(s.material.node_tree)
                   for s in ob.material_slots):
            continue
        for uv in me.uv_layers:
            if uv.active_render:
                rec["uv_render"] = uv.name
        ca = me.color_attributes
        if ca.render_color_index >= 0 and ca.render_color_index < len(ca):
            rec["color_render"] = ca[ca.render_color_index].name
        sources = []
        for a in list(me.attributes):
            if a.name.startswith((".", "_HX_")) or a.name in ("position", "sharp_face", "sharp_edge",
                                                              "material_index"):
                continue
            t = _GENERIC_TYPES.get(a.data_type)
            if t is None or a.domain not in ("POINT", "CORNER", "FACE"):
                continue
            sources.append((a.name, a.data_type, a.domain, t))
        for name, src_type, domain, t in sources:
            hx = "_HX_%d" % len(rec["attributes"])
            src = me.attributes[name]
            n = len(src.data)
            if src_type in ("FLOAT_COLOR", "BYTE_COLOR"):
                buf = [0.0] * (n * 4)
                src.data.foreach_get("color", buf)
                prop = "color"
            elif src_type in ("FLOAT2", "INT32_2D", "FLOAT_VECTOR"):
                width = 3 if src_type == "FLOAT_VECTOR" else 2
                buf = [0.0] * (n * width)
                src.data.foreach_get("vector", buf)
                prop = "vector"
            else:
                buf = [float(d.value) for d in src.data]
                prop = "value"
            dst = me.attributes.new(hx, t, domain)
            dst.data.foreach_set(prop, buf)
            added.append((me, hx))
            rec["attributes"][hx] = {"name": name, "type": "FLOAT_COLOR" if t == "FLOAT_COLOR" else t,
                                     "domain": domain}

    def cleanup():
        for me, hx in added:
            a = me.attributes.get(hx)
            if a is not None:
                me.attributes.remove(a)

    return meshes, cleanup


def _cycles_hash_uint2(kx, ky):
    """Cycles util/hash.h hash_uint2 (Bob Jenkins' lookup3 final mix)."""
    m = 0xFFFFFFFF

    def rot(x, k):
        return ((x << k) | (x >> (32 - k))) & m

    a = b = c = (0xDEADBEEF + (2 << 2) + 13) & m
    b = (b + ky) & m
    a = (a + kx) & m
    c ^= b; c = (c - rot(b, 14)) & m
    a ^= c; a = (a - rot(c, 11)) & m
    b ^= a; b = (b - rot(a, 25)) & m
    c ^= b; c = (c - rot(b, 16)) & m
    a ^= c; a = (a - rot(c, 4)) & m
    b ^= a; b = (b - rot(a, 14)) & m
    c ^= b; c = (c - rot(b, 24)) & m
    return c


def object_random(name):
    """Object Info Random of an object that is not an instance: Cycles hashes the object name,
    hash_uint2(hash_string(name), 0) (util/hash.h), and scales it by 1 / 0xFFFFFFFF."""
    h = 0
    for ch in name.encode("utf-8"):
        h = (h * 37 + ch) & 0xFFFFFFFF
    return _cycles_hash_uint2(h, 0) / float(0xFFFFFFFF)


def objects_record(scene):
    """Object Info values and world matrices (Blender axes, row-major) of every object."""
    out = {}
    for ob in scene.objects:
        mw = ob.matrix_world
        out[ob.name] = {"color": list(ob.color), "pass_index": ob.pass_index,
                        "random": object_random(ob.name),
                        "matrix_world": [mw[r][c] for r in range(4) for c in range(4)]}
    return out


def export_graphs(scene, base_dir=None, meshes=None):
    """Graphs of every material used by a visible object, the world, and lights with nodes.
    meshes: the record prepare_attributes returned for the glTF export, if any."""
    images = _Images(base_dir)
    mats, lights = {}, {}
    for ob in scene.objects:
        if ob.type == "LIGHT" and ob.data.use_nodes and ob.data.name not in lights:
            g = export_tree(ob.data.node_tree, images)
            if g is not None:
                lights[ob.data.name] = g
        for slot in getattr(ob, "material_slots", []):
            m = slot.material
            if m is None or m.name in mats:
                continue
            rec = {"use_nodes": m.use_nodes}
            rec.update(_owner_settings(m))
            for k in ("surface_render_method", "use_backface_culling", "use_transparency_overlap",
                      "alpha_threshold", "pass_index", "diffuse_color", "roughness", "metallic"):
                if hasattr(m, k):
                    rec[k] = _plain(getattr(m, k))
            if m.use_nodes:
                rec["graph"] = export_tree(m.node_tree, images)
            mats[m.name] = rec
    out = {"format": 1, "blender_version": bpy.app.version_string, "materials": mats,
           "objects": objects_record(scene)}
    if meshes is not None:
        out["meshes"] = meshes
    if scene.world is not None:
        w = {"use_nodes": scene.world.use_nodes, "color": list(scene.world.color)}
        w.update(_owner_settings(scene.world))
        if scene.world.use_nodes:
            w["graph"] = export_tree(scene.world.node_tree, images)
        out["world"] = w
    if lights:
        out["lights"] = lights
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--manifest" not in argv:
        raise SystemExit("usage: Blender -b file.blend --python tools/export_scene.py -- --manifest m.json")
    mpath = Path(argv[argv.index("--manifest") + 1]).resolve()
    data = json.loads(mpath.read_text()) if mpath.exists() else {}
    data["graphs"] = export_graphs(bpy.context.scene, mpath.parent)
    mpath.write_text(json.dumps(data, indent=2) + "\n")
    g = data["graphs"]
    print("@@GRAPHS", mpath.name, len(g["materials"]), "materials,",
          sum(len(m.get("graph", {}).get("nodes", [])) for m in g["materials"].values()), "nodes")


if __name__ == "__main__":
    main()
