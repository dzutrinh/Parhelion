"""Exports Blender shader node trees as PARHELION graph JSON (docs/PLAN.md 3.10).

Part of the add-on (M6); tools/export_scene.py is a script and module front for
the tools (tools/make_reference_scenes.py). Call export_graphs(scene, base_dir).

render_safe=True (the add-on's render callback, where no datablock may be made
and no render started): packed and generated images are written from their
pixels, and Multiple Scattering skies are baked by a headless Blender
(sky_bake.py) into a cache shared between renders.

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

Sky Texture nodes of type Multiple Scattering carry "cycles_bake": Cycles'
own sky table for the node's settings, rendered here through an OSL camera
that aims one ray at each texel centre (sky/<hash>.exr, Rec.709 RGB), and the
sun disc's colour at its bottom and top edge (docs/PLAN.md, Sky Texture).
"""

import hashlib
import json
import math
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
    def __init__(self, base_dir, render_safe=False):
        self.base_dir = Path(base_dir) if base_dir else None
        self.render_safe = render_safe
        self.saved = {}

    def record(self, img):
        rec = {
            "name": img.name,
            "source": img.source,
            "colorspace": img.colorspace_settings.name,
            "alpha_mode": img.alpha_mode,
            "packed": img.packed_file is not None,
        }
        # Size and format are for reading the manifest only; Image.file_format
        # makes Blender decode the whole image (11 s for one character's 400
        # textures), so they are noted only for images already in memory.
        if img.has_data:
            rec["size"] = list(img.size)
            rec["file_format"] = img.file_format
        path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
        if (img.packed_file is not None or img.source == "GENERATED" or not path or
                not os.path.exists(path)) and self.base_dir is not None:
            path = self.saved.get(img.name) or self._save(img)
            # Blender holds a float image's pixels in scene linear (data
            # images raw), so the EXR written from them is linear whatever
            # colour space the image names; Cycles reads the same pixels.
            if img.is_float and not img.colorspace_settings.is_data:
                rec["colorspace_source"] = rec["colorspace"]
                rec["colorspace"] = "Linear Rec.709"
        if path:
            p = Path(path).resolve()
            if self.base_dir is not None:
                try:
                    p = Path(os.path.relpath(p, self.base_dir.resolve()))
                except ValueError:
                    pass
            rec["file"] = str(p)
        return rec

    def text(self, txt):
        """A text datablock (IES Texture, Internal) written to base_dir/texts."""
        rec = {"id": txt.name, "type": "Text"}
        if self.base_dir is None:
            return rec
        d = self.base_dir / "texts"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / bpy.path.clean_name(txt.name)
        dst.write_text(txt.as_string())
        rec["file"] = os.path.relpath(dst.resolve(), self.base_dir.resolve())
        return rec

    def _save(self, img):
        ext = ".exr" if img.is_float else ".png"
        d = self.base_dir / "images"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / (bpy.path.clean_name(img.name) + ext)
        if self.render_safe:
            _save_pixels(img, dst)
            self.saved[img.name] = str(dst)
            return str(dst)
        copy = img.copy()
        try:
            copy.filepath_raw = str(dst)
            copy.file_format = "OPEN_EXR" if img.is_float else "PNG"
            copy.save()
        finally:
            bpy.data.images.remove(copy)
        self.saved[img.name] = str(dst)
        return str(dst)


def _save_pixels(img, dst):
    """img's pixels as dst (PNG for byte images, float32 EXR for float ones), without a
    datablock: what Image.save writes for them."""
    import struct
    import zlib

    import numpy as np
    w, h = img.size
    ch = img.channels
    px = np.empty(w * h * ch, np.float32)
    px.fill(0.0)
    if w * h:
        img.pixels.foreach_get(px)
    px = px.reshape(h, w, ch)[::-1]   # Blender's rows run bottom-up, the files' top-down
    rgba = np.empty((h, w, 4), np.float32)
    rgba[..., 3] = 1.0
    if ch >= 3:
        rgba[..., :ch] = px[..., :4]
    else:
        rgba[..., :3] = px[..., :1]
        if ch == 2:
            rgba[..., 3] = px[..., 1]
    if img.is_float:
        import OpenEXR
        hdr = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
        with OpenEXR.File(hdr, {"RGBA": np.ascontiguousarray(rgba)}) as f:
            f.write(str(dst))
        return
    b = np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    raw = b"".join(b"\0" + b[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(dst).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
                          chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def cache_root():
    """PARHELION's cache directory, as the app's (app/blend.cpp): PARHELION_CACHE, else
    ~/Library/Caches/parhelion."""
    return Path(os.environ.get("PARHELION_CACHE") or Path.home() / "Library" / "Caches" / "parhelion")


# Cycles' sky table layout (kernel/svm/sky.h, sky_radiance_nishita): x is the azimuth from
# the sun, fract((-phi - pi/2 + sun_rotation) / 2pi); y = sign(e) sqrt(|e| 2/pi) / 2 + 1/2
# for elevation e. Baked with the sun at rotation 0, row 0 at the top (y near 1).
# The OSL cameras below sit at the identity, where Cycles' camera space is world space
# with z negated (the camera looks down -Z), and raster y runs up from the bottom.
SKY_BAKE_SIZE = (512, 256)

_SKY_LUT_CAMERA = """
shader camera(output point position = 0.0, output vector direction = 0.0, output color throughput = 1.0)
{
  point r = camera_shader_raster_position();
  float s = 2.0 * r[1] - 1.0;
  float e = (s < 0.0 ? -1.0 : 1.0) * s * s * M_PI_2;
  float theta = M_PI_2 - e;
  float phi = -M_2PI * r[0] - M_PI_2;
  direction = vector(sin(theta) * cos(phi), sin(theta) * sin(phi), -cos(theta));
}
"""

# Columns along the sun disc's vertical diameter, elevations e0 .. e1 at the pixel centres
# (sun at rotation 0); every row is the same. Blender renders at least 4 x 4 pixels.
SKY_DISC_COLUMNS = 16
_SKY_DISC_CAMERA = """
shader camera(output point position = 0.0, output vector direction = 0.0, output color throughput = 1.0)
{
  point r = camera_shader_raster_position();
  float e = %r + (%r - %r) * (r[0] * %d.0 - 0.5) / %d.0;
  direction = vector(0.0, cos(e), -sin(e));
}
"""


def _sky_render(node, size, osl, path, disc, depth="16"):
    """Renders a world holding a copy of the Sky Texture `node` (sun rotation 0) through a
    custom OSL camera, on the CPU at one sample per pixel with a 0.01-pixel box filter, to the
    OpenEXR file `path` (RGB, ZIP; half float unless depth "32")."""
    tag = "parhelion_sky_bake"
    sc = bpy.data.scenes.new(tag)
    world = bpy.data.worlds.new(tag)
    txt = bpy.data.texts.new(tag + ".osl")
    cam = bpy.data.cameras.new(tag)
    ob = bpy.data.objects.new(tag, cam)
    try:
        sc.render.engine = "CYCLES"
        c = sc.cycles
        c.device = "CPU"
        c.shading_system = True
        c.samples = 1
        c.use_adaptive_sampling = False
        c.use_denoising = False
        c.pixel_filter_type = "BOX"
        c.filter_width = 0.01
        sc.render.resolution_x, sc.render.resolution_y = size
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = False
        st = sc.render.image_settings
        st.file_format = "OPEN_EXR"
        st.color_mode = "RGB"
        st.color_depth = depth
        st.exr_codec = "ZIP"
        world.use_nodes = True
        world.cycles.sampling_method = "NONE"
        nt = world.node_tree
        sky = nt.nodes.new("ShaderNodeTexSky")
        skip = _base_props()
        for p in node.bl_rna.properties:
            if p.identifier in skip or p.is_readonly or p.type in {"POINTER", "COLLECTION"}:
                continue
            try:
                setattr(sky, p.identifier, getattr(node, p.identifier))
            except (AttributeError, TypeError, ValueError):
                pass
        sky.sun_rotation = 0.0
        sky.sun_disc = disc
        bg = nt.nodes["Background"]
        bg.inputs["Strength"].default_value = 1.0
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        sc.world = world
        txt.write(osl)
        cam.type = "CUSTOM"
        cam.custom_mode = "INTERNAL"
        cam.custom_shader = txt
        # The property update compiles the shader only when the context scene renders with
        # Cycles, so compile it here (Cycles' add-on, cycles/osl.py).
        from cycles import osl as cycles_osl
        msgs = []
        cycles_osl.update_custom_camera_shader(cam, lambda level, msg: msgs.append(msg))
        if not cam.custom_bytecode:
            raise RuntimeError("sky bake: the OSL camera did not compile: %s" % "; ".join(msgs))
        sc.collection.objects.link(ob)
        sc.camera = ob
        sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=sc.name)
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.cameras.remove(cam)
        bpy.data.texts.remove(txt)
        bpy.data.scenes.remove(sc)
        bpy.data.worlds.remove(world)


def _read_row(path):
    """RGB of the bottom row of an image."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        px = [0.0] * (w * h * 4)
        img.pixels.foreach_get(px)
        return [px[i * 4:i * 4 + 3] for i in range(w)]
    finally:
        bpy.data.images.remove(img)


def bake_sky(node, base_dir, render_safe=False):
    """Cycles' sky table and sun disc for a Multiple Scattering Sky Texture node (the record
    under "cycles_bake"), or None without base_dir. render_safe: baked by a headless Blender
    into cache_root()/sky/<key>, unless already there."""
    if base_dir is None:
        return None
    settings = {p.identifier: _plain(getattr(node, p.identifier)) for p in node.bl_rna.properties
                if p.identifier not in _base_props() and p.type not in {"POINTER", "COLLECTION"}}
    settings.pop("sun_rotation", None)
    key = hashlib.sha1(json.dumps([settings, SKY_BAKE_SIZE, bpy.app.version_string],
                                  sort_keys=True).encode()).hexdigest()[:16]
    if render_safe:
        return _bake_sky_elsewhere(settings, key, base_dir)
    d = Path(base_dir) / "sky"
    d.mkdir(parents=True, exist_ok=True)
    lut = d / ("ms_%s.exr" % key)
    if not lut.exists():
        _sky_render(node, SKY_BAKE_SIZE, _SKY_LUT_CAMERA, lut, False)
    rec = {"file": os.path.relpath(lut.resolve(), Path(base_dir).resolve()), "size": list(SKY_BAKE_SIZE),
           "blender_version": bpy.app.version_string}
    if node.sun_disc and node.sun_intensity > 0.0 and node.sun_size > 0.0:
        # Cycles' disc (sky_radiance_nishita): at offset k * half from the centre along the
        # vertical diameter, radiance = mix(bottom, top, (1 + k) / 2) * intensity * limb(|k|)
        # + sky, limb(k) = 1 - 0.6 (1 - sqrt(1 - k^2)). Scan k over the part above the horizon
        # (Cycles hides the disc below the ground's edge, which is at or below elevation 0),
        # render with and without the disc, and fit bottom and top by least squares.
        e, half = node.sun_elevation, 0.5 * node.sun_size
        k0, k1 = max(-0.9, -e / half + 0.05), 0.9
        if k1 - k0 >= 0.2:
            n = SKY_DISC_COLUMNS
            e0, e1 = e + k0 * half, e + k1 * half
            osl = _SKY_DISC_CAMERA % (e0, e1, e0, n, n - 1)
            size = (n, 4)
            on, off = d / ("ms_%s_disc_on.exr" % key), d / ("ms_%s_disc_off.exr" % key)
            _sky_render(node, size, osl, on, True, "32")  # the disc can pass half float's 65504
            _sky_render(node, size, osl, off, False, "32")
            pon, poff = _read_row(on), _read_row(off)
            on.unlink()
            off.unlink()
            ys, ms = [], []
            for i in range(n):
                k = k0 + (k1 - k0) * i / (n - 1)
                limb = 1.0 - 0.6 * (1.0 - math.sqrt(max(1.0 - k * k, 0.0)))
                ys.append(0.5 * (1.0 + k))
                ms.append([(pon[i][c] - poff[i][c]) / (node.sun_intensity * limb) for c in range(3)])
            ym = sum(ys) / n
            syy = sum((y - ym) ** 2 for y in ys)
            bottom, top, resid = [], [], 0.0
            for c in range(3):
                mm = sum(m[c] for m in ms) / n
                slope = sum((y - ym) * (m[c] - mm) for y, m in zip(ys, ms)) / syy
                b = mm - slope * ym
                bottom.append(b)
                top.append(b + slope)
                scale = max(abs(b), abs(b + slope), 1e-12)
                resid = max(resid, max(abs(b + slope * y - m[c]) for y, m in zip(ys, ms)) / scale)
            rec["sun_bottom"] = bottom
            rec["sun_top"] = top
            rec["sun_fit_residual"] = resid
    return rec


def _bake_sky_elsewhere(settings, key, base_dir):
    import subprocess
    cdir = cache_root() / "sky" / key
    recf = cdir / "record.json"
    if not recf.exists():
        cdir.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).with_name("sky_bake.py")
        r = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", str(script), "--", "--settings", json.dumps(settings), "--key", key,
                            "--out", str(cdir)], capture_output=True, text=True)
        if r.returncode != 0 or not recf.exists():
            raise RuntimeError("sky bake failed: " + (r.stdout + r.stderr)[-2000:])
    rec = json.loads(recf.read_text())
    rec["file"] = os.path.relpath((cdir / rec["file"]).resolve(), Path(base_dir).resolve())
    return rec


def bake_sky_settings(settings, key, out_dir):
    """sky_bake.py's half: a Sky Texture node with `settings` baked into out_dir, its record
    in out_dir/record.json. Checks the key matches this Blender's."""
    world = bpy.data.worlds.new("parhelion_sky_settings")
    world.use_nodes = True
    node = world.node_tree.nodes.new("ShaderNodeTexSky")
    for k in ("sky_type",) + tuple(settings):
        if k in settings:
            try:
                setattr(node, k, settings[k])
            except (AttributeError, TypeError, ValueError):
                pass
    got = {p.identifier: _plain(getattr(node, p.identifier)) for p in node.bl_rna.properties
           if p.identifier not in _base_props() and p.type not in {"POINTER", "COLLECTION"}}
    got.pop("sun_rotation", None)
    k2 = hashlib.sha1(json.dumps([got, SKY_BAKE_SIZE, bpy.app.version_string],
                                 sort_keys=True).encode()).hexdigest()[:16]
    if k2 != key:
        raise RuntimeError("sky bake: the node's settings did not round-trip (%s != %s)" % (k2, key))
    rec = bake_sky(node, out_dir)
    Path(out_dir, "record.json").write_text(json.dumps(rec))
    return rec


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
                elif isinstance(v, bpy.types.Text):
                    out[k] = self.images.text(v)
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
        if node.bl_idname == "ShaderNodeTexSky" and getattr(node, "sky_type", "") == "MULTIPLE_SCATTERING":
            bake = bake_sky(node, self.images.base_dir, self.images.render_safe)
            if bake is not None:
                rec["props"]["cycles_bake"] = bake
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


# Geometry outputs Cycles computes from the mesh on the host; the exporter writes them as
# hidden attributes (export.py, _geometry_extras) under these names.
GEOMETRY_EXTRAS = {"Pointiness": ".parhelion_pointiness", "Random Per Island": ".parhelion_random_per_island"}


def _tree_geometry_extras(tree, seen=None):
    """The GEOMETRY_EXTRAS outputs a node tree (and its groups) reads."""
    seen = seen if seen is not None else set()
    if tree is None or tree.name in seen:
        return set()
    seen.add(tree.name)
    out = set()
    for n in tree.nodes:
        if n.bl_idname == "ShaderNodeNewGeometry":
            out |= {s.name for s in n.outputs if s.name in GEOMETRY_EXTRAS and s.is_linked}
        elif n.bl_idname == "ShaderNodeGroup":
            out |= _tree_geometry_extras(n.node_tree, seen)
    return out


def _tree_reads_attributes(tree, seen=None):
    seen = seen if seen is not None else set()
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.bl_idname in _ATTRIBUTE_NODES:
            return True
        if n.bl_idname == "ShaderNodeNewGeometry" and any(
                s.name in GEOMETRY_EXTRAS and s.is_linked for s in n.outputs):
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


def _evaluated(ob, depsgraph):
    return ob.evaluated_get(depsgraph) if depsgraph is not None else ob


def objects_record(scene, depsgraph=None):
    """Object Info values and world matrices (Blender axes, row-major) of every object;
    evaluated in depsgraph if given."""
    out = {}
    for ob in scene.objects:
        mw = _evaluated(ob, depsgraph).matrix_world
        out[ob.name] = {"color": list(ob.color), "pass_index": ob.pass_index,
                        "random": object_random(ob.name),
                        "matrix_world": [mw[r][c] for r in range(4) for c in range(4)]}
    return out


def light_objects_record(scene, depsgraph=None):
    """Every visible light object (M5 step 8): its settings and frame (Blender axes, row-major)."""
    out = []
    for ob in scene.objects:
        if ob.type != "LIGHT" or ob.hide_render:
            continue
        ev = _evaluated(ob, depsgraph)
        L = ev.data
        mw = ev.matrix_world
        rec = {"name": ob.name, "data": L.name, "type": L.type, "color": list(L.color), "energy": L.energy,
               "exposure": getattr(L, "exposure", 0.0), "normalize": getattr(L, "normalize", True),
               "use_nodes": L.use_nodes, "matrix_world": [mw[r][c] for r in range(4) for c in range(4)],
               "visible_camera": ob.visible_camera, "visible_diffuse": ob.visible_diffuse,
               "visible_glossy": ob.visible_glossy, "visible_transmission": ob.visible_transmission,
               "visible_volume_scatter": ob.visible_volume_scatter, "use_shadow": L.use_shadow,
               "use_temperature": getattr(L, "use_temperature", False)}
        cy = getattr(L, "cycles", None)
        if cy is not None:
            rec["use_mis"] = cy.use_multiple_importance_sampling
            rec["is_portal"] = cy.is_portal
            rec["max_bounces"] = cy.max_bounces
        if L.type in {"POINT", "SPOT"}:
            rec["radius"] = L.shadow_soft_size
            rec["use_soft_falloff"] = L.use_soft_falloff
        if L.type == "SPOT":
            rec["spot_size"] = L.spot_size
            rec["spot_blend"] = L.spot_blend
            rec["use_square"] = L.use_square
        if L.type == "SUN":
            rec["angle"] = L.angle
        if L.type == "AREA":
            rec["shape"] = L.shape
            rec["size"] = L.size
            rec["size_y"] = L.size_y
            rec["spread"] = L.spread
        out.append(rec)
    return out


def export_graphs(scene, base_dir=None, meshes=None, depsgraph=None, render_safe=False, materials=()):
    """Graphs of every material used by a visible object, the world, and lights with nodes.
    meshes: the record prepare_attributes returned for the glTF export, if any. depsgraph:
    object matrices and light settings as evaluated there (the frame being rendered).
    materials: names of more materials to export, those the evaluated geometry uses
    (geometry nodes' Set Material assigns materials no object slot holds)."""
    images = _Images(base_dir, render_safe)
    mats, lights = {}, {}
    slot_materials = []
    for ob in scene.objects:
        if ob.type == "LIGHT" and ob.data.use_nodes and ob.data.name not in lights:
            g = export_tree(ob.data.node_tree, images)
            if g is not None:
                lights[ob.data.name] = g
        slot_materials += [slot.material for slot in getattr(ob, "material_slots", [])]
    for m in slot_materials + [bpy.data.materials.get(n) for n in materials]:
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
           "objects": objects_record(scene, depsgraph)}
    # Scene Time node (Cycles' kernel_data.scene_time): constant for a still.
    fps = scene.render.fps / scene.render.fps_base
    out["scene_time"] = {"frame": float(scene.frame_current), "seconds": scene.frame_current / fps}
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
    out["light_objects"] = light_objects_record(scene, depsgraph)
    return out

