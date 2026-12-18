"""Exports Blender shader node trees as PARHELION graph JSON.

Part of the add-on (M6); blender/parhelion/graphs.py is a script and module front for
the development tools. Call export_graphs(scene, base_dir).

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

On export, the tree is inlined as Blender does before Cycles syncs it
(inline.py, a port of inline_shader_node_tree): node groups are flattened,
reroutes removed, muted nodes replaced by their internal links (an output with
no internal link is left unlinked, so the input it fed keeps its own value),
switches resolved, repeat zones unrolled, closures and bundles resolved, and
nodes with constant inputs folded where Blender folds them. Links that are
muted, invalid or attached to a disabled socket are dropped. Constants are
converted to the socket's type as Blender converts them. Nodes the inliner
makes (Mix nodes for a switch whose selector is not constant, Math nodes for a
conversion to Boolean, input nodes for a constant on an implicit input) are
named "~inlineN". "notes" lists what the inliner reported (Blender shows those
in the node editor; Parhelion prints them as render warnings).

Color Ramp and curve mappings also carry the 256-entry tables Cycles bakes
from them (RAMP_TABLE_SIZE), evaluated through Blender's own API.
Images record their file (written next to the manifest when packed or
generated), colour space and alpha mode.

Sky Texture nodes of type Multiple Scattering carry "cycles_bake": Cycles'
own sky table for the node's settings, rendered here through an OSL camera
that aims one ray at each texel centre (sky/<hash>.exr, Rec.709 RGB), and the
sun disc's colour at its bottom and top edge.
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from .inline import Inliner
from . import light_linking, object_attributes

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


# The colour spaces the renderer reads itself (as Cycles stores them): others are converted
# by the export.
_CYCLES_DIRECT_SPACES = {"sRGB", "Linear Rec.709", "Non-Color"}


def working_space():
    """The file's working colour space (Cycles' scene linear): "Linear Rec.709",
    "Linear Rec.2020" or "ACEScg"."""
    import bpy
    cs = getattr(bpy.data, "colorspace", None)
    return getattr(cs, "working_space", "Linear Rec.709") or "Linear Rec.709"


def scene_linear_name():
    """The colour space name for pixels in scene linear (Blender's float pixels, converted
    images): Linear Rec.709 when that is the working space, else "Scene Linear", which the
    renderer reads as the working space."""
    ws = working_space()
    return "Linear Rec.709" if ws == "Linear Rec.709" else "Scene Linear"


class _Images:
    def __init__(self, base_dir, render_safe=False):
        self.base_dir = Path(base_dir) if base_dir else None
        self.render_safe = render_safe
        self.saved = {}

    def _rel(self, path):
        p = Path(path).resolve()
        if self.base_dir is not None:
            try:
                p = Path(os.path.relpath(p, self.base_dir.resolve()))
            except ValueError:
                pass
        return str(p)

    def record(self, img, iuser=None):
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
        if img.source == "SEQUENCE" and path:
            # Cycles' image_user_file_path: the scene frame's file.
            path = sequence_frame_path(path, image_user_frame(iuser, bpy.context.scene.frame_current))
        elif img.source == "TILED" and path:
            # UDIM: each tile's file (Cycles' ImageManager loads one image per tile).
            tiles = [{"tile": t.number, "file": self._rel(f)} for t in img.tiles
                     if os.path.exists(f := udim_tile_path(path, t.number))]
            if tiles:
                rec["tiles"] = tiles
                path = udim_tile_path(path, tiles[0]["tile"]) if not any(
                    t["tile"] == 1001 for t in tiles) else udim_tile_path(path, 1001)
        elif img.source == "MOVIE" and self.base_dir is not None:
            # A movie: Cycles reads the scene frame's pixels through Blender
            # (BlenderImageLoader). Python reaches only the frame Blender decoded first
            # (frame 1); the renderer warns when Cycles shows another (movie_frame).
            rec["movie_frame"] = image_user_frame(iuser, bpy.context.scene.frame_current)
            if img.name not in self.saved and any(img.size):
                dst = self.base_dir / "images" / (bpy.path.clean_name(img.name) + "_movie.png")
                dst.parent.mkdir(parents=True, exist_ok=True)
                _save_pixels(img, dst)
                self.saved[img.name] = str(dst)
            path = self.saved.get(img.name, "")
        if (not rec["colorspace"] and img.packed_file is None and img.source in {"FILE", "SEQUENCE", "TILED"}
                and path and os.path.exists(path)):
            # A file Blender has not decoded has no colour space yet; Cycles reads the file
            # itself with that empty name, which it does not know, as scene linear
            # (ColorSpaceManager::detect_known_colorspace). Packed and movie images go
            # through Blender's loader, which fills the name in.
            rec["colorspace_unset"] = True
        if (img.packed_file is not None or img.source == "GENERATED" or not path or
                not os.path.exists(path)) and self.base_dir is not None and (packed := self._packed(img)):
            # A packed PNG, JPEG or EXR: the file itself, as an unpacked image would be read.
            path = packed
        elif (img.packed_file is not None or img.source == "GENERATED" or not path or
                not os.path.exists(path)) and self.base_dir is not None:
            if img.name not in self.saved and not any(img.size):
                # No file and no pixels (the file is gone, or packed data Blender cannot
                # read): Cycles renders it in its missing-image colour (magenta,
                # IMAGE_MISSING_RGBA), and so does the renderer.
                rec["missing"] = True
                return rec
            path = self.saved.get(img.name) or self._save(img)
            if not rec["colorspace"]:
                # Blender sets a generated image's colour space only once it builds the
                # pixels, which saving them did.
                rec["colorspace"] = img.colorspace_settings.name
            # Blender holds a float image's pixels in scene linear (data
            # images raw), so the EXR written from them is linear whatever
            # colour space the image names; Cycles reads the same pixels.
            if img.is_float and not img.colorspace_settings.is_data:
                rec["colorspace_source"] = rec["colorspace"]
                rec["colorspace"] = scene_linear_name()
        cs = rec["colorspace"]
        if (cs and cs not in _CYCLES_DIRECT_SPACES and "colorspace_source" not in rec and
                self.base_dir is not None and img.source in {"FILE", "GENERATED"} and
                not img.colorspace_settings.is_data and any(img.size)):
            # Another colour space: Cycles converts the pixels to scene linear through OCIO
            # as it loads them (ImageManager, before filtering); so does the export. Blender
            # holds float pixels in scene linear already.
            key = img.name + "\0linear"
            if key not in self.saved:
                d = self.base_dir / "images"
                d.mkdir(parents=True, exist_ok=True)
                dst = d / (bpy.path.clean_name(img.name) + "_linear.exr")
                _save_pixels(img, dst, convert=None if img.is_float else cs)
                self.saved[key] = str(dst)
            path = self.saved[key]
            rec["colorspace_source"] = cs
            rec["colorspace"] = scene_linear_name()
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

    # Leading bytes of the files the renderer reads (ImageIO, film/exr.h).
    _MAGIC = ((b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"v/1\x01", ".exr"))

    def _packed(self, img):
        """A packed image's own file bytes written to base_dir/images (only when they changed);
        its path, or None when it is not a single packed PNG, JPEG or EXR. Decoding the pixels
        and encoding them again took 45 s for a scene's 144 packed textures."""
        pf = img.packed_file
        if pf is None or img.source != "FILE" or len(img.packed_files) > 1:
            return None
        if img.name in self.saved:
            return self.saved[img.name]
        data = pf.data
        ext = next((e for magic, e in self._MAGIC if data[:len(magic)] == magic), None)
        # A 16-bit PNG (IHDR bit depth) would be read as 8-bit: its pixels go out as float. Not
        # Image.is_float, which decodes the image.
        if ext is None or (ext == ".png" and data[24:25] == b"\x10"):
            return None
        d = self.base_dir / "images"
        d.mkdir(parents=True, exist_ok=True)
        dst = d / (bpy.path.clean_name(img.name) + "_packed" + ext)
        if not dst.exists() or dst.stat().st_size != len(data) or dst.read_bytes() != data:
            dst.write_bytes(data)
        self.saved[img.name] = str(dst)
        return str(dst)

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


def image_user_frame(iuser, cfra):
    """Blender's BKE_image_user_frame_get: the frame of a sequence or movie an image user
    shows at scene frame cfra."""
    if iuser is None:
        return cfra
    n = iuser.frame_duration
    if n == 0:
        return 0
    f = cfra - iuser.frame_start + 1
    if iuser.use_cyclic:
        f %= n
        if f < 0:
            f += n
        if f == 0:
            f = n
    f = min(max(f, 0), n)
    return f + iuser.frame_offset


def sequence_frame_path(path, frame):
    """Blender's BLI_path_sequence_decode/encode: the last run of digits in the file name
    replaced by frame, padded to its length."""
    import re
    head, name = os.path.split(path)
    m = None
    for m in re.finditer(r"\d+", os.path.splitext(name)[0]):
        pass
    if m is None:
        return path
    num = str(frame).zfill(len(m.group(0)))
    return os.path.join(head, name[:m.start()] + num + name[m.end():])


def udim_tile_path(path, tile):
    """Blender's tile file name: <UDIM> as the number, <UVTILE> as u<U>_v<V>."""
    u, v = (tile - 1001) % 10 + 1, (tile - 1001) // 10 + 1
    return path.replace("<UDIM>", str(tile)).replace("<UVTILE>", f"u{u}_v{v}")


def _save_pixels(img, dst, convert=None):
    """img's pixels as dst (PNG for byte images, float32 EXR for float ones), without a
    datablock: what Image.save writes for them. With convert (a colour space name), the
    byte pixels go from it to scene linear through Blender's OCIO config, as an EXR."""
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
    if convert:
        import PyOpenColorIO as OCIO
        cfg = OCIO.GetCurrentConfig()
        proc = cfg.getProcessor(convert, cfg.getRoleColorSpace("scene_linear")).getDefaultCPUProcessor()
        flat = np.ascontiguousarray(rgba.reshape(-1))
        proc.applyRGBA(flat)
        # Cycles keeps the converted byte pixels as half floats (ImageMetaData::finalize).
        rgba = flat.reshape(h, w, 4).astype(np.float16).astype(np.float32)
    if img.is_float or convert:
        import OpenEXR
        hdr = {"compression": OpenEXR.NO_COMPRESSION, "type": OpenEXR.scanlineimage}  # a local cache: speed over size
        with OpenEXR.File(hdr, {"RGBA": np.ascontiguousarray(rgba)}) as f:
            f.write(str(dst))
        return
    b = np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    raw = b"".join(b"\0" + b[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(dst).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
                          chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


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


BAKED_SKY_TYPES = ("MULTIPLE_SCATTERING",)


def _sky_key(node):
    """The node's settings (without sun_rotation) and their bake key."""
    settings = {p.identifier: _plain(getattr(node, p.identifier)) for p in node.bl_rna.properties
                if p.identifier not in _base_props() and p.type not in {"POINTER", "COLLECTION"}}
    settings.pop("sun_rotation", None)
    key = hashlib.sha1(json.dumps([settings, SKY_BAKE_SIZE, bpy.app.version_string],
                                  sort_keys=True).encode()).hexdigest()[:16]
    return settings, key


def bake_sky(node, base_dir, render_safe=False):
    """Cycles' sky table and sun disc for a Multiple Scattering Sky Texture node (the record
    under "cycles_bake"), or None without base_dir. render_safe: baked by a headless Blender
    into cache_root()/sky/<key>, unless already there."""
    if base_dir is None:
        return None
    settings, key = _sky_key(node)
    if render_safe:
        return _bake_sky_elsewhere(settings, key, base_dir)
    d = Path(base_dir) / "sky"
    d.mkdir(parents=True, exist_ok=True)
    # Cycles renders the table in this file's working space (a headless bake: Linear Rec.709).
    ws = working_space()
    tag = "" if ws == "Linear Rec.709" else "_" + ws.replace(" ", "").replace(".", "")
    lut = d / ("ms_%s%s.exr" % (key, tag))
    if not lut.exists():
        _sky_render(node, SKY_BAKE_SIZE, _SKY_LUT_CAMERA, lut, False)
    rec = {"file": os.path.relpath(lut.resolve(), Path(base_dir).resolve()), "size": list(SKY_BAKE_SIZE),
           "blender_version": bpy.app.version_string, "working_space": ws}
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
    _, k2 = _sky_key(node)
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
                    out[k] = self.images.record(v, getattr(node, "image_user", None))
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

    # ---- graph records (inline.Inliner decides which nodes and links)
    def new_record(self, type, name, props):
        nid = len(self.nodes)
        rec = {"id": nid, "type": type, "name": name, "props": props, "inputs": {}}
        self.nodes.append(rec)
        return nid, rec

    def new_node(self, node, name):
        """A record for a node of the tree, with the values of its enabled inputs (the
        inliner then sets the constants and links that reach them)."""
        nid, rec = self.new_record(node.bl_idname, name, self._props(node))
        if node.bl_idname == "ShaderNodeTexSky" and getattr(node, "sky_type", "") in BAKED_SKY_TYPES:
            bake = bake_sky(node, self.images.base_dir, self.images.render_safe)
            if bake is not None:
                rec["props"]["cycles_bake"] = bake
        for inp in node.inputs:
            if not inp.enabled:
                continue
            v = _socket_value(inp)
            if v is not None:
                rec["inputs"][inp.identifier] = v
        if node.bl_idname in VALUE_ON_OUTPUT:
            rec["outputs"] = {o.identifier: _socket_value(o) for o in node.outputs if o.enabled}
        return nid, rec


def _prune(nodes, links, output, extra=()):
    """Only the nodes the output (and the `extra` outputs) reach (the inliner may make nodes it
    then does not use)."""
    into = {}
    for l in links:
        into.setdefault(l[2], []).append(l[0])
    keep, todo = {output, *extra}, [output, *extra]
    while todo:
        for src in into.get(todo.pop(), ()):
            if src not in keep:
                keep.add(src)
                todo.append(src)
    return [n for n in nodes if n["id"] in keep], [l for l in links if l[2] in keep]


def export_tree(tree, images, target="CYCLES", owner=""):
    """Graph JSON for a node tree (material, world or light), or None without an output.
    The tree is inlined as Blender does for Cycles (inline.py); what that reports
    goes to the graph's "notes", prefixed with owner."""
    if tree is None:
        return None
    out = tree.get_output_node(target)
    if out is None:
        return None
    f = _Flattener(images)
    inl = Inliner(f, owner)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 200000))
    try:
        oid = inl.emit(inl.root, out)
        # AOV Output nodes: Cycles runs them after the shader (svm.cpp NODE_AOV_START).
        aovs = [inl.emit(inl.root, n) for n in tree.nodes
                if n.bl_idname == "ShaderNodeOutputAOV" and not n.mute and n.aov_name]
        for n in tree.nodes:   # Warning nodes report even when nothing uses them
            if n.bl_idname == "GeometryNodeWarning" and not n.mute and not n.outputs[0].is_linked:
                inl.output_value(inl.root, n, n.outputs[0])
    finally:
        sys.setrecursionlimit(limit)
    nodes, links = _prune(f.nodes, f.links, oid, aovs)
    g = {"nodes": nodes, "links": links, "output": oid}
    if aovs:
        g["aovs"] = aovs
    if inl.notes:
        g["notes"] = inl.notes
    return g


def _owner_settings(idblock):
    rec = {}
    cy = getattr(idblock, "cycles", None)
    if cy is not None:
        rec["cycles"] = _simple_props(cy)
    return rec


# Node types whose graphs read mesh attributes by name.
_ATTRIBUTE_NODES = {"ShaderNodeAttribute", "ShaderNodeUVMap", "ShaderNodeVertexColor", "ShaderNodeNormalMap",
                    "ShaderNodeTangent", "ShaderNodeVolumeInfo"}  # Volume Info: color, density, flame, temperature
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


def tree_needs_curve_normals(tree, seen=None):
    """Whether a material reads curve normals: Cycles' Principled Hair, Huang model, with an
    elliptical cross-section (PrincipledHairBsdfNode::has_surface_transparent: Aspect Ratio
    not 1, or linked)."""
    seen = seen if seen is not None else set()
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfHairPrincipled" and getattr(n, "model", "") == "HUANG" and not n.mute:
            s = n.inputs.get("Aspect Ratio")
            if s is not None and (s.is_linked or s.default_value != 1.0):
                return True
        if n.bl_idname == "ShaderNodeGroup" and tree_needs_curve_normals(n.node_tree, seen):
            return True
    return False


# Procedural textures read Generated coordinates when their Vector input is
# unlinked (Cycles' TextureNode default texture mapping).
_GENERATED_TEXTURES = {"ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeTexMagic",
                       "ShaderNodeTexGradient", "ShaderNodeTexChecker", "ShaderNodeTexBrick",
                       "ShaderNodeTexWhiteNoise", "ShaderNodeTexGabor"}


def tree_reads_generated(tree, seen=None):
    """Whether a node tree (or its groups) reads Generated texture coordinates: the Texture
    Coordinate node's Generated output, a procedural texture with no Vector link, or a radial
    Tangent."""
    seen = seen if seen is not None else set()
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    for n in tree.nodes:
        if n.mute:
            continue
        idn = n.bl_idname
        if idn == "ShaderNodeTexCoord" and n.outputs["Generated"].is_linked:
            return True
        if idn in _GENERATED_TEXTURES:
            v = n.inputs.get("Vector")
            if v is not None and not v.is_linked:
                return True
        if idn == "ShaderNodeTangent" and n.direction_type == "RADIAL":
            return True
        if idn == "ShaderNodeGroup" and tree_reads_generated(n.node_tree, seen):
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
        ov = getattr(bpy.context.view_layer, "material_override", None)
        if not any(m and m.use_nodes and _tree_reads_attributes(m.node_tree)
                   for m in ([ov] if ov is not None else [s.material for s in ob.material_slots])):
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


def _holdout_objects(view_layer):
    """Names of the objects in view-layer collections set to Holdout (Blender's BASE_HOLDOUT)."""
    names = set()

    def walk(lc, on):
        on = on or lc.holdout
        if on:
            names.update(ob.name for ob in lc.collection.all_objects)
        for c in lc.children:
            walk(c, on)
    if view_layer is not None:
        walk(view_layer.layer_collection, False)
    return names


def objects_record(scene, depsgraph=None):
    """Object Info values and world matrices (Blender axes, row-major) of every object;
    evaluated in depsgraph if given."""
    out = {}
    held = _holdout_objects(depsgraph.view_layer if depsgraph is not None else bpy.context.view_layer)
    links = _light_linking(scene, depsgraph)
    for ob in scene.objects:
        mw = _evaluated(ob, depsgraph).matrix_world
        out[ob.name] = {"color": list(ob.color), "pass_index": ob.pass_index,
                        "random": object_random(ob.name),
                        "matrix_world": [mw[r][c] for r in range(4) for c in range(4)]}
        # Cycles' shadow terminator offset (blender/object.cpp reads Blender's own property,
        # not the add-on's left-over object.cycles one; kernel/light/sample.h shadow_ray_offset)
        out[ob.name]["shadow_terminator_geometry_offset"] = getattr(ob, "shadow_terminator_geometry_offset", 0.1)
        out[ob.name]["shadow_terminator_shading_offset"] = getattr(ob, "shadow_terminator_shading_offset", 0.0)
        # Cycles' object holdout (blender/object.cpp): the object's own OB_HOLDOUT, or its base's
        # BASE_HOLDOUT (a collection set to Holdout), which an instance takes from its instancer.
        if ob.is_holdout:
            out[ob.name]["holdout"] = True
        if ob.name in held:
            out[ob.name]["base_holdout"] = True
        ll = links.record(ob)
        if ll is not None:
            out[ob.name]["light_linking"] = ll
        cy = getattr(ob, "cycles", None)
        if cy is not None and getattr(cy, "ao_distance", 0.0) != 0.0:  # Fast GI (blender/object.cpp)
            out[ob.name]["ao_distance"] = cy.ao_distance
    return out


def _light_linking(scene, depsgraph=None):
    """The scene's light and shadow linking (light_linking.py) over the objects Blender's
    depsgraph evaluates: the scene's and those of instanced collections."""
    obs = {ob.name_full: ob for ob in scene.objects}
    if depsgraph is not None:
        for ob in depsgraph.objects:
            ob = ob.original
            obs.setdefault(ob.name_full, ob)
    return light_linking.LightLinking(obs.values())


def _light_key(L):
    """A light data's key in the "lights" graphs: its full name (linked data from another
    file can share a local one's name)."""
    return L.original.name_full


def _collection_lights(coll, base, prefix, depth=0):
    """(name, object, world matrix) of the lights a collection instance renders: base is the
    instancer's matrix; nested instances recurse, render-hidden children are skipped."""
    if depth > 16 or coll.hide_render:
        return
    off = base @ Matrix.Translation(-Vector(coll.instance_offset))
    for ob in coll.objects:
        if ob.hide_render:
            continue
        if ob.type == "LIGHT":
            yield prefix + "/" + ob.name, ob, off @ ob.matrix_world
        elif ob.instance_type == "COLLECTION" and ob.instance_collection is not None:
            yield from _collection_lights(ob.instance_collection, off @ ob.matrix_world,
                                          prefix + "/" + ob.name, depth + 1)
    for child in coll.children:
        if not child.hide_render:
            for name, ob, mw in _collection_lights(child, base, prefix, depth + 1):
                yield name, ob, mw


def _light_instances(scene, depsgraph=None):
    """(name, object, world matrix) of every light that renders: the scene's own and those in
    collection instances (Cycles lights both). With a depsgraph, its instances (evaluated)."""
    if depsgraph is not None:
        seen = {}
        from .export import viewport_hidden
        for inst in depsgraph.object_instances:
            ob = inst.object
            if ob.type != "LIGHT" or viewport_hidden(inst):
                continue
            name = inst.parent.name + "/" + ob.name if inst.is_instance else ob.name
            n = seen.get(name, 0)
            seen[name] = n + 1
            yield (name if n == 0 else "%s#%d" % (name, n)), ob, inst.matrix_world.copy()
        return
    for ob in scene.objects:
        if ob.type == "LIGHT" and not ob.hide_render:
            yield ob.name, ob, ob.matrix_world.copy()
    for ob in scene.objects:
        if ob.instance_type == "COLLECTION" and ob.instance_collection is not None and not ob.hide_render:
            yield from _collection_lights(ob.instance_collection, ob.matrix_world.copy(), ob.name)


def light_objects_record(scene, depsgraph=None):
    """Every light that renders (M5 step 8), collection instances' included: its settings and
    frame (Blender axes, row-major)."""
    out = []
    links = _light_linking(scene, depsgraph)
    for name, ob, mw in _light_instances(scene, depsgraph):
        L = ob.data
        rec = {"name": name, "data": _light_key(L), "type": L.type, "color": list(L.color), "energy": L.energy,
               "exposure": getattr(L, "exposure", 0.0), "normalize": getattr(L, "normalize", True),
               "use_nodes": L.use_nodes, "matrix_world": [mw[r][c] for r in range(4) for c in range(4)],
               "visible_camera": ob.visible_camera, "visible_diffuse": ob.visible_diffuse,
               "visible_glossy": ob.visible_glossy, "visible_transmission": ob.visible_transmission,
               "visible_volume_scatter": ob.visible_volume_scatter, "use_shadow": L.use_shadow,
               "use_temperature": getattr(L, "use_temperature", False),
               "lightgroup": getattr(ob, "lightgroup", "")}
        ll = links.record(ob)
        if ll is not None:
            rec["light_linking"] = ll
        if rec["use_temperature"]:
            # Cycles multiplies the colour by it (blender/light.cpp:52-56)
            rec["temperature_color"] = list(L.temperature_color)
        cy = getattr(L, "cycles", None)
        if cy is not None:
            rec["use_mis"] = cy.use_multiple_importance_sampling
            rec["is_portal"] = cy.is_portal
            rec["max_bounces"] = cy.max_bounces
            rec["is_caustics_light"] = cy.is_caustics_light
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
    for _, ob, _ in _light_instances(scene, depsgraph):
        if ob.data.use_nodes and _light_key(ob.data) not in lights:
            g = export_tree(ob.data.node_tree, images, owner=f"light '{ob.data.name}'")
            if g is not None:
                lights[_light_key(ob.data)] = g
    for ob in scene.objects:
        slot_materials += [slot.material for slot in getattr(ob, "material_slots", [])]
    # The view layer's Material Override (export.py object_materials) is every object's material.
    vl = depsgraph.view_layer if depsgraph is not None else bpy.context.view_layer
    if getattr(vl, "material_override", None) is not None:
        slot_materials.append(vl.material_override)
    for m in slot_materials + [bpy.data.materials.get(n) for n in materials]:
        if m is None or m.name in mats:
            continue
        rec = {"use_nodes": m.use_nodes}
        rec.update(_owner_settings(m))
        for k in ("surface_render_method", "use_backface_culling", "use_transparency_overlap",
                  "displacement_method", "use_transparent_shadow", "alpha_threshold", "pass_index", "diffuse_color", "roughness", "metallic"):
            if hasattr(m, k):
                rec[k] = _plain(getattr(m, k))
        if m.use_nodes:
            rec["graph"] = export_tree(m.node_tree, images, owner=f"material '{m.name}'")
        mats[m.name] = rec
    out = {"format": 1, "blender_version": bpy.app.version_string, "materials": mats,
           "objects": objects_record(scene, depsgraph)}
    # Attribute nodes of type View Layer (Cycles folds them: resolve_view_layer_attributes).
    vl_names = [n for t, n in object_attributes.used_attributes() if t == "VIEW_LAYER"]
    if vl_names:
        vl = depsgraph.view_layer if depsgraph is not None else bpy.context.view_layer
        out["view_layer_attributes"] = {n: list(object_attributes.view_layer_rgba(scene, vl, n))
                                        for n in vl_names}
    # Scene Time node (Cycles' kernel_data.scene_time): constant for a still.
    fps = scene.render.fps / scene.render.fps_base
    out["scene_time"] = {"frame": float(scene.frame_current), "seconds": scene.frame_current / fps}
    if meshes is not None:
        out["meshes"] = meshes
    # The view layer's World Override or the scene's world; none with its Environment filter off.
    from .scene_export import render_world
    world = render_world(scene, depsgraph.view_layer if depsgraph is not None else bpy.context.view_layer)[0]
    if world is not None:
        w = {"use_nodes": world.use_nodes, "color": list(world.color)}
        w.update(_owner_settings(world))
        vis = getattr(world, "cycles_visibility", None)
        if vis is not None:
            w["cycles_visibility"] = {k: getattr(vis, k) for k in ("camera", "diffuse", "glossy", "transmission", "scatter")}
        if world.use_nodes:
            w["graph"] = export_tree(world.node_tree, images, owner=f"world '{world.name}'")
        out["world"] = w
    if lights:
        out["lights"] = lights
    out["light_objects"] = light_objects_record(scene, depsgraph)
    return out

