"""Render passes beyond Combined: the view layer's passes as Cycles lists them
(intern/cycles/blender/addon/engine.py list_render_passes), the manifest settings that ask
parhelion for them, and Cryptomatte's name hashes (Cycles' util_murmur_hash3 and
util_hash_to_float, from the Cryptomatte specification 1.0)."""

import struct

# Cycles' pass name -> (parhelion --passes word, channels), for the extended passes
# (kernel K_FP_*). Depth, Position, Normal and the denoising passes go through --passes too
# (engine._wanted_passes).
EXTENDED = (
    ("Mist", "mist", "Z"),
    ("UV", "uv", "UVA"),
    ("Object Index", "object_index", "X"),
    ("Material Index", "material_index", "X"),
    ("Diffuse Direct", "diffuse_direct", "RGB"),
    ("Diffuse Indirect", "diffuse_indirect", "RGB"),
    ("Diffuse Color", "diffuse_color", "RGB"),
    ("Glossy Direct", "glossy_direct", "RGB"),
    ("Glossy Indirect", "glossy_indirect", "RGB"),
    ("Glossy Color", "glossy_color", "RGB"),
    ("Transmission Direct", "transmission_direct", "RGB"),
    ("Transmission Indirect", "transmission_indirect", "RGB"),
    ("Transmission Color", "transmission_color", "RGB"),
    ("Volume Direct", "volume_direct", "RGB"),
    ("Volume Indirect", "volume_indirect", "RGB"),
    ("Emission", "emission", "RGB"),
    ("Environment", "environment", "RGB"),
    ("Ambient Occlusion", "ao", "RGB"),
    ("Debug Sample Count", "sample_count", "X"),
    ("Render Time", "render_time", "X"),          # zero, as Cycles' GPU devices write it
    ("Shadow Catcher", "shadow_catcher", "RGB"),
    ("Vector", "vector", "XYZW"),   # needs motion blur off, as Cycles (zero with it on)
    # Denoising Data beyond Albedo and Normal (those two: engine._wanted_passes)
    ("Denoising Specular Albedo", "denoising_specular_albedo", "RGB"),
    ("Denoising Roughness", "denoising_roughness", "X"),
    ("Denoising Depth", "denoising_depth", "Z"),
)

_FLAGS = {  # Cycles' pass name -> (view layer or its .cycles, property)
    "Mist": (False, "use_pass_mist"),
    "UV": (False, "use_pass_uv"),
    "Object Index": (False, "use_pass_object_index"),
    "Material Index": (False, "use_pass_material_index"),
    "Diffuse Direct": (False, "use_pass_diffuse_direct"),
    "Diffuse Indirect": (False, "use_pass_diffuse_indirect"),
    "Diffuse Color": (False, "use_pass_diffuse_color"),
    "Glossy Direct": (False, "use_pass_glossy_direct"),
    "Glossy Indirect": (False, "use_pass_glossy_indirect"),
    "Glossy Color": (False, "use_pass_glossy_color"),
    "Transmission Direct": (False, "use_pass_transmission_direct"),
    "Transmission Indirect": (False, "use_pass_transmission_indirect"),
    "Transmission Color": (False, "use_pass_transmission_color"),
    "Volume Direct": (True, "use_pass_volume_direct"),
    "Volume Indirect": (True, "use_pass_volume_indirect"),
    "Emission": (False, "use_pass_emit"),
    "Environment": (False, "use_pass_environment"),
    "Ambient Occlusion": (False, "use_pass_ambient_occlusion"),
    "Debug Sample Count": (True, "pass_debug_sample_count"),
    "Render Time": (True, "pass_render_time"),
    "Shadow Catcher": (True, "use_pass_shadow_catcher"),
    "Vector": (False, "use_pass_vector"),
    "Denoising Specular Albedo": (True, "denoising_store_passes"),
    "Denoising Roughness": (True, "denoising_store_passes"),
    "Denoising Depth": (True, "denoising_store_passes"),
}

# Cycles' passes parhelion does not write (warned when on).
UNSUPPORTED = (
    (True, "use_pass_volume_scatter", "Volume Scatter"),
    (True, "use_pass_volume_transmit", "Volume Transmit"),
    (True, "use_pass_volume_majorant", "Volume Majorant"),
)


def _flag(view_layer, cycles, prop):
    owner = getattr(view_layer, "cycles", None) if cycles else view_layer
    return bool(getattr(owner, prop, False)) if owner is not None else False


def crypto_depth(view_layer):
    """Cycles' Cryptomatte float4 slots per type: (min(16, levels) + 1) // 2."""
    return (min(16, view_layer.pass_cryptomatte_depth) + 1) // 2


def crypto_types(view_layer):
    return [t for t, p in (("object", "use_pass_cryptomatte_object"), ("material", "use_pass_cryptomatte_material"),
                           ("asset", "use_pass_cryptomatte_asset")) if getattr(view_layer, p, False)]


def aovs(view_layer):
    """The view layer's valid AOVs as (name, is_color), in order."""
    return [(a.name, a.type != "VALUE") for a in view_layer.aovs if a.is_valid]


def light_groups(view_layer):
    return [g.name for g in getattr(view_layer, "lightgroups", [])]


def pass_list(view_layer):
    """Cycles' list_render_passes for the extended passes, AOVs, Cryptomatte and light groups:
    (name, channels, type)."""
    out = []
    for name, _, chans in EXTENDED:
        cycles, prop = _FLAGS[name]
        if _flag(view_layer, cycles, prop):
            out.append((name, chans, "VALUE" if len(chans) == 1 else ("VECTOR" if chans in ("UVA", "XYZW") else "COLOR")))
    depth = crypto_depth(view_layer)
    for t in crypto_types(view_layer):
        for i in range(depth):
            out.append((f"Crypto{t.capitalize()}{i:02d}", "rgba", "COLOR"))
    for name, color in aovs(view_layer):
        out.append((name, "RGBA", "COLOR") if color else (name, "X", "VALUE"))
    for g in light_groups(view_layer):
        out.append((f"Combined_{g}", "RGB", "COLOR"))
    return out


def manifest_passes(scene, view_layer, warn):
    """The manifest's "passes" settings (app/cli.cpp apply_manifest), or None without any.
    Cycles reads the mist from the scene's world and the world's light group from the world it
    syncs (the layer's World Override, else the scene's)."""
    words = [w for name, w, _ in EXTENDED if _flag(view_layer, *_FLAGS[name])]
    for cycles, prop, name in UNSUPPORTED:
        if _flag(view_layer, cycles, prop):
            warn(f"view layer {view_layer.name}: the {name} pass is not supported; it is not written")
    # Cycles adds the denoising motion passes with motion blur off (engine.py list_render_passes).
    if (_flag(view_layer, True, "denoising_store_passes") and _flag(view_layer, True, "denoising_store_motion_passes")
            and not (scene.render.use_motion_blur and view_layer.use_motion_blur)):
        warn(f"view layer {view_layer.name}: the Denoising Backward Motion and Denoising Specular Motion passes "
             "are not supported; they are not written")
    ct = crypto_types(view_layer)
    av = aovs(view_layer)
    lg = light_groups(view_layer)
    if not (words or ct or av or lg):
        return None
    out = {"passes": words, "pass_alpha_threshold": view_layer.pass_alpha_threshold}
    world = scene.world
    if "mist" in words and world is not None:
        ms = world.mist_settings
        falloff = {"LINEAR": 1.0, "QUADRATIC": 2.0, "INVERSE_QUADRATIC": 0.5}.get(ms.falloff, 2.0)
        out["mist"] = [ms.start, ms.depth, falloff]
    if ct:
        out["cryptomatte"] = ct
        out["cryptomatte_depth"] = crypto_depth(view_layer)
    if av:
        out["aovs"] = [{"name": n, "color": c} for n, c in av]
    if lg:
        out["light_groups"] = lg
        w = getattr(view_layer, "world_override", None) or scene.world
        if w is not None and getattr(w, "lightgroup", ""):
            out["world_lightgroup"] = w.lightgroup
    return out


def _rotl(x, r):
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def murmur3(data, seed=0):
    """Cycles' util_murmur_hash3 (MurmurHash3 x86 32-bit) of bytes."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed
    n = len(data) // 4
    for i in range(n):
        k = int.from_bytes(data[i * 4:i * 4 + 4], "little")
        k = (_rotl((k * c1) & 0xFFFFFFFF, 15) * c2) & 0xFFFFFFFF
        h = (_rotl(h ^ k, 13) * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[n * 4:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (_rotl((k * c1) & 0xFFFFFFFF, 15) * c2) & 0xFFFFFFFF
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def hash_to_float(h):
    """Cycles' util_hash_to_float: the hash as a float with its exponent kept in 1..254."""
    exponent = min(max((h >> 23) & 0xFF, 1), 254)
    bits = (h & 0x80000000) | (exponent << 23) | (h & 0x7FFFFF)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def crypto_id(name):
    """A Cryptomatte id: Cycles hashes the ID name's UTF-8 bytes."""
    return hash_to_float(murmur3(name.encode("utf-8")))


def asset_name(ob):
    """Cycles' Cryptomatte asset (blender/object.cpp): the object's topmost parent, or itself."""
    p = ob.parent
    if p is None:
        return ob.name
    while p.parent is not None:
        p = p.parent
    return p.name


def manifest_json(names):
    """A Cryptomatte manifest: {"name":"<hash hex>",...}, as Cycles' get_cryptomatte_*."""
    return "{" + ",".join(f'"{n}":"{murmur3(n.encode("utf-8")):08x}"' for n in sorted(set(names))) + "}"
