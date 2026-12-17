# SPDX-License-Identifier: GPL-3.0-or-later
"""Values of Attribute nodes of type Object, Instancer and View Layer.

Cycles reads them through Blender (blender/object.cpp lookup_instance_property calls
BKE_object_dupli_find_rgba_attribute; blender/shader.cpp resolve_view_layer_attributes calls
BKE_view_layer_find_rgba_attribute) as one RGBA value: per instance for Object and Instancer,
once for View Layer, where Cycles folds it into the graph. This module does the same lookups
in Python; their rules were measured against Cycles renders:

- a name is first a custom property of the data block, then an RNA path from it
  ('["prop"]', 'data["prop"]', 'color', 'render.resolution_x', ...);
- a number or boolean v gives (v, v, v, 1); an array of up to four numbers fills
  (0, 0, 0, 1) from the start; anything else (strings, longer arrays) is not found;
- Object: the object, then its data; Instancer: a Geometry Nodes instance attribute of
  that name, then the instancer object and its data, then the object as for Object;
  View Layer: the view layer, the scene, then its world;
- nothing found: (0, 0, 0, 0).
"""

import bpy

NONE = (0.0, 0.0, 0.0, 0.0)
TYPES = ("OBJECT", "INSTANCER", "VIEW_LAYER")


def rgba(v):
    """Blender's conversion of a property value to RGBA, or None."""
    if isinstance(v, (bool, int, float)):
        f = float(v)
        return (f, f, f, 1.0)
    if isinstance(v, (str, bytes)):
        return None
    if hasattr(v, "to_list"):
        v = v.to_list()
    try:
        seq = list(v)
    except TypeError:
        return None
    if not 1 <= len(seq) <= 4 or not all(isinstance(x, (bool, int, float)) for x in seq):
        return None
    out = [0.0, 0.0, 0.0, 1.0]
    out[:len(seq)] = [float(x) for x in seq]
    return tuple(out)


def find_rgba(holder, name):
    """A custom property, else an RNA path, of holder (an ID or a struct such as a view
    layer) as RGBA, or None."""
    if holder is None or not name:
        return None
    try:
        if name in holder.keys():
            return rgba(holder[name])
    except (TypeError, AttributeError):
        pass
    try:
        return rgba(holder.path_resolve(name))
    except (ValueError, TypeError, AttributeError):
        return None


def object_rgba(ob, name):
    """Attribute type Object: the object, then its data."""
    v = find_rgba(ob, name)
    if v is None and ob is not None:
        v = find_rgba(getattr(ob, "data", None), name)
    return v if v is not None else NONE


class InstanceAttributes:
    """Geometry Nodes instance attributes of instancers, read once per instancer."""

    _FIELDS = {"FLOAT": "value", "INT": "value", "INT8": "value", "BOOLEAN": "value",
               "FLOAT_VECTOR": "vector", "FLOAT2": "vector", "INT32_2D": "value",
               "FLOAT_COLOR": "color", "BYTE_COLOR": "color"}

    def __init__(self):
        self._cache = {}

    def _column(self, parent, name):
        key = (parent.name, name)
        if key not in self._cache:
            col = None
            try:
                gs = parent.evaluated_geometry()   # owns the point cloud: keep it while reading
                pc = gs.instances_pointcloud()
            except (AttributeError, RuntimeError, TypeError):  # not a geometry object (an empty)
                gs = pc = None
            a = pc.attributes.get(name) if pc is not None else None
            field = self._FIELDS.get(a.data_type) if a is not None and a.domain == "POINT" else None
            if field is not None:
                col = [rgba(getattr(d, field)) for d in a.data]
            del gs, pc, a
            self._cache[key] = col
        return self._cache[key]

    def value(self, inst, name):
        """The instance's own attribute of that name, or None."""
        if not inst.is_instance or inst.parent is None:
            return None
        col = self._column(inst.parent, name)
        if col is None:
            return None
        # Geometry Nodes instances' persistent ids are (0, i, ...): the instancer's geometry
        # set, then the instance's index in its instances.
        pid = list(inst.persistent_id)
        i = pid[1] if len(pid) > 1 and pid[1] != 0x7FFFFFFF else pid[0]
        return col[i] if 0 <= i < len(col) else None


def instancer_rgba(inst, ob, name, gn):
    """Attribute type Instancer for depsgraph instance inst of object ob."""
    v = gn.value(inst, name)
    if v is None and inst.is_instance and inst.parent is not None:
        p = inst.parent
        v = find_rgba(p, name)
        if v is None:
            v = find_rgba(getattr(p, "data", None), name)
    return v if v is not None else object_rgba(ob, name)


def view_layer_rgba(scene, view_layer, name):
    """Attribute type View Layer: the view layer, the scene, its world."""
    for holder in (view_layer, scene, scene.world if scene is not None else None):
        v = find_rgba(holder, name)
        if v is not None:
            return v
    return NONE


def _tree_attributes(tree, out, seen):
    if tree is None or tree.as_pointer() in seen:  # embedded trees share their names
        return
    seen.add(tree.as_pointer())
    for n in tree.nodes:
        if n.bl_idname == "ShaderNodeAttribute" and n.attribute_type in TYPES and n.attribute_name:
            out.add((n.attribute_type, n.attribute_name))
        elif n.bl_idname == "ShaderNodeTexCoord" and n.from_instancer:
            out.update({("DUPLI", "generated"), ("DUPLI", "uv")})
        elif n.bl_idname == "ShaderNodeUVMap" and n.from_instancer:
            out.add(("DUPLI", "uv"))
        elif n.bl_idname == "ShaderNodeParticleInfo":
            out.update(("PARTICLE", k) for k in PARTICLE_COLUMNS)
        elif n.bl_idname == "ShaderNodeGroup":
            _tree_attributes(n.node_tree, out, seen)


def used_attributes(idblocks=None):
    """(type, name) of the Object, Instancer and View Layer attributes node trees read:
    those of idblocks (materials, worlds, lights), else of every material, world and light."""
    if idblocks is None:
        idblocks = list(bpy.data.materials) + list(bpy.data.worlds) + list(bpy.data.lights)
    out, seen = set(), set()
    for b in idblocks:
        if b is not None and getattr(b, "node_tree", None) is not None:
            _tree_attributes(b.node_tree, out, seen)
    return sorted(out)


_PREFIX = {"OBJECT": "object:", "INSTANCER": "instancer:", "DUPLI": "dupli:", "PARTICLE": "particle:"}


def instance_keys(used):
    """The instance attribute columns ("object:NAME", "instancer:NAME", "dupli:generated",
    "dupli:uv") of used_attributes."""
    return [_PREFIX[t] + n for t, n in used if t != "VIEW_LAYER"]


PARTICLE_COLUMNS = ("index", "random", "age", "lifetime", "location", "size", "velocity", "angular_velocity")


def _hash_uint2_to_float(kx, ky):
    from .scene_export import hash_uint2
    return hash_uint2(kx, ky) / float(0xFFFFFFFF)


def particle_rgba(inst, name, scene):
    """Cycles' Particle Info (blender/particles.cpp sync_dupli_particle, svm/geometry.h): the
    particle an instance came from, for a parent particle of a particle system; else
    Cycles' dummy particle, all zero (Random: hash_uint2_to_float(0, 0)). Scalars fill
    RGB, as the compiler reads their average."""
    pa, index = None, 0
    psys = inst.particle_system if inst.is_instance else None
    if psys is not None:
        pid = inst.persistent_id[0]
        if 0 <= pid < len(psys.particles):
            pa, index = psys.particles[pid], pid
    def s(v):
        return (float(v), float(v), float(v), 1.0)
    if name == "index":
        return s(index)
    if name == "random":
        return s(_hash_uint2_to_float(index, 0))
    if pa is None:
        return (0.0, 0.0, 0.0, 1.0)
    if name == "age":   # BKE_scene_frame_to_ctime(cfra) - birth time
        r = scene.render
        return s(scene.frame_current * (r.frame_map_new / r.frame_map_old) - pa.birth_time)
    if name == "lifetime":
        return s(pa.lifetime)
    if name == "size":
        return s(pa.size)
    v = {"location": pa.location, "velocity": pa.velocity, "angular_velocity": pa.angular_velocity}[name]
    return (float(v[0]), float(v[1]), float(v[2]), 1.0)


def dupli_rgba(inst, name):
    """Cycles' dupli texture coordinates (blender/object.cpp sync_object), read by Texture
    Coordinate and UV Map with From Instancer: an instance's orco mapped to -0.5..0.5 (Cycles'
    0.5 * orco - 0.5) or its UV; zero for an object that is not an instance."""
    if not inst.is_instance:
        return NONE
    if name == "generated":
        o = inst.orco
        return (0.5 * o[0] - 0.5, 0.5 * o[1] - 0.5, 0.5 * o[2] - 0.5, 1.0)
    uv = inst.uv
    return (uv[0], uv[1], 0.0, 1.0)
