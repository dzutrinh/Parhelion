"""Shader node tree inlining, as Blender does it before Cycles syncs a tree.

A port of Blender's inline_shader_node_tree (source/blender/nodes/intern/
shader_nodes_inline.cc, GPL-2.0-or-later), which Cycles' shader sync runs with
repeat zones never preserved (blender/shader.cpp). It evaluates the tree from
its output, socket by socket, in a context (the group nodes, repeat iterations
and closure evaluations it was reached through), and writes the nodes the
renderer has to run into a flat graph:

- node groups, reroutes, muted nodes and Implicit Conversion nodes vanish;
- Switch, Index Switch, Menu Switch and Enable Output pick their input when the
  selector is constant, and become Mix nodes (or a chain of them) when it is not
  (float, integer, boolean, vector, colour and shader values);
- repeat zones are unrolled (their iteration count must be constant);
- closures, bundles and Evaluate Closure are resolved to the values they carry;
- nodes whose inputs are all constant are folded where Blender folds them
  (the subset below), string nodes are evaluated, and Warning nodes report.

Values follow Blender's SocketValue: a constant (Const), a link to an exported
node output (Link), an unlinked input socket (Input), the type's default
(FALLBACK), nothing (DANGLING), a closure zone, a bundle or a multi-input list.
Conversions between socket types are Blender's (bke::DataTypeConversions), the
linked ones to Boolean made explicit with Math nodes as the inliner does.

Differences, reported where they matter: constant folding covers the Value,
Integer, Boolean, Vector, String and Special Characters inputs, Math (all but
the trigonometric, logarithmic and smooth operations), Integer and Boolean
Math, Get Vector Component, Combine and Separate XYZ, Clamp and the string
nodes but Find in String, Match String and Format String (those report an
error). Only Material, World and Light outputs at the tree's top level count,
and Warning nodes report when their output is used or they sit outside any
zone.
"""

import math
import struct

FALLBACK = object()
DANGLING = object()

PRIMITIVE = {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA", "STRING", "MENU"}
NUMERIC = {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA"}
GROUP_TYPES = {"ShaderNodeGroup", "NodeCustomGroup", "GeometryNodeGroup"}
STRING_NODES = {"FunctionNodeFindInString", "FunctionNodeFormatString", "FunctionNodeInputSpecialCharacters",
                "FunctionNodeInputString", "FunctionNodeMatchString", "FunctionNodeReplaceString",
                "FunctionNodeReverseString", "FunctionNodeSetStringCase", "FunctionNodeSliceString",
                "FunctionNodeStringLength", "FunctionNodeStringToValue", "FunctionNodeTrimString",
                "FunctionNodeValueToString"}
# Rec.709 luminance (Blender's default colour management; Cycles' linear_rgb_to_gray).
LUMA = (0.2126729, 0.7151522, 0.0721750)


class Const:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


class Link:
    __slots__ = ("nid", "sock")

    def __init__(self, nid, sock):
        self.nid = nid
        self.sock = sock


class Input:
    """The value of an unlinked input socket (Blender's InputSocketValue)."""
    __slots__ = ("sock",)

    def __init__(self, sock):
        self.sock = sock


class ClosureValue:
    __slots__ = ("out", "ctx")

    def __init__(self, out, ctx):
        self.out = out
        self.ctx = ctx


class BundleValue:
    __slots__ = ("items",)

    def __init__(self, items):
        self.items = items  # [(key, value, socket type)]


class MultiValue:
    __slots__ = ("values",)

    def __init__(self, values):
        self.values = values


class Sock:
    """A socket of a node the inliner adds (Mix, Math, input nodes)."""
    __slots__ = ("identifier", "type", "hide_value")

    def __init__(self, identifier, type, hide_value=False):
        self.identifier = identifier
        self.type = type
        self.hide_value = hide_value


class Ctx:
    """Where a node is evaluated: a chain of group nodes ("G"), repeat
    iterations ("R") and closure evaluations ("C"), as Blender's compute contexts."""

    def __init__(self, parent=None, kind=None, node=None, iteration=0, eval_ctx=None, closure_out=None):
        self.parent = parent
        self.kind = kind
        self.node = node              # group node, repeat output, or Evaluate Closure node
        self.iteration = iteration
        self.eval_ctx = eval_ctx
        self.closure_out = closure_out
        self.children = {}
        if parent is None:
            self.key = ""
        else:
            if kind == "G":
                part = node.name
            elif kind == "R":
                part = f"{node.name}#{iteration}"
            else:
                part = f"{node.name}({eval_ctx.key})>{closure_out.name}"
            self.key = part if not parent.key else parent.key + "/" + part

    def child(self, kind, node, iteration=0, eval_ctx=None, closure_out=None):
        k = (kind, node.as_pointer(), iteration, eval_ctx.key if eval_ctx else None,
             closure_out.as_pointer() if closure_out else None)
        c = self.children.get(k)
        if c is None:
            c = self.children[k] = Ctx(self, kind, node, iteration, eval_ctx, closure_out)
        return c


def f32(x):
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def i32(x):
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _trunc(f):
    if f != f:
        return 0
    if f >= 2147483647.0:
        return 2147483647
    if f <= -2147483648.0:
        return -2147483648
    return int(f)


def default_of(t):
    return {"VALUE": 0.0, "INT": 0, "BOOLEAN": False, "VECTOR": (0.0, 0.0, 0.0), "RGBA": (0.0, 0.0, 0.0, 0.0),
            "STRING": "", "MENU": None}.get(t)


def socket_default(sock):
    """The value an unlinked socket holds, typed by its socket type."""
    if not hasattr(sock, "default_value"):
        return None
    v = sock.default_value
    t = sock.type
    if t == "VALUE":
        return float(v)
    if t == "INT":
        return int(v)
    if t == "BOOLEAN":
        return bool(v)
    if t == "VECTOR":
        v = list(v)[:3]
        return tuple(float(x) for x in v + [0.0] * (3 - len(v)))
    if t == "RGBA":
        return tuple(float(x) for x in v)
    if t in {"STRING", "MENU"}:
        return str(v)
    return None


def _implicit(sock):
    """Whether an unlinked input has no value of its own (an implicit field
    input, such as a texture's Vector, rather than NODE_DEFAULT_INPUT_VALUE)."""
    node = sock.node
    if node.bl_idname in GROUP_TYPES and node.node_tree is not None:
        for item in node.node_tree.interface.items_tree:
            if getattr(item, "item_type", "") == "SOCKET" and item.in_out == "INPUT" \
                    and item.identifier == sock.identifier:
                return getattr(item, "default_input", "VALUE") != "VALUE"
        return False
    if node.bl_idname in {"NodeGroupOutput", "NodeGroupInput"}:
        return False
    return bool(getattr(sock, "hide_value", False))


def to_primitive(value, t):
    """The constant a value stands for as socket type t, else None (SocketValue::to_primitive)."""
    if isinstance(value, Const):
        return value.v
    if isinstance(value, Input):
        if _implicit(value.sock):
            return None
        return socket_default(value.sock)
    if value is FALLBACK and t in PRIMITIVE:
        return default_of(t)
    return None


def _gray(c):
    return f32(LUMA[0] * c[0] + LUMA[1] * c[1] + LUMA[2] * c[2])


def convert_primitive(v, f, t):
    """Blender's implicit conversion of a constant from socket type f to t, or None."""
    if f == t:
        return v
    if f not in NUMERIC or t not in NUMERIC:
        return None
    if f == "VALUE":
        s = v
    elif f == "INT":
        s = float(v)
    elif f == "BOOLEAN":
        s = 1.0 if v else 0.0
    elif f == "VECTOR":
        s = None
    else:
        s = None
    if t == "VALUE":
        if s is not None:
            return f32(s)
        return _gray(v) if f == "RGBA" else f32((v[0] + v[1] + v[2]) / 3.0)
    if t == "INT":
        if f == "BOOLEAN":
            return 1 if v else 0
        if f == "INT":
            return v
        if s is not None:
            return _trunc(s)
        return _trunc(_gray(v) if f == "RGBA" else f32((v[0] + v[1] + v[2]) / 3.0))
    if t == "BOOLEAN":
        if s is not None:
            return s > 0.0
        if f == "VECTOR":
            return v[0] != 0.0 or v[1] != 0.0 or v[2] != 0.0
        return _gray(v) > 0.0
    if t == "VECTOR":
        if s is not None:
            return (f32(s),) * 3
        return tuple(v[:3])
    if t == "RGBA":
        if s is not None:
            return (f32(s),) * 3 + (1.0,)
        if f == "VECTOR":
            return tuple(v[:3]) + (1.0,)
        return tuple(v)
    return None


def to_json(v, t):
    if t == "VECTOR":
        return [float(x) for x in v]
    if t == "RGBA":
        return [float(x) for x in v]
    return v


def _mix_type(t):
    return {"VALUE": "VALUE", "INT": "VALUE", "BOOLEAN": "VALUE", "VECTOR": "VECTOR", "RGBA": "RGBA",
            "SHADER": "SHADER"}.get(t)


def _inputs(node):
    return [s for s in node.inputs if s.enabled and s.type != "CUSTOM"]


def _outputs(node):
    return [s for s in node.outputs if s.enabled and s.type != "CUSTOM"]


def _out_index(node, sock):
    for i, s in enumerate(node.outputs):
        if s.identifier == sock.identifier:
            return i
    return -1


def _use_link(l):
    return not l.is_muted and l.is_valid and l.from_socket.enabled and l.from_node.bl_idname != "NodeUndefined"


# ---- constant folding (the nodes' multi-functions)

def _fmath(op, a, b, c):
    if op == "ADD":
        return a + b
    if op == "SUBTRACT":
        return a - b
    if op == "MULTIPLY":
        return a * b
    if op == "DIVIDE":
        return a / b if b != 0.0 else 0.0
    if op == "MULTIPLY_ADD":
        return a * b + c
    if op == "POWER":
        if a < 0.0 and b != float(_trunc(b)):
            return 0.0
        try:
            return math.pow(a, b)
        except (OverflowError, ValueError, ZeroDivisionError):
            return math.inf if a == 0.0 else 0.0
    if op == "SQRT":
        return math.sqrt(max(a, 0.0))
    if op == "INVERSE_SQRT":
        return 1.0 / math.sqrt(a) if a > 0.0 else 0.0
    if op == "ABSOLUTE":
        return abs(a)
    if op == "RADIANS":
        return a * f32(math.pi / 180.0)
    if op == "DEGREES":
        return a * f32(180.0 / math.pi)
    if op == "MINIMUM":
        return min(a, b)
    if op == "MAXIMUM":
        return max(a, b)
    if op == "LESS_THAN":
        return 1.0 if a < b else 0.0
    if op == "GREATER_THAN":
        return 1.0 if a > b else 0.0
    if op == "SIGN":
        return 0.0 if a == 0.0 else math.copysign(1.0, a)
    if op == "COMPARE":
        return 1.0 if (a == b or abs(a - b) <= max(c, 1.1920929e-7)) else 0.0
    if op == "ROUND":
        return math.floor(a + 0.5)
    if op == "FLOOR":
        return math.floor(a)
    if op == "CEIL":
        return math.ceil(a)
    if op == "TRUNC":
        return float(math.trunc(a))
    if op == "FRACT":
        return a - math.floor(a)
    if op == "MODULO":
        return math.fmod(a, b) if b != 0.0 else 0.0
    if op == "FLOORED_MODULO":
        return a - math.floor(a / b) * b if b != 0.0 else 0.0
    if op == "SNAP":
        return math.floor(a / b) * b if b != 0.0 else 0.0
    if op == "WRAP":
        r = b - c
        return a - r * math.floor((a - c) / r) if r != 0.0 else c
    if op == "PINGPONG":
        if b == 0.0:
            return 0.0
        x = (a - b) / (2.0 * b)
        return abs((x - math.floor(x)) * 2.0 * b - b)
    if op == "EXPONENT":
        try:
            return math.exp(a)
        except OverflowError:
            return math.inf
    # Blender's safe math (BLI_math_base_safe.h, NODE_MATH multi-functions).
    if op == "LOGARITHM":
        return math.log(a) / math.log(b) if a > 0.0 and b > 0.0 and b != 1.0 else 0.0
    if op == "SINE":
        return math.sin(a) if math.isfinite(a) else math.nan
    if op == "COSINE":
        return math.cos(a) if math.isfinite(a) else math.nan
    if op == "TANGENT":
        return math.tan(a) if math.isfinite(a) else math.nan
    if op == "ARCSINE":
        return math.asin(min(max(a, -1.0), 1.0))
    if op == "ARCCOSINE":
        return math.acos(min(max(a, -1.0), 1.0))
    if op == "ARCTANGENT":
        return math.atan(a)
    if op == "ARCTAN2":
        return math.atan2(a, b)
    if op in ("SINH", "COSH"):
        try:
            return math.sinh(a) if op == "SINH" else math.cosh(a)
        except OverflowError:
            return math.copysign(math.inf, a) if op == "SINH" else math.inf
    if op == "TANH":
        return math.tanh(a)
    if op in ("SMOOTH_MIN", "SMOOTH_MAX"):
        s = -1.0 if op == "SMOOTH_MAX" else 1.0
        x, y = s * a, s * b
        if c != 0.0:
            h = max(c - abs(x - y), 0.0) / c
            return s * (min(x, y) - h * h * h * c * (1.0 / 6.0))
        return s * min(x, y)
    return None


def _v3(v):
    return tuple(float(x) for x in v[:3])


def _vnormalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v) if n != 0.0 else (0.0, 0.0, 0.0)


def _vmath(op, a, b, c, s):
    """Blender's Vector Math multi-functions (node_shader_vector_math.cc): (vector, value)."""
    a, b, c = _v3(a), _v3(b), _v3(c)
    dot = lambda u, v: u[0] * v[0] + u[1] * v[1] + u[2] * v[2]   # noqa: E731
    per = lambda f: (tuple(f(*t) for t in zip(a, b, c)), 0.0)     # noqa: E731
    if op == "ADD":
        return per(lambda x, y, z: x + y)
    if op == "SUBTRACT":
        return per(lambda x, y, z: x - y)
    if op == "MULTIPLY":
        return per(lambda x, y, z: x * y)
    if op == "DIVIDE":
        return per(lambda x, y, z: x / y if y != 0.0 else 0.0)
    if op == "MULTIPLY_ADD":
        return per(lambda x, y, z: x * y + z)
    if op == "CROSS_PRODUCT":
        return ((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]), 0.0)
    if op == "PROJECT":
        d = dot(b, b)
        k = dot(a, b) / d if d != 0.0 else 0.0
        return (tuple(x * k for x in b), 0.0)
    if op == "REFLECT":
        n = _vnormalize(b)
        k = 2.0 * dot(n, a)
        return (tuple(x - k * y for x, y in zip(a, n)), 0.0)
    if op == "REFRACT":
        n = _vnormalize(b)
        d = dot(n, a)
        k = 1.0 - s * s * (1.0 - d * d)
        if k < 0.0:
            return ((0.0, 0.0, 0.0), 0.0)
        return (tuple(s * x - (s * d + math.sqrt(k)) * y for x, y in zip(a, n)), 0.0)
    if op == "FACEFORWARD":
        return (a if dot(c, b) < 0.0 else tuple(-x for x in a), 0.0)
    if op == "DOT_PRODUCT":
        return ((0.0, 0.0, 0.0), dot(a, b))
    if op == "DISTANCE":
        return ((0.0, 0.0, 0.0), math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))
    if op == "LENGTH":
        return ((0.0, 0.0, 0.0), math.sqrt(dot(a, a)))
    if op == "SCALE":
        return (tuple(x * s for x in a), 0.0)
    if op == "NORMALIZE":
        return (_vnormalize(a), 0.0)
    if op == "ABSOLUTE":
        return per(lambda x, y, z: abs(x))
    if op == "POWER":
        return per(lambda x, y, z: _fmath("POWER", x, y, 0.0))
    if op == "SIGN":
        return per(lambda x, y, z: _fmath("SIGN", x, 0.0, 0.0))
    if op == "MINIMUM":
        return per(lambda x, y, z: min(x, y))
    if op == "MAXIMUM":
        return per(lambda x, y, z: max(x, y))
    if op == "FLOOR":
        return per(lambda x, y, z: math.floor(x))
    if op == "CEIL":
        return per(lambda x, y, z: math.ceil(x))
    if op == "FRACTION":
        return per(lambda x, y, z: x - math.floor(x))
    if op == "MODULO":
        return per(lambda x, y, z: math.fmod(x, y) if y != 0.0 else 0.0)
    if op == "WRAP":
        return per(lambda x, y, z: _fmath("WRAP", x, y, z))
    if op == "SNAP":
        return per(lambda x, y, z: math.floor(x / y) * y if y != 0.0 else 0.0)
    if op in ("SINE", "COSINE", "TANGENT"):
        return per(lambda x, y, z: _fmath(op, x, 0.0, 0.0))
    return None


def _map_range(interp, v, fmin, fmax, tmin, tmax, steps, clamp):
    """Blender's Map Range (node_shader_map_range.cc) for one channel."""
    d = fmax - fmin
    if interp == "LINEAR":
        f = (v - fmin) / d if d != 0.0 else 0.0
        r = tmin + f * (tmax - tmin)
    elif interp == "STEPPED":
        f = (v - fmin) / d if d != 0.0 else 0.0
        f = math.floor(f * (steps + 1.0)) / steps if steps > 0.0 else 0.0
        r = tmin + f * (tmax - tmin)
    elif interp in ("SMOOTHSTEP", "SMOOTHERSTEP"):
        if fmin > fmax:
            f = 1.0 - min(max((v - fmax) / (fmin - fmax), 0.0), 1.0)
        else:
            f = min(max((v - fmin) / d, 0.0), 1.0) if d != 0.0 else (0.0 if v < fmin else 1.0)
        f = (3.0 - 2.0 * f) * f * f if interp == "SMOOTHSTEP" else f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
        return tmin + f * (tmax - tmin)
    else:
        return None
    if clamp:
        lo, hi = (tmin, tmax) if tmin <= tmax else (tmax, tmin)
        r = min(max(r, lo), hi)
    return r


_RGB_BLENDS = {
    "MIX": lambda a, b, t: a + (b - a) * t,
    "ADD": lambda a, b, t: a + b * t,
    "MULTIPLY": lambda a, b, t: a * (1.0 - t + t * b),
    "SUBTRACT": lambda a, b, t: a - b * t,
    "DIVIDE": lambda a, b, t: (1.0 - t) * a + t * a / b if b != 0.0 else a,
    "DIFFERENCE": lambda a, b, t: (1.0 - t) * a + t * abs(a - b),
    "EXCLUSION": lambda a, b, t: max((1.0 - t) * a + t * (a + b - 2.0 * a * b), 0.0),
    "DARKEN": lambda a, b, t: (1.0 - t) * a + t * min(a, b),
    "LIGHTEN": lambda a, b, t: (1.0 - t) * a + t * max(a, b),
    "SCREEN": lambda a, b, t: 1.0 - ((1.0 - t) + t * (1.0 - b)) * (1.0 - a),
}


def _cdiv(a, b):
    """C's truncating integer division."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _cmod(a, b):
    return a - b * _cdiv(a, b)


def _idiv_floor(a, b):
    d = _cdiv(a, b)
    r = _cmod(a, b)
    return d - int((a < 0) != (b < 0)) if r != 0 else d


def _igcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def _imath(op, a, b, c):
    """Integer Math (Blender's node_fn_integer_math; Cycles' svm_integer_math), 32-bit."""
    if op == "ADD":
        return i32(a + b)
    if op == "SUBTRACT":
        return i32(a - b)
    if op == "MULTIPLY":
        return i32(a * b)
    if op == "DIVIDE":
        return i32(_cdiv(a, b)) if b != 0 else 0
    if op == "MULTIPLY_ADD":
        return i32(a * b + c)
    if op == "POWER":
        if b < 0:
            if a in (1, -1):
                return -1 if (a < 0 and (b & 1)) else 1
            return 0
        r = 1
        base, e = a, b
        while e:
            if e & 1:
                r = i32(r * base)
            e >>= 1
            base = i32(base * base)
        return r
    if op == "FLOORED_MODULO":
        return i32(_cmod(_cmod(a, b) + b, b)) if b != 0 else 0
    if op == "ABSOLUTE":
        return i32(abs(a))
    if op == "MINIMUM":
        return min(a, b)
    if op == "MAXIMUM":
        return max(a, b)
    if op == "GCD":
        return i32(_igcd(a, b))
    if op == "LCM":
        g = _igcd(a, b)
        return i32(abs(_cdiv(a, g) * b)) if g else 0
    if op == "NEGATE":
        return i32(-a)
    if op == "SIGN":
        return (a > 0) - (a < 0)
    if op == "DIVIDE_FLOOR":
        return i32(_idiv_floor(a, b)) if b != 0 else 0
    if op == "DIVIDE_CEIL":
        return i32(-_idiv_floor(a, -b)) if b != 0 else 0
    if op == "DIVIDE_ROUND":
        ab = abs(b)
        sb = (b > 0) - (b < 0)
        if a >= 0:
            return i32((_cdiv(2 * a + ab, 2 * ab) if ab else 0) * sb)
        return i32(-(_cdiv(2 * -a + ab, 2 * ab) if ab else 0) * sb)
    if op == "MODULO":
        return _cmod(a, b) if b != 0 else 0
    return None


def _bmath(op, a, b):
    return {"AND": a and b, "OR": a or b, "NOT": not a, "NAND": not (a and b), "NOR": not (a or b),
            "XNOR": a == b, "XOR": a != b, "IMPLY": (not a) or b, "NIMPLY": a and not b}.get(op)


class Inliner:
    """Evaluates one tree (export_tree). emit(ctx, node, rec_inputs) builds the
    graph JSON records through the callbacks of graphs._Flattener."""

    def __init__(self, flattener, owner):
        self.f = flattener
        self.owner = owner
        self.root = Ctx()
        self.values = {}
        self.emitted = {}
        self.notes = []
        self.repeat_inputs = {}
        self.synth = 0

    # ---- reporting

    def report(self, ctx, node, message):
        where = f"node '{node.name}'" + (f" (in {ctx.key})" if ctx.key else "")
        note = f"{self.owner}: {where}: {message}" if self.owner else f"{where}: {message}"
        if note not in self.notes:
            self.notes.append(note)

    # ---- values

    def input_value(self, ctx, node, inp):
        """The value of an input socket, converted to its type (handle_input_socket)."""
        key = (ctx.key, node.as_pointer(), "i:" + inp.identifier)
        v = self.values.get(key)
        if v is None:
            v = self.values[key] = self._input_value(ctx, node, inp)
        return v

    def _input_value(self, ctx, node, inp):
        may_dangle = node.bl_idname == "NodeReroute" or node.mute
        if inp.is_multi_input:
            return MultiValue([self.output_value(ctx, l.from_node, l.from_socket)
                               for l in inp.links if _use_link(l)])
        used = None
        for l in inp.links:
            if _use_link(l):
                used = l
        if used is None:
            return DANGLING if may_dangle else Input(inp)
        v = self.output_value(ctx, used.from_node, used.from_socket)
        if v is DANGLING:
            return DANGLING if may_dangle else Input(inp)
        return self.convert(v, used.from_socket.type, inp.type, ctx, node)

    def output_value(self, ctx, node, sock):
        key = (ctx.key, node.as_pointer(), sock.identifier)
        v = self.values.get(key)
        if v is None:
            v = self.values[key] = self._output_value(ctx, node, sock)
        return v

    def forward(self, ctx, node, sock, inp, in_ctx=None):
        """The value of input inp (of node, in in_ctx) passed on to output sock."""
        v = self.input_value(in_ctx or ctx, node, inp)
        return self.convert(v, inp.type, sock.type, ctx, node)

    def _output_value(self, ctx, node, sock):
        idn = node.bl_idname
        if idn == "NodeReroute":
            return self.forward(ctx, node, sock, node.inputs[0])
        if node.mute:
            v = self.internal_link(ctx, node, sock)
            return DANGLING if v is None else v
        if idn in GROUP_TYPES:
            return self.group(ctx, node, sock)
        if idn == "NodeGroupInput":
            return self.group_input(ctx, node, sock)
        handler = _HANDLERS.get(idn)
        if handler is not None:
            return handler(self, ctx, node, sock)
        return self.eval(ctx, node, sock)

    def internal_link(self, ctx, node, sock):
        for il in node.internal_links:
            if il.to_socket.identifier != sock.identifier:
                continue
            src = il.from_socket
            if src.is_multi_input:
                l = next((l for l in src.links if _use_link(l)), None)
                if l is None:
                    return None
                v = self.output_value(ctx, l.from_node, l.from_socket)
                return self.convert(v, l.from_socket.type, sock.type, ctx, node)
            return self.forward(ctx, node, sock, src)
        return None

    # ---- implicit conversion (handle_implicit_conversion)

    def convert(self, value, f, t, ctx, node):
        if f == t:
            return value
        if isinstance(value, Link):
            if t == "BOOLEAN":
                if f in {"VALUE", "INT", "RGBA"}:
                    return self.float_to_bool(value)
                if f == "VECTOR":
                    length = self.add_node("ShaderNodeVectorMath", {"operation": "LENGTH"},
                                           {"Vector": value}, {"Vector": "VECTOR"})
                    return self.float_to_bool(Link(length, "Value"))
            return value
        if value is DANGLING:
            return value
        p = to_primitive(value, f)
        if p is not None:
            c = convert_primitive(p, f, t)
            if c is not None:
                return Const(c)
            if t == "SHADER" and f in NUMERIC:
                col = convert_primitive(p, f, "RGBA")
                nid = self.add_node("ShaderNodeRGB", {}, {}, {}, outputs={"Color": list(col[:3]) + [1.0]})
                return Link(nid, "Color")
        return FALLBACK

    def float_to_bool(self, value):
        nid = self.add_node("ShaderNodeMath", {"operation": "GREATER_THAN", "use_clamp": False},
                            {"Value": value, "Value_001": Const(0.0)}, {"Value": "VALUE", "Value_001": "VALUE"})
        return Link(nid, "Value")

    # ---- groups

    def group(self, ctx, node, sock):
        tree = node.node_tree
        if tree is None:
            return FALLBACK
        go = next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput" and n.is_active_output), None)
        go = go or next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"), None)
        if go is None:
            return FALLBACK
        target = next((s for s in go.inputs if s.identifier == sock.identifier), None)
        if target is None:
            return FALLBACK
        return self.forward(ctx, go, sock, target, in_ctx=ctx.child("G", node))

    def group_input(self, ctx, node, sock):
        c = ctx
        while c.parent is not None and c.kind != "G":
            c = c.parent
        if c.parent is None:
            return FALLBACK
        outer = c.node
        target = next((s for s in outer.inputs if s.identifier == sock.identifier), None)
        if target is None:
            return FALLBACK
        return self.forward(ctx, outer, sock, target, in_ctx=c.parent)

    # ---- evaluation of other nodes (handle_output_socket__eval)

    def eval(self, ctx, node, sock):
        ins = {s.identifier: self.input_value(ctx, node, s) for s in _inputs(node)}
        types = {s.identifier: s.type for s in _inputs(node)}
        prims = {}
        for k, v in ins.items():
            p = to_primitive(v, types[k])
            if p is None:
                break
            prims[k] = p
        else:
            outs = _fold(self, ctx, node, prims)
            if outs is not None:
                for o in _outputs(node):
                    if o.identifier in outs:
                        self.values[(ctx.key, node.as_pointer(), o.identifier)] = Const(outs[o.identifier])
                if sock.identifier in outs:
                    return Const(outs[sock.identifier])
        if node.bl_idname in STRING_NODES:
            self.report(ctx, node, "Node requires constant input values")
            return FALLBACK
        v = _short_circuit(self, ctx, node, sock, ins)
        if v is not None:
            return v
        return Link(self.emit(ctx, node, ins), sock.identifier)

    # ---- graph output

    def emit(self, ctx, node, ins=None):
        """The id of node's record in the graph, made once per context."""
        key = (ctx.key, node.as_pointer())
        nid = self.emitted.get(key)
        if nid is not None:
            return nid
        if ins is None:
            ins = {s.identifier: self.input_value(ctx, node, s) for s in _inputs(node)}
        name = node.name if not ctx.key else ctx.key + "/" + node.name
        nid, rec = self.f.new_node(node, name)
        self.emitted[key] = nid
        for s in _inputs(node):
            self.set_input(nid, rec, s, ins[s.identifier])
        return nid

    def add_node(self, type, props, ins, types, outputs=None):
        """A node the inliner makes (Mix, Math, constant inputs); ins by socket identifier."""
        self.synth += 1
        nid, rec = self.f.new_record(type, f"~inline{self.synth}", props)
        if outputs:
            rec["outputs"] = outputs
        for k, v in ins.items():
            self.set_input(nid, rec, Sock(k, types.get(k, "SHADER")), v)
        return nid

    def set_input(self, nid, rec, sock, value):
        """Blender's set_input_socket_value: a constant on the socket, or a link."""
        hide = getattr(sock, "hide_value", False)
        if hide and isinstance(value, Input) and getattr(value.sock, "hide_value", False):
            return
        p = to_primitive(value, sock.type)
        if p is not None and sock.type in PRIMITIVE:
            if hide:
                src = self.constant_node(p, sock.type)
                if src is not None:
                    self.f.links.append([src.nid, src.sock, nid, sock.identifier])
                    return
            if sock.type not in {"STRING", "MENU"} or isinstance(p, str):
                rec["inputs"][sock.identifier] = to_json(p, sock.type)
            return
        if isinstance(value, Link):
            self.f.links.append([value.nid, value.sock, nid, sock.identifier])

    def constant_node(self, p, t):
        if t == "VALUE":
            return Link(self.add_node("ShaderNodeValue", {}, {}, {}, outputs={"Value": p}), "Value")
        if t == "INT":
            return Link(self.add_node("FunctionNodeInputInt", {"integer": p}, {}, {}), "Integer")
        if t == "BOOLEAN":
            return Link(self.add_node("FunctionNodeInputBool", {"boolean": bool(p)}, {}, {}), "Boolean")
        if t == "VECTOR":
            return Link(self.add_node("FunctionNodeInputVector", {"vector": list(p)}, {}, {}), "Vector")
        if t == "RGBA":
            return Link(self.add_node("ShaderNodeRGB", {}, {}, {}, outputs={"Color": list(p[:3]) + [1.0]}),
                        "Color")
        return None

    def mix(self, t, factor, a, b):
        """A Mix node of internal type t (create_mix_node): factor clamped, result not."""
        if t == "SHADER":
            nid = self.add_node("ShaderNodeMixShader", {}, {"Fac": factor, "Shader": a, "Shader_001": b},
                                {"Fac": "VALUE"})
            return Link(nid, "Shader")
        dt, suffix = {"VALUE": ("FLOAT", "Float"), "VECTOR": ("VECTOR", "Vector"), "RGBA": ("RGBA", "Color")}[t]
        nid = self.add_node("ShaderNodeMix",
                            {"data_type": dt, "clamp_factor": True, "clamp_result": False, "blend_type": "MIX",
                             "factor_mode": "UNIFORM"},
                            {"Factor_Float": factor, "A_" + suffix: a, "B_" + suffix: b},
                            {"Factor_Float": "VALUE", "A_" + suffix: t, "B_" + suffix: t})
        return Link(nid, "Result_" + suffix)


# ---- special nodes (handle_output_socket__*)

def _switch(inl, ctx, node, sock):
    ins = list(node.inputs)
    cond_sock, false_sock, true_sock = ins[0], ins[1], ins[2]
    cond = inl.input_value(ctx, node, cond_sock)
    p = to_primitive(cond, "BOOLEAN")
    if p is not None:
        return inl.forward(ctx, node, sock, true_sock if p else false_sock)
    t = _mix_type(false_sock.type)
    if t is None:
        inl.report(ctx, node, "Switch must be a constant value for this data type")
        return FALLBACK
    fv = inl.convert(inl.input_value(ctx, node, false_sock), false_sock.type, t, ctx, node)
    tv = inl.convert(inl.input_value(ctx, node, true_sock), true_sock.type, t, ctx, node)
    return inl.mix(t, inl.convert(cond, "BOOLEAN", "VALUE", ctx, node), fv, tv)


def _index_switch(inl, ctx, node, sock):
    items = [s for s in list(node.inputs)[1:] if s.type != "CUSTOM"]
    if not items:
        return FALLBACK
    index_sock = node.inputs[0]
    index = inl.input_value(ctx, node, index_sock)
    p = to_primitive(index, "INT")
    if p is not None:
        if p < 0 or p >= len(items):
            inl.report(ctx, node, f"Index out of range: {p}")
            return FALLBACK
        return inl.forward(ctx, node, sock, items[p])
    t = _mix_type(items[0].type)
    if t is None:
        inl.report(ctx, node, "Index must be a constant value for this data type")
        return FALLBACK
    trunc = inl.add_node("ShaderNodeMath", {"operation": "TRUNC", "use_clamp": False}, {"Value": index},
                         {"Value": "VALUE"})
    prev = None
    for i in range(len(items) + 1):
        offset = 1 - i
        if offset == 0:
            factor = Link(trunc, "Value")
        else:
            factor = Link(inl.add_node("ShaderNodeMath", {"operation": "ADD", "use_clamp": False},
                                       {"Value": Link(trunc, "Value"), "Value_001": Const(float(offset))},
                                       {"Value": "VALUE", "Value_001": "VALUE"}), "Value")
        a = FALLBACK if i == 0 else prev
        if i < len(items):
            b = inl.convert(inl.input_value(ctx, node, items[i]), items[i].type, t, ctx, node)
        else:
            b = FALLBACK
        prev = inl.mix(t, factor, a, b)
    return prev


def _menu_switch(inl, ctx, node, sock):
    menu = inl.input_value(ctx, node, node.inputs[0])
    p = to_primitive(menu, "MENU")
    if p is None:
        inl.report(ctx, node, "Menu value has to be a constant value")
        return FALLBACK
    names = [it.name for it in node.enum_items]
    if p not in names:
        return FALLBACK
    i = names.index(p)
    k = _out_index(node, sock)
    if k == 0:
        return inl.forward(ctx, node, sock, node.inputs[i + 1])
    return Const(i == k - 1)


def _input_menu(inl, ctx, node, sock):
    return Const(str(node.value))


def _implicit_conversion(inl, ctx, node, sock):
    return inl.input_value(ctx, node, node.inputs[0])


def _warning(inl, ctx, node, sock):
    show_sock = node.inputs[0]
    show = inl.input_value(ctx, node, show_sock)
    p = to_primitive(show, "BOOLEAN")
    if p is None:
        inl.report(ctx, node, "Warnings only work when inputs are constant values")
        return FALLBACK
    if p:
        msg = to_primitive(inl.input_value(ctx, node, node.inputs[1]), "STRING")
        if msg is None:
            inl.report(ctx, node, "Warnings only work when inputs are constant values")
        else:
            inl.report(ctx, node, f"{node.warning_type.title()}: {msg}")
    return inl.forward(ctx, node, sock, show_sock)


def _enable_output(inl, ctx, node, sock):
    enable_sock, value_sock = node.inputs[0], node.inputs[1]
    enable = inl.input_value(ctx, node, enable_sock)
    p = to_primitive(enable, "BOOLEAN")
    if p is not None:
        return inl.forward(ctx, node, sock, value_sock) if p else FALLBACK
    t = _mix_type(value_sock.type)
    if t is None:
        inl.report(ctx, node, "Enable input must be a constant value for this data type")
        return FALLBACK
    v = inl.convert(inl.input_value(ctx, node, value_sock), value_sock.type, t, ctx, node)
    return inl.mix(t, inl.convert(enable, "BOOLEAN", "VALUE", ctx, node), FALLBACK, v)


def _repeat_input_of(inl, out):
    key = out.as_pointer()
    rin = inl.repeat_inputs.get(key)
    if rin is None:
        for n in out.id_data.nodes:
            if n.bl_idname == "GeometryNodeRepeatInput" and n.paired_output is not None \
                    and n.paired_output.as_pointer() == key:
                rin = n
                break
        inl.repeat_inputs[key] = rin
    return rin


def _repeat_output(inl, ctx, node, sock):
    rin = _repeat_input_of(inl, node)
    if rin is None:
        return FALLBACK
    it = to_primitive(inl.input_value(ctx, rin, rin.inputs[0]), "INT")
    if it is None:
        inl.report(ctx, rin, "Iterations input has to be a constant value")
        it = 0
    k = _out_index(node, sock)
    if it <= 0:
        src = rin.inputs[1 + k]
        return inl.convert(inl.input_value(ctx, rin, src), src.type, sock.type, ctx, node)
    last = ctx.child("R", node, it - 1)
    return inl.forward(ctx, node, sock, node.inputs[k], in_ctx=last)


def _repeat_input(inl, ctx, node, sock):
    out = node.paired_output
    c = ctx
    while c.parent is not None and not (c.kind == "R" and c.node.as_pointer() == out.as_pointer()):
        c = c.parent
    if c.parent is None:
        return FALLBACK
    k = _out_index(node, sock)
    if k == 0:
        return Const(c.iteration)
    if c.iteration == 0:
        src = node.inputs[k]
        return inl.convert(inl.input_value(c.parent, node, src), src.type, sock.type, ctx, node)
    prev = c.parent.child("R", out, c.iteration - 1)
    src = out.inputs[k - 1]
    return inl.convert(inl.input_value(prev, out, src), src.type, sock.type, ctx, node)


def _closure_output(inl, ctx, node, sock):
    return ClosureValue(node, ctx)


def _closure_input(inl, ctx, node, sock):
    out = node.paired_output
    c = ctx
    while c.parent is not None and not (c.kind == "C" and c.closure_out.as_pointer() == out.as_pointer()):
        c = c.parent
    if c.parent is None:
        return FALLBACK
    ev = c.node
    for s in list(ev.inputs)[1:]:
        if s.type != "CUSTOM" and s.name == sock.name:
            return inl.convert(inl.input_value(c.eval_ctx, ev, s), s.type, sock.type, ctx, node)
    return FALLBACK


def _evaluate_closure(inl, ctx, node, sock):
    cv = inl.input_value(ctx, node, node.inputs[0])
    if not isinstance(cv, ClosureValue):
        v = inl.internal_link(ctx, node, sock)
        return FALLBACK if v is None else v
    out = cv.out
    for s in out.inputs:
        if s.type != "CUSTOM" and s.name == sock.name:
            body = cv.ctx.child("C", node, eval_ctx=ctx, closure_out=out)
            return inl.convert(inl.input_value(body, out, s), s.type, sock.type, ctx, node)
    return FALLBACK


def _combine_bundle(inl, ctx, node, sock):
    return BundleValue([(s.name, inl.input_value(ctx, node, s), s.type) for s in _inputs(node)])


def _separate_bundle(inl, ctx, node, sock):
    b = inl.input_value(ctx, node, node.inputs[0])
    if not isinstance(b, BundleValue):
        return FALLBACK
    for key, v, t in b.items:
        if key == sock.name:
            return inl.convert(v, t, sock.type, ctx, node)
    return FALLBACK


def _join_bundle(inl, ctx, node, sock):
    m = inl.input_value(ctx, node, node.inputs[0])
    if not isinstance(m, MultiValue) or not m.values:
        return FALLBACK
    seen, items = set(), []
    for b in m.values:
        if not isinstance(b, BundleValue):
            continue
        for item in b.items:
            if item[0] not in seen:
                seen.add(item[0])
                items.append(item)
    return BundleValue(items)


_HANDLERS = {
    "GeometryNodeSwitch": _switch,
    "GeometryNodeIndexSwitch": _index_switch,
    "GeometryNodeMenuSwitch": _menu_switch,
    "FunctionNodeInputMenu": _input_menu,
    "NodeImplicitConversion": _implicit_conversion,
    "GeometryNodeWarning": _warning,
    "NodeEnableOutput": _enable_output,
    "GeometryNodeRepeatOutput": _repeat_output,
    "GeometryNodeRepeatInput": _repeat_input,
    "NodeClosureOutput": _closure_output,
    "NodeClosureInput": _closure_input,
    "NodeEvaluateClosure": _evaluate_closure,
    "NodeCombineBundle": _combine_bundle,
    "NodeSeparateBundle": _separate_bundle,
    "NodeJoinBundle": _join_bundle,
}


# ---- folding

def _fold(inl, ctx, node, p):
    """Outputs (by identifier) of a node whose inputs are all constant p, else None."""
    idn = node.bl_idname
    if idn == "ShaderNodeValue":
        return {"Value": f32(node.outputs[0].default_value)}
    if idn == "FunctionNodeInputInt":
        return {"Integer": int(node.integer)}
    if idn == "FunctionNodeInputBool":
        return {"Boolean": bool(node.boolean)}
    if idn == "FunctionNodeInputVector":
        return {"Vector": tuple(f32(x) for x in node.vector[:3])}
    if idn == "FunctionNodeInputString":
        return {"String": str(node.string)}
    if idn == "FunctionNodeInputSpecialCharacters":
        return {"Line Break": "\n", "Tab": "\t"}
    if idn == "FunctionNodeIntegerMath":
        r = _imath(node.operation, p.get("Value", 0), p.get("Value_001", 0), p.get("Value_002", 0))
        return None if r is None else {"Value": r}
    if idn == "FunctionNodeBooleanMath":
        r = _bmath(node.operation, p.get("Boolean", False), p.get("Boolean_001", False))
        return None if r is None else {"Boolean": bool(r)}
    if idn == "ShaderNodeMath":
        r = _fmath(node.operation, p.get("Value", 0.0), p.get("Value_001", 0.0), p.get("Value_002", 0.0))
        if r is None:
            return None
        r = f32(r)
        if node.use_clamp:
            r = min(max(r, 0.0), 1.0)
        return {"Value": r}
    if idn == "ShaderNodeVectorMath":
        r = _vmath(node.operation, p.get("Vector", (0.0,) * 3), p.get("Vector_001", (0.0,) * 3),
                   p.get("Vector_002", (0.0,) * 3), p.get("Scale", 1.0))
        if r is None:
            return None
        return {"Vector": tuple(f32(x) for x in r[0]), "Value": f32(r[1])}
    if idn == "ShaderNodeMapRange":
        interp, clamp = node.interpolation_type, node.clamp
        if node.data_type == "FLOAT":
            r = _map_range(interp, p.get("Value", 1.0), p.get("From Min", 0.0), p.get("From Max", 1.0),
                           p.get("To Min", 0.0), p.get("To Max", 1.0), p.get("Steps", 4.0), clamp)
            return None if r is None else {"Result": f32(r)}
        ks = ("Vector", "From_Min_FLOAT3", "From_Max_FLOAT3", "To_Min_FLOAT3", "To_Max_FLOAT3", "Steps_FLOAT3")
        dflt = ((0.0,) * 3, (0.0,) * 3, (1.0,) * 3, (0.0,) * 3, (1.0,) * 3, (4.0,) * 3)
        vs = [_v3(p.get(k, d)) for k, d in zip(ks, dflt)]
        r = [_map_range(interp, *[v[i] for v in vs], clamp) for i in range(3)]
        return None if None in r else {"Vector": tuple(f32(x) for x in r)}
    if idn == "ShaderNodeMix":
        dt = node.data_type
        if dt == "FLOAT":
            t = p.get("Factor_Float", 0.5)
            if node.clamp_factor:
                t = min(max(t, 0.0), 1.0)
            a, b = p.get("A_Float", 0.0), p.get("B_Float", 0.0)
            return {"Result_Float": f32(a + (b - a) * t)}
        if dt == "VECTOR":
            if node.factor_mode == "NON_UNIFORM":
                t = _v3(p.get("Factor_Vector", (0.5,) * 3))
            else:
                t = (p.get("Factor_Float", 0.5),) * 3
            if node.clamp_factor:
                t = tuple(min(max(x, 0.0), 1.0) for x in t)
            a, b = _v3(p.get("A_Vector", (0.0,) * 3)), _v3(p.get("B_Vector", (0.0,) * 3))
            return {"Result_Vector": tuple(f32(x + (y - x) * k) for x, y, k in zip(a, b, t))}
        if dt == "RGBA":
            fn = _RGB_BLENDS.get(node.blend_type)
            if fn is None:
                return None
            t = p.get("Factor_Float", 0.5)
            if node.clamp_factor:
                t = min(max(t, 0.0), 1.0)
            a, b = tuple(p.get("A_Color", (0.5, 0.5, 0.5, 1.0))), tuple(p.get("B_Color", (0.5, 0.5, 0.5, 1.0)))
            rgb = [fn(x, y, t) for x, y in zip(a[:3], b[:3])]
            if node.clamp_result:
                rgb = [min(max(x, 0.0), 1.0) for x in rgb]
            return {"Result_Color": tuple(f32(x) for x in rgb) + (f32(a[3] if len(a) > 3 else 1.0),)}
        return None
    if idn == "FunctionNodeGetVectorComponent":
        i, v = p.get("Index", 0), p.get("Vector", (0.0, 0.0, 0.0))
        return {"Value": v[i] if 0 <= i <= 2 else 0.0}
    if idn == "ShaderNodeCombineXYZ":
        return {"Vector": (p.get("X", 0.0), p.get("Y", 0.0), p.get("Z", 0.0))}
    if idn == "ShaderNodeSeparateXYZ":
        v = p.get("Vector", (0.0, 0.0, 0.0))
        return {"X": v[0], "Y": v[1], "Z": v[2]}
    if idn == "ShaderNodeClamp":
        v, lo, hi = p.get("Value", 0.0), p.get("Min", 0.0), p.get("Max", 1.0)
        if node.clamp_type == "RANGE" and lo > hi:
            return {"Result": min(max(v, hi), lo)}
        return {"Result": min(max(v, lo), hi)}
    if idn == "FunctionNodeStringLength":
        return {"Length": len(p.get("String", ""))}
    if idn == "FunctionNodeReverseString":
        return {"String": p.get("String", "")[::-1]}
    if idn == "FunctionNodeSetStringCase":
        s, case = p.get("String", ""), str(p.get("Case", ""))
        return {"String": s.lower() if case.upper().startswith("LOWER") else s.upper()}
    if idn == "FunctionNodeTrimString":
        s, chars = p.get("String", ""), p.get("Characters", "")
        if p.get("Whitespace", True):
            chars += " \t\n\r"
        if p.get("Start", True):
            s = s.lstrip(chars) if chars else s
        if p.get("End", True):
            s = s.rstrip(chars) if chars else s
        return {"String": s}
    if idn == "FunctionNodeSliceString":
        s, a, n = p.get("String", ""), p.get("Position", 0), p.get("Length", 10)
        start, end = max(0, a), max(0, a + n)
        return {"String": s[start:end] if end > start else ""}
    if idn == "FunctionNodeReplaceString":
        s, a, b = p.get("String", ""), p.get("Find", ""), p.get("Replace", "")
        return {"String": s.replace(a, b) if a else s}
    if idn == "FunctionNodeValueToString":
        if node.data_type == "INT":
            v, base, pad = p.get("Value", 0), p.get("Base", 10), max(0, p.get("Padding", 0))
            if not 2 <= base <= 36:
                return {"String": ""}
            digits = "0123456789abcdefghijklmnopqrstuvwxyz"
            n, out = abs(v), ""
            while True:
                out = digits[n % base] + out
                n //= base
                if not n:
                    break
            out = out.rjust(pad, "0")
            return {"String": ("-" if v < 0 else "") + out}
        return {"String": f"{p.get('Value', 0.0):.{max(0, p.get('Decimals', 0))}f}"}
    if idn == "FunctionNodeStringToValue":
        s = p.get("String", "")
        if node.data_type == "INT":
            base = p.get("Base", 10)
            m = 0
            digits = "0123456789abcdefghijklmnopqrstuvwxyz"[:base] if 2 <= base <= 36 else ""
            i = 1 if s[:1] == "-" else 0
            j = i
            while j < len(s) and s[j].lower() in digits:
                j += 1
            if j == i:
                return {"Value": 0, "Length": 0}
            m = int(s[i:j], base) * (-1 if i else 1)
            return {"Value": i32(m) if -2**31 <= m < 2**31 else 0, "Length": j if -2**31 <= m < 2**31 else 0}
        import re
        mt = re.match(r"[+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)", s,
                      re.IGNORECASE)
        if not mt or s[:1] == "+":
            return {"Value": 0.0, "Length": 0}
        return {"Value": f32(float(mt.group(0))), "Length": len(mt.group(0))}
    return None


def _short_circuit(inl, ctx, node, sock, ins):
    """try_short_circuit: an operation whose result one constant input decides."""
    idn = node.bl_idname

    def prim(k, t):
        return to_primitive(ins[k], t) if k in ins else None

    def invert(v):
        p = to_primitive(v, "BOOLEAN")
        if p is not None:
            return Const(not p)
        nid = inl.add_node("FunctionNodeBooleanMath", {"operation": "NOT"}, {"Boolean": v},
                           {"Boolean": "BOOLEAN"})
        return Link(nid, "Boolean")

    if idn == "FunctionNodeBooleanMath":
        op = node.operation
        a, b = prim("Boolean", "BOOLEAN"), prim("Boolean_001", "BOOLEAN")
        A, B = ins.get("Boolean"), ins.get("Boolean_001")
        if op == "AND":
            if a is False or b is False:
                return Const(False)
            if a is True:
                return B
            if b is True:
                return A
        elif op == "OR":
            if a is True or b is True:
                return Const(True)
            if a is False:
                return B
            if b is False:
                return A
        elif op == "NAND":
            if a is False or b is False:
                return Const(True)
            if a is True:
                return invert(B)
            if b is True:
                return invert(A)
        elif op == "NOR":
            if a is True or b is True:
                return Const(False)
            if a is False:
                return invert(B)
            if b is False:
                return invert(A)
        elif op == "IMPLY":
            if a is False or b is True:
                return Const(True)
            if a is True:
                return B
            if b is False:
                return invert(A)
        elif op == "NIMPLY":
            if a is False or b is True:
                return Const(False)
            if a is True:
                return invert(B)
            if b is False:
                return A
        return None
    if idn == "ShaderNodeMath" and node.operation in {"MULTIPLY", "DIVIDE"}:
        if prim("Value", "VALUE") == 0.0 or prim("Value_001", "VALUE") == 0.0:
            return Const(0.0)
        return None
    if idn == "FunctionNodeIntegerMath" and node.operation in {"MULTIPLY", "DIVIDE"}:
        if prim("Value", "INT") == 0 or prim("Value_001", "INT") == 0:
            return Const(0)
        return None
    if idn == "ShaderNodeVectorMath":
        op = node.operation
        zero = (0.0, 0.0, 0.0)
        a = prim("Vector", "VECTOR")
        a = tuple(a) if a is not None else None
        if op in {"MULTIPLY", "DIVIDE", "CROSS_PRODUCT"} and sock.identifier == "Vector":
            b = prim("Vector_001", "VECTOR")
            if a == zero or (b is not None and tuple(b) == zero):
                return Const(zero)
        elif op == "DOT_PRODUCT" and sock.identifier == "Value":
            b = prim("Vector_001", "VECTOR")
            if a == zero or (b is not None and tuple(b) == zero):
                return Const(0.0)
        elif op == "SCALE" and sock.identifier == "Vector":
            if a == zero or prim("Scale", "VALUE") == 0.0:
                return Const(zero)
        return None
    if idn == "ShaderNodeMixShader":
        fac = prim("Fac", "VALUE")
        if fac == 0.0:
            return ins.get("Shader", FALLBACK)
        if fac == 1.0:
            return ins.get("Shader_001", FALLBACK)
    return None
