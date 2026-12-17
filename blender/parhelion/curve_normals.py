"""Blender's curve normals at the control points, which Python can't read, computed as Blender
does (blenkernel curves_geometry.cc evaluated_normals, curve_poly.cc, curve_catmull_rom.cc,
geometry_component_curves.cc curve_normal_point_domain). Cycles exports them for the Huang hair
model's elliptical cross-section (blender/curves.cpp, ATTR_STD_VERTEX_NORMAL).

Poly curves: normals at the points. Catmull-Rom (and Bezier and NURBS, which Parhelion renders
as Catmull-Rom through their control points): normals at the evaluated points, `resolution`
per segment, sampled back at the control points. Curves are grouped by point count, cyclic flag,
resolution and normal mode, and each group is computed at once along its points."""

import numpy as np

_EPS_BISECT = 1.0e-9


def _norm(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def _normalize(v):
    n = _norm(v)[..., None]
    return np.where(n > 0.0, v / np.where(n > 0.0, n, 1.0), v)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _rotate(direction, axis, angle):
    """math::rotate_direction_around_axis (axis normalised)."""
    scaled = axis * _dot(direction, axis)[..., None]
    diff = direction - scaled
    c = np.cross(axis, diff)
    return scaled + diff * np.cos(angle)[..., None] + c * np.sin(angle)[..., None]


def _angle_normalized(a, b):
    """angle_normalized_v3v3: the angle between unit vectors, precise near 0 and pi."""
    d = _dot(a, b)
    pos = 2.0 * np.arcsin(np.clip(_norm(a - b) * 0.5, -1.0, 1.0))
    neg = np.pi - 2.0 * np.arcsin(np.clip(_norm(-a - b) * 0.5, -1.0, 1.0))
    return np.where(d >= 0.0, pos, neg)


def _catmull_rom(src, cyclic, res):
    """curve_catmull_rom.cc interpolate_to_evaluated for arrays (B, n, C)."""
    B, n, C = src.shape
    res = max(1, res)
    if n == 1:
        return src.copy()
    t = np.arange(res, dtype=np.float64) / res
    s = 1.0 - t
    w = 0.5 * np.stack([-t * s * s, 2.0 + t * t * (3.0 * t - 5.0), 2.0 + s * s * (3.0 * s - 5.0), -s * t * t], 1)
    w[0] = (0.0, 1.0, 0.0, 0.0)  # evaluate_segment: the first point is b itself

    def seg(a, b_, c, d):
        return (w[None, :, 0, None] * a[:, None] + w[None, :, 1, None] * b_[:, None] +
                w[None, :, 2, None] * c[:, None] + w[None, :, 3, None] * d[:, None])

    if n == 2:
        out = [seg(src[:, 0], src[:, 0], src[:, 1], src[:, 1])]
        if cyclic:
            out.append(seg(src[:, 1], src[:, 1], src[:, 0], src[:, 0]))
        else:
            out.append(src[:, 1:2])
        return np.concatenate(out, 1)
    nseg = n if cyclic else n - 1
    i = np.arange(nseg)
    if cyclic:
        ia, ib, ic, id_ = (i - 1) % n, i, (i + 1) % n, (i + 2) % n
    else:
        ia, ib, ic, id_ = np.maximum(i - 1, 0), i, i + 1, np.minimum(i + 2, n - 1)
    out = (w[None, None, :, 0, None] * src[:, ia, None] + w[None, None, :, 1, None] * src[:, ib, None] +
           w[None, None, :, 2, None] * src[:, ic, None] + w[None, None, :, 3, None] * src[:, id_, None])
    out = out.reshape(B, nseg * res, C)
    if not cyclic:
        out = np.concatenate([out, src[:, -1:]], 1)
    return out


def _bisect(pos, nxt, prev_dir, prev_equal):
    """direction_bisect, vectorised; returns (tangent, new prev_dir, new is_equal)."""
    d = nxt - pos
    dn = _norm(d)
    equal = dn < _EPS_BISECT
    other = np.where(equal[:, None], prev_dir, d / np.where(equal, 1.0, dn)[:, None])
    tan = prev_dir + other
    tn = _norm(tan)
    binormal = np.cross(other, prev_dir)
    via_cross = _normalize(np.cross(binormal, other - prev_dir))
    t = np.where((tn < 0.6627619)[:, None], np.where((tn < 2e-7)[:, None], other, via_cross),
                 tan / np.where(tn > 0.0, tn, 1.0)[:, None])
    t = np.where(prev_equal[:, None], other, t)
    t = np.where(equal[:, None], prev_dir, t)
    return t, other, equal


def _tangents(P, cyclic):
    """curve_poly.cc calculate_tangents for arrays (B, n, 3)."""
    B, n, _ = P.shape
    T = np.zeros_like(P)
    if n == 1:
        T[:] = (0.0, 0.0, 1.0)
        return T
    d = P[:, 1:] - P[:, :-1]
    dn = _norm(d)
    valid = dn >= 1.0e-9
    any_valid = valid.any(1)
    fv = np.argmax(valid, 1)
    rows = np.arange(B)
    first = d[rows, fv] / np.where(any_valid, dn[rows, fv], 1.0)[:, None]
    for i in range(n):
        T[:, i] = np.where((i <= fv)[:, None], first, T[:, i])
    prev = first.copy()
    prev_equal = np.zeros(B, bool)
    for i in range(1, n - 1):
        t, nprev, neq = _bisect(P[:, i], P[:, i + 1], prev, prev_equal)
        m = i > fv
        T[:, i] = np.where(m[:, None], t, T[:, i])
        prev = np.where(m[:, None], nprev, prev)
        prev_equal = np.where(m, neq, prev_equal)
    if cyclic:
        t, prev, prev_equal = _bisect(P[:, -1], P[:, 0], prev, prev_equal)
        T[:, -1] = t
        t, prev, prev_equal = _bisect(P[:, 0], P[:, 1], prev, prev_equal)
        T[:, 0] = t
    else:
        dl = P[:, -1] - P[:, -2]
        dln = _norm(dl)
        T[:, -1] = np.where((dln < 1.0e-9)[:, None], prev, dl / np.where(dln > 0.0, dln, 1.0)[:, None])
    T[~any_valid] = (0.0, 0.0, 1.0)
    return T


def _z_up(T):
    small = np.abs(T[..., 0]) + np.abs(T[..., 1]) < 1e-4
    n = np.stack([T[..., 1], -T[..., 0], np.zeros_like(T[..., 0])], -1)
    return np.where(small[..., None], np.array([1.0, 0.0, 0.0]), _normalize(n))


def _next_normal(last_n, last_t, cur_t):
    """calculate_next_normal, vectorised."""
    zero = (~last_t.any(-1)) | (~cur_t.any(-1))
    ang = _angle_normalized(last_t, cur_t)
    axis = _normalize(np.cross(last_t, cur_t))
    rot = _normalize(_rotate(last_n, axis, ang))
    keep = zero | (ang == 0.0) | (~axis.any(-1))
    return np.where(keep[..., None], last_n, rot)


def _minimum_twist(T, cyclic):
    """calculate_normals_minimum for arrays (B, n, 3)."""
    N = np.zeros_like(T)
    N[:, 0] = _z_up(T[:, 0])
    for i in range(1, T.shape[1]):
        N[:, i] = _next_normal(N[:, i - 1], T[:, i - 1], T[:, i])
    if not cyclic:
        return N
    last = _next_normal(N[:, -1], T[:, -1], T[:, 0])
    axis = T[:, 0]
    # angle_signed_on_axis_v3v3_v3(first normal, uncorrected last normal, first tangent)
    a = N[:, 0] - axis * _dot(N[:, 0], axis)[:, None]
    b = last - axis * _dot(last, axis)[:, None]
    cosang = _dot(_normalize(a), _normalize(b))
    ang = np.arccos(np.clip(cosang, -1.0, 1.0))
    ang = np.where(_dot(np.cross(b, a), axis) < 0.0, 2.0 * np.pi - ang, ang)
    ang = np.where(ang > np.pi, ang - 2.0 * np.pi, ang)
    step = ang / T.shape[1]
    for i in range(T.shape[1]):
        ax = T[:, i]
        rot = _rotate(N[:, i], ax, step * i)
        N[:, i] = np.where((~ax.any(-1))[:, None], N[:, i], rot)
    return N


def curve_normals(pos, first, cyclic, resolution, modes, poly, tilt=None, custom=None):
    """Normals at the control points. pos (K, 3); first: each curve's first point (N,); cyclic,
    resolution, modes (0 minimum twist, 1 Z up, 2 free) and poly (its points are its evaluated
    points) per curve; tilt (K,) and custom (K, 3) optional."""
    pos = np.asarray(pos, np.float64).reshape(-1, 3)
    K, N = len(pos), len(first)
    counts = np.diff(np.append(np.asarray(first, np.int64), K))
    out = np.zeros((K, 3), np.float64)
    keys = {}
    for c in range(N):
        pl = bool(poly[c])
        keys.setdefault((int(counts[c]), bool(cyclic[c]), 1 if pl else max(1, int(resolution[c])), int(modes[c]), pl),
                        []).append(c)
    for (n, cyc, res, mode, poly), cs in keys.items():
        if n == 0:
            continue
        idx = np.asarray(first, np.int64)[cs][:, None] + np.arange(n)[None, :]
        P = pos[idx]
        E = P if poly else _catmull_rom(P, cyc, res)
        T = _tangents(E, cyc)
        if mode == 1 or (mode == 2 and custom is None):
            Nn = _z_up(T)
        elif mode == 2:
            C = np.asarray(custom, np.float64).reshape(-1, 3)[idx]
            Nn = _normalize(C if poly else _catmull_rom(C, cyc, res))
        else:
            Nn = _minimum_twist(T, cyc)
        if tilt is not None:
            tl = np.asarray(tilt, np.float64)[idx]
            if not poly:
                tl = _catmull_rom(tl[..., None], cyc, res)[..., 0]
            rot = _rotate(Nn, T, tl)
            Nn = np.where((~T.any(-1))[..., None], Nn, rot)
        out[idx] = Nn if poly else Nn[:, ::res][:, :n]
    return out.astype(np.float32)
