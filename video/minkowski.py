"""Numpy helpers for (t, x[, y]) Minkowski vectors, signature (+, -, -),
and mobject builders shared between beats.

Convention: a physics vector is (t, x) or (t, x, y). On the page, space goes
right and time goes up, so a 2D vector (t, x) is drawn at axes.c2p(x, t).
In 3D scenes manim's (X, Y, Z) = (x, y, t): time is up.
"""

import numpy as np
from manim import (Axes, Cone, DashedLine, Line, MathTex, Polygon, ThreeDAxes, VGroup,
                   UP, RIGHT, DOWN, LEFT, ORIGIN)

import style as S


# -- algebra -----------------------------------------------------------------
def B(a, b):
    """Minkowski dot product, signature (+, -, -, ...)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[0] * b[0] - np.dot(a[1:], b[1:])


def q(a):
    return B(a, a)


def gamma(beta):
    return 1.0 / np.sqrt(1.0 - beta ** 2)


def observer(beta, dim=2):
    """Unit forward-pointing vector moving along x at speed beta: (t, x[, y])."""
    g = gamma(beta)
    return np.array([g, g * beta] + [0.0] * (dim - 2))


def swap(u):
    """(t, x) -> (x, t): the Minkowski-orthogonal mirror image across t = x."""
    t, x = u[:2]
    return np.array([x, t] + list(u[2:]))


def mirror_2d(u, k):
    """Euclidean reflection of (t, x) across the page line t = k x."""
    d = np.array([k, 1.0]) / np.hypot(k, 1.0)        # (t, x) direction of the line
    u = np.asarray(u, float)
    return 2 * np.dot(u, d) * d - u


def mirror_3d(u, d):
    """Euclidean reflection of u across the line through the origin along d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    u = np.asarray(u, float)
    return 2 * np.dot(u, d) * d - u


def cone_generator(phi, k=1.0):
    """Direction (t, x, y) of the cone t = k r at azimuth phi."""
    return np.array([k, np.cos(phi), np.sin(phi)])


def orthogonal_circle(beta, theta):
    """Points of u-perp that are unit vectors in u's own frame, u moving along x.

    Returns (t, x, y). Space part (gamma cos, sin): an ellipse, semi-axes gamma and 1.
    """
    g = gamma(beta)
    theta = np.asarray(theta)
    return np.stack([g * beta * np.cos(theta), g * np.cos(theta), np.sin(theta)], -1)


def tx_to_xyz(v):
    """Physics (t, x, y) -> manim 3D coordinates (x, y, t)."""
    v = np.asarray(v, float)
    return np.array([v[1], v[2] if len(v) > 2 else 0.0, v[0]])


# -- mobjects ----------------------------------------------------------------
def minkowski_axes(extent=3.0, length=6.0, labels=True, center=(0, 0, 0)):
    """2D axes: space right, time up. Returns (axes, labels group)."""
    ax = Axes(
        x_range=[-extent, extent, 1], y_range=[-extent, extent, 1],
        x_length=length, y_length=length,
        axis_config={"color": S.AXIS_COLOR, "include_ticks": False,
                     "tip_width": 0.15, "tip_height": 0.15},
    ).move_to(center)
    lab = VGroup()
    if labels:
        lab.add(MathTex("x", color=S.SPACE_COLOR).next_to(ax.x_axis.get_end(), DOWN, buff=0.15),
                MathTex("t", color=S.TIME_COLOR).next_to(ax.y_axis.get_end(), LEFT, buff=0.15))
    return ax, lab


def pt(ax, v):
    """Page point of a physics (t, x) vector on 2D axes."""
    return ax.c2p(v[1], v[0])


def light_lines(ax, extent=None, dashed=False):
    e = extent or ax.x_range[1]
    cls = DashedLine if dashed else Line
    return VGroup(
        cls(ax.c2p(-e, -e), ax.c2p(e, e), color=S.LIGHT_COLOR, stroke_width=3),
        cls(ax.c2p(e, -e), ax.c2p(-e, e), color=S.LIGHT_COLOR, stroke_width=3),
    )


def cone_regions(ax, extent=None, inside_opacity=0.35, outside_opacity=0.0):
    """Shaded wedges: inside the cone (future + past), outside (left + right)."""
    e = extent or ax.x_range[1]
    o = ax.c2p(0, 0)
    inside = VGroup(
        Polygon(o, ax.c2p(e, e), ax.c2p(-e, e)),
        Polygon(o, ax.c2p(e, -e), ax.c2p(-e, -e)),
    ).set_stroke(width=0).set_fill(S.INSIDE_FILL, inside_opacity)
    outside = VGroup(
        Polygon(o, ax.c2p(e, e), ax.c2p(e, -e)),
        Polygon(o, ax.c2p(-e, e), ax.c2p(-e, -e)),
    ).set_stroke(width=0).set_fill(S.OUTSIDE_FILL, outside_opacity)
    return inside, outside


def spacetime_axes_3d(extent=2.5):
    """ThreeDAxes with (X, Y, Z) = (x, y, t)."""
    return ThreeDAxes(
        x_range=[-extent, extent, 1], y_range=[-extent, extent, 1], z_range=[-extent, extent, 1],
        x_length=2 * extent, y_length=2 * extent, z_length=2 * extent,
        axis_config={"color": S.AXIS_COLOR, "include_ticks": False},
    )


def fast_arrow3d(end, color, start=ORIGIN, tip_height=0.25, tip_radius=0.07, stroke_width=5):
    """Stroke line + low-res cone tip. ~17x cheaper than Arrow3D, for always_redraw."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    n = np.linalg.norm(d)
    if n < 1e-6:
        return VGroup()
    d = d / n
    h = min(tip_height, 0.5 * n)
    tip = Cone(direction=d, base_radius=tip_radius, height=h, resolution=8,
               fill_color=color, fill_opacity=1, stroke_width=0).shift(end)
    return VGroup(Line(start, end - h * d, color=color, stroke_width=stroke_width), tip)
