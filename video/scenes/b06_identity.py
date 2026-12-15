"""Beat 6, "One identity": the gap u^2 v^2 - (u.v)^2 is a sign times the parallelogram's area squared.

Scenes:
  GapCircle     s01-s14  ordinary space: v turns, its tip's shadow on u and height above it; scaled by
                         |u| they are the dot product and the area, a point on a circle of radius
                         |u||v|; Pythagoras gives gap = area^2
  GapHyperbola  s15-s35  a plane with light: same recipe; where the sign comes from: uv = u.v + u^v,
                         vu = u.v - u^v, so u^2 v^2 = (u.v)^2 - (u^v)^2, and (u^v)^2 is -area^2
                         (rotation, circle) or +area^2 (hyperbolic rotation); the point slides on a hyperbola,
                         (u.v)^2 - area^2 = u^2 v^2; gap = s * area^2; the circle stays inside the
                         line dot = |u||v| (ordinary inequality), the hyperbola outside it (reversed)
  LeanCheck     s36-s38  stand-in for the Lean screen capture: the `lagrange` theorem from
                         CauchySchwarzSignature_video.lean, its two-line proof, a check

The (dot product, area) panel is the circle-to-hyperbola picture that beat 9 recalls.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene

U, V = S.U_COLOR, S.MIRROR_COLOR
DOTC, AREAC, SIGNC = GOLD, GREEN_C, PINK
A_LEN, B_LEN = 1.6, 1.2                    # |u|, |v|: the (dot, area) circle has radius A_LEN * B_LEN
LS = 1.35                                  # the left ordinary-space panel is drawn this much larger
AB = A_LEN * B_LEN
A_L, B_L = 0.9, 0.9                         # |u|, |v| in the light-plane panel (room for the parallelogram)
L_O = np.array([-4.9, -0.6, 0])            # left panel origin
R_O = np.array([2.6, -0.4, 0])             # (dot, area) panel origin
EQ_Y = -3.35


def drop_line(a, b, color, width=5):
    """Dashed segment; empty when it has no length (a zero-length DashedLine crashes manim)."""
    if np.linalg.norm(np.asarray(b) - np.asarray(a)) < 1e-3:
        return VMobject()
    return DashedLine(a, b, color=color, stroke_width=width)


def dot_area_axes(origin, xr=(-2.4, 3.5), yr=(-2.5, 2.5)):
    ax = Axes(x_range=[*xr, 1], y_range=[*yr, 1], x_length=xr[1] - xr[0], y_length=yr[1] - yr[0],
              axis_config={"color": S.AXIS_COLOR, "include_ticks": False, "tip_length": 0.2})
    ax.shift(origin - ax.c2p(0, 0))
    labels = VGroup(Text("dot product", font_size=22, color=DOTC).next_to(ax.x_axis.get_end(), DOWN, buff=0.15),
                    Text("area", font_size=22, color=AREAC).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15))
    return ax, labels


def gap_tex():
    m = MathTex(r"\text{gap}", "=", r"u^2v^2", "-", r"(u\cdot v)^2", font_size=44)
    m[0].set_color(S.ACCENT)
    m[4].set_color(DOTC)
    return m


class GapCircle(NarratedScene):
    beat, first, last = 6, "Call the product of the squares", "Move the dot product to the other side"

    def construct(self):
        theta = ValueTracker(np.deg2rad(55))
        gap = gap_tex().move_to(UP * 3.25)

        # s01-s02: name the gap
        with self.cue("Call the product of the squares") as c:
            self.play(Write(gap), run_time=c.until(0.8))
        q = MathTex("=", r"\ ?", font_size=44).next_to(gap, RIGHT, buff=0.2)
        with self.cue("What is it exactly?") as c:
            self.play(FadeIn(q), run_time=c.until(0.6))

        # s03-s07: ordinary space: v turns around a circle; shadow and height
        title = Text("ordinary space", font_size=26, color=GREY_A).move_to(L_O + np.array([1.0, 2.6, 0]))
        with self.cue("Start in ordinary space") as c:
            self.play(FadeIn(title), run_time=c.until(0.6))

        def tip(scale=1.0):
            t = theta.get_value()
            return L_O + scale * LS * B_LEN * np.array([np.cos(t), np.sin(t), 0])

        u_arrow = Arrow(L_O, L_O + RIGHT * A_LEN * LS, buff=0, color=U, stroke_width=6)
        u_lab = MathTex("a", color=U, font_size=36).next_to(u_arrow, DOWN, buff=0.12)
        with self.cue("Lay the first vector flat") as c:
            self.play(GrowArrow(u_arrow), FadeIn(u_lab), run_time=c.until(0.7))
        v_arrow = always_redraw(lambda: Arrow(L_O, tip(), buff=0, color=V, stroke_width=6))
        v_lab = always_redraw(lambda: MathTex("b", color=V, font_size=36).move_to(
            L_O + 0.55 * (tip() - L_O) + 0.28 * rotate_vector(normalize(tip() - L_O), PI / 2)))
        with self.cue("The second vector has length b") as c:
            self.play(GrowArrow(v_arrow), FadeIn(v_lab), run_time=c.until(0.7))
        circle = DashedVMobject(Circle(radius=LS * B_LEN, color=GREY_B, stroke_width=2).move_to(L_O), num_dashes=40)
        with self.cue("Rotate it, and its tip") as c:
            t0 = theta.get_value()
            self.play(theta.animate.set_value(t0 + TAU), Create(circle), run_time=c.until(0.92), rate_func=smooth)
            theta.set_value(t0)

        shadow = always_redraw(lambda: Line(L_O, np.array([tip()[0], L_O[1], 0]), color=DOTC, stroke_width=8))
        drop = always_redraw(lambda: drop_line(tip(), np.array([tip()[0], L_O[1], 0]), AREAC))
        sh_lab = Text("shadow", font_size=22, color=DOTC).next_to(L_O + RIGHT * 0.4, DOWN, buff=0.5)
        ht_lab = always_redraw(lambda: Text("height", font_size=22, color=AREAC).next_to(
            (tip() + np.array([tip()[0], L_O[1], 0])) / 2, RIGHT, buff=0.12))
        with self.cue("Two things matter about the tip") as c:
            self.play(Create(shadow), FadeIn(sh_lab), run_time=c.until(0.5))
            self.play(Create(drop), FadeIn(ht_lab), run_time=c.until(0.85))

        # s08-s11: scale by a: (dot, area) panel, circle of radius ab
        ax, ax_labs = dot_area_axes(R_O)

        def pt(scale=AB):
            t = theta.get_value()
            return ax.c2p(scale * np.cos(t), scale * np.sin(t))

        big_circle = Circle(radius=AB, color=WHITE, stroke_width=3).move_to(R_O)
        point = always_redraw(lambda: Dot(pt(), color=WHITE, radius=0.08))
        r_dot = always_redraw(lambda: Line(R_O, np.array([pt()[0], R_O[1], 0]), color=DOTC, stroke_width=8))
        r_area = always_redraw(lambda: drop_line(pt(), np.array([pt()[0], R_O[1], 0]), AREAC))
        times_a = MathTex(r"\times\, a", font_size=40).move_to((L_O + R_O) / 2 + UP * 1.9)
        with self.cue("Now multiply every length by a") as c:
            self.play(Create(ax), FadeIn(times_a), run_time=c.until(0.4))
            self.play(TransformFromCopy(circle, big_circle), FadeIn(point), run_time=c.until(0.95))
        with self.cue("The shadow becomes the dot product") as c:
            self.play(TransformFromCopy(shadow, r_dot), FadeIn(ax_labs[0]), run_time=c.until(0.8))
            self.add(r_dot)
        para = always_redraw(lambda: Polygon(L_O, L_O + RIGHT * A_LEN * LS, tip() + RIGHT * A_LEN * LS, tip(),
                                             stroke_width=0, fill_color=AREAC, fill_opacity=0.3))
        with self.cue("The height becomes the area") as c:
            self.play(FadeIn(para), TransformFromCopy(drop, r_area), FadeIn(ax_labs[1]), run_time=c.until(0.8))
            self.add(r_area)
        radius = always_redraw(lambda: Line(R_O, pt(), color=WHITE, stroke_width=3))
        r_lab = MathTex(r"ab=\sqrt{u^2v^2}", font_size=32).next_to(ax.c2p(-AB * 0.7, AB * 0.7), UL, buff=0.05)
        with self.cue("And the circle grows") as c:
            self.play(Create(radius), run_time=c.until(0.3))
            self.play(Write(r_lab), run_time=c.until(0.85))

        # s12-s14: Pythagoras, then the gap
        with self.cue("So the dot product and the area") as c:
            t0 = theta.get_value()
            self.play(theta.animate.set_value(t0 + TAU), run_time=c.until(0.95), rate_func=smooth)
        pyth = MathTex(r"(u\cdot v)^2", "+", r"\text{area}^2", "=", r"u^2v^2", font_size=44).move_to(UP * EQ_Y)
        pyth[0].set_color(DOTC)
        pyth[2].set_color(AREAC)
        tri = always_redraw(lambda: Polygon(R_O, np.array([pt()[0], R_O[1], 0]), pt(), stroke_color=WHITE,
                                            stroke_width=2, fill_color=WHITE, fill_opacity=0.08))
        with self.cue("Pythagoras") as c:
            self.play(FadeIn(tri), run_time=c.until(0.25))
            self.play(Write(pyth), run_time=c.until(0.9))
        moved = MathTex(r"u^2v^2", "-", r"(u\cdot v)^2", "=", r"\text{area}^2", font_size=44).move_to(UP * EQ_Y)
        moved[2].set_color(DOTC)
        moved[4].set_color(AREAC)
        answer = MathTex("=", r"\text{area}^2", font_size=44).next_to(gap, RIGHT, buff=0.2)
        answer[1].set_color(AREAC)
        with self.cue("Move the dot product") as c:
            self.play(TransformMatchingTex(pyth, moved, path_arc=PI / 2), run_time=c.until(0.5))
            self.play(ReplacementTransform(q, answer), run_time=c.until(0.85))


class GapHyperbola(NarratedScene):
    beat, first, last = 6, "Now take a plane with a direction", "On the hyperbola"

    def construct(self):
        phi = ValueTracker(0.55)

        # left: a plane with light; u up the time axis, v on the hyperbola t^2 - x^2 = b^2
        lax, _ = M.minkowski_axes(extent=2.2, length=4.4, labels=False, center=L_O + RIGHT * 0.6)
        lo = lax.c2p(0, 0)
        lines = M.light_lines(lax)
        title = Text("a plane with light", font_size=26, color=GREY_A).move_to([lax.get_center()[0], 2.3, 0])

        def tip():
            p = phi.get_value()
            return lax.c2p(B_L * np.sinh(p), B_L * np.cosh(p))           # (x, t)

        u_arrow = Arrow(lo, lax.c2p(0, A_L), buff=0, color=U, stroke_width=6).set_z_index(2)   # over its shadow
        v_arrow = always_redraw(lambda: Arrow(lo, tip(), buff=0, color=V, stroke_width=6))
        shadow = always_redraw(lambda: Line(lo, np.array([lo[0], tip()[1], 0]), color=DOTC, stroke_width=8))
        drop = always_redraw(lambda: drop_line(tip(), np.array([lo[0], tip()[1], 0]), AREAC))
        para = always_redraw(lambda: Polygon(lo, lax.c2p(0, A_L), tip() + (lax.c2p(0, A_L) - lo), tip(),
                                             stroke_width=0, fill_color=AREAC, fill_opacity=0.3))
        with self.cue("Now take a plane with a direction") as c:
            self.play(Create(lax), Create(lines), FadeIn(title), run_time=c.until(0.5))
            self.play(GrowArrow(u_arrow), run_time=c.until(0.9))
        with self.cue("Same recipe") as c:
            self.play(GrowArrow(v_arrow), run_time=c.until(0.3))
            self.play(Create(shadow), Create(drop), FadeIn(para), run_time=c.until(0.85))

        # bottom: the identity changes sign
        plus = MathTex(r"(u\cdot v)^2", "+", r"\text{area}^2", "=", r"u^2v^2", font_size=44).move_to(UP * EQ_Y)
        minus = MathTex(r"(u\cdot v)^2", "-", r"\text{area}^2", "=", r"u^2v^2", font_size=44).move_to(UP * EQ_Y)
        for m in (plus, minus):
            m[0].set_color(DOTC)
            m[2].set_color(AREAC)
        minus[1].set_color(SIGNC)
        with self.cue("But the identity changes sign") as c:
            self.play(FadeIn(plus), run_time=c.until(0.4))
            self.play(Indicate(plus[1], color=SIGNC, scale_factor=1.8), run_time=c.until(0.9))

        # s18-s26: where the sign comes from: the geometric product, and the square of the wedge
        X = 3.4                                                    # centre of the empty right half

        def colour(m):
            for part in m:
                t = part.get_tex_string()
                if "wedge" in t:
                    part.set_color(AREAC)
                elif "cdot" in t:
                    part.set_color(DOTC)
            return m

        d1 = colour(MathTex("uv", "=", r"u\cdot v", "+", r"u\wedge v", font_size=40)).move_to([X, 2.5, 0])
        d2 = colour(MathTex("vu", "=", r"u\cdot v", "-", r"u\wedge v", font_size=40))
        d2.shift(d1[1].get_center() - d2[1].get_center() + DOWN * 0.8)
        d2[3].set_color(SIGNC)
        d3 = colour(MathTex(r"uv\,vu", "=", r"u^2v^2", "=", r"(u\cdot v)^2", "-", r"(u\wedge v)^2", font_size=38))
        d3.move_to([X - 0.3, 0.75, 0])
        gp = Text("geometric product", font_size=22, color=GREY_A).next_to(d1, UP, buff=0.2)
        with self.cue("Here's where the sign comes from") as c:
            self.play(FadeIn(gp), run_time=c.until(0.6))
        with self.cue("Multiply the two vectors with the geometric") as c:
            self.play(Write(d1[:2]), run_time=c.until(0.25))
            self.play(Write(d1[2]), run_time=c.until(0.5))
            self.play(Write(d1[3:]), run_time=c.until(0.75))
            self.play(Indicate(d1[4], color=AREAC, scale_factor=1.3), Indicate(para, color=AREAC, scale_factor=1.0),
                      run_time=c.until(0.97))
        with self.cue("Swap the order") as c:
            self.play(TransformFromCopy(d1, d2), run_time=c.until(0.5))
            self.play(Indicate(d2[3], color=SIGNC, scale_factor=1.8), run_time=c.until(0.9))
        with self.cue("Now multiply u v by v u") as c:
            self.play(Write(d3[:2]), run_time=c.until(0.8))
        with self.cue("On one side") as c:
            self.play(Write(d3[2]), run_time=c.until(0.7))
        with self.cue("On the other") as c:
            self.play(Write(d3[3:]), run_time=c.until(0.8))
        key = SurroundingRectangle(d3[6], color=AREAC, buff=0.1)
        with self.cue("So everything hangs on the square") as c:
            self.play(Create(key), run_time=c.until(0.6))

        def sign_row(label, sign, icon, y):
            eq = MathTex(r"(u\wedge v)^2", "=", sign, r"\text{area}^2", font_size=36)
            eq[0].set_color(AREAC)
            eq[2].set_color(SIGNC)
            eq[3].set_color(AREAC)
            row = VGroup(Text(label, font_size=22, color=GREY_A), eq, icon).arrange(RIGHT, buff=0.3)
            return row.move_to([X, y, 0])

        mini_circle = Circle(radius=0.32, color=WHITE, stroke_width=3)
        mini_hyp = VGroup(
            ParametricFunction(lambda s: [0.22 * np.cosh(s), 0.22 * np.sinh(s), 0], t_range=[-1.3, 1.3], color=WHITE,
                               stroke_width=3),
            DashedLine([-0.3, -0.3, 0], [0.5, 0.5, 0], color=S.LIGHT_COLOR, stroke_width=2),     # asymptotes cross
            DashedLine([-0.3, 0.3, 0], [0.5, -0.5, 0], color=S.LIGHT_COLOR, stroke_width=2))     # at the centre
        row_e = sign_row("ordinary space", "-", mini_circle, -0.55)
        row_l = sign_row("with light", "+", mini_hyp, -1.65)
        row_l[1].align_to(row_e[1], LEFT)
        row_l[2].next_to(row_l[1], RIGHT, buff=0.3)
        row_l[0].next_to(row_l[1], LEFT, buff=0.3)
        with self.cue("In ordinary space it is minus") as c:
            self.play(FadeIn(row_e[:2], shift=RIGHT * 0.2), run_time=c.until(0.45))
            self.play(Create(row_e[2]), run_time=c.until(0.9))
        with self.cue("In a plane with light it is plus") as c:
            self.play(FadeIn(row_l[:2], shift=RIGHT * 0.2), run_time=c.until(0.45))
            self.play(Create(row_l[2]), run_time=c.until(0.9))

        derivation = VGroup(gp, d1, d2, d3, key, row_e, row_l)
        with self.cue("The dot product squared, minus") as c:
            self.play(FadeOut(derivation), TransformMatchingTex(plus, minus), run_time=c.until(0.5))
            self.play(Indicate(minus[1], color=SIGNC, scale_factor=1.6), run_time=c.until(0.85))

        # right: the point leaves the circle for the hyperbola
        ax, ax_labs = dot_area_axes(R_O)
        old_circle = DashedVMobject(Circle(radius=AB, color=GREY_B, stroke_width=2).move_to(R_O), num_dashes=50)

        def pt():
            p = phi.get_value()
            return ax.c2p(AB * np.cosh(p), AB * np.sinh(p))

        hyper = ax.plot_parametric_curve(lambda s: [AB * np.cosh(s), AB * np.sinh(s), 0], t_range=[-1.05, 1.05],
                                         color=WHITE, stroke_width=3)
        asym = VGroup(DashedLine(ax.c2p(-2.3, -2.3), ax.c2p(2.45, 2.45)),
                      DashedLine(ax.c2p(-2.3, 2.3), ax.c2p(2.45, -2.45))).set_color(S.LIGHT_COLOR).set_stroke(width=2)
        point = always_redraw(lambda: Dot(pt(), color=WHITE, radius=0.08))
        r_dot = always_redraw(lambda: Line(R_O, np.array([pt()[0], R_O[1], 0]), color=DOTC, stroke_width=8))
        r_area = always_redraw(lambda: drop_line(pt(), np.array([pt()[0], R_O[1], 0]), AREAC))
        with self.cue("The point no longer goes around") as c:
            self.play(Create(ax), FadeIn(ax_labs), Create(old_circle), run_time=c.until(0.6))
            self.play(FadeIn(point), FadeIn(r_dot), FadeIn(r_area), run_time=c.until(0.9))
        with self.cue("It slides along a hyperbola") as c:
            self.play(Create(asym), run_time=c.until(0.25))
            self.play(phi.animate.set_value(-1.0), run_time=c.until(0.55), rate_func=smooth)
            self.play(Create(hyper), phi.animate.set_value(1.0), run_time=c.until(0.97), rate_func=smooth)

        # s21-s24: one identity, a sign
        gen = MathTex(r"u^2v^2-(u\cdot v)^2", "=", "s", r"\cdot", r"\text{area}^2", font_size=44).move_to(UP * 3.25)
        gen[0].set_color(WHITE)
        gen[2].set_color(SIGNC)
        gen[4].set_color(AREAC)
        with self.cue("One identity, true in every signature") as c:
            self.play(FadeOut(title), Write(gen), run_time=c.until(0.6))
            self.play(Indicate(gen[2], color=SIGNC, scale_factor=1.8), run_time=c.until(0.9))
        s_pos = MathTex(r"s=+1:\ \text{ordinary space}", font_size=32).next_to(gen, DOWN, buff=0.25).shift(LEFT * 2.6)
        s_neg = MathTex(r"s=-1:\ \text{here}", font_size=32).next_to(gen, DOWN, buff=0.25).shift(RIGHT * 2.6)
        for m in (s_pos, s_neg):
            m[0][:4].set_color(SIGNC)
        with self.cue("Positive in ordinary space") as c:
            self.play(FadeIn(s_pos), Indicate(old_circle, color=WHITE), run_time=c.until(0.8))
        with self.cue("Negative here") as c:
            self.play(FadeIn(s_neg), Indicate(hyper, color=WHITE), run_time=c.until(0.8))

        # s24-s26: the sign carries everything: inside vs outside the line dot = ab
        wall = DashedLine(ax.c2p(AB, -2.4), ax.c2p(AB, 2.4), color=S.ACCENT, stroke_width=3)
        wall_lab = MathTex(r"u\cdot v=ab", font_size=28, color=S.ACCENT).next_to(ax.c2p(AB, 2.4), UP, buff=0.1)
        with self.cue("And the sign carries everything") as c:
            self.play(Indicate(gen[2], color=SIGNC, scale_factor=1.8), Create(wall), FadeIn(wall_lab),
                      run_time=c.until(0.9))
        le = MathTex(r"(u\cdot v)^2", r"\le", r"u^2v^2", font_size=40)
        ge = MathTex(r"(u\cdot v)^2", r"\ge", r"u^2v^2", font_size=40)
        for m in (le, ge):
            m[0].set_color(DOTC)
        circ_side = VGroup(Text("circle:", font_size=26), le).arrange(RIGHT, buff=0.25)
        hyp_side = VGroup(Text("hyperbola:", font_size=26), ge, Text("reversed", font_size=26, color=RED_C)).arrange(
            RIGHT, buff=0.25)
        with self.cue("On the circle") as c:
            self.play(FadeOut(minus), old_circle.animate.set_stroke(color=WHITE, width=3), run_time=c.until(0.3))
            circ_side.move_to(UP * EQ_Y + LEFT * 3.6)
            self.play(FadeIn(circ_side), run_time=c.until(0.85))
        with self.cue("On the hyperbola") as c:
            hyp_side.move_to(UP * EQ_Y + RIGHT * 2.8)
            self.play(phi.animate.set_value(0.0), run_time=c.until(0.35))
            self.play(FadeIn(hyp_side), Flash(ax.c2p(AB, 0), color=S.ACCENT), run_time=c.until(0.85))


LAGRANGE = """theorem lagrange (s₁ s₂ : ℝ) (u v : Vec) :
    q s₁ s₂ u * q s₁ s₂ v - (B s₁ s₂ u v) ^ 2
      = s₁ * s₂ * (u.x * v.y - u.y * v.x) ^ 2 := by"""
PROOF = """  unfold q B
  ring"""


class LeanCheck(NarratedScene):
    beat, first, last = 6, "Is the identity right?", "A proof assistant checks it"

    def construct(self):
        def code(src):
            return Code(code_string=src, language="lean4", formatter_style="monokai", add_line_numbers=False,
                        background="window", paragraph_config={"font_size": 22, "font": "DejaVu Sans Mono"})

        stmt = code(LAGRANGE)
        full = code(LAGRANGE + "\n" + PROOF)
        full.move_to(UP * 0.3)
        stmt.align_to(full, UL)
        label = Text("Lean", font_size=26, color=GREY_A).next_to(full, UP, buff=0.3).align_to(full, LEFT)
        with self.cue("Is the identity right?") as c:
            self.play(FadeIn(label), FadeIn(stmt, shift=UP * 0.2), run_time=c.until(0.8))
        with self.cue("You don't have to take my word") as c:
            self.play(Indicate(stmt.code_lines if hasattr(stmt, "code_lines") else stmt, scale_factor=1.02),
                      run_time=c.until(0.8))
        check = VGroup(MathTex(r"\checkmark", color=GREEN, font_size=60),
                       Text("checked", font_size=28, color=GREEN)).arrange(RIGHT, buff=0.2)
        check.next_to(full, DOWN, buff=0.4)
        with self.cue("A proof assistant checks it") as c:
            self.play(ReplacementTransform(stmt, full), run_time=c.until(0.5))
            self.play(FadeIn(check, scale=1.4), run_time=c.until(0.8))
