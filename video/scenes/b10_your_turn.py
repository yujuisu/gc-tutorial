"""Beat 10, "Your turn": the converse recipe, the loose end (boosts), the null question, the end card.

Scenes:
  RecipeObserver  s01-s06  any now is sideways; turned around: two events out of causal reach, and the
                           observer who calls them simultaneous: moving from A toward B at speed
                           (time between) / (distance) = 1 / 2.5 = 0.4 < 1
  LooseEnds       s07-s13  one observer's axes; a moving observer's axes tilt; does the mirror survive,
                           does the cone stay put? (questions only)
  NullQuestion    s14-s19  3D: a light ray on the cone, everything orthogonal to it: the plane t = x,
                           tangent to the cone along the ray: not a space, not a time; then the end card
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene, NarratedThreeDScene

U, NOW, LIGHT = S.U_COLOR, S.MIRROR_COLOR, S.LIGHT_COLOR
X_TEXT = 0.6
BOOST_VIDEO = "youtube.com/watch?v=e7aIVSVc8cI"


def flash(point, color=WHITE, size=0.2):
    return Star(n=8, outer_radius=size, inner_radius=size * 0.4, color=color, fill_opacity=1, stroke_width=0).move_to(point)


class RecipeObserver(NarratedScene):
    beat, first, last = 10, "We showed the", "The speed is always less"

    def construct(self):
        ax, labs = M.minkowski_axes(extent=2.8, length=5.6, center=LEFT * 3.6 + DOWN * 0.3)
        lines = M.light_lines(ax, dashed=True).set_opacity(0.4)

        # s01: any observer's now is sideways
        wl = Line(M.pt(ax, [-2.6, 0]), M.pt(ax, [2.6, 0]), color=U, stroke_width=5)
        now = Line(M.pt(ax, [0, -2.6]), M.pt(ax, [0, 2.6]), color=NOW, stroke_width=5)
        side = VGroup(*[Arrow(ax.c2p(0, 0), M.pt(ax, [0, s]), buff=0, color=NOW, stroke_width=5,
                              max_tip_length_to_length_ratio=0.2) for s in (-2.0, -1.0, 1.0, 2.0)])
        side_lab = Text("sideways", font_size=24, color=NOW).next_to(M.pt(ax, [0, 2.0]), UP, buff=0.2)
        with self.cue("We showed the") as c:
            self.play(Create(ax), FadeIn(labs), Create(lines), run_time=c.until(0.3))
            self.play(Create(wl), Create(now), run_time=c.until(0.55))
            self.play(LaggedStart(*[GrowArrow(a) for a in side], lag_ratio=0.2), FadeIn(side_lab),
                      run_time=c.until(0.9))
        with self.cue("Turn it around") as c:
            self.play(FadeOut(VGroup(wl, now, side, side_lab)), run_time=c.until(0.8))

        # s03-s04: two events out of causal reach
        A_tx, B_tx = np.array([-0.4, -1.25]), np.array([0.6, 1.25])
        A, B = M.pt(ax, A_tx), M.pt(ax, B_tx)
        ea, eb = flash(A), flash(B)
        la = VGroup(MathTex("A", font_size=34).next_to(A, DL, buff=0.2), MathTex("B", font_size=34).next_to(B, UR, buff=0.2))
        cone_a = VGroup(Line(M.pt(ax, A_tx + [-1.6, -1.6]), M.pt(ax, A_tx + [2.2, 2.2])),
                        Line(M.pt(ax, A_tx + [-1.4, 1.4]), M.pt(ax, A_tx + [2.2, -2.2]))).set_color(LIGHT).set_stroke(width=3)
        with self.cue("Take two events with no possible") as c:
            self.play(GrowFromCenter(ea), GrowFromCenter(eb), FadeIn(la), run_time=c.until(0.4))
            self.play(Create(cone_a), run_time=c.until(0.9))
        link = DashedLine(A, B, color=WHITE, stroke_width=3)
        q = Text("same moment?", font_size=24).next_to(link.get_center(), UL, buff=0.15)
        with self.cue("Is there an observer who sees them") as c:
            self.play(Create(link), FadeIn(q), run_time=c.until(0.6))

        # s05: the recipe
        beta = (B_tx[0] - A_tx[0]) / (B_tx[1] - A_tx[1])      # time between / distance = 0.4
        obs = Line(M.pt(ax, A_tx - 2.1 * np.array([1, beta])), M.pt(ax, A_tx + 2.6 * np.array([1, beta])),
                   color=U, stroke_width=5)
        obs_now = Line(M.pt(ax, A_tx - 0.4 * np.array([beta, 1])), M.pt(ax, A_tx + 3.4 * np.array([beta, 1])),
                       color=NOW, stroke_width=5)
        r1 = Text("travel from A toward B", font_size=28).move_to([X_TEXT, 2.2, 0], aligned_edge=LEFT)
        r2 = MathTex(r"\text{speed}=\frac{\text{time between}}{\text{distance}}", r"=\frac{1}{2.5}", "=0.4",
                     font_size=38).next_to(r1, DOWN, aligned_edge=LEFT, buff=0.45)
        with self.cue("Such observers should exist") as c:
            self.play(FadeOut(q), FadeIn(r1), run_time=c.until(0.25))
            self.play(Write(r2[0]), run_time=c.until(0.55))
            self.play(Write(r2[1:]), Create(obs), run_time=c.until(0.75))
            self.play(Create(obs_now), Indicate(eb, color=NOW, scale_factor=1.6), run_time=c.until(0.97))
        r3 = MathTex(r"0.4<1", r":\ \text{slower than light}", font_size=38).next_to(r2, DOWN, aligned_edge=LEFT, buff=0.45)
        r3[0].set_color(GREEN_C)
        r4 = Paragraph("B is outside A's cone:", "time between < distance", font_size=24, color=GREY_B,
                       line_spacing=0.8).next_to(r3, DOWN, aligned_edge=LEFT, buff=0.3)
        with self.cue("The speed is always less") as c:
            self.play(Write(r3), run_time=c.until(0.45))
            self.play(FadeIn(r4), run_time=c.until(0.85))


class LooseEnds(NarratedScene):
    beat, first, last = 10, "A loose end", "Worth asking yourself"

    def construct(self):
        ax, labs = M.minkowski_axes(extent=2.8, length=5.6, center=LEFT * 3.0 + DOWN * 0.3)
        lines = M.light_lines(ax)
        b0 = 0.35
        u = Arrow(ax.c2p(0, 0), M.pt(ax, 1.9 * np.array([1, b0]) / np.hypot(1, b0)), buff=0, color=U, stroke_width=6)
        w = Arrow(ax.c2p(0, 0), M.pt(ax, 1.9 * np.array([b0, 1]) / np.hypot(1, b0)), buff=0, color=NOW, stroke_width=6)
        with self.cue("A loose end") as c:
            self.play(Create(ax), FadeIn(labs), Create(lines), run_time=c.until(0.9))
        tags = VGroup(Text("time up", font_size=24, color=S.TIME_COLOR).next_to(labs[0], RIGHT, buff=0.2),
                      Text("space sideways", font_size=24, color=S.SPACE_COLOR).next_to(labs[1], DOWN, buff=0.2))
        with self.cue("We drew one observer's axes") as c:
            self.play(FadeIn(tags), GrowArrow(u), GrowArrow(w), run_time=c.until(0.8))

        beta = ValueTracker(0.0)

        def tilted(direction, color):
            return always_redraw(lambda: DashedLine(
                M.pt(ax, -2.6 * direction(beta.get_value())), M.pt(ax, 2.6 * direction(beta.get_value())),
                color=color, stroke_width=4))
        t_axis = tilted(lambda b: np.array([1, b]) / np.hypot(1, b), S.TIME_COLOR)
        x_axis = tilted(lambda b: np.array([b, 1]) / np.hypot(1, b), S.SPACE_COLOR)
        t_lab = always_redraw(lambda: MathTex("t'", color=S.TIME_COLOR, font_size=36).next_to(
            M.pt(ax, 2.6 * np.array([1, beta.get_value()]) / np.hypot(1, beta.get_value())), UP, buff=0.1))
        x_lab = always_redraw(lambda: MathTex("x'", color=S.SPACE_COLOR, font_size=36).next_to(
            M.pt(ax, 2.6 * np.array([beta.get_value(), 1]) / np.hypot(1, beta.get_value())), RIGHT, buff=0.1))
        with self.cue("Another observer, moving") as c:
            self.play(FadeOut(tags), FadeIn(t_axis), FadeIn(x_axis), FadeIn(t_lab), FadeIn(x_lab), run_time=c.until(0.6))
        with self.cue("Their axes tilt") as c:
            self.play(beta.animate.set_value(0.5), run_time=c.until(0.9))

        col = RIGHT * 1.2
        q1 = Text("Does the mirror survive?", font_size=30).move_to(col + UP * 1.4, aligned_edge=LEFT)
        q2 = Text("Does the cone stay put?", font_size=30).move_to(col + UP * 0.4, aligned_edge=LEFT)
        with self.cue("Does the mirror survive?") as c:
            self.play(FadeIn(q1), Indicate(VGroup(u, w), scale_factor=1.08), run_time=c.until(0.8))
        with self.cue("Does the cone stay put?") as c:
            self.play(FadeIn(q2), Indicate(lines, color=LIGHT, scale_factor=1.03), run_time=c.until(0.8))
        q3 = Text("worth asking yourself", font_size=26, color=S.ACCENT).move_to(col + DOWN * 0.8, aligned_edge=LEFT)
        with self.cue("Worth asking yourself") as c:
            self.play(FadeIn(q3), run_time=c.until(0.6))


class NullQuestion(NarratedThreeDScene):
    beat, first, last = 10, "One more question", None
    E = 2.3
    END_CARD = 6.0          # seconds the end card stays after the last sentence

    def construct(self):
        E = self.E
        self.set_camera_orientation(phi=68 * DEGREES, theta=-50 * DEGREES)
        ax = M.spacetime_axes_3d(E)
        X = M.tx_to_xyz
        cone = Surface(lambda r, p: np.array([r * np.cos(p), r * np.sin(p), r]), u_range=[-E, E], v_range=[0, TAU],
                       resolution=(4, 32), fill_color=LIGHT, fill_opacity=0.16, stroke_width=0, checkerboard_colors=False)
        labs = VGroup(MathTex("t", color=S.TIME_COLOR), MathTex("x", color=S.SPACE_COLOR), MathTex("y", color=S.SPACE_COLOR))

        def fixed(*ms):
            self.add_fixed_in_frame_mobjects(*ms)
            return ms

        title = Text("one more question", font_size=30, color=S.ACCENT).to_corner(UL)
        with self.cue("One more question") as c:
            fixed(title)
            self.play(Create(ax), FadeIn(cone), FadeIn(title), run_time=c.until(0.9))

        ray = Line(X([-E, -E, 0]), X([E, E, 0]), color=LIGHT, stroke_width=7)
        ray_lab = Text("a light ray", font_size=26, color=LIGHT).next_to(title, DOWN, aligned_edge=LEFT, buff=0.5)
        self_orth = MathTex(r"\ell\cdot\ell=0", font_size=44, color=LIGHT).next_to(ray_lab, DOWN, aligned_edge=LEFT, buff=0.2)
        with self.cue("A light ray is orthogonal to itself") as c:
            self.play(Create(ray), run_time=c.until(0.4))
            fixed(self_orth, ray_lab)
            self.play(FadeIn(self_orth), FadeIn(ray_lab), run_time=c.until(0.85))

        # everything orthogonal to l = (1, 1, 0): t = x, spanned by l and y; tangent to the cone along l
        plane = Surface(lambda s, r: X(s * np.array([1.0, 1.0, 0.0]) * E + r * np.array([0, 0, 1.0]) * E),
                        u_range=[-1, 1], v_range=[-1, 1], resolution=(4, 4), fill_color=NOW, fill_opacity=0.4,
                        stroke_color=NOW, stroke_width=0.5, checkerboard_colors=False)
        plane_lab = Text("everything orthogonal to it", font_size=24, color=NOW).next_to(self_orth, DOWN, aligned_edge=LEFT, buff=0.4)
        with self.cue("So what does everything orthogonal") as c:
            self.play(FadeIn(plane), run_time=c.until(0.4))
            fixed(plane_lab)
            self.play(FadeIn(plane_lab), run_time=c.until(0.6))
            self.move_camera(phi=75 * DEGREES, theta=-20 * DEGREES, run_time=c.until(0.98))

        def verdict(text, mark, color, below):
            g = VGroup(MathTex(mark, color=color, font_size=36), Text(text, font_size=25)).arrange(RIGHT, buff=0.2)
            return g.next_to(below, DOWN, aligned_edge=LEFT, buff=0.3)
        v1 = verdict("not a space", r"\times", RED_C, plane_lab)
        v2 = verdict("not a time", r"\times", RED_C, v1)
        v3 = verdict("something in between", r"\ast", LIGHT, v2)
        for prefix, v in (("Not a space", v1), ("Not a time", v2), ("Something in between", v3)):
            with self.cue(prefix) as c:
                fixed(v)
                self.play(FadeIn(v, shift=LEFT * 0.2), run_time=c.until(0.6))

        # end card (after the narration)
        card = VGroup(
            Text("Try it yourself", font_size=40, color=S.ACCENT),
            Text("notebook:  relativity_video.ipynb", font_size=28),
            Text("Lean:  CauchySchwarzSignature.lean,  PlaneReduction.lean", font_size=28),
            Text("github.com/yujuisu/gc-tutorial", font_size=28, color=GREY_A),
            Text("boosts, a good introduction:", font_size=26, color=GREY_B),
            Text(BOOST_VIDEO, font_size=28, color=GREY_A),
        ).arrange(DOWN, buff=0.32)
        card[4].shift(UP * 0.0)
        bg = Rectangle(width=config.frame_width, height=config.frame_height, fill_color=S.BG,
                       fill_opacity=1, stroke_width=0)
        fixed(bg, card)
        bg.set_opacity(0)
        card.set_opacity(0)
        self.play(bg.animate.set_fill(opacity=1), card.animate.set_opacity(1), run_time=1.2)
        self.wait(self.END_CARD - 1.2)
