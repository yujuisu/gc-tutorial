"""Beat 2, "The question": an observer's now, the rule it should obey, and the rule in vectors.

Scenes:
  TheQuestion  s01-s13  worldline and now line; two events in one now can't signal each other
                        (light from one arrives too late); the rule (ct)^2 - d^2 < 0; then u and
                        the vectors at right angles to it; finally u swings: does it always hold?

The observer is tilted (beta = 0.35), so their now line is tilted too: the mirror image of the
worldline across the light line, which beat 9 explains. Here it is only shown, never named.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene

BETA = 0.35
EXT = 2.6          # how far the worldline and now line reach, in axis units
NOW_COLOR = S.MIRROR_COLOR


def event(point, color=WHITE, r=0.08):
    return Dot(point, radius=r, color=color)


class TheQuestion(NarratedScene):
    beat, first, last = 2, "Pick one of them", "Or could some strange observer"

    def construct(self):
        ax, labs = M.minkowski_axes(extent=2.8, length=5.6, center=LEFT * 3.4 + DOWN * 0.3)
        lines = M.light_lines(ax, dashed=True).set_opacity(0.45)
        beta = ValueTracker(BETA)
        wl_op, now_op = ValueTracker(1.0), ValueTracker(1.0)   # stroke opacity of the two lines

        def u_dir():            # (t, x) of the observer's direction, t = 1
            return np.array([1.0, beta.get_value()])

        def now_dir():          # (t, x) of the now direction, x = 1: the swap of u_dir
            return M.swap(u_dir())

        worldline = always_redraw(lambda: Line(
            M.pt(ax, -EXT * u_dir()), M.pt(ax, EXT * u_dir()), color=S.U_COLOR, stroke_width=5,
            stroke_opacity=wl_op.get_value()))
        now_line = always_redraw(lambda: Line(
            M.pt(ax, -EXT * now_dir()), M.pt(ax, EXT * now_dir()), color=NOW_COLOR, stroke_width=5,
            stroke_opacity=now_op.get_value()))
        now_lab = always_redraw(lambda: Text("now", font_size=26, color=NOW_COLOR).next_to(
            M.pt(ax, EXT * now_dir()), RIGHT, buff=0.15))
        obs_lab = Text("observer", font_size=26, color=S.U_COLOR).next_to(
            M.pt(ax, EXT * u_dir()), RIGHT, buff=0.15)

        col = RIGHT * 0.6        # left edge of the text column

        # s01: an observer and their now, events along it
        xs = [-2.3, -1.2, -0.45, 0.6, 1.5, 2.25]
        events = VGroup(*[event(M.pt(ax, x * now_dir())) for x in xs])
        with self.cue("Pick one of them") as c:
            self.play(Create(ax), FadeIn(labs), Create(lines), run_time=c.until(0.2))
            self.play(Create(worldline), FadeIn(obs_lab), run_time=c.until(0.4))
            self.play(Create(now_line), FadeIn(now_lab), run_time=c.until(0.6))
            self.play(LaggedStart(*[GrowFromCenter(e) for e in events], lag_ratio=0.25),
                      run_time=c.until(0.95))

        # s02-s04: two of those events; light from one reaches the other's place too late
        e1, e2 = events[1], events[4]
        p1, p2 = e1.get_center(), e2.get_center()
        x1, x2 = xs[1], xs[4]
        t1 = BETA * x1
        with self.cue("Can two events in one now") as c:
            self.play(e1.animate.scale(1.8).set_color(S.LIGHT_COLOR),
                      e2.animate.scale(1.8).set_color(S.LIGHT_COLOR),
                      VGroup(*[events[i] for i in (0, 2, 3, 5)]).animate.set_opacity(0.35), run_time=c.until(0.4))
            link = ArcBetweenPoints(p1, p2, angle=-PI / 3, color=WHITE, stroke_width=3)
            q = Text("?", font_size=40).next_to(link, UP, buff=0.05)
            self.play(Create(link), FadeIn(q), run_time=c.until(0.95))
        with self.cue("No.") as c:
            no = Text("No.", font_size=40, weight=BOLD).move_to(col + UP * 2.6, aligned_edge=LEFT)
            self.play(FadeOut(link), FadeOut(q), Write(no), run_time=c.until(0.9))

        reach = x2 - x1                                    # light covers this much space ...
        arrive = M.pt(ax, np.array([t1 + reach, x2]))      # ... in this much time
        with self.cue("They happen at the same moment") as c:
            rays = VGroup(Line(p1, M.pt(ax, np.array([t1 + 1.0, x1 - 1.0]))),
                          Line(p1, arrive)).set_color(S.LIGHT_COLOR).set_stroke(width=4)
            self.play(Create(rays), run_time=c.until(0.3))
            pulse = Dot(p1, radius=0.1, color=S.LIGHT_COLOR)
            self.add(pulse)
            self.play(pulse.animate.move_to(arrive), run_time=c.until(0.75), rate_func=linear)
            late = DashedLine(arrive, p2, color=WHITE, stroke_width=3)
            late_lab = Text("too late", font_size=24).next_to(late, RIGHT, buff=0.12)
            self.play(Create(late), FadeIn(late_lab), run_time=c.until(0.95))

        # s05-s07: the rule
        rule_t = Text("The rule", font_size=34, color=S.ACCENT).move_to(col + UP * 1.6, aligned_edge=LEFT)
        rule_1 = Text("any two events in anyone's now:", font_size=26).next_to(
            rule_t, DOWN, aligned_edge=LEFT, buff=0.3)
        rule_2 = MathTex(r"(c\,t)^2-d^2", r"<0", font_size=44).next_to(
            rule_1, DOWN, aligned_edge=LEFT, buff=0.3)
        rule_2[1].set_color(NOW_COLOR)
        with self.cue("So we get a rule") as c:
            self.play(FadeOut(no), Write(rule_t), run_time=c.until(0.9))
        with self.cue("Take any two events") as c:
            self.play(FadeIn(rule_1, shift=RIGHT * 0.2), run_time=c.until(0.6))
        with self.cue("The interval between them must be negative") as c:
            self.play(Write(rule_2), run_time=c.until(0.8))

        # s08-s11: the same rule in vectors
        def u_tip():
            return M.pt(ax, 1.8 * u_dir() / np.linalg.norm(u_dir()))  # fixed on-screen length

        u_arrow = always_redraw(lambda: Arrow(ax.c2p(0, 0), u_tip(), buff=0, color=S.U_COLOR,
                                              stroke_width=7, max_tip_length_to_length_ratio=0.15))
        u_lab = always_redraw(lambda: MathTex("u", color=S.U_COLOR, font_size=44).next_to(
            u_tip(), LEFT, buff=0.12))
        lengths = [-2.1, -1.1, 1.0, 2.0]
        v_grow = ValueTracker(0.01)          # arrows grow out of the origin
        v_arrows = always_redraw(lambda: VGroup(*[
            Arrow(ax.c2p(0, 0), M.pt(ax, v_grow.get_value() * s * now_dir()), buff=0, color=NOW_COLOR, stroke_width=5,
                  max_tip_length_to_length_ratio=0.3) for s in lengths]))
        with self.cue("Let's put this in vectors") as c:
            self.play(FadeOut(VGroup(rays, pulse, late, late_lab, events, obs_lab)),
                      rule_t.animate.set_opacity(0.6), rule_1.animate.set_opacity(0.6),
                      run_time=c.until(0.9))
        vec_1 = MathTex(r"u", r":\ \text{forward in time}", font_size=36).move_to(
            col + DOWN * 0.6, aligned_edge=LEFT)
        vec_1[0].set_color(S.U_COLOR)
        with self.cue("The observer moves along a direction") as c:
            self.play(wl_op.animate.set_value(0.35), run_time=c.until(0.15))
            self.play(FadeIn(u_arrow), FadeIn(u_lab), run_time=c.until(0.5))
            self.play(Write(vec_1), run_time=c.until(0.95))
        vec_2 = MathTex(r"\text{now}", r"=\{\,v : u\cdot v=0\,\}", font_size=36).next_to(
            vec_1, DOWN, aligned_edge=LEFT, buff=0.35)
        vec_2[0].set_color(NOW_COLOR)
        with self.cue("Their now is every vector") as c:
            self.add(v_arrows)
            self.play(now_op.animate.set_value(0.35),
                      v_grow.animate.set_value(1.0), run_time=c.until(0.55))
            self.play(Write(vec_2), run_time=c.until(0.95))
        vec_3 = MathTex(r"v\cdot v", r"<0", font_size=44).next_to(
            vec_2, DOWN, aligned_edge=LEFT, buff=0.35)
        vec_3[1].set_color(NOW_COLOR)
        with self.cue("The rule says each of those vectors") as c:
            self.play(TransformFromCopy(rule_2, vec_3), run_time=c.until(0.6))
            box = SurroundingRectangle(vec_3, color=NOW_COLOR, buff=0.15)
            self.play(Create(box), run_time=c.until(0.95))

        # s12-s13: does it hold, for every observer?
        qmark = Text("?", font_size=60, color=NOW_COLOR).next_to(box, RIGHT, buff=0.3)
        with self.cue("Does it hold?") as c:
            self.play(FadeIn(qmark, scale=1.5), run_time=c.until(0.8))
        with self.cue("Or could some strange observer") as c:
            self.play(beta.animate.set_value(0.85), run_time=c.until(0.3), rate_func=smooth)
            self.play(beta.animate.set_value(-0.75), run_time=c.until(0.75), rate_func=smooth)
            self.play(beta.animate.set_value(BETA), run_time=c.until(0.97), rate_func=smooth)
