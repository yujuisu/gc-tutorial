"""Beat 1, "Cold open": observers disagree on time and distance, agree on the interval.

Scenes:
  ObserversDisagree  s01-s13  two observers, two flashes, a table of readings; the interval agrees
  CausalRegions      s14-s17  the sign of the interval: clock-reachable, out of reach, only light

Readings (light-seconds, so c t is just the number of seconds):
  A: 3 s apart, same place          3^2 - 0^2  = 9
  B: 5 s apart, 4 light-seconds     5^2 - 4^2  = 9
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene

A_COLOR = S.U_COLOR
B_COLOR = GREEN_C


def person(color, height=1.6):
    """A simple standing figure, feet at the origin."""
    h = height
    head = Circle(radius=0.16 * h, color=color, fill_opacity=1).move_to([0, 0.84 * h, 0])
    body = Line([0, 0.68 * h, 0], [0, 0.3 * h, 0], color=color, stroke_width=6)
    arms = Line([-0.25 * h, 0.55 * h, 0], [0.25 * h, 0.55 * h, 0], color=color, stroke_width=6)
    legs = VGroup(Line([0, 0.3 * h, 0], [-0.17 * h, 0, 0], color=color, stroke_width=6),
                  Line([0, 0.3 * h, 0], [0.17 * h, 0, 0], color=color, stroke_width=6))
    return VGroup(head, body, arms, legs)


def flash(point, color=S.LIGHT_COLOR, size=0.35):
    return Star(n=8, outer_radius=size, inner_radius=size * 0.4, color=color,
                fill_opacity=1, stroke_width=0).move_to(point)


# ---------------------------------------------------------------------------
class ObserversDisagree(NarratedScene):
    beat, first, last = 1, "Two people look", "Physicists call the result"

    # table layout
    COL_LABEL, COL_A, COL_B = -4.4, -0.6, 3.4
    ROWS = [1.15, 0.35, -0.75, -1.55, -2.55]

    def cell(self, mob, col, row):
        return mob.move_to([col, self.ROWS[row], 0])

    def construct(self):
        A = person(A_COLOR).move_to([-4.5, -1.2, 0])
        B = person(B_COLOR).move_to([4.5, -1.2, 0])
        la = Text("A", font_size=34, color=A_COLOR).next_to(A, DOWN)
        lb = Text("B", font_size=34, color=B_COLOR).next_to(B, DOWN)
        e1, e2 = flash([-1.3, 1.6, 0]), flash([1.6, 0.4, 0])

        with self.cue("Two people look") as c:
            self.play(FadeIn(A, shift=UP * 0.3), FadeIn(la), run_time=c.until(0.4))
            self.play(FadeIn(B, shift=UP * 0.3), FadeIn(lb), run_time=c.until(0.8))
        with self.cue("A flash of light here") as c:
            self.play(GrowFromCenter(e1), Flash(e1, color=S.LIGHT_COLOR), run_time=c.until(0.35))
            self.play(GrowFromCenter(e2), Flash(e2, color=S.LIGHT_COLOR), run_time=c.until(0.75))

        # move everyone into a table: observers head the columns, flashes go top-left
        head_a = VGroup(person(A_COLOR, 0.7), Text("A", font_size=30, color=A_COLOR)).arrange(RIGHT)
        head_b = VGroup(person(B_COLOR, 0.7), Text("B", font_size=30, color=B_COLOR)).arrange(RIGHT)
        head_a.move_to([self.COL_A, 2.4, 0])
        head_b.move_to([self.COL_B, 2.4, 0])
        events = VGroup(flash(ORIGIN, size=0.2), flash(RIGHT * 0.7, size=0.2)).move_to([self.COL_LABEL, 2.4, 0])
        rule = Line([-6.2, 1.85, 0], [6.2, 1.85, 0], color=S.DIM)

        t_lab = self.cell(Text("time apart", font_size=30), self.COL_LABEL, 0)
        d_lab = self.cell(Text("distance apart", font_size=30), self.COL_LABEL, 1)
        t_a = self.cell(Text("3 s", font_size=34, color=A_COLOR), self.COL_A, 0)
        t_b = self.cell(Text("5 s", font_size=34, color=B_COLOR), self.COL_B, 0)
        d_a = self.cell(Text("same place", font_size=30, color=A_COLOR), self.COL_A, 1)
        d_b = self.cell(Text("4 light-seconds", font_size=30, color=B_COLOR), self.COL_B, 1)

        with self.cue("One of them says: those happened") as c:
            self.play(ReplacementTransform(VGroup(A, la), head_a), ReplacementTransform(VGroup(B, lb), head_b),
                      ReplacementTransform(VGroup(e1, e2), events), Create(rule), run_time=c.until(0.4))
            self.play(Write(t_lab), FadeIn(t_a, shift=DOWN * 0.2), run_time=c.until(0.85))
        with self.cue("The other says: no, five") as c:
            self.play(FadeIn(t_b, shift=DOWN * 0.2), run_time=c.until(0.6))
        with self.cue("One says they happened in the same place") as c:
            self.play(Write(d_lab), FadeIn(d_a, shift=DOWN * 0.2), run_time=c.until(0.7))
        with self.cue("The other says: no, four light-seconds") as c:
            self.play(FadeIn(d_b, shift=DOWN * 0.2), run_time=c.until(0.4))
            # 4 light-seconds: a light pulse crossing a bar in 4 ticks
            bar = Line(LEFT * 1.6, RIGHT * 1.6, color=S.DIM).move_to([self.COL_B, -0.35, 0])
            ticks = VGroup(*[Line(UP * 0.08, DOWN * 0.08, color=S.DIM).move_to(bar.point_from_proportion(i / 4))
                             for i in range(5)])
            dot = Dot(bar.get_start(), color=S.LIGHT_COLOR)
            self.play(FadeIn(bar, ticks, dot), run_time=c.until(0.5))
            self.play(dot.animate.move_to(bar.get_end()), run_time=c.until(0.95), rate_func=linear)
        self.play(FadeOut(VGroup(bar, ticks, dot)), run_time=0.3)

        with self.cue("Neither of them is wrong") as c:
            ok = VGroup(MathTex(r"\checkmark", color=GREEN).next_to(head_a, RIGHT),
                        MathTex(r"\checkmark", color=GREEN).next_to(head_b, RIGHT))
            self.play(FadeIn(ok, scale=1.5), run_time=c.until(0.6))
        with self.cue("Turns out, not everyone agrees") as c:
            neq = VGroup(*[MathTex(r"\neq", color=RED, font_size=48).move_to([(self.COL_A + self.COL_B) / 2,
                                                                                  self.ROWS[r], 0]) for r in (0, 1)])
            self.play(Write(neq), run_time=c.until(0.5))
            self.play(Indicate(VGroup(t_a, t_b, d_a, d_b), scale_factor=1.1), run_time=c.until(0.95))

        sep = DashedLine([-6.2, -0.2, 0], [6.2, -0.2, 0], color=S.DIM)
        with self.cue("But everyone agrees on one number") as c:
            self.play(Create(sep), run_time=c.until(0.6))

        ct_lab = self.cell(MathTex(r"(c\,t)^2", font_size=40), self.COL_LABEL, 2)
        d2_lab = self.cell(MathTex(r"d^2", font_size=40), self.COL_LABEL, 3)
        iv_lab = self.cell(MathTex(r"(c\,t)^2-d^2", font_size=40), self.COL_LABEL, 4)
        ct_a = self.cell(MathTex(r"3^2=9", font_size=40, color=A_COLOR), self.COL_A, 2)
        ct_b = self.cell(MathTex(r"5^2=25", font_size=40, color=B_COLOR), self.COL_B, 2)
        d2_a = self.cell(MathTex(r"0^2=0", font_size=40, color=A_COLOR), self.COL_A, 3)
        d2_b = self.cell(MathTex(r"4^2=16", font_size=40, color=B_COLOR), self.COL_B, 3)
        iv_a = self.cell(MathTex(r"9-0=", "9", font_size=44, color=A_COLOR), self.COL_A, 4)
        iv_b = self.cell(MathTex(r"25-16=", "9", font_size=44, color=B_COLOR), self.COL_B, 4)
        unit = Text("c t in light-seconds: just the seconds", font_size=22, color=S.DIM
                    ).next_to(ct_lab, DOWN, buff=0.05).align_to(ct_lab, LEFT)

        with self.cue("Take the time between the events") as c:
            self.play(Write(ct_lab), FadeIn(unit), run_time=c.until(0.4))
            self.play(FadeIn(ct_a, shift=DOWN * 0.2), FadeIn(ct_b, shift=DOWN * 0.2), run_time=c.until(0.85))
        with self.cue("Take the distance, and square it") as c:
            self.play(FadeOut(unit), Write(d2_lab), run_time=c.until(0.35))
            self.play(FadeIn(d2_a, shift=DOWN * 0.2), FadeIn(d2_b, shift=DOWN * 0.2), run_time=c.until(0.85))
        with self.cue("Now subtract") as c:
            self.play(Write(iv_lab), FadeIn(iv_a), FadeIn(iv_b), run_time=c.remaining())
        with self.cue("Physicists call the result the interval") as c:
            name = Text("the interval", font_size=30, color=S.LIGHT_COLOR).next_to(iv_lab, DOWN, buff=0.15)
            boxes = VGroup(SurroundingRectangle(iv_a[1], color=S.LIGHT_COLOR),
                           SurroundingRectangle(iv_b[1], color=S.LIGHT_COLOR))
            eq = MathTex("=", font_size=60, color=S.LIGHT_COLOR).move_to(
                [(self.COL_A + self.COL_B) / 2, self.ROWS[4], 0])
            self.play(Write(name), run_time=c.until(0.25))
            self.play(Create(boxes), Write(eq), run_time=c.until(0.55))
            self.play(Indicate(VGroup(iv_a[1], iv_b[1]), color=S.LIGHT_COLOR, scale_factor=1.3),
                      run_time=c.until(0.9))


# ---------------------------------------------------------------------------
class CausalRegions(NarratedScene):
    beat, first, last = 1, "And the sign of the interval", "Exactly zero"

    def construct(self):
        ax, labs = M.minkowski_axes(extent=2.8, length=5.6, center=LEFT * 3.6 + DOWN * 0.3)
        o = ax.c2p(0, 0)
        ev = flash(o, size=0.18)
        inside, outside = M.cone_regions(ax, inside_opacity=0.45, outside_opacity=0.55)
        lines = M.light_lines(ax)
        col = RIGHT * 0.1         # left edge of the text column

        title = MathTex(r"\text{sign of }(c\,t)^2-d^2", font_size=42)
        title.move_to(col + UP * 2.8, aligned_edge=LEFT)
        with self.cue("And the sign of the interval") as c:
            self.play(Create(ax), FadeIn(labs), GrowFromCenter(ev), run_time=c.until(0.5))
            self.play(Write(title), run_time=c.until(0.95))

        def row(sign, text, color, y):
            g = VGroup(MathTex(sign, font_size=48, color=color),
                       Paragraph(*text, font_size=24, line_spacing=0.7)).arrange(RIGHT, buff=0.35)
            return g.move_to(col + UP * y, aligned_edge=LEFT)

        with self.cue("Positive: a clock") as c:
            r1 = row(">0", ["a clock can make the trip:", "one can cause the other"], S.U_COLOR, 1.5)
            self.play(FadeIn(inside), Write(r1), run_time=c.until(0.35))
            path = VMobject(color=S.U_COLOR, stroke_width=5).set_points_smoothly(
                [ax.c2p(0, 0), ax.c2p(0.3, 0.8), ax.c2p(0.2, 1.6), ax.c2p(0.6, 2.3)])
            tick = Dot(o, color=WHITE, radius=0.09)
            target = flash(ax.c2p(0.6, 2.3), size=0.18)
            self.play(Create(path), MoveAlongPath(tick, path), run_time=c.until(0.8))
            self.play(GrowFromCenter(target), run_time=c.until(0.95))
        with self.cue("Negative: not even light") as c:
            r2 = row("<0", ["out of reach:", "neither can influence the other"], S.MIRROR_COLOR, 0.0)
            self.play(FadeIn(outside), Write(r2), run_time=c.until(0.35))
            far = flash(ax.c2p(2.3, 0.9), color=S.MIRROR_COLOR, size=0.18)
            try_line = DashedLine(o, ax.c2p(2.3, 0.9), color=S.MIRROR_COLOR)
            cross = Cross(scale_factor=0.18, stroke_color=RED).move_to(try_line.get_center())
            self.play(GrowFromCenter(far), Create(try_line), run_time=c.until(0.7))
            self.play(Create(cross), run_time=c.until(0.9))
        with self.cue("Exactly zero") as c:
            r3 = row("=0", ["only light connects them"], S.LIGHT_COLOR, -1.5)
            self.play(Create(lines), Write(r3), run_time=c.until(0.6))
            pulse = Dot(o, color=S.LIGHT_COLOR, radius=0.1)
            self.play(pulse.animate.move_to(ax.c2p(2.2, 2.2)), run_time=c.until(0.95), rate_func=linear)
