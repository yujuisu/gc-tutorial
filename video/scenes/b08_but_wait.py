"""Beat 8, "But wait": the proof was in a plane; any dimension reduces to the plane of u and v.

Scenes:
  PlaneReduction  s01-s10  the asterisk: (x, y) vs (t, x, y, z); u and v span a plane inside a bigger
                           picture; in that plane split v = (part along u) + w, w orthogonal to u;
                           the parallelogram of u and v shears into the rectangle of u and w:
                           u^2 v^2 - (u.v)^2 = u^2 w^2
  TimeSpaceSplit  s11-s16  w can't point forward: u = (t, x), w = (s, y); ts = x.y; Cauchy-Schwarz
                           in space; |x| < t; so |s| <= |y| and w^2 <= 0
  LeanReduction   s17      stand-in for the Lean capture: gap_eq, q_nonpos_of_orth, reverse_cs over
                           R x E (PlaneReduction_video.lean)

As in the Lean file, the split gives w^2 <= 0 (the remainder is not timelike); absolute values keep
the chain valid whatever the sign of s.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import style as S
from narrated import NarratedScene

U, V, W = S.U_COLOR, S.MIRROR_COLOR, GREEN_C
TIMEC, SPACEC = S.TIME_COLOR, S.SPACE_COLOR
X_TEXT = 0.6                                       # left edge of the right-hand text column


class PlaneReduction(NarratedScene):
    beat, first, last = 8, "Except I cheated a little", "Now the two of them form"

    def construct(self):
        # s01-s05: the proof was in a plane
        result = MathTex(r"v\ne 0", r"\ \Longrightarrow\ ", r"v^2<0", font_size=48)
        result[0].set_color(V)
        result[2].set_color(V)
        box = SurroundingRectangle(result, color=V, buff=0.15)
        star = MathTex("*", font_size=72, color=S.LIGHT_COLOR).next_to(box, UR, buff=0.05)
        top = VGroup(result, box).move_to(UP * 2.4)
        star.next_to(box, UR, buff=0.05)
        with self.cue("Except I cheated a little") as c:
            self.play(FadeIn(top), run_time=c.until(0.45))
            self.play(FadeIn(star, scale=2), run_time=c.until(0.85))
        note = Text("in a plane", font_size=30, color=S.LIGHT_COLOR).next_to(box, DOWN, buff=0.5)
        with self.cue("Our proof lived in a plane") as c:
            self.play(FadeIn(note, shift=DOWN * 0.1), run_time=c.until(0.7))
        two = MathTex("v", "=", r"(x,\ y)", font_size=48).next_to(note, DOWN, buff=0.6)
        four = MathTex("v", "=", r"(t,\ x,\ y,\ z)", font_size=48).move_to(two)
        for m in (two, four):
            m[0].set_color(V)
        with self.cue("Two coordinates") as c:
            self.play(Write(two), run_time=c.until(0.85))
        with self.cue("Spacetime has four") as c:
            self.play(TransformMatchingTex(two, four), run_time=c.until(0.85))
        q = Text("?", font_size=60, color=S.LIGHT_COLOR).next_to(four, RIGHT, buff=0.4)
        with self.cue("Does the proof still work?") as c:
            self.play(FadeIn(q, scale=1.6), run_time=c.until(0.6))

        # s06: two vectors live in a plane, inside the bigger picture
        o = np.array([-3.2, -1.6, 0])
        ax_t, ax_x, ax_y = UP * 2.8, np.array([2.9, -0.7, 0]), np.array([1.9, 1.1, 0])
        axes3 = VGroup(*[Arrow(o, o + d, buff=0, color=S.AXIS_COLOR, stroke_width=2, max_tip_length_to_length_ratio=0.06)
                         for d in (ax_t, ax_x, ax_y)])
        ax_labs = VGroup(MathTex("t", color=TIMEC).next_to(o + ax_t, UP, buff=0.1),
                         MathTex("x", color=SPACEC).next_to(o + ax_x, RIGHT, buff=0.1),
                         MathTex(r"y,\,z,\dots", color=SPACEC).next_to(o + ax_y, UR, buff=0.05))
        u3, v3 = np.array([0.35, 2.0, 0]), np.array([2.1, 0.9, 0])
        sheet = Polygon(o - 0.35 * (u3 + v3), o + 1.45 * u3 - 0.35 * v3, o + 1.45 * (u3 + v3), o - 0.35 * u3 + 1.45 * v3,
                        stroke_width=1.5, stroke_color=GREY_B, fill_color=GREY_D, fill_opacity=0.45)
        u_a = Arrow(o, o + u3, buff=0, color=U, stroke_width=6).set_z_index(1)
        v_a = Arrow(o, o + v3, buff=0, color=V, stroke_width=6).set_z_index(1)
        uv_labs = VGroup(MathTex("u", color=U).next_to(o + u3, LEFT, buff=0.1),
                         MathTex("v", color=V).next_to(o + v3, DOWN, buff=0.1)).set_z_index(1)
        sheet_lab = Text("the plane of u and v", font_size=24, color=GREY_A).next_to(sheet, RIGHT, buff=0.2).shift(UP * 0.4)
        with self.cue("The quantities in the inequality") as c:
            self.play(FadeOut(VGroup(top, star, note, four, q)), run_time=c.until(0.15))
            self.play(Create(axes3), FadeIn(ax_labs), run_time=c.until(0.35))
            self.play(GrowArrow(u_a), GrowArrow(v_a), FadeIn(uv_labs), run_time=c.until(0.6))
            self.play(FadeIn(sheet), FadeIn(sheet_lab), run_time=c.until(0.95))

        # s07: shrink the problem down to that plane
        po = np.array([-4.6, -2.3, 0])                          # flat panel origin
        u2, v2 = np.array([0, 2.2, 0]), np.array([1.9, 1.4, 0])
        panel = Square(4.6, stroke_color=GREY_B, stroke_width=1.5, fill_color=GREY_D, fill_opacity=0.45).move_to(
            po + np.array([1.4, 2.1, 0]))
        u_f = Arrow(po, po + u2, buff=0, color=U, stroke_width=6).set_z_index(1)
        v_f = Arrow(po, po + v2, buff=0, color=V, stroke_width=6).set_z_index(1)
        f_labs = VGroup(MathTex("u", color=U).next_to(po + u2, LEFT, buff=0.1),
                        MathTex("v", color=V).next_to(po + v2, RIGHT, buff=0.1)).set_z_index(1)
        with self.cue("So can we always shrink") as c:
            self.play(FadeOut(axes3), FadeOut(ax_labs), FadeOut(sheet_lab), run_time=c.until(0.25))
            self.play(ReplacementTransform(sheet, panel), ReplacementTransform(u_a, u_f), ReplacementTransform(v_a, v_f),
                      ReplacementTransform(uv_labs, f_labs), run_time=c.until(0.9))

        # s08-s09: subtract the part along u; the remainder w is orthogonal to u
        foot = po + np.array([0, v2[1], 0])
        along = Line(po, foot, color=U, stroke_width=12, stroke_opacity=0.5)
        along_lab = Text("part along u", font_size=22, color=U).next_to(foot, LEFT, buff=0.15)
        drop = DashedLine(po + v2, foot, color=GREY_B, stroke_width=3)
        w_vec = np.array([v2[0], 0, 0])
        w_a = Arrow(po, po + w_vec, buff=0, color=W, stroke_width=6).set_z_index(1)
        w_lab = MathTex("w", color=W).next_to(po + w_vec, DOWN, buff=0.12)
        with self.cue("Take the second vector") as c:
            self.play(Create(drop), run_time=c.until(0.3))
            self.play(Create(along), FadeIn(along_lab), run_time=c.until(0.6))
            self.play(TransformFromCopy(v_f, w_a), run_time=c.until(0.95))
        right = RightAngle(Line(po, po + w_vec), Line(po, po + u2), length=0.3, color=WHITE, stroke_width=2)
        split = MathTex("v", "=", r"\text{(part along }u)", "+", "w", font_size=36).move_to(
            [X_TEXT, 2.4, 0], aligned_edge=LEFT)
        split[0].set_color(V)
        split[2].set_color(U)
        split[4].set_color(W)
        orth = MathTex(r"u\cdot w=0", font_size=36).next_to(split, DOWN, aligned_edge=LEFT, buff=0.35)
        with self.cue("What remains is orthogonal") as c:
            self.play(FadeIn(w_lab), Create(right), Write(split), run_time=c.until(0.6))
            self.play(Write(orth), run_time=c.until(0.95))

        # s10: the parallelogram shears into the rectangle; the gap is u^2 w^2
        para = Polygon(po, po + v2, po + u2 + v2, po + u2, stroke_width=0, fill_color=W, fill_opacity=0.35)
        rect = Polygon(po, po + w_vec, po + u2 + w_vec, po + u2, stroke_width=0, fill_color=W, fill_opacity=0.35)
        same = Text("same area", font_size=24, color=W).next_to(panel, UP, buff=0.15)
        gap = MathTex(r"u^2v^2-(u\cdot v)^2", "=", r"u^2\,w^2", font_size=40).next_to(
            orth, DOWN, aligned_edge=LEFT, buff=0.6)
        gap[2].set_color(W)
        gap_lab = VGroup(Text("the gap", font_size=22, color=GREY_A).next_to(gap[0], DOWN, buff=0.2),
                         Text("area²", font_size=22, color=W).next_to(gap[2], DOWN, buff=0.2))
        with self.cue("Now the two of them form") as c:
            self.play(FadeOut(drop), FadeOut(along), FadeOut(along_lab), run_time=c.until(0.08))
            self.play(FadeIn(para), run_time=c.until(0.25))
            self.play(Transform(para, rect), FadeIn(same), run_time=c.until(0.5))
            self.play(Write(gap[0]), FadeIn(gap_lab[0]), run_time=c.until(0.7))
            self.play(Write(gap[1:]), FadeIn(gap_lab[1]), run_time=c.until(0.95))


class TimeSpaceSplit(NarratedScene):
    beat, first, last = 8, "So what's left to show", "Put those together"

    def construct(self):
        def tex(*parts, fs=40):
            m = MathTex(*parts, font_size=fs)
            for p in m:
                t = p.get_tex_string()
                if t in ("t", "s", "ts", r"t\,|s|", r"|s|", r"s^2"):
                    p.set_color(TIMEC)
                elif "mathbf" in t:
                    p.set_color(SPACEC)
                elif t.startswith("w"):
                    p.set_color(W)
                elif t == "u":
                    p.set_color(U)
            return m

        goal = VGroup(Text("left to show:", font_size=28, color=GREY_A),
                      tex("w", r"\ \text{does not point forward}", fs=40)).arrange(RIGHT, buff=0.3).move_to(UP * 3.1)
        with self.cue("So what's left to show") as c:
            self.play(FadeIn(goal), run_time=c.until(0.7))

        tags = VGroup(Text("time: one dimension", font_size=26, color=TIMEC),
                      Text("space: any number", font_size=26, color=SPACEC)).arrange(RIGHT, buff=1.0).move_to(UP * 2.3)
        with self.cue("Here sizes matter") as c:
            self.play(FadeIn(tags[1]), run_time=c.until(0.4))
            self.play(FadeIn(tags[0], scale=1.2), run_time=c.until(0.85))

        rows = [1.45, 0.65, -0.15, -0.95, -1.85, -2.75]
        X0 = -5.8

        def place(m, i):
            return m.move_to([X0, rows[i], 0], aligned_edge=LEFT)

        def why(text, m):
            return Text(text, font_size=24, color=GREY_B).move_to([2.6, m.get_center()[1], 0], aligned_edge=LEFT)

        split = place(tex("u", "=", "(", "t", ",", r"\ \mathbf{x}", ")", r",\qquad ", "w", "=", "(", "s", ",",
                          r"\ \mathbf{y}", ")"), 0)
        with self.cue("Split every vector") as c:
            self.play(Write(split), run_time=c.until(0.85))

        orth = place(tex("ts", "-", r"\mathbf{x}\cdot\mathbf{y}", "=", "0", r"\quad\Longrightarrow\quad ", "ts", "=",
                         r"\mathbf{x}\cdot\mathbf{y}"), 1)
        orth_w = why("orthogonal", orth)
        with self.cue("Orthogonal means") as c:
            self.play(Write(orth[:5]), FadeIn(orth_w), run_time=c.until(0.5))
            self.play(Write(orth[5:]), run_time=c.until(0.9))

        cs = place(tex(r"|\mathbf{x}\cdot\mathbf{y}|", r"\le", r"|\mathbf{x}|\,|\mathbf{y}|"), 2)
        cs_w = why("Cauchy–Schwarz, in space", cs)
        with self.cue("And in ordinary space") as c:
            self.play(Write(cs), FadeIn(cs_w), run_time=c.until(0.8))

        fwd = place(tex(r"|\mathbf{x}|", "<", "t"), 3)
        fwd_w = why("u points forward", fwd)
        chain = place(tex(r"t\,|s|", "=", r"|\mathbf{x}\cdot\mathbf{y}|", r"\le", r"|\mathbf{x}|\,|\mathbf{y}|", r"\le",
                          "t", r"\,|\mathbf{y}|", r"\quad\Longrightarrow\quad ", r"|s|", r"\le", r"|\mathbf{y}|"), 4)
        concl = place(tex(r"w^2", "=", r"s^2", "-", r"|\mathbf{y}|^2", r"\le", "0"), 5)
        concl.set_x(0)
        box = SurroundingRectangle(concl, color=W, buff=0.15)
        with self.cue("Put those together") as c:
            self.play(Write(fwd), FadeIn(fwd_w), run_time=c.until(0.2))
            self.play(Write(chain[:8]), run_time=c.until(0.55))
            self.play(Write(chain[8:]), run_time=c.until(0.7))
            self.play(Write(concl), run_time=c.until(0.88))
            self.play(Create(box), run_time=c.until(0.98))


STATEMENTS = """theorem gap_eq (u v : ℝ × E) (hu : q u ≠ 0) :
    q u * q v - B u v ^ 2 = q u * q (perp u v)

theorem q_nonpos_of_orth (u w : ℝ × E) (hu : 0 < q u) (h : B u w = 0) :
    q w ≤ 0

theorem reverse_cs (u v : ℝ × E) (hu : 0 < q u) :
    q u * q v ≤ B u v ^ 2"""


class LeanReduction(NarratedScene):
    beat, first, last = 8, "So the claim holds in any number", None

    def construct(self):
        code = Code(code_string=STATEMENTS, language="lean4", formatter_style="monokai", add_line_numbers=False,
                    background="window", paragraph_config={"font_size": 20, "font": "DejaVu Sans Mono"})
        code.move_to(UP * 0.4)
        label = Text("Lean:  spacetime = ℝ × E,  E any inner-product space", font_size=24, color=GREY_A)
        label.next_to(code, UP, buff=0.3)
        check = VGroup(MathTex(r"\checkmark", color=GREEN, font_size=56),
                       Text("any number of space dimensions, one of time", font_size=26, color=GREEN))
        check.arrange(RIGHT, buff=0.25).next_to(code, DOWN, buff=0.4)
        with self.cue("So the claim holds in any number") as c:
            self.play(FadeIn(label), FadeIn(code, shift=UP * 0.2), run_time=c.until(0.4))
            self.play(FadeIn(check, scale=1.3), run_time=c.until(0.75))
