"""Beat 7, "The sign flip": the proof, one line per spoken step.

Scenes:
  ProofChain  s01-s10  identity; u.v = 0; u^2 v^2 = s area^2; with light s = -1, so u^2 v^2 <= 0;
                       u^2 > 0, so v^2 <= 0; v^2 = 0 only for v = 0; so v^2 < 0; the claim, proved
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manim import *  # noqa: F401,F403

import style as S
from narrated import NarratedScene

U, V = S.U_COLOR, S.MIRROR_COLOR
DOTC, AREAC, SIGNC = GOLD, GREEN_C, PINK          # as in beat 6
X_ARROW, X_MATH, X_WHY = -6.3, -5.7, 0.6
LINE_Y = [2.75, 2.0, 1.25, 0.5, -0.25, -1.0, -1.75, -2.5]
FS = 40


def colour(m):
    for part in m:
        t = part.get_tex_string()
        if t.startswith("s") and len(t) <= 2 or t in ("s=-1",):
            part.set_color(SIGNC)
        elif "area" in t:
            part.set_color(AREAC)
        elif "cdot" in t:
            part.set_color(DOTC)
        elif t.startswith("u^2") and "v" not in t:
            part.set_color(U)
        elif t.startswith("v"):
            part.set_color(V)
    return m


def step(row, *tex, why=None, arrow=True):
    m = colour(MathTex(*tex, font_size=FS)).move_to([X_MATH, LINE_Y[row], 0], aligned_edge=LEFT)
    parts = [m]
    if arrow:
        parts.insert(0, MathTex(r"\Rightarrow", font_size=FS, color=GREY_B).move_to([X_ARROW, LINE_Y[row], 0]))
    if why:
        parts.append(Text(why, font_size=24, color=GREY_B).move_to([X_WHY, LINE_Y[row], 0], aligned_edge=LEFT))
    return VGroup(*parts)


class ProofChain(NarratedScene):
    beat, first, last = 7, "Now everything falls into place", "The claim from the beginning"

    def construct(self):
        title = Text("the proof", font_size=30, color=S.ACCENT).move_to(UP * 3.45)
        with self.cue("Now everything falls into place") as c:
            self.play(FadeIn(title), run_time=c.until(0.6))

        l1 = step(0, r"u^2v^2", "-", r"(u\cdot v)^2", "=", "s", r"\,\text{area}^2", why="the identity", arrow=False)
        with self.cue("Take the identity") as c:
            self.play(Write(l1[0]), FadeIn(l1[1]), run_time=c.until(0.9))

        l2 = step(1, r"u\cdot v", "=", "0", why="orthogonal", arrow=False)
        with self.cue("Put in a dot product of zero") as c:
            self.play(Write(l2[0]), FadeIn(l2[1]), run_time=c.until(0.5))
            self.play(Indicate(l1[0][2], color=DOTC, scale_factor=1.3), run_time=c.until(0.9))

        l3 = step(2, r"u^2v^2", "=", "s", r"\,\text{area}^2")
        with self.cue("Then the product of the two squares") as c:
            self.play(FadeIn(l3[0]), TransformFromCopy(l1[0][0], l3[1][0]), TransformFromCopy(l1[0][3:], l3[1][1:]),
                      run_time=c.until(0.8))

        l4 = step(3, r"u^2v^2", "=", r"-\text{area}^2", r"\le 0", why="the plane contains light: s = −1")
        l4[1][2].set_color(AREAC)
        l4[1][3].set_color(WHITE)
        with self.cue("Which means: if the plane contains") as c:
            self.play(FadeIn(l4[2]), run_time=c.until(0.35))
            self.play(FadeIn(l4[0]), Write(l4[1][:3]), run_time=c.until(0.7))
            self.play(Write(l4[1][3]), run_time=c.until(0.92))

        l5 = step(4, r"u^2", ">", "0", why="the observer points forward in time", arrow=False)
        l5[0][0].set_color(U)
        with self.cue("One of them is positive") as c:
            self.play(Write(l5[0]), run_time=c.until(0.5))
            self.play(FadeIn(l5[1]), run_time=c.until(0.85))

        l6 = step(5, r"v^2", r"\le", "0")
        with self.cue("So the other can't be") as c:
            self.play(FadeIn(l6[0]), Write(l6[1]), run_time=c.until(0.8))

        l7 = step(6, r"v^2", "=", "0", r"\ \text{only if}\ ", "v", "=", "0", why="a short extra argument", arrow=False)
        l7[0][4].set_color(V)
        with self.cue("And a short extra argument") as c:
            self.play(Write(l7[0]), run_time=c.until(0.6))
            self.play(FadeIn(l7[1]), run_time=c.until(0.9))

        l8 = step(7, "v", r"\ne", "0", r"\ \Longrightarrow\ ", r"v^2", "<", "0")
        box = SurroundingRectangle(l8[1], color=V, buff=0.15)
        with self.cue("So every nonzero vector") as c:
            self.play(FadeIn(l8[0]), Write(l8[1]), run_time=c.until(0.6))
            self.play(Create(box), run_time=c.until(0.9))

        proved = VGroup(MathTex(r"\checkmark", color=GREEN, font_size=56), Text("proved", font_size=30, color=GREEN))
        proved.arrange(RIGHT, buff=0.2).next_to(box, RIGHT, buff=0.5)
        with self.cue("The claim from the beginning") as c:
            self.play(FadeIn(proved, scale=1.4), run_time=c.until(0.7))
