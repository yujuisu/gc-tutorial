"""Beat 4, "A clue": Cauchy-Schwarz links a dot product to squares; with zero put in, which way it
points decides the claim.

Scenes:
  CauchySchwarzFlip  s01-s17  the claim from beat 3, its two halves (dot product / square);
                              (u.v)^2 <= u^2 v^2; zero substituted: 0 <= u^2 v^2, nothing;
                              the sign flips: u^2 v^2 <= 0, and with u^2 > 0, v^2 < 0, the claim;
                              then the open question: <= or >= in spacetime?
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manim import *  # noqa: F401,F403

import style as S
from narrated import NarratedScene

U, V = S.U_COLOR, S.MIRROR_COLOR
DOTC = S.LIGHT_COLOR             # the dot product
CS_Y, READ_Y, CONS_Y = 0.35, -0.95, -2.3


def claim_tex(font_size=48):
    """Same claim as at the end of beat 3."""
    m = MathTex(r"u^2>0,\ \ ", r"u\cdot v=0", r"\ \Longrightarrow\ ", r"v^2<0", font_size=font_size)
    m[0].set_color(U)
    m[3].set_color(V)
    return m


def cs_tex(*parts, font_size=64):
    m = MathTex(*parts, font_size=font_size)
    for p in m:
        t = p.get_tex_string().removeprefix(r"\,")
        if "cdot" in t or t == "0":
            p.set_color(DOTC)
        elif t.startswith("u"):
            p.set_color(U)
        elif t.startswith("v"):
            p.set_color(V)
    return m


def reading(text):
    return Text(text, font_size=26, color=GREY_A).move_to(UP * READ_Y)


class CauchySchwarzFlip(NarratedScene):
    beat, first, last = 4, "Look at how the claim", "In spacetime, which way"

    def construct(self):
        claim = claim_tex().move_to(UP * 1.9)

        # s01-s04: the claim, and its two kinds of statement
        with self.cue("Look at how the claim") as c:
            self.play(FadeIn(claim), run_time=c.until(0.35))
            self.play(claim.animate.move_to(UP * 3.0), run_time=c.until(0.9))
        lab_dot = Text("a dot product", font_size=24, color=DOTC).next_to(claim[1], DOWN, buff=0.35)
        lab_sq = Text("a vector times itself", font_size=24, color=V).next_to(claim[3], DOWN, buff=0.35)
        box_dot = SurroundingRectangle(claim[1], color=DOTC, buff=0.1)
        box_sq = SurroundingRectangle(claim[3], color=V, buff=0.1)
        with self.cue('"Orthogonal" is a statement') as c:
            self.play(Create(box_dot), run_time=c.until(0.4))
            self.play(FadeIn(lab_dot, shift=DOWN * 0.15), run_time=c.until(0.8))
        with self.cue('"Negative square"') as c:
            self.play(Create(box_sq), run_time=c.until(0.4))
            self.play(FadeIn(lab_sq, shift=DOWN * 0.15), run_time=c.until(0.8))
        link = CurvedArrow(lab_dot.get_bottom() + DOWN * 0.1, lab_sq.get_bottom() + DOWN * 0.1,
                           angle=PI / 3, color=WHITE, stroke_width=3)
        link_q = Text("?", font_size=36).next_to(link, DOWN, buff=0.05)
        with self.cue("So what connects") as c:
            self.play(Create(link), FadeIn(link_q), run_time=c.until(0.7))

        # s05-s06: Cauchy-Schwarz
        name = Text("Cauchy–Schwarz", font_size=34, color=S.ACCENT).move_to(UP * 1.35)
        cs = cs_tex(r"(u\cdot v)^2", r"\le", r"u^2", r"\,v^2").move_to(UP * CS_Y)
        with self.cue("One famous inequality") as c:
            self.play(FadeOut(link), FadeOut(link_q), FadeOut(box_dot), FadeOut(box_sq),
                      FadeOut(lab_dot), FadeOut(lab_sq), claim.animate.set_opacity(0.5),
                      run_time=c.until(0.35))
            self.play(Write(name), run_time=c.until(0.9))
        with self.cue("It says the dot product") as c:
            self.play(Write(cs[0]), run_time=c.until(0.3))       # the dot product, squared
            self.play(Write(cs[1]), run_time=c.until(0.5))       # is never more than
            self.play(Write(cs[2]), run_time=c.until(0.72))      # the square of one
            self.play(Write(cs[3]), run_time=c.until(0.92))      # times the square of the other

        # s07-s10: put zero in: nothing
        zero = cs_tex(r"0", r"\le", r"u^2", r"\,v^2").move_to(UP * CS_Y)
        with self.cue("Now put zero in") as c:
            self.play(Indicate(claim[1], color=DOTC, scale_factor=1.15),
                      claim[1].animate.set_opacity(1), run_time=c.until(0.4))
            self.play(TransformMatchingTex(cs, zero, fade_transform_mismatches=True),
                      run_time=c.until(0.9))
        with self.cue("Orthogonal means exactly this") as c:
            self.play(Indicate(zero[0], color=DOTC, scale_factor=1.6), run_time=c.until(0.8))
        r1 = reading("zero is at most the product of the two squares")
        with self.cue("The inequality says: zero") as c:
            self.play(FadeIn(r1, shift=UP * 0.1), run_time=c.until(0.5))
        nothing = Text("tells us nothing", font_size=28, color=GREY_B).move_to(UP * CONS_Y)
        with self.cue("Which tells us nothing") as c:
            self.play(zero.animate.set_opacity(0.4), FadeIn(nothing), run_time=c.until(0.7))

        # s11-s15: the other way
        imagine = DashedVMobject(SurroundingRectangle(zero, buff=0.3, color=WHITE), num_dashes=40)
        imagine_lab = Text("imagine", font_size=24).next_to(imagine, RIGHT, buff=0.2)
        with self.cue("But imagine the inequality") as c:
            self.play(FadeOut(nothing), FadeOut(r1), zero.animate.set_opacity(1),
                      Create(imagine), FadeIn(imagine_lab), run_time=c.until(0.4))
            self.play(Rotate(zero[1], PI), run_time=c.until(0.85))        # <= turns into >=
        flipped = cs_tex(r"u^2", r"\,v^2", r"\le", r"0").move_to(UP * CS_Y)
        r2 = reading("the product of the two squares is at most zero")
        with self.cue("Then it would say") as c:
            self.play(TransformMatchingTex(zero, flipped), run_time=c.until(0.4))
            self.play(FadeIn(r2, shift=UP * 0.1), run_time=c.until(0.8))

        pos = MathTex(r"u^2>0", font_size=48, color=U)
        pos_lab = Text("forward in time", font_size=24, color=U)
        then = MathTex(r"\Longrightarrow", font_size=48)
        neg = MathTex(r"v^2", r"\le 0", font_size=48, color=V)
        cons = VGroup(VGroup(pos, pos_lab).arrange(DOWN, buff=0.15), then, neg).arrange(RIGHT, buff=0.6)
        cons.move_to(UP * CONS_Y)
        neg_strict = MathTex(r"v^2", r"<0", font_size=48, color=V).move_to(neg, aligned_edge=LEFT)
        with self.cue("And if one of those squares") as c:
            self.play(FadeOut(r2), Indicate(flipped[0], color=U), run_time=c.until(0.25))
            self.play(TransformFromCopy(flipped[0], pos), FadeIn(pos_lab), run_time=c.until(0.5))
            self.play(Write(then), TransformFromCopy(flipped[1], neg), run_time=c.until(0.85))
        with self.cue("It has to be negative") as c:
            self.play(TransformMatchingTex(neg, neg_strict), run_time=c.until(0.6))
        check = MathTex(r"\checkmark", font_size=56, color=GREEN).next_to(claim, RIGHT, buff=0.3)
        with self.cue("Exactly what we've been seeing") as c:
            self.play(claim.animate.set_opacity(1), run_time=c.until(0.2))
            self.play(Indicate(neg_strict, color=V), Indicate(claim[3], color=V),
                      FadeIn(check, scale=1.5), run_time=c.until(0.8))

        # s16-s17: the question: which way in spacetime?
        q = cs_tex(r"(u\cdot v)^2", r"\ ?\ ", r"u^2", r"\,v^2", font_size=72).move_to(DOWN * 0.3)
        q[1].set_color(S.LIGHT_COLOR)
        le = MathTex(r"\le", font_size=56).next_to(q[1], UP, buff=0.3)
        ge = MathTex(r"\ge", font_size=56).next_to(q[1], DOWN, buff=0.3)
        with self.cue("So everything hangs") as c:
            self.play(FadeOut(VGroup(flipped, imagine, imagine_lab, cons, neg_strict, name, check)),
                      claim.animate.set_opacity(0.5), run_time=c.until(0.4))
            self.play(FadeIn(q), run_time=c.until(0.9))
        st = Text("in spacetime", font_size=30, color=S.ACCENT).next_to(q, UP, buff=1.0)
        with self.cue("In spacetime, which way") as c:
            self.play(FadeIn(st), run_time=c.until(0.3))
            self.play(FadeIn(le, shift=DOWN * 0.2), FadeIn(ge, shift=UP * 0.2), run_time=c.until(0.6))
            self.play(Indicate(q[1], color=S.LIGHT_COLOR, scale_factor=1.4), run_time=c.until(0.95))
