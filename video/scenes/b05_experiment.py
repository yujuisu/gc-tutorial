"""Beat 5, "An experiment": test Cauchy-Schwarz on random pairs, sort by signs, then look at planes.

Scenes:
  SignExperiment  s01-s24  random pairs in ordinary space (left side always smaller), then in
                           spacetime (it fails, often); a score table by the signs of the squares:
                           opposite signs always reverse, both positive always reverse, both
                           negative either way: something else decides
  PlaneColouring  s25-s35  two vectors span a plane; every direction in it has a square; a plane
                           where all squares share a sign (ordinary geometry) next to one where they
                           change sign across two lines of light; the guess

The numbers are real, computed in numpy with fixed seeds and printed in kingdon's style. Spacetime
samples stretch the time component (x2.2) so all three sign patterns turn up often; the table counts
are the result of 3000 such pairs (seed 5).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene
from readout import fmt, vec_tex

POS, NEG, LIGHT = S.U_COLOR, S.MIRROR_COLOR, S.LIGHT_COLOR
HOLDS, FAILS = GREEN_C, RED_C
EUCLID = np.eye(3)
STA = np.diag([1.0, -1.0, -1.0, -1.0])
FS = 30


# -- the experiment ---------------------------------------------------------------------------

def pair(rng, metric):
    n = len(metric)
    a, b = rng.uniform(-1, 1, (2, n)) * 2.5
    if n == 4:
        a[0] *= 2.2
        b[0] *= 2.2
    return a, b


def sides(a, b, metric):
    d = a @ metric @ b
    return d * d, (a @ metric @ a) * (b @ metric @ b)


def pair_where(rng, metric, fails):
    while True:
        a, b = pair(rng, metric)
        left, right = sides(a, b, metric)
        if (left > right) == fails:
            return a, b


def score(n=3000, seed=5):
    """(pairs, reversed) for both positive, both negative, one of each."""
    rng = np.random.default_rng(seed)
    s = {"++": [0, 0], "--": [0, 0], "+-": [0, 0]}
    for _ in range(n):
        a, b = pair(rng, STA)
        A, B = a @ STA @ a, b @ STA @ b
        k = "++" if A > 0 and B > 0 else "--" if A < 0 and B < 0 else "+-"
        left, right = sides(a, b, STA)
        s[k][0] += 1
        s[k][1] += int(left > right)
    return s


def trial_rows(a, b, metric):
    """a and b rows, the two sides, the relation and its tag (relation and tag start hidden)."""
    left, right = sides(a, b, metric)
    rows = VGroup(*[MathTex(name + "=", vec_tex(v), font_size=FS).move_to([-6.2, y, 0], aligned_edge=LEFT)
                    for name, v, y in (("a", a, 1.55), ("b", b, 0.95))])
    fails = left > right
    lhs = MathTex(r"(a\cdot b)^2=", fmt(left), font_size=40)
    rel = MathTex(">" if fails else r"\le", font_size=48, color=FAILS if fails else HOLDS)
    rhs = MathTex(r"a^2\,b^2=", fmt(right), font_size=40)
    # the relation sits at a fixed spot, the sides hug it: nothing shifts when numbers change width
    rel.move_to(DOWN * 0.3)
    lhs.next_to(rel, LEFT, buff=0.45)
    rhs.next_to(rel, RIGHT, buff=0.45)
    tag = Text("left side bigger" if fails else "left side smaller", font_size=26,
               color=FAILS if fails else HOLDS).next_to(rel, DOWN, buff=0.6)
    rel.set_opacity(0)
    tag.set_opacity(0)
    return VGroup(rows, VGroup(lhs, rhs), rel, tag)


class SignExperiment(NarratedScene):
    beat, first, last = 5, "Let's start with ordinary space", "Something else is deciding"

    def construct(self):
        rng = np.random.default_rng(11)
        title = Text("ordinary space", font_size=34, color=S.ACCENT).move_to(UP * 3.3)
        metric = MathTex(r"e_1^2=e_2^2=e_3^2=+1", font_size=34).move_to(UP * 2.55)
        cur = None

        def show(a, b, m, run_time, reveal=True, instant=False):
            """Swap in a new trial; reveal its relation at the end if asked.
            instant: repeated trials just replace the numbers in place, no fade or motion."""
            nonlocal cur
            new = trial_rows(a, b, m)
            if instant:
                new[2].set_opacity(1)
                new[3].set_opacity(1)
                self.remove(cur)
                self.add(new)
                cur = new
                if run_time > 1.01 / config.frame_rate:
                    self.wait(run_time)
                return
            anims = [FadeIn(new, shift=UP * 0.15)]
            if cur is not None:
                anims = [LaggedStart(FadeOut(cur, shift=UP * 0.15), anims[0], lag_ratio=0.6)]
            self.play(*anims, run_time=run_time * (0.65 if reveal else 1))
            cur = new
            if reveal:
                self.play(cur[2].animate.set_opacity(1), cur[3].animate.set_opacity(1),
                          run_time=run_time * 0.35)

        # s01-s04: ordinary space
        with self.cue("Let's start with ordinary space") as c:
            self.play(FadeIn(title), run_time=c.until(0.4))
            self.play(Write(metric), run_time=c.until(0.9))
        with self.cue("Pick two random vectors") as c:
            show(*pair(rng, EUCLID), EUCLID, c.until(0.9), reveal=False)
        with self.cue("The left side is smaller") as c:
            self.play(cur[2].animate.set_opacity(1), cur[3].animate.set_opacity(1), run_time=c.until(0.6))
        with self.cue("b05.s04") as c:                          # "Every time."
            for k in range(3):
                show(*pair(rng, EUCLID), EUCLID, c.until((k + 1) / 3.2), instant=True)

        # s05-s10: spacetime
        title_st = Text("spacetime", font_size=34, color=S.ACCENT).move_to(title)
        metric_st = MathTex(r"e_1^2=+1,\quad ", r"e_2^2=e_3^2=e_4^2=", r"-1", font_size=34).move_to(metric)
        metric_st[2].set_color(NEG)
        with self.cue("Now change the rules") as c:
            self.play(FadeOut(cur), Transform(title, title_st), run_time=c.until(0.8))
            cur = None
        with self.cue("Let some directions count as negative") as c:
            self.play(TransformMatchingTex(metric, metric_st), run_time=c.until(0.6))
            self.play(Indicate(metric_st[2], color=NEG, scale_factor=1.4), run_time=c.until(0.95))
        with self.cue("Same experiment") as c:
            show(*pair_where(rng, STA, fails=True), STA, c.until(0.8), reveal=False)
        with self.cue("And now the inequality fails") as c:
            self.play(cur[2].animate.set_opacity(1), cur[3].animate.set_opacity(1),
                      Flash(cur[2], color=FAILS), run_time=c.until(0.6))
        with self.cue("Not always, but often") as c:
            for k, fails in enumerate((False, True, False, True)):
                show(*pair_where(rng, STA, fails), STA, c.until((k + 1) / 4.2), instant=True)
        with self.cue("Left side bigger than right") as c:
            box = SurroundingRectangle(cur[1:3], color=FAILS, buff=0.15)
            self.play(Create(box), run_time=c.until(0.5))

        # s11-s14: the score table
        s = score()
        cols = {"sign": -5.6, "pairs": -0.6, "rev": 1.6, "tag": 3.4}
        rows_y = {"++": 0.75, "--": -0.25, "+-": -1.25}
        head = VGroup(Text("signs of a², b²", font_size=26).move_to([cols["sign"], 1.7, 0], aligned_edge=LEFT),
                      Text("pairs", font_size=26).move_to([cols["pairs"], 1.7, 0]),
                      Text("reversed", font_size=26, color=FAILS).move_to([cols["rev"], 1.7, 0]))
        rule = Line([cols["sign"], 1.3, 0], [cols["tag"] + 2.0, 1.3, 0], color=S.DIM)
        names = {"++": ("both positive", POS), "--": ("both negative", NEG), "+-": ("one of each", WHITE)}
        row_labels = VGroup(*[Text(names[k][0], font_size=28, color=names[k][1]).move_to(
            [cols["sign"], y, 0], aligned_edge=LEFT) for k, y in rows_y.items()])
        p = ValueTracker(0)                         # fraction of pairs scored so far

        def counter(x, y, final, color=WHITE):
            m = Integer(0, font_size=34, color=color, group_with_commas=False).move_to([x, y, 0])
            m.add_updater(lambda m: m.set_value(int(round(p.get_value() * final))).move_to([x, y, 0]))
            return m
        counts = VGroup(*[VGroup(counter(cols["pairs"], y, s[k][0]), counter(cols["rev"], y, s[k][1], FAILS))
                          for k, y in rows_y.items()])
        total = Text("3000 random pairs", font_size=26, color=GREY_B).move_to(DOWN * 2.3)

        with self.cue("When does it fail?") as c:
            self.play(FadeOut(cur), FadeOut(box), run_time=c.until(0.5))
        with self.cue("Let's keep score") as c:
            self.play(FadeIn(head), Create(rule), run_time=c.until(0.9))
        with self.cue("Sort the pairs by the signs") as c:
            self.play(Indicate(head[0], scale_factor=1.15), run_time=c.until(0.5))
            self.add(counts)
            self.play(p.animate.set_value(0.25), FadeIn(total), run_time=c.until(0.95), rate_func=linear)
        with self.cue("Both positive, both negative") as c:
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in row_labels], lag_ratio=0.5),
                      p.animate.set_value(1), run_time=c.until(0.95))
        for g in counts:
            for m in g:
                m.clear_updaters()

        # s15-s22: read the table
        def tag(key, text, color):
            return Text(text, font_size=26, color=color).move_to([cols["tag"], rows_y[key], 0], aligned_edge=LEFT)

        def row_box(key, color):
            y = rows_y[key]
            left, right = cols["sign"] - 0.2, cols["tag"] + 2.2
            return Rectangle(width=right - left, height=0.75, color=color).move_to([(left + right) / 2, y, 0])

        box_pm = row_box("+-", HOLDS)
        with self.cue("Take the pairs with opposite signs") as c:
            self.play(Create(box_pm), row_labels[0:2].animate.set_opacity(0.4),
                      counts[0:2].animate.set_opacity(0.4), run_time=c.until(0.6))
        with self.cue("The inequality reverses") as c:
            self.play(Indicate(counts[2][1], color=FAILS, scale_factor=1.3), run_time=c.until(0.8))
        t_pm = tag("+-", "always", HOLDS)
        with self.cue("b05.s17") as c:                          # "Every time."
            self.play(FadeIn(t_pm, scale=1.3), run_time=c.until(0.8))
        with self.cue("Thousands of pairs") as c:
            self.play(Indicate(counts[2][0], scale_factor=1.3), Indicate(counts[2][1], color=FAILS, scale_factor=1.3),
                      run_time=c.until(0.8))
        with self.cue("The other cases?") as c:
            self.play(FadeOut(box_pm), row_labels.animate.set_opacity(1), counts.animate.set_opacity(1),
                      run_time=c.until(0.7))
        with self.cue("It depends") as c:
            self.play(row_labels[2].animate.set_opacity(0.4), counts[2].animate.set_opacity(0.4),
                      t_pm.animate.set_opacity(0.4), run_time=c.until(0.8))
        box_pp = row_box("++", HOLDS)
        t_pp = tag("++", "always", HOLDS)
        with self.cue("In spacetime, two forward-pointing") as c:
            self.play(Create(box_pp), run_time=c.until(0.4))
            self.play(FadeIn(t_pp, scale=1.3), run_time=c.until(0.8))
        box_mm = row_box("--", LIGHT)
        t_mm = tag("--", "either way", LIGHT)
        with self.cue("Two sideways ones") as c:
            self.play(FadeOut(box_pp), Create(box_mm), run_time=c.until(0.4))
            self.play(FadeIn(t_mm, scale=1.3), run_time=c.until(0.8))

        # s23-s24: the signs aren't the whole story
        q = Text("?", font_size=72, color=LIGHT).move_to(DOWN * 2.3)
        with self.cue("So the signs of the squares") as c:
            self.play(head[0].animate.set_opacity(0.4), row_labels.animate.set_opacity(0.4),
                      FadeOut(total), run_time=c.until(0.6))
        with self.cue("Something else is deciding") as c:
            self.play(FadeIn(q, scale=1.8), run_time=c.until(0.7))


# -- planes -----------------------------------------------------------------------------------

R = 2.1                                      # panel radius
L_C, R_C = LEFT * 3.4 + DOWN * 0.2, RIGHT * 3.4 + DOWN * 0.2
N_DIRS = 24


def direction(theta):
    return np.array([np.cos(theta), np.sin(theta), 0.0])


def sq_indefinite(theta):
    """Square of a unit direction in the mixed plane: page-vertical counts positive."""
    return np.sin(theta) ** 2 - np.cos(theta) ** 2


def sign_color(sq, eps=1e-6):
    return POS if sq > eps else NEG if sq < -eps else LIGHT


def ray(center, theta, color, length=R * 0.85, width=4):
    return Arrow(center, center + length * direction(theta), buff=0, color=color, stroke_width=width,
                 max_tip_length_to_length_ratio=0.12)


class PlaneColouring(NarratedScene):
    beat, first, last = 5, "Think about what two vectors", "Can we find a formula"

    def construct(self):
        thetas = [TAU * k / N_DIRS for k in range(N_DIRS)]

        # s25: two vectors span a plane
        sheet = Polygon([-2.6, -1.2, 0], [1.6, -1.6, 0], [2.8, 1.0, 0], [-1.4, 1.4, 0],
                        stroke_color=GREY_B, stroke_width=2, fill_color=GREY_E, fill_opacity=0.6)
        sheet.shift(UP * 0.3)
        o = sheet.get_center()
        a_vec = Arrow(o, o + np.array([1.7, 0.2, 0]), buff=0, color=WHITE, stroke_width=6)
        b_vec = Arrow(o, o + np.array([0.6, 1.0, 0]), buff=0, color=WHITE, stroke_width=6)
        ab = VGroup(MathTex("a", font_size=40).next_to(a_vec.get_end(), RIGHT, buff=0.1),
                    MathTex("b", font_size=40).next_to(b_vec.get_end(), UP, buff=0.1))
        VGroup(a_vec, b_vec, ab).set_z_index(1)
        plane_lab = Text("a plane", font_size=28, color=GREY_A).next_to(sheet, DOWN, buff=0.25)
        with self.cue("Think about what two vectors") as c:
            self.play(GrowArrow(a_vec), GrowArrow(b_vec), FadeIn(ab), run_time=c.until(0.4))
            self.play(FadeIn(sheet), FadeIn(plane_lab), run_time=c.until(0.9))
            self.bring_to_front(a_vec, b_vec, ab)

        # s26: every direction in it has a square
        disk_l = Square(2 * R, stroke_color=GREY_B, stroke_width=2, fill_color=GREY_E, fill_opacity=0.6).move_to(L_C)
        rays_l = VGroup(*[ray(L_C, t, GREY_A) for t in thetas])
        legend = VGroup(Text("square:", font_size=28), MathTex("+", color=POS), MathTex("-", color=NEG),
                        MathTex("0", color=LIGHT)).arrange(RIGHT, buff=0.45).move_to(UP * 3.3)
        with self.cue("Inside it, every vector has a square") as c:
            self.play(ReplacementTransform(sheet, disk_l), FadeOut(VGroup(a_vec, b_vec, ab, plane_lab)),
                      run_time=c.until(0.35))
            self.play(LaggedStart(*[GrowArrow(r) for r in rays_l], lag_ratio=0.04), run_time=c.until(0.7))
            self.play(LaggedStart(*[FadeIn(m, scale=1.5) for m in legend], lag_ratio=0.4), run_time=c.until(0.95))

        # s27-s28: one sign everywhere: ordinary geometry
        t_l = Text("one sign everywhere", font_size=28).next_to(disk_l, UP, buff=0.3)
        with self.cue("In some planes") as c:
            self.play(rays_l.animate.set_color(POS), disk_l.animate.set_fill(S.INSIDE_FILL, 0.45),
                      FadeIn(t_l), run_time=c.until(0.6))
        circle = Circle(radius=R * 0.85, color=WHITE, stroke_width=3).move_to(L_C)
        t_l2 = Text("ordinary geometry", font_size=24, color=GREY_A).next_to(disk_l, DOWN, buff=0.25)
        with self.cue("Distance behaves like ordinary") as c:
            self.play(Create(circle), FadeIn(t_l2), run_time=c.until(0.8))

        # s29: both signs
        ax, _ = M.minkowski_axes(extent=R, length=2 * R, labels=False, center=R_C)
        inside, outside = M.cone_regions(ax, inside_opacity=0.45, outside_opacity=0.55)
        disk_mask = VGroup(inside, outside)
        rays_r = VGroup(*[ray(R_C, t, sign_color(sq_indefinite(t))) for t in thetas])
        t_r = Text("both signs", font_size=28).next_to(ax, UP, buff=0.3).match_y(t_l)
        with self.cue("In others, the squares") as c:
            self.play(FadeIn(disk_mask), Create(ax), FadeIn(t_r), run_time=c.until(0.4))
            self.play(LaggedStart(*[GrowArrow(r) for r in rays_r], lag_ratio=0.04), run_time=c.until(0.95))

        # s30: walk from positive to negative, through zero
        theta = ValueTracker(PI / 2)
        walker = always_redraw(lambda: ray(R_C, theta.get_value(), sign_color(sq_indefinite(theta.get_value()), 0.02),
                                           length=R * 0.95, width=8))
        value = DecimalNumber(1.0, num_decimal_places=2, include_sign=True, font_size=34)
        value.add_updater(lambda m: m.set_value(sq_indefinite(theta.get_value()))
                          .set_color(sign_color(sq_indefinite(theta.get_value()), 0.02)))
        readout = VGroup(Text("square", font_size=26), value).arrange(RIGHT, buff=0.25).next_to(ax, DOWN, buff=0.25)
        value.add_updater(lambda m: m.next_to(readout[0], RIGHT, buff=0.25))
        with self.cue("Walk from a vector") as c:
            self.play(rays_r.animate.set_opacity(0.35), FadeIn(walker), FadeIn(readout), run_time=c.until(0.12))
            self.play(theta.animate.set_value(PI / 4 + 0.02), run_time=c.until(0.5), rate_func=smooth)
            self.play(theta.animate.set_value(PI / 4), run_time=c.until(0.6), rate_func=smooth)
            self.play(Flash(R_C + R * 0.95 * direction(PI / 4), color=LIGHT), run_time=c.until(0.72))
            self.play(theta.animate.set_value(0.0), run_time=c.until(0.97), rate_func=smooth)

        # s31-s32: the directions of light: two lines through the origin
        lines = M.light_lines(ax)
        with self.cue("Those are the directions of light") as c:
            self.play(Create(lines), FadeOut(walker), FadeOut(readout), run_time=c.until(0.7))
        light_lab = Text("square zero: light", font_size=24, color=LIGHT).next_to(ax, DOWN, buff=0.25)
        with self.cue("In a plane they are just two lines") as c:
            self.play(FadeIn(light_lab), run_time=c.until(0.35))
            self.play(Indicate(lines, color=LIGHT, scale_factor=1.05),
                      Flash(R_C, color=LIGHT, flash_radius=0.4), run_time=c.until(0.85))

        # s33-s35: the guess
        guess_t = Text("a guess:", font_size=28, color=S.ACCENT)
        guess = VGroup(guess_t, Text("reverses", font_size=28, color=FAILS), MathTex(r"\Longleftrightarrow", font_size=36),
                       Text("the plane contains light", font_size=28, color=LIGHT)).arrange(RIGHT, buff=0.3)
        guess.move_to(DOWN * 3.55)
        with self.cue("A guess.") as c:
            self.play(FadeIn(guess_t), run_time=c.until(0.8))
        with self.cue("The inequality reverses exactly") as c:
            self.play(LaggedStart(*[FadeIn(m) for m in guess[1:]], lag_ratio=0.5), run_time=c.until(0.85))
        formula = Text("a formula?", font_size=28, color=LIGHT)
        shift = LEFT * (formula.width + 0.5) / 2           # recentre the line with the new word
        formula.next_to(guess, RIGHT, buff=0.5).shift(shift)
        with self.cue("Can we find a formula") as c:
            self.play(guess.animate.shift(shift), FadeIn(formula, shift=LEFT * 0.2), run_time=c.until(0.8))
