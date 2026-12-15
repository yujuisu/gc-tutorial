"""Beat 3, "A test": the notebook's hook experiment, shown as its numbers, not as the cell.

Scenes:
  RandomTrials  s01-s14  a random timelike u, three vectors spanning everything orthogonal to it,
                         their squares, each tagged negative; repeated faster and faster while a
                         tally counts to 1000 trials; then the claim, with a "?" on what forces it

The numbers are real: computed like the hook cell in relativity_video.ipynb (random timelike u in
(+,-,-,-), its orthogonal complement split into three vectors, each squared), in plain numpy with a
fixed seed, and printed in kingdon's style (3 significant figures, e1 = time).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import style as S
from readout import fmt, vec_tex
from narrated import NarratedScene

G = np.diag([1.0, -1.0, -1.0, -1.0])
NEG = S.MIRROR_COLOR
FS = 30                      # font size of the trial rows
ROWS_Y = [2.45, 1.75, 1.15, 0.55]   # u, v1, v2, v3
X_LABEL, X_VEC, X_SQ, X_TAG = -6.5, -5.75, 1.2, 4.1

N_TRIALS = 1000


def dot(a, b):
    return a @ G @ b


def trial(rng):
    """One run of the hook: timelike u, three vectors orthogonal to it, their squares."""
    while True:                     # timelike, pointing forward in time, not nearly null
        u = rng.uniform(-1, 1, 4)
        u[0] = abs(u[0])
        if dot(u, u) > 0.15:
            break
    vs = []
    for _ in range(3):
        w = rng.uniform(-3, 3, 4)
        v = w - dot(w, u) / dot(u, u) * u
        vs.append(v * rng.uniform(1.5, 3.5) / np.abs(v).max())   # readable sizes; sign unchanged
    return u, vs, [dot(v, v) for v in vs]


def trial_rows(u, vs, sqs):
    """VGroups: labels, vectors, squares, tags (tags hidden until 'Negative')."""
    labels, vecs, squares, tags = VGroup(), VGroup(), VGroup(), VGroup()
    names = ["u", "v_1", "v_2", "v_3"]
    for y, name, v, sq in zip(ROWS_Y, names, [u] + vs, [dot(u, u)] + sqs):
        color = S.U_COLOR if name == "u" else WHITE
        labels.add(MathTex(name + "=", font_size=FS, color=color).move_to([X_LABEL, y, 0], aligned_edge=LEFT))
        vecs.add(MathTex(vec_tex(v), font_size=FS).move_to([X_VEC, y, 0], aligned_edge=LEFT))
        sq_color = S.U_COLOR if name == "u" else NEG
        sq_tex = MathTex(name + "^2=", fmt(sq), font_size=FS)
        sq_tex[1].set_color(sq_color)
        squares.add(sq_tex.move_to([X_SQ, y, 0], aligned_edge=LEFT))
        if name == "u":
            tags.add(Text("forward in time", font_size=22, color=S.U_COLOR))
        else:
            tags.add(Text("negative", font_size=24, color=NEG, weight=BOLD))
        tags[-1].move_to([X_TAG, y, 0], aligned_edge=LEFT)
    return labels, vecs, squares, tags


class RandomTrials(NarratedScene):
    beat, first, last = 3, "Let's just try it", "What?"

    def construct(self):
        rng = np.random.default_rng(7)

        done = ValueTracker(0)                 # trials finished

        y_t = -0.55                            # tally row, under the trial rows
        def counter(x, k, color=WHITE):          # number left-aligned at x, k per trial
            m = Integer(0, font_size=30, color=color, group_with_commas=False)
            m.move_to([x, y_t, 0], aligned_edge=LEFT)
            if k:
                m.add_updater(lambda m: m.set_value(k * int(round(done.get_value())))
                              .move_to([x, y_t, 0], aligned_edge=LEFT))
            return m
        count, neg_count = counter(-3.75, 1), counter(0.75, 3, NEG)
        tally = VGroup(Text("trials", font_size=24).move_to([-3.9, y_t, 0], aligned_edge=RIGHT), count,
                       Text("negative squares", font_size=24, color=NEG).move_to(
                           [0.6, y_t, 0], aligned_edge=RIGHT), neg_count,
                       Text("anything else", font_size=24).move_to([3.95, y_t, 0], aligned_edge=RIGHT),
                       counter(4.1, 0))

        title = Text("random observer, everything orthogonal, squared", font_size=26,
                     color=S.ACCENT).move_to([0, 3.4, 0])

        with self.cue("Let's just try it") as c:
            self.play(FadeIn(title), FadeIn(tally), run_time=c.until(0.8))

        labels, vecs, squares, tags = trial_rows(*trial(rng))
        with self.cue("Pick a random observer") as c:
            self.play(FadeIn(labels[0]), FadeIn(vecs[0], scale=1.2), run_time=c.until(0.5))
            self.play(FadeIn(squares[0]), FadeIn(tags[0]), run_time=c.until(0.95))
        with self.cue("Find everything orthogonal") as c:
            self.play(LaggedStart(*[FadeIn(VGroup(labels[i], vecs[i]), shift=RIGHT * 0.2)
                                    for i in (1, 2, 3)], lag_ratio=0.35), run_time=c.until(0.9))
        with self.cue("Square each piece") as c:
            self.play(LaggedStart(*[FadeIn(squares[i], scale=1.3) for i in (1, 2, 3)], lag_ratio=0.3),
                      run_time=c.until(0.9))
        for i, cue_id in zip((1, 2, 3), ("b03.s05", "b03.s06", "b03.s07")):   # three "Negative."
            with self.cue(cue_id) as c:
                self.play(FadeIn(tags[i], scale=1.6), run_time=c.until(0.6))
        cur = VGroup(labels, vecs, squares, tags)

        def next_trial(run_time, tags_too=True, instant=False):
            """instant: repeated trials just replace the numbers in place, no fade or motion."""
            nonlocal cur
            new = VGroup(*trial_rows(*trial(rng)))
            if not tags_too:
                new[3][1:].set_opacity(0)
            if instant:
                self.remove(cur)
                self.add(new)
                done.increment_value(1)
                cur = new
                if run_time > 1.01 / config.frame_rate:
                    self.wait(run_time)
                return
            self.play(LaggedStart(FadeOut(cur, shift=UP * 0.15), FadeIn(new, shift=UP * 0.15),
                                  lag_ratio=0.6),
                      done.animate.increment_value(1), run_time=run_time)
            cur = new

        with self.cue("Do it again") as c:
            next_trial(c.until(0.6), tags_too=False)
        with self.cue("Negative, all of them") as c:
            self.play(*[cur[3][i].animate.set_opacity(1) for i in (1, 2, 3)],
                      run_time=c.until(0.5))
        with self.cue("Again, and again") as c:
            for k in range(5):
                next_trial(c.until((k + 1) / 5.2), instant=True)

        with self.cue("A thousand tries") as c:
            self.play(done.animate.set_value(N_TRIALS - 1), run_time=c.until(0.8), rate_func=rush_into)
            self.play(done.animate.set_value(N_TRIALS), run_time=c.until(0.9))
        count.clear_updaters()
        neg_count.clear_updaters()

        with self.cue("But a thousand tries") as c:
            self.play(cur.animate.set_opacity(0.3), title.animate.set_opacity(0.3), run_time=c.until(0.6))

        claim = MathTex(r"u^2>0,\ \ u\cdot v=0", r"\ \Longrightarrow\ ", r"v^2<0", font_size=48)
        claim[0][:4].set_color(S.U_COLOR)
        claim[2].set_color(NEG)
        claim.move_to(UP * 1.9)
        q = Text("?", font_size=56, color=S.LIGHT_COLOR).next_to(claim[1], UP, buff=0.12)
        with self.cue("Something is forcing this") as c:
            self.play(FadeOut(cur), FadeIn(claim, shift=DOWN * 0.2), run_time=c.until(0.8))
        with self.cue("What?") as c:
            self.play(FadeIn(q, scale=2.0), Indicate(claim[1], color=S.LIGHT_COLOR),
                      run_time=c.until(0.9))
