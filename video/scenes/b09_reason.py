"""Beat 9, "The reason": the mirror.

Scenes, in order (each covers a run of sentences of beat 9):
  LightCone2D        s01-s11  the sign, then the light cone with u inside
  SwapIsMirror       s12-s24  swap time and space = reflect across light; tilt the mirror
  MirrorMotion2D     s25-s29  u moves, its mirror moves: inside <-> outside
  CoshNoRightAngle   s30-s34  cos vs cosh: no right angle inside the cone
  Mirror3D           s35-s52  the 3D lift: the orthogonal plane, the cone, why 45 degrees
  ReasonSummary      s53-s56  three facts, one identity, one sign, the light cone
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manim import *  # noqa: F401,F403

import minkowski as M
import style as S
from narrated import NarratedScene, NarratedThreeDScene


def vec_arrow(ax, v, color, **kw):
    return Arrow(ax.c2p(0, 0), M.pt(ax, v), buff=0, color=color,
                 max_tip_length_to_length_ratio=0.12, stroke_width=5, **kw)


def label(tex, color=S.TEXT, size=40):
    return MathTex(tex, color=color, font_size=size)


# ---------------------------------------------------------------------------
class LightCone2D(NarratedScene):
    beat, first, last = 9, "We have a proof", "A forward-pointing"

    def construct(self):
        with self.cue("We have a proof", "Something we could see") as c:
            proved = VGroup(Text("proved", font_size=44), MathTex(r"\checkmark", color=GREEN)
                            ).arrange(RIGHT).shift(UP)
            self.play(FadeIn(proved, shift=UP * 0.3))
            c.wait_until_sentence(1)
            reason = Text("a reason?", font_size=44, color=S.ACCENT).next_to(proved, DOWN, buff=0.6)
            self.play(Write(reason))
            c.wait_until_sentence(2)
            see = Text("one we can see", font_size=36, color=S.DIM).next_to(reason, DOWN)
            self.play(FadeIn(see))
        self.play(FadeOut(VGroup(proved, reason, see)), run_time=0.5)

        with self.cue("Look back", "What does the sign look like") as c:
            gap = MathTex(r"u^2v^2-(u\cdot v)^2", "=", "s", r"\,\cdot\,\text{area}^2",
                          font_size=52).to_edge(UP, buff=1.0)
            gap[2].set_color(S.LIGHT_COLOR)
            self.play(Write(gap))
            self.play(Indicate(gap[2], scale_factor=1.6))
            c.wait_until_sentence(1)
            circ = Circle(radius=0.7, color=S.ACCENT)
            pos = VGroup(MathTex("s>0", font_size=44), circ, Text("Euclid", font_size=30)
                         ).arrange(DOWN).shift(LEFT * 3 + DOWN * 0.8)
            self.play(FadeIn(pos))
            c.wait_until_sentence(2)
            hyp = VGroup(
                ParametricFunction(lambda p: np.array([0.45 * np.sinh(p), 0.45 * np.cosh(p), 0]),
                                   t_range=[-1.5, 1.5], color=S.ACCENT),
                DashedLine([-1, -0.0, 0], [1, 2.0, 0], color=S.LIGHT_COLOR),
                DashedLine([1, -0.0, 0], [-1, 2.0, 0], color=S.LIGHT_COLOR),
            )
            neg = VGroup(MathTex("s<0", font_size=44), hyp, Text("light", font_size=30, color=S.LIGHT_COLOR)
                         ).arrange(DOWN).shift(RIGHT * 3 + DOWN * 0.8)
            self.play(FadeIn(neg))
            c.wait_until_sentence(3)
            q = MathTex("?", font_size=64, color=S.LIGHT_COLOR).move_to(gap[2])
            self.play(Transform(gap[2], q))
        self.play(FadeOut(VGroup(gap, pos, neg)), run_time=0.5)

        ax, labs = M.minkowski_axes()
        with self.cue("Let's draw it") as c:
            self.play(Create(ax), run_time=c.remaining())
        with self.cue("Time going up") as c:
            self.play(Write(labs[1]), Indicate(ax.y_axis, color=S.TIME_COLOR), run_time=c.until(0.25))
            self.play(Write(labs[0]), Indicate(ax.x_axis, color=S.SPACE_COLOR), run_time=c.until(0.5))
            lines = M.light_lines(ax)
            self.play(Create(lines), run_time=c.until(0.9))
        with self.cue("Together they form") as c:
            inside, _ = M.cone_regions(ax)
            name = Text("light cone", font_size=32, color=S.LIGHT_COLOR).move_to(
                ax.c2p(2.3, 1.2))
            self.play(FadeIn(inside), Write(name), run_time=c.until(0.8))
        with self.cue("A forward-pointing") as c:
            u = np.array([2.2, 0.8])
            arr = vec_arrow(ax, u, S.U_COLOR)
            ul = label("u", S.U_COLOR).next_to(arr.get_end(), RIGHT, buff=0.1)
            self.play(GrowArrow(arr), Write(ul), run_time=c.until(0.7))


# ---------------------------------------------------------------------------
class SwapIsMirror(NarratedScene):
    beat, first, last = 9, "Now, in ordinary geometry", "Tilt the mirror"

    def construct(self):
        # Euclidean: orthogonal = rotate 90 degrees
        with self.cue("Now, in ordinary geometry") as c:
            plane = NumberPlane(x_range=[-2, 2], y_range=[-2, 2], x_length=4, y_length=4,
                                background_line_style={"stroke_opacity": 0.25}).shift(LEFT * 3.3)
            title_e = Text("ordinary space", font_size=28).next_to(plane, UP)
            o = plane.c2p(0, 0)
            v = Arrow(o, plane.c2p(1.5, 0.7), buff=0, color=S.U_COLOR)
            self.play(Create(plane), FadeIn(title_e), GrowArrow(v), run_time=c.until(0.35))
            v2 = v.copy().set_color(S.MIRROR_COLOR)
            self.play(Rotate(v2, PI / 2, about_point=o), run_time=c.until(0.7))
            ra = RightAngle(Line(o, v.get_end()), Line(o, v2.get_end()), length=0.3, color=WHITE)
            self.play(Create(ra), run_time=c.until(0.85))

        # Spacetime: orthogonal can be a sharp angle
        with self.cue("In spacetime, orthogonal") as c:
            ax0, _ = M.minkowski_axes(extent=2, length=4, center=RIGHT * 3.3)
            title_m = Text("spacetime", font_size=28).next_to(ax0, UP)
            uu = np.array([1.6, 0.7])
            a1 = vec_arrow(ax0, uu, S.U_COLOR)
            a2 = vec_arrow(ax0, M.swap(uu), S.MIRROR_COLOR)
            ang = Angle(Line(ax0.c2p(0, 0), a2.get_end()), Line(ax0.c2p(0, 0), a1.get_end()),
                        radius=0.6, color=WHITE)
            self.play(Create(ax0), FadeIn(title_m), Create(M.light_lines(ax0, dashed=True)),
                      run_time=c.until(0.35))
            self.play(GrowArrow(a1), GrowArrow(a2), run_time=c.until(0.6))
            self.play(Create(ang), run_time=c.until(0.8))
        with self.cue("Why?") as c:
            self.play(Indicate(ang, scale_factor=1.5), run_time=c.remaining())
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.5)

        # The swap
        ax, labs = M.minkowski_axes(extent=2.6, length=5.6, center=LEFT * 3.0)
        a, b = 2.0, 0.8
        u = np.array([a, b])
        w = M.swap(u)
        with self.cue("Draw one observer's axes") as c:
            self.play(Create(ax), Write(labs), run_time=c.until(0.8))
        with self.cue("Along them, u has") as c:
            ua = vec_arrow(ax, u, S.U_COLOR)
            ul = label("u", S.U_COLOR).next_to(ua.get_end(), UP, buff=0.1)
            self.play(GrowArrow(ua), Write(ul), run_time=c.until(0.3))
            du = VGroup(DashedLine(M.pt(ax, u), ax.c2p(0, a), color=S.TIME_COLOR),
                        DashedLine(M.pt(ax, u), ax.c2p(b, 0), color=S.SPACE_COLOR))
            la = label("a", S.TIME_COLOR).next_to(ax.c2p(0, a), LEFT, buff=0.15)
            lb = label("b", S.SPACE_COLOR).next_to(ax.c2p(b, 0), DOWN, buff=0.15)
            self.play(Create(du[0]), Write(la), run_time=c.until(0.6))
            self.play(Create(du[1]), Write(lb), run_time=c.until(0.9))
        with self.cue("Now swap them") as c:
            la2 = label("a", S.TIME_COLOR).next_to(ax.c2p(a, 0), DOWN, buff=0.15)
            lb2 = label("b", S.SPACE_COLOR).next_to(ax.c2p(0, b), LEFT, buff=0.15)
            self.play(TransformFromCopy(lb, lb2), TransformFromCopy(la, la2), run_time=c.until(0.4))
            wa = vec_arrow(ax, w, S.MIRROR_COLOR)
            wl = label("w", S.MIRROR_COLOR).next_to(wa.get_end(), RIGHT, buff=0.1)
            dw = VGroup(DashedLine(M.pt(ax, w), ax.c2p(0, b), color=S.SPACE_COLOR),
                        DashedLine(M.pt(ax, w), ax.c2p(a, 0), color=S.TIME_COLOR))
            self.play(Create(dw), GrowArrow(wa), Write(wl), run_time=c.until(0.85))

        eq = MathTex(r"u\cdot w", "=", "a", r"\,b", "-", "b", r"\,a", font_size=50)
        eq.move_to(RIGHT * 3.4 + UP * 2)
        eq[0][0].set_color(S.U_COLOR); eq[0][2].set_color(S.MIRROR_COLOR)
        for i in (2, 6):
            eq[i].set_color(S.TIME_COLOR)
        for i in (3, 5):
            eq[i].set_color(S.SPACE_COLOR)
        with self.cue("The dot product is") as c:
            self.play(Write(eq), run_time=c.until(0.8))
        zero = MathTex("=0", font_size=50).next_to(eq, RIGHT)
        with self.cue("Zero.") as c:
            self.play(Write(zero), run_time=c.until(0.8))
        with self.cue("So the swapped vector") as c:
            perp = MathTex(r"w", r"\perp", "u", font_size=56).next_to(VGroup(eq, zero), DOWN, buff=0.6)
            perp[0].set_color(S.MIRROR_COLOR); perp[2].set_color(S.U_COLOR)
            self.play(Write(perp), run_time=c.until(0.6))

        light = M.light_lines(ax, dashed=False)[0]
        with self.cue("And swapping time with space") as c:
            self.play(FadeOut(VGroup(du, dw, la, lb, la2, lb2)), Create(light), run_time=c.until(0.35))
            seg = DashedLine(M.pt(ax, u), M.pt(ax, w), color=WHITE)
            mid = (M.pt(ax, u) + M.pt(ax, w)) / 2
            ra = RightAngle(Line(mid, M.pt(ax, w)), Line(mid, ax.c2p(2.5, 2.5)), length=0.2, color=WHITE)
            mtxt = Text("mirror", font_size=30, color=S.LIGHT_COLOR).next_to(ax.c2p(2.4, 2.4), UP)
            self.play(Create(seg), Create(ra), Write(mtxt), run_time=c.until(0.8))
        with self.cue("Reflect u across the edge") as c:
            ghost = ua.copy().set_color(S.MIRROR_COLOR)
            # reflect: swap x and y on the page = rotate PI about the 45 degree line
            self.play(Rotate(ghost, PI, axis=np.array([1, 1, 0]), about_point=ax.c2p(0, 0)),
                      run_time=c.until(0.4))
            span = Line(M.pt(ax, -1.25 * w), M.pt(ax, 1.25 * w), color=S.MIRROR_COLOR, stroke_width=6)
            spl = Text("everything orthogonal to u", font_size=26, color=S.MIRROR_COLOR
                       ).next_to(perp, DOWN, buff=0.6)
            self.play(Create(span), FadeOut(ghost), Write(spl), run_time=c.until(0.85))

        # Tilt the mirror: only the light line gives an orthogonal image
        ang = ValueTracker(PI / 4)

        def mirror_line():
            d = np.array([np.cos(ang.get_value()), np.sin(ang.get_value()), 0]) * 2.5
            return DashedLine(ax.c2p(*(-d[:2])), ax.c2p(*d[:2]), color=WHITE, stroke_width=3)

        def mirrored():
            k = np.tan(ang.get_value())
            return vec_arrow(ax, M.mirror_2d(u, k), PURPLE_B)

        def readout_val():
            return M.B(u, M.mirror_2d(u, np.tan(ang.get_value())))

        with self.cue("And it has to be this cone") as c:
            ml, mw = always_redraw(mirror_line), always_redraw(mirrored)
            rd = VGroup(MathTex(r"u\cdot(\text{mirror image})=", font_size=40),
                        DecimalNumber(0, num_decimal_places=2, font_size=40)).arrange(RIGHT)
            rd.move_to(RIGHT * 3.4 + DOWN * 1.8)
            rd[1].add_updater(lambda m: m.set_value(readout_val()))
            self.play(FadeOut(VGroup(span, spl, seg, ra, mtxt, wa, wl)), FadeIn(ml), FadeIn(mw),
                      FadeIn(rd), run_time=c.until(0.6))
        with self.cue("Tilt the mirror") as c:
            T = c.remaining()
            self.play(ang.animate.set_value(PI / 4 - 0.35), run_time=T * 0.3)
            self.play(ang.animate.set_value(PI / 4 + 0.3), run_time=T * 0.4)
            self.play(ang.animate.set_value(PI / 4), run_time=T * 0.25)


# ---------------------------------------------------------------------------
class MirrorMotion2D(NarratedScene):
    beat, first, last = 9, "The whole reason", "So whatever is orthogonal"

    def construct(self):
        ax, labs = M.minkowski_axes()
        lines = M.light_lines(ax)
        inside, outside = M.cone_regions(ax, inside_opacity=0.35, outside_opacity=0.45)
        beta = ValueTracker(0.35)
        L = 2.3

        def u_vec():
            return L * np.array([1.0, beta.get_value()])

        ua = always_redraw(lambda: vec_arrow(ax, u_vec(), S.U_COLOR))
        wa = always_redraw(lambda: vec_arrow(ax, M.swap(u_vec()), S.MIRROR_COLOR))
        ul = always_redraw(lambda: label("u", S.U_COLOR).next_to(ua.get_end(), UP, buff=0.1))
        wl = always_redraw(lambda: label("w", S.MIRROR_COLOR).next_to(wa.get_end(), RIGHT, buff=0.1))

        with self.cue("The whole reason") as c:
            self.play(FadeIn(ax, labs, lines), FadeIn(ua, ul, wa, wl), run_time=c.until(0.6))
        with self.cue("A mirror swaps inside") as c:
            self.play(FadeIn(inside, outside), run_time=c.until(0.3))
            self.play(beta.animate.set_value(-0.6), run_time=c.until(0.95))
        with self.cue("Inside the cone is forward") as c:
            fw = Text("forward in time", font_size=30).move_to(ax.c2p(-0.9, 2.45))
            self.play(Write(fw), Indicate(inside[0], color=S.U_COLOR), run_time=c.until(0.6))
            self.play(beta.animate.set_value(0.5), run_time=c.remaining() * 0.9)
        with self.cue("Outside is sideways") as c:
            sw = VGroup(Text("sideways", font_size=30).move_to(ax.c2p(2.3, 0.4)),
                        Text("sideways", font_size=30).move_to(ax.c2p(-2.3, 0.4)))
            self.play(Write(sw), run_time=c.until(0.8))
        with self.cue("So whatever is orthogonal") as c:
            self.play(beta.animate.set_value(0.0), run_time=c.until(0.3))
            self.play(beta.animate.set_value(0.95), run_time=c.until(0.9), rate_func=smooth)


# ---------------------------------------------------------------------------
class CoshNoRightAngle(NarratedScene):
    beat, first, last = 9, "And the picture tells you more", "No right angle fits"

    def construct(self):
        with self.cue("And the picture tells you more") as c:
            t1 = Text("ordinary space", font_size=30).move_to(LEFT * 3.5 + UP * 3.2)
            t2 = Text("inside the cone", font_size=30).move_to(RIGHT * 3.3 + UP * 3.2)
            div = DashedLine(UP * 3.5, DOWN * 3.5, color=S.DIM)
            self.play(FadeIn(t1, t2, div), run_time=c.until(0.6))

        # left: cos
        with self.cue("In ordinary space") as c:
            pl = NumberPlane(x_range=[-1.5, 1.5], y_range=[-1.5, 1.5], x_length=4, y_length=4,
                             background_line_style={"stroke_opacity": 0.2}).move_to(LEFT * 3.5 + DOWN * 0.2)
            o = pl.c2p(0, 0)
            circ = Circle(radius=pl.c2p(1, 0)[0] - o[0], color=S.DIM).move_to(o)
            th = ValueTracker(0.3)
            e = Arrow(o, pl.c2p(1, 0), buff=0, color=S.U_COLOR)
            v = always_redraw(lambda: Arrow(o, pl.c2p(np.cos(th.get_value()), np.sin(th.get_value())),
                                            buff=0, color=S.MIRROR_COLOR))
            rd = VGroup(MathTex(r"u\cdot v=\cos\theta=", font_size=36),
                        DecimalNumber(0, num_decimal_places=2, font_size=36)).arrange(RIGHT)
            rd.next_to(pl, DOWN, buff=0.2)
            rd[1].add_updater(lambda m: m.set_value(np.cos(th.get_value())))
            self.play(Create(pl), Create(circ), GrowArrow(e), FadeIn(v, rd), run_time=c.until(0.25))
            self.play(th.animate.set_value(PI / 2), run_time=c.until(0.6))
            ra = RightAngle(Line(o, pl.c2p(1, 0)), Line(o, pl.c2p(0, 1)), length=0.3, color=WHITE)
            self.play(Create(ra), Indicate(rd[1]), run_time=c.until(0.9))

        # right: cosh
        with self.cue("For two vectors inside the cone") as c:
            ax, labs = M.minkowski_axes(extent=2.2, length=4.4, center=RIGHT * 3.3 + DOWN * 0.2)
            lines = M.light_lines(ax, dashed=True)
            branch = ax.plot_parametric_curve(lambda p: np.array([np.sinh(p), np.cosh(p)]),
                                              t_range=[-1.4, 1.4], color=S.ACCENT)
            ph = ValueTracker(0.0)
            u = vec_arrow(ax, (1, 0), S.U_COLOR)
            w = always_redraw(lambda: vec_arrow(ax, (np.cosh(ph.get_value()), np.sinh(ph.get_value())),
                                                S.MIRROR_COLOR))
            rd2 = VGroup(MathTex(r"u\cdot w=\cosh\varphi=", font_size=36),
                         DecimalNumber(1, num_decimal_places=2, font_size=36)).arrange(RIGHT)
            rd2.next_to(ax, DOWN, buff=0.2)
            rd2[1].add_updater(lambda m: m.set_value(np.cosh(ph.get_value())))
            self.play(Create(ax), FadeIn(labs), Create(lines), Create(branch), GrowArrow(u),
                      FadeIn(w, rd2), run_time=c.until(0.3))
            self.play(ph.animate.set_value(1.3), run_time=c.until(0.6))
            self.play(ph.animate.set_value(-1.3), run_time=c.until(0.95))
        with self.cue("Remember the hyperbola") as c:
            one = DashedLine(ax.c2p(-2, 1), ax.c2p(2, 1), color=WHITE)
            onel = MathTex("1", font_size=32).next_to(ax.c2p(-2, 1), LEFT, buff=0.1)
            zero = ax.x_axis.copy().set_color(RED).set_stroke(width=5)
            self.play(Create(one), Write(onel), ph.animate.set_value(0), run_time=c.until(0.5))
            self.play(Indicate(zero, color=RED), Indicate(branch), run_time=c.until(0.95))
        with self.cue("No right angle fits") as c:
            msg = Text("no right angle fits inside the cone", font_size=32, color=S.LIGHT_COLOR
                       ).to_edge(DOWN, buff=0.15)
            self.play(Write(msg), run_time=c.until(0.7))


# ---------------------------------------------------------------------------
class Mirror3D(NarratedThreeDScene):
    """The 2D mirror lifted into 3D: the plane orthogonal to u, the cone, and why it must be 45 degrees."""
    beat, first, last = 9, "Let's lift the picture", "And a vector exactly on the cone"

    L = 1.6       # drawn length of u at rest
    E = 2.4       # extent of the cone / axes

    def construct(self):
        L, E = self.L, self.E
        beta = ValueTracker(0.35)
        self.set_camera_orientation(phi=90 * DEGREES, theta=-90 * DEGREES)
        ax = M.spacetime_axes_3d(E)
        X = lambda v: M.tx_to_xyz(v)  # noqa: E731

        def u_phys():
            return L * np.array([1.0, beta.get_value(), 0.0])

        def w_phys():
            return L * np.array([beta.get_value(), 1.0, 0.0])

        def arrow3(v, color):
            return M.fast_arrow3d(X(v), color)

        light = Line(X([-E, -E, 0]), X([E, E, 0]), color=S.LIGHT_COLOR, stroke_width=4)
        light2 = Line(X([-E, E, 0]), X([E, -E, 0]), color=S.LIGHT_COLOR, stroke_width=4)
        ua = always_redraw(lambda: arrow3(u_phys(), S.U_COLOR))
        wa = always_redraw(lambda: arrow3(w_phys(), S.MIRROR_COLOR))

        def arc(r, color, which):
            b = beta.get_value()
            a_u, a_w = np.arctan2(1, b), np.arctan2(b, 1)      # page angles from the x axis
            lo, hi = (PI / 4, a_u) if which == "u" else (a_w, PI / 4)
            return ParametricFunction(lambda s: np.array([r * np.cos(s), 0, r * np.sin(s)]),
                                      t_range=[lo, hi], color=color, stroke_width=5)

        def orth_plane():
            b = beta.get_value()
            wd = np.array([b, 1.0, 0.0]) / np.hypot(b, 1.0)
            return Surface(lambda s, r: X(s * 1.9 * wd + r * np.array([0, 0, 1.9])),
                           u_range=[-1, 1], v_range=[-1, 1], resolution=(4, 4),
                           fill_color=S.MIRROR_COLOR, fill_opacity=0.35,
                           stroke_color=S.MIRROR_COLOR, stroke_width=0.5,
                           checkerboard_colors=False)

        def cone(k=1.0, opacity=0.18):
            return Surface(lambda r, p: np.array([r * np.cos(p), r * np.sin(p), k * r]),
                           u_range=[-E / max(k, 1), E / max(k, 1)], v_range=[0, TAU],
                           resolution=(4, 32), fill_color=S.LIGHT_COLOR, fill_opacity=opacity,
                           stroke_width=0, checkerboard_colors=False)

        def ring():
            return ParametricFunction(lambda s: X(L * M.orthogonal_circle(beta.get_value(), s)),
                                      t_range=[0, TAU], color=S.CIRCLE_COLOR, stroke_width=5)

        def shadow():
            g = M.gamma(beta.get_value())
            return DashedVMobject(ParametricFunction(
                lambda s: np.array([L * g * np.cos(s), L * np.sin(s), 0]), t_range=[0, TAU],
                color=S.CIRCLE_COLOR, stroke_width=3), num_dashes=40)

        # 1. the flat picture
        with self.cue("Let's lift the picture") as c:
            self.play(Create(VGroup(ax.x_axis, ax.z_axis)), Create(light), Create(light2),
                      run_time=c.until(0.8))
        with self.cue("Start flat") as c:
            self.play(FadeIn(ua), run_time=c.until(0.3))
            self.play(Indicate(light), run_time=c.until(0.6))
            self.play(FadeIn(wa), run_time=c.until(0.9))
        with self.cue("The path of light sits exactly halfway") as c:
            arcs = always_redraw(lambda: VGroup(arc(0.7, S.U_COLOR, "u"), arc(0.8, S.MIRROR_COLOR, "w")))
            self.play(Create(arcs), run_time=c.until(0.35))
            self.play(beta.animate.set_value(0.0), run_time=c.until(0.9))
        self.remove(arcs)

        # 2. lift to 3D; y is orthogonal to u
        with self.cue("Now add a second direction") as c:
            self.move_camera(phi=68 * DEGREES, theta=-55 * DEGREES, run_time=c.until(0.6))
            self.play(Create(ax.y_axis), run_time=c.until(0.95))
        with self.cue("It's at right angles") as c:
            self.play(Indicate(ax.y_axis, color=S.MIRROR_COLOR, scale_factor=1.05), run_time=c.until(0.5))
            self.play(Indicate(ua), run_time=c.until(0.9))

        # 3. the plane orthogonal to u
        plane = always_redraw(orth_plane)
        with self.cue("The mirror image and this new direction") as c:
            self.play(FadeIn(plane), run_time=c.until(0.6))

        # 4. spin the light lines: the cone
        cn = cone()
        with self.cue("Spin the paths of light") as c:
            self.play(Rotate(VGroup(light, light2), PI, axis=OUT, about_point=ORIGIN),
                      FadeIn(cn), run_time=c.until(0.9))
        self.remove(light, light2)

        # 5-6. circle, tilt u
        rg, sh = always_redraw(ring), always_redraw(shadow)
        with self.cue("Draw a circle in the plane") as c:
            self.play(Create(rg), run_time=c.until(0.8))
            self.add(sh)
        with self.cue("Now tilt u") as c:
            self.play(beta.animate.set_value(0.2), run_time=c.remaining(), rate_func=rush_into)
        with self.cue("The plane tilts with it") as c:
            # keep the view oblique: looking along x or along y shows the tilted plane edge-on
            self.move_camera(phi=62 * DEGREES, theta=-62 * DEGREES, run_time=c.until(0.85),
                             added_anims=[beta.animate(rate_func=rush_from).set_value(0.6)])

        # 7. the cone is not arbitrary
        k = ValueTracker(1.0)
        phi = ValueTracker(0.0)
        u0 = L * np.array([1.0, 0.0, 0.0])

        def gen_line():
            d = M.cone_generator(phi.get_value(), k.get_value())
            d = d / np.linalg.norm(d)
            return Line(ORIGIN, X(1.25 * E * d), color=WHITE, stroke_width=3)

        def image_point():
            return X(M.mirror_3d(u0, M.cone_generator(phi.get_value(), k.get_value())))

        def images():
            kk = k.get_value()
            pts = [M.mirror_3d(u0, M.cone_generator(p, kk)) for p in np.linspace(0, TAU, 13)[:-1]]
            tips = ParametricFunction(lambda p: X(M.mirror_3d(u0, M.cone_generator(p, kk))),
                                      t_range=[0, TAU], color=PURPLE_B, stroke_width=5)
            rays = VGroup(*[Line(ORIGIN, X(1.6 * v), color=PURPLE_B, stroke_width=1.5) for v in pts])
            return VGroup(tips, rays)

        with self.cue("And the cone isn't arbitrary") as c:
            self.play(beta.animate.set_value(0.0), run_time=c.until(0.9))
        self.remove(sh)
        with self.cue("Put u back upright") as c:
            gl = always_redraw(gen_line)
            gi = always_redraw(lambda: M.fast_arrow3d(image_point(), PURPLE_B))
            self.play(FadeIn(gl, gi), run_time=c.until(0.25))
            trace = TracedPath(image_point, stroke_color=PURPLE_B, stroke_width=5)
            self.add(trace)
            self.play(phi.animate.set_value(TAU), run_time=c.until(0.95), rate_func=linear)
        with self.cue("The mirror images land") as c:
            self.remove(trace, gl, gi)
            im = always_redraw(images)
            self.add(im)
            self.play(Indicate(rg, color=PURPLE_B, scale_factor=1.05), run_time=c.until(0.8))
        cn2 = always_redraw(lambda: cone(k.get_value()))
        with self.cue("Make the cone steeper") as c:
            self.remove(cn)
            self.add(cn2)
            self.play(k.animate.set_value(1.7), run_time=c.until(0.45))
            self.play(k.animate.set_value(0.6), run_time=c.until(0.95))
        with self.cue("The directions through it form a cone") as c:
            self.play(k.animate.set_value(0.5), run_time=c.until(0.9), rate_func=there_and_back_with_pause)

        # 8. push u toward the cone
        with self.cue("Last, push u") as c:
            self.play(k.animate.set_value(1.0), FadeOut(im), run_time=c.until(0.3))
            self.remove(im)
            self.move_camera(phi=75 * DEGREES, theta=-30 * DEGREES, run_time=c.until(0.6))
            self.play(beta.animate.set_value(0.5), run_time=c.remaining(), rate_func=rush_into)
        touch = Line(X([-E, -E, 0]), X([E, E, 0]), color=S.LIGHT_COLOR, stroke_width=7)
        with self.cue("The plane closes in") as c:
            self.play(beta.animate.set_value(0.85), run_time=c.until(0.65), rate_func=rush_from)
            self.play(Create(touch), run_time=c.until(0.95))
        with self.cue("And a vector exactly on the cone") as c:
            self.play(Indicate(touch, scale_factor=1.05), run_time=c.until(0.5))


# ---------------------------------------------------------------------------
class ReasonSummary(NarratedScene):
    beat, first, last = 9, "Three facts", "And the sign is the light cone"

    def construct(self):
        with self.cue("Three facts") as c:
            facts = VGroup(
                Text("orthogonal to forward-in-time is sideways", font_size=30),
                Text("no right angle fits inside the cone", font_size=30),
                Text("light is orthogonal to itself", font_size=30),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).to_edge(UP, buff=0.8)
            self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.3) for f in facts], lag_ratio=0.4),
                      run_time=c.until(0.9))
        gap = MathTex(r"u^2v^2-(u\cdot v)^2", "=", "s", r"\,\cdot\,\text{area}^2", font_size=52
                      ).shift(DOWN * 0.6)
        with self.cue("One identity") as c:
            self.play(Write(gap), run_time=c.until(0.9))
        with self.cue("One sign flipped") as c:
            gap2 = MathTex(r"u^2v^2-(u\cdot v)^2", "=", "-1", r"\,\cdot\,\text{area}^2", font_size=52
                           ).move_to(gap)
            gap2[2].set_color(S.LIGHT_COLOR)
            self.play(TransformMatchingTex(gap, gap2), run_time=c.until(0.7))
            gap = gap2
        with self.cue("And the sign is the light cone") as c:
            icon = VGroup(Line([-0.9, -0.9, 0], [0.9, 0.9, 0], color=S.LIGHT_COLOR),
                          Line([0.9, -0.9, 0], [-0.9, 0.9, 0], color=S.LIGHT_COLOR),
                          Arrow(ORIGIN, [0.25, 0.75, 0], buff=0, color=S.U_COLOR)
                          ).next_to(gap, DOWN, buff=0.6)
            self.play(TransformFromCopy(gap[2], icon), run_time=c.until(0.6))
