"""Scenes whose pace is set by the narration.

A scene covers a contiguous run of sentences of one beat:

    class LightCone2D(NarratedScene):
        beat = 9
        first = "Let's draw it"          # prefix of the first sentence covered
        last = "A forward-pointing"      # prefix of the last one (inclusive)

        def construct(self):
            with self.cue("Let's draw it") as c:
                self.play(Create(axes), run_time=c.remaining())
            with self.cue("Time going up", "Together they form") as c:   # a span
                self.play(Create(t_axis))
                c.wait_until_sentence(1)        # "Together they form..." starts now
                self.play(FadeIn(cone))

On leaving a `with` block the scene waits out the rest of the cue's time.
Animations that run longer than the cue are logged as OVERRUN, not errors:
trimming is decided later in timing_overrides.json.
Sentences of the scene's range that no `cue` names are held silently-but-timed
(their time still passes, their audio still plays), so the video never drifts
from the narration.
"""

import json
from contextlib import contextmanager
from pathlib import Path

from manim import Scene, ThreeDScene, config, logger

from cues import load_cues

CUE_LOG = Path(__file__).resolve().parent / "media" / "cue_log"


class CueError(KeyError):
    pass


class Cue:
    def __init__(self, scene, cues, start):
        self.scene, self.cues, self.start = scene, cues, start
        self.offsets = []
        t = 0.0
        for c in cues:
            self.offsets.append(t)
            t += c["duration"]
        self.duration = t
        self.ids = [c["id"] for c in cues]
        self.text = " ".join(c["text"] for c in cues)

    @property
    def elapsed(self):
        return self.scene.renderer.time - self.start

    def remaining(self, minimum=1 / 30):
        """Time left in this cue; use as run_time to fill it."""
        return max(minimum, self.duration - self.elapsed)

    def until(self, fraction, minimum=1 / 30):
        """run_time that ends the animation at `fraction` of the cue."""
        return max(minimum, fraction * self.duration - self.elapsed)

    def wait_until(self, fraction):
        dt = fraction * self.duration - self.elapsed
        if dt > 1.01 / config.frame_rate:
            self.scene.wait(dt)

    def wait_until_sentence(self, i):
        """Wait until the i-th sentence of a multi-sentence cue starts (0-based)."""
        dt = self.offsets[i] - self.elapsed
        if dt > 1.01 / config.frame_rate:
            self.scene.wait(dt)

    def sentence_time(self, i):
        """Duration of the i-th sentence in this cue (speech + pause)."""
        return self.cues[i]["duration"]


class NarratedMixin:
    beat = None
    first = None   # prefix of the first sentence this scene covers (None: start of beat)
    last = None    # prefix of the last sentence covered, inclusive (None: end of beat)

    # -- cue lookup -------------------------------------------------------
    def _load_range(self):
        if getattr(self, "_range", None) is not None:
            return
        if self.beat is None:
            raise CueError(f"{type(self).__name__} must set `beat`")
        beat_cues = [c for c in load_cues() if c["beat"] == self.beat]
        i0 = self._find(beat_cues, self.first) if self.first else 0
        i1 = self._find(beat_cues, self.last) if self.last else len(beat_cues) - 1
        if i1 < i0:
            raise CueError(f"`last` comes before `first` in beat {self.beat}")
        self._range = beat_cues[i0:i1 + 1]
        self._next = 0          # index into _range of the next unspoken sentence
        self._t = 0.0           # scene time at which that sentence's audio starts
        self._overruns = []
        self._log = []          # (cue id, audio start, speech end, text) for subtitles

    @staticmethod
    def _norm(s):
        return " ".join(s.replace("’", "'").split()).lower()

    def _find(self, cues, prefix):
        # a cue id (b03.s06) picks one of several sentences with the same text
        hits = [i for i, c in enumerate(cues) if c["id"] == prefix]
        if not hits:
            p = self._norm(prefix)
            hits = [i for i, c in enumerate(cues) if self._norm(c["text"]).startswith(p)]
        if len(hits) != 1:
            listing = "\n".join(f"  {c['id']}  {c['text']}" for c in cues)
            what = "no sentence" if not hits else f"{len(hits)} sentences"
            raise CueError(f"{what} in beat {self.beat} start with {prefix!r}:\n{listing}")
        return hits[0]

    # -- timing ---------------------------------------------------------------
    def _speak(self, cue, at):
        self._log.append({"id": cue["id"], "start": round(at, 3),
                          "end": round(at + cue["speech"], 3), "text": cue["text"],
                          "audio": cue.get("audio")})   # build.py lays the lossless file here
        if cue.get("audio"):
            self.add_sound(cue["audio"], time_offset=at - self.renderer.time)

    # The narration is the master clock: self._t is when the next sentence's audio
    # starts. Animations played between `cue` blocks run during the next sentence
    # (they borrow its time); only an animation that outlasts its sentence pushes
    # the following audio later, and that is logged as an OVERRUN.

    def _hold(self, upto):
        """Sentences before index `upto` that no cue names: their time passes unanimated."""
        while self._next < upto:
            c = self._range[self._next]
            self._speak(c, self._t)
            self._t += c["duration"]
            self._next += 1

    def _wait_until(self, t):
        dt = t - self.renderer.time
        if dt > 1.01 / config.frame_rate:
            self.wait(dt)

    @contextmanager
    def cue(self, first, last=None):
        self._load_range()
        i0 = self._find(self._range, first)
        i1 = self._find(self._range, last) if last else i0
        if i0 < self._next:
            raise CueError(f"cue {self._range[i0]['id']} is already spoken: cues must go in order")
        self._hold(i0)
        self._wait_until(self._t)
        c = Cue(self, self._range[i0:i1 + 1], self._t)
        for sub, off in zip(c.cues, c.offsets):
            self._speak(sub, c.start + off)
        yield c
        end = c.start + c.duration
        over = self.renderer.time - end
        if over > 1.01 / config.frame_rate:
            self._overruns.append((c.ids[0], over))
            logger.warning(f"OVERRUN {c.ids[0]}{'..' + c.ids[-1] if len(c.ids) > 1 else ''} "
                           f"by {over:.1f}s  ({c.text[:60]}...)")
            self._t = self.renderer.time
        else:
            self._wait_until(end)
            self._t = end
        self._next = i1 + 1

    def tear_down(self):
        if getattr(self, "_range", None) is not None:
            if self._next < len(self._range):
                logger.info(f"holding {len(self._range) - self._next} trailing sentence(s)")
            self._hold(len(self._range))
            self._wait_until(self._t)
            spoken = sum(c["duration"] for c in self._range)
            logger.info(f"{type(self).__name__}: narration {spoken:.1f}s, "
                        f"video {self.renderer.time:.1f}s, "
                        f"{len(self._overruns)} overrun(s)")
            CUE_LOG.mkdir(parents=True, exist_ok=True)
            (CUE_LOG / f"{type(self).__name__}.json").write_text(json.dumps({
                "scene": type(self).__name__, "duration": round(self.renderer.time, 3),
                "overruns": self._overruns, "cues": self._log}, indent=1, ensure_ascii=False))
        super().tear_down()


class NarratedScene(NarratedMixin, Scene):
    pass


class NarratedThreeDScene(NarratedMixin, ThreeDScene):
    pass
