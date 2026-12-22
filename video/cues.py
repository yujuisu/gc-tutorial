"""NARRATION.md -> cues.json: one cue per spoken sentence, with a duration.

Durations come from, in order of priority:
  1. timing_overrides.json  "cues": {"b09.s03": {"duration": 4.2}}
  2. audio/<cue id>.wav     measured with ffprobe (your recording)
  3. an estimate            words / WORDS_PER_SEC
then are scaled by the global "pace" and followed by a pause: "pause_after" per cue, else
the recorded pause (audio/alignment.json) clamped to "sentence_pause" / "paragraph_pause",
else the sentence / paragraph default ("default_pause": [0.35, 0.9]). With recorded audio keep "pace" at 1.0 and use
"speech_tempo" (applied to the audio itself by align_audio.py --tempo-only).

Run:  python video/cues.py      (prints the per-beat runtime table)
"""

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NARRATION = HERE.parent / "NARRATION.md"
AUDIO_DIR = HERE / "audio"
OVERRIDES = HERE / "timing_overrides.json"
CUES_JSON = HERE / "cues.json"

WORDS_PER_SEC = 2.5          # 150 wpm, audiobook pace
SENTENCE_PAUSE = 0.35        # seconds after a sentence
PARAGRAPH_PAUSE = 0.9        # seconds after the last sentence of a paragraph

_BEAT_RE = re.compile(r"^##\s+(\d+)\.\s+(.*)$")
_NOTE_RE = re.compile(r"\[(SHOW|TRY IT):.*?\]", re.S)
_SENT_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"'(])")


def _clean(text):
    text = _NOTE_RE.sub("", text)
    text = text.replace("*", "")
    return " ".join(text.split())


def parse_narration(path=NARRATION):
    """Return [{beat, title, paragraphs: [[sentence, ...], ...]}]."""
    beats, cur = [], None
    para_lines = []

    def flush_para():
        if cur is not None and para_lines:
            text = _clean(" ".join(para_lines))
            if text:
                cur["paragraphs"].append([s.strip() for s in _SENT_RE.split(text) if s.strip()])
        para_lines.clear()

    raw = path.read_text(encoding="utf-8")
    raw = _NOTE_RE.sub("", raw)  # notes can span lines
    for line in raw.splitlines():
        m = _BEAT_RE.match(line)
        if m:
            flush_para()
            cur = {"beat": int(m.group(1)), "title": m.group(2).strip(), "paragraphs": []}
            beats.append(cur)
            continue
        if line.startswith("## ") or line.strip() == "---":
            flush_para()
            if cur is not None and line.startswith("## "):
                cur = None  # e.g. the appendix: not spoken
            continue
        if cur is None:
            continue
        if line.strip():
            para_lines.append(line.strip())
        else:
            flush_para()
    flush_para()
    return beats


def audio_duration(cue_id):
    for ext in (".wav", ".mp3", ".m4a", ".flac"):
        f = AUDIO_DIR / f"{cue_id}{ext}"
        if f.exists():
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nw=1:nk=1", str(f)],
                capture_output=True, text=True, check=True)
            return float(out.stdout.strip()), str(f)
    return None, None


def natural_gaps():
    """Pause the speaker left after each cue, from audio/alignment.json (align_audio.py)."""
    f = AUDIO_DIR / "alignment.json"
    if not f.exists():
        return {}
    rep = json.loads(f.read_text(encoding="utf-8"))
    return {c["id"]: c["gap_after"] for b in rep.values() for c in b["cues"] if c.get("gap_after") is not None}


def load_overrides():
    if OVERRIDES.exists():
        return json.loads(OVERRIDES.read_text(encoding="utf-8") or "{}")
    return {}


def build_cues(path=NARRATION):
    ov = load_overrides()
    pace = float(ov.get("pace", 1.0))
    per_cue = ov.get("cues", {})
    gaps = natural_gaps()
    tempo = float(ov.get("speech_tempo", 1.0))
    tf = AUDIO_DIR / "tempo.json"           # per-cue factors written by align_audio.py
    tempos = {k: v["tempo"] for k, v in json.loads(tf.read_text()).items()} if tf.exists() else {}
    d_sent, d_para = ov.get("default_pause", [SENTENCE_PAUSE, PARAGRAPH_PAUSE])  # no recorded gap
    s_lo, s_hi = ov.get("sentence_pause", [0.3, 0.6])
    p_lo, p_hi = ov.get("paragraph_pause", [0.6, 0.95])
    cues = []
    for b in parse_narration(path):
        n = 0
        for para in b["paragraphs"]:
            for j, sent in enumerate(para):
                n += 1
                cid = f"b{b['beat']:02d}.s{n:02d}"
                words = len(sent.split())
                dur, audio = audio_duration(cid)
                source = "audio" if audio else "estimate"
                if dur is None:
                    dur = words / WORDS_PER_SEC
                o = per_cue.get(cid, {})
                if "duration" in o:
                    dur, source = float(o["duration"]), "override"
                last = j == len(para) - 1
                if cid in gaps and audio:   # the recorded pause, sped up with the speech, then clamped
                    lo, hi = (p_lo, p_hi) if last else (s_lo, s_hi)
                    default = min(max(gaps[cid] / tempos.get(cid, tempo), lo), hi)
                else:
                    default = d_para if last else d_sent
                pause = o.get("pause_after", default)
                cues.append({
                    "id": cid, "beat": b["beat"], "beat_title": b["title"],
                    "text": sent, "words": words,
                    "speech": round(dur * pace, 3),
                    "pause_after": round(float(pause) * pace, 3),
                    "audio": audio, "source": source,
                })
    for c in cues:
        c["duration"] = round(c["speech"] + c["pause_after"], 3)
    return cues


def load_cues():
    """Always rebuilt from the current files, so edits apply on the next render."""
    cues = build_cues()
    CUES_JSON.write_text(json.dumps(cues, indent=1, ensure_ascii=False), encoding="utf-8")
    return cues


def _fmt(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main():
    cues = load_cues()
    total = 0.0
    print(f"{'beat':<26}{'cues':>5}{'words':>7}{'time':>9}{'start':>9}")
    beats = {}
    for c in cues:
        beats.setdefault((c["beat"], c["beat_title"]), []).append(c)
    for (b, title), cs in beats.items():
        d = sum(c["duration"] for c in cs)
        print(f"{b:>2}. {title[:22]:<22}{len(cs):>5}{sum(c['words'] for c in cs):>7}"
              f"{_fmt(d):>9}{_fmt(total):>9}")
        total += d
    n_audio = sum(c["source"] == "audio" for c in cues)
    print(f"total {_fmt(total)}  ({len(cues)} cues, {n_audio} from audio)  -> {CUES_JSON}")
    if "-v" in sys.argv:
        for c in cues:
            print(f"{c['id']}  {c['duration']:5.1f}s  {c['text']}")


if __name__ == "__main__":
    main()
