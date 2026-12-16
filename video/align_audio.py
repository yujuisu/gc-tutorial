"""Split each beat recording into one clip per cue, aligned to NARRATION.md.

Input:   audio/"<N>. <Title>.m4a"   (one recording per beat; any ffmpeg-readable format)
Output:  audio/raw/bNN.sMM.wav      (speech only, as recorded)
         audio/bNN.sMM.wav          (the same, time-stretched by timing_overrides.json; cues.py adds the pause)
         audio/alignment.json       (per-cue times, words per minute, natural gaps, match quality)

Steps per beat:
  1. ffmpeg: decode, loudness-normalise to -16 LUFS (spoken-word standard), 48 kHz mono.
  2. faster-whisper: word-level timestamps.
  3. align recognised words to the script's words (difflib), so each cue gets a start and end.
  4. snap each cut to the nearest real silence (RMS envelope), add short fades.

Run:  python video/align_audio.py            (all beats)
      python video/align_audio.py 6 9        (some beats)
      python video/align_audio.py --tempo-only   (re-apply speech_tempo / per-cue tempo; no re-transcribing)
"""

import difflib
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from cues import AUDIO_DIR, parse_narration

SR = 48000
LUFS = -16
MODEL = "small.en"
PAD_BEFORE, PAD_AFTER = 0.05, 0.10      # seconds of air kept around speech
SILENCE_RUN = 0.12                      # this much quiet ends / starts a speech run
FADE = 0.012
REPORT = AUDIO_DIR / "alignment.json"
RAW_DIR = AUDIO_DIR / "raw"                 # untouched clips; audio/bNN.sMM.wav are made from these
OVERRIDES = AUDIO_DIR.parent / "timing_overrides.json"


_NUM = dict(enumerate("zero one two three four five six seven eight nine ten eleven twelve".split()))


def norm_token(w):
    t = re.sub(r"[^a-z0-9]", "", w.lower().replace("’", "'"))
    return _NUM.get(int(t), t) if t.isdigit() and int(t) in _NUM else t


def find_recordings():
    out = {}
    for f in AUDIO_DIR.iterdir():
        m = re.match(r"^(\d+)\.\s", f.name)
        if m and f.suffix.lower() in (".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac"):
            out[int(m.group(1))] = f
    return out


def decode(src):
    """Two-pass loudnorm to -16 LUFS, returned as float32 mono at SR."""
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(src), "-af",
         f"loudnorm=I={LUFS}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True).stderr
    st = json.loads(probe[probe.rindex("{"):probe.rindex("}") + 1])
    af = (f"loudnorm=I={LUFS}:TP=-1.5:LRA=11:measured_I={st['input_i']}:measured_TP={st['input_tp']}"
          f":measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}"
          f":offset={st['target_offset']}:linear=true")
    raw = subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-i", str(src), "-af", af,
         "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


_model = None


def transcribe(audio):
    global _model
    from faster_whisper import WhisperModel
    if _model is None:
        try:
            _model = WhisperModel(MODEL, device="cuda", compute_type="float16")
            list(_model.transcribe(np.zeros(16000, np.float32))[0])
        except Exception as e:                      # no usable CUDA libs: CPU is fine, just slower
            print(f"  (GPU unavailable: {type(e).__name__}; using CPU)")
            _model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    a16 = audio[::3]                                # 48k -> 16k (already band-limited speech)
    # no initial_prompt: feeding it the script made whisper "hear" script text that wasn't spoken
    segs, _ = _model.transcribe(a16, language="en", word_timestamps=True, vad_filter=False)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in s.words]


def envelope(audio, hop=0.01):
    n = int(SR * hop)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = np.percentile(db, 10)
    return db > floor + 12, db, hop                 # speech flag, level, frame length


def quiet_runs(speech, hop, lo, hi, min_len=0.02):
    """Quiet stretches (start, end) in seconds inside [lo, hi]."""
    lo_i, hi_i = max(0, int(lo / hop)), min(int(hi / hop), len(speech))
    runs, i = [], lo_i
    while i < hi_i:
        if not speech[i]:
            j = i
            while j < hi_i and not speech[j]:
                j += 1
            if (j - i) * hop >= min_len:
                runs.append((i * hop, j * hop))
            i = j
        else:
            i += 1
    return runs


def boundary(speech, db, hop, t_end, t_start, slack=0.25):
    """Where one sentence stops and the next starts, near whisper's (t_end, t_start).

    Returns (speech end, speech start): the longest pause in the window, or, when the
    two were spoken without one, the quietest frame (both values then equal)."""
    for pad in (slack, 3 * slack):                  # whisper is sometimes off by more than slack
        lo, hi = min(t_end, t_start) - pad, max(t_end, t_start) + pad
        runs = quiet_runs(speech, hop, lo, hi)
        if runs:
            return max(runs, key=lambda r: r[1] - r[0])
    i0, i1 = max(0, int(lo / hop)), min(int(hi / hop), len(db) - 1)
    m = (i0 + int(np.argmin(db[i0:i1 + 1]))) * hop
    return m, m


def edge(speech, hop, t, step, limit=0.5):
    """Outer edge of the recording's speech near t: step = -1 finds the first word's onset."""
    i, n = int(t / hop), len(speech)
    near = [j for j in range(max(0, i - int(limit / hop)), min(n, i + int(limit / hop))) if speech[j]]
    if not near:
        return t
    j = near[0] if step < 0 else near[-1]
    while 0 < j < n - 1 and speech[j + step]:
        j += step
    return j * hop if step < 0 else (j + 1) * hop


def align_beat(beat, src):
    sents = [s for para in beat["paragraphs"] for s in para]
    last_in_para = [j == len(p) - 1 for p in beat["paragraphs"] for j in range(len(p))]
    script = [(norm_token(w), k) for k, s in enumerate(sents) for w in s.split() if norm_token(w)]
    audio = decode(src)
    words = [(norm_token(w), a, b) for w, a, b in transcribe(audio) if norm_token(w)]

    sm = difflib.SequenceMatcher(None, [t for t, _ in script], [t for t, _, _ in words], autojunk=False)
    owner = [None] * len(words)          # script token index each heard word belongs to
    matched = set()
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == "equal":
            for d in range(b2 - b1):
                owner[b1 + d] = a1 + d
                matched.add(a1 + d)
        elif tag == "replace":           # reworded: spread the heard words over the script span
            for j in range(b1, b2):
                owner[j] = a1 + (j - b1) * (a2 - a1) // (b2 - b1)
        elif tag == "insert":            # extra words: they belong to the sentence before
            for j in range(b1, b2):
                owner[j] = max(a1 - 1, 0)

    cues = []
    for k, s in enumerate(sents):
        idx = [i for i, (_, kk) in enumerate(script) if kk == k]
        mine = [words[j] for j in range(len(words)) if owner[j] is not None and script[owner[j]][1] == k]
        cues.append({"id": f"b{beat['beat']:02d}.s{k + 1:02d}", "text": s, "words": len(s.split()),
                     "matched": sum(i in matched for i in idx) / max(1, len(idx)),
                     "heard": " ".join(w for w, _, _ in mine),
                     "w_start": min(a for _, a, _ in mine) if mine else None,
                     "w_end": max(b for _, _, b in mine) if mine else None,
                     "paragraph_end": last_in_para[k]})
    # units: a cue whisper heard nothing of is grouped with its neighbours of the same text
    # (e.g. "Negative." three times), else with the cue before it; a unit is split on its pauses
    units = []
    for k, c in enumerate(cues):
        same = k and cues[k - 1]["text"] == c["text"]
        lonely = c["w_start"] is None or (units and cues[units[-1][-1]]["w_start"] is None and same)
        if units and (lonely or (same and any(cues[i]["w_start"] is None for i in units[-1]))):
            units[-1].append(k)
        else:
            units.append([k])
    if cues[units[0][0]]["w_start"] is None and len(units) > 1:
        units[1:2] = [units[0] + units[1]]
        units.pop(0)
    span = [(min(cues[i]["w_start"] for i in u if cues[i]["w_start"] is not None),
             max(cues[i]["w_end"] for i in u if cues[i]["w_end"] is not None)) for u in units]

    speech, db, hop = envelope(audio)
    total = len(audio) / SR
    s_on, s_off = [None] * len(units), [None] * len(units)
    cut_on, cut_off = [None] * len(units), [None] * len(units)
    s_on[0] = edge(speech, hop, span[0][0], -1)
    cut_on[0] = max(0.0, s_on[0] - PAD_BEFORE)
    s_off[-1] = edge(speech, hop, span[-1][1], +1)
    cut_off[-1] = min(total, s_off[-1] + PAD_AFTER)
    for u in range(len(units) - 1):
        a, b = boundary(speech, db, hop, span[u][1], span[u + 1][0])
        s_off[u], s_on[u + 1] = a, b
        mid = (a + b) / 2
        cut_off[u], cut_on[u + 1] = min(a + PAD_AFTER, mid), max(b - PAD_BEFORE, mid)

    for u, members in enumerate(units):
        # split a multi-cue unit at its len-1 longest internal pauses
        inner = sorted(quiet_runs(speech, hop, s_on[u], s_off[u]), key=lambda r: r[1] - r[0])
        cuts = sorted(inner[-(len(members) - 1):]) if len(members) > 1 else []
        if len(cuts) < len(members) - 1:            # not enough pauses: split evenly
            step = (s_off[u] - s_on[u]) / len(members)
            cuts = [(s_on[u] + step * (i + 1),) * 2 for i in range(len(members) - 1)]
        ons = [s_on[u]] + [r[1] for r in cuts]
        offs = [r[0] for r in cuts] + [s_off[u]]
        for j, k in enumerate(members):
            c = cues[k]
            c["w_start"], c["w_end"] = ons[j], offs[j]      # measured speech, used for wpm and gaps
            c["start"] = cut_on[u] if j == 0 else max(ons[j] - PAD_BEFORE, (offs[j - 1] + ons[j]) / 2)
            c["end"] = cut_off[u] if j == len(members) - 1 else min(offs[j] + PAD_AFTER, (offs[j] + ons[j + 1]) / 2)
    for k, c in enumerate(cues):
        c["speech"] = round(c["end"] - c["start"], 3)
        c["wpm"] = round(60 * c["words"] / max(0.3, c["w_end"] - c["w_start"]), 1)
        c["gap_after"] = round(cues[k + 1]["w_start"] - c["w_end"], 3) if k + 1 < len(cues) else None
        clip = audio[int(c["start"] * SR): int(c["end"] * SR)].copy()
        nf = int(FADE * SR)
        if len(clip) > 2 * nf:
            ramp = np.linspace(0, 1, nf, dtype=np.float32)
            clip[:nf] *= ramp
            clip[-nf:] *= ramp[::-1]
        RAW_DIR.mkdir(exist_ok=True)
        with wave.open(str(RAW_DIR / f"{c['id']}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes())
        for key in ("start", "end", "w_start", "w_end", "matched"):
            c[key] = round(c[key], 3)
    heard = " ".join(t for t, _, _ in words)
    return cues, heard


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def shorten_pauses(x, longer_than, keep, xfade=0.02):
    """Cut silences inside a clip that last longer than `longer_than` down to `keep` seconds.

    The cut is made in the middle of the silence with a short crossfade, so the breath
    or room tone on both sides stays."""
    speech, _, hop = envelope(x) if len(x) > SR * 0.3 else (None, None, 0.01)
    if speech is None or not speech.any():
        return x, 0.0
    first, last = np.argmax(speech), len(speech) - 1 - np.argmax(speech[::-1])
    runs = quiet_runs(speech, hop, (first + 1) * hop, last * hop, min_len=longer_than)
    out, pos, removed, nf = [], 0, 0.0, int(xfade * SR)
    for r0, r1 in runs:
        cut = (r1 - r0) - keep
        mid = (r0 + r1) / 2
        c0, c1 = int((mid - cut / 2) * SR), int((mid + cut / 2) * SR)
        seg = x[pos:c0].copy()
        tail = x[c1:c1 + nf]
        if len(seg) >= nf and len(tail) == nf:
            ramp = np.linspace(0, 1, nf, dtype=np.float32)
            seg[-nf:] = seg[-nf:] * ramp[::-1] + tail * ramp
            c1 += nf
        out.append(seg)
        pos = c1
        removed += cut
    out.append(x[pos:])
    return np.concatenate(out), removed


def apply_tempo(ids=None):
    """audio/raw/<id>.wav -> audio/<id>.wav: shorten hesitations, then even out the speed.

    timing_overrides.json
      "inner_pause": [0.45, 0.35]   pauses inside a sentence longer than 0.45 s become 0.35 s
      "auto_tempo": {"target_wpm": 150, "keep": 0.4, "range": [0.92, 1.3], "min_words": 5,
                     "styles": {"conceptual": 165, "derivation": 145}, "beat_style": {"1": "conceptual"}}
          each sentence's speed moves toward its beat's style target (else target_wpm), keeping
          `keep` of its deviation from the beat's median; "cues": {"b09.s54": {"style": "conceptual"}}
          (keep 1 = one uniform factor for all, keep 0 = every sentence at exactly target_wpm);
          sentences shorter than min_words get the overall factor
      "speech_tempo": 1.0           extra factor on top, for everything
      "cues": {"b05.s21": {"tempo": 1.1}}   extra factor for one sentence
    "stretch_engine": "atempo" (default, WSOLA) or "rubberband"; pitch is kept either way.
    Peaks are limited at -1 dBFS. Applied factors -> audio/tempo.json."""
    ov = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    base = float(ov.get("speech_tempo", 1.0))
    per = ov.get("cues", {})
    p_long, p_keep = ov.get("inner_pause", [0.45, 0.35])
    engine = ov.get("stretch_engine", "atempo")        # "atempo" or "rubberband"
    auto = ov.get("auto_tempo")
    words = {c["id"]: c["words"] for b in (json.loads(REPORT.read_text()).values() if REPORT.exists() else [])
             for c in b["cues"]}

    clips = {}
    for raw in sorted(RAW_DIR.glob("b*.wav")):
        x, removed = shorten_pauses(read_wav(raw), p_long, p_keep)
        speech = max(0.3, len(x) / SR - PAD_BEFORE - PAD_AFTER)
        clips[raw.stem] = (x, removed, 60 * words.get(raw.stem, 0) / speech)

    tempos = {}
    if auto:
        keep = float(auto.get("keep", 0.4))
        lo, hi = auto.get("range", [0.92, 1.3])
        nmin = int(auto.get("min_words", 5))
        styles = auto.get("styles", {})                 # {"conceptual": 165, ...}
        beat_style = auto.get("beat_style", {})         # {"1": "conceptual", ...}

        def target_of(cid):
            st = per.get(cid, {}).get("style") or beat_style.get(str(int(cid[1:3])))
            return float(styles.get(st, auto.get("target_wpm", 150)))

        groups = {}                                     # each beat's own median speed
        for cid, (_, _, w) in clips.items():
            if words.get(cid, 0) >= nmin:
                groups.setdefault(cid[:3], []).append(w)
        med = {g: float(np.median(v)) for g, v in groups.items()}
        for cid, (_, _, w) in clips.items():
            m = med.get(cid[:3], w)
            want = target_of(cid) * ((w / m) ** keep if words.get(cid, 0) >= nmin else 1.0)
            ref = w if words.get(cid, 0) >= nmin else m  # short clips: the beat's overall factor
            tempos[cid] = min(max(want / ref, lo), hi)
    for cid in clips:
        tempos[cid] = tempos.get(cid, 1.0) * base * float(per.get(cid, {}).get("tempo", 1.0))

    tmp = RAW_DIR / "_tmp"
    tmp.mkdir(exist_ok=True)
    jobs = []
    for cid, (x, _, _) in clips.items():
        if ids is not None and cid not in ids:
            continue
        write_wav(tmp / f"{cid}.wav", x)
        t = tempos[cid]
        # "atempo" (WSOLA) keeps the level and suits a single voice; "rubberband" here is the old
        # 1.8 engine, whose phase vocoder loses 2-3 dB on speech (phase smearing).
        # The limiter catches peaks the stretch pushes above -1 dBFS (level=0: no auto gain).
        stretch = (f"atempo={t:.4f}" if engine == "atempo" else
                   f"rubberband=tempo={t:.4f}:pitchq=quality:formant=preserved")
        chain = ([stretch] if abs(t - 1) > 1e-3 else []) + ["alimiter=limit=0.891:attack=2:release=50:level=0"]
        af = ["-af", ",".join(chain)]
        jobs.append(subprocess.Popen(["ffmpeg", "-y", "-hide_banner", "-v", "error", "-i", str(tmp / f"{cid}.wav"),
                                      *af, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le",
                                      str(AUDIO_DIR / f"{cid}.wav")]))
        if len(jobs) >= 8:
            jobs.pop(0).wait()
    for j in jobs:
        j.wait()
    (AUDIO_DIR / "tempo.json").write_text(json.dumps(
        {cid: {"tempo": round(tempos[cid], 4), "wpm_in": round(w, 1), "wpm_out": round(w * tempos[cid], 1),
               "pause_removed": round(r, 3)} for cid, (_, r, w) in clips.items()}, indent=1))
    t = np.array(list(tempos.values()))
    print(f"tempo per clip: min {t.min():.3f}  median {np.median(t):.3f}  max {t.max():.3f}; "
          f"hesitation removed {sum(r for _, r, _ in clips.values()):.1f}s")


def main():
    if "--tempo-only" in sys.argv:
        apply_tempo()
        return
    want = {int(a) for a in sys.argv[1:]}
    recs = find_recordings()
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    for beat in parse_narration():
        b = beat["beat"]
        if (want and b not in want) or b not in recs:
            continue
        print(f"beat {b}: {recs[b].name}")
        cues, heard = align_beat(beat, recs[b])
        report[str(b)] = {"source": recs[b].name, "cues": cues, "heard": heard}
        for c in cues:
            flag = "  <-- check" if c["matched"] < 0.8 else ""
            print(f"  {c['id']}  {c['speech']:5.2f}s  {c['wpm']:5.0f} wpm  match {c['matched']:.0%}{flag}")
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("->", REPORT)
    apply_tempo({c["id"] for b in report.values() for c in b["cues"]} if want else None)


if __name__ == "__main__":
    main()
