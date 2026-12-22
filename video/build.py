"""Render the scenes in order and join them into one video, with a subtitle file.

  python build.py                 # all scenes, low quality
  python build.py --beat 9 -q h   # one beat, 1080p
  python build.py --no-render     # just re-join what is already rendered
  python build.py --no-upload     # skip the Google Drive copy

Output: out/narration_video.mp4 and out/narration_video.srt (with --beat: narration_video_b09.mp4 etc.; -q m/h/k add _medium/_high/_4k) (same name, so players load it; from the scenes' actual cue times).

Audio: manim's own (lossy) scene audio is dropped. The narration is laid out once from the
lossless clips in audio/, at the start times each scene logged (media/cue_log), then encoded
a single time as AAC at AUDIO_BITRATE.
Both are then copied to Google Drive with rclone (UPLOAD_DEST), if that remote is configured.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CUE_LOG = HERE / "media" / "cue_log"
MANIM = [sys.executable, "-m", "manim"]
QUALITY_DIR = {"l": "480p15", "m": "720p30", "h": "1080p60", "k": "2160p60"}
UPLOAD_DEST = "gdrive:gc-tutorial-video"     # rclone remote:folder
AUDIO_DIR = HERE / "audio"
SR = 48000
AUDIO_BITRATE = "192k"

# (beat, module in scenes/, scene class), in playing order. Add beats as they are written.
SCENES = [
    (1, "b01_cold_open", "ObserversDisagree"),
    (1, "b01_cold_open", "CausalRegions"),
    (2, "b02_question", "TheQuestion"),
    (3, "b03_test", "RandomTrials"),
    (4, "b04_clue", "CauchySchwarzFlip"),
    (5, "b05_experiment", "SignExperiment"),
    (5, "b05_experiment", "PlaneColouring"),
    (6, "b06_identity", "GapCircle"),
    (6, "b06_identity", "GapHyperbola"),
    (6, "b06_identity", "LeanCheck"),
    (7, "b07_sign_flip", "ProofChain"),
    (8, "b08_but_wait", "PlaneReduction"),
    (8, "b08_but_wait", "TimeSpaceSplit"),
    (8, "b08_but_wait", "LeanReduction"),
    (9, "b09_reason", "LightCone2D"),
    (9, "b09_reason", "SwapIsMirror"),
    (9, "b09_reason", "MirrorMotion2D"),
    (9, "b09_reason", "CoshNoRightAngle"),
    (9, "b09_reason", "Mirror3D"),
    (9, "b09_reason", "ReasonSummary"),
    (10, "b10_your_turn", "RecipeObserver"),
    (10, "b10_your_turn", "LooseEnds"),
    (10, "b10_your_turn", "NullQuestion"),
]


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def has_audio(f):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(f)],
                         capture_output=True, text=True, check=True)
    return bool(out.stdout.strip())


def duration(f):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(f)], capture_output=True, text=True, check=True)
    return float(out.stdout)


def write_narration(placements, total, path):
    """Lay each lossless clip at its start time on one 48 kHz track; write 16-bit WAV."""
    import wave
    import numpy as np
    track = np.zeros(int(round(total * SR)) + SR, dtype=np.float32)
    for t, wav in placements:
        with wave.open(str(wav)) as w:
            assert w.getframerate() == SR and w.getnchannels() == 1, f"{wav}: expected 48 kHz mono"
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        i = int(round(t * SR))
        track[i:i + len(x)] += x[: len(track) - i]
    track = track[: int(round(total * SR))]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(track, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"narration: {len(placements)} clips, peak {np.abs(track).max():.2f} -> {path.name}")


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--quality", default="l", choices=QUALITY_DIR)
    ap.add_argument("--beat", type=int, action="append", help="only these beats (repeatable)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-upload", action="store_true", help="don't copy the result to Google Drive")
    ap.add_argument("--tag", default="", help="extra name suffix for a variant, e.g. --tag tempo")
    args = ap.parse_args()

    scenes = [s for s in SCENES if not args.beat or s[0] in args.beat]
    OUT.mkdir(exist_ok=True)
    parts_dir = OUT / "parts"
    parts_dir.mkdir(exist_ok=True)

    parts, srt, placements, t0 = [], [], [], 0.0
    for i, (beat, mod, cls) in enumerate(scenes):
        src = HERE / "scenes" / f"{mod}.py"
        if not args.no_render:
            run(MANIM + [f"-q{args.quality}", "-v", "WARNING", "--progress_bar", "none", str(src), cls], cwd=HERE)
        clip = HERE / "media" / "videos" / mod / QUALITY_DIR[args.quality] / f"{cls}.mp4"
        # video only: the narration is muxed once, losslessly assembled, at the end
        part = parts_dir / f"{i:02d}_{cls}.mp4"
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(clip), "-map", "0:v", "-c:v", "copy", str(part)])
        parts.append(part)

        log = CUE_LOG / f"{cls}.json"
        if log.exists():
            for c in json.loads(log.read_text(encoding="utf-8"))["cues"]:
                srt.append((t0 + c["start"], t0 + c["end"], f"[{c['id']}] {c['text']}"))
                wav = c.get("audio") or (AUDIO_DIR / f"{c['id']}.wav")
                if Path(wav).exists():
                    placements.append((t0 + c["start"], Path(wav)))
        t0 += duration(part)

    lst = OUT / "parts.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    # a partial build gets its own name, so it never overwrites the full cut
    suffix = "".join(f"_b{b:02d}" for b in sorted(set(args.beat or [])))
    # ...and so does each quality above the default preview (-q h -> narration_video_high.mp4)
    suffix += {"m": "_medium", "h": "_high", "k": "_4k"}.get(args.quality, "")
    suffix += f"_{args.tag}" if args.tag else ""
    video = OUT / f"narration_video{suffix}.mp4"
    silent = OUT / "video_only.mp4"
    run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(silent)])
    narration = OUT / f"narration{suffix}.wav"
    write_narration(placements, duration(silent), narration)
    run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(silent), "-i", str(narration),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", AUDIO_BITRATE,
         "-ar", str(SR), "-ac", "2", "-movflags", "+faststart", str(video)])
    silent.unlink()
    video.with_suffix(".srt").write_text("".join(
        f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n" for n, (a, b, text) in enumerate(srt, 1)),
        encoding="utf-8")
    print(f"\n{video}  {duration(video):.1f}s  ({len(parts)} scenes, {len(srt)} cues in {video.with_suffix('.srt').name})")
    if not args.no_upload:
        upload([video, video.with_suffix(".srt")])


def upload(files):
    """Copy files to UPLOAD_DEST. A missing remote or failed upload never fails the build."""
    remote = UPLOAD_DEST.split(":")[0] + ":"
    try:
        remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        print("upload skipped: rclone not installed")
        return
    if remote not in remotes:
        print(f"upload skipped: no rclone remote {remote!r} (set it up with: rclone config)")
        return
    for f in files:
        r = subprocess.run(["rclone", "copyto", str(f), f"{UPLOAD_DEST}/{f.name}"])
        print(f"{'uploaded' if r.returncode == 0 else 'UPLOAD FAILED'}: {f.name} -> {UPLOAD_DEST}/")


if __name__ == "__main__":
    main()
