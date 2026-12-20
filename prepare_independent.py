from local_paths import WORK_ROOT
from pathlib import Path
import argparse
import csv
import subprocess
import json

parser = argparse.ArgumentParser(description="Prepare independent RAVDESS validation set without letterboxing.")
parser.add_argument(
    "--pad-to-seconds",
    type=float,
    default=None,
    help="Optional frozen tail padding duration in seconds (disabled by default).",
)
args = parser.parse_args()

root = Path(str(WORK_ROOT / 'ravdess-independent'))

rows = list(csv.DictReader(
    (root / "manifest.csv").open()
))

assert len(rows) == 10
assert {int(r["actor_id"]) for r in rows} == {2,3,5,6,7}

# Center crop instead of black letterboxing so face crops match detector assumptions.
vf = (
    "scale=512:512:force_original_aspect_ratio=increase:force_divisible_by=2,"
    "crop=512:512,setsar=1,fps=25"
)
if args.pad_to_seconds is not None and args.pad_to_seconds > 0:
    vf += f",tpad=stop_mode=clone:stop_duration={args.pad_to_seconds}"

for row in rows:

    name = row["clip_id"]

    raw = root / "raw" / row["source_file"]
    video = root / "genuine" / f"{name}.mp4"
    audio = root / "audio" / f"{name}.wav"

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-y", "-i", str(raw),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", vf,
    ]
    if args.pad_to_seconds is not None and args.pad_to_seconds > 0:
        cmd += ["-af", "apad", "-t", str(args.pad_to_seconds)]
    cmd += [
        "-c:v", "libx264",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", "16000", "-ac", "1",
        "-movflags", "+faststart",
        str(video)
    ]
    subprocess.run(cmd, check=True)

    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-y", "-i", str(video),
        "-vn", "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio)
    ], check=True)

    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_streams", "-of", "json", str(video)
    ], text=True))

    v = next(s for s in info["streams"]
             if s["codec_type"] == "video")

    assert v["width"] == 512
    assert v["height"] == 512
    assert v["avg_frame_rate"] == "25/1"
    if args.pad_to_seconds is not None and abs(args.pad_to_seconds - 5.0) < 1e-6:
        assert int(v["nb_frames"]) == 125
    assert any(s["codec_type"] == "audio"
               for s in info["streams"])

    print("PREPARED:", name, "| Actor", row["actor_id"])

print("INDEPENDENT PREPROCESSING COMPLETE")
