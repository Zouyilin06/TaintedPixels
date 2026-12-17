from local_paths import WORK_ROOT
from pathlib import Path
import csv
import subprocess
import json

root = Path(str(WORK_ROOT / 'ravdess-independent'))

rows = list(csv.DictReader(
    (root / "manifest.csv").open()
))

assert len(rows) == 10
assert {int(r["actor_id"]) for r in rows} == {2,3,5,6,7}

vf = (
    "scale=512:512:force_original_aspect_ratio=decrease,"
    "pad=512:512:(ow-iw)/2:(oh-ih)/2,"
    "setsar=1,fps=25,"
    "tpad=stop_mode=clone:stop_duration=5"
)

for row in rows:

    name = row["clip_id"]

    raw = root / "raw" / row["source_file"]
    video = root / "genuine" / f"{name}.mp4"
    audio = root / "audio" / f"{name}.wav"

    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-y", "-i", str(raw),
        "-map", "0:v:0", "-map", "0:a:0",
        "-vf", vf,
        "-af", "apad",
        "-t", "5",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", "16000", "-ac", "1",
        "-movflags", "+faststart",
        str(video)
    ], check=True)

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
    assert int(v["nb_frames"]) == 125
    assert any(s["codec_type"] == "audio"
               for s in info["streams"])

    print("PREPARED:", name, "| Actor", row["actor_id"])

print("INDEPENDENT PREPROCESSING COMPLETE")
