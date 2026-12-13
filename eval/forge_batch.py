import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "datasets/processed/real_8s"
OUTPUT_DIR = ROOT / "results/forged"
LOG_DIR = ROOT / "logs"

AUDIO = ROOT / "MuseTalk/data/audio/yongen.wav"
FORGE_SCRIPT = ROOT / "eval/forge.py"
CSV_LOG = LOG_DIR / "forge_batch.csv"

# Reuse the already completed MuseTalk test.
EXISTING_OUTPUTS = {
    "585": ROOT / "results/forged/ffpp_585_test.mp4"
}


def validate_video(path):
    if not path.is_file() or path.stat().st_size == 0:
        return False, "Output missing or empty"

    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        return False, "ffprobe validation failed"

    try:
        data = json.loads(result.stdout)
        stream_types = {
            stream["codec_type"] for stream in data.get("streams", [])
        }
        duration = float(data["format"]["duration"])

        if "video" not in stream_types:
            return False, "No video stream"

        if "audio" not in stream_types:
            return False, "No audio stream"

        if not 7.8 <= duration <= 8.2:
            return False, f"Unexpected duration: {duration:.2f}s"

        return True, f"{duration:.2f}s, audio/video verified"

    except (KeyError, ValueError, TypeError):
        return False, "Could not parse output metadata"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not AUDIO.is_file():
        sys.exit(f"Audio not found: {AUDIO}")

    if not FORGE_SCRIPT.is_file():
        sys.exit(f"Forge script not found: {FORGE_SCRIPT}")

    videos = sorted(INPUT_DIR.glob("*.mp4"))

    if not videos:
        sys.exit(f"No input videos found in {INPUT_DIR}")

    if args.limit > 0:
        videos = videos[:args.limit]

    print(f"Input videos: {len(videos)}")
    print(f"Audio: {AUDIO}")
    print(f"Output directory: {OUTPUT_DIR}")

    if args.dry_run:
        for video in videos:
            existing = EXISTING_OUTPUTS.get(video.stem)
            output = existing or OUTPUT_DIR / f"ffpp_{video.stem}.mp4"
            print(f"{video.name} -> {output.name}")
        print("\nDry run complete. No GPU inference was started.")
        return

    fields = [
        "video", "output", "status",
        "elapsed_seconds", "output_bytes",
        "validation", "timestamp", "error"
    ]

    existing_rows = []
    if CSV_LOG.exists():
        with CSV_LOG.open(newline="") as f:
            existing_rows = list(csv.DictReader(f))

    completed = {}

    for row in existing_rows:
        if row.get("status") == "SUCCESS":
            completed[row["video"]] = row

    with CSV_LOG.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing_rows)

    for index, video in enumerate(videos, 1):
        output = EXISTING_OUTPUTS.get(video.stem)
        output = output or OUTPUT_DIR / f"ffpp_{video.stem}.mp4"

        if video.name in completed:
            valid, message = validate_video(output)
            if valid:
                print(f"[{index}/{len(videos)}] SKIP {video.name}: already valid")
                continue

        valid, message = validate_video(output)
        if valid:
            print(f"[{index}/{len(videos)}] SKIP {video.name}: {message}")
            continue

        print(f"\n[{index}/{len(videos)}] GENERATING {video.name}")
        start = time.time()
        status = "FAILED"
        error = ""

        try:
            subprocess.run(
                [
                    sys.executable,
                    str(FORGE_SCRIPT),
                    "--tool", "musetalk",
                    "--video", str(video),
                    "--audio", str(AUDIO),
                    "--out", str(output),
                ],
                cwd=ROOT,
                check=True,
            )

            valid, message = validate_video(output)

            if not valid:
                raise RuntimeError(message)

            status = "SUCCESS"
            print(f"Validated: {message}")

        except Exception as exc:
            error = str(exc)
            message = "Generation or validation failed"
            print(f"FAILED: {error}")

        elapsed = round(time.time() - start, 2)
        size = output.stat().st_size if output.exists() else 0

        row = {
            "video": video.name,
            "output": str(output.relative_to(ROOT)),
            "status": status,
            "elapsed_seconds": elapsed,
            "output_bytes": size,
            "validation": message,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "error": error,
        }

        with CSV_LOG.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writerow(row)

        print(f"Status: {status} | Time: {elapsed:.2f}s")

    print("\nBatch generation finished.")
    print(f"Log: {CSV_LOG}")


if __name__ == "__main__":
    main()
