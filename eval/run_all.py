
#!/usr/bin/env python3

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run_command(command, description):
    print(f"\n{'=' * 60}")
    print(description)
    print("=" * 60)

    result = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )

    print(result.stdout)
    return result.stdout


def parse_detection(output):
    confidence = re.search(
        r"Mean fake confidence:\s*([0-9.eE+-]+)", output
    )
    fake_rate = re.search(
        r"Fake rate:\s*([0-9.]+)%", output
    )

    if not confidence or not fake_rate:
        raise RuntimeError("Could not parse detector output")

    return {
        "mean_fake_confidence": float(confidence.group(1)),
        "fake_rate": float(fake_rate.group(1)),
    }


def parse_metrics(output):
    results = {}

    for key in ("psnr", "ssim", "v_lpips"):
        match = re.search(
            rf"{key}:\s*([^\s]+)", output
        )
        if not match:
            raise RuntimeError(f"Could not parse metric: {key}")
        results[key] = float(match.group(1))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run the TaintedPixels evaluation pipeline"
    )

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("results/batch"))

    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames must be positive")

    video = args.video.resolve()
    audio = args.audio.resolve()

    if not video.is_file():
        parser.error(f"Video not found: {video}")

    if not audio.is_file():
        parser.error(f"Audio not found: {audio}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    protected_dir = output_dir / "protected"
    forged_dir = output_dir / "forged"

    protected_dir.mkdir(exist_ok=True)
    forged_dir.mkdir(exist_ok=True)

    stem = video.stem

    protected_video = protected_dir / f"{stem}_protected.mp4"
    direct_fake = forged_dir / f"{stem}_direct_fake.mp4"
    protected_fake = forged_dir / f"{stem}_protected_fake.mp4"

    print("Input video:", video)
    print("Input audio:", audio)
    print("Output directory:", output_dir)
    print("Protection mode: IDENTITY STUB (NOT REAL PROTECTION)")

    # Temporary identity protection stub.
    # Replace this section with Person A's protection interface later.
    shutil.copy2(video, protected_video)

    print("\nIdentity protection stub completed.")
    print("Protected copy:", protected_video)

    # Compare original and protected video.
    metric_output = run_command(
        [
            PYTHON, "eval/metrics.py",
            "--original", str(video),
            "--compared", str(protected_video),
            "--frames", str(args.frames),
        ],
        "Original vs. protected quality metrics",
    )

    quality = parse_metrics(metric_output)

    # Forge directly from original.
    run_command(
        [
            PYTHON, "eval/forge.py",
            "--tool", "musetalk",
            "--video", str(video),
            "--audio", str(audio),
            "--out", str(direct_fake),
        ],
        "Generating fake from original video",
    )

    # Forge from protected video.
    run_command(
        [
            PYTHON, "eval/forge.py",
            "--tool", "musetalk",
            "--video", str(protected_video),
            "--audio", str(audio),
            "--out", str(protected_fake),
        ],
        "Generating fake from protected video",
    )

    row = {
        "source_video": str(video),
        "audio": str(audio),
        "protection_mode": "identity_stub",
        "frames": args.frames,
        "source_protected_psnr": quality["psnr"],
        "source_protected_ssim": quality["ssim"],
        "source_protected_v_lpips": quality["v_lpips"],
    }

    # Run both detectors on both generated videos.
    for detector in ("npr", "deepfake-v2"):
        for label, fake_video in (
            ("direct", direct_fake),
            ("protected", protected_fake),
        ):
            output = run_command(
                [
                    PYTHON, "eval/detect.py",
                    "--video", str(fake_video),
                    "--detector", detector,
                    "--frames", str(args.frames),
                ],
                f"{detector}: {label} forgery",
            )

            scores = parse_detection(output)

            row[f"{label}_{detector}_mean_fake_confidence"] = (
                scores["mean_fake_confidence"]
            )
            row[f"{label}_{detector}_fake_rate"] = (
                scores["fake_rate"]
            )

    csv_path = output_dir / "results.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print("\n" + "=" * 60)
    print("BATCH EVALUATION COMPLETED")
    print("=" * 60)
    print("CSV:", csv_path)
    print("Direct forgery:", direct_fake)
    print("Protected forgery:", protected_fake)
    print("NOTE: Protection was an identity stub, not real protection.")


if __name__ == "__main__":
    main()
