
#!/usr/bin/env python3

import argparse
import csv
import re
import json
import os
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--musetalk-python", default=os.environ.get("TP_MUSETALK_PYTHON", PYTHON))
    parser.add_argument("--output-dir", type=Path, default=Path("results/batch"))
    parser.add_argument("--skip-control", action="store_true",
                        help="Skip the re-encoding control arm (not recommended for paired comparisons).")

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
    control_video = protected_dir / f"{stem}_encoding_control.mp4"
    direct_fake = forged_dir / f"{stem}_direct_fake.mp4"
    control_fake = forged_dir / f"{stem}_control_fake.mp4"
    protected_fake = forged_dir / f"{stem}_protected_fake.mp4"

    print("Input video:", video)
    print("Input audio:", audio)
    print("Output directory:", output_dir)
    config = args.config.resolve()
    if not config.is_file():
        parser.error(f"Config not found: {config}")
    if (output_dir / "results.csv").exists():
        parser.error("Choose a new output directory to preserve earlier results")
    print("Protection mode: experimental pipeline")
    run_command([PYTHON, "-m", "protect.run", "--input", str(video),
                 "--output", str(protected_video), "--config", str(config)],
                "Running protection pipeline")
    report = json.loads(protected_video.with_suffix(".json").read_text(encoding="utf-8"))
    if report.get("protection_applied") is not True or not protected_video.is_file():
        raise RuntimeError("Protection output was not verified by the pipeline")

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
            args.musetalk_python, "eval/forge.py",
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
            args.musetalk_python, "eval/forge.py",
            "--tool", "musetalk",
            "--video", str(protected_video),
            "--audio", str(audio),
            "--out", str(protected_fake),
        ],
        "Generating fake from protected video",
    )

    if not args.skip_control:
        import yaml
        from protect.video import load_video, save_video

        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        video_cfg = cfg.get("video", {})
        src_frames, src_fps = load_video(video)
        save_video(
            src_frames,
            control_video,
            src_fps,
            source_path=video,
            crf=video_cfg.get("crf", 16),
            pix_fmt=video_cfg.get("pix_fmt", "yuv420p"),
        )
        run_command(
            [
                args.musetalk_python, "eval/forge.py",
                "--tool", "musetalk",
                "--video", str(control_video),
                "--audio", str(audio),
                "--out", str(control_fake),
            ],
            "Generating fake from re-encoding control video",
        )

    artifact_cmd = [
        PYTHON, "-m", "eval.artifact_metrics",
        "--source", str(video),
        "--protected", str(protected_video),
        "--direct-fake", str(direct_fake),
        "--protected-fake", str(protected_fake),
    ]
    artifact_json = output_dir / "artifact_metrics.json"
    artifact_cmd += ["--output-json", str(artifact_json)]
    if not args.skip_control:
        artifact_cmd += ["--control-fake", str(control_fake)]
    run_command(artifact_cmd, "Computing asymmetric artifact amplification metrics")
    artifacts = json.loads(artifact_json.read_text(encoding="utf-8"))

    row = {
        "source_video": str(video),
        "audio": str(audio),
        "protection_mode": "experimental_reproduction",
        "protection_effectiveness_verified": False,
        "config": str(config),
        "frames": args.frames,
        "source_protected_psnr": quality["psnr"],
        "source_protected_ssim": quality["ssim"],
        "source_protected_v_lpips": quality["v_lpips"],
        "stripe_amplification_ratio": artifacts["stripe_amplification_ratio"],
        "chroma_amplification_ratio": artifacts["chroma_amplification_ratio"],
        "mse_amplification_ratio": artifacts["mse_amplification_ratio"],
        "flicker_delta": artifacts["flicker_delta"],
    }
    if not args.skip_control:
        row["net_stripe_over_control"] = artifacts["net_stripe_over_control"]
        row["net_chroma_over_control"] = artifacts["net_chroma_over_control"]
        row["net_mse_over_control"] = artifacts["net_mse_over_control"]

    # Run both detectors on direct, control (if enabled), and protected generated videos.
    fake_arms = [("direct", direct_fake), ("protected", protected_fake)]
    if not args.skip_control:
        fake_arms.insert(1, ("control", control_fake))

    for detector in ("npr", "deepfake-v2"):
        for label, fake_video in fake_arms:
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
    print("NOTE: Protection was applied; effectiveness must be assessed from the results.")


if __name__ == "__main__":
    main()
