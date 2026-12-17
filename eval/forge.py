#!/usr/bin/env python3

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
MUSETALK_DIR = Path(os.environ.get("TP_MUSETALK_ROOT", str(PROJECT_DIR / "MuseTalk"))).expanduser().resolve()


def run_musetalk(video: Path, audio: Path, output: Path) -> None:
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")

    if not audio.is_file():
        raise FileNotFoundError(f"Audio not found: {audio}")

    if not (MUSETALK_DIR / "scripts" / "inference.py").is_file():
        raise FileNotFoundError(f"MuseTalk installation not found: {MUSETALK_DIR}")

    output.parent.mkdir(parents=True, exist_ok=True)

    result_name = f"forge_{output.stem}.mp4"
    (PROJECT_DIR / "results").mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="forge_", dir=PROJECT_DIR / "results"))

    config_path = work_dir / "inference.yaml"

    # OmegaConf accepts YAML; absolute paths avoid working-directory ambiguity.
    config_path.write_text(
        "task_0:\n"
        f"  video_path: {video.resolve().as_posix()!r}\n"
        f"  audio_path: {audio.resolve().as_posix()!r}\n"
        f"  result_name: {result_name!r}\n",
        encoding="utf-8",
    )

    command = [
        sys.executable,
        "-m", "scripts.inference",
        "--inference_config", str(config_path),
        "--result_dir", str(work_dir),
        "--unet_model_path", "./models/musetalkV15/unet.pth",
        "--unet_config", "./models/musetalkV15/musetalk.json",
        "--version", "v15",
        "--gpu_id", "0",
        "--batch_size", "1",
        "--use_float16",
    ]

    print("Running MuseTalk 1.5...")
    print(f"Input video: {video}")
    print(f"Input audio: {audio}")

    start = time.perf_counter()

    try:
        subprocess.run(command, cwd=MUSETALK_DIR, check=True)

        generated_video = work_dir / "v15" / result_name

        if not generated_video.is_file():
            raise RuntimeError(
                f"MuseTalk finished but output was not found: {generated_video}"
            )

        shutil.copy2(generated_video, output)

        elapsed = time.perf_counter() - start

        print("\nGeneration successful.")
        print(f"Output: {output}")
        print(f"Elapsed time: {elapsed:.2f} seconds")
        print(f"Output size: {output.stat().st_size / (1024 * 1024):.2f} MB")

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Deepfake generation wrapper")
    parser.add_argument("--tool", choices=["musetalk"], required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    if args.tool == "musetalk":
        run_musetalk(args.video, args.audio, args.out)


if __name__ == "__main__":
    main()
