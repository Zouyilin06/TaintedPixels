import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from local_paths import WORK_ROOT


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_INPUT_ROOT = (
    Path(WORK_ROOT)
    / "restored"
    / "taintedpixels"
    / "datasets"
    / "processed"
    / "real_8s"
)

DEFAULT_PROTECTED_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "ffpp_experiment"
    / "gpu_protected"
)

DEFAULT_RESULT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "ffpp_experiment"
    / "evaluation_reproduced"
)

DEFAULT_IDS = ["253", "585", "599", "878"]


def prepare_lpips_tensor(frame, device):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    resized = cv2.resize(
        rgb,
        (256, 144),
        interpolation=cv2.INTER_AREA
    )

    tensor = torch.from_numpy(
        resized.transpose(2, 0, 1).copy()
    ).float().unsqueeze(0)

    return (tensor / 127.5 - 1.0).to(device)


def evaluate_video(
    original_path,
    protected_path,
    lpips_model,
    device
):

    if not original_path.is_file():
        raise FileNotFoundError(original_path)

    if not protected_path.is_file():
        raise FileNotFoundError(protected_path)

    original = cv2.VideoCapture(str(original_path))
    protected = cv2.VideoCapture(str(protected_path))

    psnr_values = []
    ssim_values = []
    lpips_values = []

    frame_count = 0
    start = time.perf_counter()

    try:

        if not original.isOpened():
            raise RuntimeError(
                f"Cannot open {original_path}"
            )

        if not protected.isOpened():
            raise RuntimeError(
                f"Cannot open {protected_path}"
            )

        fps_original = original.get(cv2.CAP_PROP_FPS)

        fps_protected = protected.get(cv2.CAP_PROP_FPS)

        if abs(fps_original - fps_protected) > 0.01:

            raise RuntimeError(
                "Original and protected FPS differ"
            )

        while True:

            ret1, frame1 = original.read()
            ret2, frame2 = protected.read()

            if not ret1 and not ret2:
                break

            if not ret1 or not ret2:

                raise RuntimeError(
                    "Frame count mismatch"
                )

            if frame1.shape != frame2.shape:

                raise RuntimeError(
                    "Resolution mismatch"
                )

            psnr = peak_signal_noise_ratio(
                frame1,
                frame2,
                data_range=255
            )

            ssim = structural_similarity(
                frame1,
                frame2,
                channel_axis=2,
                data_range=255
            )

            tensor1 = prepare_lpips_tensor(
                frame1,
                device
            )

            tensor2 = prepare_lpips_tensor(
                frame2,
                device
            )

            with torch.inference_mode():

                lpips_score = lpips_model(
                    tensor1,
                    tensor2
                ).item()

            psnr_values.append(float(psnr))
            ssim_values.append(float(ssim))
            lpips_values.append(float(lpips_score))

            frame_count += 1

            if frame_count % 60 == 0:

                print(
                    "Processed frames:",
                    frame_count
                )

    finally:

        original.release()
        protected.release()

    if frame_count == 0:

        raise RuntimeError(
            "No valid video frames evaluated"
        )

    elapsed = time.perf_counter() - start

    return {
        "video_id": original_path.stem,
        "frames": frame_count,
        "PSNR_dB": float(np.mean(psnr_values)),
        "SSIM": float(np.mean(ssim_values)),
        "LPIPS": float(np.mean(lpips_values)),
        "evaluation_seconds": round(elapsed, 2)
    }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate original and protected video quality"
    )

    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT
    )

    parser.add_argument(
        "--protected-root",
        type=Path,
        default=DEFAULT_PROTECTED_ROOT
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR
    )

    parser.add_argument(
        "--ids",
        nargs="+",
        default=DEFAULT_IDS
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda"
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable"
        )

    device = torch.device(args.device)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Loading LPIPS AlexNet...")

    lpips_model = lpips.LPIPS(
        net="alex"
    ).to(device).eval()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for video_id in args.ids:

        print("\n" + "=" * 50)
        print("EVALUATING:", video_id)
        print("=" * 50)

        original_path = (
            args.input_root
            / f"{video_id}.mp4"
        )

        protected_path = (
            args.protected_root
            / f"{video_id}_protected.mp4"
        )

        result = evaluate_video(
            original_path,
            protected_path,
            lpips_model,
            device
        )

        results.append(result)

        print(json.dumps(result, indent=4))

    csv_path = (
        args.output_dir
        / "visual_quality_metrics.csv"
    )

    json_path = (
        args.output_dir
        / "visual_quality_metrics.json"
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    json_results = [
        {
            key: (
                None
                if isinstance(value, float)
                and not np.isfinite(value)
                else value
            )
            for key, value in row.items()
        }
        for row in results
    ]

    with json_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            json_results,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n========== EVALUATION COMPLETE ==========")

    print("Saved:", csv_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
