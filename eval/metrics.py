
#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


def extract_frames(video_path, num_frames):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        raise RuntimeError(f"No frames found: {video_path}")

    indices = np.linspace(
        0, total - 1, min(num_frames, total), dtype=int
    )

    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()

        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

    cap.release()

    if not frames:
        raise RuntimeError(f"Could not extract frames: {video_path}")

    return frames


def calculate_metrics(original_path, compared_path, num_frames=20):
    original_frames = extract_frames(original_path, num_frames)
    compared_frames = extract_frames(compared_path, num_frames)

    count = min(len(original_frames), len(compared_frames))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    lpips_model = lpips.LPIPS(net="alex").to(device).eval()

    psnr_values = []
    ssim_values = []
    lpips_values = []

    with torch.inference_mode():
        for index in range(count):
            original = original_frames[index]
            compared = compared_frames[index]

            if original.shape != compared.shape:
                compared = cv2.resize(
                    compared,
                    (original.shape[1], original.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )

            psnr = peak_signal_noise_ratio(
                original,
                compared,
                data_range=255,
            )

            ssim = structural_similarity(
                original,
                compared,
                channel_axis=2,
                data_range=255,
            )

            original_tensor = torch.from_numpy(
                original.astype(np.float32) / 127.5 - 1.0
            ).permute(2, 0, 1).unsqueeze(0).to(device)

            compared_tensor = torch.from_numpy(
                compared.astype(np.float32) / 127.5 - 1.0
            ).permute(2, 0, 1).unsqueeze(0).to(device)

            lpips_score = lpips_model(
                original_tensor,
                compared_tensor,
            ).item()

            psnr_values.append(float(psnr))
            ssim_values.append(float(ssim))
            lpips_values.append(float(lpips_score))

    return {
        "frames_compared": count,
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "v_lpips": float(np.mean(lpips_values)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Calculate video PSNR, SSIM and LPIPS"
    )

    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--compared", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)

    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames must be positive")

    if not args.original.is_file():
        parser.error(f"Original video not found: {args.original}")

    if not args.compared.is_file():
        parser.error(f"Compared video not found: {args.compared}")

    results = calculate_metrics(
        args.original,
        args.compared,
        args.frames,
    )

    print("\n===== Video Quality Metrics =====")
    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
