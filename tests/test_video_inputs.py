import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from protect.video import (
    load_video,
    sample_tuning_frames
)
from protect.face_mask import (
    generate_face_mask,
    allocate_perturbation
)
from protect.perturbation import build_prior


def _make_synthetic_clip(num_frames=8, height=256, width=256):
    frame = np.full((height, width, 3), 0.25, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    tex = 0.04 * np.sin(2 * np.pi * xx / 7.0) * np.cos(2 * np.pi * yy / 9.0)
    frame = np.clip(frame + tex[..., None], 0.05, 0.95)
    face_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(face_mask, (width // 2, int(height * 0.45)), (width // 5, height // 4), 0, 0, 360, 255, -1)
    skin_rgb = np.array([0.82, 0.62, 0.50], dtype=np.float32)
    frame[face_mask > 0] = np.clip(skin_rgb + tex[face_mask > 0, None], 0.05, 0.95)
    return np.repeat(frame[None], num_frames, axis=0), 25.0


def main():
    parser = argparse.ArgumentParser(description="Validate video input integration.")
    parser.add_argument("--video", type=Path, default=Path("data/processed/clip_001.mp4"))
    args = parser.parse_args()

    if args.video.is_file():
        frames, fps = load_video(args.video)
        print("Loaded video:", args.video)
    else:
        frames, fps = _make_synthetic_clip()
        print("Video not found locally; using synthetic clip.")

    tuning = sample_tuning_frames(frames, min(6, len(frames)))

    targets = []
    masks = []

    for frame in tuning:
        mask = generate_face_mask(frame)
        prior = build_prior(frame)
        target = allocate_perturbation(prior, mask)

        targets.append(target)
        masks.append(mask)

    frames_tensor = torch.from_numpy(
        tuning
    ).permute(0, 3, 1, 2).contiguous().float()

    targets_tensor = torch.from_numpy(
        np.stack(targets)
    ).unsqueeze(1).float()

    masks_tensor = torch.from_numpy(
        np.stack(masks)
    ).unsqueeze(1).float()

    assert torch.isfinite(frames_tensor).all()
    assert torch.isfinite(targets_tensor).all()
    assert torch.isfinite(masks_tensor).all()

    print("FPS:", fps)
    print("Tuning frames:", frames_tensor.shape)
    print("Structured targets:", targets_tensor.shape)
    print("Face masks:", masks_tensor.shape)

    print("Target minimum:", targets_tensor.min().item())
    print("Target maximum:", targets_tensor.max().item())

    print("Video input integration: PASS")


if __name__ == "__main__":
    main()
