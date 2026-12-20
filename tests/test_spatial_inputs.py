import argparse
from pathlib import Path

import cv2
import numpy as np

from protect.video import load_video
from protect.face_mask import generate_face_mask
from protect.perturbation import build_prior


def _make_synthetic_portrait(height=256, width=256):
    """Build a synthetic skin-toned portrait frame with high-frequency texture."""
    frame = np.full((height, width, 3), 0.25, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    tex = 0.04 * np.sin(2 * np.pi * xx / 7.0) * np.cos(2 * np.pi * yy / 9.0)
    frame = np.clip(frame + tex[..., None], 0.05, 0.95)
    # Draw skin-toned oval face (RGB) in center so Haar/YCrCb detectors fire.
    face_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(face_mask, (width // 2, int(height * 0.45)), (width // 5, height // 4), 0, 0, 360, 255, -1)
    skin_rgb = np.array([0.82, 0.62, 0.50], dtype=np.float32)
    frame[face_mask > 0] = np.clip(skin_rgb + tex[face_mask > 0, None], 0.05, 0.95)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Validate spatial input generation.")
    parser.add_argument("--video", type=Path, default=Path("data/processed/clip_001.mp4"))
    args = parser.parse_args()

    if args.video.is_file():
        frames, fps = load_video(args.video)
        frame = frames[0]
        print("Loaded video:", args.video, "FPS:", fps)
    else:
        frame = _make_synthetic_portrait()
        print("Video not found locally; using synthetic portrait frame.")

    mask = generate_face_mask(frame)
    prior = build_prior(frame)

    assert mask.shape == frame.shape[:2]
    assert prior.shape == mask.shape

    assert np.isfinite(mask).all()
    assert np.isfinite(prior).all()

    assert mask.min() >= 0
    assert mask.max() <= 1
    assert mask.max() > 0

    print("Frame shape:", frame.shape)
    print("Face mask shape:", mask.shape)
    print("Prior shape:", prior.shape)
    print("Face mask range:", mask.min(), mask.max())
    print("Prior range:", prior.min(), prior.max())
    print("Spatial input checks passed.")


if __name__ == "__main__":
    main()
