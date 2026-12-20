#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
NPR_DIR = PROJECT_DIR / "third_party" / "NPR-DeepfakeDetection"

sys.path.insert(0, str(NPR_DIR))

from networks.resnet import resnet50


MODEL_PATH = NPR_DIR / "NPR.pth"

# Official NPR evaluation preprocessing
# Official NPR test configuration:
# no_resize=False, no_crop=True for ForenSynths,
# DiffusionForensics and UniversalFakeDetect.
PREPROCESS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Native-resolution preprocessing preserves 2x2 pixel neighbor correlations
# required by NPR's upsampling artifact detector.
NATIVE_PREPROCESS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def trim_even(tensor):
    """Trim trailing odd row/column so NPR's 2x2 interpolation matches dimensions."""
    h, w = tensor.shape[-2:]
    return tensor[..., :h - (h % 2), :w - (w % 2)]


def load_model(device):
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    state_dict = checkpoint["model"]

    # Remove DataParallel prefix for single-GPU inference.
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }

    model = resnet50(num_classes=1)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    return model


def extract_frames(video_path, num_frames, native_resolution=False):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video contains no readable frames: {video_path}")

    indices = np.linspace(
        0, total_frames - 1,
        min(num_frames, total_frames),
        dtype=int,
    )

    transform = NATIVE_PREPROCESS if native_resolution else PREPROCESS
    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = transform(Image.fromarray(frame))
            if native_resolution:
                tensor = trim_even(tensor)
            frames.append(tensor)

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames extracted from: {video_path}")

    return frames


def detect(video_path, model, device, num_frames=5, batch_size=8, native_resolution=False):
    frames = extract_frames(video_path, num_frames, native_resolution=native_resolution)
    scores = []
    logits_all = []

    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            batch = torch.stack(
                frames[start:start + batch_size]
            ).to(device)

            logits = model(batch).flatten()
            probabilities = torch.sigmoid(logits)

            logits_all.extend(logits.cpu().tolist())
            scores.extend(probabilities.cpu().tolist())

    fake_rate = sum(score >= 0.5 for score in scores) / len(scores)
    mean_confidence = sum(scores) / len(scores)
    mean_logit = sum(logits_all) / len(logits_all)

    return {
        "video": str(video_path),
        "frames_tested": len(scores),
        "native_resolution": native_resolution,
        "fake_rate": fake_rate,
        "mean_fake_confidence": mean_confidence,
        "mean_logit": mean_logit,
        "frame_logits": logits_all,
        "frame_scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(
        description="NPR video deepfake detector"
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use native-resolution preprocessing without Resize(256) (default: True).",
    )
    args = parser.parse_args()

    if args.frames <= 0 or args.batch_size <= 0:
        parser.error("--frames and --batch-size must be positive")

    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading NPR checkpoint: {MODEL_PATH}")
    print(f"Device: {device} | Native resolution: {args.native}")

    model = load_model(device)
    result = detect(
        args.video,
        model,
        device,
        num_frames=args.frames,
        batch_size=args.batch_size,
        native_resolution=args.native,
    )

    print("\nNPR Results")
    print(f"Video: {result['video']}")
    print(f"Frames tested: {result['frames_tested']}")
    print(f"Mean logit: {result['mean_logit']:.4f}")
    print(f"Mean fake confidence: {result['mean_fake_confidence']:.4f}")
    print(f"Fake rate: {result['fake_rate']:.2%}")
    print("Individual scores:", [
        round(score, 4) for score in result["frame_scores"]
    ])


if __name__ == "__main__":
    main()
