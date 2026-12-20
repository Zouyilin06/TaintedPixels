
#!/usr/bin/env python3

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NPR_DIR = ROOT / "third_party" / "NPR-DeepfakeDetection"
sys.path.insert(0, str(ROOT))
from local_paths import WORK_ROOT
V2_DIR = Path(os.environ.get("TP_V2_MODEL", str(WORK_ROOT / "restored/taintedpixels/models/deepfake_detector_v2")))
if not V2_DIR.is_dir() and "TP_V2_MODEL" not in os.environ:
    V2_DIR = ROOT / "models" / "deepfake_detector_v2"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NPR_DIR))

from eval.npr_detector import load_model as load_npr_model
from eval.npr_detector import PREPROCESS, NATIVE_PREPROCESS, trim_even


def extract_video_frames(video_path, num_frames):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError("Video contains no frames")

    indices = np.linspace(0, total - 1, min(num_frames, total), dtype=int)
    frames = []

    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))

    cap.release()

    if not frames:
        raise RuntimeError("Could not extract video frames")

    return frames


def run_npr(frames, device, batch_size, native_resolution=True):
    model = load_npr_model(device)
    transform = NATIVE_PREPROCESS if native_resolution else PREPROCESS
    tensors = [
        trim_even(transform(frame)) if native_resolution else transform(frame)
        for frame in frames
    ]
    scores = []
    logits_all = []

    with torch.inference_mode():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start:start + batch_size]).to(device)
            logits = model(batch).flatten()
            probabilities = torch.sigmoid(logits)
            logits_all.extend(logits.cpu().tolist())
            scores.extend(probabilities.cpu().tolist())

    return scores, logits_all


def run_deepfake_v2(frames, device, batch_size):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(
        V2_DIR, local_files_only=True
    )
    model = AutoModelForImageClassification.from_pretrained(
        V2_DIR, local_files_only=True
    ).to(device).eval()

    labels = model.config.id2label
    if str(labels.get(1, labels.get("1"))).lower() != "deepfake":
        raise RuntimeError(f"Unexpected class mapping: {labels}")
    print("Model labels:", labels)
    scores = []

    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            batch_frames = frames[start:start + batch_size]
            inputs = processor(images=batch_frames, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}

            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)
            fake_scores = probabilities[:, 1]
            scores.extend(fake_scores.cpu().tolist())

    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Unified video deepfake detector"
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--detector",
        choices=["npr", "deepfake-v2"],
        required=True
    )
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use native-resolution NPR preprocessing without Resize(256) (default: True).",
    )

    args = parser.parse_args()

    if args.frames <= 0 or args.batch_size <= 0:
        parser.error("Frames and batch size must be positive")

    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Detector:", args.detector)
    print("Video:", args.video)
    print("Device:", device)

    frames = extract_video_frames(args.video, args.frames)
    print("Frames extracted:", len(frames))

    logits_all = None
    if args.detector == "npr":
        scores, logits_all = run_npr(frames, device, args.batch_size, native_resolution=args.native)
    else:
        scores = run_deepfake_v2(frames, device, args.batch_size)

    fake_rate = sum(score >= 0.5 for score in scores) / len(scores)
    mean_confidence = sum(scores) / len(scores)

    print("\n===== Detection Results =====")
    print("Detector:", args.detector)
    print("Frames tested:", len(scores))
    if logits_all is not None:
        print(f"Mean logit: {sum(logits_all) / len(logits_all):.6f}")
    print(f"Mean fake confidence: {mean_confidence:.16g}")
    print(f"Fake rate: {fake_rate:.2%}")
    print("Individual scores:", [round(score, 6) for score in scores])


if __name__ == "__main__":
    main()

