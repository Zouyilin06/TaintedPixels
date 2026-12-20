
import csv
import gc
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.detect import extract_video_frames
from eval.npr_detector import NATIVE_PREPROCESS, trim_even, load_model as load_npr_model

INPUT_DIR = ROOT / "datasets/faceforensics/manipulated_sequences/Deepfakes/c40/videos"
OUTPUT_CSV = ROOT / "results/ffpp_fake_detection.csv"
V2_DIR = ROOT / "models/deepfake_detector_v2"

NUM_FRAMES = 20
BATCH_SIZE = 8


def calculate_metrics(scores):
    fake_rate = sum(s >= 0.5 for s in scores) / len(scores)
    mean_confidence = sum(scores) / len(scores)
    return fake_rate, mean_confidence


def detect_npr(model, video, device):
    frames = extract_video_frames(video, NUM_FRAMES)
    tensors = [trim_even(NATIVE_PREPROCESS(frame)) for frame in frames]
    scores = []
    logits_all = []

    with torch.inference_mode():
        for start in range(0, len(tensors), BATCH_SIZE):
            batch = torch.stack(
                tensors[start:start + BATCH_SIZE]
            ).to(device)

            logits = model(batch).flatten()
            logits_all.extend(logits.cpu().tolist())
            scores.extend(torch.sigmoid(logits).cpu().tolist())

    return scores, logits_all


def detect_v2(model, processor, video, device):
    frames = extract_video_frames(video, NUM_FRAMES)
    scores = []

    with torch.inference_mode():
        for start in range(0, len(frames), BATCH_SIZE):
            batch_frames = frames[start:start + BATCH_SIZE]
            inputs = processor(images=batch_frames, return_tensors="pt")
            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)
            scores.extend(probabilities[:, 1].cpu().tolist())

    return scores


def main():
    videos = sorted(INPUT_DIR.glob("*.mp4"))
    if not videos:
        sys.exit(f"No generated videos found in {INPUT_DIR}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Videos: {len(videos)}")
    print(f"Device: {device}")
    print(f"Frames per video: {NUM_FRAMES}")

    results = []

    # Load NPR once
    print("\nLoading NPR detector...")
    npr_model = load_npr_model(device)
    npr_model.eval()

    for index, video in enumerate(videos, 1):
        print(f"\n[NPR {index}/{len(videos)}] {video.name}")

        scores, logits_all = detect_npr(npr_model, video, device)
        fake_rate, mean_confidence = calculate_metrics(scores)
        mean_logit = sum(logits_all) / len(logits_all)

        results.append({
            "video": video.name,
            "detector": "npr",
            "frames": len(scores),
            "fake_rate": fake_rate,
            "mean_fake_confidence": mean_confidence,
            "mean_logit": mean_logit,
        })

        print(f"Fake rate: {fake_rate:.2%}")
        print(f"Mean logit: {mean_logit:.4f} | Mean fake confidence: {mean_confidence:.6f}")

    del npr_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load DeepFake Detector V2 once
    print("\nLoading DeepFake Detector V2...")
    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification,
    )

    processor = AutoImageProcessor.from_pretrained(
        V2_DIR, local_files_only=True
    )
    v2_model = AutoModelForImageClassification.from_pretrained(
        V2_DIR, local_files_only=True
    ).to(device).eval()

    labels = v2_model.config.id2label
    if str(labels.get(1, labels.get("1"))).lower() != "deepfake":
        raise RuntimeError(f"Unexpected class mapping: {labels}")
    print("Model labels:", labels)

    for index, video in enumerate(videos, 1):
        print(f"\n[V2 {index}/{len(videos)}] {video.name}")

        scores = detect_v2(v2_model, processor, video, device)
        fake_rate, mean_confidence = calculate_metrics(scores)

        results.append({
            "video": video.name,
            "detector": "deepfake-v2",
            "frames": len(scores),
            "fake_rate": fake_rate,
            "mean_fake_confidence": mean_confidence,
        })

        print(f"Fake rate: {fake_rate:.2%}")
        print(f"Mean fake confidence: {mean_confidence:.6f}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "video",
        "detector",
        "frames",
        "fake_rate",
        "mean_fake_confidence",
        "mean_logit",
    ]

    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n===== BATCH EVALUATION COMPLETE =====")
    print("Videos:", len(videos))
    print("Evaluations:", len(results))
    print("CSV:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
