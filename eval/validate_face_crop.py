"""Validate NPR (native resolution) and DeepFake V2 on face crops."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from local_paths import WORK_ROOT


def _detect_face_box_rgb(rgb, cascade=None):
    """Detect largest face box using Haar when available, else skin fallback."""
    if cascade is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )
        if len(faces) == 0:
            return None
        return tuple(int(v) for v in max(faces, key=lambda box: box[2] * box[3]))

    from protect.face_mask import detect_face
    return detect_face(rgb)


def crop_face(image, cascade=None):
    """Crop the largest face with a 20% margin and return a PIL RGB Image."""
    rgb = np.array(image)
    box = _detect_face_box_rgb(rgb, cascade=cascade)
    if box is None:
        return None
    x, y, w, h = box
    margin = int(max(w, h) * 0.2)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(rgb.shape[1], x + w + margin)
    y2 = min(rgb.shape[0], y + h + margin)
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return Image.fromarray(crop)


def main():
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        roc_auc_score,
    )
    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification,
    )
    from eval.detect import V2_DIR, extract_video_frames
    from eval.npr_detector import NATIVE_PREPROCESS, load_model, trim_even

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(WORK_ROOT) / "restored" / "taintedpixels" / "datasets" / "faceforensics",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/detector_audit"))
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_dir = args.dataset_root / "original_sequences/youtube/c40/videos"
    fake_dir = args.dataset_root / "manipulated_sequences/Deepfakes/c40/videos"

    samples = (
        [(p, 0) for p in sorted(real_dir.glob("*.mp4"))]
        + [(p, 1) for p in sorted(fake_dir.glob("*.mp4"))]
    )
    if not samples:
        raise FileNotFoundError(f"No .mp4 videos found under {args.dataset_root}")

    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cand = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cand.empty():
            cascade = cand

    npr = load_model(device)
    processor = AutoImageProcessor.from_pretrained(V2_DIR, local_files_only=True)
    v2 = AutoModelForImageClassification.from_pretrained(
        V2_DIR, local_files_only=True
    ).to(device).eval()

    records = []
    for i, (video, label) in enumerate(samples, 1):
        frames = extract_video_frames(video, args.frames)
        crops = [crop_face(frame, cascade=cascade) for frame in frames]
        crops = [crop for crop in crops if crop is not None]

        print(f"[{i}/{len(samples)}] {video.name} faces={len(crops)}/{len(frames)}", flush=True)
        if not crops:
            print("SKIPPED: No faces detected")
            continue

        npr_scores = []
        with torch.inference_mode():
            for crop in crops:
                x = trim_even(NATIVE_PREPROCESS(crop).unsqueeze(0))
                score = torch.sigmoid(npr(x.to(device)).double()).item()
                npr_scores.append(score)

            v2_scores = []
            for start in range(0, len(crops), 4):
                inputs = processor(images=crops[start:start + 4], return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = v2(**inputs).logits
                scores = torch.softmax(logits, dim=-1)[:, 1]
                v2_scores.extend(scores.cpu().tolist())

        for name, scores in [("npr", npr_scores), ("deepfake-v2", v2_scores)]:
            records.append({
                "video": video.name,
                "label": label,
                "detector": name,
                "mean_fake_score": float(np.mean(scores)),
                "fake_rate": float(np.mean(np.array(scores) >= 0.5)),
                "frames_available": len(frames),
                "faces_detected": len(crops),
            })
            print(name, f"score={np.mean(scores):.8e}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "face_crop_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = []
    for detector in ["npr", "deepfake-v2"]:
        rows = [r for r in records if r["detector"] == detector]
        y = [r["label"] for r in rows]
        scores = [r["mean_fake_score"] for r in rows]
        pred = [int(s >= 0.5) for s in scores]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        result = {
            "detector": detector,
            "videos": len(rows),
            "roc_auc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores)),
            "accuracy": float(accuracy_score(y, pred)),
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        }
        summary.append(result)
        print(result)

    with (args.output_dir / "face_crop_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("FACE CROP VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
