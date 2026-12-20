"""Official-aligned FaceForensics++ Xception-c40 evaluation.

Key fixes over the legacy script:
  - Importable helpers (no top-level CUDA assertions or hard-coded execution).
  - Exact FaceForensics++ square ``1.3x`` bounding box crop (``get_ffpp_boundingbox``).
  - Prefers ``dlib.get_frontal_face_detector()`` to match ``all_c40.p`` training;
    falls back to OpenCV Haar with an explicit warning when ``dlib`` is unavailable.
  - Explicit BGR -> RGB conversion and PIL bilinear Resize((299, 299)) matching
    ``xception_default_data_transforms['test']``.
  - Reports both fixed threshold 0.5 and balanced Youden-J threshold to account
    for the 4:1 fake-biased ``all_c40.p`` training prior.
  - Supports running directly from a video manifest OR a verified ``.npz`` cache.
"""
import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def get_ffpp_boundingbox(x, y, w, h, width, height, scale=1.3, minsize=None):
    """Compute FaceForensics++-style enlarged square bounding box clamped to image bounds."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    x1 = float(x)
    y1 = float(y)
    x2 = float(x + w)
    y2 = float(y + h)

    size_bb = int(max(x2 - x1, y2 - y1) * scale)
    if minsize is not None and size_bb < minsize:
        size_bb = int(minsize)

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    # Match ondyari/FaceForensics detect_from_video.py clamping logic.
    x1_out = max(int(center_x - size_bb // 2), 0)
    y1_out = max(int(center_y - size_bb // 2), 0)
    size_bb = min(int(width - x1_out), size_bb)
    size_bb = min(int(height - y1_out), size_bb)
    size_bb = max(1, int(size_bb))

    return x1_out, y1_out, size_bb


def crop_face_xception(frame_bgr, box, scale=1.3, target_size=(299, 299)):
    """Crop an enlarged square face region from a BGR frame and return RGB uint8."""
    height, width = frame_bgr.shape[:2]
    x, y, w, h = box
    x1, y1, size_bb = get_ffpp_boundingbox(x, y, w, h, width, height, scale=scale)
    crop_bgr = frame_bgr[y1:y1 + size_bb, x1:x1 + size_bb]
    if crop_bgr.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_crop = Image.fromarray(crop_rgb).resize(target_size, resample=Image.BILINEAR)
    return np.asarray(pil_crop, dtype=np.uint8)


def _create_face_detector(prefer_dlib=True):
    if prefer_dlib:
        try:
            import dlib
            return "dlib", dlib.get_frontal_face_detector()
        except ImportError:
            warnings.warn(
                "dlib is unavailable; falling back to OpenCV/skin face detector. "
                "Xception-c40 was trained on dlib crops so accuracy/specificity may degrade.",
                RuntimeWarning,
                stacklevel=2,
            )

    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cascade.empty():
            return "haar", cascade

    from protect.face_mask import detect_face as resilient_detect_face
    warnings.warn(
        "OpenCV Haar CascadeClassifier is unavailable (e.g. OpenCV 5.x); "
        "using protect.face_mask.detect_face fallback.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "fallback", resilient_detect_face


def extract_xception_crops(video_path, num_frames=20, scale=1.3, prefer_dlib=True):
    """Extract aligned RGB 299x299 square face crops directly from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    backend, detector = _create_face_detector(prefer_dlib=prefer_dlib)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"No readable frames in: {video_path}")

    indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int)
    crops = []

    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if not ok:
                continue

            box = None
            if backend == "dlib":
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces = detector(rgb, 1)
                if faces:
                    best = max(faces, key=lambda r: max(0, r.right() - r.left()) * max(0, r.bottom() - r.top()))
                    box = (best.left(), best.top(), best.right() - best.left(), best.bottom() - best.top())
            elif backend == "haar":
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
                if len(faces):
                    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                    box = (int(x), int(y), int(w), int(h))
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                box = detector(rgb)

            if box is not None:
                crop = crop_face_xception(frame_bgr, box, scale=scale)
                if crop is not None:
                    crops.append(crop)
    finally:
        cap.release()

    return crops, backend, len(indices)


def compute_youden_threshold(labels, scores):
    """Return threshold maximizing balanced sensitivity + specificity - 1."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx]), float(j_scores[best_idx])


def _load_xception_model(official_dir, weights_path, device):
    import torch

    sys.path.insert(0, str(official_dir))
    from network.xception import Xception

    model = Xception(num_classes=2)
    if not hasattr(model, "last_linear"):
        model.last_linear = model.fc
        del model.fc

    state = {}
    with np.load(weights_path, allow_pickle=False) as weights:
        if len(weights.files) != 276:
            raise RuntimeError(f"Expected 276 tensors in Xception weights, got {len(weights.files)}")
        for key in weights.files:
            name = key.removeprefix("model.")
            value = weights[key]
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite weights in tensor {key}")
            state[name] = torch.from_numpy(value.copy())

    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _metrics_at_threshold(y, scores, threshold):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
        confusion_matrix,
    )

    preds = [int(s >= threshold) for s in scores]
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1": float(f1_score(y, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _score_images(model, images, device, batch_size=8):
    import torch

    frame_scores = []
    with torch.inference_mode():
        for offset in range(0, len(images), batch_size):
            batch = np.asarray(images[offset:offset + batch_size], dtype=np.uint8)
            x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device).float()
            x = x / 127.5 - 1.0
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits produced by Xception.")
            scores = torch.softmax(logits, dim=1)[:, 1]
            frame_scores.extend(scores.cpu().tolist())
    return float(np.mean(frame_scores))


def main():
    import torch

    work_default = Path(os.environ.get("TP_WORK", "."))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=work_default)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None,
                        help="CSV with columns video/filename,label for direct video evaluation.")
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-dlib", action="store_true",
                        help="Force OpenCV Haar fallback instead of dlib.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/detector_improvement/xception_c40"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = args.work_dir / "restored" / "taintedpixels"
    official = args.work_dir / "FaceForensics-official" / "classification"
    weights_path = base / "models" / "xception_c40" / "xception_c40_weights.npz"

    model = _load_xception_model(official, weights_path, device)
    results = []
    start = time.perf_counter()

    if args.manifest is not None:
        with args.manifest.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows, 1):
            name = row.get("video") or row.get("filename")
            label = int(row["label"])
            video_path = (args.video_root / name) if args.video_root else Path(name)
            crops, backend, sampled = extract_xception_crops(
                video_path, num_frames=args.frames, prefer_dlib=not args.no_dlib
            )
            if not crops:
                print(f"[{i}/{len(rows)}] {name} SKIPPED (no faces)")
                continue
            score = _score_images(model, crops, device, batch_size=args.batch_size)
            pred = int(score >= 0.5)
            results.append({
                "video": name,
                "label": label,
                "score": score,
                "prediction": pred,
                "correct": int(pred == label),
                "detected_faces": len(crops),
                "sampled_frames": sampled,
                "face_backend": backend,
            })
            print(f"[{i}/{len(rows)}] {name} | Label={label} | Score={score:.6f} | Pred={pred} ({backend})")
        detector_name = f"xception_c40_{results[0]['face_backend']}" if results else "xception_c40"
    else:
        cache = args.cache_dir or (base / "cache" / "xception_haar_c40")
        with (cache / "crop_summary.csv").open(encoding="utf-8") as f:
            manifest = list(csv.DictReader(f))
        warnings.warn(
            "Using pre-cached .npz face crops; verify BGR/RGB order and square dlib framing.",
            RuntimeWarning,
        )
        for i, row in enumerate(manifest, 1):
            with np.load(cache / row["cache"], allow_pickle=False) as data:
                images = data["images"]
                label = int(data["label"])
                video = str(data["video"])
            score = _score_images(model, images, device, batch_size=args.batch_size)
            pred = int(score >= 0.5)
            results.append({
                "video": video,
                "label": label,
                "score": score,
                "prediction": pred,
                "correct": int(pred == label),
                "detected_faces": len(images),
                "sampled_frames": int(row["sampled_frames"]),
                "face_backend": "cached",
            })
            print(f"[{i}/{len(manifest)}] {video} | Label={label} | Score={score:.6f} | Pred={pred}")
        detector_name = "xception_c40_cached"

    elapsed = time.perf_counter() - start
    y = [r["label"] for r in results]
    s = [r["score"] for r in results]
    fixed_metrics = _metrics_at_threshold(y, s, 0.5)
    youden_thr, youden_j = compute_youden_threshold(y, s)
    balanced_metrics = _metrics_at_threshold(y, s, youden_thr)

    summary = {
        "detector": detector_name,
        **fixed_metrics,
        "youden_threshold": youden_thr,
        "youden_j": youden_j,
        "youden_accuracy": balanced_metrics["accuracy"],
        "youden_specificity": balanced_metrics["specificity"],
        "youden_recall": balanced_metrics["recall"],
        "evaluation_seconds": round(elapsed, 2),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows_out in [
        ("xception_video_scores.csv", results),
        ("xception_summary.csv", [summary]),
    ]:
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

    print("\nSummary (threshold=0.5 & Youden-J diagnostic):", summary)


if __name__ == "__main__":
    main()
