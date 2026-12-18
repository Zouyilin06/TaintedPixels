
from pathlib import Path
import csv

import numpy as np
import torch

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    average_precision_score,
)

from eval.detect import extract_video_frames
from eval.npr_detector import NPR_DIR, resnet50, PREPROCESS
from local_paths import WORK_ROOT


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("NPR NATIVE VALIDATION")
print("=" * 60)

print("Project:", PROJECT_DIR)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# 2. DATASET PATH
# =========================================================

root = (
    Path(WORK_ROOT)
    / "restored"
    / "taintedpixels"
    / "datasets"
    / "faceforensics"
)

real_dir = (
    root / "original_sequences"
    / "youtube" / "c40" / "videos"
)

fake_dir = (
    root / "manipulated_sequences"
    / "Deepfakes" / "c40" / "videos"
)

if not real_dir.is_dir():
    raise FileNotFoundError(
        f"Original video directory missing: {real_dir}"
    )

if not fake_dir.is_dir():
    raise FileNotFoundError(
        f"Manipulated video directory missing: {fake_dir}"
    )

real_videos = sorted(real_dir.glob("*.mp4"))
fake_videos = sorted(fake_dir.glob("*.mp4"))

print("\n========== DATASET INVENTORY ==========")

print("Original videos:", len(real_videos))
print("Manipulated videos:", len(fake_videos))

if len(real_videos) != 20:
    raise RuntimeError(
        f"Expected 20 original videos, got {len(real_videos)}"
    )

if len(fake_videos) != 20:
    raise RuntimeError(
        f"Expected 20 manipulated videos, got {len(fake_videos)}"
    )

samples = (
    [(video, 0) for video in real_videos]
    +
    [(video, 1) for video in fake_videos]
)


# =========================================================
# 3. PREPROCESSING
# =========================================================

# Reuse the exact preprocessing from npr_detector.py.
# Resize: 256 x 256
# Normalize: ImageNet mean and standard deviation.

preprocess = PREPROCESS


# =========================================================
# 4. CHECKPOINT CONFIGURATION
# =========================================================

checkpoints = [
    "NPR.pth",
    "model_epoch_last_3090.pth",
]

for checkpoint_name in checkpoints:

    checkpoint_path = NPR_DIR / checkpoint_name

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {checkpoint_path}"
        )


# =========================================================
# 5. OUTPUT DIRECTORY
# =========================================================

out = (
    PROJECT_DIR
    / "results"
    / "detector_audit"
)

out.mkdir(parents=True, exist_ok=True)

summary = []


# =========================================================
# 6. EVALUATION
# =========================================================

for checkpoint_name in checkpoints:

    print("\n" + "=" * 60)
    print("CHECKPOINT:", checkpoint_name)
    print("=" * 60)

    # -----------------------------------------------------
    # Load checkpoint
    # -----------------------------------------------------

    checkpoint = torch.load(
        NPR_DIR / checkpoint_name,
        map_location="cpu"
    )

    state = checkpoint.get("model", checkpoint)

    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }

    # -----------------------------------------------------
    # Initialize model
    # -----------------------------------------------------

    model = resnet50(num_classes=1)

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(device).eval()

    print("Checkpoint loaded successfully.")
    print("Using device:", device)

    records = []

    # -----------------------------------------------------
    # Evaluate all 40 videos
    # -----------------------------------------------------

    for i, (video, label) in enumerate(
        samples, 1
    ):

        frames = extract_video_frames(
            video,
            20
        )

        scores = []

        with torch.inference_mode():

            for frame in frames:

                x = preprocess(frame).unsqueeze(0)

                # Ensure even spatial dimensions
                h, w = x.shape[-2:]

                x = x[
                    :,
                    :,
                    :h - h % 2,
                    :w - w % 2
                ]

                logits = model(
                    x.to(device)
                ).flatten()

                score = torch.sigmoid(
                    logits
                ).item()

                scores.append(score)

        # -------------------------------------------------
        # Video-level results
        # -------------------------------------------------

        mean_score = float(
            np.mean(scores)
        )

        fake_rate = float(
            np.mean(
                np.array(scores) >= 0.5
            )
        )

        records.append({
            "video": video.name,
            "label": label,
            "mean_fake_score": mean_score,
            "fake_rate": fake_rate,
            "frames": len(scores),
        })

        print(
            f"[{i}/40] {video.name} "
            f"label={label} "
            f"score={mean_score:.8f}",
            flush=True
        )

    # =====================================================
    # 7. PERFORMANCE METRICS
    # =====================================================

    y = [
        record["label"]
        for record in records
    ]

    scores = [
        record["mean_fake_score"]
        for record in records
    ]

    predictions = [
        int(score >= 0.5)
        for score in scores
    ]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "checkpoint": checkpoint_name,

        "roc_auc": roc_auc_score(
            y, scores
        ),

        "average_precision": average_precision_score(
            y, scores
        ),

        "accuracy": accuracy_score(
            y, predictions
        ),

        "sensitivity": (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0
        ),

        "specificity": (
            tn / (tn + fp)
            if (tn + fp) > 0 else 0
        ),
    }

    summary.append(result)

    # =====================================================
    # 8. SAVE INDIVIDUAL CHECKPOINT RESULTS
    # =====================================================

    result_path = (
        out / f"{checkpoint_name}_native.csv"
    )

    with result_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nCHECKPOINT RESULT:")
    print(result)

    print("Saved:", result_path)

    # Release model memory

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =========================================================
# 9. SAVE COMBINED SUMMARY
# =========================================================

summary_path = (
    out / "npr_native_summary.csv"
)

with summary_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


# =========================================================
# 10. FINAL REPORT
# =========================================================

print("\n" + "=" * 60)
print("NPR VALIDATION COMPLETE")
print("=" * 60)

for result in summary:

    print("\nCheckpoint:", result["checkpoint"])

    for metric, value in result.items():

        if metric != "checkpoint":
            print(
                f"{metric}: {value:.6f}"
            )

print("\nOutput directory:")
print(out)

print("\nSummary file:")
print(summary_path)

print("\nAll evaluations completed successfully.")
