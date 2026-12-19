import os
import sys
import csv
import time
import numpy as np
import torch
from pathlib import Path
from collections import Counter

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

work = Path(os.environ["TP_WORK"])
base = work / "restored/taintedpixels"

official = work / "FaceForensics-official/classification"

sys.path.insert(0, str(official))

from network.xception import Xception

device = torch.device("cuda")

assert torch.cuda.is_available()

print("========== 1. INITIALIZE XCEPTION ==========")

print("GPU:", torch.cuda.get_device_name(0))

model = Xception(num_classes=2)

if not hasattr(model, "last_linear"):
    model.last_linear = model.fc
    del model.fc

weights_path = (
    base / "models/xception_c40/xception_c40_weights.npz"
)

print("\n========== 2. LOAD PRETRAINED WEIGHTS ==========")

state = {}

with np.load(weights_path, allow_pickle=False) as weights:

    assert len(weights.files) == 276

    for key in weights.files:

        name = key.removeprefix("model.")

        value = weights[key]

        assert np.isfinite(value).all()

        state[name] = torch.from_numpy(value.copy())

expected = model.state_dict()

missing = sorted(set(expected) - set(state))
unexpected = sorted(set(state) - set(expected))

mismatched = [
    (key, tuple(state[key].shape), tuple(expected[key].shape))
    for key in state
    if key in expected
    and state[key].shape != expected[key].shape
]

print("Recovered tensors:", len(state))
print("Expected tensors:", len(expected))
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)
print("Shape mismatches:", mismatched)

if missing or unexpected or mismatched:
    raise RuntimeError("Model compatibility requires review.")

model.load_state_dict(state, strict=True)

model = model.to(device)
model.eval()

print("STRICT WEIGHT LOADING: PASSED")

print("\n========== 3. LOAD FACE CROP CACHE ==========")

cache = base / "cache/xception_haar_c40"

with open(cache / "crop_summary.csv", encoding="utf-8") as f:
    manifest = list(csv.DictReader(f))

assert len(manifest) == 40
assert Counter(int(r["label"]) for r in manifest) == {0:20, 1:20}

assert len({r["video"] for r in manifest}) == 40

print("Videos:", len(manifest))
print("Expected face crops:", 772)

print("\n========== 4. XCEPTION INFERENCE ==========")

results = []

start = time.perf_counter()

for i, row in enumerate(manifest, 1):

    path = cache / row["cache"]

    with np.load(path, allow_pickle=False) as data:

        images = data["images"]
        label = int(data["label"])
        video = str(data["video"])

    assert label == int(row["label"])
    assert video == row["video"]
    assert images.dtype == np.uint8
    assert images.shape[1:] == (299, 299, 3)
    assert len(images) == int(row["detected_faces"])
    assert len(images) > 0

    frame_scores = []

    with torch.inference_mode():

        for offset in range(0, len(images), 8):

            batch = images[offset:offset+8]

            x = torch.from_numpy(batch).permute(
                0, 3, 1, 2
            ).to(device).float()

            x = x / 127.5 - 1.0

            logits = model(x)

            assert logits.shape == (len(batch), 2)
            assert torch.isfinite(logits).all()

            scores = torch.softmax(
                logits, dim=1
            )[:, 1]

            frame_scores.extend(
                scores.cpu().tolist()
            )

    score = float(np.mean(frame_scores))

    prediction = int(score >= 0.5)

    results.append({
        "video": video,
        "label": label,
        "score": score,
        "prediction": prediction,
        "correct": int(prediction == label),
        "detected_faces": len(images),
        "sampled_frames": int(row["sampled_frames"])
    })

    print(
        f"[{i}/40] {video} | "
        f"Label={label} | "
        f"Score={score:.6f} | "
        f"Prediction={prediction} | "
        f"{'CORRECT' if prediction == label else 'WRONG'}"
    )

assert sum(r["detected_faces"] for r in results) == 772

elapsed = time.perf_counter() - start

print("\n========== 5. XCEPTION FINAL METRICS ==========")

y = [r["label"] for r in results]
p = [r["prediction"] for r in results]
s = [r["score"] for r in results]

tn, fp, fn, tp = confusion_matrix(
    y, p, labels=[0, 1]
).ravel()

summary = {
    "detector": "xception_c40_haar",
    "accuracy": float(accuracy_score(y, p)),
    "precision": float(precision_score(y, p, zero_division=0)),
    "recall": float(recall_score(y, p, zero_division=0)),
    "specificity": float(tn / (tn + fp)),
    "f1": float(f1_score(y, p, zero_division=0)),
    "roc_auc": float(roc_auc_score(y, s)),
    "average_precision": float(average_precision_score(y, s)),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp)
}

metrics = [
    "accuracy", "precision", "recall", "specificity",
    "f1", "roc_auc", "average_precision"
]

for key in metrics:
    print(f"{key}: {summary[key]:.2%}")

print("\nConfusion matrix:")
print([[int(tn), int(fp)], [int(fn), int(tp)]])

print("Evaluation seconds:", round(elapsed, 2))

print("\n========== 6. SAVE RESULTS ==========")

out = Path("results/detector_improvement/xception_c40")
out.mkdir(parents=True, exist_ok=True)

def save_csv(path, rows):

    with path.open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

save_csv(out / "xception_video_scores.csv", results)
save_csv(out / "xception_summary.csv", [summary])

print("\n========== 7. FINAL DETECTOR COMPARISON ==========")

previous = Path(
    "results/detector_improvement/official_test/official_test_summary.csv"
)

with previous.open(encoding="utf-8-sig") as f:
    comparison = list(csv.DictReader(f))

comparison = [
    {key: row[key] for key in summary}
    for row in comparison
]

comparison.append(summary)

save_csv(out / "final_detector_comparison.csv", comparison)

for row in comparison:

    print(
        f"{row['detector']:<22} | "
        f"Accuracy: {float(row['accuracy']):.2%} | "
        f"Recall: {float(row['recall']):.2%} | "
        f"F1: {float(row['f1']):.2%} | "
        f"AUC: {float(row['roc_auc']):.2%}"
    )

print("\nSaved:", out.resolve())
print("\n========== BATCH 65 COMPLETE ==========")
