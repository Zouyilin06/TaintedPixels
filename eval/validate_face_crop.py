from pathlib import Path
import csv
import cv2
import numpy as np
import torch

from PIL import Image
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    average_precision_score
)

from eval.detect import extract_video_frames, V2_DIR
from eval.npr_detector import load_model

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

root = Path("datasets/faceforensics")

real_dir = root / "original_sequences/youtube/c40/videos"
fake_dir = root / "manipulated_sequences/Deepfakes/c40/videos"

samples = (
    [(p, 0) for p in sorted(real_dir.glob("*.mp4"))]
    + [(p, 1) for p in sorted(fake_dir.glob("*.mp4"))]
)

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

assert not cascade.empty()

npr_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

npr = load_model(device)

processor = AutoImageProcessor.from_pretrained(
    V2_DIR, local_files_only=True
)

v2 = AutoModelForImageClassification.from_pretrained(
    V2_DIR, local_files_only=True
).to(device).eval()

def crop_face(image):
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(
        faces, key=lambda box: box[2] * box[3]
    )

    margin = int(max(w, h) * 0.2)

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)

    x2 = min(rgb.shape[1], x + w + margin)
    y2 = min(rgb.shape[0], y + h + margin)

    crop = rgb[y1:y2, x1:x2]

    return Image.fromarray(crop)

records = []

for i, (video, label) in enumerate(samples, 1):

    frames = extract_video_frames(video, 20)

    crops = [crop_face(frame) for frame in frames]
    crops = [crop for crop in crops if crop is not None]

    print(
        f"[{i}/{len(samples)}] {video.name} "
        f"faces={len(crops)}/{len(frames)}",
        flush=True
    )

    if not crops:
        print("SKIPPED: No faces detected")
        continue

    npr_scores = []

    with torch.inference_mode():

        for crop in crops:
            x = npr_transform(crop).unsqueeze(0)

            h, w = x.shape[-2:]
            x = x[:, :, :h-h%2, :w-w%2]

            score = torch.sigmoid(
                npr(x.to(device)).double()
            ).item()

            npr_scores.append(score)

        v2_scores = []

        for start in range(0, len(crops), 4):

            inputs = processor(
                images=crops[start:start+4],
                return_tensors="pt"
            )

            inputs = {
                k: v.to(device)
                for k, v in inputs.items()
            }

            logits = v2(**inputs).logits

            scores = torch.softmax(
                logits, dim=-1
            )[:, 1]

            v2_scores.extend(scores.cpu().tolist())

    for name, scores in [
        ("npr", npr_scores),
        ("deepfake-v2", v2_scores)
    ]:

        records.append({
            "video": video.name,
            "label": label,
            "detector": name,
            "mean_fake_score": float(np.mean(scores)),
            "fake_rate": float(
                np.mean(np.array(scores) >= 0.5)
            ),
            "frames_available": len(frames),
            "faces_detected": len(crops)
        })

        print(
            name,
            f"score={np.mean(scores):.8e}"
        )

out = Path("results/detector_audit")
out.mkdir(parents=True, exist_ok=True)

with (out / "face_crop_results.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=records[0].keys()
    )
    writer.writeheader()
    writer.writerows(records)

summary = []

for detector in ["npr", "deepfake-v2"]:

    rows = [
        r for r in records
        if r["detector"] == detector
    ]

    y = [r["label"] for r in rows]
    scores = [r["mean_fake_score"] for r in rows]
    pred = [int(s >= 0.5) for s in scores]

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    result = {
        "detector": detector,
        "videos": len(rows),
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, pred),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp)
    }

    summary.append(result)
    print(result)

with (out / "face_crop_summary.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=summary[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary)

print("FACE CROP VALIDATION COMPLETE")
