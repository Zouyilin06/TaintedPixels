from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from data import AVLip
from models import build_model
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

source = Path("tp_pilot/processed")
target = Path("tp_pilot_facecrop/processed")

face_detector = None
if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
    cand = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )
    if not cand.empty():
        face_detector = cand

fallback_detect_face = None
if face_detector is None:
    from protect.face_mask import detect_face as fallback_detect_face

boxes = {}

# Estimate a fixed crop from each genuine source video.

for path in sorted((source / "0_real").glob("*.png")):

    clip = "_".join(path.stem.split("_")[:2])

    image = cv2.imread(str(path))

    frame = image[500:, :500]

    if face_detector is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )
        if len(faces):
            x, y, w, h = max(
                faces,
                key=lambda f: f[2] * f[3]
            )
            boxes.setdefault(clip, []).append(
                [x+w/2, y+h/2, max(w,h)]
            )
    elif fallback_detect_face is not None:
        box = fallback_detect_face(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if box is not None:
            x, y, w, h = box
            boxes.setdefault(clip, []).append(
                [x+w/2, y+h/2, max(w,h)]
            )

regions = {}

for clip, values in boxes.items():

    cx, cy, size = np.median(values, axis=0)

    side = min(500, int(size * 1.8))

    x = int(np.clip(cx-side/2, 0, 500-side))
    y = int(np.clip(cy-side/2, 0, 500-side))

    regions[clip] = (x, y, side)

    print("FACE REGION:", clip, regions[clip])

# Apply the same crop to genuine and generated pairs.

for label in ["0_real", "1_fake"]:

    (target / label).mkdir(
        parents=True,
        exist_ok=True
    )

    for path in sorted((source / label).glob("*.png")):

        clip = "_".join(path.stem.split("_")[:2])

        assert clip in regions, f"No face crop: {clip}"

        image = cv2.imread(str(path))

        assert image.shape[:2] == (1000, 2500)

        x, y, side = regions[clip]

        tiles = []

        for i in range(5):

            frame = image[
                500:,
                i*500:(i+1)*500
            ]

            crop = frame[
                y:y+side,
                x:x+side
            ]

            tiles.append(
                cv2.resize(crop, (500, 500))
            )

        visual = np.hstack(tiles)

        combined = np.vstack([
            image[:500],
            visual
        ])

        cv2.imwrite(
            str(target / label / path.name),
            combined
        )

print("FACE PREPROCESSING COMPLETE")

opt = SimpleNamespace(
    data_label="val",
    real_list_path=str(target / "0_real"),
    fake_list_path=str(target / "1_fake")
)

dataset = AVLip(opt)

assert len(dataset) == 90

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

device = torch.device("cuda:0")

model = build_model("CLIP:ViT-L/14")

checkpoint = torch.load(
    "checkpoints/ckpt.pth",
    map_location="cpu"
)

model.load_state_dict(
    checkpoint["model"],
    strict=True
)

del checkpoint

model = model.to(device).eval()

rows = []

with torch.inference_mode():

    for i, (img, crops, label) in enumerate(loader):

        img = img.to(device)

        crops = [
            [t.to(device) for t in group]
            for group in crops
        ]

        features = model.get_features(img)

        score = model(
            crops, features
        )[0].sigmoid().item()

        rows.append({
            "sample": Path(dataset.total_list[i]).name,
            "facecrop_score": score
        })

        print(i+1, "/", len(dataset), score)

new = pd.DataFrame(rows)

old = pd.read_csv("crop_audit_results.csv")
old = old[old.dataset == "taintedpixels"]

df = old.merge(new, on="sample")

assert len(df) == 90

df["video"] = df["sample"].str.rsplit("_", n=1).str[0]

videos = df.groupby(
    ["video", "label"]
)[["original_score", "facecrop_score"]].mean().reset_index()

print("\n===== VIDEO SCORES =====")
print(videos.to_string(index=False))

for column in ["original_score", "facecrop_score"]:

    print("\nMETHOD:", column)

    print("Video AUC:", roc_auc_score(
        videos.label, videos[column]
    ))

    print("Video accuracy:", accuracy_score(
        videos.label,
        videos[column] >= 0.5
    ))

    print("Fake videos detected:",
        ((videos.label == 1) &
         (videos[column] >= 0.5)).sum()
    )

df.to_csv("facecrop_window_results.csv", index=False)
videos.to_csv("facecrop_video_results.csv", index=False)

print("\nFACE CROP AUDIT COMPLETE")
