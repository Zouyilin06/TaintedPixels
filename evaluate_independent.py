from local_paths import WORK_ROOT
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import subprocess
import json
import tempfile

import cv2
import torch
import pandas as pd
import numpy as np
import preprocess

from data import AVLip
from models import build_model
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

import argparse

parser = argparse.ArgumentParser(description="Evaluate independent RAVDESS set with LipFD.")
parser.add_argument(
    "--face-crop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Apply per-clip median face-centered 1.8x crop from genuine source before scoring.",
)
args = parser.parse_args()

def _apply_clip_face_crops(processed_root, scale=1.8):
    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cand = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cand.empty():
            cascade = cand
    fallback_detect = None
    if cascade is None:
        try:
            from protect.face_mask import detect_face as fallback_detect
        except ImportError:
            return
    boxes = {}
    for path in sorted((processed_root / "0_real").glob("*.png")):
        clip = "_".join(path.stem.split("_")[:2])
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1000, 2500):
            continue
        frame = image[500:, :500]
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                boxes.setdefault(clip, []).append([x + w / 2.0, y + h / 2.0, max(w, h)])
        elif fallback_detect is not None:
            box = fallback_detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if box is not None:
                x, y, w, h = box
                boxes.setdefault(clip, []).append([x + w / 2.0, y + h / 2.0, max(w, h)])
    regions = {}
    for clip, vals in boxes.items():
        cx, cy, size = np.median(vals, axis=0)
        side = min(500, max(64, int(size * scale)))
        regions[clip] = (
            int(np.clip(cx - side / 2.0, 0, 500 - side)),
            int(np.clip(cy - side / 2.0, 0, 500 - side)),
            side,
        )
    for label in ("0_real", "1_fake"):
        for path in sorted((processed_root / label).glob("*.png")):
            clip = "_".join(path.stem.split("_")[:2])
            if clip not in regions:
                continue
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (1000, 2500):
                continue
            x0, y0, side = regions[clip]
            tiles = [
                cv2.resize(image[500:, i * 500:(i + 1) * 500][y0:y0 + side, x0:x0 + side], (500, 500))
                for i in range(5)
            ]
            cv2.imwrite(str(path), np.vstack([image[:500], np.hstack(tiles)]))

root = Path(str(WORK_ROOT / 'ravdess-independent'))

config = json.loads(
    Path("tp_full/calibration_config.json").read_text()
)

threshold = float(config["candidate_threshold"])

if not (0.0 < threshold < 1.0):
    raise ValueError(f"Calibration threshold must be in (0, 1), got {threshold}")

work = Path(tempfile.mkdtemp(
    prefix="evaluation_", dir=root
))

videos = work / "videos"
audio = work / "wav"
processed = work / "processed"

for label in ["0_real", "1_fake"]:
    for folder in [videos, audio, processed]:
        (folder / label).mkdir(parents=True)

(work / "temp").mkdir()

manifest = pd.read_csv(root / "manifest.csv")

assert len(manifest) == 10
assert set(manifest.actor_id) == {2,3,5,6,7}

# Prepare audiovisual inputs

for i in range(1, 11):

    name = f"test_{i:03d}"

    entries = [
        (
            "genuine",
            "0_real",
            root / "genuine" / f"{name}.mp4"
        ),
        (
            "unprotected",
            "1_fake",
            root / "forged" /
            f"{name}_original_musetalk.mp4"
        ),
        (
            "protected",
            "1_fake",
            root / "forged" /
            f"{name}_protected_musetalk.mp4"
        )
    ]

    for condition, label, source in entries:

        assert source.is_file(), source

        cap = cv2.VideoCapture(str(source))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        assert frames == 125, (source, frames)
        assert abs(fps - 25) < 0.01

        dst = videos / label / (
            f"{name}_{condition}.mp4"
        )

        wav = audio / label / (
            f"{name}_{condition}.wav"
        )

        shutil.copy2(source, dst)

        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(dst),
            "-map", "0:a:0",
            "-vn", "-c:a", "pcm_s16le",
            str(wav)
        ], check=True)

        print("PREPARED:", dst.name, flush=True)

# Original LipFD preprocessing

preprocess.video_root = str(videos)
preprocess.audio_root = str(audio)
preprocess.output_root = str(processed)

previous = Path.cwd()

try:
    os.chdir(work)
    preprocess.run()
finally:
    os.chdir(previous)

if args.face_crop:
    _apply_clip_face_crops(processed)

opt = SimpleNamespace(
    data_label="val",
    real_list_path=str(processed / "0_real"),
    fake_list_path=str(processed / "1_fake")
)

dataset = AVLip(opt)

assert len(dataset) == 300

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

# Load original pretrained model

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

        path = Path(dataset.total_list[i])

        video = path.stem.rsplit("_", 1)[0]

        clip, condition = video.rsplit("_", 1)

        rows.append({
            "clip": clip,
            "condition": condition,
            "score": score
        })

        print(i+1, "/", len(dataset), video, score)

df = pd.DataFrame(rows)

summary = df.groupby(
    ["clip", "condition"]
).agg(
    windows=("score", "count"),
    mean_fake_score=("score", "mean"),
    default_fake_rate=(
        "score", lambda x: (x >= 0.5).mean()
    )
).reset_index()

assert len(summary) == 30
assert (summary.windows == 10).all()

summary = summary.merge(
    manifest[["clip_id", "actor_id"]],
    left_on="clip",
    right_on="clip_id"
)

summary["default_prediction"] = (
    summary.mean_fake_score >= 0.5
).astype(int)

summary["calibrated_prediction"] = (
    summary.mean_fake_score >= threshold
).astype(int)

root.joinpath("results").mkdir(exist_ok=True)

df.to_csv(
    root / "results/window_scores.csv",
    index=False
)

summary.to_csv(
    root / "results/video_scores.csv",
    index=False
)

print("\n===== INDEPENDENT VIDEO RESULTS =====")
print(summary.to_string(index=False))

table = summary.pivot(
    index="clip",
    columns="condition",
    values="mean_fake_score"
)

real = table["genuine"].to_numpy()
original = table["unprotected"].to_numpy()
protected = table["protected"].to_numpy()

specificity = float(np.mean(real < threshold))

original_sensitivity = float(
    np.mean(original >= threshold)
)

protected_sensitivity = float(
    np.mean(protected >= threshold)
)

labels = [0]*10 + [1]*10

metrics = {
    "threshold": threshold,
    "actors": 5,
    "matched_sets": 10,
    "specificity": specificity,
    "false_positive_rate": 1-specificity,
    "unprotected_sensitivity": original_sensitivity,
    "protected_sensitivity": protected_sensitivity,
    "detection_improvement": (
        protected_sensitivity-original_sensitivity
    ),
    "unprotected_auc": float(roc_auc_score(
        labels, np.concatenate([real, original])
    )),
    "protected_auc": float(roc_auc_score(
        labels, np.concatenate([real, protected])
    )),
    "pairs_with_increased_score": int(
        np.sum(protected > original)
    ),
    "mean_score_change": float(
        np.mean(protected-original)
    )
}

(root / "results/final_metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== INDEPENDENT FINAL METRICS =====")
print(json.dumps(metrics, indent=2))

print("INDEPENDENT VALIDATION COMPLETE")
