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

root = Path(str(WORK_ROOT / 'ravdess-independent'))

config = json.loads(
    Path("tp_full/calibration_config.json").read_text()
)

threshold = config["candidate_threshold"]

assert threshold == 8.569055051268348e-07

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
