from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from torch.utils.data import DataLoader
import torch
import numpy as np
import csv

from data import AVLip
from models import build_model

device = torch.device("cuda:0")

opt = SimpleNamespace(
    data_label="val",
    real_list_path="./tp_full/processed/0_real",
    fake_list_path="./tp_full/processed/1_fake"
)

dataset = AVLip(opt)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

model = build_model("CLIP:ViT-L/14")

checkpoint = torch.load(
    "checkpoints/ckpt.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model"], strict=True)
del checkpoint

model = model.to(device).eval()

results = defaultdict(list)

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

        name = Path(dataset.total_list[i]).stem
        video = name.rsplit("_", 1)[0]

        results[video].append(score)

        print(
            f"[{i+1}/{len(dataset)}] "
            f"{name}: {score:.6f}",
            flush=True
        )

rows = []

print("\n===== VIDEO RESULTS =====")

for video, scores in sorted(results.items()):

    assert len(scores) == 10

    row = {
        "video": video,
        "group": video.split("_")[-1],
        "windows": len(scores),
        "mean_fake_score": float(np.mean(scores)),
        "fake_rate": float(
            np.mean(np.array(scores) >= 0.5)
        )
    }

    rows.append(row)
    print(row)

out = Path("tp_full/results.csv")

with out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n===== GROUP AVERAGES =====")

for group in ["genuine", "unprotected", "protected"]:

    selected = [
        r for r in rows if r["group"] == group
    ]

    print(
        group,
        "mean_fake_score:",
        np.mean([r["mean_fake_score"] for r in selected])
    )

print("\nLIPFD FULL EVALUATION COMPLETE")

