from pathlib import Path
from types import SimpleNamespace
import random

import cv2
import torch
import pandas as pd
import torchvision.transforms as T

from data import AVLip
from models import build_model
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score, accuracy_score


class CorrectedAVLip(AVLip):

    def __getitem__(self, idx):

        img, _, label = super().__getitem__(idx)

        raw = torch.tensor(
            cv2.imread(self.total_list[idx]),
            dtype=torch.float32
        ).permute(2, 0, 1)

        assert tuple(raw.shape[1:]) == (1000, 2500)

        resize = T.Resize((224, 224))

        crops = [
            [
                resize(raw[:, 500:, i*500:(i+1)*500])
                for i in range(5)
            ],
            [],
            []
        ]

        for frame in crops[0]:
            crops[1].append(
                resize(frame[:, 28:196, 28:196])
            )
            crops[2].append(
                resize(frame[:, 61:163, 61:163])
            )

        return img, crops, label


device = torch.device("cuda:0")

model = build_model("CLIP:ViT-L/14")

checkpoint = torch.load(
    "checkpoints/ckpt.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint["model"], strict=True)
del checkpoint

model = model.to(device).eval()


def evaluate(dataset, indices):

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    scores = []

    with torch.inference_mode():
        for img, crops, label in loader:

            img = img.to(device)

            crops = [
                [t.to(device) for t in group]
                for group in crops
            ]

            features = model.get_features(img)

            score = model(
                crops, features
            )[0].sigmoid().item()

            scores.append(score)

    return scores


rows = []

for name, root in [
    ("official", "datasets/val"),
    ("taintedpixels", "tp_pilot/processed")
]:

    opt = SimpleNamespace(
        data_label="val",
        real_list_path=f"{root}/0_real",
        fake_list_path=f"{root}/1_fake"
    )

    original = AVLip(opt)
    corrected = CorrectedAVLip(opt)

    assert original.total_list == corrected.total_list

    if name == "official":

        rng = random.Random(42)

        indices = (
            rng.sample(range(len(original.real_list)), 20)
            + rng.sample(
                range(len(original.real_list), len(original)),
                20
            )
        )

    else:
        indices = list(range(len(original)))

    print("\nTESTING:", name)
    print("Samples:", len(indices))

    old_scores = evaluate(original, indices)
    new_scores = evaluate(corrected, indices)

    for i, old, new in zip(
        indices, old_scores, new_scores
    ):

        path = original.total_list[i]

        rows.append({
            "dataset": name,
            "sample": Path(path).name,
            "label": original.label_dict[path],
            "original_score": old,
            "corrected_score": new
        })


df = pd.DataFrame(rows)

df.to_csv("crop_audit_results.csv", index=False)

for name, group in df.groupby("dataset"):

    print("\n=====", name, "=====")

    for column in [
        "original_score",
        "corrected_score"
    ]:

        print(column)

        print("AUC:", roc_auc_score(
            group.label, group[column]
        ))

        print("Accuracy:", accuracy_score(
            group.label, group[column] >= 0.5
        ))

        print(group.groupby("label")[column].mean())

print("\nCROP AUDIT COMPLETE")
