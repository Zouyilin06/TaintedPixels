import torch
import numpy as np
from types import SimpleNamespace
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    average_precision_score,
    confusion_matrix
)
from data import AVLip
from models import build_model

device = torch.device("cuda:0")

opt = SimpleNamespace(
    data_label="val",
    real_list_path="./datasets/val/0_real",
    fake_list_path="./datasets/val/1_fake"
)

dataset = AVLip(opt)

n_real = len(dataset.real_list)
n_fake = len(dataset.fake_list)

assert n_real > 0 and n_fake > 0

rng = np.random.default_rng(42)

indices = (
    rng.choice(n_real, min(20, n_real), replace=False).tolist()
    + (
        n_real + rng.choice(
            n_fake, min(20, n_fake), replace=False
        )
    ).tolist()
)

loader = DataLoader(
    Subset(dataset, indices),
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

labels = []
scores = []

with torch.inference_mode():
    for i, (img, crops, label) in enumerate(loader, 1):

        img = img.to(device)

        crops = [
            [t.to(device) for t in group]
            for group in crops
        ]

        features = model.get_features(img)
        logits = model(crops, features)[0]

        score = logits.sigmoid().item()
        truth = label.item()

        labels.append(truth)
        scores.append(score)

        print(
            f"[{i}/{len(indices)}] "
            f"label={truth} fake_score={score:.6f}",
            flush=True
        )

pred = (np.array(scores) >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    labels, pred, labels=[0, 1]
).ravel()

print("\n===== LIPFD VALIDATION =====")
print("Samples:", len(labels))
print("ROC-AUC:", roc_auc_score(labels, scores))
print("AP:", average_precision_score(labels, scores))
print("Accuracy:", accuracy_score(labels, pred))
print("Sensitivity:", tp / (tp + fn))
print("Specificity:", tn / (tn + fp))
print("Peak VRAM GB:",
      torch.cuda.max_memory_allocated() / 1024**3)
print("VALIDATION COMPLETE")
