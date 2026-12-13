from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/windows_validation"

real = pd.read_csv(OUT / "ffpp_real.csv")
fake = pd.read_csv(OUT / "ffpp_fake.csv")

real["label"] = 0
fake["label"] = 1

df = pd.concat([real, fake], ignore_index=True)
summary = []

plt.figure(figsize=(8, 6))

for detector in ["npr", "deepfake-v2"]:
    data = df[df["detector"] == detector]
    y = data["label"]
    scores = data["mean_fake_confidence"]
    pred = (scores >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    auc = roc_auc_score(y, scores)

    result = {
        "detector": detector,
        "videos": len(data),
        "roc_auc": auc,
        "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "false_positive_rate": fp / (fp + tn),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    summary.append(result)

    fpr, tpr, _ = roc_curve(y, scores)
    plt.plot(fpr, tpr, label=f"{detector} AUC={auc:.4f}")

    print(f"\n===== {detector} =====")
    print("Real mean:", data[data.label == 0].mean_fake_confidence.mean())
    print("Fake mean:", data[data.label == 1].mean_fake_confidence.mean())
    for key, value in result.items():
        print(f"{key}: {value}")

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("FaceForensics++ Detector Validation")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "ffpp_roc_curves.png", dpi=300)
plt.close()

pd.DataFrame(summary).to_csv(
    OUT / "ffpp_validation_summary.csv", index=False
)

print("\nVALIDATION COMPLETE")
