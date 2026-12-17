import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results/three_group_comparison.csv"
OUTPUT = ROOT / "results"

df = pd.read_csv(INPUT)

comparisons = {
    "FF++ Deepfakes": ["Original", "FF++ Deepfakes"],
    "MuseTalk": ["Original", "MuseTalk"],
}

detectors = {
    "npr": "NPR",
    "deepfake-v2": "DeepFake Detector V2",
}

summary = []
plt.figure(figsize=(9, 7))

for comparison, groups in comparisons.items():
    for detector, detector_name in detectors.items():
        data = df[
            (df["detector"] == detector) &
            (df["group"].isin(groups))
        ].copy()

        data["label"] = (
            data["group"] == groups[1]
        ).astype(int)

        labels = data["label"]
        scores = data["mean_fake_confidence"].astype(float)

        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)

        fpr, tpr, _ = roc_curve(labels, scores)

        plt.plot(
            fpr,
            tpr,
            label=f"{detector_name} - {comparison} (AUC={auc:.4f})"
        )

        summary.append({
            "comparison": comparison,
            "detector": detector_name,
            "videos": len(data),
            "roc_auc": auc,
            "average_precision": ap,
        })

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Deepfake Detector Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT / "roc_curves.png", dpi=300)
plt.close()

summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUTPUT / "roc_auc_summary.csv", index=False)

print("\nROC-AUC Summary")
print(summary_df.to_string(index=False))

print("\nSaved:")
print(OUTPUT / "roc_curves.png")
print(OUTPUT / "roc_auc_summary.csv")
