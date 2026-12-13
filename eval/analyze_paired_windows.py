from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/windows_validation"

real = pd.read_csv(OUT / "ravdess_real.csv")
generated = pd.read_csv(OUT / "musetalk_paired.csv")

real["group"] = "Genuine"

generated["group"] = generated["video"].apply(
    lambda x: "Protected" if "_protected_" in x else "Original-generated"
)

generated["clip"] = generated["video"].str.extract(
    r"(clip_\d+)"
)

df = pd.concat([real, generated], ignore_index=True)

summary = df.groupby(["detector", "group"]).agg(
    videos=("video", "count"),
    mean_score=("mean_fake_confidence", "mean"),
    median_score=("mean_fake_confidence", "median"),
    std_score=("mean_fake_confidence", "std"),
    mean_frame_fake_rate=("fake_rate", "mean")
).reset_index()

summary.to_csv(OUT / "group_summary.csv", index=False)

print("\n===== GROUP SUMMARY =====")
print(summary.to_string(index=False))

results = []

for detector in ["npr", "deepfake-v2"]:
    data = generated[generated.detector == detector]

    paired = data.pivot(
        index="clip",
        columns="group",
        values="mean_fake_confidence"
    )

    assert len(paired) == 25
    assert not paired.isna().any().any()

    original = paired["Original-generated"]
    protected = paired["Protected"]
    delta = protected - original

    p = wilcoxon(protected, original).pvalue if (delta != 0).any() else 1.0

    result = {
        "detector": detector,
        "pairs": len(paired),
        "original_mean": original.mean(),
        "protected_mean": protected.mean(),
        "mean_change": delta.mean(),
        "median_change": delta.median(),
        "increased_scores": int((delta > 0).sum()),
        "decreased_scores": int((delta < 0).sum()),
        "unchanged_scores": int((delta == 0).sum()),
        "wilcoxon_p": p
    }

    results.append(result)

    paired["score_change"] = delta
    paired.to_csv(OUT / f"{detector}_paired_scores.csv")

    plt.figure(figsize=(7, 5))

    for a, b in zip(original, protected):
        plt.plot([0, 1], [a, b], marker="o", alpha=0.5)

    plt.xticks([0, 1], ["Original-generated", "Protected-generated"])
    plt.ylabel("Mean fake score")
    plt.title(f"{detector}: Paired score comparison")
    plt.tight_layout()
    plt.savefig(OUT / f"{detector}_paired_scores.png", dpi=300)
    plt.close()

    print(f"\n===== {detector} PAIRED ANALYSIS =====")
    for key, value in result.items():
        print(f"{key}: {value}")

pd.DataFrame(results).to_csv(
    OUT / "paired_statistical_summary.csv", index=False
)

auc_results = []

for detector in ["npr", "deepfake-v2"]:
    for group in ["Original-generated", "Protected"]:
        subset = df[
            (df.detector == detector) &
            (df.group.isin(["Genuine", group]))
        ]

        y = (subset.group != "Genuine").astype(int)
        scores = subset.mean_fake_confidence

        auc_results.append({
            "detector": detector,
            "comparison": group,
            "videos": len(subset),
            "roc_auc": roc_auc_score(y, scores),
            "average_precision": average_precision_score(y, scores)
        })

auc_df = pd.DataFrame(auc_results)
auc_df.to_csv(OUT / "ravdess_musetalk_auc.csv", index=False)

print("\n===== RAVDESS VS MUSETALK AUC =====")
print(auc_df.to_string(index=False))

print("\nANALYSIS COMPLETE")
