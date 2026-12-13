from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score, average_precision_score

root = Path("tp_full")
df = pd.read_csv(root / "results.csv")

assert len(df) == 75

df["clip"] = df["video"].str.extract(r"(clip_\d+)")

pairs = df.pivot(
    index="clip",
    columns="group",
    values="mean_fake_score"
)

assert pairs.shape == (25, 3)
assert not pairs.isna().any().any()

pairs["score_change"] = (
    pairs["protected"] - pairs["unprotected"]
)

pairs.to_csv(root / "paired_scores.csv")

groups = df.groupby("group").agg(
    videos=("video", "count"),
    mean_fake_score=("mean_fake_score", "mean"),
    median_fake_score=("mean_fake_score", "median"),
    fake_rate=("fake_rate", "mean")
)

groups.to_csv(root / "group_summary.csv")

summary = []

for name, data in [
    ("all_25_pairs", pairs),
    ("remaining_22_pairs", pairs.iloc[3:])
]:

    delta = data["score_change"]
    n = len(data)

    test = wilcoxon(delta)

    y = [0] * n + [1] * n

    result = {
        "subset": name,
        "pairs": n,
        "increased": int((delta > 0).sum()),
        "decreased": int((delta < 0).sum()),
        "mean_change": delta.mean(),
        "median_change": delta.median(),
        "wilcoxon_statistic": test.statistic,
        "wilcoxon_p": test.pvalue,
        "sign_test_p": binomtest(
            int((delta > 0).sum()),
            int((delta != 0).sum())
        ).pvalue
    }

    for group in ["unprotected", "protected"]:

        scores = np.concatenate([
            data["genuine"],
            data[group]
        ])

        result[group + "_auc"] = roc_auc_score(
            y, scores
        )

        result[group + "_ap"] = average_precision_score(
            y, scores
        )

    summary.append(result)
    print(result)

pd.DataFrame(summary).to_csv(
    root / "statistical_summary.csv",
    index=False
)

print(groups)
print("STATISTICAL ANALYSIS COMPLETE")
