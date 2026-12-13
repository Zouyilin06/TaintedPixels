from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SOURCES = [
    ("real_detection.csv", "Original"),
    ("ffpp_fake_detection.csv", "FF++ Deepfakes"),
    ("batch_detection.csv", "MuseTalk"),
]

frames = []

for filename, group in SOURCES:
    path = RESULTS / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["group"] = group
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)

columns = [
    "video",
    "detector",
    "frames",
    "fake_rate",
    "mean_fake_confidence",
    "group",
]

combined = combined[columns]

output = RESULTS / "three_group_comparison.csv"
combined.to_csv(output, index=False)

print("Aggregation complete.")
print("Total records:", len(combined))
print("\nGroup counts:")
print(combined.groupby(["group", "detector"]).size())
print("\nSaved:", output)
