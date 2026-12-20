from local_paths import WORK_ROOT
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--detector",
    required=True,
    choices=["npr", "deepfake-v2", "lipfd"]
)
args = parser.parse_args()

detector = args.detector

root = Path(str(WORK_ROOT / 'ffpp-pilot'))
results = root / "results"
results.mkdir(exist_ok=True)

if detector == "lipfd":
    try:
        from app.lipfd_service import run_lipfd
    except ImportError:
        from lipfd_service import run_lipfd
else:
    try:
        from app.detection_service import run_detection
    except ImportError:
        from detection_service import run_detection

groups = {
    "genuine": sorted(
        (root / "genuine").glob("*.mp4")
    ),
    "unprotected": sorted(
        (root / "forged").glob("*_original_musetalk.mp4")
    ),
    "protected": sorted(
        (root / "forged").glob("*_protected_musetalk.mp4")
    )
}

if detector == "lipfd":
    del groups["genuine"]

output = results / f"{detector}_results.csv"

fields = [
    "detector",
    "video",
    "group",
    "mean_fake_score",
    "fake_rate",
    "predicted_fake"
]

with output.open("w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for group, videos in groups.items():

        for video in videos:

            print(f"\n===== {detector} | {video.name} =====")

            if detector == "lipfd":
                result = run_lipfd(video)
            else:
                result = run_detection(
                    video, detector, 20, 4
                )

            score = float(result["mean_fake_score"])
            rate = float(result["fake_rate"])

            row = {
                "detector": detector,
                "video": video.name,
                "group": group,
                "mean_fake_score": score,
                "fake_rate": rate,
                "predicted_fake": int(score >= 0.5)
            }

            writer.writerow(row)
            f.flush()

            print(row)

print("\nEVALUATION COMPLETE:", output)
