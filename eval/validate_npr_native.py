from pathlib import Path
import csv
import numpy as np
import torch
from torchvision import transforms
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.metrics import confusion_matrix, average_precision_score

from eval.detect import extract_video_frames
from eval.npr_detector import NPR_DIR, resnet50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root = Path("datasets/faceforensics")

real_dir = root / "original_sequences/youtube/c40/videos"
fake_dir = root / "manipulated_sequences/Deepfakes/c40/videos"

real_videos = sorted(real_dir.glob("*.mp4"))
fake_videos = sorted(fake_dir.glob("*.mp4"))

assert len(real_videos) == 20
assert len(fake_videos) == 20

samples = (
    [(p, 0) for p in real_videos] +
    [(p, 1) for p in fake_videos]
)

preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

checkpoints = [
    "NPR.pth",
    "model_epoch_last_3090.pth"
]

out = Path("results/detector_audit")
out.mkdir(parents=True, exist_ok=True)

summary = []

for checkpoint_name in checkpoints:

    print("\nCHECKPOINT:", checkpoint_name)

    checkpoint = torch.load(
        NPR_DIR / checkpoint_name,
        map_location="cpu"
    )

    state = checkpoint.get("model", checkpoint)

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model = resnet50(num_classes=1)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    records = []

    for i, (video, label) in enumerate(samples, 1):

        frames = extract_video_frames(video, 20)
        scores = []

        with torch.inference_mode():
            for frame in frames:

                x = preprocess(frame).unsqueeze(0)

                h, w = x.shape[-2:]
                x = x[:, :, :h-h%2, :w-w%2]

                logits = model(x.to(device)).flatten()
                score = torch.sigmoid(logits).item()

                scores.append(score)

        mean_score = float(np.mean(scores))
        fake_rate = float(np.mean(np.array(scores) >= 0.5))

        records.append({
            "video": video.name,
            "label": label,
            "mean_fake_score": mean_score,
            "fake_rate": fake_rate,
            "frames": len(scores)
        })

        print(
            f"[{i}/40] {video.name} "
            f"label={label} score={mean_score:.8f}",
            flush=True
        )

    y = [r["label"] for r in records]
    scores = [r["mean_fake_score"] for r in records]
    predictions = [int(s >= 0.5) for s in scores]

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "checkpoint": checkpoint_name,
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, predictions),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp)
    }

    summary.append(result)

    with (out / f"{checkpoint_name}_native.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nRESULT:", result)

    del model
    torch.cuda.empty_cache()

with (out / "npr_native_summary.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=summary[0].keys()
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nVALIDATION COMPLETE")

for result in summary:
    print(result)
