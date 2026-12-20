"""Validate NPR checkpoints at native resolution (default) or resize256.

Fixes the regression where ``validate_npr_native.py`` silently used
``PREPROCESS`` (which applies ``Resize((256, 256))`` and destroys the 2x2
pixel neighbor correlations NPR looks for). Also records raw ``mean_logit``
and ``logit_roc_auc`` so float32 sigmoid underflow cannot corrupt ROC-AUC.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from local_paths import WORK_ROOT


def build_preprocess(mode="native"):
    """Return the preprocessing transform for the requested mode.

    ``native`` intentionally omits ``Resize`` to preserve 2x2 pixel statistics.
    """
    if mode == "native":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    if mode == "resize256":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
    raise ValueError(f"Unsupported preprocessing mode: {mode!r}")


def main():
    from sklearn.metrics import (
        roc_auc_score,
        accuracy_score,
        confusion_matrix,
        average_precision_score,
    )
    from eval.detect import extract_video_frames
    from eval.npr_detector import NPR_DIR, resnet50, trim_even

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["native", "resize256"],
        default="native",
        help="Preprocessing mode (default: native, no Resize).",
    )
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(WORK_ROOT) / "restored" / "taintedpixels" / "datasets" / "faceforensics",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "detector_audit",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=["NPR.pth", "model_epoch_last_3090.pth"],
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocess = build_preprocess(args.mode)

    real_dir = args.dataset_root / "original_sequences" / "youtube" / "c40" / "videos"
    fake_dir = args.dataset_root / "manipulated_sequences" / "Deepfakes" / "c40" / "videos"

    if not real_dir.is_dir():
        raise FileNotFoundError(f"Original video directory missing: {real_dir}")
    if not fake_dir.is_dir():
        raise FileNotFoundError(f"Manipulated video directory missing: {fake_dir}")

    real_videos = sorted(real_dir.glob("*.mp4"))
    fake_videos = sorted(fake_dir.glob("*.mp4"))

    if not real_videos or not fake_videos:
        raise RuntimeError("Dataset directories must contain .mp4 videos.")

    samples = [(v, 0) for v in real_videos] + [(v, 1) for v in fake_videos]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"NPR VALIDATION | mode={args.mode} | device={device} | videos={len(samples)}")
    summary = []

    for checkpoint_name in args.checkpoints:
        checkpoint_path = NPR_DIR / checkpoint_name
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint.get("model", checkpoint)
        state = {k.removeprefix("module."): v for k, v in state.items()}

        model = resnet50(num_classes=1)
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()

        records = []
        for i, (video, label) in enumerate(samples, 1):
            frames = extract_video_frames(video, args.frames)
            logits_list = []
            scores = []

            with torch.inference_mode():
                for frame in frames:
                    x = preprocess(frame).unsqueeze(0)
                    x = trim_even(x)
                    logit = model(x.to(device)).flatten().double()
                    logits_list.append(float(logit.item()))
                    scores.append(float(torch.sigmoid(logit).item()))

            mean_logit = float(np.mean(logits_list))
            mean_score = float(np.mean(scores))
            fake_rate = float(np.mean(np.array(scores) >= 0.5))

            records.append({
                "video": video.name,
                "label": label,
                "mode": args.mode,
                "mean_logit": mean_logit,
                "mean_fake_score": mean_score,
                "fake_rate": fake_rate,
                "frames": len(scores),
            })
            print(
                f"[{i}/{len(samples)}] {video.name} label={label} "
                f"logit={mean_logit:.4f} score={mean_score:.6e}",
                flush=True,
            )

        y = [r["label"] for r in records]
        probs = [r["mean_fake_score"] for r in records]
        logits = [r["mean_logit"] for r in records]
        preds = [int(p >= 0.5) for p in probs]

        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        result = {
            "checkpoint": checkpoint_name,
            "mode": args.mode,
            "roc_auc": float(roc_auc_score(y, probs)),
            "logit_roc_auc": float(roc_auc_score(y, logits)),
            "average_precision": float(average_precision_score(y, logits)),
            "accuracy": float(accuracy_score(y, preds)),
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
            "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        }
        summary.append(result)

        result_path = args.output_dir / f"{checkpoint_name}_{args.mode}.csv"
        with result_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        print("CHECKPOINT RESULT:", result)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = args.output_dir / f"npr_{args.mode}_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
