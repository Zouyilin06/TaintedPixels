from local_paths import WORK_ROOT

import threading
import os
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

from eval.detect import extract_video_frames
from eval.npr_detector import NATIVE_PREPROCESS, trim_even, load_model as load_npr_model


ROOT = Path(__file__).resolve().parent.parent
V2_DIR = Path(os.environ.get("TP_V2_MODEL", str(WORK_ROOT / "restored/taintedpixels/models/deepfake_detector_v2")))
if not V2_DIR.is_dir() and "TP_V2_MODEL" not in os.environ:
    V2_DIR = Path(__file__).resolve().parent / "models" / "deepfake_detector_v2"

# Models are loaded lazily and reused between requests.
_MODELS = {}
_PROCESSORS = {}

# Serialize inference to avoid GPU memory contention.
_INFERENCE_LOCK = threading.Lock()


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_detection(
    video_path: Path,
    detector: str = "npr",
    num_frames: int = 20,
    batch_size: int = 8,
):
    if detector not in ("npr", "deepfake-v2"):
        raise ValueError("Unsupported detector")

    if num_frames <= 0 or batch_size <= 0:
        raise ValueError("Frames and batch size must be positive")

    if not video_path.is_file():
        raise FileNotFoundError(str(video_path))

    with _INFERENCE_LOCK:
        device = get_device()

        # Load the requested model only once.
        if detector not in _MODELS:
            if detector == "npr":
                _MODELS[detector] = load_npr_model(device)

            else:
                if not V2_DIR.is_dir():
                    raise FileNotFoundError(
                        f"DeepFake V2 model not found: {V2_DIR}"
                    )

                processor = AutoImageProcessor.from_pretrained(
                    V2_DIR,
                    local_files_only=True,
                )

                model = AutoModelForImageClassification.from_pretrained(
                    V2_DIR,
                    local_files_only=True,
                ).to(device).eval()

                labels = model.config.id2label
                fake_label = labels.get(1, labels.get("1"))

                if str(fake_label).lower() != "deepfake":
                    raise RuntimeError(
                        f"Unexpected DeepFake V2 class mapping: {labels}"
                    )

                _MODELS[detector] = model
                _PROCESSORS[detector] = processor

        model = _MODELS[detector]

        frames = extract_video_frames(video_path, num_frames)
        scores = []
        logits_all = []

        with torch.inference_mode():
            for start in range(0, len(frames), batch_size):
                batch_frames = frames[start:start + batch_size]

                if detector == "npr":
                    tensors = [
                        trim_even(NATIVE_PREPROCESS(frame)) for frame in batch_frames
                    ]

                    batch = torch.stack(tensors).to(device)
                    logits = model(batch).flatten()
                    probabilities = torch.sigmoid(logits)
                    logits_all.extend(logits.cpu().tolist())

                else:
                    processor = _PROCESSORS[detector]

                    inputs = processor(
                        images=batch_frames,
                        return_tensors="pt",
                    )

                    inputs = {
                        key: value.to(device)
                        for key, value in inputs.items()
                    }

                    logits = model(**inputs).logits
                    probabilities = torch.softmax(logits, dim=-1)
                    probabilities = probabilities[:, 1]

                scores.extend(probabilities.cpu().tolist())

        if not scores:
            raise RuntimeError("No detection scores produced")

        fake_rate = sum(score >= 0.5 for score in scores) / len(scores)
        mean_fake_score = float(np.mean(scores))

        result = {
            "detector": detector,
            "device": str(device),
            "frames_tested": len(scores),
            "mean_fake_score": mean_fake_score,
            "fake_rate": fake_rate,
            "frame_scores": scores,
            "threshold": 0.5,
        }
        if detector == "npr" and logits_all:
            result["mean_logit"] = float(np.mean(logits_all))
            result["native_resolution"] = True
        return result
