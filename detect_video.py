from local_paths import WORK_ROOT
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader

import preprocess
from data import AVLip
from models import build_model

ROOT = Path(__file__).resolve().parent


def apply_face_crop_to_processed_dir(processed_dir, scale=1.8):
    """Apply a consistent median face-centered square crop to LipFD 1000x2500 tiles.

    Ensures LipFD's fixed center crops ([28:196], [61:163]) actually align with
    the face and lips rather than wide shoulders or black letterbox bars.
    """
    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cand = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if not cand.empty():
            cascade = cand

    fallback_detect = None
    if cascade is None:
        try:
            from protect.face_mask import detect_face as fallback_detect
        except ImportError:
            return False

    paths = sorted(Path(processed_dir).rglob("*.png"))
    boxes = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1000, 2500):
            continue
        frame = image[500:, :500]
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                boxes.append([x + w / 2.0, y + h / 2.0, max(w, h)])
        elif fallback_detect is not None:
            box = fallback_detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if box is not None:
                x, y, w, h = box
                boxes.append([x + w / 2.0, y + h / 2.0, max(w, h)])

    if not boxes:
        return False

    cx, cy, size = np.median(boxes, axis=0)
    side = min(500, max(64, int(size * scale)))
    x0 = int(np.clip(cx - side / 2.0, 0, 500 - side))
    y0 = int(np.clip(cy - side / 2.0, 0, 500 - side))

    for path in paths:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1000, 2500):
            continue
        tiles = []
        for i in range(5):
            frame = image[500:, i * 500:(i + 1) * 500]
            crop = frame[y0:y0 + side, x0:x0 + side]
            tiles.append(cv2.resize(crop, (500, 500), interpolation=cv2.INTER_LINEAR))
        combined = np.vstack([image[:500], np.hstack(tiles)])
        cv2.imwrite(str(path), combined)
    return True


parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
parser.add_argument("--output", required=True)
parser.add_argument(
    "--face-crop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Apply median face-centered 1.8x crop before LipFD inference (default: True).",
)
args = parser.parse_args()

video = Path(args.video).resolve()
output = Path(args.output).resolve()

assert video.is_file(), f"Video not found: {video}"

cap = cv2.VideoCapture(str(video))
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

if frames != 125 or abs(fps - 25) > 0.01:
    raise ValueError(
        "Current LipFD mode requires a 5-second, 25 FPS video."
    )

temp_root = Path(str(WORK_ROOT / 'temp'))
temp_root.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory(dir=temp_root) as folder:

    work = Path(folder)
    video_root = work / "videos"
    audio_root = work / "wav"
    processed = work / "processed"

    for label in ["0_real", "1_fake"]:
        for root in [video_root, audio_root, processed]:
            (root / label).mkdir(parents=True)

    (work / "temp").mkdir()

    dst = video_root / "0_real" / "input.mp4"
    wav = audio_root / "0_real" / "input.wav"

    shutil.copy2(video, dst)

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(dst),
        "-map", "0:a:0",
        "-vn", "-c:a", "pcm_s16le",
        str(wav)
    ], check=True)

    preprocess.video_root = str(video_root)
    preprocess.audio_root = str(audio_root)
    preprocess.output_root = str(processed)

    previous = Path.cwd()

    try:
        os.chdir(work)
        preprocess.run()
    finally:
        os.chdir(previous)

    face_cropped = False
    if args.face_crop:
        face_cropped = apply_face_crop_to_processed_dir(processed)

    opt = SimpleNamespace(
        data_label="val",
        real_list_path=str(processed / "0_real"),
        fake_list_path=str(processed / "1_fake")
    )

    dataset = AVLip(opt)

    assert len(dataset) == 10

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    device = torch.device("cuda:0")

    model = build_model("CLIP:ViT-L/14")

    checkpoint = torch.load(
        ROOT / "checkpoints/ckpt.pth",
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    del checkpoint

    model = model.to(device).eval()

    scores = []

    with torch.inference_mode():

        for img, crops, label in loader:

            img = img.to(device)

            crops = [
                [t.to(device) for t in group]
                for group in crops
            ]

            features = model.get_features(img)

            score = model(
                crops, features
            )[0].sigmoid().item()

            scores.append(score)

    mean_score = float(np.mean(scores))

    result = {
        "status": "success",
        "detector": "lipfd",
        "video": video.name,
        "windows_analyzed": len(scores),
        "face_cropped": face_cropped,
        "mean_fake_score": mean_score,
        "fake_rate": float(
            np.mean(np.array(scores) >= 0.5)
        ),
        "threshold": 0.5,
        "prediction": "Fake" if mean_score >= 0.5 else "Real",
        "window_scores": scores,
        "warning": (
            "Experimental detector. Low scores do not "
            "establish video authenticity."
        )
    }

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(result, indent=2))
    print("LIPFD SINGLE VIDEO TEST COMPLETE")
