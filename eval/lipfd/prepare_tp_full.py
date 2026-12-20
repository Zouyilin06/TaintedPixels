import argparse
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np
import preprocess

def apply_clip_face_crops(processed_root, scale=1.8):
    """Apply consistent per-clip median face crop from genuine frames to all pairs."""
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
            return
    boxes = {}
    for path in sorted((processed_root / "0_real").glob("*.png")):
        clip = "_".join(path.stem.split("_")[:2])
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1000, 2500):
            continue
        frame = image[500:, :500]
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                boxes.setdefault(clip, []).append([x + w / 2.0, y + h / 2.0, max(w, h)])
        elif fallback_detect is not None:
            box = fallback_detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if box is not None:
                x, y, w, h = box
                boxes.setdefault(clip, []).append([x + w / 2.0, y + h / 2.0, max(w, h)])
    regions = {}
    for clip, vals in boxes.items():
        cx, cy, size = np.median(vals, axis=0)
        side = min(500, max(64, int(size * scale)))
        regions[clip] = (
            int(np.clip(cx - side / 2.0, 0, 500 - side)),
            int(np.clip(cy - side / 2.0, 0, 500 - side)),
            side,
        )
    for label in ("0_real", "1_fake"):
        for path in sorted((processed_root / label).glob("*.png")):
            clip = "_".join(path.stem.split("_")[:2])
            if clip not in regions:
                continue
            image = cv2.imread(str(path))
            if image is None or image.shape[:2] != (1000, 2500):
                continue
            x0, y0, side = regions[clip]
            tiles = [
                cv2.resize(image[500:, i * 500:(i + 1) * 500][y0:y0 + side, x0:x0 + side], (500, 500))
                for i in range(5)
            ]
            cv2.imwrite(str(path), np.vstack([image[:500], np.hstack(tiles)]))

parser = argparse.ArgumentParser(description="Prepare LipFD tp_full evaluation set.")
parser.add_argument(
    "--face-crop",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Apply median face-centered 1.8x crop to 1000x2500 tiles (default: True).",
)
args = parser.parse_args()

source = Path("D:/tp-work/personA/TaintedPixels-personA")
pilot = Path("tp_full")

video_root = pilot / "videos"
audio_root = pilot / "wav"
output_root = pilot / "processed"

for label in ["0_real", "1_fake"]:
    for root in [video_root, audio_root, output_root]:
        (root / label).mkdir(parents=True, exist_ok=True)

Path("temp").mkdir(exist_ok=True)

for i in range(1, 26):
    clip = f"clip_{i:03d}"

    samples = [
        (
            "0_real",
            f"{clip}_genuine",
            source / "data/processed" / f"{clip}.mp4"
        ),
        (
            "1_fake",
            f"{clip}_unprotected",
            source / "results/forged" / f"{clip}_original_musetalk.mp4"
        ),
        (
            "1_fake",
            f"{clip}_protected",
            source / "results/forged" / f"{clip}_protected_musetalk.mp4"
        )
    ]

    for label, name, src in samples:
        assert src.is_file(), f"Missing video: {src}"

        cap = cv2.VideoCapture(str(src))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        assert 51 <= count <= 256, f"Unexpected frame count: {src}"

        dst = video_root / label / f"{name}.mp4"
        wav = audio_root / label / f"{name}.wav"

        shutil.copy2(src, dst)

        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(dst),
            "-map", "0:a:0",
            "-vn", "-c:a", "pcm_s16le",
            str(wav)
        ], check=True)

        print(name, "frames:", count, "fps:", fps)

preprocess.video_root = str(video_root)
preprocess.audio_root = str(audio_root)
preprocess.output_root = str(output_root)

preprocess.run()

if args.face_crop:
    apply_clip_face_crops(output_root)

images = list(output_root.rglob("*.png"))
print("Generated samples:", len(images))
assert len(images) == 750
print("PREPROCESSING COMPLETE")

