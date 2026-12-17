from pathlib import Path
import shutil
import subprocess
import cv2
import preprocess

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

images = list(output_root.rglob("*.png"))
print("Generated samples:", len(images))
assert len(images) == 750
print("PREPROCESSING COMPLETE")

