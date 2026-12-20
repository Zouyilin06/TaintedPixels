import cv2
import numpy as np
from pathlib import Path


def load_video(video_path):
    """Load video frames as normalized RGB arrays."""

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Convert OpenCV BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Normalize pixel values to [0, 1]
            frame = frame.astype(np.float32) / 255.0

            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise ValueError("No video frames extracted.")

    return np.stack(frames), fps


def sample_tuning_frames(frames, num_frames=6):
    """Select the initial frames for optimization."""

    if num_frames <= 0:
        raise ValueError("Number of frames must be positive.")

    if len(frames) < num_frames:
        raise ValueError("Insufficient tuning frames.")

    return frames[:num_frames].copy()

def resolve_ffmpeg_binary():
    """Locate a usable ffmpeg executable across PATH, env var, imageio_ffmpeg, and WinGet."""
    import glob
    import os
    import shutil

    env_bin = os.environ.get("FFMPEG_BINARY", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        pattern = str(Path(local_app_data) / "Microsoft" / "WinGet" / "Packages" / "*FFmpeg*" / "*" / "bin" / "ffmpeg.exe")
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]

    raise FileNotFoundError(
        "ffmpeg executable not found. Install ffmpeg, add it to PATH, install "
        "imageio-ffmpeg, or set FFMPEG_BINARY."
    )


def save_video(frames, output_path, fps,
               source_path=None, crf=16, pix_fmt="yuv420p"):
    """Encode THWC RGB float frames in [0, 1] directly via ffmpeg pipe.

    Eliminates the legacy OpenCV ``mp4v`` intermediate re-encoding step that
    heavily attenuated high-frequency blue-channel perturbations.
    """

    import math
    import subprocess

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected THWC RGB frames.")

    fps_val = float(fps)
    if not math.isfinite(fps_val) or fps_val <= 0.0:
        raise ValueError(f"FPS must be finite and positive, got {fps!r}.")

    height, width = frames.shape[1:3]
    ffmpeg_bin = resolve_ffmpeg_binary()

    command = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps_val),
        "-i", "pipe:0",
    ]

    if source_path is not None:
        command += [
            "-i", str(source_path),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:a", "aac",
            "-shortest",
        ]

    if pix_fmt == "yuv420p" and (width % 2 != 0 or height % 2 != 0):
        command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]

    command += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(int(crf)),
        "-pix_fmt", str(pix_fmt),
        "-movflags", "+faststart",
        str(output_path)
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        for frame in frames:
            frame_u8 = np.rint(
                np.clip(frame, 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            process.stdin.write(frame_u8.tobytes())
        process.stdin.close()
        stdout, stderr = process.communicate()
    except Exception:
        process.kill()
        process.wait()
        raise

    if process.returncode != 0:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg encoding failed (code {process.returncode}): {err_text}"
        )

    return str(output_path)
