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

def save_video(frames, output_path, fps,
               source_path=None):

    import subprocess
    import tempfile

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected THWC RGB frames.")

    height, width = frames.shape[1:3]

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir) / "video.mp4"

        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Cannot open video writer.")

        try:
            for frame in frames:

                frame = np.rint(
                    np.clip(frame, 0, 1) * 255
                ).astype(np.uint8)

                writer.write(
                    cv2.cvtColor(
                        frame, cv2.COLOR_RGB2BGR
                    )
                )

        finally:
            writer.release()

        command = [
            "ffmpeg", "-y",
            "-i", str(temp_path)
        ]

        if source_path is not None:

            command += [
                "-i", str(source_path),
                "-map", "0:v:0",
                "-map", "1:a:0?"
            ]

        command += [
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(output_path)
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True
        )

    return str(output_path)
