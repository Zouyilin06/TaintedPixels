import sys
import uuid
import yaml
from pathlib import Path

try:
    from app.detection_service import _INFERENCE_LOCK
except ImportError:
    import threading
    try:
        from detection_service import _INFERENCE_LOCK
    except ImportError:
        _INFERENCE_LOCK = threading.Lock()

PERSON_A_ROOT = Path(__file__).resolve().parent

# Ensure Python imports Person A's actual protection package.
sys.path.insert(0, str(PERSON_A_ROOT))

from protect.pipeline import protect_video
from protect.video import load_video, save_video


CONFIG_PATH = PERSON_A_ROOT / "configs" / "default.yaml"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "api_protected"


def run_protection(video_path: Path):
    if not video_path.is_file():
        raise FileNotFoundError(str(video_path))

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Protection config not found: {CONFIG_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    task_id = str(uuid.uuid4())
    output_path = OUTPUT_DIR / f"{task_id}_protected.mp4"

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Share the detector lock to avoid simultaneous GPU inference
    # and protection optimization.
    with _INFERENCE_LOCK:
        frames, fps = load_video(video_path)

        output_frames, report = protect_video(frames, config)

        video_cfg = config.get("video", {})
        save_video(
            output_frames,
            output_path,
            fps,
            source_path=video_path,
            crf=video_cfg.get("crf", 16),
            pix_fmt=video_cfg.get("pix_fmt", "yuv420p"),
        )

    return {
        "task_id": task_id,
        "status": "completed",
        "output_filename": output_path.name,
        "output_path": str(output_path),
        "frames_processed": len(frames),
        "fps": float(fps),
        **report,
    }
