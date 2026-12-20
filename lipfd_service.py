from local_paths import WORK_ROOT
import json
import os
import subprocess
import tempfile
from pathlib import Path

try:
    from app.detection_service import _INFERENCE_LOCK
except ImportError:
    import threading
    try:
        from detection_service import _INFERENCE_LOCK
    except ImportError:
        _INFERENCE_LOCK = threading.Lock()

LIPFD_ROOT = Path(str(WORK_ROOT / 'LipFD'))

LIPFD_PYTHON = Path(
    str(WORK_ROOT / '.venv-lipfd/Scripts/python.exe')
)

TEMP_ROOT = Path(str(WORK_ROOT / 'temp'))


def run_lipfd(video_path):

    video_path = Path(video_path).resolve()

    if not LIPFD_PYTHON.is_file():
        raise RuntimeError("LipFD environment missing")

    script = LIPFD_ROOT / "detect_video.py"

    if not script.is_file():
        raise RuntimeError("LipFD inference script missing")

    TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()

    env["TEMP"] = str(TEMP_ROOT)
    env["TMP"] = str(TEMP_ROOT)
    env["TORCH_HOME"] = str(WORK_ROOT / 'cache/torch')
    env["HF_HOME"] = str(WORK_ROOT / 'cache/huggingface')

    with tempfile.TemporaryDirectory(
        dir=TEMP_ROOT
    ) as folder:

        output = Path(folder) / "result.json"

        command = [
            str(LIPFD_PYTHON),
            str(script),
            "--video", str(video_path),
            "--output", str(output)
        ]

        with _INFERENCE_LOCK:
            completed = subprocess.run(
                command,
                cwd=str(LIPFD_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300
            )

        if completed.returncode != 0:
            print(completed.stderr)
            raise RuntimeError("LipFD inference failed")

        result = json.loads(
            output.read_text(encoding="utf-8")
        )

        result["prediction"] = (
            "Fake detected"
            if result["mean_fake_score"] >= 0.5
            else "Below detection threshold"
        )

        return result
