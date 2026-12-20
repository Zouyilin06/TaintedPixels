from local_paths import WORK_ROOT
from pathlib import Path
import shutil
import json

try:
    from app.protection_service import run_protection
except ImportError:
    from protection_service import run_protection

root = Path(str(WORK_ROOT / 'ravdess-independent'))

videos = sorted((root / "genuine").glob("*.mp4"))

assert len(videos) == 10

for video in videos:

    output = root / "protected" / (
        video.stem + "_protected.mp4"
    )

    print("\nPROTECTING:", video.name, flush=True)

    result = run_protection(video)

    assert result["protection_applied"]
    assert result["frames_processed"] == 125

    shutil.copy2(result["output_path"], output)

    output.with_suffix(".json").write_text(
        json.dumps(result, indent=2)
    )

    print("SAVED:", output.name)

print("INDEPENDENT BATCH PROTECTION COMPLETE")
