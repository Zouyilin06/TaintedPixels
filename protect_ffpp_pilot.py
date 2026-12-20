from local_paths import WORK_ROOT
from pathlib import Path
import shutil
import json
try:
    from app.protection_service import run_protection
except ImportError:
    from protection_service import run_protection

root = Path(str(WORK_ROOT / 'ffpp-pilot'))

for i in range(2, 6):

    name = f"ffpp_{i:03d}"

    source = root / "genuine" / f"{name}.mp4"
    output = root / "protected" / f"{name}_protected.mp4"

    print(f"\n===== PROTECTING {name} =====")

    result = run_protection(source)

    assert result["protection_applied"]
    assert result["frames_processed"] == 125

    shutil.copy2(result["output_path"], output)

    report = output.with_suffix(".json")
    report.write_text(json.dumps(result, indent=2))

    print("SAVED:", output)

print("FFPP BATCH PROTECTION COMPLETE")
