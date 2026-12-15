import os
from pathlib import Path

WORK_ROOT = Path(
    os.environ.get(
        "TP_WORK_ROOT",
        str(Path.home() / "Documents" / "FOLDER D" / "tp-work")
    )
)

