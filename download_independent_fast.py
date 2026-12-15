from local_paths import WORK_ROOT
from pathlib import Path
from remotezip import RemoteZip
import shutil
import csv

root = Path(str(WORK_ROOT / 'ravdess-independent'))

for folder in [
    "raw", "genuine", "audio",
    "protected", "forged", "results"
]:
    (root / folder).mkdir(parents=True, exist_ok=True)

actors = [2, 3, 5, 6, 7]

patterns = [
    "01-01-03-01-02-02",
    "01-01-06-01-01-02"
]

proxy = {
    "http": "http://127.0.0.1:10090",
    "https": "http://127.0.0.1:10090"
}

rows = []

for actor in actors:

    actor_id = f"{actor:02d}"

    url = (
        "https://zenodo.org/records/1188976/files/"
        f"Video_Speech_Actor_{actor_id}.zip?download=1"
    )

    print("\nCONNECTING TO ACTOR:", actor_id, flush=True)

    with RemoteZip(
        url,
        proxies=proxy,
        timeout=120
    ) as archive:

        for pattern in patterns:

            filename = f"{pattern}-{actor_id}.mp4"

            matches = [
                member for member in archive.namelist()
                if Path(member).name == filename
            ]

            assert len(matches) == 1, filename

            member = matches[0]

            destination = root / "raw" / filename

            size = archive.getinfo(member).file_size

            print(
                "DOWNLOADING:", filename,
                f"({size / 1024**2:.2f} MB)",
                flush=True
            )

            if not destination.exists() or destination.stat().st_size != size:

                temporary = destination.with_suffix(".part")

                with archive.open(member) as src:
                    with temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

                assert temporary.stat().st_size == size

                temporary.replace(destination)

            clip_id = f"test_{len(rows)+1:03d}"

            rows.append({
                "clip_id": clip_id,
                "actor_id": actor_id,
                "source_file": filename,
                "source_url": url
            })

            print("SAVED:", clip_id, flush=True)

with (root / "manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)

assert len(rows) == 10

print("\nFAST DOWNLOAD COMPLETE")
