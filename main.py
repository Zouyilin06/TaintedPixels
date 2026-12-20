try:
    from app.lipfd_service import run_lipfd
except ImportError:
    from lipfd_service import run_lipfd
import uuid
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool

try:
    from app.detection_service import run_detection
    from app.protection_service import run_protection, PERSON_A_ROOT
except ImportError:
    from detection_service import run_detection
    from protection_service import run_protection, PERSON_A_ROOT

app = FastAPI(
    title="TaintedPixels API",
    description="Deepfake protection and detection research platform",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

MAX_UPLOAD_SIZE = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
}


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "musetalk": "available",
        "detector": "available",
        "protection": "available",
    }


@app.get("/api/experiment-summary")
def experiment_summary():
    import csv

    results_dir = Path(__file__).resolve().parent.parent / "results"

    detector_file = (
        results_dir / "paired_experiment" / "detector_results_full.csv"
    )
    auc_file = results_dir / "roc_auc_summary.csv"

    if not detector_file.is_file() or not auc_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Experiment result CSV files not found",
        )

    try:
        with detector_file.open(newline="", encoding="utf-8") as f:
            detector_rows = list(csv.DictReader(f))

        with auc_file.open(newline="", encoding="utf-8") as f:
            auc_rows = list(csv.DictReader(f))

        if not detector_rows or not auc_rows:
            raise ValueError("Experiment CSV files are empty")

        grouped = {}

        for row in detector_rows:
            detector = row["detector"]
            version = row["version"]
            key = (detector, version)

            if key not in grouped:
                grouped[key] = {
                    "clips": set(),
                    "confidence": [],
                    "fake_rates": [],
                }

            grouped[key]["clips"].add(row["clip"])
            grouped[key]["confidence"].append(
                float(row["mean_fake_confidence"])
            )
            grouped[key]["fake_rates"].append(
                float(row["fake_rate_percent"])
            )

        detector_summary = {}

        for (detector, version), values in grouped.items():
            detector_summary.setdefault(detector, {})
            detector_summary[detector][version] = {
                "videos": len(values["clips"]),
                "mean_fake_confidence": (
                    sum(values["confidence"]) / len(values["confidence"])
                ),
                "mean_fake_rate_percent": (
                    sum(values["fake_rates"]) / len(values["fake_rates"])
                ),
            }

        auc_summary = []

        for row in auc_rows:
            auc_summary.append({
                "comparison": row["comparison"],
                "detector": row["detector"],
                "videos": int(row["videos"]),
                "roc_auc": float(row["roc_auc"]),
                "average_precision": float(row["average_precision"]),
            })

        import statistics

        person_a_results = PERSON_A_ROOT / "results"

        def read_csv_rows(filename):
            path = person_a_results / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing experiment file: {path}"
                )

            with path.open(newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))

        # Visual quality
        visual_rows = read_csv_rows(
            "visual_check/paired_quality_metrics_full.csv"
        )

        visual_summary = {
            "video_pairs": len({
                row["clip"] for row in visual_rows
            }),
            "total_frames": sum(
                int(row["frames"]) for row in visual_rows
            ),
            "mean_psnr": statistics.mean(
                float(row["mean_psnr"]) for row in visual_rows
            ),
            "mean_ssim": statistics.mean(
                float(row["mean_ssim"]) for row in visual_rows
            ),
        }

        # SyncNet exploratory results
        sync_rows = read_csv_rows(
            "syncnet/syncnet_results_full.csv"
        )

        sync_groups = {}

        for row in sync_rows:
            key = (
                row["version"],
                int(row["audio_shift_ms"]),
            )
            sync_groups.setdefault(key, []).append(
                float(row["similarity"])
            )

        sync_summary = []

        for (version, shift), scores in sorted(
            sync_groups.items()
        ):
            sync_summary.append({
                "version": version,
                "audio_shift_ms": shift,
                "mean_similarity": statistics.mean(scores),
                "median_similarity": statistics.median(scores),
                "measurements": len(scores),
            })

        # Optical flow
        flow_rows = read_csv_rows(
            "temporal_check/optical_flow_results.csv"
        )

        flow_metrics = [
            "mean_flow",
            "std_flow",
            "mean_spatial_std",
            "mean_p95_flow",
        ]

        flow_summary = {}

        for version in ("original", "protected"):
            version_rows = [
                row for row in flow_rows
                if row["version"] == version
            ]

            if not version_rows:
                raise ValueError(
                    f"No optical-flow records for {version}"
                )


            flow_summary[version] = {
                metric: statistics.mean(
                    float(row[metric]) for row in version_rows
                )
                for metric in flow_metrics
            }
        return {
            "status": "success",
            "experiment": {
                "video_pairs": len({
                    row["clip"] for row in detector_rows
                }),
                "detector_evaluations": len(detector_rows),
                "detectors": sorted({
                    row["detector"] for row in detector_rows
                }),
                "versions": sorted({
                    row["version"] for row in detector_rows
                }),
            },
            "detector_summary": detector_summary,
            "roc_auc_summary": auc_summary,
            "visual_quality": visual_summary,
            "syncnet_exploratory": {
                "method": "Exploratory evaluation using training-derived checkpoint",
                "results": sync_summary,
            },
            "optical_flow": {
                "results": flow_summary,
                "video_pairs": len({
                    row["clip_id"] for row in flow_rows
                }),
            },
            "protection_effectiveness_verified": False,
        }

    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid experiment data: {exc}",
        ) from exc




@app.get("/api/windows-validation")
def windows_validation():
    import csv

    folder = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "windows_validation"
    )

    def read_csv(name):
        path = folder / name
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Missing validation file: {name}"
            )
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    return {
        "status": "success",
        "environment": "Windows - RTX 4060",
        "ffpp": read_csv("ffpp_validation_summary.csv"),
        "paired": read_csv("paired_statistical_summary.csv"),
        "musetalk_auc": read_csv("ravdess_musetalk_auc.csv"),
        "groups": read_csv("group_summary.csv"),
        "protection_effectiveness_verified": False
    }



@app.get("/api/lipfd-results")
def lipfd_results():
    import csv

    folder = (
        Path(__file__).resolve().parent.parent
        / "results" / "lipfd"
    )

    def read_csv(name):
        path = folder / name

        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Missing LipFD file: {name}"
            )

        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            return list(csv.DictReader(f))

    return {
        "status": "success",
        "detector": "LipFD",
        "role": "Supplementary evaluation",
        "groups": read_csv("group_summary.csv"),
        "statistics": read_csv("statistical_summary.csv"),
        "threshold": 0.5,
        "protection_effectiveness_verified": False
    }


@app.post("/detect")
async def detect_video(
    file: UploadFile = File(...),
    detector: str = Form("npr"),
    frames: int = Form(20),
    batch_size: int = Form(8),
):
    if detector not in ("npr", "deepfake-v2", "lipfd"):
        raise HTTPException(
            status_code=400,
            detail="Detector must be npr, deepfake-v2 or lipfd",
        )

    if frames <= 0 or frames > 200:
        raise HTTPException(
            status_code=400,
            detail="Frames must be between 1 and 200",
        )

    if batch_size <= 0 or batch_size > 32:
        raise HTTPException(
            status_code=400,
            detail="Batch size must be between 1 and 32",
        )

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            total_size = 0

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 500 MB upload limit",
                    )

                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty",
            )

        if detector == "lipfd":
            import cv2

            cap = cv2.VideoCapture(str(temp_path))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            if frame_count != 125 or abs(fps - 25) > 0.01:
                raise HTTPException(
                    status_code=400,
                    detail="LipFD requires a 5-second, 25 FPS video with audio."
                )

            result = await run_in_threadpool(
                run_lipfd,
                temp_path,
            )

            result.pop("status", None)
            result["video"] = file.filename

        else:
            result = await run_in_threadpool(
                run_detection,
                temp_path,
                detector,
                frames,
                batch_size,
            )

        return {
            "task_id": str(uuid.uuid4()),
            "status": "completed",
            "filename": file.filename,
            **result,
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()

        if temp_path and temp_path.exists():
            temp_path.unlink()

@app.post("/protect")
async def protect_video_endpoint(
    file: UploadFile = File(...),
):
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format",
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            total_size = 0

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 500 MB upload limit",
                    )

                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty",
            )

        result = await run_in_threadpool(
            run_protection,
            temp_path,
        )

        return {
            "filename": file.filename,
            "protection_effectiveness_verified": False,
            **result,
        }

    except HTTPException:
        raise

    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Protection failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()

        if temp_path and temp_path.exists():
            temp_path.unlink()

PROTECTED_OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "api_protected"
)


@app.get("/protect/download/{filename}")
def download_protected_video(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename",
        )

    if Path(filename).suffix.lower() != ".mp4":
        raise HTTPException(
            status_code=400,
            detail="Only MP4 files are allowed",
        )

    file_path = (
        PROTECTED_OUTPUT_DIR / filename
    ).resolve()

    if file_path.parent != PROTECTED_OUTPUT_DIR.resolve():
        raise HTTPException(
            status_code=400,
            detail="Invalid file path",
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Protected video not found",
        )

    return FileResponse(
        path=file_path,
        media_type="video/mp4",
        filename=filename,
    )
