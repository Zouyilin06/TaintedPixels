import argparse
import json
import time
from pathlib import Path

import yaml
from protect.pipeline import protect_video
from protect.video import load_video, save_video


def main():

    parser = argparse.ArgumentParser(
        description="TaintedPixels video pipeline"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("Configuration loaded.")
    print("Loading video:", args.input)

    frames, fps = load_video(args.input)

    print("Frames:", frames.shape)
    print("FPS:", fps)

    output_frames, protection_report = protect_video(
    frames, config
    )

    video_cfg = config.get("video", {})
    save_video(
        output_frames,
        args.output,
        fps,
        source_path=args.input,
        crf=video_cfg.get("crf", 16),
        pix_fmt=video_cfg.get("pix_fmt", "yuv420p"),
    )

    result = {
        "input": args.input,
        "output": args.output,
        "frames": len(frames),
        "fps": float(fps),
        "processing_time_seconds": round(
            time.perf_counter() - start, 4
        ),
    }
    result.update(protection_report)

    report_path = Path(args.output).with_suffix(".json")

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print(json.dumps(result, indent=4))
    print("CLI pipeline completed.")


if __name__ == "__main__":
    main()
