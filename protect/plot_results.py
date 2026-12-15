import argparse
import json
import matplotlib.pyplot as plt
from pathlib import Path

from protect.evaluation import evaluate_videos


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--original", required=True)
    parser.add_argument("--modified", required=True)
    parser.add_argument("--label", default="Encoding control")
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    results = evaluate_videos(
        args.original,
        args.modified,
        device=args.device
    )

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    metrics = [
        ("PSNR (dB)", results["psnr"]),
        ("SSIM", results["ssim"]),
        ("V-LPIPS", results["v_lpips"])
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))

    for ax, (name, value) in zip(axes, metrics):

        ax.set_title(name)

        if value is None:
            ax.text(
                0.5, 0.5, "Identical",
                ha="center", va="center"
            )
            continue

        ax.bar([args.label], [value], color="steelblue")

        ax.set_ylim(0, max(value * 1.25, 0.001))

        ax.text(
            0, value,
            f"{value:.4f}",
            ha="center", va="bottom"
        )

    fig.suptitle("Video Quality Evaluation")

    plt.tight_layout()

    plt.savefig(
        output_dir / "quality_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    results["label"] = args.label

    with open(
        output_dir / "quality_results.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))
    print("Quality visualization saved successfully.")


if __name__ == "__main__":
    main()

