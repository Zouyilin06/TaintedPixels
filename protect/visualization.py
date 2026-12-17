import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from protect.video import load_video


def main():

    frames, fps = load_video(
        "data/processed/clip_001.mp4"
    )

    images = [
        ("Original Frame", frames[0]),
        ("Face Mask", plt.imread("data/face_mask_preview.png")),
        ("High-Frequency Mask", plt.imread("data/high_frequency_preview.png")),
        ("Periodic Pattern", plt.imread("data/periodic_preview.png")),
        ("Structured Prior", plt.imread("data/prior_preview.png")),
        ("Face-Aware Allocation", plt.imread("data/allocated_preview.png"))
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for ax, (title, image) in zip(axes.flat, images):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        "TaintedPixels — Intermediate Components",
        fontsize=18
    )

    plt.tight_layout()

    Path("outputs").mkdir(exist_ok=True)

    plt.savefig(
        "outputs/component_visualization.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Visualization saved successfully.")

    plt.show()


if __name__ == "__main__":
    main()