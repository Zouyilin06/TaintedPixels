import cv2
import numpy as np


def compute_optical_flow(previous_frame, current_frame):
    """Estimate motion between two RGB video frames."""

    if previous_frame.shape != current_frame.shape:
        raise ValueError("Frame shapes must match.")

    previous = np.clip(
        previous_frame * 255, 0, 255
    ).astype(np.uint8)

    current = np.clip(
        current_frame * 255, 0, 255
    ).astype(np.uint8)

    previous_gray = cv2.cvtColor(
        previous, cv2.COLOR_RGB2GRAY
    )

    current_gray = cv2.cvtColor(
        current, cv2.COLOR_RGB2GRAY
    )

    flow = cv2.calcOpticalFlowFarneback(
        previous_gray,
        current_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    return flow


def motion_magnitude(flow):
    """Calculate motion magnitude for each pixel."""

    return np.linalg.norm(flow, axis=-1)


def motion_summary(flow):
    """Return basic motion statistics."""

    magnitude = motion_magnitude(flow)

    return {
        "mean_motion": float(magnitude.mean()),
        "max_motion": float(magnitude.max()),
        "median_motion": float(np.median(magnitude))
    }
