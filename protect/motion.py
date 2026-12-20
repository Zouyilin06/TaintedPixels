import cv2
import numpy as np


def compute_optical_flow(previous_frame, current_frame, downscale=0.5):
    """Estimate motion between two RGB video frames.

    Runs Farneback flow at ``downscale`` resolution when < 1.0 to reduce
    noise and compute time, then rescales vectors back to full resolution.
    """

    if previous_frame.shape != current_frame.shape:
        raise ValueError("Frame shapes must match.")

    if not (0.0 < downscale <= 1.0):
        raise ValueError("downscale must be in (0, 1].")

    height, width = previous_frame.shape[:2]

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

    if downscale < 1.0 and min(height, width) >= 64:
        small_w = max(32, int(round(width * downscale)))
        small_h = max(32, int(round(height * downscale)))
        prev_in = cv2.resize(previous_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        curr_in = cv2.resize(current_gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        scale_x = width / float(small_w)
        scale_y = height / float(small_h)
    else:
        prev_in = previous_gray
        curr_in = current_gray
        scale_x = 1.0
        scale_y = 1.0

    flow = cv2.calcOpticalFlowFarneback(
        prev_in,
        curr_in,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    if flow.shape[0] != height or flow.shape[1] != width:
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[:, :, 0] *= scale_x
        flow[:, :, 1] *= scale_y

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
