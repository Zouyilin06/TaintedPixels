import cv2
import numpy as np


def high_frequency_mask(frame, sigma=1.0, xi=1e-8, norm_percentile=99.0):
    """Extract normalized high-frequency information
    from the blue channel of an RGB frame using robust percentile scaling.
    """

    # Extract blue channel
    blue = frame[:, :, 2].astype(np.float32)

    # Apply Gaussian smoothing
    blurred = cv2.GaussianBlur(
        blue, (0, 0), sigmaX=sigma
    )

    # Calculate high-frequency residual
    residual = np.abs(blue - blurred)

    # Normalize robustly to [0, 1] so a single sharp edge does not crush the frame
    scale = float(np.percentile(residual, norm_percentile))
    if scale <= xi:
        scale = float(residual.max())

    mask = np.clip(residual / (scale + xi), 0.0, 1.0)

    return mask.astype(np.float32)
def extract_patches(mask, patch_size=96, stride=32):
    """Extract overlapping patches and calculate their scores."""

    height, width = mask.shape
    patches = []

    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):

            patch = mask[
                y:y + patch_size,
                x:x + patch_size
            ]

            score = float(np.mean(patch))

            patches.append((y, x, score))

    return patches


def select_patches(patches, ratio=0.8):
    """Select patches with the highest frequency scores."""

    if not 0 < ratio <= 1:
        raise ValueError("Ratio must be in (0, 1].")

    ranked = sorted(
        patches,
        key=lambda p: p[2],
        reverse=True
    )

    count = int(len(ranked) * ratio)

    return ranked[:count]
def periodic_pattern(patch_size=96, period=4.0,
                     phase=0.0, orientation="vertical"):
    """Generate a local sinusoidal stripe pattern."""

    if patch_size <= 0 or period <= 0:
        raise ValueError("Invalid patch size or period.")

    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f"Orientation must be 'vertical' or 'horizontal', got {orientation!r}."
        )

    u = np.arange(patch_size, dtype=np.float32)

    stripe = np.sin(
        (2.0 * np.pi / period) * u + phase
    )

    if orientation == "vertical":
        pattern = np.tile(stripe, (patch_size, 1))
    else:
        pattern = np.tile(stripe[:, None], (1, patch_size))

    return pattern.astype(np.float32)


def build_prior(frame, sigma=1.0,
                patch_size=96, stride=32,
                period=4.0, ratio=0.8,
                seed=42, orientation="vertical"):
    """Construct the initial structured spatial prior with global phase coherence."""

    mask = high_frequency_mask(frame, sigma=sigma)

    patches = extract_patches(
        mask, patch_size, stride
    )

    selected = select_patches(patches, ratio)

    height, width = mask.shape

    prior = np.zeros(
        (height, width), dtype=np.float32
    )

    weights = np.zeros_like(prior)

    rng = np.random.default_rng(seed)

    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f"Orientation must be 'vertical' or 'horizontal', got {orientation!r}."
        )

    # Use a single global phase and global coordinates across overlapping patches
    # so Hann-windowed overlaps add constructively instead of canceling out.
    if abs(period - 2.0) < 1e-3:
        global_phase = float(rng.choice([np.pi / 2.0, 3.0 * np.pi / 2.0]))
    else:
        global_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Smooth overlapping patch boundaries
    window = np.outer(
        np.hanning(patch_size),
        np.hanning(patch_size)
    ).astype(np.float32)

    for y, x, score in selected:

        if orientation == "vertical":
            local_phase = float((2.0 * np.pi / period) * x + global_phase)
        else:
            local_phase = float((2.0 * np.pi / period) * y + global_phase)

        pattern = periodic_pattern(
            patch_size,
            period=period,
            phase=local_phase,
            orientation=orientation,
        )

        region = np.s_[
            y:y + patch_size,
            x:x + patch_size
        ]

        prior[region] += pattern * window
        weights[region] += window

    # Normalize overlapping regions
    prior = np.divide(
        prior,
        weights,
        out=np.zeros_like(prior),
        where=weights > 1e-8
    )

    # Apply texture weighting
    prior *= mask

    return prior.astype(np.float32)
