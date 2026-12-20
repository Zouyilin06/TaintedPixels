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

    count = max(1, int(len(ranked) * ratio)) if ranked else 0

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
                seed=42, orientation="vertical",
                mask_smooth_sigma=2.0):
    """Construct the initial structured spatial prior with global phase coherence."""

    mask = high_frequency_mask(frame, sigma=sigma)

    height, width = mask.shape
    eff_patch = min(int(patch_size), height, width)
    if eff_patch <= 0:
        raise ValueError("Frame dimensions must be positive.")
    eff_stride = min(int(stride), max(1, eff_patch // 2))

    patches = extract_patches(
        mask, eff_patch, eff_stride
    )

    selected = select_patches(patches, ratio)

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
    # For period=4.0, phase=pi/4 (or 5*pi/4) is an eigenfunction of 2x2 yuv420p
    # chroma subsampling ([+0.707, +0.707, -0.707, -0.707]), maximizing retention.
    if abs(period - 4.0) < 1e-3:
        global_phase = float(rng.choice([np.pi / 4.0, 5.0 * np.pi / 4.0]))
    elif abs(period - 2.0) < 1e-3:
        global_phase = float(rng.choice([np.pi / 2.0, 3.0 * np.pi / 2.0]))
    else:
        global_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Smooth overlapping patch boundaries
    window = np.outer(
        np.hanning(eff_patch),
        np.hanning(eff_patch)
    ).astype(np.float32)

    for y, x, score in selected:

        if orientation == "vertical":
            local_phase = float((2.0 * np.pi / period) * x + global_phase)
        else:
            local_phase = float((2.0 * np.pi / period) * y + global_phase)

        pattern = periodic_pattern(
            eff_patch,
            period=period,
            phase=local_phase,
            orientation=orientation,
        )

        region = np.s_[
            y:y + eff_patch,
            x:x + eff_patch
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

    # Apply smoothed texture envelope so high-frequency edges do not modulate
    # the period-4 carrier back up to Nyquist (period=2), which yuv420p destroys.
    if mask_smooth_sigma and mask_smooth_sigma > 0:
        env = cv2.GaussianBlur(
            mask, (0, 0), sigmaX=float(mask_smooth_sigma)
        )
        scale = float(np.percentile(env, 99.0))
        if scale <= 1e-8:
            scale = float(env.max())
        env = np.clip(env / (scale + 1e-8), 0.0, 1.0)
        envelope = (0.25 + 0.75 * env).astype(np.float32)
        prior = np.where(weights > 1e-8, prior * envelope, 0.0)
    else:
        prior *= mask

    return prior.astype(np.float32)
