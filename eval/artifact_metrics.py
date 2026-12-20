"""Asymmetric visibility and forgery artifact-amplification metrics.

Evaluates TaintedPixels' core hypothesis directly:
  1. Source invisibility: ``source`` vs ``protected`` should remain subtle.
  2. Forgery amplification: ``direct_fake`` vs ``protected_fake`` should show
     amplified stripe, chroma, and perceptual distortion relative to source
     perturbation (and relative to ``control_fake`` when provided to isolate
     codec re-encoding effects).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _blue_chroma_rgb(frames):
    """Compute normalized blue-difference chroma from RGB float frames in [0, 1]."""
    r = frames[..., 0]
    g = frames[..., 1]
    b = frames[..., 2]
    return -0.168736 * r - 0.331264 * g + 0.5 * b


def _mse_to_psnr(mse):
    if mse <= 0.0:
        return float("inf")
    return float(-10.0 * np.log10(mse))


def _load_rgb_frames(video_path, max_frames=None):
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            frames.append(rgb)
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No readable frames in video: {path}")

    return np.stack(frames, axis=0)


def compute_frame_artifact_stats(reference_frames, target_frames, region_mask=None):
    """Compute visual, stripe, chroma, and temporal artifact stats between THWC RGB clips."""
    ref = np.asarray(reference_frames, dtype=np.float32)
    tgt = np.asarray(target_frames, dtype=np.float32)

    if ref.ndim != 4 or tgt.ndim != 4 or ref.shape[-1] != 3 or tgt.shape[-1] != 3:
        raise ValueError("Expected THWC RGB arrays.")

    count = min(len(ref), len(tgt))
    ref = ref[:count]
    tgt = tgt[:count]

    if ref.shape[1:3] != tgt.shape[1:3]:
        raise ValueError(f"Spatial shape mismatch: {ref.shape[1:3]} vs {tgt.shape[1:3]}")

    diff = tgt - ref
    sq_diff = diff ** 2
    mse = float(np.mean(sq_diff))
    psnr = _mse_to_psnr(mse)

    blue_diff = diff[..., 2]
    blue_mse = float(np.mean(blue_diff ** 2))
    blue_psnr = _mse_to_psnr(blue_mse)

    chroma_diff = _blue_chroma_rgb(tgt) - _blue_chroma_rgb(ref)
    row_coherence = float(np.mean(np.abs(np.mean(chroma_diff, axis=2))))
    col_coherence = float(np.mean(np.abs(np.mean(chroma_diff, axis=1))))
    stripe_coherence = max(row_coherence, col_coherence)
    local_chroma = float(np.mean(np.abs(chroma_diff)))
    mean_chroma_shift = float(np.mean(np.abs(np.mean(chroma_diff, axis=(1, 2)))))

    h_grad = float(np.mean(np.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :])))
    v_grad = float(np.mean(np.abs(diff[:, 1:, :, :] - diff[:, :-1, :, :])))
    stripe_visibility = 0.5 * (h_grad + v_grad)

    if count >= 2:
        temporal_diff = diff[1:] - diff[:-1]
        temporal_flicker = float(np.mean(np.abs(temporal_diff)))
    else:
        temporal_flicker = 0.0

    stats = {
        "frames": int(count),
        "mse": mse,
        "psnr_db": psnr,
        "blue_mse": blue_mse,
        "blue_psnr_db": blue_psnr,
        "mean_abs_blue_delta": float(np.mean(np.abs(blue_diff))),
        "row_coherence": row_coherence,
        "col_coherence": col_coherence,
        "stripe_coherence": stripe_coherence,
        "local_chroma": local_chroma,
        "stripe_score": stripe_coherence + local_chroma,
        "mean_chroma_shift": mean_chroma_shift,
        "stripe_visibility": stripe_visibility,
        "temporal_flicker": temporal_flicker,
    }

    if region_mask is not None:
        mask = np.asarray(region_mask, dtype=np.float32)
        if mask.ndim == 2:
            mask = mask[None, :, :]
        mask_bool = mask >= 0.5
        if np.any(mask_bool):
            region_sq = np.mean(sq_diff, axis=-1)
            region_mse = float(np.mean(region_sq[:, mask_bool[0]] if mask_bool.shape[0] == 1 else region_sq[mask_bool]))
            stats["region_mse"] = region_mse
            stats["region_psnr_db"] = _mse_to_psnr(region_mse)

    return stats


def evaluate_asymmetric_artifacts(
    source_frames,
    protected_frames,
    direct_fake_frames,
    protected_fake_frames,
    control_fake_frames=None,
    region_mask=None,
    eps=1e-8,
):
    """Compare source-side invisibility against forgery-side artifact amplification."""
    source_stats = compute_frame_artifact_stats(
        source_frames, protected_frames, region_mask=region_mask
    )
    forgery_stats = compute_frame_artifact_stats(
        direct_fake_frames, protected_fake_frames, region_mask=region_mask
    )

    result = {
        "source_vs_protected": source_stats,
        "direct_fake_vs_protected_fake": forgery_stats,
        "stripe_amplification_ratio": float(
            forgery_stats["stripe_visibility"] / (source_stats["stripe_visibility"] + eps)
        ),
        "chroma_amplification_ratio": float(
            forgery_stats["local_chroma"] / (source_stats["local_chroma"] + eps)
        ),
        "mse_amplification_ratio": float(
            forgery_stats["mse"] / (source_stats["mse"] + eps)
        ),
        "flicker_delta": float(
            forgery_stats["temporal_flicker"] - source_stats["temporal_flicker"]
        ),
    }

    if control_fake_frames is not None:
        control_stats = compute_frame_artifact_stats(
            direct_fake_frames, control_fake_frames, region_mask=region_mask
        )
        result["direct_fake_vs_control_fake"] = control_stats
        result["net_stripe_over_control"] = float(
            forgery_stats["stripe_visibility"] - control_stats["stripe_visibility"]
        )
        result["net_chroma_over_control"] = float(
            forgery_stats["local_chroma"] - control_stats["local_chroma"]
        )
        result["net_mse_over_control"] = float(
            forgery_stats["mse"] - control_stats["mse"]
        )

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--protected", type=Path, required=True)
    parser.add_argument("--direct-fake", type=Path, required=True)
    parser.add_argument("--protected-fake", type=Path, required=True)
    parser.add_argument("--control-fake", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    source = _load_rgb_frames(args.source, args.max_frames)
    protected = _load_rgb_frames(args.protected, args.max_frames)
    direct_fake = _load_rgb_frames(args.direct_fake, args.max_frames)
    protected_fake = _load_rgb_frames(args.protected_fake, args.max_frames)
    control_fake = (
        _load_rgb_frames(args.control_fake, args.max_frames)
        if args.control_fake is not None
        else None
    )

    result = evaluate_asymmetric_artifacts(
        source_frames=source,
        protected_frames=protected,
        direct_fake_frames=direct_fake,
        protected_fake_frames=protected_fake,
        control_fake_frames=control_fake,
    )

    payload = json.dumps(result, indent=2)
    print(payload)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
