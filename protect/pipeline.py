import cv2
import numpy as np
import torch

from protect.video import sample_tuning_frames
from protect.face_mask import (
    detect_face_box,
    generate_face_mask,
    spatial_weight_map,
    allocate_perturbation
)
from protect.perturbation import build_prior

from protect.losses import (
    combined_objective,
    disruption_loss,
    structural_loss,
    visibility_loss,
    estimate_visibility_budgets
)

from protect.optimization import (
    refine_parameters,
    apply_blue_perturbation,
    project_perturbation
)

from protect.motion import (
    compute_optical_flow,
    motion_magnitude
)


def resolve_device(config):

    device = config.get("environment", {}).get("device", "auto")

    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(device)


def normalize_motion_scale(magnitude, gamma=0.35, percentile=95.0, min_denom=1.0):
    """Robustly normalize optical flow magnitude into a spatial scale map."""
    denom = max(float(np.percentile(magnitude, percentile)), float(min_denom))
    normalized = np.clip(magnitude / denom, 0.0, 1.0)
    return (1.0 + gamma * normalized).astype(np.float32)


def _shift_delta(delta, dx, dy, align=1):
    """Translate 2D perturbation map by integer (dx, dy) pixels.

    Using exact integer slicing avoids bilinear interpolation blur that
    attenuates period-4 stripes and causes subpixel flicker across frames.
    Setting ``align=2`` snaps shifts to the 2x2 YUV 4:2:0 chroma block grid
    so phase=pi/4 period-4 stripes never cancel to zero on odd-pixel shifts.
    """
    step = max(1, int(align))
    ix = int(round(float(dx) / step)) * step
    iy = int(round(float(dy) / step)) * step
    if ix == 0 and iy == 0:
        return delta

    height, width = delta.shape
    out = np.zeros_like(delta)

    src_x0 = max(0, -ix)
    src_x1 = min(width, width - ix)
    src_y0 = max(0, -iy)
    src_y1 = min(height, height - iy)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return out

    dst_x0 = max(0, ix)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = max(0, iy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    out[dst_y0:dst_y1, dst_x0:dst_x1] = delta[src_y0:src_y1, src_x0:src_x1]
    return out


def _is_valid_face_transition(prev_box, new_box, height, width):
    """Reject sudden outlier face-box jumps or implausible size changes."""
    if prev_box is None or new_box is None:
        return new_box is not None
    px, py, pw, ph = prev_box
    nx, ny, nw, nh = new_box
    pcx, pcy = px + pw / 2.0, py + ph / 2.0
    ncx, ncy = nx + nw / 2.0, ny + nh / 2.0
    jump = float(np.hypot(ncx - pcx, ncy - pcy))
    if jump > 0.25 * min(height, width):
        return False
    prev_area = max(float(pw * ph), 1.0)
    new_area = max(float(nw * nh), 1.0)
    area_ratio = new_area / prev_area
    return 0.4 <= area_ratio <= 2.5


def protect_video(frames, config, lpips_model=None):

    device = resolve_device(config)

    p = config["protection"]
    o = config["optimization"]

    epsilon = float(p["epsilon"])
    alpha = float(p.get("alpha", 3.5))
    target_scale = float(p.get("target_scale", 0.55))
    s_in = float(p.get("s_in", 12.0))
    s_out = float(p.get("s_out", 0.8))
    stripe_period = float(p.get("stripe_period", 4.0))
    orientation = str(p.get("orientation", "vertical"))
    motion_gamma = float(p.get("motion_gamma", 0.35))

    lambda_d = float(o.get("lambda_d", 3.0))
    lambda_s = float(o.get("lambda_s", 2.0))
    lambda_v = float(o.get("lambda_v", 1.0))
    adaptive_budgets = bool(o.get("adaptive_budgets", True))
    use_coordinate_descent = bool(o.get("coordinate_descent", True))
    configured_lr = float(o.get("learning_rate", 0.002))
    peak_budget = float(p.get("peak_budget", 0.032))

    ablation = config.get("ablation", {})
    use_face = ablation.get("face_allocation", True)
    use_motion = ablation.get("motion_scaling", True)
    use_visibility = ablation.get("visibility_loss", True)

    print("Using device:", device)

    n_tune = min(int(o["tuning_frames"]), len(frames))
    tuning_frames = sample_tuning_frames(
        frames, n_tune
    )

    targets = []
    face_masks = []
    tuning_centers = []
    last_box = None

    print("Constructing spatial priors...")

    for frame in tuning_frames:

        prior = build_prior(
            frame,
            sigma=p["gaussian_sigma"],
            patch_size=p["patch_size"],
            stride=p["patch_stride"],
            period=stripe_period,
            seed=config["project"]["seed"],
            orientation=orientation,
        )

        box = detect_face_box(frame, fallback_box=last_box)
        if box is not None:
            last_box = box
            x, y, w, h = box
            tuning_centers.append((x + w / 2.0, y + h / 2.0))

        mask = generate_face_mask(frame, face_box=box)
        face_masks.append(mask)

        allocated = allocate_perturbation(
            prior,
            mask if use_face else np.zeros_like(mask),
            s_in=s_in,
            s_out=s_out,
            alpha=alpha,
        )

        targets.append(allocated / 255.0)

    target = np.mean(targets, axis=0) * target_scale
    mean_mask = np.mean(face_masks, axis=0).astype(np.float32)

    if tuning_centers:
        ref_center = (
            float(np.mean([c[0] for c in tuning_centers])),
            float(np.mean([c[1] for c in tuning_centers])),
        )
    else:
        ref_center = None

    # Continuous face-aware weighting map (avoids collapsing face allocation to binary {0, 1})
    if use_face:
        w_map = spatial_weight_map(mean_mask, s_in=s_in, s_out=s_out)
    else:
        w_map = np.full_like(mean_mask, s_out, dtype=np.float32)

    w_norm = w_map / (float(w_map.mean()) + 1e-8)

    target_t = torch.from_numpy(target).to(
        device=device, dtype=torch.float32
    )[None, None]

    target_t = project_perturbation(
        target_t, epsilon
    )

    support_mask = (target_t.abs() > 1e-8).float()
    if support_mask.sum().item() == 0:
        raise RuntimeError("Empty spatial prior.")

    weight_t = torch.from_numpy(w_norm).to(
        device=device, dtype=torch.float32
    )[None, None]
    support_weights = support_mask * weight_t

    ref_energy = disruption_loss(target_t, support_weights).detach().clamp_min(1e-5)
    target_rms = float(torch.sqrt(ref_energy).item())
    eff_lr = min(configured_lr, max(0.15 * target_rms, 5e-4))

    original = torch.from_numpy(
        tuning_frames
    ).permute(0, 3, 1, 2).to(device)

    if lpips_model is None:
        import lpips
        print("Loading LPIPS model...")
        model = lpips.LPIPS(
            net="alex"
        ).to(device).eval()
    else:
        model = lpips_model.to(device).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Use the continuous soft face mask (not a hard binary cutoff) so Adam
    # cannot cheat by spiking unpenalized pixels right outside a hard boundary.
    if use_face and float(mean_mask.max()) >= 0.3:
        vis_region_mask = torch.from_numpy(
            mean_mask.astype(np.float32)
        ).to(device)[None, None]
    else:
        vis_region_mask = None

    if adaptive_budgets:
        stripe_budget, cast_budget, perceptual_budget = estimate_visibility_budgets(
            original,
            stripe_ratio=float(p.get("stripe_budget_ratio", 0.15)),
            cast_ratio=float(p.get("cast_budget_ratio", 0.05)),
            perceptual_budget=float(p.get("perceptual_budget", 0.01)),
            region_mask=vis_region_mask,
        )
    else:
        stripe_budget = float(p.get("stripe_budget", 0.012))
        cast_budget = float(p.get("cast_budget", 0.005))
        perceptual_budget = float(p.get("perceptual_budget", 0.01))

    # Scale visibility penalty to match ref_energy so it smoothly bounds
    # face-region amplitude without collapsing the prior to zero.
    vis_scale = float(ref_energy.item()) * float(o.get("visibility_scale_factor", 1.5))

    def loss_components(delta):

        modified = apply_blue_perturbation(
            original, delta
        )

        disruption = disruption_loss(
            delta, support_weights
        )

        structural = structural_loss(
            delta, target_t, support_weights
        )

        visibility = visibility_loss(
            original,
            modified,
            stripe_budget=stripe_budget,
            cast_budget=cast_budget,
            perceptual_budget=perceptual_budget,
            lpips_model=model,
            region_mask=vis_region_mask,
            peak_budget=peak_budget,
        ) * vis_scale

        return disruption, structural, visibility if use_visibility else visibility * 0.0

    print("Starting optimization...")

    optimized, history = refine_parameters(
        initial=target_t,
        loss_components=loss_components,
        epsilon=epsilon,
        steps=o["max_steps"],
        lr=eff_lr,
        lambda_d=lambda_d,
        lambda_s=lambda_s,
        lambda_v=lambda_v,
        ref_energy=ref_energy,
        use_cosine_decay=True,
    )

    with torch.no_grad():
        def eval_obj(cand):
            d, s, v = loss_components(cand)
            return float(
                combined_objective(
                    d, s, v,
                    lambda_d=lambda_d,
                    lambda_s=lambda_s,
                    lambda_v=lambda_v,
                    ref_energy=ref_energy,
                ).item()
            )

        best_loss = eval_obj(optimized)

        if use_coordinate_descent:
            best_cand = optimized
            for mult in (0.75, 0.9, 1.0, 1.1, 1.25):
                cand = project_perturbation(optimized * mult, epsilon)
                cand_loss = eval_obj(cand)
                if cand_loss < best_loss:
                    best_loss = cand_loss
                    best_cand = cand
            optimized = best_cand

        denom = (optimized.norm() * target_t.norm()).clamp_min(1e-12)
        cosine_to_target = float((optimized * target_t).sum().div(denom).item())

    delta = optimized.squeeze().cpu().numpy().astype(np.float32)

    # Diagnostic energy concentration in face vs. background
    face_region = mean_mask >= 0.5
    bg_region = mean_mask < 0.1
    face_rms = float(np.sqrt(np.mean(delta[face_region] ** 2))) if np.any(face_region) else 0.0
    bg_rms = float(np.sqrt(np.mean(delta[bg_region] ** 2))) if np.any(bg_region) else 0.0
    face_to_bg_ratio = float(face_rms / (bg_rms + 1e-12)) if bg_rms > 0 else 0.0

    print("Deploying perturbation to video...")

    output = frames.copy()

    tracked_box = last_box
    smooth_center = ref_center
    max_shift = max(16.0, 0.25 * min(delta.shape))

    pix_fmt = str(config.get("video", {}).get("pix_fmt", "yuv420p"))
    shift_align = 2 if (pix_fmt == "yuv420p" and abs(stripe_period - 4.0) < 1e-3) else 1

    for i in range(len(frames)):

        if ref_center is not None and i >= len(tuning_frames):
            new_box = detect_face_box(frames[i], fallback_box=None)
            if new_box is not None and _is_valid_face_transition(
                tracked_box, new_box, frames.shape[1], frames.shape[2]
            ):
                tracked_box = new_box
                cx, cy = new_box[0] + new_box[2] / 2.0, new_box[1] + new_box[3] / 2.0
                if smooth_center is None:
                    smooth_center = (cx, cy)
                else:
                    smooth_center = (
                        0.7 * smooth_center[0] + 0.3 * cx,
                        0.7 * smooth_center[1] + 0.3 * cy,
                    )
            if smooth_center is not None:
                dx = float(np.clip(smooth_center[0] - ref_center[0], -max_shift, max_shift))
                dy = float(np.clip(smooth_center[1] - ref_center[1], -max_shift, max_shift))
                frame_delta = _shift_delta(delta, dx, dy, align=shift_align)
            else:
                frame_delta = delta
        else:
            frame_delta = delta

        if i == 0 or not use_motion:
            scale = 1.0
        else:
            flow = compute_optical_flow(
                frames[i - 1],
                frames[i]
            )
            magnitude = motion_magnitude(flow)
            # Smooth flow magnitude so pixel-level flow jitter does not modulate the carrier.
            magnitude = cv2.GaussianBlur(magnitude.astype(np.float32), (0, 0), sigmaX=4.0)
            scale = normalize_motion_scale(
                magnitude,
                gamma=motion_gamma,
                percentile=95.0,
                min_denom=1.0,
            )

        applied = np.clip(
            frame_delta * scale,
            -epsilon,
            epsilon
        )

        output[i, :, :, 2] = np.clip(
            frames[i, :, :, 2] + applied,
            0.0,
            1.0
        )

        if (i + 1) % 25 == 0:

            print(
                f"Processed {i + 1}/{len(frames)} frames"
            )

    difference = np.abs(output - frames)

    max_delta = float(difference.max())
    global_mse = float(np.mean(difference ** 2))
    global_psnr_db = float(-10.0 * np.log10(global_mse)) if global_mse > 0 else float("inf")
    if np.any(face_region):
        face_mse = float(np.mean(difference[:, face_region, :] ** 2))
        face_psnr_db = float(-10.0 * np.log10(face_mse)) if face_mse > 0 else float("inf")
    else:
        face_psnr_db = float("inf")

    if max_delta > epsilon + 1e-6:

        raise RuntimeError(
            "Epsilon constraint violated."
        )

    if max_delta == 0:

        raise RuntimeError(
            "No perturbation was applied."
        )

    report = {
        "device": str(device),
        "ablation": {
            "face_allocation": use_face,
            "motion_scaling": use_motion,
            "visibility_loss": use_visibility
        },
        "optimization_steps": max(0, len(history) - 1),
        "initial_loss": float(history[0]),
        "final_loss": float(best_loss),
        "best_loss": float(best_loss),
        "effective_lr": float(eff_lr),
        "cosine_to_target": cosine_to_target,
        "face_rms": face_rms,
        "background_rms": bg_rms,
        "face_to_background_ratio": face_to_bg_ratio,
        "global_psnr_db": global_psnr_db,
        "face_psnr_db": face_psnr_db,
        "visibility_budgets": {
            "stripe_budget": float(stripe_budget),
            "cast_budget": float(cast_budget),
            "peak_budget": float(peak_budget),
            "perceptual_budget": float(perceptual_budget),
        },
        "max_perturbation": max_delta,
        "epsilon": epsilon,
        "protection_applied": True,
        "protection_effectiveness_verified": False,
        "status": "experimental_reproduction"
    }

    return output, report
