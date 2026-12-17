import cv2
import numpy as np
import torch
import lpips

from protect.video import sample_tuning_frames
from protect.face_mask import (
    generate_face_mask,
    allocate_perturbation
)
from protect.perturbation import build_prior

from protect.losses import (
    disruption_loss,
    structural_loss,
    visibility_loss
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

    device = config["environment"]["device"]

    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(device)


def protect_video(frames, config):

    device = resolve_device(config)

    p = config["protection"]
    o = config["optimization"]

    epsilon = float(p["epsilon"])
    ablation = config.get("ablation", {})
    use_face = ablation.get("face_allocation", True)
    use_motion = ablation.get("motion_scaling", True)
    use_visibility = ablation.get("visibility_loss", True)

    print("Using device:", device)

    tuning_frames = sample_tuning_frames(
        frames, o["tuning_frames"]
    )

    targets = []

    print("Constructing spatial priors...")

    for frame in tuning_frames:

        prior = build_prior(
            frame,
            sigma=p["gaussian_sigma"],
            patch_size=p["patch_size"],
            stride=p["patch_stride"],
            period=p["stripe_period"],
            seed=config["project"]["seed"]
        )

        mask = generate_face_mask(frame)

        allocated = allocate_perturbation(
            prior, mask if use_face else np.zeros_like(mask)
        )

        targets.append(allocated / 255.0)

    target = np.mean(targets, axis=0)

    target = torch.from_numpy(target).to(
        device=device, dtype=torch.float32
    )[None, None]

    target = project_perturbation(
        target, epsilon
    )

    support = (
        target.abs() > 1e-8
    ).float()

    if support.sum().item() == 0:
        raise RuntimeError("Empty spatial prior.")

    original = torch.from_numpy(
        tuning_frames
    ).permute(0, 3, 1, 2).to(device)

    print("Loading LPIPS model...")

    model = lpips.LPIPS(
        net="alex"
    ).to(device).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def loss_components(delta):

        modified = apply_blue_perturbation(
            original, delta
        )

        disruption = disruption_loss(
            delta, support
        )

        structural = structural_loss(
            delta, target, support
        )

        visibility = visibility_loss(
            original,
            modified,
            stripe_budget=0.01,
            cast_budget=0.005,
            perceptual_budget=0.01,
            lpips_model=model
        )

        return disruption, structural, visibility if use_visibility else visibility * 0.0

    print("Starting optimization...")

    optimized, history = refine_parameters(
        initial=target,
        loss_components=loss_components,
        epsilon=epsilon,
        steps=o["max_steps"],
        lr=o["learning_rate"]
    )

    delta = optimized.squeeze().cpu().numpy()

    print("Deploying perturbation to video...")

    output = frames.copy()

    gamma = 0.1

    for i in range(len(frames)):

        if i == 0 or not use_motion:

            scale = 1.0

        else:

            flow = compute_optical_flow(
                frames[i - 1],
                frames[i]
            )

            magnitude = motion_magnitude(flow)

            normalized = magnitude / (
                magnitude.max() + 1e-8
            )

            scale = 1.0 + gamma * normalized

        applied = np.clip(
            delta * scale,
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
        "ablation": {"face_allocation": use_face, "motion_scaling": use_motion, "visibility_loss": use_visibility},
        "optimization_steps": len(history),
        "initial_loss": float(history[0]),
        "final_loss": float(history[-1]),
        "max_perturbation": max_delta,
        "epsilon": epsilon,
        "protection_applied": True,
        "protection_effectiveness_verified": False,
        "status": "experimental_reproduction"
    }

    return output, report
