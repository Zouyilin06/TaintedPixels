import torch
import numpy as np

def project_perturbation(delta, epsilon=0.25):
    """Project values into the permitted range."""

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    return torch.clamp(delta, -epsilon, epsilon)

def apply_blue_perturbation(frames, delta):
    """Apply a blue-channel perturbation to RGB tensors."""

    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError("Expected NCHW RGB frames.")

    if delta.shape[-2:] != frames.shape[-2:]:
        raise ValueError("Spatial dimensions must match.")

    blue = torch.clamp(
        frames[:, 2:3] + delta, 0.0, 1.0
    )

    return torch.cat(
        [frames[:, 0:2], blue], dim=1
    )

def validate_video_quality(original, modified, lpips_model=None):
    """Evaluate source-video quality and pixel constraints."""

    from protect.losses import quality_report

    if original.shape != modified.shape:
        raise ValueError("Video shapes must match.")

    if not torch.isfinite(modified).all():
        raise ValueError("Non-finite pixel values detected.")

    if modified.min() < 0 or modified.max() > 1:
        raise ValueError("Pixels outside valid range.")

    report = quality_report(
        original, modified, lpips_model
    )

    return {
        name: value.detach().cpu().item()
        for name, value in report.items()
    }

def optimize_parameters(initial, objective, projection,
                        steps=120, lr=0.002,
                        use_cosine_decay=True):

    parameters = initial.detach().clone()
    with torch.no_grad():
        parameters.copy_(projection(parameters))
    parameters.requires_grad_(True)

    optimizer = torch.optim.Adam(
        [parameters], lr=lr
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, steps),
            eta_min=lr * 0.05
        )
        if use_cosine_decay and steps > 0
        else None
    )

    with torch.no_grad():
        best_loss = float(objective(parameters).detach().item())
        best_parameters = parameters.detach().clone()

    if not np.isfinite(best_loss):
        raise RuntimeError("Non-finite initial loss detected.")

    history = [best_loss]

    for step in range(steps):

        optimizer.zero_grad()

        loss = objective(parameters)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss detected.")

        loss.backward()

        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            parameters.copy_(projection(parameters))
            current_loss = float(objective(parameters).detach().item())

        if not np.isfinite(current_loss):
            raise RuntimeError("Non-finite projected loss detected.")

        if current_loss < best_loss:
            best_loss = current_loss
            best_parameters = parameters.detach().clone()

        history.append(current_loss)

    return best_parameters.detach(), history

def optimize_objective(initial, loss_components,
                       projection, steps=120, lr=0.002,
                       lambda_d=3.0, lambda_s=1.0,
                       lambda_v=1.0, ref_energy=None,
                       use_cosine_decay=True):

    from protect.losses import combined_objective

    def objective(parameters):

        disruption, structural, visibility = (
            loss_components(parameters)
        )

        return combined_objective(
            disruption,
            structural,
            visibility,
            lambda_d=lambda_d,
            lambda_s=lambda_s,
            lambda_v=lambda_v,
            ref_energy=ref_energy
        )

    return optimize_parameters(
        initial,
        objective,
        projection,
        steps=steps,
        lr=lr,
        use_cosine_decay=use_cosine_decay
    )
def refine_parameters(
    initial,
    loss_components,
    epsilon=0.25,
    steps=120,
    lr=0.002,
    lambda_d=3.0,
    lambda_s=1.0,
    lambda_v=1.0,
    ref_energy=None,
    use_cosine_decay=True
):
    def projection(parameters):
        return project_perturbation(
            parameters, epsilon
        )

    optimized, history = optimize_objective(
        initial=initial,
        loss_components=loss_components,
        projection=projection,
        steps=steps,
        lr=lr,
        lambda_d=lambda_d,
        lambda_s=lambda_s,
        lambda_v=lambda_v,
        ref_energy=ref_energy,
        use_cosine_decay=use_cosine_decay
    )

    if not torch.isfinite(optimized).all():
        raise RuntimeError(
            "Optimization produced invalid values."
        )

    return optimized, history