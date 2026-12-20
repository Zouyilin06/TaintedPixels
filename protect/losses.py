"""Initial loss and visual quality diagnostics; not a verified paper reproduction."""
import torch

def disruption_loss(delta, support):
    support = support.to(delta)
    return (delta.square() * support).sum() / support.sum().clamp_min(1e-8)

def structural_loss(delta, target, support):
    support = support.to(delta)
    return ((delta-target).square()*support).sum()/support.sum().clamp_min(1e-8)

def bounded_disruption_utility(disruption, ref_energy, xi=1e-8):
    """Scale-normalized saturating disruption utility that prevents concave blow-up."""
    ref = torch.as_tensor(ref_energy, dtype=disruption.dtype, device=disruption.device).clamp_min(1e-6)
    return ref * (disruption / (disruption + ref + xi))

def visibility_hinge(score, budget, xi=1e-8):
    budget = torch.as_tensor(budget, dtype=score.dtype, device=score.device)
    if torch.any(budget <= 0):
        raise ValueError('Budget must be positive.')
    return torch.relu(score/(budget+xi)-1.0)

def stripe_visibility(image):
    return ((image[..., :, 1:]-image[..., :, :-1]).abs().mean(),
            (image[..., 1:, :]-image[..., :-1, :]).abs().mean())

def _check_rgb(original, modified):
    if original.shape != modified.shape or original.ndim != 4 or original.shape[1] != 3:
        raise ValueError('Expected matching NCHW RGB tensors.')


def color_cast_score(original, modified):
    _check_rgb(original, modified)
    return (modified.mean(dim=(-2,-1))-original.mean(dim=(-2,-1))).abs().mean()

def perceptual_score(original, modified, model):
    """LPIPS diagnostic; inputs must be RGB floats in [0,1]."""
    _check_rgb(original, modified)
    return model(2*original-1, 2*modified-1).mean()


def quality_report(original, modified, lpips_model=None):
    """Report full-reference visual quality measures separately."""
    _check_rgb(original, modified)
    mse = (original-modified).square().mean()
    h, v = stripe_visibility(modified-original)
    results = {'mse': mse, 'psnr': -10*torch.log10(mse),
               'horizontal_change': h, 'vertical_change': v,
               'color_cast': color_cast_score(original, modified)}
    if lpips_model is not None:
        results['lpips'] = perceptual_score(original, modified, lpips_model)
    return results

def combined_objective(disruption, structural, visibility,
                       lambda_d=3.0,
                       lambda_s=1.0,
                       lambda_v=1.0,
                       ref_energy=None):
    """Combine the three objective components.

    When ``ref_energy`` is provided, uses ``bounded_disruption_utility`` so the
    objective stays bounded below with a unique finite minimum near the target
    instead of turning concave downward (-2 * delta^2).
    """
    if ref_energy is not None:
        disruption_term = bounded_disruption_utility(disruption, ref_energy)
    else:
        disruption_term = disruption

    return (
        -lambda_d * disruption_term
        + lambda_s * structural
        + lambda_v * visibility
    )
def blue_chroma(image):
    """Calculate normalized blue-difference chroma."""

    r = image[:, 0:1]
    g = image[:, 1:2]
    b = image[:, 2:3]

    return -0.168736 * r - 0.331264 * g + 0.5 * b


def _prepare_region_mask(region_mask, ref_tensor):
    """Broadcast a 2D/4D region mask to [1, 1, H, W] matching ref_tensor."""
    if region_mask is None:
        return None
    w = torch.as_tensor(region_mask, dtype=ref_tensor.dtype, device=ref_tensor.device)
    if w.ndim == 2:
        w = w[None, None]
    elif w.ndim == 3:
        w = w[:, None]
    if w.shape[-2:] != ref_tensor.shape[-2:]:
        raise ValueError(
            f"region_mask spatial shape {tuple(w.shape[-2:])} does not match {tuple(ref_tensor.shape[-2:])}."
        )
    if float(w.sum().item()) <= 1e-6:
        return None
    return w.clamp_min(0.0)


def chroma_diagnostics(original, modified, region_mask=None):
    """Measure source-side chromatic differences globally and inside region_mask."""

    _check_rgb(original, modified)

    difference = (
        blue_chroma(modified) -
        blue_chroma(original)
    )

    row_coherence = difference.mean(
        dim=-1
    ).abs().mean()

    col_coherence = difference.mean(
        dim=-2
    ).abs().mean()

    stripe_coherence = torch.maximum(
        row_coherence,
        col_coherence
    )

    local_chroma = difference.abs().mean()
    mean_chroma_shift = difference.mean().abs()

    result = {
        "row_coherence": row_coherence,
        "col_coherence": col_coherence,
        "stripe_coherence": stripe_coherence,
        "local_chroma": local_chroma,
        "mean_chroma_shift": mean_chroma_shift,
    }

    w = _prepare_region_mask(region_mask, difference)
    if w is not None:
        w_sum = w.sum().clamp_min(1e-6)
        region_local_chroma = (difference.abs() * w).sum(dim=(-2, -1)).div(w_sum).mean()
        region_cast_shift = (difference * w).sum(dim=(-2, -1)).div(w_sum).abs().mean()
        region_col_coh = (
            (difference * w).sum(dim=-2) / w.sum(dim=-2).clamp_min(1.0)
        ).abs().mean()
        region_row_coh = (
            (difference * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)
        ).abs().mean()
        region_stripe_coh = torch.maximum(region_row_coh, region_col_coh)
        # Differentiable L4-norm proxy for localized peak blue-channel amplitude
        region_peak_chroma = (
            (difference.abs().pow(4) * w).sum(dim=(-2, -1)).div(w_sum).clamp_min(1e-16).pow(0.25).mean()
        )

        result.update({
            "region_local_chroma": region_local_chroma,
            "region_stripe_coherence": region_stripe_coh,
            "region_cast_shift": region_cast_shift,
            "region_peak_chroma": region_peak_chroma,
            "effective_local_chroma": torch.maximum(local_chroma, region_local_chroma),
            "effective_stripe_coherence": torch.maximum(stripe_coherence, region_stripe_coh),
            "effective_cast_shift": torch.maximum(mean_chroma_shift, region_cast_shift),
        })
    else:
        global_peak_chroma = difference.abs().pow(4).mean(dim=(-2, -1)).clamp_min(1e-16).pow(0.25).mean()
        result.update({
            "region_peak_chroma": global_peak_chroma,
            "effective_local_chroma": local_chroma,
            "effective_stripe_coherence": stripe_coherence,
            "effective_cast_shift": mean_chroma_shift,
        })

    return result


def estimate_visibility_budgets(
    original,
    stripe_ratio=0.15,
    cast_ratio=0.05,
    perceptual_budget=0.01,
    region_mask=None,
):
    """Estimate clean-frame visibility budgets from blue-chroma statistics."""
    if original.ndim != 4 or original.shape[1] != 3:
        raise ValueError("Expected NCHW RGB tensors.")

    with torch.no_grad():
        chroma = blue_chroma(original)
        w = _prepare_region_mask(region_mask, chroma)
        if w is not None:
            w_bool = (w >= 0.5).expand_as(chroma)
            if bool(w_bool.any().item()):
                vals = chroma[w_bool]
                spread = vals.std().clamp_min(1e-6)
                diff_h = ((chroma[..., :, 1:] - chroma[..., :, :-1]).abs() * w[..., :, 1:]).sum() / w[..., :, 1:].sum().clamp_min(1.0)
                diff_v = ((chroma[..., 1:, :] - chroma[..., :-1, :]).abs() * w[..., 1:, :]).sum() / w[..., 1:, :].sum().clamp_min(1.0)
            else:
                spread = chroma.std().clamp_min(1e-6)
                diff_h = (chroma[..., :, 1:] - chroma[..., :, :-1]).abs().mean()
                diff_v = (chroma[..., 1:, :] - chroma[..., :-1, :]).abs().mean()
        else:
            spread = chroma.std().clamp_min(1e-6)
            diff_h = (chroma[..., :, 1:] - chroma[..., :, :-1]).abs().mean()
            diff_v = (chroma[..., 1:, :] - chroma[..., :-1, :]).abs().mean()

        texture = 0.5 * (diff_h + diff_v)

        stripe_budget = float(
            torch.clamp(stripe_ratio * (texture + 0.5 * spread), 0.010, 0.018).item()
        )
        cast_budget = float(
            torch.clamp(cast_ratio * spread, 0.003, 0.010).item()
        )

    return stripe_budget, cast_budget, float(perceptual_budget)


def video_perceptual_distance(
    original, modified, model
):
    """Calculate average frame-level LPIPS."""

    return perceptual_score(
        original, modified, model
    )
def visibility_budget_report(
    original,
    modified,
    stripe_budget,
    cast_budget,
    perceptual_budget,
    lpips_model,
    region_mask=None,
    peak_budget=0.032,
):
    diagnostics = chroma_diagnostics(
        original, modified, region_mask=region_mask
    )

    stripe_score = (
        diagnostics["effective_stripe_coherence"]
        + diagnostics["effective_local_chroma"]
    )

    cast_score = diagnostics["effective_cast_shift"]

    # Convert blue-chroma L4 peak proxy back to blue-channel scale (|dCb| = 0.5 * |dB|).
    peak_score = 2.0 * diagnostics["region_peak_chroma"]

    perceptual = video_perceptual_distance(
        original, modified, lpips_model
    )

    return {
        "stripe_score": stripe_score,
        "cast_score": cast_score,
        "peak_score": peak_score,
        "perceptual_score": perceptual,

        "stripe_exceeded": (
            stripe_score > stripe_budget
        ),

        "cast_exceeded": (
            cast_score > cast_budget
        ),

        "peak_exceeded": (
            peak_score > peak_budget
        ),

        "perceptual_exceeded": (
            perceptual > perceptual_budget
        )
    }


def _smooth_visibility_penalty(score, budget):
    """Smooth quadratic-plus-linear hinge to avoid limit-cycle oscillation."""
    hinge = visibility_hinge(score, budget)
    return hinge.square() + 0.1 * hinge


def visibility_loss(
    original,
    modified,
    stripe_budget,
    cast_budget,
    perceptual_budget,
    lpips_model,
    region_mask=None,
    peak_budget=0.032,
):
    report = visibility_budget_report(
        original,
        modified,
        stripe_budget,
        cast_budget,
        perceptual_budget,
        lpips_model,
        region_mask=region_mask,
        peak_budget=peak_budget,
    )

    stripe = _smooth_visibility_penalty(
        report["stripe_score"], stripe_budget
    )

    cast = _smooth_visibility_penalty(
        report["cast_score"], cast_budget
    )

    peak = _smooth_visibility_penalty(
        report["peak_score"], peak_budget
    )

    perceptual = _smooth_visibility_penalty(
        report["perceptual_score"],
        perceptual_budget
    )

    return stripe + cast + peak + perceptual