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


def chroma_diagnostics(original, modified):
    """Measure source-side chromatic differences across both stripe orientations."""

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

    return {
        "row_coherence": row_coherence,
        "col_coherence": col_coherence,
        "stripe_coherence": stripe_coherence,
        "local_chroma": local_chroma,
        "mean_chroma_shift": difference.mean().abs()
    }


def estimate_visibility_budgets(
    original,
    stripe_ratio=0.15,
    cast_ratio=0.05,
    perceptual_budget=0.01
):
    """Estimate clean-frame visibility budgets from blue-chroma statistics."""
    if original.ndim != 4 or original.shape[1] != 3:
        raise ValueError("Expected NCHW RGB tensors.")

    with torch.no_grad():
        chroma = blue_chroma(original)
        diff_h = (chroma[..., :, 1:] - chroma[..., :, :-1]).abs().mean()
        diff_v = (chroma[..., 1:, :] - chroma[..., :-1, :]).abs().mean()
        texture = 0.5 * (diff_h + diff_v)
        spread = chroma.std().clamp_min(1e-6)

        stripe_budget = float(
            torch.clamp(stripe_ratio * (texture + 0.5 * spread), 0.006, 0.03).item()
        )
        cast_budget = float(
            torch.clamp(cast_ratio * spread, 0.003, 0.01).item()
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
    lpips_model
):
    diagnostics = chroma_diagnostics(
        original, modified
    )

    stripe_score = (
        diagnostics["stripe_coherence"]
        + diagnostics["local_chroma"]
    )

    cast_score = diagnostics["mean_chroma_shift"]

    perceptual = video_perceptual_distance(
        original, modified, lpips_model
    )

    return {
        "stripe_score": stripe_score,
        "cast_score": cast_score,
        "perceptual_score": perceptual,

        "stripe_exceeded": (
            stripe_score > stripe_budget
        ),

        "cast_exceeded": (
            cast_score > cast_budget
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
    lpips_model
):
    report = visibility_budget_report(
        original,
        modified,
        stripe_budget,
        cast_budget,
        perceptual_budget,
        lpips_model
    )

    stripe = _smooth_visibility_penalty(
        report["stripe_score"], stripe_budget
    )

    cast = _smooth_visibility_penalty(
        report["cast_score"], cast_budget
    )

    perceptual = _smooth_visibility_penalty(
        report["perceptual_score"],
        perceptual_budget
    )

    return stripe + cast + perceptual