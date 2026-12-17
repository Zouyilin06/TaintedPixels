import numpy as np
import torch
import lpips

from skimage.metrics import structural_similarity
from protect.video import load_video


def evaluate_videos(original_path, modified_path,
                    device="cpu"):

    original, fps_a = load_video(original_path)
    modified, fps_b = load_video(modified_path)

    if original.shape != modified.shape:
        raise ValueError("Video dimensions must match.")

    if abs(fps_a - fps_b) > 0.001:
        raise ValueError("Video frame rates must match.")

    mse = float(np.mean((original - modified) ** 2))

    psnr = (
        float(-10 * np.log10(mse))
        if mse > 0 else None
    )

    ssim_scores = []
    lpips_scores = []

    model = lpips.LPIPS(net="alex").to(device).eval()

    with torch.no_grad():

        for a, b in zip(original, modified):

            score = structural_similarity(
                a, b,
                channel_axis=-1,
                data_range=1.0
            )

            ssim_scores.append(float(score))

            a_tensor = torch.from_numpy(a).permute(
                2, 0, 1
            ).unsqueeze(0).float().to(device)

            b_tensor = torch.from_numpy(b).permute(
                2, 0, 1
            ).unsqueeze(0).float().to(device)

            distance = model(
                2 * a_tensor - 1,
                2 * b_tensor - 1
            )

            lpips_scores.append(distance.item())

    return {
        "frames": len(original),
        "fps": float(fps_a),
        "mse": mse,
        "psnr": psnr,
        "ssim": float(np.mean(ssim_scores)),
        "v_lpips": float(np.mean(lpips_scores))
    }
