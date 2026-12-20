"""Regression tests verifying all diagnosed TaintedPixels fixes.

Runs fully offline on CPU using a tiny differentiable mock LPIPS module so no
pretrained weights download or GPU is required.
"""
import inspect
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn as nn

from eval.artifact_metrics import evaluate_asymmetric_artifacts
from eval.evaluate_xception_c40 import get_ffpp_boundingbox
from eval.validate_npr_native import build_preprocess
from protect import video as protect_video_mod
from protect.losses import chroma_diagnostics
from protect.perturbation import build_prior
from protect.pipeline import _shift_delta, normalize_motion_scale, protect_video


class _MockLPIPS(nn.Module):
    """Differentiable perceptual proxy matching LPIPS(x, y) signature."""

    def forward(self, x, y):
        diff = (x - y)
        return diff.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()


def _make_textured_frames(num_frames=8, height=128, width=128, seed=42):
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), 0.5, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    # Rich mid/high-frequency texture so prior extraction has non-zero support everywhere.
    tex = 0.08 * np.sin(2 * np.pi * xx / 9.0) * np.cos(2 * np.pi * yy / 11.0)
    noise = rng.normal(0.0, 0.02, size=(height, width, 3)).astype(np.float32)
    base = np.clip(base + tex[..., None] + noise, 0.05, 0.95)
    frames = np.repeat(base[None], num_frames, axis=0)
    return frames.astype(np.float32)


def _base_config(use_face=True, use_motion=True, use_visibility=True, period=4.0):
    return {
        "project": {"name": "test", "seed": 42},
        "environment": {"device": "cpu"},
        "protection": {
            "epsilon": 0.25,
            "alpha": 3.5,
            "s_in": 12.0,
            "s_out": 0.8,
            "gaussian_sigma": 1.0,
            "patch_size": 32,
            "patch_stride": 16,
            "stripe_period": period,
            "orientation": "vertical",
            "motion_gamma": 0.35,
        },
        "optimization": {
            "optimizer": "adam",
            "learning_rate": 0.002,
            "max_steps": 40,
            "tuning_frames": 4,
            "lambda_d": 3.0,
            "lambda_s": 1.0,
            "lambda_v": 1.0,
            "adaptive_budgets": True,
            "coordinate_descent": True,
        },
        "ablation": {
            "face_allocation": use_face,
            "motion_scaling": use_motion,
            "visibility_loss": use_visibility,
        },
    }


def _fake_face_mask_factory(height=128, width=128):
    box = (40, 40, 48, 48)

    def fake_detect(_frame, fallback_box=None):
        return box

    def fake_mask(_frame, sigma=6.0, face_box=None):
        m = np.zeros((height, width), dtype=np.float32)
        x, y, w, h = face_box if face_box is not None else box
        cv2.ellipse(m, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 1.0, -1)
        return np.clip(cv2.GaussianBlur(m, (0, 0), sigmaX=sigma), 0.0, 1.0)

    return fake_detect, fake_mask


class TestDiagnosisFixes(unittest.TestCase):

    def test_optimization_converges_and_non_concave(self):
        frames = _make_textured_frames(num_frames=6)
        fake_detect, fake_mask = _fake_face_mask_factory()

        with (
            mock.patch("protect.pipeline.detect_face_box", side_effect=fake_detect),
            mock.patch("protect.pipeline.generate_face_mask", side_effect=fake_mask),
        ):
            out_vis, report_vis = protect_video(
                frames,
                _base_config(use_visibility=True),
                lpips_model=_MockLPIPS(),
            )
            out_novis, report_novis = protect_video(
                frames,
                _base_config(use_visibility=False),
                lpips_model=_MockLPIPS(),
            )

        self.assertLess(report_vis["final_loss"], report_vis["initial_loss"])
        self.assertGreater(report_vis["cosine_to_target"], 0.7)
        # Non-concave bounded objective must NOT slam pixels to +/-epsilon even without visibility loss.
        self.assertLess(report_novis["final_loss"], report_novis["initial_loss"])
        self.assertLess(report_novis["max_perturbation"], 0.24)
        self.assertGreater(report_novis["cosine_to_target"], 0.7)
        self.assertTrue(np.allclose(out_vis[..., :2], frames[..., :2]))
        self.assertTrue(np.allclose(out_novis[..., :2], frames[..., :2]))

    def test_face_allocation_concentrates_energy(self):
        frames = _make_textured_frames(num_frames=6)
        fake_detect, fake_mask = _fake_face_mask_factory()

        with (
            mock.patch("protect.pipeline.detect_face_box", side_effect=fake_detect),
            mock.patch("protect.pipeline.generate_face_mask", side_effect=fake_mask),
        ):
            _, report_on = protect_video(
                frames,
                _base_config(use_face=True, use_visibility=False),
                lpips_model=_MockLPIPS(),
            )
            _, report_off = protect_video(
                frames,
                _base_config(use_face=False, use_visibility=False),
                lpips_model=_MockLPIPS(),
            )

        self.assertGreater(report_on["face_to_background_ratio"], 5.0)
        self.assertAlmostEqual(report_off["face_to_background_ratio"], 1.0, delta=0.5)

    def test_prior_phase_coherence(self):
        # Uniform high-frequency grid so patch overlap dominates any cancellation effect.
        yy, xx = np.mgrid[0:192, 0:192]
        frame = np.full((192, 192, 3), 0.5, dtype=np.float32)
        frame[:, :, 2] = 0.5 + 0.2 * ((xx + yy) % 2)

        for period in (4.0, 2.0):
            prior = build_prior(
                frame,
                sigma=1.0,
                patch_size=96,
                stride=32,
                period=period,
                ratio=1.0,
                seed=42,
                orientation="vertical",
            )
            center = prior[48:144, 48:144]
            self.assertGreater(float(np.std(center)), 0.3, msg=f"Prior collapsed for period={period}")

    def test_chroma_diagnostics_detects_vertical_and_horizontal_stripes(self):
        orig = torch.full((1, 3, 64, 64), 0.5)
        vert = orig.clone()
        vert[:, 2, :, ::2] += 0.04
        vert[:, 2, :, 1::2] -= 0.04

        horiz = orig.clone()
        horiz[:, 2, ::2, :] += 0.04
        horiz[:, 2, 1::2, :] -= 0.04

        d_vert = chroma_diagnostics(orig, vert)
        d_horiz = chroma_diagnostics(orig, horiz)

        # Vertical alternating stripes should show strong col_coherence and stripe_coherence.
        self.assertGreater(d_vert["col_coherence"].item(), 0.015)
        self.assertGreater(d_vert["stripe_coherence"].item(), 0.015)
        # Horizontal alternating stripes should show strong row_coherence and stripe_coherence.
        self.assertGreater(d_horiz["row_coherence"].item(), 0.015)
        self.assertGreater(d_horiz["stripe_coherence"].item(), 0.015)

    def test_motion_scaling_resists_outliers(self):
        mag = np.full((64, 64), 1.5, dtype=np.float32)
        # Inject a single extreme 100x outlier pixel.
        mag[0, 0] = 150.0
        scale = normalize_motion_scale(mag, gamma=0.35, percentile=95.0, min_denom=1.0)
        # Bulk pixels should still receive strong meaningful boost (~1.35), not ~1.003.
        self.assertGreater(float(np.median(scale)), 1.25)

    def test_save_video_no_mp4v_and_yuv420_period4_survival(self):
        import ast

        src = inspect.getsource(protect_video_mod.save_video)
        tree = ast.parse(src)
        fn = tree.body[0]
        body_stmts = fn.body
        if (
            body_stmts
            and isinstance(body_stmts[0], ast.Expr)
            and isinstance(body_stmts[0].value, ast.Constant)
            and isinstance(body_stmts[0].value.value, str)
        ):
            fn.body = body_stmts[1:]
        code_only = ast.unparse(tree)
        self.assertNotIn("mp4v", code_only)
        self.assertNotIn("VideoWriter", code_only)
        self.assertIn("pipe:0", code_only)
        self.assertIn("rgb24", code_only)

        def yuv420_energy(period):
            base = np.full((64, 64, 3), 128.0, dtype=np.float32)
            x = np.arange(64, dtype=np.float32)
            stripe = 20.0 * np.sin((2.0 * np.pi / period) * x + (np.pi / 2.0 if period == 2.0 else 0.0))
            mod = base.copy()
            mod[:, :, 2] = np.clip(mod[:, :, 2] + stripe[None, :], 0, 255)
            # Standard BT.601 RGB -> YUV 4:2:0 (2x2 box-averaged chroma subsampling) -> RGB.
            r, g, b = mod[..., 0], mod[..., 1], mod[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            cb_sub = cb.reshape(32, 2, 32, 2).mean(axis=(1, 3)).repeat(2, axis=0).repeat(2, axis=1)
            cr_sub = cr.reshape(32, 2, 32, 2).mean(axis=(1, 3)).repeat(2, axis=0).repeat(2, axis=1)
            rec_b = np.clip(y + 1.772 * cb_sub, 0, 255)
            diff = rec_b - base[:, :, 2]
            return float(np.mean(diff ** 2))

        e2 = yuv420_energy(2.0)
        e4 = yuv420_energy(4.0)
        self.assertGreater(e4, 5.0 * max(e2, 1e-6), msg=f"Expected period=4 ({e4}) > 5x period=2 ({e2})")

    def test_validate_npr_native_no_resize(self):
        tf = build_preprocess("native")
        names = [type(t).__name__ for t in tf.transforms]
        self.assertNotIn("Resize", names)
        tf_resized = build_preprocess("resize256")
        self.assertIn("Resize", [type(t).__name__ for t in tf_resized.transforms])

    def test_xception_square_boundingbox(self):
        # Interior face
        x1, y1, s = get_ffpp_boundingbox(100, 100, 80, 100, 640, 480, scale=1.3)
        self.assertEqual(s, 130)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x1 + s, 640)
        self.assertLessEqual(y1 + s, 480)
        # Edge-clamped face
        x2, y2, s2 = get_ffpp_boundingbox(600, 440, 40, 40, 640, 480, scale=1.3)
        self.assertGreaterEqual(x2, 0)
        self.assertGreaterEqual(y2, 0)
        self.assertLessEqual(x2 + s2, 640)
        self.assertLessEqual(y2 + s2, 480)
        self.assertGreater(s2, 0)

    def test_artifact_metrics_detects_asymmetric_amplification(self):
        rng = np.random.default_rng(7)
        source = np.full((4, 64, 64, 3), 0.5, dtype=np.float32) + rng.normal(0, 0.01, (4, 64, 64, 3)).astype(np.float32)
        source = np.clip(source, 0.0, 1.0)
        x = np.arange(64, dtype=np.float32)
        subtle = 0.008 * np.sin(2 * np.pi * x / 4.0)[None, None, :]
        amplified = 0.12 * np.sin(2 * np.pi * x / 4.0)[None, None, :]

        protected = np.clip(source.copy(), 0.0, 1.0)
        protected[..., 2] = np.clip(protected[..., 2] + subtle, 0.0, 1.0)

        direct_fake = source.copy()
        control_fake = np.clip(source + rng.normal(0, 0.002, source.shape).astype(np.float32), 0.0, 1.0)
        protected_fake = np.clip(direct_fake.copy(), 0.0, 1.0)
        protected_fake[..., 2] = np.clip(protected_fake[..., 2] + amplified, 0.0, 1.0)

        res = evaluate_asymmetric_artifacts(
            source, protected, direct_fake, protected_fake, control_fake_frames=control_fake
        )
        self.assertGreater(res["stripe_amplification_ratio"], 10.0)
        self.assertGreater(res["chroma_amplification_ratio"], 10.0)
        self.assertGreater(res["mse_amplification_ratio"], 100.0)
        self.assertGreater(res["net_stripe_over_control"], 0.01)

    def test_face_localized_visibility_differs_from_no_vis(self):
        frames = _make_textured_frames(num_frames=6, height=160, width=160)
        fake_detect, fake_mask = _fake_face_mask_factory(height=160, width=160)

        with (
            mock.patch("protect.pipeline.detect_face_box", side_effect=fake_detect),
            mock.patch("protect.pipeline.generate_face_mask", side_effect=fake_mask),
        ):
            _, rep_vis = protect_video(
                frames,
                _base_config(use_visibility=True),
                lpips_model=_MockLPIPS(),
            )
            _, rep_novis = protect_video(
                frames,
                _base_config(use_visibility=False),
                lpips_model=_MockLPIPS(),
            )

        self.assertLess(rep_vis["final_loss"], rep_vis["initial_loss"])
        self.assertLess(rep_novis["final_loss"], rep_novis["initial_loss"])
        self.assertLess(rep_vis["max_perturbation"], 0.22)
        self.assertTrue(
            rep_vis["face_psnr_db"] > rep_novis["face_psnr_db"]
            or rep_vis["max_perturbation"] < rep_novis["max_perturbation"],
            msg=f"Visibility loss did not actively constrain face: vis={rep_vis} novis={rep_novis}",
        )

    def test_real_ffmpeg_save_load_and_h264_retention(self):
        import tempfile

        try:
            protect_video_mod.resolve_ffmpeg_binary()
        except FileNotFoundError:
            self.skipTest("ffmpeg unavailable in this environment")

        frames = _make_textured_frames(num_frames=10, height=128, width=128)
        yy, xx = np.mgrid[0:128, 0:128]
        fmask = np.zeros((128, 128), dtype=np.float32)
        cv2.ellipse(fmask, (64, 64), (32, 36), 0, 0, 360, 1.0, -1)
        fmask = cv2.GaussianBlur(fmask, (0, 0), sigmaX=4.0)
        core = fmask >= 0.5

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ctrl_p = td / "ctrl.mp4"
            protect_video_mod.save_video(frames, ctrl_p, 25.0, crf=16, pix_fmt="yuv420p")
            ctrl_rec, _ = protect_video_mod.load_video(ctrl_p)
            self.assertEqual(ctrl_rec.shape, frames.shape)

            results = {}
            for period, phase in ((2.0, np.pi / 2.0), (4.0, np.pi / 4.0)):
                stripe = 0.05 * np.sin((2.0 * np.pi / period) * xx + phase).astype(np.float32)
                prot = frames.copy()
                prot[..., 2] = np.clip(prot[..., 2] + (stripe * fmask)[None], 0.0, 1.0)
                out_p = td / f"p{int(period)}.mp4"
                protect_video_mod.save_video(prot, out_p, 25.0, crf=16, pix_fmt="yuv420p")
                rec, _ = protect_video_mod.load_video(out_p)
                pre_d = (prot - frames)[:, core, 2]
                post_d = (rec - ctrl_rec)[:, core, 2]
                retention = float(np.mean(post_d ** 2) / (np.mean(pre_d ** 2) + 1e-12))
                corr = float(np.corrcoef(pre_d.ravel(), post_d.ravel())[0, 1])
                results[period] = (retention, corr)

            self.assertGreaterEqual(results[4.0][0], 0.50, msg=f"period=4 retention too low: {results}")
            self.assertGreaterEqual(results[4.0][1], 0.75, msg=f"period=4 corr too low: {results}")
            self.assertGreater(results[4.0][0], 2.5 * max(results[2.0][0], 1e-6), msg=f"retention ratio: {results}")

            # Verify odd dimensions encode cleanly under yuv420p via auto-padding
            odd_frames = _make_textured_frames(num_frames=4, height=63, width=65)
            odd_p = td / "odd.mp4"
            protect_video_mod.save_video(odd_frames, odd_p, 25.0, crf=16, pix_fmt="yuv420p")
            odd_rec, _ = protect_video_mod.load_video(odd_p)
            self.assertEqual(odd_rec.shape[1:3], (64, 66))

    def test_small_frame_and_short_clip_safety(self):
        small_frames = _make_textured_frames(num_frames=2, height=64, width=64)
        prior = build_prior(small_frames[0], patch_size=96, stride=32, period=4.0)
        self.assertGreater(float(np.std(prior)), 0.1)

        cfg = _base_config()
        cfg["protection"]["patch_size"] = 96
        cfg["optimization"]["tuning_frames"] = 6
        cfg["optimization"]["max_steps"] = 10
        out, rep = protect_video(small_frames, cfg, lpips_model=_MockLPIPS())
        self.assertEqual(out.shape, small_frames.shape)
        self.assertTrue(rep["protection_applied"])

    def test_integer_shift_delta_preserves_stripe_amplitude(self):
        xx = np.arange(64, dtype=np.float32)
        stripe = 0.05 * np.sin((2.0 * np.pi / 4.0) * xx + np.pi / 4.0)
        delta = np.tile(stripe, (64, 1)).astype(np.float32)
        shifted = _shift_delta(delta, dx=1.5, dy=0.5)
        # Interior slice must preserve exact peak amplitude (zero bilinear attenuation!)
        interior = shifted[8:56, 8:56]
        self.assertAlmostEqual(float(np.max(np.abs(interior))), float(np.max(np.abs(delta))), places=6)
        # align=2 snaps odd shifts to the 2x2 yuv420p chroma block grid so period-4 never cancels.
        aligned = _shift_delta(delta, dx=1.0, dy=0.0, align=2)
        self.assertTrue(np.array_equal(aligned, delta))
        aligned_2 = _shift_delta(delta, dx=2.4, dy=0.0, align=2)
        self.assertTrue(np.array_equal(aligned_2[:, 2:], delta[:, :-2]))

    def test_opencv5_resilient_face_detection(self):
        from protect.face_mask import detect_face

        frame = np.full((256, 256, 3), 0.2, dtype=np.float32)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(mask, (128, 115), (48, 60), 0, 0, 360, 255, -1)
        frame[mask > 0] = np.array([0.82, 0.62, 0.50], dtype=np.float32)
        box = detect_face(frame)
        self.assertIsNotNone(box)
        x, y, w, h = box
        self.assertGreater(w, 30)
        self.assertGreater(h, 30)
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)

    def test_root_service_imports(self):
        import lipfd_service
        import protection_service

        self.assertTrue(callable(protection_service.run_protection))
        self.assertTrue(callable(lipfd_service.run_lipfd))


if __name__ == "__main__":
    unittest.main()
