"""Mathematical, numerical, and regression tests for Baseline V2 fixes."""
from __future__ import annotations

import types

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F

from advface.attacks.common import (
    initialize_full_image_delta,
    quantize_rgb_tensor_to_bgr,
)
from advface.attacks.mi_fgsm import run_mi_fgsm
from advface.attacks.pgd import _cv2M_to_torch_theta, run_pgd_full
from advface.attacks.registry import AttackConfig, apply_attack
from advface.evaluation.multi_victim import MODELS, summarize


class _ToyLinearEmbedder(nn.Module):
    """Deterministic differentiable embedder for closed-form gradient tests."""

    def __init__(self) -> None:
        super().__init__()
        rng = np.random.default_rng(123)
        weight = rng.normal(0.0, 0.2, size=(16, 3 * 112 * 112)).astype(np.float32)
        self.register_buffer("weight", torch.from_numpy(weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        return F.linear(flat, self.weight.to(dtype=x.dtype, device=x.device))


def _patch_toy_attack_env(monkeypatch):
    toy = _ToyLinearEmbedder().eval()
    monkeypatch.setattr("advface.attacks.pgd.load_arcface_torch", lambda _dev: toy)
    monkeypatch.setattr("advface.attacks.mi_fgsm.load_arcface_torch", lambda _dev: toy)

    fake_face = types.SimpleNamespace(
        kps=np.array(
            [[38.0, 51.0], [73.0, 51.0], [56.0, 71.0], [41.0, 92.0], [70.0, 92.0]],
            dtype=np.float32,
        ),
        det_score=0.99,
    )

    class FakeApp:
        def get(self, _img):
            return [fake_face]

    return FakeApp(), toy


def test_self_cosine_zero_start_is_exact_stationary_point_in_fp64():
    model = _ToyLinearEmbedder().double()
    x0 = torch.full((1, 3, 112, 112), 100.0, dtype=torch.float64)
    ref = F.normalize(model((x0 - 127.5) / 127.5), dim=1).detach()

    delta_zero = torch.zeros_like(x0, requires_grad=True)
    emb_zero = F.normalize(model(((x0 + delta_zero) - 127.5) / 127.5), dim=1)
    loss_zero = (emb_zero * ref).sum()
    grad_zero, = torch.autograd.grad(loss_zero, delta_zero)
    assert float(grad_zero.abs().max()) < 1e-15

    delta_init = initialize_full_image_delta(
        x0, eps_px=10.2, random_start=True, init_eps=0.001, seed=20261202
    ).requires_grad_(True)
    emb_init = F.normalize(model(((x0 + delta_init) - 127.5) / 127.5), dim=1)
    loss_init = (emb_init * ref).sum()
    grad_init, = torch.autograd.grad(loss_init, delta_init)
    assert float(grad_init.abs().max()) > 1e-7


def test_random_start_is_seeded_deterministic_and_independent_of_global_rng():
    x0 = torch.full((1, 3, 32, 32), 120.0)
    torch.manual_seed(111)
    d1 = initialize_full_image_delta(x0, eps_px=10.2, random_start=True, init_eps=0.001, seed=42)
    torch.manual_seed(999)
    d2 = initialize_full_image_delta(x0, eps_px=10.2, random_start=True, init_eps=0.001, seed=42)
    d3 = initialize_full_image_delta(x0, eps_px=10.2, random_start=True, init_eps=0.001, seed=43)
    assert torch.equal(d1, d2)
    assert not torch.equal(d1, d3)
    assert float(d1.abs().max()) <= 0.001 * 255.0 + 1e-6


def test_quantize_round_is_symmetric_and_preserves_subhalf_zero_grad_pixels():
    x0 = np.full((1, 3, 4, 4), 100.0, dtype=np.float32)
    # Corners at +/-10.2 and sub-0.5 negative perturbation -0.25
    x0[0, 0, 0, 0] = 110.2
    x0[0, 0, 0, 1] = 89.8
    x0[0, 0, 0, 2] = 99.75
    t = torch.from_numpy(x0)

    rounded = quantize_rgb_tensor_to_bgr(t, quantization="round")
    trunced = quantize_rgb_tensor_to_bgr(t, quantization="trunc")
    # Note BGR channel 2 corresponds to RGB channel 0
    assert int(rounded[0, 0, 2]) == 110
    assert int(rounded[0, 1, 2]) == 90
    assert int(rounded[0, 2, 2]) == 100
    assert int(trunced[0, 1, 2]) == 89
    assert int(trunced[0, 2, 2]) == 99


def test_padding_mode_zeros_matches_opencv_warp_affine_oob():
    src_h, src_w, dst = 40, 40, 32
    img = np.full((src_h, src_w, 3), 180.0, dtype=np.float32)
    # Shift so left/top corners fall outside [0, src_w) x [0, src_h)
    M = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 8.0]], dtype=np.float64)
    cv_crop = cv2.warpAffine(img, M.astype(np.float32), (dst, dst), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    theta = torch.from_numpy(_cv2M_to_torch_theta(M, src_h, src_w, dst_H=dst, dst_W=dst))
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    grid = F.affine_grid(theta, (1, 3, dst, dst), align_corners=True)
    torch_zeros = F.grid_sample(x, grid, mode="bilinear", align_corners=True, padding_mode="zeros").squeeze(0).permute(1, 2, 0).numpy()
    torch_border = F.grid_sample(x, grid, mode="bilinear", align_corners=True, padding_mode="border").squeeze(0).permute(1, 2, 0).numpy()
    assert float(np.max(np.abs(cv_crop - torch_zeros))) < 1e-3
    assert float(np.max(np.abs(cv_crop - torch_border))) > 100.0


def test_pgd_and_mi_fgsm_zero_momentum_equivalence_with_v2_specs(monkeypatch):
    app, _ = _patch_toy_attack_env(monkeypatch)
    rng = np.random.default_rng(7)
    img = rng.integers(30, 220, size=(140, 140, 3), dtype=np.uint8)
    mask = np.zeros((140, 140), dtype=np.float32)
    mask[35:95, 40:100] = 1.0

    extra_v2 = {
        "precomputed_mask": mask,
        "random_start": True,
        "init_eps": 0.001,
        "padding_mode": "zeros",
        "quantization": "round",
        "tv_weight": 0.0,
    }
    pgd_out = apply_attack(
        img,
        attack="pgd_full",
        app=app,
        config=AttackConfig(name="pgd_full", eps=0.04, steps=10, seed=20261202, extra=extra_v2),
    )
    mi_out = apply_attack(
        img,
        attack="mi_fgsm",
        app=app,
        config=AttackConfig(name="mi_fgsm", eps=0.04, steps=10, alpha=0.004, momentum=0.0, seed=20261202, extra=extra_v2),
    )
    np.testing.assert_array_equal(pgd_out.adversarial_bgr, mi_out.adversarial_bgr)
    diff = np.abs(pgd_out.adversarial_bgr.astype(np.int16) - img.astype(np.int16))
    # Strictly <= 10/255 under round quantization and strictly 0 outside mask
    assert int(diff.max()) <= 10
    assert int(diff[mask == 0].max()) == 0
    assert pgd_out.parameters["random_start"] is True
    assert mi_out.parameters["quantization"] == "round"


def test_negative_control_zero_epsilon_produces_identical_image(monkeypatch):
    app, _ = _patch_toy_attack_env(monkeypatch)
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    out_pgd = run_pgd_full(
        img, [0.0], app, steps=5, random_start=True, init_eps=0.001, seed=1, padding_mode="zeros", quantization="round"
    )[0].attacked_bgr
    out_mi = run_mi_fgsm(
        img, 0.0, app, steps=5, random_start=True, init_eps=0.001, seed=1, padding_mode="zeros", quantization="round"
    )
    np.testing.assert_array_equal(out_pgd, img)
    np.testing.assert_array_equal(out_mi, img)


def test_structured_error_tracking_separates_clean_and_adversarial_failures():
    thresholds = {name: 0.5 for name in MODELS}
    rows = [
        {
            "identity_id": "CleanFailA",
            "status": "attacked",
            "models": {
                name: (
                    {
                        "clean_cosine": None,
                        "eligible": False,
                        "a_error": "ValueError: AdaFace alignment failed: CleanFailA:A",
                        "b_error": None,
                        "adv_error": None,
                        "error_stage": "clean_a",
                        "error": "ValueError: AdaFace alignment failed: CleanFailA:A",
                    }
                    if name == "adaface"
                    else {"clean_cosine": 0.8, "eligible": True, "adv_cosine": 0.2, "success": True}
                )
                for name in MODELS
            },
        },
        {
            "identity_id": "AdvFail",
            "status": "attacked",
            "models": {
                name: (
                    {
                        "clean_cosine": 0.8,
                        "eligible": True,
                        "adv_error": "ValueError: AdaFace alignment failed: AdvFail:B_adv",
                        "error_stage": "adversarial",
                        "error": "adversarial detection: ValueError: AdaFace alignment failed: AdvFail:B_adv",
                    }
                    if name == "adaface"
                    else {"clean_cosine": 0.8, "eligible": True, "adv_cosine": 0.2, "success": True}
                )
                for name in MODELS
            },
        },
    ]
    report = summarize(rows, thresholds)
    ada = report["models"]["adaface"]
    assert ada["clean_errors"] == 1
    assert ada["clean_a_errors"] == 1
    assert ada["clean_b_errors"] == 0
    assert ada["adv_errors"] == 1
    assert ada["conditional_denominator"] == 0
    assert ada["conditional_asr"] is None
