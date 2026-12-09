"""攻擊共用工具：解析 eps、貼回對齊臉、噪聲圖、L∞ 投影。不改動數學語意。"""
from __future__ import annotations

import cv2
import numpy as np

from advface.config import PIXEL_MAX, PIXEL_MIN


def project_linf_around_x0(x_adv, x0, eps_px: float, pixel_min: float = PIXEL_MIN, pixel_max: float = PIXEL_MAX):
    """
    裁切模式 L∞ 投影：x_adv ∈ [x0 ± eps_px] ∩ [pixel_min, pixel_max]。
    支援 torch.Tensor 與 numpy.ndarray。
    """
    try:
        import torch

        if isinstance(x_adv, torch.Tensor):
            x_adv = torch.max(x0 - eps_px, torch.min(x0 + eps_px, x_adv))
            return x_adv.clamp(pixel_min, pixel_max)
    except Exception:
        pass

    x_adv = np.minimum(np.maximum(x_adv, x0 - eps_px), x0 + eps_px)
    return np.clip(x_adv, pixel_min, pixel_max)


def project_delta_linf(delta, eps_px: float):
    """全圖模式：將 delta 投影到 [-eps_px, eps_px]。"""
    try:
        import torch

        if isinstance(delta, torch.Tensor):
            return delta.clamp(-eps_px, eps_px)
    except Exception:
        pass
    return np.clip(delta, -eps_px, eps_px)


def clip_pixel_range(x, pixel_min: float = PIXEL_MIN, pixel_max: float = PIXEL_MAX):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return x.clamp(pixel_min, pixel_max)
    except Exception:
        pass
    return np.clip(x, pixel_min, pixel_max)


VALID_PADDING_MODES = ("border", "zeros")
VALID_QUANTIZATIONS = ("trunc", "round")


def prepare_mask_tensor(
    img_bgr: np.ndarray,
    *,
    constraint=None,
    precomputed_mask: np.ndarray | None = None,
    dtype=None,
    device=None,
):
    """Build or validate an HxW mask and return ``(final_mask_np, mask_tensor)``."""
    import torch

    if constraint is None and precomputed_mask is None:
        return None, None
    mask = precomputed_mask if precomputed_mask is not None else constraint.build(img_bgr)[0]
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape != img_bgr.shape[:2]:
        raise ValueError("precomputed mask shape must match the input image")
    final_mask = mask.copy()
    mask_t = torch.from_numpy(mask).to(device=device, dtype=dtype)[None, None]
    return final_mask, mask_t


def initialize_full_image_delta(
    x0,
    eps_px: float,
    *,
    random_start: bool = False,
    init_eps: float | None = None,
    seed: int = 0,
    mask_t=None,
):
    """Create the initial perturbation tensor ``delta`` for full-image attacks.

    When ``random_start`` is True and ``eps_px > 0``, samples ``Uniform(-init_px, +init_px)``
    deterministically on CPU via ``torch.Generator`` (for cross-device reproducibility),
    applies the optional spatial mask, and clips ``x0 + delta`` to ``[0, 255]``.
    """
    import torch

    if not random_start or eps_px <= 0:
        return torch.zeros_like(x0)
    init_px = float(init_eps) * PIXEL_MAX if init_eps is not None else min(float(eps_px), 0.001 * PIXEL_MAX)
    if init_px <= 0 or init_px > float(eps_px) + 1e-12:
        raise ValueError(f"init_eps must be in (0, eps], got init_px={init_px}, eps_px={eps_px}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    delta = torch.empty(x0.shape, dtype=x0.dtype).uniform_(-init_px, init_px, generator=generator)
    delta = delta.to(device=x0.device)
    if mask_t is not None:
        delta = delta * mask_t
    return clip_pixel_range(x0 + delta) - x0


def quantize_rgb_tensor_to_bgr(adv_tensor, *, quantization: str = "trunc") -> np.ndarray:
    """Convert a (1, 3, H, W) RGB float tensor in [0, 255] to uint8 BGR ndarray."""
    if quantization not in VALID_QUANTIZATIONS:
        raise ValueError(f"unsupported quantization mode: {quantization!r}")
    rgb = adv_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    if quantization == "round":
        rgb = np.rint(rgb)
    rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
