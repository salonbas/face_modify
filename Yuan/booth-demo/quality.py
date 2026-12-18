"""Image quality for a probe and its compressed copy."""

import math
import sys
from functools import lru_cache
from photos import decode


@lru_cache(maxsize=2)
def perceptual_model(name):
    if name == "lpips":
        import lpips

        return lpips.LPIPS(net="alex", verbose=False).eval()

    from DISTS_pytorch import DISTS

    return DISTS().eval()


def measure(original, compressed):
    import cv2
    import numpy as np

    def rgb(blob):
        return cv2.cvtColor(decode(blob), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    before, after = rgb(original), rgb(compressed)
    if before.shape != after.shape:
        raise ValueError("兩張品質量測影像的尺寸需相同。")

    values = {}

    def record(name, calculate):
        try:
            value = float(calculate())
            if math.isfinite(value):
                values[name] = value
        except Exception as error:
            print(f"影像品質 {name.upper()}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def ssim():
        from skimage.metrics import structural_similarity

        return structural_similarity(before, after, channel_axis=2, data_range=1.0)

    record("ssim", ssim)
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError:
        return values

    def tensor(image):
        data = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)
        height, width = data.shape[-2:]
        scale = min(1.0, 256 / max(height, width))
        if scale < 1.0:
            size = (max(1, round(height * scale)), max(1, round(width * scale)))
            return functional.interpolate(data, size=size, mode="bilinear", align_corners=False)
        return data

    with torch.inference_mode():
        left, right = tensor(before), tensor(after)
        record("lpips", lambda: perceptual_model("lpips")(left * 2 - 1, right * 2 - 1).item())
        record("dists", lambda: perceptual_model("dists")(left, right).item())
    return values
