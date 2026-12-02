"""Geometry definitions, effective-area matching, and repeated-measures statistics for SLIC area controls."""
from __future__ import annotations

import hashlib
import math
from typing import Iterable

import cv2
import numpy as np


def arcface_crop_support(image_shape: tuple[int, int], affine_matrix: np.ndarray, aligned_size: int = 112) -> np.ndarray:
    """Return HxW bool mask of pixels having nonzero weight in ArcFace differentiable grid_sample."""
    import torch
    import torch.nn.functional as F
    from advface.attacks.pgd import _cv2M_to_torch_theta

    height, width = int(image_shape[0]), int(image_shape[1])
    theta = torch.from_numpy(_cv2M_to_torch_theta(affine_matrix, height, width, dst_H=aligned_size, dst_W=aligned_size))
    grid = F.affine_grid(theta, (1, 1, aligned_size, aligned_size), align_corners=True)
    probe = torch.ones((1, 1, height, width), dtype=torch.float32, requires_grad=True)
    sampled = F.grid_sample(probe, grid, mode="bilinear", align_corners=True, padding_mode="zeros")
    grad, = torch.autograd.grad(sampled.sum(), probe)
    return (grad.squeeze().detach().cpu().numpy() > 0)


def facial_convex_hull(landmarks_xy: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Return HxW bool mask of the convex hull covering all 68 facial landmarks."""
    height, width = int(image_shape[0]), int(image_shape[1])
    pts = np.rint(np.asarray(landmarks_xy, dtype=np.float32)).astype(np.int32)
    hull = cv2.convexHull(pts)
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(canvas, hull, 1)
    return canvas.astype(bool)


def measure_mask_geometry(
    mask: np.ndarray,
    *,
    arc_support: np.ndarray,
    face_hull: np.ndarray,
    landmark_mask: np.ndarray,
) -> dict[str, float | int]:
    """Compute full-image, effective-face, overlap, dispersion, and fragmentation geometry metrics."""
    m = np.asarray(mask, dtype=bool)
    arc = np.asarray(arc_support, dtype=bool)
    hull = np.asarray(face_hull, dtype=bool)
    lm = np.asarray(landmark_mask, dtype=bool)
    total = int(m.size)
    area = int(m.sum())
    eff_arc = int((m & arc).sum())
    eff_hull = int((m & hull).sum())
    overlap_lm = int((m & lm).sum())
    union_lm = int((m | lm).sum())

    num_labels, _ = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
    components = max(0, int(num_labels) - 1)

    if area > 0:
        ys, xs = np.nonzero(m)
        cy, cx = float(ys.mean()), float(xs.mean())
        spatial_rms_dispersion = float(np.sqrt(np.mean((ys - cy) ** 2 + (xs - cx) ** 2)))
    else:
        spatial_rms_dispersion = 0.0

    # 4-neighborhood boundary length (perimeter proxy)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    perimeter = int(
        np.sum(m != padded[:-2, 1:-1])
        + np.sum(m != padded[2:, 1:-1])
        + np.sum(m != padded[1:-1, :-2])
        + np.sum(m != padded[1:-1, 2:])
    )

    return {
        "total_pixels": total,
        "mask_pixels": area,
        "mask_coverage": area / total if total else 0.0,
        "effective_arc_pixels": eff_arc,
        "effective_arc_ratio": eff_arc / area if area else 0.0,
        "arc_support_pixels": int(arc.sum()),
        "arc_support_coverage": eff_arc / int(arc.sum()) if int(arc.sum()) else 0.0,
        "effective_hull_pixels": eff_hull,
        "effective_hull_ratio": eff_hull / area if area else 0.0,
        "landmark_overlap_pixels": overlap_lm,
        "landmark_overlap_ratio": overlap_lm / area if area else 0.0,
        "landmark_iou": overlap_lm / union_lm if union_lm else 0.0,
        "connected_components": components,
        "perimeter_edges": perimeter,
        "spatial_rms_dispersion_px": spatial_rms_dispersion,
    }


def draw_seed(root_seed: int, protocol: str, identity_id: str, draw_index: int, salt: int = 0) -> int:
    token = f"{root_seed}:{protocol}:{identity_id}:{draw_index}" + (f":{salt}" if salt else "")
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")


def match_weighted_superpixels(
    labels: np.ndarray,
    candidate_weights: dict[int, int],
    target_weight: int,
    seed: int,
) -> tuple[np.ndarray, list[int], int]:
    """Select whole superpixels from ``candidate_weights`` minimizing ``|sum(weights) - target_weight|``.

    Uses prefix-reachability DP and seeded label order. Equal-error totals are
    sampled uniformly; reconstruction is order-dependent. Returns ``(mask_bool, chosen_labels, achieved_weight)``.
    """
    if target_weight < 0:
        raise ValueError("target_weight must be non-negative")
    items = sorted((int(k), int(v)) for k, v in candidate_weights.items() if v > 0)
    if not items or target_weight == 0:
        return np.zeros(labels.shape, dtype=bool), [], 0
    max_possible = sum(v for _, v in items)
    cap = min(max_possible, target_weight + max(v for _, v in items))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    mask_bits = (1 << (cap + 1)) - 1
    reach = [1]
    for idx in order:
        weight = items[int(idx)][1]
        prior = reach[-1]
        reach.append((prior | (prior << weight)) & mask_bits)

    best_sum = 0
    for err in range(cap + 1):
        feasible = [s for s in sorted({target_weight - err, target_weight + err}) if 0 <= s <= cap and ((reach[-1] >> s) & 1)]
        if feasible:
            best_sum = int(rng.choice(feasible))
            break

    remaining = best_sum
    chosen: list[int] = []
    for offset in range(len(order), 0, -1):
        idx = int(order[offset - 1])
        label_id, weight = items[idx]
        if remaining >= weight and ((reach[offset - 1] >> (remaining - weight)) & 1):
            chosen.append(label_id)
            remaining -= weight
    assert remaining == 0
    chosen_sorted = sorted(chosen)
    return np.isin(labels, chosen_sorted), chosen_sorted, best_sum


def sample_face_effective_controls(
    labels: np.ndarray,
    arc_support: np.ndarray,
    target_effective_pixels: int,
    *,
    identity_id: str,
    root_seed: int = 20261202,
    num_draws: int = 5,
    min_arc_fraction: float = 0.5,
) -> list[dict]:
    """Sample ``num_draws`` distinct whole-superpixel masks from superpixels predominantly inside ``arc_support``.

    Each draw matches ``sum_{s in C} |S_s ∩ arc_support|`` to ``target_effective_pixels``.
    """
    unique_labels = np.unique(labels)
    candidate_weights: dict[int, int] = {}
    for lab in unique_labels:
        seg = labels == lab
        seg_total = int(seg.sum())
        seg_arc = int((seg & arc_support).sum())
        if seg_total > 0 and (seg_arc / seg_total) >= min_arc_fraction and seg_arc > 0:
            candidate_weights[int(lab)] = seg_arc

    draws: list[dict] = []
    seen_sets: set[tuple[int, ...]] = set()
    for draw_idx in range(num_draws):
        chosen_mask = None
        chosen_labels: list[int] = []
        achieved = 0
        used_seed = 0
        for salt in range(32):
            seed = draw_seed(root_seed, "face_effective_slic", identity_id, draw_idx, salt=salt)
            mask, labs, got = match_weighted_superpixels(labels, candidate_weights, target_effective_pixels, seed)
            key = tuple(labs)
            if key not in seen_sets or salt == 31:
                seen_sets.add(key)
                chosen_mask, chosen_labels, achieved, used_seed = mask, labs, got, seed
                break
        assert chosen_mask is not None
        draws.append({
            "draw": draw_idx,
            "seed": used_seed,
            "selected_labels": chosen_labels,
            "achieved_effective_pixels": achieved,
            "target_effective_pixels": int(target_effective_pixels),
            "effective_error_pixels": int(achieved - target_effective_pixels),
            "mask": chosen_mask,
        })
    return draws


def within_identity_repeated_measures(
    landmark_values: Iterable[float],
    control_draw_matrix: Iterable[Iterable[float]],
    *,
    bootstrap_draws: int = 20000,
    seed: int = 20261202,
) -> dict[str, float | int | None]:
    """Identity-level paired inference treating K draws per identity as repeated measures.

    ``landmark_values`` has length N; ``control_draw_matrix`` has shape (N, K).
    Computes per-identity mean control outcome, paired difference D_i = landmark_i - mean(ctrl_i),
    cluster bootstrap 95% CI across identities, Wilcoxon signed-rank p-value, and ICC(1).
    """
    from scipy.stats import wilcoxon

    lm = np.asarray(list(landmark_values), dtype=np.float64)
    ctrl_rows = [np.asarray(list(row), dtype=np.float64) for row in control_draw_matrix]
    if lm.ndim != 1 or len(lm) != len(ctrl_rows) or not len(lm):
        raise ValueError("landmark_values and control_draw_matrix must share non-empty length N")
    if not np.isfinite(lm).all() or any(not len(r) or not np.isfinite(r).all() for r in ctrl_rows):
        raise ValueError("each identity requires finite landmark and control outcomes")
    ctrl_means = np.array([float(r.mean()) for r in ctrl_rows], dtype=np.float64)
    diffs = lm - ctrl_means
    nonzero = diffs[diffs != 0]
    if len(nonzero) > 0:
        w = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="auto")
        wilcoxon_p = float(w.pvalue)
    else:
        wilcoxon_p = 1.0

    rng = np.random.default_rng(seed)
    boot = rng.choice(diffs, size=(bootstrap_draws, len(diffs)), replace=True).mean(axis=1)
    ci_low, ci_high = [float(x) for x in np.quantile(boot, [0.025, 0.975])]

    # One-way random-effects variance decomposition / ICC(1) across K draws per identity
    ks = [len(r) for r in ctrl_rows]
    if len(set(ks)) == 1 and ks[0] > 1 and len(ctrl_rows) > 1:
        mat = np.vstack(ctrl_rows)
        n_id, k = mat.shape
        grand_mean = mat.mean()
        ss_between = k * float(np.sum((mat.mean(axis=1) - grand_mean) ** 2))
        ss_within = float(np.sum((mat - mat.mean(axis=1, keepdims=True)) ** 2))
        ms_between = ss_between / (n_id - 1)
        ms_within = ss_within / (n_id * (k - 1))
        denom = ms_between + (k - 1) * ms_within
        icc = float((ms_between - ms_within) / denom) if denom > 0 else 0.0
        within_sd = float(math.sqrt(ms_within))
    else:
        icc = None
        within_sd = None

    return {
        "n_identities": int(len(lm)),
        "landmark_mean": float(lm.mean()),
        "control_mean_of_identity_means": float(ctrl_means.mean()),
        "paired_diff_mean": float(diffs.mean()),
        "paired_diff_median": float(np.median(diffs)),
        "bootstrap_ci_low": ci_low,
        "bootstrap_ci_high": ci_high,
        "wilcoxon_p": wilcoxon_p,
        "control_within_identity_sd": within_sd,
        "control_icc": icc,
    }
