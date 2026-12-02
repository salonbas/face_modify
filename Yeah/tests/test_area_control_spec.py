"""Tests for Task 3 equal-area control geometry, effective face area, and repeated-measures stats."""
from __future__ import annotations

import numpy as np
import pytest

from advface.constraints.area_control import (
    facial_convex_hull,
    match_weighted_superpixels,
    measure_mask_geometry,
    sample_face_effective_controls,
    within_identity_repeated_measures,
)


def test_weighted_superpixel_matching_is_seeded_and_exact():
    labels = np.repeat([0, 1, 2, 3], 10).reshape(4, 10)
    weights = {0: 5, 1: 8, 2: 4, 3: 7}
    mask1, sel1, got1 = match_weighted_superpixels(labels, weights, target_weight=12, seed=99)
    mask2, sel2, got2 = match_weighted_superpixels(labels, weights, target_weight=12, seed=99)
    assert got1 == 12
    assert sel1 == sel2
    np.testing.assert_array_equal(mask1, mask2)
    assert sum(weights[k] for k in sel1) == got1


def test_face_effective_controls_produce_distinct_draws_within_arc_support():
    # 20x20 grid divided into 10x10 quadrants (4 superpixels of 100 px each, plus 2 more)
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[:10, :10] = 0
    labels[:10, 10:] = 1
    labels[10:, :10] = 2
    labels[10:, 10:] = 3
    # Add sub-blocks inside right half so there are enough combinations
    labels[:5, 10:] = 4
    labels[10:15, 10:] = 5
    arc_support = np.zeros((20, 20), dtype=bool)
    arc_support[:, 5:] = True  # superpixel 0 only has 50% in arc_support; 1..5 have 100%
    draws = sample_face_effective_controls(
        labels, arc_support, target_effective_pixels=150, identity_id="Demo_User", num_draws=3
    )
    assert len(draws) == 3
    for d in draws:
        assert d["achieved_effective_pixels"] == 150
        assert d["effective_error_pixels"] == 0
        assert d["mask"].dtype == bool
    assert len({tuple(d["selected_labels"]) for d in draws}) == 3


def test_measure_mask_geometry_and_facial_hull():
    pts = np.array([[5, 5], [15, 5], [15, 15], [5, 15]], dtype=np.float32)
    hull = facial_convex_hull(pts, (20, 20))
    assert hull[10, 10]
    assert not hull[0, 0]
    arc = np.zeros((20, 20), dtype=bool)
    arc[4:16, 4:16] = True
    lm = np.zeros((20, 20), dtype=bool)
    lm[6:10, 6:10] = True
    stats = measure_mask_geometry(lm, arc_support=arc, face_hull=hull, landmark_mask=lm)
    assert stats["mask_pixels"] == 16
    assert stats["effective_arc_pixels"] == 16
    assert stats["effective_arc_ratio"] == pytest.approx(1.0)
    assert stats["connected_components"] == 1
    assert stats["landmark_iou"] == pytest.approx(1.0)


def test_within_identity_repeated_measures_inference():
    lm = [0.8, 0.7, 0.9, 0.6, 0.85, 0.75]
    ctrl = [
        [0.3, 0.35, 0.25],
        [0.2, 0.25, 0.3],
        [0.4, 0.35, 0.45],
        [0.1, 0.15, 0.2],
        [0.3, 0.32, 0.28],
        [0.25, 0.2, 0.3],
    ]
    res = within_identity_repeated_measures(lm, ctrl, bootstrap_draws=2000, seed=1)
    assert res["n_identities"] == 6
    assert res["paired_diff_mean"] > 0.45
    assert res["bootstrap_ci_low"] > 0.3
    assert res["wilcoxon_p"] < 0.05
    assert res["control_icc"] is not None and res["control_icc"] > 0.5
