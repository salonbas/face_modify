"""Regression checks for the new follow-up analysis contracts."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dev20_slic_area_control import nearest_area
from stored_png_robustness import CONDITIONS, cosine, embedding, transform
from summarize_stored_png_robustness import success


@pytest.mark.parametrize("condition", CONDITIONS)
def test_transform_same_image_is_deterministic(condition):
    image = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    result = transform(image, condition)
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, transform(image, condition))


def test_area_matching_is_seeded_and_whole_segment():
    labels = np.repeat([0, 3, 8], [3, 5, 8])
    exact, selected = nearest_area(labels, 8, 12)
    repeated, second = nearest_area(labels, 8, 12)
    np.testing.assert_array_equal(exact, repeated)
    np.testing.assert_array_equal(exact, np.isin(labels, selected))
    assert selected == second
    assert exact.sum() == 8
    assert nearest_area(labels, 1, 12)[0].sum() == 0


def test_clean_rejection_and_failed_detection_are_not_attack_success():
    threshold = .5
    assert success({"clean": .5, "attack": .49}, threshold)
    assert not success({"clean": .499, "attack": .1}, threshold)
    assert not success({"clean": .5, "attack": .5}, threshold)
    assert not success({"clean": .6, "attack": None}, threshold)
    assert cosine(np.array([3., 0.]), np.array([0., -2.])) == 0

def test_recognizes_observed_arcface_detection_error():
    class Detector:
        def get_embedding(self, image, label):
            raise ValueError(f"圖片中沒有偵測到人臉：{label}")

    vector, error = embedding(Detector(), None, "clean:B")
    assert vector is None
    assert error.endswith("clean:B")
