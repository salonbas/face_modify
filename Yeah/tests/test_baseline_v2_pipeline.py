"""Unit & fail-closed acceptance tests for the Baseline V2 offline pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from advface.experiments import baseline_v2 as bv2


ROOT = Path(__file__).resolve().parents[1]


def test_identity_attack_seed_is_deterministic_and_positive_63bit():
    s1 = bv2.identity_attack_seed(20261202, "Adrian_McPherson")
    s2 = bv2.identity_attack_seed(20261202, "Adrian_McPherson")
    s3 = bv2.identity_attack_seed(20261202, "Ahmad_Masood")
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < (1 << 63)


def test_mcnemar_exact_and_bootstrap_known_values():
    # 4 concordant (1,1), 4 gain (1,0), 0 loss (0,1), 2 concordant (0,0) => n=10, diff=+40 pp, p=0.125
    x = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    res = bv2.mcnemar_exact_and_bootstrap(x, y, bootstrap_draws=2000, seed=42)
    assert res["n"] == 10
    assert res["gain"] == 4
    assert res["loss"] == 0
    assert res["difference_pp"] == pytest.approx(40.0)
    assert res["mcnemar_exact_p"] == pytest.approx(0.125)
    assert res["ci_low_pp"] > 0.0


def test_preflight_fails_closed_on_missing_checkpoint(monkeypatch):
    cfg = bv2.load_config(ROOT / "configs/lfw_dev_100_baseline_v2.json")
    orig = bv2.model_checkpoint_paths

    def broken_paths(root):
        d = orig(root)
        d["arcface"] = root / "models/missing_arcface.onnx"
        return d

    monkeypatch.setattr(bv2, "model_checkpoint_paths", broken_paths)
    report = bv2.run_preflight(ROOT, cfg, allow_dirty=True, verify_all_lfw_jpegs=False)
    assert report["decision"] == "NOT READY"
    assert any("missing arcface checkpoint" in p for p in report["problems"])


def test_preflight_fails_closed_on_insufficient_disk(monkeypatch):
    cfg = bv2.load_config(ROOT / "configs/lfw_dev_100_baseline_v2.json")
    monkeypatch.setattr(bv2.shutil, "disk_usage", lambda _p: bv2.shutil._ntuple_diskusage(100, 50, 50))
    report = bv2.run_preflight(ROOT, cfg, allow_dirty=True, verify_all_lfw_jpegs=False, min_free_disk_bytes=1024)
    assert report["decision"] == "NOT READY"
    assert any("insufficient free disk space" in p for p in report["problems"])


def test_baseline_v2_config_matches_split_hashes():
    cfg = bv2.load_config(ROOT / "configs/lfw_dev_100_baseline_v2.json")
    assert bv2.sha256(ROOT / cfg["split"]) == cfg["split_sha256"]
    assert bv2.sha256(ROOT / cfg["oos_split"]) == cfg["oos_split_sha256"]
    assert cfg["attack"]["random_start"] is True
    assert cfg["attack"]["padding_mode"] == "zeros"
    assert cfg["attack"]["quantization"] == "round"
    assert cfg["attack"]["serialized_linf_bound"] == 0.04
