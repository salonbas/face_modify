#!/usr/bin/env python3
"""Geometry-only audit & specification generator for Task 3 equal-area SLIC controls.

Reads the existing Development 20 full-image SLIC control pilot (C1) read-only,
computes effective actionable face area inside ArcFace's differentiable crop and
68-landmark convex hull, constructs & validates the Face-Effective Equal-Area
SLIC Control specification (C2, K=5 draws, zero attack images generated), and
exports the formal audit under ``results/control_spec_v2/``.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
from insightface.utils import face_align

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from advface.attack_artifact import _atomic_bytes, sha256
from advface.constraints import LandmarkSuperpixelMask
from advface.constraints.area_control import (
    arcface_crop_support,
    facial_convex_hull,
    measure_mask_geometry,
    sample_face_effective_controls,
)
from advface.image_io import load_bgr
from advface.models.insightface_app import create_face_app, pick_best_face

C1_CSV = ROOT / "results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/dev20_slic_control.csv"
SPLIT_20 = ROOT / "data/datasets/lfw/evaluation_splits/attack_dev.csv"
SPLIT_100 = ROOT / "data/datasets/lfw/evaluation_splits/v2/development.csv"
OUT_DIR = ROOT / "results/control_spec_v2"
ROOT_SEED = 20261202


def write_csv(path: Path, rows: list[dict]) -> None:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_bytes(path, buf.getvalue().encode("utf-8"))


def main() -> int:
    started = time.monotonic()
    with SPLIT_20.open(newline="", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    with SPLIT_100.open(newline="", encoding="utf-8") as f:
        development = {row["identity_id"]: row for row in csv.DictReader(f)}
    if len(split_rows) != 20 or len({row["identity_id"] for row in split_rows}) != 20:
        raise ValueError("the control cohort must contain exactly 20 distinct identities")
    for row in split_rows:
        pair = development.get(row["identity_id"])
        if not pair or any(pair[key] != row[key] for key in ("reference_image", "probe_image")):
            raise ValueError(f"control pair differs from Development 100: {row['identity_id']}")

    with C1_CSV.open(newline="", encoding="utf-8") as f:
        c1_rows = list(csv.DictReader(f))
    c1_by_id: dict[str, list[dict]] = {}
    for row in c1_rows:
        c1_by_id.setdefault(row["identity"], []).append(row)

    app = create_face_app()
    mask_builder = LandmarkSuperpixelMask()

    c1_geom_rows: list[dict] = []
    c2_geom_rows: list[dict] = []
    lm_geom_rows: list[dict] = []

    for row in split_rows:
        ident = row["identity_id"]
        b = load_bgr(ROOT / row["probe_image"])
        face = pick_best_face(app.get(b), ident)
        _, M = face_align.norm_crop2(b, face.kps, 112)
        arc_support = arcface_crop_support(b.shape[:2], M)
        lm_mask, _, landmarks = mask_builder.build(b, app=app)
        lm_bool = lm_mask.astype(bool)
        hull = facial_convex_hull(landmarks, b.shape[:2])
        labels = mask_builder.segmentation(b)

        lm_stats = measure_mask_geometry(lm_bool, arc_support=arc_support, face_hull=hull, landmark_mask=lm_bool)
        lm_geom_rows.append({"identity_id": ident, "condition": "landmark_slic", **lm_stats})

        # Audit existing C1 full-image equal-area draws (read-only)
        for draw_row in c1_by_id.get(ident, []):
            if draw_row.get("status") == "formal_clean_skip":
                continue
            selected = [int(x) for x in draw_row["labels"].split()]
            ctrl_mask = np.isin(labels, selected)
            stats = measure_mask_geometry(ctrl_mask, arc_support=arc_support, face_hull=hull, landmark_mask=lm_bool)
            c1_geom_rows.append({
                "identity_id": ident,
                "condition": "c1_full_image_equal_area",
                "draw": int(draw_row["draw"]),
                "seed": int(draw_row["seed"]),
                "area_error_total_px": int(ctrl_mask.sum()) - int(lm_bool.sum()),
                "area_error_effective_arc_px": stats["effective_arc_pixels"] - lm_stats["effective_arc_pixels"],
                **stats,
            })

        # Construct & audit C2 face-effective equal-area draws (K=5)
        c2_draws = sample_face_effective_controls(
            labels,
            arc_support,
            int(lm_stats["effective_arc_pixels"]),
            identity_id=ident,
            root_seed=ROOT_SEED,
            num_draws=5,
            min_arc_fraction=0.5,
        )
        for d in c2_draws:
            stats = measure_mask_geometry(d["mask"], arc_support=arc_support, face_hull=hull, landmark_mask=lm_bool)
            c2_geom_rows.append({
                "identity_id": ident,
                "condition": "c2_face_effective_equal_area",
                "draw": d["draw"],
                "seed": d["seed"],
                "selected_labels": " ".join(map(str, d["selected_labels"])),
                "area_error_total_px": stats["mask_pixels"] - lm_stats["mask_pixels"],
                "area_error_effective_arc_px": d["effective_error_pixels"],
                **stats,
            })

    def summarize_group(rows: list[dict]) -> dict:
        keys = (
            "mask_pixels",
            "mask_coverage",
            "effective_arc_pixels",
            "effective_arc_ratio",
            "effective_hull_pixels",
            "effective_hull_ratio",
            "landmark_overlap_ratio",
            "landmark_iou",
            "connected_components",
            "spatial_rms_dispersion_px",
        )
        out = {"n_rows": len(rows)}
        for k in keys:
            vals = [float(r[k]) for r in rows]
            out[k] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        if "area_error_effective_arc_px" in rows[0]:
            errs = [abs(int(r["area_error_effective_arc_px"])) for r in rows]
            out["max_abs_effective_arc_error_px"] = int(max(errs))
        return out

    c2_distinct_check = all(
        len({r["selected_labels"] for r in c2_geom_rows if r["identity_id"] == ident}) == 5
        for ident in {r["identity_id"] for r in c2_geom_rows}
    )

    if len(c1_geom_rows) != 60 or any(r["area_error_total_px"] for r in c1_geom_rows):
        raise ValueError("C1 geometry did not reproduce all 60 full-image matches")
    if len(c2_geom_rows) != 100 or not c2_distinct_check or any(
        r["area_error_effective_arc_px"] for r in c2_geom_rows
    ):
        raise ValueError("C2 geometry lacks five distinct exact matches for every identity")

    audit = {
        "protocol": "slic_area_control_spec_v2",
        "cohort_manifest": str(SPLIT_20.relative_to(ROOT)),
        "cohort_sha256": sha256(SPLIT_20),
        "c1_source_csv": str(C1_CSV.relative_to(ROOT)),
        "c1_source_sha256": sha256(C1_CSV),
        "root_seed": ROOT_SEED,
        "generated_attacks": 0,
        "ready_for_attack_experiment": False,
        "blocking_gate_status": "INDEPENDENT_PENDING_STAGE",
        "blocking_reasons": [
            "Baseline V2 Development 100 landmark-mask benchmark must finish and pass acceptance before paired control-vs-landmark attack comparisons.",
            "Existing C1 (full-image equal-area) 60-mask pilot matches total image pixels (mean 7,789.9) but averages only 29.3% (min 0.6%) inside ArcFace's differentiable crop support vs 97.2% for Landmark-SLIC, confounding spatial selection with actionable face-region area.",
            "C1 has only K=3 draws per identity; C2 (face-effective equal-area, K=5) matches the binary crop-support pixel count and is staged as an independent follow-up experiment.",
        ],
        "landmark_summary": summarize_group(lm_geom_rows),
        "c1_full_image_summary": summarize_group(c1_geom_rows),
        "c2_face_effective_summary": summarize_group(c2_geom_rows),
        "c2_all_5_draws_distinct_per_identity": c2_distinct_check,
        "statistical_specification": {
            "primary_unit": "identity (paired contrast D_i = Y_i^landmark - mean_k(Y_{i,k}^control))",
            "within_identity_repeated_measures": "Use the mean of the K draws for each paired identity contrast. Report pooled within-identity SD and ICC(1) for balanced complete draws.",
            "inference": "Resample identities with replacement (20,000 draws; seed 20261202) for a percentile 95% CI of mean D_i. Two-sided Wilcoxon uses SciPy auto handling of ties and zeros, with p=1 if every D_i is zero.",
            "two_control_questions": {
                "C1_full_image_equal_area": "Compares Landmark-SLIC with full-image seeded SLIC at equal image area, allowing crop-support area to differ.",
                "C2_face_effective_equal_area": "Compares Landmark-SLIC with seeded SLIC at equal binary ArcFace crop-support area. Total area, hull overlap and interpolation weights may differ.",
            },
        },
        "wall_seconds": time.monotonic() - started,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "landmark_geometry.csv", lm_geom_rows)
    write_csv(OUT_DIR / "c1_full_image_geometry.csv", c1_geom_rows)
    write_csv(OUT_DIR / "c2_face_effective_geometry.csv", c2_geom_rows)
    _atomic_bytes(OUT_DIR / "control_spec_audit.json", (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps({
        "landmark_eff_arc_mean": audit["landmark_summary"]["effective_arc_pixels"]["mean"],
        "landmark_eff_arc_ratio": audit["landmark_summary"]["effective_arc_ratio"]["mean"],
        "c1_eff_arc_mean": audit["c1_full_image_summary"]["effective_arc_pixels"]["mean"],
        "c1_eff_arc_ratio": audit["c1_full_image_summary"]["effective_arc_ratio"]["mean"],
        "c2_eff_arc_mean": audit["c2_face_effective_summary"]["effective_arc_pixels"]["mean"],
        "c2_eff_arc_ratio": audit["c2_face_effective_summary"]["effective_arc_ratio"]["mean"],
        "c2_max_abs_eff_err": audit["c2_face_effective_summary"]["max_abs_effective_arc_error_px"],
        "c2_distinct": c2_distinct_check,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
