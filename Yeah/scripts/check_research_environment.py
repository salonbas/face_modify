#!/usr/bin/env python3
"""Read-only completeness check for the research reproducibility contract.

The checker distinguishes a downloaded Git-LFS object from an LFS pointer. It
never downloads assets and is safe to run in a fresh clone.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
import hashlib
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
MANIFEST = json.loads((PROJECT_ROOT / "models/checkpoint_manifest.json").read_text())


def asset_state(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing: {path}"
    try:
        with path.open("rb") as handle:
            if handle.read(len(LFS_POINTER_HEADER)) == LFS_POINTER_HEADER:
                return False, f"Git LFS pointer not downloaded: {path}"
    except OSError as exc:
        return False, f"unreadable: {path} ({exc})"
    return True, str(path)


def repository_file(relative_path: str) -> tuple[bool, str]:
    return asset_state(PROJECT_ROOT / relative_path)


def checkpoint_state(relative_path: str, model: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / relative_path
    present, detail = asset_state(path)
    if not present:
        return present, detail
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    expected = MANIFEST[model]["sha256"]
    return digest == expected, f"{path} SHA-256 {digest}" + ("" if digest == expected else f" != {expected}")


def checksum_state(relative_path: str, expected: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / relative_path
    present, detail = asset_state(path)
    if not present:
        return present, detail
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return digest == expected, f"{path} SHA-256 {digest}" + ("" if digest == expected else f" != {expected}")


def source_state(relative_path: str, model: str) -> tuple[bool, str]:
    path = PROJECT_ROOT / relative_path
    present, detail = asset_state(path)
    if not present:
        return present, detail
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    expected = MANIFEST[model]["model_source_sha256"]
    return digest == expected, f"{path} SHA-256 {digest}" + ("" if digest == expected else f" != {expected}")


def development_images_state() -> tuple[bool, str]:
    lfw = PROJECT_ROOT / "data/datasets/lfw"
    images = lfw / "images"
    try:
        expected = {
            relative: digest
            for digest, relative in (
                line.split("  ", 1) for line in (lfw / "images_sha256.txt").read_text().splitlines()
            )
        }
        with (lfw / "evaluation_splits/v2/development.csv").open(newline="") as handle:
            paths = {
                PROJECT_ROOT / row[column]
                for row in csv.DictReader(handle)
                for column in ("reference_image", "probe_image")
            }
        if len(paths) != 200:
            return False, f"expected 200 Development JPEGs, found {len(paths)} in the split"
        for path in sorted(paths):
            digest = expected[path.relative_to(images).as_posix()]
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest:
                return False, f"LFW checksum mismatch: {path}"
    except (OSError, KeyError, ValueError) as exc:
        return False, f"cannot verify Development JPEGs: {exc}"
    return True, f"{images} (200 Development JPEGs, SHA-256 verified)"


def report(label: str, state: tuple[bool, str]) -> bool:
    present, detail = state
    print(f"{'✓' if present else '✗'} {label}: {detail}")
    return present


def main() -> int:
    insightface = PROJECT_ROOT / "models/insightface/buffalo_l"
    required = (
        ("manifest", repository_file("data/datasets/lfw/manifest.csv")),
        ("LFW Development images", development_images_state()),
        ("ArcFace / buffalo_l recognition model", checkpoint_state("models/insightface/buffalo_l/w600k_r50.onnx", "arcface")),
        ("detector", asset_state(insightface / "det_10g.onnx")),
        ("68-point landmark model", asset_state(insightface / "1k3d68.onnx")),
        ("FaceNet VGGFace2 weight", checkpoint_state("models/facenet/20180402-114759-vggface2.pt", "facenet")),
        ("AdaFace weight", checkpoint_state("models/adaface/adaface_ir50_ms1mv2.ckpt", "adaface")),
        ("MobileFaceNet weight", checkpoint_state("models/insightface/buffalo_sc/w600k_mbf.onnx", "mobilefacenet")),
        ("MobileFaceNet detector", checksum_state("models/insightface/buffalo_sc/det_500m.onnx", MANIFEST["mobilefacenet"]["detector_sha256"])),
        ("MagFace weight", checkpoint_state("models/magface/magface_iresnet100_ms1mv2.pth", "magface")),
        ("AdaFace source", source_state("models/third_party/adaface/net.py", "adaface")),
        ("MagFace source", source_state("models/third_party/magface/iresnet.py", "magface")),
        ("ArcFace calibration", repository_file("results/calibration/arcface_lfw_v1/thresholds.json")),
        ("FaceNet calibration", repository_file("results/calibration/facenet_lfw_v1/thresholds.json")),
        *((f"{name} v2 calibration", repository_file(f"results/calibration/{name}_lfw_v2/thresholds.json")) for name in MANIFEST),
        ("Development 100 split", repository_file("data/datasets/lfw/evaluation_splits/v2/development.csv")),
        ("OOS 228 split", repository_file("data/datasets/lfw/evaluation_splits/v2/oos.csv")),
        ("Baseline V1 manifest", repository_file("results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/formal_sha256.txt")),
        ("Baseline V2 manifest", repository_file("results/transfer/lfw_dev_100_five_model_v2/analysis/manifest_sha256.txt")),
    )

    # Do not short-circuit: a clean-clone diagnosis must display every missing
    # asset, not merely the first one.
    complete = all([report(label, state) for label, state in required])
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
