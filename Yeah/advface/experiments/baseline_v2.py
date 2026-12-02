"""Modular offline pipeline helpers for Baseline V2 (LFW Dev 100, five models)."""
from __future__ import annotations

import csv
import gc
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from advface.attack_artifact import _atomic_bytes, config_hash, save as save_attack_artifact, sha256, validate as validate_attack_artifact
from advface.attacks.registry import ATTACKS, AttackConfig
from advface.constraints import LandmarkSuperpixelMask
from advface.evaluation.multi_victim import MODELS, load_v2_thresholds, summarize as summarize_multi_victim
from advface.evaluation.similarity import cosine_similarity
from advface.image_io import load_bgr
from advface.models import load_embedder

DETECTION_ERROR_TOKENS = (
    "alignment failed",
    "no face",
    "找不到臉",
    "偵測不到",
    "未偵測",
    "沒有偵測到",
)

AUXILIARY_ASSETS = {
    "models/insightface/buffalo_l/det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "models/insightface/buffalo_l/1k3d68.onnx": "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
}

PERCEPTUAL_TORCH_WEIGHTS = {
    "alexnet-owt-7be5be79.pth": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "vgg16-397923af.pth": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
}


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"cannot write empty CSV without fieldnames: {path}")
    cols = fieldnames or list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_bytes(path, buf.getvalue().encode("utf-8"))


def method_slug(method: str) -> str:
    return method.lower().replace("-", "_").replace("+", "_")


def identity_attack_seed(root_seed: int, identity_id: str) -> int:
    """Derive a deterministic 63-bit positive seed per identity (identical across methods)."""
    digest = hashlib.sha256(f"{root_seed}:{identity_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF


def environment_snapshot() -> dict[str, Any]:
    packages = (
        "torch",
        "torchvision",
        "numpy",
        "opencv-python",
        "onnxruntime",
        "insightface",
        "facenet-pytorch",
        "scikit-image",
        "lpips",
        "DISTS-pytorch",
        "scipy",
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def available_memory_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
        return 0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError):
        pass
    if sys.platform == "darwin":
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False)
        if vm.returncode == 0:
            import re

            page = re.search(r"page size of (\d+) bytes", vm.stdout)
            counts = [
                int(re.search(r"(\d+)", line.split(":", 1)[1]).group(1))
                for line in vm.stdout.splitlines()
                if line.startswith(("Pages free:", "Pages inactive:", "Pages speculative:"))
            ]
            return int(page.group(1)) * sum(counts) if page else 0
    return 0


def model_checkpoint_paths(root: Path) -> dict[str, Path]:
    return {
        "arcface": root / "models/insightface/buffalo_l/w600k_r50.onnx",
        "facenet": root / "models/facenet/20180402-114759-vggface2.pt",
        "adaface": root / "models/adaface/adaface_ir50_ms1mv2.ckpt",
        "mobilefacenet": root / "models/insightface/buffalo_sc/w600k_mbf.onnx",
        "magface": root / "models/magface/magface_iresnet100_ms1mv2.pth",
    }


def run_preflight(
    root: Path,
    cfg: dict[str, Any],
    *,
    output_dir: Path | None = None,
    allow_dirty: bool = False,
    verify_all_lfw_jpegs: bool = False,
    min_free_disk_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Fail-closed offline readiness verification (never writes formal artifacts)."""
    problems: list[str] = []
    evidence: dict[str, Any] = {
        "protocol": cfg.get("protocol"),
        "attack_contract": cfg.get("attack"),
        "models": {},
        "calibration": {},
    }

    # 1. Split & isolation checks
    dev_path = root / cfg["split"]
    oos_path = root / cfg["oos_split"]
    dev_ids: set[str] = set()
    dev_rows: list[dict[str, str]] = []
    try:
        if not dev_path.is_file() or sha256(dev_path) != cfg["split_sha256"]:
            problems.append("Development manifest missing or SHA-256 mismatch")
        if not oos_path.is_file() or sha256(oos_path) != cfg["oos_split_sha256"]:
            problems.append("OOS manifest missing or SHA-256 mismatch")
        dev_rows = read_csv_rows(dev_path)
        oos_rows = read_csv_rows(oos_path)
        dev_ids = {r["identity_id"] for r in dev_rows}
        oos_ids = {r["identity_id"] for r in oos_rows}
        if len(dev_rows) != 100 or len(dev_ids) != 100 or any(r["split"] != "development" for r in dev_rows):
            problems.append("Development manifest is not exactly 100 distinct development identities")
        if len(oos_rows) != 228 or len(oos_ids) != 228 or (dev_ids & oos_ids):
            problems.append("OOS manifest count or isolation check failed")
        for r in dev_rows:
            for kind in ("reference", "probe"):
                image = root / r[f"{kind}_image"]
                if not image.is_file() or image.parent.name != r["identity_id"]:
                    problems.append(f"missing or wrongly paired Development image: {image}")
        cal_dir = dev_path.parent / "calibration_pairs"
        for part in ("dev_train", "dev_test"):
            pairs = read_csv_rows(cal_dir / f"{part}.csv")
            if not pairs or any(r["identity_a"] in (dev_ids | oos_ids) or r["identity_b"] in (dev_ids | oos_ids) for r in pairs):
                problems.append(f"calibration {part} overlaps attack identities or is empty")
            evidence[f"calibration_{part}_pairs"] = len(pairs)
        evidence["development_count"] = len(dev_rows)
        evidence["oos_manifest_count_only"] = len(oos_rows)
        evidence["development_sha256"] = sha256(dev_path)
    except (OSError, KeyError, ValueError) as exc:
        problems.append(f"split or calibration isolation check failed: {exc}")

    # 2. LFW JPEG checksum verification
    lfw_manifest = root / "data/datasets/lfw/images_sha256.txt"
    lfw_root = root / "data/datasets/lfw/images"
    if not lfw_manifest.is_file() or not lfw_root.is_dir():
        problems.append("LFW images directory or images_sha256.txt is missing")
    else:
        expected_jpegs = dict(line.split("  ", 1)[::-1] for line in lfw_manifest.read_text(encoding="utf-8").splitlines() if line.strip())
        if not verify_all_lfw_jpegs:
            dev_jpegs = {
                row[f"{kind}_image"]
                for row in dev_rows
                for kind in ("reference", "probe")
            } if dev_ids else set()
            bad = 0
            for rel in dev_jpegs:
                path = root / rel
                key = path.relative_to(lfw_root).as_posix()
                if not path.is_file() or sha256(path) != expected_jpegs.get(key):
                    bad += 1
            evidence["lfw_development_jpegs_verified"] = len(dev_jpegs)
            if bad or len(dev_jpegs) != 200:
                problems.append(f"Development JPEG integrity check failed (checked={len(dev_jpegs)}, bad={bad})")
        else:
            bad = 0
            checked = 0
            for rel, want in expected_jpegs.items():
                p = lfw_root / rel
                if not p.is_file() or sha256(p) != want:
                    bad += 1
                checked += 1
            evidence["lfw_jpegs_verified"] = checked
            if bad or checked != 13233:
                problems.append(f"LFW JPEG integrity check failed (checked={checked}, bad={bad})")

    # 3. Model checkpoints, detectors & pinned sources
    manifest_path = root / "models/checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for name, path in model_checkpoint_paths(root).items():
        present = path.is_file()
        evidence["models"][name] = {"path": str(path.relative_to(root)), "present": present}
        if not present:
            problems.append(f"missing {name} checkpoint: {path}")
            continue
        digest = sha256(path)
        evidence["models"][name]["sha256"] = digest
        if manifest.get(name, {}).get("sha256") != digest:
            problems.append(f"{name} checkpoint checksum mismatch")

    for name, rel in (("adaface", "models/third_party/adaface/net.py"), ("magface", "models/third_party/magface/iresnet.py")):
        path = root / rel
        if not path.is_file() or sha256(path) != manifest.get(name, {}).get("model_source_sha256"):
            problems.append(f"missing or invalid {name} author source: {path}")

    aux_checks = dict(AUXILIARY_ASSETS)
    if "mobilefacenet" in manifest and "detector_sha256" in manifest["mobilefacenet"]:
        aux_checks["models/insightface/buffalo_sc/det_500m.onnx"] = manifest["mobilefacenet"]["detector_sha256"]
    v1_runtime_assets = root / cfg["v1_reference_dir"] / "followup_2026_12_02/runtime_assets.sha256"
    runtime_assets = dict(
        line.split("  ", 1)[::-1]
        for line in v1_runtime_assets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    aux_checks.update({
        rel: digest for rel, digest in runtime_assets.items() if rel.startswith("models/")
    })
    evidence["runtime_asset_hashes"] = {}
    for rel, expected in aux_checks.items():
        path = root / rel
        actual = sha256(path) if path.is_file() else None
        evidence["runtime_asset_hashes"][rel] = actual
        if actual != expected:
            problems.append(f"missing or invalid runtime model/aligner asset: {path}")

    # 4. Calibration v2 thresholds & metadata provenance
    for name, rel in cfg["thresholds"].items():
        path = root / rel
        if not path.is_file():
            problems.append(f"missing {name} calibration threshold: {path}")
            continue
        try:
            op = json.loads(path.read_text(encoding="utf-8"))["far_1e-2"]
            threshold = float(op["threshold"])
            if not -1.0 <= threshold <= 1.0 or op.get("support_status") != "CALIBRATED":
                raise ValueError("invalid threshold or calibration status")
            evidence["calibration"][name] = threshold
            if name in ("adaface", "mobilefacenet", "magface"):
                meta = json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))
                if meta.get("checkpoint_sha256") != evidence["models"].get(name, {}).get("sha256"):
                    raise ValueError("calibration checkpoint mismatch")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            problems.append(f"invalid {name} calibration: {exc}")

    # 5. Dependencies & offline perceptual weights
    for module in ("torch", "torchvision", "onnx2torch", "onnxruntime", "insightface", "facenet_pytorch", "skimage", "cv2", "lpips", "DISTS_pytorch", "scipy"):
        try:
            __import__(module)
        except (ImportError, OSError) as exc:
            problems.append(f"dependency unavailable: {module}: {exc}")

    try:
        import torch
        import lpips
        import DISTS_pytorch

        cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
        evidence["perceptual_weights"] = {}
        for filename, expected in PERCEPTUAL_TORCH_WEIGHTS.items():
            path = cache_dir / filename
            actual = sha256(path) if path.is_file() else None
            evidence["perceptual_weights"][filename] = {"path": str(path), "sha256": actual}
            if actual != expected:
                problems.append(f"missing or invalid offline perceptual weight: {path}")
        lpips_alex = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
        dists_weights = Path(sys.prefix) / "weights.pt"
        import facenet_pytorch

        package_assets = {
            lpips_alex: runtime_assets[".venv/lib/python3.12/site-packages/lpips/weights/v0.1/alex.pth"],
            dists_weights: runtime_assets[".venv/weights.pt"],
            **{
                Path(facenet_pytorch.__file__).parent / "data" / Path(rel).name: digest
                for rel, digest in runtime_assets.items()
                if "/facenet_pytorch/data/" in rel
            },
        }
        for asset, expected in package_assets.items():
            actual = sha256(asset) if asset.is_file() else None
            evidence["runtime_asset_hashes"][str(asset)] = actual
            if actual != expected:
                problems.append(f"missing or invalid runtime package weight: {asset}")
    except (ImportError, OSError) as exc:
        problems.append(f"perceptual weight verification failed: {exc}")

    dep_check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False)
    evidence["pip_check"] = dep_check.stdout.strip() or dep_check.stderr.strip()
    if dep_check.returncode != 0:
        problems.append("installed dependency versions conflict; see evidence.pip_check")

    # 6. Memory, Disk, V1 reference, Git clean state
    avail_mem = available_memory_bytes()
    evidence["available_memory_bytes"] = avail_mem
    if avail_mem < 4 * 1024**3:
        problems.append(f"less than 4 GiB available memory ({avail_mem})")

    target_dir = output_dir or (root / cfg["output_dir"])
    probe_path = target_dir if target_dir.exists() else root
    disk = shutil.disk_usage(probe_path)
    evidence["free_disk_bytes"] = int(disk.free)
    if disk.free < min_free_disk_bytes:
        problems.append(f"insufficient free disk space ({disk.free} < {min_free_disk_bytes})")

    v1_dir = root / cfg["v1_reference_dir"]
    evidence["v1_reference_present"] = (v1_dir / "formal/run.json").is_file() and (v1_dir / "analysis_2026_11_14/per_identity_scores.csv").is_file()
    if not evidence["v1_reference_present"]:
        problems.append(f"missing Baseline V1 reference artifacts under {v1_dir}")
    else:
        v1_state = json.loads((v1_dir / "formal/run.json").read_text(encoding="utf-8"))
        if evidence["calibration"] != v1_state["thresholds"] or evidence["calibration"] != load_v2_thresholds(root):
            problems.append("active thresholds differ from the frozen V1 operating points")
        if {name: value.get("sha256") for name, value in evidence["models"].items()} != v1_state["model_hashes"]:
            problems.append("active checkpoints differ from the frozen V1 checkpoints")
        v1_scores = v1_dir / "analysis_2026_11_14/per_identity_scores.csv"
        evidence["v1_scores_sha256"] = sha256(v1_scores)
        keys = {(r["method"], r["identity_id"], r["model"]) for r in read_csv_rows(v1_scores)}
        expected_keys = {(method, ident, model) for method in cfg["methods"] for ident in dev_ids for model in MODELS}
        if keys != expected_keys:
            problems.append("V1 scores do not cover the frozen Development cohort, methods and models")



    git_check = subprocess.run([
        "git", "--no-optional-locks", "status", "--porcelain", "--",
        ".", f":(exclude){cfg['output_dir']}",
    ], cwd=root, capture_output=True, text=True, check=False)
    clean_tree = git_check.returncode == 0 and not git_check.stdout.strip()
    evidence["tracked_worktree_clean"] = clean_tree
    if not clean_tree and not allow_dirty:
        problems.append("tracked source files are modified; commit before formal execution")

    evidence["hardware"] = {
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "kernel": platform.release(),
    }
    evidence["environment"] = environment_snapshot()
    return {"decision": "READY" if not problems else "NOT READY", "problems": problems, "evidence": evidence}


def safe_embedding(embedder, image_bgr: np.ndarray, label: str) -> tuple[np.ndarray | None, str | None]:
    try:
        vec = np.asarray(embedder.get_embedding(image_bgr, label), dtype=np.float64)
    except (OSError, ValueError, RuntimeError) as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if not any(tok in msg.lower() for tok in DETECTION_ERROR_TOKENS):
            raise
        return None, msg
    if vec.shape != (512,) or not np.isfinite(vec).all() or not vec.any():
        raise ValueError(f"invalid embedding for {label}")
    return vec, None


def compute_clean_eligibility(
    root: Path,
    selected_rows: list[dict[str, str]],
    thresholds: dict[str, float],
    checkpoint_hashes: dict[str, str],
    out_path: Path,
    manifest_sha256: str,
) -> dict[str, Any]:
    """Score clean A and B independently across all 5 models (once per identity)."""
    if out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            cached.get("manifest_sha256") == manifest_sha256
            and cached.get("thresholds") == thresholds
            and cached.get("checkpoint_sha256") == checkpoint_hashes
            and [r["identity_id"] for r in cached.get("rows", [])] == [r["identity_id"] for r in selected_rows]
        ):
            return cached

    rows = [
        {
            "identity_id": r["identity_id"],
            "reference_image": r["reference_image"],
            "probe_image": r["probe_image"],
            "models": {},
        }
        for r in selected_rows
    ]
    timings: dict[str, float] = {}
    for model_name in MODELS:
        started = time.monotonic()
        embedder = load_embedder(model_name)
        try:
            for pair, record in zip(selected_rows, rows):
                ident = pair["identity_id"]
                a_vec, a_err = safe_embedding(embedder, load_bgr(root / pair["reference_image"]), f"{ident}:A")
                b_vec, b_err = safe_embedding(embedder, load_bgr(root / pair["probe_image"]), f"{ident}:B")
                if a_err or b_err:
                    stage = "clean_ab" if (a_err and b_err) else ("clean_a" if a_err else "clean_b")
                    record["models"][model_name] = {
                        "clean_cosine": None,
                        "eligible": False,
                        "a_error": a_err,
                        "b_error": b_err,
                        "error_stage": stage,
                        "error": a_err or b_err,
                    }
                else:
                    assert a_vec is not None and b_vec is not None
                    score = float(cosine_similarity(a_vec, b_vec))
                    record["models"][model_name] = {
                        "clean_cosine": score,
                        "eligible": score >= thresholds[model_name],
                        "a_error": None,
                        "b_error": None,
                        "error_stage": None,
                    }
        finally:
            del embedder
            gc.collect()
        timings[model_name] = time.monotonic() - started

    report = {
        "manifest_sha256": manifest_sha256,
        "thresholds": thresholds,
        "checkpoint_sha256": checkpoint_hashes,
        "timings_seconds": timings,
        "environment": environment_snapshot(),
        "summary": summarize_multi_victim(rows, thresholds),
        "rows": rows,
    }
    write_json(out_path, report)
    return report


def precompute_masks(
    root: Path,
    selected_rows: list[dict[str, str]],
    eligibility_by_id: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    masks_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Precompute and checksum-verify Landmark-SLIC masks once per ArcFace-eligible identity."""
    manifest_path = masks_dir / "manifest.json"
    mask_cfg = cfg["attack"]["mask"]
    mask_cfg_hash = config_hash(mask_cfg)
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("mask_config_sha256") == mask_cfg_hash:
            valid = True
            for row in selected_rows:
                ident = row["identity_id"]
                if eligibility_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                    continue
                entry = existing.get("masks", {}).get(ident)
                mask_file = masks_dir / f"{ident}.png"
                if not entry or not mask_file.is_file() or sha256(mask_file) != entry["mask_sha256"]:
                    valid = False
                    break
            if valid:
                return existing["masks"]

    from insightface.app import FaceAnalysis
    from advface.config import DEFAULT_DET_SIZE, insightface_providers
    from advface.models.insightface_app import insightface_model_root

    masks_dir.mkdir(parents=True, exist_ok=True)
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(insightface_model_root()),
        providers=insightface_providers(),
        allowed_modules=["detection", "landmark_3d_68"],
    )
    app.prepare(ctx_id=0, det_size=DEFAULT_DET_SIZE)
    constraint = LandmarkSuperpixelMask(
        n_segments=int(mask_cfg["n_segments"]),
        compactness=float(mask_cfg["compactness"]),
        sigma=float(mask_cfg["sigma"]),
    )

    entries: dict[str, dict[str, Any]] = {}
    try:
        for row in selected_rows:
            ident = row["identity_id"]
            if eligibility_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                continue
            probe = load_bgr(root / row["probe_image"])
            mask, _, _ = constraint.build(probe, app=app)
            mask_u8 = (mask.astype(np.uint8)) * 255
            ok, encoded = cv2.imencode(".png", mask_u8)
            if not ok:
                raise RuntimeError(f"failed to encode mask PNG for {ident}")
            mask_file = masks_dir / f"{ident}.png"
            _atomic_bytes(mask_file, encoded.tobytes())
            entries[ident] = {
                "mask_sha256": sha256(mask_file),
                "mask_pixels": int(mask.sum()),
                "total_pixels": int(mask.size),
                "mask_coverage": float(mask.mean()),
            }
    finally:
        del app
        gc.collect()

    write_json(manifest_path, {"mask_config": mask_cfg, "mask_config_sha256": mask_cfg_hash, "masks": entries})
    return entries


def load_binary_mask(mask_png: Path) -> np.ndarray:
    img = cv2.imread(str(mask_png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"unreadable mask PNG: {mask_png}")
    return (img > 127).astype(np.float32)


def build_attack_provenance(
    root: Path,
    cfg: dict[str, Any],
    row: dict[str, str],
    method: str,
    *,
    mask_sha256: str | None = None,
) -> dict[str, Any]:
    import torch

    manifest = json.loads((root / "models/checkpoint_manifest.json").read_text(encoding="utf-8"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    atk = cfg["attack"]
    ident = row["identity_id"]
    seed = identity_attack_seed(int(atk["root_seed"]), ident)
    config_payload = dict(atk, method=method, split=cfg["split"], protocol=cfg["protocol"])
    return {
        "identity_id": ident,
        "reference_sha256": sha256(root / row["reference_image"]),
        "probe_sha256": sha256(root / row["probe_image"]),
        "method": method,
        "mask": atk["mask"]["name"] if "+Mask" in method else "none",
        "mask_sha256": mask_sha256 if "+Mask" in method else None,
        "arcface_checkpoint_sha256": manifest["arcface"]["sha256"],
        "attack_config_sha256": config_hash(config_payload),
        "preprocessing_version": "lfw_v2_arcface_full_image_zeros_pad",
        "random_start": bool(atk["random_start"]),
        "init_eps": float(atk["init_eps"]),
        "init_seed": seed,
        "padding_mode": str(atk["padding_mode"]),
        "quantization": str(atk["quantization"]),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "dependency_versions": {"cv2": cv2.__version__, "numpy": np.__version__},
        "git_commit": commit,
    }


def artifact_paths(out_dir: Path, method: str, ident: str) -> tuple[Path, Path, Path]:
    base = out_dir / "formal" / method_slug(method)
    return base / "images" / f"{ident}.png", base / "artifacts" / f"{ident}.json", base / "evaluations" / f"{ident}.json"


def check_attack_artifact(
    png: Path,
    meta: Path,
    expected_prov: dict[str, Any],
    probe: np.ndarray,
    method: str,
    *,
    linf_bound: float,
    mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    record = validate_attack_artifact(png, meta, expected_prov, probe)
    tensor_linf = float(record["tensor_linf"])
    if not 0 <= tensor_linf <= linf_bound + 1e-6:
        raise ValueError(f"invalid tensor L∞ for {method}/{expected_prov['identity_id']}")
    adv = load_bgr(png)
    linf = float(np.abs(adv.astype(np.int16) - probe.astype(np.int16)).max() / 255.0)
    if linf > linf_bound + 1e-12:
        raise ValueError(f"serialized L∞ {linf:.6f} exceeds bound {linf_bound:.6f} for {method}/{expected_prov['identity_id']}")
    if "+Mask" in method:
        if mask is None:
            raise ValueError(f"mask required to verify {method}")
        if np.any(adv[mask == 0] != probe[mask == 0]):
            raise ValueError(f"perturbation outside mask for {method}/{expected_prov['identity_id']}")
    return record, adv


def generate_single_worker(
    root: Path,
    cfg: dict[str, Any],
    row: dict[str, str],
    method: str,
    out_dir: Path,
    mask_entry: dict[str, Any] | None = None,
    masks_dir: Path | None = None,
) -> bool:
    """Run one isolated attack worker and save PNG + metadata atomically."""
    from advface.models.insightface_app import create_face_app

    ident = row["identity_id"]
    png, meta, _ = artifact_paths(out_dir, method, ident)
    probe = load_bgr(root / row["probe_image"])
    mask_np = None
    mask_hash = None
    if "+Mask" in method:
        assert masks_dir is not None and mask_entry is not None
        mask_file = masks_dir / f"{ident}.png"
        if sha256(mask_file) != mask_entry["mask_sha256"]:
            raise ValueError(f"mask checksum mismatch for {ident}")
        mask_np = load_binary_mask(mask_file)
        mask_hash = mask_entry["mask_sha256"]

    expected = build_attack_provenance(root, cfg, row, method, mask_sha256=mask_hash)
    linf_bound = float(cfg["attack"]["serialized_linf_bound"])
    if method not in cfg["methods"]:
        raise ValueError(f"unknown V2 method: {method}")
    if png.exists() or meta.exists():
        check_attack_artifact(png, meta, expected, probe, method, linf_bound=linf_bound, mask=mask_np)
        return False

    atk = cfg["attack"]
    name = "pgd_full" if method.startswith("PGD") else "mi_fgsm"
    extra: dict[str, Any] = {
        "tv_weight": float(atk["tv_weight"]),
        "random_start": bool(atk["random_start"]),
        "init_eps": float(atk["init_eps"]),
        "padding_mode": str(atk["padding_mode"]),
        "quantization": str(atk["quantization"]),
    }
    if "+Mask" in method:
        extra["constraint"] = atk["mask"]["name"]
        extra["precomputed_mask"] = mask_np
    config = AttackConfig(
        name=name,
        eps=float(atk["epsilon"]),
        steps=int(atk["steps"]),
        alpha=float(atk["alpha"]),
        momentum=float(atk["momentum"]),
        seed=int(expected["init_seed"]),
        extra=extra,
    )
    app = create_face_app()
    started = time.monotonic()
    attack = ATTACKS[name].apply(probe, app=app, config=config)
    del app
    if float(attack.parameters.get("linf_tensor", 0.0)) > float(atk["epsilon"]) + 1e-6:
        raise ValueError(f"tensor L∞ exceeds epsilon for {method}/{ident}")
    png.parent.mkdir(parents=True, exist_ok=True)
    meta.parent.mkdir(parents=True, exist_ok=True)
    save_attack_artifact(
        png,
        meta,
        attack.adversarial_bgr,
        probe,
        dict(expected, runtime_seconds=time.monotonic() - started, tensor_linf=attack.parameters.get("linf_tensor")),
    )
    check_attack_artifact(png, meta, expected, probe, method, linf_bound=linf_bound, mask=mask_np)
    return True


def transform_image(image: np.ndarray, condition: str) -> np.ndarray:
    if condition == "original":
        return image
    if condition == "jpeg75":
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("JPEG decoding failed")
        return decoded
    if condition == "resize50":
        h, w = image.shape[:2]
        reduced = cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(reduced, (w, h), interpolation=cv2.INTER_LINEAR)
    if condition == "blur1":
        return cv2.GaussianBlur(image, (7, 7), 1, sigmaY=1, borderType=cv2.BORDER_REFLECT_101)
    raise ValueError(f"unknown transform condition: {condition}")


def compute_perceptual_batch(
    root: Path,
    selected_rows: list[dict[str, str]],
    methods: list[str],
    out_dir: Path,
    eligibility_by_id: dict[str, dict[str, Any]],
    mask_entries: dict[str, dict[str, Any]],
    masks_dir: Path,
    conditions: list[str],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Compute perceptual (SSIM, LPIPS, DISTS) & pixel metrics loading LPIPS/DISTS once."""
    import torch
    import torch.nn.functional as F
    import lpips
    from DISTS_pytorch import DISTS
    from skimage.metrics import structural_similarity

    alex = lpips.LPIPS(net="alex", verbose=False).eval()
    dists_model = DISTS().eval()
    alpha_w, beta_w = (
        torch.split(w / (dists_model.alpha.sum() + dists_model.beta.sum()), dists_model.chns, dim=1)
        for w in (dists_model.alpha, dists_model.beta)
    )

    def to_tensor(bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).float() / 255.0
        h, w = t.shape[-2:]
        scale = min(1.0, 256.0 / max(h, w))
        if scale < 1.0:
            t = F.interpolate(t, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False)
        return t

    def dists_from_features(left, right) -> float:
        s1 = 0.0
        s2 = 0.0
        for u, v, a, b in zip(left, right, alpha_w, beta_w):
            axes = (2, 3)
            mu, mv = u.mean(axes, keepdim=True), v.mean(axes, keepdim=True)
            vu = (u - mu).square().mean(axes, keepdim=True)
            vv = (v - mv).square().mean(axes, keepdim=True)
            cov = (u * v).mean(axes, keepdim=True) - mu * mv
            s1 += (a * ((2 * mu * mv + 1e-6) / (mu.square() + mv.square() + 1e-6))).sum(1, keepdim=True)
            s2 += (b * ((2 * cov + 1e-6) / (vu + vv + 1e-6))).sum(1, keepdim=True)
        return float((1.0 - (s1 + s2)).item())

    def pair_quality(clean_bgr: np.ndarray, other_bgr: np.ndarray, ct: torch.Tensor, cf) -> dict[str, float]:
        ot = to_tensor(other_bgr)
        of = dists_model.forward_once(ot)
        ssim = float(
            structural_similarity(
                cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                cv2.cvtColor(other_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                channel_axis=2,
                data_range=1.0,
            )
        )
        lp = float(alex(ct * 2.0 - 1.0, ot * 2.0 - 1.0).item())
        ds = dists_from_features(cf, of)
        return {"ssim": ssim, "lpips": lp, "dists": ds}

    original_quality: dict[tuple[str, str], dict[str, Any]] = {}
    robustness_quality_rows: list[dict[str, Any]] = []
    pixel_rows: list[dict[str, Any]] = []

    cache_dir = out_dir / "robustness/cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_cache_path = out_dir / "analysis/pixel_and_quality_original.json"

    with torch.inference_mode():
        # Original condition (plus pixel budget & mask validation)
        expected_orig_keys = {
            (method, r["identity_id"])
            for r in selected_rows
            if eligibility_by_id[r["identity_id"]]["models"]["arcface"]["clean_cosine"] is not None
            for method in methods
        }
        if orig_cache_path.is_file():
            cached_orig = json.loads(orig_cache_path.read_text(encoding="utf-8"))
            cached_rows = cached_orig.get("pixel_rows", [])
            if {(r["method"], r["identity_id"]) for r in cached_rows} == expected_orig_keys and len(cached_rows) == len(expected_orig_keys):
                pixel_rows = cached_rows
                original_quality = {(r["method"], r["identity_id"]): r for r in pixel_rows}

        if not original_quality:
            for row in selected_rows:
                ident = row["identity_id"]
                if eligibility_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                    continue
                probe = load_bgr(root / row["probe_image"])
                pt = to_tensor(probe)
                pf = dists_model.forward_once(pt)
                mask_bool = load_binary_mask(masks_dir / f"{ident}.png").astype(bool)
                mask_pixels = int(mask_bool.sum())
                mask_cov = float(mask_bool.mean())
                for method in methods:
                    png, meta, _ = artifact_paths(out_dir, method, ident)
                    adv = load_bgr(png)
                    meta_obj = json.loads(meta.read_text(encoding="utf-8"))
                    delta = np.abs(adv.astype(np.int16) - probe.astype(np.int16))
                    changed = np.any(delta != 0, axis=2)
                    max_delta = int(delta.max())
                    ser_linf = float(max_delta / 255.0)
                    outside = int(np.count_nonzero(changed & ~mask_bool))
                    if "+Mask" in method and outside != 0:
                        raise ValueError(f"mask leakage detected in {method}/{ident}: outside={outside}")
                    q = pair_quality(probe, adv, pt, pf)
                    rec = {
                        "method": method,
                        "identity_id": ident,
                        "pixels": int(changed.size),
                        "mask_pixels": mask_pixels,
                        "mask_coverage": mask_cov,
                        "allowed_coverage": mask_cov if "+Mask" in method else 1.0,
                        "changed_pixels": int(changed.sum()),
                        "changed_ratio": float(changed.mean()),
                        "changed_inside_pixels": int(np.count_nonzero(changed & mask_bool)),
                        "changed_outside_pixels": outside,
                        "max_channel_delta": max_delta,
                        "serialized_linf": ser_linf,
                        "tensor_linf": float(meta_obj["tensor_linf"]),
                        "runtime_seconds": float(meta_obj["runtime_seconds"]),
                        **q,
                    }
                    pixel_rows.append(rec)
                    original_quality[(method, ident)] = rec
            write_json(orig_cache_path, {"pixel_rows": pixel_rows})

        # Robustness quality across all conditions (cached per condition)
        expected_cond_keys = {("clean_transform", r["identity_id"]) for r in selected_rows} | expected_orig_keys
        for cond in conditions:
            cond_cache = cache_dir / f"quality_{cond}.json"
            if cond_cache.is_file():
                cached_cond = json.loads(cond_cache.read_text(encoding="utf-8"))
                if {(r["method"], r["identity_id"]) for r in cached_cond} == expected_cond_keys and len(cached_cond) == len(expected_cond_keys):
                    robustness_quality_rows.extend(cached_cond)
                    continue
            cond_rows: list[dict[str, Any]] = []
            for row in selected_rows:
                ident = row["identity_id"]
                probe = load_bgr(root / row["probe_image"])
                pt_orig = to_tensor(probe)
                pf_orig = dists_model.forward_once(pt_orig)
                clean_cond = transform_image(probe, cond)
                ct = pt_orig if cond == "original" else to_tensor(clean_cond)
                cf = pf_orig if cond == "original" else dists_model.forward_once(ct)
                cond_rows.append({
                    "identity_id": ident,
                    "condition": cond,
                    "method": "clean_transform",
                    **pair_quality(probe, clean_cond, pt_orig, pf_orig),
                })
                if eligibility_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                    continue
                for method in methods:
                    if cond == "original":
                        oq = original_quality[(method, ident)]
                        q = {"ssim": oq["ssim"], "lpips": oq["lpips"], "dists": oq["dists"]}
                    else:
                        adv = load_bgr(artifact_paths(out_dir, method, ident)[0])
                        adv_cond = transform_image(adv, cond)
                        q = pair_quality(clean_cond, adv_cond, ct, cf)
                    cond_rows.append({"identity_id": ident, "condition": cond, "method": method, **q})
            write_json(cond_cache, cond_rows)
            robustness_quality_rows.extend(cond_rows)

    return original_quality, robustness_quality_rows


def evaluate_model_across_conditions(
    root: Path,
    selected_rows: list[dict[str, str]],
    methods: list[str],
    out_dir: Path,
    eligibility_by_id: dict[str, dict[str, Any]],
    model_name: str,
    threshold: float,
    model_sha256: str,
    conditions: list[str],
    cache_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Load ``model_name`` ONCE and evaluate Original + all transform conditions with per-condition checkpoints."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_cond: dict[str, list[dict[str, Any]]] = {}
    pending = []
    expected_eval_keys = {(r["identity_id"], m) for r in selected_rows for m in methods}
    for cond in conditions:
        part_path = cache_dir / f"{model_name}_{cond}.partial.json"
        if part_path.is_file():
            data = json.loads(part_path.read_text(encoding="utf-8"))
            if data.get("model_sha256") == model_sha256 and math.isclose(float(data.get("threshold", -999)), threshold, rel_tol=0, abs_tol=1e-15):
                rows_list = data.get("rows", [])
                if len(rows_list) == len(expected_eval_keys) and {(r["identity_id"], r["method"]) for r in rows_list} == expected_eval_keys:
                    by_cond[cond] = rows_list
                    continue
        pending.append(cond)

    if not pending:
        return by_cond

    embedder = load_embedder(model_name)
    try:
        for cond in pending:
            cond_rows: list[dict[str, Any]] = []
            for row in selected_rows:
                ident = row["identity_id"]
                a_img = transform_image(load_bgr(root / row["reference_image"]), cond)
                b_img = transform_image(load_bgr(root / row["probe_image"]), cond)
                a_vec, a_err = safe_embedding(embedder, a_img, f"{ident}:A")
                b_vec, b_err = safe_embedding(embedder, b_img, f"{ident}:B")
                if a_err or b_err:
                    clean_cos = None
                    eligible = False
                    clean_stage = "clean_ab" if (a_err and b_err) else ("clean_a" if a_err else "clean_b")
                else:
                    assert a_vec is not None and b_vec is not None
                    clean_cos = float(cosine_similarity(a_vec, b_vec))
                    eligible = clean_cos >= threshold
                    clean_stage = None

                arc_skipped = eligibility_by_id[ident]["models"]["arcface"]["clean_cosine"] is None
                for method in methods:
                    png = artifact_paths(out_dir, method, ident)[0]
                    if arc_skipped or not png.is_file():
                        cond_rows.append({
                            "identity_id": ident,
                            "method": method,
                            "condition": cond,
                            "present": False,
                            "clean_cosine": clean_cos,
                            "eligible": eligible,
                            "adv_cosine": None,
                            "success": False,
                            "a_error": a_err,
                            "b_error": b_err,
                            "adv_error": None,
                            "error_stage": clean_stage or "arcface_clean_skipped",
                            "error": a_err or b_err or "arcface_clean_skipped",
                        })
                        continue

                    x_img = transform_image(load_bgr(png), cond)
                    x_vec, x_err = safe_embedding(embedder, x_img, f"{ident}:B_adv")
                    if x_err is not None or a_vec is None:
                        adv_cos = None
                        succ = False
                        err_stage = "adversarial" if (x_err and not a_err and not b_err) else (clean_stage or "adversarial")
                        err_msg = x_err or a_err or b_err
                    else:
                        assert x_vec is not None
                        adv_cos = float(cosine_similarity(a_vec, x_vec))
                        succ = bool(eligible and adv_cos < threshold)
                        err_stage = clean_stage
                        err_msg = a_err or b_err

                    cond_rows.append({
                        "identity_id": ident,
                        "method": method,
                        "condition": cond,
                        "present": True,
                        "clean_cosine": clean_cos,
                        "eligible": eligible,
                        "adv_cosine": adv_cos,
                        "success": succ,
                        "a_error": a_err,
                        "b_error": b_err,
                        "adv_error": x_err,
                        "error_stage": err_stage,
                        "error": err_msg,
                    })
            part_path = cache_dir / f"{model_name}_{cond}.partial.json"
            write_json(part_path, {"model": model_name, "model_sha256": model_sha256, "threshold": threshold, "condition": cond, "rows": cond_rows})
            by_cond[cond] = cond_rows
    finally:
        del embedder
        gc.collect()
    return by_cond


def materialize_formal_evaluations(
    root: Path,
    cfg: dict[str, Any],
    selected_rows: list[dict[str, str]],
    eligibility_by_id: dict[str, dict[str, Any]],
    mask_entries: dict[str, dict[str, Any]],
    original_scores_by_model: dict[str, list[dict[str, Any]]],
    original_quality: dict[tuple[str, str], dict[str, Any]],
    thresholds: dict[str, float],
    model_hashes: dict[str, str],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Write formal per-identity evaluations and per-method summaries."""
    methods = list(cfg["methods"])
    env = environment_snapshot()
    score_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for m_name, rows in original_scores_by_model.items():
        for r in rows:
            score_lookup[(m_name, r["method"], r["identity_id"])] = r

    summaries: dict[str, dict[str, Any]] = {}
    for method in methods:
        method_records: list[dict[str, Any]] = []
        for row in selected_rows:
            ident = row["identity_id"]
            png, meta, eval_path = artifact_paths(out_dir, method, ident)
            clean_row = eligibility_by_id[ident]
            if clean_row["models"]["arcface"]["clean_cosine"] is None:
                rec = {
                    "identity_id": ident,
                    "method": method,
                    "status": "skipped",
                    "reason": "arcface_clean_detection_failed",
                    "models": {
                        m: {
                            "clean_cosine": clean_row["models"][m]["clean_cosine"],
                            "eligible": clean_row["models"][m]["eligible"],
                            "a_error": clean_row["models"][m].get("a_error"),
                            "b_error": clean_row["models"][m].get("b_error"),
                            "adv_error": None,
                            "error_stage": clean_row["models"][m].get("error_stage"),
                            **({"error": clean_row["models"][m]["error"]} if clean_row["models"][m].get("error") else {}),
                        }
                        for m in MODELS
                    },
                    "quality": None,
                    "environment": env,
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            else:
                meta_obj = json.loads(meta.read_text(encoding="utf-8"))
                q = original_quality[(method, ident)]
                models_block: dict[str, Any] = {}
                for m in MODELS:
                    sc = score_lookup[(m, method, ident)]
                    entry: dict[str, Any] = {
                        "clean_cosine": sc["clean_cosine"],
                        "eligible": sc["eligible"],
                        "a_error": sc["a_error"],
                        "b_error": sc["b_error"],
                        "adv_error": sc["adv_error"],
                        "error_stage": sc["error_stage"],
                    }
                    if sc["adv_cosine"] is not None:
                        entry["adv_cosine"] = sc["adv_cosine"]
                        entry["success"] = sc["success"]
                    if sc["error"]:
                        entry["error"] = (
                            f"adversarial detection: {sc['adv_error']}"
                            if sc["error_stage"] == "adversarial" and sc["adv_error"]
                            else sc["error"]
                        )
                    models_block[m] = entry
                rec = {
                    "identity_id": ident,
                    "method": method,
                    "status": "attacked",
                    "key": {
                        "artifact_sha256": sha256(meta),
                        "image_sha256": meta_obj["output_png_sha256"],
                        "thresholds": thresholds,
                        "model_hashes": model_hashes,
                        "reference_sha256": sha256(root / row["reference_image"]),
                        "probe_sha256": sha256(root / row["probe_image"]),
                    },
                    "models": models_block,
                    "quality": {
                        "serialized_linf": q["serialized_linf"],
                        "tensor_linf": q["tensor_linf"],
                        "ssim": q["ssim"],
                        "lpips": q["lpips"],
                        "dists": q["dists"],
                        "mask_coverage": q["mask_coverage"],
                        "changed_ratio": q["changed_ratio"],
                        "changed_outside_pixels": q["changed_outside_pixels"],
                    },
                    "environment": env,
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            write_json(eval_path, rec)
            method_records.append(rec)

        attacked = [r for r in method_records if r.get("status") != "skipped"]
        summary_obj = {
            "method": method,
            "complete": len(method_records),
            "expected": len(selected_rows),
            "is_complete": len(method_records) == len(selected_rows),
            "metrics_scope": "full_cohort" if len(method_records) == len(selected_rows) else "completed_records_only",
            "attacked": len(attacked),
            "skipped": len(method_records) - len(attacked),
            "metrics": summarize_multi_victim(method_records, thresholds) if method_records else None,
            "quality_means": (
                {
                    k: float(np.mean([r["quality"][k] for r in attacked]))
                    for k in ("serialized_linf", "tensor_linf", "ssim", "lpips", "dists", "mask_coverage", "changed_ratio")
                }
                if attacked
                else None
            ),
        }
        write_json(out_dir / "formal" / method_slug(method) / "summary.json", summary_obj)
        summaries[method] = summary_obj
    return summaries


def paired_mean_interval(differences: np.ndarray, *, draws: int, seed: int) -> tuple[float | None, float | None, float | None]:
    if not differences.size:
        return None, None, None
    rng = np.random.default_rng(seed)
    boot = rng.choice(differences, size=(draws, len(differences)), replace=True).mean(axis=1)
    lo, hi = map(float, np.quantile(boot, [0.025, 0.975]))
    return float(differences.mean()), lo, hi


def mcnemar_exact_and_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, float | int | None]:
    from scipy.stats import binomtest

    d = x.astype(np.int64) - y.astype(np.int64)
    gain = int(np.sum(d == 1))
    loss = int(np.sum(d == -1))
    n_disc = gain + loss
    p = float(binomtest(min(gain, loss), n_disc, 0.5).pvalue) if n_disc else 1.0
    mean, lo, hi = paired_mean_interval(d, draws=bootstrap_draws, seed=seed)
    return {
        "n": int(len(d)),
        "a_success": int(x.sum()),
        "b_success": int(y.sum()),
        "difference_pp": 100.0 * mean if mean is not None else None,
        "ci_low_pp": 100.0 * lo if lo is not None else None,
        "ci_high_pp": 100.0 * hi if hi is not None else None,
        "gain": gain,
        "loss": loss,
        "mcnemar_exact_p": p if len(d) else None,
    }


def analyze_and_report(
    root: Path,
    cfg: dict[str, Any],
    selected_rows: list[dict[str, str]],
    out_dir: Path,
    thresholds: dict[str, float],
    original_quality: dict[tuple[str, str], dict[str, Any]],
    robustness_scores_by_model: dict[str, dict[str, list[dict[str, Any]]]],
    robustness_quality_rows: list[dict[str, Any]],
    stage_timings: dict[str, dict[str, Any]],
) -> dict[str, Path]:
    """Compute all statistical tables, V1-vs-V2 comparison, resource report, Markdown report & SHA-256 manifest."""
    analysis_started = time.monotonic()
    cpu_started = resource.getrusage(resource.RUSAGE_SELF)
    analysis_dir = out_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    methods = list(cfg["methods"])
    conditions = list(cfg["robustness_conditions"])
    boot_method_draws = int(cfg["statistics"]["method_bootstrap_draws"])
    boot_rob_draws = int(cfg["statistics"]["robustness_bootstrap_draws"])
    boot_seed = int(cfg["statistics"]["bootstrap_seed"])

    # Build lookup from original formal evaluations
    per_id_rows: list[dict[str, Any]] = []
    eval_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    status_lookup: dict[tuple[str, str], str] = {}
    for method in methods:
        for row in selected_rows:
            ident = row["identity_id"]
            rec = json.loads(artifact_paths(out_dir, method, ident)[2].read_text(encoding="utf-8"))
            status_lookup[(method, ident)] = rec["status"]
            for m in MODELS:
                md = rec["models"][m]
                eval_lookup[(method, ident, m)] = md
                per_id_rows.append({
                    "method": method,
                    "identity_id": ident,
                    "model": m,
                    "status": rec["status"],
                    "eligible": md["eligible"],
                    "clean_cosine": md["clean_cosine"] if md["clean_cosine"] is not None else "",
                    "adv_cosine": md.get("adv_cosine", ""),
                    "success": md.get("success", ""),
                    "a_error": md.get("a_error") or "",
                    "b_error": md.get("b_error") or "",
                    "adv_error": md.get("adv_error") or "",
                    "error_stage": md.get("error_stage") or "",
                })
    write_csv(analysis_dir / "per_identity_scores.csv", per_id_rows)

    # Pixel summary
    pixel_rows = list(original_quality.values())
    write_csv(analysis_dir / "pixel_validation.csv", pixel_rows)
    pixel_summary: list[dict[str, Any]] = []
    for method in methods:
        grp = [r for r in pixel_rows if r["method"] == method]
        pixel_summary.append({
            "method": method,
            "n": len(grp),
            "mean_mask_coverage": float(np.mean([r["mask_coverage"] for r in grp])) if grp else 0.0,
            "mean_allowed_coverage": float(np.mean([r["allowed_coverage"] for r in grp])) if grp else 0.0,
            "mean_changed_ratio": float(np.mean([r["changed_ratio"] for r in grp])) if grp else 0.0,
            "pooled_changed_ratio": float(sum(r["changed_pixels"] for r in grp) / sum(r["pixels"] for r in grp)) if grp else 0.0,
            "changed_outside_pixels": int(sum(r["changed_outside_pixels"] for r in grp)),
            "max_channel_delta": int(max(r["max_channel_delta"] for r in grp)) if grp else 0,
            "max_serialized_linf": float(max(r["serialized_linf"] for r in grp)) if grp else 0.0,
            "max_tensor_linf": float(max(r["tensor_linf"] for r in grp)) if grp else 0.0,
            "mean_ssim": float(np.mean([r["ssim"] for r in grp])) if grp else 0.0,
            "mean_lpips": float(np.mean([r["lpips"] for r in grp])) if grp else 0.0,
            "mean_dists": float(np.mean([r["dists"] for r in grp])) if grp else 0.0,
            "total_attack_seconds": float(sum(r["runtime_seconds"] for r in grp)),
            "mean_attack_seconds": float(np.mean([r["runtime_seconds"] for r in grp])) if grp else 0.0,
        })
    write_csv(analysis_dir / "pixel_summary.csv", pixel_summary)

    # Common clean-eligible & joint evaluable identities
    joint_eligible = [
        r["identity_id"]
        for r in selected_rows
        if all(eval_lookup[(methods[0], r["identity_id"], m)]["eligible"] for m in MODELS)
    ]
    joint_evaluable = [
        ident
        for ident in joint_eligible
        if all("adv_cosine" in eval_lookup[(meth, ident, m)] for meth in methods for m in MODELS)
    ]

    write_json(analysis_dir / "common_cohort.json", {
        "joint_clean_eligible": joint_eligible,
        "joint_all_methods_evaluable": joint_evaluable,
    })

    # Model x Method metrics table
    mm_rows: list[dict[str, Any]] = []
    for method in methods:
        for m in MODELS:
            scored = [
                r["identity_id"]
                for r in selected_rows
                if status_lookup[(method, r["identity_id"])] == "attacked"
                and "adv_cosine" in eval_lookup[(method, r["identity_id"], m)]
                and eval_lookup[(method, r["identity_id"], m)]["clean_cosine"] is not None
            ]
            elig = [i for i in scored if eval_lookup[(method, i, m)]["eligible"]]
            succ_all = sum(1 for i in scored if eval_lookup[(method, i, m)].get("success"))
            succ_elig = sum(1 for i in elig if eval_lookup[(method, i, m)].get("success"))
            succ_joint = sum(1 for i in joint_evaluable if eval_lookup[(method, i, m)].get("success"))
            clean_a_errs = sum(1 for r in selected_rows if eval_lookup[(method, r["identity_id"], m)].get("a_error"))
            clean_b_errs = sum(1 for r in selected_rows if eval_lookup[(method, r["identity_id"], m)].get("b_error"))
            adv_errs = sum(1 for r in selected_rows if status_lookup[(method, r["identity_id"])] == "attacked" and eval_lookup[(method, r["identity_id"], m)].get("adv_error"))
            clean_vals = [float(eval_lookup[(method, i, m)]["clean_cosine"]) for i in scored]
            adv_vals = [float(eval_lookup[(method, i, m)]["adv_cosine"]) for i in scored]
            drops = [c - a for c, a in zip(clean_vals, adv_vals)]
            mm_rows.append({
                "method": method,
                "model": m,
                "attacked_evaluable": len(scored),
                "success_all": succ_all,
                "asr_all": succ_all / len(scored) if scored else "",
                "eligible_n": len(elig),
                "eligible_success": succ_elig,
                "conditional_asr": succ_elig / len(elig) if elig else "",
                "joint_n": len(joint_evaluable),
                "joint_success": succ_joint,
                "joint_asr": succ_joint / len(joint_evaluable) if joint_evaluable else "",
                "clean_a_errors": clean_a_errs,
                "clean_b_errors": clean_b_errs,
                "adv_errors": adv_errs,
                "clean_cosine_mean": float(np.mean(clean_vals)) if clean_vals else "",
                "adv_cosine_mean": float(np.mean(adv_vals)) if adv_vals else "",
                "cosine_drop_mean": float(np.mean(drops)) if drops else "",
            })
    write_csv(analysis_dir / "model_method_metrics.csv", mm_rows)

    # Paired method comparisons (4 contrasts x 5 models on joint_evaluable)
    pair_specs = [("MI-FGSM", "PGD"), ("PGD+Mask", "PGD"), ("MI-FGSM+Mask", "MI-FGSM"), ("MI-FGSM+Mask", "PGD+Mask")]
    paired_rows: list[dict[str, Any]] = []
    for m in MODELS:
        for a_meth, b_meth in pair_specs:
            x = np.array([int(bool(eval_lookup[(a_meth, i, m)].get("success"))) for i in joint_evaluable], dtype=np.int64)
            y = np.array([int(bool(eval_lookup[(b_meth, i, m)].get("success"))) for i in joint_evaluable], dtype=np.int64)
            stats = mcnemar_exact_and_bootstrap(x, y, bootstrap_draws=boot_method_draws, seed=boot_seed)
            drop_differences = np.array([
                (eval_lookup[(a_meth, i, m)]["clean_cosine"] - eval_lookup[(a_meth, i, m)]["adv_cosine"])
                - (eval_lookup[(b_meth, i, m)]["clean_cosine"] - eval_lookup[(b_meth, i, m)]["adv_cosine"])
                for i in joint_evaluable
            ])
            mean_drop, drop_lo, drop_hi = paired_mean_interval(drop_differences, draws=boot_method_draws, seed=boot_seed)
            paired_rows.append({
                "model": m, "comparison": f"{a_meth} - {b_meth}", **stats,
                "cosine_drop_difference": mean_drop, "cosine_drop_ci_low": drop_lo, "cosine_drop_ci_high": drop_hi,
            })
    write_csv(analysis_dir / "paired_comparisons.csv", paired_rows)

    # Robustness summary & clean degradation
    rob_rows: list[dict[str, Any]] = []
    clean_rob_rows: list[dict[str, Any]] = []
    for m_name in MODELS:
        t = thresholds[m_name]
        all_rows = [r for cond in conditions for r in robustness_scores_by_model[m_name][cond]]
        groups = defaultdict(list)
        for r in all_rows:
            groups[(r["condition"], r["method"])].append(r)
        originals = {(r["method"], r["identity_id"]): r for r in all_rows if r["condition"] == "original"}
        for (cond, method), grp in groups.items():
            pngs = [r for r in grp if r["present"]]
            evaluated = [r for r in pngs if r["clean_cosine"] is not None and r["adv_cosine"] is not None]
            old_grp = [originals[(method, r["identity_id"])] for r in grp]
            if method == methods[0]:
                clean_rob_rows.append({
                    "model": m_name,
                    "condition": cond,
                    "n": len(grp),
                    "eligible": sum(1 for r in grp if r["eligible"]),
                    "clean_tar": sum(1 for r in grp if r["eligible"]) / len(grp) if grp else 0.0,
                    "valid": sum(1 for r in grp if r["clean_cosine"] is not None),
                    "mean_cosine": float(np.mean([r["clean_cosine"] for r in grp if r["clean_cosine"] is not None])) if any(r["clean_cosine"] is not None for r in grp) else "",
                    "a_failed": sum(1 for r in grp if r["a_error"] is not None),
                    "b_failed": sum(1 for r in grp if r["b_error"] is not None),
                    "original_accept_lost": sum(1 for p, r in zip(old_grp, grp) if p["eligible"] and not r["eligible"]),
                    "original_reject_gained": sum(1 for p, r in zip(old_grp, grp) if not p["eligible"] and r["eligible"]),
                })
            matched = [
                (originals[(method, r["identity_id"])], r)
                for r in evaluated
                if r["eligible"] and originals[(method, r["identity_id"])]["eligible"] and originals[(method, r["identity_id"])]["adv_cosine"] is not None
            ]
            delta = np.array([int(r["success"]) - int(p["success"]) for p, r in matched], dtype=np.float64)
            matched_mean, lo, hi = paired_mean_interval(delta, draws=boot_rob_draws, seed=boot_seed)
            hits = sum(1 for r in evaluated if r["success"])
            cond_n = sum(1 for r in evaluated if r["eligible"])
            x_fail = sum(1 for r in pngs if r["adv_error"] is not None)
            rob_rows.append({
                "model": m_name,
                "method": method,
                "condition": cond,
                "png_n": len(pngs),
                "evaluable": len(evaluated),
                "conditional_n": cond_n,
                "hits": hits,
                "asr": hits / len(evaluated) if evaluated else "",
                "conditional_asr": hits / cond_n if cond_n else "",
                "x_failed": x_fail,
                "clean_pair_failed": sum(1 for r in pngs if r["clean_cosine"] is None),
                "clean_mean": float(np.mean([r["clean_cosine"] for r in evaluated])) if evaluated else "",
                "attack_mean": float(np.mean([r["adv_cosine"] for r in evaluated])) if evaluated else "",
                "drop_mean": float(np.mean([r["clean_cosine"] - r["adv_cosine"] for r in evaluated])) if evaluated else "",
                "matched_n": len(delta),
                "matched_delta": matched_mean if matched_mean is not None else "",
                "ci_low": lo,
                "ci_high": hi,
            })
    write_csv(analysis_dir / "robustness_summary.csv", rob_rows)
    write_csv(analysis_dir / "clean_robustness_summary.csv", clean_rob_rows)

    q_groups = defaultdict(list)
    for r in robustness_quality_rows:
        q_groups[(r["condition"], r["method"])].append(r)
    q_summary = [
        {
            "condition": cond,
            "method": meth,
            "n": len(grp),
            "ssim": float(np.mean([float(x["ssim"]) for x in grp])),
            "lpips": float(np.mean([float(x["lpips"]) for x in grp])),
            "dists": float(np.mean([float(x["dists"]) for x in grp])),
        }
        for (cond, meth), grp in q_groups.items()
    ]
    write_csv(analysis_dir / "robustness_quality_summary.csv", q_summary)

    # V1 vs V2 same-protocol same-identity comparison
    v1_comp_rows: list[dict[str, Any]] = []
    v1_scores_csv = root / cfg["v1_reference_dir"] / "analysis_2026_11_14/per_identity_scores.csv"
    if v1_scores_csv.is_file():
        v1_lookup: dict[tuple[str, str, str], dict[str, str]] = {}
        for r in read_csv_rows(v1_scores_csv):
            v1_lookup[(r["method"], r["identity_id"], r["model"])] = r
        selected_ids = [r["identity_id"] for r in selected_rows]
        for method in methods:
            for m_name in MODELS:
                shared_elig = [
                    ident
                    for ident in selected_ids
                    if (method, ident, m_name) in v1_lookup
                    and v1_lookup[(method, ident, m_name)]["eligible"] == "True"
                    and v1_lookup[(method, ident, m_name)]["adv_cosine"] != ""
                    and eval_lookup[(method, ident, m_name)]["eligible"]
                    and "adv_cosine" in eval_lookup[(method, ident, m_name)]
                ]
                x_v2 = np.array([int(bool(eval_lookup[(method, i, m_name)].get("success"))) for i in shared_elig], dtype=np.int64)
                y_v1 = np.array([int(v1_lookup[(method, i, m_name)]["success"] == "True") for i in shared_elig], dtype=np.int64)
                cmp_stats = mcnemar_exact_and_bootstrap(x_v2, y_v1, bootstrap_draws=boot_method_draws, seed=boot_seed)
                v1_drops = [float(v1_lookup[(method, i, m_name)]["clean_cosine"]) - float(v1_lookup[(method, i, m_name)]["adv_cosine"]) for i in shared_elig]
                v2_drops = [float(eval_lookup[(method, i, m_name)]["clean_cosine"]) - float(eval_lookup[(method, i, m_name)]["adv_cosine"]) for i in shared_elig]
                drop_delta, drop_lo, drop_hi = paired_mean_interval(
                    np.asarray(v2_drops) - np.asarray(v1_drops), draws=boot_method_draws, seed=boot_seed
                )
                v1_comp_rows.append({
                    "method": method,
                    "model": m_name,
                    "shared_eligible_n": len(shared_elig),
                    "v1_success": cmp_stats["b_success"],
                    "v2_success": cmp_stats["a_success"],
                    "v1_asr": cmp_stats["b_success"] / len(shared_elig) if shared_elig else "",
                    "v2_asr": cmp_stats["a_success"] / len(shared_elig) if shared_elig else "",
                    "diff_v2_minus_v1_pp": cmp_stats["difference_pp"],
                    "ci_low_pp": cmp_stats["ci_low_pp"],
                    "ci_high_pp": cmp_stats["ci_high_pp"],
                    "gain_v2_only": cmp_stats["gain"],
                    "loss_v1_only": cmp_stats["loss"],
                    "mcnemar_exact_p": cmp_stats["mcnemar_exact_p"],
                    "v1_cosine_drop_mean": float(np.mean(v1_drops)) if v1_drops else "",
                    "v2_cosine_drop_mean": float(np.mean(v2_drops)) if v2_drops else "",
                    "cosine_drop_difference": drop_delta,
                    "cosine_drop_ci_low": drop_lo,
                    "cosine_drop_ci_high": drop_hi,
                })
        write_csv(analysis_dir / "v1_vs_v2_comparison.csv", v1_comp_rows)

    # Disk and resource telemetry
    def dir_bytes(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    stage_timings["stage_5_to_7_analysis"] = {
        "wall_seconds": time.monotonic() - analysis_started,
        "coordinator_user_cpu_seconds": usage.ru_utime - cpu_started.ru_utime,
        "coordinator_sys_cpu_seconds": usage.ru_stime - cpu_started.ru_stime,
        "note": "paired statistics and CSV materialization before report serialization",
    }
    resource_summary = {
        "cohort_size": len(selected_rows),
        "stage_timings": stage_timings,
        "coordinator_rusage": {
            "user_cpu_seconds": usage.ru_utime,
            "system_cpu_seconds": usage.ru_stime,
            "max_rss_bytes": usage.ru_maxrss,
        },
        "worker_rusage_this_invocation": {
            "user_cpu_seconds": child_usage.ru_utime,
            "system_cpu_seconds": child_usage.ru_stime,
        },
        "disk_bytes": {
            "formal": dir_bytes(out_dir / "formal"),
            "masks": dir_bytes(out_dir / "masks"),
            "robustness": dir_bytes(out_dir / "robustness"),
            "analysis": dir_bytes(analysis_dir),
            "total_output_dir": dir_bytes(out_dir),
        },
        "environment": environment_snapshot(),
    }
    write_json(analysis_dir / "resource_usage.json", resource_summary)

    # Render REPORT.md
    report_path = analysis_dir / "REPORT.md"
    report_text = _render_markdown_report(
        cfg=cfg,
        selected_rows=selected_rows,
        mm_rows=mm_rows,
        pixel_summary=pixel_summary,
        paired_rows=paired_rows,
        rob_rows=rob_rows,
        clean_rob_rows=clean_rob_rows,
        q_summary=q_summary,
        v1_comp_rows=v1_comp_rows,
        resource_summary=resource_summary,
        joint_eligible_n=len(joint_eligible),
        joint_evaluable_n=len(joint_evaluable),
    )
    _atomic_bytes(report_path, report_text.encode("utf-8"))

    # SHA-256 manifest of formal + analysis artifacts
    manifest_lines: list[str] = []
    for sub in ("formal", "masks", "robustness", "analysis"):
        base = out_dir / sub
        if not base.exists():
            continue
        for file_path in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = file_path.relative_to(out_dir).as_posix()
            if rel == "analysis/manifest_sha256.txt":
                continue
            manifest_lines.append(f"{sha256(file_path)}  {rel}")
    manifest_lines.append(f"{sha256(out_dir / 'clean_eligibility.json')}  clean_eligibility.json")
    _atomic_bytes(analysis_dir / "manifest_sha256.txt", ("\n".join(manifest_lines) + "\n").encode("utf-8"))

    return {
        "report": report_path,
        "manifest": analysis_dir / "manifest_sha256.txt",
        "resource_usage": analysis_dir / "resource_usage.json",
    }


def _fmt_pct(val: Any) -> str:
    if val == "" or val is None:
        return "N/A"
    return f"{100.0 * float(val):.1f}%"


def _fmt_float(val: Any, digits: int = 3) -> str:
    if val == "" or val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def _render_markdown_report(
    *,
    cfg: dict[str, Any],
    selected_rows: list[dict[str, str]],
    mm_rows: list[dict[str, Any]],
    pixel_summary: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    rob_rows: list[dict[str, Any]],
    clean_rob_rows: list[dict[str, Any]],
    q_summary: list[dict[str, Any]],
    v1_comp_rows: list[dict[str, Any]],
    resource_summary: dict[str, Any],
    joint_eligible_n: int,
    joint_evaluable_n: int,
) -> str:
    atk = cfg["attack"]
    lines = [
        f"# Baseline V2 正式實驗與分析報告（{cfg['protocol']}）",
        "",
        f"生成時間（Asia/Taipei）：{datetime.now(ZoneInfo('Asia/Taipei')).isoformat()}｜樣本數：{len(selected_rows)} identities｜共同 clean-eligible：{joint_eligible_n}｜共同可評估：{joint_evaluable_n}。",
        "",
        "## 1. 版本規格與 V1 → V2 變更摘要",
        "",
        "- **保留架構**：同 LFW Development v2 分割、五模型、Calibration v2 (`far_1e-2`)、四方法（PGD、MI-FGSM、PGD+Mask、MI-FGSM+Mask）、Landmark-SLIC (`n_segments=100, compactness=10, sigma=0`)、`ε=0.04`、`steps=200`、`α=0.0002`、`μ=1.0`、`tv_weight=0.0`。",
        f"- **修正 1（非零確定性初始化）**：`random_start={atk['random_start']}`, `init_eps={atk['init_eps']}` (`±{atk['init_eps']*255:.3f}` px), `Uniform`, 依身份派生的 63-bit 確定性種子（跨方法同起點）。消除 V1 零起點 self-cosine 駐點與 FP32 捨入噪聲主導首步問題。",
        f"- **修正 2（對稱量化）**：`quantization={atk['quantization']}`（`np.rint`），消除 V1 `astype(uint8)` 截尾不對稱性；序列化後實際 $L_\\infty \\le 10/255 = 0.039216 \\le \\varepsilon=0.04$，且零梯度背景像素於 $|\\delta_0| < 0.5$ 下保持 0 改動。",
        f"- **修正 3（邊界補值一致）**：可微分對齊 `padding_mode={atk['padding_mode']}`，對齊 OpenCV `norm_crop2` (`borderValue=0`)。",
        "- **修正 4（結構化失敗紀錄）**：分開紀錄 `a_error`、`b_error`、`adv_error` 與 `error_stage`，避免將 clean 偵測失敗誤判為對抗圖偵測失敗。",
        "- **歸因警告**：因 Baseline V2 同時修正初始化、量化方式與對齊補值，V1 與 V2 的差異為上述規格共同作用之結果，**不得全部歸因於初始化**。",
        "",
        "## 2. ASR、Conditional ASR、共同可評估 ASR 與失敗拆解",
        "",
        "成功為 clean A/B cosine ≥ 門檻且 A/B_adv cosine < 門檻。可評估 ASR 分母須有兩個 cosine；Conditional ASR 再要求 clean A/B 通過門檻。共同可評估要求全部五模型通過 clean 門檻，且四方法均有分數。偵測錯誤按 A、B、B_adv 分列，表中成對區間以身份重抽樣，p 值為未校正的探索性比較。",
        "",
        "| 方法 | 模型 | 可評估 ASR | Conditional ASR | 共同可評估 ASR | Cosine (clean → adv, drop) | 失敗數 (A / B / Adv) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in mm_rows:
        lines.append(
            f"| {r['method']} | {r['model']} | {r['success_all']}/{r['attacked_evaluable']} ({_fmt_pct(r['asr_all'])}) "
            f"| {r['eligible_success']}/{r['eligible_n']} ({_fmt_pct(r['conditional_asr'])}) "
            f"| {r['joint_success']}/{r['joint_n']} ({_fmt_pct(r['joint_asr'])}) "
            f"| {_fmt_float(r['clean_cosine_mean'])} → {_fmt_float(r['adv_cosine_mean'])} ({_fmt_float(r['cosine_drop_mean'])}) "
            f"| {r['clean_a_errors']} / {r['clean_b_errors']} / {r['adv_errors']} |"
        )

    lines += [
        "",
        "## 3. 感知品質、像素預算與遮罩完整性",
        "",
        "表內 Mask Coverage 和 Mask 外像素以同身份 Landmark-SLIC 區域計算。無遮罩方法允許修改全圖；兩種遮罩方法的遮罩外改動必須為零。",
        "",
        "| 方法 | PNG 數 | Mask Coverage | 實際修改像素比例 | Mask 外修改像素 | 最大通道差 | Max Serialized L∞ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | 核心總秒數 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pixel_summary:
        lines.append(
            f"| {r['method']} | {r['n']} | {_fmt_pct(r['mean_mask_coverage'])} | {_fmt_pct(r['mean_changed_ratio'])} "
            f"| {r['changed_outside_pixels']} | {r['max_channel_delta']}/255 | {r['max_serialized_linf']:.6f} "
            f"| {r['mean_ssim']:.4f} | {r['mean_lpips']:.4f} | {r['mean_dists']:.4f} | {r['total_attack_seconds']:.1f}s |"
        )

    lines += [
        "",
        "## 4. 共同可評估樣本成對方法比較",
        "",
        "| 模型 | 比較 | n | 成功 (A vs B) | 差異 (pp) | 95% Bootstrap CI (pp) | Exact McNemar p |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in paired_rows:
        if not r["n"]:
            lines.append(f"| {r['model']} | {r['comparison']} | 0 | — | — | — | — |")
            continue
        lines.append(
            f"| {r['model']} | {r['comparison']} | {r['n']} | {r['a_success']} vs {r['b_success']} "
            f"| {r['difference_pp']:+.1f} | [{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}] | {r['mcnemar_exact_p']:.5f} |"
        )

    lines += [
        "",
        "## 5. 影像處理穩健性（Original / JPEG Q75 / Resize 50% / Blur σ=1）",
        "",
        "| 模型 | 方法 | 條件 | Conditional ASR | 差異 vs Original (pp, 95% CI) | Mean Cosine (clean → adv) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for r in rob_rows:
        delta_str = "—" if r["condition"] == "original" or r["matched_delta"] == "" else f"{100*float(r['matched_delta']):+.1f} [{100*float(r['ci_low']):+.1f}, {100*float(r['ci_high']):+.1f}]"
        lines.append(
            f"| {r['model']} | {r['method']} | {r['condition']} | {r['hits']}/{r['conditional_n']} ({_fmt_pct(r['conditional_asr'])}) "
            f"| {delta_str} | {_fmt_float(r['clean_mean'])} → {_fmt_float(r['attack_mean'])} |"
        )

    lines += [
        "",
        "### 正常同身份驗證退化與變換後感知品質",
        "",
        "| 模型 | 條件 | Eligible / N | Clean TAR | Mean Clean Cosine | 原接受轉不接受 / 原不接受轉接受 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in clean_rob_rows:
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['eligible']}/{r['n']} | {_fmt_pct(r['clean_tar'])} | {_fmt_float(r['mean_cosine'])} | {r['original_accept_lost']} / {r['original_reject_gained']} |"
        )

    lines += [
        "",
        "| 條件 | 方法 | n | SSIM ↑ | LPIPS ↓ | DISTS ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in q_summary:
        lines.append(f"| {r['condition']} | {r['method']} | {r['n']} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['dists']:.4f} |")

    if v1_comp_rows:
        lines += [
            "",
            "## 6. Baseline V1 vs Baseline V2 固定評估協定、同身份比較",
            "",
            "註：僅納入在 V1 與 V2 兩組協定下皆 clean-eligible 且具對抗分數之共同身份；V1 使用零起點與 `astype(uint8)` 截尾（L∞=11/255），V2 使用非零確定性起點、`padding_mode=zeros` 與 `np.rint` 對稱量化（L∞≤10/255）。差異反映完整協定更新效應。",
            "",
            "| 方法 | 模型 | Shared Eligible n | V1 ASR | V2 ASR | V2 − V1 (pp, 95% CI) | Exact McNemar p | Cosine Drop (V1 → V2) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in v1_comp_rows:
            if not r["shared_eligible_n"]:
                lines.append(f"| {r['method']} | {r['model']} | 0 | — | — | — | — | — |")
                continue
            ci_str = f"[{r['ci_low_pp']:+.1f}, {r['ci_high_pp']:+.1f}]"
            lines.append(
                f"| {r['method']} | {r['model']} | {r['shared_eligible_n']} | {r['v1_success']}/{r['shared_eligible_n']} ({_fmt_pct(r['v1_asr'])}) "
                f"| {r['v2_success']}/{r['shared_eligible_n']} ({_fmt_pct(r['v2_asr'])}) "
                f"| {r['diff_v2_minus_v1_pp']:+.1f} {ci_str} | {r['mcnemar_exact_p']:.5f} "
                f"| {_fmt_float(r['v1_cosine_drop_mean'])} → {_fmt_float(r['v2_cosine_drop_mean'])} |"
            )

    lines += [
        "",
        "## 7. 等面積控制組狀態、已知限制與實際計算成本",
        "",
        "- **等面積控制組狀態**：依 Task 3 幾何稽核（見 `results/control_spec_v2/control_spec_audit.json`），既有 Development 20 全圖控制組平均僅 29.3% 落在 ArcFace 有效可微調區域（相較 Landmark-SLIC 97.2%），且僅 K=3 次抽樣。臉部有效面積配平規格（C2, K=5）已完成幾何驗證但保留為後續獨立階段，未阻塞本次 Baseline V2。",
        "- **已知限制**：`buffalo_l/1k3d68.onnx` 缺乏官方語義索引表；MobileFaceNet 與 MagFace Calibration v2 held-out FAR 高於 1%；AdaFace/MagFace 權重由本地 SHA-256 驗證；OOS 228 保持未啟用。",
        "",
        "| 階段 | Wall Seconds | 說明 |",
        "| --- | ---: | --- |",
    ]
    for stage, info in resource_summary["stage_timings"].items():
        lines.append(f"| {stage} | {info.get('wall_seconds', 0.0):.2f}s | {info.get('note', '')} |")
    disk_mb = resource_summary["disk_bytes"]["total_output_dir"] / (1024 * 1024)
    lines.append(f"\n磁碟總用量：`{disk_mb:.2f} MiB`（`formal/`: {resource_summary['disk_bytes']['formal']/(1024*1024):.2f} MiB）。\n")
    return "\n".join(lines)
