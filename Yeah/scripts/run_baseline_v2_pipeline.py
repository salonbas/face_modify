#!/usr/bin/env python3
"""Fully offline, resumable, fail-closed Baseline V2 research pipeline CLI."""
from __future__ import annotations

import argparse
import fcntl
import socket
import json
import os
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["ADVFACE_ROOT"] = str(ROOT)
os.environ["ADVFACE_PROVIDERS"] = "cpu"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

warnings.filterwarnings("ignore", message=r"`rcond` parameter will change", category=FutureWarning, module=r"insightface\.utils\.transform")
warnings.filterwarnings("ignore", message=r"`estimate` is deprecated", category=FutureWarning, module=r"insightface\.utils\.face_align")
warnings.filterwarnings("ignore", message=r"`rcond` parameter will change", category=FutureWarning, module=r".*matlab_cp2tform")
warnings.filterwarnings("ignore", message=r"The parameter 'pretrained' is deprecated", category=UserWarning, module=r"torchvision\.models\._utils")
warnings.filterwarnings("ignore", message=r"Arguments other than a weight enum", category=UserWarning, module=r"torchvision\.models\._utils")

sys.path.insert(0, str(ROOT))

def _block_network(event: str, args: tuple) -> None:
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        raise OSError("Baseline V2 requires local assets and disables network access")
    if event == "socket.connect" and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise OSError("Baseline V2 requires local assets and disables network access")


sys.addaudithook(_block_network)

import cv2
import torch

from advface.attack_artifact import _atomic_bytes, sha256
from advface.evaluation.multi_victim import MODELS, load_v2_thresholds
from advface.experiments.baseline_v2 import (
    analyze_and_report,
    artifact_paths,
    build_attack_provenance,
    check_attack_artifact,
    compute_clean_eligibility,
    compute_perceptual_batch,
    environment_snapshot,
    evaluate_model_across_conditions,
    generate_single_worker,
    load_binary_mask,
    load_config,
    materialize_formal_evaluations,
    model_checkpoint_paths,
    precompute_masks,
    read_csv_rows,
    run_preflight,
    write_json,
)
from advface.image_io import load_bgr


def _log(msg: str, log_path: Path | None = None) -> None:
    print(msg, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(msg + "\n")


def _stage_cost(started: float, rusage_before: resource.struct_rusage, note: str) -> dict[str, Any]:
    after = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "wall_seconds": time.monotonic() - started,
        "coordinator_user_cpu_seconds": after.ru_utime - rusage_before.ru_utime,
        "coordinator_sys_cpu_seconds": after.ru_stime - rusage_before.ru_stime,
        "coordinator_max_rss_bytes": after.ru_maxrss,
        "note": note,
    }


def _start_caffeinate(log_path: Path) -> subprocess.Popen | None:
    caffeinate_bin = Path("/usr/bin/caffeinate")
    if sys.platform != "darwin" or not caffeinate_bin.is_file():
        return None
    proc = subprocess.Popen([str(caffeinate_bin), "-i", "-m", "-w", str(os.getpid())])
    _log(f"[caffeinate] anti-sleep active (pid={proc.pid}, watching={os.getpid()})", log_path)
    return proc


def _verify_manifest(out_dir: Path, manifest_path: Path) -> set[str]:
    listed = set()
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        want, rel = line.split(None, 1)
        target = (out_dir / rel).resolve()
        if not target.is_relative_to(out_dir) or rel in listed:
            raise ValueError(f"invalid checksum entry: {rel}")
        if not target.is_file() or sha256(target) != want:
            raise ValueError(f"manifest SHA-256 mismatch: {target}")
        listed.add(rel)
    if not listed:
        raise ValueError(f"empty checksum manifest: {manifest_path}")
    return listed


def _verify_run(root: Path, cfg: dict[str, Any], out_dir: Path, selected_rows: list[dict[str, str]]) -> int:
    run_meta_path = out_dir / "formal/run.json"
    if not run_meta_path.is_file():
        raise FileNotFoundError(f"missing run metadata: {run_meta_path}")
    manifest_path = out_dir / "analysis/manifest_sha256.txt"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing SHA-256 manifest: {manifest_path}")
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    if run_meta["config"] != cfg or run_meta["cohort_count"] != len(selected_rows):
        raise ValueError("run metadata differs from the requested config or cohort")
    paths = _verify_manifest(out_dir, manifest_path)
    for rel in ("formal/run.json", "analysis/REPORT.md", "analysis/resource_usage.json",
                "analysis/formal_sha256.txt", "analysis/evaluation_inputs_sha256.txt",
                "clean_eligibility.json", "masks/manifest.json"):
        if rel not in paths:
            raise ValueError(f"required checksum entry missing: {rel}")
    _verify_manifest(out_dir, out_dir / "analysis/formal_sha256.txt")
    _verify_manifest(out_dir, out_dir / "analysis/evaluation_inputs_sha256.txt")

    masks_manifest = json.loads((out_dir / "masks/manifest.json").read_text(encoding="utf-8"))["masks"]
    linf_bound = float(cfg["attack"]["serialized_linf_bound"])
    for method in cfg["methods"]:
        for row in selected_rows:
            ident = row["identity_id"]
            png, meta, eval_path = artifact_paths(out_dir, method, ident)
            if eval_path.relative_to(out_dir).as_posix() not in paths:
                raise ValueError(f"evaluation missing from manifest: {method}/{ident}")
            eval_obj = json.loads(eval_path.read_text(encoding="utf-8"))
            if eval_obj.get("method") != method or eval_obj.get("identity_id") != ident:
                raise ValueError(f"evaluation identity or method mismatch: {method}/{ident}")
            if eval_obj.get("status") == "skipped":
                if png.exists() or meta.exists():
                    raise ValueError(f"skipped identity has artifact: {method}/{ident}")
                continue
            if eval_obj.get("status") != "attacked":
                raise ValueError(f"unexpected evaluation status: {method}/{ident}")
            if any(p.relative_to(out_dir).as_posix() not in paths for p in (png, meta)):
                raise ValueError(f"attack artifacts missing from manifest: {method}/{ident}")
            if (eval_obj["key"]["image_sha256"] != sha256(png)
                    or eval_obj["key"]["artifact_sha256"] != sha256(meta)):
                raise ValueError(f"evaluation inputs differ from stored artifacts: {method}/{ident}")
            mask_np = None
            mask_hash = None
            if "+Mask" in method:
                mask_hash = masks_manifest[ident]["mask_sha256"]
                mask_np = load_binary_mask(out_dir / "masks" / f"{ident}.png")
            prov = build_attack_provenance(root, cfg, row, method, mask_sha256=mask_hash)
            prov["git_commit"] = run_meta["git_commit"]
            check_attack_artifact(png, meta, prov, load_bgr(root / row["probe_image"]), method, linf_bound=linf_bound, mask=mask_np)
    print(json.dumps({"verified": True, "identities": len(selected_rows), "manifest": str(manifest_path)}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lfw_dev_100_baseline_v2.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--worker", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory (e.g. smoke/acceptance)")
    parser.add_argument("--max-identities", type=int, default=None, help="Restrict cohort size (smoke/acceptance only)")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dirty tracked git tree (non-formal smoke only)")
    parser.add_argument("--no-caffeinate", action="store_true", help="Disable macOS caffeinate anti-sleep wrapper")
    parser.add_argument("--worker-lock-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--identity", default=None, help="Worker target identity")
    parser.add_argument("--method", default=None, help="Worker target method")
    args = parser.parse_args()

    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    cfg_path = args.config if args.config.is_absolute() else ROOT / args.config
    canonical_path = ROOT / "configs/lfw_dev_100_baseline_v2.json"
    cfg = load_config(cfg_path)
    if cfg != load_config(canonical_path):
        raise SystemExit("config differs from the frozen Baseline V2 protocol")
    out_dir = (args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir) if args.output_dir else (ROOT / cfg["output_dir"])

    out_dir = out_dir.resolve()
    formal_dir = ROOT / cfg["output_dir"]
    smoke_root = ROOT / "results/smoke"
    if args.max_identities is not None:
        if not 1 <= args.max_identities < 100 or not out_dir.is_relative_to(smoke_root) or out_dir == smoke_root:
            raise SystemExit("smoke requires 1–99 identities and a dedicated results/smoke subdirectory")
    elif out_dir != formal_dir:
        raise SystemExit("formal output must use the dedicated V2 output directory")

    for existing in out_dir.rglob("*"):
        if existing.is_symlink():
            raise SystemExit(f"refusing symlink inside output directory: {existing}")

    v1_dir = (ROOT / cfg["v1_reference_dir"]).resolve()
    if out_dir.is_relative_to(v1_dir) or v1_dir.is_relative_to(out_dir):
        raise SystemExit("refusing to write into the historical V1 output tree")

    if args.max_identities is None and args.allow_dirty and args.execute:
        raise SystemExit("refusing --allow-dirty on full 100-identity formal execution")

    dev_rows = read_csv_rows(ROOT / cfg["split"])
    selected_rows = dev_rows[: args.max_identities] if args.max_identities else dev_rows

    if args.worker:
        if args.worker_lock_fd is None:
            raise SystemExit("workers must be started by the pipeline coordinator")
        if not os.path.samestat(os.fstat(args.worker_lock_fd), (out_dir / ".lock").stat()):
            raise SystemExit("worker lock does not match this output directory")
        if not args.identity or args.method not in cfg["methods"]:
            raise SystemExit("--worker requires --identity and --method")
        row = next((r for r in selected_rows if r["identity_id"] == args.identity), None)
        if row is None:
            raise SystemExit(f"identity not in selected cohort: {args.identity}")
        masks_dir = out_dir / "masks"
        mask_entry = None
        if "+Mask" in args.method:
            mask_manifest = json.loads((masks_dir / "manifest.json").read_text(encoding="utf-8"))
            mask_entry = mask_manifest["masks"][args.identity]
        generate_single_worker(ROOT, cfg, row, args.method, out_dir, mask_entry=mask_entry, masks_dir=masks_dir)
        return 0

    if args.preflight:
        report = run_preflight(
            ROOT,
            cfg,
            output_dir=out_dir,
            allow_dirty=args.allow_dirty,
            verify_all_lfw_jpegs=False,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["decision"] == "READY" else 2

    if args.verify:
        return _verify_run(ROOT, cfg, out_dir, selected_rows)

    # Workers inherit the lock so an interrupted coordinator cannot race a live worker.
    out_dir.mkdir(parents=True, exist_ok=True)
    run_lock = (out_dir / ".lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another coordinator or worker is using this output directory")

    log_path = out_dir / "pipeline.log"
    stage_timings: dict[str, dict[str, Any]] = {}
    caffeinate_proc = None if args.no_caffeinate else _start_caffeinate(log_path)
    try:
        # Stage 1: Preflight
        s1_t, s1_r = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
        _log("[Stage 1/7] Running offline preflight checks...", log_path)
        preflight_report = run_preflight(
            ROOT,
            cfg,
            output_dir=out_dir,
            allow_dirty=args.allow_dirty,
            verify_all_lfw_jpegs=False,
        )
        if preflight_report["decision"] != "READY":
            print(json.dumps(preflight_report, indent=2, ensure_ascii=False))
            _log(f"[Stage 1/7] PREFLIGHT FAILED: {preflight_report['problems']}", log_path)
            return 2
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "preflight.json", preflight_report)
        stage_timings["stage_1_preflight"] = _stage_cost(s1_t, s1_r, "env, assets, splits, calibration, disk & RAM")
        _log(f"[Stage 1/7] READY ({stage_timings['stage_1_preflight']['wall_seconds']:.1f}s)", log_path)

        thresholds = load_v2_thresholds(ROOT)
        model_hashes = {name: sha256(path) for name, path in model_checkpoint_paths(ROOT).items()}
        manifest_sha = sha256(ROOT / cfg["split"])

        # Lock run.json provenance
        run_meta_path = out_dir / "formal/run.json"
        run_state = {
            "protocol": cfg["protocol"],
            "cohort_count": len(selected_rows),
            "config": cfg,
            "split_sha256": manifest_sha,
            "thresholds": thresholds,
            "model_hashes": model_hashes,
            "environment": environment_snapshot(),
            "runtime_assets": preflight_report["evidence"]["runtime_asset_hashes"],
            "perceptual_assets": preflight_report["evidence"]["perceptual_weights"],
            "v1_scores_sha256": preflight_report["evidence"]["v1_scores_sha256"],
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(),
        }
        if run_meta_path.is_file():
            prev = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if prev != run_state:
                raise ValueError("existing run.json contract mismatch; refusing to mix outputs")
        else:
            write_json(run_meta_path, run_state)

        if (out_dir / "analysis/manifest_sha256.txt").is_file():
            _verify_run(ROOT, cfg, out_dir, selected_rows)
            _log("[DONE] Reused verified completed run", log_path)
            return 0

        # Stage 2a & 2b: Clean eligibility & precomputed masks
        s2a_t, s2a_r = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
        _log("[Stage 2/7] Computing clean eligibility & Landmark-SLIC masks...", log_path)
        elig_report = compute_clean_eligibility(
            ROOT, selected_rows, thresholds, model_hashes, out_dir / "clean_eligibility.json", manifest_sha
        )
        elig_by_id = {r["identity_id"]: r for r in elig_report["rows"]}
        masks_dir = out_dir / "masks"
        mask_entries = precompute_masks(ROOT, selected_rows, elig_by_id, cfg, masks_dir)
        stage_timings["stage_2a_clean_and_masks"] = _stage_cost(s2a_t, s2a_r, f"{len(selected_rows)} clean pairs, {len(mask_entries)} masks")
        _log(f"[Stage 2/7] Clean eligibility & masks ready ({stage_timings['stage_2a_clean_and_masks']['wall_seconds']:.1f}s)", log_path)

        # Stage 2c: Attack generation (isolated worker per missing PNG)
        s2c_t, s2c_r = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
        methods = list(cfg["methods"])
        linf_bound = float(cfg["attack"]["serialized_linf_bound"])
        tasks = [(m, r) for m in methods for r in selected_rows]
        total_units = len(tasks)
        input_manifest = out_dir / "analysis/evaluation_inputs_sha256.txt"
        if input_manifest.is_file():
            _verify_manifest(out_dir, input_manifest)
        pending_new = 0
        for method, row in tasks:
            ident = row["identity_id"]
            if elig_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                continue
            png, meta, _ = artifact_paths(out_dir, method, ident)
            if not (png.is_file() and meta.is_file()):
                pending_new += 1

        _log(f"[Stage 2/7] Attack generation: total={total_units}, pending_new={pending_new}", log_path)
        done = 0
        new_done = 0
        new_elapsed = 0.0
        for method, row in tasks:
            ident = row["identity_id"]
            unit_t0 = time.monotonic()
            if elig_by_id[ident]["models"]["arcface"]["clean_cosine"] is None:
                done += 1
                pct = 100.0 * done / total_units
                _log(f"  [{done}/{total_units} {pct:5.1f}%] {method}/{ident} skipped (arcface clean detection failed)", log_path)
                continue
            png, meta, _ = artifact_paths(out_dir, method, ident)
            probe = load_bgr(ROOT / row["probe_image"])
            mask_hash = mask_entries[ident]["mask_sha256"] if "+Mask" in method else None
            mask_np = load_binary_mask(masks_dir / f"{ident}.png") if "+Mask" in method else None
            expected = build_attack_provenance(ROOT, cfg, row, method, mask_sha256=mask_hash)
            if png.is_file() and not meta.exists():
                orphan_dir = out_dir / "orphaned" / method.lower().replace("+", "_")
                orphan_dir.mkdir(parents=True, exist_ok=True)
                png.rename(orphan_dir / f"{ident}.{time.time_ns()}.png")
                _log(f"  [{method}/{ident}] isolated incomplete PNG, retrying", log_path)
            if png.exists() or meta.exists():
                check_attack_artifact(png, meta, expected, probe, method, linf_bound=linf_bound, mask=mask_np)
                done += 1
                pct = 100.0 * done / total_units
                _log(f"  [{done}/{total_units} {pct:5.1f}%] {method}/{ident} reused (verified)", log_path)
                continue

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config",
                str(cfg_path),
                "--worker",
                "--worker-lock-fd", str(run_lock.fileno()),
                "--identity",
                ident,
                "--method",
                method,
                "--output-dir",
                str(out_dir),
            ]
            if args.max_identities is not None:
                cmd += ["--max-identities", str(args.max_identities)]
            subprocess.run(cmd, cwd=ROOT, check=True, pass_fds=(run_lock.fileno(),))
            check_attack_artifact(png, meta, expected, probe, method, linf_bound=linf_bound, mask=mask_np)
            done += 1
            new_done += 1
            new_elapsed += time.monotonic() - unit_t0
            rem = pending_new - new_done
            eta = (new_elapsed / new_done) * rem if new_done else 0.0
            pct = 100.0 * done / total_units
            _log(f"  [{done}/{total_units} {pct:5.1f}%] {method}/{ident} generated elapsed={time.monotonic()-s2c_t:.0f}s ETA={eta:.0f}s", log_path)

        if not input_manifest.is_file():
            inputs = [out_dir / "clean_eligibility.json", masks_dir / "manifest.json"]
            inputs.extend(sorted(masks_dir.glob("*.png")))
            for method, row in tasks:
                if elig_by_id[row["identity_id"]]["models"]["arcface"]["clean_cosine"] is not None:
                    inputs.extend(artifact_paths(out_dir, method, row["identity_id"])[:2])
            _atomic_bytes(input_manifest, "".join(
                f"{sha256(path)}  {path.relative_to(out_dir).as_posix()}\n" for path in inputs
            ).encode())

        stage_timings["stage_2b_attack_generation"] = _stage_cost(s2c_t, s2c_r, f"{new_done} newly generated, {total_units-new_done} reused/skipped")

        # Stage 2d + Stage 3: Five-model Original evaluation + Perceptual/Pixel verification
        s3_t, s3_r = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
        _log("[Stage 3/7] Evaluating Original 5 victims + SSIM/LPIPS/DISTS + pixel/mask integrity...", log_path)
        formal_manifest = out_dir / "analysis/formal_sha256.txt"
        if formal_manifest.is_file():
            _verify_manifest(out_dir, formal_manifest)
        rob_cache_dir = out_dir / "robustness/cache"
        robustness_scores_by_model: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for model_name in MODELS:
            m_t0 = time.monotonic()
            robustness_scores_by_model[model_name] = evaluate_model_across_conditions(
                ROOT,
                selected_rows,
                methods,
                out_dir,
                elig_by_id,
                model_name,
                thresholds[model_name],
                model_hashes[model_name],
                ["original"],
                rob_cache_dir,
            )
            _log(f"  [Original eval] {model_name} complete ({time.monotonic()-m_t0:.1f}s)", log_path)

        original_quality, _ = compute_perceptual_batch(
            ROOT,
            selected_rows,
            methods,
            out_dir,
            elig_by_id,
            mask_entries,
            masks_dir,
            ["original"],
        )
        original_by_model = {m: robustness_scores_by_model[m]["original"] for m in MODELS}
        if not formal_manifest.is_file():
            materialize_formal_evaluations(
                ROOT,
                cfg,
                selected_rows,
                elig_by_id,
                mask_entries,
                original_by_model,
                original_quality,
                thresholds,
                model_hashes,
                out_dir,
            )
            formal_files = sorted(p for p in (out_dir / "formal").rglob("*") if p.is_file())
            formal_files.extend(sorted(p for p in masks_dir.rglob("*") if p.is_file()))
            formal_files.extend([input_manifest, out_dir / "clean_eligibility.json", out_dir / "analysis/pixel_and_quality_original.json"])
            _atomic_bytes(formal_manifest, "".join(
                f"{sha256(path)}  {path.relative_to(out_dir).as_posix()}\n"
                for path in formal_files
            ).encode())
        stage_timings["stage_3_original_eval_and_quality"] = _stage_cost(s3_t, s3_r, "5-model original scores, SSIM/LPIPS/DISTS, pixel & mask verification")
        _log(f"[Stage 3/7] Baseline V2 formal PNGs & evaluations verified ({stage_timings['stage_3_original_eval_and_quality']['wall_seconds']:.1f}s)", log_path)

        # Stage 4: Image processing robustness (jpeg75, resize50, blur1)
        s4_t, s4_r = time.monotonic(), resource.getrusage(resource.RUSAGE_SELF)
        conditions = list(cfg["robustness_conditions"])
        _log(f"[Stage 4/7] Evaluating image processing robustness ({conditions})...", log_path)
        for model_name in MODELS:
            m_t0 = time.monotonic()
            robustness_scores_by_model[model_name] = evaluate_model_across_conditions(
                ROOT,
                selected_rows,
                methods,
                out_dir,
                elig_by_id,
                model_name,
                thresholds[model_name],
                model_hashes[model_name],
                conditions,
                rob_cache_dir,
            )
            _log(f"  [Robustness] {model_name} complete ({time.monotonic()-m_t0:.1f}s)", log_path)

        _, robustness_quality_rows = compute_perceptual_batch(
            ROOT,
            selected_rows,
            methods,
            out_dir,
            elig_by_id,
            mask_entries,
            masks_dir,
            conditions,
        )
        stage_timings["stage_4_robustness"] = _stage_cost(s4_t, s4_r, f"conditions={conditions}")
        _log(f"[Stage 4/7] Robustness complete ({stage_timings['stage_4_robustness']['wall_seconds']:.1f}s)", log_path)

        # Stage 5-7: Statistics, V1-vs-V2 comparison, Report & SHA-256 manifest
        _log("[Stage 5-7/7] Generating statistical tables, V1-vs-V2 comparison, REPORT.md & SHA-256 manifest...", log_path)
        outputs = analyze_and_report(
            ROOT,
            cfg,
            selected_rows,
            out_dir,
            thresholds,
            original_quality,
            robustness_scores_by_model,
            robustness_quality_rows,
            stage_timings,
        )
        _verify_run(ROOT, cfg, out_dir, selected_rows)
        _log(f"[DONE] Report: {outputs['report']} | Manifest: {outputs['manifest']}", log_path)
        return 0
    except Exception as exc:
        _log(f"[FAILED] {type(exc).__name__}: {exc}", log_path)
        raise
    finally:
        run_lock.close()
        if caffeinate_proc is not None and caffeinate_proc.poll() is None:
            caffeinate_proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
