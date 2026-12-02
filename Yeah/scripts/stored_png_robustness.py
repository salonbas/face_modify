"""Read-only Development evaluation of fixed transforms on persisted images."""
import argparse
import csv
from contextlib import redirect_stdout
import io
import hashlib
import json
import resource
import time
from pathlib import Path

from run_lfw_five_model_benchmark import MODELS as CHECKPOINTS
from formal_five_model import (
    METHODS, OUT, ROOT, environment, load_bgr, load_embedder, pairs, paths, write_json,
)

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

CONDITIONS = ("original", "jpeg75", "resize50", "blur1")


def transform(image, condition):
    if condition == "original":
        return image
    if condition == "jpeg75":
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if condition == "resize50":
        h, w = image.shape[:2]
        reduced = cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(reduced, (w, h), interpolation=cv2.INTER_LINEAR)
    if condition == "blur1":
        return cv2.GaussianBlur(image, (7, 7), 1, sigmaY=1, borderType=cv2.BORDER_REFLECT_101)
    raise ValueError(condition)


def cosine(a, b):
    if a is None or b is None:
        return None
    value = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if not np.isfinite(value) or abs(value) > 1 + 1e-12:
        raise ValueError("invalid cosine")
    return value


def embedding(model, image, label):
    try:
        vector = np.asarray(model.get_embedding(image, label), dtype=np.float64)
    except ValueError as exc:
        if not any(token in str(exc).lower() for token in (
            "alignment failed", "no face", "找不到臉", "偵測不到", "未偵測", "沒有偵測到",
        )):
            raise
        return None, str(exc)
    if vector.shape != (512,) or not np.isfinite(vector).all() or not vector.any():
        raise ValueError(f"invalid embedding {label}")
    return vector, None


def scoring_model(name):
    # The downstream verification only reads detector keypoints and recognition.
    # Keep the official embedder and aligner. Restrict this isolated job's ORT
    # thread pools to avoid competing pools spinning during other models' work.
    from insightface.model_zoo import model_zoo
    import onnxruntime as ort

    original_session = model_zoo.PickableInferenceSession

    class LimitedSession(original_session):
        def __init__(self, model_path, **kwargs):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            super().__init__(model_path, sess_options=options, **kwargs)

    model_zoo.PickableInferenceSession = LimitedSession
    try:
        if name != "arcface":
            return load_embedder(name)
        from insightface.app import FaceAnalysis
        from advface.config import DEFAULT_DET_SIZE
        from advface.models.insightface_app import InsightFaceEmbedder, insightface_model_root

        with redirect_stdout(io.StringIO()):
            app = FaceAnalysis(name="buffalo_l", root=str(insightface_model_root()),
                               allowed_modules=["detection", "recognition"],
                               providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=DEFAULT_DET_SIZE)
        return InsightFaceEmbedder(app=app)
    finally:
        model_zoo.PickableInferenceSession = original_session


def original_record(name, subject, method):
    ident = subject["identity_id"]
    png, _, evaluation = paths(method, ident)
    saved = json.loads(evaluation.read_text())["models"][name]
    if saved["clean_cosine"] is None:
        # Score each side independently when the historical runner stopped at
        # the first error. This yields separate A/B failure counts.
        return None
    return dict(identity=ident, method=method, condition="original",
                clean=saved["clean_cosine"], attack=saved.get("adv_cosine"), present=png.is_file(),
                a_error=None, b_error=None, x_error=saved.get("error") if png.is_file() else None,
                source="formal")


def score(name, subjects, target, reuse_original=False):
    model = scoring_model(name)
    rows = []
    for condition in CONDITIONS:
        checkpoint = target.with_name(f"{name}_{condition}.partial.json")
        if checkpoint.is_file():
            saved_rows = json.loads(checkpoint.read_text())
            expected = {(s["identity_id"], m, condition) for s in subjects for m in METHODS}
            actual = {(r["identity"], r["method"], r["condition"]) for r in saved_rows}
            if len(saved_rows) != len(expected) or actual != expected:
                raise ValueError(f"incomplete checkpoint: {checkpoint}")
            rows.extend(saved_rows)
            continue
        start = len(rows)
        for index, subject in enumerate(subjects):
            if reuse_original and condition == "original" and index > 0:
                saved = [original_record(name, subject, method) for method in METHODS]
                if all(record is not None for record in saved):
                    rows.extend(saved)
                    continue
            identity = subject["identity_id"]
            a, a_error = embedding(model, transform(load_bgr(ROOT / subject["reference_image"]), condition), f"{identity}:A")
            b, b_error = embedding(model, transform(load_bgr(ROOT / subject["probe_image"]), condition), f"{identity}:B")
            clean = cosine(a, b)
            for method in METHODS:
                png = paths(method, identity)[0]
                attack = error = None
                if png.is_file():
                    x, error = embedding(model, transform(load_bgr(png), condition), f"{identity}:X")
                    attack = cosine(a, x)
                rows.append(dict(identity=identity, method=method, condition=condition, clean=clean,
                                 attack=attack, present=png.is_file(), a_error=a_error,
                                 b_error=b_error, x_error=error, source="fresh"))
            if (index + 1) % 20 == 0:
                print(name, condition, index + 1, flush=True)
        write_json(checkpoint, rows[start:])
        print(name, condition, "complete", flush=True)
    write_json(target, rows)


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quality(subjects, target, device):
    import lpips
    from DISTS_pytorch import DISTS
    from run_lfw_dev_v2 import perceptual_tensor

    alex = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    dists = DISTS().eval().to(device)
    alpha, beta = (torch.split(w / (dists.alpha.sum() + dists.beta.sum()), dists.chns, dim=1)
                   for w in (dists.alpha, dists.beta))
    rows = []
    quality_replay = []

    def tensor(bgr):
        return perceptual_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to(device)

    def dists_features(left, right):
        # DISTS forward_once is unchanged. Cache clean features and apply the
        # same per-layer means, variances and covariance as DISTS.forward.
        scores1, scores2 = 0, 0
        for u, v, a, b in zip(left, right, alpha, beta):
            axes = (2, 3)
            mu, mv = u.mean(axes, keepdim=True), v.mean(axes, keepdim=True)
            vu = (u - mu).square().mean(axes, keepdim=True)
            vv = (v - mv).square().mean(axes, keepdim=True)
            cov = (u * v).mean(axes, keepdim=True) - mu * mv
            scores1 += (a * ((2 * mu * mv + 1e-6) / (mu.square() + mv.square() + 1e-6))).sum(1, keepdim=True)
            scores2 += (b * ((2 * cov + 1e-6) / (vu + vv + 1e-6))).sum(1, keepdim=True)
        return float((1 - (scores1 + scores2)).item())

    def metrics(a, b, ta, tb, fa, fb):
        return dict(ssim=float(structural_similarity(a, b, channel_axis=2, data_range=255)),
                    lpips=float(alex(ta * 2 - 1, tb * 2 - 1).item()),
                    dists=dists_features(fa, fb))

    with torch.inference_mode():
        for index, identity in enumerate(subjects):
            ident = identity["identity_id"]
            b = load_bgr(ROOT / identity["probe_image"])
            bt = tensor(b)
            bf = dists.forward_once(bt)
            for condition in CONDITIONS:
                clean = transform(b, condition)
                ct = bt if condition == "original" else tensor(clean)
                cf = bf if condition == "original" else dists.forward_once(ct)
                rows.append(dict(identity=ident, condition=condition, method="clean_transform",
                                 source="fresh", **metrics(b, clean, bt, ct, bf, cf)))
                for method in METHODS:
                    png, _, evaluation = paths(method, ident)
                    if not png.is_file():
                        continue
                    if condition == "original":
                        saved = json.loads(evaluation.read_text())["quality"]
                        values = {key: saved[key] for key in ("ssim", "lpips", "dists")}
                        source = "formal"
                        if index == 0:
                            x = load_bgr(png)
                            xt = tensor(x)
                            fresh = metrics(b, x, bt, xt, bf, dists.forward_once(xt))
                            upstream = float(dists(bt, xt).item())
                            assert abs(fresh["dists"] - upstream) < 1e-6
                            assert all(abs(fresh[key] - values[key]) < 1e-5 for key in values)
                            quality_replay.append(dict(method=method, identity=ident, fresh=fresh,
                                                       formal=values, dists_upstream=upstream))
                    else:
                        x = transform(load_bgr(png), condition)
                        xt = tensor(x)
                        values = metrics(clean, x, ct, xt, cf, dists.forward_once(xt))
                        source = "fresh"
                    rows.append(dict(identity=ident, condition=condition, method=method,
                                     source=source, **values))
            if (index + 1) % 10 == 0:
                print("quality rows", len(rows), flush=True)
    table(target, rows)
    assert len(quality_replay) == len(METHODS)
    write_json(target.with_name("quality_replay.json"), quality_replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=(*CHECKPOINTS, "quality"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse-original", action="store_true")
    parser.add_argument("--quality-device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.output.resolve().is_relative_to(OUT):
        raise ValueError("follow-up output must be outside the formal directory")
    args.output.mkdir(parents=True, exist_ok=True)
    run = json.loads((OUT / "run.json").read_text())
    subjects = pairs(None)
    if args.job == "quality":
        quality(subjects, args.output / "quality.csv", args.quality_device)
    else:
        with CHECKPOINTS[args.job].open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != run["model_hashes"][args.job]:
                raise ValueError("recognizer checkpoint differs from formal run")
        score(args.job, subjects, args.output / f"{args.job}.json", args.reuse_original)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write_json(args.output / f"{args.job}_cost.json",
               dict(environment=environment(), wall_seconds=time.monotonic() - started,
                    user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime,
                    max_rss_native=usage.ru_maxrss, torch_threads=4, cv_threads=1,
                    ort_threads=2 if args.job != "quality" else None, reuse_original=args.reuse_original, quality_device=args.quality_device if args.job == "quality" else None))


if __name__ == "__main__":
    main()
