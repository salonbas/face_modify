"""Independently audit persisted Development records and the zero-start objective."""
import csv
import hashlib
import json
import math
import resource
import time
from collections import Counter

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity

from stored_png_robustness import CHECKPOINTS, cosine
from formal_five_model import METHODS, MODELS, OUT, ROOT, SPLIT, environment, load_bgr, pairs, paths, write_json
from advface.attacks.pgd import _cv2M_to_torch_theta
from advface.constraints import LandmarkSuperpixelMask
from advface.evaluation.similarity import cosine_similarity
from advface.models.arcface_torch import load_arcface_torch
from advface.models.insightface_app import create_face_app, pick_best_face

TARGET = OUT.parent / "followup_2026_12_02"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stationarity(subject):
    from insightface.utils import face_align
    import torch.nn.functional as F

    b = load_bgr(ROOT / subject["probe_image"])
    a = load_bgr(ROOT / subject["reference_image"])
    app = create_face_app()
    face = pick_best_face(app.get(b), "clean probe")
    crop, matrix = face_align.norm_crop2(b, face.kps, 112)
    model = load_arcface_torch("cpu")
    crop_t = torch.tensor(crop[:, :, ::-1].copy()).permute(2, 0, 1)[None].float()
    with torch.no_grad():
        converted = model((crop_t - 127.5) / 127.5).numpy()[0].astype(np.float64)
    onnx = app.models["recognition"].get_feat(crop).ravel().astype(np.float64)
    x = torch.tensor(b[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().requires_grad_()
    theta = torch.from_numpy(_cv2M_to_torch_theta(matrix, *b.shape[:2]))
    grid = F.affine_grid(theta, (1, 3, 112, 112), align_corners=True)
    aligned = F.grid_sample(x, grid, align_corners=True, padding_mode="border")
    z = model((aligned - 127.5) / 127.5)
    e = F.normalize(z, dim=1)
    loss = (e * e.detach()).sum()
    g, = torch.autograd.grad(loss, x)
    # Same logits and same objective, but normalize and differentiate in double precision.
    # Compare the exact analytic derivative at self-match with FP32 and FP64 normalization.
    checks = {}
    for dtype in (torch.float32, torch.float64):
        logits = z.detach().to(dtype).requires_grad_()
        unit = F.normalize(logits, dim=1)
        grad, = torch.autograd.grad((unit * unit.detach()).sum(), logits)
        checks[str(dtype)] = float(grad.detach().abs().max())
    return dict(identity=subject["identity_id"], loss=float(loss.detach()),
                max_first_pixel_gradient=float(g.abs().max()),
                first_gradient_nonzero_elements=int(torch.count_nonzero(g)),
                embedding_gradient_max=checks, torch_onnx_same_crop_cosine=cosine(converted, onnx),
                torch_onnx_same_crop_max_abs=float(np.max(np.abs(converted - onnx))),
                same_probe_onnx_cosine=cosine(onnx, onnx),
                clean_a_b_onnx_cosine=cosine(
                    pick_best_face(app.get(a), "clean reference").normed_embedding.astype(np.float64),
                    face.normed_embedding.astype(np.float64)))


def crosscheck_historical_tables():
    previous = OUT.parent / "analysis_2026_11_14"
    subjects = pairs(None)
    formal = {
        method: {r["identity_id"]: json.loads(paths(method, r["identity_id"])[2].read_text())["models"]
                 for r in subjects}
        for method in METHODS
    }
    thresholds = json.loads((OUT / "run.json").read_text())["thresholds"]

    def present(method, identity, model):
        return "adv_cosine" in formal[method][identity][model]

    def eligible(method, identity, model):
        value = formal[method][identity][model]["clean_cosine"]
        return value is not None and value >= thresholds[model]

    def hit(method, identity, model):
        value = formal[method][identity][model].get("adv_cosine")
        return eligible(method, identity, model) and value is not None and value < thresholds[model]

    common = [i for i in formal[METHODS[0]]
              if all(eligible(k, i, m) and present(k, i, m) for k in METHODS for m in MODELS)]
    score_rows = csv_rows(previous / "model_method_metrics.csv")
    for row in score_rows:
        method, model = row["method"], row["model"]
        scored = [i for i in formal[method] if present(method, i, model)]
        eligible_scored = [i for i in scored if eligible(method, i, model)]
        assert (len(scored), len(eligible_scored), len(common)) == tuple(
            int(row[k]) for k in ("attacked", "eligible_n", "joint_n"))
        assert (sum(hit(method, i, model) for i in scored), sum(hit(method, i, model) for i in common)) == (
            int(row["success_all"]), int(row["joint_success"]))
    paired_rows = csv_rows(previous / "paired_comparisons.csv")
    for row in paired_rows:
        a, b = row["comparison"].split(" - ")
        indicators = [(hit(a, i, row["model"]), hit(b, i, row["model"])) for i in common]
        gain = sum(x and not y for x, y in indicators)
        loss = sum(y and not x for x, y in indicators)
        n = gain + loss
        p = min(1., 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
        assert (gain, loss, len(common)) == tuple(int(row[k]) for k in ("gain", "loss", "n"))
        assert math.isclose(p, float(row["mcnemar_exact_p"]), rel_tol=1e-12)
        assert math.isclose(100 * (gain - loss) / len(common), float(row["difference_pp"]), abs_tol=1e-12)
    assert len(score_rows) == len(paired_rows) == 20
    return dict(rate_table_cells=len(score_rows), paired_mcnemar_cells=len(paired_rows), n=len(common))


def audit():
    started = time.monotonic()
    run = json.loads((OUT / "run.json").read_text())
    assert digest(SPLIT) == run["split_sha256"]
    subjects = pairs(None)
    dev = {row["identity_id"] for row in subjects}
    # Metadata only. No OOS images or scores are opened.
    oos = {row["identity_id"] for row in csv_rows(SPLIT.with_name("oos.csv"))}
    assert len(oos) == 228 and not dev & oos
    for split in ("dev_train", "dev_test"):
        calibration = csv_rows(SPLIT.parent / "calibration_pairs" / f"{split}.csv")
        assert not (dev | oos) & {r[key] for r in calibration for key in ("identity_a", "identity_b")}
    assets = {name: digest(path) for name, path in CHECKPOINTS.items()}
    assert assets == run["model_hashes"]
    manifest = json.loads((ROOT / "models/checkpoint_manifest.json").read_text())
    auxiliary = {
        "models/insightface/buffalo_l/det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        "models/insightface/buffalo_l/1k3d68.onnx": "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
        "models/insightface/buffalo_sc/det_500m.onnx": manifest["mobilefacenet"]["detector_sha256"],
    }
    for name, source in (("adaface", "net.py"), ("magface", "iresnet.py")):
        auxiliary[f"models/third_party/{name}/{source}"] = manifest[name]["model_source_sha256"]
    for path, expected in auxiliary.items():
        assert digest(ROOT / path) == expected
    thresholds = {}
    for name, expected in run["thresholds"].items():
        rows = csv_rows(ROOT / f"results/calibration/{name}_lfw_v2/pair_scores.csv")
        train = sorted((float(r["cosine_similarity"]) for r in rows if
                        r["split"] == "dev_train" and r["same_identity"].lower() == "false"
                        and r["valid"].lower() == "true"), reverse=True)
        value = math.nextafter(train[len(train) // 100], math.inf)
        assert value == expected, (name, value, expected)
        test = [float(r["cosine_similarity"]) for r in rows if
                r["split"] == "dev_test" and r["same_identity"].lower() == "false"
                and r["valid"].lower() == "true"]
        thresholds[name] = dict(threshold=value, train_fp=sum(s >= value for s in train),
                                train_n=len(train), test_fp=sum(s >= value for s in test), test_n=len(test))
    checksums = (OUT.parent / "analysis_2026_11_14/formal_sha256.txt").read_text().splitlines()
    for line in checksums:
        want, file = line.split(maxsplit=1)
        assert digest(OUT.parent / file) == want, file
    pngs = records = 0
    max_ssim_error = 0.
    manual_ssim_error = None
    mask_pixels = Counter()
    mask_cache = {}
    constraint = LandmarkSuperpixelMask()
    pixel_histogram = Counter()
    measures = {}
    common = {}
    for method in METHODS:
        counts = {name: Counter() for name in MODELS}
        common[method] = []
        for row in subjects:
            ident = row["identity_id"]
            png, artifact, evaluation = paths(method, ident)
            record = json.loads(evaluation.read_text())
            records += 1
            assert record["key"]["reference_sha256"] == digest(ROOT / row["reference_image"])
            assert record["key"]["probe_sha256"] == digest(ROOT / row["probe_image"])
            assert record["key"]["thresholds"] == run["thresholds"]
            assert record["key"]["model_hashes"] == run["model_hashes"]
            if all(record["models"][m]["eligible"] for m in MODELS):
                assert all("adv_cosine" in record["models"][m] for m in MODELS)
                common[method].append(ident)
            for name, score in record["models"].items():
                t = run["thresholds"][name]
                clean, adv = score["clean_cosine"], score.get("adv_cosine")
                eligible = clean is not None and clean >= t
                assert score["eligible"] == eligible
                counts[name]["eligible"] += eligible
                if adv is not None:
                    assert -1 <= adv <= 1 and -1 <= clean <= 1
                    hit = eligible and adv < t
                    assert score["success"] == hit
                    counts[name]["scoreable"] += 1
                    counts[name]["conditional_denominator"] += eligible
                    counts[name]["success"] += hit
            if record.get("status") == "skipped":
                assert not png.exists()
                continue
            pngs += 1
            assert record["key"]["image_sha256"] == digest(png)
            assert record["key"]["artifact_sha256"] == digest(artifact)
            metadata = json.loads(artifact.read_text())
            assert metadata["output_png_sha256"] == record["key"]["image_sha256"]
            assert 0 <= metadata["tensor_linf"] <= .04 + 1e-6
            b, x = load_bgr(ROOT / row["probe_image"]), load_bgr(png)
            linf = int(np.abs(b.astype(np.int16) - x.astype(np.int16)).max())
            pixel_histogram[linf] += 1
            assert linf / 255 == record["quality"]["serialized_linf"]
            assert linf / 255 <= .04 + 1 / 255
            if "+Mask" in method:
                if ident not in mask_cache:
                    mask_cache[ident] = constraint.build(b)[0].astype(bool)
                outside = int(np.any(b != x, axis=2)[~mask_cache[ident]].sum())
                assert outside == 0
                mask_pixels[method] += int(mask_cache[ident].sum())
            ssim = structural_similarity(b, x, channel_axis=2, data_range=255)
            if manual_ssim_error is None:
                u, v = b.astype(np.float64), x.astype(np.float64)

                def avg(values):
                    return cv2.boxFilter(values, -1, (7, 7))

                mu, mv = avg(u), avg(v)
                vu, vv = (avg(u*u)-mu*mu)*49/48, (avg(v*v)-mv*mv)*49/48
                cov = (avg(u*v)-mu*mv)*49/48
                c1, c2 = (.01*255)**2, (.03*255)**2
                ssim_map = ((2*mu*mv+c1)*(2*cov+c2))/((mu*mu+mv*mv+c1)*(vu+vv+c2))
                manual_ssim_error = float(abs(ssim - ssim_map[3:-3, 3:-3].mean()))
                assert manual_ssim_error < 1e-12
            max_ssim_error = max(max_ssim_error, abs(ssim - record["quality"]["ssim"]))
        measures[method] = counts
    assert pngs == 372 and records == 400 and all(ids == common[METHODS[0]] for ids in common.values())
    assert max_ssim_error < 1e-5
    for vector, expected in (([2., 0.], 1.), ([0., 3.], 0.), ([-2., 0.], -1.), ([1., 1.], 1 / math.sqrt(2))):
        a, b = np.array([1., 0.]), np.array(vector)
        assert math.isclose(cosine_similarity(a, b), expected, abs_tol=1e-15)
        assert math.isclose(cosine(a, b), expected, abs_tol=1e-15)
    try:
        cosine_similarity(np.zeros(2), np.ones(2))
    except ValueError:
        pass
    else:
        raise AssertionError("zero-vector cosine unexpectedly accepted")
    diagnostic = stationarity(subjects[0])
    cost = resource.getrusage(resource.RUSAGE_SELF)
    write_json(TARGET / "red_test.json", dict(environment=environment(), checksummed=len(checksums),
               pngs=pngs, records=records, png_linf_uint8=pixel_histogram, max_ssim_error=max_ssim_error,
               thresholds=thresholds, score_counts=measures, common=len(common[METHODS[0]]),
               manual_ssim_error=manual_ssim_error, rebuilt_masks=len(mask_cache),
               masked_area_pixels=mask_pixels, recognizer_hashes=assets, auxiliary_hashes=auxiliary,
               stationarity=diagnostic, wall_seconds=time.monotonic() - started,
               user_cpu_seconds=cost.ru_utime, system_cpu_seconds=cost.ru_stime, max_rss_native=cost.ru_maxrss))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if args.tables_only:
        started = time.monotonic()
        data = crosscheck_historical_tables()
        data["wall_seconds"] = time.monotonic() - started
        write_json(TARGET / "historical_table_crosscheck.json", data)
    else:
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        audit()
