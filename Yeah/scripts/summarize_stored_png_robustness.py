"""Aggregate frozen transformations with paired, identity-level comparisons."""
import json
from collections import defaultdict

import numpy as np

from audit_dev100_followup import TARGET, csv_rows
from formal_five_model import OUT, MODELS, paths
from stored_png_robustness import CONDITIONS, table


def mean(values):
    return float(np.mean(values)) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def accepts(row, threshold):
    return row["clean"] is not None and row["clean"] >= threshold


def success(row, threshold):
    return accepts(row, threshold) and row["attack"] is not None and row["attack"] < threshold


def aggregate():
    formal = json.loads((OUT / "run.json").read_text())
    thresholds = formal["thresholds"]
    results, clean_results, replay, quality = [], [], [], []
    for name in MODELS:
        t = thresholds[name]
        groups = defaultdict(list)
        rows = json.loads((TARGET / f"{name}.json").read_text())
        assert len(rows) == 1600
        originals = {(r["method"], r["identity"]): r for r in rows if r["condition"] == "original"}
        max_error, availability_changes, decisions, compared, reused = 0., 0, 0, 0, 0
        for row in rows:
            groups[row["condition"], row["method"]].append(row)
            if row["condition"] != "original":
                continue
            if row.get("source") == "formal":
                reused += 1
                continue
            saved = json.loads(paths(row["method"], row["identity"])[2].read_text())["models"][name]
            for field, original in (("clean", "clean_cosine"), ("attack", "adv_cosine")):
                a, b = row[field], saved.get(original)
                availability_changes += (a is None) != (b is None)
                if a is not None and b is not None:
                    max_error = max(max_error, abs(a - b))
                    compared += 1
            decisions += success(row, t) != saved.get("success", False)
        replay.append(dict(model=name, original_records_reused=reused, score_comparisons=compared, max_abs_score_difference=max_error,
                           availability_mismatches=availability_changes, success_changes=decisions))
        for (condition, method), group in groups.items():
            assert len(group) == 100
            pngs = [r for r in group if r["present"]]
            assert len(pngs) == 93
            evaluated = [r for r in pngs if r["clean"] is not None and r["attack"] is not None]
            old = [originals[method, r["identity"]] for r in group]
            if method == "PGD":
                clean_results.append(dict(model=name, condition=condition, n=len(group),
                                          eligible=sum(accepts(r, t) for r in group),
                                          clean_tar=ratio(sum(accepts(r, t) for r in group), len(group)),
                                          valid=sum(r["clean"] is not None for r in group),
                                          mean_cosine=mean([r["clean"] for r in group if r["clean"] is not None]),
                                          a_failed=sum(r["a_error"] is not None for r in group),
                                          b_failed=sum(r["b_error"] is not None for r in group),
                                          original_accept_lost=sum(accepts(p, t) and not accepts(r, t) for p, r in zip(old, group)),
                                          original_reject_gained=sum(not accepts(p, t) and accepts(r, t) for p, r in zip(old, group))))
            matched = [(originals[method, r["identity"]], r) for r in evaluated
                       if accepts(r, t) and accepts(originals[method, r["identity"]], t)
                       and originals[method, r["identity"]]["attack"] is not None]
            delta = np.array([int(success(r, t)) - int(success(p, t)) for p, r in matched])
            if delta.size:
                rng = np.random.default_rng(20261202)
                resampled = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
                lo, hi = np.quantile(resampled, [.025, .975])
            else:
                lo = hi = None
            hits = sum(success(r, t) for r in evaluated)
            conditional_n = sum(accepts(r, t) for r in evaluated)
            x_failed = sum(r["x_error"] is not None for r in pngs)
            results.append(dict(model=name, method=method, condition=condition, png_n=len(pngs),
                                evaluable=len(evaluated), conditional_n=conditional_n,
                                hits=hits, asr=ratio(hits, len(evaluated)),
                                conditional_asr=ratio(hits, conditional_n),
                                x_failed=x_failed, x_fail_rate=ratio(x_failed, len(pngs)),
                                clean_pair_failed=sum(r["clean"] is None for r in pngs),
                                clean_mean=mean([r["clean"] for r in evaluated]),
                                attack_mean=mean([r["attack"] for r in evaluated]),
                                drop_mean=mean([r["clean"] - r["attack"] for r in evaluated]),
                                matched_n=len(delta), matched_gained=int((delta == 1).sum()),
                                matched_lost=int((delta == -1).sum()),
                                matched_delta=mean(delta.tolist()), ci_low=lo, ci_high=hi,
                                matched_clean_shift=mean([r["clean"] - p["clean"] for p, r in matched]),
                                matched_attack_shift=mean([r["attack"] - p["attack"] for p, r in matched]),
                                matched_drop_shift=mean([(r["clean"] - r["attack"]) -
                                                         (p["clean"] - p["attack"]) for p, r in matched])))
    groups = defaultdict(list)
    for row in csv_rows(TARGET / "quality.csv"):
        groups[row["condition"], row["method"]].append(row)
    for (condition, method), rows in groups.items():
        quality.append(dict(condition=condition, method=method, n=len(rows),
                            **{key: mean([float(r[key]) for r in rows]) for key in ("ssim", "lpips", "dists")}))
    table(TARGET / "robustness_summary.csv", results)
    table(TARGET / "clean_summary.csv", clean_results)
    table(TARGET / "replay_summary.csv", replay)
    table(TARGET / "quality_summary.csv", quality)


if __name__ == "__main__":
    aggregate()
