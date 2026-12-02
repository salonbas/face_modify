"""Measure geometry of seeded, whole-superpixel no-gradient control masks."""
import hashlib
import resource
import time

import numpy as np

from audit_dev100_followup import TARGET, csv_rows, digest
from formal_five_model import ROOT, environment, load_bgr, pairs, paths, write_json
from stored_png_robustness import table
from advface.constraints import LandmarkSuperpixelMask

ROOT_SEED = 20261202


def nearest_area(labels, target, seed):
    """Exact subset sum by prefix reachability. Seed controls tie order."""
    values, counts = np.unique(labels, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    reach = [1]
    for idx in order:
        prior = reach[-1]
        reach.append(prior | (prior << int(counts[idx])))
    for error in range(labels.size + 1):
        feasible = [n for n in sorted({target - error, target + error})
                    if 0 <= n <= labels.size and (reach[-1] >> n) & 1]
        if feasible:
            remaining = int(rng.choice(feasible))
            break
    chosen = []
    for offset in range(len(order), 0, -1):
        idx = order[offset - 1]
        area = int(counts[idx])
        if remaining >= area and (reach[offset - 1] >> (remaining - area)) & 1:
            chosen.append(int(values[idx]))
            remaining -= area
    assert remaining == 0
    return np.isin(labels, chosen), sorted(chosen)


def pilot():
    started = time.monotonic()
    manifest = ROOT / "data/datasets/lfw/evaluation_splits/attack_dev.csv"
    fixed = csv_rows(manifest)
    development = {r["identity_id"]: r for r in pairs(None)}
    constraint = LandmarkSuperpixelMask()
    rows = []
    assert len(fixed) == len({p["identity_id"] for p in fixed}) == 20
    for p in fixed:
        ident = p["identity_id"]
        assert all(p[k] == development[ident][k] for k in ("reference_image", "probe_image"))
        pgd = paths("PGD+Mask", ident)[0]
        mi = paths("MI-FGSM+Mask", ident)[0]
        assert pgd.is_file() == mi.is_file()
        if not pgd.is_file():
            rows.append(dict(identity=ident, draw=None, seed=None, image_pixels=None, landmark_pixels=None,
                             control_pixels=None, error_pixels=None, overlap_pixels=None, labels=None,
                             pgd_changed=None, mi_changed=None, control_changed=None, build_seconds=None,
                             draw_seconds=None, status="formal_clean_skip"))
            continue
        b = load_bgr(ROOT / p["probe_image"])
        build_started = time.monotonic()
        mask = constraint.build(b)[0].astype(bool)
        labels = constraint.segmentation(b)
        build_seconds = time.monotonic() - build_started
        area = int(mask.sum())
        changed = [np.any(load_bgr(f) != b, axis=2) for f in (pgd, mi)]
        assert all(not np.any(c & ~mask) for c in changed)
        for draw in range(3):
            seed = int.from_bytes(hashlib.sha256(f"{ROOT_SEED}:{ident}:{draw}".encode()).digest()[:8], "big")
            draw_started = time.monotonic()
            control, selected = nearest_area(labels, area, seed)
            control_area = int(control.sum())
            rows.append(dict(identity=ident, draw=draw, seed=seed, image_pixels=labels.size,
                             landmark_pixels=area, control_pixels=control_area, error_pixels=control_area-area,
                             overlap_pixels=int((control & mask).sum()), labels=" ".join(map(str, selected)),
                             pgd_changed=int(changed[0].sum()), mi_changed=int(changed[1].sum()),
                             control_changed=None, build_seconds=build_seconds, draw_seconds=time.monotonic()-draw_started,
                             status="geometry_only"))
    table(TARGET / "dev20_slic_control.csv", rows)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write_json(TARGET / "dev20_slic_cost.json", dict(environment=environment(), manifest_sha256=digest(manifest),
               root_seed=ROOT_SEED, wall_seconds=time.monotonic()-started, user_cpu_seconds=usage.ru_utime,
               system_cpu_seconds=usage.ru_stime, max_rss_native=usage.ru_maxrss, generated_attacks=0))


if __name__ == "__main__":
    pilot()
