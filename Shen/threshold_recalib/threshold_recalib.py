"""用 LFW 全部非評估身分重新校正 buffalo_l 門檻，並把新門檻套到 test 結果重算 ASR。

不重跑攻擊、不重抽 embedding：只讀 ds_prep/embeddings.npz 與 results/mapper_dfanet/test/*/results.csv。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PREP = ROOT / "kaggle/ds_prep"
TEST = ROOT.parent / "results/mapper_dfanet/test"
OUT = ROOT.parent / "results/mapper_dfanet/threshold_recalib"
YEAH_TAU = 0.140713
RNG = np.random.default_rng(20261202)
FARS = [1e-2, 1e-3, 1e-4]


def eval_identities():
    # dev／test／reserve 共 328 人全部排除，校正資料跟評估身分不重疊
    ids = set()
    for name in ["attack_dev.csv", "attack_test.csv", "attack_reserve.csv"]:
        with open(PREP / "splits" / name) as f:
            ids |= {r["identity_id"] for r in csv.DictReader(f)}
    return ids


def load_embeddings(excluded):
    d = np.load(PREP / "embeddings.npz")
    keys = [k for k in d.files if k.startswith("arcface/")]
    names, X = [], []
    for k in keys:
        img = k.split("/", 1)[1]
        ident = img.rsplit("_", 1)[0]
        if ident in excluded:
            continue
        names.append(ident)
        X.append(d[k])
    X = np.asarray(X, dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    _, lab = np.unique(names, return_inverse=True)
    return X, lab


def all_pairs(X, lab, keep_top):
    """所有 i<j 配對：同一人分數全收；不同人只留最高 keep_top 個（FAR 門檻只看尾端）＋均勻抽樣做分佈。"""
    gen, top, sample = [], np.empty(0, np.float32), []
    n_imp = 0
    for s in range(0, len(X), 1024):
        S = X[s:s + 1024] @ X.T
        rows = np.arange(s, min(s + 1024, len(X)))
        upper = np.arange(len(X))[None, :] > rows[:, None]
        same = lab[rows][:, None] == lab[None, :]
        gen.append(S[upper & same])
        imp = S[upper & ~same]
        n_imp += imp.size
        sample.append(RNG.choice(imp, size=min(imp.size, 20000), replace=False))
        top = np.concatenate([top, imp])
        if top.size > keep_top:
            top = np.partition(top, -keep_top)[-keep_top:]
    return np.concatenate(gen), np.sort(top)[::-1], n_imp, np.concatenate(sample)


def far_threshold(desc_top, n_imp, far):
    # 跟 Yeah 的 select_far_threshold 同一個定義：第 floor(far*N)+1 高的分數往上一個 ulp
    k = int(np.floor(far * n_imp))
    return float(np.nextafter(desc_top[k], np.inf)), k


def yeah_style_spread(imp_sample, n=1093, reps=2000):
    # 只用 1,093 對不同人時，FAR 1e-2 門檻本身的抽樣變異
    k = int(np.floor(0.01 * n))
    ts = [np.sort(RNG.choice(imp_sample, n, replace=False))[::-1][k] for _ in range(reps)]
    return np.percentile(ts, [2.5, 50, 97.5]).tolist()


def identity_bootstrap(X, lab, far, reps=30):
    # 以身分為單位重抽（同一人的照片互相相關，不能把配對當獨立）；抽一半身分重算
    uniq = np.unique(lab)
    out = []
    for _ in range(reps):
        pick = RNG.choice(uniq, len(uniq) // 2, replace=False)
        m = np.isin(lab, pick)
        _, top, n_imp, _ = all_pairs(X[m], lab[m], keep_top=int(far * 1.5 * (m.sum() ** 2) / 2) + 10)
        out.append(far_threshold(top, n_imp, far)[0])
    return np.percentile(out, [2.5, 50, 97.5]).tolist()


def best_accuracy(gen, imp_sample):
    # RobFR 的做法：同一人／不同人等量時準確率最高的門檻
    s = np.concatenate([gen, imp_sample])
    y = np.r_[np.ones(len(gen)), np.zeros(len(imp_sample))]
    order = np.argsort(-s)
    s, y = s[order], y[order]
    tp = np.cumsum(y) / len(gen)
    tn = 1 - np.cumsum(1 - y) / len(imp_sample)
    acc = (tp + tn) / 2
    i = int(np.argmax(acc))
    return float(s[i]), float(acc[i])


def asr_table(taus):
    rows = []
    for d in sorted(TEST.iterdir()):
        f = d / "results.csv"
        if not f.exists():
            continue
        with open(f) as fh:
            R = [r for r in csv.DictReader(fh) if r["valid"] == "True"]
        task = R[0]["task"]
        if task == "dodge":
            clean = np.array([float(r["arcface_clean_cosine"]) for r in R])
            adv = np.array([float(r["arcface_adv_cosine"]) for r in R])
        else:
            clean = np.array([float(r["arcface_clean_target_cosine"]) for r in R])
            adv = np.array([float(r["arcface_adv_target_cosine"]) for r in R])
        row = {"run": d.name, "task": task, "n": len(R)}
        for name, t in taus.items():
            if task == "dodge":
                den = clean >= t
                row[name] = (float(np.mean(adv[den] < t)), int(den.sum()))
            else:
                den = clean < t
                row[name] = (float(np.mean(adv[den] >= t)), int(den.sum()))
        rows.append(row)
    return rows


def main():
    excluded = eval_identities()
    X, lab = load_embeddings(excluded)
    print(f"校正用：{len(X)} 張、{len(np.unique(lab))} 人（排除 {len(excluded)} 個評估身分）", flush=True)
    gen, top, n_imp, imp_sample = all_pairs(X, lab, keep_top=int(1.2e-2 * len(X) ** 2 / 2))
    print(f"同一人配對 {gen.size:,}，不同人配對 {n_imp:,}", flush=True)

    res = {"n_images": len(X), "n_identities": int(len(np.unique(lab))),
           "n_genuine": int(gen.size), "n_impostor": int(n_imp), "far": {}}
    for far in FARS:
        t, k = far_threshold(top, n_imp, far)
        res["far"][str(far)] = {"threshold": t, "false_accepts_allowed": k,
                                "tpr": float(np.mean(gen >= t))}
    res["yeah_1093_far1e-2_spread_p2.5_50_97.5"] = yeah_style_spread(imp_sample)
    for far in [1e-2, 1e-3]:
        res["far"][str(far)]["identity_halfsplit_p2.5_50_97.5"] = identity_bootstrap(X, lab, far)
        print("bootstrap done", far, flush=True)
    res["best_accuracy"] = dict(zip(["threshold", "acc"], best_accuracy(gen, imp_sample)))
    res["yeah_tau_far_on_full_pool"] = float(np.sum(top >= YEAH_TAU) / n_imp)

    taus = {"yeah_1e-2": YEAH_TAU,
            "full_1e-2": res["far"]["0.01"]["threshold"],
            "full_1e-3": res["far"]["0.001"]["threshold"],
            "full_1e-4": res["far"]["0.0001"]["threshold"],
            "best_acc": res["best_accuracy"]["threshold"]}
    res["taus"] = taus
    res["asr"] = asr_table(taus)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
