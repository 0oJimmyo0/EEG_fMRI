"""A3-3A Gate 3 Standalone Zero-Import Independent Verifier.

Uses ONLY Python stdlib, NumPy, and SciPy. Zero production imports.
Independently reconstructs ALL 1,200 saved prediction .npz files (NLL, acc,
macro-F1, 10-bin ECE), ALL paired data-seed contrasts (df=9, unadjusted &
Bonferroni M=6), and deliberate tamper rejection.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO_PATH = os.path.join(HERE, "A3_3A_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(HERE, "receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_3a")


def metrics_np(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(n_cls):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        d = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0.0 else 0.0)
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)), "ece": ece}


def paired_ci(vals: list[float], m_bonf: int = 1) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    tc = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=n - 1))
    return {"mean": m, "ci_lo": m - tc * se, "ci_hi": m + tc * se}


def main() -> None:
    t0 = time.time()
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        proto = json.load(fp)
    with open(os.path.join(RECEIPTS, "A3_3A_GATE2_RESULTS_RECEIPT.json"), "r", encoding="utf-8") as fp:
        res_rec = json.load(fp)

    seeds = proto["data_and_manifests"]["seeds"]
    mappings = proto["data_and_manifests"]["mappings"]
    budgets = ("B1026", "B4095", "B8190")
    tasks = ("Task_A", "Task_B")
    methods = ("VANILLA", "SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN")
    init_seeds = proto["data_and_manifests"]["init_seeds"]

    n_files = 0
    max_metric_err = 0.0
    tamper_detected = False
    grp: dict[tuple, list[dict[str, float]]] = defaultdict(list)

    for s in seeds:
        rdir = os.path.join(STAGE, "runs", f"seed{s}")
        for m in mappings:
            mf = np.load(os.path.join(MAN_DIR, f"perm_no_self_seed{s}_{m}.npz"))
            for b in budgets:
                for tname in tasks:
                    tm = np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]] if tname == "Task_A" else [[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64)
                    y_exp = tm[mf["eb1"], mf["eb2"]]
                    for meth in methods:
                        for iseed in init_seeds:
                            z = np.load(os.path.join(rdir, f"{m}_{b}_{tname}_{meth}_init{iseed}.npz"))
                            assert np.array_equal(z["y_ev"], y_exp)
                            rec = metrics_np(z["logits_ev"], y_exp, 3)
                            err = max(
                                abs(rec["nll"] - float(z["nll"])),
                                abs(rec["acc"] - float(z["acc"])),
                                abs(rec["macro_f1"] - float(z["macro_f1"])),
                                abs(rec["ece"] - float(z["ece"])),
                            )
                            max_metric_err = max(max_metric_err, err)
                            grp[(s, m, b, tname, meth)].append(rec)
                            n_files += 1
                            if n_files == 1:
                                lg_bad = z["logits_ev"].copy()
                                lg_bad[0, int(y_exp[0])] -= 5.0
                                tamper_detected = bool(abs(metrics_np(lg_bad, y_exp, 3)["nll"] - float(z["nll"])) > 1e-4)

    def mm(s, m, b, t, meth):
        return float(np.mean([x["nll"] for x in grp[(s, m, b, t, meth)]]))

    max_ci_err = 0.0
    for b in budgets:
        for meth in ("SYNIB_RAND_GAUSS", "SYNIB_RAND_U", "CTRL_MASK_CE", "CTRL_CONF_PEN"):
            gA, gB, D = [], [], []
            for s in seeds:
                ga = float(np.mean([mm(s, m, b, "Task_A", "VANILLA") - mm(s, m, b, "Task_A", meth) for m in mappings]))
                gb = float(np.mean([mm(s, m, b, "Task_B", "VANILLA") - mm(s, m, b, "Task_B", meth) for m in mappings]))
                gA.append(ga); gB.append(gb); D.append(gb - ga)
            ref = res_rec["contrasts"][b][meth]
            for key, got in (
                ("G_A_ci95", paired_ci(gA, 1)),
                ("G_B_ci95", paired_ci(gB, 1)),
                ("D_syn_ci95", paired_ci(D, 1)),
                ("D_syn_bonf6", paired_ci(D, 6)),
                ("G_B_bonf6", paired_ci(gB, 6)),
            ):
                for st in ("mean", "ci_lo", "ci_hi"):
                    max_ci_err = max(max_ci_err, abs(got[st] - ref[key][st]))

    checks = {
        "all_1200_npz_reconstructed_exact": bool(n_files == 1200 and max_metric_err <= 1e-12),
        "all_contrasts_and_bonferroni_cis_exact": bool(max_ci_err <= 1e-12),
        "deliberate_tamper_rejected": tamper_detected,
    }
    receipt = {
        "schema_version": "paper_a_a3_3a_gate3_verifier_v1",
        "status": "A3_3A_INDEPENDENT_VERIFICATION_VERIFIED" if all(checks.values()) else "A3_3A_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": all(checks.values()),
        "n_passed": sum(1 for v in checks.values() if v),
        "n_checks": len(checks),
        "checks": checks,
        "n_npz_files": n_files,
        "max_metric_err": max_metric_err,
        "max_ci_err": max_ci_err,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3_3A_GATE3_INDEPENDENT_VERIFICATION_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
