"""A3-2 Gate 4 Standalone Zero-Import Independent Verifier.

Uses ONLY Python stdlib, NumPy, and SciPy. Zero production imports.
Independently verifies:
  1. Disjointness, exact uniform 3x3 cell counts, uniqueness, and strict nesting
     across all 10 manifests (5 seeds x 2 mappings).
  2. Identical pair IDs and balanced (1/3, 1/3, 1/3) prevalence across Task A/B.
  3. Exact metric reconstruction (NLL, accuracy, macro-F1) from ALL 660 saved
     prediction `.npz` files (max_diff <= 1e-12).
  4. Exact reconstruction of primary & secondary paired t-based 95% CIs (df=4)
     in A3_2_GATE3_RESULTS_RECEIPT.json (max_diff <= 1e-12).
  5. Deliberate tamper rejection control (mutating 1 logit detected).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO_PATH = os.path.join(HERE, "A3_2_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(HERE, "receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
COMM_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_2")


def metrics_from_logits(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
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
    return {"nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s))}


def paired_ci(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = a.size
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    tc = float(student_t.ppf(0.975, df=n - 1))
    return {"mean": m, "ci_lo": m - tc * se, "ci_hi": m + tc * se}


def main() -> None:
    t0 = time.time()
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        proto = json.load(fp)
    with open(os.path.join(RECEIPTS, "A3_2_GATE3_RESULTS_RECEIPT.json"), "r", encoding="utf-8") as fp:
        res_rec = json.load(fp)

    seeds = proto["data_source"]["paired_data_seeds"]
    mappings = list(proto["mappings"].keys())
    budgets = ("B1026", "B4095", "B8190")
    tasks = ("Task_A", "Task_B")
    init_seeds = proto["training_recipe"]["init_seeds"]

    # 1. Verify all 10 manifests
    manifest_ok = True
    prevalence_ok = True
    n_manifests = 0
    for s in seeds:
        feat = np.load(os.path.join(COMM_DIR, f"seed{s}", "resnet18_imagenet1k_v1_pooled_features.npz"))
        tr_fn, te_fn = feat["train_filenames"], feat["test_filenames"]
        for m in mappings:
            z = np.load(os.path.join(STAGE, "manifests", f"seed{s}_{m}.npz"))
            n_manifests += 1
            fit_i, val_i, ev_i = z["fit_imgs"], z["val_imgs"], z["eval_imgs"]
            if len(set(fit_i) & set(val_i)) != 0:
                manifest_ok = False
            if len(set(tr_fn[fit_i]) & set(te_fn[ev_i])) != 0 or len(set(tr_fn[val_i]) & set(te_fn[ev_i])) != 0:
                manifest_ok = False
            # Strict nesting
            s1, s2, s3 = set(z["idx_B1026"].tolist()), set(z["idx_B4095"].tolist()), set(z["idx_B8190"].tolist())
            if not (s1.issubset(s2) and s2.issubset(s3)):
                manifest_ok = False
            # Exact cell counts on eval (200/cell) & unique pairs
            eb1, eb2 = z["eb1"], z["eb2"]
            for b1 in range(3):
                for b2 in range(3):
                    if int(np.sum((eb1 == b1) & (eb2 == b2))) != 200:
                        manifest_ok = False
            if len(set(zip(z["e1"].tolist(), z["e2"].tolist()))) != len(z["e1"]):
                manifest_ok = False
            # Prevalence check for A and B
            for tname in tasks:
                tm = np.asarray(proto["tasks"][tname], dtype=np.int64)
                y = tm[eb1, eb2]
                if not np.all(np.bincount(y, minlength=3) == 600):
                    prevalence_ok = False

    # 2. Reconstruct all 660 prediction .npz files
    n_files = 0
    max_metric_err = 0.0
    grp: dict[tuple, list[dict[str, float]]] = defaultdict(list)
    tamper_detected = False
    for s in seeds:
        run_dir = os.path.join(STAGE, "runs", f"seed{s}")
        for m in mappings:
            mf = np.load(os.path.join(STAGE, "manifests", f"seed{s}_{m}.npz"))
            for b in budgets:
                for tname in tasks:
                    tm = np.asarray(proto["tasks"][tname], dtype=np.int64)
                    y_exp = tm[mf["eb1"], mf["eb2"]]
                    # LIN_ADD
                    zp = os.path.join(run_dir, f"{m}_{b}_{tname}_LIN_ADD.npz")
                    z = np.load(zp)
                    assert np.array_equal(z["y_ev"], y_exp)
                    rec = metrics_from_logits(z["logits_ev"], y_exp, 3)
                    err = max(abs(rec["nll"] - float(z["nll"])), abs(rec["acc"] - float(z["acc"])), abs(rec["macro_f1"] - float(z["macro_f1"])))
                    max_metric_err = max(max_metric_err, err)
                    grp[(s, m, b, tname, "LIN_ADD")].append(rec)
                    n_files += 1
                    # Tamper control on very first file: shift true-class logit by -5.0
                    if n_files == 1:
                        lg_bad = z["logits_ev"].copy()
                        lg_bad[0, int(y_exp[0])] -= 5.0
                        rec_bad = metrics_from_logits(lg_bad, y_exp, 3)
                        tamper_detected = bool(abs(rec_bad["nll"] - float(z["nll"])) > 1e-4)
                    # Neural models
                    for arch in ("U1", "U2", "NL_ADD", "CONCAT", "MIF"):
                        for iseed in init_seeds:
                            zp = os.path.join(run_dir, f"{m}_{b}_{tname}_{arch}_init{iseed}.npz")
                            z = np.load(zp)
                            assert np.array_equal(z["y_ev"], y_exp)
                            rec = metrics_from_logits(z["logits_ev"], y_exp, 3)
                            err = max(abs(rec["nll"] - float(z["nll"])), abs(rec["acc"] - float(z["acc"])), abs(rec["macro_f1"] - float(z["macro_f1"])))
                            max_metric_err = max(max_metric_err, err)
                            grp[(s, m, b, tname, arch)].append(rec)
                            n_files += 1

    # 3. Reconstruct primary & secondary contrasts
    def mm(s, m, b, t, a, k="nll"):
        return float(np.mean([x[k] for x in grp[(s, m, b, t, a)]]))

    def cser(b, fusion, mf=None):
        ms = [mf] if mf else mappings
        uA, uB, D = [], [], []
        for s in seeds:
            ua = float(np.mean([mm(s, m, b, "Task_A", "NL_ADD") - mm(s, m, b, "Task_A", fusion) for m in ms]))
            ub = float(np.mean([mm(s, m, b, "Task_B", "NL_ADD") - mm(s, m, b, "Task_B", fusion) for m in ms]))
            uA.append(ua); uB.append(ub); D.append(ub - ua)
        return {"U_A": paired_ci(uA), "U_B": paired_ci(uB), "D_B_minus_A": paired_ci(D)}

    max_ci_err = 0.0
    for cname, b, fus, mf in (
        ("primary_B8190_MIF", "B8190", "MIF", None),
        ("secondary_B8190_CONCAT", "B8190", "CONCAT", None),
        ("B8190_MIF_M0_contig", "B8190", "MIF", "M0_contig"),
        ("B8190_MIF_M1_strided", "B8190", "MIF", "M1_strided"),
        ("B4095_MIF", "B4095", "MIF", None),
        ("B1026_MIF", "B1026", "MIF", None),
    ):
        got = cser(b, fus, mf)
        ref = res_rec["contrasts"][cname]
        for key in ("U_A", "U_B", "D_B_minus_A"):
            for stat in ("mean", "ci_lo", "ci_hi"):
                max_ci_err = max(max_ci_err, abs(got[key][stat] - ref[key][stat]))

    checks = {
        "all_10_manifests_disjoint_nested_balanced": bool(manifest_ok and n_manifests == 10),
        "identical_balanced_prevalence_A_and_B": prevalence_ok,
        "all_660_npz_reconstructed_exact": bool(n_files == 660 and max_metric_err <= 1e-12),
        "all_contrasts_and_cis_reconstructed_exact": bool(max_ci_err <= 1e-12),
        "deliberate_tamper_rejected": tamper_detected,
    }
    receipt = {
        "schema_version": "paper_a_a3_2_gate4_verifier_v1",
        "status": "A3_2_INDEPENDENT_VERIFICATION_VERIFIED" if all(checks.values()) else "A3_2_INDEPENDENT_VERIFICATION_FAILED",
        "all_checks_passed": all(checks.values()),
        "n_passed": sum(1 for v in checks.values() if v),
        "n_checks": len(checks),
        "checks": checks,
        "n_manifests": n_manifests,
        "n_npz_files": n_files,
        "max_metric_err": max_metric_err,
        "max_ci_err": max_ci_err,
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(RECEIPTS, "A3_2_GATE4_INDEPENDENT_VERIFICATION_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps(receipt, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
