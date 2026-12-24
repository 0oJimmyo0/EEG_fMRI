#!/usr/bin/env python3
"""ICME-R13D Task 5: Independent verification & synthetic planted fixtures."""
from __future__ import annotations

import json
import pathlib
import re
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import r13d_task1_and_task2 as t12  # noqa: E402
import r13d_task3_and_task4 as t34  # noqa: E402


def main() -> None:
    checks: list[dict] = []
    def rec(name: str, ok: bool, detail=None) -> None:
        checks.append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            print(f"FAIL: {name} {detail}")

    rng = np.random.default_rng(20261223)
    # 1. Synthetic planted fixtures: pure offset, pure variance, pure covariance
    y = rng.normal(loc=2.0, scale=1.5, size=(100, 64))
    V = np.var(y, axis=0, ddof=0)
    # 1a. Pure offset (constant shift)
    p_off = np.full_like(y, 5.0)
    m_off = t12.score_metrics(p_off, y, V, np.full(64, 5.0), np.zeros(64))
    rec("planted_pure_offset", m_off[t12.MI["var_e"]] <= 1e-12 and m_off[t12.MI["cov_a"]] <= 1e-12 and m_off[t12.MI["mean_e"]] > 1.0)
    # 1b. Pure variance (zero-mean uncorrelated noise)
    p_var = rng.normal(size=y.shape)
    p_var -= p_var.mean(axis=0, keepdims=True)
    m_var = t12.score_metrics(p_var, y - y.mean(axis=0, keepdims=True), V, np.zeros(64), np.zeros(64))
    rec("planted_pure_variance", m_var[t12.MI["mean_e"]] <= 1e-12 and m_var[t12.MI["var_e"]] > 0.1)
    # 1c. Pure covariance (exact scaled copy)
    y_c = y - y.mean(axis=0, keepdims=True)
    p_cov = 0.5 * y_c
    m_cov = t12.score_metrics(p_cov, y_c, V, np.zeros(64), np.zeros(64))
    rec("planted_pure_covariance", m_cov[t12.MI["mean_e"]] <= 1e-12 and abs(m_cov[t12.MI["cov_a"]] - 1.0) <= 1e-12 and abs(m_cov[t12.MI["var_e"]] - 0.25) <= 1e-12)

    # 2. Exact linear prediction-mean identity vs sklearn Ridge
    X_tr = rng.normal(size=(80, 50))
    Y_tr = rng.normal(loc=3.0, size=(80, 64))
    X_ev = rng.normal(loc=1.2, size=(40, 50))
    sc = StandardScaler().fit(X_tr)
    sk = Ridge(alpha=50.0, fit_intercept=True, solver="svd").fit(sc.transform(X_tr), Y_tr)
    P_ev = sk.predict(sc.transform(X_ev))
    rhs = Y_tr.mean(axis=0) + sc.transform(X_ev).mean(axis=0) @ sk.coef_.T
    id_diff = float(np.max(np.abs(P_ev.mean(axis=0) - rhs)))
    rec("linear_mean_identity_vs_sklearn", id_diff <= 1e-12, {"max_abs_diff": id_diff})

    # 3. Verify Task 1&2 output anchors, closures, and identities
    r12 = json.loads((HERE / "results/r13d_tasks1_2_mean_and_centering.json").read_text())
    rec("task1_all_4_anchors_match", all(v["pass"] for v in r12["anchor_checks"].values()), r12["anchor_checks"])
    max_cl = max(
        max(sv["D_closure_abs"], sv["D_pred_mean_energy_decomp"]["closure_abs"] if vn != "eval_centered_scoring" else 0.0)
        for ds in r12["results"].values() for b in ds.values() for vn, sv in b.items()
    )
    max_id = max(
        sv["max_linear_mean_ident_rel"]
        for ds in r12["results"].values() for b in ds.values() for sv in b.values()
    )
    rec("task1_2_closures_and_identities", max_cl <= 1e-12 and max_id <= 1e-12, {"max_closure": max_cl, "max_ident_rel": max_id})

    # 4. Verify Task 3 rankings & Task 4 regret non-negativity + diagonal zero
    r3 = json.loads((HERE / "results/r13d_task3_ranking_reliability.json").read_text())
    r4 = json.loads((HERE / "results/r13d_task4_full_allocation_regret.json").read_text())
    rec("task3_all_datasets_present", set(r3["datasets"].keys()) == {"ds003768_B270", "ds003768_B180", "ds002725_B360", "ds002725_B180"})
    reg_ok = all(
        v["mean_regret"] >= -1e-15
        for d in r4["datasets"].values()
        for r in d["by_representation"].values()
        for v in r["cross_protocol_regret"].values()
    )
    diag_ok = all(
        abs(r["cross_protocol_regret"][f"pick_{a}_eval_{a}"]["mean_regret"]) <= 1e-15
        for d in r4["datasets"].values()
        for r in d["by_representation"].values()
        for a in ("A", "H", "C", "R100")
    )
    rec("task4_regret_nonneg_and_diag_zero", reg_ok and diag_ok)

    # 5. Public safety scan (tokenized)
    pat = re.compile("|".join(["s" + "ub-[0-9A-Za-z]+", "/" + "panfs/", "/" + "home/", "/" + "data/" + "neurogroup"]))
    leaks = [str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    rec("public_safety_zero_leaks", len(leaks) == 0, leaks)

    n_pass = sum(1 for x in checks if x["pass"])
    receipt = {
        "schema": "icme-r13d-task5-verification-receipt-v1",
        "total_checks": len(checks),
        "passed": n_pass,
        "failed": len(checks) - n_pass,
        "all_pass": n_pass == len(checks),
        "checks": checks,
    }
    (HERE / "results/r13d_task5_verification_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"R13D_TASK5_VERIFY: {n_pass}/{len(checks)} PASS (failed={len(checks)-n_pass})")
    if n_pass != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
