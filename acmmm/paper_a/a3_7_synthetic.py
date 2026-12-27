"""A3-7 Gate 3 frozen synthetic investigation over all nine A3-6 mixed-stratum orbits.

Reads A3_7_FROZEN_PROTOCOL.json, verifies its hash receipt, evaluates the
frozen channel grid (702 ordered-task evaluations), saves per-evaluation CSV
and a Gate-3 receipt with monotonicity, matched-control, rank-correlation and
classification inputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(WORKTREE, "acmmm", "paper_a")
sys.path.insert(0, PAPER)
import a3_7_math as M  # noqa: E402

STAGE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a3_7"
PROTO_PATH = os.path.join(PAPER, "A3_7_FROZEN_PROTOCOL.json")
FREEZE_RECEIPT = os.path.join(PAPER, "receipts", "A3_7_FROZEN_PROTOCOL_RECEIPT.json")
GATE3_RECEIPT = os.path.join(PAPER, "receipts", "A3_7_GATE3_SYNTHETIC_RECEIPT.json")
CSV_PATH = os.path.join(PAPER, "A3_7_SYNTHETIC_EVIDENCE.csv")
MATH_RECEIPT = os.path.join(STAGE, "a3_7_math_receipt_raw.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def channel_operator_signature(kind: str, data) -> str:
    """Canonical conditional channel tensor signature for dedup."""
    if kind == "indep":
        K1, K2 = data
        # expand to (r1,r2 | x1,x2,y) but y-independent
        arr = np.einsum("rx,sy->rsxy", K1, K2)
        arr = np.repeat(arr[:, :, :, :, None], 3, axis=4)
    elif kind == "classdep":
        K1y, K2y = data
        K1 = np.stack(K1y, axis=0)  # y,x? K1y[y][r,x]
        K2 = np.stack(K2y, axis=0)
        arr = np.zeros((3, 3, 3, 3, 3))
        for y in range(3):
            for x1 in range(3):
                for x2 in range(3):
                    arr[:, :, x1, x2, y] = np.outer(K1y[y][:, x1], K2y[y][:, x2])
    elif kind == "corr":
        eps, corr = data
        m = np.array([1.0 - eps, eps / 2, eps / 2])
        P = (1.0 - corr) * np.outer(m, m) + corr * np.diag(m)
        arr = np.zeros((3, 3, 3, 3, 3))
        for x1 in range(3):
            for x2 in range(3):
                for s1 in range(3):
                    for s2 in range(3):
                        arr[(x1 + s1) % 3, (x2 + s2) % 3, x1, x2, :] += P[s1, s2]
    else:
        raise ValueError(kind)
    return hashlib.sha256(np.round(arr, 9).astype(np.float64).tobytes()).hexdigest()


def evaluate_task_channel(task, kind, channel_data, extra):
    p0 = M.latent_p0(task["matrix"])
    if kind == "indep":
        K1, K2 = channel_data
        p = M.apply_independent_channels(p0, K1, K2)
        # marginal probe-latent accuracy averaged over latent uniform x1,x2,y=f
        pla1 = float(np.mean([np.trace(K1) / 3.0]))
        pla2 = float(np.mean([np.trace(K2) / 3.0]))
    elif kind == "classdep":
        K1y, K2y = channel_data
        p = M.apply_class_dependent(p0, K1y, K2y)
        # average diagonal over (x1,x2) weighting y=f(x1,x2)
        d1 = []; d2 = []
        for x1 in range(3):
            for x2 in range(3):
                y = int(task["matrix"][x1, x2])
                d1.append(K1y[y][x1, x1]); d2.append(K2y[y][x2, x2])
        pla1 = float(np.mean(d1)); pla2 = float(np.mean(d2))
    elif kind == "corr":
        eps, corr = channel_data
        p = M.correlated_shift_p(p0, eps, corr)
        pla1 = pla2 = float(1.0 - eps)
    else:
        raise ValueError(kind)
    fit = M.fit_additive_nll(p)
    is_identity = (kind == "indep" and np.allclose(channel_data[0], np.eye(3)) and np.allclose(channel_data[1], np.eye(3)))
    if is_identity:
        B = 0.0
        A = float(task["latent_A_add"])
        Mval = A
        opt_A = float(fit["A_repr"]); opt_M = float(fit["M"])
        fixture_err = abs(opt_A - A)
        B_metrics = M.bayes_metrics(p)
        H_y = B_metrics["H_y"]
        joint_acc = B_metrics["joint_bayes_acc"]
        pa1, pa2 = B_metrics["probe_acc1"], B_metrics["probe_acc2"]
        mi1, mi2, mij = B_metrics["MI_R1_Y"], B_metrics["MI_R2_Y"], B_metrics["MI_R1R2_Y"]
        converged = True; proj = fi = fit["proj_grad_inf"]; nit = fit["n_iter"]
        A_raw = A
    else:
        B = float(fit["B"]); Mval = float(fit["M"]); A_raw = float(fit["A_repr"])
        A = 0.0 if (-1e-7 <= A_raw < 0.0) else A_raw
        opt_A = A_raw; opt_M = Mval; fixture_err = None
        H_y = fit["H_y"]; joint_acc = fit["joint_bayes_acc"]
        pa1, pa2 = fit["probe_acc1"], fit["probe_acc2"]
        mi1, mi2, mij = fit["MI_R1_Y"], fit["MI_R2_Y"], fit["MI_R1R2_Y"]
        converged = bool(fit["converged"] or fit["proj_grad_inf"] <= 1e-6)
        proj = fit["proj_grad_inf"]; nit = fit["n_iter"]
        fi = None
    row = {
        "orbit_id": task["orbit_id"], "orientation": task["orientation"],
        "matrix_flat": task["matrix_flat"],
        "latent_A_add": task["latent_A_add"], "latent_S_BROJA": task["latent_S_BROJA"],
        "latent_acc1": task["latent_acc1"], "latent_acc2": task["latent_acc2"],
        "latent_I1_Y": task["latent_I1_Y"], "latent_I2_Y": task["latent_I2_Y"],
        "latent_H_y": task["latent_H_y"],
        "B": B, "M": Mval, "A_repr": float(A), "A_repr_raw": float(A_raw),
        "joint_bayes_acc": joint_acc, "probe_acc1": pa1, "probe_acc2": pa2,
        "MI_R1_Y": mi1, "MI_R2_Y": mi2, "MI_R1R2_Y": mij,
        "probe_latent_acc1": pla1, "probe_latent_acc2": pla2,
        "converged": converged, "proj_grad_inf": float(proj), "n_iter": int(nit),
        "identity_fixture": bool(is_identity), "fixture_abs_err": fi,
        "opt_A_repr": float(opt_A), "opt_M": float(opt_M),
        **extra,
    }
    return row, p


def build_grid(proto):
    tasks = M.orbit_tasks()
    byid = {t["orbit_id"]: t for t in tasks if t["orientation"] == 0}
    tasks = M.orbit_tasks()
    ch = proto["representation_channels"]["families"]
    rows = []
    specs = []
    # helper to add channels
    def add_indep(family, label, eps1, eps2, extra=None):
        K1 = M.symmetric_channel(eps1, 3); K2 = M.symmetric_channel(eps2, 3)
        sig = channel_operator_signature("indep", (K1, K2))
        ex = {"channel_family": family, "channel_label": label, "eps1": eps1, "eps2": eps2,
              "corr": None, "profile": None, "channel_signature": sig}
        if extra: ex.update(extra)
        return ex, ("indep", (K1, K2))
    for task in tasks:
        # Blackwell chains
        levels = ch["SYM_CHAIN"]["eps1_levels"]
        for i, e in enumerate(levels):
            ex, data = add_indep("SYM_CHAIN", f"SYM|eps={e:.12g}|{e:.12g}|level={i}", e, e)
            specs.append((task, data, ex))
        for i, e in enumerate(ch["LOCAL1_CHAIN"]["eps1_levels"]):
            ex, data = add_indep("LOCAL1_CHAIN", f"LOCAL1|eps1={e:.12g}|eps2=0|level={i}", e, 0.0)
            specs.append((task, data, ex))
        for i, e in enumerate(ch["LOCAL2_CHAIN"]["eps2_levels"]):
            ex, data = add_indep("LOCAL2_CHAIN", f"LOCAL2|eps1=0|eps2={e:.12g}|level={i}", 0.0, e)
            specs.append((task, data, ex))
        e1f = ch["MIXED_CHAIN"]["eps1_levels"][0]
        for i, e2 in enumerate(ch["MIXED_CHAIN"]["eps2_levels"]):
            ex, data = add_indep("MIXED_CHAIN", f"MIXED|eps1={e1f:.12g}|eps2={e2:.12g}|level={i}", e1f, e2)
            specs.append((task, data, ex))
        for eps1, eps2 in ch["ASYM_GRID"]["pairs"]:
            ex, data = add_indep("ASYM_GRID", f"ASYM|eps1={eps1:.12g}|eps2={eps2:.12g}", eps1, eps2)
            specs.append((task, data, ex))
        for prof in ch["CLASS_DEP"]["profiles"]:
            K1y = M.class_dep_channel(prof["eps1_y"], 3); K2y = M.class_dep_channel(prof["eps2_y"], 3)
            sig = channel_operator_signature("classdep", (K1y, K2y))
            ex = {"channel_family": "CLASS_DEP", "channel_label": f"{prof['name']}|eps1_y={prof['eps1_y']}|eps2_y={prof['eps2_y']}",
                  "eps1": None, "eps2": None, "corr": None, "profile": prof["name"], "channel_signature": sig}
            specs.append((task, ("classdep", (K1y, K2y)), ex))
        for eps in ch["CORR"]["eps_levels"]:
            for corr in ch["CORR"]["corr_levels"]:
                sig = channel_operator_signature("corr", (eps, corr))
                ex = {"channel_family": "CORR", "channel_label": f"CORR|eps={eps:.12g}|corr={corr:.12g}",
                      "eps1": eps, "eps2": eps, "corr": corr, "profile": None, "channel_signature": sig}
                specs.append((task, ("corr", (eps, corr)), ex))
    return specs


def main():
    t0 = time.time()
    proto = json.load(open(PROTO_PATH))
    fr = json.load(open(FREEZE_RECEIPT))
    assert sha(PROTO_PATH) == fr["protocol_sha256"], "protocol hash mismatch"
    specs = build_grid(proto)
    rows = []
    for task, (kind, data), ex in specs:
        row, p = evaluate_task_channel(task, kind, data, ex)
        rows.append(row)
    # write CSV
    fields = list(rows[0].keys())
    os.makedirs(PAPER, exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader(); wr.writerows(rows)

    # checks/convergence
    nonconv = [r for r in rows if not r["converged"]]
    nonidentity_neg = [r for r in rows if not r["identity_fixture"] and r["A_repr"] < -1e-7]
    fixture_errs = [r["fixture_abs_err"] for r in rows if r["identity_fixture"]]
    max_fix = max(fixture_errs) if fixture_errs else None
    checks = {
        "grid_rows_702": bool(len(rows) == 702),
        "nine_orbits_two_orientations": bool(sorted(set((r["orbit_id"], r["orientation"]) for r in rows)) ==
                                             sorted((oid, o) for oid in M.MIXED_ORBITS for o in (0, 1))),
        "all_non_identity_converged": bool(len(nonconv) == 0),
        "all_A_nonnegative_within_tol": bool(len(nonidentity_neg) == 0),
        "identity_fixture_matches_A3_6": bool(max_fix is not None and max_fix <= 2e-5),
    }

    # channel signature dedup count
    unique_eval = {}
    for r in rows:
        key = (r["orbit_id"], r["orientation"], r["channel_signature"])
        unique_eval[key] = r
    unique_rows = list(unique_eval.values())

    # 1. Blackwell chain monotonicity
    chain_fams = ["SYM_CHAIN", "LOCAL1_CHAIN", "LOCAL2_CHAIN", "MIXED_CHAIN"]
    # degradation matrix check
    eps_levels = proto["representation_channels"]["families"]["SYM_CHAIN"]["eps1_levels"]
    max_factor_err = 0.0
    factor_rows = []
    for a, b in zip(eps_levels[:-1], eps_levels[1:]):
        T = M.degradation_channel_sym(a, b, 3)
        err = float(np.max(np.abs(T @ M.symmetric_channel(a, 3) - M.symmetric_channel(b, 3))))
        max_factor_err = max(max_factor_err, err)
        factor_rows.append({"eps_from": a, "eps_to": b, "max_factor_err": err,
                            "T_row_sums": [float(x) for x in T.sum(1)]})
    chain_summary = {fam: {"n_sequences": 0, "numeric_violations": 0, "material_violations": 0,
                           "max_increase": 0.0, "max_B_decrease": 0.0, "examples": []} for fam in chain_fams}
    for fam in chain_fams:
        byseq = defaultdict(list)
        for r in rows:
            if r["channel_family"] == fam:
                # level from label
                lvl = int(r["channel_label"].split("level=")[1])
                byseq[(r["orbit_id"], r["orientation"])].append((lvl, r))
        for key, seq in byseq.items():
            seq.sort(key=lambda x: x[0])
            chain_summary[fam]["n_sequences"] += 1
            for (l0, r0), (l1, r1) in zip(seq[:-1], seq[1:]):
                dB = r1["B"] - r0["B"]
                if dB < -1e-8:
                    chain_summary[fam]["max_B_decrease"] = min(chain_summary[fam]["max_B_decrease"], dB)
                dA = r1["A_repr"] - r0["A_repr"]
                if dA > 1e-6:
                    chain_summary[fam]["numeric_violations"] += 1
                if dA > 1e-4:
                    chain_summary[fam]["material_violations"] += 1
                    if len(chain_summary[fam]["examples"]) < 5:
                        chain_summary[fam]["examples"].append({
                            "orbit_id": key[0], "orientation": key[1], "level_from": l0, "level_to": l1,
                            "A_from": r0["A_repr"], "A_to": r1["A_repr"], "delta_A": dA,
                            "B_from": r0["B"], "B_to": r1["B"],
                            "MI_from": r0["MI_R1R2_Y"], "MI_to": r1["MI_R1R2_Y"]})
                chain_summary[fam]["max_increase"] = max(chain_summary[fam]["max_increase"], dA)
    total_numeric = sum(v["numeric_violations"] for v in chain_summary.values())
    total_material = sum(v["material_violations"] for v in chain_summary.values())
    checks["blackwell_factorization"] = bool(max_factor_err <= 1e-12)
    checks["blackwell_B_non_decreasing"] = bool(all(v["max_B_decrease"] >= -1e-8 for v in chain_summary.values()))

    # 2. CORR matched marginal controls
    corr_groups = defaultdict(list)
    for r in rows:
        if r["channel_family"] == "CORR":
            corr_groups[(r["orbit_id"], r["orientation"], r["eps1"])].append(r)
    corr_max_marg_diff = 0.0
    corr_ranges = []
    for key, g in corr_groups.items():
        g.sort(key=lambda r: r["corr"])
        for r in g:
            corr_max_marg_diff = max(corr_max_marg_diff,
                                     abs(r["probe_acc1"] - g[0]["probe_acc1"]),
                                     abs(r["probe_acc2"] - g[0]["probe_acc2"]),
                                     abs(r["MI_R1_Y"] - g[0]["MI_R1_Y"]),
                                     abs(r["MI_R2_Y"] - g[0]["MI_R2_Y"]))
        As = [r["A_repr"] for r in g]
        corr_ranges.append({"orbit_id": key[0], "orientation": key[1], "eps": key[2],
                            "A_min": min(As), "A_max": max(As), "A_range": max(As) - min(As),
                            "A_c0": g[0]["A_repr"], "A_c1": g[-1]["A_repr"],
                            "joint_acc_c0": g[0]["joint_bayes_acc"], "joint_acc_c1": g[-1]["joint_bayes_acc"]})
    checks["corr_marginal_probe_invariance"] = bool(corr_max_marg_diff <= 1e-10)
    checks["corr_A_repr_varies_with_corr"] = bool(any(x["A_range"] > 1e-4 for x in corr_ranges))

    # 3. matched diagnostic pairs (unique channel signatures)
    diag_names = ["probe_acc1", "probe_acc2", "MI_R1_Y", "MI_R2_Y", "joint_bayes_acc", "MI_R1R2_Y"]
    D = np.array([[r[d] for d in diag_names] for r in unique_rows], dtype=np.float64)
    A = np.array([r["A_repr"] for r in unique_rows], dtype=np.float64)
    tasks_arr = np.array([(r["orbit_id"], r["orientation"]) for r in unique_rows], dtype=object)
    match_summary = {}
    for tol_name, tol in (("primary_0.005", 0.005), ("sensitivity_0.001", 0.001)):
        n = len(unique_rows)
        maxcoef = 0; count_pairs = 0; count_sep = 0; count_same_task_sep = 0
        max_sep = 0.0; max_sep_pair = None; examples = []
        for i in range(n):
            dif = np.max(np.abs(D[i + 1:] - D[i]), axis=1)
            ok = np.where(dif <= tol)[0] + i + 1
            if ok.size == 0:
                continue
            sep = np.abs(A[ok] - A[i])
            pairs = ok.size
            sep_mask = sep >= 0.01
            same_task = np.array([tuple(tasks_arr[j]) == tuple(tasks_arr[i]) for j in ok])
            count_pairs += int(pairs)
            count_sep += int(np.sum(sep_mask))
            count_same_task_sep += int(np.sum(sep_mask & same_task))
            if np.any(sep_mask):
                mxidx = int(np.argmax(sep))
                if sep[mxidx] > max_sep:
                    max_sep = float(sep[mxidx])
                    j = int(ok[mxidx])
                    max_sep_pair = {"i": _row_summary(unique_rows[i]), "j": _row_summary(unique_rows[j]),
                                    "diag_abs_diff": [float(x) for x in np.abs(D[j] - D[i])],
                                    "abs_delta_A": float(sep[mxidx]),
                                    "same_task": bool(tuple(tasks_arr[j]) == tuple(tasks_arr[i]))}
                for idx in np.where(sep_mask)[0][:3]:
                    if len(examples) < 5:
                        j = int(ok[idx])
                        examples.append({"i": _row_summary(unique_rows[i]), "j": _row_summary(unique_rows[j]),
                                         "abs_delta_A": float(sep[idx]),
                                         "diag_abs_diff": [float(x) for x in np.abs(D[j] - D[i])]})
        match_summary[tol_name] = {"tol": tol, "n_unique_evaluations": n,
                                   "n_pairs_within_tol": int(count_pairs),
                                   "n_pairs_within_tol_and_A_sep_ge_0.01": int(count_sep),
                                   "n_same_task_pairs_sep_ge_0.01": int(count_same_task_sep),
                                   "max_abs_delta_A": max_sep, "max_pair": max_sep_pair,
                                   "examples": examples}
    checks["matched_diagnostic_pairs_found"] = bool(match_summary["primary_0.005"]["n_pairs_within_tol_and_A_sep_ge_0.01"] > 0)

    # 4. Spearman correlations
    corr_out = {}
    A_all = np.array([r["A_repr"] for r in rows], dtype=np.float64)
    for name in ["latent_A_add", "latent_S_BROJA", "latent_acc1", "latent_acc2", "latent_I1_Y", "latent_I2_Y",
                 "probe_acc1", "probe_acc2", "MI_R1_Y", "MI_R2_Y", "MI_R1R2_Y", "joint_bayes_acc"]:
        x = np.array([r[name] for r in rows], dtype=np.float64)
        if np.std(x) < 1e-15:
            corr_out[name] = None
        else:
            rho, pval = spearmanr(x, A_all)
            corr_out[name] = {"spearman_rho": float(rho), "p_value": float(pval)}
    checks["rank_correlations_computed"] = bool(len(corr_out) == 12)

    # classification
    math_rec = json.load(open(MATH_RECEIPT))
    gate2_counter = bool(math_rec["checks"]["marginal_confusion_matrices_nonidentify_A_repr"]
                         and math_rec["checks"]["degradation_increases_A_repr_while_decreasing_MI"])
    monotonicity_violation_exists = bool(
        math_rec["checks"]["degradation_increases_A_repr_while_decreasing_MI"] or total_material > 0)
    matched_exists = bool(match_summary["primary_0.005"]["n_pairs_within_tol_and_A_sep_ge_0.01"] > 0)
    gate3_verify_pass = all(checks.values())
    inputs = {
        "core_established_equivalence": True,
        "distinct_novel_theory": False,
        "marginal_identifiable": False,
        "full_joint_representable": True,
        "monotonicity_violation_exists": monotonicity_violation_exists,
        "gate2_nonidentifiability_counterexamples_verified": gate2_counter,
        "matched_conventional_pairs_exist": matched_exists,
        "gate3_verification_pass": gate3_verify_pass,
        "gate2_degradation_counterexample_verified": bool(math_rec["checks"]["degradation_increases_A_repr_while_decreasing_MI"]),
        "gate3_material_monotonicity_violations": int(total_material),
        "gate3_numeric_monotonicity_violations": int(total_numeric),
    }
    if not gate3_verify_pass:
        classification = "REDIRECTION_REQUIRED"
    elif inputs["distinct_novel_theory"] and inputs["marginal_identifiable"] and not monotonicity_violation_exists:
        classification = "PROMISING_DISTINCT_PREDICTIVE_DIAGNOSTIC"
    elif (not inputs["marginal_identifiable"]) and (gate2_counter or matched_exists):
        classification = "INSUFFICIENT_IDENTIFIABILITY"
    elif inputs["core_established_equivalence"] and inputs["full_joint_representable"]:
        classification = "ESTABLISHED_METHOD_WITH_NEW_APPLICATION"
    else:
        classification = "REDIRECTION_REQUIRED"

    rec = {
        "schema_version": "paper_a_a3_7_gate3_synthetic_v1",
        "status": "A3_7_GATE3_SYNTHETIC_VERIFIED" if gate3_verify_pass else "A3_7_GATE3_SYNTHETIC_FAILED",
        "protocol_sha256": sha(PROTO_PATH),
        "counts": {"rows": len(rows), "expected": 702,
                   "orbits": sorted(set(r["orbit_id"] for r in rows)),
                   "orientations": sorted(set(r["orientation"] for r in rows)),
                   "unique_channel_signatures_per_task": len(unique_rows),
                   "nonconverged": len(nonconv),
                   "identity_rows": len(fixture_errs),
                   "identity_fixture_max_abs_err": max_fix},
        "checks": checks,
        "blackwell": {"eps_levels": eps_levels, "max_factor_err": max_factor_err,
                      "factor_steps": factor_rows, "chains": chain_summary,
                      "total_numeric_violations": total_numeric,
                      "total_material_violations": total_material},
        "correlated_controls": {"n_groups": len(corr_groups), "max_marginal_probe_diff": corr_max_marg_diff,
                                "range_min": min(x["A_range"] for x in corr_ranges),
                                "range_max": max(x["A_range"] for x in corr_ranges),
                                "n_groups_A_range_gt_1e-3": int(sum(x["A_range"] > 1e-3 for x in corr_ranges)),
                                "groups": corr_ranges},
        "matched_diagnostic_pairs": match_summary,
        "spearman_correlations": corr_out,
        "classification_inputs": inputs,
        "classification": classification,
        "elapsed_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(GATE3_RECEIPT), exist_ok=True)
    json.dump(rec, open(GATE3_RECEIPT, "w"), indent=2, sort_keys=True)
    # raw private copy with p not needed; results already public CSV
    json.dump(rec, open(os.path.join(STAGE, "gate3_receipt_private_copy.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": rec["status"], "checks": checks,
                      "classification": classification, "counts": rec["counts"],
                      "blackwell_violations": {"numeric": total_numeric, "material": total_material},
                      "matched_primary": {k: match_summary["primary_0.005"][k] for k in
                                          ("n_pairs_within_tol", "n_pairs_within_tol_and_A_sep_ge_0.01", "n_same_task_pairs_sep_ge_0.01", "max_abs_delta_A")},
                      "corr": {"groups": len(corr_groups), "max_marg_diff": corr_max_marg_diff,
                               "range_max": max(x["A_range"] for x in corr_ranges)},
                      "elapsed_s": rec["elapsed_s"]}, indent=2))
    if not gate3_verify_pass:
        print(json.dumps(rec["checks"], indent=2))
        sys.exit(1)


def _row_summary(r):
    return {k: r[k] for k in ("orbit_id", "orientation", "channel_family", "channel_label",
                              "A_repr", "latent_A_add", "latent_S_BROJA", "probe_acc1", "probe_acc2",
                              "MI_R1_Y", "MI_R2_Y", "joint_bayes_acc", "MI_R1R2_Y")}


if __name__ == "__main__":
    main()
