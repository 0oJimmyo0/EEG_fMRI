#!/usr/bin/env python3
"""PB-R2A Task 3 aggregation: historical vs constant-lambda regularization regimes."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import time
from itertools import combinations

import numpy as np

import pbr2a_common as C

OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_REGULARIZATION_RESULTS.json")
CSV_OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_REGULARIZATION_TABLE.csv")


def _summary(vals):
    vals = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
            "sem": float(np.std(vals, ddof=1) / math.sqrt(len(vals))),
            "median": float(np.median(vals)), "min": float(np.min(vals)),
            "max": float(np.max(vals)), "n_participants": int(len(vals))}


def main():
    t0 = time.perf_counter()
    proto = C.verify_protocol()
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)
    allowed_worker_shas = {proto_sha}
    for k, v in proto.items():
        if k.startswith("pb_r2a_protocol_v") and k.endswith("_preserved_sha256") and v:
            allowed_worker_shas.add(v)
    if proto.get("worker_protocol_sha256"):
        allowed_worker_shas.add(proto["worker_protocol_sha256"])
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    new_rotations = {}
    for r in range(C.N_ROTATIONS):
        rd_hist = C.load_json(os.path.join(C.PBR1E_PRIVATE, "rotations", f"rot{r}.json"))
        for cell in rd_hist["cells"]:
            if cell["arm"] in C.ARMS_REG:
                key = (C.REGIME_HIST, cell["condition_key"], cell["teacher_representation"],
                       cell["student_representation"], cell["arm"])
                for p, met in cell["metrics_by_participant"].items():
                    cell_units[key][p].append(met)
        rd_new = C.load_json(os.path.join(C.PBR2A_PRIVATE, "reg", f"rot{r}.json"))
        if rd_new.get("protocol_sha256") not in allowed_worker_shas or int(rd_new.get("rotation", -1)) != r:
            raise RuntimeError(f"reg rotation metadata mismatch {r}")
        new_rotations[r] = rd_new
        for cell in rd_new["cells"]:
            if cell["arm"] in C.ARMS_REG:
                key = (C.REGIME_CONST, cell["condition_key"], cell["teacher_representation"],
                       cell["student_representation"], cell["arm"])
                for p, met in cell["metrics_by_participant"].items():
                    cell_units[key][p].append(met)
    cell_pm = {}
    for key, pmap in sorted(cell_units.items()):
        if set(pmap.keys()) != set(C.PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad cell units {key}")
        cell_pm[key] = {}
        for p in C.PARTICIPANTS:
            recs = pmap[p]
            rec = {m: float(np.mean([x[m] for x in recs])) for m in C.REG_METRICS}
            rec["restricted_per_class_recall"] = [float(np.mean([x["restricted_per_class_recall"][j] for x in recs]))
                                                  for j in range(18)]
            cell_pm[key][p] = rec
    if len(cell_pm) != 96:
        raise RuntimeError(f"bad regime cell count {len(cell_pm)}")
    max_10m_cell_parity = 0.0
    parity_ok = True
    for cond in ("10m_uniform",):
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for arm in C.ARMS_REG:
                    kh = (C.REGIME_HIST, cond, trep, srep, arm)
                    kc = (C.REGIME_CONST, cond, trep, srep, arm)
                    for p in C.PARTICIPANTS:
                        for m in C.REG_METRICS:
                            d = abs(cell_pm[kh][p][m] - cell_pm[kc][p][m])
                            max_10m_cell_parity = max(max_10m_cell_parity, d)
                            if d > C.TOL_ATOL:
                                parity_ok = False
                        for j in range(18):
                            d = abs(cell_pm[kh][p]["restricted_per_class_recall"][j] -
                                    cell_pm[kc][p]["restricted_per_class_recall"][j])
                            max_10m_cell_parity = max(max_10m_cell_parity, d)
                            if d > C.TOL_ATOL:
                                parity_ok = False
    cell_agg = {}
    for key, pm in cell_pm.items():
        regime, cond, trep, srep, arm = key
        obj = {"metrics": {m: _summary([pm[p][m] for p in C.PARTICIPANTS]) for m in C.REG_METRICS}}
        obj["restricted_per_class_recall"] = {
            str(cls): {
                "mean": float(np.mean([pm[p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS])),
                "std": float(np.std([pm[p]["restricted_per_class_recall"][cls - 1] for p in C.PARTICIPANTS], ddof=1)),
            } for cls in range(1, 19)
        }
        cell_agg.setdefault(regime, {}).setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})[arm] = obj
    idx = C.shared_bootstrap_indices(C.TASK3_BOOTSTRAP_BASE)
    idx_hash = hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()
    rep = {}
    for key, pm in cell_pm.items():
        for m in C.REG_METRICS:
            vec = np.asarray([pm[p][m] for p in C.PARTICIPANTS], dtype=np.float64)
            rep[(key, m)] = vec[idx].mean(axis=1)
    reg_boot = {
        "draws": C.BOOTSTRAP_DRAWS, "rng_base": C.TASK3_BOOTSTRAP_BASE,
        "indices_shape": [int(idx.shape[0]), int(idx.shape[1])],
        "indices_sha256": idx_hash,
        "resample": "one fixed 10,000 x 17 participant index matrix shared across Task 3 contrasts and interactions; percentile 2.5/97.5",
    }

    def make_contrast(rep_diff, point_diff, extra=None):
        lo, hi = np.quantile(rep_diff, [0.025, 0.975], method="linear")
        out = {"diff_mean": float(point_diff), "ci95_low": float(lo), "ci95_high": float(hi),
               "positive": int(np.sum(rep_diff > 0.0)), "negative": int(np.sum(rep_diff < 0.0)),
               "zero": int(np.sum(rep_diff == 0.0)), "draws": int(C.BOOTSTRAP_DRAWS),
               "analysis_status": "exploratory"}
        if extra:
            out.update(extra)
        return out

    base_contrasts = {}
    for regime in (C.REGIME_HIST, C.REGIME_CONST):
        for cond in C.CONDITIONS:
            for trep in C.TEACHERS:
                for srep in C.STUDENTS:
                    for outcome, target, base in (("E_minus_F", "E", "F"), ("F_minus_A", "F", "A")):
                        name = f"{outcome}_{cond}_T{trep}_S{srep}_{regime}"
                        kT = (regime, cond, trep, srep, target)
                        kB = (regime, cond, trep, srep, base)
                        mets = {}
                        for m in C.REG_METRICS:
                            vT = np.asarray([cell_pm[kT][p][m] for p in C.PARTICIPANTS], dtype=np.float64)
                            vB = np.asarray([cell_pm[kB][p][m] for p in C.PARTICIPANTS], dtype=np.float64)
                            pdiff = float(np.mean(vT) - np.mean(vB))
                            rd = rep[(kT, m)] - rep[(kB, m)]
                            mets[m] = make_contrast(rd, pdiff, {"a_mean": float(np.mean(vT)),
                                                               "b_mean": float(np.mean(vB))})
                        base_contrasts[name] = {
                            "regime": regime, "condition_key": cond,
                            "teacher_representation": trep, "student_representation": srep,
                            "contrast": outcome, "metrics": mets,
                        }
    regime_change = {}
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for outcome, target, base in (("E_minus_F", "E", "F"), ("F_minus_A", "F", "A")):
                    name = f"{outcome}_regime_constant_minus_historical_{cond}_T{trep}_S{srep}"
                    kH_T = (C.REGIME_HIST, cond, trep, srep, target)
                    kH_B = (C.REGIME_HIST, cond, trep, srep, base)
                    kC_T = (C.REGIME_CONST, cond, trep, srep, target)
                    kC_B = (C.REGIME_CONST, cond, trep, srep, base)
                    mets = {}
                    for m in C.REG_METRICS:
                        p_hist = np.mean([cell_pm[kH_T][p][m] - cell_pm[kH_B][p][m] for p in C.PARTICIPANTS])
                        p_const = np.mean([cell_pm[kC_T][p][m] - cell_pm[kC_B][p][m] for p in C.PARTICIPANTS])
                        rd = (rep[(kC_T, m)] - rep[(kC_B, m)]) - (rep[(kH_T, m)] - rep[(kH_B, m)])
                        mets[m] = make_contrast(rd, float(p_const - p_hist),
                                                {"a_mean_constant_contrast": float(p_const),
                                                 "b_mean_historical_contrast": float(p_hist)})
                    regime_change[name] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "contrast": outcome,
                        "regime_change": "constant_lambda_1_600_minus_historical_lambda_inv_n",
                        "metrics": mets,
                    }
    budget_interactions = {}
    cond_pairs = list(combinations(C.CONDITIONS, 2))
    for trep in C.TEACHERS:
        for srep in C.STUDENTS:
            for outcome, target, base in (("E_minus_F", "E", "F"), ("F_minus_A", "F", "A")):
                for c1, c2 in cond_pairs:
                    name = f"{outcome}_budget_interaction_{c1}_minus_{c2}_T{trep}_S{srep}"
                    mets = {}
                    for m in C.REG_METRICS:
                        def rc(cond):
                            kH_T = (C.REGIME_HIST, cond, trep, srep, target)
                            kH_B = (C.REGIME_HIST, cond, trep, srep, base)
                            kC_T = (C.REGIME_CONST, cond, trep, srep, target)
                            kC_B = (C.REGIME_CONST, cond, trep, srep, base)
                            p_hist = np.mean([cell_pm[kH_T][p][m] - cell_pm[kH_B][p][m] for p in C.PARTICIPANTS])
                            p_const = np.mean([cell_pm[kC_T][p][m] - cell_pm[kC_B][p][m] for p in C.PARTICIPANTS])
                            rd = (rep[(kC_T, m)] - rep[(kC_B, m)]) - (rep[(kH_T, m)] - rep[(kH_B, m)])
                            return p_const - p_hist, rd
                        p1, r1 = rc(c1); p2, r2 = rc(c2)
                        mets[m] = make_contrast(r1 - r2, float(p1 - p2),
                                                {"regime_change_budget_a": float(p1),
                                                 "regime_change_budget_b": float(p2)})
                    budget_interactions[name] = {
                        "teacher_representation": trep, "student_representation": srep,
                        "contrast": outcome, "budget_a": c1, "budget_b": c2,
                        "metrics": mets,
                    }
    fit_list = []
    f_list = []
    for r, rd in new_rotations.items():
        fit_list.extend(rd["fit_records"].values())
        f_list.extend(rd["f_offset_metadata"].values())
    new_fits = [x for x in fit_list if not x.get("reused_historical")]
    reused = [x for x in fit_list if x.get("reused_historical")]
    new_f = [x for x in f_list if not x.get("reused_historical")]
    reused_f = [x for x in f_list if x.get("reused_historical")]
    summaries = {
        "new_fits": {
            "n": len(new_fits), "all_converged": bool(all(x.get("converged") for x in new_fits)),
            "max_grad_inf_norm": float(max(x.get("grad_inf_norm", 0.0) for x in new_fits)),
            "by_condition": {
                cond: {
                    "n": int(sum(1 for x in new_fits if x["condition_key"] == cond)),
                    "max_grad_inf_norm": float(max([x.get("grad_inf_norm", 0.0) for x in new_fits if x["condition_key"] == cond] or [0.0])),
                    "C": sorted(set(float(x["C"]) for x in new_fits if x["condition_key"] == cond)),
                    "n_rows": sorted(set(int(x["n_rows"]) for x in new_fits if x["condition_key"] == cond)),
                } for cond in C.CONDITIONS
            },
        },
        "reused_10m_fits": {
            "n": len(reused), "all_reused": bool(len(reused) == 17 * 8),
            "max_objective_parity_abs_diff": float(max(x.get("objective_parity_abs_diff", 0.0) for x in reused)),
            "max_grad_inf_norm": float(max(x.get("grad_inf_recomputed", 0.0) for x in reused)),
            "max_cell_metric_parity_abs_diff": float(max_10m_cell_parity),
            "parity_ok": bool(parity_ok),
        },
        "F_offsets": {
            "n_new": len(new_f), "n_reused_10m": len(reused_f),
            "all_accepted": bool(all(x.get("accepted", True) for x in new_f) and all(x.get("reused_historical") for x in reused_f)),
            "max_residual": float(max([x.get("max_abs_residual", x.get("max_abs_residual_recomputed", 0.0)) for x in f_list] or [0.0])),
        },
    }
    results = {
        "schema": "pbr2a-regularization-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "accepted_worker_protocol_sha256": sorted(allowed_worker_shas),
        "base_head": proto["base_head"],
        "stage": "PB-R2A Task 3 regularization confound",
        "analysis_status": "exploratory; no hyperparameter search/selection",
        "definitions": {
            "historical_objective": "0.5*||W||_F^2 + C*sum_rows CE, C=1, effective lambda=1/n",
            "constant_lambda_1_600": "0.5*||W||_F^2 + C_eff*sum_rows CE with C_eff=600/n actual selected anchor rows; equivalent normalized objective lambda/2||W||^2 + mean CE with lambda=1/600",
            "arithmetic": "Divide historical objective by C_eff*n: (1/(2*C_eff*n))||W||^2 + mean CE; setting C_eff=600/n gives lambda=1/600. For n=600 (10m uniform), C_eff=1, identical to historical C=1 and reused exact.",
            "regimes": [C.REGIME_HIST, C.REGIME_CONST],
            "arms": C.ARMS_REG,
            "metrics": C.REG_METRICS,
            "bootstrap": reg_boot,
            "primary": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER,
                        "student": C.PRIMARY_STUDENT},
        },
        "cell_aggregate": cell_agg,
        "base_contrasts": base_contrasts,
        "regime_change_contrasts": regime_change,
        "budget_interaction_contrasts": budget_interactions,
        "summaries": summaries,
        "limitations": [
            "Regularization comparison is exploratory and fixed at lambda=1/600; no hyperparameter search or selection was performed.",
            "10m uniform has n=600 so the constant-lambda regime exactly coincides with historical C=1 and reuses verified historical fits/offsets.",
            "Participant bootstrap treats repeated rotation means as participant means; all new CIs are descriptive.",
            "F is a full-class intercept-only post-hoc control on frozen matched original A weights; it is not a causal isolation of feature-weight effects.",
        ],
    }
    C.save_json_atomic(OUT, results)
    cols = ["record_type", "regime", "condition_key", "teacher_representation",
            "student_representation", "contrast", "metric", "mean", "diff_mean",
            "ci95_low", "ci95_high", "positive", "negative", "zero", "analysis_status"]
    rows = []
    for key, obj in base_contrasts.items():
        for m, st in obj["metrics"].items():
            rows.append({"record_type": "base_contrast", "regime": obj["regime"],
                         "condition_key": obj["condition_key"], "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": obj["contrast"],
                         "metric": m, "mean": st["a_mean"], "diff_mean": st["diff_mean"],
                         "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                         "positive": st["positive"], "negative": st["negative"], "zero": st["zero"],
                         "analysis_status": st["analysis_status"]})
    for key, obj in regime_change.items():
        for m, st in obj["metrics"].items():
            rows.append({"record_type": "regime_change", "regime": "constant_minus_historical",
                         "condition_key": obj["condition_key"], "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": obj["contrast"],
                         "metric": m, "mean": st["a_mean_constant_contrast"], "diff_mean": st["diff_mean"],
                         "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                         "positive": st["positive"], "negative": st["negative"], "zero": st["zero"],
                         "analysis_status": st["analysis_status"]})
    for key, obj in budget_interactions.items():
        for m, st in obj["metrics"].items():
            rows.append({"record_type": "budget_interaction", "regime": "constant_minus_historical",
                         "condition_key": f"{obj['budget_a']}_minus_{obj['budget_b']}",
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": obj["contrast"],
                         "metric": m, "mean": st.get("a_mean", st.get("regime_change_budget_a", "")),
                         "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                         "positive": st["positive"], "negative": st["negative"], "zero": st["zero"],
                         "analysis_status": st["analysis_status"]})
    with open(CSV_OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(json.dumps({"results": OUT, "bytes": os.path.getsize(OUT),
                      "csv": CSV_OUT, "csv_rows": len(rows),
                      "summaries": summaries, "wall_s": time.perf_counter() - t0}, indent=2))


if __name__ == "__main__":
    main()
