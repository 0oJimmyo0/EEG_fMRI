#!/usr/bin/env python3
"""PB-R2A Task 2 pairwise AUROC + shared-index bootstrap aggregate."""
from __future__ import annotations

import collections
import csv
import json
import math
import os
import time

import numpy as np

import pbr2a_common as C

OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_PAIRWISE_RESULTS.json")
CSV_OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_PAIRWISE_TABLE.csv")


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
    # Load historical PB-R1E rotation cells and pairwise rotation records
    cell_units = collections.defaultdict(lambda: collections.defaultdict(list))
    pair_units = collections.defaultdict(lambda: collections.defaultdict(list))
    coverage_records = {}
    invariance_all = True
    max_fg_diff = 0.0
    max_pair_diff = 0.0
    max_auc_diff_F = 0.0
    max_auc_eq_err = 0.0
    tie_pairs_total = 0
    for r in range(C.N_ROTATIONS):
        rd = C.load_json(os.path.join(C.PBR1E_PRIVATE, "rotations", f"rot{r}.json"))
        for cell in rd["cells"]:
            key = (cell["condition_key"], cell["teacher_representation"],
                   cell["student_representation"], cell["arm"])
            for p, met in cell["metrics_by_participant"].items():
                cell_units[key][p].append(met)
        pw = C.load_json(os.path.join(C.PBR2A_PRIVATE, "pairwise", f"rot{r}.json"))
        if pw.get("protocol_sha256") not in allowed_worker_shas or int(pw.get("rotation", -1)) != r:
            raise RuntimeError(f"pairwise rotation metadata mismatch {r}")
        inv = pw["invariance"]
        invariance_all = (invariance_all and inv["A_C_F_pairwise_auc_invariant_within_1e-12_including_ties"] and
                          inv["synthetic_tie_aware_offset_invariance_passed"] and
                          inv["A_C_foreground_logits_exact"])
        max_fg_diff = max(max_fg_diff, float(inv["max_foreground_abs_diff_C"]))
        max_pair_diff = max(max_pair_diff, float(inv["max_foreground_abs_diff_F"]))
        max_auc_diff_F = max(max_auc_diff_F, float(inv["max_abs_auc_diff_F"]))
        tie_pairs_total += int(inv["tie_pairs_checked_A"])
        for k, rec in pw["participant_records"].items():
            cond, trep, srep, p = k.split("|")
            for arm in C.ARMS_PAIRWISE:
                pair_units[(cond, trep, srep, arm)][p].append(rec["arms"][arm]["pairwise_auc_mean"])
            # coverage label-only mask from any cell record; use first condition/teacher/student key per rotation,p
            ck = (r, p)
            if ck not in coverage_records:
                mask = rec["valid_mask"]
                coverage_records[ck] = {
                    "rotation": r, "participant": p,
                    "valid_mask": mask,
                    "valid_pairs_count": int(sum(mask)),
                    "n_pairs": len(mask),
                }
    cell_pm = {}
    for key, pmap in sorted(cell_units.items()):
        if set(pmap.keys()) != set(C.PARTICIPANTS) or any(len(v) != 4 for v in pmap.values()):
            raise RuntimeError(f"bad cell units {key}")
        if key not in pair_units:
            raise RuntimeError(f"missing pairwise cell {key}")
        cell_pm[key] = {}
        for p in C.PARTICIPANTS:
            recs = pmap[p]
            rec = {}
            for m in C.PAIRWISE_METRICS:
                if m == "pairwise_auroc":
                    vals = pair_units[key][p]
                    if len(vals) != 4 or any(v is None for v in vals):
                        raise RuntimeError(f"bad pairwise values {key} {p}")
                    rec[m] = float(np.mean(vals))
                else:
                    rec[m] = float(np.mean([x[m] for x in recs]))
            cell_pm[key][p] = rec
    if len(cell_pm) != 64:
        raise RuntimeError(f"bad cell count {len(cell_pm)}")
    # Verify A/C/F pairwise equality across participant means
    max_auc_ACF = 0.0
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for p in C.PARTICIPANTS:
                    a = cell_pm[(cond, trep, srep, "A")][p]["pairwise_auroc"]
                    c = cell_pm[(cond, trep, srep, "C")][p]["pairwise_auroc"]
                    f = cell_pm[(cond, trep, srep, "F")][p]["pairwise_auroc"]
                    max_auc_ACF = max(max_auc_ACF, abs(a - c), abs(a - f))

    def summary_stats(vals):
        vals = np.asarray(vals, dtype=np.float64)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                "sem": float(np.std(vals, ddof=1) / np.sqrt(len(vals))),
                "median": float(np.median(vals)), "min": float(np.min(vals)),
                "max": float(np.max(vals)), "n_participants": int(len(vals))}

    cell_agg = {}
    for key, pm in cell_pm.items():
        cond, trep, srep, arm = key
        obj = {"metrics": {m: summary_stats([pm[p][m] for p in C.PARTICIPANTS])
                           for m in C.PAIRWISE_METRICS}}
        cell_agg.setdefault(cond, {}).setdefault(trep, {}).setdefault(srep, {})[arm] = obj
    # Coverage summary (model-independent labels)
    valid_mats = [rec["valid_mask"] for rec in coverage_records.values()]
    n_cov = len(valid_mats)
    pair_counts = np.sum(np.asarray(valid_mats, dtype=np.int64), axis=0)
    valid_counts = [rec["valid_pairs_count"] for rec in coverage_records.values()]
    coverage = {
        "n_participant_rotation_units": int(n_cov),
        "n_pairs_per_unit": 153,
        "valid_pair_fraction_mean": float(np.mean([c / 153.0 for c in valid_counts])),
        "valid_pair_fraction_min": float(np.min([c / 153.0 for c in valid_counts])),
        "valid_pair_fraction_max": float(np.max([c / 153.0 for c in valid_counts])),
        "valid_pairs_count_mean": float(np.mean(valid_counts)),
        "valid_pairs_count_min": int(np.min(valid_counts)),
        "valid_pairs_count_max": int(np.max(valid_counts)),
        "per_pair_valid_instance_count_min": int(np.min(pair_counts)),
        "per_pair_valid_instance_count_max": int(np.max(pair_counts)),
        "per_pair_valid_fraction_min": float(np.min(pair_counts) / n_cov),
        "per_pair_valid_fraction_max": float(np.max(pair_counts) / n_cov),
        "per_pair_coverage": [
            {"a": int(a), "b": int(b), "valid_instances": int(pair_counts[i]),
             "valid_fraction": float(pair_counts[i] / n_cov)}
            for i, (a, b) in enumerate([(a, b) for a in range(1, 19) for b in range(a + 1, 19)])
        ],
        "note": "Coverage depends only on eval labels and is identical across all 64 model cells and arms; averaged per participant/rotation before aggregation.",
    }
    # Shared bootstrap indices, replicate means
    idx = C.shared_bootstrap_indices()
    # idx hash metadata
    idx_hash = C.hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest() if hasattr(C, "hashlib") else None
    # use hashlib directly
    import hashlib
    idx_hash = hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()
    rep = {}
    for key, pm in cell_pm.items():
        for m in C.PAIRWISE_METRICS:
            vec = np.asarray([pm[p][m] for p in C.PARTICIPANTS], dtype=np.float64)
            rep[(key, m)] = vec[idx].mean(axis=1)
    contrast_pairs = [("E", "F"), ("F", "C"), ("F", "A"), ("E", "A"), ("E", "C")]
    contrast_names = {("E", "F"): "E_minus_F", ("F", "C"): "F_minus_C",
                      ("F", "A"): "F_minus_A", ("E", "A"): "E_minus_A", ("E", "C"): "E_minus_C"}
    contrasts = {}
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for target, base in contrast_pairs:
                    name = f"{contrast_names[(target, base)]}_{cond}_T{trep}_S{srep}"
                    obj_m = {}
                    for m in C.PAIRWISE_METRICS:
                        kT = ((cond, trep, srep, target), m)
                        kB = ((cond, trep, srep, base), m)
                        vT = np.asarray([cell_pm[kT[0]][p][m] for p in C.PARTICIPANTS], dtype=np.float64)
                        vB = np.asarray([cell_pm[kB[0]][p][m] for p in C.PARTICIPANTS], dtype=np.float64)
                        diff = vT - vB
                        rep_diff = rep[kT] - rep[kB]
                        ci_low, ci_high = np.quantile(rep_diff, [0.025, 0.975], method="linear")
                        obj_m[m] = {
                            "diff_mean": float(np.mean(diff)),
                            "ci95_low": float(ci_low), "ci95_high": float(ci_high),
                            "positive": int(np.sum(rep_diff > 0.0)),
                            "negative": int(np.sum(rep_diff < 0.0)),
                            "zero": int(np.sum(rep_diff == 0.0)),
                            "draws": int(C.BOOTSTRAP_DRAWS),
                            "a_mean": float(np.mean(vT)), "b_mean": float(np.mean(vB)),
                            "analysis_status": "exploratory_shared_index_bootstrap",
                        }
                    contrasts[name] = {
                        "condition_key": cond, "teacher_representation": trep,
                        "student_representation": srep, "contrast": contrast_names[(target, base)],
                        "terms": [{"arm": target, "coef": 1.0}, {"arm": base, "coef": -1.0}],
                        "metrics": obj_m,
                        "analysis_status": "exploratory_shared_index_bootstrap",
                        "bootstrap": {
                            "draws": C.BOOTSTRAP_DRAWS, "shared_indices_hash": idx_hash,
                            "rng_base": C.SHARED_BOOTSTRAP_BASE,
                        },
                    }
    # Identity checks point and replicate
    max_point_EA = max_point_EC = max_rep_EA = max_rep_EC = 0.0
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for m in C.PAIRWISE_METRICS:
                    nEF = f"E_minus_F_{cond}_T{trep}_S{srep}"
                    nFC = f"F_minus_C_{cond}_T{trep}_S{srep}"
                    nFA = f"F_minus_A_{cond}_T{trep}_S{srep}"
                    nEA = f"E_minus_A_{cond}_T{trep}_S{srep}"
                    nEC = f"E_minus_C_{cond}_T{trep}_S{srep}"
                    pEA = contrasts[nEA]["metrics"][m]["diff_mean"]
                    pRHS_A = contrasts[nEF]["metrics"][m]["diff_mean"] + contrasts[nFA]["metrics"][m]["diff_mean"]
                    pEC = contrasts[nEC]["metrics"][m]["diff_mean"]
                    pRHS_C = contrasts[nEF]["metrics"][m]["diff_mean"] + contrasts[nFC]["metrics"][m]["diff_mean"]
                    max_point_EA = max(max_point_EA, abs(pEA - pRHS_A))
                    max_point_EC = max(max_point_EC, abs(pEC - pRHS_C))
                    rEA = rep[((cond, trep, srep, "E"), m)] - rep[((cond, trep, srep, "A"), m)]
                    rRHS_A = ((rep[((cond, trep, srep, "E"), m)] - rep[((cond, trep, srep, "F"), m)]) +
                              (rep[((cond, trep, srep, "F"), m)] - rep[((cond, trep, srep, "A"), m)]))
                    rEC = rep[((cond, trep, srep, "E"), m)] - rep[((cond, trep, srep, "C"), m)]
                    rRHS_C = ((rep[((cond, trep, srep, "E"), m)] - rep[((cond, trep, srep, "F"), m)]) +
                              (rep[((cond, trep, srep, "F"), m)] - rep[((cond, trep, srep, "C"), m)]))
                    max_rep_EA = max(max_rep_EA, float(np.max(np.abs(rEA - rRHS_A))))
                    max_rep_EC = max(max_rep_EC, float(np.max(np.abs(rEC - rRHS_C))))
    # Historical CIs preserved (copy exact objects from PB-R1D/E public results)
    hist_r1d = C.load_json(os.path.join(C.PUBLIC_ROOT, "PB_R1D_RESULTS.json"))
    hist_r1e = C.load_json(os.path.join(C.PUBLIC_ROOT, "PB_R1E_RESULTS.json"))
    historical_cis = {}
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for nm in ("E_minus_A", "E_minus_C"):
                    name = f"{nm}_{cond}_T{trep}_S{srep}"
                    if name in hist_r1d["contrasts"]:
                        historical_cis[name] = {
                            "source": "PB_R1D_RESULTS.json",
                            "metrics": {m: hist_r1d["contrasts"][name]["metrics"][m]
                                        for m in C.PAIRWISE_METRICS if m != "pairwise_auroc"},
                        }
                for nm in ("E_minus_F", "F_minus_C", "F_minus_A"):
                    name = f"{nm}_{cond}_T{trep}_S{srep}"
                    if name in hist_r1e["contrasts"]:
                        historical_cis[name] = {
                            "source": "PB_R1E_RESULTS.json",
                            "metrics": {m: hist_r1e["contrasts"][name]["metrics"][m]
                                        for m in C.PAIRWISE_METRICS if m != "pairwise_auroc"},
                        }
    # Add pairwise_auroc to historical CIs? Historical did not compute it; leave absent and mark new.
    results = {
        "schema": "pbr2a-pairwise-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "accepted_worker_protocol_sha256": sorted(allowed_worker_shas),
        "base_head": proto["base_head"],
        "stage": "PB-R2A Task 2 omitted pairwise foreground AUROC diagnostics and shared-index identities",
        "analysis_status": "all pairwise_auroc and shared-index bootstrap analyses exploratory",
        "definitions": {
            "pairwise_auroc": "For participant p in rotation r and foreground pair a<b (classes 1..18), restrict eval rows with y in {a,b}, require both labels; score=raw z_a-z_b; positive=a; tie-aware Mann-Whitney AUROC with 0.5 ties; average valid pairs within participant/rotation before participant averaging.",
            "pairwise_metrics_set": C.PAIRWISE_METRICS,
            "historical_cis_preserved": "E-A/E-C copied unchanged from PB_R1D_RESULTS.json; E-F/F-C/F-A copied unchanged from PB_R1E_RESULTS.json",
            "shared_bootstrap": {
                "draws": C.BOOTSTRAP_DRAWS, "rng_base": C.SHARED_BOOTSTRAP_BASE,
                "indices_shape": [int(idx.shape[0]), int(idx.shape[1])],
                "indices_sha256": idx_hash,
                "resample": "one fixed 10,000 x 17 participant index matrix shared across all metrics, cells and contrasts; replicate contrast = replicate(target)-replicate(baseline); percentile 2.5/97.5",
            },
            "A_C_F_invariance": "C and F alter only class-0 logit, so foreground logits/pairwise differences/raw pairwise scores/AUROCs are exact identical including ties.",
            "primary_diagnostic": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER,
                                   "student": C.PRIMARY_STUDENT,
                                   "contrasts": [f"E_minus_A_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                                                 f"E_minus_F_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                                                 f"F_minus_A_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                                                 f"F_minus_C_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}",
                                                 f"E_minus_C_{C.PRIMARY_CONDITION}_T{C.PRIMARY_TEACHER}_S{C.PRIMARY_STUDENT}"]},
        },
        "invariance_checks": {
            "all_A_C_F_exact": bool(invariance_all and max_auc_ACF == 0.0),
            "max_foreground_abs_diff_C": float(max_fg_diff),
            "max_foreground_abs_diff_F": float(max_pair_diff),
            "max_abs_pairwise_auc_diff_F": float(max_auc_diff_F),
            "max_abs_pairwise_auc_ACF_diff": float(max_auc_ACF),
            "tie_pairs_checked_A_total": int(tie_pairs_total),
        },
        "identity_checks": {
            "E_minus_A_equals_E_minus_F_plus_F_minus_A_point_max_abs": float(max_point_EA),
            "E_minus_C_equals_E_minus_F_plus_F_minus_C_point_max_abs": float(max_point_EC),
            "E_minus_A_equals_E_minus_F_plus_F_minus_A_replicate_max_abs": float(max_rep_EA),
            "E_minus_C_equals_E_minus_F_plus_F_minus_C_replicate_max_abs": float(max_rep_EC),
        },
        "coverage": coverage,
        "cell_aggregate": cell_agg,
        "contrasts": contrasts,
        "historical_cis_preserved": historical_cis,
        "limitations": [
            "All new pairwise AUROC and shared-index bootstrap analyses are exploratory.",
            "Coverage depends only on which foreground label pairs both appear in eval participant labels; it is identical across model cells/arms.",
            "Historical PB-R1D/PB-R1E result files are unchanged; new bootstrap indices are independent of historical keys and therefore new CIs are not expected to equal historical CIs.",
        ],
    }
    C.save_json_atomic(OUT, results)
    # CSV table for pairwise contrasts and cell summaries
    cols = ["record_type", "condition_key", "teacher_representation", "student_representation",
            "arm", "contrast", "metric", "mean", "diff_mean", "ci95_low", "ci95_high",
            "positive", "negative", "zero", "analysis_status"]
    rows = []
    for cond in C.CONDITIONS:
        for trep in C.TEACHERS:
            for srep in C.STUDENTS:
                for arm in C.ARMS_PAIRWISE:
                    for m in C.PAIRWISE_METRICS:
                        st = cell_agg[cond][trep][srep][arm]["metrics"][m]
                        rows.append({"record_type": "cell_metric", "condition_key": cond,
                                     "teacher_representation": trep, "student_representation": srep,
                                     "arm": arm, "contrast": "", "metric": m,
                                     "mean": st["mean"], "diff_mean": "", "ci95_low": "",
                                     "ci95_high": "", "positive": "", "negative": "", "zero": "",
                                     "analysis_status": "historical_cell_with_exploratory_pairwise"})
    for name, obj in contrasts.items():
        for m in C.PAIRWISE_METRICS:
            st = obj["metrics"][m]
            rows.append({"record_type": "contrast", "condition_key": obj["condition_key"],
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "arm": "",
                         "contrast": name, "metric": m, "mean": st["a_mean"],
                         "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"],
                         "ci95_high": st["ci95_high"], "positive": st["positive"],
                         "negative": st["negative"], "zero": st["zero"],
                         "analysis_status": "exploratory_shared_index_bootstrap"})
    with open(CSV_OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(json.dumps({"results": OUT, "bytes": os.path.getsize(OUT),
                      "csv": CSV_OUT, "csv_rows": len(rows),
                      "summary_identity_rep": results["identity_checks"],
                      "invariance": results["invariance_checks"],
                      "coverage_mean": coverage["valid_pair_fraction_mean"],
                      "wall_s": time.perf_counter() - t0}, indent=2))


if __name__ == "__main__":
    main()
