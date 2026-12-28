#!/usr/bin/env python3
"""PB-R2A Task 4 sufficient-statistic aggregate and audit."""
from __future__ import annotations

import csv
import json
import math
import os
import time

import numpy as np

import pbr2a_common as C

OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_SUFFICIENT_STATISTICS.json")
CSV_OUT = os.path.join(C.PUBLIC_ROOT, "CMJ_PBR2A_SUFFICIENT_STATISTICS.csv")


def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "min": float(np.min(a)), "max": float(np.max(a)), "n": int(len(a))}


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
    rows = []
    synthetic = None
    existing = None
    rot_runtime = []
    for r in range(C.N_ROTATIONS):
        rd = C.load_json(os.path.join(C.PBR2A_PRIVATE, "sufficient", f"rot{r}.json"))
        if rd.get("protocol_sha256") not in allowed_worker_shas or int(rd.get("rotation", -1)) != r:
            raise RuntimeError(f"sufficient rotation metadata mismatch {r}")
        rows.extend(rd["rows"])
        rot_runtime.append(rd["runtime"])
        if r == 0:
            synthetic = rd["synthetic_tests"]
            existing = rd["existing_cell_checks"]
    if len(rows) != 17 * 4 * 2 * 2:
        raise RuntimeError(f"bad sufficient row count {len(rows)}")
    scalar_fields = [
        "mu_q_abs_max", "mu_q_l1", "mu_q_l2", "mu_q_total_variation",
        "mu_q_norm_l2", "mu_q_relative_l2",
        "S_orig_fro", "S_corr_fro", "S_diff_fro", "S_diff_max_abs",
        "S_relative_fro_diff", "S_effective_rank_orig_energy", "S_effective_rank_corr_energy",
        "S_effective_rank_diff_energy", "S_effective_rank_orig_entropy",
        "S_effective_rank_corr_entropy", "S_effective_rank_diff_entropy",
        "S_rank_orig", "S_rank_corr", "S_rank_diff", "M_diff_fro", "M_relative_fro_diff",
        "M_identity_max_abs_diff_orig", "M_identity_max_abs_diff_corr",
    ]
    grouped = {}
    for row in rows:
        key = (row["condition_key"], row["teacher_representation"], row["student_representation"])
        grouped.setdefault(key, []).append(row)
    cell_summary = {}
    for key, recs in sorted(grouped.items()):
        cond, trep, srep = key
        obj = {"n_rotations": len(recs), "metrics": {}}
        for f in scalar_fields:
            obj["metrics"][f] = _stats([x[f] for x in recs])
        for prefix in ("orig", "corr", "diff"):
            sv = np.asarray([x[f"S_singular_values_{prefix}"] for x in recs], dtype=np.float64)
            obj[f"singular_values_mean_{prefix}"] = [float(x) for x in np.mean(sv, axis=0)]
            obj[f"singular_values_std_{prefix}"] = [float(x) for x in np.std(sv, axis=0, ddof=1)]
        cell_summary.setdefault(cond, {}).setdefault(trep, {})[srep] = obj
    global_summary = {f: _stats([x[f] for x in rows]) for f in scalar_fields}
    # Ranges and primary-condition summary
    primary_rows = [x for x in rows if x["condition_key"] == C.PRIMARY_CONDITION
                    and x["teacher_representation"] == C.PRIMARY_TEACHER
                    and x["student_representation"] == C.PRIMARY_STUDENT]
    audit = {
        "independent_modality_pool_terms": {
            "mu_x": {
                "independent_pool_possible": True,
                "terms": "sample mean of student IMU features X",
                "requirements": "exchangeability/representativeness of the unpaired IMU-only pool for the target anchor/query X distribution; no labels required",
            },
            "mu_q": {
                "independent_pool_possible": "conditional_only",
                "terms": "mean teacher probability vector Q on anchor/query rows",
                "requirements": "requires teacher outputs on the target query distribution; using video-labeled/source pools additionally requires calibration/domain exchangeability and target shift assumptions",
            },
            "S_and_M": {
                "independent_pool_possible": False,
                "terms": "S=(Q-mu_q)^T(X-mu_x)/n is a joint cross-covariance between teacher probabilities and student IMU features; M=mu_q mu_x^T+S",
                "requirements": "requires paired anchor rows (same observations for Q and X) or a valid transport/alignment model; independent modality pools would imply zero cross-covariance, which is generally false for aligned anchor windows",
            },
        },
        "assumptions_required": [
            "Anchor query distribution used to compute mu_x/mu_q/M must match the target transfer/evaluation distribution for the sufficient-statistic objective to equal the target objective.",
            "Teacher probabilities Q must be calibrated/probability-simplex valid on the same rows as X; teacher preprocessing/normalization provenance and source class weights affect Q.",
            "Independent-pool substitution for S would require cross-modality independence or explicit transport; it is not justified by separate IMU-only and video-only pools.",
        ],
        "support_and_feasibility": {
            "objective_defined": "The sufficient-statistic objective is exactly defined for any finite W,b and any moments mu_x,mu_q,M arising from valid rows.",
            "moment_feasibility": "Not every arbitrary (mu_q,M) is realizable by row-valid Q in the simplex paired with X; moment substitution preserves only the linear cross-moment M and mean mu_q, not higher-order/class-conditional structure, row constraints or nonlinear softmax behavior.",
            "shift_sensitivity": "Corrected teacher targets change mu_q and S relative to original targets; magnitudes are quantified below, so a moment surrogate could mask genuine distribution shifts and cannot be interpreted as causal isolation from E-F.",
        },
        "distribution_mismatch_risks": [
            "Only 3 paired-anchor participants per rotation; moments depend on rotation roles and repeated rotations reuse the same participants.",
            "Teacher original-vs-corrected change is largely a class-0 probability shift plus feature-dependent cross-moment change; evaluating on disjoint eval participants can shift both mu_x and teacher target distribution.",
            "No moment substitution is applied to real outcomes in PB-R2A; all analyses are feasibility diagnostics.",
            "E-F feature-weight contrasts are not causally identified by these sufficient statistics; F uses frozen A weights and full-class offsets.",
        ],
    }
    results = {
        "schema": "pbr2a-sufficient-statistics-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": proto_sha,
        "accepted_worker_protocol_sha256": sorted(allowed_worker_shas),
        "base_head": proto["base_head"],
        "stage": "PB-R2A Task 4 exact sufficient-statistic feasibility",
        "definitions": {
            "mu_x": "mean(X, axis=rows)",
            "mu_q": "mean(Q, axis=rows)",
            "S": "(Q-mu_q)^T (X-mu_x)/n",
            "M": "mu_q mu_x^T + S = Q^T X / n",
            "normalized_objective": "lambda/2 ||W||_F^2 + mean_i LSE(X_i W^T + b) - <W,M> - b^T mu_q",
            "ordinary_normalized_objective": "lambda/2 ||W||_F^2 + mean_i CE(Q_i, softmax(X_i W^T+b))",
            "regularization_relation": "historical objective 0.5||W||^2 + C sum CE divided by C*n gives lambda=1/(C*n); C=1 gives lambda=1/n",
            "effective_rank_definitions": {
                "energy_participation_ratio": "(sum s_i^2)^2 / sum s_i^4",
                "entropy_effective_rank": "exp(-sum p_i log p_i), p_i=s_i/sum s_i over positive singular values",
            },
            "primary": {"condition": C.PRIMARY_CONDITION, "teacher": C.PRIMARY_TEACHER,
                        "student": C.PRIMARY_STUDENT},
        },
        "synthetic_checks": synthetic,
        "existing_wear_cell_checks": existing,
        "global_summary": global_summary,
        "primary_cell_summary": {
            "n_rotations": len(primary_rows),
            "metrics": {f: _stats([x[f] for x in primary_rows]) for f in scalar_fields},
        },
        "cell_summary": cell_summary,
        "independent_pool_and_feasibility_audit": audit,
        "summaries": {
            "n_per_rotation_rows": 16,
            "n_total_rows": len(rows),
            "max_mu_q_total_variation": float(max(x["mu_q_total_variation"] for x in rows)),
            "max_S_relative_fro_diff": float(max(x["S_relative_fro_diff"] for x in rows)),
            "mean_S_relative_fro_diff": float(np.mean([x["S_relative_fro_diff"] for x in rows])),
            "mean_effective_rank_orig": float(np.mean([x["S_effective_rank_orig_energy"] for x in rows])),
            "mean_effective_rank_corr": float(np.mean([x["S_effective_rank_corr_energy"] for x in rows])),
            "max_M_identity_diff": float(max(max(x["M_identity_max_abs_diff_orig"],
                                                x["M_identity_max_abs_diff_corr"]) for x in rows)),
            "rotation_runtime_cpu_s_sum": float(sum(x["cpu_s"] for x in rot_runtime)),
            "rotation_runtime_wall_s_sum": float(sum(x["wall_s"] for x in rot_runtime)),
        },
        "limitations": [
            "Task 4 is a mathematical/feasibility audit only; no new transfer algorithm or moment substitution on real outcomes was implemented.",
            "Sufficient-statistic invariance preserves only mu_q and M; it does not claim causal isolation from E-F.",
            "Representative existing-cell checks cover rotation 0 with four cell variants; they are not an exhaustive retraining comparison.",
        ],
    }
    C.save_json_atomic(OUT, results)
    cols = ["rotation", "condition_key", "teacher_representation", "student_representation",
            "n_anchor_rows", "n_features", "mu_q_abs_max", "mu_q_l1", "mu_q_l2",
            "mu_q_total_variation", "mu_q_relative_l2", "S_orig_fro", "S_corr_fro",
            "S_diff_fro", "S_diff_max_abs", "S_relative_fro_diff",
            "S_effective_rank_orig_energy", "S_effective_rank_corr_energy",
            "S_effective_rank_diff_energy", "S_effective_rank_orig_entropy",
            "S_effective_rank_corr_entropy", "S_effective_rank_diff_entropy",
            "S_rank_orig", "S_rank_corr", "S_rank_diff",
            "M_diff_fro", "M_relative_fro_diff",
            "S_singular_values_orig_top5", "S_singular_values_corr_top5",
            "S_singular_values_diff_top5"]
    with open(CSV_OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {k: r[k] for k in cols if k in r}
            for pre in ("orig", "corr", "diff"):
                key = f"S_singular_values_{pre}_top5"
                out[key] = ";".join(f"{x:.6g}" for x in r[f"S_singular_values_{pre}"][:5])
            w.writerow(out)
    print(json.dumps({"results": OUT, "bytes": os.path.getsize(OUT),
                      "csv": CSV_OUT, "csv_rows": len(rows),
                      "summaries": results["summaries"],
                      "wall_s": time.perf_counter() - t0}, indent=2))


if __name__ == "__main__":
    main()
