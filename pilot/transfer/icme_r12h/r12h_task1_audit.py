#!/usr/bin/env python3
"""ICME-R12H Task 1: deterministic teacher recoverability and known-risk references.

Uses only synthetic targets built from authorized frozen ds007216 feature caches.
No real fMRI target is loaded. No allocation preference is assumed: recoverability
is measured against feature-latent spans, and known-risk oracle references average
equally over the 13 evaluation participants and all 23 participants' population
common-reference variance using 20 deterministic reference residual draws.
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402
import r12h_engine as eng  # noqa: E402
import r12h_generator as gen  # noqa: E402


def _projection_r2(S: np.ndarray, L: np.ndarray, mapping: str) -> float:
    """Mean centered ROI R² of projecting signal onto feature-latent span.

    Shared mapping uses one global span. Participant-varying mapping uses a
    participant-specific span (targets were generated with participant-varying
    B_i on each participant's selected feature latent columns).
    """
    S3 = np.asarray(S, dtype=np.float64).reshape(rc.N_PARTICIPANTS, rc.FRAMES, rc.Q_ROIS)
    L3 = np.asarray(L, dtype=np.float64)
    k = int(L3.shape[-1])
    L3 = L3.reshape(rc.N_PARTICIPANTS, rc.FRAMES, k)
    if mapping == "participant_varying":
        vals = []
        for pi in range(rc.N_PARTICIPANTS):
            s = S3[pi]
            l = L3[pi]
            A = np.concatenate([np.ones((rc.FRAMES, 1), dtype=np.float64), l], axis=1)
            Q, _ = np.linalg.qr(A, mode="reduced")
            shat = Q @ (Q.T @ s)
            resid = s - shat
            s0 = s - s.mean(axis=0, keepdims=True)
            sst = np.sum(s0 * s0, axis=0); sse = np.sum(resid * resid, axis=0)
            vals.append(np.where(sst <= 1e-30, 0.0, 1.0 - sse / sst))
        return float(np.mean(np.stack(vals, axis=0)))
    S2 = S3.reshape(-1, rc.Q_ROIS)
    L2 = L3.reshape(-1, k)
    A = np.concatenate([np.ones((L2.shape[0], 1), dtype=np.float64), L2], axis=1)
    Q, _ = np.linalg.qr(A, mode="reduced")
    shat = Q @ (Q.T @ S2)
    resid = S2 - shat
    S0 = S2 - S2.mean(axis=0, keepdims=True)
    sst = np.sum(S0 * S0, axis=0); sse = np.sum(resid * resid, axis=0)
    r2 = np.where(sst <= 1e-30, 0.0, 1.0 - sse / sst)
    return float(np.mean(r2))


def main() -> int:
    bundle = gen.load_bundle()
    feats = bundle["features"]
    signals = gen.build_teacher_signals(feats)
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # Deterministic reconstruction of feature latent spans from documented seeds/equations
    latent_spans = {}
    for rep in rc.REPS:
        d = int(feats[rep].shape[2])
        for family in ("planted", "common"):
            rng = np.random.default_rng(rc.seed63(f"r12h-teacher-cols|{family}|{rep}"))
            cols = rng.choice(d, size=rc.TEACHER_K, replace=False)
            L = gen._feature_latent(feats[rep], cols)
            latent_spans[(rep, family)] = L
    # Signal invariants
    for key, S in sorted(signals.items()):
        rms = float(np.sqrt(np.mean(S ** 2)))
        tmean = float(np.max(np.abs(S.mean(axis=1))))
        check(f"unit_rms|{key}", abs(rms - 1.0) <= 1e-9, {"rms": rms})
        check(f"temporal_demean|{key}", tmean <= 1e-10, {"max_abs_temporal_mean": tmean})
    # Recoverability matrix: projection of each teacher onto each representation's
    # planted/common latent span, and union latent span.
    recoverability = []
    for teacher in rc.TEACHERS:
        for mapping in rc.MAPPINGS:
            key = rc.signal_key(teacher, mapping)
            S = signals[key]
            entry = {"teacher": teacher, "mapping": mapping, "rep_r2": {}}
            union_parts = []
            for rep in rc.REPS:
                fam_use = "common" if teacher == "common_balanced" else "planted"
                L = latent_spans[(rep, fam_use)]
                r2 = _projection_r2(S, L, mapping)
                entry["rep_r2"][rep] = r2
            for rep in rc.REPS:
                fam = "common" if teacher == "common_balanced" else "planted"
                L = latent_spans[(rep, fam)]
                union_parts.append(L)
            U = np.concatenate(union_parts, axis=2)
            entry["union_r2"] = _projection_r2(S, U, mapping)
            recoverability.append(entry)
            if teacher == "C1_planted":
                check(f"recover_C1_planted|{mapping}", entry["rep_r2"]["C1"] >= 0.999999,
                      {"r2": entry["rep_r2"]["C1"]})
            elif teacher == "F1_planted":
                check(f"recover_F1_planted|{mapping}", entry["rep_r2"]["F1"] >= 0.999999,
                      {"r2": entry["rep_r2"]["F1"]})
            else:
                check(f"recover_common_union|{mapping}", entry["union_r2"] >= 0.999999,
                      {"union_r2": entry["union_r2"]})
    # Global signal rank checks
    rank_info = {}
    for key, S in sorted(signals.items()):
        X = S.reshape(rc.N_PARTICIPANTS * rc.FRAMES, rc.Q_ROIS)
        sv = np.linalg.svd(X, compute_uv=False)
        rank = int(np.sum(sv > 1e-10 * max(sv[0], 1e-30)))
        rank_info[key] = rank
        if key.endswith("|shared"):
            if "common_balanced" in key:
                check("rank_common_shared", rank <= 16, {"rank": rank})
            else:
                check(f"rank_planted_shared|{key}", rank <= 4, {"rank": rank})
    # Residual covariance checks
    Rt, Rr = gen.residual_covariances()
    check("residual_time_diag", float(np.max(np.abs(np.diag(Rt) - 1.0))) <= 1e-12,
          {"max_diag_err": float(np.max(np.abs(np.diag(Rt) - 1.0)))})
    check("residual_time_ar1", abs(float(Rt[0, 1]) - rc.CORR_PHI) <= 1e-12,
          {"lag1": float(Rt[0, 1])})
    off_roi = Rr[~np.eye(rc.Q_ROIS, dtype=bool)]
    check("residual_roi_equicorr", float(np.max(np.abs(off_roi - rc.CORR_ROI_RHO))) <= 1e-12,
          {"max_offdiag_err": float(np.max(np.abs(off_roi - rc.CORR_ROI_RHO)))})
    # Deterministic minimal residual draws for known-risk oracle reference (20 draws)
    DREF = 20
    draws = {
        "correlated": gen.generate_residual_draws("correlated", DREF, "reference")[:DREF],
        "iid": gen.generate_residual_draws("iid", DREF, "reference")[:DREF],
    }
    eval_idx = bundle["eval_indices"]
    risk_rows = []
    for cond in rc.CONDITIONS:
        S = None if cond["teacher"] is None else signals[rc.signal_key(cond["teacher"], cond["mapping"])]
        Earr = draws[cond["residual"]]
        rms = []
        for d in range(DREF):
            E = Earr[d]
            Y = float(cond["c_e"]) * E + (0.0 if S is None else float(cond["c_s"]) * S)
            # Population common-reference variance from all 23 participants (no allocation preference)
            V = Y.reshape(rc.N_PARTICIPANTS * rc.FRAMES, rc.Q_ROIS).var(axis=0, ddof=0)
            ybar = Y.reshape(-1, rc.Q_ROIS).mean(axis=0)
            P_oracle = np.zeros_like(Y) if S is None else float(cond["c_s"]) * S
            Yev = Y[eval_idx]
            Pev = P_oracle[eval_idx]
            zero = np.mean(((Yev ** 2).mean(axis=1)) / V[None, :])
            tm = np.mean((((Yev - ybar[None, None, :]) ** 2).mean(axis=1)) / V[None, :])
            ora = np.mean((((Yev - Pev) ** 2).mean(axis=1)) / V[None, :])
            rms.append((zero, tm, ora))
        arr = np.asarray(rms)
        row = {
            "condition": cond["name"], "teacher": cond["teacher"] or "null",
            "mapping": cond["mapping"], "residual": cond["residual"],
            "snr_stratum": cond["snr_stratum"], "snr": float(cond["snr"]),
            "n_ref_draws": DREF,
            "zero_nmse_mean": float(arr[:, 0].mean()),
            "trainmean_nmse_mean": float(arr[:, 1].mean()),
            "oracle_signal_predictor_nmse_mean": float(arr[:, 2].mean()),
            "oracle_improvement_zero_mean": float(arr[:, 0].mean() - arr[:, 2].mean()),
            "oracle_improvement_trainmean_mean": float(arr[:, 1].mean() - arr[:, 2].mean()),
        }
        risk_rows.append(row)
        if cond["snr"] > 0:
            check(f"oracle_improves_zero|{cond['name']}",
                  row["oracle_improvement_zero_mean"] > 0.0,
                  {"improvement": row["oracle_improvement_zero_mean"]})
            check(f"oracle_improves_trainmean|{cond['name']}",
                  row["oracle_improvement_trainmean_mean"] > 0.0,
                  {"improvement": row["oracle_improvement_trainmean_mean"]})
        else:
            check(f"null_oracle_equals_zero|{cond['name']}",
                  abs(row["oracle_improvement_zero_mean"]) <= 1e-12,
                  {"abs_diff": abs(row["oracle_improvement_zero_mean"])})
    n_pass = int(sum(c["ok"] for c in checks))
    out = {
        "schema": "icme-r12h-task1-teacher-recoverability-v1",
        "stage": rc.STAGE, "created_utc": rc.now_utc(),
        "n_checks": len(checks), "n_pass": n_pass, "n_fail": len(checks) - n_pass,
        "status": "PASS" if n_pass == len(checks) else "FAIL",
        "checks": checks,
        "recoverability": recoverability,
        "signal_ranks": rank_info,
        "oracle_risk_reference": risk_rows,
        "notes": [
            "All targets are synthetic and built solely from frozen ds007216 feature geometry.",
            "Recoverability R² projects each teacher signal onto deterministic feature-latent spans.",
            "Oracle risk reference is population-level (all 23 participants for V/training mean, 13 eval participants) with 20 deterministic reference draws; no allocation was selected.",
        ],
    }
    out_path = HERE / "R12H_TASK1_TEACHER_AUDIT.json"
    rc.write_json(out_path, out)
    md = []
    md.append("# ICME-R12H Task 1 — Teacher Recoverability and Known-Risk References\n")
    md.append(f"- Status: **{out['status']}** ({n_pass}/{len(checks)} checks).\n")
    md.append("- Synthetic targets only; no real fMRI target values used; no allocation preference assumed.\n")
    md.append("\n## Feature-latent recoverability R² (mean centered ROI R², 23 participants × 120 frames)\n")
    md.append("| Teacher | Mapping | C1 | C2 | F1 | F2 | Union |\n|---|---|---:|---:|---:|---:|---:|\n")
    for r in recoverability:
        rr = r["rep_r2"]
        md.append(f"| {r['teacher']} | {r['mapping']} | {rr['C1']:.6f} | {rr['C2']:.6f} | {rr['F1']:.6f} | {rr['F2']:.6f} | {r['union_r2']:.6f} |\n")
    md.append("\n## Oracle known-risk reference (population; 20 deterministic reference draws)\n")
    md.append("| Condition | Zero NMSE | Training-mean NMSE | Oracle signal-predictor NMSE | Oracle improvement vs zero | vs train-mean |\n|---|---:|---:|---:|---:|---:|\n")
    for r in risk_rows:
        md.append(f"| {r['condition']} | {r['zero_nmse_mean']:.6f} | {r['trainmean_nmse_mean']:.6f} | "
                  f"{r['oracle_signal_predictor_nmse_mean']:.6f} | {r['oracle_improvement_zero_mean']:.6f} | "
                  f"{r['oracle_improvement_trainmean_mean']:.6f} |\n")
    (HERE / "R12H_TASK1_TEACHER_AUDIT.md").write_text("".join(md), encoding="utf-8")
    print(f"Task1 audit {out['status']} {n_pass}/{len(checks)}")
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
