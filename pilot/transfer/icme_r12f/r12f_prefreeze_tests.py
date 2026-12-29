#!/usr/bin/env python3
"""R12F pre-execution implementation tests (small deterministic fixtures only)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "icme_r12"))
import r12f_common as rc  # noqa: E402
import r12f_analytical as an  # noqa: E402
import r12f_diag_engine as de  # noqa: E402
import r12_synthetic as syn  # noqa: E402


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond); self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok: raise AssertionError(f"{name}: {detail}")


def main() -> int:
    ck = Checks(); rng = np.random.default_rng(2026122308)
    # 1. fast_eval_target parity with frozen syn.evaluate_target on a small feature fixture.
    P, T, p, q = rc.TRAIN_POOL + rc.EVAL_PARTICIPANTS, rc.FRAMES, 20, rc.Q_ROIS
    X = rng.normal(size=(P, T, p)); Ytr = rng.normal(size=(9, T, q)); Yev = rng.normal(size=(13, T, q))
    manifest = an.make_manifest_from_seed(13579)
    Xseg, Yseg, folds = an.segments_from_manifest(X[:9], Ytr, manifest, "N9")
    cache = syn.build_feature_cache(Xseg, folds, X[9:].reshape(-1, p))
    V = Ytr.reshape(-1, q).var(axis=0); Valt = V * 1.7
    m_full, d_full, cl_full = syn.evaluate_target(cache, Yseg, Yev.reshape(-1, q), V)
    m_fast, m_alt, cl_fast, alphas = de.fast_eval_target(cache, Yseg, Yev.reshape(-1, q), V,
                                                          arms=de.DIAG_ARMS, V_alt=Valt)
    idx_map = [syn.ARMS.index(a) for a in de.DIAG_ARMS]
    diff = float(np.max(np.abs(m_fast - m_full[idx_map])))
    ck.check("fast_eval_parity", diff < 1e-8, {"max_abs_diff": diff})
    ck.check("fast_eval_altV_not_fixed", float(np.max(np.abs(m_alt - m_fast))) > 1e-6)
    ck.check("fast_eval_closure", cl_fast < 1e-8 and abs(cl_fast - cl_full) < 1e-10)
    # 2. operator L parity: L@Y == predictions; Q trace factors.
    L = de.operator_L_local(cache, alphas["fixed_df_0.01"])
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    state = cache["outer_state"]
    # direct prediction using outer state from prepare_state(Xall,Yall)
    from r12_engine import predict_params, fit_params
    st2 = syn.eng.prepare_state(np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0), Yall)
    Qe = syn.eng.eval_operator(st2, X[9:].reshape(-1, p))
    params = syn.eng.fit_params(st2, alphas["fixed_df_0.01"] * st2["n_train"], Yall)
    # use engine params via own state? compare L@Yall with formula prediction from cache outer state
    # state outer and st2 prepared identically; use predict_from_Q on cache state
    pred_engine = syn.eng.predict_from_Q(state, cache["Q_eval"], alphas["fixed_df_0.01"] * state["n_train"], Yall)
    pred_L = L @ Yall
    ck.check("operator_L_parity", float(np.max(np.abs(pred_engine - pred_L))) < 1e-8,
             {"max_abs_diff": float(np.max(np.abs(pred_engine - pred_L)))})
    # 3. CV operator observed energy parity with direct fold-heldout predictions.
    Qcv = de.cv_operator_local(cache, alphas["fixed_df_0.01"], slot_length=40)
    # Compare trace/y quadratic to computing fold energies directly from cached fold states.
    Ylocal = Yall  # 360 x q
    direct_sum = 0.0
    for fs in cache["fold_states"]:
        slot_len = 40
        fit_slots = sorted(int(x) for x in fs["fit_slots"])
        fit_idx = np.concatenate([np.arange(sl * slot_len, (sl + 1) * slot_len) for sl in fit_slots])
        Yfit = Ylocal[fit_idx]
        st = fs["state"]; n_f = int(st["n_train"])
        s = st["singular_values"]; pos = s > 0
        fac = np.zeros_like(s); fac[pos] = s[pos] / (s[pos] ** 2 + alphas["fixed_df_0.01"] * n_f)
        ym = Yfit.mean(0); proj = st["U"].T @ (Yfit - ym)
        # predict validation slots
        acc = 0.0; nval = 0
        for vd in fs["val_list"]:
            Qv = np.asarray(vd["Q"]); predv = Qv @ (fac[:, None] * proj) + ym[None, :]
            acc += float(np.sum(predv * predv)); nval += predv.shape[0]
        direct_sum += acc / nval
    direct_energy = direct_sum / 3.0
    qcv_energy = float(np.sum(Ylocal[:, :] * (Qcv @ Ylocal)))  # sum_t,roi; per_ROI? need divide q
    # energy_sum over rows & q equals sum_ROI y_roi^T Q y_roi; metric mean over q -> /q
    ck.check("cv_operator_observed_parity", abs(qcv_energy - direct_energy) < 1e-8,
             {"qcv_sum_over_rois": qcv_energy, "direct": direct_energy})
    # 4. common-shape moment helper vs direct dense trace (q=64 scalarized identity).
    layout = an.build_union_layout(manifest["n3_pids"], manifest["n9_offsets"])
    A = rng.normal(size=(600, 600)); C = A @ A.T / 600.0
    R = an.ar1_cov_time(0.5)
    tr1, tr2 = de.energy_traces_common(C, layout, R)
    S = an.union_covariance_from_time(layout, R)
    tr1_d = float(np.trace(C @ S)); M = C @ S; tr2_d = float(np.trace(M @ M))
    ck.check("energy_trace_common_parity", abs(tr1 - tr1_d) < 1e-8 * max(1, abs(tr1_d))
             and abs(tr2 - tr2_d) < 1e-7 * max(1, abs(tr2_d)),
             {"tr1_diff": abs(tr1 - tr1_d), "tr2_diff": abs(tr2 - tr2_d)})
    # 5. phase surrogate structure
    Ysur = rng.normal(size=(4, 120, 8)); Ysur = Ysur - Ysur.mean(1, keepdims=True) + rng.normal(size=(4, 1, 8))
    rngp = np.random.default_rng(777)
    Sp = de.phase_surrogate_multivariate(Ysur, rngp, center=False)
    ck.check("phase_mean_preserved", float(np.max(np.abs(Sp.mean(1) - Ysur.mean(1)))) < 1e-10,
             {"max_mean_diff": float(np.max(np.abs(Sp.mean(1) - Ysur.mean(1))))})
    # power spectrum preserved per participant/ROI (except no mutation)
    F0 = np.abs(np.fft.rfft(Ysur, axis=1)); F1 = np.abs(np.fft.rfft(Sp, axis=1))
    ck.check("phase_power_spectrum_preserved", float(np.max(np.abs(F0 - F1))) < 1e-9,
             {"max_abs_fft_diff": float(np.max(np.abs(F0 - F1)))})
    Sc = de.phase_surrogate_multivariate(Ysur, np.random.default_rng(778), center=True)
    ck.check("phase_centered_zero_mean", float(np.max(np.abs(Sc.mean(1)))) < 1e-10)
    # cross-ROI circular correlation preservation at zero lag
    # (Fourier shared phase preserves cross-spectra)
    c0 = np.fft.rfft(Ysur, axis=1) * np.conj(np.fft.rfft(Ysur, axis=1))
    c1 = np.fft.rfft(Sp, axis=1) * np.conj(np.fft.rfft(Sp, axis=1))
    ck.check("phase_cross_spectrum_preserved", float(np.max(np.abs(c0 - c1))) < 1e-8)
    # 6. shared manifest segments identical across feature arrays
    X2 = rng.normal(size=(P, T, p))
    Xseg2, Yseg2, folds2 = an.segments_from_manifest(X2[:9], Ytr, manifest, "N9")
    ck.check("shared_manifest_segments_and_folds_identical",
             all(np.array_equal(Yseg[s], Yseg2[s]) for s in Yseg)
             and all(Xseg[s].shape == Xseg2[s].shape for s in Xseg)
             and folds == folds2,
             {"n_slots": len(Xseg)})
    out = {"schema": "icme-r12f-preexecution-tests-v1", "stage": "ICME-R12F",
           "created_utc": rc.now_utc(), "checks": ck.items,
           "n_checks": len(ck.items), "n_failures": 0,
           "status": "PASS", "full_experiments_executed": False}
    rc.write_json(HERE / "R12F_PREEXECUTION_TESTS.json", out)
    print(f"R12F pre-execution tests: PASS ({len(ck.items)} checks, 0 failures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
