"""A3-8E mathematical audit: 2x2 additive/interaction decomposition, identities,
Winoground group-score equivalence, counterexamples, and A3-8D implementation check.

No model weights/inference/data downloads. Synthetic arrays only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
OUT = os.path.join(R, "A3_8E_MATH_VERIFICATION_RECEIPT.json")
LOG2 = math.log(2.0)


def logcosh(x):
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax)) - LOG2


def nll_rows(s, y):
    s = np.asarray(s, dtype=float); y = np.asarray(y, dtype=float)
    return np.logaddexp(0.0, s) - y * s


def vec(S):
    # row-major [s00,s01,s10,s11]; off-diagonal = ironic/mismatch y=1
    S = np.asarray(S, dtype=float)
    return np.array([S[0, 0], S[0, 1], S[1, 0], S[1, 1]])


def analyze(S):
    S = np.asarray(S, dtype=float)
    s = vec(S)
    y = np.array([0.0, 1.0, 1.0, 0.0])
    C = float(S[0, 1] + S[1, 0] - S[0, 0] - S[1, 1])
    M = float(np.mean(logcosh(s / 2.0)))
    B = C / 8.0
    nll_direct = float(np.mean(nll_rows(s, y)))
    nll_formula = LOG2 - B + M
    U_direct = LOG2 - nll_direct
    U_formula = B - M
    row_means = S.mean(axis=1); col_means = S.mean(axis=0); grand = float(S.mean())
    D = S - row_means[:, None] - col_means[None, :] + grand
    C_from_D = float(D[0, 1] + D[1, 0] - D[0, 0] - D[1, 1])
    strict_off = bool(min(S[0, 1], S[1, 0]) > max(S[0, 0], S[1, 1]))
    strict_diag = bool(min(S[0, 0], S[1, 1]) > max(S[0, 1], S[1, 0]))
    group_wino = strict_diag  # Winoground group score for scores where higher=correct diagonal
    strict_mismatch_equiv_neg_group = bool(min(-S[0, 0], -S[1, 1]) > max(-S[0, 1], -S[1, 0]))
    dr = float((row_means[1] - row_means[0]))
    dc = float((col_means[1] - col_means[0]))
    bound_ok = bool(strict_off == (C > 0 and abs(dr) < C / 2.0 and abs(dc) < C / 2.0))
    return {
        "C": C, "B": B, "M": M, "U": U_direct, "U_formula": U_formula,
        "nll": nll_direct, "nll_formula": nll_formula,
        "identity_err": abs(nll_direct - nll_formula), "u_err": abs(U_direct - U_formula),
        "D": D.tolist(), "C_from_D": C_from_D, "D_pattern_err": float(np.max(np.abs(D - (C / 4.0) * np.array([[-1, 1], [1, -1]])))),
        "D_row_mean_max": float(np.max(np.abs(D.mean(axis=1)))), "D_col_mean_max": float(np.max(np.abs(D.mean(axis=0)))),
        "strict_off": strict_off, "strict_diag": strict_diag, "group_wino": group_wino,
        "strict_off_equals_group_on_neg": strict_off == strict_mismatch_equiv_neg_group,
        "delta_row": dr, "delta_col": dc, "strict_characterization_ok": bound_ok,
        "y": y, "s": s,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261227)
    checks = {}; details = {}

    # random identities / equivalence / bounds
    max_id = 0.0; max_u = 0.0; max_dpat = 0.0; max_cd = 0.0
    equiv_ok = True; char_ok = True; add_ok = True
    add_C = 0.0; add_min_nll = 1e9; add_max_u = -1e9; add_rank = True; add_group = True
    for _ in range(2000):
        S = rng.normal(0, 2, (2, 2))
        a = analyze(S)
        max_id = max(max_id, a["identity_err"]); max_u = max(max_u, a["u_err"])
        max_dpat = max(max_dpat, a["D_pattern_err"]); max_cd = max(max_cd, abs(a["C"] - a["C_from_D"]))
        equiv_ok = equiv_ok and a["strict_off_equals_group_on_neg"]
        char_ok = char_ok and a["strict_characterization_ok"]
        # additive row/column matrix
        u = rng.normal(0, 2, 2); v = rng.normal(0, 2, 2)
        Sa = np.array([u[0] + v[0], u[0] + v[1], u[1] + v[0], u[1] + v[1]]).reshape(2, 2)
        aa = analyze(Sa)
        add_C = max(add_C, abs(aa["C"]))
        add_min_nll = min(add_min_nll, aa["nll"])
        add_max_u = max(add_max_u, aa["U"])
        add_rank = add_rank and (not aa["strict_off"]) and (not aa["strict_diag"])
        add_group = add_group and (not aa["group_wino"])
    checks["identities_random_2000"] = bool(max_id <= 1e-12 and max_u <= 1e-12)
    checks["double_centering_2x2_pattern"] = bool(max_dpat <= 1e-12 and max_cd <= 1e-12)
    checks["strict_ranking_equals_winoground_group_on_negated_scores"] = bool(equiv_ok)
    checks["strict_ranking_nuisance_characterization"] = bool(char_ok)
    checks["additive_bounds_random_2000"] = bool(add_C <= 1e-12 and add_min_nll >= LOG2 - 1e-12 and add_max_u <= 1e-12 and add_rank and add_group)
    details["random_errors"] = {"max_identity_err": max_id, "max_u_err": max_u,
                                "max_D_pattern_err": max_dpat, "max_C_D_err": max_cd,
                                "additive_C_max": add_C, "additive_min_nll": add_min_nll,
                                "additive_max_U": add_max_u}

    # analytic / explicit counterexamples
    fixtures = {
        "strict_false_double_center_restores": [[0.0, 0.1], [0.4, 0.2]],
        "strict_true_C_positive_U_positive": [[0.0, 100.0], [100.0, 0.0]],
        "strict_true_C_positive_U_negative_after_shift": [[0.0, 200.0], [200.0, 100.0]],
        "additive_baseline": [[1.0, 2.0], [3.0, 4.0]],
    }
    fx = {}
    for name, S in fixtures.items():
        a = analyze(np.asarray(S, dtype=float))
        fx[name] = {k: a[k] for k in ("C", "B", "M", "U", "nll", "strict_off", "strict_diag", "group_wino",
                                      "delta_row", "delta_col", "strict_characterization_ok")}
        fx[name]["D"] = a["D"]
    S1 = np.array([[0.0, 0.1], [0.4, 0.2]])
    D1 = np.array(analyze(S1)["D"])
    fx["double_center_restores_strict_off"] = bool(min(D1[0, 1], D1[1, 0]) > max(D1[0, 0], D1[1, 1]))
    # additive row shift destroys strict ranking while C invariant
    Sbase = np.array([[0.0, 1.0], [1.0, 0.0]])
    Sshift = Sbase + np.array([[0.0, 0.0], [-1.5, -1.5]])
    a0 = analyze(Sbase); a1 = analyze(Sshift)
    fx["row_shift_flip"] = {"strict_base": a0["strict_off"], "strict_shifted": a1["strict_off"],
                            "C_base": a0["C"], "C_shifted": a1["C"],
                            "D_same": bool(np.allclose(analyze(Sbase)["D"], analyze(Sshift)["D"]))}
    # rescaling / calibration / nonlinear monotone transform
    Sscale = np.array([[0.0, 1.0], [1.0, 0.0]])
    a_s = analyze(Sscale)
    S_t = Sscale / 2.0
    a_t = analyze(S_t)
    S_int = Sscale + 100.0
    a_i = analyze(S_int)
    S_nl = np.array([[-2.0, 0.0], [0.0, 1.0]])
    a_nl = analyze(S_nl)
    Snl_exp = np.exp(S_nl)
    a_nl_exp = analyze(Snl_exp)
    fx["scale_temperature_intercept"] = {
        "base_C": a_s["C"], "base_U": a_s["U"], "base_strict": a_s["strict_off"],
        "temperature_half_C": a_t["C"], "temperature_half_U": a_t["U"], "temperature_half_strict": a_t["strict_off"],
        "intercept_plus100_C": a_i["C"], "intercept_plus100_U": a_i["U"], "intercept_plus100_strict": a_i["strict_off"],
    }
    fx["nonlinear_monotone_C_sign_flip"] = {
        "base_C": a_nl["C"], "exp_C": a_nl_exp["C"], "base_U": a_nl["U"], "exp_U": a_nl_exp["U"],
        "base_group": a_nl["group_wino"], "exp_group": a_nl_exp["group_wino"],
        "base_strict_off": a_nl["strict_off"], "exp_strict_off": a_nl_exp["strict_off"],
    }
    checks["counterexample_characterization"] = bool(
        (not fx["strict_false_double_center_restores"]["strict_off"]) and fx["double_center_restores_strict_off"]
        and fx["strict_false_double_center_restores"]["U"] > 0
        and fx["strict_true_C_positive_U_negative_after_shift"]["strict_off"] and fx["strict_true_C_positive_U_negative_after_shift"]["U"] < 0
        and fx["row_shift_flip"]["strict_base"] and not fx["row_shift_flip"]["strict_shifted"]
        and fx["row_shift_flip"]["C_base"] == fx["row_shift_flip"]["C_shifted"] and fx["row_shift_flip"]["D_same"]
        and fx["nonlinear_monotone_C_sign_flip"]["base_C"] > 0 and fx["nonlinear_monotone_C_sign_flip"]["exp_C"] < 0
        and fx["nonlinear_monotone_C_sign_flip"]["base_group"] == fx["nonlinear_monotone_C_sign_flip"]["exp_group"])
    checks["scale_calibration_noninvariance"] = bool(
        abs(a_t["C"] - a_s["C"] / 2) < 1e-12 and abs(a_i["C"] - a_s["C"]) < 1e-12
        and a_t["strict_off"] == a_s["strict_off"] == a_i["strict_off"] and a_t["U"] != a_s["U"] and a_i["U"] != a_s["U"])
    details["fixtures"] = fx

    # verify against existing A3-8D implementation on synthetic rows (no weights/models)
    sys.path.insert(0, P)
    import a3_8d_analyze as A8D  # noqa: E402
    sd_checks = []; sd_max_err = 0.0
    for name, S in list(fixtures.items()):
        S = np.asarray(S, dtype=float)
        rows = []
        vals = vec(S)
        for pos in range(4):
            rows.append({"speaker": "s", "quartet_index": 0, "pair_position": pos,
                         "y_bin": [0, 1, 1, 0][pos], "weight_speaker_equal": 0.25,
                         "weight_neg_equal": 0.25})
        ri = A8D.prep_rows(rows)
        per = A8D.metrics_per_speaker(ri, vals)
        got = per["s"]
        mine = analyze(S)
        err = max(abs(got["u"] - mine["U"]), abs(got["c_bin"] - mine["C"]),
                  abs(got["B"] - mine["B"]), abs(got["M"] - mine["M"]),
                  abs(got["strict_rank"] - (1.0 if mine["strict_off"] else 0.0)),
                  abs(got["nll"] - mine["nll"]))
        sd_max_err = max(sd_max_err, err)
        sd_checks.append({"fixture": name, "max_err": err})
    checks["matches_existing_A3_8D_implementation"] = bool(sd_max_err <= 1e-10)
    details["a3_8d_matches"] = {"max_err": sd_max_err, "cases": sd_checks}
    details["proofs"] = {
        "decomposition": "Any 2x2 S = mu + r_i + c_j + D_ij with sum-to-zero r,c; D_ij = S_ij - rowmean_i - colmean_j + mu = (C/4)[[-1,1],[1,-1]] where C=s01+s10-s00-s11. Thus C=4 D01=-4D00.",
        "winoground_equivalence": "For Winoground scores where higher is better, group score h=1 iff min(s00,s11)>max(s01,s10) (both Text and Image scores). This is strict diagonal ranking. For mismatch logits s (higher=irony), strict mismatch ranking min(s01,s10)>max(s00,s11) equals Winoground group score computed on -s exactly: min(-s00,-s11)>max(-s01,-s10) <=> min(s01,s10)>max(s00,s11). It is not a new group metric.",
        "nuisance_characterization": "Strict mismatch ranking holds iff C>0, |rowmean1-rowmean0|<C/2, and |colmean1-colmean0|<C/2. Additive row/column biases alter strict ranking even when C and D are fixed; double centering sets nuisance to zero and leaves strict ranking iff C>0. Group on original scores is not nuisance-invariant.",
        "nll_utility": "Binary mismatch NLL = mean(log(1+e^s)-y s) = ln2-C/8+mean logcosh(s/2); U=ln2-NLL=C/8-M. U>0 => C>0, but strict ranking does not imply U>0 and U>0 does not imply strict ranking (magnitude/intercept and nuisance counterexamples).",
        "additive_bounds": "For additive s_ij=u_i+v_j: C=0,D=0, NLL=ln2+M>=ln2, U<=0; neither strict ranking nor Winoground group can hold (group requires strict diagonal ranking => C<0; mismatch strict requires C>0; both contradict C=0).",
        "scale_calibration": "Positive scaling/temperature s->lambda s preserves ranking/group/double-centering sign, but changes C proportionally and M non-proportionally; U/NLL are not scale-invariant. Scalar intercept s+b preserves C/ranking/D but changes M and U/NLL. Additive row/column shifts preserve C/D yet can change group ranking. Nonlinear monotone transforms preserve ranking/group but can flip C sign. Retrieval similarities cannot be treated as calibrated logits without a separate calibration/leakage protocol.",
    }
    status = "A3_8E_MATH_VERIFIED" if all(checks.values()) else "A3_8E_MATH_FAILED"
    rec = {"schema_version": "paper_a_a3_8e_math_verification_v1", "status": status,
           "date": "2026-12-27", "checks": checks, "details": details, "elapsed_s": time.time() - t0}
    json.dump(rec, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "max_errors": details["random_errors"],
                      "counterexamples": {k: {kk: fx[k][kk] for kk in fx[k] if kk != "D"} for k in fx if k in (
                          "strict_false_double_center_restores", "strict_true_C_positive_U_negative_after_shift",
                          "scale_temperature_intercept", "nonlinear_monotone_C_sign_flip")},
                      "a3_8d_max_err": sd_max_err, "elapsed_s": rec["elapsed_s"]}, indent=2))
    if status != "A3_8E_MATH_VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
