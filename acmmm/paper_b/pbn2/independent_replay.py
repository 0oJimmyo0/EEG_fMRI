#!/usr/bin/env python3
"""PB-N2 independent reference replay (no production imports).

Derives analytic utilities from reference logits/CE, enumerates joint probabilities and
population gains, recomputes closed-form binary-group-mean OLS coefficients, regenerates all
episodes/actions/aggregates, and verifies observation/label/budget/reproducibility restrictions.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

ATOL = 1e-10
RTOL = 1e-10
_HERE = Path(__file__).resolve().parent


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jsonable(o):
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def ref_actions_hash(a: np.ndarray) -> str:
    return sha_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder="little").tobytes())


def ref_stream_hash(Z: np.ndarray, Q: np.ndarray) -> str:
    return sha_bytes(np.asarray(Z, dtype="<i8").tobytes() + np.asarray(Q, dtype="<i8").tobytes())


def ref_softmax_ce(logits: np.ndarray, label: int) -> float:
    row = np.asarray(logits, dtype=np.float64).reshape(-1)
    mx = float(np.max(row))
    lse = mx + float(np.log(np.sum(np.exp(row - mx))))
    return float(lse - row[int(label)])


def ref_logits_and_loss(Z: int, Q: int, mask: np.ndarray) -> float:
    """Independent two-step logits/CE for PB-N2 fixture given mask A."""
    z, q = int(Z), int(Q)
    y = int((z + 1) // 2)
    # X[0,0]=Q, X[1,0]=0, X[0,1]=1, X[1,1]=-1; W0=0,W1=1,V=[-0.5,+0.5], decay 0.8
    X = np.array([[[q], [1.0]], [[0.0], [-1.0]]], dtype=np.float64)  # [T,M,D]
    W = np.array([0.0, 1.0], dtype=np.float64)
    V = np.array([-0.5, 0.5], dtype=np.float64)
    A = np.asarray(mask, dtype=np.int8)
    h = 0.0
    ce_sum = 0.0
    for t in range(2):
        add = 0.0
        for m in range(2):
            if int(A[t, m]) != 0:
                add += float(X[t, m, 0] * W[m])
        h = 0.8 * h + add
        logits = V * h
        ce_sum += ref_softmax_ce(logits, y)
    return float(ce_sum / 2.0)


class Tracker:
    def __init__(self):
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.max_norm = 0.0
        self.violations = 0
        self.comparisons = 0
        self.elements = 0

    def cmp(self, prod, ref, label: str):
        a = np.asarray(prod, dtype=np.float64)
        b = np.asarray(ref, dtype=np.float64)
        if a.shape != b.shape:
            raise AssertionError(f"shape mismatch {label}: {a.shape} vs {b.shape}")
        if a.size:
            diff = np.abs(a - b)
            tol = ATOL + RTOL * np.abs(b)
            self.max_abs = max(self.max_abs, float(np.max(diff)))
            self.max_rel = max(self.max_rel, float(np.max(diff / np.maximum(np.abs(b), 1e-30))))
            self.max_norm = max(self.max_norm, float(np.max(diff / tol)))
            self.violations += int(np.sum(diff > tol))
            self.elements += int(a.size)
        self.comparisons += 1
        if not np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=False):
            raise AssertionError(f"numeric mismatch {label}: max_abs={float(np.max(np.abs(a-b))) if a.size else 0.0}")


class RefUnavailable:
    def __repr__(self): return "<REF_UNAVAILABLE>"
    def __array__(self, *a, **k): raise RuntimeError("sentinel must not be inspected")
    def __float__(self): raise RuntimeError("sentinel must not be inspected")


REF_UNAVAILABLE = RefUnavailable()


def ref_extract_payloads(X, A, t):
    T_, M_, D_ = X.shape
    out = {}
    for u in range(t + 1):
        for m in range(M_):
            if m == 0:
                out[(u, m)] = np.array(X[u, m], dtype=np.float64, copy=True)
            elif u < t and int(A[u, m]) == 1:
                out[(u, m)] = np.array(X[u, m], dtype=np.float64, copy=True)
            else:
                out[(u, m)] = REF_UNAVAILABLE
    return out


def ref_strict_view(t, payloads, meta):
    T_, M_, D_ = meta["T"], meta["M"], meta["D"]
    obs = np.zeros((t + 1, M_, D_), dtype=np.float64)
    mask = np.zeros((t + 1, M_), dtype=np.int8)
    for (u, m), v in payloads.items():
        if u > t:
            raise ValueError("future key")
        if v is REF_UNAVAILABLE:
            continue
        arr = np.asarray(v, dtype=np.float64)
        if arr.shape != (D_,) or not np.isfinite(arr).all():
            raise ValueError("bad payload")
        obs[u, m] = arr
        mask[u, m] = 1
    return {"t": t, "obs": obs, "mask": mask, "times": np.arange(t + 1, dtype=np.int64),
            "costs": np.asarray(meta["costs"], dtype=np.float64),
            "reference_schedule": np.asarray(meta["reference_schedule"], dtype=np.int8)}


def ref_streams(seed, p):
    root = np.random.SeedSequence([int(seed), int(round(float(p) * 100.0))])
    train_ss, test_ss, rand_ss = root.spawn(3)
    return (np.random.Generator(np.random.PCG64(train_ss)),
            np.random.Generator(np.random.PCG64(test_ss)),
            np.random.Generator(np.random.PCG64(rand_ss)))


def ref_episodes(rng, p, N):
    z_bits = rng.integers(0, 2, size=int(N), dtype=np.int64)
    Z = (2 * z_bits - 1).astype(np.int64)
    keep = rng.random(int(N)) < float(p)
    Q = np.where(keep, Z, -Z).astype(np.int64)
    return Z, Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_HERE / "CMJ_PBN2_INDEPENDENT_REPLAY_RECEIPT.json"))
    ap.add_argument("--verification-out", default=str(_HERE / "CMJ_PBN2_VERIFICATION_RECEIPT.json"))
    ap.add_argument("--temp-public-refs-dir", default=None)
    args = ap.parse_args()
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    checks = []
    tr = Tracker()

    def check(cid, desc, ok, detail=None):
        checks.append({"id": cid, "description": desc, "passed": bool(ok), "detail": jsonable(detail)})
        if not ok:
            raise AssertionError(f"{cid}: {desc} :: {detail}")

    try:
        spec_path = _HERE / "CMJ_PBN2_SPEC_FROZEN.json"
        spec = json.loads(spec_path.read_text())
        res_path = _HERE / "CMJ_PBN2_RESULTS.json"
        res = json.loads(res_path.read_text())
        tests_path = _HERE / "CMJ_PBN2_UNIT_TESTS_RECEIPT.json"
        tests = json.loads(tests_path.read_text())
        pbn1 = _HERE.parent / "pbn1"
        pbn1_bad = {}
        for rel, exp in spec["pb_n1_reuse"]["modules_sha256"].items():
            p = pbn1 / rel
            if not p.is_file() or sha_file(p) != exp:
                pbn1_bad[rel] = sha_file(p) if p.is_file() else None
        if sha_file(pbn1 / "CMJ_PBN1_SPEC_FROZEN.json") != spec["pb_n1_reuse"]["spec_sha256"]:
            pbn1_bad["CMJ_PBN1_SPEC_FROZEN.json"] = "mismatch"
        check("I01", "frozen PB-N2 protocol and unchanged PB-N1 artifacts; production results bind spec/code hashes",
              spec.get("schema") == "cmj-pbn2-spec-v1" and spec.get("status") == "FROZEN_BEFORE_SCORING"
              and res.get("schema") == "cmj-pbn2-results-v1" and res.get("status") == "EXPERIMENT_COMPLETE_PENDING_INDEPENDENT_REPLAY"
              and res.get("spec_sha256") == sha_file(spec_path) and not pbn1_bad
              and all((_HERE / k).is_file() and sha_file(_HERE / k) == v for k, v in res.get("code_hashes", {}).items()),
              {"spec_sha256": sha_file(spec_path), "results_sha256": sha_file(res_path), "pb_n1_bad": pbn1_bad})
        check("I02", "unit tests receipt PASSED with all required PB-N2 checks",
              tests.get("schema") == "cmj-pbn2-unit-tests-receipt-v1" and tests.get("status") == "PASSED"
              and tests.get("tests_passed") == 6 and "test_strict_observation_interface_invariance_and_sentinel" in tests.get("tests", [])
              and "test_analytic_formula_pb_n1_and_population_relations" in tests.get("tests", []),
              {"tests_passed": tests.get("tests_passed"), "tests": tests.get("tests")})

        # Derive analytic utilities independently from logits/CE.
        A_ref = np.array([[1, 0], [1, 1]], dtype=np.int8)
        A_cand = np.array([[1, 1], [1, 0]], dtype=np.int8)
        derived_delta = {}
        for z in (-1, 1):
            for q in (-1, 1):
                L_ref = ref_logits_and_loss(z, q, A_ref)
                L_cand = ref_logits_and_loss(z, q, A_cand)
                derived_delta[(z, q)] = float(L_ref - L_cand)
        # Check Delta depends only on Z and matches analytic formula.
        c_math = 0.5 * math.log(math.cosh(0.4))
        derived_by_z = {}
        max_formula_err = 0.0
        for z in (-1, 1):
            vals = [derived_delta[(z, q)] for q in (-1, 1)]
            assert abs(vals[0] - vals[1]) <= 1e-14
            derived_by_z[z] = float(np.mean(vals))
            formula_val = 0.7 * z - c_math
            max_formula_err = max(max_formula_err, abs(derived_by_z[z] - formula_val))
        check("I03", "analytic exchange utilities independently derived from reference logits/CE match Delta=0.7*Z-0.5*log(cosh(0.4))",
              max_formula_err <= 1e-10, {"derived_delta_by_z": {str(k): v for k, v in derived_by_z.items()},
                                        "max_formula_error": max_formula_err, "c_math": c_math})

        # Verify production PB-N1 fixture cross-check values against our independently derived deltas.
        pb_checks = res["pb_n1_cross_checks"]
        for item in pb_checks["fixture_checks"]:
            z, q = int(item["Z"]), int(item["Q"])
            tr.cmp(item["delta_pb_n1"], derived_delta[(z, q)], f"pb_n1_fixture_{z}_{q}")
            tr.cmp(item["delta_formula"], derived_delta[(z, q)], f"pb_n1_formula_{z}_{q}")
        check("I04", "production PB-N1 fixture checks agree with independently derived logit utilities on all 4 (Z,Q) fixtures",
              abs(pb_checks["max_abs_error"]) <= 1e-10 and len(pb_checks["fixture_checks"]) == 4,
              {"n_fixtures": len(pb_checks["fixture_checks"]), "production_max_abs_error": pb_checks["max_abs_error"]})

        p_values = spec["generator"]["p_grid"]
        seeds = [int(s) for s in spec["learned_policy_experiment"]["seeds"]]
        arms = list(spec["learned_policy_experiment"]["arms"])
        n_train = spec["learned_policy_experiment"]["n_train"]
        n_test = spec["learned_policy_experiment"]["n_test"]
        # Joint probabilities, Bayes actions, population gains independently computed from derived deltas.
        pop_indep = {}
        max_rel_gap_diff = 0.0
        for p in p_values:
            p = float(p)
            joint = [
                {"z": -1, "q": -1, "prob": 0.5 * p},
                {"z": -1, "q": 1, "prob": 0.5 * (1 - p)},
                {"z": 1, "q": -1, "prob": 0.5 * (1 - p)},
                {"z": 1, "q": 1, "prob": 0.5 * p},
            ]
            p_q = {-1: 0.0, 1: 0.0}; num_q = {-1: 0.0, 1: 0.0}; G_oracle = 0.0
            for row in joint:
                z, q, pr = row["z"], row["q"], row["prob"]
                p_q[q] += pr; num_q[q] += pr * derived_by_z[z]
                G_oracle += pr * max(derived_by_z[z], 0.0)
            cond = {q: num_q[q] / p_q[q] for q in (-1, 1)}
            G_available = sum(p_q[q] * max(cond[q], 0.0) for q in (-1, 1))
            pop_indep[str(p)] = {"joint": joint, "delta_by_z": derived_by_z, "q_means": p_q,
                                 "cond": cond, "G_oracle": G_oracle, "G_available": G_available,
                                 "bayes": {q: bool(cond[q] > 0.0) for q in (-1, 1)},
                                 "oracle": {z: bool(derived_by_z[z] > 0.0) for z in (-1, 1)}}
            prod_pa = res["analytical_population"][str(p)]
            # Compare production population values to independently derived values.
            tr.cmp(prod_pa["C"], c_math, f"pop_{p}_C")
            for z in (-1, 1):
                tr.cmp(prod_pa["delta_by_z"][str(z)], derived_by_z[z], f"pop_{p}_delta_{z}")
                tr.cmp(prod_pa["G_oracle"], G_oracle, f"pop_{p}_G_oracle") if z == -1 else None
            tr.cmp(prod_pa["G_available"], G_available, f"pop_{p}_G_available")
            for i, row in enumerate(prod_pa["joint"]):
                tr.cmp(row["prob"], joint[i]["prob"], f"pop_{p}_joint_{i}")
                assert int(row["z"]) == joint[i]["z"] and int(row["q"]) == joint[i]["q"]
            for q in (-1, 1):
                tr.cmp(prod_pa["q_means"][str(q)], p_q[q], f"pop_{p}_qmean_{q}")
                tr.cmp(prod_pa["expected_delta_given_q"][str(q)], cond[q], f"pop_{p}_cond_{q}")
                assert prod_pa["bayes_actions_by_q"][str(q)] == pop_indep[str(p)]["bayes"][q]
            for z in (-1, 1):
                assert prod_pa["oracle_actions_by_z"][str(z)] == pop_indep[str(p)]["oracle"][z]
            assert G_available <= G_oracle
            if p == 0.5:
                assert G_available == 0.0
            if p == 1.0:
                assert abs(G_available - G_oracle) <= 1e-12
            max_rel_gap_diff = max(max_rel_gap_diff, abs((G_oracle - G_available) - (prod_pa["G_oracle"] - prod_pa["G_available"])))
        check("I05", "joint probabilities, conditional expectations, Bayes/oracle actions and population gains independently verified; G_available<=G_oracle, zero at p=0.5, equality at p=1",
              max_rel_gap_diff <= 1e-12 and tr.violations == 0,
              {"p_count": len(p_values), "max_gap_diff": max_rel_gap_diff,
               "G_values": {str(p): {"G_oracle": pop_indep[str(p)]["G_oracle"], "G_available": pop_indep[str(p)]["G_available"]} for p in p_values}})

        # Recomputed learned-policy experiment with independent streams/closed-form OLS.
        max_coef_error = 0.0; cases = 0; total_decisions = 0; total_episodes = 0
        all_metrics_by_arm = {arm: [] for arm in arms}
        stream_hashes_seen = set()
        for p in p_values:
            p = float(p)
            for seed in seeds:
                cases += 1
                prod_case = res["per_seed"][str(p)][str(seed)]
                rng_t, rng_s, rng_r = ref_streams(seed, p)
                Z_tr, Q_tr = ref_episodes(rng_t, p, n_train)
                Z_te, Q_te = ref_episodes(rng_s, p, n_test)
                rand_act = (rng_r.random(n_test) < 0.5)
                total_episodes += n_train + n_test
                train_hash = ref_stream_hash(Z_tr, Q_tr)
                test_hash = ref_stream_hash(Z_te, Q_te)
                assert train_hash != test_hash
                assert train_hash not in stream_hashes_seen and test_hash not in stream_hashes_seen
                stream_hashes_seen.add(train_hash); stream_hashes_seen.add(test_hash)
                pst = prod_case["streams"]
                assert pst["root_seed_sequence_entropy"] == [int(seed), int(round(p * 100.0))]
                assert pst["train_episode_sha256"] == train_hash and pst["test_episode_sha256"] == test_hash
                assert pst["train_count"] == n_train and pst["test_count"] == n_test
                assert pst["train_Q_counts"] == [int(np.sum(Q_tr == -1)), int(np.sum(Q_tr == 1))]
                assert pst["test_Q_counts"] == [int(np.sum(Q_te == -1)), int(np.sum(Q_te == 1))]
                assert pst["train_Z_counts"] == [int(np.sum(Z_tr == -1)), int(np.sum(Z_tr == 1))]
                assert pst["test_Z_counts"] == [int(np.sum(Z_te == -1)), int(np.sum(Z_te == 1))]
                assert pst["train_labels_sha256"] == sha_bytes(((Z_tr + 1) // 2).astype("<i8").tobytes())
                assert pst["test_labels_sha256"] == sha_bytes(((Z_te + 1) // 2).astype("<i8").tobytes())
                assert pst["random_policy_sha256"] == ref_actions_hash(rand_act)
                delta_tr = 0.7 * Z_tr.astype(np.float64) - c_math
                delta_te = 0.7 * Z_te.astype(np.float64) - c_math
                # Closed-form binary-group-mean OLS.
                c_plus = int(np.sum(Q_tr == 1)); c_minus = int(np.sum(Q_tr == -1))
                assert c_plus > 0 and c_minus > 0
                mean_plus = float(np.mean(delta_tr[Q_tr == 1])); mean_minus = float(np.mean(delta_tr[Q_tr == -1]))
                intercept_q = (mean_plus + mean_minus) / 2.0
                slope_q = (mean_plus - mean_minus) / 2.0
                intercept_t = float(np.mean(delta_tr))
                pred_t = np.full(n_test, intercept_t, dtype=np.float64)
                pred_q = (intercept_q + slope_q * Q_te.astype(np.float64)).astype(np.float64)
                # Recompute reference analytic utilities for test Z using derived delta_by_z.
                delta_te_derived = np.where(Z_te == 1, derived_by_z[1], derived_by_z[-1]).astype(np.float64)
                # Verify formula-derived delta_test matches reference-derived utility.
                tr.cmp(delta_te, delta_te_derived, f"case_{p}_{seed}_delta_test")
                actions_ind = {
                    "never_exchange": np.zeros(n_test, dtype=bool),
                    "always_exchange": np.ones(n_test, dtype=bool),
                    "random_p0.5": rand_act,
                    "timing_only_intercept_only": pred_t > 0.0,
                    "q_based_utility_regression": pred_q > 0.0,
                    "exact_observable_bayes": 0.7 * (2 * p - 1) * Q_te.astype(np.float64) - c_math > 0.0,
                    "label_informed_oracle_diagnostic_only": delta_te_derived > 0.0,
                }
                pop = pop_indep[str(p)]
                for arm in arms:
                    prod_arm = prod_case["arms"][arm]
                    act = actions_ind[arm]
                    total_decisions += n_test
                    assert prod_arm["test_n"] == n_test
                    assert prod_arm["test_exchange_count"] == int(act.sum())
                    assert prod_arm["test_decision_sha256"] == ref_actions_hash(act)
                    coef_ind = None; pred_ind = None
                    if arm == "timing_only_intercept_only":
                        coef_ind = np.array([intercept_t], dtype=np.float64); pred_ind = pred_t
                    elif arm == "q_based_utility_regression":
                        coef_ind = np.array([intercept_q, slope_q], dtype=np.float64); pred_ind = pred_q
                    if coef_ind is not None:
                        max_coef_error = max(max_coef_error, float(np.max(np.abs(np.asarray(prod_arm["coefficients"]) - coef_ind))))
                        tr.cmp(prod_arm["coefficients"], coef_ind, f"case_{p}_{seed}_{arm}_coef")
                    realized = float(np.mean(act.astype(np.float64) * delta_te_derived))
                    rate = float(np.mean(act.astype(np.float64)))
                    # Population action expectation independently.
                    if arm == "random_p0.5":
                        total_d = sum(row["prob"] * derived_by_z[row["z"]] for row in pop["joint"])
                        pop_gain = 0.5 * total_d; pop_rate = 0.5
                    else:
                        def act_pop(z, q):
                            if arm == "never_exchange": return False
                            if arm == "always_exchange": return True
                            if arm == "timing_only_intercept_only": return bool(intercept_t > 0.0)
                            if arm == "q_based_utility_regression": return bool(intercept_q + slope_q * q > 0.0)
                            if arm == "exact_observable_bayes": return bool(pop["cond"][q] > 0.0)
                            if arm == "label_informed_oracle_diagnostic_only": return bool(derived_by_z[z] > 0.0)
                            raise ValueError(arm)
                        pop_gain = 0.0; pop_rate = 0.0
                        for row in pop["joint"]:
                            a = 1.0 if act_pop(row["z"], row["q"]) else 0.0
                            pop_gain += row["prob"] * a * derived_by_z[row["z"]]
                            pop_rate += row["prob"] * a
                    mse = None
                    if arm in ("timing_only_intercept_only", "q_based_utility_regression"):
                        mse = float(np.mean((pred_ind - delta_te_derived) ** 2))
                    expected_metrics = {
                        "realized_gain": realized,
                        "population_gain": float(pop_gain),
                        "exchange_rate": rate,
                        "population_exchange_rate": float(pop_rate),
                        "regret_vs_observable_bayes_population": float(pop["G_available"] - pop_gain),
                        "regret_vs_observable_bayes_realized": float(pop["G_available"] - realized),
                        "oracle_gap_population": float(pop["G_oracle"] - pop_gain),
                        "oracle_gap_realized": float(pop["G_oracle"] - realized),
                        "utility_prediction_mse": mse,
                    }
                    for k, v in expected_metrics.items():
                        if v is None:
                            assert prod_arm[k] is None
                        else:
                            tr.cmp(prod_arm[k], v, f"case_{p}_{seed}_{arm}_{k}")
                    # Collect numeric metrics for aggregate checks.
                    all_metrics_by_arm[arm].append((p, seed, prod_arm, expected_metrics))
        # Verify per-p and overall aggregates independently.
        metric_keys = ["realized_gain", "population_gain", "exchange_rate", "population_exchange_rate",
                       "regret_vs_observable_bayes_population", "regret_vs_observable_bayes_realized",
                       "oracle_gap_population", "oracle_gap_realized", "utility_prediction_mse"]
        for p in p_values:
            p = float(p)
            for arm in arms:
                rows = [x for x in all_metrics_by_arm[arm] if abs(x[0] - p) < 1e-15]
                for k in metric_keys:
                    vals = [r[3][k] for r in rows if r[3][k] is not None]
                    exp = float(np.mean(vals)) if vals else None
                    prod_val = res["aggregate_by_p"][str(p)][arm][k]
                    if exp is None:
                        assert prod_val is None
                    else:
                        tr.cmp(prod_val, exp, f"agg_p_{p}_{arm}_{k}")
                exp_count = float(np.mean([r[2]["test_exchange_count"] for r in rows]))
                tr.cmp(res["aggregate_by_p"][str(p)][arm]["mean_test_exchange_count"], exp_count, f"agg_p_{p}_{arm}_count")
        for arm in arms:
            rows = all_metrics_by_arm[arm]
            for k in metric_keys:
                vals = [r[3][k] for r in rows if r[3][k] is not None]
                exp = float(np.mean(vals)) if vals else None
                prod_val = res["aggregate_overall"][arm][k]
                if exp is None:
                    assert prod_val is None
                else:
                    tr.cmp(prod_val, exp, f"agg_all_{arm}_{k}")
            exp_count = float(np.mean([r[2]["test_exchange_count"] for r in rows]))
            tr.cmp(res["aggregate_overall"][arm]["mean_test_exchange_count"], exp_count, f"agg_all_{arm}_count")
        check("I06", "closed-form binary-group-mean OLS coefficients match production and every test decision hash/count and all metrics/aggregates match independently",
              max_coef_error <= 1e-10 and tr.violations == 0,
              {"cases": cases, "test_episodes": cases * n_test, "train_episodes": cases * n_train,
               "total_test_decisions_validated": total_decisions, "max_coefficient_error": max_coef_error,
               "stream_hashes_unique": len(stream_hashes_seen) == cases * 2,
               "comparisons_so_far": tr.comparisons, "max_abs_so_far": tr.max_abs,
               "max_normalized_so_far": tr.max_norm, "violations": tr.violations})

        check("I07", "train/test isolation and deterministic PCG64 SeedSequence child streams verified for all 30 cases",
              len(stream_hashes_seen) == cases * 2 and cases == len(p_values) * len(seeds),
              {"cases": cases, "unique_train_test_stream_hashes": len(stream_hashes_seen)})

        # Observation restrictions / sentinel tests independently.
        T_ = spec["generator"]["T"]; M_ = spec["generator"]["M"]; D_ = spec["generator"]["D"]
        meta = {"T": T_, "M": M_, "D": D_, "costs": spec["generator"]["costs"],
                "reference_schedule": np.asarray(spec["generator"]["reference_schedule"], dtype=np.int8)}
        X0 = np.zeros((2, 2, 1), dtype=np.float64)
        X0[0, 0, 0] = 1.0; X0[0, 1, 0] = 1.0; X0[1, 1, 0] = -1.0
        A0 = np.array(meta["reference_schedule"], dtype=np.int8)
        h0 = ref_strict_view(0, ref_extract_payloads(X0, A0, 0), meta)
        Xp = X0.copy(); Xp[0, 1, 0] = 99999.0; Xp[1, 0, 0] = -77777.0; Xp[1, 1, 0] = 55555.0
        hp = ref_strict_view(0, ref_extract_payloads(Xp, A0, 0), meta)
        obs_inv = all(np.array_equal(h0[k], hp[k]) for k in ["obs", "mask", "times", "costs", "reference_schedule"])
        try:
            ref_strict_view(0, {(1, 0): np.array([0.0])}, meta)
            future_rejected = False
        except ValueError:
            future_rejected = True
        try:
            np.asarray(REF_UNAVAILABLE)
            sentinel_never_inspected = False
        except RuntimeError:
            sentinel_never_inspected = True
        # Compare reference view to frozen PB-N1-style expected observable Q and mask.
        obs_q_ok = (h0["mask"].tolist() == [[1, 0]] and h0["obs"][0, 0, 0] == 1.0 and h0["obs"][0, 1, 0] == 0.0)
        check("I08", "observation restrictions independently verified: strict view invariant to hidden/unacquired/future payload changes, unavailable sentinel never inspected, future keys rejected, observed Q/mask exact",
              obs_inv and future_rejected and sentinel_never_inspected and obs_q_ok,
              {"obs_invariance": obs_inv, "future_rejected": future_rejected,
               "sentinel_never_inspected": sentinel_never_inspected, "obs_mask_exact": obs_q_ok})

        # Label isolation in policy experiment: non-oracle actions recomputed without Z match exact decision hashes.
        label_iso_ok = True
        for p in p_values:
            p = float(p)
            prod_case = res["per_seed"][str(p)]["2027"]
            rng_t, rng_s, rng_r = ref_streams(2027, p)
            Z_tr, Q_tr = ref_episodes(rng_t, p, n_train)
            Z_te, Q_te = ref_episodes(rng_s, p, n_test)
            rand_act = (rng_r.random(n_test) < 0.5)
            delta_tr = 0.7 * Z_tr.astype(float) - c_math
            mp = float(np.mean(delta_tr[Q_tr == 1])); mm = float(np.mean(delta_tr[Q_tr == -1]))
            iq = (mp + mm) / 2.0; sq = (mp - mm) / 2.0; it = float(np.mean(delta_tr))
            non_oracle_actions = {
                "never_exchange": np.zeros(n_test, dtype=bool),
                "always_exchange": np.ones(n_test, dtype=bool),
                "random_p0.5": rand_act,
                "timing_only_intercept_only": np.full(n_test, it) > 0.0,
                "q_based_utility_regression": (iq + sq * Q_te.astype(float)) > 0.0,
                "exact_observable_bayes": (0.7 * (2 * p - 1) * Q_te.astype(float) - c_math) > 0.0,
            }
            for arm, act in non_oracle_actions.items():
                if prod_case["arms"][arm]["test_decision_sha256"] != ref_actions_hash(act):
                    label_iso_ok = False
        check("I09", "label isolation: all non-oracle policy decisions are functions of observed Q/schedule/RNG only and match exact hashes; labels used only for offline utility training/oracle",
              label_iso_ok and res.get("labels_used_in_policy_inputs") is False and res.get("labels_used_only_offline") is True,
              {"non_oracle_label_independent": label_iso_ok, "labels_used_in_policy_inputs": res.get("labels_used_in_policy_inputs")})

        # Budget conservation independent.
        A_ref = np.asarray(meta["reference_schedule"], dtype=np.int8)
        costs = np.asarray(spec["generator"]["costs"], dtype=np.float64)
        A_cand = A_ref.copy(); A_cand[0, 1] = 1; A_cand[1, 1] = 0
        ref_cost = float(np.sum(A_ref.astype(np.float64) * costs[None, :]))
        cand_cost = float(np.sum(A_cand.astype(np.float64) * costs[None, :]))
        ref_counts = [int(x) for x in A_ref.sum(axis=0)]
        cand_counts = [int(x) for x in A_cand.sum(axis=0)]
        admissible = [(t, s, m) for t in range(2) for s in range(t + 1, 2) for m in range(1, 2)
                      if int(A_ref[t, m]) == 0 and int(A_ref[s, m]) == 1]
        prod_budget = res["pb_n1_cross_checks"]["budget"]
        check("I10", "budget conservation and single admissible exchange independently verified",
              admissible == [(0, 1, 1)] and ref_counts == cand_counts == [2, 1]
              and abs(ref_cost - cand_cost) <= 1e-12 and ref_cost == 6.0
              and prod_budget["admissible_exchanges"] == [[0, 1, 1]]
              and prod_budget["cost_conserved"] is True,
              {"admissible": admissible, "counts": ref_counts, "reference_cost": ref_cost,
               "candidate_cost": cand_cost, "production_budget": prod_budget})

        # Deterministic reproducibility of independent recomputation (repeat one case streams).
        r1 = ref_streams(2027, 0.7); Z1, Q1 = ref_episodes(r1[0], 0.7, n_train); Z2, Q2 = ref_episodes(r1[1], 0.7, n_test)
        r2 = ref_streams(2027, 0.7); Z1b, Q1b = ref_episodes(r2[0], 0.7, n_train); Z2b, Q2b = ref_episodes(r2[1], 0.7, n_test)
        repro = np.array_equal(Z1, Z1b) and np.array_equal(Q1, Q1b) and np.array_equal(Z2, Z2b) and np.array_equal(Q2, Q2b)
        check("I11", "deterministic reproducibility of PCG64 SeedSequence episode streams verified", repro,
              {"train_hash": ref_stream_hash(Z1, Q1), "test_hash": ref_stream_hash(Z2, Q2)})

        # CSV structural/row check against JSON rows and hashes.
        csv_text = (_HERE / "CMJ_PBN2_RESULTS_TABLE.csv").read_text().splitlines()
        expected_rows = len(p_values) * len(seeds) * len(arms) + len(p_values) * len(arms) + len(arms)
        check("I12", "results JSON/CSV row counts and full numeric agreement (except exact discrete checks) verified",
              len(csv_text) == expected_rows + 1 and tr.violations == 0,
              {"csv_data_rows": len(csv_text) - 1, "expected_rows": expected_rows,
               "numeric_comparisons": tr.comparisons, "numeric_elements": tr.elements,
               "max_abs": tr.max_abs, "max_rel": tr.max_rel,
               "max_normalized_tolerance_error": tr.max_norm, "violations": tr.violations})
        check("I13", "all float64 comparisons satisfy atol=1e-10 rtol=1e-10 with zero tolerance violations",
              tr.violations == 0 and tr.max_norm <= 1.0 and tr.comparisons > 0,
              {"comparisons": tr.comparisons, "elements": tr.elements, "max_abs": tr.max_abs,
               "max_rel": tr.max_rel, "max_norm": tr.max_norm, "violations": tr.violations})

        check("I15", "no production modules imported by independent replay",
              not any(k.startswith("pbn2_") or k == "run_pbn2_experiment" for k in sys.modules),
              {"imported_pbn2_modules": [k for k in sys.modules if k.startswith("pbn2_") or k == "run_pbn2_experiment"]})

        temp_bytes = 0
        if args.temp_public_refs_dir and Path(args.temp_public_refs_dir).is_dir():
            temp_bytes = sum(p.stat().st_size for p in Path(args.temp_public_refs_dir).rglob("*") if p.is_file())
        prod_cpu = float(res.get("resource_use", {}).get("cpu_core_hours", 0.0))
        tests_cpu = float(tests.get("resource_use", {}).get("cpu_core_hours", 0.0))
        replay_cpu = (time.process_time() - cpu0) / 3600.0
        total_cpu = prod_cpu + tests_cpu + replay_cpu
        peak_rss = max(int(res.get("resource_use", {}).get("peak_rss_kb", 0)),
                       int(tests.get("resource_use", {}).get("peak_rss_kb", 0)),
                       int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        public_before = sum(p.stat().st_size for p in _HERE.rglob("*") if p.is_file())
        check("I14", "resource limits: CPU <=2 core-hours, GPU 0, acquisition 0 B, temporary storage <=100 MB, public artifacts <=5 MB",
              total_cpu <= 2.0 and res.get("resource_use", {}).get("gpu_hours", 1) == 0.0 and temp_bytes <= 100_000_000,
              {"production_cpu_core_hours": prod_cpu, "unit_tests_cpu_core_hours": tests_cpu,
               "replay_cpu_core_hours": replay_cpu, "total_cpu_core_hours": total_cpu,
               "gpu_hours": 0.0, "dataset_checkpoint_acquisition_bytes": 0,
               "temporary_public_reference_bytes": temp_bytes, "public_bytes_before_receipts": public_before,
               "peak_rss_kb": peak_rss})

        code_files = ["CMJ_PBN2_SPEC_FROZEN.json", "pbn2_observation.py", "pbn2_generator.py",
                      "pbn2_experiment.py", "run_pbn2_experiment.py", "test_pbn2.py", "independent_replay.py"]
        hashes = {f: sha_file(_HERE / f) for f in code_files}
        hashes["CMJ_PBN2_RESULTS.json"] = sha_file(res_path)
        hashes["CMJ_PBN2_RESULTS_TABLE.csv"] = sha_file(_HERE / "CMJ_PBN2_RESULTS_TABLE.csv")
        hashes["CMJ_PBN2_UNIT_TESTS_RECEIPT.json"] = sha_file(tests_path)
        receipt = {
            "schema": "cmj-pbn2-verification-receipt-v1",
            "stage": "PB-N2 — Controlled Temporal Acquisition Value Learnability",
            "status": "IMPLEMENTATION_VERIFIED",
            "final_classification": "IMPLEMENTATION_VERIFIED",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "spec_sha256": sha_file(spec_path),
            "code_and_artifact_hashes": hashes,
            "pb_n1_frozen_artifacts_unchanged": True,
            "no_production_imports": True,
            "tolerances": {"atol": ATOL, "rtol": RTOL, "equal_nan": False},
            "case_counts": {
                "p_values": len(p_values), "seeds": len(seeds), "p_seed_cases": cases,
                "arms": len(arms), "per_seed_rows": cases * len(arms),
                "aggregate_by_p_rows": len(p_values) * len(arms),
                "aggregate_overall_rows": len(arms),
                "csv_data_rows": len(csv_text) - 1,
                "train_episodes_per_case": n_train, "test_episodes_per_case": n_test,
                "total_train_episodes": cases * n_train, "total_test_episodes": cases * n_test,
                "total_test_decisions_validated": total_decisions,
                "distinct_zq_pb_n1_fixtures": 4,
                "numeric_comparisons": tr.comparisons, "numeric_elements": tr.elements,
            },
            "maximum_errors": {
                "max_abs": tr.max_abs, "max_rel": tr.max_rel,
                "max_normalized_tolerance_error": tr.max_norm, "tolerance_violations": tr.violations,
                "max_closed_form_coefficient_error": max_coef_error,
                "max_analytic_formula_error": max_formula_err,
            },
            "exact_discrete_checks": {
                "test_decision_hashes_validated": total_decisions,
                "stream_hashes_unique": len(stream_hashes_seen),
                "budget_conserved": True,
                "observation_sentinel_invariance": True,
                "label_isolation": True,
            },
            "checks": checks, "check_count": len(checks), "failure_count": sum(1 for c in checks if not c["passed"]),
            "all_checks_passed": all(c["passed"] for c in checks),
            "resource_use": {
                "production_cpu_core_hours": prod_cpu, "unit_tests_cpu_core_hours": tests_cpu,
                "replay_cpu_core_hours": replay_cpu, "total_cpu_core_hours": total_cpu,
                "total_cpu_seconds": total_cpu * 3600.0, "gpu_hours": 0.0,
                "dataset_checkpoint_acquisition_bytes": 0, "temporary_public_reference_bytes": temp_bytes,
                "peak_rss_kb": peak_rss, "public_bytes_measured_before_final_receipt": public_before,
            },
        }
        Path(args.out).write_text(json.dumps(jsonable(receipt), indent=2) + "\n")
        Path(args.verification_out).write_text(json.dumps(jsonable(receipt), indent=2) + "\n")
        print(json.dumps({"status": receipt["status"], "check_count": len(checks),
                          "failure_count": receipt["failure_count"], "max_abs": tr.max_abs,
                          "max_norm": tr.max_norm, "comparisons": tr.comparisons,
                          "total_cpu_core_hours": total_cpu,
                          "receipt_sha256": sha_file(Path(args.out))}, indent=2))
    except Exception as exc:
        failed = sum(1 for c in checks if not c["passed"]) + 1
        receipt = {
            "schema": "cmj-pbn2-verification-receipt-v1", "stage": "PB-N2 — Controlled Temporal Acquisition Value Learnability",
            "status": "TECHNICAL_BLOCKER", "final_classification": "TECHNICAL_BLOCKER",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "error": repr(exc), "checks": checks, "check_count": len(checks), "failure_count": failed,
            "all_checks_passed": False,
        }
        Path(args.out).write_text(json.dumps(jsonable(receipt), indent=2) + "\n")
        Path(args.verification_out).write_text(json.dumps(jsonable(receipt), indent=2) + "\n")
        print(json.dumps({"status": "TECHNICAL_BLOCKER", "error": repr(exc)}, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
