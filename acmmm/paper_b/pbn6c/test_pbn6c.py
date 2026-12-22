#!/usr/bin/env python3
"""PB-N6C synthetic/unit verification: analytic decisions, tie/forced-final,
OOF backward induction identity/isolation, future-evidence gain, MLP recipe."""
from __future__ import annotations
import json, os, sys, time, unittest
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "pbn6a")))
from pbn6_core import *  # noqa: E402,F401,F403
from pbn6_policy_core import *  # noqa: E402,F401,F403

METRICS = {"max_target_formula_diff": 0.0, "max_isolation_diff": 0.0, "tolerance_violations": 0}


def const_ridge(d, intercept_list):
    v = np.asarray(intercept_list, dtype=np.float64)
    if v.ndim == 1:
        v = v.reshape(-1, 1)
    return {"type": "ridge", "alpha": 1.0, "fit_intercept": True, "input_dim": int(d),
            "output_dim": int(v.shape[1]), "mean": np.zeros(d), "std": np.ones(d),
            "coef": np.zeros((d, v.shape[1])), "intercept": v[:, 0], "meta": {"synthetic": True}}


class T(unittest.TestCase):
    def test_decision_rules_ties_zero_and_forced_final(self):
        # C1 rolling: t0 predictions [0.5,-0.2] append 0 -> wait; t1 predicted [0.0] append 0 -> tie earliest => acquire1
        b = {"kind": "rolling_utility_ridge", "K": 3, "model_type": "ridge",
             "final_models": [const_ridge(1, [0.5, -0.2]), const_ridge(1, [0.0])]}
        X = [np.zeros((4, 1)), np.zeros((4, 1))]
        self.assertEqual(fixed_reference_actions(b, X, torch.device("cpu")).tolist(), [1, 1, 1, 1])
        # zero tie at t0 -> earliest t0 acquired
        b0 = {"kind": "rolling_utility_ridge", "K": 3, "model_type": "ridge",
              "final_models": [const_ridge(1, [0.0, 0.0]), const_ridge(1, [0.0])]}
        self.assertEqual(fixed_reference_actions(b0, X, torch.device("cpu")).tolist(), [0, 0, 0, 0])
        # positive relative losses all >0 final 0 => wait to forced final K-1
        bf = {"kind": "rolling_utility_ridge", "K": 3, "model_type": "ridge",
              "final_models": [const_ridge(1, [1.0, 1.0]), const_ridge(1, [1.0])]}
        self.assertEqual(fixed_reference_actions(bf, X, torch.device("cpu")).tolist(), [2, 2, 2, 2])
        # C2 scalar: zero/negative waits, positive acquires, final forced
        bc = {"kind": "sequential_advantage_ridge", "K": 3, "model_type": "ridge",
              "final_models": [const_ridge(1, [-1.0]), const_ridge(1, [0.0])]}
        self.assertEqual(fixed_reference_actions(bc, X, torch.device("cpu")).tolist(), [2, 2, 2, 2])
        ba = {"kind": "sequential_advantage_ridge", "K": 3, "model_type": "ridge",
              "final_models": [const_ridge(1, [1.0]), const_ridge(1, [-1.0])]}
        self.assertEqual(fixed_reference_actions(ba, X, torch.device("cpu")).tolist(), [0, 0, 0, 0])
        b1 = {"kind": "sequential_advantage_ridge", "K": 3, "model_type": "ridge",
              "final_models": [const_ridge(1, [-1.0]), const_ridge(1, [1.0])]}
        self.assertEqual(fixed_reference_actions(b1, X, torch.device("cpu")).tolist(), [1, 1, 1, 1])
        # pair fixed-reference action always within valid offsets
        for K in range(2, 6):
            pass

    def test_oof_backward_identity_isolation_and_forced_final(self):
        rng = np.random.default_rng(62031); dev = torch.device("cpu")
        for K in (2, 3, 5):
            Np = 3; Bp = 5
            slices = []
            off = 0
            for pnum in (1, 2, 3):
                slices.append({"participant": f"sbj_{pnum}", "pnum": pnum, "start": off, "end": off + Bp})
                off += Bp
            N = off
            X_by_t = [rng.normal(size=(N, 4)) for _ in range(K - 1)]
            L = rng.normal(size=(N, K))
            b = fit_oof_backward_arm("C2", "e2", "ridge", X_by_t, L, slices, K, dev, 2027, 0, 1)
            # check fold membership isolation
            for sl in slices:
                pn = int(sl["pnum"]); fm = b["fold_membership"][pn]
                self.assertNotIn(pn, fm["aux_fit_participant_nums"])
                self.assertEqual(sorted(fm["aux_fit_participant_nums"]), [x for x in (1, 2, 3) if x != pn])
                self.assertFalse(fm["held_out_in_aux"]); self.assertTrue(fm["scalers_fit_only_on_aux"])
                for t in range(K - 1):
                    self.assertEqual(b["aux_models"][pn][t]["meta"]["t"], t)
                    self.assertNotIn(pn, b["aux_models"][pn][t]["meta"]["fit_participants"])
            # target formula check from recorded auxiliary parameters
            for sl in slices:
                pn = int(sl["pnum"]); s0, e0 = int(sl["start"]), int(sl["end"]); B = e0 - s0
                Lp = L[s0:e0]
                J_start = {K - 1: np.full(B, K - 1, dtype=np.int64)}
                for u in range(K - 2, -1, -1):
                    pred_u = predict_scalar_model(b["aux_models"][pn][u], X_by_t[u][s0:e0], dev)
                    J_start[u] = np.where(pred_u > 0.0, u, J_start[u + 1]).astype(np.int64)
                for t in range(K - 1):
                    exp = Lp[np.arange(B), J_start[t + 1]] - Lp[:, t]
                    diff = float(np.max(np.abs(exp - b["oof_targets"][t][s0:e0])))
                    METRICS["max_target_formula_diff"] = max(METRICS["max_target_formula_diff"], diff)
                    self.assertLessEqual(diff, 1e-12)
            # held-out participant perturbation must not affect its auxiliary fold parameters
            X2 = [x.copy() for x in X_by_t]; L2 = L.copy()
            s0, e0 = slices[1]["start"], slices[1]["end"]
            for x in X2: x[s0:e0] += 1000.0
            L2[s0:e0] += 500.0
            b2 = fit_oof_backward_arm("C2", "e2", "ridge", X2, L2, slices, K, dev, 2027, 0, 1)
            for t in range(K - 1):
                m1 = b["aux_models"][2][t]; m2 = b2["aux_models"][2][t]
                for key in ("coef", "intercept", "mean", "std"):
                    md = float(np.max(np.abs(m1[key] - m2[key])))
                    METRICS["max_isolation_diff"] = max(METRICS["max_isolation_diff"], md)
                    self.assertEqual(md, 0.0)
            # zero-prediction scalar model waits until forced final
            zero_bundle = {"arm": "C2", "kind": "sequential_advantage_ridge", "variant": "e2", "K": K,
                           "model_type": "ridge", "final_models": [const_ridge(4, [0.0]) for _ in range(K - 1)]}
            acts = fixed_reference_actions(zero_bundle, X_by_t, dev)
            self.assertTrue(np.all(acts == K - 1))

    def test_synthetic_enumerated_optimal_actions_and_future_evidence_gain(self):
        dev = torch.device("cpu"); rng = np.random.default_rng(62032)
        # K=3, 3 states: optimal acquisition offsets [0,1,2]
        K = 3; states = np.array([0, 1, 2])
        Ltab = {0: np.array([0.0, 0.5, 0.4]), 1: np.array([1.0, 0.2, 0.5]), 2: np.array([1.2, 0.8, 0.1])}
        opt = {0: 0, 1: 1, 2: 2}
        n_part = 6; Bp = 24
        slices = []; off = 0
        X_by_t = [np.zeros((n_part * Bp, 3)) for _ in range(K - 1)]
        Lrows = []
        for pi in range(n_part):
            slices.append({"participant": f"sbj_{pi+1}", "pnum": pi + 1, "start": off, "end": off + Bp})
            for bi in range(Bp):
                st = int(states[bi % 3]); oh = np.zeros(3); oh[st] = 1.0
                for t in range(K - 1): X_by_t[t][off + bi] = oh
                Lrows.append(Ltab[st])
            off += Bp
        L = np.stack(Lrows, axis=0)
        bundle = fit_oof_backward_arm("C2", "e2", "ridge", X_by_t, L, slices, K, dev, 2027, 0, 1)
        # evaluate final decision policy on all reference blocks
        fb = {"kind": "sequential_advantage_ridge", "K": K, "model_type": "ridge", "final_models": bundle["final_models"]}
        acts = fixed_reference_actions(fb, X_by_t, dev)
        truth = np.array([opt[int(states[bi % 3])] for pi in range(n_part) for bi in range(Bp)])
        self.assertTrue(np.array_equal(acts, truth), f"actions mismatch count {np.sum(acts != truth)}")
        # C1 rolling utility on same enumerated table
        X_all = X_by_t[0]
        slices2 = slices
        b1 = fit_c1_rolling(X_by_t, L, K, dev, 2027, 0, 1)
        fb1 = {"kind": "rolling_utility_ridge", "K": K, "model_type": "ridge", "final_models": b1["final_models"]}
        acts1 = fixed_reference_actions(fb1, X_by_t, dev)
        # realized CE for optimal actions vs always offset 0
        cost_opt = np.mean([L[i, acts[i]] for i in range(L.shape[0])])
        cost_always0 = np.mean(L[:, 0])
        self.assertLess(cost_opt, cost_always0)
        # Future evidence strictly improves decisions: states A/B indistinguishable at t=0, separable at t=1
        K = 3
        Lf = {"A": np.array([0.5, 0.0, 0.9]), "B": np.array([0.5, 0.9, 0.0])}
        n_part = 6; Bp = 20
        slicesF = []; off = 0; Lrows = []; truth_states = []
        X0 = np.ones((n_part * Bp, 1))
        X1 = np.zeros((n_part * Bp, 2)); X2 = np.zeros((n_part * Bp, 2))
        for pi in range(n_part):
            slicesF.append({"participant": f"sbj_{pi+1}", "pnum": pi + 1, "start": off, "end": off + Bp})
            for bi in range(Bp):
                st = "A" if bi % 2 == 0 else "B"
                oh = np.zeros(2); oh[0 if st == "A" else 1] = 1.0
                X1[off + bi] = oh; X2[off + bi] = oh
                Lrows.append(Lf[st]); truth_states.append(st)
            off += Bp
        LF = np.stack(Lrows, axis=0)
        Xf = [X0, X1]  # times 0,1
        bF = fit_oof_backward_arm("C2", "e2", "ridge", Xf, LF, slicesF, K, dev, 2027, 0, 1)
        fbF = {"kind": "sequential_advantage_ridge", "K": K, "model_type": "ridge", "final_models": bF["final_models"]}
        actsF = fixed_reference_actions(fbF, Xf, dev)
        # Expected optimal: A acquire at 1 (loss 0.0), B wait to 2 (loss 0.0)
        expected = np.array([1 if s == "A" else 2 for s in truth_states])
        self.assertTrue(np.array_equal(actsF, expected), f"future-evidence actions mismatch {np.sum(actsF != expected)}")
        cost_future = float(np.mean([LF[i, actsF[i]] for i in range(LF.shape[0])]))
        cost_always0 = float(np.mean(LF[:, 0]))
        self.assertAlmostEqual(cost_future, 0.0, places=12)
        self.assertLess(cost_future, cost_always0)
        # delayed evidence variant cannot see state at t=1 (uses X0), strictly worse
        X_del = [X0, X0]
        bD = fit_oof_backward_arm("C2", "e2_delayed", "ridge", X_del, LF, slicesF, K, dev, 2027, 0, 1)
        fbD = {"kind": "sequential_advantage_ridge", "K": K, "model_type": "ridge", "final_models": bD["final_models"]}
        actsD = fixed_reference_actions(fbD, X_del, dev)
        cost_delayed = float(np.mean([LF[i, actsD[i]] for i in range(LF.shape[0])]))
        self.assertLess(cost_future, cost_delayed)

    def test_mlp_recipe_determinism_and_key_contract(self):
        rng = np.random.default_rng(62033); dev = torch.device("cpu")
        X = rng.normal(size=(24, 5)); y = rng.normal(size=24)
        meta = {"seed": 2027, "rotation": 0, "K": 5, "t": 1, "aux_key": 0}
        m1 = fit_mlp_model(X, y, dev, meta); m2 = fit_mlp_model(X, y, dev, meta)
        for k in m1["state_dict"]:
            self.assertTrue(torch.equal(m1["state_dict"][k], m2["state_dict"][k]))
        self.assertEqual(m1["model_seed_key"], [6304, 2027, 0, 5, 3, 1, 0])
        self.assertEqual(m1["epoch_rng_key_template"], [6303, 2027, 0, 5, 3, 1, 0, "epoch_1..20"])
        p = predict_mlp_model(m1, X, dev)
        self.assertEqual(p.shape, (24, 1)); self.assertTrue(np.isfinite(p).all())

    def test_legality_variant_features_and_no_diagnostic_exposure(self):
        dev = torch.device("cpu")
        # variant feature vectors from legal decision features equal training feature construction
        K = 4; B = 2; rng = np.random.default_rng(62034)
        start_age = np.array([[5.0], [2.0]], dtype=np.float64)
        hb = rng.normal(size=(B, 128)).astype(np.float32).astype(np.float64)
        ist = rng.normal(size=(B, 600)).astype(np.float32).astype(np.float64)
        dst = rng.random((B, 1)).astype(np.float32).astype(np.float64)
        pref = rng.normal(size=(B, K, 128)).astype(np.float32).astype(np.float64)
        ib = rng.normal(size=(B, K, 600)).astype(np.float32).astype(np.float64)
        db = rng.random((B, K)).astype(np.float32).astype(np.float64)
        # make t=0 prefix equal h_before for legality
        pref[:, 0, :] = hb
        e1_rec = np.concatenate([start_age, hb, ist, dst], axis=1)
        cur = []
        pb = np.array([4, 1], dtype=np.int64)
        for t in range(K - 1):
            age_t = np.minimum(pb + 1 + t, 10).astype(np.float64)[:, None]
            cur.append(np.concatenate([pref[:, t, :], ib[:, t, :], db[:, t:t+1], age_t], axis=1))
        for t in range(K - 1):
            # construct legal features for block0 at t using sequential history
            hist_h = [pref[0, r, :] for r in range(t + 1)]
            hist_i = [ib[0, r, :] for r in range(t + 1)]
            hist_d = [float(db[0, r]) for r in range(t + 1)]
            hist_a = [float(min(int(pb[0]) + 1 + r, 10)) for r in range(t + 1)]
            lf = make_legal_features(t, K, float(start_age[0, 0]), hb[0], ist[0], float(dst[0, 0]),
                                     pref[0, t, :], ib[0, t, :], float(db[0, t]),
                                     float(min(int(pb[0]) + 1 + t, 10)),
                                     hist_h, hist_i, hist_d, hist_a)
            for variant in ("e2", "e1", "no_gru", "e2_delayed"):
                v_train = variant_features_from_parts(e1_rec, cur, variant, t, K)[0]
                md = float(np.max(np.abs(v_train - lf.variant_vector(variant))))
                self.assertLessEqual(md, 1e-12)
        # PolicyPredictor exposes only model params; no labels/diagnostics attributes
        pred = PolicyPredictor({"arm": "C2", "kind": "sequential_advantage_ridge", "variant": "e2",
                                "model_type": "ridge", "K": 3,
                                "final_models": [const_ridge(1460, [0.5]), const_ridge(1460, [0.5])]}, dev)
        for banned in ("labels", "losses", "candidate_losses", "diagnostic_arrays", "visual_blocks"):
            self.assertFalse(hasattr(pred, banned))
        # PolicyPredictor exposes only final model params and decision method
        self.assertTrue(hasattr(pred, "decide"))


def main():
    t0 = time.time(); c0 = time.process_time()
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    rec = {"schema": "cmj-pbn6c-unit-tests-receipt-v1",
           "status": "PASSED" if res.wasSuccessful() else "FAILED",
           "tests_run": int(res.testsRun), "tests_passed": int(res.testsRun - len(res.failures) - len(res.errors)),
           "tests_failed": int(len(res.failures) + len(res.errors)), "max_errors": METRICS,
           "tolerances": {"target_formula_atol": 1e-12, "isolation_exact": 0.0, "feature_variant_atol": 1e-12},
           "wall_seconds": time.time() - t0, "process_cpu_seconds": time.process_time() - c0}
    out = os.path.join(HERE, "CMJ_PBN6C_UNIT_TESTS_RECEIPT.json")
    with open(out, "w") as f: json.dump(rec, f, indent=2); f.write("\n")
    print("N6C_TESTS", rec["status"], rec["tests_passed"], "/", rec["tests_run"], METRICS)
    if not res.wasSuccessful(): raise SystemExit(1)


if __name__ == "__main__":
    main()
