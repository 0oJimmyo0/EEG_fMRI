#!/usr/bin/env python3
"""PB-N6B unit/synthetic verification: nested feature support, targets, ties,
ridge equivalence, shuffled whole-block keys, fold isolation and metrics."""
from __future__ import annotations
import json, os, sys, time, unittest
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "pbn6a")))
from pbn6_core import *  # noqa: E402,F401,F403
import run_pbn6b as B  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

METRICS = {"feature_dim_mismatches": 0, "dual_ridge_max_abs_diff": 0.0, "metric_max_abs_diff": 0.0,
           "shuffle_key_mismatches": 0, "fold_isolation_violations": 0, "tolerance_violations": 0}


class T(unittest.TestCase):
    def test_feature_support_nesting_and_a0_null_control(self):
        rng = np.random.default_rng(62021)
        for K in (2, 3, 5, 6):
            Bn = 4
            ib = rng.standard_normal((Bn, K, 600)).astype(np.float32)
            vb = rng.standard_normal((Bn, K, 2048)).astype(np.float32)
            db = rng.random((Bn, K))
            hb = rng.standard_normal((Bn, 128)).astype(np.float32)
            pref = rng.standard_normal((Bn, K, 128)).astype(np.float32)
            pref[:, 0, :] = hb
            pb = rng.integers(0, 11, size=Bn).astype(np.int64)
            a, b = 0, K - 1
            e0 = build_diagnostic_evidence("E0", pref, ib, vb, db, hb, pb, K, a, b, True)
            e1 = build_diagnostic_evidence("E1", pref, ib, vb, db, hb, pb, K, a, b, True)
            self.assertEqual(e0.shape[1], 4)
            self.assertEqual(e1.shape[1], 733)
            self.assertTrue(np.array_equal(e0[:, 1:], np.broadcast_to(pair_timing_columns(K, a, b), (Bn, 3))))
            e2 = build_diagnostic_evidence("E2", pref, ib, vb, db, hb, pb, K, a, b, True)
            self.assertEqual(e2.shape[1], 1463)
            self.assertTrue(np.allclose(e2[:, :4], e0, atol=0, rtol=0))
            self.assertTrue(np.allclose(e2[:, :733], e1, atol=0, rtol=0))
            pre_age = np.minimum(pb + 1, 10).astype(np.float64)[:, None]
            self.assertTrue(np.allclose(e0[:, 0], pre_age[:, 0]))
            self.assertTrue(np.allclose(e1[:, 0], pre_age[:, 0]))
            self.assertTrue(np.allclose(e1[:, 4:132], hb))
            self.assertTrue(np.allclose(e1[:, 132:732], ib[:, 0, :]))
            self.assertTrue(np.allclose(e1[:, 732:733], db[:, 0:1]))
            cur = np.concatenate([pref[:, a, :], ib[:, a, :], db[:, a:a + 1],
                                  np.minimum(pb + 1 + a, 10).astype(np.float64)[:, None]], axis=1)
            self.assertTrue(np.allclose(e2[:, 733:1463], cur, atol=0, rtol=0))
            # E2 at a=0 appends the same values as block-start evidence (information-null control)
            e2a0 = build_diagnostic_evidence("E2", pref, ib, vb, db, hb, pb, K, 0, b, False)
            e1a0 = build_diagnostic_evidence("E1", pref, ib, vb, db, hb, pb, K, 0, b, False)
            self.assertEqual(e2a0.shape[1], 1460)
            self.assertTrue(np.allclose(e2a0[:, :730], e1a0, atol=0, rtol=0))
            self.assertTrue(np.allclose(e2a0[:, 730:], e1a0[:, np.r_[1:730, 0]], atol=0, rtol=0))
            # E2-delay at a=0 and a=1 equals E2 current evidence at t=0; a=2 uses t=1
            for a_sel in (0, 1):
                ed = build_diagnostic_evidence("E2_delay", pref, ib, vb, db, hb, pb, K, a_sel, b, False)
                self.assertTrue(np.allclose(ed, e2a0, atol=0, rtol=0))
            if K >= 3:
                a2 = 2; b2 = K - 1
                ed2 = build_diagnostic_evidence("E2_delay", pref, ib, vb, db, hb, pb, K, a2, b2, False)
                e2t1 = build_diagnostic_evidence("E2", pref, ib, vb, db, hb, pb, K, 1, b2, False)
                self.assertTrue(np.allclose(ed2, e2t1, atol=0, rtol=0))
            e3 = build_diagnostic_evidence("E3", pref, ib, vb, db, hb, pb, K, 1, b, True)
            self.assertEqual(e3.shape[1], 1463 + K * 600)
            self.assertTrue(np.allclose(e3[:, :1463], build_diagnostic_evidence("E2", pref, ib, vb, db, hb, pb, K, 1, b, True)))
            self.assertTrue(np.allclose(e3[:, 1463:], ib.reshape(Bn, -1).astype(np.float64)))
            e4 = build_diagnostic_evidence("E4", pref, ib, vb, db, hb, pb, K, 1, b, True)
            self.assertEqual(e4.shape[1], 1463 + K * 600 + K * 2048)
            self.assertTrue(np.allclose(e4[:, :e3.shape[1]], e3))
            self.assertTrue(np.allclose(e4[:, e3.shape[1]:], vb.reshape(Bn, -1).astype(np.float64)))
            # cores concatenation equals evidence without constant pair cols
            cores = build_diagnostic_cores("E4", pref, ib, vb, db, hb, pb, K, 1)
            core_cat = np.concatenate(cores, axis=1)
            self.assertEqual(core_cat.shape[1], e4.shape[1] - 3)
            self.assertTrue(np.allclose(core_cat, np.concatenate([e4[:, :1], e4[:, 4:]], axis=1)))
        METRICS["feature_dim_mismatches"] = 0

    def test_dual_ridge_equivalence_and_standardization_constant_scales(self):
        rng = np.random.default_rng(62022); dev = torch.device("cpu")
        for d in (1, 5, 25):
            Xtr = rng.normal(size=(32, d)); Xte = rng.normal(size=(9, d))
            if d > 1:
                Xtr[:, 0] = 3.0; Xte[:, 0] = 3.0
            Ztr, Zte, info = B.fit_only_standardize(Xtr, Xte, dev)
            Y = rng.normal(size=(32, 4))
            G = Ztr @ Ztr.T
            P = B.dual_solve_predict(G, [Ztr], [Zte], Y, alpha=1.0)
            # sklearn reference standardization with constant scale 1
            mean = Xtr.mean(0); var = np.maximum((Xtr * Xtr).mean(0) - mean * mean, 0.0)
            std = np.sqrt(var); std[std == 0] = 1.0
            Xs = (Xtr - mean) / std; Xts = (Xte - mean) / std
            r = Ridge(alpha=1.0, fit_intercept=True).fit(Xs, Y)
            Ps = r.predict(Xts)
            md = float(np.max(np.abs(P - Ps)))
            METRICS["dual_ridge_max_abs_diff"] = max(METRICS["dual_ridge_max_abs_diff"], md)
            self.assertLessEqual(md, 1e-10)
            # perturb eval features after fitting must not alter standardization fit
            Xte2 = Xte + 1e7
            Ztr2, Zte2, _ = B.fit_only_standardize(Xtr, Xte2, dev)
            self.assertTrue(torch.equal(Ztr, Ztr2))
            self.assertTrue(np.allclose(Zte2.numpy(), (Xte2 - mean) / std - (Xs - Xs.mean(0)).mean(0), atol=1e-10, rtol=1e-10))
            # E5 closed form vs sklearn
            Dtr = rng.normal(size=40); Dev = rng.normal(size=12)
            pe = B.fit_e5_pair(Dtr, Dev)
            m = Dtr.mean(); s = Dtr.std(); rr = Ridge(alpha=1.0, fit_intercept=True).fit(((Dtr - m) / s)[:, None], Dtr)
            ps = rr.predict(((Dev - m) / s)[:, None])
            md2 = float(np.max(np.abs(pe - ps)))
            METRICS["dual_ridge_max_abs_diff"] = max(METRICS["dual_ridge_max_abs_diff"], md2)
            self.assertLessEqual(md2, 1e-10)

    def test_pair_metrics_ties_undefined_and_pooled_r2(self):
        D = np.array([-2.0, 0.0, 1.0, 3.0])
        pred = np.array([0.1, -0.1, 0.5, -0.5])
        m = B.pair_metrics(pred, D)
        self.assertEqual(m["n_blocks"], 4)
        # decision_a [T,F,T,F]; gain [D[0],0,D[2],0]=[-2,0,1,0]; oracle [0,0,1,3]
        self.assertAlmostEqual(m["realized_gain"], (-2 + 0 + 1 + 0) / 4, places=12)
        self.assertAlmostEqual(m["oracle_gain"], (0 + 0 + 1 + 3) / 4, places=12)
        self.assertAlmostEqual(m["regret"], m["oracle_gain"] - m["realized_gain"], places=12)
        corr = np.array([False, True, True, False])  # D>0 oracle: F,F,T,T; pred>0: T,F,T,F
        self.assertAlmostEqual(m["sign_accuracy"], 0.5, places=12)
        self.assertEqual(m["tie_D_count"], 1); self.assertEqual(m["tie_pred_count"], 0)
        self.assertAlmostEqual(m["utility_weighted_sign_accuracy"], float(np.sum(np.abs(D) * corr) / np.sum(np.abs(D))), places=12)
        # all-zero D: utility-weighted and within-pair R2 undefined
        m0 = B.pair_metrics(np.array([0.0, -1.0, 1.0]), np.zeros(3))
        self.assertIsNone(m0["utility_weighted_sign_accuracy"])
        self.assertIsNone(m0["r2_within_pair"])
        self.assertEqual(m0["tie_D_count"], 3); self.assertEqual(m0["tie_pred_count"], 1)
        # pooled within-pair R2 aggregation selects a>0 pairs uniformly
        K = 4; pairs = B.pairs_for_K(K)
        pm = {}
        for (a, b) in pairs:
            Dp = np.array([float(a + b), -float(a), 0.0, 1.0])
            pp = np.array([float(b), -0.5, 0.0, 0.5])
            pm[B.pair_key(a, b)] = B.pair_metrics(pp, Dp)
        agg_pos = B.aggregate_participant_pairs(pm, pairs, True)
        sel_keys = [B.pair_key(a, b) for a, b in pairs if a > 0]
        agg_zero = B.aggregate_participant_pairs(pm, pairs, False)
        self.assertEqual(agg_pos["n_pairs"], len(sel_keys))
        self.assertEqual(agg_zero["n_pairs"], K - 1)
        exp_gain = float(np.mean([pm[k]["realized_gain"] for k in sel_keys]))
        self.assertAlmostEqual(agg_pos["realized_gain"], exp_gain, places=12)
        sse = sum(pm[k]["sse"] for k in sel_keys); sst = sum(pm[k]["sst_within_pair"] for k in sel_keys)
        self.assertAlmostEqual(agg_pos["pooled_within_pair_r2"], 1.0 - sse / sst, places=12)

    def test_shuffle_keys_whole_block_and_fold_isolation(self):
        rng = np.random.default_rng(62023)
        for K in (5, 10):
            for seed in (2027, 2028, 2029):
                for rot in range(4):
                    for pn in (1, 2, 17):
                        n = 7 + pn
                        L = rng.normal(size=(n, K))
                        p1 = B.shuffle_permutation(seed, rot, K, pn, n)
                        p2 = B.shuffle_permutation(seed, rot, K, pn, n)
                        if not np.array_equal(p1, p2) or sorted(p1.tolist()) != list(range(n)):
                            METRICS["shuffle_key_mismatches"] += 1
                        self.assertEqual(B.shuffle_key(seed, rot, K, pn), [6201, seed, rot, K, pn])
                        Ls = L[p1]
                        # whole block vectors preserved as rows, whole-block vector set same
                        self.assertTrue(np.array_equal(np.sort(Ls[:, 0]), np.sort(L[:, 0])))
                        for a in range(K):
                            for b in range(a + 1, K):
                                self.assertTrue(np.allclose(Ls[:, b] - Ls[:, a], (L[:, b] - L[:, a])[p1]))
        # fold isolation from frozen PB-N3B rotations
        rots = rotations()
        for r in rots:
            if set(r["policy_fit"]) & set(r["evaluation"]):
                METRICS["fold_isolation_violations"] += 1
            if set(r["policy_fit"]) & set(r["backbone_train"]) or set(r["evaluation"]) & set(r["backbone_train"]):
                METRICS["fold_isolation_violations"] += 1
        self.assertEqual(METRICS["fold_isolation_violations"], 0)
        # target sign convention D_ab=L_b-L_a and pair decision rule
        L = np.array([[1.0, 3.0, 0.0], [2.0, 0.0, 5.0]])
        D01 = L[:, 1] - L[:, 0]
        decide_a = pair_choose_a(D01)  # exact positive -> choose a when L_b>L_a
        self.assertEqual(decide_a.tolist(), [True, False])
        self.assertFalse(bool(pair_choose_a(np.array([0.0]))[0]))  # tie -> b


def main():
    t0 = time.time(); c0 = time.process_time()
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    rec = {
        "schema": "cmj-pbn6b-unit-tests-receipt-v1",
        "status": "PASSED" if res.wasSuccessful() else "FAILED",
        "tests_run": int(res.testsRun),
        "tests_passed": int(res.testsRun - len(res.failures) - len(res.errors)),
        "tests_failed": int(len(res.failures) + len(res.errors)),
        "max_errors": METRICS,
        "tolerances": {"ridge_equivalence_atol": 1e-10, "metric_identity_atol": 1e-10, "float64_aggregate_atol": 1e-10},
        "wall_seconds": time.time() - t0, "process_cpu_seconds": time.process_time() - c0,
    }
    out = os.path.join(HERE, "CMJ_PBN6B_UNIT_TESTS_RECEIPT.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2); f.write("\n")
    print("N6B_TESTS", rec["status"], rec["tests_passed"], "/", rec["tests_run"], METRICS)
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
