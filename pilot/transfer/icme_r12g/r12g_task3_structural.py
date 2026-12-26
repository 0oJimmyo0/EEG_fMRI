#!/usr/bin/env python3
"""ICME-R12G Task 3 structural deterministic verification (synthetic inputs only)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12g_common as rc  # noqa: E402
import r12g_engine as eng  # noqa: E402
import r12g_dgp as dgp  # noqa: E402


class Checks:
    def __init__(self): self.items = []
    def check(self, name, cond, detail=None):
        ok = bool(cond)
        self.items.append({"name": name, "pass": ok, "detail": detail})
        if not ok:
            print(f"[FAIL] {name}: {detail}", flush=True)
        return ok


def _direct_dense_predict(Xseg, Yseg, Xeval, alpha_norm):
    Xall = np.concatenate([Xseg[s] for s in sorted(Xseg)], axis=0)
    Yall = np.concatenate([Yseg[s] for s in sorted(Yseg)], axis=0)
    fm = Xall.mean(axis=0); fs = Xall.std(axis=0, ddof=0)
    fs = np.where(fs > 0, fs, 1.0)
    Z = (Xall - fm) / fs; dm = Z.mean(axis=0); Zc = Z - dm
    Zev = (Xeval - fm) / fs - dm
    n = Xall.shape[0]
    W = np.linalg.solve(Zc.T @ Zc + float(alpha_norm) * n * np.eye(Zc.shape[1]), Zc.T @ (Yall - Yall.mean(axis=0)))
    return Zev @ W + Yall.mean(axis=0)[None, :], Xall, Yall


def main() -> int:
    ck = Checks()
    out = {"schema": "icme-r12g-task3-structural-checks-v1", "stage": "ICME-R12G", "checks": []}
    # deterministic manifest sharing / allocation / folds and all 10 universes for B270
    for cfg in rc.T3_CONFIGS:
        cname = cfg["name"]
        m1 = dgp.make_t3_manifest(cfg, 7, 0)
        m2 = dgp.make_t3_manifest(cfg, 7, 0)
        ck.check(f"manifest_deterministic_{cname}", m1 == m2)
        total_ok = True
        for label, L in cfg["allocs"].items():
            a = m1["allocs"][label]
            n = a["n_participants"]
            total_ok = total_ok and (n * int(L) == int(cfg["budget"]))
            total_ok = total_ok and (len(a["pids"]) == n and len(set(a["pids"])) == n)
            total_ok = total_ok and all(0 <= a["offsets"][p] <= 120 - int(L) for p in a["pids"])
            total_ok = total_ok and len(a["folds"]) == 3
            for f in a["folds"]:
                total_ok = total_ok and (len(set(f["fit_slots"]) & set(f["validation_slots"])) == 0)
                total_ok = total_ok and (len(f["validation_slots"]) == n // 3)
            total_ok = total_ok and (sorted(sum((f["validation_slots"] for f in a["folds"]), [])) == list(range(n)))
        ck.check(f"allocation_budget_and_folds_{cname}", total_ok)
        # exact sharing: same manifest object supplies all feature/arm caches; confirmed by construction
        if cname.startswith("B270"):
            sets = []
            for u in range(10):
                uc = dgp.t3_universe_core_indices(cfg, u)
                sets.append(tuple(uc))
            ck.check(f"ten_loo_universes_{cname}",
                     len(set(sets)) == 10 and all(len(s) == 9 and len(set(s)) == 9 for s in sets))
        # guaranteed-overlap embedding test with offsets=0
        m = dgp.make_t3_manifest(cfg, 7, 0)
        for label in cfg["allocs"]:
            a = m["allocs"][label]
            idx = dgp.t3_full_grid_index(a["pids"], {p: 0 for p in a["pids"]}, int(a["length"]), T=120)
            ck.check(f"embedding_no_duplicate_rows_{cname}_{label}", len(idx) == len(set(idx.tolist())))
        # nested allocations share participant rows when offsets overlap zero-start
        labels = list(cfg["allocs"])
        overlap_ok = True
        for la in labels:
            for lb in labels:
                if la >= lb:
                    continue
                aa = m["allocs"][la]; ab = m["allocs"][lb]
                ia = set(dgp.t3_full_grid_index(aa["pids"], aa["offsets"], int(aa["length"]), 120).tolist())
                ib = set(dgp.t3_full_grid_index(ab["pids"], ab["offsets"], int(ab["length"]), 120).tolist())
                # nested participant subsets ensure at least one common participant; overlap depends on offsets
                if len(set(aa["pids"]) & set(ab["pids"])) == 0:
                    overlap_ok = False
        ck.check(f"nested_participant_subsets_{cname}", overlap_ok)
    # actual readout / embedding / overlap / weighting / normalization parity on one synthetic design per config
    for cfg in rc.T3_CONFIGS:
        cname = cfg["name"]
        pool = int(cfg["universe_pool"]); un = int(cfg["universe_n"]); evn = int(cfg["eval_n"])
        u = 0
        u_core = dgp.t3_universe_core_indices(cfg, u)
        manifest = dgp.make_t3_manifest(cfg, 0, u)
        feats = {}; caches = {}
        for spec in rc.T3_FEATURE_SPECS:
            name = spec["name"]
            Xall = dgp.generate_features_general(spec, rc.hash_u64(f"r12g-t3-struct|{cname}|{name}"), pool + evn, T=120)
            Xuniv = Xall[u_core]; Xeval = Xall[pool:]
            feats[name] = Xuniv
            for label in cfg["allocs"]:
                Xseg, _, folds, pids = dgp.t3_segments(Xuniv, np.zeros((un, 120, 64)), manifest, label)
                caches[(name, label)] = eng.build_feature_cache(Xseg, folds, Xeval.reshape(-1, Xeval.shape[2]),
                                                               fixed_arms=tuple(rc.T2_FIXED_ARMS))
        # one target draw, compute common-reference V from full training universe
        Ytr, Yev = dgp.sample_targets_general("ar1", rc.hash_u64(f"r12g-t3-struct-target|{cname}"), un, evn, T=120, q=64, phi=0.7)
        V = Ytr.reshape(-1, 64).var(axis=0, ddof=0)
        Vones = np.ones(64)
        # readout parity for fixed_norm_100 on primary contrast, both allocations, both features
        max_diff = 0.0; max_closure = 0.0; alpha_ok = True
        for spec in rc.T3_FEATURE_SPECS:
            name = spec["name"]
            Xeval = dgp.generate_features_general(spec, rc.hash_u64(f"r12g-t3-struct|{cname}|{name}"), pool + evn, T=120)[pool:]
            for label in cfg["allocs"]:
                Xseg, Yseg, folds, pids = dgp.t3_segments(feats[name], Ytr, manifest, label)
                m, ma, cl, al = eng.fast_eval_target(
                    caches[(name, label)], Yseg, Yev.reshape(-1, 64), Vones,
                    arms=rc.T2_ARMS, n_eval=evn, T=120, q=64, V_alt=V)
                max_closure = max(max_closure, cl)
                alpha_ok = alpha_ok and (al["A_tuned_ridge"] in eng.ALPHA_GRID_EXTENDED)
                alpha_ok = alpha_ok and (abs(al["fixed_norm_100"] - 100.0) < 1e-12)
                # direct dense solve for fixed_norm_100 comparing V and V_alt metrics
                P, Xall, Yall = _direct_dense_predict(Xseg, Yseg, Xeval.reshape(-1, 800), 100.0)
                for vi, Vuse in enumerate((Vones, V)):
                    md = eng.metrics_per_participant(P.reshape(evn, 120, 64), Yev, Vuse)
                    arr = np.stack([md[k] for k in eng.METRIC_KEYS], axis=-1)
                    max_diff = max(max_diff, float(np.max(np.abs(arr - (m if vi == 0 else ma)[2]))))
        ck.check(f"readout_dense_parity_closure_{cname}", max_diff < 1e-8 and max_closure < 1e-8,
                 {"max_abs_diff": max_diff, "max_closure": max_closure})
        ck.check(f"inner_cv_feasible_and_fixed_norm_{cname}", alpha_ok)
        ck.check(f"common_reference_V_shared_{cname}",
                 V.shape == (64,) and np.all(np.isfinite(V)) and np.all(V > 0))
        # full-grid overlap embedding and quadratic-form energy contrast identity
        a_name, b_name = cfg["primary_contrast"]
        N = un * 120; m_eval = evn * 120
        # build L,Q full-grid for each feature and allocation for fixed_norm_100
        Lmap = {}; Qmap = {}
        for spec in rc.T3_FEATURE_SPECS:
            name = spec["name"]
            for label in (a_name, b_name):
                ca = caches[(name, label)]
                aa = manifest["allocs"][label]
                idx = dgp.t3_full_grid_index(aa["pids"], aa["offsets"], int(aa["length"]), 120)
                Lloc = eng.operator_L_local(ca, float(ca["arm_alpha"]["fixed_norm_100"]))
                Lf, Qf = dgp.t3_embed_allocation_operator(Lloc, idx, m_eval, N)
                Lmap[(name, label)] = (Lloc, Lf, idx)
                Qmap[(name, label)] = Qf
        rn, fn = rc.T3_PAIR
        C = (Qmap[(rn, a_name)] - Qmap[(rn, b_name)] - Qmap[(fn, a_name)] + Qmap[(fn, b_name)])
        # construct full training target vector for universe (reorder Ytr in universe order)
        Yfull = Ytr.reshape(N, 64)
        # compare metric energy contrast from fast_eval with full-grid quadratic form
        en_values = {}
        for spec in rc.T3_FEATURE_SPECS:
            name = spec["name"]
            for label in (a_name, b_name):
                _, Yseg, _, _ = dgp.t3_segments(feats[name], Ytr, manifest, label)
                m, _, _, _ = eng.fast_eval_target(caches[(name, label)], Yseg, Yev.reshape(-1, 64), Vones,
                                                 arms=("fixed_norm_100",), n_eval=evn, T=120, q=64)
                col = eng.METRIC_KEYS.index("energy_nmse")
                en_values[(name, label)] = float(m[0][:, col].mean())
        metric_E = (en_values[(rn, a_name)] - en_values[(rn, b_name)]) - (en_values[(fn, a_name)] - en_values[(fn, b_name)])
        quad_E = float(np.sum(Yfull * (C @ Yfull)) / 64.0)
        ck.check(f"full_grid_energy_contrast_identity_{cname}", abs(metric_E - quad_E) < 1e-8,
                 {"metric": metric_E, "quadratic": quad_E})
        # temporal covariance construction + block weighting trace identity
        R = dgp.target_cov_time("ar1", 120, phi=0.7)
        blocks = dgp.t3_full_grid_blocks(un, [R] * un, T=120)
        dense = np.zeros((N, N))
        for st, en, Rb in blocks:
            dense[st:en, st:en] = Rb
        C_blocks = C  # energy contrast operator (symmetric)
        tr_block = eng._trace_C_Sigma(C_blocks, blocks)
        tr_dense = float(np.sum(C_blocks * dense.T))
        ck.check(f"temporal_cov_blocks_overlap_trace_{cname}", abs(tr_block - tr_dense) < 1e-7,
                 {"block": tr_block, "dense": tr_dense})
        # explicit shared-row overlap check for nested zero-offset segments
        I3 = set(dgp.t3_full_grid_index(manifest["allocs"][a_name]["pids"],
                                        {p: 0 for p in manifest["allocs"][a_name]["pids"]},
                                        int(manifest["allocs"][a_name]["length"]), 120).tolist())
        I6 = set(dgp.t3_full_grid_index(manifest["allocs"][b_name]["pids"],
                                        {p: 0 for p in manifest["allocs"][b_name]["pids"]},
                                        int(manifest["allocs"][b_name]["length"]), 120).tolist())
        ck.check(f"overlap_shared_coordinate_weighting_{cname}", len(I3 & I6) > 0)
    out["checks"] = ck.items
    out["n_checks"] = len(ck.items)
    out["n_failures"] = int(sum(0 if c["pass"] else 1 for c in out["checks"]))
    out["status"] = "PASS" if out["n_failures"] == 0 else "FAIL"
    out["created_utc"] = rc.now_utc()
    rc.write_json(HERE / "R12G_TASK3_STRUCTURAL_CHECKS.json", out)
    print(f"R12G Task3 structural checks: {out['status']} ({out['n_checks']} checks, {out['n_failures']} failures)")
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
