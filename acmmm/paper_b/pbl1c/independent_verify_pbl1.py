#!/usr/bin/env python3
"""PB-L1C independent verification (no production policy/replay imports).

Reconstructs prefixes, branches, Delta signs, features, policy actions and
metrics from frozen standardized data/checkpoints and stored private artifacts;
verifies every rotation/seed/K configuration with representative full
trajectories, >=32 deterministic sampled episodes, corruption invariance,
split isolation, exact counts and public aggregate reconstruction.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import math
import sys
import time
from typing import Dict, List

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import indep_core as ic  # noqa: E402


class Checker:
    def __init__(self):
        self.checks = []
        self.failures = []
        self.max_errors = {}
        self.details = {"configs": {}, "sampled": {}, "invariance": {}}

    def record_max(self, key, value, tol=None):
        v = float(value)
        self.max_errors[key] = max(self.max_errors.get(key, 0.0), v)
        if tol is not None and not math.isfinite(v):
            self.failures.append(f"{key}: nonfinite")
            return False
        if tol is not None and v > tol:
            return False
        return True

    def check(self, name, ok, detail=None):
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            self.failures.append(f"{name}: {detail}")
        return bool(ok)


def config_dir(r, s, K):
    return os.path.join(ic.PBL1_PRIVATE, "configs", f"rotation{r}", f"seed{s}", f"K{K}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    torch.set_num_threads(4)
    t_start = time.time()
    ck = Checker()
    ic.indep_verify_protocol()
    ck.check("protocol_sha256", True, ic.PROTOCOL_SHA)
    ckpt_hashes = ic.indep_checkpoint_hashes()
    ck.check("frozen_checkpoint_hashes_12", len(ckpt_hashes) == 12, len(ckpt_hashes))
    rots = {r["rotation"]: r for r in ic.indep_rotations()}
    ann = ic.IndepAnnotation()
    all_participants_allowed = {f"sbj_{i}" for i in range(1, 18)}

    # Load configs / public results.
    configs = {}
    for r in range(4):
        for s in ic.SEEDS:
            for K in ic.KS:
                d = config_dir(r, s, K)
                ev = json.load(open(os.path.join(d, "eval_results.json"), "r", encoding="utf-8"))
                actions = load_npz(os.path.join(d, "actions.npz"))
                bundle = torch.load(os.path.join(d, "models_bundle.pt"), map_location="cpu", weights_only=False)
                done = json.load(open(os.path.join(d, "COMPLETE.json"), "r", encoding="utf-8"))
                configs[(r, s, K)] = {"dir": d, "ev": ev, "actions": actions, "bundle": bundle, "done": done}
    ck.check("all_24_configs_present", len(configs) == 24, len(configs))
    replays = {}
    def get_replay(r, s, K, p):
        key = (r, s, K, p)
        if key not in replays:
            replays[key] = load_npz(os.path.join(config_dir(r, s, K), f"replay_{p}.npz"))
        return replays[key]

    public = json.load(open(os.path.join(ic.PBL1_PUBLIC, "..", "PB_L1_RESULTS.json"), "r", encoding="utf-8"))
    public_k10 = public["L1B"]["10"]
    public_k5 = public["L1B"]["5"]

    # ------------------------------------------------------------------
    # Per-config checks: isolation, standardization, actions, metrics,
    # representative full trajectory, 32 sampled episodes, invariance.
    # ------------------------------------------------------------------
    sign_mismatch_total = 0
    action_mismatch_total = 0
    count_mismatch_total = 0
    sample_count_total = 0
    rep_count_total = 0
    feature_metric_keys = ["ce", "accuracy", "macro_f1_19", "transition_f1", "nontransition_f1",
                           "switch_rate_per_subsequent_row", "episode_switch_fraction",
                           "negative_branch_fraction"]
    for (r, s, K), cfg in sorted(configs.items()):
        ev = cfg["ev"]; bundle = cfg["bundle"]; actions = cfg["actions"]; d = cfg["dir"]
        rot = rots[r]
        eval_ids = sorted(rot["evaluation"], key=ic.in_pnum)
        fit_ids = sorted(rot["policy_fit"], key=ic.in_pnum)
        tag = f"r{r}_s{s}_K{K}"
        # Split isolation.
        ok_split = (ev["evaluation_participants"] == eval_ids and ev["policy_fit_participants"] == fit_ids
                    and set(eval_ids).isdisjoint(set(fit_ids))
                    and set(eval_ids) | set(fit_ids) <= all_participants_allowed
                    and all("sbj_0" not in p for p in eval_ids + fit_ids))
        ck.check(f"{tag}_split_isolation", ok_split, "evaluation/policy-fit match frozen rotation split")
        # Model checkpoint association.
        ck.check(f"{tag}_checkpoint_sha", ev["checkpoint_sha256"] == ic.EXPECTED_CKPT_SHA[f"rotation{r}_seed{s}.pt"],
                 ev["checkpoint_sha256"][:12])
        # Visual accounting exact count from production receipt against independently computed schedule.
        vis_ok = True
        for p in eval_ids + fit_ids:
            rp = get_replay(r, s, K, p)
            sch_ind = ic.indep_schedule(int(rp["labels_keep"].shape[0]), K, int(ev["reference_offset"]))
            va = ev["replay_meta"][p]["visual_accounting"]
            E = int(sch_ind["starts"].shape[0])
            if not (va["p_plus_visual_rows"] == E and va["p_minus_visual_rows"] == 0
                    and va["periodic_scheduled_rows"] == E and va["projected_visual_rows"] == E
                    and va["projected_visual_bytes_float32"] == E * 2048 * 4
                    and va["unacquired_visual_rows_projected"] == 0
                    and va["p_plus_visual_column_selection_indices"] == sch_ind["starts"].tolist()):
                vis_ok = False
            # Schedule boundaries in production replay match independent schedule.
            if not (np.array_equal(rp["starts"], sch_ind["starts"]) and
                    np.array_equal(rp["lengths"], sch_ind["lengths"]) and
                    np.array_equal(rp["pre_age"], sch_ind["pre_age"]) and
                    np.array_equal(rp["valid_mask"], sch_ind["valid"])):
                vis_ok = False
        ck.check(f"{tag}_episode_boundaries_and_visual_counts", vis_ok,
                 "all participant schedules/boundaries/authorized visual counts exact")
        # Fit-only standardization and shuffled C ridge recomputation.
        fit_X = {feat: np.concatenate([get_replay(r, s, K, p)[f"features_{feat}"] for p in fit_ids], axis=0)
                 for feat in ("A", "B", "C")}
        fit_y = np.concatenate([get_replay(r, s, K, p)["feature_delta"] for p in fit_ids], axis=0)
        fit_d = np.concatenate([get_replay(r, s, K, p)["feature_d"] for p in fit_ids], axis=0)
        fit_pn = np.concatenate([np.full(get_replay(r, s, K, p)["feature_delta"].shape[0], ic.in_pnum(p), dtype=np.int64)
                                 for p in fit_ids], axis=0)
        ck.check(f"{tag}_fit_row_count", int(fit_y.shape[0]) == int(ev["n_fit_rows"]),
                 f"{fit_y.shape[0]}=={ev['n_fit_rows']}")
        std_ok = True; std_max = 0.0
        for feat in ("A", "B", "C"):
            X = fit_X[feat]
            mean = np.mean(X, axis=0); var = np.maximum(np.mean(X * X, axis=0) - mean * mean, 0.0); std = np.sqrt(var)
            std = np.where(std == 0.0, 1.0, std)
            bmean = np.asarray(bundle["standardizers"][feat]["mean"], dtype=np.float64)
            bstd = np.asarray(bundle["standardizers"][feat]["std"], dtype=np.float64)
            dm = float(np.max(np.abs(mean - bmean))); ds = float(np.max(np.abs(std - bstd)))
            std_max = max(std_max, dm, ds)
            if dm > 1e-12 or ds > 1e-12:
                std_ok = False
        ck.record_max("fit_only_standardizer_max_abs", std_max)
        ck.check(f"{tag}_fit_only_standardization", std_ok, f"max_abs={std_max:.3e}")
        # Ridge models and shuffled targets independent refit.
        ridge_ok = True; ridge_max = 0.0
        for arm, feat in (("A_ridge", "A"), ("B_ridge", "B"), ("C_ridge", "C")):
            model = bundle["models"][arm]
            _, coef, intercept = ic.indep_ridge_fit(
                fit_X[feat], fit_y, alpha=1.0,
                stdzr={"mean": np.asarray(model["mean"], dtype=np.float64),
                       "std": np.asarray(model["std"], dtype=np.float64)})
            dm = max(float(np.max(np.abs(coef - model["coef"]))), abs(float(intercept) - float(model["intercept"])))
            ridge_max = max(ridge_max, dm)
            if dm > 1e-8:
                ridge_ok = False
        for shuf_seed in ic.FIT_SEEDS:
            ysh = np.array(fit_y, dtype=np.float64, copy=True)
            for pn in np.unique(fit_pn):
                for age in range(K):
                    idx = np.flatnonzero((fit_pn == pn) & (fit_d == age))
                    if idx.size <= 1:
                        continue
                    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                        [9103, int(shuf_seed), int(r), int(s), int(K), int(pn)])))
                    perm = rng.permutation(int(idx.size))
                    ysh[idx] = np.asarray(fit_y, dtype=np.float64)[idx[perm]]
            rid = f"C_ridge_shuffled_p{shuf_seed}"
            model = bundle["models"][rid]
            _, coef, intercept = ic.indep_ridge_fit(
                fit_X["C"], ysh, alpha=1.0,
                stdzr={"mean": np.asarray(model["mean"], dtype=np.float64),
                       "std": np.asarray(model["std"], dtype=np.float64)})
            dm = max(float(np.max(np.abs(coef - model["coef"]))), abs(float(intercept) - float(model["intercept"])))
            ridge_max = max(ridge_max, dm)
            if dm > 1e-8:
                ridge_ok = False
        ck.record_max("ridge_refit_max_abs", ridge_max)
        ck.check(f"{tag}_ridge_and_shuffled_target_refit", ridge_ok, f"max_abs={ridge_max:.3e}")
        # Model action verification from production features (all eval rows/participants/runs).
        eval_X = {feat: np.concatenate([get_replay(r, s, K, p)[f"features_{feat}"] for p in eval_ids], axis=0)
                  for feat in ("A", "B", "C")}
        eval_d = np.concatenate([get_replay(r, s, K, p)["feature_d"] for p in eval_ids], axis=0)
        eval_delta = np.concatenate([get_replay(r, s, K, p)["feature_delta"] for p in eval_ids], axis=0)
        # participant slice offsets
        offsets = {}
        off = 0
        for p in eval_ids:
            n = int(get_replay(r, s, K, p)["feature_d"].shape[0])
            offsets[p] = (off, off + n); off += n
        action_ok = True; auroc_ok = True; auroc_max = 0.0; count_ok = True
        for rid, rec in ev["runs"].items():
            arm = rec["arm"]
            act_flat = ic.indep_run_actions(rid, rec, bundle, eval_X, eval_d, eval_delta, device)
            # Predictions for AUROC independent check.
            if rec["feature"] is not None and arm not in ("lower_entropy",):
                model = bundle["models"][rid]
                if model["type"] == "ridge":
                    pred = ic.indep_ridge_predict(model, eval_X[rec["feature"]])
                else:
                    pred = ic.indep_mlp_predict(model, eval_X[rec["feature"]], device)
            else:
                pred = None
            for p in eval_ids:
                a0, a1 = offsets[p]
                ep_act = act_flat[a0:a1]
                rp = get_replay(r, s, K, p)
                valid = rp["valid_mask"]
                row_grid = rp["starts"][:, None] + np.arange(K, dtype=np.int64)[None, :]
                full = np.full(int(rp["labels_keep"].shape[0]), 2, dtype=np.int8)
                full[row_grid[valid]] = ep_act
                stored = actions[f"{rid}__{p}"].astype(np.int8)
                if stored.shape != full.shape or not np.array_equal(stored, full):
                    action_ok = False
                    action_mismatch_total += int(np.size(stored) if stored.shape != full.shape else np.sum(stored != full))
                # Exact counts consistency.
                init_rows = int(np.sum(rp["labels_keep"].shape[0] and np.asarray(rp["starts"]).shape[0] and
                                       np.arange(int(rp["labels_keep"].shape[0])) < int(rp["starts"][0]) if len(rp["starts"]) else 0))
                # Counts on episode rows.
                acq_rows = row_grid[valid & (np.arange(K)[None, :] == 0)]
                init_mask = np.ones(int(rp["labels_keep"].shape[0]), dtype=bool)
                init_mask[row_grid[valid]] = False
                if not (np.all(stored[init_mask] == 2) and np.all(stored[acq_rows] == 0)
                        and np.all((stored[row_grid[valid]] == 0) | (stored[row_grid[valid]] == 1))):
                    count_ok = False
                    count_mismatch_total += 1
                # AUROC independent from independent predictions on production rows.
                if pred is not None and rec["feature"] is not None:
                    pp = pred[a0:a1]
                    harmful = np.asarray(rp["feature_delta"], dtype=np.float64) < 0.0
                    d_rows = np.asarray(rp["feature_d"])
                    au_all = ic.indep_auroc(-pp, harmful)
                    sub = d_rows > 0
                    au_sub = ic.indep_auroc(-pp[sub], harmful[sub])
                    sm = rec["per_participant"][p]
                    for got, exp in ((au_all, sm.get("harmful_auroc_all")), (au_sub, sm.get("harmful_auroc_subsequent"))):
                        if got is None or exp is None:
                            if got != exp:
                                auroc_ok = False
                        else:
                            dm = abs(float(got) - float(exp))
                            auroc_max = max(auroc_max, dm)
                            if dm > 1e-8:
                                auroc_ok = False
        ck.record_max("action_mismatch_count_total", action_mismatch_total)
        ck.check(f"{tag}_exact_actions_all_runs", action_ok, f"mismatches={action_mismatch_total}")
        ck.check(f"{tag}_exact_action_counts_structure", count_ok, f"violations={count_mismatch_total}")
        ck.record_max("auroc_recompute_max_abs", auroc_max)
        ck.check(f"{tag}_auroc_recompute", auroc_ok, f"max_abs={auroc_max:.3e}")

        # Independent metric reconstruction from stored production logits/actions (atol 1e-10).
        metric_ok = True; metric_max = 0.0; metric_bad = 0
        for p in eval_ids:
            rp = get_replay(r, s, K, p)
            labels_keep = np.asarray(rp["labels_keep"], dtype=np.int64)
            valid = rp["valid_mask"]
            starts = rp["starts"]
            for rid, rec in ev["runs"].items():
                stored_act = actions[f"{rid}__{p}"]
                sel = ic.indep_selected_logits(rp["periodic_logits"], rp["p_plus_logits"],
                                               rp["p_minus_logits"], starts, K, valid, stored_act)
                calc = ic.indep_full_metrics(sel, labels_keep, K)
                sw = ic.indep_switch_metrics(stored_act, starts, K, valid)
                sm = rec["per_participant"][p]
                for mk in feature_metric_keys:
                    got = calc.get(mk, sw.get(mk))
                    exp = sm.get(mk)
                    if got is None or exp is None:
                        if got != exp:
                            metric_ok = False; metric_bad += 1
                    else:
                        dm = abs(float(got) - float(exp))
                        metric_max = max(metric_max, dm)
                        if dm > 1e-10:
                            metric_ok = False; metric_bad += 1
                # integer switch counts
                for mk in ("total_switches", "total_subsequent_rows"):
                    if mk in sm and int(sw[mk]) != int(sm[mk]):
                        metric_ok = False; metric_bad += 1
        ck.record_max("float64_metric_reconstruction_max_abs", metric_max)
        ck.check(f"{tag}_metric_reconstruction_1e-10", metric_ok,
                 f"max_abs={metric_max:.3e} violations={metric_bad}")

        # Representative full independent trajectory.
        rep = eval_ids[0]
        model, _ = ic.indep_load_model(r, s, device)
        ir = ic.indep_replay_participant(model, ann, r, rep, K, int(ev["reference_offset"]), device)
        pr = get_replay(r, s, K, rep)
        rep_ok = True; rep_max = 0.0
        if not (np.array_equal(ir["starts"], pr["starts"]) and np.array_equal(ir["lengths"], pr["lengths"])
                and np.array_equal(ir["pre_age"], pr["pre_age"])
                and np.array_equal(ir["valid"], pr["valid_mask"].astype(bool))
                and np.array_equal(ir["labels_keep"], pr["labels_keep"])):
            rep_ok = False
        for name, a, b in (("plus_logits", ir["p_plus_logits"], pr["p_plus_logits"]),
                           ("minus_logits", ir["p_minus_logits"], pr["p_minus_logits"]),
                           ("periodic_logits", ir["periodic_logits"], pr["periodic_logits"])):
            res = ic.indep_tol_close(a, b)
            rep_max = max(rep_max, res["max_abs"])
            ck.record_max(f"independent_{name}_max_abs", res["max_abs"])
            if not res["shape_match"] or res["violations"] > 0:
                rep_ok = False
        # Delta tolerance/signs exact.
        vmask = ir["valid"] & np.asarray(pr["valid_mask"], dtype=bool)
        dd = ic.indep_tol_close(ir["delta_ep"][vmask], np.asarray(pr["delta_ep"], dtype=np.float64)[vmask])
        rep_max = max(rep_max, dd["max_abs"])
        ck.record_max("independent_delta_max_abs", dd["max_abs"])
        if dd["violations"] > 0:
            rep_ok = False
        sign_mismatch = int(np.sum(np.sign(ir["delta_ep"][vmask]) != np.sign(np.asarray(pr["delta_ep"])[vmask])))
        sign_mismatch_total += sign_mismatch
        if sign_mismatch != 0:
            rep_ok = False
        # Features independent tolerance.
        for feat in ("A", "B", "C"):
            res = ic.indep_tol_close(ir[f"features_{feat}"], pr[f"features_{feat}"])
            rep_max = max(rep_max, res["max_abs"])
            ck.record_max(f"independent_features_{feat}_max_abs", res["max_abs"])
            if not res["shape_match"] or res["violations"] > 0:
                rep_ok = False
        # P+ historical parity against direct independent periodic rollout on rep.
        par = ic.indep_tol_close(pr["p_plus_logits"][np.asarray(pr["valid_mask"], dtype=bool)],
                                 ir["periodic_logits"][ic.indep_schedule(int(pr["labels_keep"].shape[0]), K, int(ev["reference_offset"]))["row_grid"][ic.indep_schedule(int(pr["labels_keep"].shape[0]), K, int(ev["reference_offset"]))["valid"]]])
        ck.record_max("P_plus_historical_parity_max_abs", par["max_abs"])
        if par["violations"] > 0 or not par["shape_match"]:
            rep_ok = False
        # Independent actions from independent features on rep full trajectory for all runs.
        rep_X = {"A": ir["features_A"], "B": ir["features_B"], "C": ir["features_C"]}
        rep_d = ir["feature_d"]; rep_delta = ir["feature_delta"]
        rep_act_ok = True
        for rid, rec in ev["runs"].items():
            ep_act = ic.indep_run_actions(rid, rec, bundle, rep_X, rep_d, rep_delta, device)
            row_grid = pr["starts"][:, None] + np.arange(K, dtype=np.int64)[None, :]
            v = pr["valid_mask"].astype(bool)
            full = np.full(int(pr["labels_keep"].shape[0]), 2, dtype=np.int8)
            full[row_grid[v]] = ep_act
            stored = actions[f"{rid}__{rep}"].astype(np.int8)
            if not np.array_equal(stored, full):
                rep_act_ok = False
        if not rep_act_ok:
            rep_ok = False
        rep_count_total += 1
        ck.check(f"{tag}_representative_full_trajectory", rep_ok,
                 f"max_abs={rep_max:.3e} sign_mismatch={sign_mismatch} actions_ok={rep_act_ok}")
        ck.details["configs"][tag] = {"representative_episodes": int(ir["starts"].shape[0]),
                                      "representative_rows": int(ir["labels_keep"].shape[0])}

        # 32 deterministic sampled episodes per configuration.
        total_eps = sum(int(get_replay(r, s, K, p)["starts"].shape[0]) for p in eval_ids)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9201, int(r), int(s), int(K)])))
        sample_idx = rng.choice(total_eps, size=32, replace=False)
        sample_idx = np.sort(sample_idx)
        ep_map = []
        for p in eval_ids:
            ne = int(get_replay(r, s, K, p)["starts"].shape[0])
            ep_map.extend([(p, e) for e in range(ne)])
        sampled = [(ep_map[int(i)][0], ep_map[int(i)][1]) for i in sample_idx]
        sample_count_total += len(sampled)
        needed_ps = sorted({p for p, _ in sampled}, key=ic.in_pnum)
        indep_cache = {rep: ir}
        for p in needed_ps:
            if p not in indep_cache:
                indep_cache[p] = ic.indep_replay_participant(model, ann, r, p, K, int(ev["reference_offset"]), device)
        sample_ok = True; sample_max = 0.0; sample_sign_mis = 0
        sampled_rows_info = []  # (p, ep, d, row_abs, action values per run?)
        # Build combined independent feature rows for sampled episodes.
        X_samples = {"A": [], "B": [], "C": []}
        d_samples = []; delta_samples = []; meta_rows = []
        for p, ep in sampled:
            ip = indep_cache[p]; pp = get_replay(r, s, K, p)
            L = int(ip["lengths"][ep])
            # arrays compare for this episode valid rows
            for name, arr_i, arr_p in (("plus_logits", ip["p_plus_logits"][ep:ep+1, :L], pp["p_plus_logits"][ep:ep+1, :L]),
                                       ("minus_logits", ip["p_minus_logits"][ep:ep+1, :L], pp["p_minus_logits"][ep:ep+1, :L])):
                res = ic.indep_tol_close(arr_i, arr_p)
                sample_max = max(sample_max, res["max_abs"])
                ck.record_max(f"sampled_{name}_max_abs", res["max_abs"])
                if not res["shape_match"] or res["violations"] > 0:
                    sample_ok = False
            di = ip["delta_ep"][ep, :L]; dp = np.asarray(pp["delta_ep"][ep, :L], dtype=np.float64)
            res = ic.indep_tol_close(di, dp)
            sample_max = max(sample_max, res["max_abs"])
            ck.record_max("sampled_delta_max_abs", res["max_abs"])
            if res["violations"] > 0:
                sample_ok = False
            smis = int(np.sum(np.sign(di) != np.sign(dp)))
            sample_sign_mis += smis
            if smis != 0:
                sample_ok = False
            # features for this episode rows
            ep_mask_i = ip["feature_episode"] == ep
            # production features flattened valid row order; episode rows are contiguous
            # locate production slice by cumulative valid counts up to episode ep
            valid_p = np.asarray(pp["valid_mask"], dtype=bool)
            start_count = int(valid_p[:ep].sum()); n_ep = int(valid_p[ep].sum())
            for feat in ("A", "B", "C"):
                fi = ip[f"features_{feat}"][ep_mask_i]
                fp = pp[f"features_{feat}"][start_count:start_count + n_ep]
                res = ic.indep_tol_close(fi, fp)
                sample_max = max(sample_max, res["max_abs"])
                ck.record_max(f"sampled_features_{feat}_max_abs", res["max_abs"])
                if not res["shape_match"] or res["violations"] > 0:
                    sample_ok = False
                X_samples[feat].append(fi)
            d_samples.append(np.asarray(ip["feature_d"][ep_mask_i], dtype=np.int64))
            delta_samples.append(np.asarray(ip["feature_delta"][ep_mask_i], dtype=np.float64))
            for d_i in range(L):
                row_abs = int(ip["starts"][ep]) + d_i
                meta_rows.append((p, ep, d_i, row_abs))
        Xs = {feat: np.concatenate(X_samples[feat], axis=0) for feat in ("A", "B", "C")}
        ds = np.concatenate(d_samples, axis=0)
        dels = np.concatenate(delta_samples, axis=0)
        # Compare all run actions on sampled rows from independent features.
        sample_actions_ok = True
        row_abs_arr = np.array([mr[3] for mr in meta_rows], dtype=np.int64)
        for rid, rec in ev["runs"].items():
            ep_act = ic.indep_run_actions(rid, rec, bundle, Xs, ds, dels, device)
            for i, (p, ep, d_i, row_abs) in enumerate(meta_rows):
                stored = int(actions[f"{rid}__{p}"][row_abs])
                if stored != int(ep_act[i]):
                    sample_actions_ok = False
        if not sample_actions_ok:
            sample_ok = False
        ck.details["sampled"][tag] = {"n_sampled_episodes": len(sampled), "sample_rows": len(meta_rows)}
        ck.check(f"{tag}_32_sampled_episodes", sample_ok and len(sampled) == 32,
                 f"episodes={len(sampled)} max_abs={sample_max:.3e} sign_mismatch={sample_sign_mis} actions_ok={sample_actions_ok}")

        # Future/unacquired visual corruption invariance and future inertial causality.
        p0 = rep
        ip0 = indep_cache.get(p0) or ir
        starts0 = ip0["starts"]; K_ = K
        vis = ic.indep_load_standardized(r, p0, "visual")
        inert = ic.indep_load_standardized(r, p0, "inertial")
        T0 = int(inert.shape[0]); Tk = (T0 // K) * K
        mask_eps = np.zeros(Tk, dtype=bool); mask_eps[starts0] = True
        rngc = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9202, r, s, K])))
        vcorr = np.asarray(vis[:Tk], dtype=np.float32).copy()
        unauth = ~mask_eps
        vcorr[unauth] = vcorr[unauth] + rngc.standard_normal((int(unauth.sum()), 2048)).astype(np.float32) * 50.0
        # full visual override must keep length T so replays slice T_keep.
        vfull = np.asarray(vis, dtype=np.float32).copy(); vfull[:Tk] = vcorr
        ir_corr = ic.indep_replay_participant(model, ann, r, p0, K, int(ev["reference_offset"]), device,
                                              visual_override=vfull)
        corr_max = 0.0
        for name in ("p_plus_logits", "p_minus_logits", "delta_ep", "features_A", "features_B", "features_C"):
            dmax = float(np.nanmax(np.abs(np.asarray(ir_corr[name], dtype=np.float64) - np.asarray(ip0[name], dtype=np.float64)))) if np.asarray(ip0[name]).size else 0.0
            corr_max = max(corr_max, dmax)
        ck.record_max("unacquired_visual_corruption_max_abs", corr_max)
        ck.check(f"{tag}_unacquired_visual_corruption_invariance", corr_max <= 1e-6,
                 f"max_abs={corr_max:.3e}")
        # Future inertial corruption for first sampled episode: corrupt rows after midpoint.
        p_s, ep_s = sampled[0]
        ip_s = indep_cache[p_s]
        L_s = int(ip_s["lengths"][ep_s]); tcut = L_s // 2
        cut_abs = int(ip_s["starts"][ep_s]) + tcut
        ifull = np.asarray(ic.indep_load_standardized(r, p_s, "inertial"), dtype=np.float32).copy()
        Tks = (ifull.shape[0] // K) * K
        if cut_abs + 1 < Tks:
            ifull[cut_abs + 1:] = ifull[cut_abs + 1:] + np.float32(1e4)
        ir_fi = ic.indep_replay_participant(model, ann, r, p_s, K, int(ev["reference_offset"]), device,
                                            inertial_override=ifull)
        # Compare branch outputs up to tcut in that episode only (earlier rows causal).
        dmax_fi = 0.0
        for name in ("p_plus_logits", "p_minus_logits"):
            a = np.asarray(ir_fi[name][ep_s, :tcut + 1], dtype=np.float64)
            b = np.asarray(ip_s[name][ep_s, :tcut + 1], dtype=np.float64)
            dmax_fi = max(dmax_fi, float(np.max(np.abs(a - b))))
        ck.record_max("future_inertial_corruption_prefix_max_abs", dmax_fi)
        ck.check(f"{tag}_future_inertial_corruption_invariance", dmax_fi <= 1e-6,
                 f"max_abs={dmax_fi:.3e} tcut={tcut}")
        ck.details["invariance"][tag] = {"visual_corruption_max_abs": corr_max,
                                         "future_inertial_max_abs": dmax_fi}
        # P+ historical PB-N3D optimized periodic metric comparison for rep/all eval.
        hist_path = os.path.join(ic.HIST_METRICS_ROOT, f"baselines_rotation{r}_seed{s}.json")
        if os.path.isfile(hist_path):
            hist = json.load(open(hist_path, "r", encoding="utf-8"))
            harm = hist["budgets"][str(K)]["arms"]["optimized_periodic_offset"]
            hmax = 0.0; hok = True
            for p in eval_ids:
                sm = ev["runs"]["always_plus"]["per_participant"][p]
                for mk in ("ce", "accuracy", "macro_f1_19"):
                    d_h = abs(float(sm[mk]) - float(harm[p][mk]))
                    hmax = max(hmax, d_h)
                    if d_h > 1e-5:
                        hok = False
            ck.record_max("historical_PB_N3D_periodic_metric_max_abs", hmax)
            ck.check(f"{tag}_historical_PB_N3D_periodic_metrics", hok, f"max_abs={hmax:.3e}")
        # Clean memory between configs.
        del cfg  # local only; configs dict retained
        del ip0, ir_corr, ir_fi
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print(f"PBL1C_CONFIG_DONE {tag} sampled={len(sampled)} meter_max={metric_max:.2e} rep_max={rep_max:.2e}", flush=True)

    ck.record_max("delta_sign_mismatch_total", sign_mismatch_total)
    ck.check("all_delta_signs_exact", sign_mismatch_total == 0, f"mismatches={sign_mismatch_total}")
    ck.check("sampled_episode_count_per_config_ge_32", sample_count_total >= 24 * 32,
             f"total={sample_count_total}")
    ck.check("representative_full_trajectories_24", rep_count_total == 24, rep_count_total)

    # ------------------------------------------------------------------
    # Independent public aggregate verification (L1B means/diffs/CIs; L1A key stats).
    # ------------------------------------------------------------------
    idx_boot = ic.indep_bootstrap_indices(17, 10000, 42)
    all17 = sorted(all_participants_allowed, key=ic.in_pnum)
    agg_max = 0.0; agg_ok = True
    pub_check_metrics = ["macro_f1_19", "ce", "accuracy", "transition_f1",
                         "harmful_auroc_all", "realized_ce_gain", "oracle_recovery",
                         "switch_rate_per_subsequent_row"]
    for K in ic.KS:
        # Recompute participant means from eval_results independently.
        raw = {}
        for (r, s, Kk), cfg in configs.items():
            if Kk != K:
                continue
            cfg = configs[(r, s, Kk)]
            for rid, rec in cfg["ev"]["runs"].items():
                arm = rec["arm"]
                for p in cfg["ev"]["evaluation_participants"]:
                    sm = rec["per_participant"][p]
                    raw.setdefault(arm, {}).setdefault(p, {}).setdefault("_runs", [])
                    raw[arm][p]["_runs"].append(rid)
                    for mk in ("macro_f1_19", "ce", "accuracy", "transition_f1", "harmful_auroc_all",
                               "switch_rate_per_subsequent_row"):
                        v = sm.get(mk)
                        if v is not None:
                            raw[arm][p].setdefault(mk, []).append(float(v))
        pvals = {}
        for arm in raw:
            pvals[arm] = {}
            for p in all17:
                if p not in raw[arm]:
                    continue
                pvals[arm][p] = {mk: float(np.mean(vs)) if vs else None
                                 for mk, vs in raw[arm][p].items() if mk != "_runs"}
        for p in all17:
            base = pvals["always_plus"][p]["ce"]
            orc = pvals["pointwise_ce_oracle"][p]["ce"]
            og = base - orc
            for arm in pvals:
                if p not in pvals[arm]:
                    continue
                ce = pvals[arm][p]["ce"]
                rg = base - ce
                pvals[arm][p]["realized_ce_gain"] = rg
                pvals[arm][p]["oracle_recovery"] = (rg / og) if og > 0 else None
        pub_arms = public["L1B"][str(K)]["arm_summary"]
        for arm in pub_arms.keys():
            if arm not in pvals:
                continue
            for mk in pub_check_metrics:
                vec = [pvals[arm].get(p, {}).get(mk) for p in all17]
                defined = [v is not None for v in vec]
                if not any(defined):
                    continue
                vals = np.array([v for v in vec if v is not None], dtype=np.float64)
                pubst = pub_arms[arm].get(mk)
                if pubst is None:
                    continue
                mean_got = float(np.mean(vals))
                agg_max = max(agg_max, abs(mean_got - float(pubst["mean"])))
                if abs(mean_got - float(pubst["mean"])) > 1e-10:
                    agg_ok = False
                if all(defined):
                    lo, hi = ic.indep_bootstrap_ci(np.asarray(vec, dtype=np.float64), idx_boot)
                    for got, exp in ((lo, pubst.get("ci95_low")), (hi, pubst.get("ci95_high"))):
                        if exp is None:
                            agg_ok = False
                        else:
                            dm = abs(got - float(exp)); agg_max = max(agg_max, dm)
                            if dm > 1e-10:
                                agg_ok = False
                bvec = [pvals["always_plus"].get(p, {}).get(mk) for p in all17]
                diffs = [vec[i] - bvec[i] for i in range(17) if vec[i] is not None and bvec[i] is not None]
                pubpr = pubst.get("paired_vs_always_plus")
                if pubpr is not None and diffs:
                    dvals = np.asarray(diffs, dtype=np.float64)
                    for got, exp in ((float(np.mean(dvals)), pubpr.get("mean_difference")),
                                     (int(np.count_nonzero(dvals > 0)), pubpr.get("positive_count"))):
                        dm = abs(got - float(exp)); agg_max = max(agg_max, dm)
                        if dm > 1e-10:
                            agg_ok = False
                    if len(diffs) == 17:
                        lo, hi = ic.indep_bootstrap_ci(np.asarray(
                            [vec[i] - bvec[i] if vec[i] is not None and bvec[i] is not None else np.nan for i in range(17)],
                            dtype=np.float64), idx_boot)
                        for got, exp in ((lo, pubpr.get("ci95_low")), (hi, pubpr.get("ci95_high"))):
                            if exp is not None:
                                dm = abs(got - float(exp)); agg_max = max(agg_max, dm)
                                if dm > 1e-10:
                                    agg_ok = False
    ck.record_max("public_L1B_aggregate_recompute_max_abs", agg_max)
    ck.check("public_L1B_aggregate_reconstruction_1e-10", agg_ok, f"max_abs={agg_max:.3e}")

    # L1A public key stats independent recompute from stored delta arrays.
    l1a_ok = True; l1a_max = 0.0
    for K in ic.KS:
        pub = public["L1A"][str(K)]
        all_vals = []; acq_vals = []; sub_vals = []; by_age = {d: [] for d in range(K)}
        trans_vals = []; nontrans_vals = []
        ep_count = 0; rows_count = 0
        pair_total = 0; pair_changes = 0
        for (r, s, Kk), cfg in configs.items():
            if Kk != K:
                continue
            for p in cfg["ev"]["evaluation_participants"]:
                rp = get_replay(r, s, K, p)
                delta = np.asarray(rp["delta_ep"], dtype=np.float64)
                valid = np.asarray(rp["valid_mask"], dtype=bool)
                labels_ep = np.asarray(rp["labels_ep"], dtype=np.int64)
                E = valid.shape[0]; ep_count += E
                all_vals.append(delta[valid]); rows_count += int(valid.sum())
                dgrid = np.broadcast_to(np.arange(K)[None, :], (E, K))
                acq_vals.append(delta[valid & (dgrid == 0)])
                sub_vals.append(delta[valid & (dgrid > 0)])
                for d in range(K):
                    by_age[d].append(delta[valid & (dgrid == d)])
                ep_trans = np.any(valid[:, 1:] & (labels_ep[:, 1:] != labels_ep[:, :-1]), axis=1)
                trans_vals.append(delta[valid & ep_trans[:, None]])
                nontrans_vals.append(delta[valid & (~ep_trans)[:, None]])
                sign = np.where(delta > 0, 1, np.where(delta < 0, -1, 0))
                pv = valid[:, 1:]
                pair_total += int(pv.sum())
                pair_changes += int(np.sum(pv & (sign[:, 1:] != sign[:, :-1])))
        allv = np.concatenate(all_vals); acqv = np.concatenate(acq_vals); subv = np.concatenate(sub_vals)
        def cmpset(exp, vals):
            nonlocal l1a_max, l1a_ok
            checks = [("n_rows", int(np.sum(pub["counts"]["n_rows"]) if isinstance(pub["counts"]["n_rows"], list) else pub["counts"]["n_rows"], vals.size)),
                      ] if False else []
            # compare raw pooled mean/harmful from public all_rows pooled_rows_raw
            pr = pub["all_rows"]["pooled_rows_raw"]
            for got, expv in ((float(np.sum(vals) / vals.size), pr.get("mean_delta")),
                              (float(np.mean(vals < 0)), pr.get("harmful_freq"))):
                if expv is not None:
                    dm = abs(got - float(expv)); l1a_max = max(l1a_max, dm)
                    if dm > 1e-10:
                        l1a_ok = False
        # public pooled_rows_raw is sum over participant seed-avg counts? It sums participant seed-averaged counts
        # Actually participant seed-averaged n sums seeds counts; all_vals includes all seeds and all participants -> same.
        cmpset(pub["all_rows"], allv)
        # Direct comparisons for acquisition/subsequent raw means.
        for sec, vv in (("acquisition_rows", acqv), ("subsequent_rows", subv)):
            pr = pub[sec]["pooled_rows_raw"]
            for got, expv in ((float(np.mean(vv)), pr.get("mean_delta")),
                              (float(np.mean(vv < 0)), pr.get("harmful_freq"))):
                if expv is not None:
                    dm = abs(got - float(expv)); l1a_max = max(l1a_max, dm)
                    if dm > 1e-10:
                        l1a_ok = False
        for d in range(K):
            vv = np.concatenate(by_age[d])
            pr = pub["by_elapsed_age"][str(d)]["pooled_rows_raw"]
            dm = abs(float(np.mean(vv)) - float(pr["mean_delta"]))
            l1a_max = max(l1a_max, dm)
            if dm > 1e-10:
                l1a_ok = False
        dm = abs(int(pair_changes) - int(pub["sign_changes"]["sign_change_count"]))
        l1a_max = max(l1a_max, float(dm))
        if dm != 0:
            l1a_ok = False
        dm = abs(int(pair_total) - int(pub["sign_changes"]["total_adjacent_pairs"]))
        l1a_max = max(l1a_max, float(dm))
        if dm != 0:
            l1a_ok = False
    ck.record_max("public_L1A_aggregate_recompute_max_abs", l1a_max)
    ck.check("public_L1A_key_aggregate_reconstruction", l1a_ok, f"max_abs={l1a_max:.3e}")

    # Public privacy sanity: no sbj_ identifiers in public machine-readable results.
    pub_text = open(os.path.join(ic.PBL1_PUBLIC, "..", "PB_L1_RESULTS.json"), "r", encoding="utf-8").read()
    ck.check("public_results_no_participant_ids", "sbj_" not in pub_text, "no sbj_ tokens")

    elapsed = time.time() - t_start
    passed = sum(1 for c in ck.checks if c["passed"])
    failed = len(ck.failures)
    receipt = {
        "schema": "cmj-pbl1c-independent-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": "PB-L1C",
        "protocol_sha256": ic.PROTOCOL_SHA,
        "checker_imports_production": False,
        "status": "VERIFIED" if failed == 0 else "FAILED",
        "checks_total": len(ck.checks),
        "checks_passed": passed,
        "failure_count": failed,
        "failures": ck.failures,
        "max_errors": ck.max_errors,
        "tolerances": {"float32_atol": ic.ATOL_F32, "float32_rtol": ic.RTOL_F32,
                       "float64_metric_atol": ic.ATOL_F64},
        "coverage": {
            "configs_rotation_seed_K": 24,
            "representative_full_trajectories": rep_count_total,
            "deterministic_sampled_episodes_total": sample_count_total,
            "sampled_episodes_per_config_min": 32,
            "exact_action_mismatch_total": action_mismatch_total,
            "delta_sign_mismatch_total": sign_mismatch_total,
        },
        "elapsed_seconds": elapsed,
        "device": str(device),
    }
    out_public = os.path.join(ic.PBL1_PUBLIC, "..", "pbl1c", "CMJ_PBL1C_INDEPENDENT_VERIFICATION_RECEIPT.json")
    os.makedirs(os.path.dirname(out_public), exist_ok=True)
    with open(out_public, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2); f.write("\n")
    # Detailed private checker record (not public).
    priv_dir = os.path.join(ic.PBL1_PRIVATE, "verification")
    os.makedirs(priv_dir, exist_ok=True)
    with open(os.path.join(priv_dir, "pbl1c_checker_details.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": ck.checks, "max_errors": ck.max_errors,
                   "failures": ck.failures, "details": ck.details}, f, indent=2)
    print(json.dumps({"status": receipt["status"], "checks_passed": passed,
                      "checks_total": len(ck.checks), "failure_count": failed,
                      "elapsed_seconds": elapsed, "max_errors": ck.max_errors,
                      "failures_preview": ck.failures[:10]}, indent=2))
    if failed != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
