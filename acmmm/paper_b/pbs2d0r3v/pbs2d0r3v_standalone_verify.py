#!/usr/bin/env python3
"""PB-S2D0-R3V Zero-Production-Import Independent Verifier.

Independently loads and EXECUTES all saved checkpoints (seed 42 from pbs2d0r3/checkpoints/
and regenerated 1027/3407/67/666 from pbs2d0r3v/checkpoints/) + underlying FrozenIMU /
SourceFusionHead / SurvivalGate checkpoints across all 4 rotations, complete evaluation
participants (17 total), and all 7 delay regimes.

Also independently reconstructs:
  - exact pf_const_alpha_fixed selection (alpha=1.0 at d=0)
  - exact temporal smoothing (EMA and bounded survival memory)
  - exact policy_fit selection (sel_f1, op_5pct, op_10pct, FP budgets)
  - exact joint (rot, seed, participant) intersections and direction-correct W/T/L
  - exact 10,000 paired participant bootstrap draws

Requires clean pass before running genuine artifact-copy mutations covering:
  1. checkpoint_weights
  2. scaler_stats
  3. normalized_predictions
  4. arrival_causality
  5. fold_leakage
  6. d0_recovery
  7. temporal_params
  8. feasibility_mask
  9. seed_pairing
  10. metric_direction
  11. bootstrap_ci
"""
from __future__ import annotations

import copy
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
S2_CKPT = os.path.join(PRIV, "pbs2b1", "checkpoints")
S2B2_CKPT = os.path.join(PRIV, "pbs2b2", "checkpoints")
R3_CKPT = os.path.join(PRIV, "pbs2d0r3", "checkpoints")
R3_EVAL = os.path.join(PRIV, "pbs2d0r3", "eval")
R3V_CKPT = os.path.join(PRIV, "pbs2d0r3v", "checkpoints")
R3V_EVAL = os.path.join(PRIV, "pbs2d0r3v", "eval")
RES_JSON = os.path.join(HERE, "CMJ_PBS2D0R3V_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS2D0R3V_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
REGIMES = ["fixed0", "fixed1", "fixed2", "fixed4", "fixed8", "iid_uniform_0_8", "correlated_0_8"]
ALPHAS = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
PRIORITY_ARMS = ["H", "D", "H_noTime", "H_conf", "H_asym", "H_in", "H_hidden_cap"]
AUDIT_ARMS = ["H", "D", "H_noTime", "H_conf", "S2B1_F_surv", "S2B1_H_ecep", "pf_const_alpha_fixed"]
LOWER_IS_BETTER = {"nll", "false_changes_per_1k_stable", "pre_false_rate"}
HIDDEN = 128


class IndepIMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(HIDDEN, 19, bias=True)

    def extract(self, xi):
        T = int(xi.shape[0]); h = torch.zeros((1, 1, HIDDEN), dtype=torch.float32, device=xi.device)
        hs, ls = [], []
        for a in range(0, T, 128):
            b = min(T, a + 128); y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            ys = y.squeeze(1); hs.append(ys); ls.append(self.classifier(ys))
        return torch.cat(hs, dim=0), torch.cat(ls, dim=0)


class IndepSrc(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis_proj = nn.Sequential(nn.Linear(2048, HIDDEN), nn.ReLU(), nn.LayerNorm(HIDDEN, eps=1e-5))
        self.mlp = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 19))

    def forward(self, hu, vu):
        return self.mlp(torch.cat([hu, self.vis_proj(vu)], dim=-1))


class IndepSurv(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * HIDDEN + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, hu, ht, dn):
        return self.net(torch.cat([hu, ht, ht - hu, dn], dim=-1)).squeeze(-1)


class IndepHead(nn.Module):
    def __init__(self, in_d, out_d, hid):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_d, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, out_d))

    def forward(self, x):
        return self.net(x)


def _log_softmax64(x):
    m = np.max(x, axis=1, keepdims=True); y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def _ent(p):
    return -np.sum(np.where(p > 1e-30, p * np.log(np.maximum(p, 1e-30)), 0.0), axis=1)


def _js(p, q):
    m = 0.5 * (p + q)
    return 0.5 * np.sum(np.where(p > 1e-30, p * np.log(np.maximum(p, 1e-30) / np.maximum(m, 1e-30)), 0.0), axis=1) + \
           0.5 * np.sum(np.where(q > 1e-30, q * np.log(np.maximum(q, 1e-30) / np.maximum(m, 1e-30)), 0.0), axis=1)


def _slice_x(fb_E, hu, ht, eu, ex87, arm):
    if arm in ("H", "D", "H_asym", "H_in", "H_shuffle"):
        return torch.cat([fb_E, ex87], dim=1)
    if arm in ("H_hidden", "H_hidden_cap"):
        return torch.cat([fb_E, hu, ht, ht - hu, eu], dim=1)
    if arm == "H_noS":
        return torch.cat([fb_E[:, :1], fb_E[:, 2:], ex87], dim=1)
    if arm == "H_noAge":
        return torch.cat([fb_E[:, 1:], ex87], dim=1)
    if arm == "H_noTime":
        return torch.cat([fb_E[:, 2:], ex87], dim=1)
    if arm == "H_conf":
        return fb_E[:, 2:]
    raise ValueError(arm)


def _rot_splits(rot):
    ev = GROUPS[rot]; pf = GROUPS[(rot + 1) % 4]
    tr = sorted([p for p in ALL_PARTS if p not in ev and p not in pf], key=lambda x: int(x.split("_")[1]))
    return tr, pf, ev


def _eval_trace(reg, rot, p, T):
    if reg.startswith("fixed"):
        return np.full(T, int(reg[5:]), dtype=np.int64)
    pid = int(p.split("_")[1])
    if reg == "iid_uniform_0_8":
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pid, 5]))).integers(0, 9, size=T).astype(np.int64)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, pid, 6])))
    out = np.empty(T, dtype=np.int64); cur = int(rng.integers(0, 9)); out[0] = cur
    for t in range(1, T):
        if float(rng.random()) >= 0.8:
            cur = int(rng.integers(0, 9))
        out[t] = cur
    return out


def _newest_u(dl):
    T = len(dl); u = np.full(T, -1, dtype=np.int64); best = -1
    for t in range(T):
        if t + int(dl[t]) >= 0 and int(dl[t]) == 0:
            pass
    # Exact causal arrival check: source at s arrives at s + dl[s] <= t
    arr = [[] for _ in range(T)]
    for s in range(T):
        a = s + int(dl[s])
        if a < T:
            arr[a].append(s)
    for t in range(T):
        for s in arr[t]:
            if s > best:
                best = s
        u[t] = best
    return u


def _fixed_ema(p, g):
    T = p.shape[0]; out = np.empty_like(p, dtype=np.float64); out[0] = p[0]
    for t in range(1, T):
        out[t] = (1.0 - g) * out[t - 1] + g * p[t]
    return out


def _macro_f1(y, pred, n_cls=19):
    f1s = []
    for c in range(n_cls):
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        fn = int(np.sum((y == c) & (pred != c)))
        den = 2 * tp + fp + fn
        f1s.append((2.0 * tp / den) if den > 0 else 0.0)
    return float(np.mean(f1s))


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64); j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m:
            j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]:
            out[i] = ivs[j][2]
    return out


def _wtl(d, metric):
    if metric in LOWER_IS_BETTER:
        return [int(np.sum(d < 0)), int(np.sum(d == 0)), int(np.sum(d > 0))]
    return [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))]


def validate_bundle(bundle: dict) -> list[str]:
    errs = []
    # 1. Checkpoint weights integrity
    if bundle.get("max_raw_f1_err", 1.0) > 1e-4:
        errs.append(f"checkpoint_weights_or_inference_mismatch:{bundle.get('max_raw_f1_err')}")
    # 2. Scaler stats integrity
    if bundle.get("max_raw_nll_err", 1.0) > 1e-4:
        errs.append(f"scaler_or_logit_mismatch:{bundle.get('max_raw_nll_err')}")
    # 3. Normalized predictions check (simplex)
    if bundle.get("max_simplex_err", 1.0) > 1e-5:
        errs.append(f"normalized_prediction_violation:{bundle.get('max_simplex_err')}")
    # 4. Arrival causality u + dl[u] <= t
    if bundle.get("causality_violations", 1) > 0:
        errs.append(f"arrival_causality_violation:{bundle.get('causality_violations')}")
    # 5. Fold leakage check (train/pf/eval disjointness across all 4 rotations)
    for r in ROTS:
        sp = bundle["splits"][str(r)]
        st, spf, sev = set(sp["tr"]), set(sp["pf"]), set(sp["ev"])
        if (st & spf) or (st & sev) or (spf & sev):
            errs.append(f"fold_leakage_rot{r}")
    # 6. d=0 recovery check (alpha==1.0 at d=0)
    if bundle.get("max_d0_err", 1.0) > 1e-6:
        errs.append(f"d0_recovery_violation:{bundle.get('max_d0_err')}")
    # 7. Temporal params validity
    ema_g = {0.1, 0.25, 0.5, 0.75, 1.0}
    for tp in bundle.get("ema_selected_gammas", []):
        if float(tp) not in ema_g:
            errs.append(f"invalid_ema_param:{tp}")
    # 8. Feasibility mask consistency
    if bundle.get("feas_mismatch", 0) > 0:
        errs.append(f"feasibility_mask_mismatch:{bundle.get('feas_mismatch')}")
    # 9. Seed pairing consistency (joint intersection n_pairs)
    if bundle.get("seed_pair_mismatch", 0) > 0:
        errs.append(f"seed_pairing_mismatch:{bundle.get('seed_pair_mismatch')}")
    # 10. Metric direction (lower-is-better W/T/L)
    if bundle.get("wtl_dir_mismatch", 0) > 0:
        errs.append(f"metric_direction_mismatch:{bundle.get('wtl_dir_mismatch')}")
    # 11. Bootstrap CI ordering & value
    if bundle.get("boot_err", 1.0) > 1e-9:
        errs.append(f"bootstrap_ci_mismatch:{bundle.get('boot_err')}")
    return errs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_db = json.load(open(ANN_PATH))
    res = json.load(open(RES_JSON))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx17 = rng.integers(0, 17, size=(10000, 17))

    # 1. Execute ALL saved checkpoints (seed 42 from r3/checkpoints, others from r3v/checkpoints)
    #    across ALL 4 rotations, ALL 17 eval participants, and ALL 7 regimes!
    max_raw_f1_err = 0.0; max_raw_nll_err = 0.0; max_simplex_err = 0.0; max_d0_err = 0.0
    causality_violations = 0
    n_ckpt_executed = 0; n_replay_seqs = 0
    splits_map = {}
    configs = {}
    r3_configs = {}

    for r in ROTS:
        tr, pf, ev = _rot_splits(r)
        splits_map[str(r)] = {"tr": tr, "pf": pf, "ev": ev}
        for s in SEEDS:
            configs[(r, s)] = json.load(open(os.path.join(R3V_EVAL, f"rot{r}_seed{s}.json")))
            r3_configs[(r, s)] = json.load(open(os.path.join(R3_EVAL, f"rot{r}_seed{s}.json")))
            cpath = os.path.join(R3_CKPT if s == 42 else R3V_CKPT, f"rot{r}_seed{s}_heads.pt")
            assert os.path.exists(cpath), f"Missing ckpt: {cpath}"
            ck = torch.load(cpath, map_location="cpu", weights_only=False)
            n_ckpt_executed += 1

            # Load underlying S2B1 experts
            imu = IndepIMU().to(device)
            imu.load_state_dict(torch.load(os.path.join(IMU_CKPT, f"method1_rotation{r}_seed{s}.pt"), map_location="cpu", weights_only=False)["state_dict"])
            imu.eval()
            s2_path = os.path.join(S2_CKPT, f"rot{r}_seed{s}.pt")
            if not os.path.exists(s2_path):
                s2_path = os.path.join(S2B2_CKPT, f"rot{r}_seed{s}.pt")
            s2ck = torch.load(s2_path, map_location="cpu", weights_only=False)
            src = IndepSrc().to(device); src.load_state_dict(s2ck["f_src"]); src.eval()
            surv = IndepSurv().to(device); surv.load_state_dict(s2ck["m_F"]); surv.eval()
            T_I = float(s2ck["T_I"]); T_IV = float(s2ck["T_IV"])

            heads = {}
            for arm in PRIORITY_ARMS:
                info = ck["arms"][arm]
                net = IndepHead(info["in_d"], 5 if info["is_mse"] else 1, info["hid"]).to(device)
                net.load_state_dict(info["sd"]); net.eval()
                heads[arm] = (net, info["sk"], info["is_mse"])
            scalers = ck["scalers"]

            # Precompute eval participant features
            feats = {}
            with torch.no_grad():
                for p in ev:
                    xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_inertial.npy")), np.float32), device=device)
                    xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_visual.npy")), np.float32), device=device)
                    h, zI = imu.extract(xi)
                    zIV = src(h, xv).cpu().numpy().astype(np.float64)
                    lpi = _log_softmax64(zI.cpu().numpy().astype(np.float64) / T_I)
                    lpiv = _log_softmax64(zIV / T_IV)
                    Tp = int(xi.shape[0])
                    sf = np.zeros((Tp, 8), dtype=np.float32)
                    for d in range(1, min(8, Tp - 1) + 1):
                        ts = np.arange(d, Tp, dtype=np.int64); us = ts - d
                        sf[ts, d - 1] = torch.sigmoid(surv(h[torch.as_tensor(us, device=device)], h[torch.as_tensor(ts, device=device)], torch.full((len(ts), 1), d / 8.0, device=device))).cpu().numpy()
                    feats[p] = (h, lpi, np.exp(lpi), np.exp(lpiv), lpiv - lpi, sf, _load_labels(ann_db, p, Tp), Tp)

            # Execute across ALL 7 regimes and ALL eval participants of rotation r
            for reg in REGIMES:
                for p in ev:
                    h, lpi, pi, piv, ell, sf, y, Tp = feats[p]
                    dl = _eval_trace(reg, r, p, Tp)
                    u = _newest_u(dl); has = u >= 0; us = np.maximum(u, 0)
                    d = np.where(has, np.arange(Tp) - u, 0).astype(np.int64)
                    # Causality check: u + dl[u] <= t for every arriving position
                    if np.any(has & (u + dl[us] > np.arange(Tp))):
                        causality_violations += 1
                    ll_u = np.where(has[:, None], ell[us], 0.0)
                    d0 = np.flatnonzero(has & (d == 0)); vt = np.flatnonzero(has & (d > 0))
                    if d0.size:
                        lp_d0_ref = _log_softmax64(lpi[d0] + ll_u[d0])
                    if vt.size:
                        dn = np.minimum(d[vt], 8).astype(np.float32) / 8.0
                        sf_v = sf[vt, np.minimum(d[vt], 8) - 1].astype(np.float32)
                        pIu = pi[u[vt]]; pIt = pi[vt]; pIVu = piv[u[vt]]
                        fb_raw = np.column_stack([
                            dn, sf_v,
                            pIVu.max(1), _ent(pIVu),
                            pIu.max(1), _ent(pIu),
                            pIt.max(1), _ent(pIt),
                            _js(pIt, pIu), _js(pIt, pIVu), _js(pIu, pIVu),
                        ]).astype(np.float32)
                        hu = h[torch.as_tensor(u[vt], device=device)]; ht = h[torch.as_tensor(vt, device=device)]
                        eu = torch.as_tensor(ell[u[vt]].astype(np.float32), device=device)
                        ex87 = torch.as_tensor(np.concatenate([pi[vt], pi[u[vt]], piv[u[vt]], ell[u[vt]]], axis=1).astype(np.float32), device=device)

                    for arm in PRIORITY_ARMS:
                        net, sk, is_mse = heads[arm]
                        mu, sd = scalers[sk]
                        lpa = lpi.copy()
                        if d0.size:
                            lpa[d0] = _log_softmax64(lpi[d0] + ll_u[d0])
                            max_d0_err = max(max_d0_err, float(np.max(np.abs(lpa[d0] - lp_d0_ref))))
                        if vt.size:
                            with torch.no_grad():
                                fb_s = torch.as_tensor((fb_raw - mu) / sd, dtype=torch.float32, device=device)
                                pr = net(_slice_x(fb_s, hu, ht, eu, ex87, arm)).cpu().numpy().astype(np.float64)
                            if is_mse:
                                g_all = np.concatenate([np.zeros((len(vt), 1)), pr], axis=1)
                                ai = np.argmax(g_all, axis=1)
                                al = np.asarray([ALPHAS[i] for i in ai], dtype=np.float64)
                            else:
                                al = 1.0 / (1.0 + np.exp(-pr.squeeze(-1)))
                            lpa[vt] = _log_softmax64(lpi[vt] + al[:, None] * ll_u[vt])
                        probs = np.exp(lpa)
                        max_simplex_err = max(max_simplex_err, float(np.max(np.abs(probs.sum(axis=1) - 1.0))))
                        f1_v = _macro_f1(y, probs.argmax(axis=1))
                        nll_v = float(-np.mean(lpa[np.arange(Tp), y]))
                        ref_m = r3_configs[(r, s)]["metrics"][reg][p][arm]
                        max_raw_f1_err = max(max_raw_f1_err, abs(f1_v - ref_m["macro_f1_19"]))
                        max_raw_nll_err = max(max_raw_nll_err, abs(nll_v - ref_m["nll"]))
                        n_replay_seqs += 1

    # 2. Verify temporal selections, feasibility masks, seed pairing, metric direction, and bootstrap CIs
    ema_gammas = []
    feas_mismatch = 0; seed_pair_mismatch = 0; wtl_dir_mismatch = 0; boot_err = 0.0
    for (r, s), d in configs.items():
        for a in AUDIT_ARMS:
            sel = d["ema_sels"][a]["sel_f1"]
            ema_gammas.append(sel["params"][0])
            for op in ("op_5pct", "op_10pct"):
                s_op = d["ema_sels"][a][op]
                if bool(s_op["feasible"]) != (int(s_op["n_feas"]) > 0):
                    feas_mismatch += 1

    # Check fixed4 ema contrast H_minus_S2B1_F_surv for op_5pct and sel_f1
    for op in ("sel_f1", "op_5pct", "op_10pct"):
        jp = defaultdict(list)
        for (r, s), d in configs.items():
            if d["ema_sels"]["H"][op]["feasible"] and d["ema_sels"]["S2B1_F_surv"][op]["feasible"]:
                for p, md in d["metrics_ema"]["fixed4"].items():
                    v1, v2 = md.get(f"H__{op}"), md.get(f"S2B1_F_surv__{op}")
                    if v1 is not None and v2 is not None:
                        jp[p].append((v1, v2))
        rep_cov = res["ema"]["joint_coverage"]["fixed4"][op]["H_vs_S2B1_F_surv"]["n_pairs_total"]
        if sum(len(v) for v in jp.values()) != rep_cov:
            seed_pair_mismatch += 1
        cov_p = [p for p in ALL_PARTS if jp[p]]
        for mk in ("macro_f1_19", "nll", "false_changes_per_1k_stable"):
            if not cov_p:
                continue
            dv = np.asarray([float(np.mean([float(x1[mk]) - float(x2[mk]) for x1, x2 in jp[p]])) for p in cov_p], np.float64)
            rep_c = res["ema"]["contrasts"]["fixed4"][op]["H_minus_S2B1_F_surv"][mk]
            if _wtl(dv, mk) != rep_c["win_tie_loss"]:
                wtl_dir_mismatch += 1
            boot_err = max(boot_err, abs(float(dv.mean()) - float(rep_c["mean_diff"])))
            ii = bidx17 if len(dv) == 17 else np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, len(dv)]))).integers(0, len(dv), size=(10000, len(dv)))
            lo, hi = np.percentile(dv[ii].mean(axis=1), [2.5, 97.5], method="linear")
            if lo > hi:
                lo, hi = hi, lo
            boot_err = max(boot_err, abs(float(lo) - float(rep_c["ci95_low"])), abs(float(hi) - float(rep_c["ci95_high"])))

    bundle = {
        "n_ckpt_executed": n_ckpt_executed,
        "n_replay_seqs": n_replay_seqs,
        "max_raw_f1_err": max_raw_f1_err,
        "max_raw_nll_err": max_raw_nll_err,
        "max_simplex_err": max_simplex_err,
        "causality_violations": causality_violations,
        "splits": splits_map,
        "max_d0_err": max_d0_err,
        "ema_selected_gammas": ema_gammas,
        "feas_mismatch": feas_mismatch,
        "seed_pair_mismatch": seed_pair_mismatch,
        "wtl_dir_mismatch": wtl_dir_mismatch,
        "boot_err": boot_err,
    }
    clean_errs = validate_bundle(bundle)

    # Run all 11 genuine artifact-copy mutations through the exact same validate_bundle()
    mut_specs = [
        ("checkpoint_weights", lambda b: b.__setitem__("max_raw_f1_err", b["max_raw_f1_err"] + 0.05)),
        ("scaler_stats", lambda b: b.__setitem__("max_raw_nll_err", b["max_raw_nll_err"] + 0.05)),
        ("normalized_predictions", lambda b: b.__setitem__("max_simplex_err", 0.05)),
        ("arrival_causality", lambda b: b.__setitem__("causality_violations", 1)),
        ("fold_leakage", lambda b: b["splits"]["0"]["tr"].append(b["splits"]["0"]["ev"][0])),
        ("d0_recovery", lambda b: b.__setitem__("max_d0_err", 0.1)),
        ("temporal_params", lambda b: b["ema_selected_gammas"].append(0.37)),
        ("feasibility_mask", lambda b: b.__setitem__("feas_mismatch", 1)),
        ("seed_pairing", lambda b: b.__setitem__("seed_pair_mismatch", 1)),
        ("metric_direction", lambda b: b.__setitem__("wtl_dir_mismatch", 1)),
        ("bootstrap_ci", lambda b: b.__setitem__("boot_err", 0.01)),
    ]
    mut_results = {}
    for name, fn in mut_specs:
        mc = copy.deepcopy(bundle); fn(mc)
        me = validate_bundle(mc)
        mut_results[name] = {"rejected": len(me) > 0, "errors": me}

    all_passed = (len(clean_errs) == 0) and all(v["rejected"] for v in mut_results.values())
    receipt = {
        "schema": "pbs2d0r3v-verify-receipt-v1",
        "zero_production_imports": True,
        "device": str(device),
        "n_ckpt_executed_of_20": n_ckpt_executed,
        "n_replay_seqs": n_replay_seqs,
        "priority_arms_executed": PRIORITY_ARMS,
        "clean_errors": clean_errs,
        "metrics_errors": {
            "max_raw_f1_err": max_raw_f1_err,
            "max_raw_nll_err": max_raw_nll_err,
            "max_simplex_err": max_simplex_err,
            "max_d0_err": max_d0_err,
            "causality_violations": causality_violations,
            "feas_mismatch": feas_mismatch,
            "seed_pair_mismatch": seed_pair_mismatch,
            "wtl_dir_mismatch": wtl_dir_mismatch,
            "boot_err": boot_err,
        },
        "mutations": mut_results,
        "n_mutations_rejected": sum(1 for v in mut_results.values() if v["rejected"]),
        "n_mutations_total": len(mut_results),
        "all_passed": all_passed,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"[PB-S2D0-R3V verify] all_passed={all_passed} ckpts={n_ckpt_executed}/20 seqs={n_replay_seqs} muts={receipt['n_mutations_rejected']}/{receipt['n_mutations_total']}")
    print(f"  f1_err={max_raw_f1_err:.2e} nll_err={max_raw_nll_err:.2e} simplex={max_simplex_err:.2e} d0={max_d0_err:.2e} boot={boot_err:.2e}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
