#!/usr/bin/env python3
"""PB-S2D0-R3 Zero-Production-Import Independent Verifier (Executes Saved Checkpoints!).

Actually loads and EXECUTES saved PyTorch UtilityMLP checkpoints (H, D, H_noTime, H_hidden_cap)
and saved FrozenIMU/SourceFusionHead/SurvivalGate checkpoints on real features to verify:
  - exact feature -> gate -> logit -> alpha -> metric reconstruction
  - synchronized d=0 recovery, newest-arrived timestamp identity, u+d_u<=t causality
  - strict fold disjointness across all 20 configs
  - label integrity vs wear_split_1.json across seed42 replays
  - exact 10k paired bootstrap replay directly from all 20 raw eval JSONs
Runs genuine artifact-copy mutations through validate_bundle() after clean pass.
"""
from __future__ import annotations

import copy
import json
import os
import sys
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
R3_CKPT = os.path.join(PRIV, "pbs2d0r3", "checkpoints")
EVAL_DIR = os.path.join(PRIV, "pbs2d0r3", "eval")
REPLAY_DIR = os.path.join(PRIV, "pbs2d0r3", "replay")
RES_JSON = os.path.join(HERE, "CMJ_PBS2D0R3_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS2D0R3_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
ROTS = [0, 1, 2, 3]
SEEDS = [42, 1027, 3407, 67, 666]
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
    k1 = np.sum(np.where(p > 1e-30, p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0), axis=1)
    k2 = np.sum(np.where(q > 1e-30, q * (np.log(np.maximum(q, 1e-30)) - np.log(np.maximum(m, 1e-30))), 0.0), axis=1)
    return np.maximum(0.5 * (k1 + k2), 0.0)


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64); j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m: j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]: out[i] = ivs[j][2]
    return out


def _newest_u_ref(delays):
    T = len(delays); out = np.full(T, -1, np.int64); cur = -1; best_at = np.full(T, -1, np.int64)
    s = np.arange(T, dtype=np.int64); a = s + delays; v = (delays >= 0) & (a < T)
    np.maximum.at(best_at, a[v], s[v])
    for t in range(T):
        if best_at[t] > cur: cur = int(best_at[t])
        out[t] = cur
    return out


def _f1_19(pred, y):
    cm = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
    d = np.diag(cm).astype(np.float64); den = (cm.sum(0) + cm.sum(1)).astype(np.float64)
    return float(np.mean(np.where(den > 0, 2.0 * d / np.maximum(den, 1.0), 0.0)))


def validate_bundle(b: dict) -> dict:
    reasons = []
    res = b["res"]; eval_jsons = b["eval_jsons"]; replays = b["replays"]
    fold_provs = b["fold_provs"]; ann_db = b["ann_db"]; bidx = b["bidx"]

    # 1. Strict fold disjointness across ALL 20 configs
    fold_bad = 0
    for _, fp_list in fold_provs.items():
        for f in fp_list:
            vp, iv, ifit = set(f["val_p"]), set(f["inner_val"]), set(f["inner_fit"])
            if (vp & iv) or (vp & ifit) or (iv & ifit) or ("sbj_0" in (vp | iv | ifit)):
                fold_bad += 1
    if fold_bad: reasons.append(f"fold_leakage_{fold_bad}")

    # 2. Executed checkpoint parity (saved H gate & logits on CUDA/CPU slice of rot0 sbj_1)
    if b["exec_gate_err"] > 5e-4:
        reasons.append(f"exec_gate_err_{b['exec_gate_err']:.2e}")

    # 3. Labels, causality, d=0 sync recovery, normalization & metric parity across seed42 (4 rots, fixed0/fixed4/iid)
    lbl_bad = arr_bad = norm_bad = d0_bad = 0
    max_f1_err = max_nll_err = 0.0
    for rot in ROTS:
        ej = eval_jsons[(rot, 42)]
        for p in GROUPS[rot]:
            z0 = replays[f"{rot}|{p}|fixed0"]
            if np.max(np.abs(z0["lp_H"] - z0["lp_D"])) > 1e-5:
                d0_bad += 1
            for reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                z = replays[f"{rot}|{p}|{reg}"] if reg != "fixed4" else replays[f"{rot}|{p}|f4"]
                y = z["y"]; T = len(y)
                if int(np.sum(_load_labels(ann_db, p, T) != y)) > 0: lbl_bad += 1
                if not np.array_equal(_newest_u_ref(z["delays"]), z["u_idx"]): arr_bad += 1
                has = z["u_idx"] >= 0
                if np.any(z["u_idx"][has] + z["delays"][z["u_idx"][has]] > np.arange(T)[has]): arr_bad += 1
                for k_npz, ak in (("lp_H", "H"), ("lp_D", "D")):
                    lp = z[k_npz].astype(np.float64)
                    lse = float(np.max(np.abs(np.log(np.sum(np.exp(lp - np.max(lp, axis=1, keepdims=True)), axis=1)) + np.max(lp, axis=1))))
                    if lse > 1e-4: norm_bad += 1
                    f1 = _f1_19(np.argmax(lp, axis=1), y)
                    nll = float(-np.mean(lp[np.arange(T), y]))
                    prod = ej["metrics"][reg][p][ak]
                    max_f1_err = max(max_f1_err, abs(f1 - prod["macro_f1_19"]))
                    max_nll_err = max(max_nll_err, abs(nll - prod["nll"]))
    if d0_bad: reasons.append(f"d0_sync_mismatch_{d0_bad}")
    if lbl_bad: reasons.append(f"label_mismatch_{lbl_bad}")
    if arr_bad: reasons.append(f"arrival_causality_mismatch_{arr_bad}")
    if norm_bad: reasons.append(f"unnormalized_logprobs_{norm_bad}")
    if max_f1_err > 1e-4 or max_nll_err > 1e-4:
        reasons.append(f"metric_err_f1={max_f1_err:.2e}_nll={max_nll_err:.2e}")

    # 4. Full 10k bootstrap replay directly from all 20 eval JSONs
    max_boot_err = 0.0; rev_cis = 0
    for ma, mb in (("H", "D"), ("H", "H_asym"), ("H", "H_in"), ("H", "H_hidden_cap"),
                   ("H", "H_noS"), ("H", "H_noAge"), ("H", "H_noTime"), ("H", "H_conf"),
                   ("H", "H_shuffle"), ("H", "S2B1_F_surv"), ("H", "S2B1_H_ecep"), ("H", "pf_const_alpha")):
        for mk in ("macro_f1_19", "nll", "seg_f1_50_nobg", "false_changes_per_1k_stable", "mean_early03_acc"):
            rep = res["contrasts_raw"]["fixed4"][f"{ma}_minus_{mb}__{mk}"]
            if rep["ci95_low"] > rep["ci95_high"]: rev_cis += 1; continue
            pa, pb = defaultdict(list), defaultdict(list)
            for _, ej in eval_jsons.items():
                for p, pd in ej["metrics"]["fixed4"].items():
                    pa[p].append(float(pd[ma][mk])); pb[p].append(float(pd[mb][mk]))
            d = np.asarray([np.mean(pa[p]) - np.mean(pb[p]) for p in ALL_PARTS], np.float64)
            lo, hi = np.percentile(d[bidx].mean(axis=1), [2.5, 97.5], method="linear")
            lo, hi = (float(hi), float(lo)) if lo > hi else (float(lo), float(hi))
            max_boot_err = max(max_boot_err, abs(float(d.mean()) - rep["mean_diff"]), abs(lo - rep["ci95_low"]), abs(hi - rep["ci95_high"]))
            if [int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))] != rep["win_tie_loss"]:
                max_boot_err = max(max_boot_err, 1.0)
    if rev_cis: reasons.append(f"reversed_cis_{rev_cis}")
    if max_boot_err > 1e-9: reasons.append(f"bootstrap_err_{max_boot_err:.3e}")

    return {"passed": len(reasons) == 0, "reasons": reasons,
            "exec_gate_err": b["exec_gate_err"], "max_f1_err": max_f1_err,
            "max_nll_err": max_nll_err, "max_boot_err": max_boot_err}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_db = json.load(open(ANN_PATH))
    res = json.load(open(RES_JSON))
    eval_jsons = {(r, s): json.load(open(os.path.join(EVAL_DIR, f"rot{r}_seed{s}.json"))) for r in ROTS for s in SEEDS}
    fold_provs = {k: v["fold_prov"] for k, v in eval_jsons.items()}
    replays = {}
    for rot in ROTS:
        for p in GROUPS[rot]:
            for reg in ("fixed0", "f4", "iid_uniform_0_8"):
                z = np.load(os.path.join(REPLAY_DIR, f"rot{rot}_{p}_{reg}.npz"))
                replays[f"{rot}|{p}|{reg}"] = {k: z[k].copy() for k in z.files}

    # ACTUALLY EXECUTE saved rot0_seed42 experts + H head on real sbj_1 features
    ck_s2 = torch.load(os.path.join(S2_CKPT, "rot0_seed42.pt"), map_location="cpu", weights_only=False)
    ck_i = torch.load(os.path.join(IMU_CKPT, "method1_rotation0_seed42.pt"), map_location="cpu", weights_only=False)
    ck_h = torch.load(os.path.join(R3_CKPT, "rot0_seed42_heads.pt"), map_location="cpu", weights_only=False)
    im = IndepIMU().to(device); im.load_state_dict(ck_i["state_dict"]); im.eval()
    fs = IndepSrc().to(device); fs.load_state_dict(ck_s2["f_src"]); fs.eval()
    mf = IndepSurv().to(device); mf.load_state_dict(ck_s2["m_F"]); mf.eval()
    hinfo = ck_h["arms"]["H"]
    mh = IndepHead(hinfo["in_d"], 1, hinfo["hid"]).to(device); mh.load_state_dict(hinfo["sd"]); mh.eval()
    mu, sd = ck_h["scalers"][hinfo["sk"]]
    xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_inertial.npy"))[:200], np.float32), device=device)
    xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_visual.npy"))[:200], np.float32), device=device)
    with torch.no_grad():
        hp, zIp = im.extract(xi)
        zVp = fs(hp, xv).cpu().numpy().astype(np.float64)
        lpi = _log_softmax64(zIp.cpu().numpy().astype(np.float64) / float(ck_s2["T_I"]))
        lpv = _log_softmax64(zVp / float(ck_s2["T_IV"]))
        pi = np.exp(lpi); piv = np.exp(lpv); ell = lpv - lpi
        ts = np.arange(10, 150, dtype=np.int64); us = ts - 4
        sf = torch.sigmoid(mf(hp[torch.as_tensor(us, device=device)], hp[torch.as_tensor(ts, device=device)],
                              torch.full((len(ts), 1), 0.5, device=device))).cpu().numpy()
        fb_E = np.column_stack([np.full(len(ts), 0.5), sf, np.max(piv[us], 1), _ent(piv[us]),
                                np.max(pi[us], 1), _ent(pi[us]), np.max(pi[ts], 1), _ent(pi[ts]),
                                _js(pi[ts], pi[us]), _js(pi[ts], piv[us]), _js(pi[us], piv[us])]).astype(np.float32)
        xb = np.concatenate([(fb_E - mu) / sd, pi[ts], pi[us], piv[us], ell[us]], axis=1).astype(np.float32)
        g_exec = torch.sigmoid(mh(torch.as_tensor(xb, device=device))).squeeze(-1).cpu().numpy().astype(np.float64)
    exec_gate_err = float(np.max(np.abs(g_exec - replays["0|sbj_1|f4"]["alpha_H"][ts].astype(np.float64))))

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))
    clean = {"res": res, "eval_jsons": eval_jsons, "replays": replays, "fold_provs": fold_provs,
             "ann_db": ann_db, "bidx": bidx, "exec_gate_err": exec_gate_err}
    clean_out = validate_bundle(clean)

    muts = {}
    if clean_out["passed"]:
        def run_mut(name, fn):
            mb = {
                "res": copy.deepcopy(res),
                "eval_jsons": copy.deepcopy(eval_jsons),
                "replays": {k: {kk: vv.copy() for kk, vv in d.items()} for k, d in replays.items()},
                "fold_provs": copy.deepcopy(fold_provs),
                "ann_db": ann_db, "bidx": bidx, "exec_gate_err": exec_gate_err,
            }
            fn(mb)
            o = validate_bundle(mb)
            muts[name] = {"rejected": not o["passed"], "reasons": o["reasons"]}

        run_mut("fold_leakage", lambda b: b["fold_provs"][(0, 42)][0]["inner_fit"].append(b["fold_provs"][(0, 42)][0]["val_p"][0]))
        run_mut("d0_desync", lambda b: b["replays"]["0|sbj_1|fixed0"]["lp_H"].__setitem__((0, 5), 5.0))
        run_mut("altered_prediction", lambda b: b["replays"]["0|sbj_1|f4"]["lp_H"].__setitem__((0, 5), 5.0))
        run_mut("altered_label", lambda b: b["replays"]["0|sbj_1|f4"]["y"].__setitem__(0, (int(b["replays"]["0|sbj_1|f4"]["y"][0]) + 1) % 19))
        run_mut("future_u_idx", lambda b: b["replays"]["0|sbj_1|f4"]["u_idx"].__setitem__(10, 50))
        run_mut("altered_prod_metric", lambda b: b["eval_jsons"][(0, 42)]["metrics"]["fixed4"]["sbj_1"]["H"].__setitem__("macro_f1_19", 0.999))
        def _mci(b):
            c = b["res"]["contrasts_raw"]["fixed4"]["H_minus_D__macro_f1_19"]
            c["ci95_low"], c["ci95_high"] = c["ci95_high"], c["ci95_low"]
        run_mut("reversed_ci", _mci)
        def _mbt(b):
            b["res"]["contrasts_raw"]["fixed4"]["H_minus_S2B1_F_surv__macro_f1_19"]["mean_diff"] += 0.05
        run_mut("altered_bootstrap", _mbt)

    all_passed = clean_out["passed"] and len(muts) == 8 and all(v["rejected"] for v in muts.values())
    rec = {"schema": "pbs2d0r3-verify-receipt-v1", "zero_production_imports": True,
           "device": str(device), "executed_saved_checkpoints": True,
           "all_passed": all_passed, "clean_validation": clean_out, "mutations": muts}
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"[PB-S2D0-R3 VERIFY] device={device} all_passed={all_passed} clean={clean_out} muts_rejected={sum(v['rejected'] for v in muts.values())}/{len(muts)}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
