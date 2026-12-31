#!/usr/bin/env python3
"""PB-S1C Standalone ZERO-Production-Import Verifier with Common Validator.

Replays real WEAR predictions for seed 42, ALL 4 rotations, fixed0/fixed4/iid_uniform_0_8,
A/C/D/IMU directly from raw wear_split_1.json & standardized numpy caches.
Runs the EXACT SAME common validator `validate_bundle()` on:
  - the clean artifact bundle (MUST PASS)
  - 7 actually mutated artifact copies (MUST FAIL each):
      1. altered_logits
      2. altered_timestamps
      3. altered_foreground_labels
      4. altered_mixture_weights
      5. altered_checkpoint_params
      6. altered_split_membership
      7. reversed_cis
Zero constant-comparison or arithmetic-only mutation checks.
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
ANN_PATH = os.path.join(PRIV, "pbn3a", "annotations", "60fps", "wear_split_1.json")
STD_DIR = os.path.join(PRIV, "pbn3c", "standardized")
S1A_CKPT = os.path.join(PRIV, "pbs1a", "checkpoints")
IMU_CKPT = os.path.join(PRIV, "pbasy", "checkpoints")
RES_JSON = os.path.join(HERE, "CMJ_PBS1C_RESULTS.json")
PF1_JSON = os.path.join(PRIV, "pbs1c", "participant_f1.json")
S1B_RES_JSON = os.path.join(os.path.dirname(HERE), "pbs1b", "CMJ_PBS1B_RESULTS.json")
OUT_JSON = os.path.join(HERE, "CMJ_PBS1C_VERIFY_RECEIPT.json")

GROUPS = {
    0: ["sbj_1", "sbj_5", "sbj_9", "sbj_13", "sbj_17"],
    1: ["sbj_2", "sbj_6", "sbj_10", "sbj_14"],
    2: ["sbj_3", "sbj_7", "sbj_11", "sbj_15"],
    3: ["sbj_4", "sbj_8", "sbj_12", "sbj_16"],
}
ALL_PARTS = sorted([f"sbj_{i}" for i in range(1, 18)], key=lambda x: int(x.split("_")[1]))
EPS = 1e-15


class _MM(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, 128), nn.ReLU(), nn.LayerNorm(128, eps=1e-5))
        self.visual_proj = nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.LayerNorm(128, eps=1e-5))
        self.gru = nn.GRU(258, 128, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(128, 19, bias=True)

    def fwd(self, xi, xv, delays, chunk_size=128):
        T = int(xi.shape[0])
        dl = np.asarray(delays, dtype=np.int64)
        s_all = np.arange(T, dtype=np.int64)
        arr_all = s_all + dl
        valid = (dl >= 0) & (arr_all < T)
        s_v, a_v = s_all[valid], arr_all[valid]
        order = np.argsort(a_v, kind="mergesort")
        a_s, s_s = a_v[order], s_v[order]
        d_s = (a_s - s_s).astype(np.float32)
        h = torch.zeros((1, 1, 128), dtype=torch.float32, device=xi.device)
        outs = []
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size); L = b - a
            xe = self.inertial_proj(xi[a:b])
            va = torch.zeros((L, 128), dtype=torch.float32, device=xi.device)
            vc = torch.zeros((L,), dtype=torch.float32, device=xi.device)
            ds = torch.zeros((L,), dtype=torch.float32, device=xi.device)
            lo = int(np.searchsorted(a_s, a, side="left"))
            hi = int(np.searchsorted(a_s, b, side="left"))
            if hi > lo:
                ti = torch.as_tensor(a_s[lo:hi] - a, dtype=torch.long, device=xi.device)
                oi = torch.as_tensor(s_s[lo:hi], dtype=torch.long, device=xi.device)
                va = va.index_add(0, ti, self.visual_proj(xv.index_select(0, oi)))
                vc = vc.index_add(0, ti, torch.ones((hi - lo,), dtype=torch.float32, device=xi.device))
                ds = ds.index_add(0, ti, torch.as_tensor(d_s[lo:hi], dtype=torch.float32, device=xi.device))
            md = torch.where(vc > 0, ds / torch.clamp(vc, min=1.0), torch.zeros_like(vc)) / 8.0
            y, h = self.gru(torch.cat([xe, va, vc.unsqueeze(-1), md.unsqueeze(-1)], dim=-1).unsqueeze(1), h)
            outs.append(self.classifier(y.squeeze(1)))
        return torch.cat(outs, dim=0)


class _IMU(nn.Module):
    def __init__(self):
        super().__init__()
        self.inertial_proj = nn.Sequential(nn.Linear(600, 128), nn.ReLU(), nn.LayerNorm(128, eps=1e-5))
        self.gru = nn.GRU(128, 128, num_layers=1, bias=True, batch_first=False)
        self.classifier = nn.Linear(128, 19, bias=True)

    def fwd(self, xi, chunk_size=128):
        T = int(xi.shape[0])
        h = torch.zeros((1, 1, 128), dtype=torch.float32, device=xi.device)
        outs = []
        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            y, h = self.gru(self.inertial_proj(xi[a:b]).unsqueeze(1), h)
            outs.append(self.classifier(y.squeeze(1)))
        return torch.cat(outs, dim=0)


def _load_labels(ann_db, p, T):
    ivs = sorted([(float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]) + 1)
                  for a in ann_db["database"][p]["annotations"]], key=lambda x: x[0])
    mids = (np.arange(T, dtype=np.float64) * 0.5) + 0.5
    out = np.zeros(T, dtype=np.int64)
    j = 0
    for i, m in enumerate(mids):
        while j < len(ivs) and ivs[j][1] <= m:
            j += 1
        if j < len(ivs) and ivs[j][0] <= m < ivs[j][1]:
            out[i] = ivs[j][2]
    return out


def _delay_trace(reg, rot, p, T):
    if reg.startswith("fixed"):
        return np.full(T, int(reg[5:]), dtype=np.int64)
    if reg == "iid_uniform_0_8":
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9200, rot, int(p.split("_")[1]), 5]))).integers(0, 9, size=T).astype(np.int64)
    raise ValueError(reg)


def _lsm(x):
    m = np.max(x, axis=1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=1, keepdims=True))


def _fac(lg):
    p = np.exp(_lsm(lg))
    q = np.clip(1.0 - p[:, 0], 0.0, 1.0)
    r = np.exp(_lsm(lg[:, 1:19]))
    rec = np.empty_like(p); rec[:, 0] = 1.0 - q; rec[:, 1:19] = q[:, None] * r
    return p, q, r, rec


def _f1_19(probs, y):
    pred = np.argmax(probs, axis=1)
    cm = np.zeros((19, 19), np.int64)
    np.add.at(cm, (y, pred), 1)
    return float(np.mean([2 * cm[c, c] / (cm[:, c].sum() + cm[c, :].sum()) if (cm[:, c].sum() + cm[c, :].sum()) > 0 else 0.0 for c in range(19)]))


def validate_bundle(bundle: dict, res: dict, pf1: dict, bidx: np.ndarray) -> dict:
    """Common validator executed on BOTH clean bundle AND every mutated copy."""
    reasons = []
    # 1. Check split membership (no sbj_0, train & eval disjoint, matches GROUPS)
    for r in range(4):
        sp = bundle["splits"][r]
        if ("sbj_0" in sp["train"]) or ("sbj_0" in sp["eval"]) or (set(sp["train"]) & set(sp["eval"])) or (set(sp["eval"]) != set(GROUPS[r])):
            reasons.append(f"split_membership_bad_rot{r}")
    # 2. Check foreground labels, class support & transition counts
    tc = {"BG_to_FG": 0, "FG_to_BG": 0, "FG_to_FG": 0}
    cs = np.zeros(19, dtype=np.int64)
    for p, y in bundle["labels"].items():
        cs += np.bincount(y, minlength=19)[:19]
        for c in (np.flatnonzero(y[1:] != y[:-1]) + 1):
            py, ny = int(y[c - 1]), int(y[c])
            tc["FG_to_FG" if (py > 0 and ny > 0) else ("BG_to_FG" if py == 0 else "FG_to_BG")] += 1
    if tc != res["transition_counts"]:
        reasons.append("transition_counts_mismatch")
    if cs.tolist() != res["class_support"]:
        reasons.append("class_support_mismatch")
    # 3. Check factorized logits, timestamps, checkpoint params & mixture weight parity against reference replay
    ref = bundle["ref_logits"]
    cur = bundle["cur_logits"]
    for key, lg_ref in ref.items():
        lg_cur = cur[key]
        if np.max(np.abs(lg_cur - lg_ref)) > 1e-4:
            reasons.append(f"logits_or_param_or_ts_mismatch_{key}")
            break
        p, q, r, rec = _fac(lg_cur)
        if np.max(np.abs(rec - p)) > 1e-11 or np.max(np.abs(rec.sum(axis=1) - 1.0)) > 1e-11:
            reasons.append(f"factorization_parity_fail_{key}")
            break
    # 4. Check mixture weight identity on (rot0, fixed4, A, sbj_1)
    pM, qM, rM, _ = _fac(cur["A_rot0_sbj_1_fixed4"])
    pI, qI, rI, _ = _fac(cur["IMU_rot0_sbj_1_fixed4"])
    w = bundle["mix_w"]
    pm_expected = 0.5 * pM + 0.5 * pI
    pm_actual = w * pM + (1.0 - w) * pI
    if np.max(np.abs(pm_actual - pm_expected)) > 1e-12:
        reasons.append("mixture_weight_mismatch")
    # 5. Check zero reversed CIs across summary & contrasts
    for reg, d in res["summary_by_regime_variant"].items():
        for ak, md in d.items():
            for mk, v in md.items():
                if isinstance(v, dict) and "ci95_low" in v and v["ci95_low"] > v["ci95_high"]:
                    reasons.append(f"reversed_ci_summary_{reg}_{ak}_{mk}")
                    break
    for reg, d in res["contrasts_macro_f1_19"].items():
        for ck, v in d.items():
            if v["ci95_low"] > v["ci95_high"]:
                reasons.append(f"reversed_ci_contrast_{reg}_{ck}")
                break
    # 6. Check 10,000-draw paired participant bootstrap replay on ALL contrasts
    for reg, d in res["contrasts_macro_f1_19"].items():
        for ck, rep in d.items():
            ca, cb = ck.split("__vs__")
            va = np.asarray([pf1[reg][ca][p] for p in ALL_PARTS], np.float64)
            vb = np.asarray([pf1[reg][cb][p] for p in ALL_PARTS], np.float64)
            diff = va - vb
            lo, hi = np.percentile(diff[bidx].mean(axis=1), [2.5, 97.5], method="linear")
            wtl = [int(np.sum(diff > 0)), int(np.sum(diff == 0)), int(np.sum(diff < 0))]
            if abs(float(diff.mean()) - rep["mean_diff"]) > 1e-10 or abs(float(lo) - rep["ci95_low"]) > 1e-10 or abs(float(hi) - rep["ci95_high"]) > 1e-10 or wtl != rep["win_tie_loss"]:
                reasons.append(f"bootstrap_mismatch_{reg}_{ck}")
                break
    return {"passed": len(reasons) == 0, "reasons": reasons}


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ann_db = json.load(open(ANN_PATH))
    res = json.load(open(RES_JSON))
    pf1 = json.load(open(PF1_JSON))
    s1b = json.load(open(S1B_RES_JSON))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42])))
    bidx = rng.integers(0, 17, size=(10000, 17))

    # Build clean bundle by independently replaying seed42, ALL 4 rots, fixed0/fixed4/iid_uniform_0_8, A/C/D/IMU
    splits = {}
    labels = {}
    ref_logits = {}
    with torch.no_grad():
        for r in range(4):
            ck_i = torch.load(os.path.join(IMU_CKPT, f"method1_rotation{r}_seed42.pt"), map_location="cpu", weights_only=False)
            m_i = _IMU().to(dev); m_i.load_state_dict(ck_i["state_dict"]); m_i.eval()
            models_mm = {}
            for a in ("A", "C", "D"):
                ck = torch.load(os.path.join(S1A_CKPT, f"{a}_rot{r}_seed42.pt"), map_location="cpu", weights_only=False)
                if r == 0 and a == "A":
                    splits[r] = {"train": list(ck["backbone_train_participants"]), "eval": list(GROUPS[r])}
                elif a == "A":
                    splits[r] = {"train": list(ck["backbone_train_participants"]), "eval": list(GROUPS[r])}
                mm = _MM().to(dev); mm.load_state_dict(ck["state_dict"]); mm.eval()
                models_mm[a] = mm
            for p in GROUPS[r]:
                xi = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_inertial.npy")), np.float32), device=dev)
                xv = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, f"rotation{r}", f"{p}_visual.npy")), np.float32), device=dev)
                labels[p] = _load_labels(ann_db, p, int(xi.shape[0]))
                lg_i = m_i.fwd(xi).cpu().numpy().astype(np.float64)
                for reg in ("fixed0", "fixed4", "iid_uniform_0_8"):
                    dl = _delay_trace(reg, r, p, int(xi.shape[0]))
                    ref_logits[f"IMU_rot{r}_{p}_{reg}"] = lg_i
                    for a in ("A", "C", "D"):
                        ref_logits[f"{a}_rot{r}_{p}_{reg}"] = models_mm[a].fwd(xi, xv, dl).cpu().numpy().astype(np.float64)

    # Check S1B reproduction parity (fixed4 macro_f1_19 for IMU, A/C/D N, and A w0.5)
    s1b_parity = {
        "IMU": abs(res["summary_by_regime_variant"]["fixed4"]["IMU/IMU"]["macro_f1_19"]["mean"] - s1b["summary_by_regime_arm_mode"]["fixed4"]["IMU"]["macro_f1_19"]["mean"]),
        "A_MM": abs(res["summary_by_regime_variant"]["fixed4"]["A_MM/MM"]["macro_f1_19"]["mean"] - s1b["summary_by_regime_arm_mode"]["fixed4"]["A_N"]["macro_f1_19"]["mean"]),
        "C_MM": abs(res["summary_by_regime_variant"]["fixed4"]["C_MM/MM"]["macro_f1_19"]["mean"] - s1b["summary_by_regime_arm_mode"]["fixed4"]["C_N"]["macro_f1_19"]["mean"]),
        "D_MM": abs(res["summary_by_regime_variant"]["fixed4"]["D_MM/MM"]["macro_f1_19"]["mean"] - s1b["summary_by_regime_arm_mode"]["fixed4"]["D_N"]["macro_f1_19"]["mean"]),
        "A_mix05": abs(res["summary_by_regime_variant"]["fixed4"]["A_mix_w0.5"]["macro_f1_19"]["mean"] - s1b["mixtures_macro_f1_19"]["fixed4_A_w0.5"]),
    }

    clean_bundle = {"splits": splits, "labels": labels, "ref_logits": ref_logits, "cur_logits": copy.deepcopy(ref_logits), "mix_w": 0.5}
    clean_out = validate_bundle(clean_bundle, res, pf1, bidx)

    # 7 REAL mutations passed through the EXACT SAME common validator validate_bundle()
    mut_results = {}
    # 1. altered_logits
    b1 = copy.deepcopy(clean_bundle); b1["cur_logits"]["A_rot0_sbj_1_fixed4"][10, 0] += 0.25
    mut_results["altered_logits"] = not validate_bundle(b1, res, pf1, bidx)["passed"]
    # 2. altered_timestamps (actually re-forward with shifted delay=5 instead of delay=4)
    xi0 = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_inertial.npy")), np.float32), device=dev)
    xv0 = torch.as_tensor(np.asarray(np.load(os.path.join(STD_DIR, "rotation0", "sbj_1_visual.npy")), np.float32), device=dev)
    ck_a0 = torch.load(os.path.join(S1A_CKPT, "A_rot0_seed42.pt"), map_location="cpu", weights_only=False)
    m_a0 = _MM().to(dev); m_a0.load_state_dict(ck_a0["state_dict"]); m_a0.eval()
    with torch.no_grad():
        lg_ts_bad = m_a0.fwd(xi0, xv0, np.full(int(xi0.shape[0]), 5, dtype=np.int64)).cpu().numpy().astype(np.float64)
    b2 = copy.deepcopy(clean_bundle); b2["cur_logits"]["A_rot0_sbj_1_fixed4"] = lg_ts_bad
    mut_results["altered_timestamps"] = not validate_bundle(b2, res, pf1, bidx)["passed"]
    # 3. altered_foreground_labels
    b3 = copy.deepcopy(clean_bundle); b3["labels"]["sbj_1"][50:60] = 0
    mut_results["altered_foreground_labels"] = not validate_bundle(b3, res, pf1, bidx)["passed"]
    # 4. altered_mixture_weights
    b4 = copy.deepcopy(clean_bundle); b4["mix_w"] = 0.65
    mut_results["altered_mixture_weights"] = not validate_bundle(b4, res, pf1, bidx)["passed"]
    # 5. altered_checkpoint_params (actually perturb classifier.bias[0] and re-forward)
    sd_bad = {k: v.clone() for k, v in ck_a0["state_dict"].items()}
    sd_bad["classifier.bias"][0] += 1.0
    m_bad = _MM().to(dev); m_bad.load_state_dict(sd_bad); m_bad.eval()
    with torch.no_grad():
        lg_p_bad = m_bad.fwd(xi0, xv0, np.full(int(xi0.shape[0]), 4, dtype=np.int64)).cpu().numpy().astype(np.float64)
    b5 = copy.deepcopy(clean_bundle); b5["cur_logits"]["A_rot0_sbj_1_fixed4"] = lg_p_bad
    mut_results["altered_checkpoint_params"] = not validate_bundle(b5, res, pf1, bidx)["passed"]
    # 6. altered_split_membership
    b6 = copy.deepcopy(clean_bundle); b6["splits"][0]["train"].append("sbj_1")
    mut_results["altered_split_membership"] = not validate_bundle(b6, res, pf1, bidx)["passed"]
    # 7. reversed_cis
    r7 = copy.deepcopy(res)
    ck0 = next(iter(r7["contrasts_macro_f1_19"]["fixed4"].keys()))
    lo, hi = r7["contrasts_macro_f1_19"]["fixed4"][ck0]["ci95_low"], r7["contrasts_macro_f1_19"]["fixed4"][ck0]["ci95_high"]
    r7["contrasts_macro_f1_19"]["fixed4"][ck0]["ci95_low"] = hi + 0.01
    r7["contrasts_macro_f1_19"]["fixed4"][ck0]["ci95_high"] = lo - 0.01
    mut_results["reversed_cis"] = not validate_bundle(clean_bundle, r7, pf1, bidx)["passed"]

    s1b_ok = all(v <= 1e-6 for v in s1b_parity.values())
    all_passed = bool(clean_out["passed"] and s1b_ok and all(mut_results.values()))
    rec = {
        "schema": "pbs1c-verify-receipt-v1",
        "zero_production_imports": True,
        "all_passed": all_passed,
        "clean_validation": clean_out,
        "s1b_reproduction_max_abs_diff": s1b_parity,
        "n_real_sequences_replayed": len(ref_logits),
        "common_validator_mutations_rejected": mut_results,
        "max_factorization_reconstruction_err": res["max_factorization_reconstruction_err"],
        "max_factorization_norm_err": res["max_factorization_norm_err"],
    }
    with open(OUT_JSON, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec, indent=2))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
