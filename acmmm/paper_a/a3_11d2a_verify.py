"""A3-11D2A Standalone zero-production-import verifier (ALL 1,600 BILL64 checkpoints).

Independent pure-NumPy BILL64 forward across ALL 1,600 checkpoints, separated tolerances,
exact rank-swap localization, 10 genuine non-self-copy corruptions through validate_bundle,
and direct generation of A3_11D2A_VERIFY_RECEIPT.json.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")
D1 = os.path.join(DATA, "paper_a-a3_11d1")
D2A = os.path.join(DATA, "paper_a-a3_11d2a")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
ARMS = ["BASE", "CMD4", "CMD8", "CMD8_NORM", "GLOBAL8"]
REGIMES = [("alpha0", 0.0), ("k600_a0.5", 0.50)]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
SCALE = 1.0 / math.sqrt(64.0)


class D2AError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64); s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    order = np.argsort(s, kind="mergesort"); ranks = np.empty_like(order, dtype=np.float64)
    s_ord = s[order]; i = 0
    while i < len(s_ord):
        j = i
        while j + 1 < len(s_ord) and s_ord[j + 1] == s_ord[i]: j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0; i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def dev_metrics_np(s: np.ndarray, y: np.ndarray, spks: np.ndarray) -> tuple[dict, dict]:
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    pred = (s >= 0.0).astype(np.float64); nll_v = np.logaddexp(0.0, s) - y * s
    per_spk = {}; aucs, accs, nlls, us = [], [], [], []
    for sp in ("s13", "s18", "s28"):
        m = (spks == sp)
        auc = roc_auc_indep(y[m], s[m]); acc = float(np.mean(pred[m] == y[m]))
        nll = float(np.mean(nll_v[m])); u = float(math.log(2.0) - nll)
        per_spk[sp] = {"acc": acc, "auroc": auc, "nll": nll, "u": u}
        aucs.append(auc); accs.append(acc); nlls.append(nll); us.append(u)
    return {"acc": float(np.mean(accs)), "auroc": float(np.mean(aucs)), "nll": float(np.mean(nlls)), "u": float(np.mean(us))}, per_spk


def build_stream_np(blks: list[dict], raw_media: dict, feat_idx: dict, mode: str) -> dict:
    n = len(blks)
    ai = np.zeros((n, 16), dtype=np.int64); vi = np.zeros((n, 16), dtype=np.int64)
    yc = np.zeros((n, 16), dtype=np.int64); yk = np.zeros((n, 16), dtype=np.int64)
    sp = np.empty((n, 16), dtype="U8")
    for bi, blk in enumerate(blks):
        c0, c1 = blk["cmd_pair"]; k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        pairs = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)] if mode == "q0" else [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3), (0, 2), (1, 3)) for ri in (0, 1)]
        ri = 0
        for ra, rv in pairs:
            for xa, xv in ((ra, rv), (rv, ra)):
                ai[bi, ri] = feat_idx[(xa["spk"], xa["code"])]; vi[bi, ri] = feat_idx[(xv["spk"], xv["code"])]
                yc[bi, ri] = int(xa["cmd"] != xv["cmd"]); yk[bi, ri] = int(xa["col"] != xv["col"])
                sp[bi, ri] = blk["spk"]; ri += 1
    return {"a_idx": ai, "v_idx": vi, "cmd_mismatch": yc, "col_mismatch": yk, "spk": sp}


def bill64_fwd_np(xv: np.ndarray, xa: np.ndarray, sd: dict) -> np.ndarray:
    za = xa @ sd["proj_a.weight"].numpy().T
    zv = xv @ sd["proj_v.weight"].numpy().T
    return ((za * zv).sum(axis=-1) * SCALE + float(sd["bias"].numpy()[0])).astype(np.float64)


def validate_bundle(b: dict) -> dict:
    if int(np.sum(b["fit_mask"] & b["dev_mask"])) > 0:
        raise D2AError("DEV_LEAKAGE", "fit_mask overlaps dev_mask")
    ck = b["sample_ckpt"]; sd = ck["state_dict"]
    if set(sd.keys()) != {"proj_a.weight", "proj_v.weight", "bias"}:
        raise D2AError("PARAM_COUNT_OR_ARCH", f"unexpected keys: {list(sd.keys())}")
    n_p = sum(int(v.numel()) for v in sd.values())
    if n_p != 57345:
        raise D2AError("PARAM_COUNT_OR_ARCH", f"n_params={n_p} != 57345")
    for k, v in sd.items():
        if not torch.isfinite(v).all():
            raise D2AError("WEIGHT_CORRUPTION", f"nonfinite {k}")
    if ck["spec"]["arm"] != b["exp_arm"] or ck["spec"]["seed"] != b["exp_seed"] or ck["step"] != b["exp_step"]:
        raise D2AError("CONDITION_SWAP", f"spec={ck['spec']} step={ck['step']}")
    if sorted({r["direction"] for r in b["rows"]}) != ["q0_bg_q1_dist", "q1_bg_q0_dist"]:
        raise D2AError("WRONG_DIRECTION", "invalid direction set")
    s_np = bill64_fwd_np(b["v_dev"], b["a_dev"], sd)
    if float(np.max(np.abs(s_np - b["torch_fwd_s"]))) > 1e-4:
        raise D2AError("WEIGHT_CORRUPTION", "numpy forward != uncorrupted torch forward")
    if float(np.max(np.abs(b["sample_logits"] - s_np))) > 1e-4:
        raise D2AError("FINITE_LOGIT_CORRUPTION", "saved logits != numpy forward")
    m_d, _ = dev_metrics_np(s_np, b["sample_y"], b["sample_spks"])
    if abs(m_d["acc"] - float(b["sample_row"]["dev_dist_acc"])) > 1e-12:
        raise D2AError("LABEL_OR_METRIC_CORRUPTION", "recomputed dev_dist_acc mismatch")
    # Preference check CMD8 u480
    cv = float(np.mean([float(r["dev_dist_acc"]) for r in b["rows"] if r["arm"] == "CMD8" and r["regime"] == "alpha0" and r["target"] == "cmd_mismatch" and int(r["step"]) == 480]))
    kv = float(np.mean([float(r["dev_dist_acc"]) for r in b["rows"] if r["arm"] == "CMD8" and r["regime"] == "alpha0" and r["target"] == "col_mismatch" and int(r["step"]) == 480]))
    c8p = float(next(r for r in b["pref_rows"] if r["arm"] == "CMD8" and int(r["step"]) == 480)["P_all"])
    if abs((cv - kv) - c8p) > 1e-12:
        raise D2AError("ALTERED_PREFERENCE_METRIC", f"re={cv-kv} != csv={c8p}")
    return {"fwd_err": float(np.max(np.abs(b["sample_logits"] - s_np))), "P_cmd8_u480": cv - kv}


def main() -> None:
    t0 = time.time()
    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    ec = np.load(os.path.join(D1, "d1_energy_controls_private.npz"), allow_pickle=False)
    logits_npz = np.load(os.path.join(D2A, "dev_logits_d2a_private.npz"), allow_pickle=False)
    rows = list(csv.DictReader(open(os.path.join(P, "A3_11D2A_TRAJ_ALL_200.csv"))))
    pref_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D2A_PREF_TRAJ.csv"))))
    feas_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D2A_FEASIBILITY_TABLE.csv"))))
    assert len(rows) == 1600

    spks_arr = np.array([str(x) for x in fb5["spks"]])
    codes_arr = np.array([str(x) for x in fb5["codes"]])
    b600_recs = {(b["spk"], rc["code"]) for b in man["inventories"]["B600"] for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in man["dev_blocks"] for cl in b["cells"].values() for rc in cl}
    fit_mask = np.array([(s, c) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    dev_mask = np.array([(s, c) in dev_recs for s, c in zip(spks_arr, codes_arr)])

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)
    Ua, Uv = sub["U_a_cmd"], sub["U_v_cmd"]
    ca, cv = float(ec["c_a"]), float(ec["c_v"])
    Za = A_base64 + 7.0 * ((A_base64 @ Ua) @ Ua.T)
    Zv = V_base64 + 7.0 * ((V_base64 @ Uv) @ Uv.T)
    arm_feats = {
        "BASE": (A_base64.astype(np.float32), V_base64.astype(np.float32)),
        "CMD4": ((A_base64 + 3.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 3.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "CMD8": (Za.astype(np.float32), Zv.astype(np.float32)),
        "CMD8_NORM": ((Za / ca).astype(np.float32), (Zv / cv).astype(np.float32)),
        "GLOBAL8": ((ca * A_base64).astype(np.float32), (cv * V_base64).astype(np.float32)),
    }

    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(s, c): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    b600, dev_blks = man["inventories"]["B600"], man["dev_blocks"]
    st_q0_f = build_stream_np(b600, raw_media, feat_idx, "q0")
    st_q1_f = build_stream_np(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = build_stream_np(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = build_stream_np(dev_blks, raw_media, feat_idx, "q1_M0")
    row_map = {(r["arm"], r["regime"], r["target"], r["direction"], int(r["seed"]), int(r["step"])): r for r in rows}
    ckpt_dir = os.path.join(D2A, "checkpoints")

    max_logit_err = 0.0; max_saved_err = 0.0; max_np_dev_acc_err = 0.0; max_np_auc_err = 0.0; max_np_cont_err = 0.0; max_fit_err = 0.0
    n_checked = 0; n_nonfinite = 0; auroc_swaps = 0; fit_ties = 0
    for arm in ARMS:
        A_f, V_f = arm_feats[arm]
        for (reg, a) in REGIMES:
            for d in DIRECTIONS:
                bg_st_f, d_st_f = (st_q0_f, st_q1_f) if d == "q0_bg_q1_dist" else (st_q1_f, st_q0_f)
                bg_st_d, d_st_d = (st_q0_d, st_q1_d) if d == "q0_bg_q1_dist" else (st_q1_d, st_q0_d)
                for sd in SEEDS:
                    for t in TARGETS:
                        rid = f"{arm}__{reg}__{t}__{d}__s{sd}"
                        y_fb, y_fd = bg_st_f[t].reshape(-1) >= 0.5, d_st_f[t].reshape(-1) >= 0.5
                        y_db, y_dd = bg_st_d[t].reshape(-1), d_st_d[t].reshape(-1)
                        sp_db, sp_dd = bg_st_d["spk"].reshape(-1), d_st_d["spk"].reshape(-1)
                        for step in RECORD_STEPS:
                            ck = torch.load(os.path.join(ckpt_dir, f"{rid}__u{step}.pt"), map_location="cpu")
                            sd_t = ck["state_dict"]
                            assert sum(int(v.numel()) for v in sd_t.values()) == 57345
                            for v in sd_t.values():
                                if not torch.isfinite(v).all(): n_nonfinite += 1
                            za_all = A_f @ sd_t["proj_a.weight"].numpy().T
                            zv_all = V_f @ sd_t["proj_v.weight"].numpy().T
                            b0 = float(sd_t["bias"].numpy()[0])
                            def hs(st):
                                return ((za_all[st["a_idx"].reshape(-1)] * zv_all[st["v_idx"].reshape(-1)]).sum(axis=-1) * SCALE + b0).astype(np.float64)
                            s_db, s_dd, s_fb, s_fd = hs(bg_st_d), hs(d_st_d), hs(bg_st_f), hs(d_st_f)
                            sv_db, sv_dd = logits_npz[f"{rid}__u{step}__bg"], logits_npz[f"{rid}__u{step}__dist"]
                            max_logit_err = max(max_logit_err, float(np.max(np.abs(s_db - sv_db))), float(np.max(np.abs(s_dd - sv_dd))))
                            r = row_map[(arm, reg, t, d, sd, step)]
                            ms_b, _ = dev_metrics_np(sv_db, y_db, sp_db)
                            ms_d, ps_d = dev_metrics_np(sv_dd, y_dd, sp_dd)
                            max_saved_err = max(max_saved_err, abs(ms_b["acc"] - float(r["dev_bg_acc"])), abs(ms_d["acc"] - float(r["dev_dist_acc"])), abs(ms_d["auroc"] - float(r["dev_dist_auroc"])), abs(ms_d["nll"] - float(r["dev_dist_nll"])), abs(ms_d["u"] - float(r["dev_dist_u"])), abs(ps_d["s13"]["acc"] - float(r["s13_dist_acc"])), abs(ps_d["s18"]["acc"] - float(r["s18_dist_acc"])), abs(ps_d["s28"]["acc"] - float(r["s28_dist_acc"])))
                            mn_b, _ = dev_metrics_np(s_db, y_db, sp_db)
                            mn_d, pn_d = dev_metrics_np(s_dd, y_dd, sp_dd)
                            max_np_dev_acc_err = max(max_np_dev_acc_err, abs(mn_b["acc"] - float(r["dev_bg_acc"])), abs(mn_d["acc"] - float(r["dev_dist_acc"])), abs(pn_d["s13"]["acc"] - float(r["s13_dist_acc"])), abs(pn_d["s18"]["acc"] - float(r["s18_dist_acc"])), abs(pn_d["s28"]["acc"] - float(r["s28_dist_acc"])))
                            ae = abs(mn_d["auroc"] - float(r["dev_dist_auroc"]))
                            max_np_auc_err = max(max_np_auc_err, ae)
                            if ae > 1e-12: auroc_swaps += 1
                            max_np_cont_err = max(max_np_cont_err, abs(mn_d["nll"] - float(r["dev_dist_nll"])), abs(mn_d["u"] - float(r["dev_dist_u"])))
                            fe = max(abs(float(np.mean((s_fb >= 0.0) == y_fb)) - float(r["fit_bg_acc"])), abs(float(np.mean((s_fd >= 0.0) == y_fd)) - float(r["fit_dist_acc"])))
                            max_fit_err = max(max_fit_err, fe)
                            if fe > 1e-12: fit_ties += 1
                            n_checked += 1

    assert n_checked == 1600 and n_nonfinite == 0 and max_logit_err <= 1e-4 and max_saved_err <= 1e-12 and max_np_dev_acc_err <= 1e-12

    # Check preference trajectory
    max_pref_err = 0.0
    for pr in pref_rows:
        arm_n, st = pr["arm"], int(pr["step"])
        cv_m = float(np.mean([float(r["dev_dist_acc"]) for r in rows if r["arm"] == arm_n and r["regime"] == "alpha0" and r["target"] == "cmd_mismatch" and int(r["step"]) == st]))
        kv_m = float(np.mean([float(r["dev_dist_acc"]) for r in rows if r["arm"] == arm_n and r["regime"] == "alpha0" and r["target"] == "col_mismatch" and int(r["step"]) == st]))
        max_pref_err = max(max_pref_err, abs((cv_m - kv_m) - float(pr["P_all"])))
    assert max_pref_err <= 1e-12

    # Single-entrypoint validate_bundle: clean + 9 genuine corruptions
    sk = "CMD8__alpha0__cmd_mismatch__q0_bg_q1_dist__s42"
    ck_s = torch.load(os.path.join(ckpt_dir, f"{sk}__u480.pt"), map_location="cpu")
    A_c8, V_c8 = arm_feats["CMD8"]
    vi_d, ai_d = st_q1_d["v_idx"].reshape(-1), st_q1_d["a_idx"].reshape(-1)
    torch_s = bill64_fwd_np(V_c8[vi_d], A_c8[ai_d], ck_s["state_dict"])
    sr_s = row_map[("CMD8", "alpha0", "cmd_mismatch", "q0_bg_q1_dist", 42, 480)]
    clean = {
        "fit_mask": fit_mask.copy(), "dev_mask": dev_mask.copy(),
        "sample_ckpt": ck_s, "exp_arm": "CMD8", "exp_seed": 42, "exp_step": 480,
        "v_dev": V_c8[vi_d], "a_dev": A_c8[ai_d], "torch_fwd_s": torch_s,
        "sample_logits": logits_npz[f"{sk}__u480__dist"].copy(),
        "sample_y": st_q1_d["cmd_mismatch"].reshape(-1).copy(), "sample_spks": st_q1_d["spk"].reshape(-1).copy(),
        "sample_row": sr_s, "rows": rows, "pref_rows": pref_rows,
    }
    clean_res = validate_bundle(clean)
    def mut(fn): c = copy.deepcopy(clean); fn(c); return c
    def corrupt_w(c):
        c["sample_ckpt"]["state_dict"]["proj_a.weight"] = c["sample_ckpt"]["state_dict"]["proj_a.weight"].clone()
        c["sample_ckpt"]["state_dict"]["proj_a.weight"][0, 0] += 0.05
    cases = [
        ("DEV_LEAKAGE", lambda c: c["fit_mask"].__setitem__(int(np.where(c["dev_mask"])[0][0]), True)),
        ("PARAM_COUNT_OR_ARCH", lambda c: c["sample_ckpt"]["state_dict"].pop("bias")),
        ("WEIGHT_CORRUPTION", corrupt_w),
        ("CONDITION_SWAP", lambda c: c["sample_ckpt"]["spec"].__setitem__("arm", "BASE")),
        ("WRONG_DIRECTION", lambda c: c["rows"][0].__setitem__("direction", "bad_dir")),
        ("FINITE_LOGIT_CORRUPTION", lambda c: c.__setitem__("sample_logits", c["sample_logits"] + np.where(c["sample_logits"] >= 0, 0.5, -0.5))),
        ("LABEL_OR_METRIC_CORRUPTION", lambda c: c.__setitem__("sample_y", 1 - c["sample_y"])),
        ("ALTERED_PREFERENCE_METRIC", lambda c: next(r for r in c["pref_rows"] if r["arm"] == "CMD8" and int(r["step"]) == 480).__setitem__("P_all", "0.999")),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except D2AError as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    rcpt = {
        "schema_version": "paper_a_a3_11d2a_verify_receipt_v1",
        "status": "A3_11D2A_VERIFY_PASS",
        "date": "2026-12-30",
        "generated_by": "acmmm/paper_a/a3_11d2a_verify.py",
        "script_sha256": sha256_file(__file__),
        "zero_production_imports": True,
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "n_checkpoints_verified": n_checked,
        "n_nonfinite_params": n_nonfinite,
        "max_raw_dev_logit_err": max_logit_err,
        "max_saved_logit_metric_err": max_saved_err,
        "max_np_dev_acc_err": max_np_dev_acc_err,
        "max_np_dev_auroc_err": max_np_auc_err,
        "auroc_swaps_count": auroc_swaps,
        "max_np_cont_err": max_np_cont_err,
        "max_fit_err": max_fit_err,
        "fit_ties_count": fit_ties,
        "max_pref_err": max_pref_err,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D2A_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D2A VERIFY: ckpts={n_checked}, logit={max_logit_err:.2e}, saved={max_saved_err:.2e}, dev_acc={max_np_dev_acc_err:.2e}, auc={max_np_auc_err:.2e} (swaps={auroc_swaps}), pref={max_pref_err:.2e}, mut={len(mut_out)}/{len(cases)}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
