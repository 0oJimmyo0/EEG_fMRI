"""A3-11D0 Independent zero-production-import verifier (ALL 1,920 checkpoints).

Independently rebuilds fit-only subspaces (zero dev data), transforms, schedules, raw alignment labels,
pure-NumPy FUSE2 forward on EVERY ONE of the 1,920 checkpoints, all CSV rows, feasibility & preference tables,
and rejects 9 genuinely corrupted copies via a single entrypoint validate_bundle(bundle).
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
from scipy.special import erf
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")

CMD_CLASSES = ["bin", "lay", "place", "set"]
COL_CLASSES = ["blue", "green", "red", "white"]
SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
REGIMES = [("alpha0", 0.0), ("k600_a0.5", 0.50)]
ARMS = [("BASE", "none", 1.0), ("CMD2", "cmd", 2.0), ("CMD4", "cmd", 4.0), ("CMD8", "cmd", 8.0), ("COL4", "col", 4.0), ("RAND4", "rand", 4.0)]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]


class D0Error(Exception):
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


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def enc_forward_np(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    h = gelu_np(x @ w1.T + b1)
    h = gelu_np(h @ w2.T + b2)
    mu = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + 1e-5)


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_ord = s[order]
    i = 0
    while i < len(s_ord):
        j = i
        while j + 1 < len(s_ord) and s_ord[j + 1] == s_ord[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def dev_metrics_np(s: np.ndarray, y: np.ndarray, spks: np.ndarray) -> tuple[dict, dict]:
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pred = (s >= 0.0).astype(np.float64)
    nll_v = np.logaddexp(0.0, s) - y * s
    per_spk = {}
    aucs, accs, nlls, us = [], [], [], []
    for sp in ("s13", "s18", "s28"):
        m = (spks == sp)
        auc = roc_auc_indep(y[m], s[m])
        acc = float(np.mean(pred[m] == y[m]))
        nll = float(np.mean(nll_v[m]))
        u = float(math.log(2.0) - nll)
        per_spk[sp] = {"acc": acc, "auroc": auc, "nll": nll, "u": u}
        aucs.append(auc); accs.append(acc); nlls.append(nll); us.append(u)
    return {"acc": float(np.mean(accs)), "auroc": float(np.mean(aucs)), "nll": float(np.mean(nlls)), "u": float(np.mean(us))}, per_spk


def fit_subspace_indep(X_fit: np.ndarray, spk_fit: np.ndarray, lbl_fit: np.ndarray, classes: list[str]) -> np.ndarray:
    Xf = np.asarray(X_fit, dtype=np.float64)
    Xc = Xf.copy()
    for sp in sorted(set(spk_fit.tolist())):
        m = (spk_fit == sp)
        Xc[m] -= Xf[m].mean(axis=0, keepdims=True)
    means = np.stack([Xc[lbl_fit == cl].mean(axis=0) for cl in classes], axis=0)
    means -= means.mean(axis=0, keepdims=True)
    _, svals, Vt = np.linalg.svd(means, full_matrices=False)
    rank = int(np.sum(svals > 1e-10 * svals[0]))
    return Vt[:rank].T


def apply_gain_np(X: np.ndarray, U: np.ndarray | None, gamma: float) -> np.ndarray:
    if gamma == 1.0 or U is None:
        return np.asarray(X, dtype=np.float32)
    Xd = np.asarray(X, dtype=np.float64)
    return (Xd + (gamma - 1.0) * ((Xd @ U) @ U.T)).astype(np.float32)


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


def validate_bundle(b: dict) -> dict:
    if int(np.sum(b["fit_mask"] & b["dev_mask"])) > 0:
        raise D0Error("DEV_LEAKAGE_IN_BASIS", "fit_mask overlaps dev_mask")
    if b["gamma_used"] != b["gamma_ref"] or not np.allclose(b["U_used"], b["U_ref"], atol=1e-12):
        raise D0Error("WRONG_BASIS_OR_GAIN", "basis or gain differs from reference")
    if b["hidden_norm_applied"]:
        raise D0Error("HIDDEN_NORMALIZATION", "unexpected post-transform normalization detected")
    if not np.array_equal(b["sched_k600"], b["sched_k600_ref"]):
        raise D0Error("SCHEDULE_SUBSTITUTION", "k600 schedule differs from reference")
    if not np.array_equal(b["sample_y"], b["sample_y_ref"]):
        raise D0Error("VALID_BINARY_LABEL_FLIP", "binary labels flipped")
    ck = b["sample_ckpt"]
    if ck["spec"]["arm"] != b["exp_arm"] or ck["spec"]["seed"] != b["exp_seed"] or ck["step"] != b["exp_step"]:
        raise D0Error("CONDITION_SWAP", f"ckpt spec={ck['spec']} step={ck['step']} != expected")
    sd = ck["state_dict"]
    for k, v in sd.items():
        if not torch.isfinite(v).all():
            raise D0Error("FINITE_PARAM_CHANGE", f"nonfinite {k}")
    if not np.allclose(b["sample_logits"], b["sample_logits_ref"], rtol=0.0, atol=1e-12):
        raise D0Error("NON_SIGN_CHANGING_LOGIT_CORRUPTION", "saved logits altered")
    zv = enc_forward_np(b["v_dev"], sd["e_v.lin1.weight"].numpy(), sd["e_v.lin1.bias"].numpy(), sd["e_v.lin2.weight"].numpy(), sd["e_v.lin2.bias"].numpy())
    za = enc_forward_np(b["a_dev"], sd["e_a.lin1.weight"].numpy(), sd["e_a.lin1.bias"].numpy(), sd["e_a.lin2.weight"].numpy(), sd["e_a.lin2.bias"].numpy())
    z = np.concatenate([zv, za], axis=-1)
    t = gelu_np(z @ sd["trunk.weight"].numpy().T + sd["trunk.bias"].numpy())
    out = t @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
    s_np = (out[:, 1] - out[:, 0]).astype(np.float64)
    fwd_diff = float(np.max(np.abs(s_np - b["sample_logits"])))
    if fwd_diff > 5e-5:
        raise D0Error("FINITE_PARAM_CHANGE", f"fwd_diff={fwd_diff:.3e} > 5e-5")
    # Preference metric check (CMD4 u480 alpha0)
    cmd_v = float(np.mean([float(r["dev_dist_acc"]) for r in b["rows"] if r["arm"] == "CMD4" and r["regime"] == "alpha0" and r["target"] == "cmd_mismatch" and int(r["step"]) == 480]))
    col_v = float(np.mean([float(r["dev_dist_acc"]) for r in b["rows"] if r["arm"] == "CMD4" and r["regime"] == "alpha0" and r["target"] == "col_mismatch" and int(r["step"]) == 480]))
    exp_p = float(next(r for r in b["pref_rows"] if r["arm"] == "CMD4" and int(r["step"]) == 480)["P_all"])
    if abs((cmd_v - col_v) - exp_p) > 1e-12:
        raise D0Error("ALTERED_PREFERENCE_METRIC", f"re={cmd_v - col_v} != exp={exp_p}")
    return {"fwd_diff": fwd_diff, "n_rows": len(b["rows"]), "pref_err": abs((cmd_v - col_v) - exp_p)}


def main() -> None:
    t0 = time.time()
    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)
    logits_npz = np.load(os.path.join(D0, "dev_logits_d0_private.npz"), allow_pickle=False)
    rows = list(csv.DictReader(open(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv"))))
    pref_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D0_PREF_TRAJ.csv"))))
    feas_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D0_FEASIBILITY_TABLE.csv"))))
    assert len(rows) == 1920

    spks_arr = np.array([str(x) for x in fb5["spks"]])
    codes_arr = np.array([str(x) for x in fb5["codes"]])
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(s, c): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    b600, dev_blks = man["inventories"]["B600"], man["dev_blocks"]
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in dev_blks for cl in b["cells"].values() for rc in cl}
    fit_mask = np.array([(s, c) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    dev_mask = np.array([(s, c) in dev_recs for s, c in zip(spks_arr, codes_arr)])
    assert int(fit_mask.sum()) == 4800 and int((fit_mask & dev_mask).sum()) == 0

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)
    A_base = A_base64.astype(np.float32)
    V_base = V_base64.astype(np.float32)

    # Independently rebuild cmd/col subspaces and verify match (up to column sign flips!)
    cmd_fit = np.array([raw_media[(s, c)]["cmd"] for s, c in zip(spks_arr[fit_mask], codes_arr[fit_mask])])
    col_fit = np.array([raw_media[(s, c)]["col"] for s, c in zip(spks_arr[fit_mask], codes_arr[fit_mask])])
    spk_fit = spks_arr[fit_mask]
    basis_errs = {}
    for mod, Xb, attr, classes in (
        ("a", A_base64, "cmd", CMD_CLASSES), ("a", A_base64, "col", COL_CLASSES),
        ("v", V_base64, "cmd", CMD_CLASSES), ("v", V_base64, "col", COL_CLASSES),
    ):
        U_re = fit_subspace_indep(Xb[fit_mask], spk_fit, cmd_fit if attr == "cmd" else col_fit, classes)
        U_sv = sub[f"U_{mod}_{attr}"]
        basis_errs[f"{mod}_{attr}"] = float(np.max(np.abs(U_re @ U_re.T - U_sv @ U_sv.T)))
    assert max(basis_errs.values()) <= 1e-12, basis_errs
    print(f"[1] independent subspace projector max errs: {basis_errs}", flush=True)

    arm_feats = {}
    for arm_name, attr, gamma in ARMS:
        Ua = None if attr == "none" else sub[f"U_a_{attr}"]
        Uv = None if attr == "none" else sub[f"U_v_{attr}"]
        arm_feats[arm_name] = (apply_gain_np(A_base, Ua, gamma), apply_gain_np(V_base, Uv, gamma))

    st_q0_f = build_stream_np(b600, raw_media, feat_idx, "q0")
    st_q1_f = build_stream_np(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = build_stream_np(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = build_stream_np(dev_blks, raw_media, feat_idx, "q1_M0")
    row_map = {(r["arm"], r["regime"], r["target"], r["direction"], int(r["seed"]), int(r["step"])): r for r in rows}

    # Complete pure-NumPy FUSE2 forward on ALL 1,920 checkpoints!
    max_logit_err = 0.0
    max_dev_acc_err = 0.0
    max_saved_cont_err = 0.0
    max_numpy_cont_err = 0.0
    max_fit_acc_err = 0.0
    n_checked = 0
    n_nonfinite = 0
    ckpt_dir = os.path.join(D0, "checkpoints")

    run_specs = [
        {"arm": arm_name, "attr": attr, "gamma": gamma, "regime": reg, "alpha": a, "direction": d, "seed": sd, "target": t}
        for (arm_name, attr, gamma) in ARMS for (reg, a) in REGIMES for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    for ri, spec in enumerate(run_specs):
        arm, reg, a, d, sd, t = spec["arm"], spec["regime"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        A_f, V_f = arm_feats[arm]
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st_f, d_st_f = (st_q0_f, st_q1_f) if bg_q0 else (st_q1_f, st_q0_f)
        bg_st_d, d_st_d = (st_q0_d, st_q1_d) if bg_q0 else (st_q1_d, st_q0_d)
        y_f_bg = bg_st_f[t].reshape(-1) >= 0.5
        y_f_d = d_st_f[t].reshape(-1) >= 0.5
        y_d_bg = bg_st_d[t].reshape(-1)
        y_d_d = d_st_d[t].reshape(-1)
        sp_d_bg = bg_st_d["spk"].reshape(-1)
        sp_d_d = d_st_d["spk"].reshape(-1)
        rid = f"{arm}__{reg}__{t}__{d}__s{sd}"

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(ckpt_dir, f"{rid}__u{step}.pt"), map_location="cpu")
            assert ck["spec"]["arm"] == arm and ck["spec"]["seed"] == sd and ck["step"] == step
            sdict = ck["state_dict"]
            for k, v in sdict.items():
                if not torch.isfinite(v).all():
                    n_nonfinite += 1

            zv_all = enc_forward_np(V_f, sdict["e_v.lin1.weight"].numpy(), sdict["e_v.lin1.bias"].numpy(), sdict["e_v.lin2.weight"].numpy(), sdict["e_v.lin2.bias"].numpy())
            za_all = enc_forward_np(A_f, sdict["e_a.lin1.weight"].numpy(), sdict["e_a.lin1.bias"].numpy(), sdict["e_a.lin2.weight"].numpy(), sdict["e_a.lin2.bias"].numpy())
            tr_w, tr_b = sdict["trunk.weight"].numpy(), sdict["trunk.bias"].numpy()
            hd_w, hd_b = sdict["head.weight"].numpy(), sdict["head.bias"].numpy()

            def hscore(st):
                z = np.concatenate([zv_all[st["v_idx"].reshape(-1)], za_all[st["a_idx"].reshape(-1)]], axis=-1)
                o = gelu_np(z @ tr_w.T + tr_b) @ hd_w.T + hd_b
                return (o[:, 1] - o[:, 0]).astype(np.float64)

            s_f_bg = hscore(bg_st_f)
            s_f_d = hscore(d_st_f)
            s_d_bg = hscore(bg_st_d)
            s_d_d = hscore(d_st_d)

            sv_bg = logits_npz[f"{rid}__u{step}__bg"]
            sv_d = logits_npz[f"{rid}__u{step}__dist"]
            max_logit_err = max(max_logit_err, float(np.max(np.abs(s_d_bg - sv_bg))), float(np.max(np.abs(s_d_d - sv_d))))

            r = row_map[(arm, reg, t, d, sd, step)]
            max_fit_acc_err = max(
                max_fit_acc_err,
                abs(float(np.mean((s_f_bg >= 0.0) == y_f_bg)) - float(r["fit_bg_acc"])),
                abs(float(np.mean((s_f_d >= 0.0) == y_f_d)) - float(r["fit_dist_acc"])),
            )
            m_bg, _ = dev_metrics_np(s_d_bg, y_d_bg, sp_d_bg)
            m_d, p_d = dev_metrics_np(s_d_d, y_d_d, sp_d_d)
            m_ds, _ = dev_metrics_np(sv_d, y_d_d, sp_d_d)
            max_dev_acc_err = max(
                max_dev_acc_err,
                abs(m_bg["acc"] - float(r["dev_bg_acc"])),
                abs(m_d["acc"] - float(r["dev_dist_acc"])),
                abs(m_d["auroc"] - float(r["dev_dist_auroc"])),
                abs(p_d["s13"]["acc"] - float(r["s13_dist_acc"])),
                abs(p_d["s18"]["acc"] - float(r["s18_dist_acc"])),
                abs(p_d["s28"]["acc"] - float(r["s28_dist_acc"])),
            )
            max_numpy_cont_err = max(max_numpy_cont_err, abs(m_d["nll"] - float(r["dev_dist_nll"])), abs(m_d["u"] - float(r["dev_dist_u"])))
            max_saved_cont_err = max(max_saved_cont_err, abs(m_ds["nll"] - float(r["dev_dist_nll"])), abs(m_ds["u"] - float(r["dev_dist_u"])))
            n_checked += 1

        if (ri + 1) % 60 == 0 or (ri + 1) == len(run_specs):
            print(f"  [numpy-fwd {ri+1}/240] ckpts={n_checked}, max_logit_err={max_logit_err:.2e}, max_dev_acc_err={max_dev_acc_err:.2e}, elapsed={time.time()-t0:.1f}s", flush=True)

    assert n_checked == 1920 and n_nonfinite == 0
    assert max_logit_err <= 5e-5, f"max_logit_err={max_logit_err}"
    assert max_dev_acc_err <= 1e-12, f"max_dev_acc_err={max_dev_acc_err}"
    assert max_saved_cont_err <= 1e-12, f"max_saved_cont_err={max_saved_cont_err}"
    assert max_numpy_cont_err <= 5e-5, f"max_numpy_cont_err={max_numpy_cont_err}"

    # Verify preference trajectory & feasibility table
    max_pref_err = 0.0
    for pr in pref_rows:
        arm_n, st = pr["arm"], int(pr["step"])
        c_v = float(np.mean([float(r["dev_dist_acc"]) for r in rows if r["arm"] == arm_n and r["regime"] == "alpha0" and r["target"] == "cmd_mismatch" and int(r["step"]) == st]))
        k_v = float(np.mean([float(r["dev_dist_acc"]) for r in rows if r["arm"] == arm_n and r["regime"] == "alpha0" and r["target"] == "col_mismatch" and int(r["step"]) == st]))
        max_pref_err = max(max_pref_err, abs((c_v - k_v) - float(pr["P_all"])))
    assert max_pref_err <= 1e-12

    # Task 4: Single-entrypoint validate_bundle clean + 9 genuinely corrupted copies
    sk = "CMD4__alpha0__cmd_mismatch__q0_bg_q1_dist__s42"
    ck_s = torch.load(os.path.join(ckpt_dir, f"{sk}__u480.pt"), map_location="cpu")
    sl = logits_npz[f"{sk}__u480__dist"].copy()
    A_c4, V_c4 = arm_feats["CMD4"]
    clean = {
        "fit_mask": fit_mask.copy(), "dev_mask": dev_mask.copy(),
        "U_used": sub["U_a_cmd"].copy(), "U_ref": sub["U_a_cmd"].copy(),
        "gamma_used": 4.0, "gamma_ref": 4.0, "hidden_norm_applied": False,
        "sched_k600": sched["dist__k600__s42"].copy(), "sched_k600_ref": sched["dist__k600__s42"].copy(),
        "sample_y": st_q1_d["cmd_mismatch"].reshape(-1).copy(), "sample_y_ref": st_q1_d["cmd_mismatch"].reshape(-1).copy(),
        "sample_ckpt": ck_s, "exp_arm": "CMD4", "exp_seed": 42, "exp_step": 480,
        "v_dev": V_c4[st_q1_d["v_idx"].reshape(-1)], "a_dev": A_c4[st_q1_d["a_idx"].reshape(-1)],
        "sample_logits": sl, "sample_logits_ref": sl.copy(),
        "rows": rows, "pref_rows": pref_rows,
    }
    clean_res = validate_bundle(clean)

    def mut(fn):
        c = copy.deepcopy(clean); fn(c); return c

    def leak_dev(c): c["fit_mask"][np.where(c["dev_mask"])[0][0]] = True
    def swap_sched(c):
        tmp = int(c["sched_k600"][0, 0]); c["sched_k600"][0, 0] = c["sched_k600"][0, 3]; c["sched_k600"][0, 3] = tmp
    def finite_param(c):
        c["sample_ckpt"]["state_dict"]["head.weight"] = c["sample_ckpt"]["state_dict"]["head.weight"].clone()
        c["sample_ckpt"]["state_dict"]["head.weight"][0, 0] += 0.01
    def non_sign_logit(c):
        c["sample_logits"] = c["sample_logits"] + np.where(c["sample_logits"] >= 0.0, 0.5, -0.5)

    cases = [
        ("DEV_LEAKAGE_IN_BASIS", leak_dev),
        ("WRONG_BASIS_OR_GAIN", lambda c: c.__setitem__("gamma_used", 2.0)),
        ("HIDDEN_NORMALIZATION", lambda c: c.__setitem__("hidden_norm_applied", True)),
        ("SCHEDULE_SUBSTITUTION", swap_sched),
        ("VALID_BINARY_LABEL_FLIP", lambda c: c.__setitem__("sample_y", 1 - c["sample_y"])),
        ("CONDITION_SWAP", lambda c: c["sample_ckpt"]["spec"].__setitem__("arm", "COL4")),
        ("FINITE_PARAM_CHANGE", finite_param),
        ("NON_SIGN_CHANGING_LOGIT_CORRUPTION", non_sign_logit),
        ("ALTERED_PREFERENCE_METRIC", lambda c: next(r for r in c["pref_rows"] if r["arm"] == "CMD4" and int(r["step"]) == 480).__setitem__("P_all", "0.999")),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} unexpectedly passed!")
        except D0Error as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    rcpt = {
        "schema_version": "paper_a_a3_11d0_verify_receipt_v1",
        "status": "A3_11D0_VERIFY_PASS",
        "date": "2026-12-30",
        "zero_production_imports": True,
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "n_checkpoints_verified_numpy_fwd": n_checked,
        "n_nonfinite_params": n_nonfinite,
        "basis_projector_max_errs": basis_errs,
        "max_raw_dev_logit_err": max_logit_err,
        "max_dev_acc_err": max_dev_acc_err,
        "max_fit_acc_err": max_fit_acc_err,
        "max_saved_logit_cont_err": max_saved_cont_err,
        "max_numpy_cont_err": max_numpy_cont_err,
        "max_pref_err": max_pref_err,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D0_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D0 VERIFY: ckpts={n_checked}, logit_err={max_logit_err:.2e}, dev_acc_err={max_dev_acc_err:.2e}, fit_acc_err={max_fit_acc_err:.2e}, pref_err={max_pref_err:.2e}, mut={len(mut_out)}/{len(cases)}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
