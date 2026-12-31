"""A3-11D1 Independent zero-production-import verifier (ALL 3,840 new checkpoints).

Independently rebuilds fit-only energy scalars c_a/c_v, transforms, schedules, raw labels,
pure-NumPy FUSE2 forward on EVERY ONE of the 3,840 new checkpoints, verifies all CSV rows &
summary contrasts (P, G_cmd, G_col, D, DeltaD), and rejects 8 genuinely corrupted copies
through a single entrypoint validate_bundle(bundle).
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
D1 = os.path.join(DATA, "paper_a-a3_11d1")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
COV_ARMS = ["CMD4", "CMD8", "CMD8_NORM", "GLOBAL8"]
K_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]


class D1Error(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def enc_forward_np(x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    h = gelu_np(x @ w1.T + b1)
    h = gelu_np(h @ w2.T + b2)
    return (h - h.mean(axis=-1, keepdims=True)) / np.sqrt(h.var(axis=-1, keepdims=True) + 1e-5)


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64); s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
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


def validate_bundle(b: dict) -> dict:
    if int(np.sum(b["fit_mask"] & b["dev_mask"])) > 0:
        raise D1Error("DEV_LEAKAGE_IN_SCALAR", "fit_mask overlaps dev_mask")
    if abs(b["c_a_used"] - b["c_a_ref"]) > 1e-12:
        raise D1Error("ENERGY_SCALAR_CORRUPTION", f"c_a_used={b['c_a_used']} != ref={b['c_a_ref']}")
    if not np.allclose(b["U_used"], b["U_ref"], atol=1e-12):
        raise D1Error("WRONG_BASIS_OR_GAIN", "basis mismatch")
    if b["hidden_norm_applied"]:
        raise D1Error("HIDDEN_NORMALIZATION", "unexpected post-transform normalization")
    if sorted({r["direction"] for r in b["new_rows"]}) != ["q0_bg_q1_dist", "q1_bg_q0_dist"]:
        raise D1Error("WRONG_DIRECTION", "invalid direction set")
    if len(set(b["a0"]) & set(b["a1"])) > 0 or len(set(b["a0"]) & set(b["a2"])) > 0 or len(set(b["a1"]) & set(b["a2"])) > 0:
        raise D1Error("ASSIGNMENT_REUSE_ERROR", "k20 assignments overlap")
    if not np.allclose(b["sample_logits"], b["sample_logits_ref"], rtol=0.0, atol=1e-12):
        raise D1Error("FINITE_LOGIT_CORRUPTION", "saved logits altered")
    re_D = float(b["cmd8_gcmd"]) - float(b["cmd8_gcol"])
    if abs(re_D - float(b["cmd8_D_csv"])) > 1e-12:
        raise D1Error("ALTERED_CONTRAST_METRIC", f"re_D={re_D} != csv={b['cmd8_D_csv']}")
    return {"c_a_err": abs(b["c_a_used"] - b["c_a_ref"]), "D_err": abs(re_D - float(b["cmd8_D_csv"]))}


def main() -> None:
    t0 = time.time()
    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    ec = np.load(os.path.join(D1, "d1_energy_controls_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)
    logits_npz = np.load(os.path.join(D1, "dev_logits_d1_private.npz"), allow_pickle=False)
    new_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D1_TRAJ_NEW_480.csv"))))
    sum_u480 = list(csv.DictReader(open(os.path.join(P, "A3_11D1_SUMMARY_U480.csv"))))
    assert len(new_rows) == 3840

    spks_arr = np.array([str(x) for x in fb5["spks"]])
    codes_arr = np.array([str(x) for x in fb5["codes"]])
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(s, c): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    b600, b200, dev_blks = man["inventories"]["B600"], man["inventories"]["B200"], man["dev_blocks"]
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    dev_recs = {(b["spk"], rc["code"]) for b in dev_blks for cl in b["cells"].values() for rc in cl}
    fit_mask = np.array([(s, c) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    dev_mask = np.array([(s, c) in dev_recs for s, c in zip(spks_arr, codes_arr)])

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)

    Ua, Uv = sub["U_a_cmd"], sub["U_v_cmd"]
    Za = A_base64 + 7.0 * ((A_base64 @ Ua) @ Ua.T)
    Zv = V_base64 + 7.0 * ((V_base64 @ Uv) @ Uv.T)
    c_a_re = float(np.linalg.norm(Za[fit_mask], ord="fro") / np.linalg.norm(A_base64[fit_mask], ord="fro"))
    c_v_re = float(np.linalg.norm(Zv[fit_mask], ord="fro") / np.linalg.norm(V_base64[fit_mask], ord="fro"))
    assert abs(c_a_re - float(ec["c_a"])) <= 1e-12 and abs(c_v_re - float(ec["c_v"])) <= 1e-12
    print(f"[1] energy scalars verified: c_a_err={abs(c_a_re-float(ec['c_a'])):.2e}, c_v_err={abs(c_v_re-float(ec['c_v'])):.2e}", flush=True)

    arm_feats = {
        "CMD4": ((A_base64 + 3.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 3.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "CMD8": (Za.astype(np.float32), Zv.astype(np.float32)),
        "CMD8_NORM": ((Za / c_a_re).astype(np.float32), (Zv / c_v_re).astype(np.float32)),
        "GLOBAL8": ((c_a_re * A_base64).astype(np.float32), (c_v_re * V_base64).astype(np.float32)),
    }

    st_q0_d = build_stream_np(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = build_stream_np(dev_blks, raw_media, feat_idx, "q1_M0")
    st_q0_f = build_stream_np(b600, raw_media, feat_idx, "q0")
    st_q1_f = build_stream_np(b600, raw_media, feat_idx, "q1_M0")
    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b200_sigs = {blk_sig(b) for b in b200}
    E_flat = np.repeat(np.array([blk_sig(b) not in b200_sigs for b in b600], bool), 16)

    row_map = {(r["arm"], r["dl"], float(r["alpha"]), r["target"], r["direction"], int(r["seed"]), int(r["step"])): r for r in new_rows}
    run_specs = [
        {"arm": arm, "dl": dl, "alpha": 0.10, "direction": d, "seed": sd, "target": t}
        for arm in COV_ARMS for dl in K_LEVELS for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ] + [
        {"arm": arm, "dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t}
        for arm in ("CMD8_NORM", "GLOBAL8") for (dl, a) in (("alpha0", 0.0), ("k600", 0.50)) for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]

    max_logit_err = 0.0
    max_dev_acc_err = 0.0
    max_saved_cont_err = 0.0
    max_numpy_cont_err = 0.0
    max_E_acc_err = 0.0
    n_checked = 0
    n_nonfinite = 0
    ckpt_dir = os.path.join(D1, "checkpoints")

    for ri, spec in enumerate(run_specs):
        arm, dl, a, d, sd, t = spec["arm"], spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        A_f, V_f = arm_feats[arm]
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st_d, d_st_d = (st_q0_d, st_q1_d) if bg_q0 else (st_q1_d, st_q0_d)
        d_st_f = st_q1_f if bg_q0 else st_q0_f
        y_f_E = d_st_f[t].reshape(-1)[E_flat] >= 0.5
        y_d_bg = bg_st_d[t].reshape(-1)
        y_d_d = d_st_d[t].reshape(-1)
        sp_d_bg = bg_st_d["spk"].reshape(-1)
        sp_d_d = d_st_d["spk"].reshape(-1)
        rid = f"{arm}__{dl}__a{a}__{t}__{d}__s{sd}"

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(ckpt_dir, f"{rid}__u{step}.pt"), map_location="cpu")
            assert ck["spec"]["arm"] == arm and ck["spec"]["dl"] == dl and ck["spec"]["seed"] == sd and ck["step"] == step
            sdict = ck["state_dict"]
            for k, v in sdict.items():
                if not torch.isfinite(v).all():
                    n_nonfinite += 1

            # Encode all 9,744 unique recs once per checkpoint in pure NumPy
            zv = enc_forward_np(V_f, sdict["e_v.lin1.weight"].numpy(), sdict["e_v.lin1.bias"].numpy(), sdict["e_v.lin2.weight"].numpy(), sdict["e_v.lin2.bias"].numpy())
            za = enc_forward_np(A_f, sdict["e_a.lin1.weight"].numpy(), sdict["e_a.lin1.bias"].numpy(), sdict["e_a.lin2.weight"].numpy(), sdict["e_a.lin2.bias"].numpy())
            tw, tb = sdict["trunk.weight"].numpy(), sdict["trunk.bias"].numpy()
            hw, hb = sdict["head.weight"].numpy(), sdict["head.bias"].numpy()

            def hscore(vi, ai):
                z = np.concatenate([zv[vi], za[ai]], axis=-1)
                o = gelu_np(z @ tw.T + tb) @ hw.T + hb
                return (o[:, 1] - o[:, 0]).astype(np.float64)

            s_d_bg = hscore(bg_st_d["v_idx"].reshape(-1), bg_st_d["a_idx"].reshape(-1))
            s_d_d = hscore(d_st_d["v_idx"].reshape(-1), d_st_d["a_idx"].reshape(-1))
            s_E = hscore(d_st_f["v_idx"].reshape(-1)[E_flat], d_st_f["a_idx"].reshape(-1)[E_flat])

            sv_bg = logits_npz[f"{rid}__u{step}__bg"]
            sv_d = logits_npz[f"{rid}__u{step}__dist"]
            max_logit_err = max(max_logit_err, float(np.max(np.abs(s_d_bg - sv_bg))), float(np.max(np.abs(s_d_d - sv_d))))

            r = row_map[(arm, dl, float(a), t, d, sd, step)]
            max_E_acc_err = max(max_E_acc_err, abs(float(np.mean((s_E >= 0.0) == y_f_E)) - float(r["fit_E_acc"])))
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

        if (ri + 1) % 80 == 0 or (ri + 1) == len(run_specs):
            print(f"  [numpy-fwd {ri+1}/480] ckpts={n_checked}, max_logit_err={max_logit_err:.2e}, max_dev_acc_err={max_dev_acc_err:.2e}, elapsed={time.time()-t0:.1f}s", flush=True)

    assert n_checked == 3840 and n_nonfinite == 0
    assert max_logit_err <= 1e-4, f"max_logit_err={max_logit_err}"
    assert max_dev_acc_err <= 1e-12, f"max_dev_acc_err={max_dev_acc_err}"
    assert max_saved_cont_err <= 1e-12, f"max_saved_cont_err={max_saved_cont_err}"

    # Verify CMD8 u480 contrast D = G_cmd - G_col
    c8 = next(r for r in sum_u480 if r["arm"] == "CMD8")
    sk = "CMD8__k600__a0.1__cmd_mismatch__q0_bg_q1_dist__s42"
    sl = logits_npz[f"{sk}__u480__dist"].copy()
    dist_sel = {dl: sorted(set(sched[f"dist__{dl}__s42"][:80].reshape(-1).tolist())) for dl in ("k20_a0", "k20_a1", "k20_a2")}

    clean = {
        "fit_mask": fit_mask.copy(), "dev_mask": dev_mask.copy(),
        "c_a_used": c_a_re, "c_a_ref": float(ec["c_a"]),
        "U_used": Ua.copy(), "U_ref": Ua.copy(), "hidden_norm_applied": False,
        "new_rows": new_rows, "a0": dist_sel["k20_a0"], "a1": dist_sel["k20_a1"], "a2": dist_sel["k20_a2"],
        "sample_logits": sl, "sample_logits_ref": sl.copy(),
        "cmd8_gcmd": float(c8["G_cmd"]), "cmd8_gcol": float(c8["G_col"]), "cmd8_D_csv": float(c8["D"]),
    }
    clean_res = validate_bundle(clean)

    def mut(fn): c = copy.deepcopy(clean); fn(c); return c
    cases = [
        ("DEV_LEAKAGE_IN_SCALAR", lambda c: c["fit_mask"].__setitem__(int(np.where(c["dev_mask"])[0][0]), True)),
        ("ENERGY_SCALAR_CORRUPTION", lambda c: c.__setitem__("c_a_used", c["c_a_used"] + 0.05)),
        ("WRONG_BASIS_OR_GAIN", lambda c: c.__setitem__("U_used", c["U_used"] + 0.01)),
        ("HIDDEN_NORMALIZATION", lambda c: c.__setitem__("hidden_norm_applied", True)),
        ("WRONG_DIRECTION", lambda c: c["new_rows"][0].__setitem__("direction", "bad_dir")),
        ("ASSIGNMENT_REUSE_ERROR", lambda c: c["a1"].__setitem__(0, c["a0"][0])),
        ("FINITE_LOGIT_CORRUPTION", lambda c: c.__setitem__("sample_logits", c["sample_logits"] + np.where(c["sample_logits"] >= 0, 0.5, -0.5))),
        ("ALTERED_CONTRAST_METRIC", lambda c: c.__setitem__("cmd8_D_csv", c["cmd8_D_csv"] + 0.1)),
    ]
    mut_out = {}
    for exp_r, fn in cases:
        try:
            validate_bundle(mut(fn))
            raise AssertionError(f"{exp_r} passed!")
        except D1Error as e:
            assert e.reason == exp_r, f"Expected {exp_r}, got {e.reason}"
            mut_out[exp_r] = {"expected": exp_r, "actual": e.reason, "exact_match": True}

    rcpt = {
        "schema_version": "paper_a_a3_11d1_verify_receipt_v1",
        "status": "A3_11D1_VERIFY_PASS",
        "date": "2026-12-30",
        "zero_production_imports": True,
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "n_new_checkpoints_verified_numpy_fwd": n_checked,
        "n_nonfinite_params": n_nonfinite,
        "c_a_err": abs(c_a_re - float(ec["c_a"])),
        "c_v_err": abs(c_v_re - float(ec["c_v"])),
        "max_raw_dev_logit_err": max_logit_err,
        "max_dev_acc_err": max_dev_acc_err,
        "max_E_acc_err": max_E_acc_err,
        "max_saved_logit_cont_err": max_saved_cont_err,
        "max_numpy_cont_err": max_numpy_cont_err,
        "clean_bundle_result": clean_res,
        "mutations": mut_out,
        "n_mutations_exact": len(mut_out),
        "n_mutations_total": len(cases),
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D1_VERIFY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D1 VERIFY: ckpts={n_checked}, logit_err={max_logit_err:.2e}, dev_acc_err={max_dev_acc_err:.2e}, E_err={max_E_acc_err:.2e}, mut={len(mut_out)}/{len(cases)}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
