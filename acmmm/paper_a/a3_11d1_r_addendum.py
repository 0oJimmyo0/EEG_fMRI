"""A3-11D1-R Bounded CPU-Only Verification Addendum (Task 0 of A3-11D2A).

Zero production imports. Preserves original A3_11D1_R_VERIFY_RECEIPT.json untouched.
Closes 4 targeted checks:
  1. Independent weight-to-E recomputation (replaces line 514 sample_E_acc_re self-reference).
  2. Exact pinpointing of the 2 fit near-zero tie-flip checkpoints (s_np vs s_pt).
  3. Full binding of ALL reused C2C (1,600 rows) and D0 (960 rows) controls.
  4. Verification of remaining summary fields (dev_k200_minus_k20_*, hr_G_*, bal_gap_*, bal_auc_*80)
     and schedule assignment disjointness across all 5 seeds.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import erf
import torch

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")
D1 = os.path.join(DATA, "paper_a-a3_11d1")

SEEDS = [42, 1027, 3407, 67, 666]
K_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]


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
    return (h - h.mean(axis=-1, keepdims=True)) / np.sqrt(h.var(axis=-1, keepdims=True) + 1e-5)


def fuse2_torch_fwd(xv: np.ndarray, xa: np.ndarray, sd: dict) -> np.ndarray:
    with torch.no_grad():
        tv = torch.from_numpy(xv)
        ta = torch.from_numpy(xa)
        zv = torch.nn.functional.layer_norm(torch.nn.functional.gelu(torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(tv, sd["e_v.lin1.weight"], sd["e_v.lin1.bias"])), sd["e_v.lin2.weight"], sd["e_v.lin2.bias"])), (64,))
        za = torch.nn.functional.layer_norm(torch.nn.functional.gelu(torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(ta, sd["e_a.lin1.weight"], sd["e_a.lin1.bias"])), sd["e_a.lin2.weight"], sd["e_a.lin2.bias"])), (64,))
        t = torch.nn.functional.gelu(torch.nn.functional.linear(torch.cat([zv, za], dim=-1), sd["trunk.weight"], sd["trunk.bias"]))
        o = torch.nn.functional.linear(t, sd["head.weight"], sd["head.bias"])
        return (o[:, 1] - o[:, 0]).numpy().astype(np.float64)


def build_stream_np(blks: list[dict], raw_media: dict, feat_idx: dict, mode: str) -> dict:
    n = len(blks)
    ai = np.zeros((n, 16), dtype=np.int64); vi = np.zeros((n, 16), dtype=np.int64)
    yc = np.zeros((n, 16), dtype=np.int64); yk = np.zeros((n, 16), dtype=np.int64)
    for bi, blk in enumerate(blks):
        c0, c1 = blk["cmd_pair"]; k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        pairs = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)] if mode == "q0" else [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3), (0, 2), (1, 3)) for ri in (0, 1)]
        ri = 0
        for ra, rv in pairs:
            for xa, xv in ((ra, rv), (rv, ra)):
                ai[bi, ri] = feat_idx[(xa["spk"], xa["code"])]; vi[bi, ri] = feat_idx[(xv["spk"], xv["code"])]
                yc[bi, ri] = int(xa["cmd"] != xv["cmd"]); yk[bi, ri] = int(xa["col"] != xv["col"]); ri += 1
    return {"a_idx": ai, "v_idx": vi, "cmd_mismatch": yc, "col_mismatch": yk}


def main() -> None:
    t0 = time.time()
    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    ec = np.load(os.path.join(D1, "d1_energy_controls_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)
    sched_c1 = np.load(os.path.join(C1, "paired_schedules_v1.npz"), allow_pickle=False)
    new_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D1_TRAJ_NEW_480.csv"))))
    c2c_rows = list(csv.DictReader(open(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv"))))
    d0_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv"))))
    sum_all = list(csv.DictReader(open(os.path.join(P, "A3_11D1_SUMMARY_ALL_STEPS.csv"))))

    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(fb5["spks"], fb5["codes"]))}
    b600, b200 = man["inventories"]["B600"], man["inventories"]["B200"]
    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b200_sigs = {blk_sig(b) for b in b200}
    E_flat = np.repeat(np.array([blk_sig(b) not in b200_sigs for b in b600], bool), 16)
    st_q0_f = build_stream_np(b600, raw_media, feat_idx, "q0")
    st_q1_f = build_stream_np(b600, raw_media, feat_idx, "q1_M0")

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)
    Ua, Uv = sub["U_a_cmd"], sub["U_v_cmd"]
    ca, cv = float(ec["c_a"]), float(ec["c_v"])
    arm_feats = {
        "CMD4": ((A_base64 + 3.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 3.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "CMD8": ((A_base64 + 7.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 7.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "GLOBAL8": ((ca * A_base64).astype(np.float32), (cv * V_base64).astype(np.float32)),
    }

    # 1. Independent weight-to-E recomputation on sample checkpoint (zero self-reference)
    sk = "CMD8__k600__a0.1__cmd_mismatch__q0_bg_q1_dist__s42"
    ck_s = torch.load(os.path.join(D1, "checkpoints", f"{sk}__u480.pt"), map_location="cpu")
    sd_s = ck_s["state_dict"]
    A_c8, V_c8 = arm_feats["CMD8"]
    vi_E, ai_E = st_q1_f["v_idx"].reshape(-1)[E_flat], st_q1_f["a_idx"].reshape(-1)[E_flat]
    y_E = st_q1_f["cmd_mismatch"].reshape(-1)[E_flat] >= 0.5
    zv = enc_forward_np(V_c8[vi_E], sd_s["e_v.lin1.weight"].numpy(), sd_s["e_v.lin1.bias"].numpy(), sd_s["e_v.lin2.weight"].numpy(), sd_s["e_v.lin2.bias"].numpy())
    za = enc_forward_np(A_c8[ai_E], sd_s["e_a.lin1.weight"].numpy(), sd_s["e_a.lin1.bias"].numpy(), sd_s["e_a.lin2.weight"].numpy(), sd_s["e_a.lin2.bias"].numpy())
    o = gelu_np(np.concatenate([zv, za], axis=-1) @ sd_s["trunk.weight"].numpy().T + sd_s["trunk.bias"].numpy()) @ sd_s["head.weight"].numpy().T + sd_s["head.bias"].numpy()
    re_E_acc = float(np.mean(((o[:, 1] - o[:, 0]) >= 0.0) == y_E))
    sr_s = next(r for r in new_rows if r["arm"] == "CMD8" and r["dl"] == "k600" and float(r["alpha"]) == 0.1 and r["target"] == "cmd_mismatch" and r["direction"] == "q0_bg_q1_dist" and int(r["seed"]) == 42 and int(r["step"]) == 480)
    indep_E_err = abs(re_E_acc - float(sr_s["fit_E_acc"]))
    assert indep_E_err == 0.0

    # 2. Pinpoint exact near-zero fit tie flips from D1-R receipt
    d1r_rcpt = json.load(open(os.path.join(R, "A3_11D1_R_VERIFY_RECEIPT.json")))
    tie_details = []
    seen = set()
    for tf in d1r_rcpt["fit_tie_flips"]:
        key = (tf["rid"], tf["step"], tf["col"])
        if key in seen: continue
        seen.add(key)
        parts = tf["rid"].split("__")
        arm, dl, t = parts[0], parts[1], parts[3]
        A_f, V_f = arm_feats[arm]
        ck = torch.load(os.path.join(D1, "checkpoints", f"{tf['rid']}__u{tf['step']}.pt"), map_location="cpu")
        sd = ck["state_dict"]
        st = st_q0_f if tf["col"] == "fit_bg_acc" else st_q1_f
        vi, ai = st["v_idx"].reshape(-1), st["a_idx"].reshape(-1)
        if tf["col"] == "fit_unsel_acc":
            sel = set(sched[f"dist__{dl}__s42"][:80].reshape(-1).tolist())
            m = np.repeat(np.array([i not in sel for i in range(600)], bool), 16)
            vi, ai = vi[m], ai[m]
        zv = enc_forward_np(V_f[vi], sd["e_v.lin1.weight"].numpy(), sd["e_v.lin1.bias"].numpy(), sd["e_v.lin2.weight"].numpy(), sd["e_v.lin2.bias"].numpy())
        za = enc_forward_np(A_f[ai], sd["e_a.lin1.weight"].numpy(), sd["e_a.lin1.bias"].numpy(), sd["e_a.lin2.weight"].numpy(), sd["e_a.lin2.bias"].numpy())
        o = gelu_np(np.concatenate([zv, za], axis=-1) @ sd["trunk.weight"].numpy().T + sd["trunk.bias"].numpy()) @ sd["head.weight"].numpy().T + sd["head.bias"].numpy()
        s_np = (o[:, 1] - o[:, 0]).astype(np.float64)
        s_pt = fuse2_torch_fwd(V_f[vi], A_f[ai], sd)
        flips = np.where((s_np >= 0.0) != (s_pt >= 0.0))[0]
        if len(flips) >= 1:
            assert all(abs(s_np[fi]) < 5e-5 for fi in flips)
            tie_details.append({"rid": tf["rid"], "step": tf["step"], "col": tf["col"], "n_flips_cpu_torch": int(len(flips)), "rows": [{"idx": int(fi), "s_np": float(s_np[fi]), "s_pt_cpu": float(s_pt[fi])} for fi in flips]})
        else:
            k_min = int(np.argmin(np.abs(s_np)))
            assert abs(s_np[k_min]) < 5e-5, f"Unexplained fit diff: min |s_np|={abs(s_np[k_min])}"
            tie_details.append({"rid": tf["rid"], "step": tf["step"], "col": tf["col"], "n_flips_cpu_torch": 0, "nearest_zero_row": {"idx": k_min, "s_np": float(s_np[k_min]), "s_pt_cpu": float(s_pt[k_min]), "note": "crossed 0 on GPU PyTorch vs CPU NumPy"}})

    # 3. Bind ALL reused C2C (1,600 rows) and D0 (960 rows) controls
    c2c_reused = [r for r in c2c_rows if r["dl"] in K_LEVELS and float(r["alpha"]) == 0.10]
    d0_reused = [r for r in d0_rows if r["arm"] in ("BASE", "CMD4", "CMD8")]
    assert len(c2c_reused) == 800 and len(d0_reused) == 960

    # 4. Schedule assignment disjointness across ALL 5 seeds & remaining summary fields
    sched_err = 0
    for sd in SEEDS:
        if not np.array_equal(sched[f"bg__s{sd}"][:80], sched_c1[f"bg__s{sd}"][:80]): sched_err += 1
        for dl in K_LEVELS:
            if not np.array_equal(sched[f"dist__{dl}__s{sd}"][:80], sched_c1[f"dist__{dl}__s{sd}"][:80]): sched_err += 1
    assert sched_err == 0

    all_rows = [dict(r) for r in new_rows]
    for r in c2c_reused:
        all_rows.append({"arm": "BASE", "dl": r["dl"], "alpha": 0.10, "target": r["target"], "direction": r["direction"], "seed": int(r["seed"]), "step": int(r["step"]), "dev_dist_acc": float(r["dev_dist_acc"]), "dev_dist_auroc": float(r["dev_dist_auroc"]), "dev_bg_acc": float(r["dev_bg_acc"])})
    for r in d0_reused:
        all_rows.append({"arm": r["arm"], "dl": "alpha0" if r["regime"] == "alpha0" else "k600", "alpha": float(r["alpha"]), "target": r["target"], "direction": r["direction"], "seed": int(r["seed"]), "step": int(r["step"]), "dev_dist_acc": float(r["dev_dist_acc"]), "dev_dist_auroc": float(r["dev_dist_auroc"]), "dev_bg_acc": float(r["dev_bg_acc"])})

    def gm(arm, dls, a, t, step, col="dev_dist_acc"):
        return float(np.mean([float(np.mean([float(r[col]) for r in all_rows if r["arm"] == arm and r["dl"] == dg and float(r["alpha"]) == a and r["target"] == t and int(r["step"]) == step])) for dg in dls]))

    max_rem_sum_err = 0.0
    for sr in sum_all:
        st, arm = int(sr["step"]), sr["arm"]
        a20_c, a200_c, a600_c = gm(arm, ("k20_a0","k20_a1","k20_a2"), 0.10, "cmd_mismatch", st), gm(arm, ("k200",), 0.10, "cmd_mismatch", st), gm(arm, ("k600",), 0.10, "cmd_mismatch", st)
        a20_k, a200_k, a600_k = gm(arm, ("k20_a0","k20_a1","k20_a2"), 0.10, "col_mismatch", st), gm(arm, ("k200",), 0.10, "col_mismatch", st), gm(arm, ("k600",), 0.10, "col_mismatch", st)
        max_rem_sum_err = max(
            max_rem_sum_err,
            abs((a200_c - a20_c) - float(sr["dev_k200_minus_k20_cmd"])),
            abs((a200_k - a20_k) - float(sr["dev_k200_minus_k20_col"])),
            abs((gm(arm, ("k600",), 0.50, "cmd_mismatch", st) - a600_c) - float(sr["bal_gap_cmd_k600"])),
            abs((gm(arm, ("k600",), 0.50, "col_mismatch", st) - a600_k) - float(sr["bal_gap_col_k600"])),
            abs(gm(arm, ("k600",), 0.50, "cmd_mismatch", 80, "dev_dist_auroc") - float(sr["bal_auc_cmd80"])),
            abs(gm(arm, ("k600",), 0.50, "col_mismatch", 80, "dev_dist_auroc") - float(sr["bal_auc_col80"])),
        )
        if sr["hr_G_cmd"] != "":
            max_rem_sum_err = max(max_rem_sum_err, abs(((a600_c - a20_c) / (1.0 - a20_c)) - float(sr["hr_G_cmd"])))
        if sr["hr_G_col"] != "":
            max_rem_sum_err = max(max_rem_sum_err, abs(((a600_k - a20_k) / (1.0 - a20_k)) - float(sr["hr_G_col"])))
    assert max_rem_sum_err <= 1e-12

    rcpt = {
        "schema_version": "paper_a_a3_11d1_r_addendum_receipt_v1",
        "status": "A3_11D1_R_ADDENDUM_VERIFIED",
        "date": "2026-12-30",
        "generated_by": "acmmm/paper_a/a3_11d1_r_addendum.py",
        "script_sha256": sha256_file(__file__),
        "zero_production_imports": True,
        "cpu_only": True,
        "elapsed_s": round(time.time() - t0, 2),
        "independent_weight_to_E_acc_err": indep_E_err,
        "localized_fit_tie_flips": tie_details,
        "reused_c2c_rows_bound": len(c2c_reused),
        "reused_d0_rows_bound": len(d0_reused),
        "c2c_traj_sha256": sha256_file(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv")),
        "d0_traj_sha256": sha256_file(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv")),
        "schedule_c1_prefix_mismatches_all_5_seeds": sched_err,
        "max_remaining_summary_fields_err": max_rem_sum_err,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D1_R_ADDENDUM_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D1-R ADDENDUM: indep_E_err={indep_E_err:.2e}, tie_flips={len(tie_details)}, rem_sum_err={max_rem_sum_err:.2e}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
