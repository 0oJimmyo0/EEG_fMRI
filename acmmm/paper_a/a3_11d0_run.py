"""A3-11D0 Phase 1 & Phase 2 — 6 arms x 2 regimes x 2 targets x 2 directions x 5 seeds = 240 runs.

1,920 checkpoints saved privately. Strict Phase 1 -> Phase 2 separation:
verifies BASE parity against C2C BEFORE any intervention dev scoring.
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
import torch
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b1_train as b1t
import a3_11b2_train_and_diagnose as b2t
import a3_11c2b_run as c2br

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")
CKPT_D0 = os.path.join(D0, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
REGIMES = [("alpha0", 0.0), ("k600_a0.5", 0.50)]
ARMS = [
    ("BASE", "none", 1.0),
    ("CMD2", "cmd", 2.0),
    ("CMD4", "cmd", 4.0),
    ("CMD8", "cmd", 8.0),
    ("COL4", "col", 4.0),
    ("RAND4", "rand", 4.0),
]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
N_UPDATES = 480


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def apply_gain_np(X: np.ndarray, U: np.ndarray | None, gamma: float) -> np.ndarray:
    if gamma == 1.0 or U is None:
        return np.asarray(X, dtype=np.float32)
    Xd = np.asarray(X, dtype=np.float64)
    return (Xd + (gamma - 1.0) * ((Xd @ U) @ U.T)).astype(np.float32)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_D0, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)
    c2c_rows = list(csv.DictReader(open(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv"))))
    c2c_map = {(r["dl"], float(r["alpha"]), r["target"], r["direction"], int(r["seed"]), int(r["step"])): r for r in c2c_rows}

    feat_sha = sha256_file(os.path.join(B5A, "features", "b5a_all_features_private.npz"))
    pre_sha = sha256_file(os.path.join(C2C, "b600_preprocessing_private.npz"))
    sub_sha = sha256_file(os.path.join(D0, "d0_subspaces_private.npz"))
    sched_sha = sha256_file(os.path.join(C2C, "schedules_c2c_480_v1.npz"))

    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(fb5["spks"], fb5["codes"]))}
    b600, dev_blks = man["inventories"]["B600"], man["dev_blocks"]
    st_q0_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q0")
    st_q1_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q1_M0")
    all600 = np.arange(600, dtype=np.int64)
    all18 = np.arange(18, dtype=np.int64)

    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)
    A_base = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float32)
    V_base = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float32)

    arm_tensors = {}
    for arm_name, attr, gamma in ARMS:
        Ua = None if attr == "none" else sub[f"U_a_{attr}"]
        Uv = None if attr == "none" else sub[f"U_v_{attr}"]
        arm_tensors[arm_name] = (
            torch.from_numpy(apply_gain_np(A_base, Ua, gamma)).to(device),
            torch.from_numpy(apply_gain_np(V_base, Uv, gamma)).to(device),
        )

    rec_set = set(RECORD_STEPS)
    run_specs = [
        {"arm": arm_name, "attr": attr, "gamma": gamma, "regime": reg, "alpha": a, "direction": d, "seed": sd, "target": t}
        for (arm_name, attr, gamma) in ARMS
        for (reg, a) in REGIMES
        for d in DIRECTIONS
        for sd in SEEDS
        for t in TARGETS
    ]
    assert len(run_specs) == 240

    # -------- PHASE 1: Fit-only training & BASE parity check (ZERO dev scoring!) --------
    n_ckpts = 0
    n_nonfinite = 0
    max_base_c2c_param_diff = 0.0
    max_base_c2c_fit_acc_diff = 0.0

    for ri, spec in enumerate(run_specs):
        arm, reg, a, d, sd, t = spec["arm"], spec["regime"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        A_t, V_t = arm_tensors[arm]
        is_a0 = (a == 0.0)
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st, d_st = (st_q0_f, st_q1_f) if bg_q0 else (st_q1_f, st_q0_f)
        bg_b = sched[f"bg__s{sd}"]
        d_b = None if is_a0 else sched[f"dist__k600__s{sd}"]
        rid = f"{arm}__{reg}__{t}__{d}__s{sd}"

        b1t.set_seed(sd)
        model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))

        for u in range(N_UPDATES):
            model.train()
            b_bg = bg_b[u]
            ai_bg = torch.from_numpy(bg_st["a_idx"][b_bg].reshape(-1)).to(device)
            vi_bg = torch.from_numpy(bg_st["v_idx"][b_bg].reshape(-1)).to(device)
            y_bg = torch.from_numpy(bg_st[t][b_bg].reshape(-1)).to(device)
            opt.zero_grad(set_to_none=True)
            if is_a0:
                loss = F.cross_entropy(model(V_t[vi_bg], A_t[ai_bg]), y_bg)
            else:
                b_d = d_b[u]
                ai_d = torch.from_numpy(d_st["a_idx"][b_d].reshape(-1)).to(device)
                vi_d = torch.from_numpy(d_st["v_idx"][b_d].reshape(-1)).to(device)
                y_d = torch.from_numpy(d_st[t][b_d].reshape(-1)).to(device)
                loss = (1.0 - a) * F.cross_entropy(model(V_t[vi_bg], A_t[ai_bg]), y_bg) + a * F.cross_entropy(model(V_t[vi_d], A_t[ai_d]), y_d)
            if not torch.isfinite(loss):
                n_nonfinite += 1
            loss.backward()
            opt.step()

            step = u + 1
            if step not in rec_set:
                continue
            model.eval()
            if arm == "BASE":
                c2c_dl = "alpha0_ctrl" if is_a0 else "k600"
                ck_ref = torch.load(os.path.join(C2C, "checkpoints", f"{c2c_dl}__a{a}__{t}__{d}__s{sd}__u{step}.pt"), map_location="cpu")
                for kp, vp in model.state_dict().items():
                    max_base_c2c_param_diff = max(max_base_c2c_param_diff, float(torch.max(torch.abs(vp.detach().cpu() - ck_ref["state_dict"][kp]))))
                with torch.no_grad():
                    vi_b = torch.from_numpy(bg_st["v_idx"][all600].reshape(-1)).to(device)
                    ai_b = torch.from_numpy(bg_st["a_idx"][all600].reshape(-1)).to(device)
                    lg_b = model(V_t[vi_b], A_t[ai_b])
                    acc_b = float(((lg_b[:, 1] >= lg_b[:, 0]).cpu().numpy() == (bg_st[t][all600].reshape(-1) >= 0.5)).mean())
                    vi_c = torch.from_numpy(d_st["v_idx"][all600].reshape(-1)).to(device)
                    ai_c = torch.from_numpy(d_st["a_idx"][all600].reshape(-1)).to(device)
                    lg_c = model(V_t[vi_c], A_t[ai_c])
                    acc_c = float(((lg_c[:, 1] >= lg_c[:, 0]).cpu().numpy() == (d_st[t][all600].reshape(-1) >= 0.5)).mean())
                c2c_r = c2c_map[(c2c_dl, a, t, d, sd, step)]
                max_base_c2c_fit_acc_diff = max(max_base_c2c_fit_acc_diff, abs(acc_b - float(c2c_r["fit_bg_acc"])), abs(acc_c - float(c2c_r["fit_common_b600_acc"])))

            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "spec": spec,
                "step": step,
                "feat_sha256": feat_sha,
                "pre_sha256": pre_sha,
                "sub_sha256": sub_sha,
                "sched_sha256": sched_sha,
            }, os.path.join(CKPT_D0, f"{rid}__u{step}.pt"))
            n_ckpts += 1

        if (ri + 1) % 60 == 0 or (ri + 1) == len(run_specs):
            print(f"  [train {ri+1}/240] {rid} (ckpts={n_ckpts}, base_pdiff={max_base_c2c_param_diff:.2e}, elapsed={time.time()-t0:.1f}s)", flush=True)

    assert n_ckpts == 1920 and n_nonfinite == 0
    assert max_base_c2c_param_diff <= 1e-5, f"BASE C2C param parity failed: {max_base_c2c_param_diff}"
    assert max_base_c2c_fit_acc_diff == 0.0, f"BASE C2C fit acc parity failed: {max_base_c2c_fit_acc_diff}"
    t_train = time.time() - t0
    print(f"PHASE 1 COMPLETE: 1920 ckpts, base_pdiff={max_base_c2c_param_diff:.2e}, base_acc_diff={max_base_c2c_fit_acc_diff:.2e}, elapsed={t_train:.1f}s", flush=True)

    # -------- PHASE 2: Separate dev & fit scoring --------
    t1 = time.time()
    model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
    rows = []
    dev_logits = {}

    for ri, spec in enumerate(run_specs):
        arm, reg, a, d, sd, t = spec["arm"], spec["regime"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        other = "col_mismatch" if t == "cmd_mismatch" else "cmd_mismatch"
        A_t, V_t = arm_tensors[arm]
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st_f, d_st_f = (st_q0_f, st_q1_f) if bg_q0 else (st_q1_f, st_q0_f)
        bg_st_d, d_st_d = (st_q0_d, st_q1_d) if bg_q0 else (st_q1_d, st_q0_d)
        rid = f"{arm}__{reg}__{t}__{d}__s{sd}"

        def fwd(st, idxs):
            vi = torch.from_numpy(st["v_idx"][idxs].reshape(-1)).to(device)
            ai = torch.from_numpy(st["a_idx"][idxs].reshape(-1)).to(device)
            with torch.no_grad():
                lg = model(V_t[vi], A_t[ai])
                return (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(CKPT_D0, f"{rid}__u{step}.pt"), map_location="cpu")
            model.load_state_dict(ck["state_dict"])
            model.eval()
            s_f_bg = fwd(bg_st_f, all600)
            s_f_d = fwd(d_st_f, all600)
            s_d_bg = fwd(bg_st_d, all18)
            s_d_d = fwd(d_st_d, all18)

            f_bg_acc = float(np.mean((s_f_bg >= 0.0) == (bg_st_f[t][all600].reshape(-1) >= 0.5)))
            f_d_acc = float(np.mean((s_f_d >= 0.0) == (d_st_f[t][all600].reshape(-1) >= 0.5)))

            y_d_bg = bg_st_d[t][all18].reshape(-1)
            y_d_d = d_st_d[t][all18].reshape(-1)
            oy_d_bg = bg_st_d[other][all18].reshape(-1)
            oy_d_d = d_st_d[other][all18].reshape(-1)
            comp_bg = oy_d_bg if bg_q0 else (1 - oy_d_bg)
            comp_d = oy_d_d if bg_q0 else (1 - oy_d_d)
            sp_d_bg = bg_st_d["spk"][all18].reshape(-1)
            sp_d_d = d_st_d["spk"][all18].reshape(-1)

            m_bg, p_bg = c2br.dev_metrics(s_d_bg, y_d_bg, comp_bg, sp_d_bg)
            m_d, p_d = c2br.dev_metrics(s_d_d, y_d_d, comp_d, sp_d_d)
            m_full, _ = c2br.dev_metrics(
                np.concatenate([s_d_bg, s_d_d]),
                np.concatenate([y_d_bg, y_d_d]),
                np.concatenate([comp_bg, comp_d]),
                np.concatenate([sp_d_bg, sp_d_d]),
            )
            dev_logits[f"{rid}__u{step}__bg"] = s_d_bg
            dev_logits[f"{rid}__u{step}__dist"] = s_d_d

            rows.append({
                "arm": arm, "regime": reg, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "fit_bg_acc": f_bg_acc, "fit_dist_acc": f_d_acc,
                "dev_bg_acc": m_bg["acc"], "dev_bg_auroc": m_bg["auroc"], "dev_bg_nll": m_bg["nll"], "dev_bg_u": m_bg["u"],
                "dev_dist_acc": m_d["acc"], "dev_dist_auroc": m_d["auroc"], "dev_dist_nll": m_d["nll"], "dev_dist_u": m_d["u"],
                "dev_full_acc": m_full["acc"], "dev_full_auroc": m_full["auroc"], "dev_full_nll": m_full["nll"], "dev_full_u": m_full["u"],
                "s13_dist_acc": p_d["s13"]["acc"], "s18_dist_acc": p_d["s18"]["acc"], "s28_dist_acc": p_d["s28"]["acc"],
            })

        if (ri + 1) % 60 == 0 or (ri + 1) == len(run_specs):
            print(f"  [score {ri+1}/240] {rid} (elapsed={time.time()-t1:.1f}s)", flush=True)

    logits_path = os.path.join(D0, "dev_logits_d0_private.npz")
    np.savez_compressed(logits_path, **dev_logits)
    logits_sha = sha256_file(logits_path)

    def write_csv(path, rlist):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    write_csv(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv"), rows)

    # Preference trajectories P = cmd_dist_acc - col_dist_acc under alpha0
    pref_rows = []
    for arm_name, _, _ in ARMS:
        for step in RECORD_STEPS:
            def m_a0(t, d=None):
                sub_r = [r for r in rows if r["arm"] == arm_name and r["regime"] == "alpha0" and r["target"] == t and r["step"] == step and (d is None or r["direction"] == d)]
                return float(np.mean([r["dev_dist_acc"] for r in sub_r]))
            p_all = m_a0("cmd_mismatch") - m_a0("col_mismatch")
            p_q0 = m_a0("cmd_mismatch", "q0_bg_q1_dist") - m_a0("col_mismatch", "q0_bg_q1_dist")
            p_q1 = m_a0("cmd_mismatch", "q1_bg_q0_dist") - m_a0("col_mismatch", "q1_bg_q0_dist")
            pref_rows.append({"arm": arm_name, "step": step, "P_all": p_all, "P_q0_bg_q1_dist": p_q0, "P_q1_bg_q0_dist": p_q1, "cmd_dist_acc": m_a0("cmd_mismatch"), "col_dist_acc": m_a0("col_mismatch")})
    write_csv(os.path.join(P, "A3_11D0_PREF_TRAJ.csv"), pref_rows)

    # Feasibility table per arm (exact frozen criteria!)
    def mean_col(arm, reg, t, step, col):
        return float(np.mean([r[col] for r in rows if r["arm"] == arm and r["regime"] == reg and r["target"] == t and r["step"] == step]))

    base_cmd_auc80 = mean_col("BASE", "k600_a0.5", "cmd_mismatch", 80, "dev_dist_auroc")
    base_col_auc80 = mean_col("BASE", "k600_a0.5", "col_mismatch", 80, "dev_dist_auroc")

    feas_rows = []
    for arm_name, _, gamma in ARMS:
        pr480 = next(r for r in pref_rows if r["arm"] == arm_name and r["step"] == 480)
        bg_cmd480 = mean_col(arm_name, "alpha0", "cmd_mismatch", 480, "dev_bg_acc")
        bg_col480 = mean_col(arm_name, "alpha0", "col_mismatch", 480, "dev_bg_acc")
        bal_cmd80 = mean_col(arm_name, "k600_a0.5", "cmd_mismatch", 80, "dev_dist_auroc")
        bal_col80 = mean_col(arm_name, "k600_a0.5", "col_mismatch", 80, "dev_dist_auroc")
        c1 = pr480["P_all"] >= 0.20
        c2 = (pr480["P_q0_bg_q1_dist"] > 0.0) and (pr480["P_q1_bg_q0_dist"] > 0.0)
        c3 = (bg_cmd480 >= 0.75) and (bg_col480 >= 0.75)
        c4 = (bal_cmd80 >= 0.80) and (bal_col80 >= 0.80)
        c5 = (bal_cmd80 >= base_cmd_auc80 - 0.05) and (bal_col80 >= base_col_auc80 - 0.05)
        feas_rows.append({
            "arm": arm_name, "gamma": gamma,
            "P_u480": pr480["P_all"], "P_q0_u480": pr480["P_q0_bg_q1_dist"], "P_q1_u480": pr480["P_q1_bg_q0_dist"],
            "a0_bg_cmd_u480": bg_cmd480, "a0_bg_col_u480": bg_col480,
            "bal_auc_cmd_u80": bal_cmd80, "bal_auc_col_u80": bal_col80,
            "drop_cmd_vs_base": bal_cmd80 - base_cmd_auc80, "drop_col_vs_base": bal_col80 - base_col_auc80,
            "crit_P_ge_20": c1, "crit_P_both_dir_pos": c2, "crit_bg_ge_75": c3, "crit_auc_ge_80": c4, "crit_drop_le_05": c5,
            "ALL_FEASIBLE": bool(c1 and c2 and c3 and c4 and c5),
        })
    write_csv(os.path.join(P, "A3_11D0_FEASIBILITY_TABLE.csv"), feas_rows)

    rcpt = {
        "schema_version": "paper_a_a3_11d0_run_receipt_v1",
        "status": "A3_11D0_RUN_COMPLETE",
        "date": "2026-12-30",
        "n_runs": 240,
        "n_checkpoints": n_ckpts,
        "n_nonfinite": n_nonfinite,
        "train_elapsed_s": round(t_train, 2),
        "score_elapsed_s": round(time.time() - t1, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "max_base_c2c_param_diff": max_base_c2c_param_diff,
        "max_base_c2c_fit_acc_diff": max_base_c2c_fit_acc_diff,
        "dev_logits_sha256": logits_sha,
        "subspaces_sha256": sub_sha,
        "feasibility": feas_rows,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D0_RUN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D0: train={t_train:.1f}s, score={rcpt['score_elapsed_s']}s, base_pdiff={max_base_c2c_param_diff:.2e}")


if __name__ == "__main__":
    main()
