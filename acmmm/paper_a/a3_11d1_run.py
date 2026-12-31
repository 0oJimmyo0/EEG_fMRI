"""A3-11D1 Phase 1 & Phase 2 — 480 new runs (3,840 checkpoints) + reused BASE/CMD4/CMD8 controls.

Phase 1: Fit-only training of ALL 480 new runs, ZERO dev scoring.
Phase 2: Separate fit & dev scoring of ALL 3,840 new checkpoints, combined with hash-verified
         reused C2C BASE and D0 controls to produce target-separated summary & reversal tables.
"""
from __future__ import annotations

import csv
import hashlib
import json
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
D1 = os.path.join(DATA, "paper_a-a3_11d1")
CKPT_D1 = os.path.join(D1, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
COV_ARMS = ["CMD4", "CMD8", "CMD8_NORM", "GLOBAL8"]
ALL_ARMS = ["BASE", "CMD4", "CMD8", "CMD8_NORM", "GLOBAL8"]
K_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
N_UPDATES = 480


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_arm_feats(A_base64: np.ndarray, V_base64: np.ndarray, sub, ec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    Ua, Uv = sub["U_a_cmd"], sub["U_v_cmd"]
    ca, cv = float(ec["c_a"]), float(ec["c_v"])
    Za = A_base64 + 7.0 * ((A_base64 @ Ua) @ Ua.T)
    Zv = V_base64 + 7.0 * ((V_base64 @ Uv) @ Uv.T)
    return {
        "CMD4": ((A_base64 + 3.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 3.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "CMD8": (Za.astype(np.float32), Zv.astype(np.float32)),
        "CMD8_NORM": ((Za / ca).astype(np.float32), (Zv / cv).astype(np.float32)),
        "GLOBAL8": ((ca * A_base64).astype(np.float32), (cv * V_base64).astype(np.float32)),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_D1, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(os.path.join(B5A, "nested_inventories_20fit_v2.json")))
    fb5 = np.load(os.path.join(B5A, "features", "b5a_all_features_private.npz"), allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sub = np.load(os.path.join(D0, "d0_subspaces_private.npz"), allow_pickle=False)
    ec = np.load(os.path.join(D1, "d1_energy_controls_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)

    feat_sha = sha256_file(os.path.join(B5A, "features", "b5a_all_features_private.npz"))
    pre_sha = sha256_file(os.path.join(C2C, "b600_preprocessing_private.npz"))
    sub_sha = sha256_file(os.path.join(D0, "d0_subspaces_private.npz"))
    ec_sha = sha256_file(os.path.join(D1, "d1_energy_controls_private.npz"))
    sched_sha = sha256_file(os.path.join(C2C, "schedules_c2c_480_v1.npz"))

    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(fb5["spks"], fb5["codes"]))}
    b600, b200, dev_blks = man["inventories"]["B600"], man["inventories"]["B200"], man["dev_blocks"]
    st_q0_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q0")
    st_q1_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q1_M0")

    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b200_sigs = {blk_sig(b) for b in b200}
    E_idxs = np.array([i for i, b in enumerate(b600) if blk_sig(b) not in b200_sigs], dtype=np.int64)
    all600 = np.arange(600, dtype=np.int64)
    all18 = np.arange(18, dtype=np.int64)
    dist_sel = {dl: np.array(sorted(set(sched[f"dist__{dl}__s42"][:80].reshape(-1).tolist())), dtype=np.int64) for dl in K_LEVELS}
    dist_unsel = {dl: np.array(sorted(set(range(600)) - set(dist_sel[dl].tolist())), dtype=np.int64) for dl in K_LEVELS}

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)
    arm_np = build_arm_feats(A_base64, V_base64, sub, ec)
    arm_tensors = {k: (torch.from_numpy(v[0]).to(device), torch.from_numpy(v[1]).to(device)) for k, v in arm_np.items()}

    # Build exact 480 new run specs
    run_specs = [
        {"arm": arm, "dl": dl, "alpha": 0.10, "direction": d, "seed": sd, "target": t}
        for arm in COV_ARMS for dl in K_LEVELS for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ] + [
        {"arm": arm, "dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t}
        for arm in ("CMD8_NORM", "GLOBAL8") for (dl, a) in (("alpha0", 0.0), ("k600", 0.50)) for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    assert len(run_specs) == 480

    # -------- PHASE 1: Fit-only training (ZERO dev scoring!) --------
    rec_set = set(RECORD_STEPS)
    n_ckpts = 0
    n_nonfinite = 0
    for ri, spec in enumerate(run_specs):
        arm, dl, a, d, sd, t = spec["arm"], spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        A_t, V_t = arm_tensors[arm]
        is_a0 = (a == 0.0)
        bg_st, d_st = (st_q0_f, st_q1_f) if d == "q0_bg_q1_dist" else (st_q1_f, st_q0_f)
        bg_b = sched[f"bg__s{sd}"]
        d_b = None if is_a0 else sched[f"dist__{dl}__s{sd}"]
        rid = f"{arm}__{dl}__a{a}__{t}__{d}__s{sd}"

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
            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "spec": spec,
                "step": step,
                "feat_sha256": feat_sha,
                "pre_sha256": pre_sha,
                "sub_sha256": sub_sha,
                "ec_sha256": ec_sha,
                "sched_sha256": sched_sha,
            }, os.path.join(CKPT_D1, f"{rid}__u{step}.pt"))
            n_ckpts += 1

        if (ri + 1) % 80 == 0 or (ri + 1) == len(run_specs):
            print(f"  [train {ri+1}/480] {rid} (ckpts={n_ckpts}, elapsed={time.time()-t0:.1f}s)", flush=True)

    assert n_ckpts == 3840 and n_nonfinite == 0
    t_train = time.time() - t0
    print(f"PHASE 1 COMPLETE: 3840 ckpts, elapsed={t_train:.1f}s", flush=True)

    # -------- PHASE 2: Separate fit & dev scoring --------
    t1 = time.time()
    model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
    new_rows = []
    dev_logits = {}
    for ri, spec in enumerate(run_specs):
        arm, dl, a, d, sd, t = spec["arm"], spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        other = "col_mismatch" if t == "cmd_mismatch" else "cmd_mismatch"
        A_t, V_t = arm_tensors[arm]
        is_a0 = (a == 0.0)
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st_f, d_st_f = (st_q0_f, st_q1_f) if bg_q0 else (st_q1_f, st_q0_f)
        bg_st_d, d_st_d = (st_q0_d, st_q1_d) if bg_q0 else (st_q1_d, st_q0_d)
        rid = f"{arm}__{dl}__a{a}__{t}__{d}__s{sd}"

        def fwd(st, idxs):
            vi = torch.from_numpy(st["v_idx"][idxs].reshape(-1)).to(device)
            ai = torch.from_numpy(st["a_idx"][idxs].reshape(-1)).to(device)
            with torch.no_grad():
                lg = model(V_t[vi], A_t[ai])
                return (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(CKPT_D1, f"{rid}__u{step}.pt"), map_location="cpu")
            model.load_state_dict(ck["state_dict"])
            model.eval()
            s_f_bg = fwd(bg_st_f, all600)
            s_f_com = fwd(d_st_f, all600)
            s_f_E = fwd(d_st_f, E_idxs)
            f_bg = float(np.mean((s_f_bg >= 0.0) == (bg_st_f[t][all600].reshape(-1) >= 0.5)))
            f_com = float(np.mean((s_f_com >= 0.0) == (d_st_f[t][all600].reshape(-1) >= 0.5)))
            f_E = float(np.mean((s_f_E >= 0.0) == (d_st_f[t][E_idxs].reshape(-1) >= 0.5)))
            if is_a0:
                f_sel, f_uns = "", ""
            else:
                s_sel = fwd(d_st_f, dist_sel[dl])
                f_sel = float(np.mean((s_sel >= 0.0) == (d_st_f[t][dist_sel[dl]].reshape(-1) >= 0.5)))
                if len(dist_unsel[dl]):
                    s_uns = fwd(d_st_f, dist_unsel[dl])
                    f_uns = float(np.mean((s_uns >= 0.0) == (d_st_f[t][dist_unsel[dl]].reshape(-1) >= 0.5)))
                else:
                    f_uns = ""

            s_d_bg = fwd(bg_st_d, all18)
            s_d_d = fwd(d_st_d, all18)
            y_d_bg = bg_st_d[t][all18].reshape(-1)
            y_d_d = d_st_d[t][all18].reshape(-1)
            oy_d_bg = bg_st_d[other][all18].reshape(-1)
            oy_d_d = d_st_d[other][all18].reshape(-1)
            comp_bg = oy_d_bg if bg_q0 else (1 - oy_d_bg)
            comp_d = oy_d_d if bg_q0 else (1 - oy_d_d)
            sp_d_bg = bg_st_d["spk"][all18].reshape(-1)
            sp_d_d = d_st_d["spk"][all18].reshape(-1)

            m_bg, _ = c2br.dev_metrics(s_d_bg, y_d_bg, comp_bg, sp_d_bg)
            m_d, p_d = c2br.dev_metrics(s_d_d, y_d_d, comp_d, sp_d_d)
            m_full, _ = c2br.dev_metrics(np.concatenate([s_d_bg, s_d_d]), np.concatenate([y_d_bg, y_d_d]), np.concatenate([comp_bg, comp_d]), np.concatenate([sp_d_bg, sp_d_d]))
            dev_logits[f"{rid}__u{step}__bg"] = s_d_bg
            dev_logits[f"{rid}__u{step}__dist"] = s_d_d

            new_rows.append({
                "arm": arm, "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "fit_bg_acc": f_bg, "fit_sel_acc": f_sel, "fit_unsel_acc": f_uns, "fit_common_b600_acc": f_com, "fit_E_acc": f_E,
                "dev_bg_acc": m_bg["acc"], "dev_dist_acc": m_d["acc"], "dev_dist_auroc": m_d["auroc"], "dev_dist_nll": m_d["nll"], "dev_dist_u": m_d["u"],
                "dev_full_acc": m_full["acc"], "dev_full_auroc": m_full["auroc"],
                "s13_dist_acc": p_d["s13"]["acc"], "s18_dist_acc": p_d["s18"]["acc"], "s28_dist_acc": p_d["s28"]["acc"],
            })

        if (ri + 1) % 80 == 0 or (ri + 1) == len(run_specs):
            print(f"  [score {ri+1}/480] {rid} (elapsed={time.time()-t1:.1f}s)", flush=True)

    logits_path = os.path.join(D1, "dev_logits_d1_private.npz")
    np.savez_compressed(logits_path, **dev_logits)
    logits_sha = sha256_file(logits_path)

    def write_csv(path, rlist):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys())); w.writeheader(); w.writerows(rlist)

    write_csv(os.path.join(P, "A3_11D1_TRAJ_NEW_480.csv"), new_rows)

    # Combine with hash-verified reused BASE (C2C + D0) and CMD4/CMD8 controls (D0) for analysis tables!
    c2c_rows = list(csv.DictReader(open(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv"))))
    d0_rows = list(csv.DictReader(open(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv"))))
    all_rows = []
    for r in new_rows:
        all_rows.append(dict(r))
    for r in c2c_rows:
        if r["dl"] in K_LEVELS and float(r["alpha"]) == 0.10:
            all_rows.append({
                "arm": "BASE", "dl": r["dl"], "alpha": 0.10, "target": r["target"], "direction": r["direction"], "seed": int(r["seed"]), "step": int(r["step"]),
                "fit_E_acc": float(r["fit_E_acc"]), "dev_bg_acc": float(r["dev_bg_acc"]),
                "dev_dist_acc": float(r["dev_dist_acc"]), "dev_dist_auroc": float(r["dev_dist_auroc"]),
            })
    for r in d0_rows:
        if r["arm"] in ("BASE", "CMD4", "CMD8"):
            dl_map = "alpha0" if r["regime"] == "alpha0" else "k600"
            all_rows.append({
                "arm": r["arm"], "dl": dl_map, "alpha": float(r["alpha"]), "target": r["target"], "direction": r["direction"], "seed": int(r["seed"]), "step": int(r["step"]),
                "fit_E_acc": "", "dev_bg_acc": float(r["dev_bg_acc"]),
                "dev_dist_acc": float(r["dev_dist_acc"]), "dev_dist_auroc": float(r["dev_dist_auroc"]),
            })

    def grp_mean(arm, dls, a, t, step, col="dev_dist_acc", direction=None):
        per_dl = []
        for dg in dls:
            sub_r = [float(r[col]) for r in all_rows if r["arm"] == arm and r["dl"] == dg and float(r["alpha"]) == a and r["target"] == t and int(r["step"]) == step and (direction is None or r["direction"] == direction)]
            assert len(sub_r) > 0, f"Empty: {arm} {dg} {a} {t} {step} {direction}"
            per_dl.append(float(np.mean(sub_r)))
        return float(np.mean(per_dl))

    sum_all = []
    for step in RECORD_STEPS:
        base_gcmd = grp_mean("BASE", ("k600",), 0.10, "cmd_mismatch", step) - grp_mean("BASE", ("k20_a0", "k20_a1", "k20_a2"), 0.10, "cmd_mismatch", step)
        base_gcol = grp_mean("BASE", ("k600",), 0.10, "col_mismatch", step) - grp_mean("BASE", ("k20_a0", "k20_a1", "k20_a2"), 0.10, "col_mismatch", step)
        D_base = base_gcmd - base_gcol
        base_auc_cmd80 = grp_mean("BASE", ("k600",), 0.50, "cmd_mismatch", 80, "dev_dist_auroc")
        base_auc_col80 = grp_mean("BASE", ("k600",), 0.50, "col_mismatch", 80, "dev_dist_auroc")

        for arm in ALL_ARMS:
            P_val = grp_mean(arm, ("alpha0",), 0.0, "cmd_mismatch", step) - grp_mean(arm, ("alpha0",), 0.0, "col_mismatch", step)
            a20_cmd = grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "cmd_mismatch", step)
            a600_cmd = grp_mean(arm, ("k600",), 0.10, "cmd_mismatch", step)
            a200_cmd = grp_mean(arm, ("k200",), 0.10, "cmd_mismatch", step)
            a20_col = grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "col_mismatch", step)
            a600_col = grp_mean(arm, ("k600",), 0.10, "col_mismatch", step)
            a200_col = grp_mean(arm, ("k200",), 0.10, "col_mismatch", step)
            G_cmd = a600_cmd - a20_cmd
            G_col = a600_col - a20_col
            D = G_cmd - G_col
            D_q0 = (grp_mean(arm, ("k600",), 0.10, "cmd_mismatch", step, direction="q0_bg_q1_dist") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "cmd_mismatch", step, direction="q0_bg_q1_dist")) - (grp_mean(arm, ("k600",), 0.10, "col_mismatch", step, direction="q0_bg_q1_dist") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "col_mismatch", step, direction="q0_bg_q1_dist"))
            D_q1 = (grp_mean(arm, ("k600",), 0.10, "cmd_mismatch", step, direction="q1_bg_q0_dist") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "cmd_mismatch", step, direction="q1_bg_q0_dist")) - (grp_mean(arm, ("k600",), 0.10, "col_mismatch", step, direction="q1_bg_q0_dist") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "col_mismatch", step, direction="q1_bg_q0_dist"))

            E_gcmd = grp_mean(arm, ("k200",), 0.10, "cmd_mismatch", step, "fit_E_acc") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "cmd_mismatch", step, "fit_E_acc")
            E_gcol = grp_mean(arm, ("k200",), 0.10, "col_mismatch", step, "fit_E_acc") - grp_mean(arm, ("k20_a0", "k20_a1", "k20_a2"), 0.10, "col_mismatch", step, "fit_E_acc")

            hr_cmd = (G_cmd / (1.0 - a20_cmd)) if (1.0 - a20_cmd) >= 0.05 else ""
            hr_col = (G_col / (1.0 - a20_col)) if (1.0 - a20_col) >= 0.05 else ""

            bal_bg_cmd480 = grp_mean(arm, ("alpha0",), 0.0, "cmd_mismatch", 480, "dev_bg_acc")
            bal_bg_col480 = grp_mean(arm, ("alpha0",), 0.0, "col_mismatch", 480, "dev_bg_acc")
            bal_auc_cmd80 = grp_mean(arm, ("k600",), 0.50, "cmd_mismatch", 80, "dev_dist_auroc")
            bal_auc_col80 = grp_mean(arm, ("k600",), 0.50, "col_mismatch", 80, "dev_dist_auroc")
            acc_ok = (bal_bg_cmd480 >= 0.75) and (bal_bg_col480 >= 0.75) and (bal_auc_cmd80 >= 0.80) and (bal_auc_col80 >= 0.80) and (bal_auc_cmd80 >= base_auc_cmd80 - 0.05) and (bal_auc_col80 >= base_auc_col80 - 0.05)
            rev_ok = (D <= -0.10) and (G_col > 0.0) and (D_q0 < 0.0) and (D_q1 < 0.0) and acc_ok

            sum_all.append({
                "step": step, "arm": arm, "P": P_val,
                "a20_cmd": a20_cmd, "a200_cmd": a200_cmd, "a600_cmd": a600_cmd, "G_cmd": G_cmd,
                "a20_col": a20_col, "a200_col": a200_col, "a600_col": a600_col, "G_col": G_col,
                "D": D, "DeltaD": D - D_base, "D_q0": D_q0, "D_q1": D_q1,
                "dev_k200_minus_k20_cmd": a200_cmd - a20_cmd, "dev_k200_minus_k20_col": a200_col - a20_col,
                "E_k200_minus_k20_cmd": E_gcmd, "E_k200_minus_k20_col": E_gcol,
                "hr_G_cmd": hr_cmd, "hr_G_col": hr_col,
                "bal_gap_cmd_k600": grp_mean(arm, ("k600",), 0.50, "cmd_mismatch", step) - a600_cmd,
                "bal_gap_col_k600": grp_mean(arm, ("k600",), 0.50, "col_mismatch", step) - a600_col,
                "bal_auc_cmd80": bal_auc_cmd80, "bal_auc_col80": bal_auc_col80,
                "acc_preserved_d0": acc_ok, "MEANINGFUL_REVERSAL": rev_ok,
            })

    write_csv(os.path.join(P, "A3_11D1_SUMMARY_ALL_STEPS.csv"), sum_all)
    sum_u480 = [r for r in sum_all if r["step"] == 480]
    write_csv(os.path.join(P, "A3_11D1_SUMMARY_U480.csv"), sum_u480)

    rcpt = {
        "schema_version": "paper_a_a3_11d1_run_receipt_v1",
        "status": "A3_11D1_RUN_COMPLETE",
        "date": "2026-12-30",
        "n_new_runs": 480,
        "n_new_checkpoints": n_ckpts,
        "n_nonfinite": n_nonfinite,
        "train_elapsed_s": round(t_train, 2),
        "score_elapsed_s": round(time.time() - t1, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "dev_logits_sha256": logits_sha,
        "energy_controls_sha256": ec_sha,
        "d0_subspaces_sha256": sub_sha,
        "c2c_traj_sha256": sha256_file(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv")),
        "d0_traj_sha256": sha256_file(os.path.join(P, "A3_11D0_TRAJ_ALL_240.csv")),
        "summary_u480": sum_u480,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D1_RUN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D1: train={t_train:.1f}s, score={rcpt['score_elapsed_s']}s")


if __name__ == "__main__":
    main()
