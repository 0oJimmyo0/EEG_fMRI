"""A3-11D2A — Independent low-rank bilinear learner (BILL64): accessibility and preference.

Exact BILL64:
  za = Linear(128, 64, bias=False)(audio)
  zv = Linear(768, 64, bias=False)(video)
  logit = (za * zv).sum(-1) / sqrt(64) + scalar_bias (init 0)
  BCEWithLogitsLoss, labels 0/1, 57,345 trainable parameters.

5 arms x 2 regimes x 2 targets x 2 directions x 5 seeds = 200 runs, 1,600 checkpoints.
Strict Phase 1 (fit-only training) -> Phase 2 (separate scoring).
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
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b1_train as b1t
import a3_11c2b_run as c2br

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
D0 = os.path.join(DATA, "paper_a-a3_11d0")
D1 = os.path.join(DATA, "paper_a-a3_11d1")
D2A = os.path.join(DATA, "paper_a-a3_11d2a")
CKPT_D2A = os.path.join(D2A, "checkpoints")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
ARMS = ["BASE", "CMD4", "CMD8", "CMD8_NORM", "GLOBAL8"]
REGIMES = [("alpha0", 0.0), ("k600_a0.5", 0.50)]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
N_UPDATES = 480


class BILL64(nn.Module):
    def __init__(self, d_a: int = 128, d_v: int = 768, r: int = 64):
        super().__init__()
        self.proj_a = nn.Linear(d_a, r, bias=False)
        self.proj_v = nn.Linear(d_v, r, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        self.scale = 1.0 / math.sqrt(r)

    def forward(self, x_v: torch.Tensor, x_a: torch.Tensor) -> torch.Tensor:
        za = self.proj_a(x_a)
        zv = self.proj_v(x_v)
        return (za * zv).sum(dim=-1) * self.scale + self.bias


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_D2A, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Verify parameter count == 57,345 and inverse-transform function equivalence numerically
    probe_m = BILL64()
    n_params = sum(p.numel() for p in probe_m.parameters() if p.requires_grad)
    assert n_params == 57345, f"Expected 57345 params, got {n_params}"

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

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_base64 = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float64)
    V_base64 = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float64)
    Ua, Uv = sub["U_a_cmd"], sub["U_v_cmd"]
    ca, cv = float(ec["c_a"]), float(ec["c_v"])
    Za = A_base64 + 7.0 * ((A_base64 @ Ua) @ Ua.T)
    Zv = V_base64 + 7.0 * ((V_base64 @ Uv) @ Uv.T)

    # Numeric inverse-transform function equivalence check (BILL64(T(X)) == BILL64_pulled_back(X))
    Ta = np.eye(128) + 7.0 * (Ua @ Ua.T)
    Tv = np.eye(768) + 7.0 * (Uv @ Uv.T)
    with torch.no_grad():
        pa_t = probe_m.proj_a.weight.double()
        pv_t = probe_m.proj_v.weight.double()
        inv_eq_m = BILL64()
        inv_eq_m.proj_a.weight.copy_((pa_t @ torch.from_numpy(Ta)).float())
        inv_eq_m.proj_v.weight.copy_((pv_t @ torch.from_numpy(Tv)).float())
        out_tr = probe_m(torch.from_numpy(Zv[:64].astype(np.float32)), torch.from_numpy(Za[:64].astype(np.float32)))
        out_pb = inv_eq_m(torch.from_numpy(V_base64[:64].astype(np.float32)), torch.from_numpy(A_base64[:64].astype(np.float32)))
        inv_equiv_err = float(torch.max(torch.abs(out_tr - out_pb)))
    assert inv_equiv_err <= 1e-4, f"inv_equiv_err={inv_equiv_err}"

    arm_np = {
        "BASE": (A_base64.astype(np.float32), V_base64.astype(np.float32)),
        "CMD4": ((A_base64 + 3.0 * ((A_base64 @ Ua) @ Ua.T)).astype(np.float32), (V_base64 + 3.0 * ((V_base64 @ Uv) @ Uv.T)).astype(np.float32)),
        "CMD8": (Za.astype(np.float32), Zv.astype(np.float32)),
        "CMD8_NORM": ((Za / ca).astype(np.float32), (Zv / cv).astype(np.float32)),
        "GLOBAL8": ((ca * A_base64).astype(np.float32), (cv * V_base64).astype(np.float32)),
    }
    arm_tensors = {k: (torch.from_numpy(v[0]).to(device), torch.from_numpy(v[1]).to(device)) for k, v in arm_np.items()}

    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(fb5["spks"], fb5["codes"]))}
    b600, dev_blks = man["inventories"]["B600"], man["dev_blocks"]
    st_q0_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q0")
    st_q1_f = c2br.build_stream_with_spk(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = c2br.build_stream_with_spk(dev_blks, raw_media, feat_idx, "q1_M0")
    all600 = np.arange(600, dtype=np.int64)
    all18 = np.arange(18, dtype=np.int64)

    run_specs = [
        {"arm": arm, "regime": reg, "alpha": a, "direction": d, "seed": sd, "target": t}
        for arm in ARMS for (reg, a) in REGIMES for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    assert len(run_specs) == 200

    # Verify matched initial weights across arms per seed
    init_hashes = {}
    for sd in SEEDS:
        b1t.set_seed(sd)
        m0 = BILL64()
        h = hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in m0.state_dict().values())).hexdigest()
        init_hashes[str(sd)] = h

    # -------- PHASE 1: Fit-only training (ZERO dev scoring!) --------
    rec_set = set(RECORD_STEPS)
    n_ckpts = 0
    n_nonfinite = 0
    for ri, spec in enumerate(run_specs):
        arm, reg, a, d, sd, t = spec["arm"], spec["regime"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        A_t, V_t = arm_tensors[arm]
        is_a0 = (a == 0.0)
        bg_st, d_st = (st_q0_f, st_q1_f) if d == "q0_bg_q1_dist" else (st_q1_f, st_q0_f)
        bg_b = sched[f"bg__s{sd}"]
        d_b = None if is_a0 else sched[f"dist__k600__s{sd}"]
        rid = f"{arm}__{reg}__{t}__{d}__s{sd}"

        b1t.set_seed(sd)
        model = BILL64().to(device)
        assert hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest() == init_hashes[str(sd)]
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, fused=(device.type == "cuda"))

        for u in range(N_UPDATES):
            model.train()
            b_bg = bg_b[u]
            ai_bg = torch.from_numpy(bg_st["a_idx"][b_bg].reshape(-1)).to(device)
            vi_bg = torch.from_numpy(bg_st["v_idx"][b_bg].reshape(-1)).to(device)
            y_bg = torch.from_numpy(bg_st[t][b_bg].reshape(-1).astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            if is_a0:
                loss = F.binary_cross_entropy_with_logits(model(V_t[vi_bg], A_t[ai_bg]), y_bg)
            else:
                b_d = d_b[u]
                ai_d = torch.from_numpy(d_st["a_idx"][b_d].reshape(-1)).to(device)
                vi_d = torch.from_numpy(d_st["v_idx"][b_d].reshape(-1)).to(device)
                y_d = torch.from_numpy(d_st[t][b_d].reshape(-1).astype(np.float32)).to(device)
                loss = (1.0 - a) * F.binary_cross_entropy_with_logits(model(V_t[vi_bg], A_t[ai_bg]), y_bg) + a * F.binary_cross_entropy_with_logits(model(V_t[vi_d], A_t[ai_d]), y_d)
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
                "init_sha256": init_hashes[str(sd)],
                "feat_sha256": feat_sha,
                "pre_sha256": pre_sha,
                "sub_sha256": sub_sha,
                "ec_sha256": ec_sha,
                "sched_sha256": sched_sha,
            }, os.path.join(CKPT_D2A, f"{rid}__u{step}.pt"))
            n_ckpts += 1

        if (ri + 1) % 50 == 0 or (ri + 1) == len(run_specs):
            print(f"  [train {ri+1}/200] {rid} (ckpts={n_ckpts}, elapsed={time.time()-t0:.1f}s)", flush=True)

    assert n_ckpts == 1600 and n_nonfinite == 0
    t_train = time.time() - t0
    print(f"PHASE 1 COMPLETE: 1600 ckpts, elapsed={t_train:.1f}s", flush=True)

    # -------- PHASE 2: Separate fit & dev scoring --------
    t1 = time.time()
    model = BILL64().to(device)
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
                return model(V_t[vi], A_t[ai]).cpu().numpy().astype(np.float64)

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(CKPT_D2A, f"{rid}__u{step}.pt"), map_location="cpu")
            model.load_state_dict(ck["state_dict"])
            model.eval()
            s_f_bg, s_f_d = fwd(bg_st_f, all600), fwd(d_st_f, all600)
            s_d_bg, s_d_d = fwd(bg_st_d, all18), fwd(d_st_d, all18)
            y_d_bg, y_d_d = bg_st_d[t][all18].reshape(-1), d_st_d[t][all18].reshape(-1)
            oy_d_bg, oy_d_d = bg_st_d[other][all18].reshape(-1), d_st_d[other][all18].reshape(-1)
            comp_bg, comp_d = (oy_d_bg if bg_q0 else 1 - oy_d_bg), (oy_d_d if bg_q0 else 1 - oy_d_d)
            sp_d_bg, sp_d_d = bg_st_d["spk"][all18].reshape(-1), d_st_d["spk"][all18].reshape(-1)

            m_bg, _ = c2br.dev_metrics(s_d_bg, y_d_bg, comp_bg, sp_d_bg)
            m_d, p_d = c2br.dev_metrics(s_d_d, y_d_d, comp_d, sp_d_d)
            dev_logits[f"{rid}__u{step}__bg"] = s_d_bg
            dev_logits[f"{rid}__u{step}__dist"] = s_d_d

            rows.append({
                "arm": arm, "regime": reg, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "fit_bg_acc": float(np.mean((s_f_bg >= 0.0) == (bg_st_f[t][all600].reshape(-1) >= 0.5))),
                "fit_dist_acc": float(np.mean((s_f_d >= 0.0) == (d_st_f[t][all600].reshape(-1) >= 0.5))),
                "dev_bg_acc": m_bg["acc"], "dev_bg_auroc": m_bg["auroc"], "dev_bg_nll": m_bg["nll"], "dev_bg_u": m_bg["u"],
                "dev_dist_acc": m_d["acc"], "dev_dist_auroc": m_d["auroc"], "dev_dist_nll": m_d["nll"], "dev_dist_u": m_d["u"],
                "s13_dist_acc": p_d["s13"]["acc"], "s18_dist_acc": p_d["s18"]["acc"], "s28_dist_acc": p_d["s28"]["acc"],
            })

    logits_path = os.path.join(D2A, "dev_logits_d2a_private.npz")
    np.savez_compressed(logits_path, **dev_logits)
    logits_sha = sha256_file(logits_path)

    def write_csv(path, rlist):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys())); w.writeheader(); w.writerows(rlist)

    write_csv(os.path.join(P, "A3_11D2A_TRAJ_ALL_200.csv"), rows)

    # Preference trajectories & feasibility table (within-BILL64 BASE!)
    def mc(arm, reg, t, step, col, d=None):
        return float(np.mean([r[col] for r in rows if r["arm"] == arm and r["regime"] == reg and r["target"] == t and r["step"] == step and (d is None or r["direction"] == d)]))

    pref_rows = []
    for arm in ARMS:
        for step in RECORD_STEPS:
            pa = mc(arm, "alpha0", "cmd_mismatch", step, "dev_dist_acc") - mc(arm, "alpha0", "col_mismatch", step, "dev_dist_acc")
            p0 = mc(arm, "alpha0", "cmd_mismatch", step, "dev_dist_acc", "q0_bg_q1_dist") - mc(arm, "alpha0", "col_mismatch", step, "dev_dist_acc", "q0_bg_q1_dist")
            p1 = mc(arm, "alpha0", "cmd_mismatch", step, "dev_dist_acc", "q1_bg_q0_dist") - mc(arm, "alpha0", "col_mismatch", step, "dev_dist_acc", "q1_bg_q0_dist")
            pref_rows.append({"arm": arm, "step": step, "P_all": pa, "P_q0": p0, "P_q1": p1, "cmd_dist_acc": mc(arm, "alpha0", "cmd_mismatch", step, "dev_dist_acc"), "col_dist_acc": mc(arm, "alpha0", "col_mismatch", step, "dev_dist_acc")})
    write_csv(os.path.join(P, "A3_11D2A_PREF_TRAJ.csv"), pref_rows)

    base_cmd80 = mc("BASE", "k600_a0.5", "cmd_mismatch", 80, "dev_dist_auroc")
    base_col80 = mc("BASE", "k600_a0.5", "col_mismatch", 80, "dev_dist_auroc")
    feas_rows = []
    for arm in ARMS:
        pr480 = next(r for r in pref_rows if r["arm"] == arm and r["step"] == 480)
        bg_c480, bg_k480 = mc(arm, "alpha0", "cmd_mismatch", 480, "dev_bg_acc"), mc(arm, "alpha0", "col_mismatch", 480, "dev_bg_acc")
        auc_c80, auc_k80 = mc(arm, "k600_a0.5", "cmd_mismatch", 80, "dev_dist_auroc"), mc(arm, "k600_a0.5", "col_mismatch", 80, "dev_dist_auroc")
        auc_c480, auc_k480 = mc(arm, "k600_a0.5", "cmd_mismatch", 480, "dev_dist_auroc"), mc(arm, "k600_a0.5", "col_mismatch", 480, "dev_dist_auroc")
        c1 = pr480["P_all"] >= 0.20
        c2 = (pr480["P_q0"] > 0.0) and (pr480["P_q1"] > 0.0)
        c3 = (bg_c480 >= 0.75) and (bg_k480 >= 0.75)
        c4 = (auc_c80 >= 0.80) and (auc_k80 >= 0.80)
        c5 = (auc_c80 >= base_cmd80 - 0.05) and (auc_k80 >= base_col80 - 0.05)
        feas_rows.append({
            "arm": arm, "P_u480": pr480["P_all"], "P_q0_u480": pr480["P_q0"], "P_q1_u480": pr480["P_q1"],
            "a0_bg_cmd_u480": bg_c480, "a0_bg_col_u480": bg_k480,
            "bal_auc_cmd_u80": auc_c80, "bal_auc_col_u80": auc_k80,
            "bal_auc_cmd_u480": auc_c480, "bal_auc_col_u480": auc_k480,
            "drop_cmd_u80_vs_base": auc_c80 - base_cmd80, "drop_col_u80_vs_base": auc_k80 - base_col80,
            "crit_P_ge_20": c1, "crit_P_both_dir_pos": c2, "crit_bg_ge_75": c3, "crit_auc_ge_80": c4, "crit_drop_le_05": c5,
            "ALL_FEASIBLE": bool(c1 and c2 and c3 and c4 and c5),
        })
    write_csv(os.path.join(P, "A3_11D2A_FEASIBILITY_TABLE.csv"), feas_rows)

    rcpt = {
        "schema_version": "paper_a_a3_11d2a_run_receipt_v1",
        "status": "A3_11D2A_RUN_COMPLETE",
        "date": "2026-12-30",
        "n_params": n_params,
        "inv_equiv_err": inv_equiv_err,
        "init_hashes": init_hashes,
        "n_runs": 200,
        "n_checkpoints": n_ckpts,
        "n_nonfinite": n_nonfinite,
        "train_elapsed_s": round(t_train, 2),
        "score_elapsed_s": round(time.time() - t1, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "dev_logits_sha256": logits_sha,
        "feasibility": feas_rows,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11D2A_RUN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE D2A: params={n_params}, inv_err={inv_equiv_err:.2e}, train={t_train:.1f}s, score={rcpt['score_elapsed_s']}s")


if __name__ == "__main__":
    main()
