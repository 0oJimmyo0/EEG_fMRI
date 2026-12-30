"""A3-11C2C Phase 2 — Separate scoring of ALL 1,760 saved checkpoints (ZERO training).

Evaluates fit (bg, sel, unsel, common_B600, common_E) and 3-speaker dev (bg, dist, full crossed)
for all 220 x 8 = 1,760 snapshots. Persists dev logits privately and emits compact public CSVs
plus all requested u80/u240/u480 contrasts (shared k200/k600 used once; zero pseudoreplication).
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

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b2_train_and_diagnose as b2t
import a3_11c2b_run as c2br

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
CKPT_C2C = os.path.join(C2C, "checkpoints")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
K_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]
ALPHAS = [0.10, 0.50]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_rcpt = json.load(open(os.path.join(R, "A3_11C2C_TRAIN_RECEIPT.json")))
    assert tr_rcpt["status"] == "A3_11C2C_TRAIN_PARITY_VERIFIED"

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    pre = np.load(os.path.join(C2C, "b600_preprocessing_private.npz"), allow_pickle=False)
    sched = np.load(os.path.join(C2C, "schedules_c2c_480_v1.npz"), allow_pickle=False)

    spks_arr, codes_arr = fb5["spks"], fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600, b200 = man["inventories"]["B600"], man["inventories"]["B200"]
    dev_blks = man["dev_blocks"]

    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_f = (((A_raw - pre["a_mu"]) / pre["a_sd"]).astype(np.float64) @ pre["pca_vt128"].T).astype(np.float32)
    V_f = ((V_raw - pre["v_mu"]) / pre["v_sd"]).astype(np.float32)
    A_t, V_t = torch.from_numpy(A_f).to(device), torch.from_numpy(V_f).to(device)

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

    run_specs = [
        {"dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t}
        for dl in K_LEVELS for a in ALPHAS for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ] + [
        {"dl": "alpha0_ctrl", "alpha": 0.0, "direction": d, "seed": sd, "target": t}
        for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    assert len(run_specs) == 220

    model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
    rows = []
    dev_logits = {}

    def fwd(st, idxs):
        vi = torch.from_numpy(st["v_idx"][idxs].reshape(-1)).to(device)
        ai = torch.from_numpy(st["a_idx"][idxs].reshape(-1)).to(device)
        with torch.no_grad():
            lg = model(V_t[vi], A_t[ai])
            return (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)

    for ri, spec in enumerate(run_specs):
        dl, a, d, sd, t = spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        other = "col_mismatch" if t == "cmd_mismatch" else "cmd_mismatch"
        is_a0 = (a == 0.0)
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st_f, d_st_f = (st_q0_f, st_q1_f) if bg_q0 else (st_q1_f, st_q0_f)
        bg_st_d, d_st_d = (st_q0_d, st_q1_d) if bg_q0 else (st_q1_d, st_q0_d)
        rid = f"{dl}__a{a}__{t}__{d}__s{sd}"

        for step in RECORD_STEPS:
            ck = torch.load(os.path.join(CKPT_C2C, f"{rid}__u{step}.pt"), map_location="cpu")
            model.load_state_dict(ck["state_dict"])
            model.eval()

            s_f_bg = fwd(bg_st_f, all600)
            s_f_com = fwd(d_st_f, all600)
            s_f_E = fwd(d_st_f, E_idxs)
            f_bg_acc = float(np.mean((s_f_bg >= 0.0) == (bg_st_f[t][all600].reshape(-1) >= 0.5)))
            f_com_acc = float(np.mean((s_f_com >= 0.0) == (d_st_f[t][all600].reshape(-1) >= 0.5)))
            f_e_acc = float(np.mean((s_f_E >= 0.0) == (d_st_f[t][E_idxs].reshape(-1) >= 0.5)))
            if is_a0:
                f_sel_acc, f_uns_acc = "", ""
            else:
                s_sel = fwd(d_st_f, dist_sel[dl])
                f_sel_acc = float(np.mean((s_sel >= 0.0) == (d_st_f[t][dist_sel[dl]].reshape(-1) >= 0.5)))
                if len(dist_unsel[dl]):
                    s_uns = fwd(d_st_f, dist_unsel[dl])
                    f_uns_acc = float(np.mean((s_uns >= 0.0) == (d_st_f[t][dist_unsel[dl]].reshape(-1) >= 0.5)))
                else:
                    f_uns_acc = ""

            s_d_bg = fwd(bg_st_d, all18)
            s_d_dist = fwd(d_st_d, all18)
            y_d_bg = bg_st_d[t][all18].reshape(-1)
            y_d_dist = d_st_d[t][all18].reshape(-1)
            oy_d_bg = bg_st_d[other][all18].reshape(-1)
            oy_d_dist = d_st_d[other][all18].reshape(-1)
            sp_d_bg = bg_st_d["spk"][all18].reshape(-1)
            sp_d_dist = d_st_d["spk"][all18].reshape(-1)
            comp_bg = oy_d_bg if bg_q0 else (1 - oy_d_bg)
            comp_dist = oy_d_dist if bg_q0 else (1 - oy_d_dist)

            m_bg, p_bg = c2br.dev_metrics(s_d_bg, y_d_bg, comp_bg, sp_d_bg)
            m_dist, p_dist = c2br.dev_metrics(s_d_dist, y_d_dist, comp_dist, sp_d_dist)
            dev_logits[f"{rid}__u{step}__bg"] = s_d_bg
            dev_logits[f"{rid}__u{step}__dist"] = s_d_dist

            rows.append({
                "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "fit_bg_acc": f_bg_acc, "fit_sel_acc": f_sel_acc, "fit_unsel_acc": f_uns_acc,
                "fit_common_b600_acc": f_com_acc, "fit_E_acc": f_e_acc,
                "dev_bg_acc": m_bg["acc"], "dev_dist_acc": m_dist["acc"],
                "dev_dist_auroc": m_dist["auroc"], "dev_dist_u": m_dist["u"],
                "dev_dist_nll": m_dist["nll"], "dev_dist_comp_agree": m_dist["comp_agree"],
                "s13_dist_acc": p_dist["s13"]["acc"], "s18_dist_acc": p_dist["s18"]["acc"], "s28_dist_acc": p_dist["s28"]["acc"],
                "fit_minus_dev_dist_acc": f_com_acc - m_dist["acc"],
            })

        if (ri + 1) % 55 == 0 or (ri + 1) == len(run_specs):
            print(f"  [score {ri+1}/220] {rid} (elapsed={time.time()-t0:.1f}s)", flush=True)

    logits_path = os.path.join(C2C, "dev_logits_c2c_private.npz")
    np.savez_compressed(logits_path, **dev_logits)
    logits_sha = sha256_file(logits_path)

    def write_csv(path, rlist):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    write_csv(os.path.join(P, "A3_11C2C_TRAJ_ALL_220.csv"), rows)

    # Helper: mean dev_dist_acc (equal-assignment mean over a0/a1/a2 for k20!)
    def mean_dist(dl_group, a, t, step):
        per_dl = [float(np.mean([r["dev_dist_acc"] for r in rows if r["dl"] == dg and r["alpha"] == a and r["target"] == t and r["step"] == step])) for dg in dl_group]
        return float(np.mean(per_dl))

    contrasts = []
    for step in (80, 240, 480):
        for t in TARGETS:
            for a in ALPHAS:
                k20 = mean_dist(("k20_a0", "k20_a1", "k20_a2"), a, t, step)
                k200 = mean_dist(("k200",), a, t, step)
                k600 = mean_dist(("k600",), a, t, step)
                contrasts.append({"step": step, "target": t, "contrast": f"k600_minus_k20__a{a}", "val": k600 - k20})
                contrasts.append({"step": step, "target": t, "contrast": f"k200_minus_k20__a{a}", "val": k200 - k20})
            k20_1 = mean_dist(("k20_a0", "k20_a1", "k20_a2"), 0.10, t, step)
            k20_5 = mean_dist(("k20_a0", "k20_a1", "k20_a2"), 0.50, t, step)
            k200_1 = mean_dist(("k200",), 0.10, t, step)
            k600_1 = mean_dist(("k600",), 0.10, t, step)
            k600_5 = mean_dist(("k600",), 0.50, t, step)
            contrasts.append({"step": step, "target": t, "contrast": "k200_a0.1_minus_k20_a0.5", "val": k200_1 - k20_5})
            contrasts.append({"step": step, "target": t, "contrast": "k20_a0.5_minus_a0.1", "val": k20_5 - k20_1})
            contrasts.append({"step": step, "target": t, "contrast": "k600_a0.5_minus_a0.1", "val": k600_5 - k600_1})
        # cmd minus col coverage-effect interaction at alpha 0.1 and 0.5
        for a in ALPHAS:
            dc_cmd = mean_dist(("k600",), a, "cmd_mismatch", step) - mean_dist(("k20_a0", "k20_a1", "k20_a2"), a, "cmd_mismatch", step)
            dc_col = mean_dist(("k600",), a, "col_mismatch", step) - mean_dist(("k20_a0", "k20_a1", "k20_a2"), a, "col_mismatch", step)
            contrasts.append({"step": step, "target": "cmd_minus_col", "contrast": f"coverage_interaction__a{a}", "val": dc_cmd - dc_col})
    write_csv(os.path.join(P, "A3_11C2C_CONTRASTS.csv"), contrasts)

    # Assignment-specific summary at u480 & u80
    assign_sum = {}
    for dl in ("k20_a0", "k20_a1", "k20_a2", "k200", "k600", "alpha0_ctrl"):
        al = [0.0] if dl == "alpha0_ctrl" else ALPHAS
        for a in al:
            for t in TARGETS:
                for step in (80, 480):
                    sub = [r for r in rows if r["dl"] == dl and r["alpha"] == a and r["target"] == t and r["step"] == step]
                    assign_sum[f"{dl}__a{a}__{t}__u{step}"] = {
                        "dev_dist_acc": float(np.mean([r["dev_dist_acc"] for r in sub])),
                        "dev_dist_auroc": float(np.mean([r["dev_dist_auroc"] for r in sub])),
                        "dev_dist_u": float(np.mean([r["dev_dist_u"] for r in sub])),
                        "fit_E_acc": float(np.mean([r["fit_E_acc"] for r in sub])),
                    }

    rcpt = {
        "schema_version": "paper_a_a3_11c2c_score_receipt_v1",
        "status": "A3_11C2C_SCORE_COMPLETE",
        "date": "2026-12-30",
        "elapsed_s": round(time.time() - t0, 2),
        "n_snapshots_scored": len(rows),
        "dev_logits_sha256": logits_sha,
        "assignment_summary_u80_u480": assign_sum,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11C2C_SCORE_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE score: {len(rows)} snapshots, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
