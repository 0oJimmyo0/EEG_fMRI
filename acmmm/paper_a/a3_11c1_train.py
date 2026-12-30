"""A3-11C1 Step 3 — Fit-only training for ALL 200 primary + 40 mechanism = 240 confirmatory runs.

ZERO development scoring, ZERO sealed evaluation access.
Uses unchanged B5B FUSE2 (h=64), B600 fit-only standardization + raw PCA128,
AdamW(lr=0.001, wd=1e-4, fused=True), independent stream-mean CE:
  (1 - alpha) * CE_bg + alpha * CE_dist
Saves compact private checkpoints at u40/u80/u120 (u80 primary) with model weights,
preprocessing SHA, schedule SHA, condition dict, and fit-only diagnostics.
"""
from __future__ import annotations

import argparse
import collections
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

import a3_11a_r3_build as r3
import a3_11b1_train as b1t
import a3_11b2_train_and_diagnose as b2t
import a3_11b3_train_and_select as b3t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C0 = os.path.join(DATA, "paper_a-a3_11c0")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
CKPT_DIR = os.path.join(C1, "checkpoints")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
SCHED_NPZ = os.path.join(C1, "paired_schedules_v1.npz")
RUNS_JSON = os.path.join(C0, "planned_runs_240_v1.json")
PAIR_JSON = os.path.join(C0, "joint_pairing_ab_v1.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_stream_tensors(b600: list[dict], raw_media: dict, feat_idx: dict, mode: str) -> dict:
    """mode in ('q0', 'q1_M0', 'q1_M1'). Shape (600, 16) per field."""
    n = len(b600)
    a_idx = np.zeros((n, 16), dtype=np.int64)
    v_idx = np.zeros((n, 16), dtype=np.int64)
    yc = np.zeros((n, 16), dtype=np.int64)
    yk = np.zeros((n, 16), dtype=np.int64)
    for bi, blk in enumerate(b600):
        c0, c1 = blk["cmd_pair"]
        k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        if mode == "q0":
            pairs = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)]
        else:
            ip = ((0, 0), (1, 1)) if mode == "q1_M0" else ((0, 1), (1, 0))
            pairs = [(C[i][ri], C[j][rj]) for (i, j) in ((0, 1), (2, 3), (0, 2), (1, 3)) for ri, rj in ip]
        ri = 0
        for ra, rv in pairs:
            for xa, xv in ((ra, rv), (rv, ra)):
                a_idx[bi, ri] = feat_idx[(xa["spk"], xa["code"])]
                v_idx[bi, ri] = feat_idx[(xv["spk"], xv["code"])]
                yc[bi, ri] = int(xa["cmd"] != xv["cmd"])
                yk[bi, ri] = int(xa["col"] != xv["col"])
                ri += 1
        assert ri == 16
    return {"a_idx": a_idx, "v_idx": v_idx, "cmd_mismatch": yc, "col_mismatch": yk}


def eval_blocks(model, V_t, A_t, st_dict, blk_idxs, target, device) -> dict:
    model.eval()
    with torch.no_grad():
        bi = np.asarray(blk_idxs, dtype=np.int64)
        ai = torch.from_numpy(st_dict["a_idx"][bi].reshape(-1)).to(device)
        vi = torch.from_numpy(st_dict["v_idx"][bi].reshape(-1)).to(device)
        y = st_dict[target][bi].reshape(-1)
        lg = model(V_t[vi], A_t[ai])
        s = (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -50.0, 50.0)))
        acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
        nll = float(np.mean(np.logaddexp(0.0, np.clip(s, -50.0, 50.0)) - y * np.clip(s, -50.0, 50.0)))
    return {"acc": acc, "nll": nll, "u": math.log(2.0) - nll}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    sched_npz = np.load(SCHED_NPZ, allow_pickle=False)
    runs_data = json.load(open(RUNS_JSON))["runs"]
    pj = json.load(open(PAIR_JSON))
    A_bin, B_bin = pj["A_bin"], pj["B_bin"]

    pre_sha = sha256_file(FEAT_B5A)
    sched_sha = sha256_file(SCHED_NPZ)

    spks_arr = fb5["spks"]
    codes_arr = fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600 = man["inventories"]["B600"]
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    rm600 = np.array([(str(s), str(c)) in b600_recs for s, c in zip(spks_arr, codes_arr)])

    # B600 fit-only preprocessing (unchanged B5B: raw PCA128 + fit-only video std)
    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)
    A_f = b3t.apply_fit_only_pca(A_raw[rm600], A_raw, 128)
    v_mu, v_sd = V_raw[rm600].mean(0), V_raw[rm600].std(0) + 1e-6
    V_f = ((V_raw - v_mu) / v_sd).astype(np.float32)
    A_t = torch.from_numpy(A_f).to(device)
    V_t = torch.from_numpy(V_f).to(device)

    st_q0 = build_stream_tensors(b600, raw_media, feat_idx, "q0")
    st_m0 = build_stream_tensors(b600, raw_media, feat_idx, "q1_M0")
    st_m1 = build_stream_tensors(b600, raw_media, feat_idx, "q1_M1")

    # Pre-build q1 tensors for A and B assignments (used in mechanism arms)
    st_A = {k: np.where(np.array(A_bin)[:, None] == 1, st_m1[k], st_m0[k]) for k in st_m0}
    st_B = {k: np.where(np.array(B_bin)[:, None] == 1, st_m1[k], st_m0[k]) for k in st_m0}

    # Pre-load schedules into memory
    bg_scheds = {sd: sched_npz[f"bg__s{sd}"] for sd in [42, 1027, 3407, 67, 666]}
    dist_scheds = {k[6:]: sched_npz[k] for k in sched_npz.files if k.startswith("dist__")}

    # Map k levels to unselected block indices for transfer diagnostic
    all_b600_idxs = set(range(600))
    dist_sel_sets = {}
    for dl in ("k20_a0", "k20_a1", "k20_a2", "k200", "k600"):
        dist_sel_sets[dl] = set(dist_scheds[f"{dl}__s42"][:80].reshape(-1).tolist())

    # If replay mode: run 10 representative runs covering both targets, directions, k levels, alphas, all 4 schedules
    if args.replay:
        rep_ids = {
            "pri__k20_a0__cmd_mismatch__q0_bg_q1_dist__a0.01_s42",
            "pri__k20_a1__col_mismatch__q1_bg_q0_dist__a0.1_s42",
            "pri__k200__cmd_mismatch__q0_bg_q1_dist__a0.1_s42",
            "pri__k600__col_mismatch__q1_bg_q0_dist__a0.01_s42",
            "mech__AA__cmd_mismatch__a0.1_s42",
            "mech__BB__col_mismatch__a0.1_s42",
            "mech__AB__cmd_mismatch__a0.1_s42",
            "mech__BA__col_mismatch__a0.1_s42",
        }
        run_list = [r for r in runs_data if r["run_id"] in rep_ids]
    else:
        run_list = runs_data

    summaries = []
    max_replay_diff = 0.0
    n_nonfinite = 0
    for idx, cond in enumerate(run_list):
        rid = cond["run_id"]
        target = cond["target"]
        seed = int(cond["seed"])
        alpha = float(cond["alpha"])
        is_mech = cond["family"] == "mechanism"

        # Same initialization per seed across ALL conditions!
        b1t.set_seed(seed)
        model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))

        if is_mech:
            sc = cond["schedule"]
            bg_b = bg_scheds[seed][:80]
            dist_b = bg_b  # IDENTICAL block order for AA/BB/AB/BA!
            bg_st = st_q0
            n_upd = 80
            rec_steps = {40, 80}
        else:
            dl = cond["dist_level"]
            bg_b = bg_scheds[seed]
            dist_b = dist_scheds[f"{dl}__s{seed}"]
            if cond["direction"] == "q0_bg_q1_dist":
                bg_st, dist_st = st_q0, st_m0
            else:
                bg_st, dist_st = st_m0, st_q0
            n_upd = 120
            rec_steps = {40, 80, 120}

        # Per-block successive visit counter for mechanism schedules
        visit_cnt = collections.Counter()
        run_diag = {}
        for u in range(n_upd):
            model.train()
            b_bg = bg_b[u]
            b_d = dist_b[u]

            ai_bg = torch.from_numpy(bg_st["a_idx"][b_bg].reshape(-1)).to(device)
            vi_bg = torch.from_numpy(bg_st["v_idx"][b_bg].reshape(-1)).to(device)
            y_bg = torch.from_numpy(bg_st[target][b_bg].reshape(-1)).to(device)

            if is_mech:
                ai_list, vi_list, y_list = [], [], []
                for bi in b_d:
                    vn = visit_cnt[int(bi)]
                    visit_cnt[int(bi)] += 1
                    if sc == "AA": st_use = st_A
                    elif sc == "BB": st_use = st_B
                    elif sc == "AB": st_use = st_A if (vn % 2 == 0) else st_B
                    else: st_use = st_B if (vn % 2 == 0) else st_A
                    ai_list.append(st_use["a_idx"][bi])
                    vi_list.append(st_use["v_idx"][bi])
                    y_list.append(st_use[target][bi])
                ai_d = torch.from_numpy(np.concatenate(ai_list)).to(device)
                vi_d = torch.from_numpy(np.concatenate(vi_list)).to(device)
                y_d = torch.from_numpy(np.concatenate(y_list)).to(device)
            else:
                ai_d = torch.from_numpy(dist_st["a_idx"][b_d].reshape(-1)).to(device)
                vi_d = torch.from_numpy(dist_st["v_idx"][b_d].reshape(-1)).to(device)
                y_d = torch.from_numpy(dist_st[target][b_d].reshape(-1)).to(device)

            opt.zero_grad(set_to_none=True)
            loss = (1.0 - alpha) * F.cross_entropy(model(V_t[vi_bg], A_t[ai_bg]), y_bg) + alpha * F.cross_entropy(model(V_t[vi_d], A_t[ai_d]), y_d)
            if not torch.isfinite(loss):
                n_nonfinite += 1
            loss.backward()
            opt.step()

            step = u + 1
            if step in rec_steps:
                ckpt_path = os.path.join(CKPT_DIR, f"{rid}__u{step}.pt")
                if args.replay:
                    if step == 80:
                        saved = torch.load(ckpt_path, map_location="cpu")
                        for k_p, v_p in model.state_dict().items():
                            max_replay_diff = max(max_replay_diff, float(torch.max(torch.abs(v_p.detach().cpu() - saved["state_dict"][k_p]))))
                else:
                    # Fit-only diagnostics
                    bg_m = eval_blocks(model, V_t, A_t, bg_st, list(range(600)), target, device)
                    if is_mech:
                        d_m = eval_blocks(model, V_t, A_t, st_A if sc in ("AA", "AB") else st_B, list(range(600)), target, device)
                        unsel_m = None
                    else:
                        sel_list = sorted(dist_sel_sets[dl])
                        unsel_list = sorted(all_b600_idxs - dist_sel_sets[dl])
                        d_m = eval_blocks(model, V_t, A_t, dist_st, sel_list, target, device)
                        unsel_m = eval_blocks(model, V_t, A_t, dist_st, unsel_list, target, device) if unsel_list else None
                    run_diag[str(step)] = {"bg": bg_m, "dist": d_m, "unselected": unsel_m}
                    torch.save({
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "condition": cond,
                        "step": step,
                        "preprocessing_sha256": pre_sha,
                        "schedule_sha256": sched_sha,
                        "fit_diag": run_diag[str(step)],
                    }, ckpt_path)

        if not args.replay:
            summaries.append({"run_id": rid, "family": cond["family"], "diag_u80": run_diag["80"]})
        if (idx + 1) % 40 == 0 or (idx + 1) == len(run_list):
            print(f"  [{idx+1}/{len(run_list)}] {rid} (elapsed={time.time()-t0:.1f}s)", flush=True)

    if args.replay:
        rep_rcpt = {
            "schema_version": "paper_a_a3_11c1_replay_receipt_v1",
            "status": "A3_11C1_REPLAY_EXACT" if max_replay_diff == 0.0 else "A3_11C1_REPLAY_DRIFT",
            "n_replayed_runs": len(run_list),
            "max_param_abs_diff": max_replay_diff,
            "n_nonfinite": n_nonfinite,
        }
        out_rp = os.path.join(R, "A3_11C1_REPLAY_RECEIPT.json")
        json.dump(rep_rcpt, open(out_rp, "w"), indent=2, sort_keys=True)
        print(f"REPLAY {rep_rcpt['status']} max_param_abs_diff={max_replay_diff:.3e}")
        return

    # Compact aggregate fit summary across primary k levels at u80
    agg_u80 = {}
    for fam_key in ("k20_a0", "k20_a1", "k20_a2", "k200", "k600"):
        sub = [s["diag_u80"] for s in summaries if s["family"] == "primary" and f"__{fam_key}__" in s["run_id"]]
        uns = [x["unselected"]["acc"] for x in sub if x["unselected"] is not None]
        agg_u80[fam_key] = {
            "n_runs": len(sub),
            "mean_bg_acc": float(np.mean([x["bg"]["acc"] for x in sub])),
            "mean_dist_acc": float(np.mean([x["dist"]["acc"] for x in sub])),
            "mean_unselected_fit_acc": float(np.mean(uns)) if uns else None,
        }
    for sc in ("AA", "BB", "AB", "BA"):
        sub = [s["diag_u80"] for s in summaries if s["family"] == "mechanism" and f"mech__{sc}__" in s["run_id"]]
        agg_u80[f"mech_{sc}"] = {
            "n_runs": len(sub),
            "mean_bg_acc": float(np.mean([x["bg"]["acc"] for x in sub])),
            "mean_dist_acc": float(np.mean([x["dist"]["acc"] for x in sub])),
        }

    rcpt = {
        "schema_version": "paper_a_a3_11c1_train_receipt_v1",
        "status": "A3_11C1_TRAIN_COMPLETE",
        "date": "2026-12-30",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "n_primary_runs": 200,
        "n_mechanism_runs": 40,
        "n_total_runs": len(summaries),
        "n_checkpoints_saved": 200 * 3 + 40 * 2,
        "n_nonfinite": n_nonfinite,
        "preprocessing_sha256": pre_sha,
        "schedule_sha256": sched_sha,
        "fit_u80_summary": agg_u80,
    }
    out_r = os.path.join(R, "A3_11C1_TRAIN_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (elapsed={rcpt['elapsed_s']}s, ckpts={rcpt['n_checkpoints_saved']}, nonfinite={n_nonfinite})")


if __name__ == "__main__":
    main()
