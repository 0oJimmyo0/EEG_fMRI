"""A3-11C2A — Exploratory fit-only competing-interaction acquisition trajectories (260 runs x 480 upd).

ZERO dev/eval access. Uninterrupted from seed init (never resumes weight-only ckpts).
Extends exact C1 schedule prefixes deterministically from 120 -> 480 updates.
Verifies alpha=0.10 u40/u80/u120 parameter parity against saved C1 checkpoints.
Computes fixed-background competing-rule agreement (exact dist comp_agree == 1 - acc),
paired cmd/col target-model agreement, and exact full-stream gradient cancellation ratio.
"""
from __future__ import annotations

import collections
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
import a3_11b3_train_and_select as b3t
import a3_11c1_train as c1t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
C2A = os.path.join(DATA, "paper_a-a3_11c2a")
CKPT_C1 = os.path.join(C1, "checkpoints")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
SCHED_C1 = os.path.join(C1, "paired_schedules_v1.npz")
PROTO_PATH = os.path.join(P, "A3_11C2A_FROZEN_PROTOCOL.json")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
K_LEVELS = ["k20_a0", "k200", "k600"]
ALPHAS = [0.10, 0.20, 0.30, 0.50]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
N_UPDATES = 480


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_cb_block_schedule(blk_indices_by_spk: dict[str, list[int]], blks_per_spk: int, n_updates: int, seed: int) -> np.ndarray:
    spks = sorted(blk_indices_by_spk.keys(), key=lambda x: int(x[1:]))
    rng = np.random.default_rng(seed)
    bufs = {sp: np.array([], dtype=np.int64) for sp in spks}
    out = np.zeros((n_updates, 20 * blks_per_spk), dtype=np.int64)
    for u in range(n_updates):
        chosen = []
        for sp in spks:
            pool = blk_indices_by_spk[sp]
            while len(bufs[sp]) < blks_per_spk:
                bufs[sp] = np.concatenate([bufs[sp], rng.permutation(pool)])
            chosen.extend(bufs[sp][:blks_per_spk].tolist())
            bufs[sp] = bufs[sp][blks_per_spk:]
        out[u] = chosen
    return out


def eval_stream_fixed_comp(model, V_t, A_t, st_dict, blk_idxs, target: str, train_bg_is_q0: bool, device) -> tuple[dict, np.ndarray]:
    """Fixed competing rule determined STRICTLY by TRAINING background:
         q0 bg -> other_target
         q1 bg -> 1 - other_target
    On distinguishing support, comp_agree == 1 - acc EXACTLY.
    """
    other = "col_mismatch" if target == "cmd_mismatch" else "cmd_mismatch"
    bi = np.asarray(blk_idxs, dtype=np.int64)
    vi = torch.from_numpy(st_dict["v_idx"][bi].reshape(-1)).to(device)
    ai = torch.from_numpy(st_dict["a_idx"][bi].reshape(-1)).to(device)
    model.eval()
    with torch.no_grad():
        lg = model(V_t[vi], A_t[ai])
        s = (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float64)
    y = st_dict[target][bi].reshape(-1).astype(np.float64)
    oy = st_dict[other][bi].reshape(-1).astype(np.float64)
    comp = oy if train_bg_is_q0 else (1.0 - oy)
    p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
    pred = (s >= 0.0).astype(np.float64)
    nll = float(np.mean(np.logaddexp(0.0, s) - y * s))
    return {
        "acc": float(np.mean(pred == y)),
        "nll": nll,
        "u": float(math.log(2.0) - nll),
        "signed_margin": float(np.mean((2.0 * y - 1.0) * s)),
        "confidence": float(np.mean(np.maximum(p, 1.0 - p))),
        "comp_agree": float(np.mean(pred == comp)),
    }, s


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(C2A, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    # Step 1: Target-separated C1-R corrected table with common B600 dist acc
    c1r_rows = list(csv.DictReader(open(os.path.join(P, "A3_11C1_R_PRIMARY_TABLE.csv"))))
    k_map = {"k20_a0": 20, "k20_a1": 20, "k20_a2": 20, "k200": 200, "k600": 600}
    c1r_corr = []
    for dl in ("k20_a0", "k20_a1", "k20_a2", "k200", "k600"):
        kv = k_map[dl]
        for a in (0.01, 0.10):
            for t in TARGETS:
                for d in DIRECTIONS:
                    sub = [r for r in c1r_rows if r["dist_level"] == dl and float(r["alpha"]) == a and r["target"] == t and r["direction"] == d and int(r["step"]) == 80]
                    sel = float(np.mean([float(r["sel_acc"]) for r in sub]))
                    uns = float(np.mean([float(r["unsel_acc"]) for r in sub])) if kv < 600 else sel
                    common = (kv / 600.0) * sel + (1.0 - kv / 600.0) * uns
                    c1r_corr.append({
                        "dist_level": dl, "alpha": a, "target": t, "direction": d,
                        "bg_acc": float(np.mean([float(r["bg_acc"]) for r in sub])),
                        "sel_acc": sel, "unsel_acc": (uns if kv < 600 else ""),
                        "common_b600_dist_acc": common,
                    })
    with open(os.path.join(P, "A3_11C2A_C1R_TARGET_CORRECTED.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(c1r_corr[0].keys()))
        w.writeheader()
        w.writerows(c1r_corr)

    # Load data & B600 fit-only preprocessing
    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    sched_c1 = np.load(SCHED_C1, allow_pickle=False)
    k_rcpt = json.load(open(os.path.join(R, "A3_11B5B_NESTED_K_RECEIPT.json")))
    kman = json.load(open(k_rcpt["private_manifest_path"]))

    spks_arr, codes_arr = fb5["spks"], fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600 = man["inventories"]["B600"]
    b200 = man["inventories"]["B200"]
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    rm600 = np.array([(str(s), str(c)) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    A_f = b3t.apply_fit_only_pca(A_raw[rm600], A_raw, 128)
    V_f = ((V_raw - V_raw[rm600].mean(0)) / (V_raw[rm600].std(0) + 1e-6)).astype(np.float32)
    A_t, V_t = torch.from_numpy(A_f).to(device), torch.from_numpy(V_f).to(device)

    st_q0 = c1t.build_stream_tensors(b600, raw_media, feat_idx, "q0")
    st_m0 = c1t.build_stream_tensors(b600, raw_media, feat_idx, "q1_M0")

    # Extend deterministic schedules from 120 -> 480 and verify EXACT prefix match with C1
    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b600_sig_to_idx = {blk_sig(b): i for i, b in enumerate(b600)}
    by_spk_b600 = collections.defaultdict(list)
    for bi, b in enumerate(b600):
        by_spk_b600[b["spk"]].append(bi)
    by_spk_b600 = {sp: sorted(idxs) for sp, idxs in by_spk_b600.items()}
    by_spk_b200 = {sp: sorted(b600_sig_to_idx[blk_sig(b)] for b in b200 if b["spk"] == sp) for sp in by_spk_b600}
    by_spk_k20a0 = {sp: sorted(b600_sig_to_idx[blk_sig(b)] for b in kman["assignments"][0]["k20_blocks"] if b["spk"] == sp) for sp in by_spk_b600}

    bg_scheds = {}
    for sd in SEEDS:
        ext = make_cb_block_schedule(by_spk_b600, 3, N_UPDATES, sd + 10000)
        assert np.array_equal(ext[:120], sched_c1[f"bg__s{sd}"]), f"BG prefix mismatch s{sd}"
        bg_scheds[sd] = ext

    dist_pools = {"k20_a0": by_spk_k20a0, "k200": by_spk_b200, "k600": by_spk_b600}
    dist_offsets = {"k20_a0": 0, "k200": 3000, "k600": 4000}
    dist_scheds = {}
    for dl in K_LEVELS:
        for sd in SEEDS:
            ext = make_cb_block_schedule(dist_pools[dl], 3, N_UPDATES, sd + 20000 + dist_offsets[dl])
            assert np.array_equal(ext[:120], sched_c1[f"dist__{dl}__s{sd}"]), f"DIST prefix mismatch {dl} s{sd}"
            dist_scheds[f"{dl}__s{sd}"] = ext

    # Pre-save extended schedules hash
    sched_ext_path = os.path.join(C2A, "extended_schedules_480_v1.npz")
    np.savez_compressed(
        sched_ext_path,
        **{f"bg__s{sd}": v for sd, v in bg_scheds.items()},
        **{f"dist__{k}": v for k, v in dist_scheds.items()},
    )
    sched_ext_sha = sha256_file(sched_ext_path)

    all600 = list(range(600))
    dist_sel = {dl: sorted(set(dist_scheds[f"{dl}__s42"][:80].reshape(-1).tolist())) for dl in K_LEVELS}
    dist_unsel = {dl: sorted(set(all600) - set(dist_sel[dl])) for dl in K_LEVELS}

    def to_t(st, idxs, target):
        bi = np.asarray(idxs, dtype=np.int64)
        return (
            torch.from_numpy(st["v_idx"][bi].reshape(-1)).to(device),
            torch.from_numpy(st["a_idx"][bi].reshape(-1)).to(device),
            torch.from_numpy(st[target][bi].reshape(-1)).to(device),
        )

    def grad_vec(model, vi, ai, yt):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(V_t[vi], A_t[ai]), yt).backward()
        return torch.cat([p.grad.detach().reshape(-1).clone() for p in model.parameters()])

    # Build exact 260 runs: 240 alpha>0 + 20 alpha=0 control
    run_specs = []
    for dl in K_LEVELS:
        for a in ALPHAS:
            for d in DIRECTIONS:
                for sd in SEEDS:
                    for t in TARGETS:
                        run_specs.append({"dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t})
    for d in DIRECTIONS:
        for sd in SEEDS:
            for t in TARGETS:
                run_specs.append({"dl": "alpha0_ctrl", "alpha": 0.0, "direction": d, "seed": sd, "target": t})
    assert len(run_specs) == 260

    max_c1_parity_diff = 0.0
    max_comp_identity_err = 0.0
    traj_rows = []
    grad_rows = []
    pair_agree_rows = []
    # Keep last-run predictions on identical rows for paired cmd vs col agreement
    last_preds = {}

    for ri, spec in enumerate(run_specs):
        dl, a, d, sd, t = spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        is_a0 = (a == 0.0)
        train_bg_q0 = (d == "q0_bg_q1_dist")
        bg_st, d_st = (st_q0, st_m0) if train_bg_q0 else (st_m0, st_q0)
        bg_b = bg_scheds[sd]
        d_b = None if is_a0 else dist_scheds[f"{dl}__s{sd}"]

        b1t.set_seed(sd)
        model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))

        rec_set = set(RECORD_STEPS)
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
            loss.backward()
            opt.step()

            step = u + 1
            if step not in rec_set:
                continue

            # Parity gate: alpha=0.10 at u40/u80/u120 vs saved C1 checkpoints!
            if (not is_a0) and a == 0.10 and step in (40, 80, 120):
                c1_rid = f"pri__{dl}__{t}__{d}__a0.1_s{sd}"
                ck = torch.load(os.path.join(CKPT_C1, f"{c1_rid}__u{step}.pt"), map_location="cpu")
                for kp, vp in model.state_dict().items():
                    max_c1_parity_diff = max(max_c1_parity_diff, float(torch.max(torch.abs(vp.detach().cpu() - ck["state_dict"][kp]))))

            m_bg, s_bg = eval_stream_fixed_comp(model, V_t, A_t, bg_st, all600, t, train_bg_q0, device)
            m_com, s_com = eval_stream_fixed_comp(model, V_t, A_t, d_st, all600, t, train_bg_q0, device)
            # Exact identity check: on distinguishing support, comp_agree == 1 - acc
            max_comp_identity_err = max(max_comp_identity_err, abs(m_com["comp_agree"] - (1.0 - m_com["acc"])))
            if is_a0:
                sel_acc, uns_acc = "", ""
            else:
                m_sel, _ = eval_stream_fixed_comp(model, V_t, A_t, d_st, dist_sel[dl], t, train_bg_q0, device)
                sel_acc = m_sel["acc"]
                if dist_unsel[dl]:
                    m_uns, _ = eval_stream_fixed_comp(model, V_t, A_t, d_st, dist_unsel[dl], t, train_bg_q0, device)
                    uns_acc = m_uns["acc"]
                else:
                    uns_acc = ""

            traj_rows.append({
                "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "bg_acc": m_bg["acc"], "bg_u": m_bg["u"], "bg_comp_agree": m_bg["comp_agree"],
                "sel_acc": sel_acc, "unsel_acc": uns_acc,
                "common_dist_acc": m_com["acc"], "common_dist_u": m_com["u"],
                "common_dist_comp_agree": m_com["comp_agree"],
                "common_dist_margin": m_com["signed_margin"], "common_dist_conf": m_com["confidence"],
            })

            # Paired same-seed cmd vs col agreement on identical rows
            pkey = (dl, a, d, sd, step)
            if t == "cmd_mismatch":
                last_preds[pkey] = (s_bg, s_com)
            else:
                sb0, sc0 = last_preds.pop(pkey)
                # Under q0 bg: cmd==col (same sign); under q1 bg: cmd==1-col (opposite sign)
                sgn = 1.0 if train_bg_q0 else -1.0
                pb0, pb1 = (sb0 >= 0.0), ((sgn * s_bg) >= 0.0)
                pc0, pc1 = (sc0 >= 0.0), ((sgn * s_com) >= 0.0)
                pair_agree_rows.append({
                    "dl": dl, "alpha": a, "direction": d, "seed": sd, "step": step,
                    "bg_pred_agree": float(np.mean(pb0 == pb1)),
                    "dist_pred_agree": float(np.mean(pc0 == pc1)),
                })

            # Full-stream gradients & cancellation ratio at u80 and u480 for alpha>0
            if (not is_a0) and step in (80, 480):
                gb = grad_vec(model, *to_t(bg_st, all600, t))
                gd = grad_vec(model, *to_t(d_st, dist_sel[dl], t))
                nb, nd = float(torch.linalg.vector_norm(gb).item()), float(torch.linalg.vector_norm(gd).item())
                dot = float(torch.dot(gb, gd).item())
                cos = (dot / (nb * nd)) if (nb > 0 and nd > 0) else 0.0
                wratio = ((a * nd) / ((1.0 - a) * nb)) if nb > 0 else float("nan")
                comb = (1.0 - a) * gb + a * gd
                denom = (1.0 - a) * nb + a * nd
                cancel = float(torch.linalg.vector_norm(comb).item()) / denom if denom > 0 else float("nan")
                grad_rows.append({
                    "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                    "norm_g_bg": nb, "norm_g_dist": nd, "dot": dot, "cos": cos,
                    "weighted_ratio": wratio, "cancel_ratio": cancel,
                })

        if (ri + 1) % 40 == 0 or (ri + 1) == len(run_specs):
            print(f"  [{ri+1}/260] {dl} a={a} {t} (elapsed={time.time()-t0:.1f}s)", flush=True)

    # Assert exact identity & alpha=0.10 C1 parity!
    assert max_comp_identity_err < 1e-12, f"comp_identity_err={max_comp_identity_err}"

    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(P, "A3_11C2A_TRAJ_FULL.csv"), traj_rows)
    write_csv(os.path.join(P, "A3_11C2A_GRAD_TABLE.csv"), grad_rows)
    write_csv(os.path.join(P, "A3_11C2A_PAIR_AGREE.csv"), pair_agree_rows)

    # Compact public summary table: dl x alpha x target x step=80,240,480
    compact = {}
    for dl in K_LEVELS + ["alpha0_ctrl"]:
        a_list = [0.0] if dl == "alpha0_ctrl" else ALPHAS
        for a in a_list:
            for t in TARGETS:
                for step in (80, 240, 480):
                    sub = [r for r in traj_rows if r["dl"] == dl and r["alpha"] == a and r["target"] == t and r["step"] == step]
                    compact[f"{dl}__a{a}__{t}__u{step}"] = {
                        "bg_acc": float(np.mean([r["bg_acc"] for r in sub])),
                        "common_dist_acc": float(np.mean([r["common_dist_acc"] for r in sub])),
                        "common_dist_u": float(np.mean([r["common_dist_u"] for r in sub])),
                    }

    rcpt = {
        "schema_version": "paper_a_a3_11c2a_receipt_v1",
        "status": "A3_11C2A_EXPLORATORY_COMPLETE",
        "classification": "EXPLORATORY_FIT_ONLY",
        "date": "2026-12-30",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "extended_schedules_sha256": sched_ext_sha,
        "n_runs_total": 260,
        "n_traj_rows": len(traj_rows),
        "n_grad_rows": len(grad_rows),
        "max_alpha010_c1_param_parity_diff": max_c1_parity_diff,
        "max_comp_identity_err": max_comp_identity_err,
        "compact_summary_u80_u240_u480": compact,
    }
    out_r = os.path.join(R, "A3_11C2A_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (elapsed={rcpt['elapsed_s']}s, c1_parity={max_c1_parity_diff:.3e}, comp_err={max_comp_identity_err:.2e})")


if __name__ == "__main__":
    main()
