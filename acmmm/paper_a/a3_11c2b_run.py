"""A3-11C2B — Exploratory development transfer + common-support E = B600\\B200 verification.

140 runs (120 alpha in {0.10, 0.50} + 20 alpha=0.0) x 480 uninterrupted updates = 1,120 snapshots.
ZERO sealed evaluation access, ZERO downloads, ZERO extraction.
Verifies C1 alpha=0.10 parameter parity & C2A trajectory parity before reporting dev results.
Persists private weights (u80/u480 checkpoints + dev logits for ALL 1,120 snapshots).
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
C2B = os.path.join(DATA, "paper_a-a3_11c2b")
CKPT_C1 = os.path.join(C1, "checkpoints")
CKPT_C2B = os.path.join(C2B, "checkpoints")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
SCHED_EXT = os.path.join(C2A, "extended_schedules_480_v1.npz")
PROTO_PATH = os.path.join(P, "A3_11C2B_FROZEN_PROTOCOL.json")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
K_LEVELS = ["k20_a0", "k200", "k600"]
ALPHAS = [0.10, 0.50]
RECORD_STEPS = [20, 40, 80, 120, 160, 240, 320, 480]
N_UPDATES = 480


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def roc_auc_indep(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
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


def dev_metrics(s: np.ndarray, y: np.ndarray, comp_y: np.ndarray, spks: np.ndarray) -> tuple[dict, dict]:
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    comp_y = np.asarray(comp_y, dtype=np.float64)
    p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
    pred = (s >= 0.0).astype(np.float64)
    nll_v = np.logaddexp(0.0, s) - y * s
    per_spk = {}
    aucs, accs, nlls, us, cags = [], [], [], [], []
    for sp in sorted(set(str(x) for x in spks), key=lambda x: int(x[1:])):
        m = np.array([str(x) == sp for x in spks])
        auc = roc_auc_indep(y[m], s[m])
        acc = float(np.mean(pred[m] == y[m]))
        nll = float(np.mean(nll_v[m]))
        u = float(math.log(2.0) - nll)
        cag = float(np.mean(pred[m] == comp_y[m]))
        per_spk[sp] = {"acc": acc, "auroc": auc, "nll": nll, "u": u, "comp_agree": cag}
        aucs.append(auc); accs.append(acc); nlls.append(nll); us.append(u); cags.append(cag)
    macro = {
        "acc": float(np.mean(accs)),
        "auroc": float(np.mean(aucs)),
        "nll": float(np.mean(nlls)),
        "u": float(np.mean(us)),
        "signed_margin": float(np.mean((2.0 * y - 1.0) * s)),
        "confidence": float(np.mean(np.maximum(p, 1.0 - p))),
        "comp_agree": float(np.mean(cags)),
    }
    return macro, per_spk


def build_stream_with_spk(blks: list[dict], raw_media: dict, feat_idx: dict, mode: str) -> dict:
    n = len(blks)
    ai = np.zeros((n, 16), dtype=np.int64)
    vi = np.zeros((n, 16), dtype=np.int64)
    yc = np.zeros((n, 16), dtype=np.int64)
    yk = np.zeros((n, 16), dtype=np.int64)
    sp = np.empty((n, 16), dtype="U8")
    for bi, blk in enumerate(blks):
        c0, c1 = blk["cmd_pair"]; k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        if mode == "q0":
            pairs = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)]
        else:
            pairs = [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3), (0, 2), (1, 3)) for ri in (0, 1)]
        ri = 0
        for ra, rv in pairs:
            for xa, xv in ((ra, rv), (rv, ra)):
                ai[bi, ri] = feat_idx[(xa["spk"], xa["code"])]
                vi[bi, ri] = feat_idx[(xv["spk"], xv["code"])]
                yc[bi, ri] = int(xa["cmd"] != xv["cmd"])
                yk[bi, ri] = int(xa["col"] != xv["col"])
                sp[bi, ri] = blk["spk"]
                ri += 1
    return {"a_idx": ai, "v_idx": vi, "cmd_mismatch": yc, "col_mismatch": yk, "spk": sp}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_C2B, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    sched_ext = np.load(SCHED_EXT, allow_pickle=False)
    c2a_full = list(csv.DictReader(open(os.path.join(P, "A3_11C2A_TRAJ_FULL.csv"))))
    c2a_map = {
        (r["dl"], float(r["alpha"]), r["target"], r["direction"], int(r["seed"]), int(r["step"])): r
        for r in c2a_full
    }

    feat_sha = sha256_file(FEAT_B5A)
    sched_sha = sha256_file(SCHED_EXT)

    spks_arr, codes_arr = fb5["spks"], fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600 = man["inventories"]["B600"]
    b200 = man["inventories"]["B200"]
    dev_blks = man["dev_blocks"]
    eval10 = set(man["sealed_eval_speakers"])
    assert set(b["spk"] for b in dev_blks).isdisjoint(eval10)

    # Fit-only B600 preprocessing (persisted privately)
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    rm600 = np.array([(str(s), str(c)) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    a_mu, a_sd = A_raw[rm600].mean(0, keepdims=True), A_raw[rm600].std(0, keepdims=True) + 1e-6
    _, _, Vt = np.linalg.svd(((A_raw[rm600] - a_mu) / a_sd).astype(np.float64), full_matrices=False)
    A_f = (((A_raw - a_mu) / a_sd).astype(np.float64) @ Vt[:128].T).astype(np.float32)
    v_mu, v_sd = V_raw[rm600].mean(0, keepdims=True), V_raw[rm600].std(0, keepdims=True) + 1e-6
    V_f = ((V_raw - v_mu) / v_sd).astype(np.float32)
    A_t, V_t = torch.from_numpy(A_f).to(device), torch.from_numpy(V_f).to(device)

    st_q0_f = build_stream_with_spk(b600, raw_media, feat_idx, "q0")
    st_q1_f = build_stream_with_spk(b600, raw_media, feat_idx, "q1_M0")
    st_q0_d = build_stream_with_spk(dev_blks, raw_media, feat_idx, "q0")
    st_q1_d = build_stream_with_spk(dev_blks, raw_media, feat_idx, "q1_M0")

    # Common support E = B600 \ B200 (400 blocks)
    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b200_sigs = {blk_sig(b) for b in b200}
    E_idxs = np.array([i for i, b in enumerate(b600) if blk_sig(b) not in b200_sigs], dtype=np.int64)
    k20_idxs = set(sched_ext["dist__k20_a0__s42"][:80].reshape(-1).tolist())
    k200_idxs = set(sched_ext["dist__k200__s42"][:80].reshape(-1).tolist())
    assert len(E_idxs) == 400
    assert len(set(E_idxs.tolist()) & k20_idxs) == 0
    assert len(set(E_idxs.tolist()) & k200_idxs) == 0

    bg_scheds = {sd: sched_ext[f"bg__s{sd}"] for sd in SEEDS}
    dist_scheds = {k[6:]: sched_ext[k] for k in sched_ext.files if k.startswith("dist__")}

    # Exact 140 runs: 120 alpha in {0.10, 0.50} + 20 alpha=0.0
    run_specs = [
        {"dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t}
        for dl in K_LEVELS for a in ALPHAS for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ] + [
        {"dl": "alpha0_ctrl", "alpha": 0.0, "direction": d, "seed": sd, "target": t}
        for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    assert len(run_specs) == 140

    all600 = np.arange(600, dtype=np.int64)
    all18 = np.arange(18, dtype=np.int64)
    e_rows = []
    dev_rows = []
    dev_spk_u480 = []
    saved_dev_logits = {}
    max_c1_diff = 0.0
    max_c2a_diff = 0.0
    rec_set = set(RECORD_STEPS)

    def fwd_scores(model, st, idxs):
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
        bg_b = bg_scheds[sd]
        d_b = None if is_a0 else dist_scheds[f"{dl}__s{sd}"]
        rid = f"{dl}__a{a}__{t}__{d}__s{sd}"

        b1t.set_seed(sd)
        model = b2t.make_asym_model("FUSE2", d_v=768, d_a=128, h=64).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))

        for u in range(N_UPDATES):
            model.train()
            b_bg = bg_b[u]
            ai_bg = torch.from_numpy(bg_st_f["a_idx"][b_bg].reshape(-1)).to(device)
            vi_bg = torch.from_numpy(bg_st_f["v_idx"][b_bg].reshape(-1)).to(device)
            y_bg = torch.from_numpy(bg_st_f[t][b_bg].reshape(-1)).to(device)
            opt.zero_grad(set_to_none=True)
            if is_a0:
                loss = F.cross_entropy(model(V_t[vi_bg], A_t[ai_bg]), y_bg)
            else:
                b_d = d_b[u]
                ai_d = torch.from_numpy(d_st_f["a_idx"][b_d].reshape(-1)).to(device)
                vi_d = torch.from_numpy(d_st_f["v_idx"][b_d].reshape(-1)).to(device)
                y_d = torch.from_numpy(d_st_f[t][b_d].reshape(-1)).to(device)
                loss = (1.0 - a) * F.cross_entropy(model(V_t[vi_bg], A_t[ai_bg]), y_bg) + a * F.cross_entropy(model(V_t[vi_d], A_t[ai_d]), y_d)
            loss.backward()
            opt.step()

            step = u + 1
            if step not in rec_set:
                continue

            model.eval()
            if (not is_a0) and a == 0.10 and step in (40, 80, 120):
                ck1 = torch.load(os.path.join(CKPT_C1, f"pri__{dl}__{t}__{d}__a0.1_s{sd}__u{step}.pt"), map_location="cpu")
                for kp, vp in model.state_dict().items():
                    max_c1_diff = max(max_c1_diff, float(torch.max(torch.abs(vp.detach().cpu() - ck1["state_dict"][kp]))))

            # Fit E = B600 \ B200 (400 blocks) + C2A parity check
            s_fit_bg = fwd_scores(model, bg_st_f, all600)
            s_fit_com = fwd_scores(model, d_st_f, all600)
            fit_bg_acc = float(np.mean((s_fit_bg >= 0.0) == (bg_st_f[t][all600].reshape(-1) >= 0.5)))
            fit_com_acc = float(np.mean((s_fit_com >= 0.0) == (d_st_f[t][all600].reshape(-1) >= 0.5)))
            c2a_r = c2a_map[(dl, a, t, d, sd, step)]
            max_c2a_diff = max(max_c2a_diff, abs(fit_bg_acc - float(c2a_r["bg_acc"])), abs(fit_com_acc - float(c2a_r["common_dist_acc"])))

            s_E = fwd_scores(model, d_st_f, E_idxs)
            y_E = d_st_f[t][E_idxs].reshape(-1)
            e_acc = float(np.mean((s_E >= 0.0) == (y_E >= 0.5)))
            e_rows.append({
                "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "e_status": ("trained" if dl == "k600" else "unseen_dist"),
                "e_acc": e_acc, "fit_bg_acc": fit_bg_acc, "fit_common_dist_acc": fit_com_acc,
            })

            # Dev evaluation: bg, dist, full crossed
            s_d_bg = fwd_scores(model, bg_st_d, all18)
            s_d_dist = fwd_scores(model, d_st_d, all18)
            y_d_bg = bg_st_d[t][all18].reshape(-1)
            y_d_dist = d_st_d[t][all18].reshape(-1)
            oy_d_bg = bg_st_d[other][all18].reshape(-1)
            oy_d_dist = d_st_d[other][all18].reshape(-1)
            sp_d_bg = bg_st_d["spk"][all18].reshape(-1)
            sp_d_dist = d_st_d["spk"][all18].reshape(-1)
            comp_bg = oy_d_bg if bg_q0 else (1 - oy_d_bg)
            comp_dist = oy_d_dist if bg_q0 else (1 - oy_d_dist)

            m_bg, p_bg = dev_metrics(s_d_bg, y_d_bg, comp_bg, sp_d_bg)
            m_dist, p_dist = dev_metrics(s_d_dist, y_d_dist, comp_dist, sp_d_dist)
            m_full, _ = dev_metrics(
                np.concatenate([s_d_bg, s_d_dist]),
                np.concatenate([y_d_bg, y_d_dist]),
                np.concatenate([comp_bg, comp_dist]),
                np.concatenate([sp_d_bg, sp_d_dist]),
            )

            saved_dev_logits[f"{rid}__u{step}__bg"] = s_d_bg
            saved_dev_logits[f"{rid}__u{step}__dist"] = s_d_dist

            dev_rows.append({
                "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "step": step,
                "dev_bg_acc": m_bg["acc"], "dev_bg_u": m_bg["u"], "dev_bg_auroc": m_bg["auroc"],
                "dev_dist_acc": m_dist["acc"], "dev_dist_u": m_dist["u"], "dev_dist_auroc": m_dist["auroc"],
                "dev_dist_nll": m_dist["nll"], "dev_dist_comp_agree": m_dist["comp_agree"],
                "dev_full_acc": m_full["acc"], "dev_full_u": m_full["u"],
                "fit_minus_dev_dist_acc": fit_com_acc - m_dist["acc"],
            })

            if step == 480:
                for sp in ("s13", "s18", "s28"):
                    dev_spk_u480.append({
                        "dl": dl, "alpha": a, "target": t, "direction": d, "seed": sd, "spk": sp,
                        "bg_acc": p_bg[sp]["acc"], "dist_acc": p_dist[sp]["acc"], "dist_auroc": p_dist[sp]["auroc"], "dist_u": p_dist[sp]["u"],
                    })
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "spec": spec, "step": 480, "feat_sha256": feat_sha, "sched_sha256": sched_sha}, os.path.join(CKPT_C2B, f"{rid}__u480.pt"))

        if (ri + 1) % 35 == 0 or (ri + 1) == len(run_specs):
            print(f"  [{ri+1}/140] {rid} (elapsed={time.time()-t0:.1f}s)", flush=True)

    # Save private logits & public CSVs
    logits_path = os.path.join(C2B, "dev_logits_c2b_private.npz")
    np.savez_compressed(logits_path, **saved_dev_logits)
    logits_sha = sha256_file(logits_path)

    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(P, "A3_11C2B_E_COMMON.csv"), e_rows)
    write_csv(os.path.join(P, "A3_11C2B_DEV_TRAJ.csv"), dev_rows)
    write_csv(os.path.join(P, "A3_11C2B_DEV_PER_SPEAKER_U480.csv"), dev_spk_u480)

    # Exact E contrasts for cmd_mismatch at u480
    e_cmd_u480 = {}
    for a in (0.10, 0.50):
        e20 = float(np.mean([r["e_acc"] for r in e_rows if r["dl"] == "k20_a0" and r["alpha"] == a and r["target"] == "cmd_mismatch" and r["step"] == 480]))
        e200 = float(np.mean([r["e_acc"] for r in e_rows if r["dl"] == "k200" and r["alpha"] == a and r["target"] == "cmd_mismatch" and r["step"] == 480]))
        e600 = float(np.mean([r["e_acc"] for r in e_rows if r["dl"] == "k600" and r["alpha"] == a and r["target"] == "cmd_mismatch" and r["step"] == 480]))
        e_cmd_u480[f"alpha_{a}"] = {"k20_e_acc": e20, "k200_e_acc": e200, "k600_e_acc_trained": e600, "k200_minus_k20_pp": (e200 - e20) * 100.0}

    # Compact headline dev table at u80 & u480 (target-separated!)
    dev_sum = {}
    for dl in K_LEVELS + ["alpha0_ctrl"]:
        al = [0.0] if dl == "alpha0_ctrl" else ALPHAS
        for a in al:
            for t in TARGETS:
                for st in (80, 480):
                    sub = [r for r in dev_rows if r["dl"] == dl and r["alpha"] == a and r["target"] == t and r["step"] == st]
                    dev_sum[f"{dl}__a{a}__{t}__u{st}"] = {
                        "dev_bg_acc": float(np.mean([r["dev_bg_acc"] for r in sub])),
                        "dev_dist_acc": float(np.mean([r["dev_dist_acc"] for r in sub])),
                        "dev_dist_auroc": float(np.mean([r["dev_dist_auroc"] for r in sub])),
                        "dev_dist_u": float(np.mean([r["dev_dist_u"] for r in sub])),
                    }

    rcpt = {
        "schema_version": "paper_a_a3_11c2b_receipt_v1",
        "status": "A3_11C2B_COMPLETE",
        "classification": "EXPLORATORY_DEV_TRANSFER",
        "date": "2026-12-30",
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "dev_logits_sha256": logits_sha,
        "n_runs": 140,
        "n_snapshots": 1120,
        "max_c1_alpha010_param_parity_diff": max_c1_diff,
        "max_c2a_metric_parity_diff": max_c2a_diff,
        "e_cmd_u480_contrasts": e_cmd_u480,
        "dev_summary_u80_u480": dev_sum,
    }
    out_r = os.path.join(R, "A3_11C2B_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (elapsed={rcpt['elapsed_s']}s, c1_diff={max_c1_diff:.2e}, c2a_diff={max_c2a_diff:.2e})")


if __name__ == "__main__":
    main()
