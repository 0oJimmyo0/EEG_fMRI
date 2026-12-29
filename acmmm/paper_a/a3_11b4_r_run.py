"""A3-11B4-R — Implementation correction, 2x2 factorial, B480 trajectories, and LOSO OOF temperature.

Cached B4 features only (acmmm-data/paper_a-a3_11b4/features/b4_all_features_private.npz).
Existing 6 fit + 3 dev speakers (10 eval sealed). Seeds [42, 1027, 3407, 67, 666].
Preserves all historical B0–B4 artifacts unmodified.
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
from scipy.optimize import minimize_scalar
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
import a3_11b4_train as b4t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
B4R = os.path.join(DATA, "paper_a-a3_11b4_r")
RUNS_B4R = os.path.join(B4R, "runs")
MAN_PATH = os.path.join(B4, "nested_inventories_b4_v1.json")
FEAT_B4_PATH = os.path.join(B4, "features", "b4_all_features_private.npz")
PROTO_PATH = os.path.join(P, "A3_11B4_R_FROZEN_PROTOCOL.json")

BUDGETS = ["B60", "B120", "B240", "B480"]
TARGETS = ["cmd_mismatch", "col_mismatch"]
SEEDS = [42, 1027, 3407, 67, 666]
TRAJ_STEPS = [10, 20, 40, 80, 120, 160]
FIXED_UPDATES = 160
BATCH_SIZE = 1920
NLL_EPS = 1e-12


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_sup_with_block(blks: list[dict], raw_media: dict, feat_idx: dict) -> dict:
    rows = []
    for bi, blk in enumerate(blks):
        q0, q1 = r3.make_supports(blk, raw_media)
        assert len(q0) + len(q1) == 32
        for r in q0 + q1:
            ak = (r["audio"]["spk"], r["audio"]["code"])
            vk = (r["video"]["spk"], r["video"]["code"])
            rows.append({
                "blk_id": bi,
                "spk": r["audio"]["spk"],
                "state": r["state"],
                "a_idx": feat_idx[ak],
                "v_idx": feat_idx[vk],
                "cmd_mismatch": int(r["audio"]["cmd"] != r["video"]["cmd"]),
                "col_mismatch": int(r["audio"]["col"] != r["video"]["col"]),
            })
    return {
        "blk_id": np.array([x["blk_id"] for x in rows], dtype=np.int64),
        "spk": np.array([x["spk"] for x in rows]),
        "state": np.array([x["state"] for x in rows]),
        "a_idx": np.array([x["a_idx"] for x in rows], dtype=np.int64),
        "v_idx": np.array([x["v_idx"] for x in rows], dtype=np.int64),
        "cmd_mismatch": np.array([x["cmd_mismatch"] for x in rows], dtype=np.int64),
        "col_mismatch": np.array([x["col_mismatch"] for x in rows], dtype=np.int64),
    }


def make_complete_block_batches(n_blocks: int, blk_spks: list[str], n_updates: int, seed: int) -> tuple[list[np.ndarray], dict]:
    """Exact complete-block speaker-balanced sampler: 10 blocks/spk/update x 6 spks x 32 rows = 1,920 rows."""
    by_spk = collections.defaultdict(list)
    for bi, sp in enumerate(blk_spks):
        by_spk[sp].append(bi)
    spks = sorted(by_spk.keys(), key=lambda x: int(x[1:]))
    assert len(spks) == 6
    rng = np.random.default_rng(seed)
    bufs = {sp: np.array([], dtype=np.int64) for sp in spks}
    batches = []
    blk_counts = np.zeros(n_blocks, dtype=np.int64)
    for _ in range(n_updates):
        chosen_blks = []
        for sp in spks:
            while len(bufs[sp]) < 10:
                perm = rng.permutation(by_spk[sp])
                bufs[sp] = np.concatenate([bufs[sp], perm])
            sel = bufs[sp][:10]
            bufs[sp] = bufs[sp][10:]
            chosen_blks.extend(sel.tolist())
            for b in sel:
                blk_counts[b] += 1
        assert len(chosen_blks) == 60
        row_idx = np.concatenate([np.arange(b * 32, (b + 1) * 32, dtype=np.int64) for b in chosen_blks])
        assert len(row_idx) == BATCH_SIZE
        batches.append(row_idx)
    stats = {
        "n_updates": n_updates,
        "blocks_per_update": 60,
        "blocks_per_spk_per_update": 10,
        "rows_per_update": BATCH_SIZE,
        "blk_visits_min": int(blk_counts.min()),
        "blk_visits_max": int(blk_counts.max()),
        "all_blocks_visited": bool((blk_counts > 0).all()),
    }
    return batches, stats


def audit_row_shuffle_imbalance(fit_sup: dict, n_updates: int, seed: int = 42) -> dict:
    """Quantify actual speaker/state/block imbalance in historical B4 row_shuffle."""
    n = len(fit_sup["spk"])
    batches = b4t.make_balanced_batch_indices(n, BATCH_SIZE, n_updates, seed)
    spks_u = sorted(set(str(x) for x in fit_sup["spk"]), key=lambda x: int(x[1:]))
    sts_u = ["00", "01", "10", "11"]
    spk_min, spk_max = 10**9, 0
    st_min, st_max = 10**9, 0
    partial_blk_fracs = []
    for bi in batches:
        sc = collections.Counter(fit_sup["spk"][bi].tolist())
        stc = collections.Counter(fit_sup["state"][bi].tolist())
        bc = collections.Counter(fit_sup["blk_id"][bi].tolist())
        spk_min = min(spk_min, min(sc.get(s, 0) for s in spks_u))
        spk_max = max(spk_max, max(sc.get(s, 0) for s in spks_u))
        st_min = min(st_min, min(stc.get(s, 0) for s in sts_u))
        st_max = max(st_max, max(stc.get(s, 0) for s in sts_u))
        n_partial = sum(1 for v in bc.values() if 0 < v < 32)
        partial_blk_fracs.append(n_partial / max(1, len(bc)))
    return {
        "n_rows_total": n,
        "n_updates": n_updates,
        "exact_expected_per_spk": 320,
        "observed_spk_min_max": [spk_min, spk_max],
        "exact_expected_per_state": 480,
        "observed_state_min_max": [st_min, st_max],
        "mean_partial_block_fraction": float(np.mean(partial_blk_fracs)),
    }


def rich_metrics(y: np.ndarray, s: np.ndarray, spks: np.ndarray) -> dict:
    """Speaker-macro AUROC, acc, NLL, U, Brier, mean |logit|, ECE-10, conf on errors/corrects."""
    m, per_spk = b1t.speaker_macro_metrics(y, s, spks)
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -50.0, 50.0)))
    brier = float(np.mean((p - y) ** 2))
    abs_logit = float(np.mean(np.abs(s)))
    pred = (p >= 0.5).astype(np.int64)
    conf = np.maximum(p, 1.0 - p)
    corr = pred == y
    # 10-bin ECE
    ece = 0.0
    bins = np.linspace(0.5, 1.0, 11)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    m.update({
        "brier": brier,
        "mean_abs_logit": abs_logit,
        "ece10": float(ece),
        "mean_conf_correct": float(conf[corr].mean()) if corr.any() else float("nan"),
        "mean_conf_error": float(conf[~corr].mean()) if (~corr).any() else float("nan"),
        "per_speaker": per_spk,
    })
    return m


def fit_temperature(y: np.ndarray, s: np.ndarray) -> float:
    """Scalar temperature T > 0 minimizing binary NLL(y, s / T)."""
    y = y.astype(np.float64)
    s = s.astype(np.float64)
    def nll_t(log_t: float) -> float:
        t = math.exp(log_t)
        z = np.clip(s / t, -50.0, 50.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    res = minimize_scalar(nll_t, bounds=(-3.0, 4.0), method="bounded")
    return float(math.exp(res.x))


def train_with_traj(
    arm: str,
    xv_tr: torch.Tensor,
    xa_tr: torch.Tensor,
    y_tr: torch.Tensor,
    xv_dv: torch.Tensor,
    xa_dv: torch.Tensor,
    batches: list[np.ndarray],
    seed: int,
    device: torch.device,
    record_steps: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    b1t.set_seed(seed)
    model = b2t.make_asym_model(arm, d_v=int(xv_tr.shape[1]), d_a=int(xa_tr.shape[1]), h=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4, fused=(device.type == "cuda"))
    rec_set = set(record_steps or [])
    traj = {}
    first_grad_norm = None
    for step_i, b_idx in enumerate(batches, start=1):
        model.train()
        bi = torch.from_numpy(b_idx).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xv_tr[bi], xa_tr[bi]), y_tr[bi])
        loss.backward()
        if step_i == 1:
            first_grad_norm = float(math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None)))
        opt.step()
        if step_i in rec_set:
            model.eval()
            with torch.no_grad():
                tr_l = model(xv_tr, xa_tr)
                dv_l = model(xv_dv, xa_dv)
                traj[step_i] = (
                    (tr_l[:, 1] - tr_l[:, 0]).cpu().numpy().astype(np.float64),
                    (dv_l[:, 1] - dv_l[:, 0]).cpu().numpy().astype(np.float64),
                )
    model.eval()
    with torch.no_grad():
        tr_l = model(xv_tr, xa_tr)
        dv_l = model(xv_dv, xa_dv)
        tr_s = (tr_l[:, 1] - tr_l[:, 0]).cpu().numpy().astype(np.float64)
        dv_s = (dv_l[:, 1] - dv_l[:, 0]).cpu().numpy().astype(np.float64)
    return tr_s, dv_s, {"first_grad_norm": first_grad_norm, "traj": traj}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_B4R, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_PATH))
    fb4 = np.load(FEAT_B4_PATH, allow_pickle=False)
    spks_arr = fb4["spks"]
    codes_arr = fb4["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    A_raw = fb4["audio_4bin"].astype(np.float32)
    V_raw = fb4["video_mean"].astype(np.float32)

    dev_sup = build_sup_with_block(man["dev_blocks"], raw_media, feat_idx)
    fit_sups = {}
    fit_rec_masks = {}
    blk_spks_map = {}
    for bk in BUDGETS:
        blks = man["inventories"][bk]
        fit_sups[bk] = build_sup_with_block(blks, raw_media, feat_idx)
        blk_spks_map[bk] = [b["spk"] for b in blks]
        used = {(b["spk"], rc["code"]) for b in blks for cl in b["cells"].values() for rc in cl}
        fit_rec_masks[bk] = np.array([(str(s), str(c)) in used for s, c in zip(spks_arr, codes_arr)])

    # Fixed B60-fitted PCA128 basis (raw vs post-PCA fit-only std)
    A_raw_pca = b3t.apply_fit_only_pca(A_raw[fit_rec_masks["B60"]], A_raw, 128)
    pa_mu = A_raw_pca[fit_rec_masks["B60"]].mean(0)
    pa_sd = A_raw_pca[fit_rec_masks["B60"]].std(0) + 1e-6
    A_post_std = ((A_raw_pca - pa_mu) / pa_sd).astype(np.float32)
    v_mu = V_raw[fit_rec_masks["B60"]].mean(0)
    v_sd = V_raw[fit_rec_masks["B60"]].std(0) + 1e-6
    V_std = ((V_raw - v_mu) / v_sd).astype(np.float32)

    seeds = [42] if args.replay else SEEDS
    saved_logits = {}

    # Item 1: Exact B60 20-update continuity discrepancy attribution (identical init & full-batch)
    fs60 = fit_sups["B60"]
    full_batch_20 = [np.arange(1920, dtype=np.int64) for _ in range(20)]
    norm_audit = {
        "raw_pca_std_min_med_max": [float(pa_sd.min()), float(np.median(pa_sd)), float(pa_sd.max())],
        "b60_20upd_continuity": {},
    }
    for target in TARGETS:
        y_tr_t = torch.from_numpy(fs60[target]).to(device)
        xv_tr = torch.from_numpy(V_std[fs60["v_idx"]]).to(device)
        xv_dv = torch.from_numpy(V_std[dev_sup["v_idx"]]).to(device)
        out_t = {}
        for nmode, A_use in (("raw_pca", A_raw_pca), ("post_pca_std", A_post_std)):
            xa_tr = torch.from_numpy(A_use[fs60["a_idx"]]).to(device)
            xa_dv = torch.from_numpy(A_use[dev_sup["a_idx"]]).to(device)
            aucs, us, gnorms = [], [], []
            for seed in seeds:
                _, dv_s, info = train_with_traj("FUSE2", xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, full_batch_20, seed, device)
                m, _ = b1t.speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])
                aucs.append(m["auroc"]); us.append(m["u"]); gnorms.append(info["first_grad_norm"])
            out_t[nmode] = {"dev_auroc": float(np.mean(aucs)), "dev_u": float(np.mean(us)), "first_grad_norm": float(np.mean(gnorms))}
        norm_audit["b60_20upd_continuity"][target] = out_t

    # Item 2: Audit historical row_shuffle imbalance across B120/B240/B480
    shuffle_audit = {bk: audit_row_shuffle_imbalance(fit_sups[bk], FIXED_UPDATES, seed=42) for bk in ["B120", "B240", "B480"]}

    # Item 4: Full 2x2 factorial {raw_pca, post_pca_std} x {row_shuffle, complete_block} across B60/120/240/480
    factorial = {}
    blk_sampler_stats = {}
    b480_traj = {}

    for bk in BUDGETS:
        fs = fit_sups[bk]
        n_blks = len(man["inventories"][bk])
        xv_tr = torch.from_numpy(V_std[fs["v_idx"]]).to(device)
        xv_dv = torch.from_numpy(V_std[dev_sup["v_idx"]]).to(device)
        factorial[bk] = {}
        for nmode, A_use in (("raw_pca", A_raw_pca), ("post_pca_std", A_post_std)):
            xa_tr = torch.from_numpy(A_use[fs["a_idx"]]).to(device)
            xa_dv = torch.from_numpy(A_use[dev_sup["a_idx"]]).to(device)
            for smode in ("row_shuffle", "complete_block"):
                key = f"{nmode}__{smode}"
                factorial[bk][key] = {"targets": {}, "gates": {}}
                for target in TARGETS:
                    y_tr_np, y_dv_np = fs[target], dev_sup[target]
                    y_tr_t = torch.from_numpy(y_tr_np).to(device)
                    factorial[bk][key]["targets"][target] = {}
                    for arm in ("ADD2", "FUSE2"):
                        srows = []
                        traj_acc = {st: [] for st in TRAJ_STEPS} if (bk == "B480" and key == "raw_pca__complete_block") else None
                        for seed in seeds:
                            if smode == "row_shuffle":
                                batches = b4t.make_balanced_batch_indices(len(y_tr_np), BATCH_SIZE, FIXED_UPDATES, seed + (1000 if target == "col_mismatch" else 0))
                            else:
                                batches, bstat = make_complete_block_batches(n_blks, blk_spks_map[bk], FIXED_UPDATES, seed + (1000 if target == "col_mismatch" else 0))
                                if target == "cmd_mismatch" and arm == "FUSE2" and nmode == "raw_pca" and seed == seeds[0]:
                                    blk_sampler_stats[bk] = bstat
                            rec_steps = TRAJ_STEPS if traj_acc is not None else None
                            tr_s, dv_s, info = train_with_traj(arm, xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, batches, seed, device, record_steps=rec_steps)
                            tr_m = rich_metrics(y_tr_np, tr_s, fs["spk"])
                            dv_m = rich_metrics(y_dv_np, dv_s, dev_sup["spk"])
                            srows.append({"tr": tr_m, "dv": dv_m})
                            saved_logits[f"{bk}__{key}__{arm}__{target}__seed{seed}__dv"] = dv_s
                            if traj_acc is not None:
                                for st in TRAJ_STEPS:
                                    t_tr, t_dv = info["traj"][st]
                                    traj_acc[st].append((rich_metrics(y_tr_np, t_tr, fs["spk"]), rich_metrics(y_dv_np, t_dv, dev_sup["spk"])))
                        factorial[bk][key]["targets"][target][arm] = {
                            "dev_auroc": float(np.mean([r["dv"]["auroc"] for r in srows])),
                            "dev_auroc_sd": float(np.std([r["dv"]["auroc"] for r in srows])),
                            "dev_acc": float(np.mean([r["dv"]["acc"] for r in srows])),
                            "dev_nll": float(np.mean([r["dv"]["nll"] for r in srows])),
                            "dev_u": float(np.mean([r["dv"]["u"] for r in srows])),
                            "dev_brier": float(np.mean([r["dv"]["brier"] for r in srows])),
                            "dev_ece10": float(np.mean([r["dv"]["ece10"] for r in srows])),
                            "dev_mean_abs_logit": float(np.mean([r["dv"]["mean_abs_logit"] for r in srows])),
                            "train_auroc": float(np.mean([r["tr"]["auroc"] for r in srows])),
                            "train_dev_gap": float(np.mean([r["tr"]["auroc"] - r["dv"]["auroc"] for r in srows])),
                            "per_speaker_auroc": {
                                sp: float(np.mean([r["dv"]["per_speaker"][sp]["auroc"] for r in srows]))
                                for sp in sorted(set(str(x) for x in dev_sup["spk"]), key=lambda x: int(x[1:]))
                            },
                            "per_seed_auroc": [float(r["dv"]["auroc"]) for r in srows],
                        }
                        if traj_acc is not None:
                            b480_traj.setdefault(target, {})[arm] = {
                                str(st): {
                                    "train_auroc": float(np.mean([x[0]["auroc"] for x in traj_acc[st]])),
                                    "dev_auroc": float(np.mean([x[1]["auroc"] for x in traj_acc[st]])),
                                    "dev_acc": float(np.mean([x[1]["acc"] for x in traj_acc[st]])),
                                    "dev_nll": float(np.mean([x[1]["nll"] for x in traj_acc[st]])),
                                    "dev_u": float(np.mean([x[1]["u"] for x in traj_acc[st]])),
                                    "dev_brier": float(np.mean([x[1]["brier"] for x in traj_acc[st]])),
                                    "dev_mean_abs_logit": float(np.mean([x[1]["mean_abs_logit"] for x in traj_acc[st]])),
                                    "dev_ece10": float(np.mean([x[1]["ece10"] for x in traj_acc[st]])),
                                    "dev_conf_correct": float(np.mean([x[1]["mean_conf_correct"] for x in traj_acc[st]])),
                                    "dev_conf_error": float(np.mean([x[1]["mean_conf_error"] for x in traj_acc[st]])),
                                }
                                for st in TRAJ_STEPS
                            }
                    f2 = factorial[bk][key]["targets"][target]["FUSE2"]
                    a2 = factorial[bk][key]["targets"][target]["ADD2"]
                    da = f2["dev_auroc"] - a2["dev_auroc"]
                    factorial[bk][key]["targets"][target]["FUSE2_minus_ADD2"] = {"dev_auroc": da, "dev_u": f2["dev_u"] - a2["dev_u"]}
                    factorial[bk][key]["gates"][target] = {
                        "fuse2_auroc_ge_080": f2["dev_auroc"] >= 0.80,
                        "fuse2_minus_add2_ge_010": da >= 0.10,
                        "fuse2_u_gt_0": f2["dev_u"] > 0.0,
                        "primary_pass": (f2["dev_auroc"] >= 0.80) and (da >= 0.10) and (f2["dev_u"] > 0.0),
                    }
        print(f"  [{bk}] primary raw+cblk cmd={factorial[bk]['raw_pca__complete_block']['targets']['cmd_mismatch']['FUSE2']['dev_auroc']:.4f} col={factorial[bk]['raw_pca__complete_block']['targets']['col_mismatch']['FUSE2']['dev_auroc']:.4f}", flush=True)

    # Item 6: Strictly 6-fit-speaker LOSO OOF scalar temperature calibration (secondary!)
    # Refit ALL preprocessing (audio std, PCA128, video std) strictly inside each LOSO fold!
    fs480 = fit_sups["B480"]
    b480_blks = man["inventories"]["B480"]
    fit_spks_all = sorted(set(str(s) for s in man["fit_speakers"]), key=lambda x: int(x[1:]))
    calibration = {}
    for target in TARGETS:
        oof_s_by_seed = {seed: np.zeros(len(fs480["spk"]), dtype=np.float64) for seed in seeds}
        temps = []
        cal_metrics_list = []
        raw_metrics_list = []
        for seed in seeds:
            for ho_spk in fit_spks_all:
                tr_blks = [b for b in b480_blks if b["spk"] != ho_spk]
                va_blks = [b for b in b480_blks if b["spk"] == ho_spk]
                tr_rec_set = {(b["spk"], rc["code"]) for b in tr_blks for cl in b["cells"].values() for rc in cl}
                tr_rec_m = np.array([(str(s), str(c)) in tr_rec_set for s, c in zip(spks_arr, codes_arr)])
                # Fold-local preprocessing (zero held-out speaker leakage!)
                A_f = b3t.apply_fit_only_pca(A_raw[tr_rec_m], A_raw, 128)
                v_mf, v_sf = V_raw[tr_rec_m].mean(0), V_raw[tr_rec_m].std(0) + 1e-6
                V_f = ((V_raw - v_mf) / v_sf).astype(np.float32)
                tr_mask = fs480["spk"] != ho_spk
                va_mask = ~tr_mask
                tr_idx = np.where(tr_mask)[0]
                va_idx = np.where(va_mask)[0]
                xv_tr = torch.from_numpy(V_f[fs480["v_idx"][tr_idx]]).to(device)
                xa_tr = torch.from_numpy(A_f[fs480["a_idx"][tr_idx]]).to(device)
                xv_va = torch.from_numpy(V_f[fs480["v_idx"][va_idx]]).to(device)
                xa_va = torch.from_numpy(A_f[fs480["a_idx"][va_idx]]).to(device)
                yt = torch.from_numpy(fs480[target][tr_idx]).to(device)
                batches = b4t.make_balanced_batch_indices(len(tr_idx), BATCH_SIZE, FIXED_UPDATES, seed + (1000 if target == "col_mismatch" else 0))
                _, va_s, _ = train_with_traj("FUSE2", xv_tr, xa_tr, yt, xv_va, xa_va, batches, seed, device)
                oof_s_by_seed[seed][va_idx] = va_s
            T_star = fit_temperature(fs480[target], oof_s_by_seed[seed])
            temps.append(T_star)
            saved_logits[f"oof__{target}__seed{seed}"] = oof_s_by_seed[seed]
            # Apply frozen T_star to dev logits of primary arm (raw_pca__complete_block)
            dv_s_raw = saved_logits[f"B480__raw_pca__complete_block__FUSE2__{target}__seed{seed}__dv"]
            rm = rich_metrics(dev_sup[target], dv_s_raw, dev_sup["spk"])
            cm = rich_metrics(dev_sup[target], dv_s_raw / T_star, dev_sup["spk"])
            raw_metrics_list.append(rm)
            cal_metrics_list.append(cm)

        # Error concentration by state on primary arm (mean over seeds)
        state_err = {}
        for st in ("00", "01", "10", "11"):
            sm = dev_sup["state"] == st
            errs = []
            for seed in seeds:
                ds = saved_logits[f"B480__raw_pca__complete_block__FUSE2__{target}__seed{seed}__dv"]
                p = 1.0 / (1.0 + np.exp(-np.clip(ds[sm], -50.0, 50.0)))
                errs.append(float(np.mean((p >= 0.5).astype(np.int64) != dev_sup[target][sm])))
            state_err[st] = float(np.mean(errs))

        calibration[target] = {
            "temperatures_per_seed": temps,
            "mean_temperature": float(np.mean(temps)),
            "raw_dev_auroc": float(np.mean([m["auroc"] for m in raw_metrics_list])),
            "cal_dev_auroc": float(np.mean([m["auroc"] for m in cal_metrics_list])),
            "raw_dev_nll": float(np.mean([m["nll"] for m in raw_metrics_list])),
            "cal_dev_nll": float(np.mean([m["nll"] for m in cal_metrics_list])),
            "raw_dev_u": float(np.mean([m["u"] for m in raw_metrics_list])),
            "cal_dev_u": float(np.mean([m["u"] for m in cal_metrics_list])),
            "raw_dev_brier": float(np.mean([m["brier"] for m in raw_metrics_list])),
            "cal_dev_brier": float(np.mean([m["brier"] for m in cal_metrics_list])),
            "raw_dev_ece10": float(np.mean([m["ece10"] for m in raw_metrics_list])),
            "cal_dev_ece10": float(np.mean([m["ece10"] for m in cal_metrics_list])),
            "error_rate_by_state": state_err,
            "cal_secondary_pass_note": (
                float(np.mean([m["auroc"] for m in cal_metrics_list])) >= 0.80
                and float(np.mean([m["u"] for m in cal_metrics_list])) > 0.0
            ),
        }
        print(f"  [CAL {target}] T_mean={np.mean(temps):.3f} raw_U={calibration[target]['raw_dev_u']:+.4f} -> cal_U={calibration[target]['cal_dev_u']:+.4f} (AUROC parity={calibration[target]['cal_dev_auroc']:.4f})", flush=True)

    if args.replay:
        full = np.load(os.path.join(RUNS_B4R, "all_logits_b4r_private.npz"), allow_pickle=False)
        max_d = max(float(np.max(np.abs(full[k] - arr))) for k, arr in saved_logits.items())
        json.dump({"replay_n_arrays": len(saved_logits), "max_abs_diff": max_d}, open(os.path.join(R, "A3_11B4_R_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B4-R REPLAY max_abs_diff={max_d:.3e} over {len(saved_logits)} arrays")
        return

    logits_path = os.path.join(RUNS_B4R, "all_logits_b4r_private.npz")
    np.savez_compressed(
        logits_path,
        dev_spk=dev_sup["spk"],
        dev_state=dev_sup["state"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        fit_b480_cmd_mismatch=fs480["cmd_mismatch"],
        fit_b480_col_mismatch=fs480["col_mismatch"],
        **saved_logits,
    )

    receipt = {
        "schema_version": "paper_a_a3_11b4_r_receipt_v1",
        "status": "A3_11B4_R_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_logits_sha256": sha256_file(logits_path),
        "norm_audit_b3_vs_b4": norm_audit,
        "row_shuffle_imbalance_audit": shuffle_audit,
        "complete_block_sampler_stats": blk_sampler_stats,
        "factorial_2x2": factorial,
        "b480_trajectories": b480_traj,
        "loso_oof_calibration_secondary": calibration,
    }
    out_rcpt = os.path.join(R, "A3_11B4_R_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")


if __name__ == "__main__":
    main()
