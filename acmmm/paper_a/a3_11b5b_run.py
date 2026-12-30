"""A3-11B5B Steps 2–5 — 5-fold speaker-grouped duration CV, B200/B600/B1200 training, controls, OOF calibration.

Uses cached B5A v2 features ONLY (paper_a-a3_11b5a/features/b5a_all_features_private.npz).
20 fit + 3 dev speakers (10 eval strictly sealed). Seeds [42, 1027, 3407, 67, 666].
Fixed B3 real_pre200ms mean6_9 4bin raw PCA128 (no post-PCA standardization) + fit-only video std.
Exact complete_block sampler: 3 blks/spk/update (48/fold, 60/full).
Freezes ONE shared duration from B600 5-fold CV BEFORE dev scoring.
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
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_11b1_train as b1t
import a3_11b2_train_and_diagnose as b2t
import a3_11b3_train_and_select as b3t
import a3_11b4_r_run as b4r

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
B5B = os.path.join(DATA, "paper_a-a3_11b5b")
RUNS_B5B = os.path.join(B5B, "runs")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
PROTO_PATH = os.path.join(P, "A3_11B5B_FROZEN_PROTOCOL.json")

TARGETS = ["cmd_mismatch", "col_mismatch"]
SEEDS = [42, 1027, 3407, 67, 666]
CAND_UPDATES = [20, 40, 80, 120, 160]
BUDGETS = ["B200", "B600", "B1200"]
CMDS = ["bin", "lay", "place", "set"]
COLS = ["blue", "green", "red", "white"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_cb_batches(blk_spks: list[str], blks_per_spk: int, n_updates: int, seed: int) -> tuple[list[np.ndarray], dict]:
    """Exact complete-block speaker-balanced sampler for arbitrary speaker count."""
    by_spk = collections.defaultdict(list)
    for bi, sp in enumerate(blk_spks):
        by_spk[sp].append(bi)
    spks = sorted(by_spk.keys(), key=lambda x: int(x[1:]))
    rng = np.random.default_rng(seed)
    bufs = {sp: np.array([], dtype=np.int64) for sp in spks}
    blk_counts = np.zeros(len(blk_spks), dtype=np.int64)
    batches = []
    for _ in range(n_updates):
        chosen = []
        for sp in spks:
            while len(bufs[sp]) < blks_per_spk:
                bufs[sp] = np.concatenate([bufs[sp], rng.permutation(by_spk[sp])])
            sel = bufs[sp][:blks_per_spk]
            bufs[sp] = bufs[sp][blks_per_spk:]
            chosen.extend(sel.tolist())
            for b in sel:
                blk_counts[b] += 1
        row_idx = np.concatenate([np.arange(b * 32, (b + 1) * 32, dtype=np.int64) for b in chosen])
        batches.append(row_idx)
    n_spks = len(spks)
    blks_per_spk_inv = len(blk_spks) // n_spks
    total_spk_draws = blks_per_spk * n_updates
    stats = {
        "n_speakers": n_spks,
        "blocks_per_spk_in_inv": blks_per_spk_inv,
        "blocks_per_spk_per_update": blks_per_spk,
        "blocks_per_update": n_spks * blks_per_spk,
        "rows_per_update": n_spks * blks_per_spk * 32,
        "n_updates": n_updates,
        "total_row_presentations": n_spks * blks_per_spk * 32 * n_updates,
        "full_cycles_per_spk": total_spk_draws // blks_per_spk_inv,
        "remainder_blocks_per_spk": total_spk_draws % blks_per_spk_inv,
        "blk_visits_min": int(blk_counts.min()),
        "blk_visits_max": int(blk_counts.max()),
        "all_blocks_visited": bool((blk_counts > 0).all()),
    }
    return batches, stats


def build_pair_features(blks: list[dict], raw_media: dict) -> dict:
    """Build leakage-free timing, prefix-duration, and nuisance arrays aligned with build_sup_with_block."""
    timing, prefix, nuisance = [], [], []
    for blk in blks:
        c0, c1 = blk["cmd_pair"]
        k0, k1 = blk["col_pair"]
        C = [[raw_media[(blk["spk"], r["code"])] for r in blk["cells"][f"{c}_{k}"]] for c in (c0, c1) for k in (k0, k1)]
        q0 = [(C[ci][0], C[ci][1]) for ci in range(4)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 3), (1, 2)) for ri in (0, 1)]
        q1 = [(C[i][ri], C[j][ri]) for (i, j) in ((0, 1), (2, 3)) for ri in (0, 1)] + [(C[i][ri], C[j][ri]) for (i, j) in ((0, 2), (1, 3)) for ri in (0, 1)]
        for ra, rv in q0 + q1:
            for xa, xv in ((ra, rv), (rv, ra)):
                timing.append([
                    xa["cmd_col_dur_s"], xv["cmd_col_dur_s"], abs(xa["cmd_col_dur_s"] - xv["cmd_col_dur_s"]),
                    xa["gap_col_to_prep_s"], xv["gap_col_to_prep_s"], abs(xa["gap_col_to_prep_s"] - xv["gap_col_to_prep_s"]),
                    xa["cmd_start_s"], xv["cmd_start_s"], abs(xa["cmd_start_s"] - xv["cmd_start_s"]),
                    xa["cmd_col_end_s"], xv["cmd_col_end_s"], abs(xa["cmd_col_end_s"] - xv["cmd_col_end_s"]),
                ])
                pa = min(200.0, max(0.0, xa["cmd_start_s"] * 1000.0))
                pv = min(200.0, max(0.0, xv["cmd_start_s"] * 1000.0))
                prefix.append([pa, pv, abs(pa - pv), min(pa, pv)])
                nuisance.append([
                    float(xa["prep"] == xv["prep"]),
                    float(xa["let"] == xv["let"]),
                    float(xa["dig"] == xv["dig"]),
                    float(xa["adv"] == xv["adv"]),
                ])
    return {
        "timing": np.array(timing, dtype=np.float32),
        "prefix": np.array(prefix, dtype=np.float32),
        "nuisance": np.array(nuisance, dtype=np.float32),
    }


def linear_word_probe_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_dv: np.ndarray, y_dv: np.ndarray, device: torch.device, seed: int = 42) -> tuple[float, np.ndarray, np.ndarray]:
    b1t.set_seed(seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    xd = torch.from_numpy(((X_dv - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    cl = nn.Linear(xt.shape[1], 4).to(device)
    opt = torch.optim.AdamW(cl.parameters(), lr=0.01, weight_decay=1e-2, fused=(device.type == "cuda"))
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(cl(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        ptr = torch.softmax(cl(xt), dim=-1).cpu().numpy()
        pdv = torch.softmax(cl(xd), dim=-1).cpu().numpy()
    acc = float(np.mean(pdv.argmax(axis=1) == y_dv))
    return acc, ptr, pdv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_B5B, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    eval10 = set(man["sealed_eval_speakers"])
    fit20 = sorted(man["fit_speakers"], key=lambda x: int(x[1:]))
    assert len(fit20) == 20 and set(fit20).isdisjoint(eval10)

    spks_arr = fb5["spks"]
    codes_arr = fb5["codes"]
    assert set(str(s) for s in spks_arr).isdisjoint(eval10)
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)

    dev_blks = man["dev_blocks"]
    dev_sup = b4r.build_sup_with_block(dev_blks, raw_media, feat_idx)
    dev_pf = build_pair_features(dev_blks, raw_media)

    invs = {bk: man["inventories"][bk] for bk in BUDGETS}
    fit_sups = {bk: b4r.build_sup_with_block(invs[bk], raw_media, feat_idx) for bk in BUDGETS}
    fit_rec_sets = {
        bk: {(b["spk"], rc["code"]) for b in invs[bk] for cl in b["cells"].values() for rc in cl}
        for bk in BUDGETS
    }
    fit_rec_masks = {
        bk: np.array([(str(s), str(c)) in fit_rec_sets[bk] for s, c in zip(spks_arr, codes_arr)])
        for bk in BUDGETS
    }
    blk_spks_map = {bk: [b["spk"] for b in invs[bk]] for bk in BUDGETS}

    seeds = [42] if args.replay else SEEDS
    saved_logits = {}

    # ------------------------------------------------------------------
    # STEP 3: Deterministic 5-fold speaker-grouped CV on B600 fit ONLY
    # ------------------------------------------------------------------
    folds_def = {f: fit20[f::5] for f in range(5)}
    assert all(len(v) == 4 for v in folds_def.values())
    b600_blks = invs["B600"]
    fs600 = fit_sups["B600"]
    max_u = max(CAND_UPDATES)

    # Precompute fold-local B600 preprocessing (16 train speakers ONLY)
    fold_cache = {}
    for f in range(5):
        va_spks = set(folds_def[f])
        tr_blks = [b for b in b600_blks if b["spk"] not in va_spks]
        tr_recs = {(b["spk"], rc["code"]) for b in tr_blks for cl in b["cells"].values() for rc in cl}
        assert len(tr_recs) == 16 * 30 * 8  # 3,840 recs
        tr_m = np.array([(str(s), str(c)) in tr_recs for s, c in zip(spks_arr, codes_arr)])
        A_f = b3t.apply_fit_only_pca(A_raw[tr_m], A_raw, 128)
        v_mf, v_sf = V_raw[tr_m].mean(0), V_raw[tr_m].std(0) + 1e-6
        V_f = ((V_raw - v_mf) / v_sf).astype(np.float32)
        va_blks = [b for b in b600_blks if b["spk"] in va_spks]
        tr_sup = b4r.build_sup_with_block(tr_blks, raw_media, feat_idx)
        va_sup = b4r.build_sup_with_block(va_blks, raw_media, feat_idx)
        fold_cache[f] = {
            "A_f": A_f, "V_f": V_f,
            "tr_sup": tr_sup, "va_sup": va_sup,
            "tr_blk_spks": [b["spk"] for b in tr_blks],
        }

    cv_scores = {u: {t: [] for t in TARGETS} for u in CAND_UPDATES}
    cv_aurocs = {u: {t: [] for t in TARGETS} for u in CAND_UPDATES}
    # Store OOF logits per (target, seed, upd) in canonical fs600 order!
    oof_store = {(t, seed, u): np.zeros(len(fs600["spk"]), dtype=np.float64) for t in TARGETS for seed in seeds for u in CAND_UPDATES}

    # Build map from (spk, a_idx, v_idx) -> index in fs600 for clean OOF placement
    b600_row_map = {(str(fs600["spk"][i]), int(fs600["a_idx"][i]), int(fs600["v_idx"][i])): i for i in range(len(fs600["spk"]))}

    for f in range(5):
        if args.replay and f != 0:
            continue
        fc = fold_cache[f]
        tr_s, va_s = fc["tr_sup"], fc["va_sup"]
        va_fs_idxs = np.array([b600_row_map[(str(va_s["spk"][i]), int(va_s["a_idx"][i]), int(va_s["v_idx"][i]))] for i in range(len(va_s["spk"]))], dtype=np.int64)
        for target in TARGETS:
            xv_tr = torch.from_numpy(fc["V_f"][tr_s["v_idx"]]).to(device)
            xa_tr = torch.from_numpy(fc["A_f"][tr_s["a_idx"]]).to(device)
            xv_va = torch.from_numpy(fc["V_f"][va_s["v_idx"]]).to(device)
            xa_va = torch.from_numpy(fc["A_f"][va_s["a_idx"]]).to(device)
            yt = torch.from_numpy(tr_s[target]).to(device)
            for seed in seeds:
                batches, _ = make_cb_batches(fc["tr_blk_spks"], 3, max_u, seed + 100 * f + (1000 if target == "col_mismatch" else 0))
                _, _, info = b4r.train_with_traj("FUSE2", xv_tr, xa_tr, yt, xv_va, xa_va, batches, seed, device, record_steps=CAND_UPDATES)
                for u in CAND_UPDATES:
                    _, va_logits = info["traj"][u]
                    m = b4r.rich_metrics(va_s[target], va_logits, va_s["spk"])
                    cv_scores[u][target].append(m["u"])
                    cv_aurocs[u][target].append(m["auroc"])
                    oof_store[(target, seed, u)][va_fs_idxs] = va_logits
        print(f"  [CV fold {f}/4] done (elapsed={time.time()-t0:.1f}s)", flush=True)

    cv_table = []
    for u in CAND_UPDATES:
        u_cmd = float(np.mean(cv_scores[u]["cmd_mismatch"]))
        u_col = float(np.mean(cv_scores[u]["col_mismatch"]))
        a_cmd = float(np.mean(cv_aurocs[u]["cmd_mismatch"]))
        a_col = float(np.mean(cv_aurocs[u]["col_mismatch"]))
        cv_table.append({
            "updates": u,
            "cv_mean_u": 0.5 * (u_cmd + u_col),
            "cv_cmd_u": u_cmd,
            "cv_col_u": u_col,
            "cv_cmd_auroc": a_cmd,
            "cv_col_auroc": a_col,
        })
    # Tie-break: earliest update
    if args.replay:
        prev_rcpt = json.load(open(os.path.join(R, "A3_11B5B_RECEIPT.json")))
        sel_u = int(prev_rcpt["selected_duration_updates"])
    else:
        best_row = max(cv_table, key=lambda r: (round(r["cv_mean_u"], 12), -r["updates"]))
        sel_u = int(best_row["updates"])
        print(f"SELECTED SHARED DURATION (B600 5-fold CV, BEFORE dev scoring): {sel_u} updates (mean_U={best_row['cv_mean_u']:+.4f}, cmd_U={best_row['cv_cmd_u']:+.4f}, col_U={best_row['cv_col_u']:+.4f})", flush=True)

    # Save OOF logits at selected duration
    for target in TARGETS:
        for seed in seeds:
            saved_logits[f"oof_b600__{target}__seed{seed}"] = oof_store[(target, seed, sel_u)]

    # ------------------------------------------------------------------
    # STEP 4: Train ADD2/FUSE2 on B200/B600/B1200 under selected duration
    # ------------------------------------------------------------------
    results = {}
    sampler_stats = {}
    param_counts = {}
    for bk in BUDGETS:
        if args.replay and bk != "B600":
            continue
        fs = fit_sups[bk]
        rm = fit_rec_masks[bk]
        # Inventory-local preprocessing (B600 for primary, B200/B1200 for secondary)
        A_inv = b3t.apply_fit_only_pca(A_raw[rm], A_raw, 128)
        v_mu, v_sd = V_raw[rm].mean(0), V_raw[rm].std(0) + 1e-6
        V_inv = ((V_raw - v_mu) / v_sd).astype(np.float32)

        xv_tr = torch.from_numpy(V_inv[fs["v_idx"]]).to(device)
        xa_tr = torch.from_numpy(A_inv[fs["a_idx"]]).to(device)
        xv_dv = torch.from_numpy(V_inv[dev_sup["v_idx"]]).to(device)
        xa_dv = torch.from_numpy(A_inv[dev_sup["a_idx"]]).to(device)

        arms = ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2") if bk == "B600" else ("ADD2", "FUSE2")
        results[bk] = {"targets": {}, "gates": {}}
        for target in TARGETS:
            y_tr_np, y_dv_np = fs[target], dev_sup[target]
            y_tr_t = torch.from_numpy(y_tr_np).to(device)
            results[bk]["targets"][target] = {}
            for arm in arms:
                if arm not in param_counts:
                    param_counts[arm] = b2t.count_params(b2t.make_asym_model(arm, d_v=768, d_a=128, h=64))
                srows = []
                for seed in seeds:
                    batches, bstat = make_cb_batches(blk_spks_map[bk], 3, sel_u, seed + (1000 if target == "col_mismatch" else 0))
                    if target == "cmd_mismatch" and arm == "FUSE2" and seed == seeds[0]:
                        sampler_stats[bk] = bstat
                    tr_s, dv_s, _ = b4r.train_with_traj(arm, xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, batches, seed, device)
                    srows.append({
                        "tr": b4r.rich_metrics(y_tr_np, tr_s, fs["spk"]),
                        "dv": b4r.rich_metrics(y_dv_np, dv_s, dev_sup["spk"]),
                    })
                    saved_logits[f"{bk}__{arm}__{target}__seed{seed}__dv"] = dv_s
                results[bk]["targets"][target][arm] = {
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
                    "per_speaker_u": {
                        sp: float(np.mean([r["dv"]["per_speaker"][sp]["u"] for r in srows]))
                        for sp in sorted(set(str(x) for x in dev_sup["spk"]), key=lambda x: int(x[1:]))
                    },
                    "per_seed_auroc": [float(r["dv"]["auroc"]) for r in srows],
                    "per_seed_u": [float(r["dv"]["u"]) for r in srows],
                }
            f2 = results[bk]["targets"][target]["FUSE2"]
            a2 = results[bk]["targets"][target]["ADD2"]
            da = f2["dev_auroc"] - a2["dev_auroc"]
            results[bk]["targets"][target]["FUSE2_minus_ADD2"] = {"dev_auroc": da, "dev_u": f2["dev_u"] - a2["dev_u"]}
            results[bk]["gates"][target] = {
                "fuse2_auroc_ge_080": f2["dev_auroc"] >= 0.80,
                "fuse2_minus_add2_ge_010": da >= 0.10,
                "fuse2_u_gt_0": f2["dev_u"] > 0.0,
                "primary_pass": (f2["dev_auroc"] >= 0.80) and (da >= 0.10) and (f2["dev_u"] > 0.0),
            }
        print(f"  [{bk}] cmd FUSE2={results[bk]['targets']['cmd_mismatch']['FUSE2']['dev_auroc']:.4f} (U={results[bk]['targets']['cmd_mismatch']['FUSE2']['dev_u']:+.4f}) | col FUSE2={results[bk]['targets']['col_mismatch']['FUSE2']['dev_auroc']:.4f} (U={results[bk]['targets']['col_mismatch']['FUSE2']['dev_u']:+.4f})", flush=True)

    if args.replay:
        full = np.load(os.path.join(RUNS_B5B, "all_logits_b5b_private.npz"), allow_pickle=False)
        check_keys = [k for k in saved_logits if k.startswith("B600__") and "seed42" in k]
        max_d = max(float(np.max(np.abs(full[k] - saved_logits[k]))) for k in check_keys)
        rcpt_rep = {"replay_n_arrays": len(check_keys), "max_abs_diff": max_d, "status": "A3_11B5B_REPLAY_EXACT" if max_d == 0.0 else "A3_11B5B_REPLAY_DRIFT"}
        json.dump(rcpt_rep, open(os.path.join(R, "A3_11B5B_TRAIN_REPLAY_RECEIPT.json"), "w"), indent=2)
        print(f"B5B TRAIN REPLAY status={rcpt_rep['status']} max_abs_diff={max_d:.3e} over {len(check_keys)} arrays")
        return

    # ------------------------------------------------------------------
    # STEP 5: Controls (timing, prefix-duration, nuisance, word probes, PM)
    # ------------------------------------------------------------------
    fit_pf600 = build_pair_features(invs["B600"], raw_media)
    controls = {}
    for target in TARGETS:
        controls[target] = {}
        y_tr_t = torch.from_numpy(fs600[target]).to(device)
        for cname in ("timing", "prefix", "nuisance"):
            mu, sd = fit_pf600[cname].mean(0), fit_pf600[cname].std(0) + 1e-6
            xt_tr = torch.from_numpy(((fit_pf600[cname] - mu) / sd).astype(np.float32)).to(device)
            xt_dv = torch.from_numpy(((dev_pf[cname] - mu) / sd).astype(np.float32)).to(device)
            aucs, us = [], []
            for seed in seeds:
                b1t.set_seed(seed)
                pr = nn.Linear(xt_tr.shape[1], 2).to(device)
                opt = torch.optim.AdamW(pr.parameters(), lr=0.01, weight_decay=1e-4, fused=(device.type == "cuda"))
                for _ in range(100):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(pr(xt_tr), y_tr_t).backward()
                    opt.step()
                with torch.no_grad():
                    ds = (pr(xt_dv)[:, 1] - pr(xt_dv)[:, 0]).cpu().numpy()
                m = b4r.rich_metrics(dev_sup[target], ds, dev_sup["spk"])
                aucs.append(m["auroc"]); us.append(m["u"])
                saved_logits[f"ctrl_{cname}__{target}__seed{seed}__dv"] = ds
            controls[target][f"{cname}_only"] = {
                "dev_auroc": float(np.mean(aucs)),
                "dev_u": float(np.mean(us)),
                "flag_gt_060": float(np.mean(aucs)) > 0.60,
            }

    # Word probes & privileged posterior matching on B600
    rm600 = fit_rec_masks["B600"]
    dev_rec_m = np.array([str(r) == "dev" for r in fb5["roles"]])
    A_b600 = b3t.apply_fit_only_pca(A_raw[rm600], A_raw, 128)
    y_cmd_all = np.array([CMDS.index(raw_media[(str(s), str(c))]["cmd"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)
    y_col_all = np.array([COLS.index(raw_media[(str(s), str(c))]["col"]) for s, c in zip(spks_arr, codes_arr)], dtype=np.int64)

    a_cmd_acc, _, p_a_cmd_dv = linear_word_probe_acc(A_b600[rm600], y_cmd_all[rm600], A_b600[dev_rec_m], y_cmd_all[dev_rec_m], device)
    a_col_acc, _, p_a_col_dv = linear_word_probe_acc(A_b600[rm600], y_col_all[rm600], A_b600[dev_rec_m], y_col_all[dev_rec_m], device)
    v_cmd_acc, _, p_v_cmd_dv = linear_word_probe_acc(V_raw[rm600], y_cmd_all[rm600], V_raw[dev_rec_m], y_cmd_all[dev_rec_m], device)
    v_col_acc, _, p_v_col_dv = linear_word_probe_acc(V_raw[rm600], y_col_all[rm600], V_raw[dev_rec_m], y_col_all[dev_rec_m], device)

    # Map dev_rec_m indices back to full array indices for posterior matching
    dev_full_idxs = {int(gi): li for li, gi in enumerate(np.where(dev_rec_m)[0])}
    pm_cmd_p_mismatch = np.clip(1.0 - np.sum(p_a_cmd_dv[[dev_full_idxs[int(i)] for i in dev_sup["a_idx"]]] * p_v_cmd_dv[[dev_full_idxs[int(i)] for i in dev_sup["v_idx"]]], axis=1), 1e-6, 1.0 - 1e-6)
    pm_col_p_mismatch = np.clip(1.0 - np.sum(p_a_col_dv[[dev_full_idxs[int(i)] for i in dev_sup["a_idx"]]] * p_v_col_dv[[dev_full_idxs[int(i)] for i in dev_sup["v_idx"]]], axis=1), 1e-6, 1.0 - 1e-6)
    pm_cmd_s = np.log(pm_cmd_p_mismatch / (1.0 - pm_cmd_p_mismatch))
    pm_col_s = np.log(pm_col_p_mismatch / (1.0 - pm_col_p_mismatch))
    pm_cmd_m = b4r.rich_metrics(dev_sup["cmd_mismatch"], pm_cmd_s, dev_sup["spk"])
    pm_col_m = b4r.rich_metrics(dev_sup["col_mismatch"], pm_col_s, dev_sup["spk"])
    word_probes = {
        "audio_cmd_dev_acc": a_cmd_acc,
        "audio_col_dev_acc": a_col_acc,
        "video_cmd_dev_acc": v_cmd_acc,
        "video_col_dev_acc": v_col_acc,
        "privileged_pm_cmd": {"dev_auroc": pm_cmd_m["auroc"], "dev_u": pm_cmd_m["u"], "dev_acc": pm_cmd_m["acc"]},
        "privileged_pm_col": {"dev_auroc": pm_col_m["auroc"], "dev_u": pm_col_m["u"], "dev_acc": pm_col_m["acc"]},
    }

    # Secondary fit-only OOF scalar temperature calibration on B600 primary
    cal_sec = {}
    for target in TARGETS:
        temps, raw_ms, cal_ms = [], [], []
        for seed in seeds:
            oy = fs600[target]
            os_arr = oof_store[(target, seed, sel_u)]
            T_star = b4r.fit_temperature(oy, os_arr)
            temps.append(T_star)
            dv_raw = saved_logits[f"B600__FUSE2__{target}__seed{seed}__dv"]
            raw_ms.append(b4r.rich_metrics(dev_sup[target], dv_raw, dev_sup["spk"]))
            cal_ms.append(b4r.rich_metrics(dev_sup[target], dv_raw / T_star, dev_sup["spk"]))
        cal_sec[target] = {
            "temperatures_per_seed": temps,
            "mean_temperature": float(np.mean(temps)),
            "raw_dev_auroc": float(np.mean([m["auroc"] for m in raw_ms])),
            "cal_dev_auroc": float(np.mean([m["auroc"] for m in cal_ms])),
            "raw_dev_u": float(np.mean([m["u"] for m in raw_ms])),
            "cal_dev_u": float(np.mean([m["u"] for m in cal_ms])),
            "raw_dev_nll": float(np.mean([m["nll"] for m in raw_ms])),
            "cal_dev_nll": float(np.mean([m["nll"] for m in cal_ms])),
            "raw_dev_brier": float(np.mean([m["brier"] for m in raw_ms])),
            "cal_dev_brier": float(np.mean([m["brier"] for m in cal_ms])),
            "raw_dev_ece10": float(np.mean([m["ece10"] for m in raw_ms])),
            "cal_dev_ece10": float(np.mean([m["ece10"] for m in cal_ms])),
        }

    logits_path = os.path.join(RUNS_B5B, "all_logits_b5b_private.npz")
    np.savez_compressed(
        logits_path,
        dev_spk=dev_sup["spk"],
        dev_state=dev_sup["state"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        fit_b600_spk=fs600["spk"],
        fit_b600_cmd_mismatch=fs600["cmd_mismatch"],
        fit_b600_col_mismatch=fs600["col_mismatch"],
        **saved_logits,
    )

    rcpt = {
        "schema_version": "paper_a_a3_11b5b_receipt_v1",
        "status": "A3_11B5B_TRAIN_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "private_logits_sha256": sha256_file(logits_path),
        "cv_folds_round_robin": folds_def,
        "cv_duration_table": cv_table,
        "selected_duration_updates": sel_u,
        "param_counts": param_counts,
        "sampler_stats": sampler_stats,
        "results": results,
        "controls": controls,
        "word_probes_and_privileged_pm": word_probes,
        "oof_calibration_secondary_b600": cal_sec,
    }
    out_r = os.path.join(R, "A3_11B5B_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (elapsed={rcpt['elapsed_s']}s, sel_u={sel_u})")


if __name__ == "__main__":
    main()
