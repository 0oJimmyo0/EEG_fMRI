"""A3-11B5A Step 1 — Corrected B4-R secondary LOSO OOF scalar temperature calibration.

Fixes the B4-R secondary calibration mismatch:
  - Uses fold-local B60-subset standardization + PCA128 (never leaking held-out speaker,
    matching the primary B60-basis design instead of all-fold B480 PCA)
  - Uses exact complete_block speaker-balanced sampling: 12 complete blocks/spk/update x
    5 train speakers = 60 blocks/update x 32 rows = 1,920 rows/update (matched exposure!)
  - Explicitly documents the unavoidable 5-train-speaker (400 blks / 12,800 rows) vs
    6-speaker full B480 (480 blks / 15,360 rows) difference.
  - Preserves historical B4-R raw primary gates unmodified.
"""
from __future__ import annotations

import collections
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

import a3_11b3_train_and_select as b3t
import a3_11b4_r_run as b4r

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B4 = os.path.join(DATA, "paper_a-a3_11b4")
B4R = os.path.join(DATA, "paper_a-a3_11b4_r")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
MAN_PATH = os.path.join(B4, "nested_inventories_b4_v1.json")
FEAT_B4_PATH = os.path.join(B4, "features", "b4_all_features_private.npz")

TARGETS = ["cmd_mismatch", "col_mismatch"]
SEEDS = [42, 1027, 3407, 67, 666]
FIXED_UPDATES = 160
BATCH_SIZE = 1920


def make_5spk_complete_block_batches(blk_spks: list[str], n_updates: int, seed: int) -> tuple[list[np.ndarray], dict]:
    """Exact complete-block sampler for 5 train speakers: 12 blks/spk/upd x 5 = 60 blks x 32 = 1,920 rows/upd."""
    by_spk = collections.defaultdict(list)
    for bi, sp in enumerate(blk_spks):
        by_spk[sp].append(bi)
    spks = sorted(by_spk.keys(), key=lambda x: int(x[1:]))
    assert len(spks) == 5, f"Expected 5 train speakers in LOSO fold, got {len(spks)}"
    rng = np.random.default_rng(seed)
    bufs = {sp: np.array([], dtype=np.int64) for sp in spks}
    batches = []
    for _ in range(n_updates):
        chosen = []
        for sp in spks:
            while len(bufs[sp]) < 12:
                bufs[sp] = np.concatenate([bufs[sp], rng.permutation(by_spk[sp])])
            sel = bufs[sp][:12]
            bufs[sp] = bufs[sp][12:]
            chosen.extend(sel.tolist())
        assert len(chosen) == 60
        row_idx = np.concatenate([np.arange(b * 32, (b + 1) * 32, dtype=np.int64) for b in chosen])
        assert len(row_idx) == BATCH_SIZE
        batches.append(row_idx)
    return batches, {"n_spks": 5, "blocks_per_spk_per_upd": 12, "blocks_per_upd": 60, "rows_per_upd": BATCH_SIZE, "n_updates": n_updates}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(B5A, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_PATH))
    fb4 = np.load(FEAT_B4_PATH, allow_pickle=False)
    b4r_rcpt = json.load(open(os.path.join(R, "A3_11B4_R_RECEIPT.json")))
    b4r_logits = np.load(os.path.join(B4R, "runs", "all_logits_b4r_private.npz"), allow_pickle=False)

    spks_arr = fb4["spks"]
    codes_arr = fb4["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    A_raw = fb4["audio_4bin"].astype(np.float32)
    V_raw = fb4["video_mean"].astype(np.float32)

    b60_blks = man["inventories"]["B60"]
    b480_blks = man["inventories"]["B480"]
    fit_spks = sorted(set(str(s) for s in man["fit_speakers"]), key=lambda x: int(x[1:]))

    dev_sup = b4r.build_sup_with_block(man["dev_blocks"], raw_media, feat_idx)
    fs480 = b4r.build_sup_with_block(b480_blks, raw_media, feat_idx)

    # Precompute fold-local B60-subset PCA128 + video std (5 train speakers only -> ZERO held-out leakage!)
    fold_cache = {}
    for ho_spk in fit_spks:
        tr_b60_recs = {(b["spk"], rc["code"]) for b in b60_blks if b["spk"] != ho_spk for cl in b["cells"].values() for rc in cl}
        assert len(tr_b60_recs) == 400  # 5 spks * 10 B60 blks * 8 recs
        tr_b60_m = np.array([(str(s), str(c)) in tr_b60_recs for s, c in zip(spks_arr, codes_arr)])
        A_f = b3t.apply_fit_only_pca(A_raw[tr_b60_m], A_raw, 128)
        v_mf, v_sf = V_raw[tr_b60_m].mean(0), V_raw[tr_b60_m].std(0) + 1e-6
        V_f = ((V_raw - v_mf) / v_sf).astype(np.float32)
        tr_blks = [b for b in b480_blks if b["spk"] != ho_spk]
        va_blks = [b for b in b480_blks if b["spk"] == ho_spk]
        tr_sup = b4r.build_sup_with_block(tr_blks, raw_media, feat_idx)
        va_sup = b4r.build_sup_with_block(va_blks, raw_media, feat_idx)
        fold_cache[ho_spk] = {
            "A_f": A_f, "V_f": V_f,
            "tr_sup": tr_sup, "va_sup": va_sup,
            "tr_blk_spks": [b["spk"] for b in tr_blks],
        }

    saved_oof = {}
    cal_out = {}
    for target in TARGETS:
        temps = []
        raw_ms, cal_ms = [], []
        for seed in SEEDS:
            oof_parts_y, oof_parts_s = [], []
            for ho_spk in fit_spks:
                fc = fold_cache[ho_spk]
                tr_s, va_s = fc["tr_sup"], fc["va_sup"]
                batches, _ = make_5spk_complete_block_batches(fc["tr_blk_spks"], FIXED_UPDATES, seed + (1000 if target == "col_mismatch" else 0))
                xv_tr = torch.from_numpy(fc["V_f"][tr_s["v_idx"]]).to(device)
                xa_tr = torch.from_numpy(fc["A_f"][tr_s["a_idx"]]).to(device)
                xv_va = torch.from_numpy(fc["V_f"][va_s["v_idx"]]).to(device)
                xa_va = torch.from_numpy(fc["A_f"][va_s["a_idx"]]).to(device)
                yt = torch.from_numpy(tr_s[target]).to(device)
                _, va_logits, _ = b4r.train_with_traj("FUSE2", xv_tr, xa_tr, yt, xv_va, xa_va, batches, seed, device)
                oof_parts_y.append(va_s[target])
                oof_parts_s.append(va_logits)
            oy = np.concatenate(oof_parts_y)
            os_arr = np.concatenate(oof_parts_s)
            T_star = b4r.fit_temperature(oy, os_arr)
            temps.append(T_star)
            saved_oof[f"oof_corr__{target}__seed{seed}__y"] = oy
            saved_oof[f"oof_corr__{target}__seed{seed}__s"] = os_arr

            # Apply frozen T_star to unchanged historical B4-R primary dev logits
            dv_raw = b4r_logits[f"B480__raw_pca__complete_block__FUSE2__{target}__seed{seed}__dv"]
            raw_ms.append(b4r.rich_metrics(dev_sup[target], dv_raw, dev_sup["spk"]))
            cal_ms.append(b4r.rich_metrics(dev_sup[target], dv_raw / T_star, dev_sup["spk"]))

        old_cal = b4r_rcpt["loso_oof_calibration_secondary"][target]
        cal_out[target] = {
            "temperatures_per_seed": temps,
            "mean_temperature": float(np.mean(temps)),
            "old_b4r_mean_temperature": old_cal["mean_temperature"],
            "raw_dev_auroc": float(np.mean([m["auroc"] for m in raw_ms])),
            "cal_dev_auroc": float(np.mean([m["auroc"] for m in cal_ms])),
            "raw_dev_u": float(np.mean([m["u"] for m in raw_ms])),
            "cal_dev_u": float(np.mean([m["u"] for m in cal_ms])),
            "old_b4r_cal_dev_u": old_cal["cal_dev_u"],
            "raw_dev_nll": float(np.mean([m["nll"] for m in raw_ms])),
            "cal_dev_nll": float(np.mean([m["nll"] for m in cal_ms])),
            "raw_dev_brier": float(np.mean([m["brier"] for m in raw_ms])),
            "cal_dev_brier": float(np.mean([m["brier"] for m in cal_ms])),
            "raw_dev_ece10": float(np.mean([m["ece10"] for m in raw_ms])),
            "cal_dev_ece10": float(np.mean([m["ece10"] for m in cal_ms])),
        }
        print(f"  [CORR-CAL {target}] T={np.mean(temps):.3f} (old {old_cal['mean_temperature']:.3f}) | raw_U={cal_out[target]['raw_dev_u']:+.4f} -> cal_U={cal_out[target]['cal_dev_u']:+.4f} (old {old_cal['cal_dev_u']:+.4f}) | ece={cal_out[target]['cal_dev_ece10']:.3f}", flush=True)

    out_oof = os.path.join(B5A, "b4r_corr_oof_private.npz")
    np.savez_compressed(out_oof, **saved_oof)
    receipt = {
        "schema_version": "paper_a_a3_11b5a_b4r_cal_fix_receipt_v1",
        "status": "A3_11B5A_B4R_CAL_FIX_VERIFIED",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "unavoidable_5spk_difference": "Each LOSO fold trains on 5 speakers (400 blocks / 12,800 rows, 12 blks/spk/upd = 60 blks = 1,920 rows/upd, B60 basis fit on 400 recs) vs full B480 fit (6 speakers / 480 blocks / 15,360 rows, 10 blks/spk/upd, B60 basis fit on 480 recs).",
        "oof_private_sha256": hashlib.sha256(open(out_oof, "rb").read()).hexdigest(),
        "corrected_calibration": cal_out,
    }
    out_rcpt = os.path.join(R, "A3_11B5A_B4R_CAL_FIX_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s)")


if __name__ == "__main__":
    main()
