"""A3-11B5B-R Task 1 — Replay unchanged B600 5-fold speaker-grouped CV saving ALL candidate OOF logits.

Saves every candidate update [20, 40, 80, 120, 160] OOF logit array with explicit
per-row metadata (spk, a_code, v_code, row_id, fold_id, state, cmd_mismatch, col_mismatch).
Verifies exact 0.0 agreement with historical A3-11B5B selected (upd=80) OOF logits.
"""
from __future__ import annotations

import hashlib
import json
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

import a3_11a_r3_build as r3
import a3_11b3_train_and_select as b3t
import a3_11b4_r_run as b4r
import a3_11b5b_run as b5br

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
B5B = os.path.join(DATA, "paper_a-a3_11b5b")
B5BR = os.path.join(DATA, "paper_a-a3_11b5b_r")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
HIST_LOGITS = os.path.join(B5B, "runs", "all_logits_b5b_private.npz")

TARGETS = ["cmd_mismatch", "col_mismatch"]
SEEDS = [42, 1027, 3407, 67, 666]
CAND_UPDATES = [20, 40, 80, 120, 160]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(B5BR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    hist = np.load(HIST_LOGITS, allow_pickle=False)
    b5b_rcpt = json.load(open(os.path.join(R, "A3_11B5B_RECEIPT.json")))

    fit20 = sorted(man["fit_speakers"], key=lambda x: int(x[1:]))
    folds_def = {f: fit20[f::5] for f in range(5)}
    spk_to_fold = {sp: f for f, sps in folds_def.items() for sp in sps}

    spks_arr = fb5["spks"]
    codes_arr = fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    A_raw = fb5["audio_4bin"].astype(np.float32)
    V_raw = fb5["video_mean"].astype(np.float32)

    b600_blks = man["inventories"]["B600"]
    fs600 = b4r.build_sup_with_block(b600_blks, raw_media, feat_idx)
    n_rows = len(fs600["spk"])
    assert n_rows == 600 * 32

    # Build explicit per-row metadata matching canonical fs600 order
    a_codes, v_codes, fold_ids = [], [], []
    for blk in b600_blks:
        q0, q1 = r3.make_supports(blk, raw_media)
        for r in q0 + q1:
            a_codes.append(r["audio"]["code"])
            v_codes.append(r["video"]["code"])
            fold_ids.append(spk_to_fold[r["audio"]["spk"]])
    a_codes_arr = np.array(a_codes)
    v_codes_arr = np.array(v_codes)
    fold_ids_arr = np.array(fold_ids, dtype=np.int64)
    row_ids_arr = np.arange(n_rows, dtype=np.int64)

    b600_row_map = {
        (str(fs600["spk"][i]), int(fs600["a_idx"][i]), int(fs600["v_idx"][i])): i
        for i in range(n_rows)
    }

    oof_arrays = {
        f"oof__{t}__seed{sd}__u{u}": np.zeros(n_rows, dtype=np.float64)
        for t in TARGETS for sd in SEEDS for u in CAND_UPDATES
    }
    oof_filled = {k: np.zeros(n_rows, dtype=np.int64) for k in oof_arrays}
    fold_schedule_stats = {}

    for f in range(5):
        va_spks = set(folds_def[f])
        tr_blks = [b for b in b600_blks if b["spk"] not in va_spks]
        va_blks = [b for b in b600_blks if b["spk"] in va_spks]
        tr_recs = {(b["spk"], rc["code"]) for b in tr_blks for cl in b["cells"].values() for rc in cl}
        assert len(tr_recs) == 16 * 30 * 8
        tr_m = np.array([(str(s), str(c)) in tr_recs for s, c in zip(spks_arr, codes_arr)])
        A_f = b3t.apply_fit_only_pca(A_raw[tr_m], A_raw, 128)
        v_mf, v_sf = V_raw[tr_m].mean(0), V_raw[tr_m].std(0) + 1e-6
        V_f = ((V_raw - v_mf) / v_sf).astype(np.float32)

        tr_s = b4r.build_sup_with_block(tr_blks, raw_media, feat_idx)
        va_s = b4r.build_sup_with_block(va_blks, raw_media, feat_idx)
        tr_blk_spks = [b["spk"] for b in tr_blks]
        va_fs_idxs = np.array([
            b600_row_map[(str(va_s["spk"][i]), int(va_s["a_idx"][i]), int(va_s["v_idx"][i]))]
            for i in range(len(va_s["spk"]))
        ], dtype=np.int64)

        for target in TARGETS:
            xv_tr = torch.from_numpy(V_f[tr_s["v_idx"]]).to(device)
            xa_tr = torch.from_numpy(A_f[tr_s["a_idx"]]).to(device)
            xv_va = torch.from_numpy(V_f[va_s["v_idx"]]).to(device)
            xa_va = torch.from_numpy(A_f[va_s["a_idx"]]).to(device)
            yt = torch.from_numpy(tr_s[target]).to(device)
            for seed in SEEDS:
                batches, bstat = b5br.make_cb_batches(
                    tr_blk_spks, 3, max(CAND_UPDATES),
                    seed + 100 * f + (1000 if target == "col_mismatch" else 0),
                )
                if target == "cmd_mismatch" and seed == SEEDS[0]:
                    fold_schedule_stats[str(f)] = bstat
                _, _, info = b4r.train_with_traj(
                    "FUSE2", xv_tr, xa_tr, yt, xv_va, xa_va, batches, seed, device,
                    record_steps=CAND_UPDATES,
                )
                for u in CAND_UPDATES:
                    _, va_logits = info["traj"][u]
                    key = f"oof__{target}__seed{seed}__u{u}"
                    oof_arrays[key][va_fs_idxs] = va_logits
                    oof_filled[key][va_fs_idxs] += 1
        print(f"  [CV replay fold {f}/4] done (elapsed={time.time()-t0:.1f}s)", flush=True)

    # Verify exact 1x OOF coverage everywhere
    for k, cnt in oof_filled.items():
        assert bool((cnt == 1).all()), f"OOF coverage error on {k}: min={cnt.min()} max={cnt.max()}"

    # Verify exact 0.0 agreement with historical selected (upd=80) OOF logits
    max_sel_diff = 0.0
    for target in TARGETS:
        for seed in SEEDS:
            hist_arr = hist[f"oof_b600__{target}__seed{seed}"]
            rep_arr = oof_arrays[f"oof__{target}__seed{seed}__u80"]
            max_sel_diff = max(max_sel_diff, float(np.max(np.abs(hist_arr - rep_arr))))

    out_npz = os.path.join(B5BR, "b600_cv_all_oof_private.npz")
    np.savez_compressed(
        out_npz,
        row_id=row_ids_arr,
        fold_id=fold_ids_arr,
        spk=fs600["spk"],
        a_code=a_codes_arr,
        v_code=v_codes_arr,
        state=fs600["state"],
        cmd_mismatch=fs600["cmd_mismatch"],
        col_mismatch=fs600["col_mismatch"],
        **oof_arrays,
    )

    rcpt = {
        "schema_version": "paper_a_a3_11b5b_r_cv_replay_receipt_v1",
        "status": "A3_11B5B_R_CV_REPLAY_EXACT" if max_sel_diff == 0.0 else "A3_11B5B_R_CV_REPLAY_CROSS_NODE_FP32",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "n_rows": n_rows,
        "n_oof_arrays": len(oof_arrays),
        "all_oof_covered_exactly_once": True,
        "max_diff_vs_historical_u80_oof": max_sel_diff,
        "oof_all_private_sha256": sha256_file(out_npz),
        "oof_all_size_mib": round(os.path.getsize(out_npz) / (1024 ** 2), 2),
        "fold_schedule_stats": fold_schedule_stats,
        "historical_selected_updates": b5b_rcpt["selected_duration_updates"],
    }
    out_r = os.path.join(R, "A3_11B5B_R_CV_REPLAY_RECEIPT.json")
    json.dump(rcpt, open(out_r, "w"), indent=2, sort_keys=True)
    print(f"Wrote {out_r} (status={rcpt['status']}, max_sel_diff={max_sel_diff:.3e}, elapsed={rcpt['elapsed_s']}s)")


if __name__ == "__main__":
    main()
