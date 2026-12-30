"""A3-11C2C Phase 1 — Fit-only training for ALL 220 conditions (80 new k20_a1/a2 + 140 C2B).

SEPARATED from dev scoring. ZERO dev/eval scoring happens in this script.
Extends exact C1 schedule prefixes for k20_a1/k20_a2 -> 480 updates.
Verifies all 3 k20 assignments are pairwise disjoint, nested in B200, and E-disjoint.
Persists ALL 1,760 private checkpoint states (220 x 8) and enforces C1 alpha=0.10 parameter
parity + C2A/C2B fit parity BEFORE proceeding to Phase 2 dev scoring.
"""
from __future__ import annotations

import collections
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
import a3_11b3_train_and_select as b3t
import a3_11c1_train as c1t

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B5A = os.path.join(DATA, "paper_a-a3_11b5a")
C1 = os.path.join(DATA, "paper_a-a3_11c1")
C2A = os.path.join(DATA, "paper_a-a3_11c2a")
C2C = os.path.join(DATA, "paper_a-a3_11c2c")
CKPT_C1 = os.path.join(C1, "checkpoints")
CKPT_C2C = os.path.join(C2C, "checkpoints")
MAN_V2 = os.path.join(B5A, "nested_inventories_20fit_v2.json")
FEAT_B5A = os.path.join(B5A, "features", "b5a_all_features_private.npz")
SCHED_C1 = os.path.join(C1, "paired_schedules_v1.npz")
SCHED_C2A = os.path.join(C2A, "extended_schedules_480_v1.npz")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
DIRECTIONS = ["q0_bg_q1_dist", "q1_bg_q0_dist"]
K_LEVELS = ["k20_a0", "k20_a1", "k20_a2", "k200", "k600"]
ALPHAS = [0.10, 0.50]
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_C2C, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    man = json.load(open(MAN_V2))
    fb5 = np.load(FEAT_B5A, allow_pickle=False)
    sched_c1 = np.load(SCHED_C1, allow_pickle=False)
    sched_c2a = np.load(SCHED_C2A, allow_pickle=False)
    k_rcpt = json.load(open(os.path.join(R, "A3_11B5B_NESTED_K_RECEIPT.json")))
    kman = json.load(open(k_rcpt["private_manifest_path"]))
    c2a_full = list(csv.DictReader(open(os.path.join(P, "A3_11C2A_TRAJ_FULL.csv"))))
    c2a_map = {(r["dl"], float(r["alpha"]), r["target"], r["direction"], int(r["seed"]), int(r["step"])): r for r in c2a_full}

    feat_sha = sha256_file(FEAT_B5A)
    spks_arr, codes_arr = fb5["spks"], fb5["codes"]
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(spks_arr, codes_arr))}
    raw_media = {(r["spk"], r["code"]): r for r in man["recordings"].values()}
    b600, b200 = man["inventories"]["B600"], man["inventories"]["B200"]

    # Verify all 3 k20 assignments pairwise disjoint, nested in B200, and E-disjoint
    blk_sig = lambda b: (b["spk"], tuple(sorted((k, tuple(sorted(rc["code"] for rc in v))) for k, v in b["cells"].items())))
    b600_sig_to_idx = {blk_sig(b): i for i, b in enumerate(b600)}
    b200_idxs = {b600_sig_to_idx[blk_sig(b)] for b in b200}
    E_idxs = set(range(600)) - b200_idxs
    k20_sets = []
    by_spk_k20 = {}
    for a in kman["assignments"]:
        aid = a["assignment_id"]
        idxs = {b600_sig_to_idx[blk_sig(b)] for b in a["k20_blocks"]}
        assert len(idxs) == 20 and idxs.issubset(b200_idxs) and len(idxs & E_idxs) == 0
        k20_sets.append(idxs)
        by_spk = collections.defaultdict(list)
        for bi in sorted(idxs):
            by_spk[b600[bi]["spk"]].append(bi)
        by_spk_k20[f"k20_a{aid}"] = dict(by_spk)
    assert len(k20_sets[0] & k20_sets[1]) == 0 and len(k20_sets[0] & k20_sets[2]) == 0 and len(k20_sets[1] & k20_sets[2]) == 0

    # Build extended 480-update schedule archive covering ALL 5 dist levels (bit-exact C1 prefix!)
    dist_scheds = {}
    for dl in ("k20_a0", "k200", "k600"):
        for sd in SEEDS:
            dist_scheds[f"{dl}__s{sd}"] = sched_c2a[f"dist__{dl}__s{sd}"].copy()
    for dl, off in (("k20_a1", 1000), ("k20_a2", 2000)):
        for sd in SEEDS:
            ext = make_cb_block_schedule(by_spk_k20[dl], 3, N_UPDATES, sd + 20000 + off)
            assert np.array_equal(ext[:120], sched_c1[f"dist__{dl}__s{sd}"]), f"C1 prefix mismatch {dl} s{sd}"
            dist_scheds[f"{dl}__s{sd}"] = ext
    bg_scheds = {sd: sched_c2a[f"bg__s{sd}"].copy() for sd in SEEDS}

    sched_all_path = os.path.join(C2C, "schedules_c2c_480_v1.npz")
    np.savez_compressed(
        sched_all_path,
        **{f"bg__s{sd}": v for sd, v in bg_scheds.items()},
        **{f"dist__{k}": v for k, v in dist_scheds.items()},
    )
    sched_sha = sha256_file(sched_all_path)

    # Fit-only B600 preprocessing
    b600_recs = {(b["spk"], rc["code"]) for b in b600 for cl in b["cells"].values() for rc in cl}
    rm600 = np.array([(str(s), str(c)) in b600_recs for s, c in zip(spks_arr, codes_arr)])
    A_raw, V_raw = fb5["audio_4bin"].astype(np.float32), fb5["video_mean"].astype(np.float32)
    a_mu, a_sd = A_raw[rm600].mean(0, keepdims=True), A_raw[rm600].std(0, keepdims=True) + 1e-6
    _, _, Vt = np.linalg.svd(((A_raw[rm600] - a_mu) / a_sd).astype(np.float64), full_matrices=False)
    A_f = (((A_raw - a_mu) / a_sd).astype(np.float64) @ Vt[:128].T).astype(np.float32)
    v_mu, v_sd = V_raw[rm600].mean(0, keepdims=True), V_raw[rm600].std(0, keepdims=True) + 1e-6
    V_f = ((V_raw - v_mu) / v_sd).astype(np.float32)
    pre_path = os.path.join(C2C, "b600_preprocessing_private.npz")
    np.savez_compressed(pre_path, a_mu=a_mu, a_sd=a_sd, pca_vt128=Vt[:128], v_mu=v_mu, v_sd=v_sd)
    pre_sha = sha256_file(pre_path)

    A_t, V_t = torch.from_numpy(A_f).to(device), torch.from_numpy(V_f).to(device)
    st_q0 = c1t.build_stream_tensors(b600, raw_media, feat_idx, "q0")
    st_q1 = c1t.build_stream_tensors(b600, raw_media, feat_idx, "q1_M0")

    # Exact 220 runs
    run_specs = [
        {"dl": dl, "alpha": a, "direction": d, "seed": sd, "target": t}
        for dl in K_LEVELS for a in ALPHAS for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ] + [
        {"dl": "alpha0_ctrl", "alpha": 0.0, "direction": d, "seed": sd, "target": t}
        for d in DIRECTIONS for sd in SEEDS for t in TARGETS
    ]
    assert len(run_specs) == 220

    rec_set = set(RECORD_STEPS)
    all600 = np.arange(600, dtype=np.int64)
    max_c1_diff = 0.0
    max_c2a_diff = 0.0
    n_ckpts = 0
    n_nonfinite = 0

    for ri, spec in enumerate(run_specs):
        dl, a, d, sd, t = spec["dl"], spec["alpha"], spec["direction"], spec["seed"], spec["target"]
        is_a0 = (a == 0.0)
        bg_q0 = (d == "q0_bg_q1_dist")
        bg_st, d_st = (st_q0, st_q1) if bg_q0 else (st_q1, st_q0)
        bg_b = bg_scheds[sd]
        d_b = None if is_a0 else dist_scheds[f"{dl}__s{sd}"]
        rid = f"{dl}__a{a}__{t}__{d}__s{sd}"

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

            model.eval()
            if (not is_a0) and a == 0.10 and step in (40, 80, 120):
                ck1 = torch.load(os.path.join(CKPT_C1, f"pri__{dl}__{t}__{d}__a0.1_s{sd}__u{step}.pt"), map_location="cpu")
                for kp, vp in model.state_dict().items():
                    max_c1_diff = max(max_c1_diff, float(torch.max(torch.abs(vp.detach().cpu() - ck1["state_dict"][kp]))))

            if dl in ("k20_a0", "k200", "k600", "alpha0_ctrl"):
                with torch.no_grad():
                    vi_b = torch.from_numpy(bg_st["v_idx"][all600].reshape(-1)).to(device)
                    ai_b = torch.from_numpy(bg_st["a_idx"][all600].reshape(-1)).to(device)
                    lg_b = model(V_t[vi_b], A_t[ai_b])
                    acc_b = float(((lg_b[:, 1] >= lg_b[:, 0]).cpu().numpy() == (bg_st[t][all600].reshape(-1) >= 0.5)).mean())
                    vi_c = torch.from_numpy(d_st["v_idx"][all600].reshape(-1)).to(device)
                    ai_c = torch.from_numpy(d_st["a_idx"][all600].reshape(-1)).to(device)
                    lg_c = model(V_t[vi_c], A_t[ai_c])
                    acc_c = float(((lg_c[:, 1] >= lg_c[:, 0]).cpu().numpy() == (d_st[t][all600].reshape(-1) >= 0.5)).mean())
                c2a_r = c2a_map[(dl, a, t, d, sd, step)]
                max_c2a_diff = max(max_c2a_diff, abs(acc_b - float(c2a_r["bg_acc"])), abs(acc_c - float(c2a_r["common_dist_acc"])))

            torch.save({
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "spec": spec,
                "step": step,
                "feat_sha256": feat_sha,
                "pre_sha256": pre_sha,
                "sched_sha256": sched_sha,
            }, os.path.join(CKPT_C2C, f"{rid}__u{step}.pt"))
            n_ckpts += 1

        if (ri + 1) % 55 == 0 or (ri + 1) == len(run_specs):
            print(f"  [{ri+1}/220] {rid} (ckpts={n_ckpts}, elapsed={time.time()-t0:.1f}s)", flush=True)

    assert n_ckpts == 1760 and n_nonfinite == 0
    assert max_c1_diff == 0.0, f"C1 parity failed: {max_c1_diff}"
    assert max_c2a_diff == 0.0, f"C2A parity failed: {max_c2a_diff}"

    rcpt = {
        "schema_version": "paper_a_a3_11c2c_train_receipt_v1",
        "status": "A3_11C2C_TRAIN_PARITY_VERIFIED",
        "date": "2026-12-30",
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "n_runs": 220,
        "n_checkpoints_saved": n_ckpts,
        "n_nonfinite": n_nonfinite,
        "all_3_k20_disjoint_nested_e_disjoint": True,
        "max_c1_alpha010_param_parity_diff": max_c1_diff,
        "max_c2a_metric_parity_diff": max_c2a_diff,
        "feat_sha256": feat_sha,
        "pre_sha256": pre_sha,
        "sched_sha256": sched_sha,
    }
    json.dump(rcpt, open(os.path.join(R, "A3_11C2C_TRAIN_RECEIPT.json"), "w"), indent=2, sort_keys=True)
    print(f"DONE train: 220 runs, {n_ckpts} ckpts, c1_diff={max_c1_diff:.2e}, c2a_diff={max_c2a_diff:.2e}, elapsed={rcpt['elapsed_s']}s")


if __name__ == "__main__":
    main()
