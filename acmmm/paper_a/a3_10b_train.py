"""A3-10B deterministic two-stream training runner (CPU-only, resumable, atomic).

Trains:
  - Primary (720 runs): FUSE2 (360) + ADD2 (360) on k=[1,10,170], alpha=[0.01,0.10],
    directions=[up,down], targets=[color_diff,texture_diff], seeds=[42,1027,3407,67,666],
    assignments=[0,1,2], using shape-matched k10_shape_matched_v1.
  - Sensitivity (120 runs): FUSE2 k=10 using original A3-10A round-robin schedule.
Fixed 20 epochs, AdamW lr=0.001 wd=1e-4, exact a3_8b_core.ArmModel, stream-local weighted means,
no cross-stream normalization, no selection/calibration/tuning.
"""
from __future__ import annotations

import argparse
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
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # exact ArmModel

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_10A = os.path.join(DATA, "paper_a-a3_10a")
PRIV_10B = os.path.join(DATA, "paper_a-a3_10b")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
SUP_9D = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV_10B, "runs")

PROTO_PATH = os.path.join(P, "A3_10B_FROZEN_PROTOCOL.json")
FREEZE_PATH = os.path.join(R, "A3_10B_FREEZE_RECEIPT.json")
INV_PATH = os.path.join(PRIV_10A, "inventory_private_v1.json")
EXT_PATH = os.path.join(PRIV_10B, "schedule_extension_private_v1.json")
STD_PATH = os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")
FEAT_PATH = os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz")

SEEDS = [42, 1027, 3407, 67, 666]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
KS = [1, 10, 170]
ALPHAS = [0.01, 0.10]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
FIXED_EPOCHS = 20
LR = 0.001
WD = 1e-4


def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def enc_hash(model) -> str:
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(("e_v.", "e_a.")))
    return hashlib.sha256(b"".join(sd[k].detach().cpu().numpy().tobytes() for k in keys)).hexdigest()


def state_hash(state) -> str:
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atag(alpha: float) -> str:
    return f"{alpha:.2f}".replace(".", "p")


def build_tasks(mode: str = "all", only_seed: int | None = None) -> list[dict]:
    tasks = []
    # Primary: FUSE2 and ADD2 (360 each = 720)
    if mode in ("all", "primary", "fuse2", "add2"):
        arms = ["FUSE2", "ADD2"] if mode in ("all", "primary") else [mode.upper()]
        for arm in arms:
            for k in KS:
                variant = "k10_sm" if k == 10 else "primary"
                for alpha in ALPHAS:
                    for direction in DIRECTIONS:
                        for seed in SEEDS:
                            if only_seed is not None and seed != only_seed:
                                continue
                            for assignment in ASSIGNMENTS:
                                for target in TARGETS:
                                    tasks.append({
                                        "variant": variant,
                                        "arm": arm,
                                        "target": target,
                                        "direction": direction,
                                        "alpha": alpha,
                                        "k": k,
                                        "seed": seed,
                                        "assignment": assignment,
                                    })
    # Sensitivity: FUSE2 original round-robin k10 (120)
    if mode in ("all", "sensitivity", "fuse2"):
        for alpha in ALPHAS:
            for direction in DIRECTIONS:
                for seed in SEEDS:
                    if only_seed is not None and seed != only_seed:
                        continue
                    for assignment in ASSIGNMENTS:
                        for target in TARGETS:
                            tasks.append({
                                "variant": "k10_orig_rr",
                                "arm": "FUSE2",
                                "target": target,
                                "direction": direction,
                                "alpha": alpha,
                                "k": 10,
                                "seed": seed,
                                "assignment": assignment,
                            })
    return tasks


def run_dir(spec: dict) -> str:
    return os.path.join(
        RUN_DIR,
        spec["variant"],
        spec["arm"],
        spec["target"],
        spec["direction"],
        f"a{atag(spec['alpha'])}",
        f"k{spec['k']}",
        f"seed{spec['seed']}",
        f"assign{spec['assignment']}",
    )


def is_complete(path: str) -> bool:
    mp = os.path.join(path, "meta.json")
    if not os.path.exists(mp):
        return False
    try:
        m = json.load(open(mp))
    except Exception:
        return False
    if m.get("status") != "A3_10B_RUN_COMPLETE":
        return False
    for ep in PRIMARY_EPOCHS:
        if not os.path.exists(os.path.join(path, f"state_epoch{ep}.pt")):
            return False
    for fn in ("eval_logits.npz", "diag_epoch20_logits.npz"):
        if not os.path.exists(os.path.join(path, fn)):
            return False
    return True


def atomic_torch_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_npz_save(path: str, **arrays) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_context():
    fr = json.load(open(FREEZE_PATH))
    proto_sha = sha_file(PROTO_PATH)
    assert proto_sha == fr["protocol_sha256"], "Protocol SHA mismatch"
    ext_sha = sha_file(EXT_PATH)
    assert ext_sha == fr["schedule_extension_private"]["sha256"], "Extension SHA mismatch"
    proto = json.load(open(PROTO_PATH))
    inv_sha = sha_file(INV_PATH)
    assert inv_sha == proto["schedule_extension"]["a3_10a_inventory_sha256"], "Inventory SHA mismatch"

    inv = json.load(open(INV_PATH))
    ext = json.load(open(EXT_PATH))
    all_ids = inv["all_block_ids"]
    block_index = {b: i for i, b in enumerate(all_ids)}

    # Load and standardize features once using exact A3-9E standardization
    fz = np.load(FEAT_PATH)
    raw = fz["features"].astype(np.float32)
    sz = np.load(STD_PATH)
    mu = sz["mu"].astype(np.float32)
    sd = sz["sd"].astype(np.float32)
    std_feat = ((raw - mu[None, :]) / sd[None, :]).astype(np.float32)

    # Load q0 and q1 endpoint supports
    supports = {}
    for qname in ("q0", "q1"):
        z = np.load(os.path.join(SUP_9D, f"seed42_{qname}.npz"))
        i1 = z["slot1_feature_index"].astype(np.int64)
        i2 = z["slot2_feature_index"].astype(np.int64)
        supports[qname] = {
            "x1": torch.as_tensor(std_feat[i1]),
            "x2": torch.as_tensor(std_feat[i2]),
            "y": {
                "color_diff": torch.as_tensor(z["y_color_diff"].astype(np.int64), dtype=torch.long),
                "texture_diff": torch.as_tensor(z["y_texture_diff"].astype(np.int64), dtype=torch.long),
            },
            "w": z["weight_q"].astype(np.float64),
        }

    # Fixed evaluation role
    rz = np.load(os.path.join(SUP_9D, "fixed_evaluation_rows.npz"))
    ei1 = rz["slot1_feature_index"].astype(np.int64)
    ei2 = rz["slot2_feature_index"].astype(np.int64)
    ev = {
        "x1": torch.as_tensor(std_feat[ei1]),
        "x2": torch.as_tensor(std_feat[ei2]),
    }

    # Precompute background 170 x 160 indices & stream-local normalized weights (float64->float32)
    groups = inv["background_groups_block_ids"]
    base_w = supports["q0"]["w"]
    bg_idx_list = []
    bg_wn_list = []
    bg_mass_check = []
    for g in groups:
        idxs = np.concatenate([np.arange(block_index[b] * 16, block_index[b] * 16 + 16, dtype=np.int64) for b in g])
        wg = base_w[idxs]
        wn = wg / wg.sum()
        bg_idx_list.append(torch.as_tensor(idxs, dtype=torch.long))
        bg_wn_list.append(torch.as_tensor(wn, dtype=torch.float32))
        bg_mass_check.append(float(wn.sum()))

    return {
        "proto_sha": proto_sha,
        "ext_sha": ext_sha,
        "inv_sha": inv_sha,
        "std_sha": sha_file(STD_PATH),
        "inv": inv,
        "ext": ext,
        "block_index": block_index,
        "supports": supports,
        "ev": ev,
        "bg_idx": bg_idx_list,
        "bg_wn": bg_wn_list,
        "bg_mass_sum_max_err": max(abs(x - 1.0) for x in bg_mass_check),
    }


def get_dist_schedule(ctx: dict, spec: dict) -> tuple[list[torch.Tensor], str]:
    skey = f"{spec['seed']}|{spec['direction']}|a{spec['assignment']}"
    if spec["variant"] == "k10_sm":
        rec = ctx["ext"]["k10_shape_matched_schedules"][skey]
    elif spec["variant"] == "k10_orig_rr":
        rec = ctx["inv"]["schedules"][f"{skey}|k10"]
    else:
        rec = ctx["inv"]["schedules"][f"{skey}|k{spec['k']}"]
    bi = ctx["block_index"]
    upd_idx = [
        torch.as_tensor(np.arange(bi[b] * 16, bi[b] * 16 + 16, dtype=np.int64), dtype=torch.long)
        for b in rec["update_block_ids"]
    ]
    return upd_idx, rec["schedule_hash"]


def train_one(spec: dict, ctx: dict) -> dict:
    path = run_dir(spec)
    os.makedirs(path, exist_ok=True)
    if is_complete(path):
        return {"spec": spec, "skipped": True, "path": path}

    t0 = time.time()
    c0 = time.process_time()

    seed = int(spec["seed"])
    arm = spec["arm"]
    target = spec["target"]
    direction = spec["direction"]
    alpha = float(spec["alpha"])
    one_minus_alpha = 1.0 - alpha

    bg_sup = ctx["supports"]["q0" if direction == "up" else "q1"]
    dist_sup = ctx["supports"]["q1" if direction == "up" else "q0"]
    x1_bg, x2_bg, y_bg = bg_sup["x1"], bg_sup["x2"], bg_sup["y"][target]
    x1_d, x2_d, y_d = dist_sup["x1"], dist_sup["x2"], dist_sup["y"][target]
    bg_idx_list = ctx["bg_idx"]
    bg_wn_list = ctx["bg_wn"]
    dist_idx_list, sched_hash = get_dist_schedule(ctx, spec)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = C8.ArmModel(arm)
    enc_h = enc_hash(model)
    init_h = state_hash(model.state_dict())
    param_count = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, fused=True)

    ev_x1, ev_x2 = ctx["ev"]["x1"], ctx["ev"]["x2"]
    eval_logits = {}
    epoch_state_hashes = {}
    history = []

    # Pre-gather the 170 fixed deterministic update batches once per run (bit-for-bit identical tensors).
    batches = []
    for t in range(170):
        bi = bg_idx_list[t]
        bw = bg_wn_list[t]
        di = dist_idx_list[t]
        batches.append((
            torch.cat([x1_bg[bi], x1_d[di]], dim=0),
            torch.cat([x2_bg[bi], x2_d[di]], dim=0),
            y_bg[bi],
            y_d[di],
            bw,
        ))

    for ep in range(1, FIXED_EPOCHS + 1):
        model.train()
        ep_bg = 0.0
        ep_d = 0.0
        ep_tot = 0.0
        for x1_cat, x2_cat, y_bg_t, y_d_t, bw in batches:
            opt.zero_grad(set_to_none=True)
            logits = model(x1_cat, x2_cat)
            l_bg = torch.sum(bw * F.cross_entropy(logits[:160], y_bg_t, reduction="none"))
            l_d = torch.mean(F.cross_entropy(logits[160:], y_d_t, reduction="none"))
            loss = one_minus_alpha * l_bg + alpha * l_d
            loss.backward()
            opt.step()

            ep_bg += float(l_bg.item())
            ep_d += float(l_d.item())
            ep_tot += float(loss.item())

        history.append({
            "epoch": ep,
            "train_loss": ep_tot / 170.0,
            "bg_loss": ep_bg / 170.0,
            "dist_loss": ep_d / 170.0,
            "stream_mass_bg": one_minus_alpha,
            "stream_mass_dist": alpha,
        })

        if ep in PRIMARY_EPOCHS:
            state_ep = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epoch_state_hashes[str(ep)] = state_hash(state_ep)
            atomic_torch_save(state_ep, os.path.join(path, f"state_epoch{ep}.pt"))
            model.eval()
            with torch.no_grad():
                zev = model(ev_x1, ev_x2).numpy().astype(np.float32)
            eval_logits[f"evaluation_epoch{ep}"] = zev

    # Save epoch-20 diagnostics logits on full complementary & background supports (no further training)
    model.eval()
    with torch.no_grad():
        dist_all_logits = model(x1_d, x2_d).numpy().astype(np.float32)
        bg_all_logits = model(x1_bg, x2_bg).numpy().astype(np.float32)

    atomic_npz_save(os.path.join(path, "eval_logits.npz"), **eval_logits)
    atomic_npz_save(
        os.path.join(path, "diag_epoch20_logits.npz"),
        dist_all=dist_all_logits,
        bg_all=bg_all_logits,
    )

    file_hashes = {}
    for ep in PRIMARY_EPOCHS:
        fn = f"state_epoch{ep}.pt"
        file_hashes[fn] = sha_file(os.path.join(path, fn))
    file_hashes["eval_logits.npz"] = sha_file(os.path.join(path, "eval_logits.npz"))
    file_hashes["diag_epoch20_logits.npz"] = sha_file(os.path.join(path, "diag_epoch20_logits.npz"))

    elapsed_s = time.time() - t0
    cpu_s = time.process_time() - c0
    meta = {
        "schema_version": "paper_a_a3_10b_run_v1",
        "status": "A3_10B_RUN_COMPLETE",
        **spec,
        "schedule_hash": sched_hash,
        "init_encoder_hash": enc_h,
        "init_state_hash": init_h,
        "param_count": param_count,
        "fixed_epochs": FIXED_EPOCHS,
        "primary_epochs": PRIMARY_EPOCHS,
        "lr": LR,
        "weight_decay": WD,
        "threads": 1,
        "updates_per_epoch": 170,
        "bg_rows_per_update": 160,
        "dist_rows_per_update": 16,
        "bg_mass_sum_max_err": ctx["bg_mass_sum_max_err"],
        "realized_stream_mass_bg": one_minus_alpha,
        "realized_stream_mass_dist": alpha,
        "history": history,
        "epoch_state_hashes": epoch_state_hashes,
        "file_hashes": file_hashes,
        "elapsed_s": elapsed_s,
        "cpu_s": cpu_s,
        "protocol_sha256": ctx["proto_sha"],
        "schedule_extension_sha256": ctx["ext_sha"],
        "inventory_sha256": ctx["inv_sha"],
        "standardization_sha256": ctx["std_sha"],
    }
    tmp_meta = os.path.join(path, "meta.json.tmp")
    json.dump(meta, open(tmp_meta, "w"), indent=2, sort_keys=True)
    os.replace(tmp_meta, os.path.join(path, "meta.json"))
    print(
        f"[done {spec['variant']}/{arm}/{target}/{direction}/a{atag(alpha)}/k{spec['k']}/s{seed}/a{spec['assignment']}] "
        f"loss={history[-1]['train_loss']:.4f} bg={history[-1]['bg_loss']:.4f} dist={history[-1]['dist_loss']:.4f} "
        f"wall={elapsed_s:.2f}s cpu={cpu_s:.2f}s",
        flush=True,
    )
    return {"spec": spec, "skipped": False, "elapsed_s": elapsed_s, "cpu_s": cpu_s, "path": path}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="all", choices=["all", "primary", "sensitivity", "fuse2", "add2"])
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ctx = load_context()
    tasks = build_tasks(args.mode, args.only_seed)
    assigned = [t for i, t in enumerate(tasks) if i % args.shard_count == args.shard_index]
    if args.limit is not None:
        assigned = assigned[:args.limit]

    t0 = time.time()
    c0 = time.process_time()
    n_run = 0
    n_skip = 0
    for spec in assigned:
        res = train_one(spec, ctx)
        if res["skipped"]:
            n_skip += 1
        else:
            n_run += 1
    print(
        f"[worker shard {args.shard_index}/{args.shard_count} mode={args.mode}] "
        f"total={len(assigned)} run={n_run} skipped={n_skip} wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
