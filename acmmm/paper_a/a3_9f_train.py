"""A3-9F low-budget interaction acquisition training: FUSE2 fixed epoch20 only (resumable CPU worker)."""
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
import a3_8b_core as C8

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_9E = os.path.join(DATA, "paper_a-a3_9e")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9f")
SUP_DIR_9D = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV, "runs")
PROTO = os.path.join(P, "A3_9F_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_9F_FREEZE_RECEIPT.json")
PRIV_MAN = os.path.join(PRIV, "lowbudget_supports_private_v1.json")
STD_PATH = os.path.join(PRIV_9E, "standardization_fit_selected_train_unique_private_v1.npz")
SEEDS = [42, 1027, 3407, 67, 666]
K_NEW = [1, 2, 5, 10, 20, 50, 100]
DIRECTIONS = ["up", "down"]
ASSIGNMENTS = [0, 1, 2]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
MAX_EPOCHS = 20
BATCH_SIZE = 256
LR = 0.001
WD = 1e-4
SUPPORT_FIELDS = ["block_id", "state", "orientation", "slot1_image_id", "slot2_image_id",
                  "slot1_feature_index", "slot2_feature_index", "slot1_render_set", "slot2_render_set",
                  "slot1_color", "slot2_color", "slot1_texture", "slot2_texture",
                  "y_color_diff", "y_texture_diff", "weight_q", "shape"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        h.update(k.encode()); h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def enc_hash(model):
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(("e_v.", "e_a.")))
    return hashlib.sha256(b"".join(sd[k].detach().cpu().numpy().tobytes() for k in keys)).hexdigest()


def support_hash(arrays):
    h = hashlib.sha256()
    for k in SUPPORT_FIELDS:
        a = arrays[k]
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def run_path(seed, direction, assignment, k, target):
    return os.path.join(RUN_DIR, f"seed{seed}", direction, f"a{assignment}", f"k{k}", target)


def is_complete(path):
    mp = os.path.join(path, "meta.json")
    if not os.path.exists(mp):
        return False
    try:
        m = json.load(open(mp))
    except Exception:
        return False
    if m.get("status") != "A3_9F_RUN_COMPLETE":
        return False
    for ep in PRIMARY_EPOCHS:
        if not os.path.exists(os.path.join(path, f"state_epoch{ep}.pt")):
            return False
    return os.path.exists(os.path.join(path, "primary_logits.npz"))


def build_tasks(only_seed=None, only_direction=None, only_assignment=None, only_k=None, only_target=None):
    tasks = []
    for seed in SEEDS:
        if only_seed is not None and seed != only_seed:
            continue
        for direction in DIRECTIONS:
            if only_direction is not None and direction != only_direction:
                continue
            for a in ASSIGNMENTS:
                if only_assignment is not None and a != only_assignment:
                    continue
                for k in K_NEW:
                    if only_k is not None and k != only_k:
                        continue
                    for target in TARGETS:
                        if only_target is not None and target != only_target:
                            continue
                        tasks.append({"seed": seed, "direction": direction, "assignment": a, "k": k, "target": target})
    return tasks


def load_global():
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    fr9e = json.load(open(os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")))
    assert sha_file(STD_PATH) == fr9e["standardization_sha256"]
    z = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    raw = z["features"].astype(np.float32)
    sz = np.load(STD_PATH)
    mu = sz["mu"].astype(np.float32); sd = sz["sd"].astype(np.float32)
    std_features = ((raw - mu[None, :]) / sd[None, :]).astype(np.float32)
    # base q0/q1 support arrays (identical across seeds verified at preflight)
    q0 = np.load(os.path.join(SUP_DIR_9D, "seed42_q0.npz"))
    q1 = np.load(os.path.join(SUP_DIR_9D, "seed42_q1.npz"))
    base = {}
    for k in SUPPORT_FIELDS:
        base[k] = (q0[k].reshape(1700, 16), q1[k].reshape(1700, 16))
    bid_order = [str(x) for x in q0["block_id"].reshape(1700, 16)[:, 0].tolist()]
    # evaluation fixed role
    ez = np.load(os.path.join(SUP_DIR_9D, "fixed_evaluation_rows.npz"))
    ei1 = ez["slot1_feature_index"].astype(np.int64); ei2 = ez["slot2_feature_index"].astype(np.int64)
    eval_data = {"x1": torch.as_tensor(std_features[ei1]), "x2": torch.as_tensor(std_features[ei2])}
    man = json.load(open(PRIV_MAN))
    return std_features, base, bid_order, eval_data, man, fr


def make_support_arrays(base, bid_order, support_spec):
    chosen = set(support_spec["distinguishing_block_ids"])
    if support_spec["direction"] == "up":
        cf = np.asarray([b in chosen for b in bid_order], dtype=bool)
    else:
        cf = np.asarray([b not in chosen for b in bid_order], dtype=bool)
    arr = {}
    for k in SUPPORT_FIELDS:
        a0, a1 = base[k]
        arr[k] = np.where(cf[:, None], a1, a0).reshape(-1)
    return arr


def train_run(spec, global_data):
    std_features, base, bid_order, eval_data, man, fr = global_data
    path = run_path(spec["seed"], spec["direction"], spec["assignment"], spec["k"], spec["target"])
    os.makedirs(path, exist_ok=True)
    if is_complete(path):
        return {"spec": spec, "skipped": True}
    t0 = time.time(); c0 = time.process_time()
    mkey = f"{spec['seed']}|{spec['direction']}|{spec['assignment']}|k{spec['k']}"
    support_spec = man["supports"][mkey]
    arr = make_support_arrays(base, bid_order, support_spec)
    sh = support_hash(arr)
    assert sh == support_spec["support_hash"], f"support hash mismatch {mkey}"
    i1 = arr["slot1_feature_index"].astype(np.int64); i2 = arr["slot2_feature_index"].astype(np.int64)
    x1 = torch.as_tensor(std_features[i1]); x2 = torch.as_tensor(std_features[i2])
    ykey = "y_color_diff" if spec["target"] == "color_diff" else "y_texture_diff"
    y = torch.as_tensor(arr[ykey].astype(np.int64), dtype=torch.long)
    wt = torch.as_tensor(arr["weight_q"].astype(np.float64), dtype=torch.float32)
    n = x1.shape[0]; assert n == 27200
    seed = int(spec["seed"])
    torch.manual_seed(seed); np.random.seed(seed)
    model = C8.ArmModel("FUSE2")
    en_h = enc_hash(model); init_h = state_hash(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed + 100003)
    history = []; primary_logits = {}
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n, generator=gen); ep_loss = 0.0; seen = 0
        for st in range(0, n, BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits = model(x1[idx], x2[idx])
            el = F.cross_entropy(logits, y[idx], reduction="none")
            wb = wt[idx]; wb = wb / wb.mean()
            loss = torch.mean(el * wb)
            loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        history.append({"epoch": ep, "train_loss": ep_loss / max(1, seen)})
        if ep in PRIMARY_EPOCHS:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tmp = os.path.join(path, f"state_epoch{ep}.pt.tmp"); torch.save(state, tmp); os.replace(tmp, os.path.join(path, f"state_epoch{ep}.pt"))
            model.eval()
            with torch.no_grad():
                zev = model(eval_data["x1"], eval_data["x2"]).numpy().astype(np.float32)
            primary_logits[f"evaluation_epoch{ep}"] = zev
            model.train()
    tmpn = os.path.join(path, "primary_logits.npz.tmp")
    np.savez(tmpn, **primary_logits)
    os.replace(tmpn + ".npz", os.path.join(path, "primary_logits.npz"))
    file_hashes = {}
    for ep in PRIMARY_EPOCHS:
        file_hashes[f"state_epoch{ep}.pt"] = sha_file(os.path.join(path, f"state_epoch{ep}.pt"))
    file_hashes["primary_logits.npz"] = sha_file(os.path.join(path, "primary_logits.npz"))
    meta = {"schema_version": "paper_a_a3_9f_run_v1", "status": "A3_9F_RUN_COMPLETE",
            "seed": seed, "direction": spec["direction"], "assignment": spec["assignment"], "k": spec["k"],
            "target": spec["target"], "arm": "FUSE2", "q_nominal": support_spec["q_nominal"],
            "support_hash": sh, "init_encoder_hash": en_h, "init_state_hash": init_h,
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "lr": LR, "weight_decay": WD, "batch_size": BATCH_SIZE, "epochs": MAX_EPOCHS, "threads": 1,
            "history": history, "file_hashes": file_hashes, "elapsed_s": time.time() - t0,
            "cpu_s": time.process_time() - c0, "protocol_sha256": sha_file(PROTO),
            "standardization_sha256": sha_file(STD_PATH)}
    tmpm = os.path.join(path, "meta.json.tmp"); json.dump(meta, open(tmpm, "w"), indent=2, sort_keys=True)
    os.replace(tmpm, os.path.join(path, "meta.json"))
    print(f"[done seed{seed}/{spec['direction']}/a{spec['assignment']}/k{spec['k']}/{spec['target']}] wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s", flush=True)
    return {"spec": spec, "skipped": False, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--only-direction", type=str, default=None)
    ap.add_argument("--only-assignment", type=int, default=None)
    ap.add_argument("--only-k", type=int, default=None)
    ap.add_argument("--only-target", type=str, default=None)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    global_data = load_global()
    tasks = build_tasks(args.only_seed, args.only_direction, args.only_assignment, args.only_k, args.only_target)
    assigned = [t for i, t in enumerate(tasks) if i % args.shard_count == args.shard_index]
    t0 = time.time(); c0 = time.process_time(); done = 0
    for spec in assigned:
        train_run(spec, global_data); done += 1
    print(f"[worker shard {args.shard_index}/{args.shard_count}] tasks={len(assigned)} done={done} wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
