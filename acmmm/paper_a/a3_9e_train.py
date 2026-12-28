"""A3-9E CoMM competing-interaction training (frozen protocol; resumable CPU-only worker)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize_scalar

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # exact A3-8G architecture

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_9D = os.path.join(DATA, "paper_a-a3_9d")
PRIV_8F = os.path.join(DATA, "paper_a-a3_8f")
PRIV = os.path.join(DATA, "paper_a-a3_9e")
SUP_DIR = os.path.join(PRIV_9D, "comm_supports_private")
RUN_DIR = os.path.join(PRIV, "runs")
PROTO = os.path.join(P, "A3_9E_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_9E_FREEZE_RECEIPT.json")
STD_PATH = os.path.join(PRIV, "standardization_fit_selected_train_unique_private_v1.npz")
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ARMS = ["ADD2", "FUSE2"]
TARGETS = ["color_diff", "texture_diff"]
PRIMARY_EPOCHS = [1, 2, 5, 10, 20]
MAX_EPOCHS = 100
PATIENCE = 20
BATCH_SIZE = 256
LR = 0.001
WD = 1e-4
STATE_KEYS = {
    "color_diff": "y_color_diff",
    "texture_diff": "y_texture_diff",
}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def enc_hash(model):
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(("e_v.", "e_a.")))
    return hashlib.sha256(b"".join(sd[k].detach().cpu().numpy().tobytes() for k in keys)).hexdigest()


def state_hash(state):
    keys = sorted(state.keys())
    h = hashlib.sha256()
    for k in keys:
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def weighted_sel_nll(s, y, weights):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64); w = w / w.sum()
    el = np.logaddexp(0.0, s) - y * s
    nll = float(np.sum(w * el))
    pred = (s >= 0.0).astype(np.float64)
    acc = float(np.sum(w * (pred == y)))
    return nll, acc


def fit_temperature_weighted(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()
    def obj(log_t):
        T = math.exp(float(log_t))
        p = 1.0 / (1.0 + np.exp(-s / T))
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(np.sum(w * (-(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return {"T": float(math.exp(float(res.x))), "logT": float(res.x), "success": bool(res.success),
            "weighted_nll_at_T": obj(res.x), "weighted_nll_T1": obj(0.0)}


def qtag(q):
    return f"q{q:g}".replace(".", "p")


def build_tasks(only_variant=None, only_arm=None, only_target=None, only_q=None, only_seed=None):
    tasks = []
    for seed in SEEDS:
        if only_seed is not None and seed != only_seed:
            continue
        for target in TARGETS:
            if only_target is not None and target != only_target:
                continue
            for arm in ARMS:
                if only_arm is not None and arm != only_arm:
                    continue
                for q in Q_GRID:
                    if only_q is not None and abs(q - only_q) > 1e-12:
                        continue
                    if only_variant in (None, "ordinary"):
                        tasks.append({"variant": "ordinary", "arm": arm, "target": target, "q": q, "seed": seed})
                    if only_variant in (None, "swapped_head") and arm == "FUSE2" and abs(q - 1.0) < 1e-12:
                        tasks.append({"variant": "swapped_head", "arm": arm, "target": target, "q": q, "seed": seed})
    return tasks


def run_path(spec):
    return os.path.join(RUN_DIR, spec["variant"], spec["arm"], spec["target"], qtag(spec["q"]), f"seed{spec['seed']}")


def is_complete(path):
    mp = os.path.join(path, "meta.json")
    if not os.path.exists(mp):
        return False
    try:
        m = json.load(open(mp))
    except Exception:
        return False
    if m.get("status") != "A3_9E_RUN_COMPLETE":
        return False
    for ep in PRIMARY_EPOCHS:
        if not os.path.exists(os.path.join(path, f"state_epoch{ep}.pt")):
            return False
    for fn in ["state_secondary.pt", "primary_logits.npz", "secondary_logits.npz"]:
        if not os.path.exists(os.path.join(path, fn)):
            return False
    return True


def load_global():
    proto = json.load(open(PROTO)); fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    assert sha_file(STD_PATH) == fr["standardization_sha256"]
    z = np.load(os.path.join(PRIV_8F, "coMM_content_unique_features_private_v1.npz"))
    raw = z["features"].astype(np.float32)
    sz = np.load(STD_PATH)
    mu = sz["mu"].astype(np.float32); sd = sz["sd"].astype(np.float32)
    std_features = ((raw - mu[None, :]) / sd[None, :]).astype(np.float32)
    roles = {}
    for role in ["selection", "calibration", "evaluation"]:
        rz = np.load(os.path.join(SUP_DIR, f"fixed_{role}_rows.npz"))
        idx1 = rz["slot1_feature_index"].astype(np.int64); idx2 = rz["slot2_feature_index"].astype(np.int64)
        roles[role] = {
            "slot1": torch.as_tensor(std_features[idx1]),
            "slot2": torch.as_tensor(std_features[idx2]),
            "y": {"color_diff": torch.as_tensor(rz["y_color_diff"].astype(np.int64), dtype=torch.long),
                  "texture_diff": torch.as_tensor(rz["y_texture_diff"].astype(np.int64), dtype=torch.long)},
            "weights": rz["weight"].astype(np.float64),
        }
    return std_features, roles


def load_support(std_features, seed, q):
    z = np.load(os.path.join(SUP_DIR, f"seed{seed}_{qtag(q)}.npz"))
    idx1 = z["slot1_feature_index"].astype(np.int64); idx2 = z["slot2_feature_index"].astype(np.int64)
    return {
        "slot1": torch.as_tensor(std_features[idx1]),
        "slot2": torch.as_tensor(std_features[idx2]),
        "y": {"color_diff": torch.as_tensor(z["y_color_diff"].astype(np.int64), dtype=torch.long),
              "texture_diff": torch.as_tensor(z["y_texture_diff"].astype(np.int64), dtype=torch.long)},
        "weights": z["weight_q"].astype(np.float64),
    }


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_run(spec, std_features, roles):
    path = run_path(spec)
    os.makedirs(path, exist_ok=True)
    if is_complete(path):
        return {"spec": spec, "skipped": True, "path": path}
    t0 = time.time(); c0 = time.process_time()
    seed = int(spec["seed"]); target = spec["target"]; arm = spec["arm"]; q = float(spec["q"]); variant = spec["variant"]
    tr = load_support(std_features, seed, q)
    x1_tr = tr["slot1"]; x2_tr = tr["slot2"]
    y_tr = tr["y"][target]
    w_tr = torch.as_tensor(tr["weights"], dtype=torch.float32)
    n = x1_tr.shape[0]
    assert n == 27200
    torch.manual_seed(seed); np.random.seed(seed)
    model = C8.ArmModel(arm)
    enc_h = enc_hash(model)
    if variant == "swapped_head":
        assert arm == "FUSE2"
        with torch.no_grad():
            w = model.head.weight.clone(); b = model.head.bias.clone()
            model.head.weight.copy_(w.flip(0)); model.head.bias.copy_(b.flip(0))
    init_h = state_hash(model.state_dict())
    param_count = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed + 100003)
    sel = roles["selection"]; cal = roles["calibration"]; ev = roles["evaluation"]
    y_sel = sel["y"][target].numpy().astype(np.int64); w_sel = sel["weights"]
    best_val = float("inf"); best_epoch = 0; best_state = None; bad = 0; history = []
    primary_logits = {}
    primary_epoch_state_hashes = {}
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        ep_loss = 0.0; seen = 0
        for st in range(0, n, BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits = model(x1_tr[idx], x2_tr[idx])
            el = F.cross_entropy(logits, y_tr[idx], reduction="none")
            wb = w_tr[idx]; wb = wb / wb.mean()
            loss = torch.mean(el * wb)
            loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            zse = model(sel["slot1"], sel["slot2"])
            sse = (zse[:, 1] - zse[:, 0]).numpy().astype(np.float64)
            val_nll, val_acc = weighted_sel_nll(sse, y_sel, w_sel)
        history.append({"epoch": ep, "train_loss": ep_loss / max(1, seen), "val_sel_nll": val_nll, "val_sel_acc": val_acc})
        if ep in PRIMARY_EPOCHS:
            state_ep = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            primary_epoch_state_hashes[str(ep)] = state_hash(state_ep)
            atomic_torch_save(state_ep, os.path.join(path, f"state_epoch{ep}.pt"))
            with torch.no_grad():
                zev = model(ev["slot1"], ev["slot2"]).numpy().astype(np.float32)
            primary_logits[f"evaluation_epoch{ep}"] = zev
        if val_nll < best_val - 1e-6:
            best_val = val_nll; best_epoch = ep; bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no best state {spec}")
    assert len(history) >= 20
    atomic_torch_save(best_state, os.path.join(path, "state_secondary.pt"))
    tmp_primary = os.path.join(path, "primary_logits.npz")
    np.savez(tmp_primary + ".npz", **primary_logits)
    os.replace(tmp_primary + ".npz", tmp_primary)
    # secondary selected state role logits and calibration temperature
    model.load_state_dict(best_state); model.eval()
    sec_logits = {}
    with torch.no_grad():
        for role_name, role in [("selection", sel), ("calibration", cal), ("evaluation", ev)]:
            sec_logits[role_name] = model(role["slot1"], role["slot2"]).numpy().astype(np.float32)
    s_cal = (sec_logits["calibration"][:, 1] - sec_logits["calibration"][:, 0]).astype(np.float64)
    Tfit = fit_temperature_weighted(s_cal, cal["y"][target].numpy().astype(np.int64), cal["weights"])
    tmp_sec = os.path.join(path, "secondary_logits.npz")
    np.savez(tmp_sec + ".npz", **sec_logits)
    os.replace(tmp_sec + ".npz", tmp_sec)
    file_hashes = {}
    for ep in PRIMARY_EPOCHS:
        fn = f"state_epoch{ep}.pt"; file_hashes[fn] = sha_file(os.path.join(path, fn))
    file_hashes["state_secondary.pt"] = sha_file(os.path.join(path, "state_secondary.pt"))
    file_hashes["primary_logits.npz"] = sha_file(os.path.join(path, "primary_logits.npz"))
    file_hashes["secondary_logits.npz"] = sha_file(os.path.join(path, "secondary_logits.npz"))
    meta = {
        "schema_version": "paper_a_a3_9e_run_v1", "status": "A3_9E_RUN_COMPLETE",
        "variant": variant, "arm": arm, "target": target, "q": q, "seed": seed,
        "selected_epoch": int(best_epoch), "selected_val_nll": float(best_val),
        "n_epochs_run": len(history), "temperature": float(Tfit["T"]), "temperature_fit": Tfit,
        "history": history, "primary_epoch_state_hashes": primary_epoch_state_hashes,
        "init_encoder_hash": enc_h, "init_state_hash": init_h, "param_count": param_count,
        "lr": LR, "weight_decay": WD, "batch_size": BATCH_SIZE, "threads": 1,
        "file_hashes": file_hashes, "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0,
        "protocol_sha256": sha_file(PROTO), "standardization_sha256": sha_file(STD_PATH),
    }
    tmp_meta = os.path.join(path, "meta.json.tmp")
    json.dump(meta, open(tmp_meta, "w"), indent=2, sort_keys=True)
    os.replace(tmp_meta, os.path.join(path, "meta.json"))
    print(f"[done {variant}/{arm}/{target}/q{q:g}/seed{seed}] epochs={len(history)} sel_ep={best_epoch} T={Tfit['T']:.4f} wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s", flush=True)
    return {"spec": spec, "skipped": False, "n_epochs_run": len(history), "selected_epoch": int(best_epoch),
            "elapsed_s": time.time() - t0, "cpu_s": time.process_time() - c0, "path": path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--only-variant", type=str, default=None)
    ap.add_argument("--only-arm", type=str, default=None)
    ap.add_argument("--only-target", type=str, default=None)
    ap.add_argument("--only-q", type=float, default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    std_features, roles = load_global()
    tasks = build_tasks(args.only_variant, args.only_arm, args.only_target, args.only_q, args.only_seed)
    assigned = [t for i, t in enumerate(tasks) if i % args.shard_count == args.shard_index]
    t0 = time.time(); c0 = time.process_time(); completed = 0
    for i, spec in enumerate(assigned):
        res = train_run(spec, std_features, roles)
        completed += 1
    print(f"[worker shard {args.shard_index}/{args.shard_count}] tasks={len(assigned)} completed={completed} wall={time.time()-t0:.1f}s cpu={time.process_time()-c0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
