"""A3-8F matched ADD2/FUSE2 training on frozen attribute-controlled CoMM rectangles.

Uses exact A3-8B/A3-8D ArmModel, optimizer, lr grid, early stopping and
calibration methodology. Fit only on fit-role manifests; select on selection;
calibrate on calibration; evaluation untouched. CPU-only deterministic resume.
"""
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
import a3_8b_core as C8  # noqa: E402

R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA, "paper_a-a3_8f")
QDIR = os.path.join(STAGE, "quartets")
CAND_DIR = os.path.join(STAGE, "candidates")
MODEL_DIR = os.path.join(STAGE, "models")
SEL_DIR = os.path.join(STAGE, "selected")
PROTO = os.path.join(P, "A3_8F_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8F_FROZEN_PROTOCOL_RECEIPT.json")
TRAIN_RECEIPT = os.path.join(R, "A3_8F_TRAINING_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "FUSE2"]
LR_GRID = [0.001, 0.003]
ROLES = ["fit", "selection", "calibration", "evaluation"]
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 20
WD = 1e-4


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def enc_hash(model):
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(("e_v.", "e_a.")))
    return hashlib.sha256(b"".join(sd[k].detach().cpu().numpy().tobytes() for k in keys)).hexdigest()


def load_data():
    proto = json.load(open(PROTO))
    fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    fz = np.load(os.path.join(STAGE, "coMM_content_unique_features_private_v1.npz"))
    features = fz["features"].astype(np.float32)
    sz = np.load(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz"))
    mu = sz["mu"].astype(np.float32)
    sd = sz["sd"].astype(np.float32)
    assert sha_file(os.path.join(STAGE, "standardization_fit_unique_private_v1.npz")) == fr["standardization_sha256"]
    std_features = ((features - mu[None, :]) / sd[None, :]).astype(np.float32)
    data = {}
    for role in ROLES:
        mp = os.path.join(QDIR, f"{role}_rectangles.json")
        assert sha_file(mp) == proto["data"]["manifests"][role]["sha256"]
        rows = json.load(open(mp))["rows"]
        i1 = np.asarray([r["slot1_feature_index"] for r in rows], dtype=np.int64)
        i2 = np.asarray([r["slot2_feature_index"] for r in rows], dtype=np.int64)
        data[role] = {
            "slot1": std_features[i1],
            "slot2": std_features[i2],
            "y_bin": np.asarray([r["y_bin"] for r in rows], dtype=np.int64),
            "weights": np.asarray([r["weight_shape_equal"] for r in rows], dtype=np.float64),
            "n_rows": len(rows),
        }
    return proto, data


def weighted_sel_nll(s, yb, weights):
    s = np.asarray(s, dtype=np.float64)
    yb = np.asarray(yb, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    el = np.logaddexp(0.0, s) - yb * s
    nll = float(np.sum(w * el))
    pred = (s >= 0.0).astype(np.float64)
    acc = float(np.sum(w * (pred == yb)))
    return nll, acc


def fit_temperature_weighted(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()

    def obj(log_t):
        T = math.exp(float(log_t))
        p = 1.0 / (1.0 + np.exp(-s / T))
        pc = np.clip(p, 1e-12, 1.0 - 1e-12)
        el = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
        return float(np.sum(w * el))

    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return {"T": float(math.exp(float(res.x))), "logT": float(res.x), "success": bool(res.success),
            "weighted_nll_at_T": obj(res.x), "weighted_nll_T1": obj(0.0)}


def fit_candidate(arm, seed, lr, data):
    jp = os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.json")
    pt = os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.pt")
    if os.path.exists(jp) and os.path.exists(pt):
        return json.load(open(jp))
    t0 = time.time()
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    model = C8.ArmModel(arm)
    init_hash = enc_hash(model)
    tr = data["fit"]; se = data["selection"]
    x1_tr = torch.as_tensor(tr["slot1"], dtype=torch.float32)
    x2_tr = torch.as_tensor(tr["slot2"], dtype=torch.float32)
    y_tr = torch.as_tensor(tr["y_bin"], dtype=torch.long)
    w_tr = torch.as_tensor(tr["weights"], dtype=torch.float32)
    x1_se = torch.as_tensor(se["slot1"], dtype=torch.float32)
    x2_se = torch.as_tensor(se["slot2"], dtype=torch.float32)
    y_se = se["y_bin"]; w_se = se["weights"]
    n = x1_tr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=WD)
    gen = torch.Generator().manual_seed(int(seed) + 100003)
    best_val = float("inf"); best_epoch = 0; best_state = None; bad = 0
    history = []
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        ep_loss = 0.0; seen = 0
        for st in range(0, n, BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits = model(x1_tr[idx], x2_tr[idx])
            el = F.cross_entropy(logits, y_tr[idx], reduction="none")
            wb = w_tr[idx]
            wb = wb / wb.mean()
            loss = torch.mean(el * wb)
            loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            z_se = model(x1_se, x2_se)
            s_se = (z_se[:, 1] - z_se[:, 0]).cpu().numpy().astype(np.float64)
            val_nll, val_acc = weighted_sel_nll(s_se, y_se, w_se)
        history.append({"epoch": ep, "lr": float(lr), "train_loss": ep_loss / max(1, seen),
                        "val_sel_nll": val_nll, "val_sel_acc": val_acc})
        if val_nll < best_val - 1e-6:
            best_val = val_nll; best_epoch = ep; bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no best state {arm} {seed} {lr}")
    os.makedirs(CAND_DIR, exist_ok=True)
    tmp = pt + ".tmp"; torch.save(best_state, tmp); os.replace(tmp, pt)
    meta = {"arm": arm, "seed": int(seed), "lr": float(lr), "best_epoch": int(best_epoch),
            "best_val_nll": float(best_val), "n_epochs_run": len(history),
            "init_encoder_hash": init_hash,
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "history": history, "elapsed_s": time.time() - t0,
            "state_relative": f"paper_a-a3_8f/candidates/{os.path.basename(pt)}",
            "state_sha256": sha_file(pt)}
    tmpj = jp + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, jp)
    print(f"[cand {arm} seed{seed} lr{lr}] epoch={best_epoch} val={best_val:.6f} "
          f"epochs_run={len(history)} t={time.time()-t0:.1f}s", flush=True)
    return meta


def select_and_calibrate(arm, seed, data):
    sj = os.path.join(SEL_DIR, f"seed{seed}_{arm}.json")
    sn = os.path.join(SEL_DIR, f"seed{seed}_{arm}.npz")
    sp = os.path.join(MODEL_DIR, f"seed{seed}_{arm}.pt")
    t0 = time.time()
    cands = [json.load(open(os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.json"))) for lr in LR_GRID]
    best = None
    for c in cands:
        if best is None or c["best_val_nll"] < best["best_val_nll"]:
            best = c
    state = torch.load(os.path.join(DATA, best["state_relative"]), map_location="cpu")
    model = C8.ArmModel(arm); model.load_state_dict(state); model.eval()
    out = {}
    with torch.no_grad():
        for role in ROLES:
            d = data[role]
            x1 = torch.as_tensor(d["slot1"], dtype=torch.float32)
            x2 = torch.as_tensor(d["slot2"], dtype=torch.float32)
            z = model(x1, x2).numpy().astype(np.float64)
            out[f"logits_{role}"] = z
            out[f"s_{role}"] = z[:, 1] - z[:, 0]
            out[f"y_bin_{role}"] = d["y_bin"]
        cal = data["calibration"]
        Tfit = fit_temperature_weighted(out["s_calibration"], cal["y_bin"], cal["weights"])
        T = Tfit["T"]
        out["T"] = T
    os.makedirs(SEL_DIR, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = sp + ".tmp"; torch.save(state, tmp); os.replace(tmp, sp)
    tmpn = sn + ".tmp.npz"; np.savez(tmpn, **out); os.replace(tmpn, sn)
    meta = {"arm": arm, "seed": int(seed), "selected_lr": best["lr"], "selected_epoch": best["best_epoch"],
            "selected_val_nll": best["best_val_nll"], "temperature": T, "temperature_fit": Tfit,
            "candidates": [{"lr": c["lr"], "best_epoch": c["best_epoch"], "best_val_nll": c["best_val_nll"],
                            "n_epochs_run": c["n_epochs_run"], "init_encoder_hash": c["init_encoder_hash"],
                            "param_count": c["param_count"], "state_sha256": c["state_sha256"],
                            "state_relative": c["state_relative"], "elapsed_s": c["elapsed_s"]} for c in cands],
            "model_relative": f"paper_a-a3_8f/models/{os.path.basename(sp)}", "model_sha256": sha_file(sp),
            "selected_npz_relative": f"paper_a-a3_8f/selected/{os.path.basename(sn)}", "selected_npz_sha256": sha_file(sn),
            "init_encoder_hash": best["init_encoder_hash"], "elapsed_s": time.time() - t0}
    tmpj = sj + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, sj)
    print(f"[selected {arm} seed{seed}] lr={best['lr']} epoch={best['best_epoch']} "
          f"val={best['best_val_nll']:.6f} T={T:.4f} t={time.time()-t0:.1f}s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--only-arm", type=str, default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"]
    t0 = time.time()
    proto, data = load_data()
    seeds = [args.only_seed] if args.only_seed is not None else SEEDS
    arms = [args.only_arm] if args.only_arm is not None else ARMS
    for seed in seeds:
        for arm in arms:
            for lr in LR_GRID:
                fit_candidate(arm, seed, lr, data)
            select_and_calibrate(arm, seed, data)
    all_cand = all(os.path.exists(os.path.join(CAND_DIR, f"seed{s}_{a}_lr{str(lr).replace('.', 'p')}.json"))
                   for s in SEEDS for a in ARMS for lr in LR_GRID)
    all_sel = all(os.path.exists(os.path.join(SEL_DIR, f"seed{s}_{a}.json")) for s in SEEDS for a in ARMS)
    same_init = False
    if all_sel:
        same_init = True
        for s in SEEDS:
            hs = set(json.load(open(os.path.join(SEL_DIR, f"seed{s}_{a}.json")))["init_encoder_hash"] for a in ARMS)
            same_init = same_init and len(hs) == 1
    status = "A3_8F_TRAINING_VERIFIED" if (all_cand and all_sel and same_init) else "A3_8F_TRAINING_PARTIAL_OR_FAILED"
    rec = {
        "schema_version": "paper_a_a3_8f_training_v1", "status": status,
        "protocol_sha256": sha_file(PROTO),
        "counts": {"candidates_expected": 20, "selected_expected": 10,
                   "candidates": 20 if all_cand else None, "selected": 10 if all_sel else None},
        "encoder_init_parity_across_arms": bool(same_init),
        "parameter_counts": {a: json.load(open(os.path.join(SEL_DIR, f"seed42_{a}.json")))["candidates"][0]["param_count"] for a in ARMS} if all_sel else {},
        "elapsed_s_this_run": time.time() - t0,
    }
    if all_sel:
        rec["selected"] = {}
        rec["total_candidate_elapsed_s"] = 0.0
        for s in SEEDS:
            for a in ARMS:
                m = json.load(open(os.path.join(SEL_DIR, f"seed{s}_{a}.json")))
                rec["selected"][f"seed{s}_{a}"] = {
                    k: m[k] for k in ("arm", "seed", "selected_lr", "selected_epoch", "selected_val_nll",
                                      "temperature", "model_sha256", "selected_npz_sha256", "init_encoder_hash")
                }
                rec["total_candidate_elapsed_s"] += sum(c.get("elapsed_s", 0.0) for c in m["candidates"])
        json.dump(rec, open(TRAIN_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "all_candidates": all_cand, "all_selected": all_sel,
                      "encoder_init_parity": same_init, "elapsed_s": time.time() - t0}, indent=2))
    if status != "A3_8F_TRAINING_VERIFIED" and args.only_seed is None and args.only_arm is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
