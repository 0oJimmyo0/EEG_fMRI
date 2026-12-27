"""A3-8D matched-quartet training for the five A3-8B arms.

Fits only on source_train primary quartets, selects checkpoints on source_select
weighted raw binary NLL, calibrates on source_assess, and keeps development
untouched. CPU-only deterministic atomic resume.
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
STAGE8C = os.path.join(DATA, "paper_a-a3_8c")
STAGE = os.path.join(DATA, "paper_a-a3_8d")
QDIR = os.path.join(STAGE8C, "quartets")
CAND_DIR = os.path.join(STAGE, "candidates")
MODEL_DIR = os.path.join(STAGE, "models")
SEL_DIR = os.path.join(STAGE, "selected")
PROTO = os.path.join(P, "A3_8D_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8D_FROZEN_PROTOCOL_RECEIPT.json")
TRAIN_RECEIPT = os.path.join(R, "A3_8D_TRAINING_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
ARMS = ["ADD2", "ADD7", "ADD7_BIN", "FUSE2", "FUSE7"]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
LR_GRID = [0.001, 0.003]
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 20
WD = 1e-4
EPS = 1e-12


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
    raw = {}
    for role in ROLES:
        a = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32)
        v = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32)
        raw[role] = {"audio": a, "video": v}
    tr = raw["source_train"]
    mu_a = tr["audio"].mean(0, keepdims=True); sd_a = np.maximum(tr["audio"].std(0, keepdims=True), 1e-6)
    mu_v = tr["video"].mean(0, keepdims=True); sd_v = np.maximum(tr["video"].std(0, keepdims=True), 1e-6)
    std = {}
    for role in ROLES:
        std[role] = {"audio": ((raw[role]["audio"] - mu_a) / sd_a).astype(np.float32),
                     "video": ((raw[role]["video"] - mu_v) / sd_v).astype(np.float32)}
    data = {}
    for role in ROLES:
        rows = json.load(open(os.path.join(QDIR, f"{role}_primary.json")))["rows"]
        vidx = np.asarray([r["video_feature_index"] for r in rows], dtype=int)
        aidx = np.asarray([r["audio_feature_index"] for r in rows], dtype=int)
        data[role] = {
            "video": std[role]["video"][vidx],
            "audio": std[role]["audio"][aidx],
            "y_bin": np.asarray([r["y_bin"] for r in rows], dtype=np.int64),
            "y7": np.asarray([r["label7"] for r in rows], dtype=np.int64),
            "weights": np.asarray([r["weight_speaker_equal"] for r in rows], dtype=np.float64),
            "n_rows": len(rows),
        }
    return data


def per_ex_loss(arm, logits, y7, yb):
    if arm in ("ADD2", "FUSE2"):
        return F.cross_entropy(logits, yb.long(), reduction="none")
    if arm in ("ADD7", "FUSE7"):
        return F.cross_entropy(logits, y7.long(), reduction="none")
    s = C8.binary_logit(arm, logits)
    return F.binary_cross_entropy_with_logits(s, yb.float(), reduction="none")


def weighted_sel_nll(arm, logits, yb, weights):
    s = C8.binary_logit(arm, logits)
    p = torch.clamp(torch.sigmoid(s), EPS, 1.0 - EPS)
    yb = yb.float()
    el = -(yb * torch.log(p) + (1.0 - yb) * torch.log(1.0 - p))
    w = weights / weights.sum()
    nll = float(torch.sum(w * el).item())
    pred = (p >= 0.5).float()
    acc = float(torch.sum(w * (pred == yb).float()).item())
    return nll, acc


def fit_temperature_weighted(s, y, w):
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64); w = w / w.sum()

    def obj(log_t):
        T = math.exp(float(log_t))
        p = 1.0 / (1.0 + np.exp(-s / T))
        pc = np.clip(p, EPS, 1.0 - EPS)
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
    tr = data["source_train"]; se = data["source_select"]
    xv_tr = torch.as_tensor(tr["video"], dtype=torch.float32)
    xa_tr = torch.as_tensor(tr["audio"], dtype=torch.float32)
    y7_tr = torch.as_tensor(tr["y7"], dtype=torch.long)
    yb_tr = torch.as_tensor(tr["y_bin"], dtype=torch.long)
    w_tr = torch.as_tensor(tr["weights"], dtype=torch.float32)
    xv_se = torch.as_tensor(se["video"], dtype=torch.float32)
    xa_se = torch.as_tensor(se["audio"], dtype=torch.float32)
    yb_se = torch.as_tensor(se["y_bin"], dtype=torch.long)
    w_se = torch.as_tensor(se["weights"], dtype=torch.float64)
    n = xv_tr.shape[0]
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
            logits = model(xv_tr[idx], xa_tr[idx])
            el = per_ex_loss(arm, logits, y7_tr[idx], yb_tr[idx])
            wb = w_tr[idx]
            wb = wb / wb.mean()
            loss = torch.mean(el * wb)
            loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            z_se = model(xv_se, xa_se)
            val_nll, val_acc = weighted_sel_nll(arm, z_se, yb_se, w_se)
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
            "init_encoder_hash": init_hash, "param_count": int(sum(p.numel() for p in model.parameters())),
            "history": history, "elapsed_s": time.time() - t0,
            "state_relative": f"paper_a-a3_8d/candidates/{os.path.basename(pt)}",
            "state_sha256": sha_file(pt)}
    tmpj = jp + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, jp)
    print(f"[cand {arm} seed{seed} lr{lr}] epoch={best_epoch} val={best_val:.6f} epochs_run={len(history)} t={time.time()-t0:.1f}s", flush=True)
    return meta


def select_and_calibrate(arm, seed, data):
    sj = os.path.join(SEL_DIR, f"seed{seed}_{arm}.json")
    sn = os.path.join(SEL_DIR, f"seed{seed}_{arm}.npz")
    sp = os.path.join(MODEL_DIR, f"seed{seed}_{arm}.pt")
    # reload selected fresh every run to keep deterministic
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
            xv = torch.as_tensor(d["video"], dtype=torch.float32)
            xa = torch.as_tensor(d["audio"], dtype=torch.float32)
            z = model(xv, xa).numpy().astype(np.float64)
            out[f"logits_{role}"] = z
            out[f"s_{role}"] = (z[:, 6] - np.logaddexp.reduce(z[:, :6], axis=1)) if z.shape[1] == 7 else (z[:, 1] - z[:, 0])
            out[f"y_bin_{role}"] = d["y_bin"]
        # calibration on source_assess only, weighted speaker-equal
        Tfit = fit_temperature_weighted(out["s_source_assess"], data["source_assess"]["y_bin"], data["source_assess"]["weights"])
        T = Tfit["T"]
        Tlin = None; Tlin_fit = None
        if arm in ("ADD7", "FUSE7"):
            for role in ROLES:
                z = out[f"logits_{role}"]
                out[f"s_lin_{role}"] = z[:, 6] - np.mean(z[:, :6], axis=1)
            Tlin_fit = fit_temperature_weighted(out["s_lin_source_assess"], data["source_assess"]["y_bin"], data["source_assess"]["weights"])
            Tlin = Tlin_fit["T"]
            out["T_lin"] = Tlin
        out["T"] = T
    os.makedirs(SEL_DIR, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = sp + ".tmp"; torch.save(state, tmp); os.replace(tmp, sp)
    tmpn = sn + ".tmp.npz"; np.savez(tmpn, **out); os.replace(tmpn, sn)
    meta = {"arm": arm, "seed": int(seed), "selected_lr": best["lr"], "selected_epoch": best["best_epoch"],
            "selected_val_nll": best["best_val_nll"], "temperature": T, "temperature_fit": Tfit,
            "T_lin": Tlin, "T_lin_fit": Tlin_fit,
            "candidates": [{"lr": c["lr"], "best_epoch": c["best_epoch"], "best_val_nll": c["best_val_nll"],
                            "n_epochs_run": c["n_epochs_run"], "init_encoder_hash": c["init_encoder_hash"],
                            "param_count": c["param_count"], "state_sha256": c["state_sha256"],
                            "state_relative": c["state_relative"]} for c in cands],
            "model_relative": f"paper_a-a3_8d/models/{os.path.basename(sp)}", "model_sha256": sha_file(sp),
            "selected_npz_relative": f"paper_a-a3_8d/selected/{os.path.basename(sn)}", "selected_npz_sha256": sha_file(sn),
            "init_encoder_hash": best["init_encoder_hash"], "elapsed_s": time.time() - t0}
    tmpj = sj + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, sj)
    print(f"[selected {arm} seed{seed}] lr={best['lr']} epoch={best['best_epoch']} val={best['best_val_nll']:.6f} T={T:.4f} t={time.time()-t0:.1f}s", flush=True)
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
    data = load_data()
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
    status = "A3_8D_TRAINING_VERIFIED" if (all_cand and all_sel and same_init) else "A3_8D_TRAINING_PARTIAL_OR_FAILED"
    rec = {"schema_version": "paper_a_a3_8d_training_v1", "status": status,
           "protocol_sha256": sha_file(PROTO), "counts": {"candidates": 50 if all_cand else None, "selected": 25 if all_sel else None},
           "encoder_init_parity_across_arms": bool(same_init),
           "parameter_counts": {a: json.load(open(os.path.join(SEL_DIR, f"seed42_{a}.json")))["candidates"][0]["param_count"] for a in ARMS} if all_sel else {},
           "elapsed_s_this_run": time.time() - t0}
    if all_sel:
        rec["selected"] = {}
        for s in SEEDS:
            for a in ARMS:
                m = json.load(open(os.path.join(SEL_DIR, f"seed{s}_{a}.json")))
                rec["selected"][f"seed{s}_{a}"] = {k: m[k] for k in ("arm", "seed", "selected_lr", "selected_epoch", "selected_val_nll",
                                                                     "temperature", "T_lin", "model_sha256", "selected_npz_sha256", "init_encoder_hash")}
        json.dump(rec, open(TRAIN_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "all_candidates": all_cand, "all_selected": all_sel,
                      "encoder_init_parity": same_init, "elapsed_s": time.time() - t0}, indent=2))
    if status != "A3_8D_TRAINING_VERIFIED" and args.only_seed is None and args.only_arm is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
