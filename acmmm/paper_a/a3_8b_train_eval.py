"""A3-8B training/evaluation execution for the five identical-example arms.

Splits: source_train=fit, source_select=selection, source_assess=calibration,
development_assess=evaluation. CPU-only, deterministic candidate-level resume.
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
from torch import nn
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C  # noqa: E402

R = C.R
STAGE = C.STAGE
PROTO = os.path.join(P, "A3_8B_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8B_FROZEN_PROTOCOL_RECEIPT.json")
CAND_DIR = os.path.join(STAGE, "candidates")
MODEL_DIR = os.path.join(STAGE, "models")
SEL_DIR = os.path.join(STAGE, "selected")
TRAIN_RECEIPT = os.path.join(R, "A3_8B_TRAINING_RECEIPT.json")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def enc_hash(model):
    sd = model.state_dict()
    parts = [sd[k].detach().cpu().numpy().tobytes() for k in sorted(sd) if k.startswith(("e_v.", "e_a."))]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def binary_nll_from_logits(arm, logits, y_bin):
    s = C.binary_logit(arm, logits)
    p = torch.sigmoid(s)
    pc = torch.clamp(p, C.NLL_EPS, 1.0 - C.NLL_EPS)
    yb = y_bin.float()
    return float(torch.mean(-(yb * torch.log(pc) + (1 - yb) * torch.log(1 - pc))).item()), float(
        torch.mean(((p >= 0.5).float() == yb).float()).item())


def fit_candidate(arm, seed, lr, data):
    cpath_json = os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.json")
    cpath_pt = os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.pt")
    if os.path.exists(cpath_json) and os.path.exists(cpath_pt):
        return json.load(open(cpath_json))
    t0 = time.time()
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    model = C.ArmModel(arm)
    init_hash = enc_hash(model)
    tr = data["source_train"]; se = data["source_select"]
    xv_tr = torch.as_tensor(tr["video"], dtype=torch.float32)
    xa_tr = torch.as_tensor(tr["audio"], dtype=torch.float32)
    y7_tr = torch.as_tensor(tr["y7"], dtype=torch.long)
    yb_tr = torch.as_tensor(tr["y_bin"], dtype=torch.long)
    xv_se = torch.as_tensor(se["video"], dtype=torch.float32)
    xa_se = torch.as_tensor(se["audio"], dtype=torch.float32)
    yb_se = torch.as_tensor(se["y_bin"], dtype=torch.long)
    n = xv_tr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=C.WD)
    batch_gen = torch.Generator().manual_seed(int(seed) + 100003)
    best_val = float("inf"); best_epoch = 0; best_state = None; bad = 0
    history = []
    for ep in range(1, C.MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=batch_gen)
        ep_loss = 0.0; seen = 0
        for s in range(0, n, C.BATCH_SIZE):
            idx = perm[s:s + C.BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits = model(xv_tr[idx], xa_tr[idx])
            loss = C.loss_for_arm(arm, logits, y7_tr[idx], yb_tr[idx])
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            z_se = model(xv_se, xa_se)
            val_nll, val_acc = binary_nll_from_logits(arm, z_se, yb_se)
        history.append({"epoch": ep, "lr": float(lr), "train_loss": ep_loss / max(1, seen),
                        "val_sel_nll": val_nll, "val_sel_acc": val_acc})
        if val_nll < best_val - 1e-6:
            best_val = val_nll; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= C.PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no best state for {arm} seed{seed} lr{lr}")
    os.makedirs(CAND_DIR, exist_ok=True)
    tmp = cpath_pt + ".tmp"; torch.save(best_state, tmp); os.replace(tmp, cpath_pt)
    meta = {"arm": arm, "seed": int(seed), "lr": float(lr), "best_epoch": int(best_epoch),
            "best_val_nll": float(best_val), "n_epochs_run": len(history),
            "init_encoder_hash": init_hash, "param_count": int(sum(p.numel() for p in model.parameters())),
            "history": history, "elapsed_s": time.time() - t0,
            "state_path": cpath_pt, "state_sha256": sha_file(cpath_pt)}
    tmpj = cpath_json + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, cpath_json)
    print(f"[cand {arm} seed{seed} lr{lr}] epoch={best_epoch} val={best_val:.6f} epochs_run={len(history)} t={time.time()-t0:.1f}s", flush=True)
    return meta


def select_and_predict(arm, seed, data):
    sel_json = os.path.join(SEL_DIR, f"seed{seed}_{arm}.json")
    sel_npz = os.path.join(SEL_DIR, f"seed{seed}_{arm}.npz")
    sel_pt = os.path.join(MODEL_DIR, f"seed{seed}_{arm}.pt")
    if os.path.exists(sel_json) and os.path.exists(sel_npz) and os.path.exists(sel_pt):
        return json.load(open(sel_json))
    t0 = time.time()
    candidates = []
    for lr in C.LR_GRID:
        cj = os.path.join(CAND_DIR, f"seed{seed}_{arm}_lr{str(lr).replace('.', 'p')}.json")
        candidates.append(json.load(open(cj)))
    best = None
    for c in candidates:
        if best is None or c["best_val_nll"] < best["best_val_nll"]:
            best = c
    state = torch.load(best["state_path"], map_location="cpu")
    model = C.ArmModel(arm); model.load_state_dict(state); model.eval()
    out = {}
    with torch.no_grad():
        for role in ("source_select", "source_assess", "development_assess"):
            d = data[role]
            xv = torch.as_tensor(d["video"], dtype=torch.float32)
            xa = torch.as_tensor(d["audio"], dtype=torch.float32)
            z = model(xv, xa).numpy().astype(np.float64)
            out[f"logits_{role}"] = z
            out[f"s_{role}"] = (z[:, 6] - np.logaddexp.reduce(z[:, :6], axis=1)) if z.shape[1] == 7 else (z[:, 1] - z[:, 0])
        # calibration on source_assess only
        y_bin_cal = data["source_assess"]["y_bin"].astype(np.float64)
        y_bin_eval = data["development_assess"]["y_bin"].astype(np.float64)
        cal = C.fit_temperature_binary(out["s_source_assess"], y_bin_cal)
        T = cal["T"]
        lin_info = None
        if arm in ("ADD7", "FUSE7"):
            for role in ("source_assess", "development_assess"):
                z = out[f"logits_{role}"]
                out[f"s_lin_{role}"] = z[:, 6] - np.mean(z[:, :6], axis=1)
            cal_lin = C.fit_temperature_binary(out["s_lin_source_assess"], y_bin_cal)
            lin_info = cal_lin
            out["T_lin"] = cal_lin["T"]
        out["T"] = T
        out["y_bin_select"] = data["source_select"]["y_bin"]
        out["y_bin_cal"] = data["source_assess"]["y_bin"]
        out["y_bin_eval"] = data["development_assess"]["y_bin"]
        for role in ("source_select", "source_assess", "development_assess"):
            d = data[role]
            for k in ("video_speaker", "audio_speaker", "donor_clip", "cell", "neutral_base_cell"):
                out[f"{k}_{role}"] = d[k]
    os.makedirs(SEL_DIR, exist_ok=True); os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = sel_pt + ".tmp"; torch.save(best["state_dict"] if "state_dict" in best else state, tmp); os.replace(tmp, sel_pt)
    tmp_npz = sel_npz + ".tmp.npz"; np.savez(tmp_npz, **out); os.replace(tmp_npz, sel_npz)
    meta = {"arm": arm, "seed": int(seed), "selected_lr": best["lr"], "selected_epoch": best["best_epoch"],
            "selected_val_nll": best["best_val_nll"], "temperature": T,
            "temperature_fit": cal, "linear_temperature_fit": lin_info,
            "candidates": [{"lr": c["lr"], "best_epoch": c["best_epoch"], "best_val_nll": c["best_val_nll"],
                            "n_epochs_run": c["n_epochs_run"], "init_encoder_hash": c["init_encoder_hash"],
                            "param_count": c["param_count"], "state_sha256": c["state_sha256"],
                            "elapsed_s": c["elapsed_s"]} for c in candidates],
            "model_path": sel_pt, "model_sha256": sha_file(sel_pt), "selected_npz_path": sel_npz,
            "selected_npz_sha256": sha_file(sel_npz),
            "init_encoder_hash": best["init_encoder_hash"],
            "elapsed_s": time.time() - t0}
    tmpj = sel_json + ".tmp"; json.dump(meta, open(tmpj, "w"), indent=2); os.replace(tmpj, sel_json)
    print(f"[selected {arm} seed{seed}] lr={best['lr']} epoch={best['best_epoch']} sel_nll={best['best_val_nll']:.6f} T={T:.4f} t={time.time()-t0:.1f}s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--only-arm", type=str, default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    fr = json.load(open(FREEZE))
    assert sha_file(PROTO) == fr["protocol_sha256"], "protocol hash mismatch"
    t0 = time.time()
    data = C.load_cremad_data()
    seeds = [args.only_seed] if args.only_seed is not None else C.SEEDS
    arms = [args.only_arm] if args.only_arm is not None else C.ARMS
    for seed in seeds:
        for arm in arms:
            for lr in C.LR_GRID:
                fit_candidate(arm, seed, lr, data)
            select_and_predict(arm, seed, data)
    # build full receipt only if all 50 candidates and 25 selected exist
    total_elapsed = time.time() - t0
    all_cand = all(os.path.exists(os.path.join(CAND_DIR, f"seed{s}_{a}_lr{str(lr).replace('.', 'p')}.json"))
                   for s in C.SEEDS for a in C.ARMS for lr in C.LR_GRID)
    all_sel = all(os.path.exists(os.path.join(SEL_DIR, f"seed{s}_{a}.json")) for s in C.SEEDS for a in C.ARMS)
    selected = {}
    if all_sel:
        for s in C.SEEDS:
            for a in C.ARMS:
                m = json.load(open(os.path.join(SEL_DIR, f"seed{s}_{a}.json")))
                selected[f"seed{s}_{a}"] = {k: m[k] for k in ("arm", "seed", "selected_lr", "selected_epoch",
                                                             "selected_val_nll", "temperature", "init_encoder_hash",
                                                             "model_sha256", "selected_npz_sha256")}
                if m.get("linear_temperature_fit"):
                    selected[f"seed{s}_{a}"]["linear_temperature"] = m["linear_temperature_fit"]["T"]
    same_init = False
    if all_sel:
        same_init = True
        for s in C.SEEDS:
            hs = set(json.load(open(os.path.join(SEL_DIR, f"seed{s}_{a}.json")))["init_encoder_hash"] for a in C.ARMS)
            same_init = same_init and len(hs) == 1
    status = "A3_8B_TRAINING_VERIFIED" if (all_cand and all_sel and same_init) else "A3_8B_TRAINING_PARTIAL_OR_FAILED"
    rec = {"schema_version": "paper_a_a3_8b_training_v1", "status": status,
           "protocol_sha256": sha_file(PROTO), "counts": {"candidates": 50 if all_cand else None,
                                                          "selected": 25 if all_sel else None},
           "encoder_init_parity_across_arms": bool(same_init),
           "parameter_counts": {a: json.load(open(os.path.join(SEL_DIR, f"seed42_{a}.json")))["candidates"][0]["param_count"]
                                for a in C.ARMS} if all_sel else {},
           "selected": selected, "elapsed_s_current_run": total_elapsed}
    if all_sel:
        json.dump(rec, open(TRAIN_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "all_candidates": all_cand, "all_selected": all_sel,
                      "encoder_init_parity": same_init, "elapsed_s": total_elapsed}, indent=2))
    if status != "A3_8B_TRAINING_VERIFIED" and args.only_seed is None and args.only_arm is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
