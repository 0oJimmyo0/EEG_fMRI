"""A3-9C controlled interaction learning: CPU-only deterministic training and score saving.

Uses frozen A3-9C protocol and exact A3-9B-R manifests. Trains ADD2/FUSE2 for E at every q,
both designs/seeds; epoch-20 independent fixed-budget states; continues to 100 epochs for
historical A3-8D source-select selection/calibration; speaker positive control FUSE2 on S at q=.5.
Saves raw logits, states, histories and atomically resumes.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.nn import functional as F

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
if P not in sys.path:
    sys.path.insert(0, P)
import a3_8b_core as C8  # exact A3-8B ArmModel and binary_logit / metrics helpers

R = os.path.join(P, "receipts")
DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
PRIV_R = os.path.join(DATA, "paper_a-a3_9b_r")
PRIV = os.path.join(DATA, "paper_a-a3_9c")
PROTO = os.path.join(P, "A3_9C_FROZEN_PROTOCOL.json")
PRE_RECEIPT = os.path.join(R, "A3_9C_PREFLIGHT_RECEIPT.json")
MANIFEST_PATH = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
OUT_RECEIPT = os.path.join(R, "A3_9C_TRAINING_RECEIPT.json")
DESIGNS = ["unrestricted_intensity_slot_sentence", "xx_slot_sentence"]
ARMS = ["ADD2", "FUSE2"]
TARGETS = ["E", "S"]
SEEDS = [42, 1027, 3407, 67, 666]
Q_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
ROLES = ["source_train", "source_select", "source_assess", "development_assess"]
FIXED = ["source_select", "source_assess", "development_assess"]
EMO = ["NEU", "HAP", "SAD", "FEA", "DIS", "ANG"]
LR = 0.001
BATCH = 256
WD = 1e-4
EPOCHS_PRIMARY = 20
EPOCHS_MAX = 100
PATIENCE = 20
EPS = 1e-12
STD = None


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def qtag(q: float) -> str:
    return f"q{q:g}"


def enc_hash(model) -> str:
    sd = model.state_dict()
    keys = sorted(k for k in sd if k.startswith(("e_v.", "e_a.")))
    return hashlib.sha256(b"".join(sd[k].detach().cpu().numpy().tobytes() for k in keys)).hexdigest()


def state_sha(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def fit_temperature(s: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    s = np.asarray(s, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    n = len(s)
    def obj(log_t: float) -> float:
        T = math.exp(float(log_t))
        p = 1.0 / (1.0 + np.exp(-s / T))
        pc = np.clip(p, EPS, 1.0 - EPS)
        el = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
        return float(np.mean(el))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return {"T": float(math.exp(float(res.x))), "logT": float(res.x), "success": bool(res.success),
            "nll_at_T": obj(res.x), "nll_T1": obj(0.0)}


def build_standardized_features() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, dict[str, int]]]]:
    man = json.load(open(MANIFEST_PATH))
    rows = man["rows"]
    role_rows = {r: sorted([x for x in rows if x["role"] == r], key=lambda z: int(z["row_index_in_role"])) for r in ROLES}
    raw = {}
    for role in ROLES:
        raw[role] = {
            "audio": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{role}_features.npy")).astype(np.float32),
            "video": np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{role}_features.npy")).astype(np.float32),
        }
    mu_a = raw["source_train"]["audio"].mean(0, keepdims=True); sd_a = np.maximum(raw["source_train"]["audio"].std(0, keepdims=True), 1e-6)
    mu_v = raw["source_train"]["video"].mean(0, keepdims=True); sd_v = np.maximum(raw["source_train"]["video"].std(0, keepdims=True), 1e-6)
    std = {}
    maps = {}
    for role in ROLES:
        std[role] = {
            "audio": ((raw[role]["audio"] - mu_a) / sd_a).astype(np.float32),
            "video": ((raw[role]["video"] - mu_v) / sd_v).astype(np.float32),
        }
        vmap = {}; amap = {}
        for i, r in enumerate(role_rows[role]):
            vmap[str(r["video_clip_id"])] = i
            amap.setdefault(str(r["audio_source_clip_id"]), i)
        maps[role] = {"video": vmap, "audio": amap}
    return std, maps


def materialize_training_meta(mp: dict[str, Any], seed: int, q: float) -> dict[str, Any]:
    blocks = sorted([b for b in mp["blocks_by_role"]["source_train"] if b["block_id"] in set(mp["training"]["training_block_ids"])], key=lambda b: b["block_id"])
    so = mp["training"]["seed_assignments"][str(seed)]
    qi = Q_GRID.index(q)
    conf = set(so["q_conflicts"][qi]["conflict_block_ids"])
    N = 8 * len(blocks)
    vc = []; ac = []; E = []; S = []; bid = []; typ = []
    for b in blocks:
        isB = b["block_id"] in conf
        states = [(0, 1), (1, 0)] if isB else [(0, 0), (1, 1)]
        sp, ep = b["speaker_pair"], b["emotion_pair"]
        for e, s in states:
            for ss in sp:
                for ee in ep:
                    asp = ss if s == 0 else [x for x in sp if x != ss][0]
                    aep = ee if e == 0 else [x for x in ep if x != ee][0]
                    vc.append(b["cells"][f"{ss}|{ee}"]["video_clip_id"])
                    ac.append(b["cells"][f"{asp}|{aep}"]["audio_clip_id"])
                    E.append(e); S.append(s); bid.append(b["block_id"]); typ.append("B" if isB else "A")
    return {"video_clip_id": vc, "audio_clip_id": ac, "E": np.asarray(E, dtype=np.int64),
            "S": np.asarray(S, dtype=np.int64), "block_id": bid, "block_type": typ, "N": N, "B": len(blocks), "conflict_ids": sorted(conf)}


def build_fixed_role_data(mp: dict[str, Any], design: str, std: dict, maps: dict) -> dict[str, Any]:
    data = {}
    for role in FIXED:
        rows = mp["fixed"][role]["rows"]
        vc = [r["video_clip_id"] for r in rows]; ac = [r["audio_clip_id"] for r in rows]
        vi = np.asarray([maps[role]["video"][c] for c in vc], dtype=np.int64)
        ai = np.asarray([maps[role]["audio"][c] for c in ac], dtype=np.int64)
        data[role] = {
            "video": std[role]["video"][vi], "audio": std[role]["audio"][ai],
            "E": np.asarray([int(r["E"]) for r in rows], dtype=np.int64),
            "S": np.asarray([int(r["S"]) for r in rows], dtype=np.int64),
            "block_id": [r["block_id"] for r in rows],
            "n": len(rows), "n_blocks": len(set(r["block_id"] for r in rows)),
        }
    return data


def select_nll_acc(logits: torch.Tensor, y: np.ndarray) -> tuple[float, float]:
    s = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy().astype(np.float64)
    p = 1.0 / (1.0 + np.exp(-s))
    pc = np.clip(p, EPS, 1.0 - EPS)
    y = y.astype(np.float64)
    nll = float(np.mean(-(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))))
    acc = float(np.mean((p >= 0.5).astype(np.int64) == y.astype(np.int64)))
    return nll, acc


def run_one(design: str, arm: str, target: str, q: float, seed: int,
            train_tensors: dict[str, torch.Tensor], fixed_tensors: dict[str, Any],
            fixed_arrays: dict[str, Any], max_epochs: int, do_secondary: bool) -> dict[str, Any]:
    target_arr_key = "E" if target == "E" else "S"
    out_dir = os.path.join(PRIV, "runs", design, arm, target, qtag(q), f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    npz_path = os.path.join(out_dir, "logits.npz")
    ep20_pt = os.path.join(out_dir, "state_epoch20.pt")
    sec_pt = os.path.join(out_dir, "state_secondary.pt")
    if os.path.exists(meta_path):
        try:
            old = json.load(open(meta_path))
            if old.get("status") == "complete" and os.path.exists(npz_path) and os.path.exists(ep20_pt) and (not do_secondary or os.path.exists(sec_pt)):
                if sha_file(npz_path) == old.get("logits_sha256") and sha_file(ep20_pt) == old.get("state_epoch20_sha256") and (not do_secondary or sha_file(sec_pt) == old.get("state_secondary_sha256")):
                    return old
        except Exception:
            pass
    t0 = time.time()
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    model = C8.ArmModel(arm)
    init_hash = enc_hash(model); param_count = int(sum(p.numel() for p in model.parameters()))
    # pairing minibatch indices: identical Generator seed resets per run; N fixed per design/q grid
    gen = torch.Generator().manual_seed(int(seed) + 100003)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    xv = train_tensors["video"]; xa = train_tensors["audio"]
    y_tr = torch.as_tensor(train_tensors["y"], dtype=torch.long)
    n = int(xv.shape[0])
    sel_xv = fixed_tensors["source_select"]["video"]; sel_xa = fixed_tensors["source_select"]["audio"]
    sel_y = fixed_arrays["source_select"][target_arr_key]
    sel_y_t = torch.as_tensor(sel_y, dtype=torch.long)
    history = []
    ep20_state = None; ep20_epoch = None
    best_val = float("inf"); best_epoch = None; best_state = None; bad = 0; stopped = False; stop_epoch = None
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        ep_loss = 0.0; seen = 0
        for st in range(0, n, BATCH):
            idx = perm[st:st + BATCH]
            opt.zero_grad(set_to_none=True)
            logits = model(xv[idx], xa[idx])
            loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward(); opt.step()
            ep_loss += float(loss.item()) * int(idx.numel()); seen += int(idx.numel())
        model.eval()
        with torch.no_grad():
            zsel = model(sel_xv, sel_xa)
            val_nll, val_acc = select_nll_acc(zsel, sel_y)
        history.append({"epoch": ep, "train_loss": float(ep_loss / max(1, seen)),
                        "select_nll": float(val_nll), "select_acc": float(val_acc)})
        if ep == EPOCHS_PRIMARY:
            ep20_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ep20_epoch = ep
        if do_secondary and not stopped:
            if val_nll < best_val - 1e-6:
                best_val = float(val_nll); best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    stopped = True; stop_epoch = ep
    if ep20_state is None:
        raise RuntimeError("epoch 20 state missing")
    if do_secondary:
        if best_state is None:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = 1; best_val = history[0]["select_nll"]
        sec_state = best_state
    else:
        sec_state = None
    # Save states atomically
    tmp = ep20_pt + ".tmp"; torch.save(ep20_state, tmp); os.replace(tmp, ep20_pt)
    if do_secondary:
        tmp = sec_pt + ".tmp"; torch.save(sec_state, tmp); os.replace(tmp, sec_pt)
    # Fixed-role raw logits at epoch20 and secondary selected
    def eval_state(state):
        m = C8.ArmModel(arm); m.load_state_dict(state); m.eval()
        outs = {}
        with torch.no_grad():
            for role in FIXED:
                fd = fixed_tensors[role]
                z = m(fd["video"], fd["audio"]).detach().cpu().numpy().astype(np.float32)
                outs[role] = z
        return outs
    z_ep20 = eval_state(ep20_state)
    arrays = {}
    for role in FIXED:
        arrays[f"{role}_epoch20"] = z_ep20[role]
    sec_meta = None
    if do_secondary:
        z_sec = eval_state(sec_state)
        for role in FIXED:
            arrays[f"{role}_secondary"] = z_sec[role]
        # calibration on source_assess fixed rows with target label
        s_cal = (z_sec["source_assess"][:, 1].astype(np.float64) - z_sec["source_assess"][:, 0].astype(np.float64))
        y_cal = fixed_arrays["source_assess"][target_arr_key]
        Tfit = fit_temperature(s_cal, y_cal)
        sec_meta = {"selected_epoch": int(best_epoch), "selected_select_nll": float(best_val),
                    "historical_stop_epoch": stop_epoch, "temperature": float(Tfit["T"]), "T_fit": Tfit,
                    "calibration_target": target}
    tmp = npz_path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, npz_path)
    meta = {
        "status": "complete", "design": design, "arm": arm, "target": target, "q": float(q), "seed": int(seed),
        "N_train": n, "B_train": n // 8, "lr": LR, "batch_size": BATCH, "weight_decay": WD,
        "max_epochs": max_epochs, "epochs_run": len(history), "primary_epoch": EPOCHS_PRIMARY,
        "init_encoder_hash": init_hash, "param_count": param_count,
        "state_epoch20_sha256": state_sha(ep20_state), "state_epoch20_file_sha256": sha_file(ep20_pt),
        "state_secondary_sha256": state_sha(sec_state) if sec_state is not None else None,
        "state_secondary_file_sha256": sha_file(sec_pt) if sec_state is not None else None,
        "logits_sha256": sha_file(npz_path),
        "history": history, "secondary": sec_meta, "elapsed_s": time.time() - t0,
        "state_epoch20_relative": f"paper_a-a3_9c/runs/{design}/{arm}/{target}/{qtag(q)}/seed{seed}/state_epoch20.pt",
        "state_secondary_relative": f"paper_a-a3_9c/runs/{design}/{arm}/{target}/{qtag(q)}/seed{seed}/state_secondary.pt" if do_secondary else None,
        "logits_relative": f"paper_a-a3_9c/runs/{design}/{arm}/{target}/{qtag(q)}/seed{seed}/logits.npz",
    }
    tmp = meta_path + ".tmp"; json.dump(meta, open(tmp, "w"), indent=2); os.replace(tmp, meta_path)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--q", type=float, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    proto = json.load(open(PROTO)); pre = json.load(open(PRE_RECEIPT))
    if sha_file(PROTO) != pre["protocol_sha256"]:
        raise ValueError("frozen protocol hash mismatch")
    os.makedirs(PRIV, exist_ok=True)
    t0 = time.time(); c0 = time.process_time()
    std, maps = build_standardized_features()
    all_metas = []
    designs = [args.design] if args.design else DESIGNS
    seeds = [args.seed] if args.seed is not None else SEEDS
    arms = [args.arm] if args.arm else ARMS
    qs = [args.q] if args.q is not None else Q_GRID
    for design in designs:
        mp = json.load(open(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")))
        if sha_file(os.path.join(PRIV_R, f"manifest_{design}_private_v1.json")) != pre["manifest_hashes"][f"manifest_{design}_private_v1.json"]["sha256"]:
            raise ValueError("manifest hash mismatch")
        fixed_arrays = build_fixed_role_data(mp, design, std, maps)
        fixed_tensors = {r: {"video": torch.as_tensor(fixed_arrays[r]["video"], dtype=torch.float32),
                             "audio": torch.as_tensor(fixed_arrays[r]["audio"], dtype=torch.float32)} for r in FIXED}
        for seed in seeds:
            for q in qs:
                if q not in Q_GRID:
                    continue
                tm = materialize_training_meta(mp, seed, q)
                vi = np.asarray([maps["source_train"]["video"][c] for c in tm["video_clip_id"]], dtype=np.int64)
                ai = np.asarray([maps["source_train"]["audio"][c] for c in tm["audio_clip_id"]], dtype=np.int64)
                xv = std["source_train"]["video"][vi]; xa = std["source_train"]["audio"][ai]
                base_train = {"video": torch.as_tensor(xv, dtype=torch.float32), "audio": torch.as_tensor(xa, dtype=torch.float32)}
                for arm in arms:
                    tr = dict(base_train); tr["y"] = tm["E"]
                    meta = run_one(design, arm, "E", q, seed, tr, fixed_tensors, fixed_arrays, EPOCHS_MAX, True)
                    all_metas.append(meta)
                    print(f"[{design} {arm} E {qtag(q)} seed{seed}] epoch20+sec{meta['secondary']['selected_epoch']} T={meta['secondary']['temperature']:.3f} t={meta['elapsed_s']:.2f}s", flush=True)
                # speaker positive control: FUSE2 target S at q=.5 fixed budget only, unless arm filter excludes FUSE2
                if abs(q - 0.5) < 1e-9 and ("FUSE2" in arms):
                    tr = dict(base_train); tr["y"] = tm["S"]
                    meta = run_one(design, "FUSE2", "S", q, seed, tr, fixed_tensors, fixed_arrays, EPOCHS_PRIMARY, False)
                    all_metas.append(meta)
                    print(f"[{design} FUSE2 S {qtag(q)} seed{seed}] control epoch20 t={meta['elapsed_s']:.2f}s", flush=True)
    # full receipt only when not filtered (all expected runs present)
    expected = []
    for design in DESIGNS:
        for arm in ARMS:
            for target in ["E"]:
                for q in Q_GRID:
                    for seed in SEEDS:
                        expected.append((design, arm, target, q, seed))
        for seed in SEEDS:
            expected.append((design, "FUSE2", "S", 0.5, seed))
    present = {}
    missing = []
    for design, arm, target, q, seed in expected:
        fp = os.path.join(PRIV, "runs", design, arm, target, qtag(q), f"seed{seed}", "meta.json")
        if os.path.exists(fp):
            m = json.load(open(fp))
            present[f"{design}|{arm}|{target}|{qtag(q)}|seed{seed}"] = {k: m[k] for k in ["design", "arm", "target", "q", "seed", "N_train", "B_train", "epochs_run", "init_encoder_hash", "param_count", "state_epoch20_sha256", "state_secondary_sha256", "logits_sha256", "state_epoch20_relative", "state_secondary_relative", "logits_relative", "secondary"]}
        else:
            missing.append([design, arm, target, q, seed])
    init_parity = True
    by_seed_arm = collections.defaultdict(set)
    enc_ok = True
    for key, m in present.items():
        if m["target"] == "E":
            by_seed_arm[(m["seed"], m["arm"])].add(m["init_encoder_hash"])
    for k, hs in by_seed_arm.items():
        if len(hs) != 1:
            enc_ok = False
    # encoder parity across arms for each seed/target E should also hold
    for seed in SEEDS:
        hs = set()
        for arm in ARMS:
            for m in present.values():
                if m["target"] == "E" and m["seed"] == seed and m["arm"] == arm:
                    hs.add(m["init_encoder_hash"])
        if len(hs) != 1:
            enc_ok = False
    checks = {
        "protocol_pin": sha_file(PROTO) == pre["protocol_sha256"],
        "all_runs_complete": len(missing) == 0,
        "n_runs_expected": len(expected),
        "n_runs_present": len(present),
        "init_encoder_parity_across_q_designs_arms": enc_ok,
        "cpu_only_no_gpu": not torch.cuda.is_available(),
    }
    status = "A3_9C_TRAINING_VERIFIED" if all([checks["protocol_pin"], checks["all_runs_complete"], checks["init_encoder_parity_across_q_designs_arms"], checks["cpu_only_no_gpu"]]) else "A3_9C_TRAINING_PARTIAL_OR_FAILED"
    rec = {"schema_version": "paper_a_a3_9c_training_receipt_v1", "status": status,
           "date": "2026-12-27", "starting_head": "f2085795174eaa73f0d0c1689a4476170a3fef9e",
           "protocol_sha256": sha_file(PROTO), "checks": checks, "missing": missing,
           "runs": present, "torch_version": torch.__version__, "elapsed_s_this_invocation": time.time() - t0,
           "cpu_s_this_invocation": time.process_time() - c0}
    if not missing:
        json.dump(rec, open(OUT_RECEIPT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks, "elapsed_s": rec["elapsed_s_this_invocation"], "cpu_s": rec["cpu_s_this_invocation"]}, indent=2))
    if not missing and status != "A3_9C_TRAINING_VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
