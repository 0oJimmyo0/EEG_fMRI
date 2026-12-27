"""A3-5 Independent Method Generalization (MSCR) runner.

Modes:
  --mode prepare : verify frozen constructions, build CoMM image-disjoint
                   val_sel/val_cal splits, write Gate 2 prep receipt (no outcomes).
  --mode train   : train all cells for one SEED on --device cuda:0, saving each
                   cell atomically under acmmm-data/paper_a-a3_5/runs/.
  --mode analyze : CPU-only aggregate metrics, paired inference, frozen
                   multiplicity/TOST and verdict classification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTO_PATH = os.path.join(WORKTREE, "acmmm/paper_a/A3_5_FROZEN_PROTOCOL.json")
RECEIPTS = os.path.join(WORKTREE, "acmmm/paper_a/receipts")
DATA_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
STAGE = os.path.join(DATA_ROOT, "paper_a-a3_5")
PREP_DIR = os.path.join(STAGE, "prepared")
RUN_DIR = os.path.join(STAGE, "runs")
WEIGHT_DIR = os.path.join(STAGE, "weights")

COMM_FEAT_DIR = os.path.join(DATA_ROOT, "paper_a-a2s4/features")
COMM_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_2r/manifests")
CREMAD_MAN_DIR = os.path.join(DATA_ROOT, "paper_a-a3_4/manifests")
CREMAD_FEAT_ROOT = os.path.join(DATA_ROOT, "paper_a-a1e1a/features/features_v1")
CREMAD_META = os.path.join(DATA_ROOT, "paper_a-a1e0/derived/authorized_development_metadata_private_v1.csv")
CREMAD_PR = os.path.join(DATA_ROOT, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")

SEEDS = [42, 1027, 3407, 67, 666]
POOL_MAP = {42: "seed42", 1027: "seed1042", 3407: "seed2042", 67: "seed3042", 666: "seed4042"}
MAPPINGS_CREMAD = ("G0_valence_arousal", "G1_approach_withdraw", "G2_valence_split_alt")
MAPPINGS_COMM = ("M0_contig", "M1_strided")
TASKS = ("Task_A", "Task_B")
ARMS = ("VANILLA", "MSCR_FULL", "MSCR_DOM_ONLY", "MSCR_SYN_ONLY", "INTACT_L2")
TASK_MATS = {
    "Task_A": np.asarray([[2, 2, 1], [2, 1, 0], [1, 0, 0]], dtype=np.int64),
    "Task_B": np.asarray([[2, 2, 1], [2, 1, 0], [0, 0, 1]], dtype=np.int64),
}


def load_proto() -> dict[str, Any]:
    with open(PROTO_PATH, "r", encoding="utf-8") as fp:
        return json.load(fp)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_metrics_np(logits: np.ndarray, y: np.ndarray, n_cls: int = 3) -> dict[str, float]:
    lse = logsumexp(logits, axis=1)
    nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == y))
    f1s = []
    for k in range(n_cls):
        tp = float(np.sum((pred == k) & (y == k)))
        fp = float(np.sum((pred == k) & (y != k)))
        fn = float(np.sum((pred != k) & (y == k)))
        d = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / d) if d > 0.0 else 0.0)
    probs = np.exp(logits - lse[:, None])
    conf = np.max(probs, axis=1)
    corr = (pred == y).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return {
        "nll": nll, "acc": acc, "macro_f1": float(np.mean(f1s)),
        "ece": ece, "logit_norm": float(np.mean(np.linalg.norm(logits, axis=1))),
        "mean_conf": float(np.mean(conf)),
    }


def fit_temperature(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    def obj(log_t: float) -> float:
        tv = math.exp(log_t)
        ls = logits_cal / tv
        return float(np.mean(logsumexp(ls, axis=1) - ls[np.arange(len(y_cal)), y_cal]))
    res = minimize_scalar(obj, bounds=(-2.0, 3.0), method="bounded", options={"xatol": 1e-10})
    return float(math.exp(float(res.x)))


def comm_val_partition(mf, seed: int, mapping: str):
    v1, v2 = mf["v1"], mf["v2"]
    u_all = sorted(set(v1.tolist()) | set(v2.tolist()))
    rng = np.random.default_rng(20263499 + seed * 31 + (0 if mapping == "M0_contig" else 777))
    perm = rng.permutation(u_all)
    half = len(perm) // 2
    sel = set(perm[:half].tolist())
    cal = set(perm[half:].tolist())
    vs_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in sel and int(v2[i]) in sel], dtype=np.int64)
    vc_idx = np.asarray([i for i in range(len(v1)) if int(v1[i]) in cal and int(v2[i]) in cal], dtype=np.int64)
    return vs_idx, vc_idx, sel, cal


def load_cremad_pools():
    clip_emo: dict[str, int] = {}
    with open(CREMAD_META, "r", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            clip_emo[r["clip"]] = int(r["original_emotion"])
    with open(CREMAD_PR, "r", encoding="utf-8") as fp:
        pr = json.load(fp)
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pr["rows"]:
        by_role[str(r["role"])].append(r)
    pools: dict[str, dict[str, Any]] = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        by_role[rn].sort(key=lambda x: int(x["row_index_in_role"]))
        af = np.load(os.path.join(CREMAD_FEAT_ROOT, f"audio/{rn}_features.npy"))
        vf = np.load(os.path.join(CREMAD_FEAT_ROOT, f"video/{rn}_features.npy"))
        a_idx: dict[str, tuple[int, str, int]] = {}
        v_idx: dict[str, tuple[int, str, int]] = {}
        for i, r in enumerate(by_role[rn]):
            ac = str(r["audio_source_clip_id"])
            vc = str(r["video_clip_id"])
            a_idx.setdefault(ac, (i, str(r["audio_speaker_id"]), clip_emo[ac]))
            v_idx.setdefault(vc, (i, str(r["video_speaker_id"]), clip_emo[vc]))
        a_clips = sorted(a_idx.keys()); v_clips = sorted(v_idx.keys())
        pools[rn] = {
            "a_clips": a_clips, "v_clips": v_clips,
            "a_feat": af[[a_idx[c][0] for c in a_clips]].astype(np.float32),
            "a_spk": np.asarray([a_idx[c][1] for c in a_clips]),
            "a_emo": np.asarray([a_idx[c][2] for c in a_clips], dtype=np.int64),
            "v_feat": vf[[v_idx[c][0] for c in v_clips]].astype(np.float32),
            "v_spk": np.asarray([v_idx[c][1] for c in v_clips]),
            "v_emo": np.asarray([v_idx[c][2] for c in v_clips], dtype=np.int64),
        }
    return pools


# --------------------------------------------------------------------------- prepare
def mode_prepare(proto: dict[str, Any]) -> None:
    os.makedirs(PREP_DIR, exist_ok=True)
    os.makedirs(RECEIPTS, exist_ok=True)
    splits = {}
    feat_hashes = {}
    man_hashes = {}
    for s in SEEDS:
        pool = POOL_MAP[s]
        fp = os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz")
        feat_hashes[pool] = sha256_file(fp)
        feat = np.load(fp)
        n_tr, n_te = len(feat["train_features"]), len(feat["test_features"])
        for mp in MAPPINGS_COMM:
            manp = os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mp}.npz")
            man_hashes[os.path.basename(manp)] = sha256_file(manp)
            mf = np.load(manp)
            vs_idx, vc_idx, sel, cal = comm_val_partition(mf, s, mp)
            assert len(sel & cal) == 0
            sel_used, cal_used = set(), set()
            for i in vs_idx:
                sel_used.add(int(mf["v1"][i])); sel_used.add(int(mf["v2"][i]))
            for i in vc_idx:
                cal_used.add(int(mf["v1"][i])); cal_used.add(int(mf["v2"][i]))
            ov = len(sel_used & cal_used)
            assert ov == 0
            assert int(mf["v1"].max()) < n_tr and int(mf["v2"].max()) < n_tr
            assert int(mf["e1"].max()) < n_te and int(mf["e2"].max()) < n_te
            assert int(np.sum(mf["v1"] == mf["v2"])) == 0
            assert int(np.sum(mf["e1"] == mf["e2"])) == 0
            assert int(np.sum(mf["f1"] == mf["f2"])) == 0
            assert len(set(mf["fit_imgs"].tolist()) & set(mf["val_imgs"].tolist())) == 0
            np.savez(
                os.path.join(PREP_DIR, f"comm_seed{s}_{mp}.npz"),
                vs_idx=vs_idx, vc_idx=vc_idx, n_vs=np.asarray(len(vs_idx)),
                n_vc=np.asarray(len(vc_idx)), img_overlap=np.asarray(ov),
                sel_imgs=np.asarray(sorted(sel), dtype=np.int64),
                cal_imgs=np.asarray(sorted(cal), dtype=np.int64),
            )
            splits[f"seed{s}_{mp}"] = {"n_vs": len(vs_idx), "n_vc": len(vc_idx), "img_overlap": ov}

    # CREMA-D fixed role/manifests qualification
    pools = load_cremad_pools()
    spk_sets = {}
    for rn in ("source_train", "source_select", "source_assess", "development_assess"):
        spk_sets[rn] = set(pools[rn]["a_spk"].tolist()) | set(pools[rn]["v_spk"].tolist())
    overlaps = {}
    rns = list(spk_sets)
    for i in range(len(rns)):
        for j in range(i + 1, len(rns)):
            overlaps[f"{rns[i]}_vs_{rns[j]}"] = len(spk_sets[rns[i]] & spk_sets[rns[j]])
    assert all(v == 0 for v in overlaps.values()), overlaps
    cremad_checks = {}
    for s in SEEDS:
        for mp in MAPPINGS_CREMAD:
            mf = np.load(os.path.join(CREMAD_MAN_DIR, f"seed{s}_{mp}.npz"))
            cremad_checks[f"seed{s}_{mp}"] = {
                "n_train": int(len(mf["tr_a"])), "n_val_sel": int(len(mf["va_a"])),
                "n_val_cal": int(len(mf["ca_a"])), "n_eval": int(len(mf["ev_a"])),
                "unique_eval_spk": int(len(set(mf["ev_sp"].tolist()))),
                "unique_val_spk": int(len(set(mf["va_sp"].tolist()))),
                "unique_cal_spk": int(len(set(mf["ca_sp"].tolist()))),
            }
    receipt = {
        "schema_version": "paper_a_a3_5_gate2_prep_v1",
        "status": "A3_5_GATE2_PREPARED",
        "protocol_sha256": sha256_file(PROTO_PATH),
        "comm_splits": splits,
        "comm_feature_hashes": feat_hashes,
        "comm_manifest_hashes": man_hashes,
        "cremad_role_speaker_overlaps": overlaps,
        "cremad_manifest_counts": cremad_checks,
    }
    with open(os.path.join(RECEIPTS, "A3_5_GATE2_PREP_RECEIPT.json"), "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True)
    print(json.dumps({"status": receipt["status"], "n_comm_splits": len(splits), "cremad_overlaps": overlaps}, indent=2))


# --------------------------------------------------------------------------- train
def train_cell(
    arm: str, proto: dict[str, Any], seed: int,
    x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs, x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev,
    device_str: str,
):
    import torch
    import sys
    if os.path.join(WORKTREE, "acmmm/paper_a") not in sys.path:
        sys.path.insert(0, os.path.join(WORKTREE, "acmmm/paper_a"))
    from a3_5_mscr_core import MSCRConfig, MSCRModel, mscr_terms_permuted

    device = torch.device(device_str)
    x1_tr_t = torch.as_tensor(x1_tr, dtype=torch.float32, device=device)
    x2_tr_t = torch.as_tensor(x2_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    x1_vs_t = torch.as_tensor(x1_vs, dtype=torch.float32, device=device)
    x2_vs_t = torch.as_tensor(x2_vs, dtype=torch.float32, device=device)
    y_vs_t = torch.as_tensor(y_vs, dtype=torch.long, device=device)
    x1_vc_t = torch.as_tensor(x1_vc, dtype=torch.float32, device=device)
    x2_vc_t = torch.as_tensor(x2_vc, dtype=torch.float32, device=device)
    x1_ev_t = torch.as_tensor(x1_ev, dtype=torch.float32, device=device)
    x2_ev_t = torch.as_tensor(x2_ev, dtype=torch.float32, device=device)

    arm_cfg = proto["arms"][arm]
    lr_grid = proto["training_recipe"]["lr_grid"]
    pen_grid = arm_cfg["penalty_grid"]
    wd = proto["training_recipe"]["weight_decay"]
    bs = proto["training_recipe"]["batch_size"]
    max_ep = proto["training_recipe"]["max_epochs"]
    patience = proto["training_recipe"]["patience"]
    task_w = tuple(arm_cfg["task_loss_weights"])
    if arm == "VANILLA":
        base_cfg = MSCRConfig(use_fsr=False)
        regularizer = "none"
    elif arm == "INTACT_L2":
        base_cfg = None
        regularizer = "INTACT_L2"
    else:
        base_cfg = MSCRConfig(**arm_cfg["base_cfg"])
        regularizer = "MSCR"

    n = x1_tr_t.shape[0]
    best_overall = float("inf")
    best_meta: dict[str, Any] = {}
    best_state_disk = None
    best_logits = {}
    eps_best = 0
    for lr in lr_grid:
        for p_idx, pen in enumerate(pen_grid):
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
            batch_gen = torch.Generator(device=device).manual_seed(int(seed) + 100003)
            shuffle_gen = torch.Generator(device=device).manual_seed(int(seed) + 300003)
            model = MSCRModel(d_in=x1_tr.shape[1], h=64, n_cls=3).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
            best_va = float("inf"); best_state = None; best_ep = 0; bad = 0
            for ep in range(1, max_ep + 1):
                model.train()
                perm = torch.randperm(n, generator=batch_gen, device=device)
                for s in range(0, n, bs):
                    idx = perm[s:s + bs]
                    opt.zero_grad(set_to_none=True)
                    joint, u1, u2, z1, z2 = model.forward_components(x1_tr_t[idx], x2_tr_t[idx])
                    yb = y_tr_t[idx]
                    task = model.task_loss(joint, u1, u2, yb, task_w)
                    if regularizer == "none":
                        loss = task
                    elif regularizer == "INTACT_L2":
                        pen_v = float(pen)
                        loss = task + pen_v * (0.5 * torch.sum(joint ** 2, dim=1).mean())
                    else:
                        z1d, z2d = z1.detach(), z2.detach()
                        terms = mscr_terms_permuted(z1d, z2d, u1.detach(), u2.detach(), yb, model.fuse, base_cfg, shuffle_gen)
                        lam_dom = float(base_cfg.lambda_dom) * float(pen)
                        lam_syn = float(base_cfg.lambda_syn) * float(pen)
                        active = bool(base_cfg.use_fsr and (base_cfg.start_epoch <= ep <= base_cfg.end_epoch) and (lam_dom != 0.0 or lam_syn != 0.0))
                        if active:
                            loss = task + lam_dom * terms["fsr_dom"] + lam_syn * terms["fsr_syn"]
                        else:
                            loss = task
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    va_logits = model.forward_logits(x1_vs_t, x2_vs_t)
                    va_loss = float(torch.nn.functional.cross_entropy(va_logits, y_vs_t).item())
                if va_loss < best_va - 1e-6:
                    best_va = va_loss; best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            if best_va < best_overall:
                best_overall = best_va
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    lvc = model.forward_logits(x1_vc_t, x2_vc_t).cpu().numpy().astype(np.float64)
                    lev = model.forward_logits(x1_ev_t, x2_ev_t).cpu().numpy().astype(np.float64)
                    z1e, z2e = model.encode(x1_ev_t, x2_ev_t)
                    u1e, u2e = model.unimodal_logits(z1e, z2e)
                    u1e_np = u1e.cpu().numpy().astype(np.float64)
                    u2e_np = u2e.cpu().numpy().astype(np.float64)
                best_logits = {"lvc": lvc, "lev": lev, "u1": u1e_np, "u2": u2e_np, "z1": z1e.detach(), "z2": z2e.detach()}
                best_state_disk = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_meta = {"lr": float(lr), "pen": float(pen), "pen_index": int(p_idx), "epoch": int(best_ep), "val_nll": float(best_va)}
                eps_best = int(best_ep)

    # diagnostics on eval features (descriptive only; no selection/calibration use)
    diag = {k: 0.0 for k in ("diag_dom", "diag_syn", "diag_s1", "diag_s2", "diag_gate", "diag_l12", "diag_lref")}
    if regularizer == "MSCR":
        model.load_state_dict(best_state_disk)
        model.eval()
        with torch.no_grad():
            dgen = torch.Generator(device=device).manual_seed(int(seed) + 400003)
            z1d = best_logits["z1"].detach(); z2d = best_logits["z2"].detach()
            u1d = torch.as_tensor(best_logits["u1"], dtype=torch.float32, device=device)
            u2d = torch.as_tensor(best_logits["u2"], dtype=torch.float32, device=device)
            ye = torch.as_tensor(y_ev, dtype=torch.long, device=device)
            dt = mscr_terms_permuted(z1d, z2d, u1d, u2d, ye, model.fuse, base_cfg, dgen)
            diag = {
                "diag_dom": float(dt["fsr_dom"].item()), "diag_syn": float(dt["fsr_syn"].item()),
                "diag_s1": float(dt["fsr_s1"].item()), "diag_s2": float(dt["fsr_s2"].item()),
                "diag_gate": float(dt["fsr_gate"].item()), "diag_l12": float(dt["fsr_l12"].item()),
                "diag_lref": float(dt["fsr_lref"].item()),
            }
    lvc = best_logits["lvc"]; lev = best_logits["lev"]
    temp = fit_temperature(lvc, y_vc)
    raw_m = eval_metrics_np(lev, y_ev, 3)
    cal_m = eval_metrics_np(lev / temp, y_ev, 3)
    return {
        "logits_ca": lvc, "y_ca": y_vc, "logits_ev": lev, "y_ev": y_ev,
        "logits_ev_u1": best_logits["u1"], "logits_ev_u2": best_logits["u2"],
        "temp": temp, "lr": best_meta["lr"], "pen": best_meta["pen"], "pen_index": best_meta["pen_index"],
        "epoch": best_meta["epoch"], "val_nll": best_meta["val_nll"],
        "raw_nll": raw_m["nll"], "cal_nll": cal_m["nll"],
        "raw_acc": raw_m["acc"], "cal_acc": cal_m["acc"],
        "raw_macro_f1": raw_m["macro_f1"], "cal_macro_f1": cal_m["macro_f1"],
        "raw_ece": raw_m["ece"], "cal_ece": cal_m["ece"],
        "logit_norm": raw_m["logit_norm"],
        **diag,
        "_state_dict": best_state_disk,
    }


def _save_atomic_npz(path: str, data: dict[str, Any]) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **data)
    os.replace(tmp, path)


def cell_index_map():
    cells = []
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for arm in ARMS:
                        cells.append((s, "comm", mp, b, t, arm))
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for arm in ARMS:
                    cells.append((s, "cremad", mp, "B_full", t, arm))
    return {k: i for i, k in enumerate(cells)}


def mode_train(proto: dict[str, Any], seed: int, device_str: str, shard_idx: int = 0, num_shards: int = 1) -> None:
    import torch
    t0 = time.time()
    cidx = cell_index_map()
    out_dir = os.path.join(RUN_DIR, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    w_dir = os.path.join(WEIGHT_DIR, f"seed{seed}")
    if seed == 42:
        os.makedirs(w_dir, exist_ok=True)

    # ---------------- CoMM ----------------
    pool = POOL_MAP[seed]
    feat = np.load(os.path.join(COMM_FEAT_DIR, pool, "resnet18_imagenet1k_v1_pooled_features.npz"))
    tr_x = feat["train_features"].astype(np.float32)
    te_x = feat["test_features"].astype(np.float32)
    for mp in MAPPINGS_COMM:
        mf = np.load(os.path.join(COMM_MAN_DIR, f"perm_no_self_{pool}_{mp}.npz"))
        sp = np.load(os.path.join(PREP_DIR, f"comm_seed{seed}_{mp}.npz"))
        vs_idx, vc_idx = sp["vs_idx"], sp["vc_idx"]
        fit_imgs = mf["fit_imgs"]
        mu = tr_x[fit_imgs].mean(axis=0, keepdims=True)
        sd = np.maximum(tr_x[fit_imgs].std(axis=0, keepdims=True), 1e-6)
        Ztr = ((tr_x - mu) / sd).astype(np.float32)
        Zev = ((te_x - mu) / sd).astype(np.float32)
        x1_vs, x2_vs = Ztr[mf["v1"][vs_idx]], Ztr[mf["v2"][vs_idx]]
        x1_vc, x2_vc = Ztr[mf["v1"][vc_idx]], Ztr[mf["v2"][vc_idx]]
        x1_ev, x2_ev = Zev[mf["e1"]], Zev[mf["e2"]]
        for bname in ("B1026", "B8190"):
            idx = mf[f"idx_{bname}"]
            x1_tr, x2_tr = Ztr[mf["f1"][idx]], Ztr[mf["f2"][idx]]
            for tname in TASKS:
                tm = TASK_MATS[tname]
                y_tr = tm[mf["fb1"][idx], mf["fb2"][idx]]
                y_vs = tm[mf["vb1"][vs_idx], mf["vb2"][vs_idx]]
                y_vc = tm[mf["vb1"][vc_idx], mf["vb2"][vc_idx]]
                y_ev = tm[mf["eb1"], mf["eb2"]]
                for arm in ARMS:
                    cp = os.path.join(out_dir, f"comm_{mp}_{bname}_{tname}_{arm}.npz")
                    if cidx[(seed, "comm", mp, bname, tname, arm)] % num_shards != shard_idx:
                        continue
                    if not os.path.exists(cp):
                        r = train_cell(arm, proto, seed, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs,
                                       x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev, device_str)
                        st = r.pop("_state_dict")
                        if seed == 42:
                            torch.save(st, os.path.join(w_dir, f"comm_{mp}_{bname}_{tname}_{arm}.pt"))
                        r.update({
                            "n_vs": np.asarray(len(vs_idx)), "n_vc": np.asarray(len(vc_idx)),
                            "img_overlap": np.asarray(int(sp["img_overlap"])),
                            "mapping": np.asarray(mp), "budget": np.asarray(bname),
                            "task": np.asarray(tname), "arm": np.asarray(arm),
                            "domain": np.asarray("comm"), "seed": np.asarray(int(seed)),
                        })
                        _save_atomic_npz(cp, r)
        print(f"[A3-5 seed{seed} comm {mp}] elapsed={time.time()-t0:.1f}s", flush=True)

    # ---------------- CREMA-D ----------------
    pools = load_cremad_pools()
    mu_a = pools["source_train"]["a_feat"].mean(axis=0, keepdims=True)
    sd_a = np.maximum(pools["source_train"]["a_feat"].std(axis=0, keepdims=True), 1e-6)
    mu_v = pools["source_train"]["v_feat"].mean(axis=0, keepdims=True)
    sd_v = np.maximum(pools["source_train"]["v_feat"].std(axis=0, keepdims=True), 1e-6)
    ZA = {rn: ((pools[rn]["a_feat"] - mu_a) / sd_a).astype(np.float32) for rn in pools}
    ZV = {rn: ((pools[rn]["v_feat"] - mu_v) / sd_v).astype(np.float32) for rn in pools}
    for mp in MAPPINGS_CREMAD:
        mf = np.load(os.path.join(CREMAD_MAN_DIR, f"seed{seed}_{mp}.npz"))
        x1_tr, x2_tr = ZA["source_train"][mf["tr_a"]], ZV["source_train"][mf["tr_v"]]
        x1_vs, x2_vs = ZA["source_select"][mf["va_a"]], ZV["source_select"][mf["va_v"]]
        x1_vc, x2_vc = ZA["source_assess"][mf["ca_a"]], ZV["source_assess"][mf["ca_v"]]
        x1_ev, x2_ev = ZA["development_assess"][mf["ev_a"]], ZV["development_assess"][mf["ev_v"]]
        ev_sp = mf["ev_sp"]
        for tname in TASKS:
            tm = TASK_MATS[tname]
            y_tr = tm[mf["tr_ab"], mf["tr_vb"]]
            y_vs = tm[mf["va_ab"], mf["va_vb"]]
            y_vc = tm[mf["ca_ab"], mf["ca_vb"]]
            y_ev = tm[mf["ev_ab"], mf["ev_vb"]]
            for arm in ARMS:
                cp = os.path.join(out_dir, f"cremad_{mp}_B_full_{tname}_{arm}.npz")
                if cidx[(seed, "cremad", mp, "B_full", tname, arm)] % num_shards != shard_idx:
                    continue
                if not os.path.exists(cp):
                    r = train_cell(arm, proto, seed, x1_tr, x2_tr, y_tr, x1_vs, x2_vs, y_vs,
                                   x1_vc, x2_vc, y_vc, x1_ev, x2_ev, y_ev, device_str)
                    st = r.pop("_state_dict")
                    if seed == 42:
                        torch.save(st, os.path.join(w_dir, f"cremad_{mp}_B_full_{tname}_{arm}.pt"))
                    r.update({
                        "ev_sp": ev_sp,
                        "mapping": np.asarray(mp), "budget": np.asarray("B_full"),
                        "task": np.asarray(tname), "arm": np.asarray(arm),
                        "domain": np.asarray("cremad"), "seed": np.asarray(int(seed)),
                    })
                    _save_atomic_npz(cp, r)
        print(f"[A3-5 seed{seed} cremad {mp}] elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[A3-5 seed{seed}] COMPLETE elapsed={time.time()-t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- analyze
def stats_block(vals: list[float], m_bonf: int = 1, margin: float = 0.01) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size); df = n - 1
    mean = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    se = sd / math.sqrt(n)
    p_two_nom = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    p_two_bonf = min(1.0, m_bonf * p_two_nom)
    tc95_b = float(student_t.ppf(1.0 - 0.05 / (2.0 * m_bonf), df=df))
    tc95 = float(student_t.ppf(0.975, df=df))
    p_lo = float(1.0 - student_t.cdf((mean + margin) / se, df=df)) if se > 0 else 0.0
    p_hi = float(student_t.cdf((mean - margin) / se, df=df)) if se > 0 else 0.0
    tost_p_nom = max(p_lo, p_hi)
    tost_p_bonf = min(1.0, m_bonf * tost_p_nom)
    tc_tb = float(student_t.ppf(1.0 - 0.05 / m_bonf, df=df))
    return {
        "n": n, "df": df, "mean": mean, "sd": sd, "se": se,
        "ci95_nom": [mean - tc95 * se, mean + tc95 * se],
        "ci95_bonf": [mean - tc95_b * se, mean + tc95_b * se],
        "ci_tost_bonf": [mean - tc_tb * se, mean + tc_tb * se],
        "p_two_nom": p_two_nom, "p_two_bonf": p_two_bonf,
        "tost_p_nom": tost_p_nom, "tost_p_bonf": tost_p_bonf,
        "equiv_bonf": bool(tost_p_bonf < 0.05),
        "ni_p_bonf": min(1.0, m_bonf * p_hi),
        "ni_ub_bonf": mean + tc_tb * se,
        "noninf_bonf": bool(min(1.0, m_bonf * p_hi) < 0.05),
    }


def _load_cell(domain: str, seed: int, mapping: str, budget: str, task: str, arm: str):
    return np.load(os.path.join(RUN_DIR, f"seed{seed}", f"{domain}_{mapping}_{budget}_{task}_{arm}.npz"))


def mode_analyze(proto: dict[str, Any]) -> None:
    scales = ("raw", "cal")
    # ---------- aggregate cells + per-unit NLL ----------
    cells: dict[tuple, dict[str, float]] = {}
    comm_nll: dict[tuple, float] = {}      # (seed,mapping,budget,task,arm,scale)
    cremad_speaker_nll: dict[tuple, float] = {}  # (spk,seed,mapping,arm,scale) for B_full
    agg_rows = defaultdict(list)
    pen_counts = {arm: Counter() for arm in ARMS}
    boundary_counts = {arm: Counter() for arm in ARMS}
    n_cells = 0
    ev_speakers = None
    max_img_ov = 0
    for s in SEEDS:
        for mp in MAPPINGS_COMM:
            for b in ("B1026", "B8190"):
                for t in TASKS:
                    for arm in ARMS:
                        z = _load_cell("comm", s, mp, b, t, arm)
                        n_cells += 1
                        le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                        ts = float(z["temp"])
                        nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                        lc = le / ts
                        nc = logsumexp(lc, axis=1) - lc[np.arange(len(ye)), ye]
                        comm_nll[(s, mp, b, t, arm, "raw")] = float(np.mean(nr))
                        comm_nll[(s, mp, b, t, arm, "cal")] = float(np.mean(nc))
                        max_img_ov = max(max_img_ov, int(z["img_overlap"]))
                        row = {"domain": "comm", "seed": s, "mapping": mp, "budget": b, "task": t, "arm": arm,
                               "raw_nll": float(z["raw_nll"]), "cal_nll": float(z["cal_nll"]),
                               "raw_acc": float(z["raw_acc"]), "cal_acc": float(z["cal_acc"]),
                               "raw_macro_f1": float(z["raw_macro_f1"]), "cal_macro_f1": float(z["cal_macro_f1"]),
                               "raw_ece": float(z["raw_ece"]), "cal_ece": float(z["cal_ece"]),
                               "logit_norm": float(z["logit_norm"]), "temp": ts,
                               "lr": float(z["lr"]), "pen": float(z["pen"]), "epoch": float(z["epoch"])}
                        # conditional recovery diagnostic
                        u1, u2 = z["logits_ev_u1"], z["logits_ev_u2"]
                        pj = np.argmax(le, axis=1); p1 = np.argmax(u1, axis=1); p2 = np.argmax(u2, axis=1)
                        mask = (p1 != ye) & (p2 != ye)
                        row["both_wrong_frac"] = float(np.mean(mask))
                        row["cond_recovery"] = float(np.mean(pj[mask] == ye[mask])) if np.any(mask) else float("nan")
                        agg_rows[("comm", b, t, arm)].append(row)
                        pen_counts[arm][f"{z['pen']:.6g}"] += 1
                        cells[("comm", s, mp, b, t, arm)] = row
        for mp in MAPPINGS_CREMAD:
            for t in TASKS:
                for arm in ARMS:
                    z = _load_cell("cremad", s, mp, "B_full", t, arm)
                    n_cells += 1
                    le = z["logits_ev"].astype(np.float64); ye = z["y_ev"].astype(np.int64)
                    sp = z["ev_sp"].astype(str)
                    if ev_speakers is None:
                        ev_speakers = sorted(set(sp.tolist()))
                    ts = float(z["temp"])
                    nr = logsumexp(le, axis=1) - le[np.arange(len(ye)), ye]
                    lc = le / ts
                    nc = logsumexp(lc, axis=1) - lc[np.arange(len(ye)), ye]
                    for k in ev_speakers:
                        idx = np.where(sp == k)[0]
                        cremad_speaker_nll[(k, s, mp, t, arm, "raw")] = float(np.mean(nr[idx]))
                        cremad_speaker_nll[(k, s, mp, t, arm, "cal")] = float(np.mean(nc[idx]))
                    row = {"domain": "cremad", "seed": s, "mapping": mp, "budget": "B_full", "task": t, "arm": arm,
                           "raw_nll": float(z["raw_nll"]), "cal_nll": float(z["cal_nll"]),
                           "raw_acc": float(z["raw_acc"]), "cal_acc": float(z["cal_acc"]),
                           "raw_macro_f1": float(z["raw_macro_f1"]), "cal_macro_f1": float(z["cal_macro_f1"]),
                           "raw_ece": float(z["raw_ece"]), "cal_ece": float(z["cal_ece"]),
                           "logit_norm": float(z["logit_norm"]), "temp": ts,
                           "lr": float(z["lr"]), "pen": float(z["pen"]), "epoch": float(z["epoch"])}
                    u1, u2 = z["logits_ev_u1"], z["logits_ev_u2"]
                    pj = np.argmax(le, axis=1); p1 = np.argmax(u1, axis=1); p2 = np.argmax(u2, axis=1)
                    mask = (p1 != ye) & (p2 != ye)
                    row["both_wrong_frac"] = float(np.mean(mask))
                    row["cond_recovery"] = float(np.mean(pj[mask] == ye[mask])) if np.any(mask) else float("nan")
                    agg_rows[("cremad", "B_full", t, arm)].append(row)
                    pen_counts[arm][f"{z['pen']:.6g}"] += 1
                    cells[("cremad", s, mp, "B_full", t, arm)] = row

    assert ev_speakers is not None and len(ev_speakers) == 14
    # boundary counts: fraction of cells at min/max penalty grid value per arm
    for arm in ARMS:
        grid = [float(x) for x in proto["arms"][arm]["penalty_grid"]]
        vals = [float(c["pen"]) for c in cells.values() if c["arm"] == arm]
        boundary_counts[arm]["min"] = int(sum(1 for v in vals if abs(v - min(grid)) < 1e-12))
        boundary_counts[arm]["max"] = int(sum(1 for v in vals if abs(v - max(grid)) < 1e-12))
        boundary_counts[arm]["n"] = len(vals)

    aggregate = {}
    for (dom, b, t, arm), rows in agg_rows.items():
        aggregate.setdefault(dom, {}).setdefault(b, {}).setdefault(t, {})[arm] = {
            k: float(np.mean([r[k] for r in rows])) for k in (
                "raw_nll", "cal_nll", "raw_acc", "cal_acc", "raw_macro_f1", "cal_macro_f1",
                "raw_ece", "cal_ece", "logit_norm", "temp", "epoch", "both_wrong_frac", "cond_recovery")
        }

    # ---------- contrast builders ----------
    def comm_unit(arm: str, b: str, t: str, scale: str, metric: str = "nll") -> list[float]:
        vals = []
        for s in SEEDS:
            vs = []
            for mp in MAPPINGS_COMM:
                if metric == "nll":
                    vs.append(comm_nll[(s, mp, b, t, arm, scale)])
                else:
                    vs.append(float(cells[("comm", s, mp, b, t, arm)][f"{scale}_{metric}"]))
            vals.append(float(np.mean(vs)))
        return vals

    def cremad_unit(arm: str, t: str, scale: str, metric: str = "nll") -> list[float]:
        if metric == "nll":
            return [float(np.mean([cremad_speaker_nll[(k, s, mp, t, arm, scale)]
                                   for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_speakers]
        return [float(np.mean([cells[("cremad", s, mp, "B_full", t, arm)][f"{scale}_{metric}"]
                               for s in SEEDS for mp in MAPPINGS_CREMAD])) for k in ev_speakers]

    def comm_arm_contrasts(arm: str, b: str, scale: str, m_bonf: int) -> dict[str, Any]:
        na = comm_unit(arm, b, "Task_A", scale); nb = comm_unit(arm, b, "Task_B", scale)
        va = comm_unit("VANILLA", b, "Task_A", scale); vb = comm_unit("VANILLA", b, "Task_B", scale)
        ga = [v - a for v, a in zip(va, na)]
        gb = [v - a for v, a in zip(vb, nb)]
        d = [bb - aa for aa, bb in zip(ga, gb)]
        return {
            "G_A": stats_block(ga, m_bonf), "G_B": stats_block(gb, m_bonf),
            "D_method": stats_block(d, m_bonf),
            "raw_vectors": {"G_A": ga, "G_B": gb, "D_method": d},
        }

    def cremad_arm_contrasts(arm: str, scale: str, m_bonf: int) -> dict[str, Any]:
        na = cremad_unit(arm, "Task_A", scale); nb = cremad_unit(arm, "Task_B", scale)
        va = cremad_unit("VANILLA", "Task_A", scale); vb = cremad_unit("VANILLA", "Task_B", scale)
        ga = [v - a for v, a in zip(va, na)]
        gb = [v - a for v, a in zip(vb, nb)]
        d = [bb - aa for aa, bb in zip(ga, gb)]
        return {
            "G_A": stats_block(ga, m_bonf), "G_B": stats_block(gb, m_bonf),
            "D_method": stats_block(d, m_bonf),
            "raw_vectors": {"G_A": ga, "G_B": gb, "D_method": d},
        }

    def l2_contrasts_comm(b: str, scale: str, m_bonf: int) -> dict[str, Any]:
        n_mb = comm_unit("MSCR_FULL", b, "Task_B", scale)
        n_lb = comm_unit("INTACT_L2", b, "Task_B", scale)
        n_ma = comm_unit("MSCR_FULL", b, "Task_A", scale)
        n_la = comm_unit("INTACT_L2", b, "Task_A", scale)
        hb = [l - m for l, m in zip(n_lb, n_mb)]
        d_m = [comm_arm_contrasts("MSCR_FULL", b, scale, 1)["raw_vectors"]["D_method"][i] for i in range(len(SEEDS))]
        d_l = [comm_arm_contrasts("INTACT_L2", b, scale, 1)["raw_vectors"]["D_method"][i] for i in range(len(SEEDS))]
        hd = [m - l for m, l in zip(d_m, d_l)]
        # also Task A difference NLL_L2_A - NLL_MSCR_A
        ha = [l - m for l, m in zip(n_la, n_ma)]
        return {
            "H_B": stats_block(hb, m_bonf), "H_D": stats_block(hd, m_bonf),
            "H_A": stats_block(ha, m_bonf),
            "D_MSCR": stats_block(d_m, m_bonf), "D_L2": stats_block(d_l, m_bonf),
            "raw_vectors": {"H_B": hb, "H_D": hd, "H_A": ha, "D_MSCR": d_m, "D_L2": d_l},
        }

    def l2_contrasts_cremad(scale: str, m_bonf: int) -> dict[str, Any]:
        n_mb = cremad_unit("MSCR_FULL", "Task_B", scale)
        n_lb = cremad_unit("INTACT_L2", "Task_B", scale)
        n_ma = cremad_unit("MSCR_FULL", "Task_A", scale)
        n_la = cremad_unit("INTACT_L2", "Task_A", scale)
        hb = [l - m for l, m in zip(n_lb, n_mb)]
        d_m = [cremad_arm_contrasts("MSCR_FULL", scale, 1)["raw_vectors"]["D_method"][i] for i in range(len(ev_speakers))]
        d_l = [cremad_arm_contrasts("INTACT_L2", scale, 1)["raw_vectors"]["D_method"][i] for i in range(len(ev_speakers))]
        hd = [m - l for m, l in zip(d_m, d_l)]
        ha = [l - m for l, m in zip(n_la, n_ma)]
        return {
            "H_B": stats_block(hb, m_bonf), "H_D": stats_block(hd, m_bonf),
            "H_A": stats_block(ha, m_bonf),
            "D_MSCR": stats_block(d_m, m_bonf), "D_L2": stats_block(d_l, m_bonf),
            "raw_vectors": {"H_B": hb, "H_D": hd, "H_A": ha, "D_MSCR": d_m, "D_L2": d_l},
        }

    # ---------- frozen families ----------
    families = {}
    families["primary"] = {
        "comm_B1026_raw_MSCR_FULL": comm_arm_contrasts("MSCR_FULL", "B1026", "raw", 2),
    }
    families["secondary_comm_full"] = {
        "comm_B8190_raw_MSCR_FULL": comm_arm_contrasts("MSCR_FULL", "B8190", "raw", 2),
    }
    families["secondary_cremad"] = {
        "cremad_B_full_raw_MSCR_FULL": cremad_arm_contrasts("MSCR_FULL", "raw", 4),
        "cremad_B_full_cal_MSCR_FULL": cremad_arm_contrasts("MSCR_FULL", "cal", 4),
    }
    families["secondary_components"] = {
        "comm_B1026_raw_MSCR_DOM_ONLY": comm_arm_contrasts("MSCR_DOM_ONLY", "B1026", "raw", 4),
        "comm_B1026_raw_MSCR_SYN_ONLY": comm_arm_contrasts("MSCR_SYN_ONLY", "B1026", "raw", 4),
    }
    families["secondary_l2_primary"] = {
        "comm_B1026_raw_MSCR_vs_L2": l2_contrasts_comm("B1026", "raw", 2),
    }
    families["secondary_l2_replication"] = {
        "comm_B8190_raw_MSCR_vs_L2": l2_contrasts_comm("B8190", "raw", 2),
    }
    families["secondary_l2_cremad"] = {
        "cremad_B_full_raw_MSCR_vs_L2": l2_contrasts_cremad("raw", 2),
        "cremad_B_full_cal_MSCR_vs_L2": l2_contrasts_cremad("cal", 2),
    }
    # broader exploratory secondaries (nominal CI)
    exploratory = {
        "comm_B1026_raw_arms": {a: comm_arm_contrasts(a, "B1026", "raw", 1) for a in ARMS if a != "VANILLA"},
        "comm_B1026_cal_arms": {a: comm_arm_contrasts(a, "B1026", "cal", 1) for a in ARMS if a != "VANILLA"},
        "comm_B8190_raw_arms": {a: comm_arm_contrasts(a, "B8190", "raw", 1) for a in ARMS if a != "VANILLA"},
        "comm_B8190_cal_arms": {a: comm_arm_contrasts(a, "B8190", "cal", 1) for a in ARMS if a != "VANILLA"},
        "cremad_raw_arms": {a: cremad_arm_contrasts(a, "raw", 1) for a in ARMS if a != "VANILLA"},
        "cremad_cal_arms": {a: cremad_arm_contrasts(a, "cal", 1) for a in ARMS if a != "VANILLA"},
        "l2_contrasts": {
            "comm_B1026_raw": l2_contrasts_comm("B1026", "raw", 1),
            "comm_B8190_raw": l2_contrasts_comm("B8190", "raw", 1),
            "cremad_raw": l2_contrasts_cremad("raw", 1),
            "cremad_cal": l2_contrasts_cremad("cal", 1),
        },
    }
    # accuracy / macro-F1 / ECE secondary metric contrasts (joint eval)
    metric_contrasts = {}
    for dom in ("comm", "cremad"):
        metric_contrasts[dom] = {}
        for t in TASKS:
            for arm in ARMS:
                if arm == "VANILLA":
                    continue
                vecs = {}
                for metric in ("raw_acc", "cal_acc", "raw_macro_f1", "cal_macro_f1", "raw_ece", "cal_ece"):
                    if dom == "comm":
                        va = [float(np.mean([cells[("comm", s, mp, "B1026", t, "VANILLA")][metric] for mp in MAPPINGS_COMM])) for s in SEEDS]
                        vv = [float(np.mean([cells[("comm", s, mp, "B1026", t, arm)][metric] for mp in MAPPINGS_COMM])) for s in SEEDS]
                    else:
                        va = [float(np.mean([cells[("cremad", s, mp, "B_full", t, "VANILLA")][metric] for mp in MAPPINGS_CREMAD])) for s in SEEDS]
                        vv = [float(np.mean([cells[("cremad", s, mp, "B_full", t, arm)][metric] for mp in MAPPINGS_CREMAD])) for s in SEEDS]
                    diff = [a - v for a, v in zip(va, vv)]
                    vecs[metric] = stats_block(diff, 1)
                metric_contrasts[dom][f"B1026_{t}_{arm}" if dom == "comm" else f"B_full_{t}_{arm}"] = vecs

    # ---------- verdict decision tree (frozen) ----------
    prim = families["primary"]["comm_B1026_raw_MSCR_FULL"]
    l2p = families["secondary_l2_primary"]["comm_B1026_raw_MSCR_vs_L2"]
    mscr_gb = prim["G_B"]; mscr_d = prim["D_method"]; mscr_ga = prim["G_A"]
    l2_gb = l2p["D_L2"]  # not G_B of L2; compute separately below
    # get L2 G_B for primary domain
    l2_arm_prim = comm_arm_contrasts("INTACT_L2", "B1026", "raw", 2)
    l2_gb = l2_arm_prim["G_B"]
    hb = l2p["H_B"]
    mscr_gb_pos = bool(mscr_gb["mean"] > 0 and mscr_gb["p_two_bonf"] < 0.05)
    mscr_d_pos = bool(mscr_d["mean"] > 0 and mscr_d["p_two_bonf"] < 0.05)
    mscr_ga_pos = bool(mscr_ga["mean"] > 0 and mscr_ga["p_two_bonf"] < 0.05)
    d_equiv = bool(mscr_d["tost_p_bonf"] < 0.05)
    l2_gb_pos = bool(l2_gb["mean"] > 0 and l2_gb["p_two_bonf"] < 0.05)
    hb_pos = bool(hb["mean"] > 0 and hb["p_two_bonf"] < 0.05)
    vars_ = {
        "mscr_gb_pos": mscr_gb_pos, "mscr_d_pos": mscr_d_pos, "mscr_ga_pos": mscr_ga_pos,
        "d_equiv": d_equiv, "l2_gb_pos": l2_gb_pos, "hb_pos": hb_pos,
        "L2_G_B_mean": l2_gb["mean"], "MSCR_G_B_mean": mscr_gb["mean"], "H_B_mean": hb["mean"],
    }
    if mscr_gb_pos and mscr_d_pos and hb_pos:
        verdict = "SELECTIVE_INTERACTION_GAIN"; branch = 1
    elif l2_gb_pos and not (mscr_gb_pos and mscr_d_pos):
        verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 2
    elif mscr_gb_pos and mscr_d_pos and not hb_pos:
        if l2_gb["mean"] >= mscr_gb["mean"] or hb["mean"] <= 0:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 3
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 3
    elif mscr_gb_pos and not mscr_d_pos:
        if mscr_ga_pos and (mscr_d["mean"] <= 0 or d_equiv):
            verdict = "MODALITY_BALANCING_DOMINANT"; branch = 4
        elif l2_gb_pos:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 4
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 4
    elif not mscr_gb_pos:
        if mscr_ga_pos and (mscr_d["mean"] <= 0 or d_equiv):
            verdict = "MODALITY_BALANCING_DOMINANT"; branch = 5
        elif l2_gb_pos:
            verdict = "GENERIC_REGULARIZATION_COMPETITIVE"; branch = 5
        else:
            verdict = "MIXED_OR_INCONCLUSIVE"; branch = 5
    else:
        verdict = "MIXED_OR_INCONCLUSIVE"; branch = 6

    receipt = {
        "schema_version": "paper_a_a3_5_gate3_results_v1",
        "status": "A3_5_GATE3_RESULTS_COMPUTED",
        "protocol_sha256": sha256_file(PROTO_PATH),
        "n_cells": n_cells,
        "severity_checks": {"max_saved_img_overlap": max_img_ov, "n_eval_speakers": len(ev_speakers)},
        "verdict": verdict,
        "verdict_decision_trace": {"branch": branch, "variables": vars_, "mscr_primary": prim, "l2_arm_primary": l2_arm_prim, "l2_primary": l2p},
        "families": families,
        "exploratory": exploratory,
        "metric_contrasts": metric_contrasts,
        "aggregate": aggregate,
        "penalty_selection_counts": {a: dict(pen_counts[a]) for a in ARMS},
        "boundary_counts": {a: dict(boundary_counts[a]) for a in ARMS},
    }
    out = os.path.join(RECEIPTS, "A3_5_GATE3_RESULTS_RECEIPT.json")
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(receipt, fp, indent=2, sort_keys=True, default=str)
    print(json.dumps({
        "status": receipt["status"], "n_cells": n_cells, "verdict": verdict,
        "primary": {k: {kk: prim[k][kk] for kk in ("mean", "ci95_bonf", "p_two_bonf", "tost_p_bonf")} for k in ("D_method", "G_B", "G_A")},
        "l2_primary": {k: {kk: l2p[k][kk] for kk in ("mean", "ci95_bonf", "p_two_bonf")} for k in ("H_B", "H_D")},
        "boundary_counts": receipt["boundary_counts"],
    }, indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prepare", "train", "analyze"), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    proto = load_proto()
    if args.mode == "prepare":
        mode_prepare(proto)
    elif args.mode == "train":
        mode_train(proto, args.seed, args.device, args.shard_idx, args.num_shards)
    else:
        mode_analyze(proto)


if __name__ == "__main__":
    main()
