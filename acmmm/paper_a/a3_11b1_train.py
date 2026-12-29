"""A3-11B1 GRID accessibility pilot — primary models and required diagnostics.

Uses strictly existing B0 pilot features (pooled_features.npz + seq/*.npz) and V2
fully crossed blocks (60 fit / 18 dev; 6 fit + 3 dev speakers; 10 eval sealed).
Follows exact historical A3-10B-U / a3_8b_core architecture principles:
  - Encoder(d_in, h=64): Linear -> GELU -> Linear -> GELU -> LayerNorm(64)
  - ADD2: q_v(e_v(x_v)) + q_a(e_a(x_a))
  - FUSE2: head(GELU(trunk(cat([e_v(x_v), e_a(x_a)]))))
  - AUDIO_ONLY: q_a(e_a(x_a))
  - VIDEO_ONLY: q_v(e_v(x_v))
  - Optimizer: AdamW(lr=0.001, weight_decay=1e-4, fused=True) uniformly on CUDA
  - Full-batch deterministic, fixed 20 epochs, no dev-based tuning or early stopping
  - Seeds: [42, 1027, 3407, 67, 666]

Private outputs (logits, fit-norm stats, summary arrays) go strictly to
acmmm-data/paper_a-a3_11b1/. Public summary JSON/CSV contain aggregate metrics only
(NO participant-level logits, NO private features, NO media, NO weights).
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
R = os.path.join(P, "receipts")
if P not in sys.path:
    sys.path.insert(0, P)

import a3_8b_core as C8
import a3_11a_r3_build as r3

DATA = os.environ.get("ACMMM_DATA", "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data")
B0 = os.path.join(DATA, "paper_a-a3_11b0")
PRIV = os.path.join(DATA, "paper_a-a3_11b1")
RUNS_DIR = os.path.join(PRIV, "runs")

PROTO_PATH = os.path.join(P, "A3_11B1_FROZEN_PROTOCOL.json")
V2_PATH = os.path.join(B0, "grid_pilot_blocks_v2.json")
FEAT_PATH = os.path.join(B0, "features", "v1", "pooled_features.npz")
SEQ_DIR = os.path.join(B0, "features", "v1", "seq")
META_PATH = os.path.join(B0, "features", "v1", "metadata.json")

SEEDS = [42, 1027, 3407, 67, 666]
TARGETS = ["cmd_mismatch", "col_mismatch"]
FIXED_EPOCHS = 20
LR = 0.001
WD = 1e-4
NLL_EPS = 1e-12
CMDS = ["bin", "lay", "place", "set"]
COLS = ["blue", "green", "red", "white"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_unimodal_or_arm(arm: str, d_in: int, h: int = 64) -> nn.Module:
    if arm in ("ADD2", "FUSE2"):
        return C8.ArmModel(arm, d_in=d_in, h=h)
    if arm == "AUDIO_ONLY":
        class AudioOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.e_a = C8.Encoder(d_in, h)
                self.q_a = nn.Linear(h, 2)
            def forward(self, x_v, x_a):
                return self.q_a(self.e_a(x_a))
        return AudioOnly()
    if arm == "VIDEO_ONLY":
        class VideoOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.e_v = C8.Encoder(d_in, h)
                self.q_v = nn.Linear(h, 2)
            def forward(self, x_v, x_a):
                return self.q_v(self.e_v(x_v))
        return VideoOnly()
    raise ValueError(arm)


def pool_4bin(seq: np.ndarray) -> np.ndarray:
    """Fixed 4-bin equal contiguous mean pooling from cached (T, 768) fp16 sequence -> (3072,) fp32."""
    x = seq.astype(np.float32)
    T = x.shape[0]
    if T >= 4:
        chunks = np.array_split(x, 4, axis=0)
    else:
        idxs = np.linspace(0, max(0, T - 1), 4).round().astype(int)
        chunks = [x[i : i + 1] for i in idxs]
    return np.concatenate([c.mean(axis=0) for c in chunks], axis=0).astype(np.float32)


def binary_metrics_np(y: np.ndarray, logit_diff: np.ndarray) -> dict:
    """Compute binary metrics from signed logit difference s = logit_1 - logit_0."""
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(logit_diff, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-np.clip(s, -50.0, 50.0)))
    pc = np.clip(p, NLL_EPS, 1.0 - NLL_EPS)
    nll = float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc))))
    u = float(math.log(2.0) - nll)
    acc = float(np.mean((p >= 0.5).astype(np.int64) == y))
    # Exact tie-aware AUROC (Mann-Whitney U)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos > 0 and n_neg > 0:
        from scipy.stats import rankdata
        ranks = rankdata(s)
        auroc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    else:
        auroc = float("nan")
    return {"auroc": auroc, "acc": acc, "nll": nll, "u": u, "n": int(len(y)), "n_pos": n_pos, "n_neg": n_neg}


def speaker_macro_metrics(y: np.ndarray, s: np.ndarray, spks: np.ndarray) -> tuple[dict, dict]:
    per_spk = {}
    for sp in sorted(set(str(x) for x in spks), key=lambda x: int(x[1:])):
        m = np.array([str(x) == sp for x in spks])
        per_spk[sp] = binary_metrics_np(y[m], s[m])
    macro = {
        k: float(np.mean([v[k] for v in per_spk.values()]))
        for k in ("auroc", "acc", "nll", "u")
    }
    macro["n"] = int(len(y))
    macro["n_speakers"] = len(per_spk)
    return macro, per_spk


def build_ordered_supports(blks: list[dict], raw_media: dict, rec_meta_map: dict, feat_idx: dict) -> dict:
    """Reconstruct exact R3/R4 directed ordered pairs from V2 blocks."""
    rows = []
    for blk in blks:
        q0, q1 = r3.make_supports(blk, raw_media)
        for r in q0 + q1:
            ak = (r["audio"]["spk"], r["audio"]["code"])
            vk = (r["video"]["spk"], r["video"]["code"])
            am = rec_meta_map[ak]
            vm = rec_meta_map[vk]
            assert r["audio"]["spk"] == r["video"]["spk"]
            rows.append({
                "spk": r["audio"]["spk"],
                "a_idx": feat_idx[ak],
                "v_idx": feat_idx[vk],
                "cmd_mismatch": int(r["audio"]["cmd"] != r["video"]["cmd"]),
                "col_mismatch": int(r["audio"]["col"] != r["video"]["col"]),
                "state": r["state"],
                "a_cmd": CMDS.index(r["audio"]["cmd"]),
                "v_cmd": CMDS.index(r["video"]["cmd"]),
                "a_col": COLS.index(r["audio"]["col"]),
                "v_col": COLS.index(r["video"]["col"]),
                "timing": [
                    float(am["align"]["duration_s"]),
                    float(vm["align"]["duration_s"]),
                    float(am["align"]["gap_col_to_next_s"]),
                    float(vm["align"]["gap_col_to_next_s"]),
                    abs(float(am["align"]["duration_s"]) - float(vm["align"]["duration_s"])),
                    abs(float(am["align"]["gap_col_to_next_s"]) - float(vm["align"]["gap_col_to_next_s"])),
                ],
                "nuisance": [
                    float(r["audio"]["prep"] == r["video"]["prep"]),
                    float(r["audio"]["let"] == r["video"]["let"]),
                    float(r["audio"]["dig"] == r["video"]["dig"]),
                    float(r["audio"]["adv"] == r["video"]["adv"]),
                ],
            })
    return {
        "spk": np.array([x["spk"] for x in rows]),
        "a_idx": np.array([x["a_idx"] for x in rows], dtype=np.int64),
        "v_idx": np.array([x["v_idx"] for x in rows], dtype=np.int64),
        "cmd_mismatch": np.array([x["cmd_mismatch"] for x in rows], dtype=np.int64),
        "col_mismatch": np.array([x["col_mismatch"] for x in rows], dtype=np.int64),
        "state": np.array([x["state"] for x in rows]),
        "a_cmd": np.array([x["a_cmd"] for x in rows], dtype=np.int64),
        "v_cmd": np.array([x["v_cmd"] for x in rows], dtype=np.int64),
        "a_col": np.array([x["a_col"] for x in rows], dtype=np.int64),
        "v_col": np.array([x["v_col"] for x in rows], dtype=np.int64),
        "timing": np.array([x["timing"] for x in rows], dtype=np.float32),
        "nuisance": np.array([x["nuisance"] for x in rows], dtype=np.float32),
    }


def train_pair_model(
    arm: str,
    xv_tr: torch.Tensor,
    xa_tr: torch.Tensor,
    y_tr: torch.Tensor,
    xv_dv: torch.Tensor,
    xa_dv: torch.Tensor,
    seed: int,
    device: torch.device,
    use_fused: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    d_in = int(xv_tr.shape[1])
    model = make_unimodal_or_arm(arm, d_in=d_in, h=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, fused=(use_fused and device.type == "cuda"))
    model.train()
    for _ in range(FIXED_EPOCHS):
        opt.zero_grad(set_to_none=True)
        logits = model(xv_tr, xa_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr_l = model(xv_tr, xa_tr)
        dv_l = model(xv_dv, xa_dv)
        tr_s = (tr_l[:, 1] - tr_l[:, 0]).cpu().numpy()
        dv_s = (dv_l[:, 1] - dv_l[:, 0]).cpu().numpy()
    return tr_s.astype(np.float64), dv_s.astype(np.float64)


def train_word_classifier(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_dv: torch.Tensor,
    seed: int,
    device: torch.device,
    use_mlp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    d_in = int(x_tr.shape[1])
    if use_mlp:
        model = nn.Sequential(C8.Encoder(d_in, 64), nn.Linear(64, 4)).to(device)
    else:
        model = nn.Linear(d_in, 4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, fused=(device.type == "cuda"))
    model.train()
    for _ in range(FIXED_EPOCHS):
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        tr_p = F.softmax(model(x_tr), dim=-1).cpu().numpy()
        dv_p = F.softmax(model(x_dv), dim=-1).cpu().numpy()
    return tr_p.astype(np.float64), dv_p.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true", help="Replay seed=42 representative fits to verify determinism")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(args.device)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(R, exist_ok=True)

    proto = json.load(open(PROTO_PATH))
    v2 = json.load(open(V2_PATH))
    pf_sha = sha256_file(FEAT_PATH)
    assert pf_sha == proto["inputs"]["b0_pooled_features_sha256"], "B0 pooled features SHA mismatch!"

    z = np.load(FEAT_PATH, allow_pickle=False)
    rec_meta = json.load(open(META_PATH))
    rec_meta_map = {(m["spk"], m["code"]): m for m in rec_meta}
    feat_idx = {(str(s), str(c)): i for i, (s, c) in enumerate(zip(z["spks"], z["codes"]))}
    roles_arr = z["roles"]
    spks_arr = z["spks"]
    codes_arr = z["codes"]

    # Confirm zero eval speakers
    eval_spks = set(proto["roles"]["sealed_eval_speakers"])
    assert set(str(s) for s in spks_arr).isdisjoint(eval_spks)

    # Fit-only standardization (strictly from 480 fit recs — reuse B0 fit-only stats & double-check!)
    A_mean = z["audio_mean"].astype(np.float32)
    V_mean = z["video_mean"].astype(np.float32)
    fit_mask = np.array([str(r) == "fit" for r in roles_arr])
    mu_a, sd_a = A_mean[fit_mask].mean(0), A_mean[fit_mask].std(0) + 1e-6
    mu_v, sd_v = V_mean[fit_mask].mean(0), V_mean[fit_mask].std(0) + 1e-6
    A_std = ((A_mean - mu_a) / sd_a).astype(np.float32)
    V_std = ((V_mean - mu_v) / sd_v).astype(np.float32)

    # 4-bin temporal pooling from cached fp16 sequences (strictly fit-only standardization)
    A_4b = np.zeros((len(codes_arr), 3072), dtype=np.float32)
    V_4b = np.zeros((len(codes_arr), 3072), dtype=np.float32)
    for i, (s, c) in enumerate(zip(spks_arr, codes_arr)):
        sq = np.load(os.path.join(SEQ_DIR, f"{str(s)}_{str(c)}.npz"), allow_pickle=False)
        A_4b[i] = pool_4bin(sq["audio_seq"])
        V_4b[i] = pool_4bin(sq["video_seq"])
    mu_a4, sd_a4 = A_4b[fit_mask].mean(0), A_4b[fit_mask].std(0) + 1e-6
    mu_v4, sd_v4 = V_4b[fit_mask].mean(0), V_4b[fit_mask].std(0) + 1e-6
    A_4b_std = ((A_4b - mu_a4) / sd_a4).astype(np.float32)
    V_4b_std = ((V_4b - mu_v4) / sd_v4).astype(np.float32)

    # Build raw_media dict strictly from V2 pilot_recordings
    raw_media = {(r["spk"], r["code"]): r for r in v2["pilot_recordings"].values()}
    fit_sup = build_ordered_supports(v2["fit_blocks"], raw_media, rec_meta_map, feat_idx)
    dev_sup = build_ordered_supports(v2["dev_blocks"], raw_media, rec_meta_map, feat_idx)
    assert len(fit_sup["spk"]) == 1920 and len(dev_sup["spk"]) == 576

    # Standardize timing features fit-only (never touches dev)
    t_mu = fit_sup["timing"].mean(0)
    t_sd = fit_sup["timing"].std(0) + 1e-6
    t_tr = ((fit_sup["timing"] - t_mu) / t_sd).astype(np.float32)
    t_dv = ((dev_sup["timing"] - t_mu) / t_sd).astype(np.float32)

    # Nuisance match indicators (fit-only standardization)
    n_mu = fit_sup["nuisance"].mean(0)
    n_sd = fit_sup["nuisance"].std(0) + 1e-6
    n_tr = ((fit_sup["nuisance"] - n_mu) / n_sd).astype(np.float32)
    n_dv = ((dev_sup["nuisance"] - n_mu) / n_sd).astype(np.float32)

    # Prepare GPU tensors for primary + 4bin
    xa_tr = torch.from_numpy(A_std[fit_sup["a_idx"]]).to(device)
    xv_tr = torch.from_numpy(V_std[fit_sup["v_idx"]]).to(device)
    xa_dv = torch.from_numpy(A_std[dev_sup["a_idx"]]).to(device)
    xv_dv = torch.from_numpy(V_std[dev_sup["v_idx"]]).to(device)

    xa4_tr = torch.from_numpy(A_4b_std[fit_sup["a_idx"]]).to(device)
    xv4_tr = torch.from_numpy(V_4b_std[fit_sup["v_idx"]]).to(device)
    xa4_dv = torch.from_numpy(A_4b_std[dev_sup["a_idx"]]).to(device)
    xv4_dv = torch.from_numpy(V_4b_std[dev_sup["v_idx"]]).to(device)

    # Unique recording tensors for word classifiers (fit-only supervision)
    fit_rec_idx = np.where(fit_mask)[0]
    dev_rec_idx = np.where(~fit_mask)[0]
    ya_cmd_tr = torch.tensor([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in fit_rec_idx], device=device)
    ya_col_tr = torch.tensor([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in fit_rec_idx], device=device)
    ya_cmd_dv = np.array([CMDS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["cmd"]) for i in dev_rec_idx])
    ya_col_dv = np.array([COLS.index(raw_media[(str(spks_arr[i]), str(codes_arr[i]))]["col"]) for i in dev_rec_idx])
    xa_rec_tr = torch.from_numpy(A_std[fit_rec_idx]).to(device)
    xa_rec_dv = torch.from_numpy(A_std[dev_rec_idx]).to(device)
    xv_rec_tr = torch.from_numpy(V_std[fit_rec_idx]).to(device)
    xv_rec_dv = torch.from_numpy(V_std[dev_rec_idx]).to(device)

    seeds_to_run = [42] if args.replay else SEEDS
    results = {"primary": {}, "temporal_4bin": {}, "timing_only": {}, "nuisance_only": {}, "word_classifiers": {}, "posterior_matching": {}}
    saved_logits = {}

    if args.replay:
        print("A3-11B1 REPLAY mode (seed=42 representative fits)", flush=True)

    # 1. Primary models & 4-bin controls & timing/nuisance probes
    for target in TARGETS:
        y_tr_np = fit_sup[target]
        y_dv_np = dev_sup[target]
        y_tr_t = torch.from_numpy(y_tr_np).to(device)

        results["primary"][target] = {}
        for arm in ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"):
            seed_rows = []
            for seed in seeds_to_run:
                tr_s, dv_s = train_pair_model(arm, xv_tr, xa_tr, y_tr_t, xv_dv, xa_dv, seed, device)
                tr_m, _ = speaker_macro_metrics(y_tr_np, tr_s, fit_sup["spk"])
                dv_m, dv_per_spk = speaker_macro_metrics(y_dv_np, dv_s, dev_sup["spk"])
                seed_rows.append({"seed": seed, "train_macro": tr_m, "dev_macro": dv_m, "dev_per_speaker": dv_per_spk, "train_dev_auroc_gap": tr_m["auroc"] - dv_m["auroc"]})
                saved_logits[f"primary__{arm}__{target}__seed{seed}__dv"] = dv_s
                saved_logits[f"primary__{arm}__{target}__seed{seed}__tr"] = tr_s
            results["primary"][target][arm] = seed_rows

        results["temporal_4bin"][target] = {}
        for arm in ("ADD2", "FUSE2"):
            seed_rows = []
            for seed in seeds_to_run:
                tr_s, dv_s = train_pair_model(arm, xv4_tr, xa4_tr, y_tr_t, xv4_dv, xa4_dv, seed, device)
                tr_m, _ = speaker_macro_metrics(y_tr_np, tr_s, fit_sup["spk"])
                dv_m, dv_per_spk = speaker_macro_metrics(y_dv_np, dv_s, dev_sup["spk"])
                seed_rows.append({"seed": seed, "train_macro": tr_m, "dev_macro": dv_m, "dev_per_speaker": dv_per_spk, "train_dev_auroc_gap": tr_m["auroc"] - dv_m["auroc"]})
                saved_logits[f"4bin__{arm}__{target}__seed{seed}__dv"] = dv_s
            results["temporal_4bin"][target][arm] = seed_rows

        # Timing-only & nuisance-only linear/MLP probes (strictly no cmd/col/filename!)
        for pname, xtr_np, xdv_np in (("timing_only", t_tr, t_dv), ("nuisance_only", n_tr, n_dv)):
            xt_tr = torch.from_numpy(xtr_np).to(device)
            xt_dv = torch.from_numpy(xdv_np).to(device)
            seed_rows = []
            for seed in seeds_to_run:
                set_seed(seed)
                probe = nn.Linear(xt_tr.shape[1], 2).to(device)
                opt = torch.optim.AdamW(probe.parameters(), lr=0.01, weight_decay=1e-4, fused=(device.type == "cuda"))
                for _ in range(100):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(probe(xt_tr), y_tr_t).backward()
                    opt.step()
                with torch.no_grad():
                    tr_s = (probe(xt_tr)[:, 1] - probe(xt_tr)[:, 0]).cpu().numpy()
                    dv_s = (probe(xt_dv)[:, 1] - probe(xt_dv)[:, 0]).cpu().numpy()
                tr_m, _ = speaker_macro_metrics(y_tr_np, tr_s, fit_sup["spk"])
                dv_m, dv_per_spk = speaker_macro_metrics(y_dv_np, dv_s, dev_sup["spk"])
                seed_rows.append({"seed": seed, "train_macro": tr_m, "dev_macro": dv_m, "dev_per_speaker": dv_per_spk})
                saved_logits[f"{pname}__{target}__seed{seed}__dv"] = dv_s
            results[pname][target] = seed_rows

    # 2. Separate audio/video 4-class word classifiers + privileged posterior matching
    fit_pos = {int(ri): p for p, ri in enumerate(fit_rec_idx)}
    dev_pos = {int(ri): p for p, ri in enumerate(dev_rec_idx)}
    fa_pos = np.array([fit_pos[int(i)] for i in fit_sup["a_idx"]])
    fv_pos = np.array([fit_pos[int(i)] for i in fit_sup["v_idx"]])
    da_pos = np.array([dev_pos[int(i)] for i in dev_sup["a_idx"]])
    dv_pos = np.array([dev_pos[int(i)] for i in dev_sup["v_idx"]])

    for use_mlp, tag in ((False, "linear"), (True, "mlp")):
        results["word_classifiers"][tag] = {}
        results["posterior_matching"][tag] = {}
        for target, ya_tr_w, ya_dv_w, name in (
            ("cmd_mismatch", ya_cmd_tr, ya_cmd_dv, "cmd"),
            ("col_mismatch", ya_col_tr, ya_col_dv, "col"),
        ):
            wc_rows = {"audio": [], "video": []}
            pm_rows = []
            for seed in seeds_to_run:
                pa_tr, pa_dv = train_word_classifier(xa_rec_tr, ya_tr_w, xa_rec_dv, seed, device, use_mlp=use_mlp)
                pv_tr, pv_dv = train_word_classifier(xv_rec_tr, ya_tr_w, xv_rec_dv, seed, device, use_mlp=use_mlp)
                wc_rows["audio"].append({"seed": seed, "train_acc": float(np.mean(pa_tr.argmax(1) == ya_tr_w.cpu().numpy())), "dev_acc": float(np.mean(pa_dv.argmax(1) == ya_dv_w))})
                wc_rows["video"].append({"seed": seed, "train_acc": float(np.mean(pv_tr.argmax(1) == ya_tr_w.cpu().numpy())), "dev_acc": float(np.mean(pv_dv.argmax(1) == ya_dv_w))})
                # Privileged posterior matching: P(mismatch) = 1 - sum_c p_a(c) * p_v(c)
                pm_tr = np.clip(1.0 - np.sum(pa_tr[fa_pos] * pv_tr[fv_pos], axis=1), NLL_EPS, 1.0 - NLL_EPS)
                pm_dv = np.clip(1.0 - np.sum(pa_dv[da_pos] * pv_dv[dv_pos], axis=1), NLL_EPS, 1.0 - NLL_EPS)
                tr_s = np.log(pm_tr / (1.0 - pm_tr))
                dv_s = np.log(pm_dv / (1.0 - pm_dv))
                tr_m, _ = speaker_macro_metrics(fit_sup[target], tr_s, fit_sup["spk"])
                dv_m, dv_per_spk = speaker_macro_metrics(dev_sup[target], dv_s, dev_sup["spk"])
                pm_rows.append({"seed": seed, "train_macro": tr_m, "dev_macro": dv_m, "dev_per_speaker": dv_per_spk})
                saved_logits[f"pm_{tag}__{target}__seed{seed}__dv"] = dv_s
            results["word_classifiers"][tag][name] = wc_rows
            results["posterior_matching"][tag][target] = pm_rows

    if args.replay:
        # Compare against full run saved logits
        full = np.load(os.path.join(RUNS_DIR, "all_logits_private.npz"), allow_pickle=False)
        max_diffs = {}
        for k, arr in saved_logits.items():
            max_diffs[k] = float(np.max(np.abs(full[k] - arr)))
        worst = max(max_diffs.values())
        print(f"REPLAY max_abs_diff={worst:.3e} over {len(max_diffs)} arrays")
        json.dump({"replay_n_arrays": len(max_diffs), "max_abs_diff": worst, "per_array": max_diffs}, open(os.path.join(R, "A3_11B1_REPLAY_RECEIPT.json"), "w"), indent=2, sort_keys=True)
        return

    # Save private logits & ground truth labels (NEVER committed!)
    np.savez_compressed(
        os.path.join(RUNS_DIR, "all_logits_private.npz"),
        fit_spk=fit_sup["spk"],
        dev_spk=dev_sup["spk"],
        fit_cmd_mismatch=fit_sup["cmd_mismatch"],
        dev_cmd_mismatch=dev_sup["cmd_mismatch"],
        fit_col_mismatch=fit_sup["col_mismatch"],
        dev_col_mismatch=dev_sup["col_mismatch"],
        **saved_logits,
    )
    logits_sha = sha256_file(os.path.join(RUNS_DIR, "all_logits_private.npz"))

    # Aggregate speaker-macro mean across 5 seeds & evaluate primary screening gates
    summary = {"primary_agg": {}, "temporal_4bin_agg": {}, "timing_only_agg": {}, "nuisance_only_agg": {}, "word_classifiers_agg": {}, "posterior_matching_agg": {}, "gates": {}}
    for target in TARGETS:
        summary["primary_agg"][target] = {}
        for arm in ("AUDIO_ONLY", "VIDEO_ONLY", "ADD2", "FUSE2"):
            srows = results["primary"][target][arm]
            summary["primary_agg"][target][arm] = {
                "dev_auroc": float(np.mean([r["dev_macro"]["auroc"] for r in srows])),
                "dev_auroc_sd": float(np.std([r["dev_macro"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dev_macro"]["acc"] for r in srows])),
                "dev_nll": float(np.mean([r["dev_macro"]["nll"] for r in srows])),
                "dev_u": float(np.mean([r["dev_macro"]["u"] for r in srows])),
                "train_auroc": float(np.mean([r["train_macro"]["auroc"] for r in srows])),
                "train_dev_auroc_gap": float(np.mean([r["train_dev_auroc_gap"] for r in srows])),
            }
        # Primary interaction contrast: FUSE2 - ADD2
        f2 = summary["primary_agg"][target]["FUSE2"]
        a2 = summary["primary_agg"][target]["ADD2"]
        delta_auroc = f2["dev_auroc"] - a2["dev_auroc"]
        delta_u = f2["dev_u"] - a2["dev_u"]
        summary["primary_agg"][target]["FUSE2_minus_ADD2"] = {"dev_auroc": delta_auroc, "dev_u": delta_u}

        # 4-bin aggregate
        summary["temporal_4bin_agg"][target] = {}
        for arm in ("ADD2", "FUSE2"):
            srows = results["temporal_4bin"][target][arm]
            summary["temporal_4bin_agg"][target][arm] = {
                "dev_auroc": float(np.mean([r["dev_macro"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dev_macro"]["acc"] for r in srows])),
                "dev_nll": float(np.mean([r["dev_macro"]["nll"] for r in srows])),
                "dev_u": float(np.mean([r["dev_macro"]["u"] for r in srows])),
                "train_auroc": float(np.mean([r["train_macro"]["auroc"] for r in srows])),
            }
        summary["temporal_4bin_agg"][target]["FUSE2_minus_ADD2"] = {
            "dev_auroc": summary["temporal_4bin_agg"][target]["FUSE2"]["dev_auroc"] - summary["temporal_4bin_agg"][target]["ADD2"]["dev_auroc"],
            "dev_u": summary["temporal_4bin_agg"][target]["FUSE2"]["dev_u"] - summary["temporal_4bin_agg"][target]["ADD2"]["dev_u"],
        }

        # Timing & nuisance aggregates
        for pname in ("timing_only", "nuisance_only"):
            srows = results[pname][target]
            summary[f"{pname}_agg"][target] = {
                "dev_auroc": float(np.mean([r["dev_macro"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dev_macro"]["acc"] for r in srows])),
                "dev_u": float(np.mean([r["dev_macro"]["u"] for r in srows])),
            }

        # Screening gates (primary only!)
        summary["gates"][target] = {
            "fuse2_auroc_ge_080": f2["dev_auroc"] >= 0.80,
            "fuse2_minus_add2_ge_010": delta_auroc >= 0.10,
            "fuse2_u_gt_0": f2["dev_u"] > 0.0,
            "primary_pass": (f2["dev_auroc"] >= 0.80) and (delta_auroc >= 0.10) and (f2["dev_u"] > 0.0),
            "timing_flag_gt_060": summary["timing_only_agg"][target]["dev_auroc"] > 0.60,
            "nuisance_flag_gt_060": summary["nuisance_only_agg"][target]["dev_auroc"] > 0.60,
        }

    for tag in ("linear", "mlp"):
        summary["word_classifiers_agg"][tag] = {}
        summary["posterior_matching_agg"][tag] = {}
        for name in ("cmd", "col"):
            summary["word_classifiers_agg"][tag][name] = {
                mod: {
                    "train_acc": float(np.mean([r["train_acc"] for r in results["word_classifiers"][tag][name][mod]])),
                    "dev_acc": float(np.mean([r["dev_acc"] for r in results["word_classifiers"][tag][name][mod]])),
                }
                for mod in ("audio", "video")
            }
        for target in TARGETS:
            srows = results["posterior_matching"][tag][target]
            summary["posterior_matching_agg"][tag][target] = {
                "dev_auroc": float(np.mean([r["dev_macro"]["auroc"] for r in srows])),
                "dev_acc": float(np.mean([r["dev_macro"]["acc"] for r in srows])),
                "dev_nll": float(np.mean([r["dev_macro"]["nll"] for r in srows])),
                "dev_u": float(np.mean([r["dev_macro"]["u"] for r in srows])),
            }

    receipt = {
        "schema_version": "paper_a_a3_11b1_train_receipt_v1",
        "status": "A3_11B1_TRAIN_COMPLETE",
        "date": "2026-12-29",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_gpu_mib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if torch.cuda.is_available() else 0.0,
        "protocol_sha256": sha256_file(PROTO_PATH),
        "b0_pooled_features_sha256": pf_sha,
        "private_logits_sha256": logits_sha,
        "class_balance": {
            "fit_cmd_mismatch": [int((fit_sup["cmd_mismatch"] == 0).sum()), int((fit_sup["cmd_mismatch"] == 1).sum())],
            "fit_col_mismatch": [int((fit_sup["col_mismatch"] == 0).sum()), int((fit_sup["col_mismatch"] == 1).sum())],
            "dev_cmd_mismatch": [int((dev_sup["cmd_mismatch"] == 0).sum()), int((dev_sup["cmd_mismatch"] == 1).sum())],
            "dev_col_mismatch": [int((dev_sup["col_mismatch"] == 0).sum()), int((dev_sup["col_mismatch"] == 1).sum())],
        },
        "summary": summary,
        "per_seed_and_per_speaker": results,
    }
    out_rcpt = os.path.join(R, "A3_11B1_TRAIN_RECEIPT.json")
    with open(out_rcpt, "w") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)
    print(f"Wrote {out_rcpt} (elapsed={receipt['elapsed_s']}s, peak_gpu={receipt['peak_gpu_mib']} MiB)")
    for target in TARGETS:
        g = summary["gates"][target]
        f2 = summary["primary_agg"][target]["FUSE2"]
        a2 = summary["primary_agg"][target]["ADD2"]
        print(f"  [{target}] FUSE2 AUROC={f2['dev_auroc']:.4f} U={f2['dev_u']:.4f} | ADD2 AUROC={a2['dev_auroc']:.4f} | d={f2['dev_auroc']-a2['dev_auroc']:+.4f} | PASS={g['primary_pass']} | tim_flag={g['timing_flag_gt_060']} nui_flag={g['nuisance_flag_gt_060']}")


if __name__ == "__main__":
    main()
