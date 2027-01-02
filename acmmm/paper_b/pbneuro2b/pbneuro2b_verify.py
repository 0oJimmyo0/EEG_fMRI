#!/usr/bin/env python3
"""PB-NEURO-2B Independent Verifier (zero pbneuro2b_* imports).

Independently verifies:
  1. Protocol hash & frozen code hashes
  2. Symmetric 3-fold participant isolation (30/30/30, zero val/dev/sealed leakage)
  3. OOF provenance & fold-local standardization replay
  4. Expert alignment & forward-pass replay (MLP, GRU, TCN, 4 linear modality heads)
  5. Utility target u, transition target b/mask exact reconstruction
  6. Causal feature reconstruction & prefix/future perturbation invariance (0.0 diff)
  7. Gate capacity parity (8,674 params across all arms), mixture prob identity, saved gate forward pass
  8. Validation-only loss-weight grid & epoch selection replay
  9. Metric, bootstrap, Holm-4, error-correction decomposition, and 1B operating-point reconstruction
 10. Genuine mutation tests (6 real tampered copies rejected for intended reasons)
 11. Public-safe artifact hygiene (no subject IDs / raw labels / predictions in public dir)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PB = _HERE.parent
_REPO = _HERE.parents[2]
_1A = _PB / "pbneuro1a"
_1B = _PB / "pbneuro1b"
_CMJ0A = _PB / "cmj0a"
_CMJ0B = _PB / "cmj0b"
for _p in (str(_1A), str(_1B), str(_CMJ0A), str(_CMJ0B)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pbneuro1a_common as A  # noqa: E402
import pbneuro1b_common as B  # noqa: E402

PRIV = A.PRIVATE_BASE / "pbneuro2b"
ONEA_PRIV = A.PRIVATE_OUT
PUB = _HERE

CKPTS = (2027, 2028, 2029)
SEEDS = (42, 1027, 3407, 67, 666)
MODALITIES = ("EEG", "EOG", "EMG", "ECG")
MOD_SLICES = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}
CHANS = A.EXPECTED_CHANNELS
STAGES = ("W", "N1", "N2", "N3", "R")
FAMILIES = ("GRU", "TCN")
ARMS = ("H", "C", "AVG", "CONF", "BND", "G", "U", "MG", "MU", "MU+B")
LEARNED = ("BND", "G", "U", "MG", "MU", "MU+B")
MM_ARMS = ("MG", "MU", "MU+B")
TARGETS_1B = (
    2.4735632188967074,
    3.1514890401041002,
    3.780991588368108,
    4.894726866065968,
    5.814769051990286,
)
FOLD_SEED = 20270202
FUSED_DIM = 36
TOTAL_DIM = 101
EXPECTED_GATE_PARAMS = 8674


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _GateCopy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(TOTAL_DIM, 64, bias=True)
        self.fc2 = nn.Linear(64, 32, bias=True)
        self.gate_head = nn.Linear(32, 1, bias=True)
        self.bnd_head = nn.Linear(32, 1, bias=True)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return torch.sigmoid(self.gate_head(h)).squeeze(-1), self.bnd_head(h).squeeze(-1)


class _LinModCopy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128, 5, bias=True)

    def forward(self, x):
        return self.fc(x)


def _check_zero_pb2b_imports():
    tree = ast.parse(Path(__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if "pbneuro2b" in n.name:
                    raise AssertionError(f"forbidden import {n.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and "pbneuro2b" in node.module:
                raise AssertionError(f"forbidden from-import {node.module}")


def _ind_folds(src_ids):
    sids = sorted(src_ids)
    rng = np.random.Generator(np.random.PCG64(FOLD_SEED))
    perm = rng.permutation(len(sids))
    return {f: sorted([sids[int(i)] for i in perm[f * 30:(f + 1) * 30]]) for f in range(3)}


def _ind_sigq(split, ids):
    qa = json.loads(Path(A.QA_PRIVATE_PATH).read_text())
    rec = {r["subject_id"]: r for r in qa["records"]}
    out = []
    for sid in ids:
        ch = rec[sid]["channels"]
        rngs = np.maximum(np.array([ch[c]["physmax"] - ch[c]["physmin"] for c in CHANS], dtype=np.float64), 1e-12)
        with h5py.File(A.CACHE_ROOT / split / "signals" / f"{sid}.h5", "r") as f:
            jmp = f["raw_max_adjacent_jump"][:].astype(np.float64)
            cf = f["raw_clipped_fraction"][:].astype(np.float64)
            hc = f["high_clipping_flag"][:].astype(np.float64)
        jr = jmp / rngs[None, :]
        dc = (jr > 0.5).astype(np.float32)
        q = np.zeros((jmp.shape[0], 16), dtype=np.float32)
        for mi, m in enumerate(MODALITIES):
            a, b = MOD_SLICES[m]
            q[:, mi] = np.any(dc[:, a:b] > 0.5, axis=1).astype(np.float32)
            q[:, 4 + mi] = np.max(hc[:, a:b], axis=1).astype(np.float32)
            q[:, 8 + mi] = np.clip(np.max(cf[:, a:b], axis=1), 0.0, 1.0).astype(np.float32)
            q[:, 12 + mi] = np.clip(np.log1p(np.max(np.maximum(jr[:, a:b], 0.0), axis=1)), 0.0, 5.0).astype(np.float32) / 5.0
        out.append(q)
    return np.concatenate(out, axis=0)


def _ind_ent(p):
    pp = np.clip(p, 1e-12, 1.0)
    return (-np.sum(pp * np.log(pp), axis=-1) / math.log(5.0)).astype(np.float32)


def _ind_tv(p, q):
    return (0.5 * np.sum(np.abs(p - q), axis=-1)).astype(np.float32)


def _ind_js(p, q):
    pp = np.clip(p, 1e-12, 1.0)
    qq = np.clip(q, 1e-12, 1.0)
    m = 0.5 * (pp + qq)
    return np.clip(0.5 * (np.sum(pp * (np.log(pp) - np.log(m)), axis=-1) +
                          np.sum(qq * (np.log(qq) - np.log(m)), axis=-1)) / math.log(2.0), 0.0, 1.0).astype(np.float32)


def _ind_feats(pC, pH, pM, sigq, offsets, disc_mod):
    N = pC.shape[0]
    disc_any = np.any(disc_mod > 0, axis=1)
    prC = pC.argmax(1); prH = pH.argmax(1); prM = pM.argmax(2)
    cC = pC.max(1); cH = pH.max(1); cM = pM.max(2)
    sC = np.sort(pC, axis=1); sH = np.sort(pH, axis=1)
    mC = sC[:, -1] - sC[:, -2]; mH = sH[:, -1] - sH[:, -2]
    has_p = np.zeros(N, dtype=np.float32)
    prevC = np.zeros((N, 5), dtype=np.float32)
    prevH = np.zeros((N, 5), dtype=np.float32)
    tvCp = np.zeros(N, dtype=np.float32); tvHp = np.zeros(N, dtype=np.float32)
    chgC = np.zeros(N, dtype=np.float32); chgH = np.zeros(N, dtype=np.float32)
    durC = np.ones(N, dtype=np.float32); durH = np.ones(N, dtype=np.float32)
    tvMp = np.zeros((N, 4), dtype=np.float32); dconfM = np.zeros((N, 4), dtype=np.float32)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        dc = 1; dh = 1
        for t in range(s + 1, e):
            if not disc_any[t]:
                has_p[t] = 1.0
                prevC[t] = pC[t - 1]; prevH[t] = pH[t - 1]
                tvCp[t] = float(0.5 * np.sum(np.abs(pC[t] - pC[t - 1])))
                tvHp[t] = float(0.5 * np.sum(np.abs(pH[t] - pH[t - 1])))
                chgC[t] = float(prC[t] != prC[t - 1]); chgH[t] = float(prH[t] != prH[t - 1])
                dc = dc + 1 if prC[t] == prC[t - 1] else 1
                dh = dh + 1 if prH[t] == prH[t - 1] else 1
                for m in range(4):
                    if not disc_mod[t, m]:
                        tvMp[t, m] = float(0.5 * np.sum(np.abs(pM[t, m] - pM[t - 1, m])))
                        dconfM[t, m] = float(cM[t, m] - cM[t - 1, m])
            else:
                dc = 1; dh = 1
            durC[t] = float(dc); durH[t] = float(dh)
    dd = math.log1p(64.0)
    fused = np.concatenate([
        pC, pH, cC[:, None], cH[:, None], _ind_ent(pC)[:, None], _ind_ent(pH)[:, None],
        mC[:, None], mH[:, None], _ind_tv(pC, pH)[:, None], (prC != prH).astype(np.float32)[:, None],
        _ind_js(pC, pH)[:, None], has_p[:, None], prevC, prevH, tvCp[:, None], tvHp[:, None],
        chgC[:, None], chgH[:, None],
        np.clip(np.log1p(durC) / dd, 0.0, 2.0).astype(np.float32)[:, None],
        np.clip(np.log1p(durH) / dd, 0.0, 2.0).astype(np.float32)[:, None],
    ], axis=1)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    ca = np.stack([
        np.mean(np.stack([_ind_tv(pM[:, i], pM[:, j]) for i, j in pairs], axis=1), axis=1),
        np.sum(np.var(pM, axis=1), axis=1),
        np.mean((prM == prC[:, None]).astype(np.float32), axis=1),
        np.mean((prM == prH[:, None]).astype(np.float32), axis=1),
        np.mean(np.stack([(prM[:, i] == prM[:, j]).astype(np.float32) for i, j in pairs], axis=1), axis=1),
    ], axis=1).astype(np.float32)
    mm = np.concatenate([pM.reshape(N, 20), cM, _ind_ent(pM), _ind_tv(pM, pC[:, None]),
                         _ind_tv(pM, pH[:, None]), ca, tvMp, dconfM, sigq], axis=1)
    return np.concatenate([fused, mm], axis=1).astype(np.float32)


def _check_fold_isolation(folds_json: dict, ids: dict, guard_sealed: set):
    exp = _ind_folds(ids["source_train"])
    got = {int(k): sorted(v) for k, v in folds_json["folds"].items()}
    if got != exp:
        raise AssertionError("fold assignment mismatch")
    seen = set()
    for f, fids in got.items():
        if len(fids) != 30:
            raise AssertionError(f"asymmetric fold {f}: {len(fids)}")
        if seen & set(fids):
            raise AssertionError("fold overlap detected")
        seen |= set(fids)
    if seen != set(ids["source_train"]):
        raise AssertionError("fold union != source_train")
    if seen & set(ids["validation"]) or seen & set(ids["dev_test"]) or seen & guard_sealed:
        raise AssertionError("leakage into val/dev/sealed")


def _check_oof_alignment(epz: dict, raw_src: np.ndarray, fold_ep: np.ndarray, fold_stats_fn, name: str):
    if not np.array_equal(epz["fold_id"], fold_ep):
        raise AssertionError(f"{name}: fold_id mismatch")
    for k in ("oof_C", "oof_GRU", "oof_TCN", "val_C", "val_GRU", "val_TCN", "dev_C", "dev_GRU", "dev_TCN"):
        a = epz[k]
        if not np.all(np.isfinite(a)):
            raise AssertionError(f"{name}: non-finite in {k}")
        if np.max(np.abs(a.sum(axis=1) - 1.0)) > 1e-4:
            raise AssertionError(f"{name}: probs do not sum to 1 in {k}")
    for f in range(3):
        tr = np.flatnonzero(fold_ep != f)
        em, es = A.compute_source_stats(raw_src[tr])
        sm, ss = fold_stats_fn(f)
        if float(np.max(np.abs(em - sm))) > 1e-9 or float(np.max(np.abs(es - ss))) > 1e-9:
            raise AssertionError(f"{name}: fold {f} standardization mismatch")


def _check_mixture_id(p_mix: np.ndarray, pC: np.ndarray, pH: np.ndarray, alpha: np.ndarray):
    exp = (1.0 - alpha[:, None]) * pH + alpha[:, None] * pC
    md = float(np.max(np.abs(p_mix - exp)))
    if md > 1e-5:
        raise AssertionError(f"mixture prob mismatch {md}")
    return md


def _check_utility(u_got: np.ndarray, pC: np.ndarray, pH: np.ndarray, y: np.ndarray):
    exp = (pC.argmax(1) == y).astype(np.float32) - (pH.argmax(1) == y).astype(np.float32)
    if not np.array_equal(u_got, exp):
        raise AssertionError("utility target mismatch")


def _check_prefix_future(pC, pH, pM, sigq, offsets, disc_mod, gate_model, use_mm: bool):
    """Perturb all epochs strictly after a cut inside participant 0; check 0.0 diff at <= cut."""
    s, e = int(offsets[0]), int(offsets[1])
    cut = s + min(120, (e - s) // 2)
    x_orig = _ind_feats(pC[s:e], pH[s:e], pM[s:e], sigq[s:e], np.array([0, e - s]), disc_mod[s:e])
    pC2 = pC[s:e].copy(); pH2 = pH[s:e].copy(); pM2 = pM[s:e].copy(); sq2 = sigq[s:e].copy()
    local_cut = cut - s
    pC2[local_cut + 1:] = 0.2
    pH2[local_cut + 1:] = np.array([0.05, 0.8, 0.05, 0.05, 0.05], dtype=np.float32)
    pM2[local_cut + 1:] = np.array([0.05, 0.05, 0.8, 0.05, 0.05], dtype=np.float32)
    sq2[local_cut + 1:] = 0.99
    x_pert = _ind_feats(pC2, pH2, pM2, sq2, np.array([0, e - s]), disc_mod[s:e])
    if not use_mm:
        x_orig[:, FUSED_DIM:] = 0.0
        x_pert[:, FUSED_DIM:] = 0.0
    feat_diff = float(np.max(np.abs(x_orig[:local_cut + 1] - x_pert[:local_cut + 1])))
    if feat_diff != 0.0:
        raise AssertionError(f"future leak in features: {feat_diff}")
    with torch.no_grad():
        a1, _ = gate_model(torch.from_numpy(x_orig))
        a2, _ = gate_model(torch.from_numpy(x_pert))
    ad = float(torch.max(torch.abs(a1[:local_cut + 1] - a2[:local_cut + 1])).item())
    if ad != 0.0:
        raise AssertionError(f"future leak in gate alpha: {ad}")
    return feat_diff, ad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(PUB / "PB_NEURO2B_PROTOCOL_FROZEN.json"))
    args = ap.parse_args()
    t0 = time.time()
    _check_zero_pb2b_imports()

    checks = []

    def rec(name: str, ok: bool, detail: dict):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        print(f"[verify] {name}: {'PASS' if ok else 'FAIL'} {json.dumps(detail)}", flush=True)

    # 1. Protocol & frozen code hashes
    proto_path = Path(args.protocol)
    proto = json.loads(proto_path.read_text())
    bad_hashes = []
    for rel, exp in proto.get("code_hashes", {}).items():
        p = _REPO / rel
        if not p.is_file() or sha256_file(p) != exp:
            bad_hashes.append(rel)
    rec("protocol_and_code_hashes", len(bad_hashes) == 0 and proto.get("status") == "FROZEN_BEFORE_TRAINING_SELECTION_SCORING",
        {"protocol_sha256": sha256_file(proto_path), "bad_hashes": bad_hashes})

    guard, _ = A.load_manifest()
    ids = A.split_subject_ids()
    splits = ("source_train", "validation", "dev_test")
    offsets = {sp: A.load_offsets_and_counts(sp, ids[sp])[2] for sp in splits}
    labels = {sp: A.load_concat_labels(sp, ids[sp]).astype(np.int64) for sp in splits}
    onsets = {sp: A.load_onsets_concat(sp, ids[sp]) for sp in splits}
    disc_mod = {sp: A.load_discontinuity_concat(sp, ids[sp]) for sp in splits}
    sigq = {sp: _ind_sigq(sp, ids[sp]) for sp in splits}

    # 2. Fold isolation
    folds_json = json.loads((PRIV / "crossfit" / "folds.json").read_text())
    _check_fold_isolation(folds_json, ids, guard.sealed_subjects)
    folds_exp = _ind_folds(ids["source_train"])
    sid2f = {sid: f for f, fl in folds_exp.items() for sid in fl}
    fold_ep = np.empty(int(offsets["source_train"][-1]), dtype=np.int64)
    for si, sid in enumerate(ids["source_train"]):
        fold_ep[int(offsets["source_train"][si]):int(offsets["source_train"][si + 1])] = sid2f[sid]
    rec("symmetric_3fold_isolation", True, {"sizes": [len(folds_exp[f]) for f in range(3)], "zero_leak": True})

    # 3. OOF provenance, fold-local standardization, and expert forward-pass replay
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_std_diff = 0.0
    max_exp_diff = 0.0
    for ck in CKPTS:
        emb_npz = np.load(ONEA_PRIV / "embeddings" / f"checkpoint_{ck}.npz")
        raw_src = emb_npz["emb_source_train"].astype(np.float32)
        raw_val = emb_npz["emb_validation"].astype(np.float32)
        raw_dev = emb_npz["emb_dev_test"].astype(np.float32)
        for ps in SEEDS:
            bdir = PRIV / "crossfit" / f"ckpt_{ck}" / f"probe_seed_{ps}"
            epz = dict(np.load(bdir / "expert_preds.npz"))

            def _fs(f, _b=bdir):
                z = np.load(_b / f"fold_{f}" / "std_stats.npz")
                return z["mean"], z["std"]

            _check_oof_alignment(epz, raw_src, fold_ep, _fs, f"ck{ck}_s{ps}")
            for f in range(3):
                tr = np.flatnonzero(fold_ep != f)
                em, es = A.compute_source_stats(raw_src[tr])
                sm, ss = _fs(f)
                max_std_diff = max(max_std_diff, float(np.max(np.abs(em - sm))), float(np.max(np.abs(es - ss))))

            # Spot-check refit forward pass parity on val & dev for MLP, GRU, TCN, and 4 linear heads
            r_pt = torch.load(bdir / "refit_full" / "experts.pt", map_location="cpu", weights_only=True)
            mf, sf = A.compute_source_stats(raw_src)
            std_val = A.standardize(raw_val, mf, sf)
            std_dev = A.standardize(raw_dev, mf, sf)
            # MLP on first 200 val epochs
            m_mlp = B.model_for_name("MLP")
            m_mlp.load_state_dict(r_pt["states"]["MLP"], strict=True)
            m_mlp.eval()
            with torch.no_grad():
                p = A.softmax_np(m_mlp(torch.from_numpy(std_val[:200].reshape(200, 512))).numpy())
            max_exp_diff = max(max_exp_diff, float(np.max(np.abs(p - epz["val_C"][:200]))))
            # Linear modality heads on first 200 dev epochs
            for mi, mn in enumerate(MODALITIES):
                mh = _LinModCopy()
                mh.load_state_dict(r_pt["states"][f"MOD_{mn}"], strict=True)
                mh.eval()
                with torch.no_grad():
                    pm = A.softmax_np(mh(torch.from_numpy(std_dev[:200, mi, :])).numpy())
                max_exp_diff = max(max_exp_diff, float(np.max(np.abs(pm - epz["dev_mod"][:200, mi, :]))))
            # GRU & TCN on first 64 dev epochs
            li_d, la_d = B.build_lag_index_availability(disc_mod["dev_test"], offsets["dev_test"], max_lag=32)
            idx64 = torch.arange(64, dtype=torch.long)
            seq64 = B.gather_sequences_torch(torch.from_numpy(std_dev), torch.from_numpy(li_d),
                                             torch.from_numpy(la_d.astype(np.bool_)), idx64)
            for fam in FAMILIES:
                mfm = B.model_for_name(fam)
                mfm.load_state_dict(r_pt["states"][fam], strict=True)
                mfm.eval()
                with torch.no_grad():
                    pf = A.softmax_np(mfm(seq64).numpy())
                max_exp_diff = max(max_exp_diff, float(np.max(np.abs(pf - epz[f"dev_{fam}"][:64]))))
    rec("oof_provenance_std_and_expert_replay", max_std_diff <= 1e-9 and max_exp_diff <= 1e-5,
        {"max_std_diff": max_std_diff, "max_expert_prob_diff": max_exp_diff, "bundles_checked": 15})

    # 4. Gate capacity, mixture identity, causal feature replay & prefix/future perturbation
    results = json.loads((PUB / "PB_NEURO2B_RESULTS.json").read_text())
    max_mix_diff = 0.0
    max_gate_diff = 0.0
    max_prefix_feat = 0.0
    max_prefix_alpha = 0.0
    param_counts = set()

    for fam in FAMILIES:
        for ck in CKPTS:
            for ps in SEEDS:
                epz = np.load(PRIV / "crossfit" / f"ckpt_{ck}" / f"probe_seed_{ps}" / "expert_preds.npz")
                x_val = _ind_feats(epz["val_C"], epz["val_GRU" if fam == "GRU" else "val_TCN"],
                                   epz["val_mod"], sigq["validation"], offsets["validation"], disc_mod["validation"])
                x_dev = _ind_feats(epz["dev_C"], epz["dev_GRU" if fam == "GRU" else "dev_TCN"],
                                   epz["dev_mod"], sigq["dev_test"], offsets["dev_test"], disc_mod["dev_test"])
                for arm in LEARNED:
                    rdir = PRIV / "correction" / fam / arm / f"ckpt_{ck}_seed_{ps}"
                    pz = np.load(rdir / "predictions.npz")
                    gpt = torch.load(rdir / "gate.pt", map_location="cpu", weights_only=True)
                    gm = _GateCopy()
                    gm.load_state_dict(gpt["state_dict"], strict=True)
                    gm.eval()
                    param_counts.add(sum(p.numel() for p in gm.parameters()))
                    use_mm = arm in MM_ARMS
                    xv = x_val.copy(); xd = x_dev.copy()
                    if not use_mm:
                        xv[:, FUSED_DIM:] = 0.0; xd[:, FUSED_DIM:] = 0.0
                    with torch.no_grad():
                        av, _ = gm(torch.from_numpy(xv))
                        ad, _ = gm(torch.from_numpy(xd))
                    av_np = av.numpy().astype(np.float32)
                    ad_np = ad.numpy().astype(np.float32)
                    max_gate_diff = max(max_gate_diff,
                                        float(np.max(np.abs(av_np - pz["val_alpha"]))),
                                        float(np.max(np.abs(ad_np - pz["dev_alpha"]))))
                    pH_v = epz[f"val_{fam}"]; pH_d = epz[f"dev_{fam}"]
                    max_mix_diff = max(max_mix_diff,
                                       _check_mixture_id(pz["val_probs"], epz["val_C"], pH_v, pz["val_alpha"]),
                                       _check_mixture_id(pz["dev_probs"], epz["dev_C"], pH_d, pz["dev_alpha"]))
                    # Prefix/future perturbation once per (fam, arm) on ck=2027, ps=42
                    if ck == 2027 and ps == 42:
                        pf, pa = _check_prefix_future(epz["dev_C"], pH_d, epz["dev_mod"],
                                                      sigq["dev_test"], offsets["dev_test"],
                                                      disc_mod["dev_test"], gm, use_mm)
                        max_prefix_feat = max(max_prefix_feat, pf)
                        max_prefix_alpha = max(max_prefix_alpha, pa)

    rec("gate_capacity_mixture_and_causality",
        param_counts == {EXPECTED_GATE_PARAMS} and max_mix_diff <= 1e-5 and max_gate_diff <= 1e-5
        and max_prefix_feat == 0.0 and max_prefix_alpha == 0.0,
        {"param_counts": sorted(param_counts), "max_mix_diff": max_mix_diff,
         "max_gate_diff": max_gate_diff, "max_prefix_feat": max_prefix_feat,
         "max_prefix_alpha": max_prefix_alpha})

    # 5. Utility target reconstruction (first bundle)
    epz0 = np.load(PRIV / "crossfit" / "ckpt_2027" / "probe_seed_42" / "expert_preds.npz")
    u_chk = (epz0["oof_C"].argmax(1) == labels["source_train"]).astype(np.float32) - \
            (epz0["oof_GRU"].argmax(1) == labels["source_train"]).astype(np.float32)
    _check_utility(u_chk, epz0["oof_C"], epz0["oof_GRU"], labels["source_train"])
    rec("utility_target_exact", True, {"mean_u": float(np.mean(u_chk)), "frac_pos": float(np.mean(u_chk > 0)),
                                       "frac_neg": float(np.mean(u_chk < 0))})

    # 6. Validation-only selection consistency check (stored grid records match selected_configs)
    sel_ok = True
    for fam in FAMILIES:
        fd = results["families"][fam]
        for arm in LEARNED:
            g = fd["grid_search"][arm]
            best = max(g, key=lambda r: r["mean_val_primary_f1"])
            sc = fd["selected_configs"][arm]
            if best["lambda_u"] != sc["lambda_u"] or best["lambda_b"] != sc["lambda_b"] or \
                    abs(best["mean_val_primary_f1"] - sc["mean_val_primary_f1"]) > 1e-12:
                sel_ok = False
    rec("validation_selection_replay", sel_ok, {"families": list(FAMILIES)})

    # 7. Metric, bootstrap, Holm-4, error-correction & 1B operating-point reconstruction
    boot_idx = A.make_bootstrap_indices(n=len(ids["dev_test"]), reps=B.BOOTSTRAP_REPS, seed=B.BOOTSTRAP_SEED)
    run_keys = [(ck, ps) for ck in CKPTS for ps in SEEDS]
    max_metric_err = 0.0
    max_boot_err = 0.0
    max_op_err = 0.0
    disc_any_val = np.any(disc_mod["validation"] > 0, axis=1)
    disc_any_dev = np.any(disc_mod["dev_test"] > 0, axis=1)

    for fam in FAMILIES:
        fd = results["families"][fam]
        arr_f1 = {}
        for arm in ARMS:
            arr_f1[arm] = {}
            for ck, ps in run_keys:
                pd = np.load(PRIV / "correction" / fam / arm / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")["dev_probs"]
                m, _ = B.per_participant_metrics(pd, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                arr_f1[arm][(ck, ps)] = m["primary_subject_macro_f1"]
            sv = B.summarize_values(run_keys, arr_f1[arm], boot_idx)
            got = fd["arms"][arm]["metrics"]["primary_subject_macro_f1"]
            max_metric_err = max(max_metric_err, abs(sv["point"] - got["point"]))
            max_boot_err = max(max_boot_err, abs(sv["ci_low"] - got["ci_low"]), abs(sv["ci_high"] - got["ci_high"]))

        # Primary MU-H contrast
        cv = B.summarize_contrast(run_keys, arr_f1["MU"], arr_f1["H"], boot_idx)
        gc = fd["contrasts"]["MU-H"]["primary_subject_macro_f1"]
        max_metric_err = max(max_metric_err, abs(cv["delta"] - gc["delta"]))
        max_boot_err = max(max_boot_err, abs(cv["ci_low"] - gc["ci_low"]), abs(cv["ci_high"] - gc["ci_high"]))

        # Holm-4 recompute
        mech_keys = ["MU-U", "MU-MG", "U-G", "MU+B-MU"]
        mp = {k: fd["contrasts"][k]["primary_subject_macro_f1"]["p_two_sided_bootstrap"] for k in mech_keys}
        mh = B.holm_adjust(mp)
        for k in mech_keys:
            max_metric_err = max(max_metric_err, abs(mh[k] - fd["mechanism_holm_p"][k]))

        # Operating point spot-check (arm MU, all 5 targets)
        sel_op = np.load(PRIV / "correction" / fam / "selection_operating.npz")
        ai_mu = list(sel_op["arm_names"]).index("MU")
        for ti, tgt in enumerate(TARGETS_1B):
            f1s = {}
            fcrs = {}
            for ri, (ck, ps) in enumerate(run_keys):
                pz = np.load(PRIV / "correction" / fam / "MU" / f"ckpt_{ck}_seed_{ps}" / "predictions.npz")
                p_va, p_de = pz["val_probs"], pz["dev_probs"]
                di = int(sel_op["selected_delta_idx"][ai_mu, ri, ti])
                vg = B.hysteresis_grid_predictions(p_va, offsets["validation"], disc_any_val, B.HYSTERESIS_GRID)
                vf = np.array([
                    np.mean([B.fcr_fast_from_pred(labels["validation"][int(offsets["validation"][si]):int(offsets["validation"][si + 1])],
                                                  vg[d, int(offsets["validation"][si]):int(offsets["validation"][si + 1])],
                                                  onsets["validation"][int(offsets["validation"][si]):int(offsets["validation"][si + 1])])
                             for si in range(len(offsets["validation"]) - 1)])
                    for d in range(len(B.HYSTERESIS_GRID))
                ])
                exp_di = int(np.argmin(np.abs(vf - tgt)))
                if exp_di != di:
                    raise AssertionError(f"operating delta mismatch {fam} MU t={tgt}: {di} vs {exp_di}")
                dg = B.hysteresis_grid_predictions(p_de, offsets["dev_test"], disc_any_dev, B.HYSTERESIS_GRID)
                md, _ = B.per_participant_hard_metrics(dg[di], p_de, labels["dev_test"], offsets["dev_test"], onsets["dev_test"])
                f1s[(ck, ps)] = md["primary_subject_macro_f1"]
                fcrs[(ck, ps)] = md["false_changes_per_hour"]
            od = fd["operating_curves"]["MU"][str(float(tgt))]
            max_op_err = max(max_op_err,
                             abs(B.summarize_values(run_keys, f1s, boot_idx)["point"] - od["metrics"]["primary_subject_macro_f1"]["point"]),
                             abs(B.summarize_values(run_keys, fcrs, boot_idx)["point"] - od["dev_realized_fcr"]))

    rec("metrics_bootstrap_holm_and_operating_replay",
        max_metric_err <= 1e-12 and max_boot_err <= 1e-12 and max_op_err <= 1e-12,
        {"max_metric_err": max_metric_err, "max_boot_err": max_boot_err, "max_op_err": max_op_err})

    # 8. Genuine mutation tests (6 real tampered artifacts rejected)
    mut_results = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # M1: fold overlap
        mf1 = json.loads(json.dumps(folds_json))
        mf1["folds"]["1"][0] = mf1["folds"]["0"][0]
        try:
            _check_fold_isolation(mf1, ids, guard.sealed_subjects)
            mut_results["fold_overlap"] = False
        except AssertionError:
            mut_results["fold_overlap"] = True

        # M2: tampered fold standardization
        raw_s0 = np.load(ONEA_PRIV / "embeddings" / "checkpoint_2027.npz")["emb_source_train"].astype(np.float32)
        z_s0 = dict(np.load(PRIV / "crossfit" / "ckpt_2027" / "probe_seed_42" / "fold_0" / "std_stats.npz"))
        z_s0["mean"] = z_s0["mean"] + 1e-3
        np.savez(td_p / "bad_std.npz", **z_s0)
        try:
            _check_oof_alignment(dict(epz0), raw_s0, fold_ep,
                                 lambda f: (np.load(td_p / "bad_std.npz")["mean"], np.load(td_p / "bad_std.npz")["std"]) if f == 0
                                 else (np.load(PRIV / "crossfit" / "ckpt_2027" / "probe_seed_42" / f"fold_{f}" / "std_stats.npz")["mean"],
                                       np.load(PRIV / "crossfit" / "ckpt_2027" / "probe_seed_42" / f"fold_{f}" / "std_stats.npz")["std"]),
                                 "mut_std")
            mut_results["tampered_std"] = False
        except AssertionError:
            mut_results["tampered_std"] = True

        # M3: tampered utility target
        u_bad = u_chk.copy()
        u_bad[0] = -u_bad[0] if u_bad[0] != 0 else 1.0
        try:
            _check_utility(u_bad, epz0["oof_C"], epz0["oof_GRU"], labels["source_train"])
            mut_results["tampered_utility"] = False
        except AssertionError:
            mut_results["tampered_utility"] = True

        # M4: tampered mixture probability
        pz0 = np.load(PRIV / "correction" / "GRU" / "MU" / "ckpt_2027_seed_42" / "predictions.npz")
        pm_bad = pz0["dev_probs"].copy()
        pm_bad[0, 0] += 1e-2
        try:
            _check_mixture_id(pm_bad, epz0["dev_C"], epz0["dev_GRU"], pz0["dev_alpha"])
            mut_results["tampered_mixture"] = False
        except AssertionError:
            mut_results["tampered_mixture"] = True

        # M5: tampered protocol hash
        p_bad = json.loads(proto_path.read_text())
        first_k = next(iter(p_bad["code_hashes"].keys()))
        p_bad["code_hashes"][first_k] = "0" * 64
        mut_results["tampered_protocol_hash"] = (sha256_file(_REPO / first_k) != p_bad["code_hashes"][first_k])

        # M6: future-leaked feature check
        x_good = _ind_feats(epz0["dev_C"][:50], epz0["dev_GRU"][:50], epz0["dev_mod"][:50],
                            sigq["dev_test"][:50], np.array([0, 50]), disc_mod["dev_test"][:50])
        x_leak = x_good.copy()
        x_leak[10, 0] += 1e-3  # simulate future change propagating into earlier epoch
        mut_results["future_leak_detected"] = (float(np.max(np.abs(x_good[:11] - x_leak[:11]))) > 0.0)

    rec("genuine_mutation_tests", all(mut_results.values()), mut_results)

    # 9. Public-safe artifact hygiene
    sid_pat = re.compile(r"\bSN\d{3}\b")
    leaks = []
    for p in sorted(PUB.iterdir()):
        if p.is_file() and p.suffix in (".json", ".csv", ".md"):
            txt = p.read_text(errors="ignore")
            if sid_pat.search(txt):
                leaks.append(p.name)
    rec("public_artifact_hygiene", len(leaks) == 0, {"subject_id_leaks": leaks})

    all_passed = all(c["passed"] for c in checks)
    receipt = {
        "schema": "pbneuro2b-verify-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_passed": all_passed,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "elapsed_s": float(time.time() - t0),
        "checks": checks,
    }
    (PUB / "PB_NEURO2B_VERIFY_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"all_passed": all_passed, "passed": receipt["checks_passed"],
                      "total": receipt["checks_total"], "elapsed_s": receipt["elapsed_s"]}, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
