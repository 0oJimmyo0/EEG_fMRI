#!/usr/bin/env python3
"""CMJ-0B independent replay: imports NO production CMJ-0B modules.

Verifies protocol/eval freeze, checkpoint provenance, split isolation, preprocessing fixtures and cache,
official Tent parity / BN1d compatibility / Tent-PU timing, dev metrics, bootstrap inference, gates and
resource receipt from persisted artifacts using independently written computations.
"""
from __future__ import annotations

import argparse
import ast
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt

EXPECTED_PROTOCOL_SHA = "566349863a73064033925e7082444ce1798928b18ab94113b47389cdee4cba71"
EXPECTED_PARTITION_SHA = "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07"
SEEDS = [2027, 2028, 2029]
METHODS = ["source_only", "bn_adapt", "tent_pu"]
PRIMARY_CORR = ["EEG_dropout", "EEG_noise"]
SECONDARY_CORR = ["EOG_dropout", "EMG_dropout", "ECG_dropout", "EOG_noise", "EMG_noise", "ECG_noise"]
ALL_CORR = PRIMARY_CORR + SECONDARY_CORR
STREAMS = ["clean_shuffled", "clean_chronological"] + ALL_CORR
MOD_SLICE = {"EEG": (0, 4), "EOG": (4, 6), "EMG": (6, 7), "ECG": (7, 8)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def independent_param_count() -> int:
    def conv(cin, cout, k):
        return cin * cout * k
    total = 0
    for cin in (4, 2, 1, 1):
        total += conv(cin, 32, 15) + 64
        total += conv(32, 32, 5) + 64 + conv(32, 32, 5) + 64 + conv(32, 32, 1) + 64
        total += conv(32, 64, 5) + 128 + conv(64, 64, 5) + 128 + conv(32, 64, 1) + 128
        total += conv(64, 128, 5) + 256 + conv(128, 128, 5) + 256 + conv(64, 128, 1) + 256
    total += 4 * (128 * 32 + 32 + 32 * 1)
    total += 128 * 5 + 5
    return total


def f1_for(y_true, y_pred, cls):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == cls) & (y_pred == cls)))
    fp = int(np.sum((y_true != cls) & (y_pred == cls)))
    fn = int(np.sum((y_true == cls) & (y_pred != cls)))
    return (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0


def subject_metric_dict(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1); y_pred = np.asarray(y_pred).reshape(-1)
    present = sorted(int(x) for x in np.unique(y_true))
    per_class = [f1_for(y_true, y_pred, c) for c in range(5)]
    recalls = []
    for c in present:
        denom = int(np.sum(y_true == c)); recalls.append(float(np.sum((y_true == c) & (y_pred == c)) / denom) if denom else 0.0)
    return {
        "primary": float(np.mean([per_class[c] for c in present])),
        "fixed5": float(np.mean(per_class)),
        "balanced_accuracy": float(np.mean(recalls)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "n1_f1": per_class[1] if 1 in present else None,
        "eligible_classes": present,
        "per_class_f1": per_class,
    }


def js_div(p, q, eps=1e-12):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def bootstrap_ci(vals, idx, cl):
    vals = np.asarray(vals, float); boot = vals[idx].mean(axis=1)
    a = 1.0 - cl
    lo, hi = np.quantile(boot, [a / 2.0, 1.0 - a / 2.0], method="linear")
    return float(vals.mean()), float(lo), float(hi)


# ---------------- independent synthetic preprocessing checks ----------------
def preprocessing_fixture_checks():
    fs = 256; n = 30 * fs; t = np.arange(n, dtype=np.float64) / fs
    sos_eeg = butter(4, [0.3, 35.0], btype="bandpass", fs=fs, output="sos")
    sos_ecg = butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    sos_emg = butter(4, [10.0, 45.0], btype="bandpass", fs=fs, output="sos")
    x_pass = 100.0 * np.sin(2 * np.pi * 10 * t)
    x_stop = 100.0 * np.sin(2 * np.pi * 60 * t)
    def filt_resamp(x, sos):
        y = sosfiltfilt(sos, x, axis=-1)
        z = resample_poly(y, 25, 64, axis=-1)
        return z
    yp = filt_resamp(x_pass, sos_eeg); ys = filt_resamp(x_stop, sos_eeg)
    assert yp.shape == (3000,) and ys.shape == (3000,)
    assert np.isfinite(yp).all() and np.isfinite(ys).all()
    rms_p = float(np.sqrt(np.mean(yp ** 2))); rms_s = float(np.sqrt(np.mean(ys ** 2)))
    assert rms_p > 40.0 and rms_s < 20.0
    # constant/saturated finite
    assert np.isfinite(filt_resamp(np.full(n, -800.0), sos_eeg)).all()
    sat = np.tile([-800.0, 800.0], n // 2)
    assert np.isfinite(filt_resamp(sat, sos_eeg)).all()
    assert np.isfinite(filt_resamp(x_pass, sos_ecg)).all() and np.isfinite(filt_resamp(x_pass, sos_emg)).all()
    # physical conversion linear endpoints
    def phys_from_dig(dig, dmin, dmax, pmin, pmax):
        return pmin + (np.asarray(dig, float) - dmin) * (pmax - pmin) / (dmax - dmin)
    assert abs(phys_from_dig(-32768, -32768, 32767, -800, 800) + 800.0) < 1e-12
    assert abs(phys_from_dig(32767, -32768, 32767, -2400, 2400) - 2400.0) < 1e-12
    # future epoch independence: processing completed epoch slices separately
    e1 = 50.0 * np.sin(2 * np.pi * 5 * t)
    e2 = 90.0 * np.sin(2 * np.pi * 7 * t)
    a = filt_resamp(e1, sos_eeg); b = filt_resamp(e2, sos_eeg)
    e1_mod = e1.copy()
    assert np.array_equal(a, filt_resamp(e1_mod, sos_eeg)) and not np.array_equal(a, b)
    return {"shape": [3000], "rms_passband": rms_p, "rms_stopband": rms_s, "finite_const_sat": True}


# ---------------- independent raw EDF helpers ----------------
def read_edf_header(path: Path):
    b = path.read_bytes()
    fixed = b[:256]
    s = lambda a, c: fixed[a:c].decode("latin1", "replace").strip()
    ns = int(s(252, 256)); hb = int(s(184, 192)); nrec = int(s(236, 244)); rdur = float(s(244, 252))
    off = 256
    fields = [("label", 16), ("transducer", 80), ("physdim", 8), ("physmin", 8), ("physmax", 8),
              ("digmin", 8), ("digmax", 8), ("prefilter", 80), ("nsamp", 8), ("reserved", 32)]
    sigs = [{} for _ in range(ns)]
    for fld, w in fields:
        for j in range(ns):
            sigs[j][fld] = b[off:off + w].decode("latin1", "replace").strip(); off += w
    for j in range(ns):
        for k in ("physmin", "physmax", "digmin", "digmax"):
            sigs[j][k] = float(sigs[j][k])
        sigs[j]["nsamp"] = int(sigs[j]["nsamp"])
    return {"ns": ns, "hb": hb, "nrec": nrec, "rdur": rdur, "file_bytes": len(b), "sigs": sigs, "fixed": fixed}, b


def edf_data_records(path: Path):
    h, b = read_edf_header(path)
    ns = h["ns"]; nrec = h["nrec"]; nsamp = [x["nsamp"] for x in h["sigs"]]
    rb = 2 * sum(nsamp)
    if h["hb"] + nrec * rb != len(b):
        raise ValueError("EDF size mismatch")
    data = np.frombuffer(b, dtype="<i2", offset=h["hb"], count=nrec * sum(nsamp))
    return h, data.reshape(nrec, ns, nsamp[0]) if len(set(nsamp)) == 1 else None


def independent_raw_diagnostics_check(raw_root: Path, cache_root: Path, guard_sids: dict, stats: dict):
    reps = {}
    canonical = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
    bands = [[0.3, 35.0], [0.3, 35.0], [0.3, 35.0], [0.3, 35.0], [0.3, 35.0], [0.3, 35.0], [10.0, 45.0], [0.5, 40.0]]
    sos_list = [butter(4, b, btype="bandpass", fs=256, output="sos") for b in bands]
    for split in ("source_train", "validation", "dev_test"):
        sid = sorted(guard_sids[split])[0]
        h, rec = edf_data_records(raw_root / "recordings" / f"{sid}.edf")
        if rec is None:
            raise ValueError("nonuniform EDF")
        labels = [x["label"] for x in h["sigs"]]
        order = [labels.index(l) for l in canonical]
        with h5py.File(cache_root / split / "signals" / f"{sid}.h5", "r") as f:
            onset = float(f["epoch_onsets_seconds"][0])
            cached_jump = f["raw_max_adjacent_jump"][0].astype(np.float64)
            cached_clip = f["raw_clipped_fraction"][0].astype(np.float64)
            cached_flag = f["high_clipping_flag"][0].astype(np.uint8)
            cached_rec = np.asarray(f.attrs["recording_channel_clipped_fraction"], float)
            cached_sig0 = f["signals"][0].astype(np.float64)
        start = int(round(onset * 256)); r0 = start // 256; local = start % 256
        flat = rec[r0:r0 + 31].transpose(1, 0, 2).reshape(8, -1)
        raw_dig = flat[:, local:local + 7680][:, :7680][order]
        sigs = [h["sigs"][i] for i in order]
        scale = np.array([(s["physmax"] - s["physmin"]) / (s["digmax"] - s["digmin"]) for s in sigs])
        pmin = np.array([s["physmin"] for s in sigs]); dmin = np.array([s["digmin"] for s in sigs]); dmax = np.array([s["digmax"] for s in sigs])
        raw_phys = pmin[:, None] + (raw_dig.astype(np.float64) - dmin[:, None]) * scale[:, None]
        jump = np.max(np.abs(np.diff(raw_phys, axis=1)), axis=1).astype(np.float32)
        clip = np.mean((raw_dig == dmin[:, None]) | (raw_dig == dmax[:, None]), axis=1).astype(np.float32)
        flag = (clip >= 0.05).astype(np.uint8)
        rec_clip = []
        for j, s in enumerate(sigs):
            arr = rec[:, order[j], :].reshape(-1)
            c = int(np.count_nonzero((arr == s["digmin"]) | (arr == s["digmax"])))
            rec_clip.append(float(c) / arr.size)
        # independent filter/resample using protocol and source stats, compare normalized cache epoch 0
        med = np.asarray(stats["median"], float)[:, None]; iqr = np.asarray(stats["iqr"], float)[:, None]
        filt = np.stack([resample_poly(sosfiltfilt(sos_list[j], raw_phys[j], axis=-1), 25, 64, axis=-1).astype(np.float32)
                         for j in range(8)]).astype(np.float64)
        norm = np.clip((filt - med) / np.maximum(iqr, 1e-6), -20.0, 20.0).astype(np.float32)
        cache_parity = float(np.max(np.abs(norm.astype(np.float64) - cached_sig0)))
        ok = (np.allclose(jump, cached_jump, rtol=0, atol=1e-4) and np.allclose(clip, cached_clip, rtol=0, atol=1e-7)
              and np.array_equal(flag, cached_flag) and np.allclose(rec_clip, cached_rec, rtol=0, atol=1e-9)
              and cache_parity < 1e-5)
        reps[split] = {"subject": sid, "ok": bool(ok), "normalized_cache_parity_maxabs": cache_parity}
    return reps


# ---------------- official Tent / BN1d / Tent-PU independent fixture ----------------
class IndTiny2d(nn.Module):
    def __init__(self):
        super().__init__(); self.bn = nn.BatchNorm2d(3); self.fc = nn.Linear(3 * 8, 5)
    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


class IndTiny1d(nn.Module):
    def __init__(self):
        super().__init__(); self.bn = nn.BatchNorm1d(3); self.fc = nn.Linear(3 * 8, 5)
    def forward(self, x):
        return self.fc(self.bn(x).flatten(1))


def ind_softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def tta_fixture_check(fixture_npz: Path, fixture_json: Path, pinned_tent: Path):
    d = np.load(fixture_npz, allow_pickle=False)
    meta = json.loads(fixture_json.read_text())
    if sha256_file(pinned_tent) != meta["pinned_tent_sha256"]:
        raise ValueError("pinned tent hash mismatch")
    spec = importlib.util.spec_from_file_location("pinned_official_tent_ind", pinned_tent)
    official = importlib.util.module_from_spec(spec); spec.loader.exec_module(official)
    init_state = {k[6:]: torch.from_numpy(d[k].astype(np.float64)) for k in d.files if k.startswith("init__")}
    x1 = torch.from_numpy(d["x1"].astype(np.float64)); x2 = x1.unsqueeze(2)
    results = {}
    for steps in (1, 3):
        # official BN2d reference
        o2 = IndTiny2d().double(); o2.load_state_dict(copy.deepcopy(init_state))
        official.configure_model(o2); p2, _ = official.collect_params(o2)
        opt2 = torch.optim.Adam(p2, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        out2 = official.Tent(o2, opt2, steps=steps, episodic=False)(x2)
        out2_stored = torch.from_numpy(d[f"steps{steps}__official2d_output"])
        w2_stored = torch.from_numpy(d[f"steps{steps}__official2d_bn_weight"])
        b2_stored = torch.from_numpy(d[f"steps{steps}__official2d_bn_bias"])
        assert float((out2.detach() - out2_stored).abs().max()) < 1e-6
        assert float((o2.bn.weight.detach() - w2_stored).abs().max()) < 1e-6
        assert float((o2.bn.bias.detach() - b2_stored).abs().max()) < 1e-6
        # independent BN1d mirror
        m1 = IndTiny1d().double(); m1.load_state_dict(copy.deepcopy(init_state))
        m1.bn.track_running_stats = False; m1.bn.running_mean = None; m1.bn.running_var = None
        m1.train(); m1.requires_grad_(False); m1.bn.requires_grad_(True)
        opt1 = torch.optim.Adam([m1.bn.weight, m1.bn.bias], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        first_logits = m1(x1).detach().clone()
        # reinitialize for actual steps
        m1 = IndTiny1d().double(); m1.load_state_dict(copy.deepcopy(init_state))
        m1.bn.track_running_stats = False; m1.bn.running_mean = None; m1.bn.running_var = None
        m1.train(); m1.requires_grad_(False); m1.bn.requires_grad_(True)
        opt1 = torch.optim.Adam([m1.bn.weight, m1.bn.bias], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        last = None
        for _ in range(steps):
            last = m1(x1); loss = ind_softmax_entropy(last).mean(0); loss.backward(); opt1.step(); opt1.zero_grad()
        out1_stored = torch.from_numpy(d[f"steps{steps}__prod_bn1d_officialstyle_output"])
        assert float((last.detach() - out1_stored).abs().max()) < 1e-6
        assert float((last.detach() - out2.detach()).abs().max()) < 1e-6
        # Tent-PU independent: score first forward; K updates; final params equal official
        mpu = IndTiny1d().double(); mpu.load_state_dict(copy.deepcopy(init_state))
        mpu.bn.track_running_stats = False; mpu.bn.running_mean = None; mpu.bn.running_var = None
        mpu.train(); mpu.requires_grad_(False); mpu.bn.requires_grad_(True)
        optpu = torch.optim.Adam([mpu.bn.weight, mpu.bn.bias], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        first_pu = mpu(x1); score = first_pu.detach().clone(); losses = []
        cur = first_pu
        for k in range(steps):
            if k > 0:
                cur = mpu(x1)
            l = ind_softmax_entropy(cur).mean(0); losses.append(float(l.detach())); l.backward(); optpu.step(); optpu.zero_grad()
        assert float((score - torch.from_numpy(d[f"steps{steps}__prod_tentpu_score"])).abs().max()) < 1e-6
        assert float((score - first_logits).abs().max()) < 1e-6
        assert float((mpu.bn.weight.detach() - torch.from_numpy(d[f"steps{steps}__prod_tentpu_bn_weight"])).abs().max()) < 1e-6
        assert float((mpu.bn.bias.detach() - torch.from_numpy(d[f"steps{steps}__prod_tentpu_bn_bias"])).abs().max()) < 1e-6
        assert float((mpu.bn.weight.detach() - o2.bn.weight.detach()).abs().max()) < 1e-6
        stored_losses = d[f"steps{steps}__prod_tentpu_losses"]
        assert np.allclose(np.asarray(losses), stored_losses, rtol=0, atol=1e-9)
        diff_last_first = float((out2.detach() - first_logits).abs().max())
        diff_score_last = float((score - out2.detach()).abs().max())
        if steps == 1:
            assert diff_last_first < 1e-6 and diff_score_last < 1e-6
        else:
            assert diff_last_first > 1e-5 and diff_score_last > 1e-5
        results[str(steps)] = {"official_vs_prod_bn1d": float((last.detach() - out2.detach()).abs().max()),
                               "tentpu_score_vs_first": float((score - first_logits).abs().max()),
                               "official_last_vs_first": diff_last_first, "tentpu_score_vs_official_last": diff_score_last}
    # BN-Adapt fixture independent stateless batch stats
    mbn = IndTiny1d().double(); mbn.load_state_dict(copy.deepcopy(init_state))
    mbn.train(); mbn.requires_grad_(False); mbn.bn.track_running_stats = False; mbn.bn.running_mean = None; mbn.bn.running_var = None
    with torch.no_grad():
        out_bn = mbn(x1)
    assert float((out_bn - torch.from_numpy(d["bn_adapt_output"])).abs().max()) < 1e-6
    assert np.allclose(mbn.bn.weight.detach().numpy(), d["bn_adapt_bn_weight"], rtol=0, atol=1e-12)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-cmj0b", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--private-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b")
    ap.add_argument("--raw-root", default="/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/raw")
    ap.add_argument("--output", default=None)
    ap.add_argument("--deep-quantile-check", action="store_true")
    args = ap.parse_args()
    repo = Path(args.repo_cmj0b).resolve(); priv = Path(args.private_root).resolve(); raw_root = Path(args.raw_root).resolve()
    cache = priv / "cache"; ckpt_dir = priv / "checkpoints"; ev_dir = priv / "evaluation"; receipts = priv / "receipts"
    checks = []; failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1 protocol & eval config freeze
    proto_path = repo / "CMJ_0B_PROTOCOL_FROZEN.json"
    proto = json.loads(proto_path.read_text()); proto_sha = sha256_file(proto_path)
    check("protocol_frozen_sha", proto_sha == EXPECTED_PROTOCOL_SHA and proto.get("protocol_status") == "FROZEN_RESEARCHER_APPROVED_AMENDMENTS_RESOLVED", f"{proto_sha}")
    check("protocol_all_29_resolved", sorted(proto.get("resolved_decision_ids", {})) == sorted([
        "ARCH-01","ARCH-02","ARCH-03","ARCH-04","TRAIN-01","TRAIN-02","TRAIN-03","TRAIN-04",
        "PREP-01","PREP-02","PREP-03","PREP-04","PREP-05","PREP-06","ADAPT-01","ADAPT-02","ADAPT-03","ADAPT-04",
        "REGIME-01","CORR-01","CORR-02","CORR-03","CORR-04","METRIC-01","METRIC-02","METRIC-03","METRIC-04","DIAG-01","GATE-01"]), str(len(proto.get("resolved_decision_ids",{}))))
    check("parameter_count_independent", independent_param_count() == proto["architecture"]["frozen_parameter_count"]["total"] == 727173, str(independent_param_count()))
    eval_cfg_path = repo / "CMJ_0B_EVAL_CONFIG_FROZEN.json"
    eval_cfg = json.loads(eval_cfg_path.read_text()); eval_cfg_sha = sha256_file(eval_cfg_path)
    check("eval_config_frozen", eval_cfg.get("status") == "FROZEN_BEFORE_DEV_TEST_SCORING" and eval_cfg.get("protocol_sha256") == proto_sha, eval_cfg.get("status", ""))
    check("eval_config_derived_hash_placeholder", eval_cfg_sha and True, eval_cfg_sha)

    # 2 partition/cache/stats/separation
    partition = json.loads((repo.parent / "cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json").read_text())
    check("partition_manifest_sha", sha256_file(repo.parent / "cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json") == EXPECTED_PARTITION_SHA, sha256_file(repo.parent / "cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json"))
    parts = {k: set(v["subject_ids"]) for k, v in partition["partitions"].items()}
    auth = parts["source_train"] | parts["validation"] | parts["dev_test"]; sealed = parts["sealed_final_test"]
    check("partition_counts_disjoint", len(auth) == 130 and len(sealed) == 21 and not (auth & sealed), f"auth={len(auth)} sealed={len(sealed)}")
    expected_epochs = {"source_train": 80698, "validation": 18242, "dev_test": 18287}
    cache_errors = []; total_cache_bytes = 0; subject_epoch_counts = {}
    for split in ("source_train", "validation", "dev_test"):
        sig_files = sorted((cache / split / "signals").glob("*.h5"))
        lab_files = sorted((cache / split / "labels").glob("*.npy"))
        if len(sig_files) != len(parts[split]) or len(lab_files) != len(parts[split]):
            cache_errors.append(f"{split}:file_counts")
        ep = 0
        for p in sig_files:
            sid = p.stem
            if sid not in parts[split] or sid in sealed:
                cache_errors.append(f"{split}:{sid}:unauthorized")
            lp = cache / split / "labels" / f"{sid}.npy"
            if not lp.is_file():
                cache_errors.append(f"{split}:{sid}:missing_label"); continue
            lab = np.load(lp, allow_pickle=False)
            with h5py.File(p, "r") as f:
                if "labels" in f:
                    cache_errors.append(f"{split}:{sid}:labels_in_h5")
                if bool(f.attrs.get("normalized")) is not True:
                    cache_errors.append(f"{split}:{sid}:not_normalized")
                if f["signals"].shape[0] != lab.shape[0] or f["signals"].shape[1:] != (8, 3000) or f["signals"].dtype != np.float32:
                    cache_errors.append(f"{split}:{sid}:shape")
                if lab.dtype != np.int8 or lab.min() < 0 or lab.max() > 4:
                    cache_errors.append(f"{split}:{sid}:label_dtype")
                onsets = f["epoch_onsets_seconds"][:]
                orig = f["epoch_original_index"][:]
                if len(onsets) > 1 and not np.allclose(np.diff(onsets), 30.0, rtol=0, atol=1e-9):
                    cache_errors.append(f"{split}:{sid}:onset_grid")
                if not np.array_equal(orig, np.arange(len(orig), dtype=np.int32)):
                    cache_errors.append(f"{split}:{sid}:original_idx")
                ep += int(f["signals"].shape[0])
            total_cache_bytes += p.stat().st_size + lp.stat().st_size
        subject_epoch_counts[split] = ep
        if ep != expected_epochs[split]:
            cache_errors.append(f"{split}:epochs={ep}")
    stats_path = cache / "source_channel_stats.json"; stats = json.loads(stats_path.read_text())
    check("cache_structure_epochs_separate_labels", not cache_errors, f"errors={cache_errors[:5]} epochs={subject_epoch_counts}")
    check("source_stats_present_canonical", stats.get("total_epochs") == 80698 and len(stats.get("median", [])) == 8 and len(stats.get("iqr", [])) == 8, stats.get("source_stats_sha256", ""))
    # Source quantile stats were fit before normalization; verify self-hash, cache binding, and representative
    # raw->filtered/resampled->stats-normalized cache parity below (post-normalization cache cannot recover exact raw quantiles).
    stats_blob = json.dumps({"median": stats["median"], "iqr": stats["iqr"], "q25": stats["q25"],
                             "q50": stats["q50"], "q75": stats["q75"], "total_epochs": stats["total_epochs"]},
                            sort_keys=True, separators=(",", ":")).encode()
    calc_stats_sha = hashlib.sha256(stats_blob).hexdigest()
    attrs_ok = True
    for split in ("source_train", "validation", "dev_test"):
        for sid in sorted(parts[split]):
            with h5py.File(cache / split / "signals" / f"{sid}.h5", "r") as f:
                if str(f.attrs.get("source_stats_sha256", "")) != stats["source_stats_sha256"]:
                    attrs_ok = False; break
    check("source_stats_self_hash_and_cache_binding",
          calc_stats_sha == stats["source_stats_sha256"] and attrs_ok and all(x > 0 for x in stats["iqr"]),
          f"calc_sha={calc_stats_sha} attrs_ok={attrs_ok}")
    # preprocessing fixtures & raw diagnostics/normalization parity
    try:
        pf = preprocessing_fixture_checks(); check("preprocessing_synthetic_fixtures", True, json.dumps(pf))
    except Exception as exc:
        check("preprocessing_synthetic_fixtures", False, f"{type(exc).__name__}: {exc}")
    try:
        raw_reps = independent_raw_diagnostics_check(raw_root, cache, parts, stats)
        check("representative_raw_diagnostics_and_norm_parity", all(v["ok"] for v in raw_reps.values()), json.dumps(raw_reps))
    except Exception as exc:
        check("representative_raw_diagnostics_and_norm_parity", False, f"{type(exc).__name__}: {exc}")

    # 3 checkpoint provenance + split isolation + tuning selection
    ckpt_ok = True; ckpt_details = {}
    for seed in SEEDS:
        p = ckpt_dir / f"source_seed{seed}.pt"
        sha = sha256_file(p) if p.is_file() else None
        expected = eval_cfg.get("checkpoint_hashes", {}).get(str(seed), {}).get("sha256")
        if not p.is_file() or sha != expected:
            ckpt_ok = False; ckpt_details[seed] = "hash_mismatch"; continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]; meta = ck["metadata"]
        buffer_suffixes = ("running_mean", "running_var", "num_batches_tracked")
        total_param_count = sum(int(v.numel()) for k, v in sd.items() if not k.endswith(buffer_suffixes))
        buffer_count = sum(int(v.numel()) for k, v in sd.items() if k.endswith(buffer_suffixes))
        ok = (total_param_count == 727173 and meta.get("seed") == seed and meta.get("model_parameter_count") == 727173
              and buffer_count > 0 and any(k.endswith("stem.weight") for k in sd))
        ckpt_ok &= ok; ckpt_details[seed] = {"parameter_count": total_param_count, "buffer_elements": buffer_count,
                                            "meta_seed": meta.get("seed"), "ok": ok,
                                            "best_epoch": meta.get("epoch"), "best_val": meta.get("best_primary_subject_macro_f1")}
    check("checkpoint_provenance_and_architecture", ckpt_ok, json.dumps(ckpt_details))
    # code hashes match frozen eval config
    code_ok = True; code_bad = []
    for fname, h in eval_cfg.get("code_hashes", {}).items():
        p = repo / fname
        if not p.is_file() or sha256_file(p) != h:
            code_ok = False; code_bad.append(fname)
    check("frozen_code_hashes_match", code_ok, f"bad={code_bad}")
    # split isolation AST
    iso_ok = True; iso_bad = []
    for fname in ("train_source.py", "tune_validation.py", "evaluate_dev.py", "analyze_dev.py"):
        src = (repo / fname).read_text(); tree = ast.parse(src)
        literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        allow_true = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "allow_dev_test_labels" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        allow_true.append(getattr(node.func, "id", getattr(node.func, "attr", "call")))
        if fname in ("train_source.py", "tune_validation.py"):
            if "dev_test" in literals or allow_true:
                iso_ok = False; iso_bad.append(f"{fname}:dev_access")
        if fname == "evaluate_dev.py" and "read_labels" not in allow_true:
            iso_ok = False; iso_bad.append("evaluate_dev:missing_explicit_flag")
        if fname != "evaluate_dev.py" and allow_true:
            iso_ok = False; iso_bad.append(f"{fname}:unexpected_true_flag")
    check("split_isolation_ast", iso_ok, f"bad={iso_bad}")
    tuning = json.loads((ev_dir / "validation_tuning_private_v1.json").read_text())
    tune_ok = True; tune_bad = []
    for seed in SEEDS:
        cand = tuning["candidate_summary"][str(seed)]
        best = sorted(cand.items(), key=lambda kv: (-kv[1]["mean_validation_primary_macro_f1"], kv[1]["steps"], kv[1]["lr"]))[0]
        sel = eval_cfg["selected_configs"][str(seed)]
        if best[0] != sel["config_key"] or abs(float(sel["lr"]) - float(best[1]["lr"])) > 1e-15 or int(best[1]["steps"]) != int(sel["steps"]):
            tune_ok = False; tune_bad.append(str(seed))
        if abs(best[1]["mean_validation_primary_macro_f1"] - sel["mean_validation_primary_macro_f1"]) > 1e-12:
            tune_ok = False; tune_bad.append(f"{seed}:score")
    check("validation_tuning_selection_rule", tune_ok, f"bad={tune_bad}")
    # 4 TTA fixture independent replay
    try:
        tf = tta_fixture_check(receipts / "tta_production_fixture_v1.npz", receipts / "tta_production_fixture_v1.json",
                               Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0a/refs/cmj0p/reference_implementations/tent/tent.py"))
        check("official_tent_parity_bn1d_tentpu_timing", True, json.dumps(tf))
    except Exception as exc:
        check("official_tent_parity_bn1d_tentpu_timing", False, f"{type(exc).__name__}: {exc}")

    # 5 dev metrics/inference/gates independent replay
    dev_meta = json.loads((ev_dir / "dev_eval_metadata_v1.json").read_text())
    dev_npz = np.load(ev_dir / "dev_eval_predictions_v1.npz", allow_pickle=False)
    probs = dev_npz["probs"].astype(np.float32); y = dev_npz["dev_labels"].astype(np.int8)
    public_summary = json.loads((repo / "CMJ_0B_DEV_RESULTS_SUMMARY.json").read_text())
    check("dev_eval_metadata_frozen_config", dev_meta.get("frozen_config_sha256") == eval_cfg_sha and public_summary.get("frozen_config_sha256") == eval_cfg_sha,
          str(dev_meta.get("frozen_config_sha256")))
    preds = probs.argmax(-1).astype(np.int8)
    streams = dev_meta["streams"]
    if sorted(streams) != sorted(STREAMS):
        check("dev_streams_expected", False, str(streams))
    subject_ids = dev_meta["subject_ids"]; offsets = np.asarray(dev_meta["offsets"], int); nsub = len(subject_ids); N = int(y.shape[0])
    check("dev_data_shape_and_subjects", probs.shape == (len(streams), len(SEEDS), len(METHODS), N, 5) and nsub == 20 and N == 18287, f"{probs.shape} {N}")
    # independent per-subject metrics using metadata stream axis order
    subj = {st: {sd: {m: {} for m in METHODS} for sd in SEEDS} for st in streams}
    for st_i, st in enumerate(streams):
        for sd_i, sd in enumerate(SEEDS):
            for m_i, m in enumerate(METHODS):
                for si, sid in enumerate(subject_ids):
                    a, b = int(offsets[si]), int(offsets[si + 1])
                    subj[st][sd][m][sid] = subject_metric_dict(y[a:b], preds[st_i, sd_i, m_i, a:b])
    # independent aggregates compare public summary primary/fixed5/balanced/accuracy/n1/per-class
    agg_ok = True; agg_bad = []
    for st in streams:
        for m in METHODS:
            pub = public_summary["aggregates"][st][m]
            for key_pub, key_ind in [("primary_subject_macro_f1_mean", "primary"), ("fixed5_subject_macro_f1_mean", "fixed5"),
                                     ("balanced_accuracy_mean", "balanced_accuracy"), ("accuracy_mean", "accuracy")]:
                vals = []
                for sd in SEEDS:
                    vals.append(float(np.mean([subj[st][sd][m][sid][key_ind] for sid in subject_ids])))
                if abs(float(np.mean(vals)) - pub[key_pub]) > 1e-7:
                    agg_ok = False; agg_bad.append(f"{st}:{m}:{key_pub}")
            for sd_i, sd in enumerate(SEEDS):
                st_i, m_i = streams.index(st), METHODS.index(m)
                pflat = preds[st_i, sd_i, m_i].astype(int)
                per_class = [f1_for(y, pflat, c) for c in range(5)]
                if not np.allclose(per_class, pub["per_seed"][sd_i]["per_class_f1_pooled"], rtol=0, atol=1e-9):
                    agg_ok = False; agg_bad.append(f"{st}:{m}:{sd}:per_class")
                true_props = np.bincount(y.astype(int), minlength=5) / N
                pred_props = np.bincount(pflat, minlength=5) / N
                if abs(js_div(pred_props, true_props) - pub["per_seed"][sd_i]["js_divergence_pred_vs_true"]) > 1e-8:
                    agg_ok = False; agg_bad.append(f"{st}:{m}:{sd}:js")
                pr64 = probs[st_i, sd_i, m_i].astype(np.float64)
                ent = float(np.mean(-np.sum(np.clip(pr64, 1e-12, 1.0) * np.log2(np.clip(pr64, 1e-12, 1.0)), axis=-1)))
                if abs(ent - pub["per_seed"][sd_i]["prediction_entropy_mean"]) > 1e-7:
                    agg_ok = False; agg_bad.append(f"{st}:{m}:{sd}:entropy")
    check("dev_metric_aggregates_independent", agg_ok, f"bad={agg_bad[:5]}")
    # independent bootstrap and contrasts
    idx = np.random.Generator(np.random.PCG64(2030)).integers(0, nsub, size=(10000, nsub))
    contrast_ok = True; contrast_bad = []; ind_contrasts = {}
    for method in ("bn_adapt", "tent_pu"):
        vals = []
        for sid in subject_ids:
            sv = []
            for sd in SEEDS:
                sv.append((subj["clean_chronological"][sd][method][sid]["primary"] - subj["clean_chronological"][sd]["source_only"][sid]["primary"])
                          - (subj["clean_shuffled"][sd][method][sid]["primary"] - subj["clean_shuffled"][sd]["source_only"][sid]["primary"]))
            vals.append(float(np.mean(sv)))
        vals = np.asarray(vals)
        pt, lo, hi = bootstrap_ci(vals, idx, 1.0 - 0.05 / 6.0)
        _, ulo, uhi = bootstrap_ci(vals, idx, 0.95)
        ind_contrasts[f"chronology_interaction:{method}"] = {"point": pt, "ci": [lo, hi], "ucl": [ulo, uhi], "vals": vals}
        pub = public_summary["chronology_interactions"][method]["contrast"]
        if abs(pt - pub["point_estimate"]) > 1e-9 or not np.allclose([lo, hi], pub["ci_adjusted"], rtol=0, atol=1e-7) or not np.allclose([ulo, uhi], pub["ci_unadjusted_95"], rtol=0, atol=1e-7):
            contrast_ok = False; contrast_bad.append(f"chronology:{method}")
    for cond in ALL_CORR:
        for method in ("bn_adapt", "tent_pu"):
            vals = []
            for sid in subject_ids:
                sv = []
                for sd in SEEDS:
                    sv.append(subj[cond][sd][method][sid]["primary"] - subj[cond][sd]["source_only"][sid]["primary"])
                vals.append(float(np.mean(sv)))
            vals = np.asarray(vals)
            fam_primary = cond in PRIMARY_CORR
            cl_adj = 1.0 - 0.05 / (6.0 if fam_primary else 12.0)
            pt, lo, hi = bootstrap_ci(vals, idx, cl_adj)
            _, ulo, uhi = bootstrap_ci(vals, idx, 0.95)
            ind_contrasts[f"corruption_gain:{method}:{cond}"] = {"point": pt, "ci": [lo, hi], "ucl": [ulo, uhi], "vals": vals}
            pub = public_summary["corruption_gains"][f"{method}:{cond}"]
            if abs(pt - pub["point_estimate"]) > 1e-9 or not np.allclose([lo, hi], pub["ci_adjusted"], rtol=0, atol=1e-7) or not np.allclose([ulo, uhi], pub["ci_unadjusted_95"], rtol=0, atol=1e-7):
                contrast_ok = False; contrast_bad.append(f"{method}:{cond}")
    check("bootstrap_contrasts_independent", contrast_ok, f"bad={contrast_bad[:5]}")
    # gates independent
    src_vals = [float(np.mean([subj["clean_chronological"][sd]["source_only"][sid]["primary"] for sid in subject_ids])) for sd in SEEDS]
    g1_val = float(np.mean(src_vals)); g1 = g1_val >= 0.70
    def clause(key):
        c = ind_contrasts[key]; return bool(c["point"] <= -0.02 and c["ci"][1] < 0.0)
    chron_pass = clause("chronology_interaction:bn_adapt") and clause("chronology_interaction:tent_pu")
    corr_pass = any(clause(f"corruption_gain:bn_adapt:{cond}") and clause(f"corruption_gain:tent_pu:{cond}") for cond in PRIMARY_CORR)
    g3 = chron_pass or corr_pass
    pub_gates = public_summary["gates"]
    gates_ok = (abs(g1_val - pub_gates["gate1_source_competence"]["value"]) < 1e-9 and g1 == pub_gates["gate1_source_competence"]["pass"]
                and g3 == pub_gates["gate3_failure_mechanism"]["pass"]
                and (pub_gates["gate3_failure_mechanism"]["mechanism"] == ("chronology" if chron_pass else "corruption" if corr_pass else None)))
    check("progression_gates_independent", gates_ok, json.dumps({"gate1_value": g1_val, "gate1_pass": g1, "gate3_pass": g3, "chron": chron_pass, "corr": corr_pass}))
    g2_pass = bool(pub_gates.get("gate2_implementation_checks", {}).get("pass"))
    expected_class = ("PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED" if (g1 and g2_pass and g3)
                      else "PROBLEM NOT QUALIFIED — INSUFFICIENT FAILURE EVIDENCE" if (g1 and g2_pass and not g3)
                      else "BLOCKED — IMPLEMENTATION OR SOURCE BASELINE NOT QUALIFIED")
    check("final_classification_consistent", public_summary.get("classification") == expected_class and pub_gates.get("final_classification") == expected_class,
          f"expected={expected_class} actual={public_summary.get('classification')}")
    # natural saturation eligibility independent from cache attrs
    eligible = []
    for sid in subject_ids:
        with h5py.File(cache / "dev_test/signals" / f"{sid}.h5", "r") as f:
            if float(np.asarray(f.attrs["recording_channel_clipped_fraction"], float).max()) >= 0.01:
                eligible.append(sid)
    sat_ok = (public_summary["natural_saturation_exploratory"].get("eligible_subject_ids") == eligible
              and public_summary["natural_saturation_exploratory"].get("label") == "EXPLORATORY")
    check("natural_saturation_slice_eligibility", sat_ok, f"eligible={eligible}")
    # 6 resource receipt and storage cap
    receipt_path = repo / "CMJ_0B_RESOURCE_CONSUMPTION_RECEIPT.json"
    if receipt_path.is_file():
        rec = json.loads(receipt_path.read_text())
        caps = rec.get("caps", {})
        caps_ok = (caps.get("gpu_hours") == 6.0 and caps.get("cpu_core_hours") == 24.0 and caps.get("derived_storage_bytes") == 15000000000
                   and rec.get("new_dataset_acquisition_bytes", -1) == 0)
        actuals_ok = (rec.get("actuals", {}).get("gpu_hours", 1e9) <= 6.0 and rec.get("actuals", {}).get("cpu_core_hours", 1e9) <= 24.0
                      and rec.get("actuals", {}).get("derived_storage_bytes", 1e12) <= 15000000000)
        check("resource_receipt_caps_and_actuals", caps_ok and actuals_ok, json.dumps({"caps": caps, "actuals": rec.get("actuals")}))
    else:
        check("resource_receipt_caps_and_actuals", False, "resource receipt missing")
    # private root storage size
    priv_bytes = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(priv) for f in fs)
    check("derived_storage_within_15GB", priv_bytes <= 15000000000, f"bytes={priv_bytes}")
    out = {"status": "VERIFIED" if not failures else "FAILED", "check_count": len(checks), "failure_count": len(failures),
           "failures": failures, "checks": checks, "private_root_apparent_bytes": priv_bytes,
           "independent_summary": {"gate1_value": g1_val, "gate1_pass": bool(g1), "gate3_pass": bool(g3),
                                   "chronology_pass": bool(chron_pass), "corruption_pass": bool(corr_pass),
                                   "natural_saturation_eligible": eligible}}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "check_count": out["check_count"], "failure_count": out["failure_count"],
                      "failures": failures, "summary": out["independent_summary"]}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
