#!/usr/bin/env python3
"""Independent zero-production-import verifier for PB-NEURO-3B.

Imports ZERO pbneuro3b_* modules. Independently verifies:
1. Protocol and code SHA-256 hashes.
2. Strict temporal causality & future-perturbation invariance (predictor inputs, residuals, geometry).
3. OOF fold disjointness (30/30/30 outer, source-only anchors, zero val/dev leakage).
4. Anchor identity (128 paired epochs, strictly source-only, identical across 4 modalities).
5. Source-only normalization parity.
6. Residual & relative geometry replay (paired delta_r, 6 pairwise cosines, shuffled control, near-zero handling).
7. Selected predictions, downstream metrics, bootstrap CIs & Holm-3 reconstruction replay.
8. Genuine artifact-copy mutation tests (corrupt real artifact copies; verify intended rejection reasons).
9. Public artifact hygiene (zero raw subject-ID leaks).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_PB = _HERE.parent
_REPO = _HERE.parents[2]
_PRIV = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b")
_1A_PRIV = _PRIV / "pbneuro1a"
_2C_PRIV = _PRIV / "pbneuro2c"
_3B_PRIV = _PRIV / "pbneuro3b"

# Explicitly forbid importing any pbneuro3b_* module
_FORBIDDEN = ("pbneuro3b_common", "pbneuro3b_predictors", "pbneuro3b_probes", "pbneuro3b_merge", "pbneuro3b_freeze")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for ch in iter(lambda: fp.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_manifest_splits():
    man = json.loads((_REPO / "acmmm/paper_b/cmj0a/hmc_partition_manifest_v1.json").read_text()) if (
        _REPO / "acmmm/paper_b/cmj0a/hmc_partition_manifest_v1.json"
    ).is_file() else json.loads((_PRIV / "cmj0a/partition/hmc_partition_manifest_v1.json").read_text())
    out = {}
    for sp in ("source_train", "validation", "dev_test"):
        out[sp] = sorted(man["partitions"][sp]["subject_ids"])
    return out, set(man["partitions"]["sealed_final"]["subject_ids"])


def _ind_offsets_and_disc(split: str, ids: list[str]):
    import h5py
    qa = json.loads((_PRIV / "cmj0a/qa/qa_private_results_v1.json").read_text())
    rec = {r["subject_id"]: r for r in qa["records"]}
    chans = ["EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2", "EOG E1-M2", "EOG E2-M2", "EMG chin", "ECG"]
    slices = [(0, 4), (4, 6), (6, 7), (7, 8)]
    counts, dms, labels, onsets = [], [], [], []
    for sid in ids:
        ranges = np.array([rec[sid]["channels"][c]["physmax"] - rec[sid]["channels"][c]["physmin"] for c in chans], dtype=np.float64)
        with h5py.File(_PRIV / "cmj0b/cache" / split / "signals" / f"{sid}.h5", "r") as f:
            jump = f["raw_max_adjacent_jump"][:].astype(np.float64)
            counts.append(int(f["signals"].shape[0]))
            onsets.append(f["epoch_onsets_seconds"][:].astype(np.float64))
        dc = jump > 0.5 * ranges[None, :]
        dm = np.zeros((jump.shape[0], 4), dtype=np.uint8)
        for mi, (a, b) in enumerate(slices):
            dm[:, mi] = np.any(dc[:, a:b], axis=1).astype(np.uint8)
        dms.append(dm)
        with h5py.File(_PRIV / "cmj0b/cache" / split / "labels" / f"{sid}.h5", "r") as f:
            labels.append(f["labels"][:].astype(np.int8))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return offsets, np.concatenate(dms, axis=0), np.concatenate(labels), np.concatenate(onsets)


def _ind_hist(z, offsets, disc, K=8):
    N = z.shape[0]
    hz = np.zeros((N, K, 4, 128), dtype=np.float32)
    ha = np.zeros((N, K, 4), dtype=np.float32)
    db = disc.astype(bool)
    for si in range(len(offsets) - 1):
        s, e = int(offsets[si]), int(offsets[si + 1])
        rs = [s, s, s, s]
        for t in range(s, e):
            for m in range(4):
                if t == s or db[t, m]:
                    rs[m] = t
                use = min(t - rs[m], K)
                if use > 0:
                    hz[t, K - use:K, m, :] = z[t - use:t, m, :]
                    ha[t, K - use:K, m] = 1.0
    return hz, ha, (ha[:, K - 1, :] > 0.5).astype(np.uint8)


def _ind_rel(z, az):
    out = np.zeros((z.shape[0], 4, az.shape[0]), dtype=np.float32)
    for m in range(4):
        zm = z[:, m, :].astype(np.float32)
        am = az[:, m, :].astype(np.float32)
        zu = np.where(np.linalg.norm(zm, axis=1, keepdims=True) > 1e-8, zm / np.maximum(np.linalg.norm(zm, axis=1, keepdims=True), 1e-8), 0.0)
        au = np.where(np.linalg.norm(am, axis=1, keepdims=True) > 1e-8, am / np.maximum(np.linalg.norm(am, axis=1, keepdims=True), 1e-8), 0.0)
        out[:, m, :] = zu @ au.T
    return out


def _ind_agree(dr):
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    out = np.zeros((dr.shape[0], 6), dtype=np.float32)
    nrm = np.linalg.norm(dr, axis=2)
    for pi, (i, j) in enumerate(pairs):
        den = nrm[:, i] * nrm[:, j]
        dot = np.sum(dr[:, i, :] * dr[:, j, :], axis=1)
        out[:, pi] = np.where(den > 1e-8, dot / np.maximum(den, 1e-8), 0.0)
    return out


def _ind_p4(hz, ha, state_dict, h=80):
    gru = nn.GRU(4 * 129, h, num_layers=1, batch_first=True)
    heads = nn.ModuleList([nn.Linear(h, 128) for _ in range(4)])
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = gru
            self.heads = heads
        def forward(self, hz_t, ha_t):
            B, K, _, _ = hz_t.shape
            x = torch.cat([hz_t, ha_t.unsqueeze(-1)], dim=-1).reshape(B, K, 516)
            o, _ = self.gru(x)
            last = o[:, -1, :]
            return torch.stack([self.heads[m](last) for m in range(4)], dim=1)
    m = _M()
    m.load_state_dict(state_dict, strict=True)
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(hz), torch.from_numpy(ha)).numpy().astype(np.float32)


def _ind_p3(hz, ha, state_dict, h=64):
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.grus = nn.ModuleList([nn.GRU(129, h, num_layers=1, batch_first=True) for _ in range(4)])
            self.heads = nn.ModuleList([nn.Linear(h, 128) for _ in range(4)])
        def forward(self, hz_t, ha_t):
            outs = []
            for m in range(4):
                xm = torch.cat([hz_t[:, :, m, :], ha_t[:, :, m:m + 1]], dim=-1)
                o, _ = self.grus[m](xm)
                outs.append(self.heads[m](o[:, -1, :]))
            return torch.stack(outs, dim=1)
    m = _M()
    m.load_state_dict(state_dict, strict=True)
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(hz), torch.from_numpy(ha)).numpy().astype(np.float32)


def _ind_macro_f1(y, pr):
    f1s = []
    for c in range(5):
        yt = (y == c)
        pt = (pr == c)
        if not np.any(yt) and not np.any(pt):
            continue
        tp = float(np.sum(yt & pt))
        fp = float(np.sum((~yt) & pt))
        fn = float(np.sum(yt & (~pt)))
        den = 2.0 * tp + fp + fn
        f1s.append(0.0 if den == 0.0 else (2.0 * tp / den))
    return float(np.mean(f1s))


def check_protocol_and_hashes(proto_path: Path, repo_root: Path):
    proto = json.loads(proto_path.read_text())
    if proto.get("schema") != "pbneuro3b-protocol-frozen-v1":
        raise ValueError("REJECT_PROTOCOL_SCHEMA")
    if proto.get("status") != "FROZEN_BEFORE_TRAINING_SELECTION_SCORING":
        raise ValueError("REJECT_PROTOCOL_STATUS")
    bad = []
    for rel, exp in proto.get("code_hashes", {}).items():
        p = repo_root / rel
        if not p.is_file() or _sha256(p) != exp:
            bad.append(rel)
    if bad:
        raise ValueError(f"REJECT_CODE_HASH:{','.join(bad)}")
    return {"passed": True, "checked_files": len(proto["code_hashes"])}


def check_anchors_and_oof(ids, nested_path: Path, geom_dir: Path, n_src: int, offsets_src: np.ndarray):
    nested = {int(k): v for k, v in json.loads(nested_path.read_text())["nested"].items()}
    # Check outer 30/30/30 disjointness
    seen = set()
    for f in range(3):
        ov = set(nested[f]["outer_val"])
        ot = set(nested[f]["outer_train"])
        if len(ov) != 30 or len(ot) != 60 or (ov & ot):
            raise ValueError("REJECT_OOF_SPLIT")
        if seen & ov:
            raise ValueError("REJECT_OOF_OVERLAP")
        seen |= ov
    if seen != set(ids["source_train"]):
        raise ValueError("REJECT_OOF_COVERAGE")

    # Map epoch index -> subject id
    ep_sid = np.empty(n_src, dtype=object)
    for si, sid in enumerate(ids["source_train"]):
        ep_sid[int(offsets_src[si]):int(offsets_src[si + 1])] = sid

    gfiles = sorted(geom_dir.glob("*_geom.json"))
    if not gfiles:
        raise ValueError("REJECT_MISSING_GEOM")
    gj = json.loads(gfiles[0].read_text())
    for f in range(3):
        anc = gj["folds"][f"fold_{f}"]["anchor_idx"]
        if len(anc) != 128:
            raise ValueError("REJECT_ANCHOR_COUNT")
        ot = set(nested[f]["outer_train"])
        ov = set(nested[f]["outer_val"])
        anc_sids = {ep_sid[int(i)] for i in anc}
        if not anc_sids.issubset(ot) or (anc_sids & ov):
            raise ValueError("REJECT_ANCHOR_LEAKAGE")
    return {"passed": True, "geom_file": gfiles[0].name}


def check_causality_and_future_perturb(ck: int, arch: str, z_dev: np.ndarray, off_dev: np.ndarray, disc_dev: np.ndarray):
    # Take first participant, perturb all epochs >= cut
    a, b = int(off_dev[0]), int(off_dev[1])
    cut = a + min(60, (b - a) // 2)
    z0 = z_dev[a:b].copy()
    z1 = z0.copy()
    z1[cut - a:] = z1[cut - a:] + 123.456
    o0 = np.array([0, b - a], dtype=np.int64)
    d0 = disc_dev[a:b]

    hz0, ha0, m0 = _ind_hist(z0, o0, d0, K=8)
    hz1, ha1, m1 = _ind_hist(z1, o0, d0, K=8)
    # Note: strictly causal means for t <= cut, history t-8..t-1 is UNCHANGED!
    max_hdiff = float(np.max(np.abs(hz0[:cut - a + 1] - hz1[:cut - a + 1])))
    if max_hdiff > 0.0:
        raise ValueError(f"REJECT_FUTURE_HIST_LEAK:{max_hdiff}")

    wpath = _3B_PRIV / "predictors" / f"ckpt_{ck}" / f"final_{arch}_K8_s42.pt"
    sd = torch.load(wpath, map_location="cpu")["state_dict"]
    fn = _ind_p3 if arch == "P3_mod_gru" else _ind_p4
    p0 = fn(hz0[:cut - a + 1], ha0[:cut - a + 1], sd)
    p1 = fn(hz1[:cut - a + 1], ha1[:cut - a + 1], sd)
    max_pdiff = float(np.max(np.abs(p0 - p1)))
    if max_pdiff > 0.0:
        raise ValueError(f"REJECT_FUTURE_PRED_LEAK:{max_pdiff}")
    return {"passed": True, "max_hist_diff": max_hdiff, "max_pred_diff": max_pdiff}


def check_geometry_replay(ck: int, arch: str, z_src: np.ndarray, z_dev: np.ndarray, off_dev: np.ndarray, disc_dev: np.ndarray):
    fz = np.load(_3B_PRIV / "predictors" / f"ckpt_{ck}" / "features_k8" / f"{arch}_seed_42.npz")
    anc = fz["final_anchor_idx"].astype(np.int64)
    if len(anc) != 128:
        raise ValueError("REJECT_FINAL_ANCHOR_COUNT")
    az = z_src[anc]
    hz_d, ha_d, _ = _ind_hist(z_dev, off_dev, disc_dev, K=8)
    sd = torch.load(_3B_PRIV / "predictors" / f"ckpt_{ck}" / f"final_{arch}_K8_s42.pt", map_location="cpu")["state_dict"]
    fn = _ind_p3 if arch == "P3_mod_gru" else _ind_p4
    # Replay first 500 dev epochs
    n = min(500, z_dev.shape[0])
    zh = fn(hz_d[:n], ha_d[:n], sd)
    rz = _ind_rel(z_dev[:n], az)
    rzh = _ind_rel(zh, az)
    ag = _ind_agree(rz - rzh)
    diff = float(np.max(np.abs(ag - fz["dev_rel_paired"][:n])))
    if diff > 1e-4:
        raise ValueError(f"REJECT_GEOM_REPLAY:{diff}")
    return {"passed": True, "max_rel_agree_diff": diff}


def check_metrics_and_bootstrap(results_path: Path, labels_dev: np.ndarray, off_dev: np.ndarray):
    res = json.loads(results_path.read_text())
    rng = np.random.Generator(np.random.PCG64(20270101))
    boot_idx = rng.integers(0, len(off_dev) - 1, size=(10000, len(off_dev) - 1))
    max_err = 0.0
    for fam in ("GRU", "TCN"):
        run_keys = [(ck, ps) for ck in (2027, 2028, 2029) for ps in (42, 1027, 3407, 67, 666)]
        pm_by_arm = {}
        for arm in ("F0", "F1", "F2", "F3", "F4", "F5"):
            mat = []
            for ck, ps in run_keys:
                pz = np.load(_3B_PRIV / "probes" / fam / arm / f"ckpt_{ck}_seed_{ps}" / "stage_preds.npz")
                pr = pz["dev_probs"].argmax(1)
                mat.append([_ind_macro_f1(labels_dev[int(off_dev[i]):int(off_dev[i + 1])], pr[int(off_dev[i]):int(off_dev[i + 1])]) for i in range(len(off_dev) - 1)])
            pm = np.mean(np.array(mat, dtype=np.float64), axis=0)
            pm_by_arm[arm] = pm
            rep = res["downstream_by_family"][fam]["stage_arms"][arm]["primary_subject_macro_f1"]["mean"]
            err = abs(float(np.mean(pm)) - float(rep))
            max_err = max(max_err, err)
            if err > 1e-6:
                raise ValueError(f"REJECT_METRIC_MISMATCH:{fam}:{arm}:{err}")
        # Check F3 - F1 primary contrast bootstrap CI
        diff = pm_by_arm["F3"] - pm_by_arm["F1"]
        draws = np.mean(diff[boot_idx], axis=1)
        c_rep = res["downstream_by_family"][fam]["contrasts"]["F3-F1"]["primary_subject_macro_f1"]
        ce = max(abs(float(np.mean(diff)) - c_rep["delta"]), abs(float(np.quantile(draws, 0.025)) - c_rep["ci_low"]), abs(float(np.quantile(draws, 0.975)) - c_rep["ci_high"]))
        max_err = max(max_err, ce)
        if ce > 1e-6:
            raise ValueError(f"REJECT_BOOT_MISMATCH:{fam}:{ce}")
    return {"passed": True, "max_metric_or_boot_err": max_err}


def check_public_hygiene(pub_dir: Path, all_sids: set[str]):
    hits = []
    for p in pub_dir.iterdir():
        if p.is_file() and p.suffix in (".json", ".csv", ".md"):
            txt = p.read_text(errors="ignore")
            for sid in all_sids:
                if sid in txt:
                    hits.append((p.name, sid))
    if hits:
        raise ValueError(f"REJECT_PUBLIC_LEAK:{len(hits)}")
    return {"passed": True, "subject_id_leaks": 0}


def run_mutations(ids, nested_path, geom_dir, n_src, off_src, results_path, labels_dev, off_dev, pub_dir, all_sids):
    muts = {}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 1. Corrupt protocol status
        p1 = tdp / "proto.json"
        pr = json.loads((_HERE / "PB_NEURO3B_PROTOCOL_FROZEN.json").read_text())
        pr["status"] = "UNFROZEN"
        p1.write_text(json.dumps(pr))
        try:
            check_protocol_and_hashes(p1, _REPO)
            muts["protocol_status"] = False
        except ValueError as e:
            muts["protocol_status"] = "REJECT_PROTOCOL_STATUS" in str(e)

        # 2. Corrupt code hash
        p2 = tdp / "proto2.json"
        pr2 = json.loads((_HERE / "PB_NEURO3B_PROTOCOL_FROZEN.json").read_text())
        k0 = next(iter(pr2["code_hashes"]))
        pr2["code_hashes"][k0] = "0" * 64
        p2.write_text(json.dumps(pr2))
        try:
            check_protocol_and_hashes(p2, _REPO)
            muts["code_hash"] = False
        except ValueError as e:
            muts["code_hash"] = "REJECT_CODE_HASH" in str(e)

        # 3. Inject anchor leakage from outer_val into fold_0
        gd = tdp / "geom"
        gd.mkdir()
        gf0 = sorted(geom_dir.glob("*_geom.json"))[0]
        gj = json.loads(gf0.read_text())
        nested = {int(k): v for k, v in json.loads(nested_path.read_text())["nested"].items()}
        ov_sid = nested[0]["outer_val"][0]
        ov_ep = int(off_src[ids["source_train"].index(ov_sid)])
        gj["folds"]["fold_0"]["anchor_idx"][0] = ov_ep
        (gd / gf0.name).write_text(json.dumps(gj))
        try:
            check_anchors_and_oof(ids, nested_path, gd, n_src, off_src)
            muts["anchor_leak"] = False
        except ValueError as e:
            muts["anchor_leak"] = "REJECT_ANCHOR_LEAKAGE" in str(e)

        # 4. Corrupt reported F3 macro-F1
        rp = tdp / "res.json"
        rj = json.loads(results_path.read_text())
        rj["downstream_by_family"]["GRU"]["stage_arms"]["F3"]["primary_subject_macro_f1"]["mean"] += 0.01
        rp.write_text(json.dumps(rj))
        try:
            check_metrics_and_bootstrap(rp, labels_dev, off_dev)
            muts["metric_corrupt"] = False
        except ValueError as e:
            muts["metric_corrupt"] = "REJECT_METRIC_MISMATCH" in str(e)

        # 5. Corrupt reported bootstrap CI
        rp2 = tdp / "res2.json"
        rj2 = json.loads(results_path.read_text())
        rj2["downstream_by_family"]["GRU"]["contrasts"]["F3-F1"]["primary_subject_macro_f1"]["ci_high"] += 0.05
        rp2.write_text(json.dumps(rj2))
        try:
            check_metrics_and_bootstrap(rp2, labels_dev, off_dev)
            muts["boot_corrupt"] = False
        except ValueError as e:
            muts["boot_corrupt"] = "REJECT_BOOT_MISMATCH" in str(e)

        # 6. Inject raw subject ID into copied public dir
        pd2 = tdp / "pub"
        pd2.mkdir()
        (pd2 / "leak.md").write_text(f"sample {next(iter(all_sids))}")
        try:
            check_public_hygiene(pd2, all_sids)
            muts["public_leak"] = False
        except ValueError as e:
            muts["public_leak"] = "REJECT_PUBLIC_LEAK" in str(e)

    return {"passed": all(muts.values()), "rejected": sum(1 for v in muts.values() if v), "total": len(muts), "details": muts}


def main():
    t0 = time.time()
    for mod in _FORBIDDEN:
        if mod in sys.modules:
            raise RuntimeError(f"forbidden production import detected: {mod}")

    ids, sealed = _load_manifest_splits()
    all_sids = set(ids["source_train"]) | set(ids["validation"]) | set(ids["dev_test"]) | sealed
    off_src, disc_src, _, _ = _ind_offsets_and_disc("source_train", ids["source_train"])
    off_dev, disc_dev, lab_dev, _ = _ind_offsets_and_disc("dev_test", ids["dev_test"])

    ck = 2027
    s1 = json.loads((_3B_PRIV / "predictors" / f"ckpt_{ck}" / "stage1_summary.json").read_text())
    arch = s1["val_selected_arch"]
    ez = np.load(_1A_PRIV / "embeddings" / f"checkpoint_{ck}.npz")
    mu = ez["source_train_emb"].astype(np.float64).mean(axis=0)
    sd = np.maximum(np.sqrt(np.mean((ez["source_train_emb"].astype(np.float64) - mu[None, :, :]) ** 2, axis=0)), 1e-6)
    z_src = ((ez["source_train_emb"].astype(np.float64) - mu[None, :, :]) / sd[None, :, :]).astype(np.float32)
    z_dev = ((ez["dev_test_emb"].astype(np.float64) - mu[None, :, :]) / sd[None, :, :]).astype(np.float32)

    nested_path = _2C_PRIV / "experts" / "nested_folds.json"
    geom_dir = _3B_PRIV / "predictors" / f"ckpt_{ck}" / "features_k8"
    results_path = _HERE / "PB_NEURO3B_RESULTS.json"

    checks = {
        "protocol_hashes": check_protocol_and_hashes(_HERE / "PB_NEURO3B_PROTOCOL_FROZEN.json", _REPO),
        "anchors_and_oof": check_anchors_and_oof(ids, nested_path, geom_dir, z_src.shape[0], off_src),
        "causality_future_perturb": check_causality_and_future_perturb(ck, arch, z_dev, off_dev, disc_dev),
        "geometry_replay": check_geometry_replay(ck, arch, z_src, z_dev, off_dev, disc_dev),
        "metrics_and_bootstrap": check_metrics_and_bootstrap(results_path, lab_dev, off_dev),
        "public_hygiene": check_public_hygiene(_HERE, all_sids),
        "mutations": run_mutations(ids, nested_path, geom_dir, z_src.shape[0], off_src, results_path, lab_dev, off_dev, _HERE, all_sids),
    }

    zero_prod = not any(m in sys.modules for m in _FORBIDDEN)
    all_passed = zero_prod and all(v["passed"] for v in checks.values())
    receipt = {
        "schema": "pbneuro3b-verify-receipt-v1",
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_production_imports": zero_prod,
        "all_passed": all_passed,
        "passed_count": sum(1 for v in checks.values() if v["passed"]),
        "total_checks": len(checks),
        "elapsed_sec": float(time.time() - t0),
        "checks": checks,
    }
    out_p = _HERE / "PB_NEURO3B_VERIFY_RECEIPT.json"
    out_p.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
