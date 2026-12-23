#!/usr/bin/env python3
"""ICME-R13A Task 3: Outcome-blind EEG-only feature extraction & parity checks.

Reuses verified P6-A1 / P6-C / R10 adapters verbatim on R11G verified EEG caches.
NEVER opens any fMRI target file (difumo64_targets_*).
Extracts on each participant's locked primary support window:
  - ds003768: 22 participants x 90 frames (B270 primary; B180 = exact slice [15:75])
  - ds002725: 11 participants x 120 frames (B360 primary; B180 = exact slice [30:90])
Jobs:
  --job conventional : C1 (380-d), C2 (1140-d) on CPU + repeat exactness
  --job f1f2         : F1 CBraMod (800-d), F2 LaBraM (800-d) on A6000 + batch-1 parity
  --job r1           : R1 random CBraMod x 5 historical seeds on A6000
  --job r2           : R2 random LaBraM x 5 historical seeds on A6000
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
for _d in (
    str(HERE),
    str(WT / "pilot/transfer/p6/p6a1"),
    str(WT / "pilot/transfer/p6/p6b1"),
    str(WT / "pilot/transfer/p6/p6c"),
    str(WT / "pilot/transfer/icme_r10"),
):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import r10_common as r10c  # noqa: E402
from p6a1_common import CHANNELS_19  # noqa: E402
from p6a1_data import centered_windows, highpass_release_full_record  # noqa: E402
from p6a1_conventional import extract_c1, extract_c2  # noqa: E402
from r13a_common import (  # noqa: E402
    HISTORY_SAMPLES, PRIV, RANDOM_SEEDS, REP_DIMS,
    load_eeg_only_ds002725, load_eeg_only_ds003768, sha256_file, utc, write_json,
)


def _load_all_waves(dataset: str, roles: dict) -> list[dict[str, Any]]:
    ds_r = roles[dataset]
    prim_b = ds_r["primary_budget"]
    sens_b = ds_r["sensitivity_budget"]
    dev_set = set(ds_r["dev_only_ids"])
    pids = sorted(ds_r["train_core_ids"] + ds_r["untouched_eval_ids"])
    loader = load_eeg_only_ds003768 if dataset == "ds003768" else load_eeg_only_ds002725
    tr_expected = 420 if dataset == "ds003768" else 400
    items = []
    for pid in pids:
        alias = ds_r["alias_by_pid"][pid]
        d = loader(alias, pid in dev_set)
        sup_p = np.asarray(ds_r[f"support_indices_{prim_b}"][pid], dtype=np.int64)
        sup_s = np.asarray(ds_r[f"support_indices_{sens_b}"][pid], dtype=np.int64)
        ends_p = np.asarray(d["triggers200"][sup_p], dtype=np.int64)
        if not np.all(np.diff(ends_p) == tr_expected):
            raise RuntimeError(f"trigger spacing mismatch for {alias}")
        if int(ends_p.min()) < HISTORY_SAMPLES or int(ends_p.max()) + 1 > d["eeg"].shape[1]:
            raise RuntimeError(f"history bounds violated for {alias}")
        # Verify exact contiguous offset of nested sensitivity window inside primary
        off_s = int(np.where(sup_p == sup_s[0])[0][0])
        assert np.array_equal(sup_p[off_s: off_s + len(sup_s)], sup_s), "B180 not contiguous slice of primary"
        filtered = highpass_release_full_record(d["eeg"])
        waves = centered_windows(filtered, ends_p)
        if waves.shape != (len(sup_p), 19, HISTORY_SAMPLES) or not np.isfinite(waves).all():
            raise RuntimeError(f"wave contract failed for {alias}")
        items.append({
            "alias": alias, "dataset": dataset, "waves": waves.astype(np.float32, copy=False),
            "sup_primary": sup_p, "sup_sens": sup_s, "sens_slice_start": off_s, "sens_slice_len": len(sup_s),
            "ends_primary": ends_p, "role_tag": "train_core" if pid in set(ds_r["train_core_ids"]) else "untouched_eval",
        })
    return items


def _save_feature(dataset: str, item: dict, rep: str, arr: np.ndarray, extra: dict) -> dict:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    exp_d = REP_DIMS[rep]
    exp_n = item["waves"].shape[0]
    if arr.shape != (exp_n, exp_d) or not np.isfinite(arr).all():
        raise RuntimeError(f"invalid feature {dataset}/{item['alias']}/{rep}: {arr.shape}")
    out_dir = PRIV / "features" / dataset / item["alias"]
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    p = out_dir / f"{rep}.npz"
    tmp = out_dir / f".{rep}.tmp.npz"
    with tmp.open("wb") as fh:
        np.savez(
            fh, features=arr,
            support_indices_primary=item["sup_primary"],
            support_indices_b180=item["sup_sens"],
            b180_slice_start=np.array([item["sens_slice_start"]], dtype=np.int64),
            b180_slice_len=np.array([item["sens_slice_len"]], dtype=np.int64),
            support_ends_primary=item["ends_primary"],
        )
    os.chmod(tmp, 0o600)
    sha = sha256_file(tmp)
    sz = int(tmp.stat().st_size)
    os.replace(tmp, p)
    return {
        "dataset": dataset, "alias": item["alias"], "rep": rep,
        "shape": [int(exp_n), int(exp_d)], "bytes": sz, "sha256": sha,
        "b180_slice": [item["sens_slice_start"], item["sens_slice_start"] + item["sens_slice_len"]],
        **extra,
    }


def _require_a6000():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    name = torch.cuda.get_device_name(0)
    if "A6000" not in name:
        raise RuntimeError(f"Expected A6000, got {name}")
    return torch, torch.device("cuda"), name


def _rep_stats(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"max_abs_diff": float(diff.max()), "allclose_1e4_1e3": bool(np.allclose(a, b, atol=1e-4, rtol=1e-3))}


def run_conventional(datasets: list[str], roles: dict) -> dict:
    t0 = time.monotonic()
    recs = []
    for ds in datasets:
        items = _load_all_waves(ds, roles)
        for it in items:
            c1 = extract_c1(it["waves"], n_channels=19)
            c2 = extract_c2(it["waves"], n_channels=19)
            c1b = extract_c1(it["waves"], n_channels=19)
            c2b = extract_c2(it["waves"], n_channels=19)
            if not (np.array_equal(c1, c1b) and np.array_equal(c2, c2b)):
                raise RuntimeError(f"conventional repeat mismatch {ds}/{it['alias']}")
            # Batch-1 parity check on first participant per dataset (first 2 frames)
            extra_p = {"repeat_max_abs_diff": 0.0}
            if it is items[0]:
                c1_1 = np.concatenate([extract_c1(it["waves"][i:i+1], n_channels=19) for i in range(2)], axis=0)
                c2_1 = np.concatenate([extract_c2(it["waves"][i:i+1], n_channels=19) for i in range(2)], axis=0)
                extra_p["batch1_parity_max_abs"] = float(max(np.max(np.abs(c1[:2] - c1_1)), np.max(np.abs(c2[:2] - c2_1))))
            recs.append(_save_feature(ds, it, "C1", c1, extra_p))
            recs.append(_save_feature(ds, it, "C2", c2, extra_p))
    return {
        "job": "conventional", "status": "PASS", "features_written": len(recs),
        "wall_seconds": round(time.monotonic() - t0, 2), "gpu_seconds": 0.0,
        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "records": recs,
    }


def run_f1f2(datasets: list[str], roles: dict) -> dict:
    torch, device, gpu_name = _require_a6000()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    import p6a1_cbramod as cb_ad
    import p6a1_labram as lb_ad
    paths = r10c.asset_paths()
    all_items = {ds: _load_all_waves(ds, roles) for ds in datasets}
    recs = []
    parity = {}

    # F1 CBraMod
    cb_model, cb_info = cb_ad.load_cbramod(paths["CBRA_MOD_SOURCE"], paths["CBRA_MOD_CHECKPOINT"], device)
    assert cb_info["loaded_state_sha256"] == r10c.MODEL_ASSETS["F1"]["loaded_state_sha256"]
    cb_fp = cb_ad.state_fingerprint(cb_model)
    for ds in datasets:
        for idx, it in enumerate(all_items[ds]):
            out = cb_ad.encode_pooled(it["waves"], cb_model, device, batch_size=16, autocast_cuda_fp16=True)["ordered4"]
            extra = {"model_loaded_state_sha256": cb_fp}
            if idx == 0:
                out_r = cb_ad.encode_pooled(it["waves"], cb_model, device, batch_size=16, autocast_cuda_fp16=True)["ordered4"]
                b1 = np.concatenate([
                    cb_ad.encode_pooled(it["waves"][i:i+1], cb_model, device, batch_size=1, autocast_cuda_fp16=True)["ordered4"]
                    for i in range(4)
                ], axis=0)
                st_r = _rep_stats(out, out_r)
                st_b1 = _rep_stats(out[:4], b1)
                parity[f"F1_{ds}"] = {"repeat": st_r, "batch1_vs_batch16": st_b1}
                extra["parity"] = parity[f"F1_{ds}"]
                assert st_r["allclose_1e4_1e3"], f"F1 repeat fail {ds}: {st_r}"
            recs.append(_save_feature(ds, it, "F1", out, extra))
    assert cb_ad.state_fingerprint(cb_model) == cb_fp
    del cb_model; gc.collect(); torch.cuda.empty_cache()

    # F2 LaBraM
    lb_model, lb_info, vocab = lb_ad.load_labram(paths["LABRAM_SOURCE"], paths["LABRAM_CHECKPOINT"], device)
    assert lb_info["loaded_state_sha256"] == r10c.MODEL_ASSETS["F2"]["loaded_state_sha256"]
    assert lb_info["f02_fingerprint_matches_historical_audit"]
    lb_fp = lb_ad.state_fingerprint(lb_model)
    for ds in datasets:
        for idx, it in enumerate(all_items[ds]):
            out = lb_ad.encode_pooled(it["waves"], lb_model, vocab, list(CHANNELS_19), device, batch_size=8, autocast_cuda_fp16=True)["ordered4"]
            extra = {"model_loaded_state_sha256": lb_fp}
            if idx == 0:
                out_r = lb_ad.encode_pooled(it["waves"], lb_model, vocab, list(CHANNELS_19), device, batch_size=8, autocast_cuda_fp16=True)["ordered4"]
                b1 = np.concatenate([
                    lb_ad.encode_pooled(it["waves"][i:i+1], lb_model, vocab, list(CHANNELS_19), device, batch_size=1, autocast_cuda_fp16=True)["ordered4"]
                    for i in range(4)
                ], axis=0)
                st_r = _rep_stats(out, out_r)
                st_b1 = _rep_stats(out[:4], b1)
                parity[f"F2_{ds}"] = {"repeat": st_r, "batch1_vs_batch8": st_b1}
                extra["parity"] = parity[f"F2_{ds}"]
                assert st_r["allclose_1e4_1e3"], f"F2 repeat fail {ds}: {st_r}"
            recs.append(_save_feature(ds, it, "F2", out, extra))
    assert lb_ad.state_fingerprint(lb_model) == lb_fp
    del lb_model; gc.collect(); torch.cuda.empty_cache()

    wall = round(time.monotonic() - t0, 2)
    return {
        "job": "f1f2", "status": "PASS", "features_written": len(recs),
        "gpu_name": gpu_name, "torch_version": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
        "wall_seconds": wall, "gpu_seconds": wall,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "parity": parity, "records": recs,
    }


def run_random(datasets: list[str], roles: dict, arch: str) -> dict:
    torch, device, gpu_name = _require_a6000()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    from p6c_random import build_random_encoder, encode_random_pooled
    import p6a1_labram as lb_ad
    paths = r10c.asset_paths()
    src_root = paths["CBRA_MOD_SOURCE"] if arch == "F1" else paths["LABRAM_SOURCE"]
    vocab = lb_ad.source_channel_vocabulary(Path(src_root) / "utils.py") if arch == "F2" else None
    rkey = "R1" if arch == "F1" else "R2"
    spec = r10c.MODEL_ASSETS[rkey]
    all_items = {ds: _load_all_waves(ds, roles) for ds in datasets}
    recs = []
    enc_receipts = {}
    for seed in RANDOM_SEEDS:
        model, info = build_random_encoder(arch, int(seed), Path(src_root), device=device)
        assert info["state_fingerprint_sha256"] == spec["state_fingerprints_sha256"][str(seed)]
        assert info["key_layout_sha256"] == spec["key_layout_sha256"]
        assert info["checkpoint_loaded"] is False and info["pretrained_state_loaded"] is False
        assert info["tokenizer_quantizer_instantiated"] is False
        rep = f"{rkey}_seed{seed}"
        bs = 16 if arch == "F1" else 8
        for ds in datasets:
            for idx, it in enumerate(all_items[ds]):
                out = encode_random_pooled(arch, model, it["waves"], device, vocab=vocab, batch_size=bs, autocast_cuda_fp16=True)["ordered4"]
                extra = {"seed": int(seed), "model_state_fingerprint_sha256": info["state_fingerprint_sha256"]}
                if idx == 0:
                    out_r = encode_random_pooled(arch, model, it["waves"], device, vocab=vocab, batch_size=bs, autocast_cuda_fp16=True)["ordered4"]
                    st = _rep_stats(out, out_r)
                    assert st["allclose_1e4_1e3"], f"{rep} repeat fail {ds}: {st}"
                    extra["repeat"] = st
                recs.append(_save_feature(ds, it, rep, out, extra))
        enc_receipts[rep] = {"seed": int(seed), "state_fingerprint_sha256": info["state_fingerprint_sha256"],
                             "key_layout_sha256": info["key_layout_sha256"], "checkpoint_loaded": False}
        del model; gc.collect(); torch.cuda.empty_cache()

    wall = round(time.monotonic() - t0, 2)
    return {
        "job": f"random_{rkey.lower()}", "status": "PASS", "features_written": len(recs),
        "gpu_name": gpu_name, "torch_version": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
        "wall_seconds": wall, "gpu_seconds": wall,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "encoders": enc_receipts, "records": recs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["conventional", "f1f2", "r1", "r2"])
    args = ap.parse_args()
    roles = json.loads((PRIV / "manifests/r13a_roles_private.json").read_text())
    datasets = ["ds003768", "ds002725"]
    if args.job == "conventional":
        res = run_conventional(datasets, roles)
    elif args.job == "f1f2":
        res = run_f1f2(datasets, roles)
    elif args.job == "r1":
        res = run_random(datasets, roles, "F1")
    else:
        res = run_random(datasets, roles, "F2")
    res.update({"schema": "icme-r13a-feature-extraction-receipt-v1", "created_utc": utc(), "zero_target_access": True})
    write_json(PRIV / "receipts" / f"extraction_{args.job}_private.json", res, private=True)
    pub = {k: v for k, v in res.items() if k != "records"}
    write_json(HERE / f"R13A_TASK3_EXTRACT_{args.job.upper()}_SUMMARY.json", pub)
    print(json.dumps(pub, indent=2))


if __name__ == "__main__":
    main()
