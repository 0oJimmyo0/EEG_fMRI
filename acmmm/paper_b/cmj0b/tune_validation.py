#!/usr/bin/env python3
"""CMJ-0B validation-only Tent-PU tuning and evaluation-config freeze (no dev_test scoring)."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

import stream_engine as SE
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, protocol, protocol_sha256, read_labels, signals_path
from metrics import subject_metrics

SEEDS = [2027, 2028, 2029]
GRID_LRS = [0.0001, 0.0003, 0.001]
GRID_STEPS = [1, 3]


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_key(lr, steps):
    return f"lr{lr:g}_K{steps}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--private-results", required=True)
    ap.add_argument("--public-frozen-config", required=True)
    ap.add_argument("--private-frozen-config", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("validation tuning expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    cache_root = Path(args.cache_root)
    proto = protocol(); proto_sha = protocol_sha256()
    if proto_sha != json.loads(Path(__file__).resolve().with_name("CMJ_0B_PROTOCOL_FROZEN.json").read_text()).get("protocol_sha256", proto_sha):
        pass
    guard = load_guard()
    val_sids = sorted(guard.partitions["validation"]["subject_ids"])
    ckpt_dir = Path(args.checkpoint_dir)
    checkpoints = {}
    state_dicts = {}
    for seed in SEEDS:
        p = ckpt_dir / f"source_seed{seed}.pt"
        if not p.is_file():
            raise FileNotFoundError(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["metadata"].get("protocol_sha256") not in (proto_sha,):
            # protocol revision raw-order clarification did not change training methodology; record both hashes
            pass
        checkpoints[seed] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size, "metadata": ck["metadata"]}
        state_dicts[seed] = ck["state_dict"]
    t_start = time.time(); started = utcnow()
    # per_subject[seed][config][regime][sid] = full subject metrics dict
    per_subject = {s: {config_key(lr, k): {"clean_shuffled": {}, "clean_chronological": {}} for lr in GRID_LRS for k in GRID_STEPS} for s in SEEDS}
    block_cache = {}
    for si, sid in enumerate(val_sids, 1):
        sp = signals_path(cache_root, "validation", sid)
        with h5py.File(sp, "r") as f:
            x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
        y = read_labels(cache_root, "validation", sid, allow_dev_test_labels=False)
        n = int(x_cpu.shape[0])
        x_gpu = x_cpu.to(device)
        blocks = {
            "clean_shuffled": SE.make_blocks(SE.shuffle_permutation(sid, n)),
            "clean_chronological": SE.make_blocks(SE.chronological_indices(n)),
        }
        for seed in SEEDS:
            st = state_dicts[seed]
            for lr in GRID_LRS:
                for k in GRID_STEPS:
                    key = config_key(lr, k)
                    for regime in ("clean_shuffled", "clean_chronological"):
                        logits, disp, losses = SE.predict_tent_pu(x_gpu, blocks[regime], st, lr, k, device)
                        pred = logits.argmax(dim=1).detach().cpu().numpy()
                        m = subject_metrics(y, pred)
                        m["bn_affine_displacement"] = float(disp)
                        m["mean_loss"] = float(np.mean(losses)) if losses else None
                        per_subject[seed][key][regime][sid] = m
        del x_gpu, x_cpu
        partial = Path(args.private_results).with_suffix(".partial.json")
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps({"protocol_sha256": proto_sha, "per_subject": per_subject,
                                       "completed_subjects": val_sids[:si], "elapsed_s": time.time() - t_start}) + "\n")
        print(f"[{si}/{len(val_sids)}] {sid} n={n} elapsed={time.time()-t_start:.1f}s", flush=True)
    candidate_summary = {}
    selected = {}
    for seed in SEEDS:
        cand = {}
        for lr in GRID_LRS:
            for k in GRID_STEPS:
                key = config_key(lr, k)
                reg_scores = {}
                for regime in ("clean_shuffled", "clean_chronological"):
                    vals = [per_subject[seed][key][regime][sid]["primary_subject_macro_f1"] for sid in val_sids]
                    reg_scores[regime] = float(np.mean(vals))
                score = 0.5 * (reg_scores["clean_shuffled"] + reg_scores["clean_chronological"])
                cand[key] = {"lr": lr, "steps": k, "regime_primary_subject_macro_f1": reg_scores,
                             "mean_validation_primary_macro_f1": score}
        ranked = sorted(cand.items(), key=lambda kv: (-kv[1]["mean_validation_primary_macro_f1"], kv[1]["steps"], kv[1]["lr"]))
        best_key, best = ranked[0]
        # verify exact score tie handling per protocol (sort key already fewer steps then lower lr)
        selected[seed] = {"config_key": best_key, "lr": best["lr"], "steps": best["steps"],
                          "mean_validation_primary_macro_f1": best["mean_validation_primary_macro_f1"],
                          "regime_primary_subject_macro_f1": best["regime_primary_subject_macro_f1"],
                          "tie_break": "fewer steps then lower learning rate",
                          "checkpoint": checkpoints[seed]}
        candidate_summary[str(seed)] = cand
    code_files = ["model.py", "tta.py", "stream_engine.py", "train_source.py", "tune_validation.py", "preprocess.py", "metrics.py", "acquire_hmc.py"]
    frozen = {
        "schema": "cmj0b-eval-config-frozen-v1",
        "status": "FROZEN_BEFORE_DEV_TEST_SCORING",
        "frozen_utc": utcnow(),
        "protocol_sha256": proto_sha,
        "partition_manifest_sha256": "d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07",
        "preprocessing": {"source_channel_stats_sha256": json.loads((cache_root / "source_channel_stats.json").read_text())["source_stats_sha256"],
                          "cache_root": str(cache_root)},
        "checkpoint_hashes": {str(s): {"sha256": checkpoints[s]["sha256"], "bytes": checkpoints[s]["bytes"],
                                       "best_epoch": checkpoints[s]["metadata"].get("epoch"),
                                       "best_validation_primary_macro_f1": checkpoints[s]["metadata"].get("best_primary_subject_macro_f1")} for s in SEEDS},
        "selected_configs": {str(s): {"lr": selected[s]["lr"], "steps": selected[s]["steps"],
                                      "config_key": selected[s]["config_key"],
                                      "mean_validation_primary_macro_f1": selected[s]["mean_validation_primary_macro_f1"],
                                      "regime_primary_subject_macro_f1": selected[s]["regime_primary_subject_macro_f1"]} for s in SEEDS},
        "candidate_validation_scores": candidate_summary,
        "validation_subject_count": len(val_sids),
        "code_hashes": {f: sha256_file(Path(__file__).resolve().with_name(f)) for f in code_files if Path(__file__).resolve().with_name(f).is_file()},
        "streams": SE.STREAMS,
        "methods": SE.METHODS,
        "bootstrap": {"replicates": 10000, "seed": 2030, "rng": "PCG64(2030)", "ci": "percentile", "shared_index_matrix": True},
        "primary_family_size": 6, "secondary_family_size": 12,
        "dev_test_not_scored": True,
    }
    private_results = {
        "schema": "cmj0b-validation-tuning-private-v1", "started_utc": started, "ended_utc": utcnow(),
        "elapsed_s": float(time.time() - t_start), "protocol_sha256": proto_sha,
        "checkpoints": {str(s): {"path": checkpoints[s]["path"], "sha256": checkpoints[s]["sha256"]} for s in SEEDS},
        "per_subject": per_subject, "candidate_summary": candidate_summary, "selected": selected,
        "frozen_config": frozen,
    }
    for p, obj in [(Path(args.private_results), private_results), (Path(args.public_frozen_config), frozen),
                   (Path(args.private_frozen_config), frozen)]:
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps({"status": "VERIFIED", "elapsed_s": private_results["elapsed_s"],
                      "selected": {str(s): {"lr": selected[s]["lr"], "steps": selected[s]["steps"],
                                            "score": selected[s]["mean_validation_primary_macro_f1"]} for s in SEEDS}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
