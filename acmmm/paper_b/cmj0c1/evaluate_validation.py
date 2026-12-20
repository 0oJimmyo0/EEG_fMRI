#!/usr/bin/env python3
"""CMJ-0C1 validation-only candidate evaluation (20 validation subjects, no dev/sealed access, no labels loaded)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_CMJ0B = _HERE.parent / "cmj0b"
if str(_CMJ0B) not in sys.path:
    sys.path.insert(0, str(_CMJ0B))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import normalization as N  # noqa: E402
from cmj0b_access import DEFAULT_CACHE_ROOT, DEFAULT_PRIVATE_ROOT, load_guard, signals_path  # noqa: E402
from model import CMJ0BModel  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root() -> Path:
    return _HERE.parents[2]


def verify_protocol_code_hashes(proto: dict):
    root = repo_root()
    bad = []
    for rel, expected in proto.get("code_hashes", {}).items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != expected:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"frozen code hash mismatch: {bad}")


def validate_protocol(proto: dict):
    if proto.get("status") != "FROZEN_BEFORE_VALIDATION_SCORING":
        raise RuntimeError("protocol not frozen before validation scoring")
    if proto.get("schema") != "cmj0c1-protocol-frozen-v1":
        raise RuntimeError("unexpected protocol schema")
    if proto.get("candidate_ids") != N.CANDIDATE_IDS:
        raise RuntimeError("candidate ids differ from frozen protocol")
    if proto.get("main_streams") != N.MAIN_STREAMS:
        raise RuntimeError("main streams differ from frozen protocol")
    if proto.get("seeds") != N.SEEDS:
        raise RuntimeError("seed order differs from frozen protocol")
    if proto.get("block_size") != N.BLOCK_SIZE:
        raise RuntimeError("block size differs from frozen protocol")
    if proto.get("secondary_block_sizes") != N.SECONDARY_BLOCK_SIZES:
        raise RuntimeError("secondary block sizes differ")
    if proto.get("secondary_candidate_ids") != N.SECONDARY_CANDIDATE_IDS:
        raise RuntimeError("secondary candidates differ")
    if proto.get("secondary_streams") != N.SECONDARY_STREAMS:
        raise RuntimeError("secondary streams differ")
    verify_protocol_code_hashes(proto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(_HERE / "CMJ_0C1_PROTOCOL_FROZEN.json"))
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_PRIVATE_ROOT / "checkpoints"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--partial-every-subjects", type=int, default=4)
    args = ap.parse_args()
    t_start = time.time()
    protocol_path = Path(args.protocol)
    proto = json.loads(protocol_path.read_text())
    validate_protocol(proto)
    protocol_sha = sha256_file(protocol_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CMJ-0C1 validation evaluation expects GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache_root = Path(args.cache_root)
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Checkpoint provenance against frozen protocol hashes.
    state_dicts = {}
    ckpt_info = {}
    for seed in N.SEEDS:
        expected = proto["checkpoint_hashes"][str(seed)]
        p = ckpt_dir / f"source_seed{seed}.pt"
        if not p.is_file():
            raise FileNotFoundError(p)
        actual = sha256_file(p)
        if actual != expected["sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch seed {seed}: {actual} != {expected['sha256']}")
        if int(expected.get("steps", 1)) != N.TENT_STEPS:
            raise RuntimeError("frozen steps must be 1")
        ckpt_info[str(seed)] = {"sha256": actual, "bytes": int(p.stat().st_size),
                                "selected_lr": float(expected["selected_lr"]), "steps": int(expected["steps"])}
        ck = torch.load(p, map_location="cpu", weights_only=False)
        state_dicts[seed] = ck["state_dict"]
    guard = load_guard()
    val_sids = sorted(guard.partitions["validation"]["subject_ids"])
    if len(val_sids) != int(proto["data"]["validation_subject_count"]):
        raise RuntimeError(f"validation subject count mismatch: {len(val_sids)}")
    for sid in val_sids:
        if guard.partition_of(sid) != "validation":
            raise RuntimeError(f"non-validation subject in validation list: {sid}")
    # Verify cache signal lengths only; labels are NOT loaded by this evaluator.
    n_epochs = 0
    offsets = [0]
    lengths = []
    for sid in val_sids:
        with h5py.File(signals_path(cache_root, "validation", sid), "r") as f:
            n = int(f["signals"].shape[0])
        lengths.append(n)
        n_epochs += n
        offsets.append(n_epochs)
    if n_epochs != int(proto["data"]["validation_total_epochs"]):
        raise RuntimeError(f"validation epoch count mismatch: {n_epochs}")
    offsets = np.asarray(offsets, dtype=np.int64)
    n_sub = len(val_sids)
    cand_ids = list(proto["candidate_ids"])
    streams = list(proto["main_streams"])
    seeds = [int(x) for x in proto["seeds"]]
    sec_bs = [int(x) for x in proto["secondary_block_sizes"]]
    sec_cands = list(proto["secondary_candidate_ids"])
    sec_streams = list(proto["secondary_streams"])
    base_model = CMJ0BModel()
    layer_names = N.bn1d_layer_names(base_model)
    n_layers = len(layer_names)
    if n_layers != 40:
        raise RuntimeError("expected 40 BN1d layers")
    probs_main = np.zeros((len(cand_ids), len(streams), len(seeds), n_epochs, 5), dtype=np.float32)
    probs_secondary = np.zeros((len(sec_bs), len(sec_cands), len(sec_streams), len(seeds), n_epochs, 5), dtype=np.float32)
    disp_main = np.zeros((len(cand_ids), len(streams), len(seeds), n_sub), dtype=np.float64)
    loss_main = np.full((len(cand_ids), len(streams), len(seeds), n_sub), np.nan, dtype=np.float64)
    layer_std_mu_shift = np.zeros((len(cand_ids), len(streams), len(seeds), n_sub, n_layers), dtype=np.float32)
    layer_var_ratio = np.ones((len(cand_ids), len(streams), len(seeds), n_sub, n_layers), dtype=np.float32)
    timing_subjects = []
    partial_path = out_dir / "validation_predictions_v1.partial.npz"

    def save_arrays(path: Path):
        np.savez(path, probs_main=probs_main, probs_secondary=probs_secondary)

    for si, sid in enumerate(val_sids):
        t_sub = time.time()
        sp = signals_path(cache_root, "validation", sid)
        with h5py.File(sp, "r") as f:
            x_cpu = torch.from_numpy(f["signals"][:].astype(np.float32, copy=False))
        n = int(x_cpu.shape[0])
        a, b = int(offsets[si]), int(offsets[si + 1])
        if n != b - a:
            raise RuntimeError("subject epoch offset mismatch")
        x_gpu = x_cpu.to(device)
        blocks_sh = N.make_blocks(N.shuffle_permutation(sid, n), N.BLOCK_SIZE)
        blocks_ch = N.make_blocks(N.chronological_indices(n), N.BLOCK_SIZE)
        sigs = {"clean_shuffled": x_gpu, "clean_chronological": x_gpu}
        for corr in N.CORRUPTION_STREAMS:
            sigs[corr] = N.apply_corruption(x_gpu, sid, corr, device)
        # Main grid: all candidates x 4 streams x 3 seeds, block size 16.
        for st_idx, stream in enumerate(streams):
            sig = sigs[stream]
            blocks = blocks_sh if stream == "clean_shuffled" else blocks_ch
            for sd_idx, seed in enumerate(seeds):
                st = state_dicts[seed]
                lr = float(proto["checkpoint_hashes"][str(seed)]["selected_lr"])
                for c_idx, cid in enumerate(cand_ids):
                    cand = N.CANDIDATE_BY_ID[cid]
                    collector = N.LayerwiseBNDiagnostics(n_layers) if cand["bn_stats"] != "source" else None
                    logits, disp, losses, col_final = N.evaluate_subject_stream(
                        sig, blocks, cid, st, lr, device, collector=collector)
                    probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy().astype(np.float32)
                    if probs.shape != (n, 5) or not np.isfinite(probs).all():
                        raise RuntimeError(f"non-finite/invalid probs subject={sid} stream={stream} seed={seed} cand={cid}")
                    probs_main[c_idx, st_idx, sd_idx, a:b, :] = probs
                    disp_main[c_idx, st_idx, sd_idx, si] = float(disp)
                    if losses:
                        loss_main[c_idx, st_idx, sd_idx, si] = float(np.mean(losses))
                    if collector is not None:
                        if col_final is None or col_final["count"] != len(blocks):
                            raise RuntimeError("layerwise diagnostic count mismatch")
                        layer_std_mu_shift[c_idx, st_idx, sd_idx, si, :] = col_final["std_abs_mu_shift"]
                        layer_var_ratio[c_idx, st_idx, sd_idx, si, :] = col_final["var_ratio"]
                    del logits, probs
        # Secondary diagnostic: C0/C1/C3 at block sizes 4 and 64 under clean regimes.
        for bs_idx, bs in enumerate(sec_bs):
            for reg_idx, reg in enumerate(sec_streams):
                perm = N.shuffle_permutation(sid, n) if reg == "clean_shuffled" else N.chronological_indices(n)
                blocks_sec = N.make_blocks(perm, bs)
                for sd_idx, seed in enumerate(seeds):
                    st = state_dicts[seed]
                    lr = float(proto["checkpoint_hashes"][str(seed)]["selected_lr"])
                    for c_idx, cid in enumerate(sec_cands):
                        logits, _, _, _ = N.evaluate_subject_stream(
                            x_gpu, blocks_sec, cid, st, lr, device, collector=None)
                        probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy().astype(np.float32)
                        if probs.shape != (n, 5) or not np.isfinite(probs).all():
                            raise RuntimeError(f"non-finite secondary probs subject={sid} bs={bs} reg={reg} seed={seed} cand={cid}")
                        probs_secondary[bs_idx, c_idx, reg_idx, sd_idx, a:b, :] = probs
                        del logits, probs
        del x_gpu, x_cpu, sigs
        timing_subjects.append({"subject_index": si, "epochs": n, "elapsed_seconds": float(time.time() - t_sub)})
        print(f"[{si+1}/{n_sub}] subject_index={si} n={n} elapsed={time.time()-t_start:.1f}s", flush=True)
        if (si + 1) % max(1, int(args.partial_every_subjects)) == 0 and (si + 1) < n_sub:
            save_arrays(partial_path)
    # Save final predictions and auxiliary statistics.
    pred_path = out_dir / "validation_predictions_v1.npz"
    aux_path = out_dir / "validation_aux_v1.npz"
    np.savez(pred_path, probs_main=probs_main, probs_secondary=probs_secondary)
    np.savez(aux_path, bn_displacement_main=disp_main, mean_update_loss_main=loss_main,
             layerwise_std_mu_shift_main=layer_std_mu_shift, layerwise_var_ratio_main=layer_var_ratio)
    if partial_path.exists():
        partial_path.unlink()
    elapsed = float(time.time() - t_start)
    metadata = {
        "schema": "cmj0c1-validation-metadata-v1",
        "status": "EVAL_COMPLETE_ANALYSIS_PENDING",
        "protocol_sha256": protocol_sha,
        "candidates": [N.CANDIDATE_BY_ID[c] for c in cand_ids],
        "candidate_ids": cand_ids,
        "streams": streams,
        "seeds": seeds,
        "block_size": N.BLOCK_SIZE,
        "selected_lrs": {str(s): float(proto["checkpoint_hashes"][str(s)]["selected_lr"]) for s in seeds},
        "steps": N.TENT_STEPS,
        "secondary_block_sizes": sec_bs,
        "secondary_candidate_ids": sec_cands,
        "secondary_streams": sec_streams,
        "subject_ids": val_sids,
        "offsets": offsets.tolist(),
        "total_epochs": int(n_epochs),
        "epochs_per_subject": [int(x) for x in lengths],
        "layer_names": layer_names,
        "n_layers": n_layers,
        "checkpoints": ckpt_info,
        "validation_split_only": True,
        "labels_loaded_during_evaluation": False,
        "dev_test_or_sealed_accessed": False,
        "device": torch.cuda.get_device_name(0),
        "gpu_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "elapsed_seconds": elapsed,
        "timing_by_subject": timing_subjects,
        "deterministic_algorithms": True,
        "tf32_disabled": True,
        "note": "Predictions only; labels are read by the separate post-prediction analyzer. Source buffers are preserved for every candidate; no running-stat accumulation.",
    }
    (out_dir / "validation_metadata_v1.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"status": "EVAL_COMPLETE_ANALYSIS_PENDING", "elapsed_seconds": elapsed,
                      "total_epochs": int(n_epochs), "subjects": n_sub,
                      "probs_main_shape": list(probs_main.shape),
                      "probs_secondary_shape": list(probs_secondary.shape),
                      "protocol_sha256": protocol_sha}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
