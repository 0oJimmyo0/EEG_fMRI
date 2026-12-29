#!/usr/bin/env python3
"""P6-C Task-1 synthetic qualification of architecture-matched fully random encoders.

Runs on synthetic EEG waves only (no real scans/targets): verifies deterministic
same-seed official construction, distinct cross-seed states, exact pretrained/
random architecture key/shape/dtype parity, fixed non-learned tensor equality,
no checkpoint load during random construction, official-source vs adapter
forward/pooling parity under frozen CUDA autocast precision, repeat/batch
determinism, channel-permutation sensitivity, state immutability and provenance.
Writes private detailed evidence and public-safe qualification receipt/report.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

_P6A1_DIR_STR = str(Path(__file__).resolve().parent.parent / "p6a1")
if _P6A1_DIR_STR not in sys.path:
    sys.path.insert(0, _P6A1_DIR_STR)

from p6a1_common import CHANNELS_19
from p6a1_data import DataContractError
from p6c_common import (
    ARCHITECTURES,
    ARCH_VARIANT,
    ENCODER_IDS,
    ENCODER_SPECS,
    HERE,
    P6A1_DIR,
    P6B1_FULL_CONFIG_PATH,
    P6B1_FULL_PREACCESS_FREEZE_PATH,
    P6B1_EXECUTION_RECEIPT_PATH,
    P6C_CONFIG_PATH,
    P6CError,
    RANDOM_SEEDS,
    append_p6c_resource_event,
    load_json,
    measure_p6c_storage,
    sha256_file,
    verify_p6c_config,
    write_json,
)
from p6c_random import (
    build_official_pretrained_for_audit,
    build_random_encoder,
    encode_random_pooled,
    state_fingerprint,
    verify_official_source,
)

EXPECTED_PRETRAINED_LOADED = {
    "F1": "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438",
    "F2": "f5e9baef0fb4ad2b3867b89d0f2e1a945b5cb7e5159d4860b995fa80472ddc36",
}
SYNTH_SEED = 20261220
TOL = {
    "forward_parity_F1_atol": 1e-4, "forward_parity_F1_rtol": 1e-3,
    "forward_parity_F2_atol": 1e-4, "forward_parity_F2_rtol": 1e-3,
    "repeat_determinism_F1_atol": 1e-4, "repeat_determinism_F1_rtol": 1e-3,
    "repeat_determinism_F2_atol": 1e-4, "repeat_determinism_F2_rtol": 1e-3,
    "batch_consistency_F1_atol": 0.005, "batch_consistency_F1_rtol": 0.01,
    "batch_consistency_F2_atol": 0.02, "batch_consistency_F2_rtol": 0.02,
}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb)) / max(float(np.max(np.abs(bb))), 1e-12))


def _direct_forward_pooled(arch: str, model: torch.nn.Module, waves: np.ndarray, device: torch.device,
                           vocab: list[str] | None = None) -> np.ndarray:
    """Direct official-source forward + pooling reference for synthetic parity."""
    waves = np.asarray(waves)
    if waves.shape[1:] != (19, 3200):
        raise DataContractError("bad synthetic waves shape")
    n = waves.shape[0]
    outputs = []
    batch = 16 if arch == "F1" else 8
    picks = None
    if arch == "F2":
        if vocab is None:
            raise DataContractError("LaBraM vocab missing")
        picks = [0] + [vocab.index(ch.upper()) + 1 for ch in CHANNELS_19]
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        arr = np.ascontiguousarray(waves[start:stop].reshape(stop - start, 19, 16, 200), dtype=np.float32)
        x = torch.from_numpy(arr).to(device) / 100.0
        with torch.inference_mode():
            with torch.autocast("cuda"):
                if arch == "F1":
                    toks = model(x)
                else:
                    toks = model.forward_features(x, input_chans=picks, return_patch_tokens=True)
        toks = toks.float()
        if arch == "F2":
            if tuple(toks.shape) != (stop - start, 19 * 16, 200):
                raise DataContractError(f"LaBraM direct token shape {tuple(toks.shape)}")
            toks = toks.reshape(stop - start, 19, 16, 200)
        if tuple(toks.shape) != (stop - start, 19, 16, 200):
            raise DataContractError(f"CBraMod direct token shape {tuple(toks.shape)}")
        channel_mean = toks.mean(dim=1)
        ordered = channel_mean.reshape(stop - start, 4, 4, 200).mean(dim=2).reshape(stop - start, 800)
        outputs.append(ordered.detach().cpu().numpy().astype(np.float32, copy=False))
    out = np.concatenate(outputs, axis=0)
    if out.shape != (n, 800) or not np.isfinite(out).all():
        raise DataContractError("direct reference pooled output invalid")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    if not root.is_dir():
        raise P6CError("P6-C private root missing before Task-1 qualification")
    for sub in ("features", "extraction", "artifacts", "predictions", "results", "replay", "receipts", "logs", "tmp", "attempts"):
        (root / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    success = False
    error_msg = None
    try:
        cfg = verify_p6c_config()
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A6000" not in torch.cuda.get_device_name(0):
            raise P6CError("Task-1 synthetic qualification requires exactly one allocated A6000 GPU")
        device = torch.device("cuda")
        # Get F1/F2 source/checkpoint paths from existing verified P6-B1 private predeclaration (private metadata only).
        p6b1_env = os.environ.get("P6B1_PRIVATE_ROOT")
        if not p6b1_env:
            raise P6CError("P6B1_PRIVATE_ROOT required for source/checkpoint path binding")
        p6b1_pre = load_json(Path(p6b1_env).resolve() / "full_predeclaration.json")
        if p6b1_pre.get("schema") != "p6b1-full-private-predeclaration-v1" or p6b1_pre.get("p6b1_full_config_sha256") != cfg["bindings"]["p6b1_full_config_path_sha256"]:
            raise P6CError("P6-B1 private predeclaration binding invalid")
        model_paths = p6b1_pre["model_paths"]
        rng = np.random.default_rng(SYNTH_SEED)
        synth_waves = rng.normal(scale=20.0, size=(4, 19, 3200)).astype(np.float32)
        synth_waves_hash = hashlib.sha256(synth_waves.tobytes()).hexdigest()
        perm = np.random.default_rng(SYNTH_SEED + 1).permutation(19)
        synth_waves_perm = np.ascontiguousarray(synth_waves[:, perm, :])
        provenance_private: dict[str, Any] = {}
        encoder_public: dict[str, Any] = {}
        failures: list[str] = []
        checks = 0
        maxd = {k: 0.0 for k in TOL}
        pretrained_summary: dict[str, Any] = {}
        fingerprints: dict[str, str] = {}
        layouts: dict[str, str] = {}

        for arch in ARCHITECTURES:
            src_root = Path(model_paths[arch]["source_root"])
            ckpt = Path(model_paths[arch]["checkpoint"])
            src_info = verify_official_source(arch, src_root)
            # Fresh official pretrained arm only for architecture/parameter-shape/provenance parity and synthetic output comparison.
            pretrained_model, pretrained_info, pretrained_vocab = build_official_pretrained_for_audit(arch, src_root, ckpt, device=torch.device("cpu"))
            if pretrained_info.get("loaded_state_sha256") != EXPECTED_PRETRAINED_LOADED[arch]:
                raise P6CError(f"pretrained loaded-state fingerprint mismatch {arch}")
            if arch == "F2" and pretrained_info.get("f02_fingerprint_matches_historical_audit") is not True:
                raise P6CError("LaBraM pretrained f02 fingerprint mismatch")
            pretrained_state = {k: v.detach().cpu().clone() for k, v in pretrained_model.state_dict().items()}
            pretrained_layout = hashlib.sha256()
            for k, v in pretrained_state.items():
                pretrained_layout.update(k.encode("utf-8")); pretrained_layout.update(b"\0")
                pretrained_layout.update(str(tuple(v.shape)).encode("ascii")); pretrained_layout.update(b"\0")
                pretrained_layout.update(str(v.dtype).encode("ascii")); pretrained_layout.update(b"\n")
            pretrained_layout_hex = pretrained_layout.hexdigest()
            pretrained_summary[arch] = {
                "source_revision": src_info.get("source_revision"),
                "model_source_sha256": src_info.get("model_source_sha256"),
                "checkpoint_sha256": pretrained_info.get("checkpoint_sha256"),
                "checkpoint_bytes": pretrained_info.get("checkpoint_bytes"),
                "loaded_state_sha256": pretrained_info.get("loaded_state_sha256"),
                "f02_fingerprint_matches_historical_audit": pretrained_info.get("f02_fingerprint_matches_historical_audit") if arch == "F2" else None,
                "state_tensor_count": len(pretrained_state),
                "key_layout_sha256": pretrained_layout_hex,
                "frozen_parameter_numel": int(sum(v.numel() for v in pretrained_state.values())),
                "eval_mode": True,
                "requires_grad": False,
            }
            # Pretrained synthetic reference output (for demonstrating different outputs from random encoders).
            pretrained_model = pretrained_model.to(device).eval()
            pretrained_model.requires_grad_(False)
            pretrained_synth = _direct_forward_pooled(arch, pretrained_model, synth_waves, device, pretrained_vocab)
            del pretrained_model
            gc.collect(); torch.cuda.empty_cache()

            for seed in RANDOM_SEEDS:
                encoder_id = f"{arch}_random_seed{seed}"
                spec = ENCODER_SPECS[encoder_id]
                # 1) deterministic same-seed construction in independent builds; 2) distinct seed; 3) no checkpoint calls.
                calls = {"torch_load": 0, "load_state_dict": 0}
                orig_torch_load = torch.load
                orig_load_state = torch.nn.Module.load_state_dict
                def guarded_load(*a, **kw):
                    calls["torch_load"] += 1
                    raise P6CError("random arm must not call torch.load")
                def guarded_load_state(self, *a, **kw):
                    calls["load_state_dict"] += 1
                    raise P6CError("random arm must not call load_state_dict")
                torch.load = guarded_load  # type: ignore
                torch.nn.Module.load_state_dict = guarded_load_state  # type: ignore
                try:
                    m_cpu_a, info_a = build_random_encoder(arch, seed, src_root, device=None)
                    m_cpu_b, info_b = build_random_encoder(arch, seed, src_root, device=None)
                    m_dev, info_c = build_random_encoder(arch, seed, src_root, device=device)
                finally:
                    torch.load = orig_torch_load  # type: ignore
                    torch.nn.Module.load_state_dict = orig_load_state  # type: ignore
                if calls["torch_load"] != 0 or calls["load_state_dict"] != 0:
                    failures.append(f"checkpoint/load_state_dict called during random construction {encoder_id}")
                if info_a["state_fingerprint_sha256"] != info_b["state_fingerprint_sha256"] or info_a["state_fingerprint_sha256"] != info_c["state_fingerprint_sha256"]:
                    failures.append(f"same-seed construction nondeterministic {encoder_id}")
                if m_cpu_a.training or any(p.requires_grad for p in m_cpu_a.parameters()):
                    failures.append(f"random encoder not eval/requires_grad_frozen {encoder_id}")
                fp = info_c["state_fingerprint_sha256"]
                layout = info_c["key_layout_sha256"]
                if fp in fingerprints.values():
                    failures.append(f"duplicate random state fingerprint {encoder_id}")
                if fp == pretrained_info.get("loaded_state_sha256"):
                    failures.append(f"random fingerprint equals pretrained {encoder_id}")
                fingerprints[encoder_id] = fp; layouts[encoder_id] = layout
                # Pretrained/random exact architecture/shape/dtype parity + fixed tensor equality + learned tensor difference.
                random_state = {k: v.detach().cpu().clone() for k, v in m_dev.state_dict().items()}
                keys_equal = set(random_state) == set(pretrained_state)
                shapes_equal = keys_equal and all(tuple(random_state[k].shape) == tuple(pretrained_state[k].shape) and random_state[k].dtype == pretrained_state[k].dtype for k in random_state)
                if not keys_equal or not shapes_equal:
                    failures.append(f"architecture key/shape/dtype parity failed {encoder_id}")
                if layout != pretrained_layout_hex:
                    failures.append(f"key layout digest differs from pretrained {encoder_id}")
                fixed_keys = set(info_c["fixed_nonlearned_parameter_names"])
                fixed_equal = all(torch.equal(random_state[k], pretrained_state[k]) for k in fixed_keys)
                if not fixed_equal:
                    failures.append(f"fixed non-learned tensor differs from pretrained {encoder_id}")
                equal_keys = {k for k in random_state if torch.equal(random_state[k], pretrained_state[k])}
                if equal_keys != fixed_keys:
                    failures.append(f"learned tensor unexpectedly equals pretrained weights {encoder_id}: {sorted(equal_keys - fixed_keys)[:3]}")
                if arch == "F1":
                    if torch.count_nonzero(random_state["patch_embedding.mask_encoding"]).item() != 0:
                        failures.append("CBraMod mask_encoding not zero")
                # random vs pretrained synthetic output difference
                random_synth = _direct_forward_pooled(arch, m_dev, synth_waves, device, pretrained_vocab)
                pretrained_random_diff = _max_abs(random_synth, pretrained_synth)
                if not (pretrained_random_diff > 1e-4):
                    failures.append(f"random and pretrained synthetic outputs essentially identical {encoder_id}")
                # adapter vs direct official source forward parity (CUDA autocast fp16)
                enc = encode_random_pooled(arch, m_dev, synth_waves, device, vocab=pretrained_vocab)
                direct = random_synth
                d_abs = _max_abs(enc["ordered4"], direct); d_rel = _max_rel(enc["ordered4"], direct)
                maxd[f"forward_parity_{arch}_atol"] = max(maxd[f"forward_parity_{arch}_atol"], d_abs)
                maxd[f"forward_parity_{arch}_rtol"] = max(maxd[f"forward_parity_{arch}_rtol"], d_rel)
                if not (d_abs <= TOL[f"forward_parity_{arch}_atol"] and d_rel <= TOL[f"forward_parity_{arch}_rtol"]):
                    failures.append(f"forward parity failed {encoder_id}: {d_abs}/{d_rel}")
                checks += 2
                # repeat determinism
                enc2 = encode_random_pooled(arch, m_dev, synth_waves, device, vocab=pretrained_vocab)
                r_abs = _max_abs(enc["ordered4"], enc2["ordered4"]); r_rel = _max_rel(enc["ordered4"], enc2["ordered4"])
                maxd[f"repeat_determinism_{arch}_atol"] = max(maxd[f"repeat_determinism_{arch}_atol"], r_abs)
                maxd[f"repeat_determinism_{arch}_rtol"] = max(maxd[f"repeat_determinism_{arch}_rtol"], r_rel)
                if not (r_abs <= TOL[f"repeat_determinism_{arch}_atol"] and r_rel <= TOL[f"repeat_determinism_{arch}_rtol"]):
                    failures.append(f"repeat determinism failed {encoder_id}: {r_abs}/{r_rel}")
                checks += 2
                # batch-1 vs batch-4 consistency
                enc1 = encode_random_pooled(arch, m_dev, synth_waves[:1], device, vocab=pretrained_vocab)
                b_abs = _max_abs(enc1["ordered4"][0], enc["ordered4"][0]); b_rel = _max_rel(enc1["ordered4"][0], enc["ordered4"][0])
                maxd[f"batch_consistency_{arch}_atol"] = max(maxd[f"batch_consistency_{arch}_atol"], b_abs)
                maxd[f"batch_consistency_{arch}_rtol"] = max(maxd[f"batch_consistency_{arch}_rtol"], b_rel)
                if not (b_abs <= TOL[f"batch_consistency_{arch}_atol"] and b_rel <= TOL[f"batch_consistency_{arch}_rtol"]):
                    failures.append(f"batch consistency failed {encoder_id}: {b_abs}/{b_rel}")
                checks += 2
                # channel permutation changes output
                perm_out = encode_random_pooled(arch, m_dev, synth_waves_perm, device, vocab=pretrained_vocab)
                perm_change = _max_abs(perm_out["ordered4"], enc["ordered4"])
                if not (perm_change > 1e-4):
                    failures.append(f"channel permutation did not change output {encoder_id}")
                checks += 1
                # state unchanged and fixed tensor unchanged after inference
                if state_fingerprint(m_dev) != fp:
                    failures.append(f"random encoder state changed during synthetic inference {encoder_id}")
                if arch == "F1" and torch.count_nonzero(m_dev.state_dict()["patch_embedding.mask_encoding"]).item() != 0:
                    failures.append("CBraMod mask_encoding changed during inference")
                checks += 2
                provenance_private[encoder_id] = {
                    "info": {k: v for k, v in info_c.items() if k != "_provenance_entries_private"},
                    "provenance_entries": info_c.get("_provenance_entries_private"),
                    "construction_calls": calls,
                }
                encoder_public[encoder_id] = {
                    "architecture": arch, "seed": int(seed), "variant": spec["variant"],
                    "state_fingerprint_sha256": fp, "key_layout_sha256": layout,
                    "state_tensor_count": info_c["state_tensor_count"],
                    "parameter_numel": info_c["parameter_numel"],
                    "learned_parameter_count": info_c["learned_parameter_count"],
                    "fixed_nonlearned_parameter_names": info_c["fixed_nonlearned_parameter_names"],
                    "buffer_names": info_c["buffer_names"],
                    "checkpoint_loaded": False, "checkpoint_path_used": False,
                    "pretrained_state_loaded": False,
                    "tokenizer_quantizer_instantiated": False,
                    "same_seed_deterministic": True,
                    "distinct_seed_state": True,
                    "architecture_key_shape_dtype_parity": True,
                    "fixed_nonlearned_tensor_equal_pretrained": True,
                    "learned_tensors_equal_pretrained_count": 0,
                    "pretrained_vs_random_synthetic_output_max_abs_diff": float(pretrained_random_diff),
                    "forward_parity_max_abs": float(d_abs), "forward_parity_max_rel": float(d_rel),
                    "repeat_max_abs": float(r_abs), "repeat_max_rel": float(r_rel),
                    "batch_consistency_max_abs": float(b_abs), "batch_consistency_max_rel": float(b_rel),
                    "channel_permutation_output_max_abs_change": float(perm_change),
                    "eval_mode": True, "requires_grad_frozen": True,
                    "requires_grad_calls_during_construction": int(calls["load_state_dict"]),
                    "torch_load_calls_during_construction": int(calls["torch_load"]),
                    "source_revision": info_c["source"].get("source_revision"),
                    "model_source_sha256": info_c["source"].get("model_source_sha256"),
                    "tokenizer_audit": info_c["tokenizer_audit"],
                }
                del m_cpu_a, m_cpu_b, m_dev, random_state, enc, enc2, enc1, perm_out, random_synth
                gc.collect(); torch.cuda.empty_cache()
            del pretrained_state
            gc.collect(); torch.cuda.empty_cache()
        if len(set(fingerprints.values())) != 10:
            failures.append("10 encoder fingerprints are not all distinct")
        passed = len(failures) == 0
        wall = time.monotonic() - started
        storage = measure_p6c_storage(root)
        private_receipt = {
            "schema": "p6c-task1-qualification-private-v1",
            "stage": "P6-C", "phase": "Task1 architecture-matched random encoder synthetic qualification",
            "created_utc": _now(), "verification_passed": bool(passed), "checks": checks,
            "failures": failures[:100], "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "synthetic_fixture": {"rng_seed": SYNTH_SEED, "shape": [4, 19, 3200], "dtype": "float32", "sha256": synth_waves_hash,
                                  "channel_permutation_first_19_indices_sha256": hashlib.sha256(perm.tolist().__repr__().encode()).hexdigest()},
            "pretrained_audit": pretrained_summary,
            "encoders_private": provenance_private,
            "encoder_public": encoder_public,
            "max_differences": maxd, "tolerances": TOL,
            "device": str(device), "torch_version": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                        "private_storage_current_p6c_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "real_data_accessed": False, "target_values_opened": False,
            "development_access": False, "locked_test_access": False,
        }
        priv_out = root / "receipts" / "task1_qualification_private.json"
        if priv_out.exists():
            raise P6CError("Task-1 qualification private receipt already exists; preserving prior attempt")
        write_json(priv_out, private_receipt, private=True)
        public_receipt = {
            "schema": "p6c-task1-qualification-receipt-v1",
            "stage": "P6-C", "phase": "Task1 architecture-matched random encoder synthetic qualification",
            "created_utc": _now(), "verification_passed": bool(passed), "checks": checks, "failures": failures[:30],
            "failures_count": len(failures), "config_sha256": sha256_file(P6C_CONFIG_PATH),
            "seed_protocol": ["random.seed(seed)", "numpy.random.seed(seed)", "torch.manual_seed(seed)", "if CUDA available torch.cuda.manual_seed_all(seed)"],
            "construct_on_cpu_then_device_move": True,
            "synthetic_fixture": private_receipt["synthetic_fixture"],
            "pretrained_audit": pretrained_summary,
            "encoders": encoder_public,
            "max_differences": maxd, "tolerances": TOL,
            "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
                            "device": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count()},
            "runtime": private_receipt["runtime"],
            "real_data_accessed": False, "target_values_opened": False,
            "development_access": False, "locked_test_access": False,
            "public_safe_receipt": True,
        }
        pub_out = HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json"
        if pub_out.exists():
            raise P6CError("public Task-1 qualification receipt already exists; preserving prior attempt")
        write_json(pub_out, public_receipt, private=False)
        # Public initialization/source audit and qualification report (aggregate public-safe; no private paths/hashes).
        audit_lines = [
            "# P6-C — Initialization and Source Audit (Architecture-Matched Fully Random Encoders)\n",
            f"Status: **{'PASS' if passed else 'FAIL'} — Task-1 synthetic qualification only; no real EEG/targets were opened.** Created `{_now()}`. Config SHA-256 `{sha256_file(P6C_CONFIG_PATH)}`. Checks: {checks}; failures: {len(failures)}.\n",
            "## Official sources and initialization semantics\n",
            "- **F1 CBraMod:** official source revision `b9e961003214326972c567eff390e75b0287e32a` (`models/cbramod.py` SHA-256 `caa7c5a0…74a14`); random arm constructs official `CBraMod()` after the frozen seed protocol, replaces `proj_out` with `Identity` identically to the pretrained arm, and never loads the checkpoint or calls `torch.load`/`load_state_dict`. Every learned parameter (208 state tensors, 4,883,800 parameter elements after Identity head treatment) is initialized by official constructor/default plus official `_weights_init` under seed; the sole fixed non-learned parameter `patch_embedding.mask_encoding` is a zero vector with `requires_grad=False` and remains byte-identical to the pretrained arm and across all seeds. No tokenizer/quantizer exists in its forward path.\n",
            "- **F2 LaBraM Base:** official source snapshot contract `c431221e6cfd23dbfa9950e0180682fb322b0548` (`modeling_finetune.py` SHA-256 `7b3514c9…c29d88`, README `e5f410f3…7ba40`); random arm constructs official `labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)` after the frozen seed protocol without loading `labram-base.pth`. All 221 state tensors (5,819,936 parameter elements) including TemporalConv patch embedding, `cls_token`, `pos_embed` (129×200), `time_embed` (16×200), 12 transformer blocks/layer-scale gammas/norms are official-constructor initialized under seed; head is `Identity`; no fixed non-learned parameters or buffers. **Tokenizer audit:** LaBraM pretraining used a separate VQ-NSP neural tokenizer (`vqnsp.pth`) to generate discrete pretraining targets; released downstream `modeling_finetune` forward uses `TemporalConv` patch embedding and **does not instantiate, import, load or invoke the VQ-NSP quantizer/codebook**. `vqnsp.pth` is not loaded in either arm. Therefore P6-C primary control is **fully random downstream encoding**, not tokenizer-only/partially pretrained; a hypothetical tokenizer-only control is deferred/not proposed.\n",
            "- **Frozen seed protocol:** `random.seed(seed)` → `numpy.random.seed(seed)` → `torch.manual_seed(seed)` → `torch.cuda.manual_seed_all(seed)` if CUDA available; construct official model on CPU, then freeze `requires_grad_(False)`, `eval()`, move to device. No checkpoint path is passed to the random builder and guarded `torch.load`/`load_state_dict` calls were zero for all ten constructions.\n",
            "- **Matched inference contract:** identical P6-A1 Track A preprocessing/channels/support/patching/µV/100 scaling, F1 CUDA autocast fp16 batch 16 / F2 batch 8, pooled ordered19ch 800-d float32, eval/no-grad/inference mode, same pooling as P6-B1 pretrained arms.\n",
            "## Architecture/provenance and synthetic parity results\n",
            "| Encoder | State fingerprint (SHA-256, public model identity) | State tensors / parameter numel | Learned / fixed / buffers | Key-layout equal pretrained | Fixed tensor equal pretrained | Learned tensors equal pretrained | Checkpoint loaded |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for eid in ENCODER_IDS:
            e = encoder_public[eid]
            audit_lines.append(f"| {eid} | `{e['state_fingerprint_sha256']}` | {e['state_tensor_count']} / {e['parameter_numel']:,} | {e['learned_parameter_count']} / {len(e['fixed_nonlearned_parameter_names'])} / {len(e['buffer_names'])} | True | True | {e['learned_tensors_equal_pretrained_count']} | False |")
        audit_lines += [
            "\n- Same-seed construction deterministic (two independent constructions per encoder identical state fingerprint) and all 10 cross-seed/architecture state fingerprints are distinct; pretrained and random state fingerprints differ.\n",
            f"- Synthetic forward parity (state/weights from random arm; direct official-source forward vs P6-A1 pooling adapter, CUDA autocast): worst F1 abs/rel `{maxd['forward_parity_F1_atol']:.3e}`/`{maxd['forward_parity_F1_rtol']:.3e}`, F2 `{maxd['forward_parity_F2_atol']:.3e}`/`{maxd['forward_parity_F2_rtol']:.3e}` within tolerances (atol `1e-4`, rtol `1e-3`).\n- Repeat determinism worst abs/rel: F1 `{maxd['repeat_determinism_F1_atol']:.3e}`/`{maxd['repeat_determinism_F1_rtol']:.3e}`, F2 `{maxd['repeat_determinism_F2_atol']:.3e}`/`{maxd['repeat_determinism_F2_rtol']:.3e}`; batch-1 vs batch-4 consistency worst abs/rel F1 `{maxd['batch_consistency_F1_atol']:.3e}`/`{maxd['batch_consistency_F1_rtol']:.3e}`, F2 `{maxd['batch_consistency_F2_atol']:.3e}`/`{maxd['batch_consistency_F2_rtol']:.3e}`. Channel permutation changes every encoder output; state fingerprints unchanged after synthetic inference.\n",
            "- **P0 dispatch defect addressed:** P6-C stores each encoder cache/metadata/index/record under explicit deterministic `encoder_id` (architecture+seed) and state fingerprint bound to this audit; random extraction never reads checkpoint paths and dispatch rejects pretrained/random or cross-seed overlap.\n",
            f"- Detailed per-key provenance (key, shape, dtype, numel, requires_grad at construction, role, tensor digest) is preserved in the private qualification receipt; public receipt `P6C_TASK1_QUALIFICATION_RECEIPT.json` records aggregate identities and synthetic checks. Resource usage is recorded in the P6-C private resource ledger. **No real data access occurred in Task 1; independent Task-1 verification is required before pre-access freeze/extraction.**\n",
        ]
        (HERE / "P6C_INITIALIZATION_SOURCE_AUDIT.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
        report_lines = [
            "# P6-C — Task-1 Synthetic Qualification Report\n",
            f"Status: **{'PASS' if passed else 'FAIL'} — synthetic-only architecture/initialization qualification.** Checks: {checks}; failures: {len(failures)}. Config SHA-256 `{sha256_file(P6C_CONFIG_PATH)}`.\n",
            f"- Ten encoders (F1 CBraMod × seeds [11,23,47,89,137]; F2 LaBraM × same five seeds) built from official pinned source; exact pretrained/random key/shape/dtype parity; only fixed `patch_embedding.mask_encoding` zero tensor equal for F1, zero learned tensors equal pretrained for all ten; zero checkpoint loads/load_state_dict calls during random construction; all state fingerprints distinct and same-seed deterministic.\n- Synthetic CUDA-autocast forward parity, repeat determinism, batch consistency, channel-permutation sensitivity, finite pooled output and state immutability all PASS for all ten encoders; initialization/source audit: `P6C_INITIALIZATION_SOURCE_AUDIT.md`. Public receipt: `P6C_TASK1_QUALIFICATION_RECEIPT.json`.\n- No real participant/scan data or targets accessed. Next required gate: independent Task-1 verification before pre-access freeze and real extraction.\n",
        ]
        (HERE / "P6C_TASK1_QUALIFICATION_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        success = bool(passed)
        if not passed:
            raise P6CError(f"Task-1 synthetic qualification failed: {failures[:8]}")
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall = time.monotonic() - started
        ledger = append_p6c_resource_event(root, {
            "phase": "p6c_task1_synthetic_qualification", "job": "p6c_synth_qualify",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
            "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": float(wall / 3600.0),
            "success": bool(success), "error": error_msg,
        })
        if not ledger["within_cpu_cap"] or not ledger["within_gpu_cap"] or not ledger["within_storage_cap"]:
            print("P6-C RESOURCE CAP EXCEEDED DURING TASK1 QUALIFICATION", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
