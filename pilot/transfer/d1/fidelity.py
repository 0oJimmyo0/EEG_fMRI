"""D1-A implementation and training-fidelity checks.

Run this before any D1 scientific fit.  The checks bind:
  * source/checkpoint/data identities,
  * exact training partition and nested CV splits,
  * waveform/token cache contracts,
  * model initialization, trainable masks, optimizer groups,
  * gradient flow, parameter updates and checkpoint reload parity,
  * synthetic known-mapping recovery and tiny real-subset fitting.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

from cache import (
    centered_waveforms,
    read_waveform_cache,
    token_cache_dir,
    waveform_cache_dir,
)
from common import (
    CBRAMOD_CHECKPOINT_SHA256,
    LABRAM_CHECKPOINT_SHA256,
    PRIVATE,
    ROOT,
    SUPPORT,
    json_read,
    sha256_file,
    split_and_files,
    t1_modules,
    write_json,
)
from d1_config import (
    CB_RECIPES,
    HEAD_RECIPES,
    inner_three_folds,
    outer_folds,
    scan_ids,
)


class Checks:
    def __init__(self, group: str, device: str):
        self.group = group
        self.device = device
        self.items: list[dict[str, Any]] = []
        self.tick = time.monotonic()

    def record(self, name: str, passed: bool, detail: str = "", **evidence):
        self.items.append({
            "check": name,
            "passed": bool(passed),
            "detail": detail,
            "evidence": evidence,
        })
        print(f"[{'PASS' if passed else 'FAIL'}] {self.group}:{name} {detail}", flush=True)
        return passed

    def require(self, name: str, passed: bool, detail: str = "", **evidence):
        if not self.record(name, passed, detail, **evidence):
            raise AssertionError(f"{self.group}:{name} failed: {detail}")

    def skip(self, name: str, detail: str = "", **evidence):
        self.items.append({
            "check": name,
            "passed": True,
            "skipped": True,
            "detail": detail,
            "evidence": evidence,
        })
        print(f"[SKIP] {self.group}:{name} {detail}", flush=True)

    def payload(self):
        return {
            "group": self.group,
            "requested_device": self.device,
            "checks": self.items,
            "passed": all(item["passed"] for item in self.items),
            "elapsed_seconds": time.monotonic() - self.tick,
            "timestamp_epoch": time.time(),
        }


def _context_path(scan_id: str) -> Path:
    return ROOT / ".work/runs/neurobolt-round2/context" / f"{scan_id}.npz"


def check_data(device: str, allow_missing_tokens: bool = False) -> dict[str, Any]:
    checks = Checks("data", device)
    try:
        ids = scan_ids()
        split, files = split_and_files()
        checks.require(
            "training_split_coverage",
            len(ids) == 15 and len({s.split("-", 1)[0] for s in ids}) == 12
            and set(ids) == set(split["train"]),
            "exact training partition: 12 participants, 15 scans",
            scans=list(ids), participants=12, role="training-only",
        )
        checks.require(
            "no_development_or_locked_test_access",
            not (set(ids) & set(split.get("development", [])))
            and not (set(ids) & set(split.get("test", []))),
            "training IDs disjoint from development and locked-test splits",
        )
        folds = outer_folds()
        val_participants = []
        fit_participants = []
        val_scans = []
        for fit_ids, val_ids in folds:
            fp = {s.split("-", 1)[0] for s in fit_ids}
            vp = {s.split("-", 1)[0] for s in val_ids}
            checks.require(
                "outer_fold_no_participant_leakage",
                not (fp & vp) and len(fp) == 9 and len(vp) == 3,
                "each outer split holds out exactly 3 participants not in fit",
                fit_participants=sorted(fp), val_participants=sorted(vp),
            )
            fit_participants.append(fp)
            val_participants.append(vp)
            val_scans.extend(val_ids)
        all_people = sorted({s.split("-", 1)[0] for s in ids})
        checks.require(
            "outer_fold_coverage",
            sorted(set().union(*val_participants)) == all_people
            and len(val_scans) == 15 and len(set(val_scans)) == 15
            and set(val_scans) == set(ids),
            "four outer folds cover all 12 participants and 15 scans once",
            participants=all_people, outer_fold_count=len(folds),
        )
        inner_summary = []
        for fold_index, (fit_ids, _val_ids) in enumerate(folds):
            inner = inner_three_folds(fit_ids)
            inner_people = [s.split("-", 1)[0] for s in fit_ids]
            covered = []
            for inner_fit, inner_val in inner:
                ifp = {s.split("-", 1)[0] for s in inner_fit}
                ivp = {s.split("-", 1)[0] for s in inner_val}
                checks.require(
                    "inner_fold_no_leakage",
                    not (ifp & ivp) and len(ivp) == 3 and len(ifp) == 6,
                    "inner split is participant-grouped with 6 fit and 3 validation participants",
                    fold=fold_index,
                    inner_fit_participants=sorted(ifp),
                    inner_val_participants=sorted(ivp),
                )
                covered.extend(sorted(ivp))
            checks.require(
                "inner_fold_coverage",
                len(covered) == 9 and sorted(covered) == sorted(set(inner_people)),
                "three inner folds cover all 9 fit participants once",
                fold=fold_index,
            )
            inner_summary.append([list(inner_val) for _, inner_val in inner])
    except Exception as exc:
        if not checks.items or checks.items[-1]["passed"]:
            checks.record("split_checks_exception", False, repr(exc))
        return checks.payload()

    wave_manifest_path = PRIVATE / "cache/waveform-manifest.json"
    try:
        wave_manifest = json_read(wave_manifest_path)
        records = wave_manifest.get("records", {})
        checks.require(
            "waveform_manifest_complete",
            set(records) == set(ids)
            and wave_manifest.get("role") == "training-only"
            and wave_manifest.get("access_flags")
            == {"development": False, "locked_test": False},
            "all 15 training scans present; no development/test access flags",
        )
        max_window_abs = 0.0
        max_recompute_diff = 0.0
        max_residual_mean = 0.0
        for scan_id in ids:
            path = waveform_cache_dir() / f"{scan_id}.npz"
            record = records[scan_id]
            checks.require(
                "waveform_hash",
                path.exists() and sha256_file(path) == record["sha256"],
                "waveform cache file matches manifest SHA-256", scan=scan_id,
            )
            cache = read_waveform_cache(scan_id)
            eeg = cache["eeg"]
            bold = cache["bold"]
            frames = cache["frames"]
            ends = cache["trigger_samples"]
            support_ends = cache["support_ends"]
            support_frames = cache["support_frames"]
            checks.require(
                "waveform_shapes_and_order",
                tuple(record["channels"]) == tuple(
                    __import__("common").CHANNELS
                )
                and eeg.shape[0] == 26
                and np.isfinite(eeg).all()
                and bold.shape == (567, 64)
                and frames.shape == (567,)
                and ends.shape == (567,)
                and np.array_equal(support_frames, frames[SUPPORT])
                and np.array_equal(support_ends, ends[SUPPORT]),
                "26 channels, 567 frames/64 ROIs, support frames 33..533 inclusive",
                scan=scan_id,
            )
            with np.load(_context_path(scan_id), allow_pickle=False) as ctx:
                checks.require(
                    "waveform_context_alignment",
                    np.array_equal(ctx["bold"], bold)
                    and np.array_equal(ctx["frames"], frames)
                    and np.array_equal(ctx["trigger_samples"], ends),
                    "D1 cache target/frame/trigger arrays equal verified training context",
                    scan=scan_id,
                )
            checks.require(
                "release_direct_target_identity",
                bold.dtype == np.float32
                and np.array_equal(bold[SUPPORT], bold.astype(np.float32)[SUPPORT])
                and np.isfinite(bold).all(),
                "release-direct ordered 64-ROI targets finite float32 in cache",
                scan=scan_id,
            )
            # Recompute cached windows and verify the frozen inclusive-endpoint
            # baseline convention with an independent float64 calculation.
            waves = centered_waveforms(eeg, support_ends)
            if waves.shape != (501, 26, 3200) or not np.isfinite(waves).all():
                checks.require("waveform_centered_shape", False, "invalid waveform array")
            from protocol import windows
            sample_index = np.asarray([0, 250, 500])
            extended = windows(
                eeg.astype(np.float64), support_ends[sample_index] + 1, 3201
            )
            expected = (
                extended[..., :-1] - extended.mean(axis=-1, keepdims=True)
            ).astype(np.float32)
            max_recompute_diff = max(
                max_recompute_diff,
                float(np.max(np.abs(waves[sample_index] - expected))),
            )
            max_window_abs = max(
                max_window_abs,
                float(np.max(np.abs(waves))),
            )
            max_residual_mean = max(
                max_residual_mean,
                float(np.max(np.abs(waves[sample_index].mean(axis=-1)))),
            )
            del waves
        checks.require(
            "waveform_centering",
            max_recompute_diff < 1e-3,
            "cached windows match inclusive-endpoint baseline-and-crop convention",
            max_abs_recompute_diff=float(max_recompute_diff),
            max_abs_window_mean=float(max_residual_mean),
            max_abs_sample_subset=float(max_window_abs),
        )
    except Exception as exc:
        if not checks.items or checks.items[-1]["passed"]:
            checks.record("waveform_checks_exception", False, repr(exc))
        return checks.payload()

    token_manifest_path = PRIVATE / "cache/token-manifest.json"
    try:
        if not token_manifest_path.exists():
            checks.require(
                "token_manifest_present",
                allow_missing_tokens,
                "token cache not present; allowed only for preliminary CPU checks",
            )
            if allow_missing_tokens:
                return checks.payload()
        token_manifest = json_read(token_manifest_path)
        required_models = {"pretrained", "random12345", "random23456"}
        checks.require(
            "token_manifest_models",
            required_models.issubset(set(token_manifest.get("models", {}))),
            "required token models present",
            models=sorted(token_manifest.get("models", {})),
        )
        checks.require(
            "token_manifest_checkpoint_identity",
            token_manifest.get("checkpoint_sha256") == CBRAMOD_CHECKPOINT_SHA256
            and token_manifest.get("cbramod_revision") == __import__("common").CBRAMOD_REVISION
            and token_manifest.get("access_flags")
            == {"development": False, "locked_test": False},
            "token manifest binds CBraMod checkpoint, revision and training-only access",
        )
        signatures = {}
        for model_name in sorted(required_models):
            records = token_manifest["models"][model_name].get("records", {})
            checks.require(
                "token_records_complete",
                set(records) == set(ids),
                "all 15 training scans present for token model",
                model=model_name,
            )
            for scan_id in ids:
                record = records[scan_id]
                path = token_cache_dir(model_name) / f"{scan_id}.npz"
                checks.require(
                    "token_file_hash",
                    path.exists() and sha256_file(path) == record["sha256"],
                    "token cache file matches manifest SHA-256",
                    model=model_name, scan=scan_id,
                )
                checks.require(
                    "token_source_waveform_binding",
                    record.get("source_waveform_sha256")
                    == wave_manifest["records"][scan_id]["sha256"],
                    "token record binds linked waveform cache SHA-256",
                    model=model_name, scan=scan_id,
                )
                checks.require(
                    "token_shape_dtype",
                    record.get("shape") == [501, 26, 16, 200]
                    and record.get("dtype") == "float16",
                    "native-token shape (501,26,16,200), float16 cache",
                    model=model_name, scan=scan_id,
                )
            sample_scan = ids[0]
            with np.load(
                token_cache_dir(model_name) / f"{sample_scan}.npz",
                allow_pickle=False,
            ) as z:
                arr = np.asarray(z["tokens"])
                checks.require(
                    "token_values_finite",
                    arr.shape == (501, 26, 16, 200)
                    and np.isfinite(arr).all(),
                    "sampled token cache values finite with expected shape",
                    model=model_name, scan=sample_scan,
                )
                signatures[model_name] = arr[0, 0, 0, :16].copy()
        checks.require(
            "token_models_distinct",
            not np.array_equal(signatures["pretrained"], signatures["random12345"])
            and not np.array_equal(signatures["pretrained"], signatures["random23456"])
            and not np.array_equal(signatures["random12345"], signatures["random23456"]),
            "pretrained and two random token caches are not identical",
        )
    except Exception as exc:
        if not checks.items or checks.items[-1]["passed"]:
            checks.record("token_checks_exception", False, repr(exc))
    return checks.payload()


def check_cbra(device_name: str) -> dict[str, Any]:
    checks = Checks("cbra", device_name)
    device = torch.device(device_name)
    try:
        from common import write_json as _write_json  # noqa: F401
        from neural import (
            TOKEN_DIM,
            NativeTokenRegressor,
            _make_head,
            _make_optimizer,
            _set_step_lrs,
            make_model,
            train_model,
        )
        import neural

        arms = ("C1", "C2", "C3", "C4")
        models = {arm: make_model(arm, 12345) for arm in arms}
        head_ref = models["C1"].head.state_dict()
        checks.require(
            "matched_head_initialization",
            all(
                torch.equal(models[arm].head.state_dict()[k], head_ref[k])
                for arm in arms for k in head_ref
            ),
            "identical head weights for C1-C4 at the same seed",
        )
        frozen_names = {
            arm: sorted(
                name for name, param in models[arm].named_parameters()
                if not param.requires_grad
            )
            for arm in arms
        }
        allowed_frozen = {"backbone.patch_embedding.mask_encoding"}
        checks.require(
            "frozen_vs_adapted_masks",
            models["C1"].backbone is None and models["C2"].backbone is None
            and models["C3"].backbone is not None and models["C4"].backbone is not None
            and all(set(frozen_names[arm]) <= allowed_frozen for arm in arms)
            and sum(
                p.numel() for p in models["C3"].backbone.parameters()
                if p.requires_grad
            ) > 0
            and sum(
                p.numel() for p in models["C4"].backbone.parameters()
                if p.requires_grad
            ) > 0,
            "C1/C2 train heads only; C3/C4 train backbone+head "
            "(official non-trainable mask_encoding allowed)",
            parameter_counts={
                arm: sum(p.numel() for p in models[arm].parameters() if p.requires_grad)
                for arm in arms
            },
            frozen_names=frozen_names,
        )
        checks.require(
            "cbramod_identity_projection",
            isinstance(models["C3"].backbone.proj_out, torch.nn.Identity)
            and isinstance(models["C4"].backbone.proj_out, torch.nn.Identity),
            "proj_out replaced by Identity before native-token readout",
        )
        checkpoint_path = ROOT / ".work/weights/cbramod/pretrained_weights.pth"
        checks.require(
            "cbramod_checkpoint_identity",
            sha256_file(checkpoint_path) == CBRAMOD_CHECKPOINT_SHA256,
            "pretrained CBraMod checkpoint SHA-256 verified",
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        loaded = models["C3"].backbone.state_dict()
        expected_keys = [k for k in state if k in loaded]
        mismatch = [
            k for k in expected_keys
            if not torch.equal(loaded[k], state[k])
        ]
        checks.require(
            "cbramod_loaded_weights",
            len(expected_keys) > 100 and not mismatch,
            "C3 backbone tensors equal the pretrained checkpoint",
            compared_keys=len(expected_keys), mismatches=mismatch[:5],
        )
        c4_state = models["C4"].backbone.state_dict()
        checks.require(
            "c4_random_not_pretrained",
            any(
                not torch.equal(c4_state[k].float(), state[k].float())
                for k in expected_keys if k in c4_state
            ),
            "C4 random backbone differs from pretrained checkpoint",
        )
        forward_checks = {}
        with torch.no_grad():
            x_tokens = torch.randn((2, TOKEN_DIM), generator=torch.Generator().manual_seed(7))
            for arm in ("C1", "C2"):
                models[arm].eval()
                output = models[arm](x_tokens)
                forward_checks[arm] = list(output.shape)
            x_wave = torch.randn(
                (1, 26, 16, 200), generator=torch.Generator().manual_seed(8)
            )
            for arm in ("C3", "C4"):
                models[arm].eval()
                output = models[arm](x_wave)
                forward_checks[arm] = list(output.shape)
        checks.require(
            "cbramod_forward_shapes",
            forward_checks == {arm: [2 if arm in ("C1", "C2") else 1, 64] for arm in arms},
            "all arms produce 64-ROI predictions",
            shapes=forward_checks,
        )
        # Optimizer groups and masks.
        _, base_lrs_c3 = _make_optimizer("C3", models["C3"], CB_RECIPES["CB-R1"])
        _, base_lrs_c1 = _make_optimizer(
            "C1", models["C1"], HEAD_RECIPES["HEAD-R1"]
        )
        checks.require(
            "cbramod_optimizer_groups",
            base_lrs_c3 == [1e-4, 5e-4]
            and base_lrs_c1 == [5e-4],
            "matched backbone/head AdamW groups and base learning rates",
            c3_lrs=base_lrs_c3, c1_lrs=base_lrs_c1,
        )
        lr_probe = _set_step_lrs(
            torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4),
            [1e-4], step=0, total_steps=10, warmup_steps=0, eta_min=1e-6,
        )
        checks.require(
            "lr_scheduler_finite",
            len(lr_probe) == 1 and math.isfinite(lr_probe[0]) and lr_probe[0] > 0,
            "step-wise learning-rate schedule finite",
            first_lr=lr_probe[0],
        )

        # Checkpoint save/reload parity for matched head and C3/C4.
        reload_results = {}
        reload_dir = PRIVATE / "fidelity/tmp"
        reload_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=reload_dir) as temp_dir:
            temp_path = Path(temp_dir) / "state.pt"
            for arm in ("C1", "C3", "C4"):
                torch.save(models[arm].state_dict(), temp_path)
                fresh = make_model(arm, 12345)
                fresh.load_state_dict(
                    torch.load(temp_path, map_location="cpu", weights_only=True)
                )
                fresh.eval()
                models[arm].eval()
                with torch.no_grad():
                    if arm in ("C1", "C2"):
                        inp = x_tokens
                    else:
                        inp = x_wave
                    diff = (fresh(inp) - models[arm](inp)).abs().max().item()
                reload_results[arm] = float(diff)
        checks.require(
            "cbramod_checkpoint_reload_parity",
            all(diff < 1e-6 for diff in reload_results.values()),
            "saved/reloaded model predictions match",
            max_abs_diff=reload_results,
        )

        # Synthetic known-mapping recovery using the actual C1 training path.
        n_fit = 501
        n_val = 501
        n_rows = n_fit + n_val
        gen = torch.Generator().manual_seed(2024)
        synth_x = torch.zeros((n_rows, TOKEN_DIM), dtype=torch.float32)
        synth_x[:, :16] = torch.randn((n_rows, 16), generator=gen)
        w_true = torch.randn((16, 64), generator=gen) / math.sqrt(16.0)
        synth_y = synth_x[:, :16] @ w_true + 0.01 * torch.randn(
            (n_rows, 64), generator=gen
        )
        synth_data = {
            "arm": "C1",
            "scan_ids": ["sub90-scan01", "sub91-scan01"],
            "scan_index": {"sub90-scan01": 0, "sub91-scan01": 1},
            "X": synth_x,
            "Y": synth_y,
            "waveform_input": False,
        }
        synth_recipe = {
            "lr": 5e-3, "weight_decay": 0.0, "epochs": 8, "clip_grad": 1.0,
            "eta_min": 1e-6, "batch_size": 64, "warmup_epochs": 0,
        }
        synth = train_model(
            "C1", synth_data, ["sub90-scan01"], ["sub91-scan01"],
            synth_recipe, "SYNTH", seed=12345, log_prefix="fidelity-synth",
        )
        first_nmse = float(synth["curve"][0]["val_normalized_mse"])
        best_nmse = float(synth["best_val_nmse"])
        checks.require(
            "synthetic_known_mapping_recovery",
            synth["optimizer_steps"] == 8 * math.ceil(n_fit / 64)
            and synth["head_delta_l2"] > 0
            and math.isfinite(best_nmse)
            and best_nmse < first_nmse * 0.5,
            "actual C1 path reduces synthetic validation NMSE by >50%",
            optimizer_steps=synth["optimizer_steps"],
            head_delta_l2=synth["head_delta_l2"],
            first_val_nmse=first_nmse, best_val_nmse=best_nmse,
            best_epoch=synth["best_epoch"],
        )

        if device.type == "cuda":
            # Direct token-cache parity for the pretrained and one random
            # initialization against fresh CBraMod forwards on the same GPU.
            scan_id = scan_ids()[0]
            cache = read_waveform_cache(scan_id)
            waves = centered_waveforms(cache["eeg"], cache["support_ends"]).reshape(
                501, 26, 16, 200
            ) / 100.0
            sample_wave = torch.from_numpy(waves[:4]).to(device)
            token_manifest = json_read(PRIVATE / "cache/token-manifest.json")
            parity = {}
            for model_name, arm in (("pretrained", "C3"), ("random12345", "C4")):
                backbone = models[arm].backbone.to(device).eval()
                with torch.no_grad():
                    direct = backbone(sample_wave).float().cpu().numpy()
                cache_path = token_cache_dir(model_name) / f"{scan_id}.npz"
                with np.load(cache_path, allow_pickle=False) as z:
                    cached = np.asarray(z["tokens"][:4], dtype=np.float32)
                difference = float(np.max(np.abs(direct - cached)))
                parity[model_name] = difference
                del backbone
            checks.require(
                "token_cache_forward_parity",
                all(value < 5e-2 for value in parity.values()),
                "token cache matches fresh CBraMod forward pass",
                max_abs_diff=parity,
            )
            del sample_wave, waves, cache
        else:
            checks.skip(
                "token_cache_forward_parity",
                "requires CUDA; deferred to GPU D1-A fidelity gate",
            )

        # Real training subset optimization check (one scan, in-sample fit).
        scan_id = scan_ids()[0]
        token_manifest = json_read(PRIVATE / "cache/token-manifest.json")
        subset = {}
        for arm in ("C1", "C2", "C3", "C4"):
            if arm in ("C1", "C2"):
                model_name = "pretrained" if arm == "C1" else "random12345"
                token_path = token_cache_dir(model_name) / f"{scan_id}.npz"
                with np.load(token_path, allow_pickle=False) as z:
                    x = np.asarray(z["tokens"], dtype=np.float32).reshape(501, TOKEN_DIM)
                x_t = torch.from_numpy(x).to(device)
                waveform_input = False
            else:
                cache = read_waveform_cache(scan_id)
                waves = centered_waveforms(cache["eeg"], cache["support_ends"]).reshape(
                    501, 26, 16, 200
                )
                x_t = torch.from_numpy(waves).to(device)
                waveform_input = True
            cache = read_waveform_cache(scan_id)
            y_t = torch.from_numpy(
                np.asarray(cache["bold"], dtype=np.float32)[SUPPORT]
            ).to(device)
            subset[arm] = {
                "arm": arm,
                "scan_ids": [scan_id],
                "scan_index": {scan_id: 0},
                "X": x_t,
                "Y": y_t,
                "waveform_input": waveform_input,
            }
        subset_results = {}
        for arm in (arms if device.type == "cuda" else ("C1", "C2")):
            model = make_model(arm, 12345).to(device)
            optimizer, base_lrs = _make_optimizer(
                arm, model, (CB_RECIPES["CB-R1"] if arm in ("C3", "C4") else HEAD_RECIPES["HEAD-R2"])
            )
            model.train()
            xb = subset[arm]["X"][:64]
            if subset[arm]["waveform_input"]:
                xb = xb / 100.0
            yb = subset[arm]["Y"][:64]
            before = [p.detach().clone() for p in model.parameters()]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            grad_norm = math.sqrt(sum(
                float((p.grad.detach().float() ** 2).sum().cpu())
                for p in model.parameters() if p.grad is not None
            ))
            optimizer.step()
            delta = math.sqrt(sum(
                float(((p.detach().float() - b.float()) ** 2).sum().cpu())
                for p, b in zip(model.parameters(), before)
            ))
            subset_results[arm] = {
                "loss": float(loss.detach().cpu()),
                "grad_norm": float(grad_norm),
                "parameter_delta_l2": float(delta),
            }
        if device.type == "cuda":
            checks.require(
                "real_subset_gradients_and_updates",
                all(
                    math.isfinite(v["loss"]) and v["grad_norm"] > 0
                    and v["parameter_delta_l2"] > 0
                    for v in subset_results.values()
                ),
                "real training-scan subset produces finite gradients and parameter updates",
                **{arm: subset_results[arm] for arm in arms},
            )
        else:
            checks.skip(
                "real_subset_gradients_and_updates",
                "backbone subset check deferred to GPU D1-A fidelity gate",
            )
        # One short real-subset trajectory for the two main arms (C3/C4) and
        # frozen refs (C1/C2).  This is an in-sample optimization check, not a
        # scientific generalization result.
        fit_results = {}
        for arm in (arms if device.type == "cuda" else ("C1", "C2")):
            recipe = dict(
                CB_RECIPES["CB-R1"] if arm in ("C3", "C4") else HEAD_RECIPES["HEAD-R2"]
            )
            recipe["epochs"] = 2
            result = train_model(
                arm, subset[arm], [scan_id], [scan_id], recipe, f"{arm}-FIT",
                seed=12345, log_prefix="fidelity-real",
            )
            fit_results[arm] = {
                "optimizer_steps": result["optimizer_steps"],
                "head_delta_l2": result["head_delta_l2"],
                "backbone_delta_l2": result["backbone_delta_l2"],
                "first_train_mse": result["curve"][0]["train_mse"],
                "final_train_mse": result["curve"][-1]["train_mse"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        if device.type == "cuda":
            checks.require(
                "real_subset_short_training",
                all(
                    math.isfinite(v["final_train_mse"]) and v["optimizer_steps"] == 16
                    and (v["backbone_delta_l2"] is None or v["backbone_delta_l2"] > 0)
                    and v["head_delta_l2"] > 0
                    for v in fit_results.values()
                ),
                "two-epoch real-subset fits update intended head/backbone parameters",
                **{arm: fit_results[arm] for arm in arms},
            )
        else:
            checks.skip(
                "real_subset_short_training",
                "backbone subset check deferred to GPU D1-A fidelity gate",
            )
        if device.type == "cuda":
            checks.require(
                "cuda_cbra_available",
                torch.cuda.is_available(),
                "CUDA device used for fidelity checks",
                device_name=torch.cuda.get_device_name(),
            )
    except Exception as exc:
        if not checks.items or checks.items[-1]["passed"]:
            checks.record("cbramod_checks_exception", False, repr(exc))
    return checks.payload()


def check_u1(device_name: str) -> dict[str, Any]:
    checks = Checks("u1", device_name)
    try:
        from u1 import (
            VU_CH_NAMES,
            _args_for,
            _official,
            _row_indices,
            load_u1_data,
            predict_u1_rows,
            train_u1_model,
        )
        from d1_config import U1_RECIPES
        from common import seed_everything

        mods = _official()
        input_chans = mods["utils"].get_input_chans(VU_CH_NAMES)
        checks.require(
            "unebolt_channel_order",
            len(VU_CH_NAMES) == 26
            and VU_CH_NAMES
            == list(__import__("common").CHANNELS)
            and len(input_chans) == 27
            and input_chans[0] == 0
            and len(set(input_chans)) == 27
            and all(index > 0 for index in input_chans[1:]),
            "26 VU EEG channels and official [CLS]+26 input-channel mapping verified",
            input_chans=input_chans,
        )
        recipe = U1_RECIPES["U1-R1"]
        args = _args_for(recipe)
        seed_everything(12345)
        model = mods["main"].get_models(args)
        checkpoint = Path(args.pretrained_weights)
        checks.require(
            "labram_checkpoint_identity",
            sha256_file(checkpoint) == LABRAM_CHECKPOINT_SHA256,
            "official LaBraM checkpoint SHA-256 verified",
        )
        mods["main"].initialize_encoder(model, args)
        # Verify initialized tensors against the filtered LaBraM checkpoint.
        import argparse as _argparse
        with torch.serialization.safe_globals([
            _argparse.Namespace,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
        ]):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ckpt_model = None
        for key in args.model_key.split("|"):
            if key in ckpt:
                ckpt_model = ckpt[key]
                break
        if ckpt_model is None:
            ckpt_model = ckpt
        if args.model_filter_name:
            from collections import OrderedDict
            ckpt_model = OrderedDict(
                (k[len("student."):], v) for k, v in ckpt_model.items()
                if k.startswith("student.")
            )
        state = model.state_dict()
        compared = [
            k for k in state
            if k.startswith((
                "patch_embed.", "blocks.", "pos_embed", "time_embed", "cls_token"
            ))
            and k in ckpt_model and state[k].shape == ckpt_model[k].shape
        ]
        mismatches = [
            k for k in compared
            if not torch.equal(state[k].cpu().float(), ckpt_model[k].cpu().float())
        ]
        checks.require(
            "unebolt_loaded_weights",
            len(compared) >= 200 and not mismatches,
            "UnEBOLT initialized tensors equal filtered LaBraM checkpoint",
            compared_keys=len(compared), mismatches=mismatches[:5],
        )
        # Optimizer groups and layer-decay schedule.
        from optim_factory import LayerDecayValueAssigner, create_optimizer
        num_layers = model.get_num_layers()
        assigner = LayerDecayValueAssigner(
            list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2))
        )
        optimizer = create_optimizer(
            args, model, skip_list=model.no_weight_decay(),
            get_num_layer=assigner.get_layer_id, get_layer_scale=assigner.get_scale,
        )
        group_params = sum(len(g["params"]) for g in optimizer.param_groups)
        total_params = sum(1 for _ in model.parameters())
        trainable_params = sum(1 for p in model.parameters() if p.requires_grad)
        frozen_names = sorted(
            name for name, param in model.named_parameters()
            if not param.requires_grad
        )
        checks.require(
            "unebolt_optimizer_groups",
            len(optimizer.param_groups) > 1
            and group_params == trainable_params
            and set(frozen_names) <= {"mss_module.index"}
            and any(abs(g.get("lr_scale", 1.0) - 1.0) > 1e-6 for g in optimizer.param_groups),
            "official layer-decay optimizer covers all trainable parameters",
            groups=len(optimizer.param_groups),
            parameter_count=total_params,
            trainable_parameter_count=trainable_params,
            frozen_names=frozen_names,
            layer_decay_min=min(assigner.values),
            layer_decay_max=max(assigner.values),
        )
        device = torch.device(device_name)
        model = model.to(device)
        model.eval()
        input_chans = mods["utils"].get_input_chans(VU_CH_NAMES)
        with torch.no_grad():
            x = torch.randn(
                (1, 26, 16, 200), generator=torch.Generator().manual_seed(9),
                dtype=torch.float32,
            ).to(device)
            output = model(x, input_chans=input_chans)
        checks.require(
            "unebolt_forward_shape",
            output.shape == (1, 64) and torch.isfinite(output).all().item(),
            "UnEBOLT joint-64 forward produces finite (B,64) output",
            shape=list(output.shape),
        )
        # Checkpoint save/reload parity.
        reload_dir = PRIVATE / "fidelity/tmp"
        reload_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=reload_dir) as temp_dir:
            path = Path(temp_dir) / "u1-state.pt"
            torch.save(model.state_dict(), path)
            fresh = mods["main"].get_models(args)
            fresh.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            fresh.to(device).eval()
            with torch.no_grad():
                diff = (fresh(x, input_chans=input_chans) - output).abs().max().item()
        checks.require(
            "unebolt_checkpoint_reload_parity",
            float(diff) < 1e-5,
            "UnEBOLT saved/reloaded predictions match",
            max_abs_diff=float(diff),
        )
        if device.type == "cuda":
            checks.require(
                "cuda_u1_available",
                torch.cuda.is_available(),
                "CUDA device used for U1 fidelity checks",
                device_name=torch.cuda.get_device_name(),
            )
            # One real training scan, in-sample optimization check using the
            # official UnEBOLT engine/optimizer/loss.  Only the training split
            # scan is read, and this is not a scientific generalization result.
            scan_id = scan_ids()[0]
            cache = read_waveform_cache(scan_id)
            waves = np.asarray(cache["eeg"], dtype=np.float32)  # filtered cache
            # Reconstruct the exact support windows as (501,26,3200).
            x_sub = torch.from_numpy(
                centered_waveforms(waves, cache["support_ends"])
            ).to(device)
            y_sub = torch.from_numpy(
                np.asarray(cache["bold"], dtype=np.float32)[SUPPORT]
            ).to(device)
            subset_data = {
                "arm": "U1",
                "scan_ids": [scan_id],
                "scan_index": {scan_id: 0},
                "X": x_sub,
                "Y": y_sub,
            }
            result = train_u1_model(
                subset_data, [scan_id], [scan_id], recipe, "U1-FIT",
                seed=12345, epochs=5, log_prefix="fidelity-u1",
            )
            checks.require(
                "unebolt_real_subset_optimization",
                result["optimizer_steps"] == 5 * (501 // 64)
                and result["parameter_delta_l2"] > 0
                and all(
                    math.isfinite(row["train_loss"])
                    and math.isfinite(row["val_normalized_mse"])
                    for row in result["curve"]
                ),
                "official UnEBOLT engine updates parameters with finite loss on one real scan",
                optimizer_steps=result["optimizer_steps"],
                parameter_delta_l2=result["parameter_delta_l2"],
                first_train_loss=result["curve"][0]["train_loss"],
                final_train_loss=result["curve"][-1]["train_loss"],
                elapsed_seconds=result["elapsed_seconds"],
            )
        else:
            checks.skip(
                "unebolt_real_subset_optimization",
                "requires CUDA; deferred to GPU D1-A fidelity gate",
            )
    except Exception as exc:
        if not checks.items or checks.items[-1]["passed"]:
            checks.record("unebolt_checks_exception", False, repr(exc))
    return checks.payload()


def _write_partial(payload: dict[str, Any]) -> Path:
    path = PRIVATE / "fidelity" / f"partial-{payload['group']}-{payload['requested_device']}.json"
    write_json(path, payload)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("data", "cbra", "u1", "all"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-missing-tokens", action="store_true")
    args = parser.parse_args()
    PRIVATE.joinpath("fidelity").mkdir(parents=True, exist_ok=True)
    if args.group == "all":
        script = Path(__file__).resolve()
        subprocess.run(
            [sys.executable, str(script), "--group", "data", "--device", "cpu"],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(script), "--group", "cbra", "--device", args.device],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(script), "--group", "u1", "--device", args.device],
            check=True,
        )
        return
    if args.group == "data":
        payload = check_data("cpu", allow_missing_tokens=args.allow_missing_tokens)
    elif args.group == "cbra":
        payload = check_cbra(args.device)
    else:
        payload = check_u1(args.device)
    path = _write_partial(payload)
    if not payload["passed"]:
        raise SystemExit(f"fidelity checks failed; see {path}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
