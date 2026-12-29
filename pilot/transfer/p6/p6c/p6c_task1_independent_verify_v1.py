#!/usr/bin/env python3
"""Independent P6-C Task-1 verification (fresh official-source implementation).

Runs on synthetic waves only; never opens real EEG or target files. Rebuilds
all ten architecture-matched random encoders from the pinned official sources
with an independent implementation of the frozen seeding/construction/fingerprint
contract, verifies public qualification receipt identities and architecture
parity against independently loaded official pretrained reference weights,
and re-runs synthetic forward checks (CPU fp32 independent direct official
source vs production pooling adapter, determinism, batch consistency, channel
permutation sensitivity, state immutability). Writes public-safe independent
verification receipt/report and private detailed evidence.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
P6A1_DIR = WORKTREE / "pilot/transfer/p6/p6a1"
CONFIG_PATH = HERE / "P6C_FROZEN_CONFIG.json"
QUAL_RECEIPT_PATH = HERE / "P6C_TASK1_QUALIFICATION_RECEIPT.json"
INDEP_RECEIPT_PATH = HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_RECEIPT.json"
INDEP_REPORT_PATH = HERE / "P6C_TASK1_INDEPENDENT_VERIFICATION_REPORT.md"
CONFIG_REL = "pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json"
QUAL_RECEIPT_REL = "pilot/transfer/p6/p6c/P6C_TASK1_QUALIFICATION_RECEIPT.json"
P6A1_CONFIG_REL = "pilot/transfer/p6/p6a1/P6A1_QUALIFICATION_CONFIG.json"
P6B1_CONFIG_REL = "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json"
P6B1_FREEZE_REL = "pilot/transfer/p6/p6b1/P6B1_FULL_PREACCESS_FREEZE.json"
SEEDS = (11, 23, 47, 89, 137)
SYNTH_SEED = 20261220
SYNTH_SHAPE = (4, 19, 3200)
OFFICIAL = {
    "F1": {
        "repo_revision": "b9e961003214326972c567eff390e75b0287e32a",
        "model_source_file": "models/cbramod.py",
        "model_source_sha256": "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14",
        "checkpoint_sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178",
        "checkpoint_bytes": 19775842,
        "pretrained_loaded_state_sha256": "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438",
        "expected_parameter_numel": 4883800,
        "expected_state_tensor_count": 209,
    },
    "F2": {
        "repo_revision": "c431221e6cfd23dbfa9950e0180682fb322b0548",
        "model_source_file": "modeling_finetune.py",
        "model_source_sha256": "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88",
        "readme_sha256": "e5f410f36a9f97601dfef910958ed7a605f35b4ad1cae3d1d93793e61a17ba40",
        "checkpoint_sha256": "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c",
        "checkpoint_bytes": 96612769,
        "pretrained_loaded_state_sha256": "f5e9baef0fb4ad2b3867b89d0f2e1a945b5cb7e5159d4860b995fa80472ddc36",
        "expected_parameter_numel": 5819936,
        "expected_state_tensor_count": 221,
    },
}
TOL = {
    "forward_parity_F1_atol": 1e-4, "forward_parity_F1_rtol": 1e-3,
    "forward_parity_F2_atol": 1e-4, "forward_parity_F2_rtol": 1e-3,
    "repeat_determinism_F1_atol": 1e-4, "repeat_determinism_F1_rtol": 1e-3,
    "repeat_determinism_F2_atol": 1e-4, "repeat_determinism_F2_rtol": 1e-3,
    "batch_consistency_F1_atol": 0.005, "batch_consistency_F1_rtol": 0.01,
    "batch_consistency_F2_atol": 0.02, "batch_consistency_F2_rtol": 0.02,
}
CHANNELS_19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


class VerifyError(RuntimeError):
    pass


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj: Any, *, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600 if private else 0o644)
    os.replace(tmp, path)


def _seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _state_fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def _layout_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8")); h.update(b"\0")
        h.update(str(tuple(tensor.shape)).encode("ascii")); h.update(b"\0")
        h.update(str(tensor.dtype).encode("ascii")); h.update(b"\n")
    return h.hexdigest()


def _lexical_standard_1020(utils_path: Path) -> list[str]:
    import ast
    tree = ast.parse(utils_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "standard_1020" for t in node.targets):
            val = ast.literal_eval(node.value)
            if isinstance(val, list) and all(isinstance(x, str) for x in val):
                return val
    raise VerifyError("standard_1020 vocabulary missing")


def _construct_official_random(arch: str, source_root: Path) -> torch.nn.Module:
    root = str(source_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    if arch == "F1":
        import models.cbramod as m
        if not Path(m.__file__).resolve().is_relative_to(source_root.resolve()):
            raise VerifyError("CBraMod module outside pinned source root")
        model = m.CBraMod()
        model.proj_out = torch.nn.Identity()
        return model
    import modeling_finetune as m
    if not Path(m.__file__).resolve().is_relative_to(source_root.resolve()):
        raise VerifyError("LaBraM module outside pinned source root")
    return m.labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)


def _load_official_pretrained(arch: str, source_root: Path, ckpt: Path) -> torch.nn.Module:
    root = str(source_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    if arch == "F1":
        import models.cbramod as m
        model = m.CBraMod()
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.proj_out = torch.nn.Identity()
    else:
        import modeling_finetune as m
        import argparse as ap
        model = m.labram_base_patch200_200(num_classes=0, use_mean_pooling=False, init_values=0.1)
        with torch.serialization.safe_globals([
            ap.Namespace,
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
        ]):
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = loaded.get("model", loaded.get("module", loaded))
        if any(k.startswith("student.") for k in state):
            state = {k.removeprefix("student."): v for k, v in state.items() if k.startswith("student.")}
        model.load_state_dict(state, strict=False)
    model.eval(); model.requires_grad_(False)
    return model


def _own_direct_pooled(arch: str, model: torch.nn.Module, waves: np.ndarray, vocab: list[str] | None,
                       device: torch.device, *, batch_size: int, autocast: bool) -> np.ndarray:
    waves = np.asarray(waves, dtype=np.float32)
    n = waves.shape[0]
    picks = None
    if arch == "F2":
        assert vocab is not None
        vmap = {str(x).upper(): i for i, x in enumerate(vocab)}
        picks = [0] + [vmap[ch.upper()] + 1 for ch in CHANNELS_19]
    outs = []
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        arr = np.ascontiguousarray(waves[start:stop].reshape(stop - start, 19, 16, 200), dtype=np.float32)
        x = torch.from_numpy(arr).to(device) / 100.0
        with torch.inference_mode():
            if autocast and device.type == "cuda":
                with torch.autocast("cuda"):
                    toks = model(x) if arch == "F1" else model.forward_features(x, input_chans=picks, return_patch_tokens=True)
            else:
                toks = model(x) if arch == "F1" else model.forward_features(x, input_chans=picks, return_patch_tokens=True)
        toks = toks.float()
        if arch == "F2":
            toks = toks.reshape(stop - start, 19, 16, 200)
        if tuple(toks.shape) != (stop - start, 19, 16, 200):
            raise VerifyError("direct token shape mismatch")
        cm = toks.mean(dim=1)
        ordered = cm.reshape(stop - start, 4, 4, 200).mean(dim=2).reshape(stop - start, 800)
        outs.append(ordered.cpu().numpy().astype(np.float32, copy=False))
    out = np.concatenate(outs, axis=0)
    if out.shape != (n, 800) or not np.isfinite(out).all():
        raise VerifyError("direct pooled output invalid")
    return out


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64); bb = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(aa - bb)) / max(float(np.max(np.abs(bb))), 1e-12))


def _append_resource_event(root: Path, event: dict[str, Any]) -> None:
    path = root / "receipts" / "resource_events_p6c.json"
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        events = list(payload.get("events", []))
    else:
        events = []
    events.append(event)
    cpu = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events))
    gpu = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events))
    total = 0; files = 0
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1; total += p.stat().st_size
    payload = {
        "schema": "p6c-resource-events-private-v1", "stage": "P6-C", "events": events,
        "cumulative_allocated_cpu_core_hours": cpu, "cumulative_allocated_gpu_hours": gpu,
        "storage_current_p6c_root": {"apparent_bytes": int(total), "file_count": int(files)},
        "caps": {"cpu_core_hours": 12.0, "gpu_hours_a6000": 4.0, "peak_new_p6c_private_storage_bytes": 10000000000},
        "within_cpu_cap": cpu <= 12.0, "within_gpu_cap": gpu <= 4.0, "within_storage_cap": total <= 10000000000,
    }
    _write_json(path, payload, private=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--private-root", type=Path, default=None)
    args = ap.parse_args()
    started = time.monotonic(); cpu_start = time.process_time()
    root = args.private_root.resolve() if args.private_root else Path(os.environ["P6C_PRIVATE_ROOT"]).resolve()
    p6b1_root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    success = False
    error_msg = None
    try:
        if not root.is_dir():
            raise VerifyError("P6-C private root unavailable")
        if not CONFIG_PATH.is_file() or not QUAL_RECEIPT_PATH.is_file():
            raise VerifyError("config or Task-1 qualification receipt missing")
        cfg_sha = _sha_file(CONFIG_PATH)
        qual_sha = _sha_file(QUAL_RECEIPT_PATH)
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        qual = json.loads(QUAL_RECEIPT_PATH.read_text(encoding="utf-8"))
        if cfg_sha != "8b756135af0822361abe73dd50dd14c26ed57bc33cdfa0da1755c4820c8e77b8":
            raise VerifyError("P6-C config hash differs from independent expected hash")
        if qual.get("schema") != "p6c-task1-qualification-receipt-v1" or qual.get("verification_passed") is not True or qual.get("failures_count") != 0:
            raise VerifyError("Task-1 qualification receipt not PASS")
        if qual.get("config_sha256") != cfg_sha:
            raise VerifyError("qualification receipt config binding mismatch")
        if qual.get("real_data_accessed") is not False or qual.get("target_values_opened") is not False:
            raise VerifyError("qualification receipt real-data flags invalid")
        if cfg.get("stage") != "P6-C" or cfg.get("status") != "P6C_BOUNDED_EXECUTION_AUTHORIZED_STOP_AFTER_P6C_P6D_P7_NOT_AUTHORIZED":
            raise VerifyError("config stage/status invalid")
        if tuple(cfg["random_encoder_contract"]["seeds"]) != SEEDS:
            raise VerifyError("config seed scope mismatch")
        p6b1_pre = json.loads((p6b1_root / "full_predeclaration.json").read_text(encoding="utf-8"))
        if p6b1_pre.get("schema") != "p6b1-full-private-predeclaration-v1":
            raise VerifyError("P6-B1 predeclaration schema invalid")
        if p6b1_pre.get("p6b1_full_config_sha256") != cfg["bindings"]["p6b1_full_config_path_sha256"]:
            raise VerifyError("P6-B1 config binding mismatch")
        failures: list[str] = []
        checks = 0
        def check(cond: bool, msg: str) -> None:
            nonlocal checks
            checks += 1
            if not cond:
                failures.append(msg)
        # Independent source/checkpoint contract verification.
        source_check: dict[str, Any] = {}
        for arch in ("F1", "F2"):
            mp = p6b1_pre["model_paths"][arch]
            src_root = Path(mp["source_root"]).resolve()
            ckpt = Path(mp["checkpoint"]).resolve()
            exp = OFFICIAL[arch]
            if arch == "F1":
                import subprocess
                rev = subprocess.check_output(["git", "-C", str(src_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.STDOUT).strip()
                check(rev == exp["repo_revision"], "F1 official source revision mismatch")
                check(subprocess.call(["git", "-C", str(src_root), "diff", "--quiet", "HEAD", "--", "models"]) == 0, "F1 official source models modified")
            model_file = src_root / exp["model_source_file"]
            check(model_file.is_file() and _sha_file(model_file) == exp["model_source_sha256"], f"{arch} model source SHA-256 mismatch")
            if arch == "F2":
                readme = src_root / "README.md"
                check(readme.is_file() and _sha_file(readme) == exp["readme_sha256"], "F2 README SHA-256 mismatch")
                vocab = _lexical_standard_1020(src_root / "utils.py")
                check(len(vocab) == 136 and len(set(vocab)) == 136, "F2 standard_1020 vocabulary invalid")
            check(ckpt.is_file() and not ckpt.is_symlink() and ckpt.stat().st_size == exp["checkpoint_bytes"], f"{arch} checkpoint size invalid")
            check(_sha_file(ckpt) == exp["checkpoint_sha256"], f"{arch} checkpoint SHA-256 mismatch")
            # Independent pretrained reference load (used only for architecture/provenance parity audit).
            pt_model = _load_official_pretrained(arch, src_root, ckpt)
            pt_state = {k: v.detach().cpu().clone() for k, v in pt_model.state_dict().items()}
            pt_fp = _state_fingerprint(pt_model)
            pt_layout = _layout_digest(pt_model)
            check(pt_fp == exp["pretrained_loaded_state_sha256"], f"{arch} independent pretrained loaded fingerprint mismatch")
            pt_audit = qual["pretrained_audit"][arch]
            check(pt_audit["loaded_state_sha256"] == pt_fp and pt_audit["key_layout_sha256"] == pt_layout, f"{arch} qualification pretrained audit differs from independent load")
            check(pt_audit["checkpoint_sha256"] == exp["checkpoint_sha256"] and pt_audit["model_source_sha256"] == exp["model_source_sha256"], f"{arch} qualification source/checkpoint binding mismatch")
            source_check[arch] = {
                "source_revision": exp["repo_revision"], "model_source_sha256": exp["model_source_sha256"],
                "checkpoint_sha256": exp["checkpoint_sha256"], "checkpoint_bytes": exp["checkpoint_bytes"],
                "independent_pretrained_loaded_state_sha256": pt_fp,
                "independent_pretrained_key_layout_sha256": pt_layout,
                "independent_pretrained_matches_public_receipt": pt_fp == pt_audit["loaded_state_sha256"],
            }
            # Synthetic fixture and channel permutation.
            rng = np.random.default_rng(SYNTH_SEED)
            synth = rng.normal(scale=20.0, size=SYNTH_SHAPE).astype(np.float32)
            synth_sha = _sha_bytes(synth.tobytes())
            check(synth_sha == qual["synthetic_fixture"]["sha256"], f"{arch} synthetic fixture hash mismatch")
            perm = np.random.default_rng(SYNTH_SEED + 1).permutation(19)
            synth_perm = np.ascontiguousarray(synth[:, perm, :])
            # Independent random constructions for all five seeds.
            own_fps: dict[str, str] = {}
            for seed in SEEDS:
                eid = f"{arch}_random_seed{seed}"
                pub = qual["encoders"][eid]
                calls = {"torch_load": 0, "load_state_dict": 0}
                orig_torch_load = torch.load
                orig_load_state = torch.nn.Module.load_state_dict
                def _bad_load(*a, **kw):
                    calls["torch_load"] += 1
                    raise VerifyError("torch.load called during independent random construction")
                def _bad_load_state(self, *a, **kw):
                    calls["load_state_dict"] += 1
                    raise VerifyError("load_state_dict called during independent random construction")
                torch.load = _bad_load  # type: ignore
                torch.nn.Module.load_state_dict = _bad_load_state  # type: ignore
                try:
                    _seed_all(seed)
                    model_a = _construct_official_random(arch, src_root)
                    _seed_all(seed)
                    model_b = _construct_official_random(arch, src_root)
                finally:
                    torch.load = orig_torch_load  # type: ignore
                    torch.nn.Module.load_state_dict = orig_load_state  # type: ignore
                check(calls["torch_load"] == 0 and calls["load_state_dict"] == 0, f"{eid} checkpoint/load_state_dict called")
                model_a.eval(); model_a.requires_grad_(False)
                model_b.eval(); model_b.requires_grad_(False)
                fp_a = _state_fingerprint(model_a); fp_b = _state_fingerprint(model_b)
                layout_a = _layout_digest(model_a)
                check(fp_a == fp_b, f"{eid} same-seed independent constructions differ")
                check(fp_a == pub["state_fingerprint_sha256"], f"{eid} independent state fingerprint differs from production receipt")
                check(layout_a == pub["key_layout_sha256"] and layout_a == pt_layout, f"{eid} key layout differs from production/pretrained")
                check(fp_a not in own_fps.values() and fp_a != pt_fp, f"{eid} fingerprint not distinct")
                own_fps[eid] = fp_a
                # Architecture/shape/dtype/fixed-tensor/learned-tensor parity vs independent pretrained reference.
                rstate = model_a.state_dict()
                check(set(rstate) == set(pt_state), f"{eid} state keys differ from pretrained")
                check(all(tuple(rstate[k].shape) == tuple(pt_state[k].shape) and rstate[k].dtype == pt_state[k].dtype for k in rstate), f"{eid} shapes/dtypes differ from pretrained")
                if arch == "F1":
                    check(torch.count_nonzero(rstate["patch_embedding.mask_encoding"]).item() == 0 and torch.equal(rstate["patch_embedding.mask_encoding"], pt_state["patch_embedding.mask_encoding"]), f"{eid} fixed mask_encoding differs/not zero")
                    fixed_keys = {"patch_embedding.mask_encoding"}
                    check(list(pub["fixed_nonlearned_parameter_names"]) == ["patch_embedding.mask_encoding"], f"{eid} fixed parameter list mismatch")
                else:
                    fixed_keys = set()
                    check(pub["fixed_nonlearned_parameter_names"] == [], f"{eid} unexpected fixed parameters")
                equal_keys = {k for k in rstate if torch.equal(rstate[k], pt_state[k])}
                check(equal_keys == fixed_keys, f"{eid} learned tensors equal pretrained or fixed mismatch: {sorted(equal_keys - fixed_keys)[:2]}")
                check(pub["learned_tensors_equal_pretrained_count"] == 0 and pub["checkpoint_loaded"] is False and pub["pretrained_state_loaded"] is False, f"{eid} production receipt flags invalid")
                check(pub["same_seed_deterministic"] is True and pub["distinct_seed_state"] is True and pub["architecture_key_shape_dtype_parity"] is True, f"{eid} production receipt property flags invalid")
                check(int(pub["state_tensor_count"]) == len(rstate) and int(pub["parameter_numel"]) == sum(p.numel() for p in model_a.parameters()), f"{eid} tensor/parameter counts mismatch")
                # Independent CPU direct forward; repeat; batch consistency; permutation; state immutability.
                direct1 = _own_direct_pooled(arch, model_a, synth, vocab if arch == "F2" else None, torch.device("cpu"), batch_size=16 if arch == "F1" else 8, autocast=False)
                direct2 = _own_direct_pooled(arch, model_a, synth, vocab if arch == "F2" else None, torch.device("cpu"), batch_size=16 if arch == "F1" else 8, autocast=False)
                repeat_abs = _max_abs(direct1, direct2)
                check(repeat_abs == 0.0, f"{eid} independent CPU forward repeat not exact")
                check(direct1.shape == (4, 800) and np.isfinite(direct1).all(), f"{eid} independent direct output invalid")
                b1 = _own_direct_pooled(arch, model_a, synth[:1], vocab if arch == "F2" else None, torch.device("cpu"), batch_size=16 if arch == "F1" else 8, autocast=False)
                batch_abs = _max_abs(b1[0], direct1[0]); batch_rel = _max_rel(b1[0], direct1[0])
                check(batch_abs <= TOL[f"batch_consistency_{arch}_atol"] and batch_rel <= TOL[f"batch_consistency_{arch}_rtol"], f"{eid} independent batch consistency failed")
                perm_out = _own_direct_pooled(arch, model_a, synth_perm, vocab if arch == "F2" else None, torch.device("cpu"), batch_size=16 if arch == "F1" else 8, autocast=False)
                perm_change = _max_abs(perm_out, direct1)
                check(perm_change > 1e-4, f"{eid} independent permutation sensitivity failed")
                # Production adapter parity on CPU fp32 (independent direct vs production pooling adapter).
                if str(HERE) not in sys.path:
                    sys.path.insert(0, str(HERE))
                if str(P6A1_DIR) not in sys.path:
                    sys.path.insert(0, str(P6A1_DIR))
                import p6c_random
                prod_adapt = p6c_random.encode_random_pooled(arch, model_a, synth, torch.device("cpu"), vocab=vocab if arch == "F2" else None, autocast_cuda_fp16=False)["ordered4"]
                fwd_abs = _max_abs(prod_adapt, direct1); fwd_rel = _max_rel(prod_adapt, direct1)
                check(fwd_abs <= TOL[f"forward_parity_{arch}_atol"] and fwd_rel <= TOL[f"forward_parity_{arch}_rtol"], f"{eid} independent direct vs production adapter parity failed")
                check(_state_fingerprint(model_a) == fp_a, f"{eid} state changed during independent forward")
                # Verify qualification receipt's own CUDA parity/determinism numbers stay within frozen tolerances.
                for key, val in qual["max_differences"].items():
                    if key in TOL:
                        check(float(val) <= TOL[key], f"qualification max difference {key} exceeds tolerance")
                del model_a, model_b, direct1, direct2, b1, perm_out, prod_adapt
            check(len(set(own_fps.values())) == 5, f"{arch} independent fingerprints not all distinct")
            del pt_model, pt_state
        # Public receipt and audit consistency checks.
        audit_text = (HERE / "P6C_INITIALIZATION_SOURCE_AUDIT.md").read_text(encoding="utf-8")
        check("fully random downstream" in audit_text and "does **not** instantiate" in audit_text and "vqnsp.pth" in audit_text, "tokenizer audit text missing")
        check("P6C_TASK1_QUALIFICATION_RECEIPT.json" in (HERE / "P6C_TASK1_QUALIFICATION_REPORT.md").read_text(encoding="utf-8"), "qualification report receipt pointer missing")
        check(qual["checks"] >= 90 and qual["failures"] == [], "qualification check count/failures unexpected")
        passed = len(failures) == 0
        wall = time.monotonic() - started
        storage = {"apparent_bytes": 0, "file_count": 0}
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                storage["file_count"] += 1; storage["apparent_bytes"] += p.stat().st_size
        private = {
            "schema": "p6c-task1-independent-verification-private-v1", "stage": "P6-C",
            "phase": "Task1 independent official-source synthetic verification", "created_utc": _now(),
            "verification_passed": bool(passed), "checks": checks, "failures": failures,
            "config_sha256": cfg_sha, "qualification_receipt_sha256": qual_sha,
            "source_check": source_check, "tolerances": TOL,
            "torch_version": str(torch.__version__), "python": sys.version.split()[0],
            "real_data_accessed": False, "target_values_opened": False,
            "development_access": False, "locked_test_access": False,
            "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                        "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                        "private_storage_current_p6c_root": storage},
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        priv_path = root / "receipts" / "task1_independent_verification_private.json"
        if priv_path.exists():
            raise VerifyError("independent verification private receipt already exists; preserving prior attempt")
        _write_json(priv_path, private, private=True)
        public = {
            "schema": "p6c-task1-independent-verification-receipt-v1", "stage": "P6-C",
            "phase": "Task1 independent official-source synthetic verification", "created_utc": _now(),
            "verification_passed": bool(passed), "checks": checks, "failures": failures,
            "failures_count": len(failures), "config_sha256": cfg_sha,
            "qualification_receipt_sha256": qual_sha,
            "independent_verifier_source_sha256": _sha_file(Path(__file__)),
            "source_check": source_check,
            "independent_contract_checks": [
                "fresh independent official-source seeded construction of all 10 random encoders",
                "exact match of all 10 random state fingerprints/key layouts to production qualification receipt",
                "same-seed independent-build determinism and cross-seed/all-architecture distinct fingerprints",
                "zero torch.load/load_state_dict calls in independent random construction",
                "independent official pretrained load reproduces public loaded-state fingerprints and architecture parity",
                "only CBraMod fixed zero mask_encoding equals pretrained; zero learned tensors equal pretrained",
                "independent CPU fp32 official forward vs production pooling adapter parity within frozen tolerances",
                "independent repeat determinism, batch-1 vs batch-4 consistency, channel-permutation sensitivity, state immutability",
                "qualification CUDA forward-parity/repeat/batch max differences within frozen tolerances",
                "tokenizer-only/partially pretrained limitation audit present; no real data/targets opened",
            ],
            "tolerances": TOL,
            "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__)},
            "runtime": private["runtime"],
            "no_real_data_accessed": True, "target_values_opened": False,
            "development_access": False, "locked_test_access": False,
            "public_safe_receipt": True,
        }
        if INDEP_RECEIPT_PATH.exists():
            raise VerifyError("public independent verification receipt already exists; preserving prior attempt")
        _write_json(INDEP_RECEIPT_PATH, public, private=False)
        report = [
            "# P6-C — Task-1 Independent Verification Report\n",
            f"Status: **{'PASS' if passed else 'FAIL'} — independent synthetic-only official-source verification.** Checks: {checks}; failures: {len(failures)}. Created `{_now()}`. Config SHA-256 `{cfg_sha}`; qualification receipt SHA-256 `{qual_sha}`.\n",
            "- Reconstructed all ten architecture-matched fully random downstream encoders (F1 CBraMod and F2 LaBraM Base × seeds [11,23,47,89,137]) in a fresh independent implementation from pinned official sources after the frozen seed protocol; every independent state fingerprint and key-layout digest exactly matches the Task-1 production qualification receipt; same-seed reconstruction is deterministic; all ten fingerprints are distinct and differ from independently loaded official pretrained weights.\n",
            "- Independent pretrained reference load reproduces official loaded-state fingerprints for F1 and F2 and confirms exact state-key/shape/dtype parity with every random encoder. For F1 the sole fixed non-learned parameter `patch_embedding.mask_encoding` is the same zero vector with identical digest; zero learned tensors equal pretrained weights for any encoder. Zero `torch.load`/`load_state_dict` calls occurred during independent random construction; no checkpoint or tokenizer/quantizer state was loaded in the random arm.\n",
            "- Independent CPU fp32 official-source direct forward and production pooling-adapter forward agree within frozen tolerances; repeat determinism, batch-1 vs batch-4 consistency and channel-permutation sensitivity pass; model states remain unchanged after inference. Qualification CUDA autocast fp16 forward-parity/repeat/batch worst differences recorded in the public qualification receipt are all within frozen tolerances.\n",
            "- LaBraM tokenizer audit independently confirmed: VQ-NSP tokenizer is pretraining-only; released downstream forward uses learned TemporalConv patch embedding and does not instantiate/load `vqnsp.pth`, so P6-C primary random control is fully random downstream encoding, not tokenizer-only or partially pretrained. No real participant/scan data or target values were opened in Task-1 qualification or independent verification. Pre-access freeze and real-data extraction remain gated on this PASS.\n",
        ]
        INDEP_REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
        os.chmod(INDEP_REPORT_PATH, 0o644)
        success = bool(passed)
        if not passed:
            raise VerifyError(f"independent Task-1 verification failed: {failures[:10]}")
        # Resource ledger event for this CPU-only verification.
        _append_resource_event(root, {
            "phase": "p6c_task1_independent_verification", "job": "p6c_task1_independent_verify",
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
            "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
            "success": True, "error": None,
        })
        print(json.dumps({"status": "PASS", "checks": checks, "failures": 0,
                          "real_data_accessed": False, "wall_seconds": round(float(wall), 3)}, sort_keys=True))
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall = time.monotonic() - started
        if not success:
            try:
                _append_resource_event(root, {
                    "phase": "p6c_task1_independent_verification", "job": "p6c_task1_independent_verify",
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall),
                    "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0,
                    "success": False, "error": error_msg,
                })
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
