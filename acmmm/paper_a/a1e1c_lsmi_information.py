"""A1-E1C C3: bounded official continuous LSMI evaluation.

Runs in the isolated lsmi_hydra environment with real hydra installed and pinned
official GeWu-Lab/LSMI_Estimator functions unchanged. Evaluates frozen synthetic
controls (reference against E0 official qualification) and real 512-D frozen
features with source_train-only fitting, source_select-only validation, and
source_assess/development_assess held-out scoring after fitting. Natural-log
nats with explicit bits conversions; negative components and official RUS
adjustments are preserved without clipping. No official code modification.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a1e1c_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
E1A_ROOT_DEFAULT = common.E1A_ROOT_DEFAULT
E0_ROOT_DEFAULT = common.E0_ROOT_DEFAULT
LSMI_REF_DEFAULT = common.LSMI_REF_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
LN2 = float(np.log(2.0))
FIXTURES = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}
E0_LSMI_PRIVATE_DEFAULT = E0_ROOT_DEFAULT / "reference_v1/lsmi_qualification_private_v1.json"
E0_LSMI_PUBLIC_DEFAULT = PUBLIC_RECEIPT_DIR / "A1E0_LSMI_QUALIFICATION_RECEIPT.json"


class _Cfg:
    def __init__(self, cfg_seed: int, disc_epochs: int, ent_epochs: int, input_size_1: int, input_size_2: int, n_classes: int, batch_size: int, embed_size: int) -> None:
        self.device = "cpu"
        self.input_size_1 = int(input_size_1)
        self.input_size_2 = int(input_size_2)
        self.embed_size = int(embed_size)
        self.n_classes = int(n_classes)
        self.batch_size = int(batch_size)
        self.num_epochs_discriminator = int(disc_epochs)
        self.num_epochs_entropy_estimator = int(ent_epochs)
        self.seed = int(cfg_seed)


def _load_official_modules(lsmi_root: Path) -> dict[str, Any]:
    for rel, exp in common.EXPECTED_LSMI_SOURCE_HASHES.items():
        p = lsmi_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Official LSMI source missing: {p}")
        got = common.sha256_file(p)
        if got != exp:
            raise ValueError(f"Official LSMI source hash mismatch {rel}: {got} != {exp}")
    sys.path.insert(0, str(lsmi_root))
    import hydra  # real installed hydra
    import main_lsmi
    import utils
    import entropy_estimation
    if Path(main_lsmi.__file__).resolve() != (lsmi_root / "main_lsmi.py").resolve():
        raise RuntimeError(f"Imported wrong main_lsmi module: {main_lsmi.__file__}")
    if not hasattr(hydra, "__version__") or not hasattr(hydra, "main"):
        raise RuntimeError("Real hydra dependency not loaded")
    return {
        "main_lsmi": main_lsmi,
        "utils": utils,
        "entropy_estimation": entropy_estimation,
        "hydra": hydra,
        "hydra_file": str(getattr(hydra, "__file__", "")),
        "source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
    }


def _sample_bitwise(p1: list[list[float]], n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    x1 = rng.integers(0, 2, size=n).astype(np.int64)
    x2 = rng.integers(0, 2, size=n).astype(np.int64)
    u = rng.random(n)
    p = np.asarray(p1, dtype=np.float64)[x1, x2]
    y = (u < p).astype(np.int64)
    a = np.stack([1 - x1, x1], axis=1).astype(np.float32)
    b = np.stack([1 - x2, x2], axis=1).astype(np.float32)
    return {"x1": x1, "x2": x2, "a": a, "b": b, "y": y}


def _make_loader(utils: Any, data: dict[str, np.ndarray], batch_size: int) -> Any:
    ds = utils.feature_dataset(
        torch.from_numpy(np.ascontiguousarray(data["a"], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(data["b"], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(data["y"], dtype=np.int64)),
    )
    return torch.utils.data.DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=0)


def _ce_and_acc(models: list[Any], loader: Any) -> dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    sums = {"uni1": 0.0, "uni2": 0.0, "joint": 0.0}
    correct = {"uni1": 0, "uni2": 0, "joint": 0}
    n = 0
    with torch.no_grad():
        for a, b, y in loader:
            y = y.long()
            bs = int(y.shape[0])
            n += bs
            outs = {
                "uni1": models[0](a),
                "uni2": models[1](b),
                "joint": models[2](torch.cat([a, b], dim=1)),
            }
            for key, out in outs.items():
                sums[key] += float(criterion(out, y).item()) * bs
                correct[key] += int((out.argmax(dim=1) == y).sum().item())
    return {
        "ce": {k: float(v / max(n, 1)) for k, v in sums.items()},
        "acc": {k: float(v / max(n, 1)) for k, v in correct.items()},
        "n": int(n),
    }


def _state_hash(model_list: list[Any]) -> str:
    h = hashlib.sha256()
    for mi, model in enumerate(model_list):
        sd = model.state_dict()
        for k in sorted(sd.keys()):
            arr = sd[k].detach().cpu().contiguous().numpy()
            h.update(f"{mi}:{k}:{arr.dtype}:{arr.shape}:".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def _rus_adjust_np(r: np.ndarray, u1: np.ndarray, u2: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(r, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    u2 = np.asarray(u2, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    Rm, U1m, U2m, Sm = float(r.mean()), float(u1.mean()), float(u2.mean()), float(s.mean())
    adj = 0.0
    if Rm < 0.0 or Sm < 0.0:
        adj = -min(Rm, Sm)
    elif U1m < 0.0 or U2m < 0.0:
        adj = min(U1m, U2m)
    return r + adj, u1 - adj, u2 - adj, s + adj


def _split_estimate(main_lsmi: Any, loader: Any, discriminators: Any, entropies: Any, cfg: Any) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R, U1, U2, S = main_lsmi.LSMI_estimation(loader, discriminators, entropies, cfg=cfg)
    estimates = {
        "R": float(R.item()),
        "U1": float(U1.item()),
        "U2": float(U2.item()),
        "S": float(S.item()),
    }
    pointwise: dict[str, np.ndarray] = {}
    with torch.no_grad():
        I_X1Y = main_lsmi.get_mutual_info(loader, discriminators[0], modality="modality_1", cfg=cfg)
        I_X2Y = main_lsmi.get_mutual_info(loader, discriminators[1], modality="modality_2", cfg=cfg)
        I_X12Y = main_lsmi.get_mutual_info(loader, discriminators[2], modality="modality_12", cfg=cfg)
        H_X1 = main_lsmi.get_entropy(loader, entropies[0], modality="modality_1", cfg=cfg)
        H_X2 = main_lsmi.get_entropy(loader, entropies[1], modality="modality_2", cfg=cfg)
    for key, tensor in (
        ("I_X1Y", I_X1Y),
        ("I_X2Y", I_X2Y),
        ("I_X12Y", I_X12Y),
        ("H_X1", H_X1),
        ("H_X2", H_X2),
    ):
        pointwise[key] = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)
    r_plus = np.minimum(pointwise["H_X1"], pointwise["H_X2"])
    r_minus = np.minimum(pointwise["H_X1"] - pointwise["I_X1Y"], pointwise["H_X2"] - pointwise["I_X2Y"])
    r_pre = r_plus - r_minus
    u1_pre = pointwise["I_X1Y"] - r_pre
    u2_pre = pointwise["I_X2Y"] - r_pre
    s_pre = pointwise["I_X12Y"] - r_pre - u1_pre - u2_pre
    r, u1, u2, s = _rus_adjust_np(r_pre, u1_pre, u2_pre, s_pre)
    recomputed = {
        "R": float(r.mean()),
        "U1": float(u1.mean()),
        "U2": float(u2.mean()),
        "S": float(s.mean()),
    }
    max_diff = float(max(abs(recomputed[k] - estimates[k]) for k in ("R", "U1", "U2", "S")))
    sum_identity_error = float(abs((r.mean() + u1.mean() + u2.mean() + s.mean()) - float(pointwise["I_X12Y"].mean())))
    identity = {
        "returned_means": estimates,
        "independent_recomputed_means": recomputed,
        "sum_identity_error": sum_identity_error,
        "independent_vs_returned_max_abs_diff": max_diff,
        "identity_tolerance": common.LSMI_IDENTITY_TOL,
        "ok": bool(sum_identity_error <= common.LSMI_IDENTITY_TOL and max_diff <= common.LSMI_IDENTITY_TOL),
    }
    pointwise_all = dict(pointwise)
    pointwise_all.update({
        "r_pre": r_pre, "u1_pre": u1_pre, "u2_pre": u2_pre, "s_pre": s_pre,
        "r_adj": r, "u1_adj": u1, "u2_adj": u2, "s_adj": s,
    })
    return {
        "estimates": estimates,
        "estimates_bits": {k: float(v / LN2) for k, v in estimates.items()},
        "pointwise": pointwise_all,
        "identity_check": identity,
        "official_lsmi_stdout": buf.getvalue(),
    }


def _parse_entropy_losses(text: str) -> list[float]:
    return [float(m.group(1)) for m in re.finditer(r"Loss:\s*([0-9.eE+-]+)", text)]


def _fit_and_evaluate_seed(
    mods: dict[str, Any],
    seed: int,
    data_by_role: dict[str, dict[str, np.ndarray]],
    roles_order: list[str],
    *,
    input_size_1: int,
    input_size_2: int,
    n_classes: int,
    embed_size: int,
    batch_size: int,
    disc_epochs: int,
    ent_epochs: int,
) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    utils = mods["utils"]
    torch.set_num_threads(1)
    loaders = {role: _make_loader(utils, data_by_role[role], batch_size) for role in roles_order}
    train_role = roles_order[0]
    train_loader = loaders[train_role]
    # Initial 0-epoch official discriminator metrics under same seed (as E0 qualification).
    utils.setup_seed(int(seed))
    init_models = main_lsmi.obtain_discriminator(_Cfg(seed, 0, 0, input_size_1, input_size_2, n_classes, batch_size, embed_size), train_loader=train_loader)
    initial_metrics_train = _ce_and_acc(init_models, train_loader)
    # Formal training via official functions unchanged.
    utils.setup_seed(int(seed))
    cfg = _Cfg(seed, disc_epochs, ent_epochs, input_size_1, input_size_2, n_classes, batch_size, embed_size)
    buf_disc = io.StringIO()
    with contextlib.redirect_stdout(buf_disc):
        discriminators = main_lsmi.obtain_discriminator(cfg, train_loader=train_loader)
    final_metrics = {role: _ce_and_acc(discriminators, loaders[role]) for role in roles_order}
    buf_ent = io.StringIO()
    with contextlib.redirect_stdout(buf_ent):
        entropies = main_lsmi.obtain_entropy_estimator(cfg, train_loader=train_loader)
    ent_text = buf_ent.getvalue()
    entropy_losses = _parse_entropy_losses(ent_text)
    state_hash_pre = hashlib.sha256((_state_hash(discriminators) + ":" + _state_hash(entropies)).encode()).hexdigest()
    role_results: dict[str, Any] = {}
    pointwise_arrays: dict[str, np.ndarray] = {}
    for role in roles_order:
        res = _split_estimate(main_lsmi, loaders[role], discriminators, entropies, cfg)
        pw = res.pop("pointwise")
        role_results[role] = res
        for key, arr in pw.items():
            pointwise_arrays[f"{role}__{key}"] = np.asarray(arr, dtype=np.float64)
    state_hash_post = hashlib.sha256((_state_hash(discriminators) + ":" + _state_hash(entropies)).encode()).hexdigest()
    return {
        "seed": int(seed),
        "train_role": train_role,
        "roles_order": list(roles_order),
        "config": {
            "input_size_1": int(input_size_1),
            "input_size_2": int(input_size_2),
            "embed_size": int(embed_size),
            "n_classes": int(n_classes),
            "batch_size": int(batch_size),
            "num_epochs_discriminator": int(disc_epochs),
            "num_epochs_entropy_estimator": int(ent_epochs),
            "device": "cpu",
            "threads": 1,
            "shuffle": False,
            "num_workers": 0,
            "dtype": "float32",
        },
        "initial_metrics_train": initial_metrics_train,
        "final_metrics": final_metrics,
        "entropy_epoch_losses": entropy_losses,
        "role_results": role_results,
        "pointwise_arrays": pointwise_arrays,
        "state_hash_pre_eval": state_hash_pre,
        "state_hash_post_eval": state_hash_post,
        "state_unchanged_across_heldout_eval": bool(state_hash_pre == state_hash_post),
        "official_discriminator_stdout": buf_disc.getvalue(),
        "official_entropy_stdout": ent_text,
        "discriminators": discriminators,
        "entropies": entropies,
    }


def _units_probe(mods: dict[str, Any]) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    utils = mods["utils"]
    # Deterministic perfect 2-class Y=X1 loader; official get_mutual_info must return ~ln2 (nats), not 1.0.
    x = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    ds = utils.feature_dataset(torch.from_numpy(x), torch.from_numpy(x.copy()), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    class FakeModel(nn.Module):
        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return torch.stack([20.0 * z[:, 0], 20.0 * z[:, 1]], dim=1)
    cfg = _Cfg(0, 0, 0, 2, 2, 2, 4, 8)
    val = main_lsmi.get_mutual_info(loader, FakeModel(), modality="modality_1", cfg=cfg)
    mean = float(val.mean().item())
    return {
        "perfect_deterministic_2class_get_mutual_info_mean": mean,
        "ln2_nats": LN2,
        "abs_diff_vs_ln2": float(abs(mean - LN2)),
        "abs_diff_vs_one_bit_numeric_1p0": float(abs(mean - 1.0)),
        "natural_log_nats_verified": bool(abs(mean - LN2) <= 1e-5 and abs(mean - 1.0) > 0.1),
    }


def _rus_probe(mods: dict[str, Any]) -> dict[str, Any]:
    main_lsmi = mods["main_lsmi"]
    cases = [
        ([-0.5, 0.2], [0.1, 0.1], [0.2, 0.2], [-0.1, 0.4]),
        ([0.1, 0.2], [-0.3, 0.1], [0.05, 0.05], [0.2, 0.3]),
        ([0.1, 0.2], [0.2, 0.3], [0.1, 0.4], [0.0, 0.1]),
    ]
    recs = []
    for i, (r, u1, u2, s) in enumerate(cases):
        to = lambda v: torch.tensor(v, dtype=torch.float64)
        rr, uu1, uu2, ss = main_lsmi.RUS_adjustment([to(r), to(u1), to(u2), to(s)])
        ours = _rus_adjust_np(np.asarray(r), np.asarray(u1), np.asarray(u2), np.asarray(s))
        max_diff = float(max(np.max(np.abs(rr.numpy() - ours[0])), np.max(np.abs(uu1.numpy() - ours[1])), np.max(np.abs(uu2.numpy() - ours[2])), np.max(np.abs(ss.numpy() - ours[3]))))
        sum_err = float(abs((rr + uu1 + uu2 + ss).mean().item() - (to(r) + to(u1) + to(u2) + to(s)).mean().item()))
        ru1_err = float(abs((rr + uu1).mean().item() - (to(r) + to(u1)).mean().item()))
        ru2_err = float(abs((rr + uu2).mean().item() - (to(r) + to(u2)).mean().item()))
        recs.append({"case": i, "max_abs_diff_vs_independent": max_diff, "sum_preservation_error": sum_err, "r_plus_u1_preservation_error": ru1_err, "r_plus_u2_preservation_error": ru2_err})
    ok = all(x["max_abs_diff_vs_independent"] <= 1e-6 and x["sum_preservation_error"] <= 1e-6 and x["r_plus_u1_preservation_error"] <= 1e-6 and x["r_plus_u2_preservation_error"] <= 1e-6 for x in recs)
    return {"cases": recs, "ok": bool(ok)}


def _compare_controls_to_e0(controls: dict[str, Any], e0_ref: dict[str, Any]) -> dict[str, Any]:
    ref_runs = e0_ref["runs"]
    diffs = {}
    max_diff = 0.0
    data_hashes_ok = True
    errors = []
    for key, new_r in controls.items():
        old = ref_runs.get(key)
        if old is None:
            errors.append({"key": key, "detail": "missing in E0 reference"})
            continue
        if new_r["data_train_sha256"] != old.get("data_train_sha256"):
            data_hashes_ok = False
            errors.append({"key": key, "detail": "train data hash mismatch vs E0 reference"})
        dkey = {}
        for split in ("train", "val"):
            for comp in ("R", "U1", "U2", "S"):
                dd = abs(float(new_r["estimates"][split]["nats"][comp]) - float(old["estimates"][split][comp]))
                dkey[f"{split}.{comp}"] = dd
                max_diff = max(max_diff, dd)
                if dd > common.LSMI_E0_CONTROL_TOL:
                    errors.append({"key": key, "field": f"{split}.{comp}", "abs_diff": dd})
        diffs[key] = dkey
    return {
        "n_controls": len(controls),
        "max_abs_diff_vs_e0_reference": float(max_diff),
        "tolerance": common.LSMI_E0_CONTROL_TOL,
        "train_data_hashes_match_e0": bool(data_hashes_ok),
        "errors": errors,
        "all_control_reference_checks_ok": bool(len(errors) == 0 and len(controls) == 30 and max_diff <= common.LSMI_E0_CONTROL_TOL),
        "per_control_abs_diffs": diffs,
    }


def _run_controls(mods: dict[str, Any], e0_ref: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    controls: dict[str, Any] = {}
    control_arrays: dict[str, np.ndarray] = {}
    all_finite = True
    all_identity = True
    max_identity_diff = 0.0
    max_sum_identity_err = 0.0
    negative_component_count = 0
    joint_ce_ok = True
    entropy_loss_ok = True
    for regime, p1 in FIXTURES.items():
        for n_train in common.LSMI_E0_CONTROL_SIZES:
            for seed in common.LSMI_E0_CONTROL_SEEDS:
                key = f"{regime}__n{n_train}__s{seed}"
                train_data = _sample_bitwise(p1, int(n_train), common.LSMI_CONTROL_TRAIN_SEED_BASE + int(seed))
                val_data = _sample_bitwise(p1, int(common.LSMI_E0_CONTROL_VAL_SIZE), int(common.LSMI_E0_CONTROL_VAL_SEED_BASE) + int(seed))
                out = _fit_and_evaluate_seed(
                    mods,
                    int(seed),
                    {"train": train_data, "val": val_data},
                    ["train", "val"],
                    input_size_1=2,
                    input_size_2=2,
                    n_classes=2,
                    embed_size=int(common.LSMI_E0_CONTROL_EMBED_SIZE),
                    batch_size=int(common.LSMI_E0_CONTROL_BATCH_SIZE),
                    disc_epochs=int(common.LSMI_E0_CONTROL_DISC_EPOCHS),
                    ent_epochs=int(common.LSMI_E0_CONTROL_ENT_EPOCHS),
                )
                data_sha = hashlib.sha256(train_data["a"].tobytes() + train_data["b"].tobytes() + train_data["y"].tobytes()).hexdigest()
                est = {split: {"nats": out["role_results"][split]["estimates"], "bits": out["role_results"][split]["estimates_bits"]} for split in ("train", "val")}
                finite_run = bool(
                    all(np.isfinite(v) for split in est.values() for v in split["nats"].values())
                    and all(np.all(np.isfinite(arr)) for arr in out["pointwise_arrays"].values())
                    and np.all(np.isfinite(out["entropy_epoch_losses"]))
                )
                all_finite = all_finite and finite_run
                for split in ("train", "val"):
                    ic = out["role_results"][split]["identity_check"]
                    all_identity = all_identity and bool(ic["ok"])
                    max_identity_diff = max(max_identity_diff, float(ic["independent_vs_returned_max_abs_diff"]))
                    max_sum_identity_err = max(max_sum_identity_err, float(ic["sum_identity_error"]))
                    for comp in ("R", "U1", "U2", "S"):
                        if float(est[split]["nats"][comp]) < 0.0:
                            negative_component_count += 1
                init_ce = out["initial_metrics_train"]["ce"]
                fin_ce = out["final_metrics"]["train"]["ce"]
                init_uni = 0.5 * (init_ce["uni1"] + init_ce["uni2"])
                fin_uni = 0.5 * (fin_ce["uni1"] + fin_ce["uni2"])
                c_ok = bool(fin_ce["joint"] <= init_ce["joint"] - common.LSMI_CONVERGENCE_DISC_JOINT_DECREASE_MIN and fin_uni <= init_uni + common.LSMI_CONVERGENCE_DISC_UNI_INCREASE_MAX)
                joint_ce_ok = joint_ce_ok and c_ok
                losses = out["entropy_epoch_losses"]
                e_ok = bool(len(losses) >= 2 and np.all(np.isfinite(losses)) and float(losses[-1]) <= float(losses[0]) + common.LSMI_CONVERGENCE_ENTROPY_FINAL_MINUS_FIRST_MAX)
                entropy_loss_ok = entropy_loss_ok and e_ok
                controls[key] = {
                    "regime": regime,
                    "n_train": int(n_train),
                    "seed": int(seed),
                    "data_train_sha256": data_sha,
                    "estimates": est,
                    "identity_check": {split: out["role_results"][split]["identity_check"] for split in ("train", "val")},
                    "initial_metrics_train": out["initial_metrics_train"],
                    "final_metrics_train": out["final_metrics"]["train"],
                    "final_metrics_val": out["final_metrics"]["val"],
                    "entropy_epoch_losses": losses,
                    "discriminator_ce_convergence_ok": bool(c_ok),
                    "entropy_loss_convergence_ok": bool(e_ok),
                    "state_unchanged": bool(out["state_unchanged_across_heldout_eval"]),
                }
                for role, arr_dict_prefix in (("train", "train"), ("val", "val")):
                    for pkey in ("I_X1Y", "I_X2Y", "I_X12Y", "H_X1", "H_X2", "r_adj", "u1_adj", "u2_adj", "s_adj"):
                        control_arrays[f"{key}__{role}__{pkey}"] = out["pointwise_arrays"][f"{role}__{pkey}"]
    # Determinism repeat: OR, n=64, seed 0, 30/30 epochs
    rep_train = _sample_bitwise(FIXTURES["OR"], 64, common.LSMI_CONTROL_TRAIN_SEED_BASE)
    rep_val = _sample_bitwise(FIXTURES["OR"], common.LSMI_E0_CONTROL_VAL_SIZE, common.LSMI_E0_CONTROL_VAL_SEED_BASE)
    rep = _fit_and_evaluate_seed(
        mods, 0, {"train": rep_train, "val": rep_val}, ["train", "val"],
        input_size_1=2, input_size_2=2, n_classes=2, embed_size=int(common.LSMI_E0_CONTROL_EMBED_SIZE),
        batch_size=int(common.LSMI_E0_CONTROL_BATCH_SIZE), disc_epochs=int(common.LSMI_E0_CONTROL_DISC_EPOCHS),
        ent_epochs=int(common.LSMI_E0_CONTROL_ENT_EPOCHS),
    )
    rep_key = "OR__n64__s0"
    det_diffs = {}
    for split in ("train", "val"):
        for comp in ("R", "U1", "U2", "S"):
            det_diffs[f"{split}.{comp}"] = abs(float(rep["role_results"][split]["estimates"][comp]) - float(controls[rep_key]["estimates"][split]["nats"][comp]))
    max_det = float(max(det_diffs.values()))
    determinism_ok = bool(max_det <= common.LSMI_DETERMINISM_CONTROL_TOL)
    gates = {
        "controls_count_30": bool(len(controls) == 30),
        "all_controls_finite": bool(all_finite),
        "controls_identity_and_recompute_ok": bool(all_identity and max_identity_diff <= common.LSMI_IDENTITY_TOL and max_sum_identity_err <= common.LSMI_IDENTITY_TOL),
        "controls_training_convergence_ok": bool(joint_ce_ok),
        "controls_entropy_loss_convergence_ok": bool(entropy_loss_ok),
        "controls_determinism_repeat_ok": determinism_ok,
        "controls_state_unchanged_eval": bool(all(v["state_unchanged"] for v in controls.values())),
    }
    meta = {"gates": gates, "all_gates_passed": bool(all(gates.values())), "negative_component_count": int(negative_component_count), "max_identity_diff": float(max_identity_diff), "max_sum_identity_error": float(max_sum_identity_err), "determinism": {"repeat_key": rep_key, "abs_diffs": det_diffs, "max_abs_diff": max_det, "ok": determinism_ok}}
    return {"controls": controls, "meta": meta}, control_arrays


def _prepare_standardized_features(stage: Path, a1e1a_root: Path, e0r2_root: Path) -> tuple[Path, dict[str, Any]]:
    feat_receipt_path = PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json"
    if common.sha256_file(feat_receipt_path) != common.EXPECTED_FEATURE_RECEIPT_SHA:
        raise ValueError("A1E1A feature receipt hash mismatch")
    manifest_path = e0r2_root / "role_dataset/protocol_r_role_manifest_private_v1.json"
    if common.sha256_file(manifest_path) != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    feat_receipt = json.loads(feat_receipt_path.read_text(encoding="utf-8"))
    if feat_receipt.get("status") != "FROZEN_512D_FEATURES_EXTRACTED_ALL_PROTOCOL_R_ROLES_VERIFIED":
        raise ValueError("Unexpected feature receipt status")
    role_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    arrays: dict[str, np.ndarray] = {}
    feat_hashes: dict[str, str] = {}
    for modality in ("video", "audio"):
        for role in common.ROLES:
            info = feat_receipt["results"][modality]["roles"][role]
            rel = info["feature_file_path_namespace"]
            p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
            if common.sha256_file(p) != info["feature_array_sha256"]:
                raise ValueError(f"Feature array hash mismatch {modality}/{role}")
            arr = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
            if arr.shape != (role_counts[role], 512) or not np.all(np.isfinite(arr)):
                raise ValueError(f"Feature array invalid {modality}/{role}")
            arrays[f"{modality}__{role}"] = arr
            feat_hashes[f"{modality}/{role}"] = info["feature_array_sha256"]
    stats: dict[str, Any] = {}
    std_arrays: dict[str, np.ndarray] = {}
    for modality in ("video", "audio"):
        tr = arrays[f"{modality}__source_train"]
        mean = tr.mean(axis=0)
        std = np.maximum(tr.std(axis=0, ddof=0), common.C3_DISCRETIZATION_STD_FLOOR)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
            raise ValueError(f"Standardization stats invalid {modality}")
        stats[modality] = {
            "mean_sha256": common.sha256_bytes(np.ascontiguousarray(mean, dtype=np.float64).tobytes()),
            "std_sha256": common.sha256_bytes(np.ascontiguousarray(std, dtype=np.float64).tobytes()),
            "std_floor": common.C3_DISCRETIZATION_STD_FLOOR,
            "ddof": 0,
            "fit_role": "source_train",
        }
        std_arrays[f"mean__{modality}"] = mean.astype(np.float64)
        std_arrays[f"std__{modality}"] = std.astype(np.float64)
        for role in common.ROLES:
            z = (arrays[f"{modality}__{role}"] - mean) / std
            z32 = z.astype(np.float32)
            if not np.all(np.isfinite(z32)) or z32.shape != (role_counts[role], 512):
                raise ValueError(f"Standardized feature invalid {modality}/{role}")
            std_arrays[f"{modality}__{role}"] = z32
    out_path = stage / "lsmi_v1/standardized_features_private_v1.npz"
    meta_path = stage / "lsmi_v1/standardized_features_private_v1.json"
    if out_path.exists() or meta_path.exists():
        raise FileExistsError("Refusing to overwrite existing standardized features private artifact")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **std_arrays)
    meta = {
        "schema_version": "paper_a_a1e1c_lsmi_standardized_features_private_v1",
        "status": "SOURCE_TRAIN_ONLY_STANDARDIZED_FEATURES_PREPARED",
        "date": "2026-12-20",
        "base_head": common.BASE_HEAD,
        "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
        "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
        "feature_hashes": feat_hashes,
        "role_counts": role_counts,
        "modality_1_meaning": "video frozen 512-D features",
        "modality_2_meaning": "audio donor-source frozen 512-D features",
        "standardization": "source_train_only_per_feature_mean_std_ddof0_floor_1e-6_to_float32",
        "standardization_stats_hashes": stats,
        "standardized_features_npz_sha256": common.sha256_file(out_path),
        "keys_count": int(len(std_arrays)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["_path"] = str(out_path)
    meta["_meta_path"] = str(meta_path)
    meta["_sha256"] = common.sha256_file(out_path)
    return out_path, meta


def _load_standardized_for_worker(path: Path, expected_sha: str, e0r2_root: Path) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, Any]]:
    got = common.sha256_file(path)
    if got != expected_sha:
        raise ValueError(f"Standardized features hash mismatch: {got} != {expected_sha}")
    z = np.load(path, allow_pickle=False)
    B = common.load_role_arrays()
    role_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    data: dict[str, dict[str, np.ndarray]] = {}
    for role in common.LSMI_EVALUATION_ROLES:
        idx = B["role_indices"][role]
        y = B["target"][idx].astype(np.int64)
        a = np.asarray(z[f"video__{role}"], dtype=np.float32)
        b = np.asarray(z[f"audio__{role}"], dtype=np.float32)
        if a.shape != (role_counts[role], 512) or b.shape != (role_counts[role], 512) or y.shape != (role_counts[role],):
            raise ValueError(f"Standardized role shape mismatch {role}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError(f"Nonfinite standardized features {role}")
        if sorted(set(y.tolist())) != list(range(common.N_CLASSES)):
            raise ValueError(f"Role class coverage incomplete {role}")
        data[role] = {"a": a, "b": b, "y": y}
    return data, {"standardized_features_sha256": got, "role_counts": role_counts, "class_coverage_all_complete": True}


def _run_real_seed_worker(
    mods: dict[str, Any],
    seed: int,
    stage: Path,
    standardized_path: Path,
    expected_standardized_sha: str,
    worker_out_dir: Path,
    e0r2_root: Path,
) -> None:
    data, data_meta = _load_standardized_for_worker(standardized_path, expected_standardized_sha, e0r2_root)
    out = _fit_and_evaluate_seed(
        mods,
        int(seed),
        data,
        list(common.LSMI_EVALUATION_ROLES),
        input_size_1=512,
        input_size_2=512,
        n_classes=7,
        embed_size=int(common.LSMI_CONFIG["embed_size"]),
        batch_size=int(common.LSMI_CONFIG["batch_size"]),
        disc_epochs=int(common.LSMI_CONFIG["num_epochs_discriminator"]),
        ent_epochs=int(common.LSMI_CONFIG["num_epochs_entropy_estimator"]),
    )
    init_ce = out["initial_metrics_train"]["ce"]
    fin_ce = out["final_metrics"]["source_train"]["ce"]
    init_uni = 0.5 * (init_ce["uni1"] + init_ce["uni2"])
    fin_uni = 0.5 * (fin_ce["uni1"] + fin_ce["uni2"])
    disc_conv_ok = bool(fin_ce["joint"] <= init_ce["joint"] - common.LSMI_CONVERGENCE_DISC_JOINT_DECREASE_MIN and fin_uni <= init_uni + common.LSMI_CONVERGENCE_DISC_UNI_INCREASE_MAX)
    losses = out["entropy_epoch_losses"]
    ent_conv_ok = bool(len(losses) >= 2 and np.all(np.isfinite(losses)) and float(losses[-1]) <= float(losses[0]) + common.LSMI_CONVERGENCE_ENTROPY_FINAL_MINUS_FIRST_MAX)
    finite_ok = bool(
        all(np.isfinite(v) for role in common.LSMI_EVALUATION_ROLES for v in out["role_results"][role]["estimates"].values())
        and all(np.all(np.isfinite(arr)) for arr in out["pointwise_arrays"].values())
        and np.all(np.isfinite(losses))
    )
    identity_ok = bool(all(out["role_results"][role]["identity_check"]["ok"] for role in common.LSMI_EVALUATION_ROLES))
    max_id_diff = float(max(out["role_results"][role]["identity_check"]["independent_vs_returned_max_abs_diff"] for role in common.LSMI_EVALUATION_ROLES))
    max_sum_err = float(max(out["role_results"][role]["identity_check"]["sum_identity_error"] for role in common.LSMI_EVALUATION_ROLES))
    negative_counts = {comp: int(sum(1 for role in common.LSMI_EVALUATION_ROLES if float(out["role_results"][role]["estimates"][comp]) < 0.0)) for comp in ("R", "U1", "U2", "S")}
    role_summary = {}
    for role in common.LSMI_EVALUATION_ROLES:
        rr = out["role_results"][role]
        role_summary[role] = {
            "estimates_nats": rr["estimates"],
            "estimates_bits": rr["estimates_bits"],
            "identity_check": rr["identity_check"],
            "official_lsmi_stdout": rr["official_lsmi_stdout"],
            "n_rows": int(len(data[role]["y"])),
        }
    for role in common.LSMI_EVALUATION_ROLES:
        if role in out["final_metrics"]:
            role_summary[role]["final_discriminator_metrics"] = out["final_metrics"][role]
    state_file = worker_out_dir / "state_private_v1.pt"
    pw_file = worker_out_dir / "pointwise_private_v1.npz"
    result_path = worker_out_dir / "result_private_v1.json"
    if any(p.exists() for p in (state_file, pw_file, result_path)):
        raise FileExistsError("Refusing to overwrite existing LSMI worker private artifacts")
    torch.save(
        {
            "schema_version": "paper_a_a1e1c_lsmi_state_private_v1",
            "seed": int(seed),
            "config": out["config"],
            "discriminators_state_dicts": [m.state_dict() for m in out["discriminators"]],
            "entropies_state_dicts": [m.state_dict() for m in out["entropies"]],
            "state_hash_pre_eval": out["state_hash_pre_eval"],
            "state_hash_post_eval": out["state_hash_post_eval"],
        },
        state_file,
    )
    np.savez(pw_file, **out["pointwise_arrays"])
    worker_doc = {
        "schema_version": "paper_a_a1e1c_lsmi_seed_private_v1",
        "status": "REAL_LSMI_SEED_COMPLETED_PENDING_PARENT_AGGREGATION",
        "date": "2026-12-20",
        "base_head": common.BASE_HEAD,
        "seed": int(seed),
        "data_meta": data_meta,
        "config": out["config"],
        "fit_role": "source_train",
        "training_loader_roles": ["source_train"],
        "roles_evaluated_after_fit": list(common.LSMI_EVALUATION_ROLES),
        "source_select_validation_only_no_selection": True,
        "official_code_modified": False,
        "heldout_scoring_supported_without_modification": True,
        "state_hash_pre_eval": out["state_hash_pre_eval"],
        "state_hash_post_eval": out["state_hash_post_eval"],
        "state_unchanged_across_all_role_evaluations": bool(out["state_unchanged_across_heldout_eval"]),
        "initial_metrics_train": out["initial_metrics_train"],
        "final_metrics": out["final_metrics"],
        "entropy_epoch_losses": losses,
        "discriminator_ce_convergence_ok": disc_conv_ok,
        "entropy_loss_convergence_ok": ent_conv_ok,
        "finite_ok": finite_ok,
        "identity_ok": identity_ok,
        "max_identity_diff": max_id_diff,
        "max_sum_identity_error": max_sum_err,
        "negative_component_counts_by_role_seed": negative_counts,
        "role_results": role_summary,
        "negative_components_preserved": True,
        "pointwise_file_sha256": common.sha256_file(pw_file),
        "pointwise_keys_count": int(len(out["pointwise_arrays"])),
        "state_file_sha256": common.sha256_file(state_file),
        "discriminator_stdout_sha256": common.sha256_bytes(out["official_discriminator_stdout"].encode()),
        "entropy_stdout_sha256": common.sha256_bytes(out["official_entropy_stdout"].encode()),
        "units": "natural-log nats; bits=nats/ln2; official get_mutual_info uniform-prior log-score semantics documented (not exact MI)",
        "all_seed_gates_passed": bool(finite_ok and identity_ok and disc_conv_ok and ent_conv_ok and out["state_unchanged_across_heldout_eval"]),
        "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
        "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
        "wall_seconds": None,
        "gpu_hours": 0.0,
    }
    result_path.write_text(json.dumps(common.json_safe(worker_doc), indent=2), encoding="utf-8")
    print(json.dumps({"status": worker_doc["status"], "seed": int(seed), "all_seed_gates_passed": worker_doc["all_seed_gates_passed"]}, indent=2))


def _aggregate_real_seed_summaries(seed_docs: dict[str, Any]) -> dict[str, Any]:
    per_seed = {}
    for s in common.SEEDS:
        doc = seed_docs[str(s)]
        per_seed[str(s)] = {
            "seed": int(s),
            "estimates_by_role_nats": {role: doc["role_results"][role]["estimates_nats"] for role in common.LSMI_EVALUATION_ROLES},
            "estimates_by_role_bits": {role: doc["role_results"][role]["estimates_bits"] for role in common.LSMI_EVALUATION_ROLES},
            "identity_max_abs_diff": float(doc["max_identity_diff"]),
            "identity_sum_error": float(doc["max_sum_identity_error"]),
            "state_unchanged_across_all_role_evaluations": bool(doc["state_unchanged_across_all_role_evaluations"]),
            "discriminator_ce_convergence_ok": bool(doc["discriminator_ce_convergence_ok"]),
            "entropy_loss_convergence_ok": bool(doc["entropy_loss_convergence_ok"]),
            "initial_metrics_train": doc["initial_metrics_train"],
            "final_metrics": doc["final_metrics"],
            "entropy_epoch_losses": doc["entropy_epoch_losses"],
            "negative_component_counts_by_role_seed": doc["negative_component_counts_by_role_seed"],
            "pointwise_file_sha256": doc["pointwise_file_sha256"],
            "state_file_sha256": doc["state_file_sha256"],
            "role_results": doc["role_results"],
            "cpu_seconds_self_worker": doc["cpu_seconds_self"],
            "wall_seconds_worker": doc["wall_seconds"],
        }
    agg: dict[str, Any] = {}
    for role in common.LSMI_EVALUATION_ROLES:
        agg[role] = {}
        for comp in ("R", "U1", "U2", "S"):
            vals_nats = [float(per_seed[str(s)]["estimates_by_role_nats"][role][comp]) for s in common.SEEDS]
            vals_bits = [float(per_seed[str(s)]["estimates_by_role_bits"][role][comp]) for s in common.SEEDS]
            agg[role][comp] = {
                "per_seed_nats": vals_nats,
                "per_seed_bits": vals_bits,
                "mean_nats": float(np.mean(vals_nats)),
                "std_readout_seed_nats": float(np.std(vals_nats)),
                "min_nats": float(np.min(vals_nats)),
                "max_nats": float(np.max(vals_nats)),
                "mean_bits": float(np.mean(vals_bits)),
                "std_readout_seed_bits": float(np.std(vals_bits)),
                "n_negative_seeds": int(sum(1 for v in vals_nats if v < 0.0)),
                "n_positive_seeds": int(sum(1 for v in vals_nats if v > 0.0)),
                "sign_stable": bool(all(v >= 0 for v in vals_nats) or all(v <= 0 for v in vals_nats)),
            }
    return {"per_seed": per_seed, "aggregate_by_role": agg}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_REF_DEFAULT)
    parser.add_argument("--a1e1a-root", type=Path, default=E1A_ROOT_DEFAULT)
    parser.add_argument("--e0r2-root", type=Path, default=common.E0R2_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "lsmi_v1/lsmi_information_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json")
    parser.add_argument("--workers", type=int, default=len(common.SEEDS))
    parser.add_argument("--single-seed", type=int, default=None)
    parser.add_argument("--standardized-features", type=Path, default=None)
    parser.add_argument("--expected-standardized-sha", type=str, default=None)
    parser.add_argument("--worker-output-dir", type=Path, default=None)
    parser.add_argument("--self-test-synthetic", action="store_true")
    parser.add_argument("--self-test-mini-realpath", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        mods = _load_official_modules(Path(args.lsmi_root))
        torch.set_num_threads(1)
        if args.self_test_synthetic:
            e0_pub = json.loads(E0_LSMI_PUBLIC_DEFAULT.read_text(encoding="utf-8"))
            if common.sha256_file(E0_LSMI_PRIVATE_DEFAULT) != e0_pub["private_results_sha256"]:
                raise ValueError("E0 LSMI private reference hash mismatch")
            e0_ref = json.loads(E0_LSMI_PRIVATE_DEFAULT.read_text(encoding="utf-8"))
            units = _units_probe(mods)
            rus = _rus_probe(mods)
            controls_bundle, _ = _run_controls(mods, e0_ref)
            ref_cmp = _compare_controls_to_e0(controls_bundle["controls"], e0_ref)
            print(json.dumps({
                "self_test": "LSMI_SYNTHETIC_CONTROLS_OK" if (ref_cmp["all_control_reference_checks_ok"] and controls_bundle["meta"]["all_gates_passed"] and units["natural_log_nats_verified"] and rus["ok"]) else "LSMI_SYNTHETIC_CONTROLS_FAILED",
                "controls_all_gates_passed": controls_bundle["meta"]["all_gates_passed"],
                "controls_reference_ok": ref_cmp["all_control_reference_checks_ok"],
                "max_abs_diff_vs_e0_reference": ref_cmp["max_abs_diff_vs_e0_reference"],
                "units_ok": units["natural_log_nats_verified"],
                "rus_probe_ok": rus["ok"],
            }, indent=2))
            if not (ref_cmp["all_control_reference_checks_ok"] and controls_bundle["meta"]["all_gates_passed"] and units["natural_log_nats_verified"] and rus["ok"]):
                raise SystemExit(2)
            return
        if args.self_test_mini_realpath:
            rng = np.random.default_rng(0)
            data = {
                "source_train": {"a": rng.normal(size=(32, 512)).astype(np.float32), "b": rng.normal(size=(32, 512)).astype(np.float32), "y": rng.integers(0, 7, size=32, dtype=np.int64)},
                "source_select": {"a": rng.normal(size=(16, 512)).astype(np.float32), "b": rng.normal(size=(16, 512)).astype(np.float32), "y": rng.integers(0, 7, size=16, dtype=np.int64)},
            }
            # Ensure every class present in tiny synthetic labels for shape sanity (does not assert class coverage gate).
            data["source_train"]["y"][:7] = np.arange(7)
            data["source_select"]["y"][:7] = np.arange(7)
            out = _fit_and_evaluate_seed(mods, 0, data, ["source_train", "source_select"], input_size_1=512, input_size_2=512, n_classes=7, embed_size=8, batch_size=16, disc_epochs=1, ent_epochs=1)
            ok = bool(out["state_unchanged_across_heldout_eval"] and all(out["role_results"][r]["identity_check"]["ok"] for r in ("source_train", "source_select")))
            print(json.dumps({
                "self_test": "MINI_512D_REALPATH_OK" if ok else "MINI_512D_REALPATH_FAILED",
                "state_unchanged": out["state_unchanged_across_heldout_eval"],
                "identity_ok": ok,
                "roles": {r: out["role_results"][r]["estimates"] for r in ("source_train", "source_select")},
            }, indent=2))
            if not ok:
                raise SystemExit(2)
            return
        # Worker mode.
        if args.single_seed is not None:
            if args.standardized_features is None or args.expected_standardized_sha is None or args.worker_output_dir is None:
                raise ValueError("Worker mode requires --standardized-features, --expected-standardized-sha, --worker-output-dir")
            common.require_pre_score_freeze(stage)
            seed = int(args.single_seed)
            if seed not in common.SEEDS:
                raise ValueError(f"Invalid seed {seed}")
            w0 = time.time()
            _run_real_seed_worker(mods, seed, stage, args.standardized_features, args.expected_standardized_sha, args.worker_output_dir, args.e0r2_root)
            # Update wall time in worker doc without overwriting other fields.
            rp = args.worker_output_dir / "result_private_v1.json"
            doc = json.loads(rp.read_text(encoding="utf-8"))
            doc["wall_seconds"] = float(time.time() - w0)
            rp.write_text(json.dumps(common.json_safe(doc), indent=2), encoding="utf-8")
            return
        # Formal parent mode.
        freeze = common.require_pre_score_freeze(stage)
        e0_pub = json.loads(E0_LSMI_PUBLIC_DEFAULT.read_text(encoding="utf-8"))
        if common.sha256_file(E0_LSMI_PRIVATE_DEFAULT) != e0_pub["private_results_sha256"]:
            raise ValueError("E0 LSMI private reference hash mismatch")
        if common.sha256_file(E0_LSMI_PUBLIC_DEFAULT) != common.EXPECTED_ADDITIONAL_RECEIPT_SHAS["A1E0_LSMI_QUALIFICATION_RECEIPT.json"]:
            raise ValueError("E0 LSMI public receipt hash mismatch")
        e0_ref = json.loads(E0_LSMI_PRIVATE_DEFAULT.read_text(encoding="utf-8"))
        units = _units_probe(mods)
        rus = _rus_probe(mods)
        if not units["natural_log_nats_verified"] or not rus["ok"]:
            raise RuntimeError(f"LSMI units/RUS probes failed: units={units} rus={rus}")
        controls_bundle, control_arrays = _run_controls(mods, e0_ref)
        ref_cmp = _compare_controls_to_e0(controls_bundle["controls"], e0_ref)
        if not controls_bundle["meta"]["all_gates_passed"] or not ref_cmp["all_control_reference_checks_ok"]:
            raise RuntimeError(f"LSMI synthetic controls failed gates/reference: gates={controls_bundle['meta']['gates']} errors={ref_cmp['errors']}")
        # Prepare standardized features (source_train-only fit).
        std_path, std_meta = _prepare_standardized_features(stage, Path(args.a1e1a_root), Path(args.e0r2_root))
        worker_root = stage / "lsmi_v1/workers_v1"
        worker_root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        procs: dict[int, tuple[subprocess.Popen[str], Path]] = {}
        for s in common.SEEDS:
            wdir = worker_root / f"seed_{s}"
            if wdir.exists() and any(wdir.iterdir()):
                raise FileExistsError(f"Refusing to overwrite existing worker dir: {wdir}")
            wdir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-m", "acmmm.paper_a.a1e1c_lsmi_information",
                "--stage-root", str(stage),
                "--lsmi-root", str(Path(args.lsmi_root)),
                "--e0r2-root", str(Path(args.e0r2_root)),
                "--single-seed", str(s),
                "--standardized-features", str(std_path),
                "--expected-standardized-sha", std_meta["_sha256"],
                "--worker-output-dir", str(wdir),
            ]
            procs[s] = (subprocess.Popen(cmd, cwd=str(WORKTREE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), wdir)
        worker_log_paths = {}
        worker_failure = []
        for s in common.SEEDS:
            proc, wdir = procs[s]
            out_text, _ = proc.communicate()
            lp = common.write_versioned_log(log_root, f"e1c_lsmi_worker_seed_{s}", out_text)
            worker_log_paths[str(s)] = str(lp)
            if proc.returncode != 0:
                worker_failure.append({"seed": s, "returncode": int(proc.returncode), "log": str(lp)})
        if worker_failure:
            raise RuntimeError(f"LSMI worker failures: {worker_failure}")
        seed_docs: dict[str, Any] = {}
        seed_files: dict[str, Any] = {}
        for s in common.SEEDS:
            wdir = worker_root / f"seed_{s}"
            rp = wdir / "result_private_v1.json"
            pw = wdir / "pointwise_private_v1.npz"
            st = wdir / "state_private_v1.pt"
            if not (rp.is_file() and pw.is_file() and st.is_file()):
                raise FileNotFoundError(f"Worker artifacts missing seed {s}")
            doc = json.loads(rp.read_text(encoding="utf-8"))
            if doc.get("status") != "REAL_LSMI_SEED_COMPLETED_PENDING_PARENT_AGGREGATION" or not doc.get("all_seed_gates_passed", False):
                raise RuntimeError(f"Worker seed {s} did not pass all gates")
            if common.sha256_file(pw) != doc["pointwise_file_sha256"] or common.sha256_file(st) != doc["state_file_sha256"]:
                raise ValueError(f"Worker artifact hash mismatch seed {s}")
            seed_docs[str(s)] = doc
            seed_files[str(s)] = {
                "result_private_path": str(rp.relative_to(stage)),
                "result_private_sha256": common.sha256_file(rp),
                "pointwise_private_path": str(pw.relative_to(stage)),
                "pointwise_private_sha256": doc["pointwise_file_sha256"],
                "state_private_path": str(st.relative_to(stage)),
                "state_private_sha256": doc["state_file_sha256"],
                "worker_log_path": worker_log_paths[str(s)],
            }
        agg = _aggregate_real_seed_summaries(seed_docs)
        # All real seeds gates.
        all_real_gates = all(bool(d["all_seed_gates_passed"]) for d in seed_docs.values())
        heldout_supported = all(bool(d["heldout_scoring_supported_without_modification"]) and bool(d["state_unchanged_across_all_role_evaluations"]) and not bool(d["official_code_modified"]) for d in seed_docs.values())
        if not all_real_gates or not heldout_supported:
            raise RuntimeError("Real LSMI seed gates or held-out semantics failed")
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        worker_cpu_sum = float(sum(float(d["cpu_seconds_self"]) for d in seed_docs.values()))
        wall = float(time.time() - t0)
        controls_arrays_path = stage / "lsmi_v1/controls_pointwise_private_v1.npz"
        if controls_arrays_path.exists():
            raise FileExistsError("Refusing to overwrite existing LSMI controls pointwise artifact")
        np.savez(controls_arrays_path, **control_arrays)
        controls_arrays_sha = common.sha256_file(controls_arrays_path)
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing LSMI private results")
        private = {
            "schema_version": "paper_a_a1e1c_lsmi_information_private_v1",
            "status": "OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "official_source_hashes": common.EXPECTED_LSMI_SOURCE_HASHES,
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "hydra": getattr(mods["hydra"], "__version__", None),
                "hydra_file": mods["hydra_file"],
                "no_import_stub": True,
                "device": "cpu",
                "threads": 1,
                "official_code_modified": False,
            },
            "config": {
                "real": common.LSMI_CONFIG,
                "modality_1": "video frozen 512-D features",
                "modality_2": "audio donor-source frozen 512-D features",
                "fit_role": "source_train",
                "validation_role": "source_select (validation only; no checkpoint/epoch/hyperparameter selection)",
                "heldout_scoring_roles": ["source_select", "source_assess", "development_assess"],
                "all_reported_roles": list(common.LSMI_EVALUATION_ROLES),
                "source_train_only_standardization": std_meta,
                "controls": {
                    "regimes": list(FIXTURES.keys()),
                    "sizes": list(common.LSMI_E0_CONTROL_SIZES),
                    "seeds": list(common.LSMI_E0_CONTROL_SEEDS),
                    "val_size": common.LSMI_E0_CONTROL_VAL_SIZE,
                    "val_seed_base": common.LSMI_E0_CONTROL_VAL_SEED_BASE,
                    "train_seed_base": common.LSMI_CONTROL_TRAIN_SEED_BASE,
                    "embed_size": common.LSMI_E0_CONTROL_EMBED_SIZE,
                    "batch_size": common.LSMI_E0_CONTROL_BATCH_SIZE,
                    "discriminator_epochs": common.LSMI_E0_CONTROL_DISC_EPOCHS,
                    "entropy_epochs": common.LSMI_E0_CONTROL_ENT_EPOCHS,
                    "shuffle": False,
                    "num_workers": 0,
                },
                "heldout_scoring_semantics": "official functions unchanged; discriminators/entropy networks fitted on source_train only; evaluation calls model.eval()/torch.no_grad() and state hash unchanged; no refit or selection on held-out roles",
                "units": "natural-log nats; bits=nats/ln2; official get_mutual_info uses log(K)+log softmax(out)[y] uniform-prior log-score semantics (documented caveat, not exact MI); entropy via official MargKernel Gaussian density; RUS adjustment preserved; negative components not clipped",
                "blocker": None,
                "blocker_rule": "if official LSMI could not support held-out scoring semantics without modification, stop subtask and report blocker; not triggered (official LSMI_estimation accepts held-out loader unchanged)",
            },
            "units_probe": units,
            "rus_probe": rus,
            "controls": controls_bundle["controls"],
            "controls_meta": controls_bundle["meta"],
            "controls_reference_comparison": ref_cmp,
            "controls_pointwise_private_sha256": controls_arrays_sha,
            "real_data_meta": std_meta,
            "real_data_per_seed": agg["per_seed"],
            "real_data_aggregate_by_role": agg["aggregate_by_role"],
            "worker_seed_files": seed_files,
            "all_real_seed_gates_passed": bool(all_real_gates),
            "heldout_scoring_semantics_verified": bool(heldout_supported),
            "negative_components_preserved": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "worker_cpu_seconds_reported_sum": worker_cpu_sum,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_lsmi_information_receipt_v1",
            "status": "OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": private["freeze_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "feature_receipt_sha256": common.EXPECTED_FEATURE_RECEIPT_SHA,
            "official_source_hashes": common.EXPECTED_LSMI_SOURCE_HASHES,
            "environment": private["environment"],
            "config": private["config"],
            "units_probe": units,
            "rus_probe": rus,
            "controls_meta": controls_bundle["meta"],
            "controls_reference_comparison": ref_cmp,
            "control_summaries": {
                k: {
                    "regime": v["regime"], "n_train": v["n_train"], "seed": v["seed"],
                    "estimates": v["estimates"], "identity_check": v["identity_check"],
                    "initial_joint_ce": v["initial_metrics_train"]["ce"]["joint"],
                    "final_joint_ce": v["final_metrics_train"]["ce"]["joint"],
                    "entropy_losses": v["entropy_epoch_losses"],
                    "state_unchanged": v["state_unchanged"],
                }
                for k, v in controls_bundle["controls"].items()
            },
            "real_data_meta": std_meta,
            "real_data_per_seed": agg["per_seed"],
            "real_data_aggregate_by_role": agg["aggregate_by_role"],
            "worker_seed_files_public_hashes": {k: {"result_private_sha256": v["result_private_sha256"], "pointwise_private_sha256": v["pointwise_private_sha256"], "state_private_sha256": v["state_private_sha256"]} for k, v in seed_files.items()},
            "all_real_seed_gates_passed": bool(all_real_gates),
            "heldout_scoring_semantics_verified": bool(heldout_supported),
            "negative_components_preserved": True,
            "blocker": None,
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/lsmi_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "worker_cpu_seconds_reported_sum": worker_cpu_sum,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing LSMI public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "e1c_lsmi_information_formal_run",
            json.dumps({
                "status": public["status"],
                "all_real_seed_gates_passed": public["all_real_seed_gates_passed"],
                "heldout_scoring_semantics_verified": public["heldout_scoring_semantics_verified"],
                "controls_reference_ok": ref_cmp["all_control_reference_checks_ok"],
                "max_abs_diff_vs_e0_reference": ref_cmp["max_abs_diff_vs_e0_reference"],
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "cpu_seconds_children": cpu_child,
                "worker_cpu_seconds_reported_sum": worker_cpu_sum,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "all_real_seed_gates_passed": public["all_real_seed_gates_passed"],
            "heldout_scoring_semantics_verified": public["heldout_scoring_semantics_verified"],
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "e1c_lsmi_information_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
