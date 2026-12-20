"""A2-L L1 synthetic qualification of adapted official LSMI paths.

Reuses existing exact PID/LSMI fixtures and preserved E0/E1C official reference:
- units natural-log nats probe and RUS direct probes
- objective fidelity and deterministic sampling/order/class-prior checks
- 30 frozen E0/E1C controls through adapted checkpoint-capturing path (weight_decay=0)
  compared against preserved E0 official reference max diff <=1e-5
- adapted weight_decay>0 / checkpoint-selection path on 5 fixtures x H {16,64}
- representation-compression diagnostic (full / invertible permutation / lossy
  constant collapse) on exact XOR fixture with analytical population references
- reproducibility repeat, state immutability, all hard gates fail-closed.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2l_common as common  # noqa: E402
from acmmm.paper_a import a2l_lsmi_adapters as adapters  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _checkpoint_and_eval(
    mods: dict[str, Any],
    cfg: Any,
    case_id: str,
    data: dict[str, dict[str, np.ndarray]],
    loaders: dict[str, Any],
    disc_states: dict[int, list[Any]],
    ent_states: dict[int, list[Any]],
    state_dir: Path,
    checkpoints: tuple[int, ...],
) -> dict[str, Any]:
    """Save checkpoint state bundles and evaluate source_train/source_select diagnostics."""
    saved: dict[str, Any] = {}
    for e in checkpoints:
        disc_path = state_dir / f"epoch_{e:02d}_discriminators.pt"
        ent_path = state_dir / f"epoch_{e:02d}_entropies.pt"
        saved[str(e)] = {
            "discriminators": adapters.save_state_bundle(
                disc_path, case_id, "discriminators", e, {"D": cfg.input_size_1, "H": cfg.embed_size, "seed": cfg.seed, "wd_meta": "match_parent"}, disc_states[e]
            ),
            "entropies": adapters.save_state_bundle(
                ent_path, case_id, "entropies", e, {"D": cfg.input_size_1, "H": cfg.embed_size, "seed": cfg.seed, "wd_meta": "match_parent"}, ent_states[e]
            ),
        }
    checkpoint_metrics: dict[str, Any] = {}
    for e in checkpoints:
        disc_obj = adapters.load_state_bundle(state_dir / f"epoch_{e:02d}_discriminators.pt")
        ent_obj = adapters.load_state_bundle(state_dir / f"epoch_{e:02d}_entropies.pt")
        d_models, e_models = adapters.build_models_from_state_dicts(mods, cfg, disc_obj["state_dicts"], ent_obj["state_dicts"])
        h_disc_pre = adapters.state_hash_models(d_models)
        h_ent_pre = adapters.state_hash_models(e_models)
        ce_train = adapters.ce_and_acc(d_models, loaders["train"])
        ce_val = adapters.ce_and_acc(d_models, loaders["val"])
        dec_val = adapters.split_estimate(mods["main_lsmi"], loaders["val"], d_models, e_models, cfg)
        h_disc_post = adapters.state_hash_models(d_models)
        h_ent_post = adapters.state_hash_models(e_models)
        state_unchanged = bool(h_disc_pre == h_disc_post == disc_obj["state_hash"] and h_ent_pre == h_ent_post == ent_obj["state_hash"])
        selection_score = float(sum(ce_val["ce"].values()))
        checkpoint_metrics[str(e)] = {
            "epoch": int(e),
            "source_train_metrics": ce_train,
            "source_select_metrics": ce_val,
            "selection_score_sum_ce_nats": selection_score,
            "source_select_estimates_nats": dec_val["estimates"],
            "source_select_estimates_bits": dec_val["estimates_bits"],
            "source_select_identity_check": dec_val["identity_check"],
            "state_unchanged": state_unchanged,
            "state_file_hashes": {
                "discriminators": disc_obj["state_hash"],
                "entropies": ent_obj["state_hash"],
                "discriminators_file_sha256": common.sha256_file(state_dir / f"epoch_{e:02d}_discriminators.pt"),
                "entropies_file_sha256": common.sha256_file(state_dir / f"epoch_{e:02d}_entropies.pt"),
            },
        }
    selected_epoch = min(checkpoints, key=lambda e: (checkpoint_metrics[str(e)]["selection_score_sum_ce_nats"], int(e)))
    # Selected source_train decomposition + epoch30 source_train/val (E0 parity)
    selected_disc = adapters.load_state_bundle(state_dir / f"epoch_{selected_epoch:02d}_discriminators.pt")
    selected_ent = adapters.load_state_bundle(state_dir / f"epoch_{selected_epoch:02d}_entropies.pt")
    sel_d_models, sel_e_models = adapters.build_models_from_state_dicts(mods, cfg, selected_disc["state_dicts"], selected_ent["state_dicts"])
    sel_pre_d = adapters.state_hash_models(sel_d_models)
    sel_pre_e = adapters.state_hash_models(sel_e_models)
    selected_train_dec = adapters.split_estimate(mods["main_lsmi"], loaders["train"], sel_d_models, sel_e_models, cfg)
    selected_val_dec = adapters.split_estimate(mods["main_lsmi"], loaders["val"], sel_d_models, sel_e_models, cfg)
    selected_state_unchanged = bool(
        sel_pre_d == adapters.state_hash_models(sel_d_models) == selected_disc["state_hash"]
        and sel_pre_e == adapters.state_hash_models(sel_e_models) == selected_ent["state_hash"]
    )
    # Epoch 30 full decomposition on train/val (official comparator, E0 parity)
    ep30_disc = adapters.load_state_bundle(state_dir / "epoch_30_discriminators.pt")
    ep30_ent = adapters.load_state_bundle(state_dir / "epoch_30_entropies.pt")
    ep30_d_models, ep30_e_models = adapters.build_models_from_state_dicts(mods, cfg, ep30_disc["state_dicts"], ep30_ent["state_dicts"])
    ep30_pre_d = adapters.state_hash_models(ep30_d_models)
    ep30_pre_e = adapters.state_hash_models(ep30_e_models)
    ep30_train_dec = adapters.split_estimate(mods["main_lsmi"], loaders["train"], ep30_d_models, ep30_e_models, cfg)
    ep30_val_dec = adapters.split_estimate(mods["main_lsmi"], loaders["val"], ep30_d_models, ep30_e_models, cfg)
    ep30_state_unchanged = bool(
        ep30_pre_d == adapters.state_hash_models(ep30_d_models) == ep30_disc["state_hash"]
        and ep30_pre_e == adapters.state_hash_models(ep30_e_models) == ep30_ent["state_hash"]
    )
    # Objective fidelity on epoch30 source_select (check log-score formula vs independent)
    obj_fidelity = adapters.objective_fidelity(mods["main_lsmi"], loaders["val"], ep30_d_models, cfg)
    # Deterministic loader/order/class-prior verification and no-info baselines
    loader_checks = {
        "train": adapters.verify_loader_order(loaders["train"], data["train"]),
        "val": adapters.verify_loader_order(loaders["val"], data["val"]),
    }
    p_train_full = np.zeros(2, dtype=np.float64)
    for k, v in loader_checks["train"]["class_prior"].items():
        p_train_full[int(k)] = float(v)
    noinfo = {}
    for role in ("train", "val"):
        noinfo[role] = {
            "uniform": adapters.noinfo_uniform_baseline_from_loader(loaders[role], cfg.n_classes),
            "prior": adapters.constant_baseline_from_loader(loaders[role], p_train_full, cfg.n_classes),
        }
    all_finite = bool(
        all(
            np.isfinite(v)
            for m in checkpoint_metrics.values()
            for v in list(m["source_select_estimates_nats"].values()) + list(m["source_train_metrics"]["ce"].values()) + list(m["source_select_metrics"]["ce"].values())
        )
        and all(np.isfinite(v) for v in selected_train_dec["estimates"].values())
        and all(np.isfinite(v) for v in selected_val_dec["estimates"].values())
        and all(np.isfinite(v) for v in ep30_train_dec["estimates"].values())
        and all(np.isfinite(v) for v in ep30_val_dec["estimates"].values())
        and all(np.all(np.isfinite(a)) for a in list(selected_train_dec["pointwise"].values()) + list(selected_val_dec["pointwise"].values()) + list(ep30_train_dec["pointwise"].values()) + list(ep30_val_dec["pointwise"].values()))
    )
    identity_ok = bool(
        all(m["source_select_identity_check"]["ok"] for m in checkpoint_metrics.values())
        and selected_train_dec["identity_check"]["ok"]
        and selected_val_dec["identity_check"]["ok"]
        and ep30_train_dec["identity_check"]["ok"]
        and ep30_val_dec["identity_check"]["ok"]
    )
    return {
        "case_id": case_id,
        "config": {
            "D": int(cfg.input_size_1),
            "H": int(cfg.embed_size),
            "seed": int(cfg.seed),
            "n_classes": int(cfg.n_classes),
            "batch_size": int(cfg.batch_size),
            "disc_epochs": int(cfg.num_epochs_discriminator),
            "ent_epochs": int(cfg.num_epochs_entropy_estimator),
            "device": "cpu",
            "threads": 1,
            "dtype": "float32",
        },
        "selected_epoch": int(selected_epoch),
        "selected_selection_score_sum_ce_nats": float(checkpoint_metrics[str(selected_epoch)]["selection_score_sum_ce_nats"]),
        "checkpoint_metrics": checkpoint_metrics,
        "selected_epoch_train_estimates_nats": selected_train_dec["estimates"],
        "selected_epoch_train_estimates_bits": selected_train_dec["estimates_bits"],
        "selected_epoch_train_pointwise_means": {k: float(np.mean(v)) for k, v in selected_train_dec["pointwise"].items()},
        "selected_epoch_train_identity": selected_train_dec["identity_check"],
        "selected_epoch_val_estimates_nats": selected_val_dec["estimates"],
        "selected_epoch_val_estimates_bits": selected_val_dec["estimates_bits"],
        "selected_epoch_val_pointwise_means": {k: float(np.mean(v)) for k, v in selected_val_dec["pointwise"].items()},
        "selected_epoch_val_identity": selected_val_dec["identity_check"],
        "epoch30_train_estimates_nats": ep30_train_dec["estimates"],
        "epoch30_train_estimates_bits": ep30_train_dec["estimates_bits"],
        "epoch30_train_pointwise_means": {k: float(np.mean(v)) for k, v in ep30_train_dec["pointwise"].items()},
        "epoch30_train_identity": ep30_train_dec["identity_check"],
        "epoch30_val_estimates_nats": ep30_val_dec["estimates"],
        "epoch30_val_estimates_bits": ep30_val_dec["estimates_bits"],
        "epoch30_val_pointwise_means": {k: float(np.mean(v)) for k, v in ep30_val_dec["pointwise"].items()},
        "epoch30_val_identity": ep30_val_dec["identity_check"],
        "selected_state_unchanged": selected_state_unchanged,
        "epoch30_state_unchanged": ep30_state_unchanged,
        "all_finite": all_finite,
        "identity_ok": identity_ok,
        "objective_fidelity_epoch30_val": obj_fidelity,
        "loader_checks": loader_checks,
        "noinfo_baselines": noinfo,
        "state_files": saved,
    }


def _run_case(
    mods: dict[str, Any],
    *,
    case_id: str,
    data: dict[str, dict[str, np.ndarray]],
    seed: int,
    input_dim: int,
    hidden_dim: int,
    weight_decay: float,
    disc_epochs: int,
    ent_epochs: int,
    checkpoints: tuple[int, ...],
    state_dir: Path,
) -> dict[str, Any]:
    utils = mods["utils"]
    torch.set_num_threads(1)
    cfg = adapters._Cfg(seed, disc_epochs, ent_epochs, input_dim, input_dim, 2, common.BATCH_SIZE, hidden_dim)
    loaders = {role: adapters.make_loader(utils, data[role], common.BATCH_SIZE) for role in ("train", "val")}
    train_bundle = adapters.train_adapted_with_pre_entropy_eval(
        mods, cfg, loaders["train"], loaders, ("train", "val"), checkpoints, float(weight_decay)
    )
    disc_res = train_bundle["disc_res"]
    ent_res = train_bundle["ent_res"]
    out = _checkpoint_and_eval(mods, cfg, case_id, data, loaders, disc_res["states_by_epoch"], ent_res["states_by_epoch"], state_dir, checkpoints)
    out["weight_decay"] = float(weight_decay)
    out["pre_entropy_discriminator_metrics"] = train_bundle["pre_entropy_discriminator_metrics"]
    out["discriminator_epoch_losses"] = disc_res["epoch_losses"]
    out["entropy_epoch_losses"] = ent_res["epoch_losses"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=common.LSMI_REF_DEFAULT)
    parser.add_argument("--synthetic-root", type=Path, default=STAGE_ROOT_DEFAULT / "synthetic_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2L_L1_SYNTHETIC_QUALIFICATION_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_freeze(stage)
        mods = adapters.load_official_modules(Path(args.lsmi_root))
        torch.set_num_threads(1)
        # Verify E0 LSMI reference public/private hashes.
        e0_pub_path = PUBLIC_RECEIPT_DIR / "A1E0_LSMI_QUALIFICATION_RECEIPT.json"
        if common.sha256_file(e0_pub_path) != common.EXPECTED_E0_LSMI_PUBLIC_SHA:
            raise ValueError("E0 LSMI public receipt hash mismatch")
        e0_pub = json.loads(e0_pub_path.read_text(encoding="utf-8"))
        e0_priv_path = common.E0_ROOT_DEFAULT / "reference_v1/lsmi_qualification_private_v1.json"
        if common.sha256_file(e0_priv_path) != e0_pub["private_results_sha256"]:
            raise ValueError("E0 LSMI private reference hash mismatch")
        e0_ref = json.loads(e0_priv_path.read_text(encoding="utf-8"))
        if len(e0_ref["runs"]) != 30:
            raise ValueError("Unexpected E0 reference run count")
        syn_root = Path(args.synthetic_root)
        if syn_root.exists() and any(syn_root.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing synthetic output namespace: {syn_root}")
        syn_root.mkdir(parents=True, exist_ok=True)
        runs_dir = syn_root / "runs"

        units = adapters.units_probe(mods)
        rus = adapters.rus_probe(mods)

        # 1) 30 E0/E1C frozen controls through adapted checkpoint-capturing path.
        controls: dict[str, Any] = {}
        control_parity: dict[str, Any] = {}
        control_max_parity = 0.0
        control_data_hashes_ok = True
        for regime, p1 in common.FIXTURES.items():
            for n_train in common.LSMI_E0_CONTROL_SIZES:
                for seed in common.LSMI_E0_CONTROL_SEEDS:
                    key = f"{regime}__n{n_train}__s{seed}"
                    train_data = adapters.sample_fixture_bitwise(p1, int(n_train), common.LSMI_CONTROL_TRAIN_SEED_BASE + int(seed))
                    val_data = adapters.sample_fixture_bitwise(p1, common.LSMI_E0_CONTROL_VAL_SIZE, common.LSMI_E0_CONTROL_VAL_SEED_BASE + int(seed))
                    data = {"train": train_data, "val": val_data}
                    out = _run_case(
                        mods,
                        case_id=key,
                        data=data,
                        seed=int(seed),
                        input_dim=2,
                        hidden_dim=common.LSMI_E0_CONTROL_EMBED_SIZE,
                        weight_decay=0.0,
                        disc_epochs=common.LSMI_E0_CONTROL_DISC_EPOCHS,
                        ent_epochs=common.LSMI_E0_CONTROL_ENT_EPOCHS,
                        checkpoints=common.CHECKPOINT_EPOCHS,
                        state_dir=runs_dir / key,
                    )
                    data_sha = common.sha256_bytes(train_data["a"].tobytes() + train_data["b"].tobytes() + train_data["y"].tobytes())
                    ref = e0_ref["runs"][key]
                    if data_sha != ref.get("data_train_sha256"):
                        control_data_hashes_ok = False
                    p_diffs = {}
                    for split in ("train", "val"):
                        est_src = out[f"epoch30_{split}_estimates_nats"]
                        for comp in ("R", "U1", "U2", "S"):
                            dd = abs(float(est_src[comp]) - float(ref["estimates"][split][comp]))
                            p_diffs[f"{split}.{comp}"] = dd
                            control_max_parity = max(control_max_parity, dd)
                    control_parity[key] = {
                        "data_train_sha256": data_sha,
                        "data_train_sha_matches_e0": bool(data_sha == ref.get("data_train_sha256")),
                        "abs_diffs_vs_e0_epoch30": p_diffs,
                        "max_abs_diff_vs_e0": float(max(p_diffs.values())),
                    }
                    controls[key] = out

        # 2) Adapted weight_decay>0 / checkpoint-selection path on 5 fixtures x H {16,64}.
        adapted: dict[str, Any] = {}
        for regime, p1 in common.FIXTURES.items():
            train_data = adapters.sample_fixture_bitwise(p1, 256, common.LSMI_CONTROL_TRAIN_SEED_BASE)
            val_data = adapters.sample_fixture_bitwise(p1, common.LSMI_E0_CONTROL_VAL_SIZE, common.LSMI_E0_CONTROL_VAL_SEED_BASE)
            for H in (16, 64):
                key = f"adapted__{regime}__H{H}__wd0p01__s0"
                adapted[key] = _run_case(
                    mods,
                    case_id=key,
                    data={"train": train_data, "val": val_data},
                    seed=0,
                    input_dim=2,
                    hidden_dim=H,
                    weight_decay=0.01,
                    disc_epochs=30,
                    ent_epochs=30,
                    checkpoints=common.CHECKPOINT_EPOCHS,
                    state_dir=runs_dir / key,
                )

        # 3) Representation-compression population-vs-estimation diagnostic (exact XOR).
        compression: dict[str, Any] = {}
        compression_configs = {
            "full": "original 2-D one-hot binary features",
            "invertible_permutation": "both modalities columns swapped [col1,col0]",
            "lossy_collapse": "both modalities mapped to constant [0.5,0.5]",
        }
        for n_train in (64, 256):
            for seed in (0, 1, 2):
                base_train = adapters.sample_fixture_bitwise(common.FIXTURES["XOR"], n_train, common.LSMI_CONTROL_TRAIN_SEED_BASE + seed)
                base_val = adapters.sample_fixture_bitwise(common.FIXTURES["XOR"], common.LSMI_E0_CONTROL_VAL_SIZE, common.LSMI_E0_CONTROL_VAL_SEED_BASE + seed)
                for rep_name in ("full", "invertible_permutation", "lossy_collapse"):
                    key = f"compression__XOR__{rep_name}__n{n_train}__s{seed}"
                    def transform(d: dict[str, np.ndarray], rep: str) -> dict[str, np.ndarray]:
                        a = np.ascontiguousarray(d["a"], dtype=np.float32).copy()
                        b = np.ascontiguousarray(d["b"], dtype=np.float32).copy()
                        if rep == "full":
                            pass
                        elif rep == "invertible_permutation":
                            a = np.ascontiguousarray(a[:, ::-1])
                            b = np.ascontiguousarray(b[:, ::-1])
                        elif rep == "lossy_collapse":
                            a = np.full_like(a, 0.5)
                            b = np.full_like(b, 0.5)
                        else:
                            raise ValueError(rep)
                        out = dict(d)
                        out["a"] = a
                        out["b"] = b
                        return out
                    data = {"train": transform(base_train, rep_name), "val": transform(base_val, rep_name)}
                    out = _run_case(
                        mods,
                        case_id=key,
                        data=data,
                        seed=seed,
                        input_dim=2,
                        hidden_dim=64,
                        weight_decay=0.0,
                        disc_epochs=30,
                        ent_epochs=30,
                        checkpoints=common.CHECKPOINT_EPOCHS,
                        state_dir=runs_dir / key,
                    )
                    out["representation"] = rep_name
                    out["n_train"] = int(n_train)
                    out["seed_cfg"] = int(seed)
                    compression[key] = out

        # 4) Determinism repeat: repeat OR n64 seed0 control through same adapted path; no new state dir? store under repeat.
        rep_train = adapters.sample_fixture_bitwise(common.FIXTURES["OR"], 64, common.LSMI_CONTROL_TRAIN_SEED_BASE)
        rep_val = adapters.sample_fixture_bitwise(common.FIXTURES["OR"], common.LSMI_E0_CONTROL_VAL_SIZE, common.LSMI_E0_CONTROL_VAL_SEED_BASE)
        repeat = _run_case(
            mods,
            case_id="determinism_repeat__OR__n64__s0",
            data={"train": rep_train, "val": rep_val},
            seed=0,
            input_dim=2,
            hidden_dim=64,
            weight_decay=0.0,
            disc_epochs=30,
            ent_epochs=30,
            checkpoints=common.CHECKPOINT_EPOCHS,
            state_dir=runs_dir / "determinism_repeat__OR__n64__s0",
        )
        det_diffs = {}
        for split in ("train", "val"):
            for comp in ("R", "U1", "U2", "S"):
                det_diffs[f"{split}.{comp}"] = abs(
                    float(repeat[f"epoch30_{split}_estimates_nats"][comp])
                    - float(controls["OR__n64__s0"][f"epoch30_{split}_estimates_nats"][comp])
                )
        det_max = float(max(det_diffs.values()))

        # Gates.
        def all_cases_finite(cases: dict[str, dict[str, Any]]) -> bool:
            return all(v["all_finite"] for v in cases.values())

        def all_cases_identity(cases: dict[str, dict[str, Any]]) -> bool:
            return all(v["identity_ok"] for v in cases.values())

        def all_cases_state(cases: dict[str, dict[str, Any]]) -> bool:
            return all(v["selected_state_unchanged"] and v["epoch30_state_unchanged"] for v in cases.values())

        def all_obj_fidelity(cases: dict[str, dict[str, Any]]) -> bool:
            return all(v["objective_fidelity_epoch30_val"]["all_ok"] for v in cases.values())

        # Compression summary exact population references.
        exact_ref = {
            "full": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": common.LN2},
            "invertible_permutation": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": common.LN2},
            "lossy_collapse": {"I_X1Y": 0.0, "I_X2Y": 0.0, "I_X12Y": 0.0},
        }
        compression_summary: dict[str, Any] = {}
        for rep_name in ("full", "invertible_permutation", "lossy_collapse"):
            per_key = {}
            for n_train in (64, 256):
                vals = []
                for seed in (0, 1, 2):
                    key = f"compression__XOR__{rep_name}__n{n_train}__s{seed}"
                    c = compression[key]
                    # Use epoch30 source_train estimates (varying N=64/256) and pointwise MI means.
                    pm = c["epoch30_train_pointwise_means"]
                    entry = {
                        "selected_epoch": c["selected_epoch"],
                        "epoch30_returns": c["epoch30_train_estimates_nats"],
                        "epoch30_mi_proxy_means": {
                            "I_X1Y": float(pm["I_X1Y"]),
                            "I_X2Y": float(pm["I_X2Y"]),
                            "I_X12Y": float(pm["I_X12Y"]),
                        },
                        "identity_ok": c["identity_ok"],
                    }
                    per_key[key] = entry
                    vals.append(entry)
                for mi in ("I_X1Y", "I_X2Y", "I_X12Y"):
                    errs = [abs(float(v["epoch30_mi_proxy_means"][mi]) - exact_ref[rep_name][mi]) for v in vals]
                    compression_summary.setdefault(rep_name, {}).setdefault(str(n_train), {})[f"{mi}_mae_vs_exact"] = float(np.mean(errs))
                    compression_summary[rep_name][str(n_train)][f"{mi}_mean_estimate"] = float(np.mean([float(v["epoch30_mi_proxy_means"][mi]) for v in vals]))
            compression_summary[rep_name]["per_run"] = per_key
            for mi in ("I_X1Y", "I_X2Y", "I_X12Y"):
                compression_summary[rep_name][f"exact_population_{mi}"] = exact_ref[rep_name][mi]
        gates = {
            "official_source_hashes_ok": True,
            "units_probe_ok": bool(units["natural_log_nats_verified"]),
            "rus_probe_ok": bool(rus["ok"]),
            "controls_count_30": bool(len(controls) == 30),
            "controls_finite": all_cases_finite(controls),
            "controls_identity_ok": all_cases_identity(controls),
            "controls_state_unchanged": all_cases_state(controls),
            "controls_objective_fidelity_ok": all_obj_fidelity(controls),
            "controls_data_hashes_match_e0": bool(control_data_hashes_ok),
            "controls_e0_epoch30_max_diff_within_tol": bool(control_max_parity <= common.E0_CONTROL_TOL),
            "adapted_runs_count_10": bool(len(adapted) == 10),
            "adapted_runs_finite": all_cases_finite(adapted),
            "adapted_runs_identity_ok": all_cases_identity(adapted),
            "adapted_runs_state_unchanged": all_cases_state(adapted),
            "adapted_runs_objective_fidelity_ok": all_obj_fidelity(adapted),
            "compression_runs_count_18": bool(len(compression) == 18),
            "compression_runs_finite": all_cases_finite(compression),
            "compression_runs_identity_ok": all_cases_identity(compression),
            "compression_runs_state_unchanged": all_cases_state(compression),
            "compression_runs_objective_fidelity_ok": all_obj_fidelity(compression),
            "determinism_repeat_ok": bool(det_max <= common.DETERMINISM_TOL),
        }
        all_gates_pass = bool(all(gates.values()))
        status = "A2L_L1_SYNTHETIC_QUALIFICATION_PASSED" if all_gates_pass else "A2L_L1_SYNTHETIC_QUALIFICATION_FAILED_STOP"
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        private = {
            "schema_version": "paper_a_a2l_l1_synthetic_private_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2L_L0_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "official_source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "units_probe": units,
            "rus_probe": rus,
            "controls_parity": control_parity,
            "controls_max_abs_diff_vs_e0_epoch30_nats": float(control_max_parity),
            "controls": controls,
            "adapted": adapted,
            "compression": compression,
            "compression_summary": compression_summary,
            "determinism_repeat": {"max_abs_diff_nats": det_max, "abs_diffs": det_diffs, "ok": bool(det_max <= common.DETERMINISM_TOL), "repeat_case": repeat},
            "gates": gates,
            "all_gates_passed": all_gates_pass,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        priv_path = syn_root / "synthetic_qualification_private_v1.json"
        if priv_path.exists():
            raise FileExistsError("Refusing to overwrite existing synthetic private result")
        priv_path.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        pub = {
            "schema_version": "paper_a_a2l_l1_synthetic_receipt_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "official_source_hashes": dict(common.EXPECTED_LSMI_SOURCE_HASHES),
            "units_probe": units,
            "rus_probe": rus,
            "controls_count": len(controls),
            "controls_max_abs_diff_vs_e0_epoch30_nats": float(control_max_parity),
            "controls_parity_all_within_tol": bool(control_max_parity <= common.E0_CONTROL_TOL),
            "controls_data_hashes_match_e0": bool(control_data_hashes_ok),
            "controls_parity": control_parity,
            "adapted_runs_count": len(adapted),
            "compression_runs_count": len(compression),
            "adapted_per_run_summary": {
                k: {
                    "selected_epoch": v["selected_epoch"],
                    "selected_selection_score_sum_ce_nats": v["selected_selection_score_sum_ce_nats"],
                    "selected_epoch_val_estimates_nats": v["selected_epoch_val_estimates_nats"],
                    "epoch30_val_estimates_nats": v["epoch30_val_estimates_nats"],
                    "weight_decay": v["weight_decay"],
                    "H": v["config"]["H"],
                    "all_finite": v["all_finite"],
                    "identity_ok": v["identity_ok"],
                    "state_unchanged": bool(v["selected_state_unchanged"] and v["epoch30_state_unchanged"]),
                }
                for k, v in adapted.items()
            },
            "compression_summary": {
                rep: {
                    "exact_population_I_X1Y": compression_summary[rep]["exact_population_I_X1Y"],
                    "exact_population_I_X2Y": compression_summary[rep]["exact_population_I_X2Y"],
                    "exact_population_I_X12Y": compression_summary[rep]["exact_population_I_X12Y"],
                    "N64": {k: v for k, v in compression_summary[rep]["64"].items()},
                    "N256": {k: v for k, v in compression_summary[rep]["256"].items()},
                }
                for rep in ("full", "invertible_permutation", "lossy_collapse")
            },
            "determinism_repeat": {"max_abs_diff_nats": det_max, "abs_diffs": det_diffs, "ok": bool(det_max <= common.DETERMINISM_TOL)},
            "gates": gates,
            "all_gates_passed": all_gates_pass,
            "private_results_sha256": common.sha256_file(priv_path),
            "private_artifact_namespace": "acmmm-data/paper_a-a2l/synthetic_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing L1 public receipt")
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(common.json_safe(pub), indent=2), encoding="utf-8")
        log = common.write_versioned_log(log_root, "a2l_synthetic_qualification_formal_run", json.dumps({
            "status": status,
            "all_gates_passed": all_gates_pass,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": pub["private_results_sha256"],
            "controls_max_abs_diff_vs_e0_epoch30_nats": float(control_max_parity),
            "determinism_repeat_max_diff_nats": det_max,
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "gates": gates,
        }, indent=2))
        print(json.dumps({
            "status": status,
            "all_gates_passed": all_gates_pass,
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "private_results_sha256": pub["private_results_sha256"],
            "controls_max_abs_diff_vs_e0_epoch30_nats": float(control_max_parity),
            "determinism_repeat_max_diff_nats": det_max,
            "cpu_seconds_self": cpu_self,
            "wall_seconds": wall,
            "log": str(log),
        }, indent=2))
        if not all_gates_pass:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        p = common.write_versioned_log(log_root, "a2l_synthetic_qualification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
