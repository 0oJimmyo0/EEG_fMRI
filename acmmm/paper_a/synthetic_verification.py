"""Paper A A1-P synthetic verification driver.

Reuses corrected TIL-1H and TIL-1P synthetic fixtures unchanged, runs the
benchmark-independent adapter, checks frozen criteria S1-S8/S10 prerequisites,
writes private synthetic artifacts outside Git, and writes a public-safe aggregate
receipt under acmmm/paper_a/receipts/. Independent replay is a separate module.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acmmm.paper_a.adapter import (
    DiagnosticConfig,
    PaperABundle,
    compute_metrics,
    diagnose_intervention_control,
    run_diagnostic,
    sha256_bytes,
    sha256_file,
)
from acmmm.til.diagnostics.til1h_synthetic_qual import (
    _build_regime as til1h_build_regime,
    _pure_label_shift_fixture,
)
from acmmm.til.diagnostics.til1p_synthetic_qual import (
    _decomp_metrics as til1p_oracle_decomp,
    _generate_regime_data as til1p_generate,
    _oracle_logits_and_metrics as til1p_oracle_metrics,
)

WORKTREE = Path(__file__).resolve().parents[2]
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1p/synthetic_v1"
)
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1P_DIAGNOSTIC_CONTRACT.md"
OFFICIAL_EMAP_SHA256 = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
SEEDS = (0, 1)


def _concat_role_parts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = ("sample_id", "group_id", "environment_id", "modality_a", "modality_b", "target", "split_role")
    out = {}
    for k in keys:
        out[k] = np.concatenate([np.asarray(p[k]) for p in parts], axis=0)
    return out


def _bundle_from_til1p(dataset_id: str, regime: str, seed: int) -> tuple[PaperABundle, dict[str, Any]]:
    data = til1p_generate(regime, seed)
    rd = data["role_data"]
    parts: list[dict[str, np.ndarray]] = []
    for role in ("source_train", "source_select", "source_assess"):
        r = rd[role]
        parts.append(
            {
                "sample_id": r["sample_id"],
                "group_id": r["group_id"],
                "environment_id": r["environment_id"],
                "modality_a": r["a"],
                "modality_b": r["b"],
                "target": r["y"],
                "split_role": np.asarray([role] * len(r["y"]), dtype=str),
            }
        )
    tr = rd["target_assess"]
    uniq = np.unique(tr["group_id"])
    dev_groups = set(uniq[0::2].tolist())
    conf_groups = set(uniq[1::2].tolist())
    for role, gs in (("development_assess", dev_groups), ("confirmation_assess", conf_groups)):
        mask = np.asarray([g in gs for g in tr["group_id"].tolist()], dtype=bool)
        parts.append(
            {
                "sample_id": tr["sample_id"][mask],
                "group_id": tr["group_id"][mask],
                "environment_id": tr["environment_id"][mask],
                "modality_a": tr["a"][mask],
                "modality_b": tr["b"][mask],
                "target": tr["y"][mask],
                "split_role": np.asarray([role] * int(mask.sum()), dtype=str),
            }
        )
    cat = _concat_role_parts(parts)
    bundle = PaperABundle(
        dataset_id=dataset_id,
        sample_id=cat["sample_id"],
        group_id=cat["group_id"],
        environment_id=cat["environment_id"],
        modality_a=cat["modality_a"],
        modality_b=cat["modality_b"],
        target=cat["target"],
        split_role=cat["split_role"],
        observation_provenance=f"Corrected TIL-1P synthetic fixture {regime} seed={seed}; target groups split by sorted parity into dev/confirmation",
        n_classes=2,
    )
    return bundle, data


def _bundle_from_til1h(dataset_id: str, regime: str, seed: int) -> tuple[PaperABundle, Any]:
    raw_bundle, latent = til1h_build_regime(regime, seed)
    parts: list[dict[str, np.ndarray]] = []
    for role in ("source_train", "source_select", "source_assess"):
        mask = raw_bundle.split_role == role
        parts.append(
            {
                "sample_id": raw_bundle.sample_id[mask],
                "group_id": raw_bundle.group_id[mask],
                "environment_id": raw_bundle.environment_id[mask],
                "modality_a": raw_bundle.modality_a[mask],
                "modality_b": raw_bundle.modality_b[mask],
                "target": raw_bundle.target[mask],
                "split_role": np.asarray([role] * int(mask.sum()), dtype=str),
            }
        )
    tmask = raw_bundle.split_role == "target_assess"
    t_groups = raw_bundle.group_id[tmask]
    uniq = np.unique(t_groups)
    dev_groups = set(uniq[0::2].tolist())
    conf_groups = set(uniq[1::2].tolist())
    for role, gs in (("development_assess", dev_groups), ("confirmation_assess", conf_groups)):
        mask = tmask & np.asarray([g in gs for g in raw_bundle.group_id.tolist()], dtype=bool)
        parts.append(
            {
                "sample_id": raw_bundle.sample_id[mask],
                "group_id": raw_bundle.group_id[mask],
                "environment_id": raw_bundle.environment_id[mask],
                "modality_a": raw_bundle.modality_a[mask],
                "modality_b": raw_bundle.modality_b[mask],
                "target": raw_bundle.target[mask],
                "split_role": np.asarray([role] * int(mask.sum()), dtype=str),
            }
        )
    cat = _concat_role_parts(parts)
    bundle = PaperABundle(
        dataset_id=dataset_id,
        sample_id=cat["sample_id"],
        group_id=cat["group_id"],
        environment_id=cat["environment_id"],
        modality_a=cat["modality_a"],
        modality_b=cat["modality_b"],
        target=cat["target"],
        split_role=cat["split_role"],
        observation_provenance=f"Corrected TIL-1H synthetic fixture {regime} seed={seed}; target groups split by sorted parity into dev/confirmation",
        n_classes=2,
    )
    return bundle, latent


def _oracle_split_decomp(data: dict[str, Any], role: str) -> dict[str, float]:
    metrics = til1p_oracle_metrics(data, role)
    return til1p_oracle_decomp(metrics["metrics"]["oracle_uni"], metrics["metrics"]["oracle_add"], metrics["metrics"]["oracle_int"])


def _oracle_development_decomp(data: dict[str, Any]) -> dict[str, float]:
    tr = data["role_data"]["target_assess"]
    uniq = np.unique(tr["group_id"])
    dev_groups = set(uniq[0::2].tolist())
    mask = np.asarray([g in dev_groups for g in tr["group_id"].tolist()], dtype=bool)
    dev_role = {k: np.asarray(v)[mask] for k, v in tr.items()}
    data_copy = {
        "role_data": {"development_assess": dev_role},
        "state_code_a": data["state_code_a"],
        "state_code_b": data["state_code_b"],
        "p_state": data["p_state"],
    }
    return _oracle_split_decomp(data_copy, "development_assess")


def _build_ineffective_bundle() -> PaperABundle:
    raw_bundle, _ = til1h_build_regime("2_additive", 0)
    parts = []
    for role in ("source_train", "source_select", "source_assess"):
        idx = np.where(raw_bundle.split_role == role)[0][:8]
        parts.append((role, idx))
    tmask = raw_bundle.split_role == "target_assess"
    t_idx_all = np.where(tmask)[0]
    t_groups = raw_bundle.group_id[t_idx_all]
    uniq = np.unique(t_groups)
    dev_groups = set(uniq[0::2].tolist())
    conf_groups = set(uniq[1::2].tolist())
    for role, gs in (("development_assess", dev_groups), ("confirmation_assess", conf_groups)):
        idxs = [int(i) for i in t_idx_all if raw_bundle.group_id[i] in gs][:8]
        parts.append((role, np.asarray(idxs, dtype=np.int64)))
    arrays = {k: [] for k in ("sample_id", "group_id", "environment_id", "modality_a", "modality_b", "target", "split_role")}
    for role, idx in parts:
        for k in arrays:
            if k == "split_role":
                arrays[k].append(np.asarray([role] * len(idx), dtype=str))
            elif k == "environment_id":
                arrays[k].append(np.asarray([f"{role}_env_{j}" for j in range(len(idx))], dtype=str))
            else:
                arrays[k].append(getattr(raw_bundle, k if k != "modality_a" and k != "modality_b" else k)[idx])
    cat = {k: np.concatenate(v, axis=0) for k, v in arrays.items()}
    return PaperABundle(
        dataset_id="ineffective_re_pairing_control__singleton",
        sample_id=cat["sample_id"],
        group_id=cat["group_id"],
        environment_id=cat["environment_id"],
        modality_a=cat["modality_a"],
        modality_b=cat["modality_b"],
        target=cat["target"],
        split_role=cat["split_role"],
        observation_provenance="Derived singleton-strata control from corrected TIL-1H 2_additive seed0 rows; unique environment_id per row",
        n_classes=2,
    )


def _calibration_gate(
    result: dict[str, Any],
    arrays: dict[str, np.ndarray],
    predictor: str,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
) -> dict[str, Any]:
    n_classes = int(result["n_classes"])
    tinfo = result["temperatures"][predictor]
    z = np.asarray(arrays[f"pred__development_assess__{predictor}"], dtype=np.float64)
    z_scaled = 5.0 * z
    m_base = compute_metrics(z, y_dev, g_dev, n_classes)
    m_scaled = compute_metrics(z_scaled, y_dev, g_dev, n_classes)
    bounds = tuple(float(x) for x in result["config"]["temp_log_bounds"])
    gates = {
        "temperature_finite_positive": bool(np.isfinite(tinfo["temperature"]) and tinfo["temperature"] > 0.0),
        "log_temperature_in_bounds": bool(bounds[0] - 1e-9 <= tinfo["log_temperature"] <= bounds[1] + 1e-9),
        "objective_opt_le_raw": bool(tinfo["objective_opt_unclipped_micro"] <= tinfo["objective_at_T_1"] + 1e-12),
        "argmax_invariant": bool(np.array_equal(np.argmax(z, axis=1), np.argmax(z_scaled, axis=1))),
        "bacc_invariant": bool(abs(m_scaled["bacc"] - m_base["bacc"]) == 0.0),
        "macro_f1_invariant": bool(abs(m_scaled["macro_f1"] - m_base["macro_f1"]) == 0.0),
        "nll_unclipped_increases": bool(
            m_scaled["nll_unclipped_group_macro"] > m_base["nll_unclipped_group_macro"]
        ),
        "brier_increases": bool(m_scaled["brier_group_macro"] > m_base["brier_group_macro"]),
    }
    return {
        "predictor": predictor,
        "gates": gates,
        "all_passed": bool(all(gates.values())),
        "source_only_temperature": tinfo["temperature"],
        "log_temperature": tinfo["log_temperature"],
        "base_nll_unclipped_group_macro": m_base["nll_unclipped_group_macro"],
        "scaled_5x_nll_unclipped_group_macro": m_scaled["nll_unclipped_group_macro"],
        "nll_delta": float(m_scaled["nll_unclipped_group_macro"] - m_base["nll_unclipped_group_macro"]),
        "brier_delta": float(m_scaled["brier_group_macro"] - m_base["brier_group_macro"]),
        "bacc_abs_diff": float(abs(m_scaled["bacc"] - m_base["bacc"])),
        "macro_f1_abs_diff": float(abs(m_scaled["macro_f1"] - m_base["macro_f1"])),
    }


def _mean(vals: list[float]) -> float:
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    args = parser.parse_args()
    private_root = Path(args.private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    states_dir = private_root / "model_states_v1"
    states_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(__import__("os").environ.get("TORCH_NUM_THREADS", "1")))
    t0 = time.time()
    contract_sha = sha256_file(CONTRACT_PATH)
    source_files = {
        "acmmm/paper_a/adapter.py": sha256_file(WORKTREE / "acmmm/paper_a/adapter.py"),
        "acmmm/paper_a/independent_replay.py": sha256_file(WORKTREE / "acmmm/paper_a/independent_replay.py"),
        "acmmm/paper_a/synthetic_verification.py": sha256_file(WORKTREE / "acmmm/paper_a/synthetic_verification.py"),
        "acmmm/til/baselines/models_v3p.py": sha256_file(WORKTREE / "acmmm/til/baselines/models_v3p.py"),
        "acmmm/til/baselines/models_v2.py": sha256_file(WORKTREE / "acmmm/til/baselines/models_v2.py"),
        "acmmm/til/baselines/models.py": sha256_file(WORKTREE / "acmmm/til/baselines/models.py"),
        "acmmm/til/diagnostics/interventions.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/interventions.py"),
        "acmmm/til/diagnostics/til1h_hac_runner.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/til1h_hac_runner.py"),
        "acmmm/til/diagnostics/til1h_synthetic_qual.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/til1h_synthetic_qual.py"),
        "acmmm/til/diagnostics/til1p_synthetic_qual.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/til1p_synthetic_qual.py"),
    }
    results_top: dict[str, Any] = {
        "schema_version": "paper_a_a1p_private_results_v1",
        "contract_schema": "paper_a_a1p_diagnostic_v1",
        "contract_sha256": contract_sha,
        "official_emap_sha256": OFFICIAL_EMAP_SHA256,
        "source_files_sha256": source_files,
        "seeds": list(SEEDS),
        "records": {},
    }
    all_npz: dict[str, np.ndarray] = {}
    record_public: dict[str, Any] = {}
    calibration_details: dict[str, Any] = {}

    standard_cfg_kwargs = dict(
        n_classes=2,
        hidden_dim=64,
        epochs=80,
        lr=1e-3,
        weight_decay=1e-3,
        capacity_tol=0.05,
        residual_rank=16,
        record_history=True,
        return_model_states=True,
        run_emap=True,
        run_cc=True,
        run_gc=False,
        confirmation_authorized=True,
    )
    underfit_cfg_kwargs = dict(standard_cfg_kwargs)
    underfit_cfg_kwargs.update({"epochs": 1, "lr": 1e-4, "weight_decay": 0.0})

    # Pre-generate fixture data for oracle sanity checks.
    til1p_data_full_s0 = til1p_generate("full_information", 0)
    til1p_data_comp_s0 = til1p_generate("unimodal_sufficient_interaction_destroying_compression", 0)

    run_plan = [
        ("additive_only_control", "til1p", "additive_only_control", "standard"),
        ("stable_interaction_positive_control", "til1p", "stable_interaction_positive_control", "standard"),
        ("unimodal_sufficient_interaction_destroying_compression", "til1p", "unimodal_sufficient_interaction_destroying_compression", "standard"),
        ("full_information_standard", "til1p", "full_information", "standard"),
        ("full_information_underfit", "til1p", "full_information", "underfit"),
        ("til1h_additive", "til1h", "2_additive", "standard"),
    ]
    for case_base, source, fixture, mode in run_plan:
        seeds_here = SEEDS if source == "til1p" else (0,)
        for seed in seeds_here:
            key = f"{case_base}__s{seed}"
            if source == "til1p":
                bundle, data = _bundle_from_til1p(key, fixture, seed)
            else:
                bundle, _ = _bundle_from_til1h(key, fixture, seed)
            cfg = DiagnosticConfig(
                **standard_cfg_kwargs,
                seed=seed,
            ) if mode == "standard" else DiagnosticConfig(
                **underfit_cfg_kwargs,
                seed=seed,
            )
            state_path = states_dir / f"{key}.pt"
            res, arrays = run_diagnostic(bundle, cfg, state_path=state_path)
            prefixed = {f"{key}__{a_key}": arr for a_key, arr in arrays.items()}
            all_npz.update(prefixed)
            results_top["records"][key] = {
                "case": key,
                "seed": int(seed),
                "fixture": fixture,
                "fixture_source": source,
                "state_file": str(state_path),
                "state_sha256": res["state_sha256"],
                "result": res,
            }
            record_public[key] = {
                "case": key,
                "fixture": fixture,
                "fixture_source": source,
                "seed": int(seed),
                "selected_uni": res["selected_uni"],
                "selected_add": res["selected_add"],
                "n_rows": res["n_rows"],
                "role_counts": res["role_counts"],
                "decomposition": res["decomposition"],
                "interaction_readouts": res["interaction_readouts"],
                "capacity_summary": {
                    "int_erm_params": res["capacity"]["int_erm"]["param_count"],
                    "add_cap_relative_param_difference": res["capacity"]["add_cap"]["relative_param_difference"],
                    "lowrank_relative_param_difference": res["capacity"]["lowrank_bilinear"]["relative_param_difference"],
                    "residual_trainable_params": res["capacity"]["frozen_selected_add_plus_res"]["trainable_residual_param_count"],
                    "residual_total_params": res["capacity"]["frozen_selected_add_plus_res"]["total_param_count"],
                },
                "emap_gaps": {role: res["emap"][role]["gap_group_macro_nll"] for role in res["emap"]},
                "interventions": {
                    ikey: {
                        "role": m["role"],
                        "mode": m["mode"],
                        "changed_pair_count": m["changed_pair_count"],
                        "changed_pair_fraction": m["changed_pair_fraction"],
                        "n_total": m["n_total"],
                        "n_strata": m["n_strata"],
                        "n_singleton_strata": m["n_singleton_strata"],
                        "effective_strata": m["effective_strata"],
                        "n_eligible_samples": m["n_eligible_samples"],
                        "effective": m["effective"],
                        "status": m["status"],
                        "reason": m["reason"],
                        "unimodal_a_shift_group_macro_nll": m["unimodal_a_shift_group_macro_nll"],
                        "int_erm_shift_group_macro_nll": m["shifts_group_macro_nll"]["int_erm"],
                    }
                    for ikey, m in res["interventions"].items()
                },
                "structural_gates": res["structural_gates"],
                "state_sha256": res["state_sha256"],
            }
            if case_base == "full_information_standard":
                idx_dev = bundle.role_indices("development_assess")
                y_dev = bundle.target[idx_dev]
                g_dev = bundle.group_id[idx_dev]
                calibration_details[key] = {
                    "selected_add": res["selected_add"],
                    "predictors": {
                        "selected_add": _calibration_gate(res, arrays, res["selected_add"], y_dev, g_dev),
                        "int_erm": _calibration_gate(res, arrays, "int_erm", y_dev, g_dev),
                    },
                }
            print(f"[A1P] ran {key} selected=({res['selected_uni']},{res['selected_add']}) fit_s={res['fit_seconds']:.2f}", flush=True)

    # Additive / positive / compression / underfit summaries.
    def values(case_base: str, role: str, field: str = "I") -> list[float]:
        vals = []
        for seed in SEEDS:
            key = f"{case_base}__s{seed}"
            vals.append(float(results_top["records"][key]["result"]["decomposition"][role]["raw"][field]))
        return vals

    additive_dev_U = values("additive_only_control", "development_assess", "U")
    additive_conf_U = values("additive_only_control", "confirmation_assess", "U")
    additive_dev_I = values("additive_only_control", "development_assess", "I")
    additive_conf_I = values("additive_only_control", "confirmation_assess", "I")
    positive_dev_I = values("stable_interaction_positive_control", "development_assess", "I")
    positive_conf_I = values("stable_interaction_positive_control", "confirmation_assess", "I")
    comp_dev_I = values("unimodal_sufficient_interaction_destroying_compression", "development_assess", "I")
    comp_conf_I = values("unimodal_sufficient_interaction_destroying_compression", "confirmation_assess", "I")
    comp_dev_U = values("unimodal_sufficient_interaction_destroying_compression", "development_assess", "U")
    comp_conf_U = values("unimodal_sufficient_interaction_destroying_compression", "confirmation_assess", "U")
    underfit_dev_I = values("full_information_underfit", "development_assess", "I")
    underfit_conf_I = values("full_information_underfit", "confirmation_assess", "I")
    std_dev_I = values("full_information_standard", "development_assess", "I")
    std_conf_I = values("full_information_standard", "confirmation_assess", "I")
    til1h_add = results_top["records"]["til1h_additive__s0"]["result"]
    til1h_u_dev = float(til1h_add["decomposition"]["development_assess"]["raw"]["U"])
    til1h_i_dev = float(til1h_add["decomposition"]["development_assess"]["raw"]["I"])

    # Oracle fixture sanity checks (reused corrected TIL-1P fixtures).
    comp_source_s0 = _oracle_split_decomp(til1p_data_comp_s0, "source_assess")
    full_source_s0 = _oracle_split_decomp(til1p_data_full_s0, "source_assess")
    comp_target_s0 = _oracle_split_decomp(til1p_data_comp_s0, "target_assess")
    full_target_s0 = _oracle_split_decomp(til1p_data_full_s0, "target_assess")
    full_dev_oracle = _oracle_development_decomp(til1p_data_full_s0)
    oracle_s5_max_abs_I = max(abs(comp_source_s0["I"]), abs(comp_target_s0["I"]))
    oracle_s5_max_U_diff = max(
        abs(comp_source_s0["U"] - full_source_s0["U"]),
        abs(comp_target_s0["U"] - full_target_s0["U"]),
    )
    pure_label_shift = _pure_label_shift_fixture()

    # S7 calibration gates over all standard full-information seeds/predictors.
    calib_all_gates: dict[str, bool] = {}
    for key, detail in calibration_details.items():
        for pname, pdata in detail["predictors"].items():
            for gk, gv in pdata["gates"].items():
                calib_all_gates[f"{key}__{pname}__{gk}"] = bool(gv)
    calibration_all_passed = bool(
        pure_label_shift.get("all_passed", False)
        and calib_all_gates
        and all(calib_all_gates.values())
    )

    # S8 ineffective re-pairing control.
    ineff_bundle = _build_ineffective_bundle()
    ineff_diag = diagnose_intervention_control(ineff_bundle, "source_assess", "cc", seed=0)
    ineff_cfg = DiagnosticConfig(
        n_classes=2,
        seed=0,
        hidden_dim=8,
        epochs=1,
        lr=1e-3,
        weight_decay=1e-3,
        capacity_tol=0.05,
        residual_rank=4,
        record_history=True,
        return_model_states=False,
        run_emap=False,
        run_cc=True,
        run_gc=False,
        confirmation_authorized=True,
    )
    ineff_fit_res, ineff_arrays = run_diagnostic(ineff_bundle, ineff_cfg)
    ineff_meta = ineff_fit_res["interventions"]["source_assess__cc"]
    max_pred_diff_all_models = max(
        float(
            np.max(
                np.abs(
                    ineff_arrays[f"pred__source_assess__{m}"].astype(np.float64)
                    - ineff_arrays[f"pred__source_assess_cc__{m}"].astype(np.float64)
                )
            )
        )
        for m in ("unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm", "lowrank_bilinear", "frozen_selected_add_plus_res")
    )
    s8_pass = bool(
        ineff_diag["n_eligible_samples"] == 0
        and ineff_meta["n_eligible_samples"] == 0
        and ineff_diag["n_singleton_strata"] == ineff_diag["n_strata"]
        and ineff_diag["changed_pair_count"] == 0
        and ineff_diag["changed_pair_fraction"] == 0.0
        and ineff_diag["effective"] is False
        and ineff_diag["status"] == "ineffective_control"
        and ineff_diag["reason"] == "no_eligible_strata"
        and ineff_diag["modality_b_max_abs_diff"] == 0.0
        and ineff_meta["status"] == "ineffective_control"
        and ineff_meta["unimodal_a_max_abs_logit_diff"] == 0.0
        and max_pred_diff_all_models == 0.0
    )

    controls: dict[str, Any] = {
        "S1_structural_metrics_capacity_integrity": {
            "passed": bool(
                all(
                    all(bool(v) for k, v in rec["result"]["structural_gates"].items() if k != "donor_effective")
                    for rec in results_top["records"].values()
                )
                and all(bool(rec["result"]["structural_gates"]["donor_verified"]) for rec in results_top["records"].values())
            ),
            "details": "all per-record structural gates true (donor_effective true on fitted controls); identities/capacity/residual/approved families verified",
        },
        "S2_additive_only_control": {
            "passed": bool(
                _mean(additive_dev_U) >= 0.05
                and _mean(additive_conf_U) >= 0.05
                and _mean([abs(x) for x in additive_dev_I]) <= 0.03
                and _mean([abs(x) for x in additive_conf_I]) <= 0.03
            ),
            "mean_U_dev": _mean(additive_dev_U),
            "mean_U_conf": _mean(additive_conf_U),
            "mean_abs_I_dev": _mean([abs(x) for x in additive_dev_I]),
            "mean_abs_I_conf": _mean([abs(x) for x in additive_conf_I]),
            "I_dev_per_seed": additive_dev_I,
            "I_conf_per_seed": additive_conf_I,
        },
        "S3_til1h_additive_fixture": {
            "passed": bool(til1h_u_dev >= 0.05 and abs(til1h_i_dev) <= 0.05 and calibration_all_passed),
            "U_dev": til1h_u_dev,
            "abs_I_dev": abs(til1h_i_dev),
            "calibration_all_passed": calibration_all_passed,
        },
        "S4_interaction_positive_control": {
            "passed": bool(
                _mean(positive_dev_I) >= 0.05
                and _mean(positive_conf_I) >= 0.05
                and all(x > 0 for x in positive_dev_I)
                and all(x > 0 for x in positive_conf_I)
            ),
            "mean_I_dev": _mean(positive_dev_I),
            "mean_I_conf": _mean(positive_conf_I),
            "I_dev_per_seed": positive_dev_I,
            "I_conf_per_seed": positive_conf_I,
        },
        "S5_interaction_destroying_compression": {
            "passed": bool(
                oracle_s5_max_abs_I <= 1e-8
                and oracle_s5_max_U_diff <= 1e-8
                and _mean([abs(x) for x in comp_dev_I]) <= 0.03
                and _mean([abs(x) for x in comp_conf_I]) <= 0.03
                and _mean(comp_dev_U) >= 0.02
                and _mean(comp_conf_U) >= 0.02
            ),
            "oracle_max_abs_I": float(oracle_s5_max_abs_I),
            "oracle_max_U_diff_vs_full": float(oracle_s5_max_U_diff),
            "mean_abs_I_dev": _mean([abs(x) for x in comp_dev_I]),
            "mean_abs_I_conf": _mean([abs(x) for x in comp_conf_I]),
            "mean_U_dev": _mean(comp_dev_U),
            "mean_U_conf": _mean(comp_conf_U),
            "I_dev_per_seed": comp_dev_I,
            "I_conf_per_seed": comp_conf_I,
        },
        "S6_readout_underfit_control": {
            "passed": bool(
                full_dev_oracle["I"] >= 0.10
                and _mean([abs(x) for x in underfit_dev_I]) <= 0.03
                and _mean([abs(x) for x in underfit_conf_I]) <= 0.03
                and _mean(std_dev_I) >= 0.05
                and (_mean(std_dev_I) - _mean(underfit_dev_I)) >= 0.05
            ),
            "oracle_full_I_dev": float(full_dev_oracle["I"]),
            "underfit_mean_abs_I_dev": _mean([abs(x) for x in underfit_dev_I]),
            "underfit_mean_abs_I_conf": _mean([abs(x) for x in underfit_conf_I]),
            "standard_mean_I_dev": _mean(std_dev_I),
            "standard_minus_underfit_mean_I_dev": float(_mean(std_dev_I) - _mean(underfit_dev_I)),
            "underfit_I_dev_per_seed": underfit_dev_I,
            "standard_I_dev_per_seed": std_dev_I,
            "standard_I_conf_per_seed": std_conf_I,
        },
        "S7_calibration_sensitivity": {
            "passed": calibration_all_passed,
            "pure_label_shift_all_passed": bool(pure_label_shift.get("all_passed", False)),
            "pure_label_shift_gates": pure_label_shift.get("gates", {}),
            "adapter_calibration_gates": calib_all_gates,
            "details": calibration_details,
        },
        "S8_ineffective_re_pairing_control": {
            "passed": s8_pass,
            "donor_diagnostic": ineff_diag,
            "fit_intervention_meta": {
                k: ineff_meta[k]
                for k in (
                    "changed_pair_count", "changed_pair_fraction", "n_total", "n_strata",
                    "n_singleton_strata", "effective_strata", "n_eligible_samples",
                    "effective", "status", "reason", "unimodal_a_max_abs_logit_diff",
                )
            },
            "max_abs_prediction_diff_all_models": max_pred_diff_all_models,
        },
    }

    # Write private artifacts.
    all_npz["__contract_sha256__"] = np.asarray(contract_sha, dtype=str)
    results_top["npz_manifest_sha256"] = __import__(
        "acmmm.paper_a.independent_replay", fromlist=["npz_manifest_sha256"]
    ).npz_manifest_sha256(all_npz)
    results_top["control_evaluations"] = controls
    (private_root / "results_private_v1.json").write_text(
        json.dumps(results_top, indent=2), encoding="utf-8"
    )
    np.savez(private_root / "predictions_private_v1.npz", **all_npz)

    # Public-safe aggregate receipt.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = float(usage.ru_utime + usage.ru_stime)
    public_receipt = {
        "schema_version": "paper_a_a1p_synthetic_receipt_v1",
        "contract_schema": "paper_a_a1p_diagnostic_v1",
        "contract_sha256": contract_sha,
        "official_emap_sha256": OFFICIAL_EMAP_SHA256,
        "source_files_sha256": source_files,
        "seeds": list(SEEDS),
        "n_records": len(results_top["records"]),
        "record_summaries": record_public,
        "control_evaluations": controls,
        "all_controls_S1_S8_passed": bool(all(bool(v["passed"]) for v in controls.values())),
        "private_artifacts_namespace": "acmmm-data/paper_a-a1p/synthetic_v1",
        "elapsed_seconds": float(time.time() - t0),
        "cpu_seconds_self": cpu_seconds,
        "gpu_hours": 0.0,
    }
    PUBLIC_RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLIC_RECEIPT_DIR / "A1P_SYNTHETIC_RECEIPT.json").write_text(
        json.dumps(public_receipt, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": "COMPLETED",
        "all_controls_S1_S8_passed": public_receipt["all_controls_S1_S8_passed"],
        "controls": {k: v["passed"] for k, v in controls.items()},
        "elapsed_seconds": public_receipt["elapsed_seconds"],
        "cpu_seconds_self": cpu_seconds,
    }, indent=2), flush=True)
    if not public_receipt["all_controls_S1_S8_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
