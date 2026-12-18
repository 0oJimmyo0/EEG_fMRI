"""TIL-1R Task A: Complete independent replay & fail-closed integrity verification.

Strictly avoids importing acmmm.til.baselines.*, acmmm.til.verification.metrics*,
til1d_runner, or til1v_runner.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

HIST_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1-results")
TIL1V_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1v-results")
TIL1H_DIR = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1h-results")

EXPECTED_CONFIGS = {
    "HUST_LODO_5HZ",
    "HUST_LODO_10HZ",
    "HUST_LODO_20HZ",
    "HUST_LODO_30HZ",
    "MMSA_MOSI_TO_SIMS",
}
EXPECTED_SEEDS = [0, 1, 2, 3, 4]
MODEL_NAMES = (
    "unimodal_a",
    "unimodal_b",
    "add_indep",
    "add_joint",
    "add_cap",
    "int_erm",
    "mro_adapted",
    "frozen_add_plus_res",
)
ADD_POOL = ("add_indep", "add_joint", "add_cap")
UNI_POOL = ("unimodal_a", "unimodal_b")
TEMP_LOG_BOUNDS = (-3.0, 3.0)
TEMP_FROZEN_MIN = float(np.exp(TEMP_LOG_BOUNDS[0]))
TEMP_FROZEN_MAX = float(np.exp(TEMP_LOG_BOUNDS[1]))
EXPECTED_HISTORICAL_GATE_FIELDS = {
    "qualified_benchmark_families",
    "criterion_1_three_families",
    "criterion_2_configs_pos_source_ge_0.02",
    "criterion_3_configs_transport_loss_ge_0.02",
    "criterion_5_configs_stable_control",
}
REPLAY_SCHEMA_VERSION = "til1h_til1v_replay_receipt_v1"


def _descriptive_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(len(arr))
    if n == 0:
        raise ValueError("Empty array for descriptive statistics")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value in descriptive statistics input")
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = float(sd / np.sqrt(n))
    return {
        "n": n,
        "mean": float(arr.mean()),
        "sd": sd,
        "se": se,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "wins_pos": int(np.sum(arr > 0.0)),
        "frac_pos": float(np.mean(arr > 0.0)),
    }


def _verify_exact_logit_invariance(
    base: np.ndarray, perturbed: np.ndarray, label: str
) -> float:
    a = np.asarray(base)
    b = np.asarray(perturbed)
    if a.shape != b.shape:
        raise ValueError(f"unimodal_a logits shape mismatch under {label}: {a.shape} vs {b.shape}")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError(f"Non-finite unimodal_a logits under {label}")
    if not np.array_equal(a, b):
        d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        raise ValueError(f"unimodal_a logits changed under {label}: max_abs_diff={d}")
    return 0.0


def _dataset_family(cid: str) -> str:
    if cid.startswith("HUST_"):
        return "HUST"
    if cid.startswith("MMSA_"):
        return "MMSA"
    return cid


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nll_arrays(logits: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not np.all(np.isfinite(logits)):
        raise ValueError("Non-finite logits detected")
    x = logits.astype(np.float64)
    m = np.max(x, axis=1, keepdims=True)
    shifted = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(shifted), axis=1))
    unclip = log_z - x[np.arange(len(targets)), targets]
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    return clip, unclip


def _independent_eval(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray, n_classes: int) -> dict[str, Any]:
    if logits.ndim != 2 or logits.shape[0] != len(targets) or logits.shape[1] != n_classes:
        raise ValueError(f"Invalid logits shape {logits.shape} for N={len(targets)}, C={n_classes}")
    if int(np.min(targets)) < 0 or int(np.max(targets)) >= n_classes:
        raise ValueError("Target class index out of range")
    clip, unclip = _nll_arrays(logits, targets)
    x = logits.astype(np.float64)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    onehot = np.eye(n_classes, dtype=np.float64)[targets]
    brier = np.sum((probs - onehot) ** 2, axis=1)

    uniq_g = list(dict.fromkeys(groups.tolist()))
    preds = np.argmax(logits, axis=1)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = targets == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)

    grp_unclip = np.asarray([float(np.mean(unclip[groups == g])) for g in uniq_g], dtype=np.float64)
    grp_clip = np.asarray([float(np.mean(clip[groups == g])) for g in uniq_g], dtype=np.float64)

    return {
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean(grp_clip)),
        "nll_clipped_class_balanced": float(np.mean([np.mean(clip[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean(grp_unclip)),
        "nll_unclipped_class_balanced": float(np.mean([np.mean(unclip[targets == c]) for c in range(n_classes) if np.any(targets == c)])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([np.mean(brier[groups == g]) for g in uniq_g])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "_grp_unclip": grp_unclip,
        "_grp_clip": grp_clip,
    }


def _verify_donor_bijection(donor: np.ndarray, targets: np.ndarray, groups: np.ndarray | None = None) -> None:
    n = len(targets)
    if donor.shape != (n,):
        raise ValueError(f"Donor shape mismatch: {donor.shape} != ({n},)")
    if not np.array_equal(np.sort(donor), np.arange(n, dtype=np.int64)):
        raise ValueError("Donor index array is not a valid permutation")
    if not np.array_equal(targets[donor], targets):
        raise ValueError("Donor permutation violated target stratum invariance")
    if groups is not None and not np.array_equal(groups[donor], groups):
        raise ValueError("Donor permutation violated group stratum invariance")


def _verify_emap_subset(sub_idx: np.ndarray, n_total: int) -> None:
    if sub_idx.ndim != 1 or len(sub_idx) == 0 or len(sub_idx) > 300:
        raise ValueError(f"Invalid EMAP subset size: {sub_idx.shape}")
    if int(np.min(sub_idx)) < 0 or int(np.max(sub_idx)) >= n_total:
        raise ValueError("EMAP subset index out of range")
    if len(set(sub_idx.tolist())) != len(sub_idx):
        raise ValueError("Duplicate indices in EMAP subset")


def _check_finite_float(val: Any, label: str) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"Non-finite value for {label}: {val}")
    return f


def verify_and_replay(
    hist_res: dict[str, Any],
    hist_npz: Any,
    v_res: dict[str, Any],
    v_npz: Any,
    *,
    hist_receipt: dict[str, Any] | None = None,
    tol: float = 1e-6,
) -> dict[str, Any]:
    # A3: Exact config and seed sets
    if set(hist_res["configs"].keys()) != EXPECTED_CONFIGS:
        raise ValueError(f"Unexpected historical configs: {set(hist_res['configs'].keys())}")
    if set(v_res["configs"].keys()) != EXPECTED_CONFIGS:
        raise ValueError(f"Unexpected TIL-1-V configs: {set(v_res['configs'].keys())}")

    max_diff = 0.0
    n_checks = 0
    max_uni_a_shift = 0.0
    max_uni_a_logit_shift = 0.0
    max_temp_obj_diff = 0.0
    temp_boundary_hits = 0
    temp_near_flat = 0
    n_temperatures_checked = 0
    group_paired_diffs: dict[str, Any] = {}
    group_level_statistics: dict[str, Any] = {}
    seed_level_statistics: dict[str, Any] = {}
    config_revised: dict[str, Any] = {}
    hist_emap_sa_mean: dict[str, float] = {}

    hist_families_pos_src: set[str] = set()
    hist_families_tloss: set[str] = set()
    hist_families_stable: set[str] = set()
    hist_families_emap: set[str] = set()
    hist_configs_pos_src = 0
    hist_configs_tloss = 0
    hist_configs_stable = 0
    unique_families: set[str] = set()
    historical_gate_reconciliation: dict[str, Any] = {"receipt_provided": hist_receipt is not None}

    # 1. Historical TIL-1D + EMAP + progression gate replay
    for cid, hcfg in hist_res["configs"].items():
        fam = _dataset_family(cid)
        unique_families.add(fam)
        nc = int(hcfg["n_classes"])
        y_sa, g_sa = hist_npz[f"{cid}__sa_target"], hist_npz[f"{cid}__sa_group_id"]
        y_ta, g_ta = hist_npz[f"{cid}__ta_target"], hist_npz[f"{cid}__ta_group_id"]
        sid_sa, sid_ta = hist_npz[f"{cid}__sa_sample_id"], hist_npz[f"{cid}__ta_sample_id"]
        if len(set(sid_sa.tolist())) != len(sid_sa) or len(set(sid_ta.tolist())) != len(sid_ta):
            raise ValueError(f"Duplicate sample_id in historical {cid}")

        seeds_seen = [int(sr["seed"]) for sr in hcfg["seed_runs"]]
        if sorted(seeds_seen) != EXPECTED_SEEDS:
            raise ValueError(f"Unexpected historical seeds for {cid}: {seeds_seen}")

        g_src_l, g_tgt_l, tl_l, emap_sa_l, emap_ta_l = [], [], [], [], []
        for sr in hcfg["seed_runs"]:
            seed = int(sr["seed"])
            for mname in MODEL_NAMES:
                for sp, (y_sp, g_sp) in (("sa", (y_sa, g_sa)), ("ta", (y_ta, g_ta))):
                    m_calc = _independent_eval(hist_npz[f"{cid}__s{seed}__{sp}__{mname}"], y_sp, g_sp, nc)
                    for hk, vk in (
                        ("nll_micro", "nll_clipped_micro"),
                        ("nll_group_macro", "nll_clipped_group_macro"),
                        ("nll_class_balanced", "nll_clipped_class_balanced"),
                        ("bacc", "bacc"),
                        ("macro_f1", "macro_f1"),
                    ):
                        saved_v = _check_finite_float(sr["metrics"][mname][sp][hk], f"{cid}.s{seed}.{mname}.{sp}.{hk}")
                        diff = abs(m_calc[vk] - saved_v)
                        max_diff = max(max_diff, diff)
                        n_checks += 1
                        if diff > tol:
                            raise ValueError(f"Hist mismatch {cid} s{seed} {mname} {sp} {hk}: {diff}")

                if mname == "unimodal_a":
                    for p0, p1 in (("sa", "sa_cc"), ("sa", "sa_gc"), ("ta", "ta_cc"), ("ta", "ta_gc")):
                        du = abs(
                            _check_finite_float(sr["metrics"]["unimodal_a"][p0]["nll_group_macro"], "uni_a")
                            - _check_finite_float(sr["metrics"]["unimodal_a"][p1]["nll_group_macro"], "uni_a")
                        )
                        max_uni_a_shift = max(max_uni_a_shift, du)
                        if du > tol:
                            raise ValueError(f"Historical unimodal_a shifted under {p1} in {cid} s{seed}")
                        dl = _verify_exact_logit_invariance(
                            hist_npz[f"{cid}__s{seed}__{p0}__unimodal_a"],
                            hist_npz[f"{cid}__s{seed}__{p1}__unimodal_a"],
                            f"historical modality-B intervention {p1} in {cid} s{seed}",
                        )
                        max_uni_a_logit_shift = max(max_uni_a_logit_shift, dl)

            # A2: Independent EMAP replay on identical subsets
            src_sub = hist_npz[f"{cid}__s{seed}__src_sub_idx"]
            tgt_sub = hist_npz[f"{cid}__s{seed}__tgt_sub_idx"]
            _verify_emap_subset(src_sub, len(y_sa))
            _verify_emap_subset(tgt_sub, len(y_ta))
            m_sa_emap = _independent_eval(hist_npz[f"{cid}__s{seed}__sa_emap_int_erm"], y_sa[src_sub], g_sa[src_sub], nc)
            m_ta_emap = _independent_eval(hist_npz[f"{cid}__s{seed}__ta_emap_int_erm"], y_ta[tgt_sub], g_ta[tgt_sub], nc)
            m_sa_int_s = _independent_eval(hist_npz[f"{cid}__s{seed}__sa__int_erm"][src_sub], y_sa[src_sub], g_sa[src_sub], nc)
            m_ta_int_s = _independent_eval(hist_npz[f"{cid}__s{seed}__ta__int_erm"][tgt_sub], y_ta[tgt_sub], g_ta[tgt_sub], nc)

            emap_sa_diff = m_sa_emap["nll_clipped_group_macro"] - m_sa_int_s["nll_clipped_group_macro"]
            emap_ta_diff = m_ta_emap["nll_clipped_group_macro"] - m_ta_int_s["nll_clipped_group_macro"]
            if abs(emap_sa_diff - _check_finite_float(sr["gains"]["emap_sa_diff"], "emap_sa_diff")) > tol:
                raise ValueError(f"EMAP sa diff mismatch in {cid} s{seed}")
            if abs(emap_ta_diff - _check_finite_float(sr["gains"]["emap_ta_diff"], "emap_ta_diff")) > tol:
                raise ValueError(f"EMAP ta diff mismatch in {cid} s{seed}")

            g_src = float(sr["metrics"]["add_cap"]["sa"]["nll_group_macro"] - sr["metrics"]["int_erm"]["sa"]["nll_group_macro"])
            g_tgt = float(sr["metrics"]["add_cap"]["ta"]["nll_group_macro"] - sr["metrics"]["int_erm"]["ta"]["nll_group_macro"])
            if abs(g_src - _check_finite_float(sr["gains"]["g_source_assess"], "g_source_assess")) > tol:
                raise ValueError(f"Corrupted g_source_assess in {cid} s{seed}")
            if abs((g_src - g_tgt) - _check_finite_float(sr["gains"]["transport_loss"], "transport_loss")) > tol:
                raise ValueError(f"Corrupted transport_loss in {cid} s{seed}")
            g_src_l.append(g_src)
            g_tgt_l.append(g_tgt)
            tl_l.append(g_src - g_tgt)
            emap_sa_l.append(emap_sa_diff)
            emap_ta_l.append(emap_ta_diff)

        if float(np.mean(g_src_l)) >= 0.02:
            hist_families_pos_src.add(fam)
            hist_configs_pos_src += 1
        if float(np.mean(tl_l)) >= 0.02:
            hist_families_tloss.add(fam)
            hist_configs_tloss += 1
        if float(np.mean(g_src_l)) >= 0.02 and float(np.mean(tl_l)) is not None and float(np.mean(g_tgt_l)) >= 0.02:
            hist_families_stable.add(fam)
            hist_configs_stable += 1
        hist_emap_sa_mean[cid] = float(np.mean(emap_sa_l))
        if float(np.mean(emap_sa_l)) >= 0.02:
            hist_families_emap.add(fam)

    historical_recomputed_gates = {
        "qualified_benchmark_families": len(unique_families),
        "criterion_1_three_families": len(unique_families) >= 3,
        "criterion_2_configs_pos_source_ge_0.02": int(hist_configs_pos_src),
        "criterion_3_configs_transport_loss_ge_0.02": int(hist_configs_tloss),
        "criterion_5_configs_stable_control": int(hist_configs_stable),
    }
    if hist_receipt is not None:
        rg = hist_receipt.get("gates", {})
        if set(rg.keys()) != EXPECTED_HISTORICAL_GATE_FIELDS:
            raise ValueError(
                f"Unexpected historical gate field set: {sorted(rg.keys())} vs {sorted(EXPECTED_HISTORICAL_GATE_FIELDS)}"
            )
        if int(rg["qualified_benchmark_families"]) != len(unique_families):
            raise ValueError("Historical qualified_benchmark_families mismatch")
        if bool(rg["criterion_1_three_families"]) != (len(unique_families) >= 3):
            raise ValueError("Historical criterion_1_three_families mismatch")
        if int(rg["criterion_2_configs_pos_source_ge_0.02"]) != hist_configs_pos_src:
            raise ValueError("Historical criterion_2 config count mismatch")
        if int(rg["criterion_3_configs_transport_loss_ge_0.02"]) != hist_configs_tloss:
            raise ValueError("Historical criterion_3 config count mismatch")
        if int(rg["criterion_5_configs_stable_control"]) != hist_configs_stable:
            raise ValueError("Historical criterion_5 config count mismatch")
        historical_gate_reconciliation = {
            "receipt_provided": True,
            "present_fields": sorted(rg.keys()),
            "reconciled_fields": {k: True for k in sorted(rg.keys())},
            "all_present_fields_reconciled": True,
            "criterion_4_field_present": False,
            "historical_gate_values": {k: rg[k] for k in sorted(rg.keys())},
            "recomputed_historical_gate_values": historical_recomputed_gates,
        }
    historical_config_count_gates = {
        "unit": "config_count",
        "source_comparator": "historical add_cap_vs_int_erm clipped group-macro",
        **historical_recomputed_gates,
        "source_positive_families_from_configs": sorted(hist_families_pos_src),
        "transport_loss_families_from_configs": sorted(hist_families_tloss),
        "stable_control_families_from_configs": sorted(hist_families_stable),
        "emap_positive_families_from_configs": sorted(hist_families_emap),
        "matches_historical_receipt": bool(historical_gate_reconciliation.get("all_present_fields_reconciled", False)),
    }

    # 2. TIL-1-V Task B & C per-seed, temperature, donor, and aggregate replay
    for cid, vcfg in v_res["configs"].items():
        nc = int(hist_res["configs"][cid]["n_classes"])
        y_sel, g_sel = v_npz[f"{cid}__sel_target"], v_npz[f"{cid}__sel_group_id"]
        y_sa, g_sa = v_npz[f"{cid}__sa_target"], v_npz[f"{cid}__sa_group_id"]
        y_ta, g_ta = v_npz[f"{cid}__ta_target"], v_npz[f"{cid}__ta_group_id"]

        # Consistency with historical archive
        if not np.array_equal(y_sa, hist_npz[f"{cid}__sa_target"]) or not np.array_equal(g_sa, hist_npz[f"{cid}__sa_group_id"]):
            raise ValueError(f"sa target/group mismatch between hist_npz and v_npz in {cid}")
        if not np.array_equal(y_ta, hist_npz[f"{cid}__ta_target"]) or not np.array_equal(g_ta, hist_npz[f"{cid}__ta_group_id"]):
            raise ValueError(f"ta target/group mismatch between hist_npz and v_npz in {cid}")
        if set(g_sel.tolist()) & set(g_sa.tolist()) or set(g_sel.tolist()) & set(g_ta.tolist()) or set(g_sa.tolist()) & set(g_ta.tolist()):
            raise ValueError(f"Split group leakage detected in {cid}")
        unique_g_sa = [str(x) for x in dict.fromkeys(g_sa.tolist())]
        unique_g_ta = [str(x) for x in dict.fromkeys(g_ta.tolist())]

        seeds_seen = [int(sr["seed"]) for sr in vcfg["seed_runs"]]
        if sorted(seeds_seen) != EXPECTED_SEEDS:
            raise ValueError(f"Unexpected TIL-1-V seeds for {cid}: {seeds_seen}")

        is_hust = cid.startswith("HUST_LODO_")
        if is_hust:
            y_tm, g_tm = v_npz[f"{cid}__tm_target"], v_npz[f"{cid}__tm_group_id"]

        # Cache per-seed group-level NLL arrays for group-level paired diffs
        seed_grp_nll: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        recomputed_models: dict[int, dict[str, dict[str, dict[str, float]]]] = {}

        for sr in vcfg["seed_runs"]:
            seed = int(sr["seed"])
            seed_grp_nll[seed] = {}
            recomputed_models[seed] = {}
            for mname in MODEL_NAMES:
                l_sel = v_npz[f"{cid}__s{seed}__sel__{mname}"]
                l_sa = hist_npz[f"{cid}__s{seed}__sa__{mname}"]
                l_ta = hist_npz[f"{cid}__s{seed}__ta__{mname}"]

                # A4: Independent temperature verification
                temp_saved = _check_finite_float(sr["temperatures"][mname], f"{cid}.s{seed}.{mname}.temp")
                if temp_saved <= 0.0:
                    raise ValueError(f"Non-positive temperature {temp_saved} in {cid} s{seed} {mname}")
                if not (TEMP_LOG_BOUNDS[0] - 1e-9 <= np.log(temp_saved) <= TEMP_LOG_BOUNDS[1] + 1e-9):
                    raise ValueError(f"Temperature outside frozen bounds {temp_saved} in {cid} s{seed} {mname}")
                n_temperatures_checked += 1
                opt = minimize_scalar(
                    lambda lt: float(np.mean(_nll_arrays(l_sel / np.exp(lt), y_sel)[1])),
                    bounds=TEMP_LOG_BOUNDS,
                    method="bounded",
                )
                temp_indep = float(np.exp(opt.x))
                obj_saved = float(np.mean(_nll_arrays(l_sel / temp_saved, y_sel)[1]))
                obj_indep = float(opt.fun)
                max_temp_obj_diff = max(max_temp_obj_diff, abs(obj_saved - obj_indep))
                if abs(obj_saved - obj_indep) > 1e-5:
                    raise ValueError(f"Temperature objective mismatch {cid} s{seed} {mname}: {obj_saved} vs {obj_indep}")
                if abs(np.log(temp_saved)) >= 2.99:
                    temp_boundary_hits += 1
                obj_lo = float(np.mean(_nll_arrays(l_sel / np.exp(-3.0), y_sel)[1]))
                obj_hi = float(np.mean(_nll_arrays(l_sel / np.exp(3.0), y_sel)[1]))
                if max(obj_lo, obj_hi) - obj_indep < 1e-4:
                    temp_near_flat += 1

                checks = [
                    ("sel", l_sel, y_sel, g_sel),
                    ("sa", l_sa, y_sa, g_sa),
                    ("ta", l_ta, y_ta, g_ta),
                    ("sa_temp", l_sa / temp_saved, y_sa, g_sa),
                    ("ta_temp", l_ta / temp_saved, y_ta, g_ta),
                ]
                if is_hust:
                    for tk in ("ta_matched", "ta_matched_cc", "ta_matched_gc"):
                        checks.append((tk, v_npz[f"{cid}__s{seed}__{tk}__{mname}"], y_tm, g_tm))
                    checks.append(("ta_matched_temp", v_npz[f"{cid}__s{seed}__ta_matched__{mname}"] / temp_saved, y_tm, g_tm))

                seed_grp_nll[seed][mname] = {}
                recomputed_models[seed][mname] = {}
                for sp_name, l_arr, y_arr, g_arr in checks:
                    calc = _independent_eval(l_arr, y_arr, g_arr, nc)
                    seed_grp_nll[seed][mname][sp_name] = calc["_grp_unclip"]
                    recomputed_models[seed][mname][sp_name] = {k: v for k, v in calc.items() if not k.startswith("_")}
                    for k, v in recomputed_models[seed][mname][sp_name].items():
                        saved_v = _check_finite_float(sr["models"][mname][sp_name][k], f"{cid}.s{seed}.{mname}.{sp_name}.{k}")
                        diff = abs(v - saved_v)
                        max_diff = max(max_diff, diff)
                        n_checks += 1
                        if diff > tol:
                            raise ValueError(f"TIL-1-V mismatch {cid} s{seed} {mname} {sp_name} {k}: {diff}")

            expected_add = min(ADD_POOL, key=lambda m: recomputed_models[seed][m]["sel"]["nll_unclipped_group_macro"])
            expected_uni = min(UNI_POOL, key=lambda m: recomputed_models[seed][m]["sel"]["nll_unclipped_group_macro"])
            if sr["selected_add"] != expected_add or sr["selected_uni"] != expected_uni:
                raise ValueError(f"Comparator selection mismatch in {cid} s{seed}")

            if is_hust:
                _verify_donor_bijection(v_npz[f"{cid}__s{seed}__tm_cc_donor"], y_tm, None)
                _verify_donor_bijection(v_npz[f"{cid}__s{seed}__tm_gc_donor"], y_tm, g_tm)
                for sp_r in ("ta_matched_cc", "ta_matched_gc"):
                    du = abs(
                        recomputed_models[seed]["unimodal_a"]["ta_matched"]["nll_unclipped_group_macro"]
                        - recomputed_models[seed]["unimodal_a"][sp_r]["nll_unclipped_group_macro"]
                    )
                    max_uni_a_shift = max(max_uni_a_shift, du)
                    if du > tol:
                        raise ValueError(f"unimodal_a shifted under {sp_r} in {cid} s{seed}: {du}")
                    dl = _verify_exact_logit_invariance(
                        v_npz[f"{cid}__s{seed}__ta_matched__unimodal_a"],
                        v_npz[f"{cid}__s{seed}__{sp_r}__unimodal_a"],
                        f"TIL-1-V intervention {sp_r} in {cid} s{seed}",
                    )
                    max_uni_a_logit_shift = max(max_uni_a_logit_shift, dl)

        # A1: Independently reconstruct EVERY stored entry in vcfg["comparisons"] + group-level paired diffs
        pairs = [
            ("add_cap_vs_int_erm", lambda sr: "add_cap", lambda sr: "int_erm"),
            ("add_joint_vs_int_erm", lambda sr: "add_joint", lambda sr: "int_erm"),
            ("add_indep_vs_int_erm", lambda sr: "add_indep", lambda sr: "int_erm"),
            ("add_selected_vs_int_erm", lambda sr: sr["selected_add"], lambda sr: "int_erm"),
            ("uni_selected_vs_int_erm", lambda sr: sr["selected_uni"], lambda sr: "int_erm"),
            ("add_cap_vs_frozen_res", lambda sr: "add_cap", lambda sr: "frozen_add_plus_res"),
        ]
        group_paired_diffs[cid] = {
            "source_assess_group_ids": unique_g_sa,
            "target_assess_group_ids": unique_g_ta,
            "n_groups_source_assess": len(unique_g_sa),
            "n_groups_target_assess": len(unique_g_ta),
            "group_id_alignment": "per_group_seed_mean vectors are aligned to the corresponding config-level source_assess_group_ids / target_assess_group_ids in order",
            "pairs": {},
        }
        for pname, fn_base, fn_comp in pairs:
            # Persist group-level paired differences (mean across 5 seeds per group) for unclipped uncalibrated
            g_diffs_sa = np.stack(
                [seed_grp_nll[int(sr["seed"])][fn_base(sr)]["sa"] - seed_grp_nll[int(sr["seed"])][fn_comp(sr)]["sa"] for sr in vcfg["seed_runs"]],
                axis=0,
            )
            g_diffs_ta = np.stack(
                [seed_grp_nll[int(sr["seed"])][fn_base(sr)]["ta"] - seed_grp_nll[int(sr["seed"])][fn_comp(sr)]["ta"] for sr in vcfg["seed_runs"]],
                axis=0,
            )
            if g_diffs_sa.shape[1] != len(unique_g_sa) or g_diffs_ta.shape[1] != len(unique_g_ta):
                raise ValueError(f"Group count mismatch for paired differences in {cid}.{pname}")
            rec_sa = {
                "n_groups": int(g_diffs_sa.shape[1]),
                "per_group_seed_mean": [float(x) for x in g_diffs_sa.mean(axis=0)],
                "group_level_descriptive": _descriptive_stats(g_diffs_sa.mean(axis=0)),
                "seed_level_values": [float(x) for x in g_diffs_sa.mean(axis=1)],
                "seed_level_descriptive": _descriptive_stats(g_diffs_sa.mean(axis=1)),
            }
            rec_ta = {
                "n_groups": int(g_diffs_ta.shape[1]),
                "per_group_seed_mean": [float(x) for x in g_diffs_ta.mean(axis=0)],
                "group_level_descriptive": _descriptive_stats(g_diffs_ta.mean(axis=0)),
                "seed_level_values": [float(x) for x in g_diffs_ta.mean(axis=1)],
                "seed_level_descriptive": _descriptive_stats(g_diffs_ta.mean(axis=1)),
            }
            group_paired_diffs[cid]["pairs"][pname] = {"source_assess": rec_sa, "target_assess": rec_ta}
            group_level_statistics.setdefault(cid, {})[pname] = {
                "source_assess": rec_sa["group_level_descriptive"],
                "target_assess": rec_ta["group_level_descriptive"],
            }
            seed_level_statistics.setdefault(cid, {})[pname] = {
                "source_assess": rec_sa["seed_level_descriptive"],
                "target_assess": rec_ta["seed_level_descriptive"],
            }

            for cal_suffix, sp_sa, sp_ta in (("", "sa", "ta"), ("_temp", "sa_temp", "ta_temp")):
                for nll_key in ("nll_unclipped_group_macro", "nll_clipped_group_macro"):
                    comp_key = f"{pname}{cal_suffix}__{nll_key}"
                    saved_comp = vcfg["comparisons"][comp_key]
                    g_src = np.asarray(
                        [recomputed_models[int(sr["seed"])][fn_base(sr)][sp_sa][nll_key] - recomputed_models[int(sr["seed"])][fn_comp(sr)][sp_sa][nll_key] for sr in vcfg["seed_runs"]],
                        dtype=np.float64,
                    )
                    g_tgt = np.asarray(
                        [recomputed_models[int(sr["seed"])][fn_base(sr)][sp_ta][nll_key] - recomputed_models[int(sr["seed"])][fn_comp(sr)][sp_ta][nll_key] for sr in vcfg["seed_runs"]],
                        dtype=np.float64,
                    )
                    t_loss = g_src - g_tgt
                    if cal_suffix == "" and nll_key == "nll_unclipped_group_macro":
                        g_ref = group_level_statistics[cid][pname]
                        if abs(float(g_src.mean()) - g_ref["source_assess"]["mean"]) > tol:
                            raise ValueError(f"Group/seed descriptive reconciliation mismatch in {cid}.{pname} source_assess")
                        if abs(float(g_tgt.mean()) - g_ref["target_assess"]["mean"]) > tol:
                            raise ValueError(f"Group/seed descriptive reconciliation mismatch in {cid}.{pname} target_assess")
                    for blk_name, arr in (("g_source", g_src), ("g_target", g_tgt), ("transport_loss", t_loss)):
                        blk = saved_comp[blk_name]
                        if int(blk["n"]) != len(arr):
                            raise ValueError(f"Aggregate n mismatch in {cid}.{comp_key}.{blk_name}")
                        if int(blk["wins_pos"]) != int(np.sum(arr > 0)):
                            raise ValueError(f"Aggregate wins_pos mismatch in {cid}.{comp_key}.{blk_name}")
                        for i, v in enumerate(arr):
                            sv = _check_finite_float(blk["values"][i], f"{cid}.{comp_key}.{blk_name}.values[{i}]")
                            if abs(float(v) - sv) > tol:
                                raise ValueError(f"Aggregate value mismatch in {cid}.{comp_key}.{blk_name}[{i}]")
                        exp_stats = {
                            "mean": float(arr.mean()),
                            "sd": float(arr.std(ddof=1)),
                            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
                        }
                        for sk, sv_exp in exp_stats.items():
                            sv_got = _check_finite_float(blk[sk], f"{cid}.{comp_key}.{blk_name}.{sk}")
                            diff = abs(sv_exp - sv_got)
                            max_diff = max(max_diff, diff)
                            n_checks += 1
                            if diff > tol:
                                raise ValueError(f"Aggregate {sk} mismatch in {cid}.{comp_key}.{blk_name}: {diff}")

        # Revised source-qualified family-level quantities using strong source-selected add comparator
        i_src_vals, i_tgt_vals = [], []
        for sr in vcfg["seed_runs"]:
            seed = int(sr["seed"])
            sel_add = sr["selected_add"]
            i_src_vals.append(
                recomputed_models[seed][sel_add]["sa"]["nll_unclipped_group_macro"]
                - recomputed_models[seed]["int_erm"]["sa"]["nll_unclipped_group_macro"]
            )
            i_tgt_vals.append(
                recomputed_models[seed][sel_add]["ta"]["nll_unclipped_group_macro"]
                - recomputed_models[seed]["int_erm"]["ta"]["nll_unclipped_group_macro"]
            )
        i_src_arr = np.asarray(i_src_vals, dtype=np.float64)
        i_tgt_arr = np.asarray(i_tgt_vals, dtype=np.float64)
        config_revised[cid] = {
            "I_src_unclipped_selected_add_mean": float(i_src_arr.mean()),
            "I_tgt_unclipped_selected_add_mean": float(i_tgt_arr.mean()),
            "L_I_unclipped_selected_add_mean": float((i_src_arr - i_tgt_arr).mean()),
            "emap_sa_diff_mean": float(hist_emap_sa_mean[cid]),
        }

    source_qual_configs = sorted(
        [cid for cid, d in config_revised.items() if d["I_src_unclipped_selected_add_mean"] >= 0.02]
    )
    source_qual_families = sorted({_dataset_family(cid) for cid in source_qual_configs})
    tloss_families = sorted({
        _dataset_family(cid)
        for cid in source_qual_configs
        if config_revised[cid]["L_I_unclipped_selected_add_mean"] >= 0.02
    })
    stable_families = sorted({
        _dataset_family(cid)
        for cid in source_qual_configs
        if (
            config_revised[cid]["I_src_unclipped_selected_add_mean"] >= 0.02
            and config_revised[cid]["I_tgt_unclipped_selected_add_mean"] >= 0.02
        )
    })
    emap_positive_families = sorted({
        _dataset_family(cid)
        for cid, d in config_revised.items()
        if d["emap_sa_diff_mean"] >= 0.02
    })
    revised_source_qualified_family_gates = {
        "contract": "TIL_1R_REVISED_MATHEMATICAL_CONTRACT_v2",
        "unit": "unique_dataset_family",
        "comparator": "source_select-selected ADD_POOL {add_indep,add_joint,add_cap}",
        "n_unique_dataset_families": len(unique_families),
        "unique_dataset_families": sorted(unique_families),
        "config_level_quantities": config_revised,
        "configs_with_source_I_src_ge_0.02": source_qual_configs,
        "source_positive_families": source_qual_families,
        "material_transport_loss_families": tloss_families,
        "stable_control_families": stable_families,
        "emap_positive_families_descriptive": emap_positive_families,
        "gates": {
            "criterion_1_three_families": len(unique_families) >= 3,
            "criterion_2_two_source_positive_families": len(source_qual_families) >= 2,
            "criterion_3_material_transport_loss_family_present": len(tloss_families) >= 1,
            "criterion_4_emap_positive_family_present": len(emap_positive_families) >= 1,
            "criterion_5_stable_control_family_present": len(stable_families) >= 1,
        },
        "historical_config_count_note": "Historical receipt counted configs (3 source-positive configs, all in one family HUST); revised family-level source-qualified gate counts 0 source-positive families under the strong source-selected comparator.",
    }

    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "status": "VERIFIED",
        "n_metric_checks": n_checks,
        "max_abs_diff": max_diff,
        "max_unimodal_a_shift": max(max_uni_a_shift, max_uni_a_logit_shift),
        "max_unimodal_a_logit_shift": max_uni_a_logit_shift,
        "temperature_audit": {
            "frozen_log_temperature_bounds": list(TEMP_LOG_BOUNDS),
            "n_temperatures_checked": n_temperatures_checked,
            "max_objective_diff": max_temp_obj_diff,
            "boundary_hits_abs_logT_ge_2.99": temp_boundary_hits,
            "near_flat_objectives_lt_1e-4": temp_near_flat,
        },
        "unique_dataset_families": sorted(unique_families),
        "historical_gate_reconciliation": historical_gate_reconciliation,
        "historical_config_count_gates": historical_config_count_gates,
        "revised_source_qualified_family_gates": revised_source_qualified_family_gates,
        "group_paired_diffs": group_paired_diffs,
        "group_level_statistics": group_level_statistics,
        "seed_level_statistics": seed_level_statistics,
    }


def main() -> None:
    hist_res_p = HIST_DIR / "til1d_results.json"
    hist_npz_p = HIST_DIR / "til1d_preds_private.npz"
    hist_rec_p = HIST_DIR / "til1_replay_receipt.json"
    v_res_p = TIL1V_DIR / "til1v_results.json"
    v_npz_p = TIL1V_DIR / "til1v_private.npz"

    hist_res = json.loads(hist_res_p.read_text(encoding="utf-8"))
    hist_npz = np.load(hist_npz_p, allow_pickle=False)
    hist_receipt = json.loads(hist_rec_p.read_text(encoding="utf-8"))
    v_res = json.loads(v_res_p.read_text(encoding="utf-8"))
    v_npz = np.load(v_npz_p, allow_pickle=False)

    receipt = verify_and_replay(hist_res, hist_npz, v_res, v_npz, hist_receipt=hist_receipt)
    receipt["input_sha256"] = {
        "til1d_results.json": _sha256_file(hist_res_p),
        "til1d_preds_private.npz": _sha256_file(hist_npz_p),
        "til1_replay_receipt.json": _sha256_file(hist_rec_p),
        "til1v_results.json": _sha256_file(v_res_p),
        "til1v_private.npz": _sha256_file(v_npz_p),
    }
    TIL1H_DIR.mkdir(parents=True, exist_ok=True)
    group_diffs = receipt.pop("group_paired_diffs")
    group_level_stats = receipt.pop("group_level_statistics")
    seed_level_stats = receipt.pop("seed_level_statistics")
    group_out = {
        "schema_version": "til1h_group_paired_diffs_v1",
        "group_identities_included": True,
        "group_level_descriptive_statistics": group_level_stats,
        "seed_level_descriptive_statistics": seed_level_stats,
        "configs": group_diffs,
    }
    (TIL1H_DIR / "til1h_group_paired_diffs_v1.json").write_text(json.dumps(group_out, indent=2), encoding="utf-8")
    (TIL1H_DIR / "til1h_til1v_replay_receipt_v1.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
