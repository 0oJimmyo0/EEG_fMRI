#!/usr/bin/env python3
"""ICME-R11G shared helpers: frozen config, hashes, tier/role engine, paths."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
from typing import Any, Sequence

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
PRIV_R11B = pathlib.Path(os.environ.get("ICME_R11B_PRIVATE_ROOT", WT.parent / "runs" / "icme-r11b-internal"))
PRIV_R11F = pathlib.Path(os.environ.get("ICME_R11F_PRIVATE_ROOT", WT.parent / "runs" / "icme-r11f-internal"))
PRIV = pathlib.Path(os.environ.get("ICME_R11G_PRIVATE_ROOT", WT.parent / "runs" / "icme-r11g-internal"))
CFG_PATH = HERE / "R11G_FROZEN_CONFIG.json"
MAN_PATH = HERE / "R11G_FREEZE_MANIFEST.json"

STD19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
STD_IDX = [0,1,10,2,16,3,11,12,4,17,5,13,14,6,18,7,15,8,9]
BUDGETS = ("B360", "B270", "B180")
BUDGET_N3 = {"B360": 120, "B270": 90, "B180": 60}
BUDGET_N6 = {"B360": 60, "B270": 45, "B180": 30}
BUDGET_N9 = {"B360": 40, "B270": 30, "B180": 20}


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def md5_file(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def load_cfg() -> dict[str, Any]:
    return json.loads(CFG_PATH.read_text())


def check_freeze() -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_cfg()
    man = json.loads(MAN_PATH.read_text())
    if not str(man.get("status", "")).startswith("FROZEN_BEFORE_NEW_SIGNAL"):
        raise RuntimeError("R11G protocol not frozen before new signal access")
    for rel, expected in man.get("frozen_files", {}).items():
        got = sha256_file(WT / rel)
        if got != expected:
            raise RuntimeError(f"R11G frozen file hash mismatch: {rel} {got} != {expected}")
    return cfg, man


def min_two_sided_signflip_p(n_eval: int) -> float | None:
    if n_eval <= 0:
        return None
    return float(min(1.0, 2.0 / (2 ** n_eval)))


def deterministic_role_sort(ids: Sequence[str], dataset: str, budget: str,
                            prefix: str = "icme-r11g-role|20261223|") -> list[str]:
    def key(pid: str) -> tuple[str, str]:
        h = hashlib.sha256(f"{prefix}{dataset}|{budget}|{pid}".encode("utf-8")).hexdigest()
        return (h, str(pid))
    return sorted([str(x) for x in ids], key=key)


def evaluate_tier_and_roles(
    dev_eligible_ids: Sequence[str],
    eval_candidate_ids: Sequence[str],
    dataset: str,
    budget: str,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic tier & role assignment honoring exposure and sampling feasibility."""
    if cfg is None:
        cfg = load_cfg()
    prefix = cfg["role_hash_prefix"]
    dev = sorted(set(str(x) for x in dev_eligible_ids))
    evc = sorted(set(str(x) for x in eval_candidate_ids))
    overlap = set(dev) & set(evc)
    if overlap:
        raise RuntimeError(f"EXPOSURE_VIOLATION: dev and eval_candidate overlap ({len(overlap)})")
    evc_ord = deterministic_role_sort(evc, dataset, budget, prefix=prefix)
    k_dev = len(dev)
    k_evc = len(evc_ord)
    k_tot = k_dev + k_evc

    # Check tiers in strict descending order requiring both count AND sampling design feasibility.
    tier = "NONE"
    train_core: list[str] = []
    untouched_eval: list[str] = []
    reason = ""
    design: dict[str, Any] = {}

    if k_tot >= 20 and k_dev <= 10 and k_evc >= 10:
        need = 10 - k_dev
        train_core = sorted(dev + evc_ord[:need])
        untouched_eval = sorted(evc_ord[need:])
        tier = "A"
        reason = "K>=20, train_core=10 (incl all dev), untouched_eval>=10"
        design = {
            "train_core_n": 10,
            "untouched_eval_n": len(untouched_eval),
            "universes": 10,
            "universe_size": 9,
            "feasible_allocations": ["N3", "N6", "N9"],
            "disjoint_n6_complement": True,
            "independent_eval": True,
            "min_two_sided_signflip_p": min_two_sided_signflip_p(len(untouched_eval)),
            "infeasible_arms": ["PCA128"] if budget == "B180" else [],
        }
    elif k_tot >= 14 and k_dev <= 9 and k_evc >= 5:
        need = 9 - k_dev
        train_core = sorted(dev + evc_ord[:need])
        untouched_eval = sorted(evc_ord[need:])
        tier = "B"
        reason = "14<=K<=19 (or Tier A sampling blocked), train_core=9 (incl all dev), untouched_eval>=5"
        design = {
            "train_core_n": 9,
            "untouched_eval_n": len(untouched_eval),
            "universes": 1,
            "universe_size": 9,
            "feasible_allocations": ["N3", "N6", "N9"],
            "disjoint_n6_complement": True,
            "independent_eval": True,
            "min_two_sided_signflip_p": min_two_sided_signflip_p(len(untouched_eval)),
            "note_exact_alpha_005_attainable": len(untouched_eval) >= 6,
            "infeasible_arms": ["PCA128"] if budget == "B180" else [],
        }
    elif k_tot >= 10 and k_dev <= 6 and k_evc >= 4:
        need = 6 - k_dev
        train_core = sorted(dev + evc_ord[:need])
        untouched_eval = sorted(evc_ord[need:])
        tier = "C"
        reason = "10<=K<=13 (or higher tier sampling blocked), train_core=6 (incl all dev), untouched_eval>=4"
        design = {
            "train_core_n": 6,
            "untouched_eval_n": len(untouched_eval),
            "universes": 1,
            "universe_size": 6,
            "feasible_allocations": ["N3", "N6"],
            "disjoint_n6_complement": False,
            "independent_eval": True,
            "min_two_sided_signflip_p": min_two_sided_signflip_p(len(untouched_eval)),
            "note_exact_alpha_005_attainable": len(untouched_eval) >= 6,
            "infeasible_arms": ["N9", "disjoint_N6_complement"] + (["PCA128"] if budget == "B180" else []),
        }
    elif k_tot >= 6:
        tier = "D"
        train_core = sorted(dev + evc_ord)
        untouched_eval = []
        reason = "6<=K<=9 (or higher tier eval split blocked); exploratory cross-fitted diagnostics only"
        n6_cf = k_tot >= 7
        infeas = ["N9", "independent_untouched_eval"]
        if not n6_cf:
            infeas.append("cross_fit_N6")
        if budget == "B180":
            infeas.append("PCA128")
        design = {
            "train_core_n": k_tot,
            "untouched_eval_n": 0,
            "universes": 0,
            "universe_size": 0,
            "cross_fit_folds": k_tot,
            "feasible_allocations": ["cross_fit_N3"] + (["cross_fit_N6"] if n6_cf else []),
            "disjoint_n6_complement": False,
            "independent_eval": False,
            "min_two_sided_signflip_p": None,
            "infeasible_arms": infeas,
        }
    else:
        tier = "NONE"
        train_core = sorted(dev)
        untouched_eval = sorted(evc_ord)
        reason = "K<6: no scientific qualification"
        design = {
            "train_core_n": k_dev,
            "untouched_eval_n": k_evc,
            "universes": 0,
            "universe_size": 0,
            "feasible_allocations": [],
            "disjoint_n6_complement": False,
            "independent_eval": False,
            "min_two_sided_signflip_p": None,
            "infeasible_arms": ["all"],
        }

    # Invariant: no dev participant in untouched_eval
    assert not (set(dev) & set(untouched_eval)), "dev leaked into untouched_eval"
    return {
        "dataset": dataset,
        "budget": budget,
        "tier": tier,
        "tier_label": cfg["qualification_tiers"][tier]["label"],
        "reason": reason,
        "k_dev_eligible": k_dev,
        "k_eval_candidates_eligible": k_evc,
        "k_total_eligible": k_tot,
        "sampling_design": design,
        "train_core_ids": train_core,
        "untouched_eval_ids": untouched_eval,
    }


def longest_true_span(mask) -> tuple[int, list[int] | None, int]:
    best = 0
    cur = 0
    best_span = None
    start = 0
    total = 0
    for k, v in enumerate(mask):
        if bool(v):
            total += 1
            if cur == 0:
                start = k
            cur += 1
            if cur > best:
                best = cur
                best_span = [start, k]
        else:
            cur = 0
    return int(best), best_span, int(total)


def support_budget_flags(longest: int) -> dict[str, dict[str, bool]]:
    return {
        "B180": {"N3_60": bool(longest >= 60), "N6_30": bool(longest >= 30), "N9_20": bool(longest >= 20)},
        "B270": {"N3_90": bool(longest >= 90), "N6_45": bool(longest >= 45), "N9_30": bool(longest >= 30)},
        "B360": {"N3_120": bool(longest >= 120), "N6_60": bool(longest >= 60), "N9_40": bool(longest >= 40)},
        "B720_optional": {"N3_240": bool(longest >= 240), "N6_120": bool(longest >= 120), "N9_80": bool(longest >= 80)},
    }
