#!/usr/bin/env python3
"""ICME-R20C: retrospective useful real-data allocation disagreement audit.

Read-only analysis of existing authorized R20B/P6 artifacts. No fitting, no
scoring of raw features/targets, no GPU/downloads/development/locked-test
access. All outputs are public-safe aggregate/anonymized statistics.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Mapping

import numpy as np
from scipy import stats as scipy_stats

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
P6B1_PRIV = pathlib.Path(os.environ.get("P6B1_PRIVATE_ROOT", str(WT.parent / "runs/p6b1-full")))
P6C_PRIV = pathlib.Path(os.environ.get("P6C_PRIVATE_ROOT", str(WT.parent / "runs/p6c-discovery")))
P6D_PRIV = pathlib.Path(os.environ.get("P6D_PRIVATE_ROOT", os.environ.get("P6DA_PRIVATE_ROOT", str(WT.parent / "runs/p6d-discovery"))))
R20B_PRIV = pathlib.Path(os.environ.get("ICME_R20B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r20b-internal")))
P6B1_SRC = WT / "pilot/transfer/p6/p6b1"
if str(P6B1_SRC) not in sys.path:
    sys.path.insert(0, str(P6B1_SRC))
import p6b1_full_common as b1c  # noqa: E402

R20B = WT / "pilot/transfer/icme_r20b"
P6B0_CFG = WT / "pilot/transfer/p6/p6b0/P6B0_FROZEN_CONFIG.json"
P6A1_HARM = WT / "pilot/transfer/p6/p6a1/P6A1_HARMONIZATION_VERIFICATION.md"
P6B1_FULL_CFG = WT / "pilot/transfer/p6/p6b1/P6B1_FULL_CONFIG.json"
P6C_CFG = WT / "pilot/transfer/p6/p6c/P6C_FROZEN_CONFIG.json"
P6D_CFG = WT / "pilot/transfer/p6/p6d/P6DA_FROZEN_CONFIG.json"
FIG1_CSV = WT / "pilot/transfer/icme_r16a/FIG1_F1_ALLOC_CURVES.csv"
N_BOOT = 10000
BOOT_SEED = 20261222
TOL_SIGNFLIP = 1e-15
TOL_ID = 1e-12
TOL_MATCH = 1e-9


# ---------------------------------------------------------------------------
# basic helpers
# ---------------------------------------------------------------------------
def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: pathlib.Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def bool_str(x: bool) -> str:
    return "True" if bool(x) else "False"


def sign_patterns(n: int) -> np.ndarray:
    masks = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = (masks >> np.arange(n, dtype=np.uint32)[None, :]) & 1
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


def bootstrap_indices(n: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, int(n), size=(N_BOOT, int(n)), dtype=np.int16)


SIGNS = {12: sign_patterns(12), 13: sign_patterns(13)}
BOOT = {12: bootstrap_indices(12), 13: bootstrap_indices(13)}


def signflip_p(x: np.ndarray, signs: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    obs = abs(float(x.mean()))
    if obs == 0.0:
        return 1.0
    return float(np.mean(np.abs(signs @ x) / float(len(x)) >= obs - TOL_SIGNFLIP))


def summary_stats(x: np.ndarray) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    n = int(a.size)
    return {
        "n": n,
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "sd_sample": float(a.std(ddof=1)) if n > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "positive_count": int(np.sum(a > 0.0)),
        "negative_count": int(np.sum(a < 0.0)),
        "zero_count": int(np.sum(a == 0.0)),
    }


def paired_stats_full(x: np.ndarray, boot_idx: np.ndarray, signs: np.ndarray) -> dict[str, Any]:
    v = np.asarray(x, dtype=np.float64)
    n = int(v.size)
    mean = float(v.mean())
    median = float(np.median(v))
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    if sd > 0.0:
        t_stat = float(mean / se)
        p_t = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1))
        tc = float(scipy_stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean - tc * se, mean + tc * se
    else:
        t_stat = 0.0 if mean == 0.0 else (float("inf") if mean > 0 else float("-inf"))
        p_t = 1.0 if mean == 0.0 else 0.0
        ci_lo = ci_hi = mean
    bm = boot_idx @ v / float(n)
    b_lo, b_hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    return {
        "n": n,
        "mean": mean,
        "median": median,
        "sd_sample": sd,
        "se": float(se),
        "t": t_stat,
        "p_t": p_t,
        "ci95_t_low": float(ci_lo),
        "ci95_t_high": float(ci_hi),
        "p_signflip": signflip_p(v, signs),
        "boot_ci_low": b_lo,
        "boot_ci_high": b_hi,
        "boot_support_pos": float(np.mean(bm > 0.0)),
        "boot_support_neg": float(np.mean(bm < 0.0)),
        "positive_count": int(np.sum(v > 0.0)),
        "negative_count": int(np.sum(v < 0.0)),
        "zero_count": int(np.sum(v == 0.0)),
    }


def pref_label(means: Mapping[int, float], labels: tuple[int, ...]) -> int:
    return int(min(sorted(labels), key=lambda n: (float(means[n]), int(n))))


def pref_margin(means: Mapping[int, float], labels: tuple[int, ...]) -> float:
    ordered = sorted((float(means[n]), int(n)) for n in labels)
    return float(ordered[1][0] - ordered[0][0])


def boot_pref_info(vals_by_label: Mapping[int, np.ndarray], labels: tuple[int, ...], boot_idx: np.ndarray) -> dict[str, Any]:
    labs = tuple(sorted(int(n) for n in labels))
    n_participants = len(next(iter(vals_by_label.values())))
    stacked = np.vstack([boot_idx @ np.asarray(vals_by_label[lab], dtype=np.float64) / float(n_participants) for lab in labs])
    idx = np.argmin(stacked, axis=0)  # labs sorted ascending -> exact tie lowest N
    rates = {lab: float(np.mean(idx == i)) for i, lab in enumerate(labs)}
    return {"idx": idx, "rates": rates, "labs": labs, "stacked": stacked}


def make_pair_id(source: str, group: str, variant: str, pca_rank: str, budget: int, arm_x: str, arm_y: str) -> str:
    pr = pca_rank if str(pca_rank) != "" else "None"
    return f"{source}|{group}|{variant}|{pr}|B{int(budget)}|{arm_x}_vs_{arm_y}"


def sign_of(x: float) -> int:
    if abs(float(x)) <= 1e-15:
        return 0
    return 1 if x > 0 else -1


def sign_reversal_count(full: float, subs: list[float]) -> int:
    sf = sign_of(full)
    if sf == 0:
        return 0
    return int(sum(1 for v in subs if sign_of(v) == -sf))


# ---------------------------------------------------------------------------
# freeze manifest verification
# ---------------------------------------------------------------------------
def verify_freeze() -> dict:
    path = HERE / "R20C_PROTOCOL_FREEZE_MANIFEST.json"
    if not path.is_file():
        raise RuntimeError("R20C freeze manifest missing")
    man = load_json(path)
    for rel, info in man["frozen_files"].items():
        fp = WT / rel
        if not fp.is_file():
            raise RuntimeError(f"frozen file missing: {rel}")
        if fp.stat().st_size != int(info["bytes"]) or sha256_file(fp) != info["sha256"]:
            raise RuntimeError(f"frozen file changed after R20C freeze: {rel}")
    return man


# ---------------------------------------------------------------------------
# P6 inputs and participant arrays
# ---------------------------------------------------------------------------
def load_p6_inputs() -> dict[str, Any]:
    rows = list(csv.DictReader((R20B / "R20B_P6_USEFULNESS_CONDITIONS.csv").open(encoding="utf-8")))
    prefs = list(csv.DictReader((R20B / "R20B_P6_PREFERENCES.csv").open(encoding="utf-8")))
    revs = list(csv.DictReader((R20B / "R20B_P6_REVERSALS_REGRET.csv").open(encoding="utf-8")))
    r20b_res = load_json(R20B / "R20B_P6_RESCORE_RESULTS.json")
    srcs = [r["source"] for r in rows]
    if srcs != ["P6B1"] * 432 + ["P6C"] * 96 + ["P6D"] * 28:
        raise RuntimeError("R20B public condition row source ordering unexpected")
    z = np.load(R20B_PRIV / "p6_rescore_arrays_private.npz", allow_pickle=False)
    arr_keys = {"P6B1": ("b1_nmse", "b1_r", "b1_r2"), "P6C": ("c_nmse", "c_r", "c_r2"), "P6D": ("d_nmse", "d_r", "d_r2")}
    arrs = {src: (z[k0], z[k1], z[k2]) for src, (k0, k1, k2) in arr_keys.items()}
    nmse_map: dict[tuple, np.ndarray] = {}
    row_by_key: dict[tuple, dict] = {}
    arr_index: dict[tuple, tuple[str, int]] = {}
    off = {"P6B1": 0, "P6C": 432, "P6D": 528}
    for i, row in enumerate(rows):
        src = row["source"]
        idx = i - off[src]
        key = (src, row["group"], row["variant"], row["arm"], row["pca_rank"], int(row["budget"]), int(row["n_participants"]))
        if key in row_by_key:
            raise RuntimeError(f"duplicate public condition key {key}")
        nm = np.asarray(arrs[src][0][idx], dtype=np.float64).mean(axis=0)
        if nm.shape != (12,) or not np.isfinite(nm).all():
            raise RuntimeError(f"invalid participant NMSE array for {key}")
        if abs(float(nm.mean()) - float(row["nmse_mean"])) > 1e-12:
            raise RuntimeError(f"public/private NMSE mean mismatch for {key}")
        nmse_map[key] = nm
        row_by_key[key] = row
        arr_index[key] = (src, idx)
    return {
        "rows": rows, "prefs": prefs, "revs": revs, "r20b_res": r20b_res,
        "arrays": arrs, "nmse_map": nmse_map, "row_by_key": row_by_key, "arr_index": arr_index,
    }


def values_for_arm(p6: Mapping[str, Any], source: str, group: str, variant: str, arm: str, pca_rank: str, budget: int, labels: tuple[int, ...]) -> dict[int, np.ndarray]:
    out = {}
    for n in labels:
        key = (source, group, variant, arm, str(pca_rank), int(budget), int(n))
        if key not in p6["nmse_map"]:
            raise RuntimeError(f"missing condition {key}")
        out[int(n)] = p6["nmse_map"][key]
    return out


def get_fold_mapping() -> tuple[dict, dict, np.ndarray, list[str]]:
    b1c.verify_full_config()
    b1c.verify_full_preaccess_freeze()
    pre = b1c.load_full_predeclaration(P6B1_PRIV)
    rb = b1c.verify_full_role_binding(pre)
    p_alias = sorted(rb["participant_alias_to_id"].keys())
    if len(p_alias) != 12:
        raise RuntimeError("P6-B1 participant count != 12")
    pidx = {pa: i for i, pa in enumerate(p_alias)}
    fold = np.full(12, -1, dtype=np.int64)
    for u in range(4):
        held = list(rb["folds_by_universe"][str(u)]["held_participants"])
        if len(held) != 3:
            raise RuntimeError("held participants per fold != 3")
        for pa in held:
            if pa not in pidx:
                raise RuntimeError("held participant unknown")
            j = pidx[pa]
            if fold[j] != -1:
                raise RuntimeError("participant held in multiple folds")
            fold[j] = u
    if np.any(fold < 0):
        raise RuntimeError("participant not held in any fold")
    return pre, rb, fold, p_alias


# ---------------------------------------------------------------------------
# pair audit (P6-B1 and P6-C arm pairs)
# ---------------------------------------------------------------------------
def subset_pair_eval(vals_by_arm: Mapping[str, Mapping[int, np.ndarray]], labels: tuple[int, ...], arm_x: str, arm_y: str, idx: np.ndarray) -> dict[str, Any]:
    labs = tuple(sorted(int(n) for n in labels))
    means = {arm: {n: float(np.asarray(vals_by_arm[arm][n], dtype=np.float64)[idx].mean()) for n in labs} for arm in (arm_x, arm_y)}
    prefs = {arm: pref_label(means[arm], labs) for arm in (arm_x, arm_y)}
    g39 = {arm: means[arm][3] - means[arm][9] for arm in (arm_x, arm_y)}
    con = {
        "G39_x": g39[arm_x],
        "G39_y": g39[arm_y],
        "Delta39": g39[arm_x] - g39[arm_y],
    }
    if 6 in labs:
        g69 = {arm: means[arm][6] - means[arm][9] for arm in (arm_x, arm_y)}
        con["G69_x"] = g69[arm_x]
        con["G69_y"] = g69[arm_y]
        con["Delta69"] = g69[arm_x] - g69[arm_y]
    rx = (means[arm_y][prefs[arm_x]] - means[arm_y][prefs[arm_y]]) / means[arm_y][prefs[arm_y]]
    ry = (means[arm_x][prefs[arm_y]] - means[arm_x][prefs[arm_x]]) / means[arm_x][prefs[arm_x]]
    return {
        "means": means,
        "prefs": prefs,
        "contrasts": con,
        "regret_x_to_y": float(rx),
        "regret_y_to_x": float(ry),
        "max_rel_regret": float(max(rx, ry)),
    }


def audit_pair(
    vals_by_arm: Mapping[str, Mapping[int, np.ndarray]],
    labels: tuple[int, ...],
    arm_x: str,
    arm_y: str,
    fold_of_participant: np.ndarray,
    meta: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    labs = tuple(sorted(int(n) for n in labels))
    n = len(next(iter(vals_by_arm[arm_x].values())))
    boot_idx, signs = BOOT[n], SIGNS[n]
    full_idx = np.arange(n)
    full_eval = subset_pair_eval(vals_by_arm, labs, arm_x, arm_y, full_idx)

    # participant vectors for core contrasts
    vectors: dict[str, np.ndarray] = {}
    for arm in (arm_x, arm_y):
        vectors[f"G39_{'x' if arm == arm_x else 'y'}"] = np.asarray(vals_by_arm[arm][3]) - np.asarray(vals_by_arm[arm][9])
        if 6 in labs:
            vectors[f"G69_{'x' if arm == arm_x else 'y'}"] = np.asarray(vals_by_arm[arm][6]) - np.asarray(vals_by_arm[arm][9])
    vectors["Delta39"] = vectors["G39_x"] - vectors["G39_y"]
    if 6 in labs:
        vectors["Delta69"] = vectors["G69_x"] - vectors["G69_y"]
    pref_x = int(full_eval["prefs"][arm_x]); pref_y = int(full_eval["prefs"][arm_y])
    reg_x = (np.asarray(vals_by_arm[arm_y][pref_x]) - np.asarray(vals_by_arm[arm_y][pref_y])) / np.asarray(vals_by_arm[arm_y][pref_y])
    reg_y = (np.asarray(vals_by_arm[arm_x][pref_y]) - np.asarray(vals_by_arm[arm_x][pref_x])) / np.asarray(vals_by_arm[arm_x][pref_x])
    vectors["regret_x_to_y_p"] = reg_x
    vectors["regret_y_to_x_p"] = reg_y

    stats = {name: paired_stats_full(vec, boot_idx, signs) for name, vec in vectors.items()}

    # paired bootstrap preference/disagreement
    bp_x = boot_pref_info(vals_by_arm[arm_x], labs, boot_idx)
    bp_y = boot_pref_info(vals_by_arm[arm_y], labs, boot_idx)
    pref_idx_x = int(labs.index(pref_x)); pref_idx_y = int(labs.index(pref_y))
    obs_pair_rate = float(np.mean((bp_x["idx"] == pref_idx_x) & (bp_y["idx"] == pref_idx_y)))
    rev_pair_rate = float(np.mean((bp_x["idx"] == pref_idx_y) & (bp_y["idx"] == pref_idx_x)))
    disagree_rate = float(np.mean(bp_x["idx"] != bp_y["idx"]))

    # LOO / LOFO / fold subsets
    loo_indices = [np.delete(full_idx, i) for i in range(n)]
    loo_evals = [subset_pair_eval(vals_by_arm, labs, arm_x, arm_y, ii) for ii in loo_indices]
    folds = sorted(set(int(x) for x in fold_of_participant))
    fold_evals = {}
    lofo_evals = {}
    for f in folds:
        in_f = np.where(fold_of_participant == f)[0]
        out_f = np.where(fold_of_participant != f)[0]
        fold_evals[f] = subset_pair_eval(vals_by_arm, labs, arm_x, arm_y, in_f)
        lofo_evals[f] = subset_pair_eval(vals_by_arm, labs, arm_x, arm_y, out_f)

    contrast_names = list(vectors.keys())
    subset_meta: dict[str, dict[str, Any]] = {}
    for name in contrast_names:
        full_val = float(stats[name]["mean"])
        if name in ("G39_x", "G39_y", "Delta39", "G69_x", "G69_y", "Delta69"):
            loo_vals = [float(e["contrasts"][name]) for e in loo_evals]
            lofo_vals = [float(e["contrasts"][name]) for e in lofo_evals.values()]
            fold_vals = [float(e["contrasts"][name]) for e in fold_evals.values()]
            note = "recomputed_preferences_and_regret_for_subset"
        else:
            # participant-vector fixed-label sensitivity for regret vectors
            key = "regret_x_to_y" if name == "regret_x_to_y_p" else "regret_y_to_x"
            loo_vals = [float(np.asarray(vectors[name])[ii].mean()) for ii in loo_indices]
            lofo_vals = [float(np.asarray(vectors[name])[np.where(fold_of_participant != f)[0]].mean()) for f in folds]
            fold_vals = [float(np.asarray(vectors[name])[np.where(fold_of_participant == f)[0]].mean()) for f in folds]
            note = "fixed_label_participant_vector_LOO_LOFO"
        subset_meta[name] = {
            "loo_min": float(min(loo_vals)), "loo_max": float(max(loo_vals)),
            "loo_sign_reversal_count": sign_reversal_count(full_val, loo_vals),
            "lofo_min": float(min(lofo_vals)), "lofo_max": float(max(lofo_vals)),
            "lofo_sign_reversal_count": sign_reversal_count(full_val, lofo_vals),
            "fold_min": float(min(fold_vals)), "fold_max": float(max(fold_vals)),
            "fold_sign_match_count": int(sum(1 for v in fold_vals if sign_of(v) == sign_of(full_val) and sign_of(full_val) != 0)),
            "subset_note": note,
        }

    loo_pref_changes_x = int(sum(1 for e in loo_evals if e["prefs"][arm_x] != pref_x))
    loo_pref_changes_y = int(sum(1 for e in loo_evals if e["prefs"][arm_y] != pref_y))
    lofo_pref_changes_x = int(sum(1 for e in lofo_evals.values() if e["prefs"][arm_x] != pref_x))
    lofo_pref_changes_y = int(sum(1 for e in lofo_evals.values() if e["prefs"][arm_y] != pref_y))
    fold_pref_changes_x = int(sum(1 for e in fold_evals.values() if e["prefs"][arm_x] != pref_x))
    fold_pref_changes_y = int(sum(1 for e in fold_evals.values() if e["prefs"][arm_y] != pref_y))
    loo_maxreg = [e["max_rel_regret"] for e in loo_evals]
    lofo_maxreg = [e["max_rel_regret"] for e in lofo_evals.values()]
    fold_maxreg = [e["max_rel_regret"] for e in fold_evals.values()]

    pair_row: dict[str, Any] = dict(meta)
    pair_row.update({
        "n_participants": int(n),
        "available_N": "|".join(str(x) for x in labs),
        "pref_x": int(pref_x),
        "pref_y": int(pref_y),
        "preference_margin_x": float(pref_margin(full_eval["means"][arm_x], labs)),
        "preference_margin_y": float(pref_margin(full_eval["means"][arm_y], labs)),
        "nmse_x_N3": float(full_eval["means"][arm_x][3]),
        "nmse_y_N3": float(full_eval["means"][arm_y][3]),
        "nmse_x_N9": float(full_eval["means"][arm_x][9]),
        "nmse_y_N9": float(full_eval["means"][arm_y][9]),
        "G39_x_mean": float(stats["G39_x"]["mean"]),
        "G39_x_ci95_t_low": float(stats["G39_x"]["ci95_t_low"]),
        "G39_x_ci95_t_high": float(stats["G39_x"]["ci95_t_high"]),
        "G39_x_p_t": float(stats["G39_x"]["p_t"]),
        "G39_x_p_signflip": float(stats["G39_x"]["p_signflip"]),
        "G39_y_mean": float(stats["G39_y"]["mean"]),
        "G39_y_ci95_t_low": float(stats["G39_y"]["ci95_t_low"]),
        "G39_y_ci95_t_high": float(stats["G39_y"]["ci95_t_high"]),
        "G39_y_p_t": float(stats["G39_y"]["p_t"]),
        "G39_y_p_signflip": float(stats["G39_y"]["p_signflip"]),
        "Delta39_mean": float(stats["Delta39"]["mean"]),
        "Delta39_ci95_t_low": float(stats["Delta39"]["ci95_t_low"]),
        "Delta39_ci95_t_high": float(stats["Delta39"]["ci95_t_high"]),
        "Delta39_p_t": float(stats["Delta39"]["p_t"]),
        "Delta39_p_signflip": float(stats["Delta39"]["p_signflip"]),
        "Delta39_boot_ci_low": float(stats["Delta39"]["boot_ci_low"]),
        "Delta39_boot_ci_high": float(stats["Delta39"]["boot_ci_high"]),
        "Delta39_boot_support_pos": float(stats["Delta39"]["boot_support_pos"]),
        "Delta39_boot_support_neg": float(stats["Delta39"]["boot_support_neg"]),
        "boot_disagreement_rate": disagree_rate,
        "boot_observed_pref_pair_rate": obs_pair_rate,
        "boot_reverse_pref_pair_rate": rev_pair_rate,
        "regret_x_to_y_global": float(full_eval["regret_x_to_y"]),
        "regret_y_to_x_global": float(full_eval["regret_y_to_x"]),
        "max_rel_regret_global": float(full_eval["max_rel_regret"]),
        "regret_x_to_y_p_mean": float(stats["regret_x_to_y_p"]["mean"]),
        "regret_x_to_y_p_ci95_t_low": float(stats["regret_x_to_y_p"]["ci95_t_low"]),
        "regret_x_to_y_p_ci95_t_high": float(stats["regret_x_to_y_p"]["ci95_t_high"]),
        "regret_x_to_y_p_p_t": float(stats["regret_x_to_y_p"]["p_t"]),
        "regret_x_to_y_p_p_signflip": float(stats["regret_x_to_y_p"]["p_signflip"]),
        "regret_y_to_x_p_mean": float(stats["regret_y_to_x_p"]["mean"]),
        "regret_y_to_x_p_ci95_t_low": float(stats["regret_y_to_x_p"]["ci95_t_low"]),
        "regret_y_to_x_p_ci95_t_high": float(stats["regret_y_to_x_p"]["ci95_t_high"]),
        "regret_y_to_x_p_p_t": float(stats["regret_y_to_x_p"]["p_t"]),
        "regret_y_to_x_p_p_signflip": float(stats["regret_y_to_x_p"]["p_signflip"]),
        "loo_Delta39_min": subset_meta["Delta39"]["loo_min"],
        "loo_Delta39_max": subset_meta["Delta39"]["loo_max"],
        "loo_Delta39_sign_reversal_count": subset_meta["Delta39"]["loo_sign_reversal_count"],
        "loo_pref_change_x_count": loo_pref_changes_x,
        "loo_pref_change_y_count": loo_pref_changes_y,
        "loo_max_regret_min": float(min(loo_maxreg)),
        "loo_max_regret_max": float(max(loo_maxreg)),
        "lofo_Delta39_min": subset_meta["Delta39"]["lofo_min"],
        "lofo_Delta39_max": subset_meta["Delta39"]["lofo_max"],
        "lofo_Delta39_sign_reversal_count": subset_meta["Delta39"]["lofo_sign_reversal_count"],
        "lofo_pref_change_x_count": lofo_pref_changes_x,
        "lofo_pref_change_y_count": lofo_pref_changes_y,
        "lofo_max_regret_min": float(min(lofo_maxreg)),
        "lofo_max_regret_max": float(max(lofo_maxreg)),
        "fold_Delta39_min": subset_meta["Delta39"]["fold_min"],
        "fold_Delta39_max": subset_meta["Delta39"]["fold_max"],
        "fold_Delta39_sign_match_count": subset_meta["Delta39"]["fold_sign_match_count"],
        "fold_pref_change_x_count": fold_pref_changes_x,
        "fold_pref_change_y_count": fold_pref_changes_y,
        "fold_max_regret_min": float(min(fold_maxreg)),
        "fold_max_regret_max": float(max(fold_maxreg)),
    })
    if 6 in labs:
        pair_row.update({
            "nmse_x_N6": float(full_eval["means"][arm_x][6]),
            "nmse_y_N6": float(full_eval["means"][arm_y][6]),
            "G69_x_mean": float(stats["G69_x"]["mean"]),
            "G69_x_ci95_t_low": float(stats["G69_x"]["ci95_t_low"]),
            "G69_x_ci95_t_high": float(stats["G69_x"]["ci95_t_high"]),
            "G69_x_p_t": float(stats["G69_x"]["p_t"]),
            "G69_x_p_signflip": float(stats["G69_x"]["p_signflip"]),
            "G69_y_mean": float(stats["G69_y"]["mean"]),
            "G69_y_ci95_t_low": float(stats["G69_y"]["ci95_t_low"]),
            "G69_y_ci95_t_high": float(stats["G69_y"]["ci95_t_high"]),
            "G69_y_p_t": float(stats["G69_y"]["p_t"]),
            "G69_y_p_signflip": float(stats["G69_y"]["p_signflip"]),
            "Delta69_mean": float(stats["Delta69"]["mean"]),
            "Delta69_ci95_t_low": float(stats["Delta69"]["ci95_t_low"]),
            "Delta69_ci95_t_high": float(stats["Delta69"]["ci95_t_high"]),
            "Delta69_p_t": float(stats["Delta69"]["p_t"]),
            "Delta69_p_signflip": float(stats["Delta69"]["p_signflip"]),
            "Delta69_boot_ci_low": float(stats["Delta69"]["boot_ci_low"]),
            "Delta69_boot_ci_high": float(stats["Delta69"]["boot_ci_high"]),
            "Delta69_boot_support_pos": float(stats["Delta69"]["boot_support_pos"]),
            "Delta69_boot_support_neg": float(stats["Delta69"]["boot_support_neg"]),
            "loo_Delta69_min": subset_meta["Delta69"]["loo_min"],
            "loo_Delta69_max": subset_meta["Delta69"]["loo_max"],
            "loo_Delta69_sign_reversal_count": subset_meta["Delta69"]["loo_sign_reversal_count"],
            "lofo_Delta69_min": subset_meta["Delta69"]["lofo_min"],
            "lofo_Delta69_max": subset_meta["Delta69"]["lofo_max"],
            "lofo_Delta69_sign_reversal_count": subset_meta["Delta69"]["lofo_sign_reversal_count"],
        })
    for lab in labs:
        pair_row[f"boot_pref_rate_x_N{lab}"] = float(bp_x["rates"][lab])
        pair_row[f"boot_pref_rate_y_N{lab}"] = float(bp_y["rates"][lab])

    contrast_rows = []
    for name in contrast_names:
        row = dict(meta)
        row["contrast"] = name
        row.update(stats[name])
        row.update(subset_meta[name])
        contrast_rows.append(row)
    return pair_row, contrast_rows


# ---------------------------------------------------------------------------
# ds007216 CV seed contrasts
# ---------------------------------------------------------------------------
def load_cv_seed_data() -> dict[str, Any]:
    r20b_cv = load_json(R20B / "R20B_CV_RESULTS_V2.json")
    per_seed_rows = list(csv.DictReader((R20B / "R20B_CV_PER_SEED_METRICS.csv").open(encoding="utf-8")))
    public_by_seed = {int(r["seed"]): r for r in per_seed_rows}
    seeds = list(range(5001, 5031))
    ckpt_data = {}
    max_public_diff = 0.0
    for s in seeds:
        p = R20B_PRIV / "cv_ckpts" / f"cv_only_seed{s}_F1.npz"
        if not p.is_file():
            raise RuntimeError(f"missing R20B CV checkpoint seed {s}")
        with np.load(p, allow_pickle=False) as z:
            if "pm_nmse" not in z.files:
                raise RuntimeError(f"pm_nmse missing seed {s}")
            pm = np.asarray(z["pm_nmse"], dtype=np.float64)
        if pm.shape != (3, 13) or not np.isfinite(pm).all():
            raise RuntimeError(f"invalid pm_nmse shape/finiteness seed {s}")
        ckpt_data[s] = pm
        pub = public_by_seed[s]
        means = pm.mean(axis=1)
        for i, lab in enumerate(("N3", "N6", "N9")):
            d = abs(float(means[i]) - float(pub[f"nmse_{lab}_mean"]))
            max_public_diff = max(max_public_diff, d)
            if d > TOL_ID:
                raise RuntimeError(f"R20B public/private CV mean mismatch seed {s} {lab}: {d}")
    if len(set(seeds)) != 30:
        raise RuntimeError("CV seeds invalid")
    return {"r20b_cv": r20b_cv, "public_by_seed": public_by_seed, "ckpt_data": ckpt_data, "max_public_diff": max_public_diff}


def analyze_cv() -> dict[str, Any]:
    cv = load_cv_seed_data()
    boot_idx, signs = BOOT[13], SIGNS[13]
    n = 13
    per_rows: list[dict[str, Any]] = []
    seed_vectors: dict[str, list[np.ndarray]] = {"d69": [], "d36": [], "G": []}
    for s, pm in cv["ckpt_data"].items():
        v_n3, v_n6, v_n9 = pm[0], pm[1], pm[2]
        means = {"N3": float(v_n3.mean()), "N6": float(v_n6.mean()), "N9": float(v_n9.mean())}
        full_pref = min(("N3", "N6", "N9"), key=lambda lab: (means[lab], lab))
        ordered = sorted((means[lab], lab) for lab in ("N3", "N6", "N9"))
        full_margin = float(ordered[1][0] - ordered[0][0])
        d69 = v_n6 - v_n9
        d36 = v_n3 - v_n6
        G = v_n3 - v_n9
        identity_err = float(np.max(np.abs(G - (d69 + d36))))
        if identity_err > TOL_ID:
            raise RuntimeError(f"d69+d36 identity failure seed {s}: {identity_err}")
        st69 = paired_stats_full(d69, boot_idx, signs)
        st36 = paired_stats_full(d36, boot_idx, signs)
        stG = paired_stats_full(G, boot_idx, signs)
        seed_vectors["d69"].append(d69); seed_vectors["d36"].append(d36); seed_vectors["G"].append(G)

        # bootstrap preferences from resampled participant means
        boot_means = {lab: (boot_idx @ pm[i] / float(n)) for i, lab in enumerate(("N3", "N6", "N9"))}
        stack = np.vstack([boot_means["N3"], boot_means["N6"], boot_means["N9"]])
        pref_idx = np.argmin(stack, axis=0)
        full_rates = {lab: float(np.mean(pref_idx == i)) for i, lab in enumerate(("N3", "N6", "N9"))}
        n6_win_rate = float(np.mean(boot_means["N6"] <= boot_means["N9"]))
        n9_win_rate = float(np.mean(boot_means["N9"] < boot_means["N6"]))
        n3_win_rate = float(np.mean(boot_means["N3"] <= boot_means["N6"]))
        n6_vs_n3_win_rate = float(np.mean(boot_means["N6"] < boot_means["N3"]))
        # observed pairwise winners (tie lowest label)
        w69 = "N6" if means["N6"] <= means["N9"] else "N9"
        m69 = abs(means["N6"] - means["N9"])
        w36 = "N3" if means["N3"] <= means["N6"] else "N6"
        m36 = abs(means["N3"] - means["N6"])
        # LOO participant summaries
        loo_d69, loo_d36, loo_prefs = [], [], []
        for i in range(n):
            idx = np.delete(np.arange(n), i)
            mm = {"N3": float(v_n3[idx].mean()), "N6": float(v_n6[idx].mean()), "N9": float(v_n9[idx].mean())}
            loo_d69.append(mm["N6"] - mm["N9"])
            loo_d36.append(mm["N3"] - mm["N6"])
            loo_prefs.append(min(("N3", "N6", "N9"), key=lambda lab: (mm[lab], lab)))
        row = {
            "seed": int(s),
            "pref": full_pref,
            "preference_margin": full_margin,
            "nmse_N3": means["N3"], "nmse_N6": means["N6"], "nmse_N9": means["N9"],
            "d69_mean": st69["mean"], "d69_median": st69["median"], "d69_sd_sample": st69["sd_sample"],
            "d69_se": st69["se"], "d69_t": st69["t"], "d69_p_t": st69["p_t"],
            "d69_ci95_t_low": st69["ci95_t_low"], "d69_ci95_t_high": st69["ci95_t_high"],
            "d69_p_signflip": st69["p_signflip"],
            "d69_boot_ci_low": st69["boot_ci_low"], "d69_boot_ci_high": st69["boot_ci_high"],
            "d69_boot_support_pos": st69["boot_support_pos"], "d69_boot_support_neg": st69["boot_support_neg"],
            "d69_positive_count": st69["positive_count"], "d69_negative_count": st69["negative_count"],
            "d36_mean": st36["mean"], "d36_median": st36["median"], "d36_sd_sample": st36["sd_sample"],
            "d36_se": st36["se"], "d36_t": st36["t"], "d36_p_t": st36["p_t"],
            "d36_ci95_t_low": st36["ci95_t_low"], "d36_ci95_t_high": st36["ci95_t_high"],
            "d36_p_signflip": st36["p_signflip"],
            "d36_boot_ci_low": st36["boot_ci_low"], "d36_boot_ci_high": st36["boot_ci_high"],
            "d36_boot_support_pos": st36["boot_support_pos"], "d36_boot_support_neg": st36["boot_support_neg"],
            "d36_positive_count": st36["positive_count"], "d36_negative_count": st36["negative_count"],
            "G39_mean": stG["mean"], "G39_ci95_t_low": stG["ci95_t_low"], "G39_ci95_t_high": stG["ci95_t_high"],
            "G39_p_t": stG["p_t"], "G39_p_signflip": stG["p_signflip"],
            "G39_boot_ci_low": stG["boot_ci_low"], "G39_boot_ci_high": stG["boot_ci_high"],
            "G39_boot_support_pos": stG["boot_support_pos"], "G39_boot_support_neg": stG["boot_support_neg"],
            "G39_positive_count": stG["positive_count"], "G39_negative_count": stG["negative_count"],
            "identity_max_abs_error": identity_err,
            "boot_pref_rate_N3": full_rates["N3"], "boot_pref_rate_N6": full_rates["N6"], "boot_pref_rate_N9": full_rates["N9"],
            "pairwise_winner_N6_vs_N9": w69, "pairwise_margin_N6_N9": m69,
            "boot_pairwise_N6_win_rate": n6_win_rate, "boot_pairwise_N9_win_rate": n9_win_rate,
            "pairwise_winner_N3_vs_N6": w36, "pairwise_margin_N3_N6": m36,
            "boot_pairwise_N3_win_rate": n3_win_rate, "boot_pairwise_N6_vs_N3_win_rate": n6_vs_n3_win_rate,
            "loo_d69_min": float(min(loo_d69)), "loo_d69_max": float(max(loo_d69)),
            "loo_d69_sign_reversal_count": sign_reversal_count(st69["mean"], loo_d69),
            "loo_d36_min": float(min(loo_d36)), "loo_d36_max": float(max(loo_d36)),
            "loo_d36_sign_reversal_count": sign_reversal_count(st36["mean"], loo_d36),
            "loo_pref_change_count": int(sum(1 for p in loo_prefs if p != full_pref)),
        }
        per_rows.append(row)

    # seed-level variability
    def vec_summary(name: str) -> dict[str, Any]:
        a = np.array([float(r[name]) for r in per_rows], dtype=np.float64)
        return summary_stats(a)

    summary: dict[str, Any] = {
        "n_seeds": 30,
        "seeds": list(range(5001, 5031)),
        "pref_counts": {lab: int(sum(1 for r in per_rows if r["pref"] == lab)) for lab in ("N3", "N6", "N9")},
        "pairwise_N6_vs_N9_winner_counts": {"N6": int(sum(1 for r in per_rows if r["pairwise_winner_N6_vs_N9"] == "N6")), "N9": int(sum(1 for r in per_rows if r["pairwise_winner_N6_vs_N9"] == "N9"))},
        "pairwise_N3_vs_N6_winner_counts": {"N3": int(sum(1 for r in per_rows if r["pairwise_winner_N3_vs_N6"] == "N3")), "N6": int(sum(1 for r in per_rows if r["pairwise_winner_N3_vs_N6"] == "N6"))},
        "seed_level_variability": {
            "d69_mean": vec_summary("d69_mean"),
            "d36_mean": vec_summary("d36_mean"),
            "G39_mean": vec_summary("G39_mean"),
            "preference_margin": vec_summary("preference_margin"),
            "pairwise_margin_N6_N9": vec_summary("pairwise_margin_N6_N9"),
            "pairwise_margin_N3_N6": vec_summary("pairwise_margin_N3_N6"),
            "loo_d69_sign_reversal_count": vec_summary("loo_d69_sign_reversal_count"),
            "loo_d36_sign_reversal_count": vec_summary("loo_d36_sign_reversal_count"),
            "loo_pref_change_count": vec_summary("loo_pref_change_count"),
        },
        "conditional_bootstrap_per_seed_summary": {},
        "public_private_max_abs_mean_diff": cv["max_public_diff"],
        "identity_max_abs_error_over_all_seeds": float(max(r["identity_max_abs_error"] for r in per_rows)),
    }
    for key in ("d69", "d36", "G39"):
        s_lo = np.array([r[f"{key}_boot_ci_low"] for r in per_rows])
        s_hi = np.array([r[f"{key}_boot_ci_high"] for r in per_rows])
        s_pos = np.array([r[f"{key}_boot_support_pos"] for r in per_rows])
        s_neg = np.array([r[f"{key}_boot_support_neg"] for r in per_rows])
        ci_low = np.array([r[f"{key}_ci95_t_low"] for r in per_rows])
        ci_hi = np.array([r[f"{key}_ci95_t_high"] for r in per_rows])
        sfp = np.array([r[f"{key}_p_signflip"] for r in per_rows])
        pt = np.array([r[f"{key}_p_t"] for r in per_rows])
        summary["conditional_bootstrap_per_seed_summary"][key] = {
            "boot_ci_low_across_seeds": summary_stats(s_lo),
            "boot_ci_high_across_seeds": summary_stats(s_hi),
            "boot_support_pos_across_seeds": summary_stats(s_pos),
            "boot_support_neg_across_seeds": summary_stats(s_neg),
            "n_seeds_boot_ci_low_gt_0": int(np.sum(s_lo > 0)),
            "n_seeds_boot_ci_high_lt_0": int(np.sum(s_hi < 0)),
            "n_seeds_boot_ci_crosses_0": int(np.sum((s_lo <= 0) & (s_hi >= 0))),
            "n_seeds_boot_support_pos_gt_0.5": int(np.sum(s_pos > 0.5)),
            "n_seeds_t_ci_low_gt_0": int(np.sum(ci_low > 0)),
            "n_seeds_t_ci_high_lt_0": int(np.sum(ci_hi < 0)),
            "n_seeds_t_ci_crosses_0": int(np.sum((ci_low <= 0) & (ci_hi >= 0))),
            "n_seeds_p_signflip_lt_0.05_descriptive": int(np.sum(sfp < 0.05)),
            "n_seeds_p_t_lt_0.05_descriptive": int(np.sum(pt < 0.05)),
        }
    summary["conditional_bootstrap_preferences_across_seeds"] = {
        "boot_pref_rate_N3": summary_stats(np.array([r["boot_pref_rate_N3"] for r in per_rows])),
        "boot_pref_rate_N6": summary_stats(np.array([r["boot_pref_rate_N6"] for r in per_rows])),
        "boot_pref_rate_N9": summary_stats(np.array([r["boot_pref_rate_N9"] for r in per_rows])),
        "n_seeds_boot_pairwise_N9_gt_N6_rate_gt_0.5": int(sum(1 for r in per_rows if r["boot_pairwise_N9_win_rate"] > 0.5)),
        "n_seeds_boot_pairwise_N6_ge_N9_rate_gt_0.5": int(sum(1 for r in per_rows if r["boot_pairwise_N6_win_rate"] > 0.5)),
    }

    # historical comparison
    hist = cv["r20b_cv"]["historical_comparison"]
    hm = hist["nmse_means"]
    fig1_rows = list(csv.DictReader(FIG1_CSV.open(encoding="utf-8")))
    fig1_orig = [r for r in fig1_rows if r["mode"] == "orig" and r["arm"] == "A"]
    if len(fig1_orig) != 3:
        raise RuntimeError("FIG1 orig Arm A rows unexpected")
    fig1_by_lab = {r["allocation"]: r for r in fig1_orig}
    hist_boot = {lab: float(fig1_by_lab[lab]["boot_pref_stability"]) for lab in ("N3", "N6", "N9")}
    for lab in ("N3", "N6", "N9"):
        if abs(float(hm[lab]) - float(fig1_by_lab[lab]["nmse_mean"])) > TOL_ID:
            raise RuntimeError(f"historical mean mismatch FIG1 vs R20B {lab}")
    hist_d69 = float(hm["N6"]) - float(hm["N9"])
    hist_d36 = float(hm["N3"]) - float(hm["N6"])
    hist_G = float(hm["N3"]) - float(hm["N9"])
    new_d69_mean = float(np.mean([r["d69_mean"] for r in per_rows]))
    new_d36_mean = float(np.mean([r["d36_mean"] for r in per_rows]))
    new_G_mean = float(np.mean([r["G39_mean"] for r in per_rows]))
    hist_cmp = {
        "historical_seed": 20261222,
        "historical_nmse_means": {lab: float(hm[lab]) for lab in ("N3", "N6", "N9")},
        "historical_preference": hist["preference"],
        "historical_preference_margin": float(hist["preference_margin"]),
        "historical_d69": hist_d69,
        "historical_d36": hist_d36,
        "historical_G39": hist_G,
        "historical_fig1_boot_pref_stability": hist_boot,
        "historical_conditional_bootstrap_N9_preference_stability": hist_boot["N9"],
        "new_30_mean_d69_minus_historical_d69": new_d69_mean - hist_d69,
        "new_30_mean_d36_minus_historical_d36": new_d36_mean - hist_d36,
        "new_30_mean_G39_minus_historical_G39": new_G_mean - hist_G,
        "new_30_seeds_d69_positive_favors_N9": int(sum(1 for r in per_rows if r["d69_mean"] > 0)),
        "new_30_seeds_d69_negative_favors_N6": int(sum(1 for r in per_rows if r["d69_mean"] < 0)),
        "new_30_seeds_d36_positive_favors_N6": int(sum(1 for r in per_rows if r["d36_mean"] > 0)),
        "new_30_seeds_d36_negative_favors_N3": int(sum(1 for r in per_rows if r["d36_mean"] < 0)),
        "new_30_seed_boot_pref_N9_rate_min": float(min(r["boot_pref_rate_N9"] for r in per_rows)),
        "new_30_seed_boot_pref_N9_rate_median": float(np.median([r["boot_pref_rate_N9"] for r in per_rows])),
        "new_30_seed_boot_pref_N9_rate_max": float(max(r["boot_pref_rate_N9"] for r in per_rows)),
        "n_new_seeds_boot_pref_N9_rate_ge_historical_0.9128": int(sum(1 for r in per_rows if r["boot_pref_rate_N9"] >= hist_boot["N9"] - 1e-12)),
    }

    # existing 3 CV-only seeds, kept separate
    existing = cv["r20b_cv"]["existing_cv_only_3_seeds"]["per_seed"]
    existing_rows = []
    for rr in existing:
        m3, m6, m9 = float(rr["nmse_N3_mean"]), float(rr["nmse_N6_mean"]), float(rr["nmse_N9_mean"])
        pref = min(("N3", "N6", "N9"), key=lambda lab: ({"N3": m3, "N6": m6, "N9": m9}[lab], lab))
        existing_rows.append({
            "seed": int(rr["seed"]), "pref": pref,
            "nmse_N3": m3, "nmse_N6": m6, "nmse_N9": m9,
            "d69": m6 - m9, "d36": m3 - m6, "G39": m3 - m9,
            "preference_margin": pref_margin({3: m3, 6: m6, 9: m9}, (3, 6, 9)),
            "pairwise_margin_N6_N9": abs(m6 - m9), "pairwise_margin_N3_N6": abs(m3 - m6),
        })
    cum_pref_counts = {lab: int(sum(1 for r in per_rows if r["pref"] == lab) + sum(1 for r in existing_rows if r["pref"] == lab)) for lab in ("N3", "N6", "N9")}
    # compute cumulative pairwise cleanly from means
    p69_counts = {"N6": 0, "N9": 0}
    p36_counts = {"N3": 0, "N6": 0}
    for r in per_rows:
        p69_counts[r["pairwise_winner_N6_vs_N9"]] += 1
        p36_counts[r["pairwise_winner_N3_vs_N6"]] += 1
    for r in existing_rows:
        p69_counts["N6" if r["nmse_N6"] <= r["nmse_N9"] else "N9"] += 1
        p36_counts["N3" if r["nmse_N3"] <= r["nmse_N6"] else "N6"] += 1
    cum = {
        "note": "existing 3 CV-only seeds kept separate; cumulative descriptive only; not nested 0/9; nested 0/9 preserved separately unchanged",
        "n_seeds": 33,
        "pref_counts": cum_pref_counts,
        "pairwise_N6_vs_N9": p69_counts,
        "pairwise_N3_vs_N6": p36_counts,
    }

    return {
        "per_seed_rows": per_rows,
        "summary": summary,
        "historical_comparison": hist_cmp,
        "existing_cv_only_3_seeds": {"per_seed": existing_rows, "pref_counts": {lab: int(sum(1 for r in existing_rows if r["pref"] == lab)) for lab in ("N3", "N6", "N9")}},
        "cumulative_33_descriptive": cum,
        "nested_0_of_9_preserved_separately": True,
    }


# ---------------------------------------------------------------------------
# P6-C matched random/pretrained endpoint comparisons
# ---------------------------------------------------------------------------
def analyze_p6c_matched(p6: Mapping[str, Any], fold: np.ndarray) -> dict[str, Any]:
    boot_idx, signs = BOOT[12], SIGNS[12]
    rows_out: list[dict[str, Any]] = []
    macro_out: list[dict[str, Any]] = []
    arches = ["F1", "F2"]
    seeds = [11, 23, 47, 89, 137]
    for arch in arches:
        pre_variant = f"{arch}_ordered"
        for arm in ("A", "C"):
            for budget in (720, 1440):
                def cond_key(group: str, variant: str, n: int):
                    return ("P6C", group, variant, arm, "", int(budget), int(n))
                def cond_vals(group: str, variant: str) -> dict[int, np.ndarray]:
                    return values_for_arm(p6, "P6C", group, variant, arm, "", budget, (3, 9))
                pre_vals = cond_vals("pretrained_reused", pre_variant)
                pre_row3 = p6["row_by_key"][cond_key("pretrained_reused", pre_variant, 3)]
                pre_row9 = p6["row_by_key"][cond_key("pretrained_reused", pre_variant, 9)]
                pre_useful = (pre_row3["useful"] == "True" and pre_row9["useful"] == "True")
                pre_means = {3: float(pre_vals[3].mean()), 9: float(pre_vals[9].mean())}
                pre_pref = pref_label(pre_means, (3, 9)); pre_margin = pref_margin(pre_means, (3, 9))
                G_pre = pre_vals[3] - pre_vals[9]
                bp_pre = boot_pref_info(pre_vals, (3, 9), boot_idx)

                rand_G_list = []
                rand_vals_stack_3 = []
                rand_vals_stack_9 = []
                seed_useful_counts = {"N3": 0, "N9": 0, "both": 0}
                for seed in seeds:
                    rv = f"{arch}_random_seed{seed}"
                    rvals = cond_vals("random", rv)
                    rrow3 = p6["row_by_key"][cond_key("random", rv, 3)]
                    rrow9 = p6["row_by_key"][cond_key("random", rv, 9)]
                    r_useful3 = rrow3["useful"] == "True"; r_useful9 = rrow9["useful"] == "True"
                    seed_useful_counts["N3"] += int(r_useful3); seed_useful_counts["N9"] += int(r_useful9)
                    seed_useful_counts["both"] += int(r_useful3 and r_useful9)
                    r_means = {3: float(rvals[3].mean()), 9: float(rvals[9].mean())}
                    r_pref = pref_label(r_means, (3, 9)); r_margin = pref_margin(r_means, (3, 9))
                    D3 = rvals[3] - pre_vals[3]
                    D9 = rvals[9] - pre_vals[9]
                    G_rand = rvals[3] - rvals[9]
                    J = G_pre - G_rand
                    rand_G_list.append(G_rand)
                    rand_vals_stack_3.append(rvals[3]); rand_vals_stack_9.append(rvals[9])
                    stD3 = paired_stats_full(D3, boot_idx, signs)
                    stD9 = paired_stats_full(D9, boot_idx, signs)
                    stGpre = paired_stats_full(G_pre, boot_idx, signs)
                    stGrand = paired_stats_full(G_rand, boot_idx, signs)
                    stJ = paired_stats_full(J, boot_idx, signs)
                    bp_rand = boot_pref_info(rvals, (3, 9), boot_idx)
                    pi_pre = int((3, 9).index(pre_pref)); pi_rand = int((3, 9).index(r_pref))
                    obs_pair = float(np.mean((bp_pre["idx"] == pi_pre) & (bp_rand["idx"] == pi_rand)))
                    rev_pair = float(np.mean((bp_pre["idx"] == pi_rand) & (bp_rand["idx"] == pi_pre)))
                    dis = float(np.mean(bp_pre["idx"] != bp_rand["idx"]))
                    # LOO/LOFO J
                    looJ, lofoJ = [], []
                    for i in range(12):
                        idx = np.delete(np.arange(12), i)
                        looJ.append(float((G_pre[idx] - G_rand[idx]).mean()))
                    folds = sorted(set(int(x) for x in fold))
                    for f in folds:
                        idx = np.where(fold != f)[0]
                        lofoJ.append(float((G_pre[idx] - G_rand[idx]).mean()))
                    cid = f"P6C|{arch}|{arm}|B{budget}|seed{seed}"
                    row = {
                        "comparison_id": cid,
                        "architecture": arch,
                        "pretrained_variant": pre_variant,
                        "random_seed": int(seed),
                        "random_variant": rv,
                        "arm": arm, "budget": int(budget),
                        "available_N": "3|9",
                        "scope": "two_endpoint_N3_N9_N6_unavailable",
                        "pretrained_all_useful": bool_str(pre_useful),
                        "random_condition_N3_useful": bool_str(r_useful3),
                        "random_condition_N9_useful": bool_str(r_useful9),
                        "random_all_useful": bool_str(r_useful3 and r_useful9),
                        "pref_pretrained": int(pre_pref), "pref_random": int(r_pref),
                        "preference_margin_pretrained": float(pre_margin), "preference_margin_random": float(r_margin),
                        "NMSE_pretrained_N3": pre_means[3], "NMSE_pretrained_N9": pre_means[9],
                        "NMSE_random_N3": r_means[3], "NMSE_random_N9": r_means[9],
                        "D3_rand_minus_pre_mean": stD3["mean"], "D3_ci95_t_low": stD3["ci95_t_low"], "D3_ci95_t_high": stD3["ci95_t_high"],
                        "D3_p_t": stD3["p_t"], "D3_p_signflip": stD3["p_signflip"],
                        "D3_boot_ci_low": stD3["boot_ci_low"], "D3_boot_ci_high": stD3["boot_ci_high"],
                        "D9_rand_minus_pre_mean": stD9["mean"], "D9_ci95_t_low": stD9["ci95_t_low"], "D9_ci95_t_high": stD9["ci95_t_high"],
                        "D9_p_t": stD9["p_t"], "D9_p_signflip": stD9["p_signflip"],
                        "D9_boot_ci_low": stD9["boot_ci_low"], "D9_boot_ci_high": stD9["boot_ci_high"],
                        "G39_pretrained_mean": stGpre["mean"], "G39_pretrained_ci95_t_low": stGpre["ci95_t_low"],
                        "G39_pretrained_ci95_t_high": stGpre["ci95_t_high"], "G39_pretrained_p_signflip": stGpre["p_signflip"],
                        "G39_random_mean": stGrand["mean"], "G39_random_ci95_t_low": stGrand["ci95_t_low"],
                        "G39_random_ci95_t_high": stGrand["ci95_t_high"], "G39_random_p_signflip": stGrand["p_signflip"],
                        "J_seed_mean": stJ["mean"], "J_seed_ci95_t_low": stJ["ci95_t_low"], "J_seed_ci95_t_high": stJ["ci95_t_high"],
                        "J_seed_p_t": stJ["p_t"], "J_seed_p_signflip": stJ["p_signflip"],
                        "J_seed_boot_ci_low": stJ["boot_ci_low"], "J_seed_boot_ci_high": stJ["boot_ci_high"],
                        "J_seed_boot_support_pos": stJ["boot_support_pos"], "J_seed_boot_support_neg": stJ["boot_support_neg"],
                        "boot_pref_rate_pretrained_N3": bp_pre["rates"][3], "boot_pref_rate_pretrained_N9": bp_pre["rates"][9],
                        "boot_pref_rate_random_N3": bp_rand["rates"][3], "boot_pref_rate_random_N9": bp_rand["rates"][9],
                        "boot_disagreement_rate": dis, "boot_observed_pref_pair_rate": obs_pair, "boot_reverse_pref_pair_rate": rev_pair,
                        "loo_J_min": float(min(looJ)), "loo_J_max": float(max(looJ)),
                        "loo_J_sign_reversal_count": sign_reversal_count(stJ["mean"], looJ),
                        "lofo_J_min": float(min(lofoJ)), "lofo_J_max": float(max(lofoJ)),
                        "lofo_J_sign_reversal_count": sign_reversal_count(stJ["mean"], lofoJ),
                    }
                    rows_out.append(row)
                # macro seed-averaged random within participant
                G_randbar = np.mean(np.vstack(rand_G_list), axis=0)
                NMSE_randbar3 = np.mean(np.vstack(rand_vals_stack_3), axis=0)
                NMSE_randbar9 = np.mean(np.vstack(rand_vals_stack_9), axis=0)
                J_macro = G_pre - G_randbar
                st_pre = paired_stats_full(G_pre, boot_idx, signs)
                st_rbar = paired_stats_full(G_randbar, boot_idx, signs)
                st_jm = paired_stats_full(J_macro, boot_idx, signs)
                rmeans_randbar = {3: float(NMSE_randbar3.mean()), 9: float(NMSE_randbar9.mean())}
                randbar_pref = pref_label(rmeans_randbar, (3, 9))
                randbar_margin = pref_margin(rmeans_randbar, (3, 9))
                bp_rbar = boot_pref_info({3: NMSE_randbar3, 9: NMSE_randbar9}, (3, 9), boot_idx)
                pi_pre = int((3, 9).index(pre_pref)); pi_rb = int((3, 9).index(randbar_pref))
                obs_pair_m = float(np.mean((bp_pre["idx"] == pi_pre) & (bp_rbar["idx"] == pi_rb)))
                rev_pair_m = float(np.mean((bp_pre["idx"] == pi_rb) & (bp_rbar["idx"] == pi_pre)))
                dis_m = float(np.mean(bp_pre["idx"] != bp_rbar["idx"]))
                seed_means = np.array([float(g.mean()) for g in rand_G_list])
                loso_J_means = []
                for si in range(len(rand_G_list)):
                    other = [rand_G_list[k] for k in range(len(rand_G_list)) if k != si]
                    g_rb_loo = np.mean(np.vstack(other), axis=0)
                    loso_J_means.append(float((G_pre - g_rb_loo).mean()))
                looJ, lofoJ = [], []
                for i in range(12):
                    idx = np.delete(np.arange(12), i)
                    looJ.append(float(J_macro[idx].mean()))
                for f in sorted(set(int(x) for x in fold)):
                    idx = np.where(fold != f)[0]
                    lofoJ.append(float(J_macro[idx].mean()))
                macro_out.append({
                    "macro_id": f"P6C|{arch}|{arm}|B{budget}",
                    "architecture": arch, "arm": arm, "budget": int(budget),
                    "n_random_seeds": 5,
                    "scope": "two_endpoint_N3_N9_N6_unavailable",
                    "pretrained_variant": pre_variant,
                    "pretrained_all_useful": bool_str(pre_useful),
                    "random_seed_all_useful_count": int(seed_useful_counts["both"]),
                    "random_seed_useful_N3_count": int(seed_useful_counts["N3"]),
                    "random_seed_useful_N9_count": int(seed_useful_counts["N9"]),
                    "G39_pretrained_mean": st_pre["mean"], "G39_pretrained_ci95_t_low": st_pre["ci95_t_low"],
                    "G39_pretrained_ci95_t_high": st_pre["ci95_t_high"], "G39_pretrained_p_signflip": st_pre["p_signflip"],
                    "G39_randombar_mean": st_rbar["mean"], "G39_randombar_ci95_t_low": st_rbar["ci95_t_low"],
                    "G39_randombar_ci95_t_high": st_rbar["ci95_t_high"], "G39_randombar_p_signflip": st_rbar["p_signflip"],
                    "J_macro_mean": st_jm["mean"], "J_macro_ci95_t_low": st_jm["ci95_t_low"], "J_macro_ci95_t_high": st_jm["ci95_t_high"],
                    "J_macro_p_t": st_jm["p_t"], "J_macro_p_signflip": st_jm["p_signflip"],
                    "J_macro_boot_ci_low": st_jm["boot_ci_low"], "J_macro_boot_ci_high": st_jm["boot_ci_high"],
                    "J_macro_boot_support_pos": st_jm["boot_support_pos"], "J_macro_boot_support_neg": st_jm["boot_support_neg"],
                    "pref_pretrained": int(pre_pref), "pref_randombar": int(randbar_pref),
                    "preference_margin_pretrained": float(pre_margin), "preference_margin_randombar": float(randbar_margin),
                    "boot_pref_rate_pretrained_N3": bp_pre["rates"][3], "boot_pref_rate_pretrained_N9": bp_pre["rates"][9],
                    "boot_pref_rate_randombar_N3": bp_rbar["rates"][3], "boot_pref_rate_randombar_N9": bp_rbar["rates"][9],
                    "boot_disagreement_rate": dis_m, "boot_observed_pref_pair_rate": obs_pair_m, "boot_reverse_pref_pair_rate": rev_pair_m,
                    "random_seed_G39_mean_min": float(seed_means.min()), "random_seed_G39_mean_max": float(seed_means.max()),
                    "random_seed_G39_mean_sd_sample": float(seed_means.std(ddof=1)),
                    "leave_one_seed_out_J_macro_mean_min": float(min(loso_J_means)),
                    "leave_one_seed_out_J_macro_mean_max": float(max(loso_J_means)),
                    "leave_one_seed_out_J_sign_reversal_count": sign_reversal_count(st_jm["mean"], loso_J_means),
                    "loo_J_min": float(min(looJ)), "loo_J_max": float(max(looJ)),
                    "loo_J_sign_reversal_count": sign_reversal_count(st_jm["mean"], looJ),
                    "lofo_J_min": float(min(lofoJ)), "lofo_J_max": float(max(lofoJ)),
                    "lofo_J_sign_reversal_count": sign_reversal_count(st_jm["mean"], lofoJ),
                })
    return {"endpoint_rows": rows_out, "macro_rows": macro_out}


# ---------------------------------------------------------------------------
# eligibility / contract audit
# ---------------------------------------------------------------------------
def analyze_audit(p6: Mapping[str, Any], fold: np.ndarray, pre: Mapping[str, Any], rb: Mapping[str, Any]) -> dict[str, Any]:
    rows = p6["rows"]; prefs = p6["prefs"]; revs = p6["revs"]; r20b_res = p6["r20b_res"]
    checks: dict[str, Any] = {}

    # public/private row reconciliation + gate consistency
    gate_ok = True
    for r in rows:
        expected = (r["beats_zero_ci"] == "True" and r["beats_tm_ci"] == "True" and r["r_pos"] == "True" and r["r2_pos"] == "True")
        if (r["useful"] == "True") != expected:
            gate_ok = False
    checks["gate_four_criterion_consistency_all_556_rows"] = bool(gate_ok)

    # counts
    def cnt(key: str) -> dict[str, int]:
        d: dict[str, int] = {}
        for r in rows:
            k = r[key]
            d[k] = d.get(k, 0) + 1
        return dict(sorted(d.items()))

    def ucnt(key: str) -> dict[str, int]:
        d: dict[str, int] = {}
        for r in rows:
            if r["useful"] == "True":
                k = r[key]
                d[k] = d.get(k, 0) + 1
        return dict(sorted(d.items()))

    derived = {
        "total_rows": len(rows),
        "unique_nonduplicate_conditions": sum(1 for r in rows if r["duplicate_of_p6b1"] != "True"),
        "n_useful": sum(1 for r in rows if r["useful"] == "True"),
        "n_useful_unique": sum(1 for r in rows if r["useful"] == "True" and r["duplicate_of_p6b1"] != "True"),
        "by_source": cnt("source"), "by_stratum": cnt("stratum"), "by_budget": cnt("budget"), "by_N": cnt("n_participants"),
        "useful_by_source": ucnt("source"), "useful_by_stratum": ucnt("stratum"), "useful_by_budget": ucnt("budget"), "useful_by_N": ucnt("n_participants"),
    }
    r20b_counts = r20b_res["condition_counts"]
    gate_overall = r20b_res["gate_overall"]
    checks["r20b_source_counts_match"] = derived["by_source"] == r20b_counts["by_source"]
    checks["r20b_stratum_counts_match"] = derived["by_stratum"] == r20b_counts["by_stratum"]
    checks["r20b_total_and_unique_match"] = (derived["total_rows"] == r20b_counts["total_rows"] == 556 and derived["unique_nonduplicate_conditions"] == r20b_counts["unique_nonduplicate_conditions"] == 540)
    checks["r20b_useful_overall_match"] = (derived["n_useful"] == gate_overall["n_useful"] == 241 and derived["n_useful_unique"] == 228)
    checks["r20b_useful_strata_match"] = all(derived["useful_by_stratum"].get(k, 0) == v["n_useful"] for k, v in r20b_res["gate_by_stratum"].items())
    checks["r20b_useful_budget_match"] = all(derived["useful_by_budget"].get(k, 0) == v["n_useful"] for k, v in r20b_res["gate_by_budget"].items())
    checks["r20b_useful_N_match"] = all(derived["useful_by_N"].get(k, 0) == v["n_useful"] for k, v in r20b_res["gate_by_N"].items())

    # predeclarations/access/shared bindings
    pc = load_json(P6C_PRIV / "p6c_predeclaration.json")
    pd = load_json(P6D_PRIV / "p6da_predeclaration.json")
    p_b1 = {str(x["alias"]) for x in pre["participant_aliases"]}
    p_c = {str(x["alias"]) for x in pc["participant_aliases"]}
    p_d = {str(x["alias"]) for x in pd["participant_aliases"]}
    t_b1 = set(pre["target_scan_ids"]); t_c = set(pc["target_scan_ids"]); t_d = set(pd["target_scan_ids"])
    same_participants = (len(p_b1) == len(p_c) == len(p_d) == 12 and p_b1 == p_c == p_d)
    same_targets = (len(t_b1) == len(t_c) == len(t_d) == 15 and t_b1 == t_c == t_d)
    same_train_manifest = pre["training_manifest"]["sha256"] == pc["training_manifest"]["sha256"] == pd["training_manifest"]["sha256"]
    same_split = pre["immutable_split"]["sha256"] == pc["immutable_split"]["sha256"] == pd["immutable_split"]["sha256"]
    same_manifest = pre["allocation_manifest_sha256"] == pc["allocation_manifest_sha256"] == pd["allocation_manifest_sha256"]
    role_flags = all(
        pp.get("role") == "training-only" and pp.get("access_flags", {}).get("development") is False and pp.get("access_flags", {}).get("locked_test") is False
        for pp in (pre, pc, pd)
    )
    checks.update({
        "same_participants_12_p6b1_p6c_p6d": bool(same_participants),
        "same_target_scan_scope_15_p6b1_p6c_p6d": bool(same_targets),
        "same_training_manifest_binding": bool(same_train_manifest),
        "same_immutable_split_binding": bool(same_split),
        "same_allocation_manifest_binding": bool(same_manifest),
        "p6b1_p6c_p6d_training_only_closed_dev_locked_test": bool(role_flags),
        "p6c_config_matches_predecl_binding": sha256_file(P6C_CFG) == pc.get("p6c_frozen_config_sha256"),
        "p6d_config_matches_predecl_binding": sha256_file(P6D_CFG) == pd.get("p6da_frozen_config_sha256"),
    })
    # folds and overlap
    held_sets = [set(np.where(fold == f)[0].tolist()) for f in range(4)]
    fit_sets = [set(range(12)) - h for h in held_sets]
    fold_ok = (all(len(h) == 3 for h in held_sets) and len(set().union(*held_sets)) == 12 and sum(len(h) for h in held_sets) == 12)
    pair_train_overlap = [len(fit_sets[i] & fit_sets[j]) for i in range(4) for j in range(i + 1, 4)]
    pair_held_overlap = [len(held_sets[i] & held_sets[j]) for i in range(4) for j in range(i + 1, 4)]
    checks["four_participant_disjoint_outer_folds_9fit_3held_each_held_once"] = bool(fold_ok and all(x == 6 for x in pair_train_overlap) and all(x == 0 for x in pair_held_overlap))
    checks["training_fold_pairwise_overlap_is_6_of_9"] = bool(pair_train_overlap == [6] * 6)

    # R20B fold/parity/comparability public booleans
    fs = r20b_res["fold_structure_verified"]
    par = r20b_res["prediction_artifact_parity"]
    checks["r20b_common_reference_variance_matched_p6c_p6d"] = bool(fs.get("common_reference_variance_matched_p6b1") is True)
    checks["r20b_fold_structure_verified_public_flags"] = bool(
        fs.get("participants") == 12 and fs.get("training_scans") == 15 and fs.get("outer_folds") == 4 and
        fs.get("fit_participants_per_fold") == 9 and fs.get("held_participants_per_fold") == 3 and
        fs.get("each_participant_held_once") is True and fs.get("role_scope_training_only") is True and
        fs.get("held_scan_aliases_verified_against_folds") is True and
        fs.get("development_access") is False and fs.get("locked_test_access") is False
    )
    checks["r20b_prediction_array_parity_all_sources"] = bool(all(par[s]["pass_atol1e-8_rtol1e-8"] is True for s in ("P6B1", "P6C", "P6D")))
    parity_max = {s: float(par[s]["max_abs_diff"]) for s in ("P6B1", "P6C", "P6D")}

    # duplicate equality
    dup_rows = [r for r in rows if r["duplicate_of_p6b1"] == "True"]
    dup_max = {"nmse": 0.0, "r": 0.0, "r2": 0.0, "public_metric_max": 0.0}
    dup_count = 0
    for r in dup_rows:
        rk = ("P6C", r["group"], r["variant"], r["arm"], r["pca_rank"], int(r["budget"]), int(r["n_participants"]))
        bk = ("P6B1", "primary", r["variant"], r["arm"], "", int(r["budget"]), int(r["n_participants"]))
        if rk not in p6["arr_index"] or bk not in p6["arr_index"]:
            raise RuntimeError(f"duplicate mapping missing {rk}")
        ci = p6["arr_index"][rk][1]; bi = p6["arr_index"][bk][1]
        for mname, mi in (("nmse", 0), ("r", 1), ("r2", 2)):
            c_arr = p6["arrays"]["P6C"][mi][ci]; b_arr = p6["arrays"]["P6B1"][mi][bi]
            dup_max[mname] = max(dup_max[mname], float(np.max(np.abs(c_arr - b_arr))))
        br = p6["row_by_key"][bk]
        for field in ("nmse_mean", "pearson_r_mean", "r2_eval_mean", "gain_zero_mean", "gain_tm_mean"):
            dup_max["public_metric_max"] = max(dup_max["public_metric_max"], abs(float(r[field]) - float(br[field])))
        dup_count += 1
    checks["p6c_pretrained_reused_16_exact_duplicates_p6b1_primary"] = bool(dup_count == 16 and max(dup_max.values()) <= 1e-12)
    checks["unique_nonduplicate_condition_count_540"] = derived["unique_nonduplicate_conditions"] == 540
    checks["duplicate_rows_excluded_from_unique_useful_count"] = (derived["n_useful_unique"] == derived["n_useful"] - sum(1 for r in dup_rows if r["useful"] == "True") == 228)

    # PCA eligibility
    pca_rows = [r for r in rows if r["source"] == "P6B1" and r["group"] == "pca"]
    pca_variants = sorted(set(r["variant"] for r in pca_rows))
    pca_ranks = sorted(set(int(r["pca_rank"]) for r in pca_rows))
    pca_arms = sorted(set(r["arm"] for r in pca_rows))
    pca_prefs = [p for p in prefs if p["source"] == "P6B1" and p["group"] == "pca"]
    pca_allu = [p for p in pca_prefs if p["all_alloc_useful"] == "True"]
    pca_base = {}
    for p in pca_prefs:
        k = (p["variant"], p["pca_rank"], p["budget"])
        pca_base.setdefault(k, set()).add(p["arm"])
    pca_pair_count = sum(len(arms) * (len(arms) - 1) // 2 for arms in pca_base.values())
    pca = {
        "condition_rows": len(pca_rows),
        "trajectories": len(pca_prefs),
        "variants": pca_variants,
        "ranks": pca_ranks,
        "arms": pca_arms,
        "useful_condition_rows": sum(1 for r in pca_rows if r["useful"] == "True"),
        "all_alloc_useful_trajectories": len(pca_allu),
        "all_alloc_useful_condition_rows": int(len(pca_allu) * 3),
        "eligible_pair_count": int(pca_pair_count),
        "sensitivity_only_no_pairs": bool(len(pca_rows) == 108 and len(pca_prefs) == 36 and pca_ranks == [64, 128] and pca_arms == ["A"] and len(pca_allu) == 4 and pca_pair_count == 0),
    }
    checks["pca_eligibility_counts_and_single_arm_no_pairs"] = pca["sensitivity_only_no_pairs"]

    # matched strata
    p6c_rows = [r for r in rows if r["source"] == "P6C"]
    rand_variants = sorted(set(r["variant"] for r in p6c_rows if r["group"] == "random"))
    reused_variants = sorted(set(r["variant"] for r in p6c_rows if r["group"] == "pretrained_reused"))
    p6c_budgets = sorted(set(int(r["budget"]) for r in p6c_rows))
    p6c_N = sorted(set(int(r["n_participants"]) for r in p6c_rows))
    f1_seeds = sorted(int(v.split("seed")[-1]) for v in rand_variants if v.startswith("F1_random_seed"))
    f2_seeds = sorted(int(v.split("seed")[-1]) for v in rand_variants if v.startswith("F2_random_seed"))
    matched = {
        "random_encoders": len(rand_variants), "random_variants": rand_variants,
        "pretrained_reused_variants": reused_variants,
        "F1_random_seeds": f1_seeds, "F2_random_seeds": f2_seeds,
        "budgets": p6c_budgets, "endpoints": p6c_N,
        "seed_matched_comparison_count": 40, "macro_block_count": 8,
        "arm_pair_trajectory_count": 24, "all_alloc_useful_pair_count": 19,
        "useful_strict_reversal_pair_count": 5,
        "no_N6_no_B360": bool(p6c_N == [3, 9] and p6c_budgets == [720, 1440]),
        "complete_5_seeds_per_arch": bool(f1_seeds == [11, 23, 47, 89, 137] and f2_seeds == [11, 23, 47, 89, 137]),
        "matched_random_pretrained_complete": bool(len(rand_variants) == 10 and reused_variants == ["F1_ordered", "F2_ordered"]),
    }
    checks["p6c_matched_strata_and_two_endpoint_scope"] = bool(matched["no_N6_no_B360"] and matched["complete_5_seeds_per_arch"] and matched["matched_random_pretrained_complete"])
    # derived P6C pair counts from public prefs/revs
    pair_base = {}
    for p in prefs:
        if p["source"] == "P6C" and p["all_alloc_useful"] == "True":
            pair_base.setdefault((p["group"], p["variant"], p["pca_rank"], p["budget"]), set()).add(p["arm"])
    p6c_pair_count = sum(len(a) * (len(a) - 1) // 2 for a in pair_base.values())
    five_expected = {
        "random|F1_random_seed11|720", "random|F2_random_seed11|720",
        "random|F2_random_seed47|720", "random|F2_random_seed89|720", "random|F2_random_seed137|720",
    }
    five_actual = {f"{r['group']}|{r['variant']}|{r['budget']}" for r in revs if r["source"] == "P6C" and r["useful_strict_reversal"] == "True"}
    checks["p6c_pair_counts_19_all_useful_5_useful_reversals"] = bool(p6c_pair_count == 19 and five_actual == five_expected and len(five_actual) == 5)

    # config / contract audit
    cfg_b0 = load_json(P6B0_CFG); cfg_b1 = load_json(P6B1_FULL_CFG); cfg_c = load_json(P6C_CFG); cfg_d = load_json(P6D_CFG)
    supp = cfg_b0["support_and_preprocessing_contract"]
    readout = cfg_b0["readout_protocol"]
    metrics = cfg_b0["metrics_and_endpoints"]
    harm_txt = P6A1_HARM.read_text(encoding="utf-8")
    scope_b1 = cfg_b1.get("full_matrix_scope", {})
    b1_full = load_json(P6B1_FULL_CFG)
    c_scope = cfg_c.get("full_matrix_scope", {})
    c_rand = cfg_c.get("random_encoder_contract", {})
    d_task = cfg_d.get("task1_definitions", {})
    d_am1 = cfg_d.get("amendment_A1_transductive", {})
    d_am2 = cfg_d.get("amendment_A2_UBM_alternative", {})
    contract = {
        "common_support_fs_hz": int(supp["historical_support_contract"]["fs_hz"]),
        "common_support_frames_501": bool("1..501" in metrics["primary_metric"] and "full501" in metrics["primary_metric"]),
        "common_support_window": supp["historical_support_contract"]["window_semantics"],
        "participants_12_training_scans_15_outer_folds_4": bool(fs.get("participants") == 12 and fs.get("training_scans") == 15 and fs.get("outer_folds") == 4),
        "same_common_reference_variance_all_reps_budgets_N_arms": bool("same Var_{fold,r} denominator" in metrics["common_reference_rule"] and "nine outer-fit participants" in metrics["primary_metric"]),
        "target_common_reference_evaluator_only_not_fit_or_select": bool("never enters fitting" in metrics["common_reference_rule"]),
        "feature_standardization_train_only_ddof0_zero_var_scale1_float64_readout": bool("StandardScaler-equivalent train-only" in readout["primitive"] and "ddof=0" in readout["primitive"] and "float64" in readout["primitive"]),
        "target_no_evaluation_target_normalization": bool("no target normalization fitted on evaluation data" in readout["primitive"]),
        "readout_arm_A_extended_13_point_grid": bool(len(readout["alpha_grid_extended_normalized"]) == 13 and "A_primary_extended_grid" in readout["arms"]),
        "readout_arm_H_historical_11_point_reuses_A_inner_curves": bool(len(readout["alpha_grid_historical_sensitivity_normalized"]) == 11 and "first11" in readout["arms"]["H_historical_grid_sensitivity"]["selection"]),
        "readout_arm_C_fixed_df_rho_0.01_bisection": bool(float(readout["arms"]["C_fixed_effective_df"]["rho"]) == 0.01 and "bisection" in readout["arms"]["C_fixed_effective_df"]["mapping"]),
        "p6b1_primary_F1_F2_19ch_shared_release_derived_centered_contract": bool("F1 CBraMod" in harm_txt and "F2 LaBraM" in harm_txt and "same release-derived 19ch 200-Hz centered" in harm_txt),
        "historical_26ch_bridge_separate_not_pooled_primary": bool(len(supp["historical_26ch_order"]) == 26 and len(supp["primary_19ch_order"]) == 19 and "never pooled" in metrics["estimand_definitions"]["pooling_and_bridge"] and "bridge" in metrics["estimand_definitions"]["pooling_and_bridge"]),
        "p6c_pretrained_reuse_no_refit_and_random_control_contract": bool(c_scope["pretrained_reuse"]["refit_pretrained"] is False and c_scope["pretrained_reuse"]["enabled"] is True and len(c_scope["encoders"]) == 10 and len(cfg_c["random_encoder_contract"]["seeds"]) == 5),
        "p6c_random_pretrained_matched_contract_flags": bool(
            c_rand.get("all_seeds_reported_no_selection") is True and
            c_rand.get("architecture_parameter_shape_parity") is True and
            c_rand.get("fully_random_downstream") is True and
            c_rand.get("seeds_are_repeated_initialization_controls_not_participants") is True and
            c_rand.get("no_partial_checkpoint_loading_or_tokenizer_leakage") is True and
            c_scope["pretrained_reuse"]["refit_pretrained"] is False
        ),
        "p6d_transductive_and_ubm_non_deployable_sensitivity_only": bool(
            "non-primary non-deployable" in d_am2["apply"]["access_label"] and "transductive" in d_am1["mode"].lower()
        ),
        "all_conditions_same_four_criterion_gate": bool(
            gate_ok and "lower 95% paired-t" in r20b_res["baseline_definitions"]["gate"] and
            "training-mean" in r20b_res["baseline_definitions"]["gate"] and
            "Pearson" in r20b_res["baseline_definitions"]["gate"] and
            ("R2" in r20b_res["baseline_definitions"]["gate"] or "R²" in r20b_res["baseline_definitions"]["gate"])
        ),
        "p6c_only_N3_N9_two_endpoint_scope": bool(p6c_N == [3, 9]),
        "p6d_rows_non_deployable_and_arm_A_only": bool(all(r["deployable_status"].startswith("non_deployable") for r in rows if r["source"] == "P6D") and all(r["arm"] == "A" for r in rows if r["source"] == "P6D")),
        "p6b1_arm_H_nested_in_A_inner_curves_11_of_13": bool(len(readout["alpha_grid_extended_normalized"]) == 13 and len(readout["alpha_grid_historical_sensitivity_normalized"]) == 11 and "reuse Arm A inner score arrays" in readout["arms"]["H_historical_grid_sensitivity"]["selection"]),
        "fold_overlap_pairwise_training_6_of_9": bool(pair_train_overlap == [6] * 6),
        "p6c_16_duplicate_groups_excluded_unique": bool(dup_count == 16 and derived["unique_nonduplicate_conditions"] == 540),
    }
    checks["contract_audit_all_pass"] = bool(all(v is True for k, v in contract.items() if isinstance(v, bool)))

    # denominator reconciliation object
    denominators = {
        "p6_condition_counts": derived,
        "r20b_reconciled": all(v is True for k, v in checks.items() if k.startswith("r20b_")),
        "pca_eligibility": pca,
        "duplicates": {
            "duplicate_condition_rows": dup_count,
            "duplicate_trajectories": 8,
            "duplicate_useful_condition_rows": int(sum(1 for r in dup_rows if r["useful"] == "True")),
            "unique_condition_rows": derived["unique_nonduplicate_conditions"],
            "unique_useful_condition_rows": derived["n_useful_unique"],
            "max_abs_private_array_difference": dup_max,
        },
        "matched_strata": matched,
        "preferences_trajectory_counts": {
            "total": len(prefs),
            "by_source": {s: int(sum(1 for p in prefs if p["source"] == s)) for s in ("P6B1", "P6C", "P6D")},
            "all_alloc_useful_total": int(sum(1 for p in prefs if p["all_alloc_useful"] == "True")),
            "all_alloc_useful_by_source": {s: int(sum(1 for p in prefs if p["source"] == s and p["all_alloc_useful"] == "True")) for s in ("P6B1", "P6C", "P6D")},
            "all_alloc_useful_by_group": cnt_pref_allu(prefs),
        },
        "reversal_counts": {
            "total_pairs": len(revs),
            "strict_reversals": int(sum(1 for r in revs if r["strict_reversal"] == "True")),
            "useful_strict_reversals": int(sum(1 for r in revs if r["useful_strict_reversal"] == "True")),
        },
    }

    multiplicity = {
        "retrospective_outcome_informed": True,
        "eligibility_gate_selected_on_same_data": True,
        "p6b1_eligible_pair_family_n": 8,
        "p6b1_eligible_base_groups_n": 4,
        "p6b1_focus_A_vs_C_B1440_n": 4,
        "p6b1_two_extra_H_pairs_nested_in_A": True,
        "p6b1_overlapping_training_folds_pairwise_intersection": "6/9",
        "p6c_seed_matched_comparisons_n": 40,
        "p6c_macro_blocks_n": 8,
        "p6c_random_seeds_repeated_initialization_not_participants": True,
        "p6c_duplicates_16_rows_8_trajectories_excluded_unique": True,
        "p6c_19_all_useful_pairs_5_useful_reversals_outcome_selected": True,
        "p6c_two_endpoint_no_N6_no_B360": True,
        "p6d_non_deployable_excluded": True,
        "pca_sensitivity_only_single_arm_no_pairs": True,
        "ds007216_30_seeds_share_participants_allocations_N3_invariant": True,
        "ds007216_existing_3_separate": True,
        "ds007216_nested_0_of_9_preserved_separately": True,
        "confirmatory_or_fwer_claim": False,
        "no_selective_promotion": True,
        "no_temporal_decoder_or_external_validation": True,
    }

    return {
        "checks": checks,
        "denominators": denominators,
        "contract_audit": contract,
        "multiplicity_selection_dependence": multiplicity,
        "fold_overlap": {
            "held_sizes": [len(h) for h in held_sets],
            "fit_sizes": [len(f) for f in fit_sets],
            "pairwise_held_overlap": pair_held_overlap,
            "pairwise_fit_overlap": pair_train_overlap,
        },
        "r20b_parity_max_abs_diff": parity_max,
    }


def cnt_pref_allu(prefs: list[dict]) -> dict[str, int]:
    d: dict[str, int] = {}
    for p in prefs:
        if p["source"] == "P6B1" and p["all_alloc_useful"] == "True":
            k = f"P6B1_{p['group']}"
            d[k] = d.get(k, 0) + 1
    return dict(sorted(d.items()))


# ---------------------------------------------------------------------------
# claim matrix / manuscript tables
# ---------------------------------------------------------------------------
def fmt_pct(x: float) -> str:
    return f"{100.0 * float(x):.3f}%"


def build_claim_matrix(p6b1_pairs: list[dict], p6c_pairs: list[dict], p6c_macro: list[dict], cv: dict, audit: dict) -> list[dict]:
    p1 = p6b1_pairs
    focus = [r for r in p1 if str(r["focus_A_vs_C_B1440"]) == "True"]
    ah = [r for r in p1 if {r["arm_x"], r["arm_y"]} == {"A", "H"}]
    five = [r for r in p6c_pairs if str(r.get("in_five_useful_b720_reversals", "")) == "True"]
    cv_sum = cv["summary"]
    cv_hist = cv["historical_comparison"]
    den = audit["denominators"]

    def pair_summary_text(rows: list[dict]) -> str:
        if not rows:
            return "no rows"
        means = [float(r["Delta39_mean"]) for r in rows]
        ci_pos = sum(1 for r in rows if float(r["Delta39_ci95_t_low"]) > 0)
        ci_neg = sum(1 for r in rows if float(r["Delta39_ci95_t_high"]) < 0)
        ci_cross = len(rows) - ci_pos - ci_neg
        return f"DeltaG means range {min(means):.6g}..{max(means):.6g}; 95% t-CI positive {ci_pos}/{len(rows)}, negative {ci_neg}/{len(rows)}, crossing zero {ci_cross}/{len(rows)}"

    def max_reg(rows: list[dict]) -> float:
        return max((float(r["max_rel_regret_global"]) for r in rows), default=0.0)

    def rev_stats(rows: list[dict], key: str) -> str:
        return f"{sum(1 for r in rows if int(r[key]) > 0)}/{len(rows)} rows with >0 sign reversals"

    # P6C macro summary
    if p6c_macro:
        jmeans = [float(r["J_macro_mean"]) for r in p6c_macro]
        jci_pos = sum(1 for r in p6c_macro if float(r["J_macro_ci95_t_low"]) > 0)
        jci_neg = sum(1 for r in p6c_macro if float(r["J_macro_ci95_t_high"]) < 0)
        j_text = f"8 macro blocks: J_macro mean range {min(jmeans):.6g}..{max(jmeans):.6g}; 95% t-CI excludes zero positive {jci_pos}/8, negative {jci_neg}/8; seed-level G_random mean ranges are reported per block"
    else:
        j_text = "no macro rows"
    five_dg = [float(r["Delta39_mean"]) for r in five]
    five_text = f"{len(five)} useful B720 random A-C pairs: DeltaG(A-C) range {min(five_dg):.6g}..{max(five_dg):.6g} if present" if five else "no five rows"
    d69_s = cv_sum["seed_level_variability"]["d69_mean"]
    d36_s = cv_sum["seed_level_variability"]["d36_mean"]
    pref_counts = cv_sum["pref_counts"]
    pair69 = cv_sum["pairwise_N6_vs_N9_winner_counts"]
    pair36 = cv_sum["pairwise_N3_vs_N6_winner_counts"]
    cond_pref = cv_sum["conditional_bootstrap_preferences_across_seeds"]
    cv_text = (
        f"new30 full prefs N3/N6/N9={pref_counts['N3']}/{pref_counts['N6']}/{pref_counts['N9']}; "
        f"pairwise N6-vs-N9 winners N6/N9={pair69['N6']}/{pair69['N9']}; N3-vs-N6 winners N3/N6={pair36['N3']}/{pair36['N6']}; "
        f"seed-mean d69={d69_s['mean']:.6g} (SD {d69_s['sd_sample']:.3g}), d36={d36_s['mean']:.6g} (SD {d36_s['sd_sample']:.3g}); "
        f"historical d69={cv_hist['historical_d69']:.6g}, d36={cv_hist['historical_d36']:.6g}, historical boot N9 support={cv_hist['historical_conditional_bootstrap_N9_preference_stability']:.4f}; "
        f"new seed boot N9 pref rate median={cv_hist['new_30_seed_boot_pref_N9_rate_median']:.3f} range {cv_hist['new_30_seed_boot_pref_N9_rate_min']:.3f}..{cv_hist['new_30_seed_boot_pref_N9_rate_max']:.3f}"
    )
    claims = [
        {
            "claim_id": "C01_scope",
            "claim_text": "R20C is a retrospective outcome-informed audit of existing R20B/P6 scored artifacts; no new fitting/scoring, GPU, downloads, dev/locked-test access or manuscript changes; all eligible rows/denominators are reported.",
            "evidence_artifacts": "R20C_PROTOCOL_V1.md; R20C_FROZEN_CONFIG.json; R20C_PROTOCOL_FREEZE_MANIFEST.json; R20C_ELIGIBILITY_AUDIT.json; R20C_RESULTS.json",
            "estimate_or_count": f"556 conditions={den['p6_condition_counts']['by_source']['P6B1']}/{den['p6_condition_counts']['by_source']['P6C']}/{den['p6_condition_counts']['by_source']['P6D']}; useful 241/556; unique 540 (228 useful); P6-B1 eligible pairs {len(p1)}; P6-C matched seed comparisons 40, macro blocks 8, arm pairs 24",
            "denominator_and_scope": "P6-B1 432 + P6-C 96 + P6-D 28 condition rows; P6-B1 8 eligible arm pairs; P6-C two-endpoint only (N3/N9; N6 unavailable); retrospective same-cohort discovery only",
            "status": "DESCRIPTIVE_AUDIT_ONLY",
            "forbidden_overclaim": "No confirmatory/FWER, population, external, causal, pretraining-specific or temporal-model claim",
        },
        {
            "claim_id": "C02_p6b1_family",
            "claim_text": "Full P6-B1 all-allocation-useful readout family comprises 8 arm pairs from 4 base configurations (F1/F2 ordered and F1/F2 bridge26 B1440); H pairs are nested-grid sensitivity, not independent replications; no allocation winner is universal across pairs.",
            "evidence_artifacts": "R20C_P6B1_PAIR_AUDIT.csv; R20C_P6B1_CONTRASTS.csv; R20C_ELIGIBILITY_AUDIT.json",
            "estimate_or_count": f"{len(p1)} pairs; focus A-C = {len(focus)}; A-H/C-H extra = {len(p1) - len(focus)}; pair preferences: " + "; ".join(f"{r['variant']} {r['arm_x']}-{r['arm_y']}: x N{r['pref_x']}/y N{r['pref_y']}" for r in p1),
            "denominator_and_scope": "22 P6-B1 all-allocation-useful trajectories / 144 total trajectories; 8 pairs / 4 base configs; same 12 participants, 4 folds, 12 draws, N3/N6/N9",
            "status": "DESCRIPTIVE_SELECTED_FAMILY",
            "forbidden_overclaim": "Do not pool pairs/strata or call H an independent replication; no confirmatory multiplicity claim",
        },
        {
            "claim_id": "C03_p6b1_focus_AC",
            "claim_text": "Focus ordered/bridge B1440 A-vs-C pairs show preference disagreement (A N9 vs C N6); report paired DeltaG with 95% t-CI, exact sign-flip, paired bootstrap preference/disagreement, regret and LOO/fold sensitivity.",
            "evidence_artifacts": "R20C_P6B1_PAIR_AUDIT.csv; R20C_P6B1_CONTRASTS.csv",
            "estimate_or_count": pair_summary_text(focus) + f"; max global relative regret across focus pairs={fmt_pct(max_reg(focus))}; bootstrap disagreement range {min(float(r['boot_disagreement_rate']) for r in focus):.3f}..{max(float(r['boot_disagreement_rate']) for r in focus):.3f}; LOO Delta39 sign reversals: {sum(int(r['loo_Delta39_sign_reversal_count']) for r in focus)}/{12 * len(focus)} participant-subset rows; LOFO: {sum(int(r['lofo_Delta39_sign_reversal_count']) for r in focus)}/{4 * len(focus)} fold-subset rows",
            "denominator_and_scope": "4 focus A-C pairs (F1/F2 ordered, F1/F2 bridge26, B1440; N3/N6/N9); 12 participants; 4 held folds with overlapping training universes (6/9 pairwise)",
            "status": "DESCRIPTIVE_PREFERENCE_DISAGREEMENT",
            "forbidden_overclaim": "No universal N9/N6 superiority, significance, or population/generalization claim; outcome-selected pairs",
        },
        {
            "claim_id": "C04_p6b1_H_nesting",
            "claim_text": "Arm H (historical 11-point grid) reuses Arm A extended-grid inner curves and is nested/sensitivity-only; A-H contrasts measure grid sensitivity, not independent evidence.",
            "evidence_artifacts": "R20C_P6B1_PAIR_AUDIT.csv; R20C_ELIGIBILITY_AUDIT.json",
            "estimate_or_count": f"A-H pairs={len(ah)}; max abs DeltaG mean across A-H={max((abs(float(r['Delta39_mean'])) for r in ah), default=0.0):.6g}; A-H pair prefs: " + "; ".join(f"{r['variant']}: N{r['pref_x']}/N{r['pref_y']}" for r in ah),
            "denominator_and_scope": "2 A-H pairs (F1/F2 ordered B1440; N3/N6/N9); same participants/folds/targets/alpha curves as A",
            "status": "DESCRIPTIVE_NESTED_SENSITIVITY",
            "forbidden_overclaim": "Do not count A and H as independent arms/replicates or double-count family evidence",
        },
        {
            "claim_id": "C05_p6c_random_pretrained",
            "claim_text": "Matched F1/F2 architecture random-vs-pretrained endpoint comparisons are two-endpoint (N3/N9; N6 unavailable) with 5 repeated random seeds per architecture treated as initialization controls, not participants; report all 40 seed comparisons and 8 seed-averaged macro blocks.",
            "evidence_artifacts": "R20C_P6C_ENDPOINT_COMPARISONS.csv; R20C_P6C_MACRO_COMPARISONS.csv",
            "estimate_or_count": j_text,
            "denominator_and_scope": "2 architectures x 2 arms x 2 budgets x 5 random seeds = 40 seed-matched comparisons; 8 seed-averaged macro blocks; pretrained_reused duplicates P6-B1; two endpoints only",
            "status": "DESCRIPTIVE_DISCOVERY_CONTROL_COMPARISON",
            "forbidden_overclaim": "No n=60 pseudoreplication, pretraining causal/specific advantage, or three-endpoint P6-B1 preference comparison",
        },
        {
            "claim_id": "C06_p6c_five_reversals",
            "claim_text": "Exactly five useful strict reversals occur among P6-C random B720 A-vs-C pairs (F1_random_seed11; F2_random_seed11,47,89,137), all outcome-selected; audit uncertainty, regret, and LOO/fold sensitivity under two-endpoint scope.",
            "evidence_artifacts": "R20C_P6C_PAIR_AUDIT.csv; R20C_P6C_FIVE_USEFUL_REVERSALS.csv; R20C_P6C_PAIR_CONTRASTS.csv",
            "estimate_or_count": five_text + f"; max global relative regret across five={fmt_pct(max_reg(five))}; LOO DeltaG sign reversals={sum(int(r['loo_Delta39_sign_reversal_count']) for r in five)}/{12 * len(five)}; LOFO sign reversals={sum(int(r['lofo_Delta39_sign_reversal_count']) for r in five)}/{4 * len(five)}",
            "denominator_and_scope": "5 of 19 all-allocation-useful P6-C A/C pairs; all random B720; N3/N9 only; 12 participants/4 folds",
            "status": "DESCRIPTIVE_OUTCOME_SELECTED_REVERSALS",
            "forbidden_overclaim": "No reversal prevalence, N6 comparison, confirmatory significance, or pretraining-specific claim from these five",
        },
        {
            "claim_id": "C07_p6c_two_endpoint_duplicates",
            "claim_text": "P6-C two-endpoint scope (N3/N9; N6 unavailable; no B360) and 16 duplicate pretrained-reused condition rows (8 trajectories) copied from P6-B1 are reported separately and excluded from unique counts.",
            "evidence_artifacts": "R20C_ELIGIBILITY_AUDIT.json; R20C_P6C_PAIR_AUDIT.csv",
            "estimate_or_count": f"P6-C conditions=96 (80 random + 16 duplicate); trajectories=48 (40 random + 8 reused); generic useful conditions=90/96; unique P6 conditions=540, unique useful=228; duplicates max abs array diff={den['duplicates']['max_abs_private_array_difference']['nmse']:.3g} (NMSE), {den['duplicates']['max_abs_private_array_difference']['r']:.3g} (r), {den['duplicates']['max_abs_private_array_difference']['r2']:.3g} (R2)",
            "denominator_and_scope": "P6-C only N3/N9, budgets 720/1440; duplicates P6-B1 primary F1/F2 A/C B720/B1440 N3/N9",
            "status": "VERIFIED_DENOMINATOR_LIMITATION",
            "forbidden_overclaim": "Do not present P6-C preferences as three-label N3/N6/N9 results or count duplicates twice",
        },
        {
            "claim_id": "C08_ds007216_new30",
            "claim_text": "Expanded 30 CV-only seeds yield participant-averaged N6-vs-N9 (d69) and N3-vs-N6 (d36) contrasts with conditional participant uncertainty, winner frequencies, margins, N3 identity, and separate historical comparison.",
            "evidence_artifacts": "R20C_DS007216_PER_SEED.csv; R20C_DS007216_SUMMARY.json",
            "estimate_or_count": cv_text,
            "denominator_and_scope": "30 new predeclared seeds 5001-5030 on fixed ds007216 B360 F1 Adaptive allocations; 13 participants; existing seeds [42,1024,3407] and historical 20261222 separate; nested 0/9 separate",
            "status": "DESCRIPTIVE_SEED_AND_PARTICIPANT_SENSITIVITY",
            "forbidden_overclaim": "Do not treat seeds as independent biological subjects, conflate conditional bootstrap with seed variability, or promote cumulative 33 as nested 0/9",
        },
        {
            "claim_id": "C09_bootstrap_vs_seed",
            "claim_text": "Conditional participant bootstrap (10,000 resamples, seed 20261222, shared index matrix) is conditional on fixed design/seed; between-seed SD/range/winner frequencies measure training-design seed variability, a different denominator; historical 0.9128 bootstrap N9 support is not comparable to across-seed N9 frequency.",
            "evidence_artifacts": "R20C_DS007216_SUMMARY.json; R20C_PROTOCOL_V1.md",
            "estimate_or_count": f"conditional bootstrap per seed: d69 boot support pos across seeds median={cv_sum['conditional_bootstrap_per_seed_summary']['d69']['boot_support_pos_across_seeds']['median']:.3f}, boot CI excludes zero positive {cv_sum['conditional_bootstrap_per_seed_summary']['d69']['n_seeds_boot_ci_low_gt_0']}/30; seed-level d69 mean/SD={d69_s['mean']:.6g}/{d69_s['sd_sample']:.3g}; full preference N9={pref_counts['N9']}/30; historical N9 boot support={cv_hist['historical_conditional_bootstrap_N9_preference_stability']:.4f}, new seeds >= historical={cv_hist['n_new_seeds_boot_pref_N9_rate_ge_historical_0.9128']}/30",
            "denominator_and_scope": "Conditional bootstrap n=13 participants per fixed seed; seed variability n=30 seeds sharing allocations/participants; different uncertainty denominators",
            "status": "DEFENSIBLE_SEPARATION",
            "forbidden_overclaim": "No bootstrap CI over seeds, no treating seed frequency as participant CI/p-value, no comparing 91.3% fixed-design bootstrap to N9 seed frequency",
        },
        {
            "claim_id": "C10_pca_denominators",
            "claim_text": "PCA rows are single-arm sensitivity controls (6 primary families x ranks 64/128 x budgets x N3/N6/N9; arm A only), not readout pairs or independent confirmation; all denominator/PCA/duplicate claims reconcile with R20B.",
            "evidence_artifacts": "R20C_ELIGIBILITY_AUDIT.json",
            "estimate_or_count": f"PCA conditions={den['pca_eligibility']['condition_rows']}, trajectories={den['pca_eligibility']['trajectories']}, ranks={den['pca_eligibility']['ranks']}, arms={den['pca_eligibility']['arms']}, all-useful trajectories={den['pca_eligibility']['all_alloc_useful_trajectories']} (12 conditions), eligible pairs={den['pca_eligibility']['eligible_pair_count']}; full totals 556/540; useful 241/556, 228/540; P6-B1 146, P6-C 90, P6-D 5 useful",
            "denominator_and_scope": "P6-B1 108 PCA condition rows/36 trajectories; all 556/540 P6 condition rows; P6-D 28 rows non-deployable excluded from pairs",
            "status": "VERIFIED_ELIGIBILITY_DENOMINATOR",
            "forbidden_overclaim": "Do not count PCA rows as independent arm pairs, pretraining evidence, or multiplicity-protected replication",
        },
        {
            "claim_id": "C11_fold_dependence",
            "claim_text": "Participant inference treats the 12/13 participants as paired units (each P6 participant held out once); 4 outer training universes overlap pairwise in 6/9 participants and all arms/seeds share targets, folds, draws; fold/LOFO sensitivity is descriptive, not independent replication.",
            "evidence_artifacts": "R20C_ELIGIBILITY_AUDIT.json; R20C_P6B1_PAIR_AUDIT.csv; R20C_P6C_PAIR_AUDIT.csv",
            "estimate_or_count": f"fold held sizes={audit['fold_overlap']['held_sizes']}; fit sizes={audit['fold_overlap']['fit_sizes']}; pairwise train overlap={audit['fold_overlap']['pairwise_fit_overlap']}; paired-t df=11 (P6) or 12 (ds007216); LOO/LOFO summarized per pair",
            "denominator_and_scope": "4 participant-disjoint outer folds, 3 held/9 fit each, 12 participants; P6-C seeds repeated initialization; ds007216 30 seeds shared allocations",
            "status": "VERIFIED_DEPENDENCE_CAVEAT",
            "forbidden_overclaim": "No fold-level p-values/SE, no treating draws/ROIs/seeds/folds as independent subjects, no population generalization from 12/13 participants",
        },
        {
            "claim_id": "C12_governance",
            "claim_text": "Audit used existing authorized artifacts only, zero refit/GPU/downloads/dev-test/manuscript edits; frozen R20B/R20C files preserved; independent verification and resource accounting completed before commit/push.",
            "evidence_artifacts": "R20C_RESOURCE_LEDGER.json; R20C_INDEPENDENT_VERIFICATION_RECEIPT.json; R20C_FINAL_REPORT.md",
            "estimate_or_count": "CPU cap <=3.0 core-hours; max workers 8; GPU 0; downloads 0; protocol freeze verified; public-safety scan required",
            "denominator_and_scope": "R20C campaign including failed/versioned attempts and independent verification; public-safe outputs only",
            "status": "GOVERNANCE_VERIFICATION",
            "forbidden_overclaim": "Do not claim completion until independent verification PASS and remote HEAD match are verified",
        },
    ]
    return claims


def build_manuscript_tables(p6b1_pairs: list[dict], p6c_pairs: list[dict], p6c_macro: list[dict], cv: dict, audit: dict) -> str:
    lines: list[str] = []
    lines.append("# ICME-R20C Manuscript-Ready Tables (public-safe; retrospective, outcome-informed)")
    lines.append("")
    lines.append("**Scope note.** All R20C analyses are retrospective and outcome-informed on existing authorized artifacts; P6-B1 uses N3/N6/N9, P6-C uses only N3/N9 (N6 unavailable), and ds007216 30 CV seeds are separate from historical/seed and nested `0/9` counts. Paired-t CIs and sign-flip p values are descriptive, not confirmatory or FWER-adjusted.")
    lines.append("")
    lines.append("## Table 1. P6-B1 eligible all-allocation-useful readout pairs (8 pairs, 4 base configurations; B1440)")
    lines.append("")
    lines.append("| Pair | Focus A-C | Pref X / Pref Y | G39 X | G39 Y | DeltaG X-Y [95% t-CI] | p_sf | Boot pref X/Y (N9 rate) | Boot disagree | Max regret | LOO rev | LOFO rev |")
    lines.append("|---|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|")
    for r in p6b1_pairs:
        labs = [3, 6, 9]
        pref_x = f"N{r['pref_x']}"; pref_y = f"N{r['pref_y']}"
        lines.append(
            f"| {r['variant']} {r['arm_x']}-{r['arm_y']} | {r['focus_A_vs_C_B1440']} | {pref_x}/{pref_y} | "
            f"{float(r['G39_x_mean']):+.6f} | {float(r['G39_y_mean']):+.6f} | "
            f"{float(r['Delta39_mean']):+.6f} [{float(r['Delta39_ci95_t_low']):+.6f}, {float(r['Delta39_ci95_t_high']):+.6f}] | "
            f"{float(r['Delta39_p_signflip']):.4f} | "
            f"{float(r.get('boot_pref_rate_x_N9', 0.0)):.3f}/{float(r.get('boot_pref_rate_y_N9', 0.0)):.3f} | "
            f"{float(r['boot_disagreement_rate']):.3f} | {fmt_pct(float(r['max_rel_regret_global']))} | "
            f"{int(r['loo_Delta39_sign_reversal_count'])}/12 | {int(r['lofo_Delta39_sign_reversal_count'])}/4 |"
        )
    lines.append("")
    lines.append("G39 = NMSE(N3)−NMSE(N9) (positive favors N9); DeltaG = G39_armX−G39_armY; LOO/LOFO rev = subset sign reversals for DeltaG; regret = max directional relative regret. A-H/C-H are nested-grid sensitivity, not independent replications.")
    lines.append("")
    lines.append("## Table 2. P6-C five useful B720 random A-C reversals (two-endpoint scope N3/N9; N6 unavailable)")
    lines.append("")
    lines.append("| Variant | Arms | Pref X / Pref Y | G39 A | G39 C | DeltaG A-C [95% t-CI] | p_sf | Boot disagree | Max regret | LOO rev | LOFO rev |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in p6c_pairs:
        if str(r.get("in_five_useful_b720_reversals", "")) != "True":
            continue
        lines.append(
            f"| {r['variant']} | {r['arm_x']}-{r['arm_y']} | N{r['pref_x']}/N{r['pref_y']} | "
            f"{float(r['G39_x_mean']):+.6f} | {float(r['G39_y_mean']):+.6f} | "
            f"{float(r['Delta39_mean']):+.6f} [{float(r['Delta39_ci95_t_low']):+.6f}, {float(r['Delta39_ci95_t_high']):+.6f}] | "
            f"{float(r['Delta39_p_signflip']):.4f} | {float(r['boot_disagreement_rate']):.3f} | {fmt_pct(float(r['max_rel_regret_global']))} | "
            f"{int(r['loo_Delta39_sign_reversal_count'])}/12 | {int(r['lofo_Delta39_sign_reversal_count'])}/4 |"
        )
    lines.append("")
    lines.append("Exactly five of 19 all-allocation-useful P6-C pairs are strict useful reversals; all five are random B720 A-vs-C; all are outcome-selected and descriptive only.")
    lines.append("")
    lines.append("## Table 2b. P6-C matched random/pretrained macro blocks (5 random seeds averaged within participant; N3/N9 only)")
    lines.append("")
    lines.append("| Block | Pretrained / Randombar pref | G39 pretrained | G39 randombar | J_macro [95% t-CI] | p_sf | Seed G rand min..max | LOO rev | LOFO rev |")
    lines.append("|---|---|---:|---:|---|---:|---|---:|---:|")
    for r in p6c_macro:
        lines.append(
            f"| {r['architecture']} arm {r['arm']} B{r['budget']} | N{r['pref_pretrained']}/N{r['pref_randombar']} | "
            f"{float(r['G39_pretrained_mean']):+.6f} | {float(r['G39_randombar_mean']):+.6f} | "
            f"{float(r['J_macro_mean']):+.6f} [{float(r['J_macro_ci95_t_low']):+.6f}, {float(r['J_macro_ci95_t_high']):+.6f}] | "
            f"{float(r['J_macro_p_signflip']):.4f} | "
            f"{float(r['random_seed_G39_mean_min']):+.5f}..{float(r['random_seed_G39_mean_max']):+.5f} | "
            f"{int(r['loo_J_sign_reversal_count'])}/12 | {int(r['lofo_J_sign_reversal_count'])}/4 |"
        )
    lines.append("")
    lines.append("J = G39_pretrained − G39_randombar; seed range/SD and leave-one-seed-out J are reported in CSV. P6-C has no N6/B360; two-endpoint scope is not comparable to P6-B1 three-label preferences.")
    lines.append("")
    lines.append("## Table 3. ds007216 30 expanded CV-only seeds: participant-averaged pairwise contrasts, uncertainty, winners, historical comparison")
    lines.append("")
    cv_sum = cv["summary"]
    d69 = cv_sum["seed_level_variability"]["d69_mean"]
    d36 = cv_sum["seed_level_variability"]["d36_mean"]
    pm = cv_sum["seed_level_variability"]["preference_margin"]
    h = cv["historical_comparison"]
    lines.append("| Quantity | New 30 seeds | Historical seed 20261222 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Full preference counts N3/N6/N9 | {cv_sum['pref_counts']['N3']}/{cv_sum['pref_counts']['N6']}/{cv_sum['pref_counts']['N9']} | 0/0/1 (N9) |")
    lines.append(f"| Pairwise N6-vs-N9 winners N6/N9 | {cv_sum['pairwise_N6_vs_N9_winner_counts']['N6']}/{cv_sum['pairwise_N6_vs_N9_winner_counts']['N9']} | 0/1 |")
    lines.append(f"| Pairwise N3-vs-N6 winners N3/N6 | {cv_sum['pairwise_N3_vs_N6_winner_counts']['N3']}/{cv_sum['pairwise_N3_vs_N6_winner_counts']['N6']} | 1/0 |")
    lines.append(f"| d69=N6−N9 mean (SD across 30 seeds) | {d69['mean']:+.8f} (SD {d69['sd_sample']:.3g}; range {d69['min']:+.6f}..{d69['max']:+.6f}) | {h['historical_d69']:+.8f} |")
    lines.append(f"| d36=N3−N6 mean (SD across 30 seeds) | {d36['mean']:+.8f} (SD {d36['sd_sample']:.3g}; range {d36['min']:+.6f}..{d36['max']:+.6f}) | {h['historical_d36']:+.8f} |")
    lines.append(f"| Full preference margin mean (SD; range) | {pm['mean']:.8f} (SD {pm['sd_sample']:.3g}; {pm['min']:.6f}..{pm['max']:.6f}) | {h['historical_preference_margin']:.8f} |")
    lines.append(f"| Conditional bootstrap N9 pref rate median (range) | {h['new_30_seed_boot_pref_N9_rate_median']:.3f} ({h['new_30_seed_boot_pref_N9_rate_min']:.3f}..{h['new_30_seed_boot_pref_N9_rate_max']:.3f}) | {h['historical_conditional_bootstrap_N9_preference_stability']:.4f} |")
    lines.append("")
    lines.append("Conditional bootstrap (10,000 resamples of 13 participants, seed 20261222, shared matrix) is conditional on each fixed CV seed/design; across-seed SD/range and winner frequencies quantify seed variability separately. Existing CV-only 3 seeds and nested 0/9 remain separate; cumulative 33 is descriptive only.")
    lines.append("")
    lines.append("## Table 4. Eligibility, duplicates, PCA and denominator reconciliation (verified)")
    lines.append("")
    den = audit["denominators"]
    lines.append("| Check | Value |")
    lines.append("|---|---|")
    lines.append(f"| P6 condition rows (P6-B1/P6-C/P6-D) | {den['p6_condition_counts']['by_source']['P6B1']}/{den['p6_condition_counts']['by_source']['P6C']}/{den['p6_condition_counts']['by_source']['P6D']} = {den['p6_condition_counts']['total_rows']} |")
    lines.append(f"| Unique nonduplicate / duplicate rows | {den['p6_condition_counts']['unique_nonduplicate_conditions']} / {den['duplicates']['duplicate_condition_rows']} |")
    lines.append(f"| Useful all / useful unique | {den['p6_condition_counts']['n_useful']} / {den['p6_condition_counts']['n_useful_unique']} |")
    lines.append(f"| PCA conditions / trajectories / pairs / all-useful trajectories | {den['pca_eligibility']['condition_rows']} / {den['pca_eligibility']['trajectories']} / {den['pca_eligibility']['eligible_pair_count']} / {den['pca_eligibility']['all_alloc_useful_trajectories']} |")
    lines.append(f"| P6-B1 eligible pairs / P6-C matched seed comps / macro blocks | 8 / {den['matched_strata']['seed_matched_comparison_count']} / {den['matched_strata']['macro_block_count']} |")
    lines.append(f"| P6-C all-useful pairs / useful strict reversals | {den['matched_strata']['all_alloc_useful_pair_count']} / {den['matched_strata']['useful_strict_reversal_pair_count']} |")
    lines.append(f"| Shared participants/scans/folds | 12 / 15 / 4 (9 fit, 3 held each; pairwise training overlap 6/9) |")
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    cpu0 = time.process_time()
    verify_freeze()

    pre, rb, fold, _ = get_fold_mapping()
    p6 = load_p6_inputs()

    # ---- P6-B1 eligible all-allocation-useful pairs ----
    prefs = p6["prefs"]
    allu = [p for p in prefs if p["source"] == "P6B1" and p["all_alloc_useful"] == "True"]
    base_map: dict[tuple, list[str]] = {}
    for p in allu:
        k = (p["group"], p["variant"], p["pca_rank"], int(p["budget"]))
        base_map.setdefault(k, []).append(p["arm"])
    p6b1_pair_rows: list[dict] = []
    p6b1_contrast_rows: list[dict] = []
    focus_variants = {"F1_ordered", "F2_ordered", "F1_bridge26", "F2_bridge26"}
    for k in sorted(base_map):
        group, variant, pca_rank, budget = k
        arms = sorted(set(base_map[k]))
        for ai in range(len(arms)):
            for bi in range(ai + 1, len(arms)):
                arm_x, arm_y = arms[ai], arms[bi]
                vals = {
                    arm_x: values_for_arm(p6, "P6B1", group, variant, arm_x, str(pca_rank), budget, (3, 6, 9)),
                    arm_y: values_for_arm(p6, "P6B1", group, variant, arm_y, str(pca_rank), budget, (3, 6, 9)),
                }
                # verify every available N condition is useful
                for arm in (arm_x, arm_y):
                    for n in (3, 6, 9):
                        rr = p6["row_by_key"][("P6B1", group, variant, arm, str(pca_rank), int(budget), int(n))]
                        if rr["useful"] != "True":
                            raise RuntimeError(f"eligible pair member not useful: {group}/{variant}/{arm}/B{budget}/N{n}")
                pair_id = make_pair_id("P6B1", group, variant, str(pca_rank), budget, arm_x, arm_y)
                focus = bool(int(budget) == 1440 and {arm_x, arm_y} == {"A", "C"} and variant in focus_variants)
                meta = {
                    "pair_id": pair_id, "source": "P6B1", "group": group, "variant": variant,
                    "pca_rank": str(pca_rank), "budget": int(budget), "arm_x": arm_x, "arm_y": arm_y,
                    "focus_A_vs_C_B1440": bool_str(focus),
                }
                pr, crs = audit_pair(vals, (3, 6, 9), arm_x, arm_y, fold, meta)
                p6b1_pair_rows.append(pr)
                p6b1_contrast_rows.extend(crs)
    p6b1_pair_rows.sort(key=lambda r: (0 if r["focus_A_vs_C_B1440"] == "True" else 1, r["pair_id"]))
    if len(p6b1_pair_rows) != 8:
        raise RuntimeError(f"P6-B1 eligible pair count != 8: {len(p6b1_pair_rows)}")
    # ensure all 8 pairs have both conditions at every N and all are useful; already checked

    # ---- P6-C matched endpoint comparisons ----
    matched = analyze_p6c_matched(p6, fold)
    p6c_endpoint_rows = matched["endpoint_rows"]
    p6c_macro_rows = matched["macro_rows"]
    if len(p6c_endpoint_rows) != 40 or len(p6c_macro_rows) != 8:
        raise RuntimeError("P6-C matched comparison counts != 40/8")

    # ---- P6-C arm pairs (all 24 trajectories) ----
    p6c_prefs = [p for p in prefs if p["source"] == "P6C"]
    # maps for all-useful and strict flags
    allu_arm = {}
    for p in p6c_prefs:
        allu_arm[(p["group"], p["variant"], p["pca_rank"], int(p["budget"]), p["arm"])] = (p["all_alloc_useful"] == "True")
    rev_lookup = {}
    for r in p6["revs"]:
        if r["source"] == "P6C" and r["arm_a"] == "A" and r["arm_b"] == "C":
            rev_lookup[(r["group"], r["variant"], r["pca_rank"], int(r["budget"]))] = r
    p6c_pair_rows: list[dict] = []
    p6c_contrast_rows: list[dict] = []
    p6c_groups = [("random", sorted(set(p["variant"] for p in p6c_prefs if p["group"] == "random"))),
                  ("pretrained_reused", sorted(set(p["variant"] for p in p6c_prefs if p["group"] == "pretrained_reused")))]
    for group, variants in p6c_groups:
        for variant in variants:
            for budget in (720, 1440):
                arm_x, arm_y = "A", "C"
                vals = {
                    arm_x: values_for_arm(p6, "P6C", group, variant, arm_x, "", budget, (3, 9)),
                    arm_y: values_for_arm(p6, "P6C", group, variant, arm_y, "", budget, (3, 9)),
                }
                rr = rev_lookup.get((group, variant, "", int(budget)))
                strict = bool(rr is not None and rr["strict_reversal"] == "True")
                useful_strict = bool(rr is not None and rr["useful_strict_reversal"] == "True")
                all_useful_pair = bool(allu_arm.get((group, variant, "", budget, "A"), False) and allu_arm.get((group, variant, "", budget, "C"), False))
                in_five = bool(useful_strict and int(budget) == 720 and group == "random" and arm_x == "A" and arm_y == "C")
                pair_id = make_pair_id("P6C", group, variant, "", budget, arm_x, arm_y)
                meta = {
                    "pair_id": pair_id, "source": "P6C", "group": group, "variant": variant,
                    "pca_rank": "", "budget": int(budget), "arm_x": arm_x, "arm_y": arm_y,
                    "scope": "two_endpoint_N3_N9_N6_unavailable",
                    "all_alloc_useful_pair": bool_str(all_useful_pair),
                    "strict_reversal": bool_str(strict),
                    "useful_strict_reversal": bool_str(useful_strict),
                    "in_five_useful_b720_reversals": bool_str(in_five),
                }
                pr, crs = audit_pair(vals, (3, 9), arm_x, arm_y, fold, meta)
                p6c_pair_rows.append(pr)
                p6c_contrast_rows.extend(crs)
    p6c_pair_rows.sort(key=lambda r: (0 if r["in_five_useful_b720_reversals"] == "True" else 1, r["pair_id"]))
    p6c_contrast_rows.sort(key=lambda r: (r["pair_id"], r["contrast"]))
    if len(p6c_pair_rows) != 24 or sum(1 for r in p6c_pair_rows if r["in_five_useful_b720_reversals"] == "True") != 5:
        raise RuntimeError("P6-C pair audit count != 24/5")

    # ---- ds007216 ----
    cv = analyze_cv()

    # ---- eligibility/contract audit ----
    audit = analyze_audit(p6, fold, pre, rb)
    if not all(v is True for v in audit["checks"].values() if isinstance(v, bool)):
        failed = {k: v for k, v in audit["checks"].items() if isinstance(v, bool) and v is not True}
        # write diagnostic audit for debugging only after failing; public-safe
        write_json(HERE / "R20C_ELIGIBILITY_AUDIT.json", audit)
        raise RuntimeError(f"eligibility/contract audit failed: {failed}")

    # ---- claim matrix / tables / results ----
    claims = build_claim_matrix(p6b1_pair_rows, p6c_pair_rows, p6c_macro_rows, cv, audit)
    tables_md = build_manuscript_tables(p6b1_pair_rows, p6c_pair_rows, p6c_macro_rows, cv, audit)

    # save CSVs/JSON
    write_csv(HERE / "R20C_P6B1_PAIR_AUDIT.csv", p6b1_pair_rows)
    write_csv(HERE / "R20C_P6B1_CONTRASTS.csv", p6b1_contrast_rows)
    write_csv(HERE / "R20C_P6C_ENDPOINT_COMPARISONS.csv", p6c_endpoint_rows)
    write_csv(HERE / "R20C_P6C_MACRO_COMPARISONS.csv", p6c_macro_rows)
    write_csv(HERE / "R20C_P6C_PAIR_AUDIT.csv", p6c_pair_rows)
    write_csv(HERE / "R20C_P6C_PAIR_CONTRASTS.csv", p6c_contrast_rows)
    write_csv(HERE / "R20C_P6C_FIVE_USEFUL_REVERSALS.csv", [r for r in p6c_pair_rows if r["in_five_useful_b720_reversals"] == "True"])
    write_csv(HERE / "R20C_DS007216_PER_SEED.csv", cv["per_seed_rows"])
    write_json(HERE / "R20C_DS007216_SUMMARY.json", {
        "schema": "icme-r20c-ds007216-summary-v1",
        "stage": "ICME-R20C",
        "retrospective_outcome_informed": True,
        "new_30_seeds": cv["summary"],
        "historical_comparison": cv["historical_comparison"],
        "existing_cv_only_3_seeds": cv["existing_cv_only_3_seeds"],
        "cumulative_33_descriptive": cv["cumulative_33_descriptive"],
        "nested_0_of_9_preserved_separately": True,
    })
    write_json(HERE / "R20C_ELIGIBILITY_AUDIT.json", audit)
    write_csv(HERE / "R20C_CLAIM_MATRIX.csv", claims)
    (HERE / "R20C_MANUSCRIPT_TABLES.md").write_text(tables_md, encoding="utf-8")

    # concise results JSON (no private paths/ids/hashes)
    p6b1_summary = {
        "eligible_pair_count": len(p6b1_pair_rows),
        "focus_A_vs_C_B1440_pair_count": sum(1 for r in p6b1_pair_rows if r["focus_A_vs_C_B1440"] == "True"),
        "pair_ids": [r["pair_id"] for r in p6b1_pair_rows],
        "preferences": {r["pair_id"]: {"arm_x": f"N{r['pref_x']}", "arm_y": f"N{r['pref_y']}"} for r in p6b1_pair_rows},
        "max_rel_regret_global_by_pair": {r["pair_id"]: float(r["max_rel_regret_global"]) for r in p6b1_pair_rows},
        "loo_delta39_reversal_counts": {r["pair_id"]: int(r["loo_Delta39_sign_reversal_count"]) for r in p6b1_pair_rows},
        "lofo_delta39_reversal_counts": {r["pair_id"]: int(r["lofo_Delta39_sign_reversal_count"]) for r in p6b1_pair_rows},
    }
    p6c_summary = {
        "scope": "two_endpoint_N3_N9_N6_unavailable",
        "matched_seed_comparison_count": len(p6c_endpoint_rows),
        "matched_macro_block_count": len(p6c_macro_rows),
        "arm_pair_count": len(p6c_pair_rows),
        "all_alloc_useful_pair_count": sum(1 for r in p6c_pair_rows if r["all_alloc_useful_pair"] == "True"),
        "useful_strict_reversal_pair_count": sum(1 for r in p6c_pair_rows if r["useful_strict_reversal"] == "True"),
        "five_useful_b720_reversal_ids": [r["pair_id"] for r in p6c_pair_rows if r["in_five_useful_b720_reversals"] == "True"],
        "macro_J_macro_means": {r["macro_id"]: float(r["J_macro_mean"]) for r in p6c_macro_rows},
        "macro_J_macro_ci95_t_low": {r["macro_id"]: float(r["J_macro_ci95_t_low"]) for r in p6c_macro_rows},
        "macro_J_macro_ci95_t_high": {r["macro_id"]: float(r["J_macro_ci95_t_high"]) for r in p6c_macro_rows},
        "five_reversals_delta39_means": {r["pair_id"]: float(r["Delta39_mean"]) for r in p6c_pair_rows if r["in_five_useful_b720_reversals"] == "True"},
        "five_reversals_max_rel_regret": {r["pair_id"]: float(r["max_rel_regret_global"]) for r in p6c_pair_rows if r["in_five_useful_b720_reversals"] == "True"},
    }
    results = {
        "schema": "icme-r20c-results-v1",
        "stage": "ICME-R20C",
        "protocol_version": "V1",
        "retrospective_outcome_informed": True,
        "scope": "existing authorized artifacts only; no fitting/scoring/GPU/downloads/dev-test/manuscript changes",
        "frozen_manifest_verified": True,
        "p6b1": p6b1_summary,
        "p6c": p6c_summary,
        "ds007216": {
            "pref_counts": cv["summary"]["pref_counts"],
            "pairwise_N6_vs_N9_winner_counts": cv["summary"]["pairwise_N6_vs_N9_winner_counts"],
            "pairwise_N3_vs_N6_winner_counts": cv["summary"]["pairwise_N3_vs_N6_winner_counts"],
            "seed_level_variability": cv["summary"]["seed_level_variability"],
            "conditional_bootstrap_per_seed_summary": cv["summary"]["conditional_bootstrap_per_seed_summary"],
            "conditional_bootstrap_preferences_across_seeds": cv["summary"]["conditional_bootstrap_preferences_across_seeds"],
            "historical_comparison": cv["historical_comparison"],
            "existing_cv_only_3_seeds": cv["existing_cv_only_3_seeds"],
            "cumulative_33_descriptive": cv["cumulative_33_descriptive"],
            "nested_0_of_9_preserved_separately": True,
        },
        "audit_checks": audit["checks"],
        "denominators": audit["denominators"],
        "contract_audit": audit["contract_audit"],
        "multiplicity_selection_dependence": audit["multiplicity_selection_dependence"],
        "claim_matrix_rows": len(claims),
        "public_safety_scan_target": "R20C_INDEPENDENT_VERIFICATION_RECEIPT.json",
    }
    write_json(HERE / "R20C_RESULTS.json", results)
    cpu_s = time.process_time() - cpu0
    wall_s = time.time() - t0
    resource = {
        "schema": "icme-r20c-resource-ledger-v1",
        "stage": "ICME-R20C",
        "caps": {"cpu_core_hours_max": 3.0, "max_workers": 8, "ram_gb_max": 64.0, "gpu_hours_max": 0.0, "downloads_bytes_max": 0},
        "analysis_script": {
            "role": "r20c_useful_disagreement_audit.py",
            "status": "COMPLETE",
            "workers": 1,
            "max_workers_cap": 8,
            "process_cpu_s": float(cpu_s),
            "cpu_core_hours": float(cpu_s / 3600.0),
            "wall_s": float(wall_s),
            "gpu_hours": 0.0,
            "downloads_bytes": 0,
            "existing_authorized_artifacts_only": True,
            "new_fitting_or_scoring": False,
        },
        "independent_verifier": {"status": "PENDING_VERIFIER", "cpu_core_hours": None},
        "campaign_total_cpu_core_hours": float(cpu_s / 3600.0),
        "within_cpu_cap_3_core_hours": True,
        "max_workers_observed": 1,
        "gpu_hours_total": 0.0,
        "downloads_bytes_total": 0,
        "manuscript_changes": False,
        "preserved_frozen_and_unstaged_edits": True,
    }
    write_json(HERE / "R20C_RESOURCE_LEDGER.json", resource)
    print(f"[R20C] DONE p6b1_pairs={len(p6b1_pair_rows)} p6c_comp={len(p6c_endpoint_rows)} p6c_macro={len(p6c_macro_rows)} p6c_pairs={len(p6c_pair_rows)} cv_seeds={len(cv['per_seed_rows'])} cpu_h={cpu_s/3600:.6f} wall={wall_s:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
