#!/usr/bin/env python3
"""CMJ-0C3-H-E shared constants/formulas for production pipeline (not imported by independent replay)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = [2027, 2028, 2029]
MODALITIES = ["EEG", "EOG", "EMG", "ECG"]
CONDITIONS = [
    "EEG_dropout", "EOG_dropout", "EMG_dropout", "ECG_dropout",
    "EEG_noise", "EOG_noise", "EMG_noise", "ECG_noise",
]
STREAMS = ["clean"] + CONDITIONS
STREAM_INDEX = {s: i for i, s in enumerate(STREAMS)}
CONDITION_TARGET = {
    "clean": None,
    "EEG_dropout": "EEG", "EOG_dropout": "EOG", "EMG_dropout": "EMG", "ECG_dropout": "ECG",
    "EEG_noise": "EEG", "EOG_noise": "EOG", "EMG_noise": "EMG", "ECG_noise": "ECG",
}
CONDITION_MODALITY_INDEX = {
    s: (-1 if CONDITION_TARGET[s] is None else MODALITIES.index(CONDITION_TARGET[s])) for s in STREAMS
}
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
ALPHA_INTERIOR = [0.25, 0.5, 0.75]

PRIMARY_ACTIONS = ["source_only"]
for _m in MODALITIES:
    PRIMARY_ACTIONS.append(f"mask__{_m}")
    PRIMARY_ACTIONS.append(f"full_replace__{_m}")
    for _a in ALPHA_INTERIOR:
        PRIMARY_ACTIONS.append(f"partial__{_m}__a{int(round(_a * 100)):03d}")
EXPECTED_PRIMARY_ACTION_COUNT = 21
assert len(PRIMARY_ACTIONS) == EXPECTED_PRIMARY_ACTION_COUNT
MEAN_ACTIONS = [f"mean_impute__{m}" for m in MODALITIES]
ALL_ACTION_NAMES = PRIMARY_ACTIONS + MEAN_ACTIONS
ACTION_INDEX = {a: i for i, a in enumerate(ALL_ACTION_NAMES)}
PRIMARY_ACTION_INDICES = list(range(len(PRIMARY_ACTIONS)))
INTERIOR_ACTION_NAMES = [a for a in PRIMARY_ACTIONS if a.startswith("partial__")]
assert len(INTERIOR_ACTION_NAMES) == 12
INTERIOR_ACTION_INDICES = [ACTION_INDEX[a] for a in INTERIOR_ACTION_NAMES]
CANONICAL_TIE_RULE = "earliest action in canonical primary order source_only, then modalities EEG/EOG/EMG/ECG, within modality mask, full_replace, partial a025, partial a050, partial a075"


def parse_action(name: str):
    if name == "source_only":
        return {"name": name, "family": "source_only", "target": None, "alpha": None}
    if name.startswith("mean_impute__"):
        return {"name": name, "family": "mean_impute", "target": name.split("__", 1)[1], "alpha": None}
    parts = name.split("__")
    if len(parts) == 2 and parts[0] in ("mask", "full_replace"):
        return {"name": name, "family": parts[0], "target": parts[1], "alpha": None}
    if len(parts) == 3 and parts[0] == "partial":
        return {"name": name, "family": "partial", "target": parts[1], "alpha": int(parts[2][1:]) / 100.0}
    raise ValueError(f"unknown action {name}")


def action_for(family: str, target: str, alpha: float | None = None) -> str:
    if family == "source_only":
        return "source_only"
    if family == "mask":
        return f"mask__{target}"
    if family == "full_replace":
        return f"full_replace__{target}"
    if family == "mean_impute":
        return f"mean_impute__{target}"
    if family == "partial":
        return f"partial__{target}__a{int(round(float(alpha) * 100)):03d}"
    raise ValueError((family, target, alpha))


POLICY_FAMILIES = ["mask", "full_replace", "partial_a025", "partial_a050", "partial_a075"]
POLICY_FAMILY_TO_ACTION = {
    "mask": lambda m: action_for("mask", m),
    "full_replace": lambda m: action_for("full_replace", m),
    "partial_a025": lambda m: action_for("partial", m, 0.25),
    "partial_a050": lambda m: action_for("partial", m, 0.50),
    "partial_a075": lambda m: action_for("partial", m, 0.75),
}
BOOTSTRAP_SEED = 2030
BOOTSTRAP_REPLICATES = 10000
N_PARTICIPANTS = 20
N_EPOCHS = 18242
GATE_THRESHOLD = 0.03
CLEAN_DEFICIT_MAX = 0.01
ACTION_TOL = 1e-5
# Amended V2 historical CPU-vs-GPU logit comparison criterion (applies ONLY to historical parity).
HIST_PARITY_ATOL = 1e-5
HIST_PARITY_RTOL = 1e-6
HIST_PARITY_MAX_ABS = 3e-5
HIST_PARITY_EQUAL_NAN = False
HIST_PARITY_PERCENTILES = [50.0, 90.0, 95.0, 99.0, 99.9]
MEAN_STD_EPS = 1e-8
CE_EPS = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def historical_parity_metrics(cpu_logits, historical_logits, return_abs_diff=False):
    """Amended V2 historical CPU-vs-GPU comparison metrics.

    Criterion: np.allclose(cpu_logits, historical_logits, atol=1e-5, rtol=1e-6, equal_nan=False)
    plus max_abs <= 3e-5, exact argmax parity, identical shapes/ordering and all logits finite.
    """
    a = np.asarray(cpu_logits)
    b = np.asarray(historical_logits)
    if a.shape != b.shape:
        raise ValueError(f"parity shape mismatch {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite logits in historical parity comparison")
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = np.abs(af - bf)
    tol = HIST_PARITY_ATOL + HIST_PARITY_RTOL * np.abs(bf)
    allclose_ok = bool(np.allclose(a, b, atol=HIST_PARITY_ATOL, rtol=HIST_PARITY_RTOL,
                                   equal_nan=HIST_PARITY_EQUAL_NAN))
    argmax_mismatch = int(np.sum(np.argmax(a, axis=-1) != np.argmax(b, axis=-1)))
    violations = int(np.sum(diff > tol))
    max_abs = float(diff.max()) if diff.size else 0.0
    max_rel = float(np.max(diff / np.maximum(np.abs(bf), 1e-12))) if diff.size else 0.0
    max_norm = float(np.max(diff / tol)) if diff.size else 0.0
    out = {
        "shape": list(a.shape),
        "n_elements": int(a.size),
        "all_finite": True,
        "shapes_identical": True,
        "allclose_atol_1e-5_rtol_1e-6_equal_nan_false": allclose_ok,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "max_normalized_error": max_norm,
        "normalized_tolerance_violation_count": violations,
        "abs_tolerance_exceed_count": int(np.sum(diff > HIST_PARITY_ATOL)),
        "argmax_mismatch": argmax_mismatch,
        "passed": bool(allclose_ok and max_abs <= HIST_PARITY_MAX_ABS
                       and argmax_mismatch == 0 and violations == 0),
    }
    if return_abs_diff:
        out["_abs_diff_f32"] = diff.ravel().astype(np.float32)
    return out


def new_historical_parity_group():
    return {
        "checks": 0,
        "n_elements": 0,
        "all_finite": True,
        "shapes_identical": True,
        "allclose_all": True,
        "max_abs": 0.0,
        "max_rel": 0.0,
        "max_normalized_error": 0.0,
        "normalized_tolerance_violation_count": 0,
        "abs_tolerance_exceed_count": 0,
        "argmax_mismatch": 0,
        "shapes": [],
        "_abs_diffs": [],
    }


def accumulate_historical_parity_group(group, info):
    diffs = info.pop("_abs_diff_f32")
    group["checks"] += 1
    group["n_elements"] += int(info["n_elements"])
    group["all_finite"] = bool(group["all_finite"] and info["all_finite"])
    group["shapes_identical"] = bool(group["shapes_identical"] and info["shapes_identical"])
    group["allclose_all"] = bool(group["allclose_all"] and info["allclose_atol_1e-5_rtol_1e-6_equal_nan_false"])
    group["max_abs"] = max(float(group["max_abs"]), float(info["max_abs"]))
    group["max_rel"] = max(float(group["max_rel"]), float(info["max_rel"]))
    group["max_normalized_error"] = max(float(group["max_normalized_error"]), float(info["max_normalized_error"]))
    group["normalized_tolerance_violation_count"] += int(info["normalized_tolerance_violation_count"])
    group["abs_tolerance_exceed_count"] += int(info["abs_tolerance_exceed_count"])
    group["argmax_mismatch"] += int(info["argmax_mismatch"])
    shape = list(info["shape"])
    if shape not in group["shapes"]:
        group["shapes"].append(shape)
    group["_abs_diffs"].append(diffs)


def finalize_historical_parity_group(group):
    g = dict(group)
    arrs = g.pop("_abs_diffs")
    diffs = np.concatenate(arrs) if arrs else np.array([], dtype=np.float32)
    g["mean_abs"] = float(diffs.astype(np.float64).mean()) if diffs.size else 0.0
    g["percentiles"] = {
        f"p{p:g}": float(np.percentile(diffs.astype(np.float64), p)) if diffs.size else 0.0
        for p in HIST_PARITY_PERCENTILES
    }
    g["passed"] = bool(
        g["all_finite"] and g["shapes_identical"] and g["allclose_all"]
        and g["max_abs"] <= HIST_PARITY_MAX_ABS and g["argmax_mismatch"] == 0
        and g["normalized_tolerance_violation_count"] == 0
    )
    return g


def softmax_np(logits):
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def ce_epoch_nats(logits, y_true):
    """Natural-log cross-entropy per epoch in nats: -ln softmax(logits)[y]."""
    lg = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    m = lg.max(axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(axis=-1))
    return lse - lg[np.arange(len(y)), y]


def f1_binary_counts(tp, fp, fn):
    den = 2 * tp + fp + fn
    return float(2.0 * tp / den) if den > 0 else 0.0


def participant_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    present = sorted(int(c) for c in np.unique(y_true))
    counts = np.bincount(y_true * 5 + y_pred, minlength=25).reshape(5, 5)
    per_class = []
    recalls = []
    for c in range(5):
        tp = int(counts[c, c])
        fp = int(counts[:, c].sum()) - tp
        fn = int(counts[c, :].sum()) - tp
        per_class.append(f1_binary_counts(tp, fp, fn))
    for c in present:
        den = int(counts[c, :].sum())
        recalls.append(float(counts[c, c] / den) if den else 0.0)
    return {
        "primary": float(np.mean([per_class[c] for c in present])) if present else 0.0,
        "fixed5": float(np.mean(per_class)),
        "balanced": float(np.mean(recalls)) if recalls else 0.0,
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "n1": per_class[1] if 1 in present else None,
        "per_class": per_class,
    }


def js_divergence(p, q, eps=1e-12):
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / max(p.sum(), eps); q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def make_bootstrap_idx():
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, N_PARTICIPANTS, size=(BOOTSTRAP_REPLICATES, N_PARTICIPANTS)
    )


def bootstrap_mean_ci(vals, idx):
    vals = np.asarray(vals, dtype=np.float64)
    boot = vals[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975], method="linear")
    return {
        "point_estimate": float(vals.mean()),
        "ci_95": [float(lo), float(hi)],
        "bootstrap_replicates": int(idx.shape[0]),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "ci_method": "percentile_linear_two_sided",
        "exploratory": True,
        "n_participants": int(vals.shape[0]),
    }


def selection_recomputed_stats(F_by_participant, cffa_by_participant, counts, higher_better=True,
                               ce_matrix=None):
    """Selection-recomputed bootstrap for same-cohort best-action statistics.

    F_by_participant: (n_actions, n_conditions, n_seeds, n_participants) primary F1.
    cffa_by_participant: (n_conditions, n_seeds, n_participants) fixed CFFA scores.
    counts: (B, n_participants) bootstrap resample multiplicities.
    Returns dictionaries of per-condition/seed selected-action matrices and aggregate arrays.
    """
    n_actions, n_cond, n_seeds, n_part = F_by_participant.shape
    n_boot = counts.shape[0]
    sel_action = np.zeros((n_boot, n_cond, n_seeds), dtype=np.int16)
    selected_score = np.zeros((n_boot, n_cond, n_seeds), dtype=np.float64)
    cffa_boot = np.zeros((n_boot, n_cond, n_seeds), dtype=np.float64)
    gain = np.zeros_like(selected_score)
    for c in range(n_cond):
        F = F_by_participant[:, c, :, :]  # (A,S,P)
        M = (counts @ F.reshape(n_actions * n_seeds, n_part).T) / n_part
        M = M.reshape(n_boot, n_actions, n_seeds)
        a = np.argmax(M, axis=1) if higher_better else np.argmin(M, axis=1)
        sel_action[:, c, :] = a
        selected_score[:, c, :] = np.take_along_axis(M, a[:, None, :], axis=1)[:, 0, :]
        cb = (counts @ cffa_by_participant[c].T) / n_part
        cffa_boot[:, c, :] = cb
        gain[:, c, :] = selected_score[:, c, :] - cb
    return {
        "selected_action": sel_action,
        "selected_score": selected_score,
        "cffa_boot": cffa_boot,
        "gain": gain,
    }


def classify_headroom(h1_pass: bool, h2_pass: bool, h3_diag_pass: bool, h4_pass: bool, pointwise_qualifies: bool):
    if not h1_pass and not h2_pass and not h3_diag_pass and pointwise_qualifies:
        return "ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED"
    if not h1_pass and not h2_pass and not h3_diag_pass and not pointwise_qualifies:
        return "NO_QUALIFIED_HEADROOM"
    return "HEADROOM_SIGNAL_DETECTED — PRACTICAL_OPPORTUNITY_NOT_QUALIFIED"
