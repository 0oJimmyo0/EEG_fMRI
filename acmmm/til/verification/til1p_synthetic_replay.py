"""TIL-1P P1: Independent replay of synthetic representation qualification.

No production baseline, metric, runner, or model-selection modules are imported.
Recomputes generated features/latent/role identity, analytic finite-state oracle metrics,
learned metrics/decompositions/selection/gates in float64 from persisted artifacts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit

WORKTREE = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-mm11")
OUT_ROOT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til1p-results")
PRIVATE_DIR = OUT_ROOT / "synthetic_v1"
PRIVATE_NPZ = PRIVATE_DIR / "til1p_synthetic_private_v1.npz"
PRIVATE_JSON = PRIVATE_DIR / "til1p_synthetic_results_v1.json"
FREEZE_PATH = WORKTREE / "acmmm/til/TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md"
REPLAY_RECEIPT_PATH = OUT_ROOT / "synthetic_replay_receipt_v1.json"

SEEDS = [0, 1, 2, 3, 4]
REGIMES = [
    "full_information",
    "unimodal_sufficient_interaction_destroying_compression",
    "interaction_preserving_compression",
    "matched_dimensionality_random_compression",
    "temporal_full_resolution_control",
    "temporal_averaging_removes_interaction",
    "additive_only_control",
    "stable_interaction_positive_control",
    "unimodal_information_loss_control",
    "readout_underfit_control",
]
NON_UNDERFIT_REGIMES = [r for r in REGIMES if r != "readout_underfit_control"]
APPROVED_MODELS = [
    "unimodal_a", "unimodal_b", "add_indep", "add_joint", "add_cap", "int_erm",
    "lowrank_bilinear", "frozen_selected_add_plus_res",
]
ROLE_COUNTS = [("source_train", 1200), ("source_select", 300), ("source_assess", 500), ("target_assess", 500)]
ROLE_PREFIX = {"source_train": "tr", "source_select": "sel", "source_assess": "sa", "target_assess": "ta"}
N_TOTAL = 2500
GROUP_SIZE = 20
PATTERN = np.asarray([1, 1, -1, -1], dtype=np.int64)
STATES = np.asarray(list(itertools.product([-1, 1], repeat=4)), dtype=np.int64)
STATE_TO_IDX = {tuple(int(x) for x in row): i for i, row in enumerate(STATES)}
TOL = 1e-6
TOL_IDENTITY = 1e-12
TOL_ORACLE = 1e-8
METRIC_KEYS = (
    "nll_unclipped_micro", "nll_unclipped_group_macro", "nll_unclipped_class_balanced",
    "nll_clipped_micro", "nll_clipped_group_macro", "nll_clipped_class_balanced",
    "brier_micro", "brier_group_macro", "bacc", "macro_f1",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _npz_manifest_sha256(npz: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(npz):
        a = np.ascontiguousarray(npz[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _check_finite(val: Any, label: str) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"Non-finite stored value {label}")
    return f


def _check_close(got: float, saved: Any, label: str, tol: float, diffs: list[float]) -> None:
    fv = _check_finite(saved, label)
    d = abs(float(got) - fv)
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Value mismatch {label}: {d} > {tol}")


def _metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray, n_classes: int = 2) -> dict[str, float]:
    x = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite prediction logits detected")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != n_classes:
        raise ValueError(f"Invalid prediction shape {x.shape}")
    if int(np.min(y)) < 0 or int(np.max(y)) >= n_classes:
        raise ValueError("Label out of bounds")
    m = np.max(x, axis=1, keepdims=True)
    sh = x - m
    log_z = m[:, 0] + np.log(np.sum(np.exp(sh), axis=1))
    unclip = log_z - x[np.arange(len(y)), y]
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(n_classes, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    preds = np.argmax(x, axis=1)
    recalls, f1s = [], []
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            tp = int(np.sum((preds == c) & mask))
            fn = int(np.sum((preds != c) & mask))
            fp = int(np.sum((preds == c) & (~mask)))
            recalls.append(tp / max(tp + fn, 1))
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    cls_present = [c for c in range(n_classes) if np.any(y == c)]
    return {
        "nll_unclipped_micro": float(np.mean(unclip)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(unclip[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(unclip[y == c])) for c in cls_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in cls_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def _decomp(m_uni: dict[str, float], m_add: dict[str, float], m_int: dict[str, float]) -> dict[str, float]:
    ru = float(m_uni["nll_unclipped_group_macro"])
    ra = float(m_add["nll_unclipped_group_macro"])
    ri = float(m_int["nll_unclipped_group_macro"])
    u, i, m = ru - ra, ra - ri, ru - ri
    if abs(m - (u + i)) > TOL_IDENTITY:
        raise ValueError("Decomposition identity violated")
    return {"R_uni": ru, "R_add": ra, "R_int": ri, "U": u, "I": i, "M": m}


def _role_meta(regime: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for role, n in ROLE_COUNTS:
        pref = ROLE_PREFIX[role]
        out[role] = {
            "group_id": np.asarray([f"{pref}_g{i // GROUP_SIZE:03d}" for i in range(n)], dtype=str),
            "sample_id": np.asarray([f"{regime}::s{seed}::{role}::{i:04d}" for i in range(n)], dtype=str),
            "environment_id": np.asarray(["tgt" if role == "target_assess" else "src"] * n, dtype=str),
        }
    return out


def _gamma(regime: str) -> float:
    if regime == "additive_only_control":
        return 0.0
    if regime == "stable_interaction_positive_control":
        return 2.0
    return 1.5


def _informative_indices(modality: str, cols: list[int]) -> list[int]:
    mapping = {0: 0 if modality == "A" else 1, 1: 2 if modality == "A" else 3}
    return [mapping[c] for c in cols if c in mapping]


def _temporal_state_codes(mode: str, modality: str) -> list[tuple[float, ...]]:
    T = len(PATTERN)
    out = []
    for state in STATES:
        m_a, m_b, q, w = [int(x) for x in state]
        if modality == "A":
            mat = np.stack([np.full(T, m_a), q * PATTERN], axis=1)
        else:
            mat = np.stack([np.full(T, m_b), w * q * PATTERN], axis=1)
        if mode == "temporal_full_resolution_control":
            v = mat.reshape(-1).astype(float)
        else:
            v = mat.reshape(T, 2).mean(axis=0).astype(float)
        out.append(tuple(float(np.round(x, 6)) for x in v))
    return out


def _generate_independent(regime: str, seed: int) -> dict[str, Any]:
    base = "full_information" if regime == "readout_underfit_control" else regime
    meta = _role_meta(regime, seed)
    temporal = base in ("temporal_full_resolution_control", "temporal_averaging_removes_interaction")
    random_cols = None
    if temporal:
        rng = np.random.default_rng(302601 + seed)
        latent = rng.choice([-1, 1], size=(N_TOTAL, 4)).astype(np.int8)
        u = rng.random(N_TOTAL)
        m_a, m_b, q, w = latent.T.astype(np.float64)
        y_all = (u < expit(m_a + m_b + 1.5 * w)).astype(np.int64)
        state_idx = np.asarray([STATE_TO_IDX[tuple(int(x) for x in row)] for row in latent], dtype=np.int64)
        maps = {}
        for si, state in enumerate(STATES):
            m_a_s, m_b_s, q_s, w_s = [int(x) for x in state]
            va = np.stack([np.full(len(PATTERN), m_a_s), q_s * PATTERN], axis=1)
            vb = np.stack([np.full(len(PATTERN), m_b_s), w_s * q_s * PATTERN], axis=1)
            if base == "temporal_full_resolution_control":
                maps[si] = (va.reshape(-1).astype(np.float32), vb.reshape(-1).astype(np.float32))
            else:
                maps[si] = (va.reshape(len(PATTERN), 2).mean(axis=0).astype(np.float32),
                            vb.reshape(len(PATTERN), 2).mean(axis=0).astype(np.float32))
        dim = 8 if base == "temporal_full_resolution_control" else 2
        a_all = np.empty((N_TOTAL, dim), dtype=np.float32)
        b_all = np.empty((N_TOTAL, dim), dtype=np.float32)
        for si in range(16):
            mask = state_idx == si
            if np.any(mask):
                a_all[mask], b_all[mask] = maps[si]
        nuis_all = np.zeros((N_TOTAL, 12), dtype=np.int8)
        state_codes_a = _temporal_state_codes(base, "A")
        state_codes_b = _temporal_state_codes(base, "B")
        feature_info = {"temporal": True, "T": 4, "pattern": [1, 1, -1, -1]}
    else:
        rng = np.random.default_rng(202601 + seed)
        latent = rng.choice([-1, 1], size=(N_TOTAL, 4)).astype(np.int8)
        nua = rng.choice([-1, 1], size=(N_TOTAL, 6)).astype(np.int8)
        nub = rng.choice([-1, 1], size=(N_TOTAL, 6)).astype(np.int8)
        u = rng.random(N_TOTAL)
        m_a, m_b, s_a, s_b = latent.T.astype(np.float64)
        y_all = (u < expit(m_a + m_b + _gamma(base) * s_a * s_b)).astype(np.int64)
        raw_a = np.concatenate([m_a[:, None], s_a[:, None], nua.astype(np.float64)], axis=1)
        raw_b = np.concatenate([m_b[:, None], s_b[:, None], nub.astype(np.float64)], axis=1)
        if base in ("full_information", "additive_only_control"):
            cols_a, cols_b = list(range(8)), list(range(8))
        elif base in ("interaction_preserving_compression", "stable_interaction_positive_control"):
            cols_a, cols_b = [0, 1], [0, 1]
        elif base == "unimodal_sufficient_interaction_destroying_compression":
            cols_a, cols_b = [0, 2], [0, 2]
        elif base == "unimodal_information_loss_control":
            cols_a, cols_b = [2, 3], [2, 3]
        elif base == "matched_dimensionality_random_compression":
            rng_p = np.random.default_rng(402601 + seed)
            cols_a = [int(x) for x in rng_p.choice(8, size=2, replace=False)]
            cols_b = [int(x) for x in rng_p.choice(8, size=2, replace=False)]
            random_cols = (np.asarray(cols_a, dtype=np.int64), np.asarray(cols_b, dtype=np.int64))
        else:
            raise ValueError(base)
        a_all = raw_a[:, cols_a].astype(np.float32)
        b_all = raw_b[:, cols_b].astype(np.float32)
        nuis_all = np.concatenate([nua, nub], axis=1).astype(np.int8)
        state_codes_a = [tuple(float(int(row[idx])) for idx in _informative_indices("A", cols_a)) for row in STATES]
        state_codes_b = [tuple(float(int(row[idx])) for idx in _informative_indices("B", cols_b)) for row in STATES]
        feature_info = {"temporal": False, "cols_a": cols_a, "cols_b": cols_b}
    data = {
        "a_all": a_all, "b_all": b_all, "y_all": y_all, "latent": latent, "nuisance": nuis_all,
        "state_codes_a": state_codes_a, "state_codes_b": state_codes_b,
        "feature_info": feature_info, "random_cols": random_cols,
        "role_data": {},
    }
    for role, _n in ROLE_COUNTS:
        lo = sum(n for r, n in ROLE_COUNTS[: [r for r, _ in ROLE_COUNTS].index(role)])
        hi = lo + dict(ROLE_COUNTS)[role]
        data["role_data"][role] = {
            "modality_a": a_all[lo:hi], "modality_b": b_all[lo:hi], "target": y_all[lo:hi],
            "group_id": meta[role]["group_id"], "sample_id": meta[role]["sample_id"],
            "environment_id": meta[role]["environment_id"], "latent": latent[lo:hi],
            "nuisance": nuis_all[lo:hi],
        }
    return data


def _solve_additive_population(state_codes_a: list[tuple[float, ...]], state_codes_b: list[tuple[float, ...]], p_state: np.ndarray):
    ac = sorted(set(state_codes_a), key=repr)
    bc = sorted(set(state_codes_b), key=repr)
    ai = {c: i for i, c in enumerate(ac)}
    bi = {c: i for i, c in enumerate(bc)}
    na, nb = len(ac), len(bc)
    ns = len(p_state)
    pair: dict[tuple[int, int], tuple[float, float]] = {}
    for si in range(ns):
        key = (ai[state_codes_a[si]], bi[state_codes_b[si]])
        w = 1.0 / float(ns)
        if key not in pair:
            pair[key] = (w, w * float(p_state[si]))
        else:
            ww, tt = pair[key]
            pair[key] = (ww + w, tt + w * float(p_state[si]))
    pair = {k: (w, t / w) for k, (w, t) in pair.items()}
    nv = na + nb
    x = np.zeros(nv, dtype=np.float64)

    def ev(v):
        ha = v[:na]
        hb = np.concatenate([[0.0], v[na:na + nb - 1]])
        b = v[-1]
        loss = 0.0
        gr = np.zeros(nv)
        he = np.zeros((nv, nv))
        for (ia, ib), (ww, pp) in pair.items():
            z = ha[ia] + hb[ib] + b
            q = float(expit(z))
            loss += ww * (-(pp * np.log(np.clip(q, 1e-15, 1 - 1e-15)) + (1 - pp) * np.log(np.clip(1 - q, 1e-15, 1 - 1e-15))))
            d = ww * (q - pp)
            c = ww * q * (1 - q)
            idx = [ia]
            if ib > 0:
                idx.append(na + ib - 1)
            idx.append(nv - 1)
            for aa in idx:
                gr[aa] += d
                for bb in idx:
                    he[aa, bb] += c
        return float(loss), gr, he

    for _ in range(200):
        loss, g, H = ev(x)
        if np.max(np.abs(g)) <= 1e-12:
            break
        step = np.linalg.pinv(H + 1e-12 * np.eye(nv), rcond=1e-12) @ g
        t = 1.0
        ok = False
        while t > 1e-12:
            xn = x - t * step
            ln, _, _ = ev(xn)
            if ln <= loss - 1e-4 * t * float(np.dot(g, step)):
                x = xn
                ok = True
                break
            t *= 0.5
        if not ok:
            raise ValueError("Independent population additive oracle solver failed")
    loss, g, _ = ev(x)
    if float(np.max(np.abs(g))) > 1e-8:
        raise ValueError("Independent population additive oracle solver did not converge")
    ha = x[:na]
    hb = np.concatenate([[0.0], x[na:na + nb - 1]])
    b = x[-1]
    return (
        {c: float(ha[i]) for c, i in ai.items()},
        {c: float(hb[i]) for c, i in bi.items()},
        float(b),
    )


def _independent_oracle(data: dict[str, Any], role: str) -> dict[str, Any]:
    rd = data["role_data"][role]
    s_idx = np.asarray([STATE_TO_IDX[tuple(int(x) for x in row)] for row in rd["latent"]], dtype=np.int64)
    ca_all = data["state_codes_a"]
    cb_all = data["state_codes_b"]
    base = "full_information" if data.get("regime") == "readout_underfit_control" else data["regime"]
    if base in ("temporal_full_resolution_control", "temporal_averaging_removes_interaction"):
        p_state = expit(STATES[:, 0] + STATES[:, 1] + 1.5 * STATES[:, 3])
    else:
        p_state = expit(STATES[:, 0] + STATES[:, 1] + _gamma(base) * STATES[:, 2] * STATES[:, 3])
    codelist_a = [ca_all[int(i)] for i in s_idx]
    codelist_b = [cb_all[int(i)] for i in s_idx]
    map_a: dict[Any, list[int]] = defaultdict(list)
    map_b: dict[Any, list[int]] = defaultdict(list)
    map_ab: dict[Any, list[int]] = defaultdict(list)
    for si in range(16):
        ca, cb = ca_all[si], cb_all[si]
        map_a[ca].append(si); map_b[cb].append(si); map_ab[(ca, cb)].append(si)
    pa = {k: float(np.mean(p_state[v])) for k, v in map_a.items()}
    pb = {k: float(np.mean(p_state[v])) for k, v in map_b.items()}
    pab = {k: float(np.mean(p_state[v])) for k, v in map_ab.items()}
    uni_pos = np.asarray([float(logit(np.clip(pa[ca], 1e-15, 1 - 1e-15))) for ca in codelist_a])
    int_pos = np.asarray([float(logit(np.clip(pab[(ca, cb)], 1e-15, 1 - 1e-15))) for ca, cb in zip(codelist_a, codelist_b)])
    ha_map, hb_map, bias = _solve_additive_population(ca_all, cb_all, p_state)
    add_pos = np.asarray([ha_map[ca] + hb_map[cb] + bias for ca, cb in zip(codelist_a, codelist_b)], dtype=np.float64)
    out = {}
    for name, pos in (("oracle_uni", uni_pos), ("oracle_add", add_pos), ("oracle_int", int_pos)):
        z = np.zeros((len(pos), 2), dtype=np.float64)
        z[:, 1] = pos
        out[name] = z
    return out


def _mean(vals: list[float]) -> float:
    return float(np.mean(np.asarray(vals, dtype=np.float64)))


def verify_and_replay(res: dict[str, Any], npz: dict[str, np.ndarray], *, freeze_sha_expected: str) -> dict[str, Any]:
    diffs: list[float] = []
    gate_checks = 0
    if res.get("schema_version") != "til1p_synthetic_results_v1":
        raise ValueError("Unexpected results schema_version")
    if res.get("freeze_document_sha256") != freeze_sha_expected:
        raise ValueError("Freeze document SHA mismatch")
    if res.get("seeds") != SEEDS:
        raise ValueError("Unexpected seeds list")
    if res.get("regimes") != REGIMES:
        raise ValueError("Unexpected regimes list")
    # Config contract checks.
    fitc = res.get("frozen_fit_config", {})
    for k, v in {"hidden_dim": 64, "epochs": 80, "lr": 1e-3, "weight_decay": 1e-3, "capacity_tol": 0.05, "residual_rank": 16}.items():
        if fitc.get(k) != v:
            raise ValueError(f"Frozen fit config mismatch {k}")
    ufit = res.get("frozen_underfit_config", {})
    for k, v in {"hidden_dim": 64, "epochs": 1, "lr": 1e-4, "weight_decay": 0.0, "capacity_tol": 0.05, "residual_rank": 16}.items():
        if ufit.get(k) != v:
            raise ValueError(f"Frozen underfit config mismatch {k}")
    if res.get("npz_manifest_sha256") != _npz_manifest_sha256(npz):
        raise ValueError("NPZ artifact manifest checksum mismatch")
    # Expected NPZ key set completeness.
    expected_keys: set[str] = set()
    for reg in REGIMES:
        for seed in SEEDS:
            pref = f"{reg}__s{seed}"
            for role, _n in ROLE_COUNTS:
                rk = ROLE_PREFIX[role]
                for fld in ("sample_id", "group_id", "environment_id", "target", "modality_a", "modality_b"):
                    expected_keys.add(f"{pref}__{rk}__{fld}")
            expected_keys.add(f"{pref}__latent_informative")
            expected_keys.add(f"{pref}__latent_nuisance")
            if reg == "matched_dimensionality_random_compression":
                expected_keys.add(f"{pref}__random_cols_A")
                expected_keys.add(f"{pref}__random_cols_B")
            for role in ("source_assess", "target_assess"):
                for oname in ("oracle_uni", "oracle_add", "oracle_int"):
                    expected_keys.add(f"{pref}__oracle__{oname}__{role}")
            for role in ("source_select", "source_assess", "target_assess"):
                for model in APPROVED_MODELS:
                    expected_keys.add(f"{pref}__pred__{role}__{model}")
            for model in ("unimodal_a", "unimodal_b", "int_erm", "add_joint", "add_cap", "lowrank_bilinear", "frozen_selected_add_plus_res"):
                expected_keys.add(f"{pref}__history__{model}")
    missing = sorted(expected_keys - set(npz.keys()))
    if missing:
        raise ValueError(f"Missing required NPZ keys: {missing[:8]}")
    extra = sorted(set(npz.keys()) - expected_keys)
    if extra:
        raise ValueError(f"Unexpected NPZ keys: {extra[:8]}")

    regimes_check = res.get("regimes_results", {})
    if set(regimes_check.keys()) != set(REGIMES):
        raise ValueError("Unexpected or missing regimes in results")
    agg_calc: dict[str, dict[str, Any]] = {}
    stored_gate_names = None
    for reg in REGIMES:
        rcfg = regimes_check[reg]
        ps = sorted(rcfg.get("per_seed", []), key=lambda x: int(x.get("seed", -999)))
        if [int(x["seed"]) for x in ps] != SEEDS:
            raise ValueError(f"Unexpected or missing seeds in {reg}")
        for pos, rec in enumerate(ps):
            seed = SEEDS[pos]
            pref = f"{reg}__s{seed}"
            data = _generate_independent(reg, seed)
            data["regime"] = reg
            for role, _n in ROLE_COUNTS:
                rk = ROLE_PREFIX[role]
                rd_exp = data["role_data"][role]
                rd = {
                    "sample_id": npz[f"{pref}__{rk}__sample_id"],
                    "group_id": npz[f"{pref}__{rk}__group_id"],
                    "environment_id": npz[f"{pref}__{rk}__environment_id"],
                    "target": npz[f"{pref}__{rk}__target"],
                    "modality_a": npz[f"{pref}__{rk}__modality_a"],
                    "modality_b": npz[f"{pref}__{rk}__modality_b"],
                }
                for fld in ("sample_id", "group_id", "environment_id"):
                    if not np.array_equal(rd[fld], rd_exp[fld]):
                        raise ValueError(f"Role identity mismatch {reg} s{seed} {role} {fld}")
                for fld in ("target", "modality_a", "modality_b"):
                    if not np.array_equal(rd[fld], rd_exp[fld]):
                        raise ValueError(f"Feature/label identity mismatch {reg} s{seed} {role} {fld}")
                if len(rd["sample_id"]) != dict(ROLE_COUNTS)[role]:
                    raise ValueError("Role sample count mismatch")
                vals = np.asarray(rd["modality_a"], dtype=np.float64)
                vals_b = np.asarray(rd["modality_b"], dtype=np.float64)
                if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(vals_b)):
                    raise ValueError(f"Non-finite features {reg} s{seed} {role}")
                if f"pred__source_assess__int_erm" in npz:
                    pass
            # Role group disjointness and environmental partition.
            gsets = {}
            for role, _n in ROLE_COUNTS:
                rk = ROLE_PREFIX[role]
                gsets[role] = set(npz[f"{pref}__{rk}__group_id"].tolist())
            roles = [r for r, _ in ROLE_COUNTS]
            for i in range(len(roles)):
                for j in range(i + 1, len(roles)):
                    if gsets[roles[i]] & gsets[roles[j]]:
                        raise ValueError(f"Group identity leakage across roles {reg} s{seed}: {roles[i]} {roles[j]}")
            # Latent arrays and feature reconstruction.
            if not np.array_equal(npz[f"{pref}__latent_informative"], data["latent"]):
                raise ValueError(f"Synthetic latent identity mismatch {reg} s{seed}")
            if not np.array_equal(npz[f"{pref}__latent_nuisance"], data["nuisance"]):
                raise ValueError(f"Synthetic nuisance latent identity mismatch {reg} s{seed}")
            if reg == "matched_dimensionality_random_compression":
                if not np.array_equal(npz[f"{pref}__random_cols_A"], data["random_cols"][0]) or not np.array_equal(npz[f"{pref}__random_cols_B"], data["random_cols"][1]):
                    raise ValueError(f"Random compression indices mismatch {reg} s{seed}")
            # Oracle logits: stored metrics and independent latent-based oracle recomputation.
            oracle_stored: dict[str, dict[str, np.ndarray]] = {"source_assess": {}, "target_assess": {}}
            for role in ("source_assess", "target_assess"):
                rd_exp = data["role_data"][role]
                for name in ("oracle_uni", "oracle_add", "oracle_int"):
                    k = f"{pref}__oracle__{name}__{role}"
                    z = np.asarray(npz[k], dtype=np.float64)
                    if z.shape != (len(rd_exp["target"]), 2) or not np.all(np.isfinite(z)):
                        raise ValueError(f"Non-finite/wrong oracle logits {k}")
                    if np.max(np.abs(z[:, 0])) > 1e-12:
                        raise ValueError(f"Oracle class-0 logit not zero {k}")
                    oracle_stored[role][name] = z
            oracle_independent = {role: _independent_oracle(data, role) for role in ("source_assess", "target_assess")}
            for role in ("source_assess", "target_assess"):
                rd_exp = data["role_data"][role]
                for name in ("oracle_uni", "oracle_add", "oracle_int"):
                    # Compare independent oracle predictions to stored oracle logits (should match analytic optimum).
                    d_log = float(np.max(np.abs(oracle_independent[role][name] - oracle_stored[role][name])))
                    diffs.append(d_log)
                    if d_log > 1e-5:
                        raise ValueError(f"Oracle logits mismatch {reg} s{seed} {role} {name}: {d_log}")
                    m_ind = _metrics(oracle_stored[role][name], rd_exp["target"], rd_exp["group_id"])
                    m_ind2 = _metrics(oracle_independent[role][name], rd_exp["target"], rd_exp["group_id"])
                    saved_m = rec["metrics"]["oracle"][role][name]
                    for mk in METRIC_KEYS:
                        if mk not in saved_m:
                            raise ValueError(f"Missing oracle metric {reg}.s{seed}.{role}.{name}.{mk}")
                        _check_close(m_ind[mk], saved_m[mk], f"{reg}.s{seed}.oracle_stored.{role}.{name}.{mk}", TOL, diffs)
                        # Discrete argmax metrics can flip on exact zero-logit ties under 1e-11 independent linear-algebra differences;
                        # continuous oracle risk metrics must agree independently, and stored logits already agree within 1e-5 above.
                        if mk not in ("bacc", "macro_f1"):
                            _check_close(m_ind2[mk], saved_m[mk], f"{reg}.s{seed}.oracle_indep.{role}.{name}.{mk}", TOL, diffs)
                # Oracle decomposition stored
                do = _decomp(
                    _metrics(oracle_stored[role]["oracle_uni"], rd_exp["target"], rd_exp["group_id"]),
                    _metrics(oracle_stored[role]["oracle_add"], rd_exp["target"], rd_exp["group_id"]),
                    _metrics(oracle_stored[role]["oracle_int"], rd_exp["target"], rd_exp["group_id"]),
                )
                saved_d = rec["decomposition"]["oracle"][role]
                for k in ("R_uni", "R_add", "R_int", "U", "I", "M"):
                    _check_close(do[k], saved_d[k], f"{reg}.s{seed}.oracle_decomp.{role}.{k}", TOL, diffs)
                if abs(do["M"] - (do["U"] + do["I"])) > TOL_IDENTITY:
                    raise ValueError("Oracle decomposition identity failed")
            # Learned source_select predictions/metrics and comparator selection.
            sel_rd = data["role_data"]["source_select"]
            sel_nll = {}
            for model in APPROVED_MODELS:
                k = f"{pref}__pred__source_select__{model}"
                arr = np.asarray(npz[k], dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite learned logits {reg} s{seed} source_select {model}")
                if arr.shape != (len(sel_rd["target"]), 2):
                    raise ValueError(f"Learned logits shape mismatch {reg} s{seed} source_select {model}")
                sel_nll[model] = _metrics(arr, sel_rd["target"], sel_rd["group_id"])["nll_unclipped_group_macro"]
            calc_uni = min(["unimodal_a", "unimodal_b"], key=lambda m: sel_nll[m])
            calc_add = min(["add_indep", "add_joint", "add_cap"], key=lambda m: sel_nll[m])
            if rec.get("selected_uni") != calc_uni or rec.get("selected_add") != calc_add:
                raise ValueError(f"Comparator selection mismatch {reg} s{seed}: stored ({rec.get('selected_uni')},{rec.get('selected_add')}) vs ({calc_uni},{calc_add})")
            if rec.get("frozen_base_name") != calc_add:
                raise ValueError(f"Frozen residual base mismatch {reg} s{seed}")
            saved_sel_nll = rec.get("source_select_nll_group_macro", {})
            for model in APPROVED_MODELS:
                _check_close(sel_nll[model], saved_sel_nll[model], f"{reg}.s{seed}.sel_nll.{model}", TOL, diffs)
            cap = rec.get("capacity", {})
            if float(cap.get("add_cap", {}).get("relative_param_difference", 1.0)) > 0.05:
                raise ValueError("Capacity contract add_cap > 5%")
            if float(cap.get("lowrank_bilinear", {}).get("relative_param_difference", 1.0)) > 0.05:
                raise ValueError("Capacity contract lowrank > 5%")
            if cap.get("frozen_selected_add_plus_res", {}).get("base_model") != calc_add:
                raise ValueError("Frozen base capacity mismatch")
            if not bool(cap.get("frozen_selected_add_plus_res", {}).get("base_params_frozen", False)):
                raise ValueError("Frozen base not marked frozen")
            if any("mro" in k.lower() for k in rec.get("param_counts", {})):
                raise ValueError("Unapproved MRO model present")
            # Learned role metrics/decompositions sa/ta.
            learned_metrics_computed: dict[str, dict[str, dict[str, float]]] = {}
            for role in ("source_assess", "target_assess"):
                rd_exp = data["role_data"][role]
                learned_metrics_computed[role] = {}
                for model in APPROVED_MODELS:
                    k = f"{pref}__pred__{role}__{model}"
                    arr = np.asarray(npz[k], dtype=np.float64)
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"Non-finite learned logits {reg} s{seed} {role} {model}")
                    if arr.shape != (len(rd_exp["target"]), 2):
                        raise ValueError(f"Learned logits shape mismatch {reg} s{seed} {role} {model}")
                    mm = _metrics(arr, rd_exp["target"], rd_exp["group_id"])
                    learned_metrics_computed[role][model] = mm
                    saved_m = rec["metrics"]["learned"][role][model]
                    for mk in METRIC_KEYS:
                        if mk not in saved_m:
                            raise ValueError(f"Missing learned metric {reg}.s{seed}.{role}.{model}.{mk}")
                        _check_close(mm[mk], saved_m[mk], f"{reg}.s{seed}.learned.{role}.{model}.{mk}", TOL, diffs)
                dl = _decomp(
                    learned_metrics_computed[role][calc_uni],
                    learned_metrics_computed[role][calc_add],
                    learned_metrics_computed[role]["int_erm"],
                )
                saved_d = rec["decomposition"]["learned"][role]
                for k in ("R_uni", "R_add", "R_int", "U", "I", "M"):
                    _check_close(dl[k], saved_d[k], f"{reg}.s{seed}.learned_decomp.{role}.{k}", TOL, diffs)
                if abs(dl["M"] - (dl["U"] + dl["I"])) > TOL_IDENTITY:
                    raise ValueError("Learned decomposition identity failed")
                alt = rec.get("alternative_interaction_readouts", {}).get("learned", {}).get(role)
                if alt is None:
                    raise ValueError(f"Missing alternative interaction readouts {reg} s{seed} {role}")
                ra = learned_metrics_computed[role][calc_add]["nll_unclipped_group_macro"]
                i_lr = ra - learned_metrics_computed[role]["lowrank_bilinear"]["nll_unclipped_group_macro"]
                i_res = ra - learned_metrics_computed[role]["frozen_selected_add_plus_res"]["nll_unclipped_group_macro"]
                _check_close(i_lr, alt["I_lowrank"], f"{reg}.s{seed}.alt.I_lowrank.{role}", TOL, diffs)
                _check_close(i_res, alt["I_residual"], f"{reg}.s{seed}.alt.I_residual.{role}", TOL, diffs)
        # Aggregate and gates recomputed.
        agg: dict[str, Any] = {}
        for kind in ("oracle", "learned"):
            for role in ("source_assess", "target_assess"):
                I_vals = [float(r["decomposition"][kind][role]["I"]) for r in ps]
                U_vals = [float(r["decomposition"][kind][role]["U"]) for r in ps]
                M_vals = [float(r["decomposition"][kind][role]["M"]) for r in ps]
                agg[f"{kind}_{role}"] = {
                    "U": _mean(U_vals), "I": _mean(I_vals), "M": _mean(M_vals),
                    "I_per_seed": I_vals, "U_per_seed": U_vals,
                }
        agg["n_positive_learned_I_src"] = int(sum(v > 0 for v in agg["learned_source_assess"]["I_per_seed"]))
        agg["n_positive_learned_I_tgt"] = int(sum(v > 0 for v in agg["learned_target_assess"]["I_per_seed"]))
        saved_agg = rcfg.get("aggregate", {})
        for key, blk in agg.items():
            if key.startswith("n_positive"):
                if int(saved_agg.get(key, -1)) != int(blk):
                    raise ValueError(f"Aggregate count mismatch {reg}.{key}")
                continue
            saved_blk = saved_agg.get(key, {})
            for k in ("U", "I", "M"):
                _check_close(blk[k], saved_blk[k], f"{reg}.agg.{key}.{k}", TOL, diffs)
            for k in ("I_per_seed", "U_per_seed"):
                if len(saved_blk.get(k, [])) != len(blk[k]):
                    raise ValueError(f"Aggregate per-seed length mismatch {reg}.{key}.{k}")
                for i, val in enumerate(blk[k]):
                    _check_close(val, saved_blk[k][i], f"{reg}.agg.{key}.{k}[{i}]", TOL, diffs)
        agg_calc[reg] = agg
    # Independent gate recomputation (must mirror frozen criteria exactly; operations use computed values).
    def rr(reg, kind, role):
        return agg_calc[reg][f"{kind}_{role}"]
    def ips(reg): return [r for r in sorted(regimes_check[reg]["per_seed"], key=lambda x: int(x["seed"]))]
    def vals(reg, kind, role, metric):
        return [float(r["decomposition"][kind][role][metric]) for r in ips(reg)]
    gates: dict[str, bool] = {}
    gates["G1_structural_finite_integrity"] = True  # all structural/finite/capacity/identity checks raised above
    ps = ips("additive_only_control")
    gates["G2_additive_only_negative_control"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in ps for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and abs(rr("additive_only_control", "learned", "source_assess")["I"]) <= 0.03
        and abs(rr("additive_only_control", "learned", "target_assess")["I"]) <= 0.03
        and rr("additive_only_control", "learned", "source_assess")["U"] >= 0.05
    )
    psf, psp = ips("full_information"), ips("interaction_preserving_compression")
    gates["G3_preserve_equiv_full"] = bool(
        max(abs(float(rf["decomposition"]["oracle"][role][k]) - float(rp["decomposition"]["oracle"][role][k]))
            for rf, rp in zip(psf, psp) for role in ("source_assess", "target_assess") for k in ("U", "I", "M")) <= TOL_ORACLE
        and rr("full_information", "learned", "source_assess")["I"] >= 0.05
        and rr("full_information", "learned", "target_assess")["I"] >= 0.05
        and rr("interaction_preserving_compression", "learned", "source_assess")["I"] >= 0.05
        and rr("interaction_preserving_compression", "learned", "target_assess")["I"] >= 0.05
        and abs(rr("full_information", "learned", "source_assess")["I"] - rr("interaction_preserving_compression", "learned", "source_assess")["I"]) <= 0.08
        and abs(rr("full_information", "learned", "target_assess")["I"] - rr("interaction_preserving_compression", "learned", "target_assess")["I"]) <= 0.08
    )
    psd = ips("unimodal_sufficient_interaction_destroying_compression")
    gates["G4_unimodal_sufficient_interaction_destroying_compression"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in psd for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and max(abs(float(rd["decomposition"]["oracle"][role]["U"]) - float(rf["decomposition"]["oracle"][role]["U"])) for rd, rf in zip(psd, psf) for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["I"] <= 0.03
        and rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["I"] <= 0.03
        and abs(rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["U"] - rr("interaction_preserving_compression", "learned", "source_assess")["U"]) <= 0.05
        and abs(rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["U"] - rr("interaction_preserving_compression", "learned", "target_assess")["U"]) <= 0.05
        and (rr("interaction_preserving_compression", "learned", "source_assess")["I"] - rr("unimodal_sufficient_interaction_destroying_compression", "learned", "source_assess")["I"]) >= 0.05
        and (rr("interaction_preserving_compression", "learned", "target_assess")["I"] - rr("unimodal_sufficient_interaction_destroying_compression", "learned", "target_assess")["I"]) >= 0.05
    )
    psr = ips("matched_dimensionality_random_compression")
    gates["G5_matched_dimensionality_random_compression"] = bool(
        all(r["feature_dims"]["a"] == 2 and r["feature_dims"]["b"] == 2 for r in psr)
        and all(len(set(r["random_cols_A"])) == 2 and len(set(r["random_cols_B"])) == 2 for r in psr)
        and (rr("interaction_preserving_compression", "oracle", "source_assess")["I"] - rr("matched_dimensionality_random_compression", "oracle", "source_assess")["I"]) >= 0.05
        and (rr("interaction_preserving_compression", "oracle", "target_assess")["I"] - rr("matched_dimensionality_random_compression", "oracle", "target_assess")["I"]) >= 0.05
        and (rr("interaction_preserving_compression", "learned", "source_assess")["I"] - rr("matched_dimensionality_random_compression", "learned", "source_assess")["I"]) >= 0.05
        and (rr("interaction_preserving_compression", "learned", "target_assess")["I"] - rr("matched_dimensionality_random_compression", "learned", "target_assess")["I"]) >= 0.05
        and abs(rr("matched_dimensionality_random_compression", "learned", "source_assess")["I"] - rr("matched_dimensionality_random_compression", "oracle", "source_assess")["I"]) <= 0.10
        and abs(rr("matched_dimensionality_random_compression", "learned", "target_assess")["I"] - rr("matched_dimensionality_random_compression", "oracle", "target_assess")["I"]) <= 0.10
    )
    psta, pstf = ips("temporal_averaging_removes_interaction"), ips("temporal_full_resolution_control")
    gates["G6_temporal_averaging_removes_interaction"] = bool(
        rr("temporal_full_resolution_control", "oracle", "source_assess")["I"] >= 0.10
        and rr("temporal_full_resolution_control", "oracle", "target_assess")["I"] >= 0.10
        and max(abs(float(r["decomposition"]["oracle"][role]["I"])) for r in psta for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and max(abs(float(ra["decomposition"]["oracle"][role]["U"]) - float(rf["decomposition"]["oracle"][role]["U"])) for ra, rf in zip(psta, pstf) for role in ("source_assess", "target_assess")) <= TOL_ORACLE
        and rr("temporal_full_resolution_control", "learned", "source_assess")["I"] >= 0.05
        and rr("temporal_full_resolution_control", "learned", "target_assess")["I"] >= 0.05
        and abs(rr("temporal_averaging_removes_interaction", "learned", "source_assess")["I"]) <= 0.03
        and abs(rr("temporal_averaging_removes_interaction", "learned", "target_assess")["I"]) <= 0.03
        and abs(rr("temporal_averaging_removes_interaction", "learned", "source_assess")["U"] - rr("temporal_full_resolution_control", "learned", "source_assess")["U"]) <= 0.08
        and abs(rr("temporal_averaging_removes_interaction", "learned", "target_assess")["U"] - rr("temporal_full_resolution_control", "learned", "target_assess")["U"]) <= 0.08
        and (rr("temporal_full_resolution_control", "learned", "source_assess")["I"] - rr("temporal_averaging_removes_interaction", "learned", "source_assess")["I"]) >= 0.05
        and (rr("temporal_full_resolution_control", "learned", "target_assess")["I"] - rr("temporal_averaging_removes_interaction", "learned", "target_assess")["I"]) >= 0.05
    )
    ags, agst = rr("stable_interaction_positive_control", "learned", "source_assess"), rr("stable_interaction_positive_control", "learned", "target_assess")
    gates["G7_stable_interaction_positive_control"] = bool(
        rr("stable_interaction_positive_control", "oracle", "source_assess")["I"] >= 0.10
        and rr("stable_interaction_positive_control", "oracle", "target_assess")["I"] >= 0.10
        and ags["I"] >= 0.05 and agst["I"] >= 0.05
        and sum(x > 0 for x in ags["I_per_seed"]) >= 4
        and sum(x > 0 for x in agst["I_per_seed"]) >= 4
    )
    psu = ips("unimodal_information_loss_control")
    gates["G8_unimodal_information_loss_control"] = bool(
        max(abs(float(r["decomposition"]["oracle"][role][k])) for r in psu for role in ("source_assess", "target_assess") for k in ("U", "I", "M")) <= TOL_ORACLE
        and abs(rr("unimodal_information_loss_control", "learned", "source_assess")["U"]) <= 0.03
        and abs(rr("unimodal_information_loss_control", "learned", "source_assess")["I"]) <= 0.03
        and abs(rr("unimodal_information_loss_control", "learned", "source_assess")["M"]) <= 0.05
        and abs(rr("unimodal_information_loss_control", "learned", "target_assess")["U"]) <= 0.03
        and abs(rr("unimodal_information_loss_control", "learned", "target_assess")["I"]) <= 0.03
        and abs(rr("unimodal_information_loss_control", "learned", "target_assess")["M"]) <= 0.05
    )
    gates["G9_readout_underfit_control"] = bool(
        rr("full_information", "oracle", "source_assess")["I"] >= 0.10
        and abs(rr("readout_underfit_control", "learned", "source_assess")["I"]) <= 0.03
        and rr("full_information", "learned", "source_assess")["I"] >= 0.05
        and (rr("full_information", "learned", "source_assess")["I"] - rr("readout_underfit_control", "learned", "source_assess")["I"]) >= 0.05
    )
    g10_bad = []
    for reg in NON_UNDERFIT_REGIMES:
        for role in ("source_assess", "target_assess"):
            d = abs(rr(reg, "learned", role)["I"] - rr(reg, "oracle", role)["I"])
            if d > 0.12:
                g10_bad.append({"regime": reg, "role": role, "abs_diff": d})
    gates["G10_general_learned_oracle_agreement"] = bool(len(g10_bad) == 0)
    saved_gates = res.get("gates", {})
    if set(saved_gates.keys()) != set(gates.keys()):
        raise ValueError("Unexpected or missing gate keys")
    for k, v in gates.items():
        if bool(saved_gates[k]) != bool(v):
            raise ValueError(f"Gate decision mismatch {reg}: {k}: stored {saved_gates[k]} vs {v}")
        gate_checks += 1
    exp_all = bool(all(gates.values()))
    if bool(res.get("all_gates_passed")) != exp_all:
        raise ValueError("Top-level all_gates_passed mismatch")
    gate_checks += 1
    return {
        "schema_version": "til1p_synthetic_replay_receipt_v1",
        "status": "VERIFIED" if exp_all else "GATES_FAILED",
        "all_gates_passed": exp_all,
        "n_value_checks": int(len(diffs)),
        "n_gate_checks": int(gate_checks),
        "max_abs_diff": float(max(diffs)) if diffs else 0.0,
        "tolerance": TOL,
        "freeze_document_sha256": freeze_sha_expected,
        "npz_manifest_sha256": _npz_manifest_sha256(npz),
        "n_npz_keys": int(len(npz)),
        "g10_violations": g10_bad,
        "gates": gates,
    }


def main() -> None:
    res = json.loads(PRIVATE_JSON.read_text(encoding="utf-8"))
    with np.load(PRIVATE_NPZ, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    freeze_sha = _sha256_file(FREEZE_PATH)
    receipt = verify_and_replay(res, npz, freeze_sha_expected=freeze_sha)
    receipt["input_sha256"] = {
        "til1p_synthetic_results_v1.json": _sha256_file(PRIVATE_JSON),
        "til1p_synthetic_private_v1.npz": _sha256_file(PRIVATE_NPZ),
        "TIL_1P_SYNTHETIC_PRE_SCORE_PROTOCOL_FREEZE.md": freeze_sha,
    }
    REPLAY_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPLAY_RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    if receipt["status"] != "VERIFIED":
        raise SystemExit("Independent synthetic replay found failed gates")


if __name__ == "__main__":
    main()
