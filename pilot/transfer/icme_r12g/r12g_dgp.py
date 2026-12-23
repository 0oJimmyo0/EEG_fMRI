#!/usr/bin/env python3
"""ICME-R12G synthetic feature/target generators, Task 2 target DGPs and Task 3 generators."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import lfilter

import r12g_common as rc
import r12g_engine as eng


def generate_features_general(spec: Mapping[str, Any], seed: int, P_total: int, T: int = 120) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & ((1 << 63) - 1))
    p = int(spec["p"]); phi = float(spec["phi_x"]); kind = spec["spectrum"]
    rf = float(spec["rho_feat"]) if kind == "powerlaw" else 0.0
    bt = 20 if phi > 0.0 else 0; bf = 20 if rf > 0.0 else 0
    E = rng.standard_normal((int(P_total), T + bt, p + bf))
    if phi > 0.0:
        E = lfilter([math.sqrt(max(1.0 - phi * phi, 0.0))], [1.0, -float(phi)], E, axis=1)
    if rf > 0.0:
        E = lfilter([math.sqrt(max(1.0 - rf * rf, 0.0))], [1.0, -float(rf)], E, axis=2)
    X = E[:, bt:, bf:]
    if kind == "spike":
        rk = int(spec.get("spike_rank", 0))
        if rk > 0:
            Fr = rng.standard_normal((int(P_total), T + bt, rk))
            if phi > 0.0:
                Fr = lfilter([math.sqrt(max(1.0 - phi * phi, 0.0))], [1.0, -float(phi)], Fr, axis=1)
            F = Fr[:, bt:, :]
            A = rng.standard_normal((p, rk)); A /= np.linalg.norm(A, axis=0, keepdims=True)
            strengths = float(spec.get("spike_strength", 0.0)) * (0.5 ** np.arange(rk))
            X = X + np.einsum("ptk,jk->ptj", F, A * np.sqrt(strengths)[None, :])
    elif kind not in ("iso", "powerlaw"):
        raise ValueError(f"unknown spectrum {kind}")
    if float(spec.get("shift", 0.0)) > 0.0:
        X = X + rng.normal(0.0, float(spec["shift"]), size=(int(P_total), 1, p))
    return np.asarray(X, dtype=np.float64)


def _ar1_noise(rng, shape_ptq, phi: float, burn: int = 20):
    raw = rng.standard_normal(shape_ptq[:1] + (shape_ptq[1] + burn,) + shape_ptq[2:])
    if abs(phi) > 1e-15:
        b = math.sqrt(max(1.0 - phi * phi, 0.0))
        out = lfilter([b], [1.0, -float(phi)], raw, axis=1)[:, burn:, :]
    else:
        out = raw[:, burn:, :]
    return np.asarray(out, dtype=np.float64)


def task2_target_params(dgp: str, design_idx: int) -> dict[str, Any]:
    """Deterministic design-level parameters shared by reference/test/surrogate draws."""
    if dgp == "participant_hetero":
        rng = np.random.default_rng(rc.hash_u64(f"r12g-t2-params|participant_hetero|{design_idx}") & ((1 << 63) - 1))
        P = rc.TRAIN_POOL_R12F + rc.EVAL_R12F
        z = rng.standard_normal(P)
        scales = np.clip(np.exp(0.35 * z), 0.5, 2.2)
        phis = rng.uniform(-0.2, 0.85, size=P)
        means = rng.normal(0.0, 0.30, size=(P, rc.Q_ROIS))
        return {"scales": scales, "phis": phis, "means": means}
    if dgp == "distribution_shift":
        return {"train_phi": 0.35, "eval_phi": 0.85, "train_scale": 1.0, "eval_scale": math.sqrt(2.0)}
    if dgp == "ar1":
        return {"phi": 0.7}
    if dgp == "ma2":
        return {"theta1": 0.9, "theta2": -0.8}
    if dgp == "iid":
        return {}
    raise ValueError(dgp)


def sample_targets_t2(dgp: str, design_idx: int, seed_u64: int,
                      P_train: int = rc.TRAIN_POOL_R12F, P_eval: int = rc.EVAL_R12F,
                      T: int = eng.FRAMES_DEFAULT, q: int = eng.Q_ROIS_DEFAULT):
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    P = P_train + P_eval
    params = task2_target_params(dgp, design_idx)
    if dgp == "iid":
        Y = rng.standard_normal((P, T, q))
    elif dgp == "ar1":
        Y = _ar1_noise(rng, (P, T, q), params["phi"])
    elif dgp == "ma2":
        t1, t2 = params["theta1"], params["theta2"]
        g0 = 1.0 + t1 * t1 + t2 * t2
        raw = rng.standard_normal((P, T + 2, q))
        Y = lfilter([1.0 / math.sqrt(g0), t1 / math.sqrt(g0), t2 / math.sqrt(g0)], [1.0], raw, axis=1)[:, 2:, :]
    elif dgp == "participant_hetero":
        scales = params["scales"]; phis = params["phis"]; means = params["means"]
        Y = np.empty((P, T, q), dtype=np.float64)
        for p in range(P):
            n = _ar1_noise(rng, (1, T, q), float(phis[p]))[0]
            Y[p] = float(scales[p]) * n + means[p][None, :]
    elif dgp == "distribution_shift":
        tr = _ar1_noise(rng, (P_train, T, q), params["train_phi"]) * params["train_scale"]
        ev = _ar1_noise(rng, (P_eval, T, q), params["eval_phi"]) * params["eval_scale"]
        Y = np.concatenate([tr, ev], axis=0)
    else:
        raise ValueError(dgp)
    return np.asarray(Y[:P_train], dtype=np.float64), np.asarray(Y[P_train:], dtype=np.float64)


def target_blocks_t2(dgp: str, design_idx: int, layout: Mapping[str, Any],
                     P_train: int = rc.TRAIN_POOL_R12F, P_eval: int = rc.EVAL_R12F,
                     T: int = eng.FRAMES_DEFAULT, q: int = eng.Q_ROIS_DEFAULT):
    """Return train/eval covariance blocks in R12F union coordinates and optional mean arrays."""
    params = task2_target_params(dgp, design_idx)
    P = P_train + P_eval
    if dgp == "iid":
        R_by = {p: np.eye(T) for p in range(P)}
    elif dgp == "ar1":
        R = eng.ar1_cov_time(params["phi"], T)
        R_by = {p: R for p in range(P)}
    elif dgp == "ma2":
        R = eng.ma2_cov_time(params["theta1"], params["theta2"], T)
        R_by = {p: R for p in range(P)}
    elif dgp == "participant_hetero":
        R_by = {}
        for p in range(P):
            R_by[p] = float(params["scales"][p] ** 2) * eng.ar1_cov_time(float(params["phis"][p]), T)
    elif dgp == "distribution_shift":
        Rt = float(params["train_scale"] ** 2) * eng.ar1_cov_time(params["train_phi"], T)
        Re = float(params["eval_scale"] ** 2) * eng.ar1_cov_time(params["eval_phi"], T)
        R_by = {}
        for p in range(P_train):
            R_by[p] = Rt
        for j in range(P_eval):
            R_by[P_train + j] = Re
    else:
        raise ValueError(dgp)
    train_blocks = eng.build_union_blocks_r12f(layout, {p: R_by[p] for p in range(P_train)})
    eval_blocks = eng.build_eval_blocks_r12f([R_by[P_train + j] for j in range(P_eval)], T=T)
    mu_y = None; mu_e = None
    if dgp == "participant_hetero":
        means = params["means"]
        N = int(layout["N"])
        mu_y = np.zeros((N, q), dtype=np.float64)
        for pid, b in layout["blocks"].items():
            st, en = int(b["start"]), int(b["end"])
            mu_y[st:en, :] = means[pid][None, :]
        mu_e = np.zeros((P_eval * T, q), dtype=np.float64)
        for j in range(P_eval):
            mu_e[j * T:(j + 1) * T, :] = means[P_train + j][None, :]
    return train_blocks, eval_blocks, mu_y, mu_e


def sample_targets_general(dgp: str, seed_u64: int, P_train: int, P_eval: int,
                           T: int = eng.FRAMES_DEFAULT, q: int = eng.Q_ROIS_DEFAULT,
                           phi: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Simple general synthetic target generator for Task 3 transferability checks."""
    rng = np.random.default_rng(int(seed_u64) & ((1 << 63) - 1))
    P = P_train + P_eval
    if dgp == "iid":
        Y = rng.standard_normal((P, T, q))
    elif dgp == "ar1":
        Y = _ar1_noise(rng, (P, T, q), phi)
    elif dgp == "ma2":
        t1, t2 = 0.9, -0.8; g0 = 1 + t1 * t1 + t2 * t2
        raw = rng.standard_normal((P, T + 2, q))
        Y = lfilter([1.0 / math.sqrt(g0), t1 / math.sqrt(g0), t2 / math.sqrt(g0)], [1.0], raw, axis=1)[:, 2:, :]
    else:
        raise ValueError(dgp)
    return np.asarray(Y[:P_train], dtype=np.float64), np.asarray(Y[P_train:], dtype=np.float64)


def target_cov_time(dgp: str, T: int = 120, phi: float = 0.7) -> np.ndarray:
    if dgp == "iid":
        return np.eye(T)
    if dgp == "ar1":
        return eng.ar1_cov_time(phi, T)
    if dgp == "ma2":
        return eng.ma2_cov_time(0.9, -0.8, T)
    raise ValueError(dgp)


# ---------------- Task 3 generalized full-grid manifests/layouts ----------------

def t3_universe_core_indices(config: Mapping[str, Any], universe_u: int) -> list[int]:
    pool = int(config["universe_pool"]); un = int(config["universe_n"])
    all_idx = list(range(pool))
    if un == pool:
        return all_idx
    if un != pool - 1:
        raise ValueError("supported universe sizes are pool or pool-1")
    return [x for x in all_idx if x != int(universe_u) % pool]


def make_t3_manifest(config: Mapping[str, Any], design_idx: int, universe_u: int) -> dict[str, Any]:
    """Shared allocation manifest for Task 3 configs; exact across representations/arms."""
    un = int(config["universe_n"])
    base = rc.hash_u64(f"r12g-t3-manifest|{config['name']}|{design_idx}|{universe_u}")
    rng = np.random.default_rng(base & ((1 << 63) - 1))
    order = [int(x) for x in rng.permutation(un)]
    allocs = {}
    for label, L in config["allocs"].items():
        npart = int(str(label)[1:])
        if npart > un:
            raise ValueError("allocation exceeds universe participants")
        pids = sorted(order[:npart])
        offs = {}
        maxoff = 120 - int(L)
        r_off = np.random.default_rng(rc.hash_u64(f"r12g-t3-off|{config['name']}|{design_idx}|{universe_u}|{label}") & ((1 << 63) - 1))
        for pid in pids:
            offs[pid] = int(r_off.integers(0, maxoff + 1)) if maxoff > 0 else 0
        # folds on local sorted slots 0..npart-1
        r_f = np.random.default_rng(rc.hash_u64(f"r12g-t3-fold|{config['name']}|{design_idx}|{universe_u}|{label}") & ((1 << 63) - 1))
        perm = [int(x) for x in r_f.permutation(npart)]
        ch = npart // 3
        folds = []
        for k in range(3):
            val = sorted(perm[k * ch:(k + 1) * ch])
            fit = sorted(set(range(npart)) - set(val))
            folds.append({"inner_fold": k, "fit_slots": fit, "validation_slots": val})
        allocs[label] = {"label": label, "n_participants": npart, "length": int(L),
                         "pids": pids, "offsets": offs, "folds": folds}
    return {"config": config["name"], "design": int(design_idx), "universe": int(universe_u),
            "universe_n": un, "allocs": allocs}


def t3_segments(X_core: np.ndarray, Y_core: np.ndarray, manifest: Mapping[str, Any], label: str,
                Y_override: np.ndarray | None = None):
    """Build local X/Y segment dicts and folds for allocation label."""
    a = manifest["allocs"][label]
    L = int(a["length"]); pids = list(a["pids"])
    Xseg = {}; Yseg = {}
    for slot, pid in enumerate(pids):
        off = int(a["offsets"][pid])
        Xseg[slot] = np.asarray(X_core[pid, off:off + L, :], dtype=np.float64)
        src = Y_core if Y_override is None else Y_override
        Yseg[slot] = np.asarray(src[pid, off:off + L, :], dtype=np.float64)
    return Xseg, Yseg, a["folds"], pids


def t3_full_grid_index(pids: Sequence[int], offsets: Mapping[int, int], L: int, T: int = 120) -> np.ndarray:
    idx = []
    for pid in pids:
        off = int(offsets[pid])
        idx.extend((int(pid) * T + np.arange(off, off + L)).tolist())
    return np.asarray(idx, dtype=np.int64)


def t3_full_grid_blocks(P_universe: int, R_by_participant: Sequence[np.ndarray], T: int = 120):
    blocks = []
    for p in range(int(P_universe)):
        blocks.append((p * T, (p + 1) * T, np.asarray(R_by_participant[p], dtype=np.float64)))
    return blocks


def t3_embed_allocation_operator(Lloc: np.ndarray, idx: np.ndarray, m: int, N: int):
    Lfull = np.zeros((m, N), dtype=np.float64)
    Lfull[:, idx] = Lloc
    Qloc = (Lloc.T @ Lloc) / float(m)
    Qfull = np.zeros((N, N), dtype=np.float64)
    Qfull[np.ix_(idx, idx)] = Qloc
    return Lfull, Qfull
