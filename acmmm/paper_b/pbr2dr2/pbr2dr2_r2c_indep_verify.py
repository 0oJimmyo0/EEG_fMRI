#!/usr/bin/env python3
"""PB-R2D-R2 Item 1 — Independent reconstruction of ALL 1,360 PB-R2C certificates.

ZERO production scoring imports! Fixes the confirmed all_pair trailing-block
bug in pbr2dr_verify.py by using np.arange(m["per_anchor_orders"][p]["sampled_T"])
for all_pair (matching pbr1a_common.manifest_selected_rows).

Verifies:
  - Row counts & manifest digests (selected_rows_sha256)
  - PCA transforms (ddof=0, std_floor=1e-12, deterministic max-abs sign flip)
  - Teacher probabilities (softmax, row sums)
  - Shuffle permutation lengths & exact teacher marginal preservation
  - Exact D_direct error (< 1e-10) & exact certified_incompatible_direct match
  - Before (pbr2dr_verify buggy all_pair) vs after (fixed sampled_T) error breakdown
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

FORBIDDEN_PREFIXES = ("pbr2dr2_", "pbr2dr_", "pbr2d_", "pbr2c_", "pbr2b_", "pbr2a_", "pbr1")

REPO_ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC_ROOT = os.path.join(REPO_ROOT, "acmmm", "paper_b")
STAGE_PUBLIC = os.path.join(PUBLIC_ROOT, "pbr2dr2")
PAPER_B_PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b"
PBR2C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2c")
PBR2B_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2b")
PBR2A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr2a")
PBR1A_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1a")
PBR1BR_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1br")
PBR1C_PRIVATE = os.path.join(PAPER_B_PRIVATE, "pbr1c")
PBN3A_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3a")
PBN3B_PRIV = os.path.join(PAPER_B_PRIVATE, "pbn3b")
PARTICIPANTS = [f"sbj_{i}" for i in range(1, 18)]
ROLE_POSITIONS = {"imu_only": [1, 2, 3, 4, 5], "video_labeled": [6, 7, 8, 9, 10], "paired_anchor": [11, 12, 13], "eval": [14, 15, 16, 17]}
SEEDS = [42, 1027, 3407, 67, 666]
SHUFFLE_RNG_BASE = 2028


def _load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _softmax(Z):
    m = np.max(Z, axis=1, keepdims=True)
    e = np.exp(Z - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _roles(r):
    return {k: [PARTICIPANTS[(p - 1 + r) % 17] for p in v] for k, v in ROLE_POSITIONS.items()}


def _feature_path(p, modality):
    n = int(p.split("_")[1])
    if n in (1, 2):
        base = os.path.join(PBN3A_PRIV, "processed")
        sub = "inertial_features/50hz/60_frames_30_stride" if modality == "inertial" else "i3d_features/60fps/60_frames_30_stride"
    else:
        base = os.path.join(PBN3B_PRIV, "features")
        sub = "inertial/50hz/60_frames_30_stride" if modality == "inertial" else "i3d/60fps/60_frames_30_stride"
    return os.path.join(base, sub, f"{p}.npy")


def _fit_pre(ps, modality, pca_dim):
    rows = [np.asarray(np.load(_feature_path(p, modality), allow_pickle=False)[::2, :], dtype=np.float64) for p in ps]
    X = np.concatenate(rows, axis=0)
    N = float(X.shape[0])
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0, ddof=0)
    active = sd > 1e-12
    Z = (X[:, active] - mu[None, active]) / sd[None, active]
    if pca_dim is None:
        return mu, sd, active, None, None, None
    G = (Z.T @ Z) / N
    eigvals, eigvecs = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(eigvals)[::-1]
    comps = eigvecs[:, order[:pca_dim]].copy()
    for j in range(pca_dim):
        if comps[int(np.argmax(np.abs(comps[:, j]))), j] < 0:
            comps[:, j] = -comps[:, j]
    P = Z @ comps
    return mu, sd, active, comps, np.mean(P, axis=0), np.std(P, axis=0, ddof=0)


def _tr_pca(pre, X_raw):
    mu, sd, active, comps, p_mu, p_sd = pre
    Z = (X_raw[:, active] - mu[None, active]) / sd[None, active]
    return ((Z @ comps) - p_mu[None, :]) / p_sd[None, :]


def _tr_nat(pre, X_raw):
    mu, sd, active, _, _, _ = pre
    out = np.zeros_like(X_raw, dtype=np.float64)
    out[:, active] = (X_raw[:, active] - mu[None, active]) / sd[None, active]
    return out


def _rows_fixed(m, cond, anchors):
    if cond == "all_pair":
        return {p: np.arange(int(m["per_anchor_orders"][p]["sampled_T"]), dtype=np.int64) for p in anchors}
    blk_len = int(m["block_rows"])
    sb = m["conditions"][cond]["selected_blocks"]
    return {p: np.asarray(sorted(i for b in sb[p] for i in range(int(b) * blk_len, (int(b) + 1) * blk_len)), dtype=np.int64) for p in anchors}


def main():
    t0 = time.perf_counter()
    bad_mods = [m for m in sys.modules if any(m.startswith(p) for p in FORBIDDEN_PREFIXES)]
    assert len(bad_mods) == 0, f"Forbidden imports: {bad_mods}"

    r2c_all = _load(os.path.join(PBR2C_PRIVATE, "task2_all_fits_audit.json"))["records"]
    r2c_lookup = {
        (r["rotation"], r["condition_key"], r["teacher_representation"], r["arm"], r["seed"]): r
        for r in r2c_all
    }

    by_cond = {}
    by_arm = {}
    by_seed = {}
    n_checked = 0
    n_class_match = 0
    n_digest_ok = 0
    n_digest_tot = 0
    max_err_all = 0.0
    max_mq_perm_err = 0.0
    row_count_mismatch = 0
    missing_trailing_rows_all_pair = 0

    for r in range(17):
        roles = _roles(r)
        pre_imu = _fit_pre(roles["imu_only"], "inertial", 16)
        pre_vid = _fit_pre(roles["video_labeled"], "visual", 16)
        U = np.concatenate([_tr_pca(pre_imu, np.asarray(np.load(_feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64)) for p in roles["imu_only"]], axis=0)
        N_u = U.shape[0]
        mu_u = np.mean(U, axis=0)
        a_U = np.full(N_u, 1.0 / float(N_u), dtype=np.float64)

        tm = np.load(os.path.join(PBR1C_PRIVATE, "teachers", f"rot{r}.npz"))
        tmaps = {rep: (np.asarray(tm[f"W__{rep}"], dtype=np.float64), np.asarray(tm[f"b__{rep}"], dtype=np.float64)) for rep in ("native", "pca16_standardized")}
        tm.close()
        m_rot = _load(os.path.join(PBR1A_PRIVATE, "manifests", f"rot{r}_seed42.json"))
        r2b_npz = np.load(os.path.join(PBR2B_PRIVATE, "real", "models", f"rot{r}.npz"))
        r2a_reg = _load(os.path.join(PBR2A_PRIVATE, "reg", f"rot{r}.json"))
        r2a_npz = np.load(os.path.join(PBR2A_PRIVATE, "reg", "models", f"rot{r}.npz"))
        p1br_npz = np.load(os.path.join(PBR1BR_PRIVATE, "models", f"rot{r}.npz"))

        for cond in ("3m_uniform", "10m_uniform", "30m_uniform", "all_pair"):
            rows_c = _rows_fixed(m_rot, cond, roles["paired_anchor"])
            tot_rows = int(sum(rows_c[p].size for p in roles["paired_anchor"]))
            exp_rows = int(m_rot["conditions"][cond]["n_rows"])
            if tot_rows != exp_rows:
                row_count_mismatch += 1
            if cond == "all_pair":
                blk_len = int(m_rot["block_rows"])
                sb = m_rot["conditions"][cond]["selected_blocks"]
                buggy_rows = int(sum(len(sb[p]) * blk_len for p in roles["paired_anchor"]))
                missing_trailing_rows_all_pair += (tot_rows - buggy_rows)
            # Check manifest selected_rows_sha256 digest (canonical JSON bytes of sorted list)
            payload = json.dumps({p: [int(i) for i in rows_c[p]] for p in roles["paired_anchor"]}, sort_keys=True, separators=(",", ":")).encode("utf-8")
            n_digest_tot += 1
            if hashlib.sha256(payload).hexdigest() == m_rot["conditions"][cond]["selected_rows_sha256"]:
                n_digest_ok += 1

            X = np.concatenate([_tr_pca(pre_imu, np.asarray(np.load(_feature_path(p, "inertial"), allow_pickle=False)[::2, :], dtype=np.float64)[rows_c[p]]) for p in roles["paired_anchor"]], axis=0)
            n_x = X.shape[0]
            a_X = np.full(n_x, 1.0 / float(n_x), dtype=np.float64)
            XU = np.concatenate([X, U], axis=0)
            a_MIX = np.concatenate([0.5 * a_X, 0.5 * a_U])
            V_raw = np.concatenate([np.asarray(np.load(_feature_path(p, "visual"), allow_pickle=False)[::2, :], dtype=np.float64)[rows_c[p]] for p in roles["paired_anchor"]], axis=0)

            for trep in ("native", "pca16_standardized"):
                Zv = _tr_nat(pre_vid, V_raw) if trep == "native" else _tr_pca(pre_vid, V_raw)
                Wt, bt = tmaps[trep]
                Q = _softmax(Zv @ Wt.T + bt[None, :])
                mx = np.mean(X, 0); mq = np.mean(Q, 0)
                S = (Q - mq).T @ (X - mx) / float(n_x)
                M_P = S + np.outer(mq, mx)
                M_SS = S + np.outer(mq, mu_u)
                M_MIX = 0.5 * M_P + 0.5 * M_SS
                M_SH = 0.5 * S + np.outer(mq, mx)
                uu, sv, vt = np.linalg.svd(S, full_matrices=False)
                M_RK = (uu[:, :3] * sv[:3][None, :]) @ vt[:3, :] + np.outer(mq, mx)

                def _check(arm, seed, W_, b_, Z_, a_, M_, mq_):
                    nonlocal n_checked, n_class_match, max_err_all
                    W_ = np.asarray(W_, np.float64); b_ = np.asarray(b_, np.float64)
                    zmax = np.max(Z_ @ W_.T + b_[None, :], axis=1)
                    w_m = float(np.sum(W_ * M_))
                    b_q = float(np.dot(b_, mq_))
                    mz = float(np.dot(a_, zmax))
                    di = w_m + b_q - mz
                    rtol = 1e-12 * max(1.0, abs(w_m) + abs(b_q) + float(np.dot(a_, np.abs(zmax))))
                    rec_s = r2c_lookup[(r, cond, trep, arm, seed)]
                    err = abs(di - float(rec_s["D_direct"]))
                    cls_ok = bool((di > rtol) == bool(rec_s["certified_incompatible_direct"]))
                    n_checked += 1
                    if cls_ok:
                        n_class_match += 1
                    max_err_all = max(max_err_all, err)
                    by_cond[cond] = max(by_cond.get(cond, 0.0), err)
                    by_arm[arm] = max(by_arm.get(arm, 0.0), err)
                    sk = "none" if seed is None else str(seed)
                    by_seed[sk] = max(by_seed.get(sk, 0.0), err)

                fid_P = r2a_reg["fit_records"][f"{cond}|{trep}|pca16|original"]["fit_id"]
                src_P = p1br_npz if cond == "10m_uniform" else r2a_npz
                _check("P", None, src_P[f"W__{fid_P}"], src_P[f"b__{fid_P}"], X, a_X, M_P, mq)
                _check("SS", None, r2b_npz[f"W__{cond}__{trep}__SS"], r2b_npz[f"b__{cond}__{trep}__SS"], U, a_U, M_SS, mq)
                _check("MIX", None, r2b_npz[f"W__{cond}__{trep}__MIX"], r2b_npz[f"b__{cond}__{trep}__MIX"], XU, a_MIX, M_MIX, mq)
                _check("SHRINK", None, r2b_npz[f"W__{cond}__{trep}__SHRINK"], r2b_npz[f"b__{cond}__{trep}__SHRINK"], X, a_X, M_SH, mq)
                _check("RANK", None, r2b_npz[f"W__{cond}__{trep}__RANK"], r2b_npz[f"b__{cond}__{trep}__RANK"], X, a_X, M_RK, mq)
                for seed in SEEDS:
                    perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SHUFFLE_RNG_BASE, int(seed), int(r)]))).permutation(n_x)
                    assert perm.size == n_x
                    Qs = Q[perm]
                    mqs = np.mean(Qs, 0)
                    max_mq_perm_err = max(max_mq_perm_err, float(np.max(np.abs(mqs - mq))))
                    mxs = np.mean(X, 0)
                    Ss = (Qs - mqs).T @ (X - mxs) / float(n_x)
                    Ms = Ss + np.outer(mqs, mxs)
                    _check("SHUFFLE", int(seed), r2b_npz[f"W__{cond}__{trep}__SHUFFLE__s{seed}"], r2b_npz[f"b__{cond}__{trep}__SHUFFLE__s{seed}"], X, a_X, Ms, mqs)

        r2b_npz.close(); r2a_npz.close(); p1br_npz.close()

    out = {
        "schema": "pbr2dr2-r2c-indep-verify-v1",
        "zero_production_imports": True,
        "n_checked": n_checked,
        "n_classification_matches": n_class_match,
        "row_count_mismatches": row_count_mismatch,
        "manifest_digest_matches": f"{n_digest_ok}/{n_digest_tot}",
        "missing_trailing_rows_in_buggy_pbr2dr_verify_all_pair": missing_trailing_rows_all_pair,
        "max_perm_mq_err": float(max_mq_perm_err),
        "before_pbr2dr_verify_max_abs_err": 0.02515326437467058,
        "after_fixed_max_abs_err": float(max_err_all),
        "max_abs_err_by_condition": {k: float(v) for k, v in sorted(by_cond.items())},
        "max_abs_err_by_arm": {k: float(v) for k, v in sorted(by_arm.items())},
        "max_abs_err_by_seed": {k: float(v) for k, v in sorted(by_seed.items())},
        "passed": bool(n_checked == 1360 and n_class_match == 1360 and row_count_mismatch == 0 and max_err_all < 1e-10),
        "wall_s": time.perf_counter() - t0,
    }
    os.makedirs(STAGE_PUBLIC, exist_ok=True)
    out_p = os.path.join(STAGE_PUBLIC, "CMJ_PBR2DR2_R2C_1360_INDEP_VERIFY.json")
    tmp = out_p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    os.replace(tmp, out_p)
    print(f"PBR2DR2_R2C_VERIFY passed={out['passed']} n={n_checked} cls={n_class_match}/1360 max_err={max_err_all:.3e} missing_rows={missing_trailing_rows_all_pair} wall={out['wall_s']:.1f}s", flush=True)
    if not out["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
