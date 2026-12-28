#!/usr/bin/env python3
"""PB-R2B Task 3 — Cross-modal association reliability worker (per rotation).

Uses existing paired anchors ONLY (never anchor activity labels; no outcome-based
rank choice). Estimates centered S separately per anchor participant and
deterministic disjoint temporal block halves. Compares independent estimates via:
  - Normalized Frobenius alignment
  - Leading subspace agreement at ranks [1, 3, 8, 16] with degeneracy flags
  - Held-out directional cross-moment projection at ranks [1, 3, 8, 16]
Compares against within-participant block permutations (5 inherited seeds)
preserving teacher marginals and within-block temporal structure.
Reports energy and entropy effective ranks separately.
Decomposes pooled S = S_within + S_between.
Quantifies BG class direction vs orthogonal foreground contrast subspace using
the normalized centered background indicator in 19-class output space.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbr2b_common as C  # noqa: E402

GAP_TOL = 1e-6


def _norm_fro_align(A: np.ndarray, B: np.ndarray) -> float | None:
    na = float(np.linalg.norm(A, "fro"))
    nb = float(np.linalg.norm(B, "fro"))
    if na <= 1e-15 or nb <= 1e-15:
        return None
    return float(np.sum(A * B) / (na * nb))


def _group_blocks(rows: np.ndarray, block_len: int = 10):
    """Group sorted row indices into contiguous temporal blocks of length block_len.

    If a trailing partial block exists (e.g. all_pair), it is kept as the last
    block and explicitly recorded as partial.
    """
    r = np.sort(np.asarray(rows, dtype=np.int64))
    if r.size == 0:
        return []
    blocks = []
    cur = [int(r[0])]
    for i in range(1, r.size):
        if int(r[i]) == cur[-1] + 1 and len(cur) < block_len:
            cur.append(int(r[i]))
        else:
            blocks.append(np.asarray(cur, dtype=np.int64))
            cur = [int(r[i])]
    if cur:
        blocks.append(np.asarray(cur, dtype=np.int64))
    return blocks


def _pair_comparison(A: np.ndarray, B: np.ndarray, ranks=C.ASSOC_RANKS) -> dict:
    """Compare two independent centered cross-moment matrices A and B (K x d)."""
    na = float(np.linalg.norm(A, "fro"))
    nb = float(np.linalg.norm(B, "fro"))
    align = _norm_fro_align(A, B)
    Ua, sa, Vta = np.linalg.svd(A, full_matrices=False)
    Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
    m_sv = min(sa.size, sb.size)
    by_rank = {}
    for r_req in ranks:
        r = min(int(r_req), m_sv)
        gap_a = float((sa[r - 1] - sa[r]) / max(sa[r - 1], 1e-15)) if r < sa.size else float("inf")
        gap_b = float((sb[r - 1] - sb[r]) / max(sb[r - 1], 1e-15)) if r < sb.size else float("inf")
        degen_a = bool(gap_a < GAP_TOL) if np.isfinite(gap_a) else False
        degen_b = bool(gap_b < GAP_TOL) if np.isfinite(gap_b) else False
        if r == m_sv:
            # Full common rank spanned trivially up to ambient dimension
            left_ov = float(np.sum((Ua[:, :r].T @ Ub[:, :r]) ** 2) / r)
            right_ov = float(np.sum((Vta[:r, :] @ Vtb[:r, :].T) ** 2) / r)
        else:
            left_ov = float(np.sum((Ua[:, :r].T @ Ub[:, :r]) ** 2) / r)
            right_ov = float(np.sum((Vta[:r, :] @ Vtb[:r, :].T) ** 2) / r)
        # Held-out directional cross-moment projection (symmetric A->B and B->A)
        proj_ab = (Ua[:, :r] @ (Ua[:, :r].T @ B @ Vta[:r, :].T) @ Vta[:r, :])
        proj_ba = (Ub[:, :r] @ (Ub[:, :r].T @ A @ Vtb[:r, :].T) @ Vtb[:r, :])
        cap_ab = float(np.sum(proj_ab ** 2) / (nb ** 2)) if nb > 1e-15 else None
        cap_ba = float(np.sum(proj_ba ** 2) / (na ** 2)) if na > 1e-15 else None
        Ar = (Ua[:, :r] * sa[:r][None, :]) @ Vta[:r, :]
        Br = (Ub[:, :r] * sb[:r][None, :]) @ Vtb[:r, :]
        dir_ab = _norm_fro_align(Ar, B)
        dir_ba = _norm_fro_align(Br, A)
        by_rank[str(r_req)] = {
            "effective_r": int(r),
            "left_subspace_agreement": left_ov,
            "right_subspace_agreement": right_ov,
            "gap_A_rel": None if not np.isfinite(gap_a) else gap_a,
            "gap_B_rel": None if not np.isfinite(gap_b) else gap_b,
            "degenerate_A": degen_a,
            "degenerate_B": degen_b,
            "heldout_captured_energy_A_to_B": cap_ab,
            "heldout_captured_energy_B_to_A": cap_ba,
            "heldout_captured_energy_sym": (
                None if (cap_ab is None or cap_ba is None) else float(0.5 * (cap_ab + cap_ba))
            ),
            "directional_corr_Ar_to_B": dir_ab,
            "directional_corr_Br_to_A": dir_ba,
            "directional_corr_sym": (
                None if (dir_ab is None or dir_ba is None) else float(0.5 * (dir_ab + dir_ba))
            ),
        }
    return {
        "fro_A": na,
        "fro_B": nb,
        "normalized_fro_alignment": align,
        "by_rank": by_rank,
    }


def _bg_fg_decompose(S: np.ndarray) -> dict:
    """Decompose S (K x d) along normalized centered BG indicator vs orth FG subspace."""
    K = S.shape[0]
    e_bg = np.full(K, -1.0 / float(K), dtype=np.float64)
    e_bg[C.BACKGROUND_CLASS] += 1.0
    u_bg = e_bg / float(np.linalg.norm(e_bg))
    coeff = u_bg @ S  # (d,)
    S_bg = np.outer(u_bg, coeff)
    S_fg = S - S_bg
    tot2 = float(np.sum(S * S))
    bg2 = float(np.sum(S_bg * S_bg))
    fg2 = float(np.sum(S_fg * S_fg))
    orth_err = float(abs(np.sum(S_bg * S_fg)))
    pyth_err = float(abs(tot2 - (bg2 + fg2)))
    spec_fg = C.spectrum_stats(S_fg)
    return {
        "S_bg": S_bg,
        "S_fg": S_fg,
        "summary": {
            "total_fro": float(np.sqrt(tot2)),
            "bg_fro": float(np.sqrt(bg2)),
            "fg_orth_fro": float(np.sqrt(fg2)),
            "bg_energy_fraction": float(bg2 / tot2) if tot2 > 1e-30 else None,
            "fg_orth_energy_fraction": float(fg2 / tot2) if tot2 > 1e-30 else None,
            "orthogonality_abs_err": orth_err,
            "pythagorean_abs_err": pyth_err,
            "fg_orth_energy_effective_rank": spec_fg["energy_effective_rank"],
            "fg_orth_entropy_effective_rank": spec_fg["entropy_effective_rank"],
            "column_sum_max_abs": float(np.max(np.abs(np.sum(S, axis=0)))),
        },
    }


def _pool_stats(X_list, Q_list):
    X = np.concatenate(X_list, axis=0)
    Q = np.concatenate(Q_list, axis=0)
    _, _, S = C.compute_moments(X, Q)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    args = ap.parse_args()
    rotation = int(args.rotation)
    if rotation < 0 or rotation >= C.N_ROTATIONS:
        raise ValueError("invalid rotation")

    t0 = time.perf_counter()
    c0 = time.process_time()
    C.verify_protocol(check_env=True)
    proto_sha = C.sha256_file(C.PROTOCOL_PATH)

    out_dir = os.path.join(C.PBR2B_PRIVATE, "assoc")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"rot{rotation}.json")
    if os.path.isfile(out_json):
        old = C.load_json(out_json)
        if old.get("protocol_sha256") == proto_sha and int(old.get("rotation", -1)) == rotation:
            print(f"PBR2B_ASSOC_SKIP rotation={rotation}", flush=True)
            return

    roles = C.A.rotation_roles(rotation)
    anchors = list(roles["paired_anchor"])
    m = C.load_json(os.path.join(C.PBR1A_PRIVATE, "manifests", f"rot{rotation}_seed42.json"))
    C.A.validate_manifest(m)

    # Inherited preprocessing
    imu_pool_raw = []
    for p in roles["imu_only"]:
        raw = np.load(C.A.feature_path(p, "inertial"), allow_pickle=False)
        imu_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_imu = C.PR.fit_modality_preprocessor(imu_pool_raw, pca_dim=16)
    del imu_pool_raw

    vid_pool_raw = []
    for p in roles["video_labeled"]:
        raw = np.load(C.A.feature_path(p, "visual"), allow_pickle=False)
        vid_pool_raw.append(np.asarray(raw[::2, :], dtype=np.float64))
        del raw
    pre_vid = C.PR.fit_modality_preprocessor(vid_pool_raw, pca_dim=32)
    del vid_pool_raw

    # Hash-verified teacher maps
    p1cr_rot = C.load_json(os.path.join(C.PBR1CR_PRIVATE, "rotations", f"rot{rotation}.json"))
    tm = np.load(os.path.join(C.PBR1C_PRIVATE, "teachers", f"rot{rotation}.npz"))
    teacher_maps = {}
    for rep in C.TEACHERS:
        Wt = np.asarray(tm[f"W__{rep}"], dtype=np.float64)
        bt = np.asarray(tm[f"b__{rep}"], dtype=np.float64)
        h = hashlib.sha256(Wt.tobytes() + bt.tobytes()).hexdigest()
        if h != p1cr_rot["pbr1c_teacher_map_hashes"][rep]:
            raise RuntimeError(f"teacher map hash mismatch {rep}")
        teacher_maps[rep] = (Wt, bt)
    tm.close()

    records = []
    for cond in C.CONDITIONS:
        rows_by_p = C.A.manifest_selected_rows(m, cond)
        X_by_p = {}
        Q_by_p = {}
        blocks_by_p = {}
        for p in anchors:
            rows = np.sort(np.asarray(rows_by_p[p], dtype=np.int64))
            zi = C.BW.load_sampled_native(pre_imu, p, "inertial", rows)
            X_by_p[p] = C.E.B.transform_student_pca16(pre_imu, zi)
            zv = C.BW.load_sampled_native(pre_vid, p, "visual", rows)
            Q_by_p[p] = {}
            for trep in C.TEACHERS:
                Z_t = C.E.B.transform_teacher_rep(pre_vid, zv, trep)
                Wt, bt = teacher_maps[trep]
                Q_by_p[p][trep] = C.softmax_np(Z_t @ Wt.T + bt[None, :])
            # Map contiguous temporal blocks into local indices 0..len(rows)-1
            raw_blocks = _group_blocks(rows, block_len=10)
            local_blocks = []
            offset = 0
            for blk in raw_blocks:
                local_blocks.append(np.arange(offset, offset + len(blk), dtype=np.int64))
                offset += len(blk)
            blocks_by_p[p] = local_blocks

        for trep in C.TEACHERS:
            X_all = np.concatenate([X_by_p[p] for p in anchors], axis=0)
            Q_all = np.concatenate([Q_by_p[p][trep] for p in anchors], axis=0)
            n_tot = int(X_all.shape[0])
            mx_pool, mq_pool, S_pool = C.compute_moments(X_all, Q_all)
            spec_pool = C.spectrum_stats(S_pool)

            # Per-participant S_p and exact within/between decomposition
            S_p_map = {}
            n_p_map = {}
            mx_p_map = {}
            mq_p_map = {}
            S_within = np.zeros_like(S_pool)
            S_between = np.zeros_like(S_pool)
            within_h1_h2 = {}
            H1_X, H1_Q, H2_X, H2_Q = [], [], [], []
            half_counts = {}
            for p in anchors:
                Xp = X_by_p[p]
                Qp = Q_by_p[p][trep]
                mx_p, mq_p, Sp = C.compute_moments(Xp, Qp)
                w = float(Xp.shape[0]) / float(n_tot)
                S_p_map[p] = Sp
                n_p_map[p] = int(Xp.shape[0])
                mx_p_map[p] = mx_p
                mq_p_map[p] = mq_p
                S_within += w * Sp
                S_between += w * np.outer(mq_p - mq_pool, mx_p - mx_pool)

                # Deterministic disjoint temporal block halves
                blks = blocks_by_p[p]
                half_idx = len(blks) // 2
                idx_h1 = np.concatenate(blks[:half_idx]) if half_idx > 0 else np.array([], dtype=np.int64)
                idx_h2 = np.concatenate(blks[half_idx:]) if half_idx < len(blks) else np.array([], dtype=np.int64)
                assert set(idx_h1.tolist()).isdisjoint(idx_h2.tolist())
                H1_X.append(Xp[idx_h1])
                H1_Q.append(Qp[idx_h1])
                H2_X.append(Xp[idx_h2])
                H2_Q.append(Qp[idx_h2])
                _, _, Sp_h1 = C.compute_moments(Xp[idx_h1], Qp[idx_h1])
                _, _, Sp_h2 = C.compute_moments(Xp[idx_h2], Qp[idx_h2])
                within_h1_h2[p] = _pair_comparison(Sp_h1, Sp_h2)
                half_counts[p] = {
                    "n_blocks_total": len(blks),
                    "n_blocks_h1": int(half_idx),
                    "n_blocks_h2": int(len(blks) - half_idx),
                    "n_rows_h1": int(idx_h1.size),
                    "n_rows_h2": int(idx_h2.size),
                    "n_partial_blocks": int(sum(1 for b in blks if b.size < 10)),
                }

            wb_err = float(np.max(np.abs(S_pool - (S_within + S_between))))
            if wb_err > 1e-12:
                raise RuntimeError(f"within+between identity failed err={wb_err:.3e}")
            pool2 = float(np.sum(S_pool ** 2))
            w2 = float(np.sum(S_within ** 2))
            b2 = float(np.sum(S_between ** 2))
            cross_wb = float(2.0 * np.sum(S_within * S_between))
            within_between = {
                "identity_max_abs_err": wb_err,
                "pool_fro": float(np.sqrt(pool2)),
                "within_fro": float(np.sqrt(w2)),
                "between_fro": float(np.sqrt(b2)),
                "within_energy_fraction": float(w2 / pool2) if pool2 > 1e-30 else None,
                "between_energy_fraction": float(b2 / pool2) if pool2 > 1e-30 else None,
                "cross_term_energy_fraction": float(cross_wb / pool2) if pool2 > 1e-30 else None,
            }

            # Pooled H1 vs H2 comparison
            S_h1 = _pool_stats(H1_X, H1_Q)
            S_h2 = _pool_stats(H2_X, H2_Q)
            spec_h1 = C.spectrum_stats(S_h1)
            spec_h2 = C.spectrum_stats(S_h2)
            pooled_h1_h2 = _pair_comparison(S_h1, S_h2)

            # Between-participant pairwise comparisons (3 pairs among 3 anchor participants)
            between_p_pairs = {}
            for i in range(len(anchors)):
                for j in range(i + 1, len(anchors)):
                    pa, pb = anchors[i], anchors[j]
                    between_p_pairs[f"{pa}|{pb}"] = _pair_comparison(S_p_map[pa], S_p_map[pb])

            # BG vs orthogonal FG contrast decomposition for S_pool, S_within, S_between, S_h1, S_h2
            bg_pool = _bg_fg_decompose(S_pool)
            bg_within = _bg_fg_decompose(S_within)
            bg_between = _bg_fg_decompose(S_between)
            bg_h1 = _bg_fg_decompose(S_h1)
            bg_h2 = _bg_fg_decompose(S_h2)
            bg_h1_h2_align = _norm_fro_align(bg_h1["S_bg"], bg_h2["S_bg"])
            fg_h1_h2_align = _norm_fro_align(bg_h1["S_fg"], bg_h2["S_fg"])

            # Within-participant block permutation null (5 seeds) preserving teacher marginals & within-block structure
            perm_nulls = []
            max_perm_mq_err = 0.0
            for seed in C.SEEDS:
                rng = C.A.rng_for([C.SHUFFLE_RNG_BASE, 900 + int(seed), int(rotation)])
                p_H1_X, p_H1_Q, p_H2_X, p_H2_Q = [], [], [], []
                p_X_all, p_Q_all = [], []
                for p in anchors:
                    Xp = X_by_p[p]
                    Qp = Q_by_p[p][trep]
                    blks = blocks_by_p[p]
                    full_idxs = [i for i, b in enumerate(blks) if b.size == 10]
                    part_idxs = [i for i, b in enumerate(blks) if b.size < 10]
                    # Permute full blocks among themselves; keep partial trailing block in place
                    perm_full = rng.permutation(len(full_idxs))
                    Q_perm = Qp.copy()
                    for dst_pos, src_pos in enumerate(perm_full):
                        dst_b = blks[full_idxs[dst_pos]]
                        src_b = blks[full_idxs[int(src_pos)]]
                        Q_perm[dst_b] = Qp[src_b]
                    for pi in part_idxs:
                        Q_perm[blks[pi]] = Qp[blks[pi]]
                    mq_err = float(np.max(np.abs(np.mean(Q_perm, axis=0) - mq_p_map[p])))
                    max_perm_mq_err = max(max_perm_mq_err, mq_err)
                    if mq_err > 1e-13:
                        raise RuntimeError(f"block permutation did not preserve mq_p err={mq_err:.3e}")
                    p_X_all.append(Xp)
                    p_Q_all.append(Q_perm)
                    half_idx = len(blks) // 2
                    idx_h1 = np.concatenate(blks[:half_idx])
                    idx_h2 = np.concatenate(blks[half_idx:])
                    p_H1_X.append(Xp[idx_h1])
                    p_H1_Q.append(Q_perm[idx_h1])
                    p_H2_X.append(Xp[idx_h2])
                    p_H2_Q.append(Q_perm[idx_h2])
                S_p_pool = _pool_stats(p_X_all, p_Q_all)
                S_p_h1 = _pool_stats(p_H1_X, p_H1_Q)
                S_p_h2 = _pool_stats(p_H2_X, p_H2_Q)
                spec_pp = C.spectrum_stats(S_p_pool)
                cmp_pp = _pair_comparison(S_p_h1, S_p_h2)
                perm_nulls.append({
                    "seed": int(seed),
                    "pool_fro": spec_pp["fro_norm"],
                    "pool_energy_effective_rank": spec_pp["energy_effective_rank"],
                    "pool_entropy_effective_rank": spec_pp["entropy_effective_rank"],
                    "h1_h2_fro_alignment": cmp_pp["normalized_fro_alignment"],
                    "h1_h2_by_rank": {
                        rk: {
                            "left_subspace_agreement": cmp_pp["by_rank"][rk]["left_subspace_agreement"],
                            "right_subspace_agreement": cmp_pp["by_rank"][rk]["right_subspace_agreement"],
                            "heldout_captured_energy_sym": cmp_pp["by_rank"][rk]["heldout_captured_energy_sym"],
                            "directional_corr_sym": cmp_pp["by_rank"][rk]["directional_corr_sym"],
                        }
                        for rk in [str(r) for r in C.ASSOC_RANKS]
                    },
                })

            records.append({
                "condition_key": cond,
                "teacher_representation": trep,
                "anchor_participants": anchors,
                "support_by_participant": n_p_map,
                "total_anchor_rows": n_tot,
                "valid_units": {
                    "n_participants_valid": len(anchors),
                    "n_between_participant_pairs": len(between_p_pairs),
                    "n_within_participant_halves": len(within_h1_h2),
                },
                "half_counts_by_participant": half_counts,
                "spectrum_pool": {k: v for k, v in spec_pool.items() if k != "singular_values"},
                "singular_values_pool": spec_pool["singular_values"],
                "spectrum_h1": {k: v for k, v in spec_h1.items() if k != "singular_values"},
                "spectrum_h2": {k: v for k, v in spec_h2.items() if k != "singular_values"},
                "pooled_h1_vs_h2": pooled_h1_h2,
                "within_participant_h1_vs_h2": within_h1_h2,
                "between_participant_pairs": between_p_pairs,
                "within_between_decomposition": within_between,
                "bg_vs_fg_orth": {
                    "pool": bg_pool["summary"],
                    "within": bg_within["summary"],
                    "between": bg_between["summary"],
                    "h1_h2_bg_fro_alignment": bg_h1_h2_align,
                    "h1_h2_fg_orth_fro_alignment": fg_h1_h2_align,
                },
                "block_permutation_null": {
                    "max_participant_mq_err": max_perm_mq_err,
                    "per_seed": perm_nulls,
                },
            })

    result = {
        "schema": "pbr2b-assoc-rotation-v1",
        "rotation": rotation,
        "protocol_sha256": proto_sha,
        "numerical_environment": C.numerical_environment(),
        "roles": roles,
        "records": records,
        "runtime": {
            "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0,
            "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        },
    }
    C.save_json_atomic(out_json, result)
    print(f"PBR2B_ASSOC_DONE rotation={rotation} records={len(records)} wall={result['runtime']['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
