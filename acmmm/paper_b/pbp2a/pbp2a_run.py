#!/usr/bin/env python3
"""PB-P2A per-rotation scoring worker (one rotation per task, CPU, float64).

Reads frozen Gate0 anchor/candidate manifests and authorized feature cache
read-only; writes atomic private per-rotation result JSON with resume skip.
"""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp2a_common as P
import pbp2a_preprocess_v2 as PR
import pbp2a_core as C

PROTOCOL_PATH = os.path.join(P.STAGE_PUBLIC, "CMJ_PBP2A_PROTOCOL_FROZEN.json")
PROTOCOL_SHA = "3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2"


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def verify_protocol():
    h = P.sha256_file(PROTOCOL_PATH)
    if h != PROTOCOL_SHA:
        raise RuntimeError(f"PB-P2A protocol hash mismatch {h}")
    d = json.load(open(PROTOCOL_PATH, encoding="utf-8"))
    if d.get("status") != "FROZEN_BEFORE_SCORING":
        raise RuntimeError("PB-P2A protocol not frozen")
    return h


def eval_precomp(W, b, arr):
    Qf, Cf, tpos = arr["Qf"], arr["Cf"], arr["tpos"]
    nq = Qf.shape[0]
    if nq == 0:
        return {"n_queries": 0}
    pred = Qf @ W.T
    if b is not None:
        pred = pred + np.asarray(b)[None, :]
    pnorm = np.linalg.norm(pred, axis=1)
    cnorm = np.linalg.norm(Cf, axis=2)
    punit = pred / np.maximum(pnorm[:, None], 1e-12)
    cunit = Cf / np.maximum(cnorm[:, :, None], 1e-12)
    sim = np.einsum("qd,qcd->qc", punit, cunit)
    rows = np.arange(nq)
    tsim = sim[rows, tpos]
    higher = np.sum(sim > tsim[:, None], axis=1)
    eq = np.sum(sim == tsim[:, None], axis=1) - 1
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 17, dtype=np.float64))])
    r1 = np.where(higher == 0, 1.0 / (eq + 1), 0.0)
    r5 = np.clip(5 - higher, 0, eq + 1) / (eq + 1)
    mrr = (H[higher + eq + 1] - H[higher]) / (eq + 1)
    return {
        "n_queries": int(nq),
        "recall_at_1": float(np.mean(r1)),
        "recall_at_5": float(np.mean(r5)),
        "mrr": float(np.mean(mrr)),
        "zero_norm_query_rate": float(np.mean(pnorm <= 1e-12)),
        "zero_norm_candidate_rate": float(np.mean(cnorm <= 1e-12)),
        "exact_tie_query_rate": float(np.mean(eq > 0)),
        "mean_tied_competitors": float(np.mean(eq)),
        "max_tied_competitors": int(np.max(eq)),
        "target_zero_norm_rate": float(np.mean(cnorm[rows, tpos] <= 1e-12)),
    }


def load_modality(rotation, mod):
    roles = P.rotation_roles(rotation)
    mod_id = 0 if mod == "inertial" else 1
    train_role = "inertial_train" if mod == "inertial" else "visual_train"
    train_ps = roles[train_role]
    other_ps = roles["anchor"] + roles["eval"]
    t0 = time.perf_counter(); c0 = time.process_time()
    train_arrays = []
    for p in train_ps:
        arr = np.load(P.feature_path(p, mod), allow_pickle=False)
        x = np.asarray(arr[::2, :], dtype=np.float64)
        del arr
        if x.shape != (P.sampled_T(p), P.EXPECTED_D[mod]):
            raise RuntimeError("sampled shape mismatch")
        train_arrays.append(x)
    pre = PR.fit_modality_preprocessor(train_arrays, pca_dim=16)
    Z = {}
    train_trajs = []
    for p, x in zip(train_ps, train_arrays):
        z = PR.transform_features(pre, x); Z[p] = z; train_trajs.append(z)
    del train_arrays
    for p in other_ps:
        arr = np.load(P.feature_path(p, mod), allow_pickle=False)
        x = np.asarray(arr[::2, :], dtype=np.float64)
        del arr
        Z[p] = PR.transform_features(pre, x)
    load_prep_s = time.perf_counter() - t0
    load_prep_c = time.process_time() - c0
    ops_G = C.fit_ops_direct_list(train_trajs)
    ops_E = C.powers_of(ops_G[1])
    rows = np.concatenate(train_trajs, axis=0)
    C0 = (rows.T @ rows) / float(rows.shape[0])
    ops_SC = {int(h): C0.copy() for h in C.HORIZONS}
    sobi = C.sobi_fit_trajs(train_trajs)
    mean_train = np.concatenate(train_trajs, axis=0).mean(axis=0)
    base = {
        "Z": Z, "train_trajs": train_trajs, "pre": pre, "mean_train": mean_train,
        "ops_G": ops_G, "ops_E": ops_E, "ops_SC": ops_SC, "sobi": sobi, "C0": C0,
        "summary": {
            "modality": mod, "n_train_rows": pre["n_train_rows"], "active_dim": pre["active_dim"],
            "dropped_constant_indices": pre["dropped_constant_indices"],
            "valid_rank": pre["valid_rank"], "kept_components": pre["kept_components"],
            "singular_values": pre["singular_values"].tolist(),
            "component_scale": pre["component_scale"].tolist(),
            "explained_eigenvalues": pre["explained_eigenvalues"].tolist(),
            "rank_tolerance": pre["rank_tolerance"],
            "train_feature_mean_max_abs": float(np.max(np.abs(mean_train))),
            "static_cov_max_abs_dev_from_identity": float(np.max(np.abs(C0 - np.eye(16)))),
            "load_and_fit_wall_s": float(load_prep_s), "load_and_fit_cpu_s": float(load_prep_c),
            "operator_stats_base": {
                "G": C.operator_spectral_stats(ops_G),
                "E": C.operator_spectral_stats(ops_E),
                "SC": C.operator_spectral_stats(ops_SC),
            },
            "sobi_diagnostics": {"sweeps": sobi["sweeps"], "rel_change": sobi["rel_change"],
                                 "orthogonality_error": sobi["orth"], "C0_condition": sobi["C0_cond"]},
        },
    }
    return base


def load_seed_aux(rotation, seed, roles):
    apath = os.path.join(P.PRIVATE_ROOT, "gate0", "anchors", f"rot{rotation}_seed{seed}.json")
    anchor = json.load(open(apath, encoding="utf-8"))
    # sanitize anchors to participant/row only
    nested = [(x["participant"], int(x["row"])) for x in anchor["nested"]]
    high = [(x["participant"], int(x["row"])) for x in anchor["high_pair"]]
    cands = {}
    for e in range(4):
        for proto in (0, 1):
            cpath = os.path.join(P.PRIVATE_ROOT, "gate0", "candidates",
                                 f"rot{rotation}_seed{seed}_eval{e}_proto{proto}.json")
            cm = json.load(open(cpath, encoding="utf-8"))
            queries = [{"q": int(x["query_row"]), "tpos": int(x["target_pos"]),
                        "cand": [int(v) for v in x["candidate_rows"]]} for x in cm["queries"]]
            cov = cm["coverage"]
            cands[(e, proto)] = {
                "queries": queries,
                "coverage": {
                    "n_queries": cm["n_queries"],
                    "eligible_rows_total": cov["eligible_rows_total"],
                    "rows_considered": cov["rows_considered"],
                    "candidate_set_infeasible_count": cov["candidate_set_infeasible_count"],
                    "target_position_counts": cov["target_position_counts"],
                    "mixed_activity_unique_classes_min": cov.get("mixed_activity_unique_classes_min"),
                    "queries_by_class_nonzero_min_max": [min(cov["queries_by_class"].values()), max(cov["queries_by_class"].values())],
                },
                "manifest_sha256": P.sha256_file(cpath),
            }
    return nested, high, cands


def build_arrays(Zsrc, Ztgt, participant, queries, protocol):
    q_rows = np.asarray([x["q"] for x in queries], dtype=np.int64)
    c_rows = np.asarray([x["cand"] for x in queries], dtype=np.int64)
    tpos = np.asarray([x["tpos"] for x in queries], dtype=np.int64)
    Qf = Zsrc[participant][q_rows]
    Cf = Ztgt[participant][c_rows]
    return {"Qf": Qf, "Cf": Cf, "tpos": tpos, "nq": int(len(queries))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--out-dir", default=os.path.join(P.PRIVATE_ROOT, "rotations"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    proto_sha = verify_protocol()
    r = int(args.rotation)
    if r not in range(P.N_ROTATIONS):
        raise SystemExit("invalid rotation")
    out_path = os.path.join(args.out_dir, f"rot{r}.json")
    if os.path.isfile(out_path) and not args.overwrite:
        print(f"PB2A_SKIP rotation={r} existing", flush=True); return
    t_start = time.perf_counter(); cpu_start = time.process_time()
    roles = P.rotation_roles(r)
    mods = {}
    for mod in ("inertial", "visual"):
        mods[mod] = load_modality(r, mod)

    result = {
        "schema": "cmj-pbp2a-rotation-result-v1",
        "protocol_sha256": proto_sha,
        "rotation": r,
        "roles": roles,
        "preprocessing": {m: mods[m]["summary"] for m in mods},
        "operator_stats_seed": {},
        "seeds": {},
        "runtime": {},
    }
    mod_id = {"inertial": 0, "visual": 1}
    dir_mods = {0: ("inertial", "visual"), 1: ("visual", "inertial")}

    for seed in P.SEEDS:
        t_seed0 = time.perf_counter(); c_seed0 = time.process_time()
        # per-seed operators (H, I, GS) and operator spectra
        seed_ops = {}
        seed_stats = {}
        for mod in ("inertial", "visual"):
            tr = mods[mod]["train_trajs"]
            key_m = mod_id[mod]
            sh = P.shuffle_within_trajs(tr, [8302, seed, r, key_m]) if hasattr(P, "shuffle_within_trajs") else C.shuffle_within_trajs(tr, [8302, seed, r, key_m])
            ops_H = C.fit_ops_direct_list(sh)
            ops_I = C.random_basis_ops(mods[mod]["ops_G"], seed, r, key_m)
            gs = C.shuffle_global_trajs(tr, [8303, seed, r, key_m])
            ops_GS = C.fit_ops_direct_list(gs)
            seed_ops[mod] = {"ops_H": ops_H, "ops_I": ops_I, "ops_GS": ops_GS}
            seed_stats[mod] = {
                "H": C.operator_spectral_stats(ops_H),
                "I": C.operator_spectral_stats(ops_I),
                "GS": C.operator_spectral_stats(ops_GS),
                "ops_H": {str(h): ops_H[h].tolist() for h in C.HORIZONS},
                "ops_I": {str(h): ops_I[h].tolist() for h in C.HORIZONS},
                "ops_GS": {str(h): ops_GS[h].tolist() for h in C.HORIZONS},
            }
        result["operator_stats_seed"][str(seed)] = seed_stats
        # anchors & candidates
        nested, high, cands = load_seed_aux(r, seed, roles)
        # build anchor arrays for both directions
        anchor_data = {}
        for d in (0, 1):
            src_mod, tgt_mod = dir_mods[d]
            Zs, Zt = mods[src_mod]["Z"], mods[tgt_mod]["Z"]
            Xs = np.stack([Zs[p][row] for (p, row) in nested], axis=0)
            Ys = np.stack([Zt[p][row] for (p, row) in nested], axis=0)
            Xh = np.stack([Zs[p][row] for (p, row) in high], axis=0)
            Yh = np.stack([Zt[p][row] for (p, row) in high], axis=0)
            anchor_data[d] = (Xs, Ys, Xh, Yh)
        # precompute query/candidate arrays per direction/slot/protocol
        precomp = {}
        for d in (0, 1):
            src_mod, tgt_mod = dir_mods[d]
            Zs, Zt = mods[src_mod]["Z"], mods[tgt_mod]["Z"]
            for e in range(4):
                p = roles["eval"][e]
                for proto in (0, 1):
                    cobj = cands[(e, proto)]
                    precomp[(d, e, proto)] = build_arrays(Zs, Zt, p, cobj["queries"], proto)
        # direction storage
        seed_out = {
            "anchors_manifest_sha256": P.sha256_file(os.path.join(P.PRIVATE_ROOT, "gate0", "anchors", f"rot{r}_seed{seed}.json")),
            "candidate_coverage": {f"eval{e}_proto{proto}": {k: v for k, v in cands[(e, proto)]["coverage"].items()}
                                   for e in range(4) for proto in (0, 1)},
            "candidate_manifest_sha256": {f"eval{e}_proto{proto}": cands[(e, proto)]["manifest_sha256"]
                                          for e in range(4) for proto in (0, 1)},
            "m": {}, "sensitivity": {}, "high_pair": {}, "reconstruction": {}, "alignment_diagnostics": {},
        }
        for d in (0, 1):
            src_mod, tgt_mod = dir_mods[d]
            src_base = mods[src_mod]; tgt_base = mods[tgt_mod]
            ops_src = {
                "ops_G": src_base["ops_G"], "ops_E": src_base["ops_E"], "ops_SC": src_base["ops_SC"],
                "ops_H": seed_ops[src_mod]["ops_H"], "ops_I": seed_ops[src_mod]["ops_I"],
                "ops_GS": seed_ops[src_mod]["ops_GS"],
            }
            ops_tgt = {
                "ops_G": tgt_base["ops_G"], "ops_E": tgt_base["ops_E"], "ops_SC": tgt_base["ops_SC"],
                "ops_H": seed_ops[tgt_mod]["ops_H"], "ops_I": seed_ops[tgt_mod]["ops_I"],
                "ops_GS": seed_ops[tgt_mod]["ops_GS"],
            }
            mean_src = src_base["mean_train"]; mean_tgt = tgt_base["mean_train"]
            sobi_src = src_base["sobi"]; sobi_tgt = tgt_base["sobi"]
            Xs, Ys, Xh, Yh = anchor_data[d]
            dkey = str(d)
            for m in P.ANCHOR_M_VALUES:
                Xm = Xs[:m]; Ym = Ys[:m]
                mkey = str(m)
                arm_store = {}
                for arm in C.MAIN_METHODS:
                    W, b, aux = C.fit_mapping(arm, Xm, Ym, ops_src, ops_tgt, mean_src, mean_tgt,
                                              sobi_src, sobi_tgt)
                    ret = {}
                    for e in range(4):
                        for proto in (0, 1):
                            ret[f"eval{e}_proto{proto}"] = eval_precomp(W, b, precomp[(d, e, proto)])
                    arm_store[arm] = {"W": W.tolist(), "b": None if b is None else b.tolist(),
                                      "aux": aux, "retrieval": ret}
                # alignment diagnostics per method/m/direction
                dg = {}
                for arm in C.MAIN_METHODS:
                    dg[arm] = C.alignment_k0_diag(arm, Xm, Ym, ops_src, ops_tgt, mean_src, mean_tgt)
                seed_out["alignment_diagnostics"].setdefault(dkey, {})[mkey] = dg
                # retain W only for m16 for diagnostics, plus for all m private
                seed_out["m"].setdefault(dkey, {})[mkey] = arm_store
                # sensitivity at m=16 only
                if m == 16:
                    sens = {"lambda_G": {}, "gamma_B": {}}
                    for lam in C.G_LAMBDAS:
                        W, b, aux = C.fit_mapping("G", Xm, Ym, ops_src, ops_tgt, mean_src, mean_tgt,
                                                  sobi_src, sobi_tgt, lam=lam, gamma=C.SOLVER_GAMMA)
                        ret = {f"eval{e}_proto{proto}": eval_precomp(W, b, precomp[(d, e, proto)])
                               for e in range(4) for proto in (0, 1)}
                        sens["lambda_G"][f"{lam:g}"] = {"W": W.tolist(), "retrieval": ret}
                    for gam in C.B_GAMMAS:
                        W, b, aux = C.fit_mapping("B", Xm, Ym, ops_src, ops_tgt, mean_src, mean_tgt,
                                                  sobi_src, sobi_tgt, gamma=gam)
                        ret = {f"eval{e}_proto{proto}": eval_precomp(W, b, precomp[(d, e, proto)])
                               for e in range(4) for proto in (0, 1)}
                        sens["gamma_B"][f"{gam:g}"] = {"W": W.tolist(), "retrieval": ret}
                    seed_out["sensitivity"].setdefault(dkey, {})[mkey] = sens
            # high-pair B diagnostic
            W_hp, _, _ = C.fit_mapping("B", Xh, Yh, ops_src, ops_tgt, mean_src, mean_tgt, sobi_src, sobi_tgt)
            ret_hp = {f"eval{e}_proto{proto}": eval_precomp(W_hp, None, precomp[(d, e, proto)])
                      for e in range(4) for proto in (0, 1)}
            seed_out["high_pair"].setdefault(dkey, {})[dkey] = {
                "budget": int(len(high)), "W": W_hp.tolist(), "retrieval": ret_hp}
            # reconstruction diagnostic after retrieval scoring (m=16 only, all methods + HP)
            mkey = "16"
            Zs, Zt = mods[src_mod]["Z"], mods[tgt_mod]["Z"]
            for e in range(4):
                p = roles["eval"][e]
                rec = {}
                for arm in C.MAIN_METHODS:
                    W = np.asarray(seed_out["m"][dkey][mkey][arm]["W"])
                    b = seed_out["m"][dkey][mkey][arm]["b"]
                    rec[arm] = C.reconstruction_diagnostic(W, None if b is None else np.asarray(b), Zs[p], Zt[p])
                # HP
                rec["HP_B"] = C.reconstruction_diagnostic(W_hp, None, Zs[p], Zt[p])
                seed_out["reconstruction"].setdefault(dkey, {})[f"eval{e}"] = rec
        seed_out["elapsed_seconds"] = float(time.perf_counter() - t_seed0)
        seed_out["cpu_seconds"] = float(time.process_time() - c_seed0)
        result["seeds"][str(seed)] = seed_out
        print(f"PB2A_SEED_DONE rotation={r} seed={seed} elapsed={seed_out['elapsed_seconds']:.1f}s", flush=True)
    result["runtime"] = {
        "total_wall_s": float(time.perf_counter() - t_start),
        "total_cpu_s": float(time.process_time() - cpu_start),
        "ru_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }
    save_json_atomic(out_path, result)
    print(f"PB2A_ROT_DONE rotation={r} wall={result['runtime']['total_wall_s']:.1f}s "
          f"cpu={result['runtime']['total_cpu_s']:.1f}s rss={result['runtime']['ru_maxrss_bytes']} "
          f"bytes={os.path.getsize(out_path)}", flush=True)


if __name__ == "__main__":
    main()
