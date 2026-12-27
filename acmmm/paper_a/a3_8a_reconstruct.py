"""A3-8A Gate-3 reconstructions and feasibility assessments.

1. Reconstruct A3-6R task-specific noise gains with paired seed-level uncertainty.
2. Verify A3-7 CORR invariant additive NLL and Delta A_repr = Delta joint MI.
3. Assess cached CREMA-D feasibility and four A3-6 mixed matched strata
   structural + cached-CREMAD realization feasibility.
CPU-only; reads existing cached artifacts only.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import t as student_t

WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(WORKTREE, "acmmm", "paper_a")
R = os.path.join(P, "receipts")
DATA = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data"
PROTO = os.path.join(P, "A3_8A_FROZEN_PROTOCOL.json")
FREEZE = os.path.join(R, "A3_8A_FROZEN_PROTOCOL_RECEIPT.json")
OUT = os.path.join(R, "A3_8A_RECONSTRUCTION_FEASIBILITY_RECEIPT.json")
SEEDS = [42, 1027, 3407, 67, 666]
MPS = ("M0_contig", "M1_strided")
TASKS = ("Task_A", "Task_B")
MODELS = ("NL_ADD", "CONCAT")
CONDS = ("OCC_SHARED", "IMG_SHARED", "STDVAR")
ROLE_NAMES = ["source_train", "source_select", "source_assess", "development_assess"]
STRATA = [
    {"stratum_id": "mixed_26_41", "orbit_ids": [26, 41]},
    {"stratum_id": "mixed_45_59", "orbit_ids": [45, 59]},
    {"stratum_id": "mixed_60_63_70", "orbit_ids": [60, 63, 70]},
    {"stratum_id": "mixed_67_74", "orbit_ids": [67, 74]},
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def paired_stats(vals, m_bonf):
    a = np.asarray(vals, dtype=float)
    n = a.size; df = n - 1
    mean = float(a.mean()); sd = float(a.std(ddof=1)); se = sd / math.sqrt(n)
    p_two = float(2 * (1 - student_t.cdf(abs(mean / se), df=df))) if se > 0 else 0.0
    p_bonf = float(min(1.0, m_bonf * p_two))
    tc_nom = float(student_t.ppf(0.975, df=df))
    tc_bon = float(student_t.ppf(1 - 0.05 / (2 * m_bonf), df=df))
    return {"n": n, "df": df, "mean": mean, "sd": sd, "se": se,
            "ci95_nominal": [mean - tc_nom * se, mean + tc_nom * se],
            "ci95_bonf": [mean - tc_bon * se, mean + tc_bon * se],
            "p_two": p_two, "p_two_bonf": p_bonf,
            "unit_values": [float(x) for x in a]}


def stag(sigma):
    return f"s{str(sigma).replace('.', 'p')}"


# --------------------------------------------------------------- A3-6R reconstruction
def noise_file(cond, seed, mp, task, model, sigma):
    if cond == "HIST":
        return os.path.join(DATA, "paper_a-a3_4r/g3_noise", f"seed{seed}",
                            f"{mp}_{stag(sigma)}_{task}_{model}.npz")
    return os.path.join(DATA, "paper_a-a3_6r/gate4/new", cond, f"seed{seed}",
                        f"{mp}_{stag(sigma)}_{task}_{model}.npz")


def reconstruct_a36r():
    hist_sigmas = [0.0, 0.5, 1.0, 1.5, 2.0]
    new_sigmas = [0.0, 1.0, 2.0]
    # G_t(cond, sigma, seed, task) per seed (mappings averaged)
    G = {}
    raw = {}
    max_sigma0_diff = 0.0
    file_count = 0
    for cond, sigmas in (("HIST", hist_sigmas), *[(c, new_sigmas) for c in CONDS]):
        for s in SEEDS:
            for sigma in sigmas:
                st = stag(sigma)
                for task in TASKS:
                    vals_add = []; vals_concat = []
                    for mp in MPS:
                        za = np.load(noise_file(cond, s, mp, task, "NL_ADD", sigma))
                        zc = np.load(noise_file(cond, s, mp, task, "CONCAT", sigma))
                        file_count += 2
                        vals_add.append(float(za["raw_nll"]))
                        vals_concat.append(float(zc["raw_nll"]))
                    ra = float(np.mean(vals_add)); rc = float(np.mean(vals_concat))
                    raw[(cond, sigma, s, task)] = {"NL_ADD": ra, "CONCAT": rc}
                    G[(cond, sigma, s, task)] = ra - rc
    # sigma=0 equality across new conditions and HIST
    for c in CONDS:
        for s in SEEDS:
            for task in TASKS:
                max_sigma0_diff = max(max_sigma0_diff, abs(G[(c, 0.0, s, task)] - G[("HIST", 0.0, s, task)]))
    # D_arch reconstruction and comparison to receipt
    receipt = json.load(open(os.path.join(R, "A3_6R_GATE4_NOISE_RECEIPT.json")))
    darch_mean_errors = []

    def d_vec(cond, sigma):
        return np.asarray([G[(cond, sigma, s, "Task_B")] - G[(cond, sigma, s, "Task_A")] for s in SEEDS])

    darch_recon = {}
    for cond, sigmas in (("HIST", hist_sigmas), *[(c, new_sigmas) for c in CONDS]):
        for sigma in sigmas:
            if cond == "HIST" and sigma not in (0.0, 1.0, 2.0):
                continue
            key_sigma = str(float(sigma))
            rec_mean = receipt["summaries"][cond][f"D_sigma{key_sigma}"]["mean"]
            mean = float(d_vec(cond, sigma).mean())
            darch_recon[f"{cond}|{sigma}"] = {"mean": mean, "receipt_mean": rec_mean,
                                              "abs_err": abs(mean - rec_mean)}
            darch_mean_errors.append(abs(mean - rec_mean))
    # task-specific noise gains vs clean, and condition vs HIST at same sigma
    noise_gain = {}
    for c in CONDS:
        for sigma in [1.0, 2.0]:
            for task in TASKS:
                vals = [G[(c, sigma, s, task)] - G[(c, 0.0, s, task)] for s in SEEDS]
                noise_gain[(c, sigma, task)] = paired_stats(vals, 12)
    cond_gain = {}
    for c in CONDS:
        for sigma in [1.0, 2.0]:
            for task in TASKS:
                vals = [G[(c, sigma, s, task)] - G[("HIST", sigma, s, task)] for s in SEEDS]
                cond_gain[(c, sigma, task)] = paired_stats(vals, 12)
    hist_task_gains = {}
    for sigma in hist_sigmas:
        for task in TASKS:
            vals = [G[("HIST", sigma, s, task)] - G[("HIST", 0.0, s, task)] for s in SEEDS]
            hist_task_gains[f"{sigma}|{task}"] = paired_stats(vals, 10)

    def unpack(d):
        out = []
        for (c, sigma, task), st in d.items():
            out.append({"condition": c, "sigma": sigma, "task": task, **st})
        return out

    checks = {
        "all_files_present": bool(file_count == (5 * 5 + 3 * 5 * 3) * 2 * 2 * 2),
        "sigma0_equal_hist": bool(max_sigma0_diff <= 1e-12),
        "darch_reconstruction_matches_receipt": bool(max(darch_mean_errors) <= 1e-9),
    }
    return {
        "status": "A3_8A_A36R_NOISE_RECONSTRUCTED" if all(checks.values()) else "FAILED",
        "checks": checks, "file_count": file_count,
        "max_sigma0_gain_diff_vs_hist": max_sigma0_diff,
        "darch_mean_max_abs_err": float(max(darch_mean_errors)),
        "darch_by_condition_sigma": darch_recon,
        "G_task_means": {
            f"{c}|{sigma}|{task}": {
                "G_mean": float(np.mean([G[(c, sigma, s, task)] for s in SEEDS])),
                "G_seed_values": [float(G[(c, sigma, s, task)]) for s in SEEDS],
            } for c, sigmas in (("HIST", hist_sigmas), *[(x, new_sigmas) for x in CONDS])
            for sigma in sigmas for task in TASKS},
        "task_specific_noise_gain_vs_clean": unpack(noise_gain),
        "condition_task_gain_vs_HIST": unpack(cond_gain),
        "historical_task_gain_vs_clean": hist_task_gains,
    }


# --------------------------------------------------------------- A3-7 CORR
def verify_a37_corr():
    rows = list(csv.DictReader(open(os.path.join(P, "A3_7_SYNTHETIC_EVIDENCE.csv"), encoding="utf-8")))
    corr = [r for r in rows if r["channel_family"] == "CORR"]
    groups = defaultdict(list)
    for r in corr:
        groups[(r["orbit_id"], r["orientation"], r["eps1"])].append(r)
    max_dM = 0.0; max_dA_dMI = 0.0; max_dA_neg_dB = 0.0; max_MI_identity = 0.0
    for key, g in groups.items():
        g.sort(key=lambda x: float(x["corr"]))
        M0 = float(g[0]["M"]); A0 = float(g[0]["A_repr"]); B0 = float(g[0]["B"])
        MI0 = float(g[0]["MI_R1R2_Y"]); H0 = float(g[0]["latent_H_y"])
        for x in g:
            M = float(x["M"]); A = float(x["A_repr"]); B = float(x["B"]); MI = float(x["MI_R1R2_Y"])
            max_dM = max(max_dM, abs(M - M0))
            max_dA_dMI = max(max_dA_dMI, abs((A - A0) - (MI - MI0)))
            max_dA_neg_dB = max(max_dA_neg_dB, abs((A - A0) + (B - B0)))
            max_MI_identity = max(max_MI_identity, abs(MI - (H0 - B)))
    checks = {
        "counts_36_groups_180_rows": bool(len(groups) == 36 and len(corr) == 180),
        "additive_nll_invariant": bool(max_dM <= 1e-12),
        "delta_A_equals_delta_MI": bool(max_dA_dMI <= 1e-12),
        "delta_A_equals_minus_delta_B": bool(max_dA_neg_dB <= 1e-12),
        "MI_equals_H_minus_B": bool(max_MI_identity <= 1e-12),
    }
    return {"status": "A3_8A_A37_CORR_VERIFIED" if all(checks.values()) else "FAILED",
            "checks": checks, "n_groups": len(groups), "n_rows": len(corr),
            "max_abs_M_change_within_group": max_dM,
            "max_abs_deltaA_minus_deltaMI": max_dA_dMI,
            "max_abs_deltaA_plus_deltaB": max_dA_neg_dB,
            "max_abs_MI_minus_HminusB": max_MI_identity}


# --------------------------------------------------------------- cached CREMA-D
def cached_cremad_feasibility():
    man_path = os.path.join(DATA, "paper_a-a1e0r2/role_dataset/protocol_r_role_manifest_private_v1.json")
    d = json.load(open(man_path)); rows = d["rows"]
    clip_emo = {}
    for r in rows:
        clip_emo.setdefault(str(r["video_clip_id"]), int(r["original_emotion"]))
    role_rows = {rr: sorted([r for r in rows if r["role"] == rr], key=lambda x: int(x["row_index_in_role"]))
                 for rr in ROLE_NAMES}
    checks = {}
    role_info = {}
    all_support = {}
    for rr in ROLE_NAMES:
        rr_rows = role_rows[rr]
        a = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/audio/{rr}_features.npy"))
        v = np.load(os.path.join(DATA, f"paper_a-a1e1a/features/features_v1/video/{rr}_features.npy"))
        rows_match = len(rr_rows) == a.shape[0] == v.shape[0]
        finite = bool(np.isfinite(a).all() and np.isfinite(v).all())
        shapes = (a.shape, v.shape)
        vid_unique = len(set(r["video_clip_id"] for r in rr_rows)) == len(rr_rows)
        # repeated audio feature identity
        seen = {}; max_audio_rep_diff = 0.0; n_rep = 0
        for i, r in enumerate(rr_rows):
            cid = str(r["audio_source_clip_id"])
            if cid in seen:
                n_rep += 1
                max_audio_rep_diff = max(max_audio_rep_diff, float(np.max(np.abs(a[i] - seen[cid]))))
            else:
                seen[cid] = a[i]
        # support/counts
        support = set(); counts = Counter()
        for r in rr_rows:
            i = int(r["original_emotion"]); j = int(clip_emo[str(r["audio_source_clip_id"])])
            support.add((i, j)); counts[(i, j)] += 1
        all_support[rr] = support
        # donor role-local: donor clip appears as video clip within same role?
        role_video_clips = set(str(r["video_clip_id"]) for r in rr_rows)
        donor_local = all(str(r["audio_source_clip_id"]) in role_video_clips or str(r["audio_source_clip_id"]) in clip_emo
                          for r in rr_rows)
        donor_in_role_video = sum(1 for r in rr_rows if str(r["audio_source_clip_id"]) in role_video_clips)
        # feature donor consistency counts from clip_emo
        labels = Counter(int(r["label"]) for r in rr_rows)
        orig = Counter(int(r["original_emotion"]) for r in rr_rows)
        ironic = sum(bool(r["is_ironic"]) for r in rr_rows)
        role_info[rr] = {
            "n_rows": len(rr_rows), "audio_shape": list(shapes[0]), "video_shape": list(shapes[1]),
            "rows_match_features": bool(rows_match), "features_finite": finite,
            "unique_video_clips": len(set(r["video_clip_id"] for r in rr_rows)),
            "video_clip_unique": bool(vid_unique),
            "repeated_audio_clips": int(n_rep), "max_repeated_audio_feature_diff": max_audio_rep_diff,
            "support_size": len(support), "support_cells": sorted(support),
            "min_cell_count": int(min(counts[c] for c in support)),
            "max_cell_count": int(max(counts[c] for c in support)),
            "min_cell": list(min(counts, key=lambda c: counts[c])),
            "max_cell": list(max(counts, key=lambda c: counts[c])),
            "label_counts": {str(k): int(v) for k, v in sorted(labels.items())},
            "original_emotion_counts": {str(k): int(v) for k, v in sorted(orig.items())},
            "ironic_count": int(ironic),
            "donor_clip_in_same_role_video_set": int(donor_in_role_video),
            "n_unique_audio_source_clips": len(seen),
            "video_speakers": len(set(str(r["video_speaker_id"]) for r in rr_rows)),
            "audio_source_speakers": len(set(str(r["audio_speaker_id"]) for r in rr_rows)),
        }
    # speaker disjointness
    v_sets = {rr: set(str(r["video_speaker_id"]) for r in role_rows[rr]) for rr in ROLE_NAMES}
    a_sets = {rr: set(str(r["audio_speaker_id"]) for r in role_rows[rr]) for rr in ROLE_NAMES}
    v_overlap = {f"{a}|{b}": len(v_sets[a] & v_sets[b]) for i, a in enumerate(ROLE_NAMES) for b in ROLE_NAMES[i + 1:]}
    a_overlap = {f"{a}|{b}": len(a_sets[a] & a_sets[b]) for i, a in enumerate(ROLE_NAMES) for b in ROLE_NAMES[i + 1:]}
    support19 = sorted(all_support["source_train"])
    same_support = all(all_support[rr] == set(support19) for rr in ROLE_NAMES)
    # compare construction counts exactly
    cf = np.load(os.path.join(DATA, "paper_a-a1e1c/construction_v1/construction_joint_counts_private_v1.npz"))
    count_mismatch = 0
    for rr in ROLE_NAMES:
        arr = np.zeros((6, 6, 7), dtype=np.int64)
        for r in role_rows[rr]:
            i = int(r["original_emotion"]); j = int(clip_emo[str(r["audio_source_clip_id"])]); y = int(r["label"])
            arr[i, j, y] += 1
        if not np.array_equal(arr, cf[rr + "__counts"]):
            count_mismatch += 1
    checks = {
        "all_roles_rows_match_features": bool(all(role_info[rr]["rows_match_features"] for rr in ROLE_NAMES)),
        "all_features_finite": bool(all(role_info[rr]["features_finite"] for rr in ROLE_NAMES)),
        "all_video_clips_unique": bool(all(role_info[rr]["video_clip_unique"] for rr in ROLE_NAMES)),
        "repeated_audio_features_identical": bool(all(role_info[rr]["max_repeated_audio_feature_diff"] == 0.0 for rr in ROLE_NAMES)),
        "speaker_disjoint_video": bool(all(v == 0 for v in v_overlap.values())),
        "speaker_disjoint_audio_source": bool(all(v == 0 for v in a_overlap.values())),
        "support_19_identical_all_roles": bool(same_support and len(support19) == 19),
        "counts_match_A1E1C_construction": bool(count_mismatch == 0),
        "all_7_labels_present_each_role": bool(all(len(role_info[rr]["label_counts"]) == 7 for rr in ROLE_NAMES)),
        "all_6_original_emotions_present_each_role": bool(all(len(role_info[rr]["original_emotion_counts"]) == 6 for rr in ROLE_NAMES)),
    }
    return {"status": "A3_8A_CACHED_CREMAD_FEASIBLE" if all(checks.values()) else "FAILED",
            "checks": checks, "support19": support19, "role_info": role_info,
            "video_speaker_overlap": v_overlap, "audio_source_speaker_overlap": a_overlap,
            "counts_mismatch_roles": count_mismatch,
            "feasibility_caveat": "All four roles structurally feasible with identical 19-cell support and speaker-disjoint roles; off-diagonal cell counts are sparse (min 2-8 in roles), so matched-cell evaluation requires cell weighting/balanced subsampling and per-cell uncertainty caveats."}


# --------------------------------------------------------------- four strata
def four_strata_feasibility():
    ot = {int(r["orbit_id"]): r for r in csv.DictReader(open(os.path.join(P, "A3_6_ORBIT_TABLE.csv"), encoding="utf-8"))}
    structural = []
    all_ok = True
    for st in STRATA:
        ids = st["orbit_ids"]
        keys = [ot[o]["match_key"] for o in ids]
        same_key = len(set(keys)) == 1
        feas = [o for o in ids if ot[o]["LP_feasible"] == "True"]
        infeas = [o for o in ids if ot[o]["LP_feasible"] == "False"]
        # reversals: pairs feasible vs infeasible; A_add feasible=0 < infeasible; S_BROJA comparison
        rev = 0; pairs = 0
        for f in feas:
            for g in infeas:
                pairs += 1
                if float(ot[f]["S_BROJA"]) > float(ot[g]["S_BROJA"]) + 1e-8:
                    rev += 1
        structural.append({
            "stratum_id": st["stratum_id"], "orbit_ids": ids,
            "match_keys_equal": bool(same_key),
            "orbit_sizes": {str(o): int(ot[o]["orbit_size"]) for o in ids},
            "labeled_functions": int(sum(int(ot[o]["orbit_size"]) for o in ids)),
            "feasible_orbits": feas, "infeasible_orbits": infeas,
            "feasible_count": len(feas), "infeasible_count": len(infeas),
            "labeled_feasible": int(sum(int(ot[o]["orbit_size"]) for o in feas)),
            "labeled_infeasible": int(sum(int(ot[o]["orbit_size"]) for o in infeas)),
            "S_BROJA_range": [float(min(float(ot[o]["S_BROJA"]) for o in ids)), float(max(float(ot[o]["S_BROJA"]) for o in ids))],
            "A_add_range": [float(min(float(ot[o]["A_add"]) for o in ids)), float(max(float(ot[o]["A_add"]) for o in ids))],
            "feasible_infeasible_pairs": pairs, "feasible_infeasible_reversals": rev,
            "has_both_classes": bool(len(feas) > 0 and len(infeas) > 0),
        })
        all_ok = all_ok and same_key and len(feas) > 0 and len(infeas) > 0
    # cached CREMA-D count matrix over 19 support cells (from construction npz)
    cf = np.load(os.path.join(DATA, "paper_a-a1e1c/construction_v1/construction_joint_counts_private_v1.npz"))
    # balanced ordered maps 6->3 with fiber size 2
    maps = []
    for perm in itertools.permutations(range(6)):
        # canonical assignments with each group size2 in order; generate ordered assignments directly
        pass
    # generate all ordered maps g:0..5 ->0,1,2 each count2
    maps = []
    def rec(vals, counts):
        if len(vals) == 6:
            maps.append(tuple(vals)); return
        for lab in range(3):
            if counts[lab] < 2:
                counts[lab] += 1; vals.append(lab); rec(vals, counts); vals.pop(); counts[lab] -= 1
    rec([], [0, 0, 0])
    assert len(maps) == 90
    # precompute for each role and mapping pair counts? 8100 pairs; compute grouped counts
    # role cell counts from cf summed over labels
    role_cc = {rr: cf[rr + "__counts"].sum(axis=2).astype(np.int64) for rr in ROLE_NAMES}
    # Precompute for each map: for each emotion pair cell linear combination? Direct loop over 19 cells is fine 8100*19*4 ~600k
    support = [(i, j) for i in range(6) for j in range(6) if role_cc["source_train"][i, j] > 0]
    best = None; feasible_pairs = 0; equal_pairs = 0
    # speed: loop maps pairs
    for gi in maps:
        # group counts for role? We'll loop second map
        for gj in maps:
            min_all = 10**18; ok = True
            role_mins = {}
            equal_all = True
            for rr in ROLE_NAMES:
                cnt = role_cc[rr]
                gcell = np.zeros((3, 3), dtype=np.int64)
                for i, j in support:
                    gcell[gi[i], gj[j]] += int(cnt[i, j])
                mn = int(gcell.min())
                if mn <= 0:
                    ok = False; break
                role_mins[rr] = mn
                if mn < min_all:
                    min_all = mn
                if not np.all(gcell == gcell.flat[0]):
                    equal_all = False
            if not ok:
                continue
            feasible_pairs += 1
            if equal_all:
                equal_pairs += 1
            if best is None or min_all > best["min_count_all_roles"]:
                best = {"min_count_all_roles": int(min_all), "role_mins": role_mins,
                        "map_video": list(gi), "map_audio": list(gj),
                        "equal_cell_counts_all_roles": bool(equal_all)}
    realization = {
        "n_balanced_maps_per_modality": len(maps),
        "n_map_pairs": len(maps) ** 2,
        "n_pairs_covering_all9_cells_in_all_roles": int(feasible_pairs),
        "n_pairs_equal_counts_all9_cells_all_roles": int(equal_pairs),
        "best_pair": best,
        "max_balanced_subsample_per_role_cells": (9 * best["min_count_all_roles"]) if best else 0,
        "caveat": "Any 3x3 orbit matrix can be assigned to grouped cells once a covering balanced mapping exists; exact raw-count matched strata require equal cell counts or cell weighting/balanced subsampling; no pair yields exactly equal raw counts in all roles." if best and equal_pairs == 0 else "see counts",
    }
    # per role min cell count for best mapping separately if best
    checks = {
        "four_strata_structural_keys_match": bool(len(structural) == 4 and all(x["match_keys_equal"] for x in structural)),
        "all_four_strata_have_feasible_and_infeasible_orbits": bool(all_ok),
        "all_balanced_maps_generated_90": bool(len(maps) == 90),
        "cached_cremad_has_covering_balanced_mapping": bool(feasible_pairs > 0),
    }
    return {"status": "A3_8A_FOUR_STRATA_FEASIBILITY_VERIFIED" if all(checks.values()) else "FAILED",
            "checks": checks, "structural": structural,
            "cached_cremad_realization": realization}


def main():
    t0 = __import__("time").time()
    fr = json.load(open(FREEZE)); assert fr["protocol_sha256"] == sha(PROTO)
    a36r = reconstruct_a36r()
    a37 = verify_a37_corr()
    cached = cached_cremad_feasibility()
    strata = four_strata_feasibility()
    checks = {
        "A3_6R_reconstruction": bool(a36r["status"] == "A3_8A_A36R_NOISE_RECONSTRUCTED" and all(a36r["checks"].values())),
        "A3_7_CORR_verification": bool(a37["status"] == "A3_8A_A37_CORR_VERIFIED" and all(a37["checks"].values())),
        "cached_CREMAD_feasibility": bool(cached["status"] == "A3_8A_CACHED_CREMAD_FEASIBLE" and all(cached["checks"].values())),
        "four_strata_feasibility": bool(strata["status"] == "A3_8A_FOUR_STRATA_FEASIBILITY_VERIFIED" and all(strata["checks"].values())),
    }
    status = "A3_8A_RECONSTRUCTION_FEASIBILITY_VERIFIED" if all(checks.values()) else "A3_8A_RECONSTRUCTION_FEASIBILITY_FAILED"
    out = {"schema_version": "paper_a_a3_8a_reconstruction_feasibility_v1", "status": status,
           "protocol_sha256": sha(PROTO), "checks": checks,
           "A3_6R_task_specific_noise_gains": a36r,
           "A3_7_CORR_invariance": a37,
           "cached_CREMAD_feasibility": cached,
           "four_matched_strata_feasibility": strata,
           "elapsed_s": __import__("time").time() - t0}
    json.dump(out, open(OUT, "w"), indent=2, sort_keys=True)
    print(json.dumps({"status": status, "checks": checks,
                      "A36R_checks": a36r["checks"], "A37": a37,
                      "cached_checks": cached["checks"],
                      "cached_min_cells": {rr: cached["role_info"][rr]["min_cell_count"] for rr in ROLE_NAMES},
                      "strata_checks": strata["checks"],
                      "strata_realization": {k: v for k, v in strata["cached_cremad_realization"].items() if k != "caveat"},
                      "elapsed_s": out["elapsed_s"]}, indent=2, default=str))
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
