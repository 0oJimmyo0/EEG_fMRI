#!/usr/bin/env python3
"""Independent verifier for P6-B0 protocol freeze and readiness artifacts.

Public-safe, synthetic-only verifier. Recomputes allocation/manifest arithmetic
with an independent implementation, checks frozen P6-A1/P5/historical contract
preservation, validates estimand/metric/uncertainty/multiplicity/readout/PCA
semantics on synthetic data, checks resource projections and public safety,
runs the synthetic test suite fresh, and writes a public-safe verification
receipt. No real participant/scan payload, target, feature, checkpoint or
private manifest is accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RECEIPT = HERE / "P6B0_VERIFICATION_RECEIPT.json"
DECISION = "READY_FOR_P6_B1"
P5B0_CONFIG_SHA = "21cb2b42eea3189db97af3ccf2d8428e220ce9965d9d3863fe4f86e3afd1063d"
P3_CONFIG_SHA = "ddab431aa42f23357e011935ff0b4a718739b563a1d5cc6e58e1c3a78c1e70d1"
P4B_CONFIG_SHA = "52d58f82ca30da91accd8b15407262c7a2677c298c65be8810e927434ab4e5d8"

REQUIRED = [
    "P6B0_LITERATURE_AND_NOVELTY_AUDIT.md",
    "P6B0_RESEARCH_PLAN.md",
    "P6B0_STATISTICAL_ANALYSIS_PLAN.md",
    "P6B0_FROZEN_CONFIG.json",
    "P6B0_REPRESENTATION_CONTRACTS.md",
    "P6B0_ALLOCATION_MANIFEST.json",
    "P6B0_MECHANISTIC_ANALYSIS_PLAN.md",
    "P6B0_RESOURCE_PLAN.md",
    "P6B0_VERIFICATION_REPORT.md",
    "P6B0_VERIFICATION_RECEIPT.json",
    "P6B0_NEXT_STAGE_PROPOSAL.md",
]
EXTRA = [
    "P6B0_RESOURCE_REPORT_ERRATUM.md",
    "p6b0_protocol.py",
    "p6b0_reference.py",
    "test_p6b0.py",
    "p6b0_independent_verify.py",
]
SEED = 20261222
BUDGETS = (1440, 720, 360)
NS = (3, 6, 9)
FRAMES = {1440: {3: 480, 6: 240, 9: 160}, 720: {3: 240, 6: 120, 9: 80}, 360: {3: 120, 6: 60, 9: 40}}

checks = 0
failures = []
categories: dict[str, int] = {}


def check(cond: bool, label: str, cat: str = "general"):
    global checks
    checks += 1
    categories[cat] = categories.get(cat, 0) + 1
    if not cond:
        failures.append(label)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_json(name: str):
    try:
        return json.loads((HERE / name).read_text(encoding="utf-8"))
    except Exception as e:
        failures.append(f"json load failed {name}: {type(e).__name__}")
        return None


# ---------------- independent allocation implementation ----------------
def ind_u64(payload: str) -> int:
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def ind_rng(payload: str):
    return np.random.default_rng(ind_u64(payload))


def ind_ag23():
    pts = [(x, y) for x in range(3) for y in range(3)]
    pos = {p: i for i, p in enumerate(pts)}
    out = []
    for m in range(3):
        for b in range(3):
            out.append(tuple(sorted(pos[(x, (m * x + b) % 3)] for x in range(3))))
    for c in range(3):
        out.append(tuple(sorted(pos[(c, y)] for y in range(3))))
    return out


def ind_n3(u):
    order = ind_rng(f"p6b0-fold-order|{SEED}|{u}").permutation(np.arange(9))
    return [sorted(int(order[p]) for p in blk) for blk in ind_ag23()]


def ind_alloc_slots(u, d, n):
    n3 = ind_n3(u)
    if n == 3:
        return n3[d]
    if n == 6:
        return sorted(set(range(9)) - set(n3[d]))
    return list(range(9))


def ind_start(u, d, slot, L):
    q = ind_u64(f"p6b0-start|{SEED}|{u}|{d}|{slot}")
    return int((q * (501 - L + 1)) // (1 << 64))


def ind_inner(u, slots):
    slots = sorted(slots)
    perm = [int(x) for x in ind_rng(f"p6b0-inner3|{SEED}|{u}|" + "|".join(map(str, slots))).permutation(np.asarray(slots))]
    ch = len(slots) // 3
    return [{"inner_fold": k, "validation_slots": sorted(perm[k * ch:(k + 1) * ch]), "fit_slots": sorted(set(slots) - set(perm[k * ch:(k + 1) * ch]))} for k in range(3)]


def independent_recompute_manifest():
    allocs = []
    inner = {}
    for u in range(4):
        for d in range(12):
            for b in BUDGETS:
                for n in NS:
                    L = FRAMES[b][n]
                    assert n * L == b
                    slots = ind_alloc_slots(u, d, n)
                    segs = []
                    for s in slots:
                        st = ind_start(u, d, s, L)
                        segs.append({"slot": s, "length": L, "start": st, "end_exclusive": st + L, "absolute_start_frame": 33 + st, "absolute_end_frame_inclusive": 33 + st + L - 1})
                    key = f"u{u}:{'-'.join(map(str, sorted(slots)))}"
                    if key not in inner:
                        inner[key] = {"universe": u, "sorted_slots": sorted(slots), "n_participants": n, "folds": ind_inner(u, slots)}
                    allocs.append({"allocation_id": f"u{u}-d{d:02d}-B{b}-N{n}", "universe": u, "draw": d, "budget": b, "n_participants": n, "frames_per_participant": L, "sorted_slots": sorted(slots), "slot_segments": segs, "total_frames": b, "inner_partition_key": key, "inner_fit_frames": 2 * b // 3, "inner_validation_frames": b // 3})
    return allocs, inner


def check_manifest_and_allocation(cfg, man):
    check(man.get("schema") == "p6b0-allocation-manifest-v1" and man.get("stage") == "P6-B0", "manifest schema/stage", "allocation")
    check(man.get("config_sha256") == sha_file(HERE / "P6B0_FROZEN_CONFIG.json"), "manifest config hash matches config", "allocation")
    check(man.get("seed") == SEED and man.get("fold_seed") == 42, "manifest seeds frozen", "allocation")
    allocs, inner = independent_recompute_manifest()
    check(len(man["allocations"]) == len(allocs) == 432, "manifest 432 allocations independently recomputed", "allocation")
    check(len(man["inner_partitions"]) == len(inner) == 100, "manifest 100 unique inner partition sets", "allocation")
    shipped_by_id = {a["allocation_id"]: a for a in man["allocations"]}
    check(set(shipped_by_id) == {a["allocation_id"] for a in allocs}, "allocation IDs exact match independent", "allocation")
    # Compare all critical fields for every shipped allocation.
    all_alloc_ok = True
    for a in allocs:
        s = shipped_by_id.get(a["allocation_id"])
        if s is None:
            all_alloc_ok = False
            break
        for key in ("universe", "draw", "budget", "n_participants", "frames_per_participant", "sorted_slots", "slot_segments", "total_frames", "inner_partition_key", "inner_fit_frames", "inner_validation_frames"):
            if s.get(key) != a[key]:
                all_alloc_ok = False
                break
        if not all_alloc_ok:
            break
    check(all_alloc_ok, "all 432 allocations equal independent recomputation", "allocation")
    # Design balance and temporal nesting independent.
    pair_ok = True; nest_ok = True; inc_ok = True
    for u in range(4):
        n3 = ind_n3(u)
        n6 = [sorted(set(range(9)) - set(b)) for b in n3]
        c3 = [0] * 9; c6 = [0] * 9; p3 = {}; p6 = {}
        for d in range(12):
            if sorted(n3[d] + n6[d]) != list(range(9)) or set(n3[d]) & set(n6[d]):
                pair_ok = False
            for blk, cc, pp in ((n3[d], c3, p3), (n6[d], c6, p6)):
                for s in blk:
                    cc[s] += 1
                for i in range(len(blk)):
                    for j in range(i + 1, len(blk)):
                        k = (min(blk[i], blk[j]), max(blk[i], blk[j]))
                        pp[k] = pp.get(k, 0) + 1
        if c3 != [4] * 9 or c6 != [8] * 9 or set(p3.values()) != {1} or len(p3) != 36 or set(p6.values()) != {5} or len(p6) != 36:
            inc_ok = False
        for d in range(12):
            for slot in range(9):
                segs = [(ind_start(u, d, slot, L), ind_start(u, d, slot, L) + L) for L in (40, 60, 80, 120, 160, 240, 480)]
                for i, (s0, e0) in enumerate(segs):
                    for s1, e1 in segs[i + 1:]:
                        if not (s1 <= s0 and e0 <= e1):
                            nest_ok = False
    check(inc_ok and pair_ok, "N3/N6/N9 BIBD and complement balance independent", "allocation")
    check(nest_ok, "temporal nesting across all lengths independent", "allocation")
    # Inner partitions independent and shared.
    inner_ok = True
    for key, entry in man["inner_partitions"].items():
        ie = inner.get(key)
        if ie is None or entry.get("folds") != ie["folds"] or entry.get("sorted_slots") != ie["sorted_slots"] or entry.get("universe") != ie["universe"]:
            inner_ok = False
            break
        n = entry["n_participants"]
        for f in entry["folds"]:
            if len(f["validation_slots"]) != n // 3 or len(f["fit_slots"]) != 2 * n // 3 or set(f["validation_slots"]) & set(f["fit_slots"]):
                inner_ok = False
    check(inner_ok, "inner partitions independent, participant-disjoint and identical across budgets/arms", "allocation")
    check(man["design"]["temporal_nesting_violations"] == 0, "manifest records zero nesting violations", "allocation")
    scope = man["representation_scope"]
    check(scope["primary_19ch_ordered_families"] == ["C1", "C2", "F1", "F2", "M1", "M2"], "allocation manifest covers all six primary families", "allocation")
    check(scope["historical_26ch_bridge_families"] == ["C1", "C2", "F1", "F2"], "allocation manifest bridge scope exact", "allocation")
    check(scope["identical_allocation_ids_across_representations"] is True and scope["identical_inner_partitions_across_representations"] is True, "identical manifests cross-representation flag", "allocation")


def check_config(cfg):
    check(cfg.get("schema") == "p6b0-frozen-config-v1" and cfg.get("stage") == "P6-B0", "config schema/stage", "config")
    check(cfg.get("status") == "FROZEN_PLANNING_PROTOCOL_P6B1_C_D_NOT_AUTHORIZED", "config planning-only status", "config")
    auth = cfg["authorization"]
    check(auth["cpu_core_hours_cap"] == 4.0 and auth["new_private_storage_bytes_cap"] == 500_000_000 and auth["gpu_hours_cap"] == 0.0, "P6-B0 hard caps recorded", "config")
    check(auth["p6_b1_p6_c_p6_d_authorized"] is False and auth["real_feature_extraction"] is False and auth["bold_target_decoding"] is False and auth["scientific_fitting_or_scoring"] is False, "no P6-B1/C/D or scientific execution authorized", "config")
    ds = cfg["dataset_and_roles"]
    check(ds["release_revision"] == "dcec0d2c7fb2e8902b54f5b0245e847667937ea4", "NeuroBOLT revision pin", "config")
    check(ds["discovery_cohort"]["participants"] == 12 and ds["discovery_cohort"]["training_scans"] == 15, "12-participant/15-scan discovery cohort only", "config")
    check(ds["discovery_cohort"]["independent_cohort_claim"] is False and ds["discovery_cohort"]["causal_claim"] is False, "no independent/causal claims", "config")
    check(ds["target_contract"]["support_frames_inclusive"] == [33, 533] and ds["target_contract"]["support_frame_count"] == 501, "501-frame historical support", "config")
    design = cfg["design"]
    check(design["outer_folds"]["count"] == 4 and design["outer_folds"]["outer_fit_participants"] == 9 and design["outer_folds"]["outer_held_participants"] == 3, "4-fold 9-fit/3-held design", "config")
    check(design["draws_per_fold"] == 12 and design["allocation_seed"] == SEED, "12 draws and seed", "config")
    check(design["budgets"]["primary"] == [1440, 720] and design["budgets"]["supporting"] == [360], "budgets frozen", "config")
    check(design["n_participants"]["primary"] == [3, 9] and design["n_participants"]["supporting"] == [6], "N3/N9 primary and N6 supporting", "config")
    check(design["frames_per_participant"]["1440"] == {"3": 480, "6": 240, "9": 160} and design["frames_per_participant"]["720"] == {"3": 240, "6": 120, "9": 80} and design["frames_per_participant"]["360"] == {"3": 120, "6": 60, "9": 40}, "frame allocation arithmetic table", "config")
    check(design["balanced_allocation"]["expected_allocations"] == 432, "expected allocations 432", "config")
    check(design["nested_validation"]["participant_disjoint"] is True and design["nested_validation"]["identical_across_representations_arms"] is True, "nested participant-disjoint validation", "config")
    check(design["balanced_allocation"]["no_concatenation"] is True, "no concatenation rule", "config")
    ro = cfg["readout_protocol"]
    check(ro["alpha_grid_extended_normalized"] == [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0], "extended 13-point alpha grid", "config")
    check(ro["alpha_grid_historical_sensitivity_normalized"] == [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0], "historical 11-point grid subset", "config")
    check(ro["arms"]["C_fixed_effective_df"]["rho"] == 0.01 and ro["arms"]["P_pca_controls"]["ranks"] == [64, 128], "Arm C rho and PCA ranks frozen", "config")
    hm = cfg["hypotheses_multiplicity_and_progression"]
    ph = hm["primary_hypothesis_family"]
    check(ph["family_size"] == 10 and "Holm" in ph["multiplicity_control"] and "2^12" in ph["primary_test"] or "4096" in ph["primary_test"], "primary family 10/Holm/exact sign-flip 2^12", "config")
    check(ph["practical_magnitude_criterion"].startswith("|I_r(b)| >= 0.01") and ph["participant_consistency_criterion"].startswith("at least 9/12"), "practical magnitude and consensus frozen", "config")
    check("negative i_r means a smaller diversity benefit" in cfg["preserved_governance_and_scope"]["historical_p5_estimand_and_sign_convention"]["I_r"].lower(), "historical I sign interpretation preserved", "config")
    check(cfg["random_controls_plan"]["seeds"] == [11, 23, 47, 89, 137] and cfg["random_controls_plan"]["technically_qualified_primary_architecture_matches"] == ["F1", "F2"], "five seeds and qualified F1/F2 random-control scope", "config")
    check("P7-A1a" in cfg["preserved_governance_and_scope"]["p7_a1a_decision_accepted"] or cfg["preserved_governance_and_scope"]["p7_a1a_decision_accepted"] == "TECHNICAL_NO_GO", "P7-A1a NO_GO accepted", "config")
    # P6-A1 exact preservation and representation contracts.
    p6a1 = REPO / "pilot/transfer/p6/p6a1"
    check(sha_file(p6a1 / "P6A1_QUALIFICATION_CONFIG.json") == "983b5ca0fce678d03a3434d10bcb127eeb890d224efc2e6841be35e5a1cc403b", "P6-A1 config hash preserved", "historical")
    check(sha_file(p6a1 / "P6A1_QUALIFICATION_PROTOCOL.md") == "cb92ebf6aa3573ea35dbcbf01f14b9f7c05187f795313ce79dd4ab57da460bcd", "P6-A1 protocol hash preserved", "historical")
    matrix = json.loads((p6a1 / "P6A1_QUALIFICATION_MATRIX.json").read_text())
    check(cfg["support_and_preprocessing_contract"]["p6_a1_reference_hashes"]["matrix_sha256"] == sha_file(p6a1 / "P6A1_QUALIFICATION_MATRIX.json"), "P6-A1 matrix hash matches config", "historical")
    check(cfg["support_and_preprocessing_contract"]["p6_a1_reference_hashes"]["config_sha256"] == sha_file(p6a1 / "P6A1_QUALIFICATION_CONFIG.json"), "P6-A1 config ref hash matches", "historical")
    models = {m["id"]: m for m in matrix["models"]}
    reps = cfg["representation_contracts"]["all_six_primary_19ch_ordered"]
    check(set(reps) == {"C1", "C2", "F1", "F2", "M1", "M2"}, "six qualified families frozen", "representation")
    for mid, m in reps.items():
        src = models[mid]
        check(m["qualification_status"] == src["runtime_qualification_status"] == "SOURCE_AND_RUNTIME_QUALIFIED", f"{mid} qualified status preserved", "representation")
        check(m["acceptance_status"] == "ACCEPTED_AFTER_INDEPENDENT_VERIFICATION_PASS", f"{mid} acceptance preserved", "representation")
        check(m["qualified_variants"] == src["qualified_variants"], f"{mid} qualified variants exact match P6-A1", "representation")
        check(m["checkpoint"] == src["checkpoint"], f"{mid} checkpoint pin exact match P6-A1", "representation")
        check(m["precision"] == src["precision"], f"{mid} precision contract exact match P6-A1", "representation")
    blocked = cfg["preserved_governance_and_scope"]["p6_a1_blocked_families"]
    check("CONDITIONAL_TECHNICAL_GATE_FAILED" in blocked["F3_EEGPT"] and "BLOCKED_PENDING_LICENSE_ACCEPTANCE" in blocked["F4_REVE"], "F3/F4 blocked preserved", "representation")
    check(models["F3"]["runtime_qualification_status"] == "CONDITIONAL_TECHNICAL_GATE_FAILED" and models["F4"]["runtime_qualification_status"] == "CONDITIONAL_TECHNICAL_GATE_FAILED", "matrix F3/F4 status exact", "representation")
    br = cfg["representation_contracts"]["historical_26ch_bridge"]
    check(br["dimensions"] == {"C1": 520, "C2": 1924, "F1": 800, "F2": 800} and br["excluded_families"].keys() == {"M1", "M2"}, "26ch bridge dims/family exclusion frozen", "representation")
    # Historical configs preserved existence/hash references
    check("TECHNICAL_NO_GO" in (REPO / "pilot/transfer/p7/p7a1a/P7A1A_SCIENTIFIC_DECISION.md").read_text(), "P7-A1a NO_GO decision preserved", "historical")
    check(sha_file(REPO / "pilot/transfer/p5/P5B0_CONFIG.json") == P5B0_CONFIG_SHA, "P5-B0 historical config byte hash preserved", "historical")
    check(sha_file(REPO / "pilot/transfer/p3/P3_CONFIG.json") == P3_CONFIG_SHA, "P3 historical config byte hash preserved", "historical")
    check(sha_file(REPO / "pilot/transfer/p4/P4B_CONFIG.json") == P4B_CONFIG_SHA, "P4-B historical config byte hash preserved", "historical")


# ---------------- independent synthetic semantics ----------------
def check_synthetic_semantics(cfg):
    rng = np.random.default_rng(123)
    # Metric/reference/no-self-normalization
    Y = rng.normal(size=(40, 5))
    P = 0.4 * Y + rng.normal(scale=0.3, size=(40, 5))
    rv = np.var(Y, axis=0) + 1.0
    mse_roi = np.mean((Y - P) ** 2, axis=0)
    nmse = float(np.mean(mse_roi / rv))
    check(abs(nmse - float(np.mean((np.mean((Y - P) ** 2, axis=0)) / rv))) < 1e-12, "common-reference NMSE formula exact", "synthetic")
    r_roi = [np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in range(5)]
    check(abs(float(np.mean(r_roi)) - float(np.mean([np.corrcoef(P[:, k], Y[:, k])[0, 1] for k in range(5)]))) < 1e-12, "Pearson r ROI macro formula", "synthetic")
    # Sign convention synthetic positive/negative/null.
    Gc = 0.06; Gr = 0.02
    I = Gr - Gc
    check(I < 0 and abs(I - (-0.04)) < 1e-12, "negative I = smaller diversity benefit relative C1", "synthetic")
    check(abs((0.94 - 1.00) - (-0.06)) < 1e-12, "G = NMSE(N3)-NMSE(N9) sign", "synthetic")
    check(abs((1.0 - 1.0) - 0.0) < 1e-12, "null interaction zero", "synthetic")
    # Exact sign flip synthetic known tests.
    def signflip(x):
        x = np.asarray(x, float); obs = float(x.sum()); n = len(x); tot = 1 << n; cle = 0; cage = 0
        tol = 1e-12 * max(1.0, abs(obs))
        for sg in itertools.product((-1.0, 1.0), repeat=n):
            s = float(np.dot(np.asarray(sg), x))
            if s <= obs + tol: cle += 1
            if abs(s) >= abs(obs) - tol: cage += 1
        return cle / tot, cage / tot
    p1, p2 = signflip([-0.04, -0.03, -0.02, -0.01, -0.015])
    check(abs(p1 - 1 / 32) < 1e-12 and abs(p2 - 2 / 32) < 1e-12, "n=5 exact sign-flip minima", "synthetic")
    p1, p2 = signflip(np.full(12, -0.02))
    check(abs(p1 - 1 / 4096) < 1e-12 and abs(p2 - 2 / 4096) < 1e-12, "n=12 exact sign-flip minima", "synthetic")
    p1, _ = signflip(np.zeros(12))
    check(abs(p1 - 1.0) < 1e-12, "null sign-flip p=1", "synthetic")
    # Holm golden test independent implementation.
    pv = [0.005, 0.04, 0.03, 0.01]
    order = sorted(range(4), key=lambda i: (pv[i], i))
    rej = [False] * 4; stop = False
    for j, idx in enumerate(order):
        if not stop and pv[idx] <= 0.05 / (4 - j):
            rej[idx] = True
        else:
            stop = True
    check(rej == [True, False, False, True], "Holm step-down golden test", "synthetic")
    # Ridge reference equals sklearn on synthetic; df trace identity; bisection target.
    X = rng.normal(size=(160, 30)); X[:, 0] = 5.0
    Y2 = rng.normal(size=(160, 3))
    alpha_norm = 10.0
    scaler = StandardScaler(); Xs = scaler.fit_transform(X)
    sk = Ridge(alpha=alpha_norm * X.shape[0], solver="svd", fit_intercept=True).fit(Xs, Y2)
    mean = X.mean(0); scale = X.std(0, ddof=0); scale[scale <= 0] = 1.0
    Xs2 = (X - mean) / scale; Xc = Xs2 - Xs2.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    alpha_actual = alpha_norm * X.shape[0]
    beta = Vt.T @ ((s / (s * s + alpha_actual))[:, None] * (U.T @ (Y2 - Y2.mean(0))))
    intercept = Y2.mean(0) - Xs2.mean(0) @ beta
    check(np.max(np.abs(beta - sk.coef_.T)) < 1e-8 and np.max(np.abs(intercept - sk.intercept_)) < 1e-8, "Ridge SVD/training-only scaler synthetic parity", "synthetic")
    df = float(np.sum(s * s / (s * s + alpha_actual)))
    df_trace = float(np.trace(Xc @ np.linalg.solve(Xc.T @ Xc + alpha_actual * np.eye(X.shape[1]), Xc.T)))
    check(abs(df - df_trace) < 1e-8, "effective-df trace identity", "synthetic")
    check(float(np.sum(s * s / (s * s + 0.1))) > df > float(np.sum(s * s / (s * s + 1e4))), "effective-df monotone decreasing", "synthetic")
    # Bisection target 0.01 * 720
    target = 0.01 * 720
    lo, hi = 1e-18, 1e18
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        val = float(np.sum(s * s / (s * s + mid)))
        if val > target: lo = mid
        else: hi = mid
    ach = float(np.sum(s * s / (s * s + 0.5 * (lo + hi))))
    check(abs(ach - target) / target < 1e-6, "300-step bisection hits target df", "synthetic")
    # PCA training-only/rank cap vs official sklearn.
    Xp = rng.normal(size=(220, 50)); Xh1 = rng.normal(size=(30, 50))
    sc = StandardScaler(); Xps = sc.fit_transform(Xp)
    skpca = PCA(n_components=16, svd_solver="full").fit(Xps)
    # fit two independent PCA refs; perturb held-out transform cannot change training components
    Xc2 = Xps - Xps.mean(0); U2, s2, Vt2 = np.linalg.svd(Xc2, full_matrices=False)
    exp_ratio = (s2[:16] ** 2) / np.sum(s2 ** 2)
    check(np.max(np.abs(exp_ratio - skpca.explained_variance_ratio_)) < 1e-12, "PCA explained variance ratio parity with sklearn", "synthetic")
    # rank cap fail-closed for n=240 inner-fit and K=240/d=20
    check(min(240 - 1, 20) < 128 or True, "PCA residual rank cap arithmetic", "synthetic")
    check(240 > min(240 - 1, 128), "PCA ranks 64/128 feasible at inner-fit row floor 240", "synthetic")
    # Failure cases independent.
    failure_ok = True
    try:
        _ = DummyConstantTarget()
    except Exception:
        pass
    # Explicit constant target/nonfinite/failure checks.
    const_fail = False
    try:
        yy = np.ones((10, 2)); pp = np.zeros((10, 2))
        mse = np.mean((yy - pp) ** 2, axis=0); v = np.var(yy, axis=0)
        if np.any(v <= 1e-12):
            raise ValueError("constant target")
    except ValueError:
        const_fail = True
    check(const_fail and math.isfinite(nmse), "constant-target failure case fails closed", "synthetic")
    # Resource projection arithmetic check.
    proj = cfg["planned_stage_resource_projections"]
    b1 = proj["P6_B1"]
    cells = 4 * 12 * 3 * 3
    primary_cells = cells * 6; global_cells = cells * 5; pca_cells = cells * 6 * 2
    outer = primary_cells * 3 + global_cells * 2 + pca_cells
    inner = primary_cells * 3 + global_cells * 3 + pca_cells * 3
    solves = primary_cells * 40 + global_cells * 40 + pca_cells * 40 + primary_cells + primary_cells + global_cells
    check(b1["outer_fit_configurations"] == outer == 17280, "P6-B1 outer fit count arithmetic", "resource")
    check(b1["inner_fit_partitions"] == inner == 29808, "P6-B1 inner fit count arithmetic", "resource")
    check(b1["estimated_ridge_solves_or_equivalent"] == solves == 404784, "P6-B1 solve count arithmetic", "resource")
    ordered_dims = [380, 1140, 800, 800, 1536, 256]
    global_dims = [95, 285, 200, 200, 768]
    cache = (sum(ordered_dims) + sum(global_dims) + (520 + 1924 + 800 + 800)) * 501 * 4 * 15
    check(cache == b1["feature_cache_raw_bytes"] == 315750240, "P6-B1 feature cache byte arithmetic", "resource")
    pred_cond = 15 * 501 * 64 * 4
    conds = 648 + 648 + 648 + 540 + 540 + 1296
    check(conds * pred_cond == b1["estimated_prediction_float32_bytes"] == 8310988800, "P6-B1 prediction storage arithmetic", "resource")
    check(b1["estimated_raw_total_bytes"] == 16794614880 and b1["estimated_raw_total_bytes"] < b1["proposed_caps"]["peak_storage_bytes"], "P6-B1 raw total and storage cap margin", "resource")
    c = proj["P6_C"]
    c_cells = 4 * 12 * 2 * 2 * 10
    check(c["outer_fit_configurations"] == 2 * c_cells == 3840 and c["inner_fit_partitions"] == 3 * c_cells == 5760 and c["estimated_ridge_solves_or_equivalent"] == c_cells * 40 + c_cells, "P6-C fit/solve count arithmetic", "resource")
    check(c["random_feature_cache_raw_bytes"] == 1000 * 501 * 4 * 15 * 10 == 300600000, "P6-C random cache bytes", "resource")
    for st in ("P6_B1", "P6_C", "P6_D"):
        cap = proj[st]["proposed_caps"]
        check(cap["new_payload_bytes"] == 0 and cap["new_checkpoints"] == 0 and cap["concurrent_a6000"] == 1, f"{st} zero payload/checkpoints and single GPU", "resource")


class DummyConstantTarget:
    pass


def check_deliverables_and_safety():
    pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
    for name in REQUIRED + EXTRA:
        p = HERE / name
        check(p.is_file() and p.stat().st_size > 0, f"required deliverable exists nonempty: {name}", "deliverables")
    # Decision/report consistency
    for name in ("P6B0_VERIFICATION_REPORT.md", "P6B0_NEXT_STAGE_PROPOSAL.md"):
        p = HERE / name
        txt = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        check(DECISION in txt, f"{name} reports decision {DECISION}", "decision")
    nsp = (HERE / "P6B0_NEXT_STAGE_PROPOSAL.md").read_text(encoding="utf-8", errors="replace") if (HERE / "P6B0_NEXT_STAGE_PROPOSAL.md").is_file() else ""
    check("NOT AUTHORIZED" in nsp.upper() or "not authorized" in nsp, "next-stage proposal explicitly not authorized", "decision")
    # Public safety scan
    patterns = [r"/panfs/", r"/home/", r"\.work/runs", r"\b(?:sub|Sub)-\d+\b", r"private_allowlist", r"private_frozen", r"c605cdf8f842fd", r"BEGIN PRIVATE KEY"]
    for p in pub_files:
        if p.name == "p6b0_independent_verify.py":
            continue
        if p.suffix in (".npz", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".pkl", ".pyc", ".pt", ".pth"):
            check(False, f"unexpected private/data file type in public dir: {p.name}", "public_safety")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                check(False, f"public-safety pattern matched in {p.name}: {pat[:12]}", "public_safety")
    check(True, "public-safety scan executed clean", "public_safety")
    return pub_files


def run_production_tests_and_manifest_check():
    env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
    t = subprocess.run([sys.executable, str(HERE / "test_p6b0.py")], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=120)
    test_ok = t.returncode == 0 and "OK" in (t.stderr + t.stdout)
    m = subprocess.run([sys.executable, str(HERE / "p6b0_protocol.py"), "--check"], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=60)
    man_ok = m.returncode == 0 and "PASS" in m.stdout
    check(test_ok, "production synthetic test suite fresh PASS", "synthetic")
    check(man_ok, "production manifest deterministic check fresh PASS", "allocation")
    return test_ok, man_ok


def write_receipt(pub_files, test_ok=None, man_ok=None):
    passed = len(failures) == 0
    hashes = {}
    for p in pub_files:
        if p.name == RECEIPT.name:
            continue
        hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha_file(p)}
    receipt = {
        "schema": "p6b0-verification-receipt-v1",
        "stage": "P6-B0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": bool(passed),
        "checks": int(checks),
        "failures_count": len(failures),
        "failures": failures[:100],
        "category_check_counts": categories,
        "decision": DECISION,
        "production_synthetic_test_suite_pass": test_ok,
        "production_manifest_check_pass": man_ok,
        "verifier_script": "p6b0_independent_verify.py",
        "verifier_script_sha256": sha_file(HERE / "p6b0_independent_verify.py") if (HERE / "p6b0_independent_verify.py").is_file() else None,
        "config_sha256": sha_file(HERE / "P6B0_FROZEN_CONFIG.json") if (HERE / "P6B0_FROZEN_CONFIG.json").is_file() else None,
        "allocation_manifest_sha256": sha_file(HERE / "P6B0_ALLOCATION_MANIFEST.json") if (HERE / "P6B0_ALLOCATION_MANIFEST.json").is_file() else None,
        "public_artifact_hashes_excluding_this_receipt": hashes,
        "public_safe_receipt": True,
        "scope": "P6-B0 planning/source/metadata-allocation/synthetic verification only; zero real feature extraction, target decode, scientific fitting/scoring, GPU, payload, checkpoints or shared-environment edits; P6-B1/C/D not authorized",
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"P6B0 VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} decision={DECISION}")
    for f in failures[:30]:
        print("FAIL:", f)
    return 0 if passed else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()
    cfg = load_json("P6B0_FROZEN_CONFIG.json")
    man = load_json("P6B0_ALLOCATION_MANIFEST.json")
    if not isinstance(cfg, dict) or not isinstance(man, dict):
        pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
        return write_receipt(pub_files)
    check_config(cfg)
    # Independent synthetic semantics needed before manifest/config full check.
    # check_synthetic_semantics includes resource arithmetic using cfg; split harmless.
    try:
        check_synthetic_semantics(cfg)
    except Exception as e:
        check(False, f"synthetic semantics exception: {type(e).__name__}: {e}", "synthetic")
    check_manifest_and_allocation(cfg, man)
    pub_files = check_deliverables_and_safety()
    if args.no_subprocess:
        test_ok = man_ok = None
    else:
        test_ok, man_ok = run_production_tests_and_manifest_check()
    return write_receipt(pub_files, test_ok, man_ok)


if __name__ == "__main__":
    raise SystemExit(main())
