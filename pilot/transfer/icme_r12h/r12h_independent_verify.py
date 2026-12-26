#!/usr/bin/env python3
"""ICME-R12H independent verification and selected replay.

Core checks do not import r12h_engine/r12h_generator/r12h_analyze/r12h_decide/
r12h_sim/r12h_resource_ledger. Feature loading uses frozen R10 caches read-only;
direct refits use p6b1_fitting production primitives. Public-safe output receipt.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
WT = HERE.parents[2]
R10_PRIV = pathlib.Path(os.environ.get("ICME_R10_PRIVATE_ROOT", str(WT.parent / "runs/icme-r10-internal")))
R9B_PRIV = pathlib.Path(os.environ.get("ICME_R9B_PRIVATE_ROOT", str(WT.parent / "runs/icme-r9b-internal")))
PRIV = pathlib.Path(os.environ.get("ICME_R12H_PRIVATE_ROOT", str(WT.parent / "runs/icme-r12h-internal")))
REPAIR_ROOT = pathlib.Path(os.environ.get("ICME_R12H_REPAIR_ROOT", str(PRIV / "repaired_v2")))
TASK_DIR = REPAIR_ROOT / "tasks"
PD_DIR = REPAIR_ROOT / "per_draw"
AGG_DIR = REPAIR_ROOT / "aggregates"
ORIG_TASK_DIR = PRIV / "sim_tasks"

for d in (WT / "pilot/transfer/icme_r10", WT / "pilot/transfer/p6/p6b1"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
os.environ.setdefault("ICME_R10_PRIVATE_ROOT", str(R10_PRIV))
os.environ.setdefault("ICME_R9B_PRIVATE_ROOT", str(R9B_PRIV))
import r10_common as c10  # noqa: E402
import r10_readout_lib as rl  # noqa: E402
import p6b1_fitting as fit  # noqa: E402

CFG = json.loads((HERE / "R12H_FROZEN_CONFIG.json").read_text(encoding="utf-8"))
MAN = json.loads((HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
Z95 = 1.959963984540054


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash64(s):
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")


def seed63(s):
    return hash64(s) & ((1 << 63) - 1)


def load_json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def feature_latent(F, cols):
    sub = F[:, :, cols]
    mean = sub.mean(axis=(0, 1), keepdims=True)
    std = sub.std(axis=(0, 1), ddof=0, keepdims=True)
    std = np.where(std <= 1e-12, 1.0, std)
    z = (sub - mean) / std
    return z - z.mean(axis=1, keepdims=True)


def indep_teacher_signals(features_by_rep, pids_sorted):
    P = len(pids_sorted); T = 120; q = 64; eta = float(CFG["generator"]["varying_eta"])
    cols = {}; B = {}; Bvar = {}
    for rep in ("C1", "C2", "F1", "F2"):
        F = np.stack([np.asarray(features_by_rep[rep][p], dtype=np.float64) for p in pids_sorted], axis=0)
        d = F.shape[2]
        for family in ("planted", "common"):
            cols[(rep, family)] = np.random.default_rng(seed63(f"r12h-teacher-cols|{family}|{rep}")).choice(
                d, size=4, replace=False)
            B[(rep, family)] = np.random.default_rng(seed63(f"r12h-teacher-B|{family}|{rep}")).normal(size=(4, q))
            for pi in range(P):
                Bvar[(rep, family, pi)] = np.random.default_rng(
                    seed63(f"r12h-teacher-Bvar|{family}|{rep}|{pi}")).normal(size=(4, q))
    latent = {}
    for rep in ("C1", "C2", "F1", "F2"):
        F = np.stack([np.asarray(features_by_rep[rep][p], dtype=np.float64) for p in pids_sorted], axis=0)
        for family in ("planted", "common"):
            latent[(rep, family)] = feature_latent(F, cols[(rep, family)])

    def comp(rep, family, mapping):
        out = np.empty((P, T, q), dtype=np.float64)
        for pi in range(P):
            if mapping == "shared":
                Bm = B[(rep, family)]
            else:
                Bm = math.sqrt(1.0 - eta * eta) * B[(rep, family)] + eta * Bvar[(rep, family, pi)]
            out[pi] = latent[(rep, family)][pi] @ Bm
        return out

    def rms(x):
        return float(np.sqrt(np.mean(x ** 2)))
    out = {}
    for mapping in ("shared", "participant_varying"):
        for tch, rep in (("C1_planted", "C1"), ("F1_planted", "F1")):
            raw = comp(rep, "planted", mapping)
            out[f"{tch}|{mapping}"] = raw / max(rms(raw), 1e-30)
        cs = [comp(rep, "common", mapping) for rep in ("C1", "C2", "F1", "F2")]
        cs = [x / max(rms(x), 1e-30) for x in cs]
        raw = np.mean(np.stack(cs, axis=0), axis=0)
        out[f"common_balanced|{mapping}"] = raw / max(rms(raw), 1e-30)
    return out


def chol_psd(M):
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        ev, Q = np.linalg.eigh(M)
        return np.linalg.cholesky(Q @ np.diag(np.maximum(ev, 1e-12)) @ Q.T)


def indep_residual_draw(residual_type, namespace, d, P=23, T=120, q=64):
    if residual_type == "iid":
        E = np.random.default_rng(seed63(f"r12h-resid|{namespace}|iid|{d}")).standard_normal((P, T, q))
    else:
        phi = float(CFG["generator"]["corr_phi"]); rho = float(CFG["generator"]["corr_roi_rho"])
        idx = np.arange(T)
        Rt = phi ** np.abs(idx[:, None] - idx[None, :])
        Rr = np.full((q, q), rho); np.fill_diagonal(Rr, 1.0)
        Lt = chol_psd(Rt); Lr = chol_psd(Rr)
        Z = np.random.default_rng(seed63(f"r12h-resid|{namespace}|{residual_type}|{d}")).standard_normal((P, T, q))
        E = np.einsum("ij,pjk,lk->pil", Lt, Z, Lr, optimize=True)
    return E / max(float(np.sqrt(np.mean(E ** 2))), 1e-30)


def direct_metrics(P, Y, V, ybar):
    # P,Y shape (13,120,64); V (64,); ybar (64,)
    mse_roi = ((Y - P) ** 2).mean(axis=1)
    nmse = np.mean(mse_roi / V[None, :], axis=1)
    raw = np.mean(mse_roi, axis=1)
    P2 = (P * P).mean(axis=1)
    Y2 = (Y * Y).mean(axis=1)
    YP = (Y * P).mean(axis=1)
    energy = np.mean(P2 / V[None, :], axis=1)
    align = -2.0 * np.mean(YP / V[None, :], axis=1)
    zero = np.mean(Y2 / V[None, :], axis=1)
    tm = np.mean((Y2 - 2.0 * ybar[None, :] * Y.mean(axis=1) + ybar[None, :] ** 2) / V[None, :], axis=1)
    y1 = Y.mean(axis=1); p1 = P.mean(axis=1)
    varY = np.maximum(Y2 - y1 * y1, 0.0); varP = np.maximum(P2 - p1 * p1, 0.0)
    cov = YP - y1 * p1; den = np.sqrt(varY * varP)
    r = np.where((varP <= 1e-24) | (den <= 1e-24), 0.0, cov / np.where(den <= 1e-24, 1.0, den)).mean(axis=1)
    r2 = np.where(varY <= 1e-24, 0.0, 1.0 - mse_roi / np.where(varY <= 1e-24, 1.0, varY)).mean(axis=1)
    delta = energy + align
    closure = float(np.max(np.abs(nmse - (zero + delta))))
    out = np.zeros(11, dtype=np.float64)
    out[0] = nmse.mean() if False else float(np.mean(nmse))
    # metric order matches frozen config METRICS
    vals = {
        "nmse": float(np.mean(nmse)), "raw_mse": float(np.mean(raw)),
        "energy_nmse": float(np.mean(energy)), "alignment_nmse": float(np.mean(align)),
        "zero_nmse": float(np.mean(zero)), "trainmean_nmse": float(np.mean(tm)),
        "improvement_zero": float(np.mean(zero - nmse)),
        "improvement_trainmean": float(np.mean(tm - nmse)),
        "pearson_r": float(np.mean(r)), "r2_eval": float(np.mean(r2)),
        "delta_nmse": float(np.mean(delta)),
    }
    for i, k in enumerate(CFG["metrics"]):
        out[i] = vals[k]
    return out, closure


def direct_fit_case(meta, plan, features_by_rep, pids_sorted, target_by_pid, alloc_idx, rep, arm):
    raw_alloc = plan["allocations"][alloc_idx]
    feat_dict = features_by_rep[rep]
    targets = target_by_pid
    segs, _ = rl._segments_from_plan(raw_alloc, feat_dict, targets)
    pids = sorted(raw_alloc["pids"])
    folds = rl.inner_folds_for_universe(int(raw_alloc["universe"]), pids)
    grid = tuple(float(a) for a in CFG["alpha_grid"])
    if arm == "A":
        inner = fit.inner_selection(segs, folds, alpha_grid=grid, pca_rank=None, budget=360,
                                    return_states=False)
        alpha_norm = float(inner["selected_alpha_normalized"])
        outer = fit.fit_outer(segs, alpha_normalized=alpha_norm)
        state, params = outer["state"], outer["params"]
    elif arm == "H":
        inner = fit.inner_selection(segs, folds, alpha_grid=grid, pca_rank=None, budget=360,
                                    return_states=False)
        hsel = fit.arm_h_selection_from_arm_a(inner)
        alpha_norm = float(hsel["selected_alpha_normalized"])
        outer = fit.fit_outer(segs, alpha_normalized=alpha_norm)
        state, params = outer["state"], outer["params"]
    elif arm == "C_rho0.01":
        outer = fit.fit_outer_fixed_df(segs, rho=float(CFG["fixed_df_rho"]), pca_rank=None)
        alpha_norm = float(outer["alpha_normalized"])
        state, params = outer["state"], outer["params"]
    elif arm == "fixed_norm100":
        alpha_norm = float(CFG["fixed_norm_alpha"])
        outer = fit.fit_outer(segs, alpha_normalized=alpha_norm)
        state, params = outer["state"], outer["params"]
    elif arm == "CV_1SE":
        scores = np.zeros((3, len(grid)), dtype=np.float64)
        for fi, f in enumerate(folds):
            fit_slots = sorted(int(s) for s in f["fit_slots"])
            val_slots = sorted(int(s) for s in f["validation_slots"])
            Xf, Yf = fit._concat_slots(segs, fit_slots)
            st = fit.prepare_design_state(Xf, Yf)
            var_in = Yf.var(axis=0, ddof=0)
            for ai, alpha in enumerate(grid):
                params_f = fit.ridge_params(st, alpha * st["n_train"])
                vals = []
                for s in val_slots:
                    pred = fit.predict_params(st, params_f, segs[s]["x"])
                    vals.append(fit.scaled_nmse_roi_macro(pred, segs[s]["y"], var_in))
                scores[fi, ai] = float(np.mean(vals))
        curve = scores.mean(axis=0)
        best = int(np.argmin(curve))
        se = float(np.std(scores[:, best], ddof=1) / math.sqrt(3.0))
        elig = np.where(curve <= curve[best] + se)[0]
        sel_idx = int(elig.max())
        alpha_norm = float(grid[sel_idx])
        outer = fit.fit_outer(segs, alpha_normalized=alpha_norm)
        state, params = outer["state"], outer["params"]
    else:
        raise ValueError(arm)
    eval_pids = sorted(meta["eval_pids"])
    P = np.stack([fit.predict_params(state, params, np.asarray(feat_dict[p], dtype=np.float64))
                  for p in eval_pids], axis=0)
    Yev = np.stack([target_by_pid[p] for p in eval_pids], axis=0).astype(np.float64)
    u = int(raw_alloc["universe"])
    u_meta = [x for x in meta["b360"]["universes"] if int(x["universe"]) == u][0]
    core_pids = sorted(u_meta["point_to_participant"].values())
    Ycore = np.concatenate([target_by_pid[p] for p in core_pids], axis=0).astype(np.float64)
    V = Ycore.var(axis=0, ddof=0)
    Xtr = np.concatenate([segs[s]["x"] for s in sorted(segs)], axis=0)
    Ytr = np.concatenate([segs[s]["y"] for s in sorted(segs)], axis=0)
    ybar = Ytr.mean(axis=0)
    met, closure = direct_metrics(P, Yev, V, ybar)
    return alpha_norm, met, closure


def main() -> int:
    t0 = time.process_time()
    checks = []

    def ck(name, ok, detail=None):
        checks.append({"name": name, "ok": bool(ok), "detail": detail if detail is not None else {}})

    # ---------- 1. Frozen hashes, git preservation ----------
    frozen_ok = True
    for n, expected in MAN["frozen_files_sha256"].items():
        p = HERE / n
        got = sha_file(p) if p.is_file() else None
        if got != expected:
            frozen_ok = False
            ck(f"frozen_hash_{n}", False, {"expected": expected[:12], "got": (got or "")[:12]})
    ck("frozen_files_hash_all", frozen_ok, {"n_files": len(MAN["frozen_files_sha256"])})
    ck("frozen_config_hash", sha_file(HERE / "R12H_FROZEN_CONFIG.json") == MAN["config_sha256"], {})
    dep_ok = True
    for rel, expected in MAN["dependency_files_sha256"].items():
        p = WT / rel
        got = sha_file(p) if p.is_file() else None
        if got != expected:
            dep_ok = False
            ck(f"dependency_hash_{rel}", False, {"got": (got or "")[:12]})
    ck("dependency_files_hash_all", dep_ok, {"n_deps": len(MAN["dependency_files_sha256"])})
    rep_man = load_json(HERE / "R12H_R_REPAIR_MANIFEST.json")
    rep_files_ok = True
    for n, expected in rep_man["repair_files_sha256"].items():
        got = sha_file(HERE / n) if (HERE / n).is_file() else None
        if got != expected:
            rep_files_ok = False
            ck(f"repair_hash_{n}", False, {"expected": expected[:12], "got": (got or "")[:12]})
    ck("repair_manifest_files_hash", rep_files_ok and rep_man.get("schema") == "icme-r12h-r-repair-manifest-v1",
       {"n_repair_files": len(rep_man["repair_files_sha256"])})
    ck("repair_manifest_preserves_original_freeze_hash",
       rep_man.get("original_r12h_freeze_manifest_sha256") == sha_file(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json")
       and bool(rep_man.get("original_frozen_files_and_dependencies_verified_unchanged")),
       {})
    rep2_man = load_json(HERE / "R12H_R_REPAIR_V2_MANIFEST.json")
    rep2_ok = True
    for n, expected in rep2_man["v2_files_sha256"].items():
        p = HERE / n
        if not p.is_file() or sha_file(p) != expected:
            rep2_ok = False
            ck(f"repair_v2_hash_{n}", False, {})
    ck("repair_v2_manifest_files_hash",
       rep2_ok and rep2_man.get("schema") == "icme-r12h-r-repair-v2-manifest-v1"
       and rep2_man.get("original_freeze_manifest_sha256") == sha_file(HERE / "R12H_PROTOCOL_FREEZE_MANIFEST.json")
       and rep2_man.get("v1_repair_manifest_sha256") == sha_file(HERE / "R12H_R_REPAIR_MANIFEST.json"),
       {"n_files": len(rep2_man["v2_files_sha256"])})
    v2par = load_json(HERE / "R12H_R_V2_PARITY_TEST.json")
    ck("repair_v2_parity_test_pass", bool(v2par.get("pass")) and v2par.get("max_metric_abs_diff", 1e9) <= 1e-5
       and v2par.get("max_alpha_abs_diff", 1e9) <= 1e-12, {"max_metric_diff": v2par.get("max_metric_abs_diff")})
    rep_audit = load_json(HERE / "R12H_R_DEFECT_AUDIT.json")
    ck("repair_defect_audit_public_pass",
       rep_audit.get("status") == "PASS" and rep_audit.get("n_fail") == 0
       and rep_audit.get("n_pass") == rep_audit.get("n_checks"),
       {"n_pass": rep_audit.get("n_pass"), "n_checks": rep_audit.get("n_checks")})
    with open(HERE / "R12H_R_CONDITION_MAPPING_AUDIT.csv", newline="", encoding="utf-8") as fh:
        mapping_rows = list(csv.DictReader(fh))
    mapping_affected = sum(1 for r in mapping_rows if str(r["mapping_status"]).startswith("affected"))
    ck("repair_mapping_csv_complete", len(mapping_rows) == 116 and mapping_affected == 18,
       {"n_rows": len(mapping_rows), "n_affected_rows": mapping_affected})
    # Original task files remain untouched and retain the documented corrupted signature
    orig0 = ORIG_TASK_DIR / "task_C1_000.npz"
    if orig0.is_file():
        with np.load(orig0, allow_pickle=True) as z:
            osm = np.asarray(z["sensitivity_mechanism__per_draw"], dtype=np.float64)
            opr = np.asarray(z["primary__per_draw"], dtype=np.float64)
            orig_sig = float(np.max(np.abs(osm[1:10, 0] - opr[1:10, 0])))
    else:
        orig_sig = float("nan")
    ck("original_task_output_preserved_with_corrupted_signature",
       orig_sig == 0.0 and len(list(ORIG_TASK_DIR.glob("task_C1_*.npz"))) >= 245,
       {"original_task0_signature_diff": orig_sig,
        "original_c1_files": len(list(ORIG_TASK_DIR.glob("task_C1_*.npz")))})
    head_ok = subprocess.run(["git", "merge-base", "--is-ancestor", CFG["starting_head"], "HEAD"], cwd=WT).returncode == 0
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=WT, text=True).strip()
    ck("starting_head_ancestor", head_ok and branch == "codex/t0-transfer", {"branch": branch})
    prior_paths = ["pilot/transfer/icme_r10", "pilot/transfer/icme_r11", "pilot/transfer/icme_r12",
                   "pilot/transfer/icme_r12f", "pilot/transfer/icme_r12g", "pilot/transfer/p6"]
    diff_prior = subprocess.run(["git", "diff", "--name-only", CFG["starting_head"], "--"] + prior_paths,
                                cwd=WT, capture_output=True, text=True).stdout.strip()
    status_prior = subprocess.run(["git", "status", "--porcelain", "--"] + prior_paths,
                                  cwd=WT, capture_output=True, text=True).stdout.strip()
    ck("prior_artifacts_unchanged", diff_prior == "" and status_prior == "",
       {"diff": diff_prior[:100], "status": status_prior[:100]})
    # ---------- 2. Task1 audit and deterministic tests ----------
    audit = load_json(HERE / "R12H_TASK1_TEACHER_AUDIT.json")
    det = load_json(HERE / "R12H_DETERMINISTIC_TESTS.json")
    proj = load_json(HERE / "R12H_PRECISION_RUNTIME_PROJECTION.json")
    ck("task1_audit_public_pass", audit.get("status") == "PASS" and audit.get("n_fail") == 0,
       {"n_pass": audit.get("n_pass"), "n_checks": audit.get("n_checks")})
    ck("deterministic_tests_public_pass", det.get("status") == "PASS" and det.get("n_fail") == 0,
       {"n_pass": det.get("n_pass"), "n_checks": det.get("n_checks")})
    ck("precision_projection_within_caps", bool(proj.get("within_caps")), {})
    # independent bundle load from R10 private caches read-only
    meta = c10.load_r9b_metadata()
    plan = rl.build_allocation_plan(meta)
    pids_sorted = sorted(meta["alias_by_pid"])
    eval_pids = sorted(meta["eval_pids"])
    features_by_rep = {rep: rl.load_features(R10_PRIV, meta, rep) for rep in ("C1", "C2", "F1", "F2")}
    signals = indep_teacher_signals(features_by_rep, pids_sorted)
    # independent teacher invariant + recoverability recomputation vs audit
    inv_ok = True
    for k, S in signals.items():
        if abs(float(np.sqrt(np.mean(S ** 2))) - 1.0) > 1e-9 or float(np.max(np.abs(S.mean(axis=1)))) > 1e-10:
            inv_ok = False
    ck("independent_teacher_invariants", inv_ok, {"n_signals": len(signals)})
    # recompute recoverability entries against audit JSON
    rec_ok = True; rec_maxdiff = 0.0
    for entry in audit.get("recoverability", []):
        teacher = entry["teacher"]; mapping = entry["mapping"]
        S = signals[f"{teacher}|{mapping}"]
        # use intended/union span from independent feature latent reconstruction
        # recompute latent spans via generator seeds
        lat = {}
        for rep in ("C1", "C2", "F1", "F2"):
            F = np.stack([np.asarray(features_by_rep[rep][p], dtype=np.float64) for p in pids_sorted], axis=0)
            d = F.shape[2]
            fam_set = ("common",) if teacher == "common_balanced" else ("planted",)
            for fam in fam_set:
                cols = np.random.default_rng(seed63(f"r12h-teacher-cols|{fam}|{rep}")).choice(d, size=4, replace=False)
                lat[(rep, fam)] = feature_latent(F, cols)
        # compare only union and planted intended recoverability values
        def proj(Sig, L, m):
            S3 = Sig.reshape(23, 120, 64); L3 = L
            if m == "participant_varying":
                vals = []
                for pi in range(23):
                    A = np.concatenate([np.ones((120, 1)), L3[pi]], axis=1)
                    Q, _ = np.linalg.qr(A, mode="reduced")
                    shat = Q @ (Q.T @ S3[pi]); res = S3[pi] - shat
                    s0 = S3[pi] - S3[pi].mean(axis=0, keepdims=True)
                    sst = np.sum(s0 * s0, axis=0); vals.append(np.where(sst > 1e-30, 1 - np.sum(res * res, axis=0) / np.maximum(sst, 1e-30), 0))
                return float(np.mean(np.stack(vals)))
            A = np.concatenate([np.ones((L3.shape[0] * 120, 1)), L3.reshape(-1, L3.shape[2])], axis=1)
            Q, _ = np.linalg.qr(A, mode="reduced")
            S2 = S3.reshape(-1, 64); shat = Q @ (Q.T @ S2)
            s0 = S2 - S2.mean(axis=0, keepdims=True); sst = np.sum(s0 * s0, axis=0)
            res = S2 - shat
            return float(np.mean(np.where(sst > 1e-30, 1 - np.sum(res * res, axis=0) / np.maximum(sst, 1e-30), 0)))
        if teacher == "common_balanced":
            U = np.concatenate([lat[(rep, "common")] for rep in ("C1", "C2", "F1", "F2")], axis=2)
            val = proj(S, U, mapping)
            diff = abs(val - entry["union_r2"]); rec_maxdiff = max(rec_maxdiff, diff)
            if diff > 1e-8 or val < 0.999999:
                rec_ok = False
        else:
            rep0 = "C1" if teacher == "C1_planted" else "F1"
            val = proj(S, lat[(rep0, "planted")], mapping)
            diff = abs(val - entry["rep_r2"][rep0]); rec_maxdiff = max(rec_maxdiff, diff)
            if diff > 1e-8 or val < 0.999999:
                rec_ok = False
    ck("independent_teacher_recoverability_parity", rec_ok, {"max_abs_diff": rec_maxdiff})
    # ---------- 3. Repaired private task/aggregate coverage ----------
    task_dir = TASK_DIR
    task_count = len(list(task_dir.glob("task_*.npz"))) if task_dir.is_dir() else 0
    ck("repaired_task_count_1440", task_count == 1440, {"n": task_count})
    sim_rec = load_json(REPAIR_ROOT / "receipts" / "repair_run_receipt.json")
    ck("repair_receipt_no_errors", int(sim_rec.get("n_errors", 1)) == 0 and int(sim_rec.get("completed_tasks", 0)) == 1440,
       {"completed": sim_rec.get("completed_tasks"), "errors": sim_rec.get("n_errors")})
    pdr = PD_DIR
    pd_files_ok = all((pdr / f"per_draw_{g}_{r}.npz").is_file() for g, cfg in CFG["grids"].items() for r in cfg["reps"])
    ck("repaired_per_draw_files_exist", pd_files_ok, {})
    # max closure from repaired aggregate/per_draw files
    max_cl = 0.0
    for g, cfg in CFG["grids"].items():
        for r in cfg["reps"]:
            with np.load(AGG_DIR / f"agg_{g}_{r}.npz", allow_pickle=True) as z:
                max_cl = max(max_cl, float(z["max_closure"]))
            with np.load(pdr / f"per_draw_{g}_{r}.npz", allow_pickle=True) as z:
                max_cl = max(max_cl, float(z["max_closure"]))
    ck("engine_decomposition_closure", max_cl <= 1e-10, {"max_closure": max_cl})
    # Full structural audit of every repaired task file: metadata, keys, counts, labels/universes
    key_layout = {}
    for gname, cfg in CFG["grids"].items():
        for rep in cfg["reps"]:
            key_layout.setdefault(rep, set()).update(["rep", "alloc_index", "label", "universe", "max_closure"])
            nC = len(cfg["conditions"]); D = int(cfg["draws"])
            for suffix in ("per_draw", "alpha_norm", "sums", "sumsq", "counts"):
                key_layout[rep].add(f"{gname}__{suffix}")
    struct_ok = True; struct_errors = []; repaired_affected_ok = True; repaired_affected_checked = 0
    alpha_all_ok = True; alpha_errors = []
    grid_val_set = set(float(np.float32(x)) for x in CFG["alpha_grid"])
    fixed_norm = float(CFG["fixed_norm_alpha"])
    for rep in ("C1", "C2", "F1", "F2"):
        for ai in range(360):
            p = task_dir / f"task_{rep}_{ai:03d}.npz"
            if not p.is_file():
                struct_ok = False; struct_errors.append(f"missing {rep}/{ai}"); continue
            with np.load(p, allow_pickle=True) as z:
                if set(z.files) != key_layout[rep]:
                    struct_ok = False; struct_errors.append(f"keys {rep}/{ai}")
                if str(z["rep"]) != rep or int(z["alloc_index"]) != ai:
                    struct_ok = False; struct_errors.append(f"meta {rep}/{ai}")
                raw_a = plan["allocations"][ai]
                exp_lab = f"N{int(raw_a['n_participants'])}"
                if str(z["label"]) != exp_lab or int(z["universe"]) != int(raw_a["universe"]):
                    struct_ok = False; struct_errors.append(f"label/universe {rep}/{ai}")
                if float(z["max_closure"]) > 1e-10:
                    struct_ok = False; struct_errors.append(f"closure {rep}/{ai}")
                for gname in CFG["grids"]:
                    if rep not in CFG["grids"][gname]["reps"]:
                        continue
                    D = int(CFG["grids"][gname]["draws"])
                    nC = len(CFG["grids"][gname]["conditions"])
                    cnt = np.asarray(z[f"{gname}__counts"], dtype=np.int64)
                    if not np.array_equal(cnt, np.full(nC, D, dtype=np.int64)):
                        struct_ok = False; struct_errors.append(f"counts {gname} {rep}/{ai}")
                    an = np.asarray(z[f"{gname}__alpha_norm"], dtype=np.float64)
                    if not np.isfinite(an).all() or np.any(an <= 0):
                        alpha_all_ok = False; alpha_errors.append(f"nonfinite/negative {gname} {rep}/{ai}")
                    # arm 3 fixed_norm100 must be exactly 100; arm 2 fixed-df C constant per task/grid
                    if not np.allclose(an[:, :, 3], fixed_norm, atol=0.0, rtol=0.0):
                        alpha_all_ok = False; alpha_errors.append(f"fixed_norm {gname} {rep}/{ai}")
                    if float(np.max(an[:, :, 2]) - np.min(an[:, :, 2])) > 1e-9:
                        alpha_all_ok = False; alpha_errors.append(f"fixed_df_const {gname} {rep}/{ai}")
                    for arm_idx in (0, 1, 4):
                        vals = set(float(x) for x in np.unique(an[:, :, arm_idx]))
                        if not vals.issubset(grid_val_set):
                            alpha_all_ok = False; alpha_errors.append(f"grid_value {gname} {rep}/{ai} arm{arm_idx}")
                # Check repaired affected signature on a draw-0 sample for C1/F1 every 17th allocation
                if rep in ("C1", "F1") and ai % 17 == 0:
                    sm0 = np.asarray(z["sensitivity_mechanism__per_draw"][1:10, 0], dtype=np.float64)
                    pr0 = np.asarray(z["primary__per_draw"][1:10, 0], dtype=np.float64)
                    repaired_affected_checked += 1
                    if float(np.max(np.abs(sm0 - pr0))) <= 1e-9:
                        repaired_affected_ok = False
    ck("repaired_all_1440_tasks_structural_audit", struct_ok, {"n_errors": len(struct_errors), "examples": struct_errors[:5]})
    ck("repaired_affected_rows_no_longer_copy_primary_source",
       repaired_affected_ok and repaired_affected_checked > 0,
       {"sampled_tasks": repaired_affected_checked})
    ck("repaired_selected_alpha_domains_and_fixed_arms_all_tasks",
       alpha_all_ok, {"n_errors": len(alpha_errors), "examples": alpha_errors[:5]})
    # ---------- 4. Selected independent replay from raw features ----------
    replay_cases = [
        ("C1", 0, "primary", 1, 0, "A"),
        ("C1", 119, "primary", 7, 17, "CV_1SE"),
        ("F1", 250, "reference", 2, 5, "C_rho0.01"),
        ("C2", 300, "sensitivity_rep", 1, 11, "H"),
        ("F1", 77, "sensitivity_mechanism", "F1_planted|participant_varying|correlated|moderate", 33, "fixed_norm100"),
        ("F1", 15, "sensitivity_mechanism", "common_balanced|participant_varying|iid|strong", 4, "CV_1SE"),
        ("C1", 359, "sensitivity_mechanism", "C1_planted|participant_varying|iid|weak", 7, "A"),
        ("C1", 0, "sensitivity_mechanism", "common_balanced|participant_varying|correlated|weak", 0, "A"),
        ("F1", 0, "sensitivity_mechanism", "common_balanced|participant_varying|correlated|weak", 0, "A"),
        ("C1", 244, "sensitivity_mechanism", "C1_planted|participant_varying|correlated|strong", 17, "CV_1SE"),
    ]
    cond_by_name = {c["name"]: c for c in CFG["conditions"]}
    replay_ok = True; replay_max_alpha = 0.0; replay_max_metric = 0.0
    for case_i, (rep, ai, grid, cond_key, d, arm) in enumerate(replay_cases):
        gcfg = CFG["grids"][grid]
        conds_grid = gcfg["conditions"]
        if isinstance(cond_key, int):
            cname = conds_grid[cond_key]; row = cond_key
        else:
            cname = cond_key; row = conds_grid.index(cname)
        cond = cond_by_name[cname]
        # residual namespace: reference grid uses reference; all others test
        ns = "reference" if grid == "reference" else "test"
        E = indep_residual_draw(cond["residual"], ns, d)
        S = np.zeros_like(E) if cond["teacher"] is None else signals[
            f"{cond['teacher']}|{cond['mapping']}"]
        Yarr = float(cond["c_s"]) * S + float(cond["c_e"]) * E
        target_by_pid = {p: Yarr[i] for i, p in enumerate(pids_sorted)}
        alpha_direct, met_direct, cl_direct = direct_fit_case(
            meta, plan, features_by_rep, pids_sorted, target_by_pid, ai, rep, arm)
        p = task_dir / f"task_{rep}_{ai:03d}.npz"
        arm_idx = CFG["arms"].index(arm)
        met_idx = {k: i for i, k in enumerate(CFG["metrics"])}
        with np.load(p, allow_pickle=True) as z:
            stored_alpha = float(z[f"{grid}__alpha_norm"][row, d, arm_idx])
            stored_met = np.asarray(z[f"{grid}__per_draw"][row, d, arm_idx, :], dtype=np.float64)
        da = abs(stored_alpha - alpha_direct)
        dm = float(np.max(np.abs(stored_met - met_direct)))
        replay_max_alpha = max(replay_max_alpha, da); replay_max_metric = max(replay_max_metric, dm)
        ok = (da <= 1e-4 and dm <= 2e-5 and cl_direct <= 1e-8)
        ck(f"independent_replay_case_{case_i}", ok,
           {"rep": rep, "alloc": ai, "grid": grid, "condition": cname, "draw": d, "arm": arm,
            "alpha_abs_diff": da, "metric_max_abs_diff": dm, "closure": cl_direct})
        if not ok:
            replay_ok = False
    ck("independent_replay_all_cases", replay_ok,
       {"n_cases": len(replay_cases), "max_alpha_diff": replay_max_alpha, "max_metric_diff": replay_max_metric})
    # Aggregate per-draw label mean recomputation for one cell
    grid_sel, rep_sel, lab_sel = "primary", "C1", "N3"
    row_sel = 1; draw_sel = 0; arm_sel = "A"; met_sel = "nmse"
    ai_idx = CFG["arms"].index(arm_sel); mi_idx = CFG["metrics"].index(met_sel)
    total = 0.0; nlab = 0
    for ai in range(360):
        p = task_dir / f"task_{rep_sel}_{ai:03d}.npz"
        with np.load(p, allow_pickle=True) as z:
            if str(z["label"]) == lab_sel:
                total += float(z[f"{grid_sel}__per_draw"][row_sel, draw_sel, ai_idx, mi_idx]); nlab += 1
    with np.load(pdr / f"per_draw_{grid_sel}_{rep_sel}.npz", allow_pickle=True) as z:
        stored_agg = float(z[f"label_{lab_sel}"][row_sel, draw_sel, ai_idx, mi_idx])
    recomputed = total / max(nlab, 1)
    ck("per_draw_label_aggregate_parity", nlab == 120 and abs(recomputed - stored_agg) <= 2e-6,
       {"n_alloc_label": nlab, "recomputed": recomputed, "stored": stored_agg,
        "abs_diff": abs(recomputed - stored_agg)})
    # ---------- 5. Public CSV/decision consistency and independent classification ----------
    def read_csv(name):
        with open(HERE / name, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    met_rows = read_csv("R12H_METRICS_SUMMARY.csv")
    # Check selected metric row recomputation from private per_draw file
    with np.load(pdr / "per_draw_primary_C1.npz", allow_pickle=True) as z:
        conds = [str(x) for x in z["conditions"]]
        arr = np.mean(np.stack([np.asarray(z[f"label_{l}"], dtype=np.float64) for l in ("N3", "N6", "N9")], axis=0), axis=0)
    row = conds.index("common_balanced|shared|correlated|moderate")
    values = arr[row, :, CFG["arms"].index("A"), CFG["metrics"].index("nmse")]
    mu = float(values.mean()); se = float(values.std(ddof=1) / math.sqrt(values.shape[0]))
    pub = [r for r in met_rows if r["grid"] == "primary" and r["rep"] == "C1"
           and r["condition"] == "common_balanced|shared|correlated|moderate"
           and r["arm"] == "A" and r["metric"] == "nmse"][0]
    ck("public_metric_row_recomputed", abs(float(pub["mean"]) - mu) <= 1e-9 and abs(float(pub["se"]) - se) <= 1e-9
       and abs(float(pub["ci95_low"]) - (mu - Z95 * se)) <= 1e-8,
       {"pub_mean": float(pub["mean"]), "recomp_mean": mu})
    # closure of public decomposition columns
    gains = read_csv("R12H_ALLOCATION_GAINS.csv")
    inter = read_csv("R12H_REPRESENTATION_INTERACTIONS.csv")
    dcon = read_csv("R12H_READOUT_CONTRASTS.csv")
    gcl = max(abs(float(r["G_closure"])) for r in gains)
    icl = max(abs(float(r["I_closure"])) for r in inter)
    dcl = max(abs(float(r["D_closure"])) for r in dcon)
    ck("public_decomposition_closures", gcl <= 2e-5 and icl <= 2e-5 and dcl <= 2e-5,
       {"max_G_closure": gcl, "max_I_closure": icl, "max_D_closure": dcl})
    # independent classification from private per_draw arrays
    pd = {}
    for g, cfg in CFG["grids"].items():
        for rep in cfg["reps"]:
            with np.load(pdr / f"per_draw_{g}_{rep}.npz", allow_pickle=True) as z:
                pd[(g, rep)] = {
                    "conditions": [str(x) for x in z["conditions"]],
                    "N3": np.asarray(z["label_N3"], dtype=np.float64),
                    "N6": np.asarray(z["label_N6"], dtype=np.float64),
                    "N9": np.asarray(z["label_N9"], dtype=np.float64),
                }
    useful = {}
    for rep in ("C1", "F1"):
        d = pd[("primary", rep)]
        pooled = np.mean(np.stack([d["N3"], d["N6"], d["N9"]], axis=0), axis=0)
        D = pooled.shape[1]
        for ci, cname in enumerate(d["conditions"]):
            for ai, arm in enumerate(CFG["arms"]):
                means = {}
                ok = True
                for m in ("improvement_zero", "improvement_trainmean", "pearson_r", "r2_eval"):
                    mi = CFG["metrics"].index(m)
                    x = pooled[ci, :, ai, mi]
                    mu = float(x.mean()); se = float(x.std(ddof=1) / math.sqrt(D))
                    means[m] = (mu, mu - Z95 * se)
                useful[(rep, cname, arm)] = bool(means["improvement_zero"][1] > 0 and
                                                  means["improvement_trainmean"][1] > 0 and
                                                  means["pearson_r"][0] > 0 and means["r2_eval"][0] > 0)
    # expected reversal recomputation on reference draws using independent bootstrap same seed string
    exp_rev = {}
    for rep in ("C1", "F1"):
        d = pd[("reference", rep)]
        D = d["N3"].shape[1]
        for ci, cname in enumerate(d["conditions"]):
            for a, b in [(p[0], p[1]) for p in CFG["readout_pairs"]]:
                ia = CFG["arms"].index(a); ib = CFG["arms"].index(b)
                mi = CFG["metrics"].index("nmse")
                ga = d["N3"][ci, :, ia, mi] - d["N9"][ci, :, ia, mi]
                gb = d["N3"][ci, :, ib, mi] - d["N9"][ci, :, ib, mi]
                diff = ga - gb
                rng = np.random.default_rng(seed63(f"r12h-boot|{CFG['draw_counts']['bootstrap_seed']}|reference|{rep}|{cname}|{a}|{b}"))
                idx = rng.integers(0, D, size=(int(CFG["draw_counts"]["bootstrap_reps"]), D))
                q = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
                exp_rev[(rep, cname, a, b)] = bool(np.sign(ga.mean()) != np.sign(gb.mean()) and (q[0] > 0 or q[1] < 0))
    # test finite reversal rates
    test_sign_rate = {}
    for rep in ("C1", "F1"):
        d = pd[("primary", rep)]
        for ci, cname in enumerate(d["conditions"]):
            for a, b in [(p[0], p[1]) for p in CFG["readout_pairs"]]:
                ia = CFG["arms"].index(a); ib = CFG["arms"].index(b)
                mi = CFG["metrics"].index("nmse")
                ga = d["N3"][ci, :, ia, mi] - d["N9"][ci, :, ia, mi]
                gb = d["N3"][ci, :, ib, mi] - d["N9"][ci, :, ib, mi]
                test_sign_rate[(rep, cname, a, b)] = float(np.mean(np.sign(ga) != np.sign(gb)))
    useful_pair_cells = []
    for rep in ("C1", "F1"):
        for cname in CFG["primary_condition_names"]:
            for a, b in [(p[0], p[1]) for p in CFG["readout_pairs"]]:
                if useful.get((rep, cname, a), False) and useful.get((rep, cname, b), False):
                    # avoid duplicate per condition pair? one per pair
                    useful_pair_cells.append((rep, cname, a, b))
    R_useful = []; R_nonuseful = []
    for key, val in exp_rev.items():
        if not val:
            continue
        rep, cname, a, b = key
        item = {"rep": rep, "condition": cname, "arm_a": a, "arm_b": b}
        if useful.get((rep, cname, a), False) and useful.get((rep, cname, b), False):
            R_useful.append(item)
        else:
            R_nonuseful.append(item)
    if len(useful_pair_cells) == 0:
        cls_ind = "INCONCLUSIVE_NO_DEMONSTRABLY_USEFUL_CELLS"
    elif len(R_useful) == 0:
        cls_ind = "REVERSALS_WEAK_SIGNAL_RESTRICTED" if len(R_nonuseful) > 0 else "INCONCLUSIVE_NO_EXPECTED_READOUT_REVERSALS"
    else:
        cond_map = {c["name"]: c for c in CFG["conditions"]}
        all_planted = all(cond_map[x["condition"]]["teacher"] in ("C1_planted", "F1_planted") for x in R_useful)
        common_persist = any(cond_map[x["condition"]]["teacher"] == "common_balanced"
                             and test_sign_rate[(x["rep"], x["condition"], x["arm_a"], x["arm_b"])] >= float(CFG["classification"]["FINITE_REVERSAL_RATE_MIN"])
                             for x in R_useful)
        if all_planted and len(R_useful) > 0:
            cls_ind = "REVERSALS_TEACHER_DEPENDENT"
        elif len(R_useful) >= int(CFG["classification"]["USEFUL_MIN_CELLS"]) and common_persist:
            cls_ind = "REVERSALS_PERSIST_UNDER_USEFUL_PREDICTION"
        else:
            cls_ind = "INCONCLUSIVE_MIXED_OR_LOW_PERSISTENCE"
    summary = load_json(HERE / "R12H_ANALYSIS_SUMMARY.json")
    decision = load_json(HERE / "R12H_SCIENTIFIC_DECISION.json")
    pub_cls = summary["classification_inputs"]["classification_rule_result"]
    ck("classification_rule_independent_recompute", cls_ind == pub_cls,
       {"independent": cls_ind, "public": pub_cls,
        "useful_pair_cells": len(useful_pair_cells), "R_useful": len(R_useful), "R_nonuseful": len(R_nonuseful)})
    ck("decision_label_matches_summary", decision.get("readout_dependent_reversal_classification") == pub_cls
       and decision.get("final_decision") == f"R12H_{pub_cls}",
       {"final_decision": decision.get("final_decision")})
    # check public reversals CSV expected flags against independent recompute
    rev_rows = read_csv("R12H_REVERSALS_PREFS.csv")
    rev_ref = {(r["rep"], r["condition"], r["arm_a"], r["arm_b"]): r for r in rev_rows if r["grid"] == "reference"}
    rev_mismatch = 0; rev_checked = 0
    for key, val in exp_rev.items():
        r = rev_ref.get(key)
        if r is None:
            rev_mismatch += 1
            continue
        rev_checked += 1
        if bool(int(r["expected_reversal"])) != val:
            rev_mismatch += 1
    ck("public_expected_reversal_flags_recomputed", rev_mismatch == 0,
       {"checked": rev_checked, "mismatches": rev_mismatch})
    # public report contains decision and required deliverables
    report = (HERE / "FINAL_R12H_REPORT.md").read_text(encoding="utf-8")
    ck("report_contains_decision", decision["final_decision"] in report and pub_cls in report, {})
    req_files = ["R12H_PROTOCOL.md", "R12H_FROZEN_CONFIG.json", "R12H_PROTOCOL_FREEZE_MANIFEST.json",
                 "R12H_TASK1_TEACHER_AUDIT.md", "R12H_TECHNICAL_NOTES.md", "FINAL_R12H_REPORT.md",
                 "R12H_SCIENTIFIC_DECISION.json", "R12H_ANALYSIS_SUMMARY.json",
                 "R12H_RESOURCE_LEDGER.json", "R12H_RESOURCE_LEDGER.md",
                 "R12H_FIG_primary_nmse.png", "R12H_FIG_reversal_summary.png",
                 "R12H_FIG_usefulness_decomposition.png",
                 "R12H_R_REPAIR_PROTOCOL.md", "R12H_R_REPAIR_MANIFEST.json",
                 "R12H_R_DEFECT_AUDIT.json", "R12H_R_DEFECT_AUDIT.md",
                 "R12H_R_CONDITION_MAPPING_AUDIT.csv",
                 "R12H_R_INTERACTION_AUDIT.json", "R12H_R_INTERACTION_AUDIT.csv",
                 "R12H_R_REPAIR_V2_ADDENDUM.md", "R12H_R_REPAIR_V2_MANIFEST.json",
                 "R12H_R_V2_PARITY_TEST.json"]
    ck("required_public_files_exist", all((HERE / n).is_file() for n in req_files),
       {"missing": [n for n in req_files if not (HERE / n).is_file()]})
    # ---------- 6. Privacy / public safety ----------
    abs_private = "/pan" + "fs/"
    forbidden_pat = re.compile(r"sub-[0-9A-Za-z]+|" + re.escape(abs_private) + r"|/home/")
    scan_hits = []
    public_exts = {".md", ".csv", ".json", ".txt"}
    for p in HERE.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix == ".py":
            # code may name the relative private env/default; check only absolute private paths
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if abs_private in txt or re.search(r"sub-[0-9A-Za-z]+", txt):
                scan_hits.append(p.name)
        elif p.suffix in public_exts:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if forbidden_pat.search(txt):
                scan_hits.append(p.name)
    ck("public_safety_no_ids_or_absolute_private_paths", len(scan_hits) == 0, {"hits": scan_hits[:10]})
    raw_public = [p.name for p in HERE.rglob("*") if p.suffix in (".npz", ".npy", ".pkl", ".pt", ".pth") and "private" not in p.name]
    ck("no_raw_arrays_or_weights_in_public_tree", len(raw_public) == 0, {"files": raw_public[:10]})
    # ---------- 7. Resource ledger checks ----------
    ledger = load_json(HERE / "R12H_RESOURCE_LEDGER.json")
    caps = CFG["caps"]
    ck("resource_ledger_within_caps",
       float(ledger["cpu_core_hours_conservative"]) <= caps["cpu_core_hours_max"]
       and int(ledger["additional_private_storage_bytes"]) <= caps["additional_private_storage_bytes_max"]
       and int(ledger["max_concurrent_cpu_workers"]) <= caps["max_concurrent_cpu_workers"]
       and float(ledger["max_recorded_rss_gb"]) <= caps["ram_gb_max"]
       and bool(ledger["caps_pass"]),
       {"cpu_core_h": ledger["cpu_core_hours_conservative"],
        "storage_gb": ledger["additional_private_storage_gb"],
        "workers": ledger["max_concurrent_cpu_workers"],
        "rss_gb": ledger["max_recorded_rss_gb"]})
    ck("resource_no_gpu_downloads_or_new_participant_data",
       float(ledger["gpu_a6000_hours"]) == 0.0 and int(ledger["downloads_bytes"]) == 0
       and int(ledger["new_participant_payload_bytes"]) == 0 and int(ledger["new_checkpoints"]) == 0,
       {})
    n_pass = int(sum(c["ok"] for c in checks))
    out = {
        "schema": "icme-r12h-independent-verification-receipt-v1",
        "stage": "ICME-R12H", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PASS" if n_pass == len(checks) else "FAIL",
        "n_checks": len(checks), "n_pass": n_pass, "n_fail": len(checks) - n_pass,
        "checks": checks,
        "replay_cases": len(replay_cases),
        "replay_max_alpha_abs_diff": replay_max_alpha,
        "replay_max_metric_abs_diff": replay_max_metric,
        "cpu_s_verifier": float(time.process_time() - t0),
        "independent_classification": cls_ind,
    }
    (HERE / "R12H_INDEPENDENT_VERIFICATION_RECEIPT.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Independent verification {out['status']} {n_pass}/{len(checks)}")
    if out["status"] != "PASS":
        for c in checks:
            if not c["ok"]:
                print("FAIL", c)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
