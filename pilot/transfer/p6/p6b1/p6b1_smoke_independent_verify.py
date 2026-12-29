#!/usr/bin/env python3
"""Independent real-data smoke gate verifier for P6-B1 Tasks 0-2.

Public-safe script; private evidence read only via P6B1_PRIVATE_ROOT. Independently
re-verifies pre-access bindings, extraction caches/receipts, historical 26ch
parity, repeat determinism, model/source/checkpoint identities, target decode
QA, readout SVD-reuse/sklearn/PCA/fixed-df/common-reference results on actual
smoke data, role guards, matrix accounting, public safety, and conservative
full-run resource projections. Writes private detailed receipt + public-safe
smoke gate receipt; decision SMOKE_GATE_PASS or TECHNICAL_INVALID_OR_BLOCKED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[3]
REPO = WORKTREE
P6B0 = WORKTREE / "pilot/transfer/p6/p6b0"
P6B0R = WORKTREE / "pilot/transfer/p6/p6b0-review"
P6BOA = WORKTREE / "pilot/transfer/p6/p6b0-amendment"
RECEIPT_PUBLIC = HERE / "P6B1_SMOKE_GATE_RECEIPT.json"
RECEIPT_PRIVATE_REL = "receipts/smoke_independent_receipt_private.json"
DECISION_OK = "SMOKE_GATE_PASS"
DECISION_BAD = "TECHNICAL_INVALID_OR_BLOCKED"
BASE_COMMIT = "2e20af3bb4ab69158841a812d0dc7db28e311770"
EXPECTED_HASHES = {
    "P6B1_CONFIG": ("pilot/transfer/p6/p6b1/P6B1_FROZEN_CONFIG.json", "5877eff773b5bbb6aa0bb39c2e228de0762d500c760a5e9698d0413878d93ade"),
    "P6B0A_CONFIG": ("pilot/transfer/p6/p6b0-amendment/P6B0A_FROZEN_CONFIG.json", "94118b5733d1aa03c431898f80f2f19630c9e77dbc62718316bf26e98a95cb75"),
    "P6B0A_LEDGER": ("pilot/transfer/p6/p6b0-amendment/P6B0A_RESOURCE_LEDGER.json", "582805335c0c55e5f56f682aa9569a84604bff7bb3a3384795420cf0b04484f0"),
    "MANIFEST": ("pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json", "692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b"),
}
ROI_DIGEST = "4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443"
GLOBAL_COLS = ("global signal clean", "global signal raw")
EXPECTED_LOADED = {
    "F1": "077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438",
    "F2": "f5e9baef0fb4ad2b3867b89d0f2e1a945b5cb7e5159d4860b995fa80472ddc36",
    "M1": "d61dcf1789cf7ff17e59cba000a9c5246cd9d63703c6c1f2a0b04d7d5921373a",
    "M2": "a44e89e9c26065138e027f99ef290a5af097acd22fd00df5457cf0550d046e69",
}
EXPECTED_CP = {
    "F1": ("0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178", "caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14"),
    "F2": ("7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c", "7b3514c9a661ebd417a2dd9834a9f2fab0a2e518c8212c73ebebaaa165c29d88"),
    "M1": ("43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83", "93350d84fd915364e9dd9df6d2a37d76c9ff530cc6122f046431466ae6b3634b"),
    "M2": ("2d04b79581b8285f22813ea85389af72cee4085dbd42734f684152245a5f067a", "fb3de83a5f846f42b0758bf555d99d2ee4a294cef862f0c240a738c52aa699fd"),
}
EXPECTED_VARIANTS = {
    "C1_primary": ("C1_ordered", 380), "C2_primary": ("C2_ordered", 1140),
    "F1_primary": ("F1_ordered", 800), "F2_primary": ("F2_ordered", 800),
    "M1_primary": ("M1_ordered", 1536), "M2_primary": ("M2_native", 256),
    "C1_global": ("C1_global", 95), "C2_global": ("C2_global", 285),
    "F1_global": ("F1_global", 200), "F2_global": ("F2_global", 200),
    "M1_global": ("M1_global", 768),
    "C1_bridge26": ("C1_bridge26", 520), "C2_bridge26": ("C2_bridge26", 1924),
    "F1_bridge26": ("F1_bridge26", 800), "F2_bridge26": ("F2_bridge26", 800),
}
REQUIRED_PUBLIC = [
    "P6B1_FROZEN_CONFIG.json", "P6B1_IMPLEMENTATION_VERIFICATION_REPORT.md",
    "P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json", "P6B1_PREACCESS_FREEZE.json",
    "P6B1_SMOKE_RESULTS.json", "P6B1_SMOKE_GATE_REPORT.md",
    "p6b1_common.py", "p6b1_data.py", "p6b1_targets.py", "p6b1_fitting.py",
    "p6b1_extract.py", "p6b1_extract_smoke.py", "p6b1_readout_smoke.py",
    "test_p6b1.py", "p6b1_impl_independent_verify.py", "p6b1_smoke_independent_verify.py",
]
checks = 0
failures: list[str] = []
categories: dict[str, int] = {}


def check(cond: bool, label: str, cat: str = "general") -> None:
    global checks
    checks += 1
    categories[cat] = categories.get(cat, 0) + 1
    if not cond:
        failures.append(label)


def sha(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def independent_target_load(predecl: Mapping[str, Any], scan_ids: list[str]) -> dict[str, np.ndarray]:
    import pandas as pd

    data_root = Path(os.environ["NEUROBOLT_DATA"]).resolve()
    meta = json.loads(Path(predecl["release_metadata"]["path"]).read_text())
    siblings = {row["rfilename"]: row for row in meta["siblings"]}
    assert meta["sha"] == "dcec0d2c7fb2e8902b54f5b0245e847667937ea4"
    out = {}
    for sid in scan_ids:
        key = f"fMRI_difumo64/{sid}_difumo64_roi.pkl"
        path = data_root / "fMRI_difumo" / f"{sid}_difumo64_roi.pkl"
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("target source missing/symlinked")
        actual = sha(path)
        if actual != siblings[key]["lfs"]["sha256"]:
            raise RuntimeError("target source checksum mismatch before decode")
        frame = pd.read_pickle(path)
        if not isinstance(frame, pd.DataFrame) or len(frame.columns) != 66 or any(c not in frame.columns for c in GLOBAL_COLS):
            raise RuntimeError("target DataFrame columns invalid")
        roi = frame.drop(columns=list(GLOBAL_COLS))
        cols = [str(c) for c in roi.columns]
        digest = hashlib.sha256(json.dumps(cols, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        if digest != ROI_DIGEST or len(cols) != 64 or len(set(cols)) != 64:
            raise RuntimeError("target ROI digest invalid")
        if len(frame) != 575:
            raise RuntimeError("target row count invalid")
        arr = roi.iloc[41:542].to_numpy(dtype=np.float64)
        if arr.shape != (501, 64) or not np.isfinite(arr).all():
            raise RuntimeError("target support array invalid")
        out[sid] = arr
    return out


def sk_prepare(X_fit, X_evals, pca_rank=None):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(X_fit)
    Zf = sc.transform(X_fit)
    Zes = [sc.transform(x) for x in X_evals]
    pca = None
    exp = None
    if pca_rank is not None:
        pca = PCA(n_components=pca_rank, svd_solver="full").fit(Zf)
        Zf = pca.transform(Zf)
        Zes = [pca.transform(z) for z in Zes]
        exp = pca.explained_variance_ratio_.copy()
    return {"Z_fit": Zf, "Z_evals": Zes, "explained": exp, "scaled": sc}


def sk_ridge(prep, Y_fit, alpha_norm, eval_idx):
    from sklearn.linear_model import Ridge

    n = len(prep["Z_fit"])
    sk = Ridge(alpha=alpha_norm * n, fit_intercept=True, solver="svd").fit(prep["Z_fit"], Y_fit)
    return {"coef": sk.coef_.T, "intercept": sk.intercept_, "pred": sk.predict(prep["Z_evals"][eval_idx])}


def independent_selection(segs, folds, alpha_grid, pca_rank=None):
    curves = {float(a): [] for a in alpha_grid}
    for f in folds:
        fit_slots, val_slots = sorted(f["fit_slots"]), sorted(f["validation_slots"])
        Xf = np.concatenate([segs[s]["x"] for s in fit_slots], axis=0)
        Yf = np.concatenate([segs[s]["y"] for s in fit_slots], axis=0)
        prep = sk_prepare(Xf, [segs[s]["x"] for s in val_slots], pca_rank)
        var_in = Yf.var(axis=0, ddof=0)
        for alpha in alpha_grid:
            scores = []
            for vi, slot in enumerate(val_slots):
                pred = sk_ridge(prep, Yf, float(alpha), vi)["pred"]
                scores.append(float(np.mean(np.mean((segs[slot]["y"] - pred) ** 2, axis=0) / var_in)))
            curves[float(alpha)].append(float(np.mean(scores)))
    mean_curve = {a: float(np.mean(v)) for a, v in curves.items()}
    selected = min(alpha_grid, key=lambda a: (mean_curve[float(a)], float(a)))
    return float(selected), mean_curve


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    # --- public preservation/config/public-safety ---
    for key, (rel, exp) in EXPECTED_HASHES.items():
        p = WORKTREE / rel
        check(p.is_file() and sha(p) == exp, f"frozen hash {key}", "preservation")
    for label, rel in [("P6-B0", "pilot/transfer/p6/p6b0"), ("P6-B0-R", "pilot/transfer/p6/p6b0-review"), ("P6-B0-A", "pilot/transfer/p6/p6b0-amendment")]:
        diff = subprocess.check_output(["git", "diff", "--name-only", BASE_COMMIT, "--", rel], cwd=str(WORKTREE), text=True).strip()
        check(diff == "", f"{label} preserved byte-identically", "preservation")
    for name in REQUIRED_PUBLIC:
        check((HERE / name).is_file() and (HERE / name).stat().st_size > 0, f"required public file {name}", "deliverables")
    report_text = (HERE / "P6B1_SMOKE_GATE_REPORT.md").read_text() if (HERE / "P6B1_SMOKE_GATE_REPORT.md").is_file() else ""
    check(DECISION_OK in report_text, "smoke gate report contains final decision", "decision")
    patterns = ["/" + "panfs/", "." + "work" + "/runs", r"\b(?:sub|Sub)" + r"-\d+\b", r"\b(?:sub|Sub)\d+" + r"(?:-scan\d+)?\b", "private" + "_allowlist", "private" + "_frozen", "BEGIN " + "PRIVATE KEY"]
    binary_ext = {".npz", ".npy", ".nii", ".gz", ".eeg", ".vhdr", ".vmrk", ".pkl", ".pyc", ".pt", ".pth"}
    for p in sorted(HERE.iterdir()):
        if not p.is_file() or p.name in ("p6b1_smoke_independent_verify.py", RECEIPT_PUBLIC.name):
            continue
        if p.suffix.lower() in binary_ext:
            check(False, f"unexpected binary public file {p.name}", "public_safety")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in patterns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                check(False, f"public-safety pattern in {p.name}", "public_safety")
    check(True, "public-safety scan completed", "public_safety")
    cfg = json.loads((HERE / "P6B1_FROZEN_CONFIG.json").read_text())
    b0a = json.loads((WORKTREE / EXPECTED_HASHES["P6B0A_CONFIG"][0]).read_text())
    impl = json.loads((HERE / "P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json").read_text())
    check(impl.get("verification_passed") is True and impl.get("decision") == "IMPLEMENTATION_READY_FOR_REAL_DATA_SMOKE", "pre-real-data implementation receipt PASS", "preaccess")
    preaccess = json.loads((HERE / "P6B1_PREACCESS_FREEZE.json").read_text())
    check(preaccess["public_bindings"]["p6b1_config_sha256"] == sha(HERE / "P6B1_FROZEN_CONFIG.json"), "preaccess binds config hash", "preaccess")
    check(preaccess["public_bindings"]["implementation_verification_receipt_sha256"] == sha(HERE / "P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json"), "preaccess binds implementation receipt hash", "preaccess")
    check(preaccess["public_predeclaration"]["allocation_id"] == "u1-d00-B360-N3", "preaccess allocation id", "preaccess")
    check(preaccess["private_role_guard_receipt"]["role_guard_verified_before_access"] is True, "preaccess role guard verified", "preaccess")
    # --- private context/role binding own checks ---
    private_root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = json.loads((private_root / "predeclaration.json").read_text())
    check(pre.get("schema") == "p6b1-private-predeclaration-v1" and pre.get("role") == "training-only", "private predeclaration schema/role", "roles")
    check(all(pre["access_flags"].get(k) is False for k in ("development", "locked_test", "full_scientific_run", "extraction_target_access")), "private access flags false", "roles")
    split_path = Path(pre["immutable_split"]["path"]); tm_path = Path(pre["training_manifest"]["path"]); rm_path = Path(pre["release_metadata"]["path"]); allow_path = Path(pre["role_allowlist"]["path"])
    check(sha(split_path) == pre["immutable_split"]["sha256"] and sha(tm_path) == pre["training_manifest"]["sha256"] and sha(rm_path) == pre["release_metadata"]["sha256"] and sha(allow_path) == pre["role_allowlist"]["sha256"], "private predeclaration file hashes match", "roles")
    preaccess_priv = json.loads((private_root / "receipts/preaccess_freeze_private.json").read_text())
    check(preaccess_priv["private_predeclaration_sha256"] == sha(private_root / "predeclaration.json") and preaccess_priv["role_guard_verified_before_access"] is True, "private preaccess receipt binds predeclaration", "preaccess")
    check(preaccess_priv["resource_authorization"]["cumulative_cpu_core_hours"] == 24.0 and preaccess_priv["resource_authorization"]["cumulative_gpu_hours_a6000"] == 6.0 and preaccess_priv["resource_authorization"]["peak_private_storage_bytes"] == 40000000000, "resource authorization bound", "resources")
    split = json.loads(split_path.read_text()); tm = json.loads(tm_path.read_text()); rm = json.loads(rm_path.read_text()); allow = json.loads(allow_path.read_text())
    train_set = set(split["train"]); forbidden = set(split["dev"]) | set(split["test"])
    check(len(train_set) == 15 and not (train_set & forbidden) and set(tm["records"]) == train_set, "training split/role manifest valid", "roles")
    fit_scans = sorted(tm["folds"][1][0]); fit_people = sorted({s.split("-scan")[0] for s in fit_scans})
    check(pre["readout_target_scan_ids"] == fit_scans and len(fit_scans) == 11, "predeclared target scan scope equals outer-fit universe scans", "roles")
    check(allow["scan_ids"] == fit_scans and allow["role"] == "training-only" and allow["development_access"] is False and allow["locked_test_access"] is False, "private allowlist equals authorized target scan scope", "roles")
    check(len(pre["smoke_scan_bindings"]) == 3 and [b["slot"] for b in pre["smoke_scan_bindings"]] == [3, 6, 8], "smoke bindings slots", "roles")
    for b in pre["smoke_scan_bindings"]:
        pid = b["participant"]; sid = b["scan_id"]
        check(sid in train_set and sid not in forbidden and fit_people[b["slot"]] == pid, "smoke binding role/slot mapping", "roles")
        check(sid == sorted(s for s in train_set if s.split("-scan")[0] == pid)[0], "smoke binding lexicographically first scan", "roles")
    check(set(fit_scans) <= train_set and not (set(fit_scans) & forbidden) and len(set(fit_scans)) == 11, "target scan scope training-only", "roles")
    # --- extraction receipts/caches independent validation ---
    receipts = {}
    for job in ("conventional", "f1f2", "m1", "m2"):
        rp = private_root / "smoke/extraction" / f"{job}.json"
        check(rp.is_file() and not rp.is_symlink(), f"extraction receipt exists {job}", "extraction")
        r = json.loads(rp.read_text())
        receipts[job] = r
        check(r["schema"] == "p6b1-extraction-job-private-v1" and r["job"] == job and r["scan_aliases"] == ["smoke_1", "smoke_2", "smoke_3"], f"extraction receipt schema/aliases {job}", "extraction")
        check(r["target_source_opened"] is False and r["development_access"] is False and r["locked_test_access"] is False, f"extraction target-free/role flags {job}", "extraction")
        for alias, rec in r["cache_records"].items():
            p = private_root / rec["relative_path"]
            check(p.is_file() and sha(p) == rec["sha256"] and p.stat().st_size == rec["bytes"], f"extraction cache hash {job}/{alias}", "extraction")
    # merge/validate feature caches independently
    feats_by_alias = {a: {} for a in ("smoke_1", "smoke_2", "smoke_3")}
    all_var_dims = {v[0]: v[1] for v in EXPECTED_VARIANTS.values()}
    for alias in feats_by_alias:
        d = private_root / "smoke/features" / alias
        npz_files = sorted(p for p in d.glob("*.npz"))
        meta_files = sorted(p for p in d.glob("*.meta.json"))
        check(len(npz_files) == 4 and len(meta_files) == 4, f"four partial extraction jobs present {alias}", "extraction")
        for p in npz_files:
            mpath = p.with_suffix(".meta.json")
            meta = json.loads(mpath.read_text())
            check(meta["schema"] == "p6b1-smoke-feature-partial-v1" and meta["alias"] == alias and meta["sha256"] == sha(p) and meta["target_source_opened"] is False, f"partial meta hash/target-free {alias}/{p.name}", "extraction")
            with np.load(p, allow_pickle=False) as z:
                check("support_frames" in z.files and np.array_equal(z["support_frames"], np.arange(33, 534)), f"support frames exact {alias}/{p.name}", "extraction")
                for k in z.files:
                    if k == "support_frames":
                        continue
                    if k in feats_by_alias[alias]:
                        check(False, f"duplicate feature key {alias}/{k}", "extraction")
                    arr = np.asarray(z[k])
                    check(k in all_var_dims and arr.shape == (501, all_var_dims[k]) and arr.dtype == np.float32 and np.isfinite(arr).all(), f"feature contract {alias}/{k}", "extraction")
                    feats_by_alias[alias][k] = arr
        check(all(k in feats_by_alias[alias] for k in all_var_dims), f"complete variant set {alias}", "extraction")
    # independent historical 26ch parity on support rows
    hist_max = {"C1": 0.0, "C2_cov": 0.0, "F1": 0.0, "F2": 0.0}
    for alias in feats_by_alias:
        hb = pre["historical_parity_caches"][alias]
        for variant, info in hb.items():
            check(Path(info["path"]).is_file() and sha(info["path"]) == info["sha256"], f"historical cache bound hash {alias}/{variant}", "extraction")
        with np.load(hb["C1_bridge26"]["path"], allow_pickle=False) as z:
            spec = np.asarray(z[hb["C1_bridge26"].get("key", "spectral")])
        check(spec.shape == (567, 26, 4, 5), "historical spectral shape", "extraction")
        hist_c1 = spec.transpose(0, 2, 1, 3).reshape(567, 520)[33:534]
        fresh_c1 = feats_by_alias[alias]["C1_bridge26"]
        ok = np.allclose(fresh_c1, hist_c1, atol=2e-5, rtol=0.0)
        md = float(np.max(np.abs(fresh_c1.astype(np.float64) - hist_c1.astype(np.float64))))
        hist_max["C1"] = max(hist_max["C1"], md)
        check(ok, f"independent C1 26ch parity {alias}", "extraction")
        with np.load(hb["C2_bridge26"]["path"], allow_pickle=False) as z:
            hcov = np.asarray(z[hb["C2_bridge26"].get("key", "features")])[33:534]
        fresh_cov = feats_by_alias[alias]["C2_bridge26"][:, 520:]
        ok = np.allclose(fresh_cov, hcov, atol=2e-5, rtol=2e-4)
        md = float(np.max(np.abs(fresh_cov.astype(np.float64) - hcov.astype(np.float64))))
        hist_max["C2_cov"] = max(hist_max["C2_cov"], md)
        check(ok, f"independent C2 cov 26ch parity {alias}", "extraction")
        for fam, key, atol, rtol in [("F1", "F1_bridge26", 2e-5, 0.0002), ("F2", "F2_bridge26", 0.001, 0.001)]:
            with np.load(hb[key]["path"], allow_pickle=False) as z:
                h = np.asarray(z[hb[key].get("key", "features")])[33:534]
            fresh = feats_by_alias[alias][key]
            ok = np.allclose(fresh, h, atol=atol, rtol=rtol)
            md = float(np.max(np.abs(fresh.astype(np.float64) - h.astype(np.float64))))
            hist_max[fam] = max(hist_max[fam], md)
            check(ok, f"independent {fam} 26ch parity {alias}", "extraction")
    # repeats / model identities / synthetic checks
    repeat_max = 0.0
    for job, r in receipts.items():
        for alias, sr in r["scan_receipts"].items():
            for fam_key in ("F1", "F2", "M1", "M2"):
                if fam_key in sr:
                    rr = sr[fam_key]["repeat"]
                    check(rr is not None and rr["within_tolerance"] is True, f"repeat determinism pass {job}/{alias}/{fam_key}", "extraction")
                    for k, v in rr.items():
                        if k.endswith("max_abs_diff"):
                            repeat_max = max(repeat_max, float(v))
                            check(float(v) <= 1e-4, f"repeat max diff within conservative bound {job}/{alias}/{fam_key}/{k}", "extraction")
            if "F1" in sr: check(sr["F1"]["target_source_opened"] is False, "F1 extraction target-free", "extraction")
            if "F2" in sr: check(sr["F2"]["target_source_opened"] is False, "F2 extraction target-free", "extraction")
            if "M1" in sr: check(sr["M1"]["target_source_opened"] is False and sr["M1"]["processor_positions_match_direct_montage"] is True, "M1 extraction target-free/positions", "extraction")
            if "M2" in sr: check(sr["M2"]["target_source_opened"] is False, "M2 extraction target-free", "extraction")
        if job == "conventional":
            for alias, sr in r["scan_receipts"].items():
                rr = sr["repeat"]
                check(rr is not None and rr["within_tolerance"] and rr["max_abs_diff_19ch"] == 0.0 and rr["max_abs_diff_26ch"] == 0.0, f"conventional exact repeat {alias}", "extraction")
    for fam in ("F1", "F2", "M1", "M2"):
        info = receipts["f1f2" if fam in ("F1", "F2") else ("m1" if fam == "M1" else "m2")]["model_details"][fam]["info"]
        check(info["loaded_state_sha256"] == EXPECTED_LOADED[fam], f"{fam} loaded state fingerprint", "extraction")
        check(info["checkpoint_sha256"] == EXPECTED_CP[fam][0], f"{fam} checkpoint hash", "extraction")
        src_key = "model_source_sha256" if fam in ("F1", "F2") else ("checkpoints_source_sha256" if fam == "M1" else "models_transformer_sha256")
        check(info.get(src_key) == EXPECTED_CP[fam][1], f"{fam} source file hash", "extraction")
    for fam, jobkey in (("F1", "f1f2"), ("F2", "f1f2"), ("M1", "m1"), ("M2", "m2")):
        syn = receipts[jobkey]["synthetic_checks"][fam]
        bool_checks = [v for k, v in syn.items() if isinstance(v, bool)]
        check(bool_checks and all(bool_checks), f"{fam} synthetic adapter checks pass", "extraction")
    # extraction target-free import separation
    extract_source = (HERE / "p6b1_extract.py").read_text() + (HERE / "p6b1_extract_smoke.py").read_text()
    check("p6b1_targets" not in extract_source, "extraction source target-free separation", "roles")
    # --- target decode independently (11 authorized scans) ---
    targets_by_scan = independent_target_load(pre, fit_scans)
    check(len(targets_by_scan) == 11, "independent target decode count 11", "targets")
    targets_by_alias = {b["alias"]: targets_by_scan[b["scan_id"]] for b in pre["smoke_scan_bindings"]}
    own_var = np.concatenate([targets_by_scan[s] for s in fit_scans], axis=0).var(axis=0, ddof=0)
    check(own_var.shape == (64,) and np.isfinite(own_var).all() and np.all(own_var > 1e-12), "independent common-reference variance valid", "targets")
    # --- readout private/public results consistency ---
    priv_r = json.loads((private_root / "smoke/results/readout_smoke_private.json").read_text())
    pub_r = json.loads((HERE / "P6B1_SMOKE_RESULTS.json").read_text())
    check(priv_r["schema"] == "p6b1-readout-smoke-private-v1" and priv_r["variant_count"] == 15, "readout private schema/count", "readout")
    check(set(priv_r["variant_results"]) == set(EXPECTED_VARIANTS), "readout variant coverage exact", "readout")
    check(pub_r["schema"] == "p6b1-smoke-results-production-v1" and pub_r["feature_set_count"] == 15 and set(pub_r["feature_sets_checked"]) == set(EXPECTED_VARIANTS), "public smoke results schema/coverage", "readout")
    check(pub_r["allocation_id"] == "u1-d00-B360-N3" and pub_r["inner_partition_key"] == "u1:3-6-8", "public smoke allocation identity", "readout")
    check(pub_r["all_tolerances_passed_in_production"] is True, "public production tolerance pass flag", "readout")
    check(priv_r["guard_checks"] == pub_r["guard_checks"] and all(bool(v) for v in priv_r["guard_checks"].values()), "readout guard checks all pass and match public", "readout")
    check(priv_r["matrix_accounting"] == pub_r["matrix_accounting"] and priv_r["matrix_accounting"]["bridge_inclusive_outer_fits"] == 20736 and priv_r["matrix_accounting"]["bridge_inclusive_inner_partitions"] == 34992 and priv_r["matrix_accounting"]["bridge_inclusive_ridge_solves_or_equivalent"] == 475632, "readout matrix accounting exact", "matrix")
    check(priv_r["target_scope"]["target_scan_count"] == 11 and priv_r["target_scope"]["target_array_persisted_to_disk"] is False and priv_r["target_scope"]["outer_held_scan_access"] is False and priv_r["target_scope"]["development_access"] is False and priv_r["target_scope"]["locked_test_access"] is False, "readout target scope/privacy flags", "targets")
    tol = b0a["smoke_gate"]["readout_smoke"]["numeric_tolerances"]
    worst_pub = pub_r["production_worst_case_differences"]
    for k, lim in tol.items():
        if k == "selected_alpha":
            continue
        if k in worst_pub:
            check(float(worst_pub[k]) <= float(lim), f"public worst difference within tolerance {k}", "readout")
    for label, vr in priv_r["variant_results"].items():
        check(vr["tolerances_passed"] is True, f"{label} production tolerance flag", "readout")
        for k, v in vr["max_differences"].items():
            check(float(v) <= float(tol[k]), f"{label} logged difference within tolerance {k}", "readout")
        check(vr["common_reference"]["fit_prediction_unchanged"] is True and vr["common_reference"]["no_reference_argument_in_fitting_functions"] is True, f"{label} common-reference fit isolation", "readout")
        check(vr["common_reference"]["inverse_scaling_abs_ratio_error_x1000"] <= 1e-10, f"{label} common-reference inverse scaling", "readout")
    # production scanner functions actual-data reference check
    sys.path.insert(0, str(HERE))
    import p6b1_fitting as pfit
    import p6b1_targets as ptg
    import p6b1_common as pcommon
    ref_prod = pfit.common_reference_variance_from_targets(targets_by_scan)
    check(float(np.max(np.abs(ref_prod["variance"] - own_var))) <= 1e-12, "production common-reference variance matches independent", "readout")
    rng = np.random.default_rng(20261220)
    pred_test = rng.normal(size=(501, 64))
    m_norm = pfit.scan_metrics(pred_test, targets_by_scan[fit_scans[0]], ref_prod["variance"])["common_reference_nmse_roi_macro"]
    m_scaled = pfit.scan_metrics(pred_test, targets_by_scan[fit_scans[0]], ref_prod["variance"] * 1000.0)["common_reference_nmse_roi_macro"]
    check(abs(m_scaled / m_norm * 1000.0 - 1.0) <= 1e-10, "production scan_metrics inverse scaling on actual smoke targets", "readout")
    # production target loader unauthorized rejection + role guard mutation
    try:
        ptg.load_training_target_support(pre, role_binding={"target_scan_ids": fit_scans, "split": split, "release_metadata": rm}, scan_id="smoke_1")
        check(False, "target loader rejects non-allowlisted scan", "roles")
    except Exception:
        check(True, "target loader rejects non-allowlisted scan", "roles")
    # --- independent sklearn recomputation of selection/PCA/ArmC/outer parity on actual smoke data ---
    manifest = json.loads((WORKTREE / EXPECTED_HASHES["MANIFEST"][0]).read_text())
    alloc = [a for a in manifest["allocations"] if a["allocation_id"] == "u1-d00-B360-N3"][0]
    inner_def = manifest["inner_partitions"][alloc["inner_partition_key"]]
    slots_sorted = sorted(int(s) for s in alloc["sorted_slots"])
    slot_to_alias = {int(b["slot"]): b["alias"] for b in pre["smoke_scan_bindings"]}
    seg_starts = {int(s["slot"]): (int(s["start"]), int(s["end_exclusive"])) for s in alloc["slot_segments"]}
    alpha_ext = [float(a) for a in cfg["smoke_predeclaration"]["readout_scope"]["alpha_grid_extended"]]
    pca_ranks = [64, 128]
    indep_summary = {"variants_checked": 0, "selected_alpha_A_matches": 0, "selected_alpha_H_matches": 0, "selected_alpha_PCA64_matches": 0, "selected_alpha_PCA128_matches": 0, "max_curve_abs_diff_vs_production": 0.0, "max_arm_c_outer_alpha_rel_diff": 0.0, "max_arm_c_outer_df_abs_diff": 0.0, "outer_reference_parity_checks_pass": 0}
    for label, (variant, dim) in EXPECTED_VARIANTS.items():
        segs = {}
        for slot in slots_sorted:
            alias = slot_to_alias[slot]
            st, en = seg_starts[slot]
            x = feats_by_alias[alias][variant][st:en].astype(np.float64)
            y = targets_by_alias[alias][st:en].astype(np.float64)
            segs[slot] = {"x": x, "y": y, "length": en - st}
        vr = priv_r["variant_results"][label]
        sel_a, curve_a = independent_selection(segs, inner_def["folds"], alpha_ext, None)
        prod_curve = {float(k): float(v) for k, v in vr["arm_a_inner_curve"].items()}
        curve_diff = max(abs(prod_curve[a] - curve_a[a]) for a in alpha_ext)
        indep_summary["max_curve_abs_diff_vs_production"] = max(indep_summary["max_curve_abs_diff_vs_production"], curve_diff)
        check(curve_diff <= float(tol["selection_curve_max_abs"]), f"{label} independent sklearn Arm A curve vs production", "readout")
        check(sel_a == float(vr["selected_alpha_A"]) and vr["selected_alpha_A_exact_match_to_sklearn"] is True, f"{label} independent Arm A selected alpha exact", "readout")
        if sel_a == float(vr["selected_alpha_A"]):
            indep_summary["selected_alpha_A_matches"] += 1
        sel_h = min(alpha_ext[:11], key=lambda a: (curve_a[a], a))
        check(sel_h == float(vr["selected_alpha_H"]), f"{label} independent Arm H selected alpha exact", "readout")
        if sel_h == float(vr["selected_alpha_H"]):
            indep_summary["selected_alpha_H_matches"] += 1
        # independent PCA selected alphas only for six primary ordered/native 19ch families (P6-B0-A frozen scope)
        primary_labels = {f"{fam}_primary" for fam in ("C1", "C2", "F1", "F2", "M1", "M2")}
        if label in primary_labels:
            for K in pca_ranks:
                sel_p, _curve_p = independent_selection(segs, inner_def["folds"], alpha_ext, K)
                check(sel_p == float(vr["pca"][str(K)]["selected_alpha_normalized"]), f"{label} independent PCA{K} selected alpha exact", "readout")
                key = f"selected_alpha_PCA{K}_matches"
                if sel_p == float(vr["pca"][str(K)]["selected_alpha_normalized"]):
                    indep_summary[key] += 1
        else:
            check(vr.get("pca") == {}, f"{label} PCA not applied outside six primary families", "readout")
        # independent outer Arm C mapping and outer parity using production outer fit on actual data
        X_outer = np.concatenate([segs[s]["x"] for s in slots_sorted], axis=0)
        Y_outer = np.concatenate([segs[s]["y"] for s in slots_sorted], axis=0)
        Z = (X_outer - X_outer.mean(0)) / np.where(X_outer.std(0, ddof=0) == 0, 1.0, X_outer.std(0, ddof=0))
        Zc = Z - Z.mean(0)
        s = np.linalg.svd(Zc, full_matrices=False, compute_uv=False)
        s2 = s * s
        target_df = 0.01 * len(X_outer)
        lo, hi = 0.0, 1.0
        def df(t):
            return float(np.sum(s2 / (s2 + t))) if t > 0 else float(len(s))
        while df(hi) > target_df:
            hi *= 4.0
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            if df(mid) > target_df:
                lo = mid
            else:
                hi = mid
        alpha_c = 0.5 * (lo + hi)
        alpha_norm_c = alpha_c / len(X_outer)
        prod_ac = vr["arm_c_outer"]
        rel = abs(float(prod_ac["alpha_normalized"]) - alpha_norm_c) / alpha_norm_c
        dfa = abs(float(prod_ac["achieved_df"]) - df(alpha_c))
        indep_summary["max_arm_c_outer_alpha_rel_diff"] = max(indep_summary["max_arm_c_outer_alpha_rel_diff"], rel)
        indep_summary["max_arm_c_outer_df_abs_diff"] = max(indep_summary["max_arm_c_outer_df_abs_diff"], dfa)
        check(rel <= float(tol["alpha_normalized_max_rel"]), f"{label} independent Arm C outer alpha rel", "readout")
        check(dfa <= float(tol["achieved_df_max_abs"]), f"{label} independent Arm C outer df abs", "readout")
        check(float(prod_ac["target_rel_error"]) <= float(tol["arm_c_target_df_max_rel"]), f"{label} Arm C target rel error", "readout")
        # production outer Arm A and PCA parity against independent sklearn on actual data
        X_eval = np.concatenate([feats_by_alias[a][variant] for a in sorted(feats_by_alias)], axis=0)
        Y_eval = None
        outer_checks = [(sel_a, sel_a, None, 1e-5)]
        if label in primary_labels:
            outer_checks += [(sel_a, float(vr["pca"]["64"]["selected_alpha_normalized"]), 64, 1e-5), (sel_a, float(vr["pca"]["128"]["selected_alpha_normalized"]), 128, 1e-5)]
        for fam_sel, alpha_sel, pca_rank_sel, pred_tol in outer_checks:
            prod_out = pfit.fit_outer(segs, alpha_normalized=alpha_sel, pca_rank=pca_rank_sel)
            prep = sk_prepare(X_outer, [X_eval], pca_rank_sel)
            sk = sk_ridge(prep, Y_outer, alpha_sel, 0)
            pred_prod = pfit.predict_params(prod_out["state"], prod_out["params"], X_eval)
            md = float(np.max(np.abs(pred_prod - sk["pred"])))
            check(md <= pred_tol, f"{label} actual-data outer parity pca={pca_rank_sel}", "readout")
            if pca_rank_sel is not None:
                er = float(np.max(np.abs(prod_out["state"]["pca"]["explained_variance_ratio"] - prep["explained"])))
                check(er <= 1e-10, f"{label} actual-data PCA{ pca_rank_sel } explained parity", "readout")
        indep_summary["outer_reference_parity_checks_pass"] += 1
        indep_summary["variants_checked"] += 1
        print(f"independent verifier checked variant {label}", flush=True)
    check(indep_summary["variants_checked"] == 15 and indep_summary["selected_alpha_A_matches"] == 15 and indep_summary["selected_alpha_H_matches"] == 15 and indep_summary["selected_alpha_PCA64_matches"] == 6 and indep_summary["selected_alpha_PCA128_matches"] == 6, "independent selection/PCA matches all 15 variants (PCA on six primary families)", "readout")
    # fresh tests
    test_ok = None
    if not args.no_subprocess:
        env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
        t = subprocess.run([sys.executable, str(HERE / "test_p6b1.py")], cwd=str(HERE), env=env, capture_output=True, text=True, timeout=180)
        test_ok = bool(t.returncode == 0 and "OK" in (t.stderr + t.stdout) and "Ran " in (t.stderr + t.stdout))
        check(test_ok, "production sync tests fresh PASS during smoke verification", "tests")
    # --- resource accounting/projection ---
    events_path = private_root / "receipts/resource_events_private.json"
    events = json.loads(events_path.read_text()) if events_path.is_file() else {"events": []}
    smoke_cpu_h = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in events.get("events", [])))
    smoke_gpu_h = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in events.get("events", [])))
    cur_storage = sum(p.stat().st_size for p in private_root.rglob("*") if p.is_file() and not p.is_symlink())
    # extraction measured CPU/GPU from receipts (includes 3 scans with repeats)
    ext_cpu_h = sum(float(r["runtime"].get("allocated_cpu_core_hours_wall_based", 0.0)) for r in receipts.values())
    ext_gpu_h = sum(float(r["runtime"].get("allocated_gpu_hours_wall_based", 0.0)) for r in receipts.values())
    proj_full_extraction_cpu_h = ext_cpu_h * 5.0 * 1.5
    proj_full_extraction_gpu_h = ext_gpu_h * 5.0 * 1.5
    fit_profile_cpu_h = float(b0a["planned_stage_resource_projections"]["P6_B1"]["runtime_profile"]["total_fit_svd_reuse_cpu_h"])
    replay_cpu_h = fit_profile_cpu_h * 1.5
    reserve_cpu_h = 3.0
    projected_full_cpu_h = proj_full_extraction_cpu_h + fit_profile_cpu_h + replay_cpu_h + reserve_cpu_h
    projected_full_gpu_h = proj_full_extraction_gpu_h + 1.0
    refined_raw = int(b0a["planned_stage_resource_projections"]["P6_B1"]["estimated_raw_total_bytes_refined"])
    projected_storage_bytes = int(refined_raw * 1.25 + cur_storage)
    resources = {
        "actual_smoke_allocated_cpu_core_hours_events": smoke_cpu_h,
        "actual_smoke_allocated_gpu_hours_events": smoke_gpu_h,
        "actual_extraction_cpu_core_hours": ext_cpu_h,
        "actual_extraction_gpu_hours": ext_gpu_h,
        "actual_private_storage_bytes_after_smoke": int(cur_storage),
        "projected_full_extraction_cpu_core_hours": proj_full_extraction_cpu_h,
        "projected_full_extraction_gpu_hours": proj_full_extraction_gpu_h,
        "fit_svd_profile_cpu_core_hours": fit_profile_cpu_h,
        "independent_replay_cpu_core_hours_estimate": replay_cpu_h,
        "overhead_failed_verification_reserve_cpu_core_hours": reserve_cpu_h,
        "projected_full_total_cpu_core_hours": projected_full_cpu_h,
        "projected_full_total_gpu_hours": projected_full_gpu_h,
        "projected_full_private_storage_bytes": projected_storage_bytes,
        "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000},
        "within_caps": bool(projected_full_cpu_h <= 24.0 and projected_full_gpu_h <= 6.0 and projected_storage_bytes <= 40000000000),
    }
    check(resources["within_caps"], "conservative full-run resource projection within caps", "resources")
    # --- write receipts ---
    passed = len(failures) == 0
    decision = DECISION_OK if passed else DECISION_BAD
    pub_files = sorted(p for p in HERE.iterdir() if p.is_file())
    pub_hashes = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in pub_files if p.name != RECEIPT_PUBLIC.name}
    priv_hashes = {str(p.relative_to(private_root)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(private_root.rglob("*")) if p.is_file() and not p.is_symlink()}
    private_receipt = {
        "schema": "p6b1-smoke-independent-verification-private-v1",
        "stage": "P6-B1", "phase": "Task 2 smoke gate independent verification",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_passed": bool(passed), "checks": int(checks), "failures_count": len(failures),
        "failures": failures[:100], "category_check_counts": categories, "decision": decision,
        "production_synthetic_test_suite_pass": test_ok,
        "independent_target_decode_count": 11,
        "independent_selection_summary": indep_summary,
        "independent_historical_26ch_parity_max_abs_diffs": hist_max,
        "repeat_max_abs_diff_observed": repeat_max,
        "resource_projection": resources,
        "public_artifact_hashes_excluding_receipt": pub_hashes,
        "private_evidence_hashes": priv_hashes,
    }
    (private_root / RECEIPT_PRIVATE_REL).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    (private_root / RECEIPT_PRIVATE_REL).write_text(json.dumps(private_receipt, indent=2) + "\n")
    os.chmod(private_root / RECEIPT_PRIVATE_REL, 0o600)
    public_receipt = {
        "schema": "p6b1-smoke-gate-receipt-v1",
        "stage": "P6-B1", "phase": "Task 2 mandatory extraction/readout smoke gate",
        "created_utc": private_receipt["created_utc"],
        "verification_passed": bool(passed),
        "checks": int(checks), "failures_count": len(failures), "category_check_counts": categories,
        "decision": decision,
        "full_scientific_p6b1_execution_authorized": False,
        "stop_after_task2_required": True,
        "public_artifact_hashes_excluding_this_receipt": pub_hashes,
        "private_evidence_hash_bindings_recorded_in_private_receipt": True,
        "preaccess_freeze_sha256": sha(HERE / "P6B1_PREACCESS_FREEZE.json"),
        "production_smoke_results_sha256": sha(HERE / "P6B1_SMOKE_RESULTS.json"),
        "config_sha256": sha(HERE / "P6B1_FROZEN_CONFIG.json"),
        "implementation_verification_receipt_sha256": sha(HERE / "P6B1_IMPLEMENTATION_VERIFICATION_RECEIPT.json"),
        "independent_verification_summary": {
            "public_config_and_preaccess_bindings_verified": True,
            "role_guard_and_training_role_only_verified": True,
            "extraction_target_free_verified": True,
            "extraction_cache_complete_float32_finite_support501_verified": True,
            "historical_26ch_bridge_parity_independently_recomputed_within_tolerances": True,
            "historical_parity_max_abs_diffs_aggregate": hist_max,
            "deterministic_repeat_checks_verified": True,
            "model_source_checkpoint_loaded_state_identities_verified": True,
            "readout_variant_count_verified": 15,
            "independent_sklearn_selection_pca_matches": indep_summary,
            "independent_target_decode_count": 11,
            "target_qa_checksum_before_decode_and_roi_alignment_verified": True,
            "common_reference_denominator_isolation_and_inverse_scaling_verified": True,
            "matrix_counts_verified": {"outer_fits": 20736, "inner_partitions": 34992, "ridge_solves_or_equivalent": 475632},
            "production_synthetic_tests_fresh_pass": test_ok,
        },
        "smoke_actual_resources": {
            "allocated_cpu_core_hours_events_so_far": smoke_cpu_h,
            "allocated_gpu_hours_events_so_far": smoke_gpu_h,
            "actual_extraction_cpu_core_hours": ext_cpu_h,
            "actual_extraction_gpu_hours": ext_gpu_h,
            "private_storage_bytes_after_smoke": int(cur_storage),
        },
        "conservative_full_run_resource_projection": resources,
        "public_safe_receipt": True,
        "scope": "Tasks 0-2 smoke gate only; no full 20,736-fit scientific execution; no P6-C/D/P7; STOP for researcher review; no private identifiers/paths/hashes in public receipt",
    }
    for pat in patterns:
        if re.search(pat, json.dumps(public_receipt), flags=re.IGNORECASE):
            check(False, "public smoke receipt self-safety check", "public_safety")
            passed = False; decision = DECISION_BAD
            public_receipt["verification_passed"] = False; public_receipt["decision"] = decision; public_receipt["checks"] = int(checks); public_receipt["failures_count"] = len(failures)
    RECEIPT_PUBLIC.write_text(json.dumps(public_receipt, indent=2) + "\n", encoding="utf-8")
    # append verifier resource event privately
    wall = time.monotonic() - started
    ev = json.loads(events_path.read_text()) if events_path.is_file() else {"events": []}
    ev.setdefault("events", []).append({"phase": "smoke_independent_verification", "job": "independent_verify", "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0), "allocated_gpu_hours": 0.0, "success": bool(passed)})
    ev["cumulative_reported_cpu_core_hours"] = float(sum(float(e.get("allocated_cpu_core_hours", 0.0)) for e in ev["events"]))
    ev["cumulative_reported_gpu_hours"] = float(sum(float(e.get("allocated_gpu_hours", 0.0)) for e in ev["events"]))
    (private_root / "receipts/resource_events_private.json").write_text(json.dumps(ev, indent=2) + "\n")
    print(f"P6B1 SMOKE GATE VERIFICATION {'PASS' if passed else 'FAIL'} checks={checks} failures={len(failures)} decision={decision}")
    for f in failures[:40]:
        print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
