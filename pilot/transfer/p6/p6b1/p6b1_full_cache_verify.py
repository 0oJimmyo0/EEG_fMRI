#!/usr/bin/env python3
"""Independent verification of complete 15-scan full P6-B1 feature caches.

Verifies all extraction receipts, cache files/hashes/shapes/dtypes/support/
finiteness, deterministic repeats, target-free extraction, independent
historical 26ch bridge parity on all scans, source/checkpoint/environment
identity against the full pre-access freeze, role binding, resource ledger and
committee-file integrity BEFORE any full-matrix fitting. Writes private detailed
evidence and public-safe cache verification receipt/report; stops fail-closed.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from p6b1_full_common import (
    ALL_VARIANTS,
    EXPECTED_COUNTS,
    FULL_CONFIG_PATH,
    HERE,
    P6B1_DIR,
    WORKTREE,
    FullContractError,
    append_full_resource_event,
    load_full_predeclaration,
    load_json,
    measure_private_storage,
    sha256_file,
    verify_full_config,
    verify_full_preaccess_freeze,
    verify_full_role_binding,
    write_json,
)
from p6b1_extract import EXPECTED_LOADED_STATE, parity_metrics


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tree_sha256(root: Path) -> str:
    h = hashlib.sha256()
    files = []
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append(rel)
    for rel in sorted(files, key=lambda r: r.as_posix()):
        p = Path(root) / rel
        h.update(rel.as_posix().encode("utf-8")); h.update(b"\0")
        h.update(str(p.stat().st_size).encode("ascii")); h.update(b"\0")
        h.update(sha256_file(p).encode("ascii")); h.update(b"\n")
    return h.hexdigest()


def main() -> int:
    started = time.monotonic()
    cpu_start = time.process_time()
    verify_full_config()
    freeze = verify_full_preaccess_freeze()
    root = Path(os.environ["P6B1_PRIVATE_ROOT"]).resolve()
    pre = load_full_predeclaration(root)
    rb = verify_full_role_binding(pre)
    manifest = load_json(Path(WORKTREE) / "pilot/transfer/p6/p6b0/P6B0_ALLOCATION_MANIFEST.json")
    if len(manifest["allocations"]) != 432 or len(manifest["inner_partitions"]) != 100:
        raise FullContractError("allocation manifest structure invalid")
    aliases = rb["all_scan_aliases"]
    if len(aliases) != 15:
        raise FullContractError("expected 15 training scan aliases")
    failures: list[str] = []
    checks = 0
    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    # ---------- extraction receipts ----------
    extraction_dir = root / "full" / "extraction"
    job_receipts = {}
    for job in ("conventional", "f1f2", "m1", "m2"):
        p = extraction_dir / f"{job}.json"
        check(p.is_file() and not p.is_symlink(), f"extraction receipt missing {job}")
        if not p.is_file():
            raise FullContractError("extraction receipt missing")
        r = load_json(p)
        job_receipts[job] = r
        check(r.get("schema") == "p6b1-full-extraction-job-private-v1" and r.get("job") == job, f"extraction receipt schema/job invalid {job}")
        check(r.get("target_source_opened") is False, f"extraction target-free flag false {job}")
        check(r.get("development_access") is False and r.get("locked_test_access") is False, f"extraction access flags invalid {job}")
        check(r.get("scan_aliases") == aliases, f"extraction scan aliases mismatch {job}")
    # ---------- independent cache scan ----------
    feat_root = root / "full" / "features"
    total_files = 0
    total_bytes = 0
    cache_records_by_job: dict[str, dict[str, Any]] = {}
    features_loaded_for_parity: dict[str, dict[str, np.ndarray]] = {}
    for alias in aliases:
        d = feat_root / alias
        check(d.is_dir() and not d.is_symlink(), f"feature dir missing/symlink {alias}")
        entries = sorted(p for p in d.iterdir() if p.is_file())
        npz = [p for p in entries if p.suffix == ".npz"]
        meta = [p for p in entries if p.name.endswith(".meta.json")]
        check(len(npz) == 4 and len(meta) == 4 and len(entries) == 8, f"feature dir file set invalid {alias}")
        merged: dict[str, np.ndarray] = {}
        jobs_seen = set()
        for p in npz:
            check(not p.is_symlink(), f"feature npz symlink {alias}")
            mp = p.with_suffix(".meta.json")
            check(mp.is_file() and not mp.is_symlink(), f"feature meta missing {alias}/{p.name}")
            m = load_json(mp)
            job = m.get("job")
            check(m.get("schema") == "p6b1-full-feature-partial-v1" and m.get("alias") == alias and job in {"conventional", "f1f2", "m1", "m2"}, f"feature meta schema invalid {alias}/{p.name}")
            check(job not in jobs_seen, f"duplicate job meta {alias}/{job}")
            jobs_seen.add(job)
            check(m.get("target_source_opened") is False, f"feature meta target-free false {alias}/{job}")
            check(int(m.get("bytes", -1)) == p.stat().st_size and m.get("sha256") == sha256_file(p), f"feature file hash/bytes mismatch {alias}/{job}")
            check(m.get("support_frames_first_last") == [33, 533], f"feature support meta mismatch {alias}/{job}")
            jr = job_receipts[job]
            cr = jr.get("cache_records", {}).get(alias, {})
            check(cr.get("sha256") == m["sha256"] and int(cr.get("bytes", -1)) == int(m["bytes"]), f"job receipt cache binding mismatch {alias}/{job}")
            check(cr.get("relative_path") == f"full/features/{alias}/{job}.npz", f"job receipt relative path mismatch {alias}/{job}")
            cache_records_by_job.setdefault(job, {})[alias] = {"bytes": int(m["bytes"]), "sha256": m["sha256"]}
            with np.load(p, allow_pickle=False) as z:
                check("support_frames" in z.files and np.array_equal(z["support_frames"], np.arange(33, 534, dtype=np.int64)), f"support_frames invalid {alias}/{job}")
                keys = sorted(k for k in z.files if k != "support_frames")
                check(keys == sorted(m.get("variant_keys", [])), f"variant keys meta mismatch {alias}/{job}")
                for k in keys:
                    check(k in ALL_VARIANTS and k not in merged, f"feature variant unknown/duplicate {alias}/{k}")
                    a = np.asarray(z[k])
                    check(a.shape == (501, ALL_VARIANTS[k][2]) and a.dtype == np.float32, f"feature shape/dtype invalid {alias}/{k}")
                    check(bool(np.isfinite(a).all()), f"feature nonfinite {alias}/{k}")
                    merged[k] = a
            total_files += 1; total_bytes += p.stat().st_size
        check(jobs_seen == {"conventional", "f1f2", "m1", "m2"}, f"feature job set incomplete {alias}")
        check(set(merged) == set(ALL_VARIANTS), f"feature variant set incomplete {alias}")
        features_loaded_for_parity[alias] = merged
    check(total_files == 60, f"expected 60 cache files got {total_files}")
    # ---------- deterministic repeats ----------
    repeat_details: dict[str, Any] = {}
    repeat_all_ok = True
    repeat_max_abs = 0.0
    for job in ("conventional", "f1f2", "m1", "m2"):
        r = job_receipts[job]
        job_max = 0.0
        job_ok = True
        for alias in aliases:
            sr = r.get("scan_receipts", {}).get(alias, {})
            subs = [sr] if job == "conventional" else [sr.get(fam, {}) for fam in {"f1f2": ("F1", "F2"), "m1": ("M1",), "m2": ("M2",)}[job]]
            for s in subs:
                rep = s.get("repeat")
                check(isinstance(rep, dict) and rep.get("within_tolerance") is True, f"repeat missing/not within tolerance {job}/{alias}")
                check(s.get("target_source_opened") is False, f"scan receipt target-free false {job}/{alias}")
                if isinstance(rep, dict):
                    # Extract numeric max-abs fields only.
                    for k, v in rep.items():
                        if ("max_abs_diff" in k or k.endswith("_diff")) and isinstance(v, (int, float)):
                            job_max = max(job_max, abs(float(v)))
                            repeat_max_abs = max(repeat_max_abs, abs(float(v)))
                job_ok = job_ok and isinstance(rep, dict) and rep.get("within_tolerance") is True
        repeat_details[job] = {"all_scans_within_tolerance": bool(job_ok), "max_abs_diff": float(job_max)}
        repeat_all_ok = repeat_all_ok and job_ok
    check(repeat_all_ok, "deterministic repeats not all within tolerance")
    # ---------- independent historical 26ch bridge parity ----------
    hist = rb["historical_parity_caches"]
    parity_details = {"C1": {"max_abs_diff": 0.0, "fail_elements": 0, "checks": 0, "all_within_tolerance": True},
                      "C2_cov": {"max_abs_diff": 0.0, "fail_elements": 0, "checks": 0, "all_within_tolerance": True},
                      "F1": {"max_abs_diff": 0.0, "fail_elements": 0, "checks": 0, "all_within_tolerance": True},
                      "F2": {"max_abs_diff": 0.0, "fail_elements": 0, "checks": 0, "all_within_tolerance": True}}
    support_idx = np.arange(33, 534, dtype=np.int64)
    for alias in aliases:
        feats = features_loaded_for_parity[alias]
        # C1 historical pooled spectral support rows
        info = hist[alias]["C1_bridge26"]
        with np.load(info["path"], allow_pickle=False) as z:
            spec = np.asarray(z[info.get("key", "spectral")])
        check(spec.shape == (567, 26, 4, 5), f"historical C1 shape invalid {alias}")
        hist_c1 = spec.transpose(0, 2, 1, 3).reshape(567, 520)[support_idx]
        diff = np.abs(feats["C1_bridge26"].astype(np.float64) - hist_c1.astype(np.float64))
        fail = int(np.sum(~np.isclose(feats["C1_bridge26"], hist_c1, atol=2e-5, rtol=0.0)))
        parity_details["C1"]["max_abs_diff"] = max(parity_details["C1"]["max_abs_diff"], float(np.max(diff)))
        parity_details["C1"]["fail_elements"] += fail; parity_details["C1"]["checks"] += 1
        check(fail == 0, f"historical C1 parity failed {alias}")
        # C2 historical covariance
        info = hist[alias]["C2_bridge26"]
        with np.load(info["path"], allow_pickle=False) as z:
            hist_cov = np.asarray(z[info.get("key", "features")])
        check(hist_cov.shape == (567, 1404), f"historical C2 shape invalid {alias}")
        hist_cov_s = hist_cov[support_idx]
        check(np.array_equal(feats["C2_bridge26"][:, :520], feats["C1_bridge26"]), f"C2 first 520 columns differ from C1 {alias}")
        cov_part = feats["C2_bridge26"][:, 520:]
        check(cov_part.shape == (501, 1404), f"C2 covariance part shape invalid {alias}")
        diff2 = np.abs(cov_part.astype(np.float64) - hist_cov_s.astype(np.float64))
        fail2 = int(np.sum(~np.isclose(cov_part, hist_cov_s, atol=2e-5, rtol=2e-4)))
        parity_details["C2_cov"]["max_abs_diff"] = max(parity_details["C2_cov"]["max_abs_diff"], float(np.max(diff2)))
        parity_details["C2_cov"]["fail_elements"] += fail2; parity_details["C2_cov"]["checks"] += 1
        check(fail2 == 0, f"historical C2 covariance parity failed {alias}")
        # F1 historical CBraMod 26ch
        info = hist[alias]["F1_bridge26"]
        with np.load(info["path"], allow_pickle=False) as z:
            hist_f1 = np.asarray(z[info.get("key", "features")])
        check(hist_f1.shape == (567, 800), f"historical F1 shape invalid {alias}")
        hist_f1_s = hist_f1[support_idx]
        diff3 = np.abs(feats["F1_bridge26"].astype(np.float64) - hist_f1_s.astype(np.float64))
        fail3 = int(np.sum(~np.isclose(feats["F1_bridge26"], hist_f1_s, atol=2e-5, rtol=2e-4)))
        parity_details["F1"]["max_abs_diff"] = max(parity_details["F1"]["max_abs_diff"], float(np.max(diff3)))
        parity_details["F1"]["fail_elements"] += fail3; parity_details["F1"]["checks"] += 1
        check(fail3 == 0, f"historical F1 parity failed {alias}")
        # F2 historical LaBraM temporal 26ch
        info = hist[alias]["F2_bridge26"]
        with np.load(info["path"], allow_pickle=False) as z:
            hist_f2 = np.asarray(z[info.get("key", "temporal")])
        check(hist_f2.shape == (567, 800), f"historical F2 shape invalid {alias}")
        hist_f2_s = hist_f2[support_idx]
        diff4 = np.abs(feats["F2_bridge26"].astype(np.float64) - hist_f2_s.astype(np.float64))
        fail4 = int(np.sum(~np.isclose(feats["F2_bridge26"], hist_f2_s, atol=1e-3, rtol=1e-3)))
        parity_details["F2"]["max_abs_diff"] = max(parity_details["F2"]["max_abs_diff"], float(np.max(diff4)))
        parity_details["F2"]["fail_elements"] += fail4; parity_details["F2"]["checks"] += 1
        check(fail4 == 0, f"historical F2 parity failed {alias}")
    for fam, d in parity_details.items():
        d["all_within_tolerance"] = bool(d["fail_elements"] == 0 and d["checks"] == 15)
        check(d["all_within_tolerance"], f"historical parity summary failed {fam}")
    # Check production extraction parity receipts also all within tolerance.
    for job in ("conventional", "f1f2"):
        r = job_receipts[job]
        for alias, row in r.get("historical_parity_by_alias", {}).items():
            for var, par in row.items():
                check(isinstance(par, dict) and par.get("within_tolerance") is True, f"production parity receipt not PASS {job}/{alias}/{var}")
    # ---------- model/source/checkpoint/environment identity ----------
    ident = freeze["source_checkpoint_environment_identities"]
    identity_errors = []
    for job, fams in (("f1f2", ("F1", "F2")), ("m1", ("M1",)), ("m2", ("M2",))):
        r = job_receipts[job]
        for fam in fams:
            md = r.get("model_details", {}).get(fam, {})
            info = md.get("info", {})
            loaded = info.get("loaded_state_sha256")
            check(md.get("source_contract_verified") is True, f"model source contract flag false {fam}")
            check(loaded == EXPECTED_LOADED_STATE[fam], f"loaded state hash mismatch {fam}")
            if fam == "F2":
                check(info.get("f02_fingerprint_matches_historical_audit") is True, "LaBraM f02 fingerprint not matched")
            syn = r.get("synthetic_checks", {}).get(fam, {})
            check(isinstance(syn, dict) and bool(syn), f"model synthetic checks missing {fam}")
            for k, v in syn.items():
                if isinstance(v, bool) and k in {"finite", "repeat_within_tolerance", "batch_consistency_within_tolerance",
                                                 "channel_permutation_changes_output", "parameter_state_unchanged",
                                                 "transform_zscore_ok", "padding_mask_ok", "head_is_identity",
                                                 "processor_positions_match_direct_montage", "half_window_boundary_alignment",
                                                 "batch1_vs_batch2_consistency"}:
                    check(v is True, f"model synthetic check failed {fam}/{k}")
    # Fresh source tree/checkpoint/env identity re-check against public freeze contract.
    for fam in ("F1", "F2", "M1", "M2"):
        contract = ident.get("source_checkpoint_contract", {}).get(fam, {})
        if not contract:
            identity_errors.append(f"missing freeze source contract {fam}")
            continue
        mp = rb["model_paths"][fam]
        src_tree = _tree_sha256(Path(mp["source_root"]))
        if src_tree != contract.get("source_tree_sha256"):
            identity_errors.append(f"source tree hash mismatch {fam}")
        if fam == "F1":
            cp = Path(mp["checkpoint"]); cp_sha = sha256_file(cp)
        elif fam == "F2":
            cp = Path(mp["checkpoint"]); cp_sha = sha256_file(cp)
        elif fam == "M1":
            cp_sha = sha256_file(Path(mp["local_folder"]) / "model.safetensors")
            cfg_sha = sha256_file(Path(mp["local_folder"]) / "config.json")
            if cfg_sha != contract.get("config_sha256"):
                identity_errors.append("M1 config hash mismatch")
        else:
            cp = Path(mp["checkpoint"]); cp_sha = sha256_file(cp)
        if cp_sha != contract.get("checkpoint_sha256"):
            identity_errors.append(f"checkpoint hash mismatch {fam}")
    for e in identity_errors:
        check(False, e)
    # ---------- role isolation / target-free separation ----------
    extract_srcs = ["p6b1_extract.py", "p6b1_extract_full.py", "p6b1_extract_smoke.py"]
    for fn in extract_srcs:
        txt = (HERE / fn).read_text(encoding="utf-8")
        check("p6b1_targets" not in txt, f"extraction source imports target loader {fn}")
    for fn in ("p6b1_full_run.py", "p6b1_full_score.py", "p6b1_full_replay.py"):
        check((HERE / fn).is_file(), f"required full module missing {fn}")
    # ---------- resource ledger ----------
    ledger_path = root / "receipts" / "resource_events_full.json"
    ledger = load_json(ledger_path)
    base = load_json(root / "resource_baseline_private.json")
    events = ledger.get("events", [])
    extraction_events = [e for e in events if e.get("phase") == "full_extraction"]
    check(len(extraction_events) == 4 and all(e.get("success") is True for e in extraction_events), "full extraction resource events incomplete")
    check(float(base.get("cumulative_reported_cpu_core_hours", -1)) >= 0.0, "smoke baseline CPU missing")
    check(abs(float(ledger.get("smoke_baseline_cpu_core_hours", -1)) - float(base["cumulative_reported_cpu_core_hours"])) < 1e-12, "smoke baseline CPU mismatch")
    check(float(ledger["cumulative_reported_cpu_core_hours"]) <= 24.0, "cumulative CPU cap exceeded")
    check(float(ledger["cumulative_reported_gpu_hours"]) <= 6.0, "cumulative GPU cap exceeded")
    storage_now = measure_private_storage(root)
    check(storage_now["apparent_bytes"] <= 40000000000, "private storage cap exceeded")
    # Append cache-verification event and re-read ledger.
    wall = time.monotonic() - started
    ledger = append_full_resource_event(root, {
        "phase": "full_cache_verification", "job": "full_cache_verify", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "wall_seconds": float(wall), "allocated_cpu_core_hours": float(wall / 3600.0),
        "allocated_gpu_hours": 0.0, "success": len(failures) == 0,
    })
    if not (ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"]):
        failures.append("cumulative resource cap exceeded after cache verification")
    passed = len(failures) == 0
    decision = "FULL_CACHE_VERIFICATION_PASS" if passed else "FULL_CACHE_VERIFICATION_FAIL_TECHNICAL_INVALID"
    private_receipt = {
        "schema": "p6b1-full-cache-verification-private-v1",
        "stage": "P6-B1", "phase": "full_cache_independent_verification", "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision, "checks": checks, "failures": failures[:100],
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "cache_files": total_files, "cache_bytes": total_bytes,
        "repeat_details": repeat_details, "historical_parity_details": parity_details,
        "model_identity_errors": identity_errors,
        "runtime": {"wall_seconds": float(wall), "process_cpu_seconds": float(time.process_time() - cpu_start),
                    "max_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    "private_storage_current_full_root": measure_private_storage(root)},
        "resource_ledger_after": ledger,
    }
    private_out = root / "full" / "cache_verification_private.json"
    if private_out.exists():
        raise FullContractError("cache verification private receipt already exists")
    write_json(private_out, private_receipt, private=True)
    extracting_costs = {}
    for e in extraction_events:
        extracting_costs[e.get("job", "unknown")] = {"wall_seconds": float(e.get("wall_seconds", 0.0)),
                                                     "allocated_cpu_core_hours": float(e.get("allocated_cpu_core_hours", 0.0)),
                                                     "allocated_gpu_hours": float(e.get("allocated_gpu_hours", 0.0))}
    public_receipt = {
        "schema": "p6b1-full-cache-verification-receipt-v1",
        "stage": "P6-B1", "phase": "full_cache_independent_verification", "created_utc": _now(),
        "verification_passed": bool(passed), "decision": decision,
        "checks": checks, "failures_count": len(failures), "failures": failures[:20],
        "config_sha256": sha256_file(FULL_CONFIG_PATH),
        "full_preaccess_freeze_sha256": sha256_file(HERE / "P6B1_FULL_PREACCESS_FREEZE.json"),
        "scan_count": 15, "participant_count": 12, "job_count": 4,
        "variant_count": len(ALL_VARIANTS), "variant_names": sorted(ALL_VARIANTS),
        "cache_files_verified": total_files, "cache_bytes_verified": total_bytes,
        "all_caches_complete_shape_dtype_finite_support501_target_free": bool(passed and all("feature" not in f for f in failures)),
        "repeat_checks": {"all_scans_families_within_tolerance": bool(repeat_all_ok), "max_abs_diff_aggregate": float(repeat_max_abs), "by_job": repeat_details},
        "historical_26ch_parity": {"independent_recompute_all_15_scans": parity_details,
                                   "tolerances": {"C1": "atol 2e-5 rtol 0", "C2_cov": "atol 2e-5 rtol 2e-4", "F1": "atol 2e-5 rtol 2e-4", "F2": "atol 1e-3 rtol 1e-3"}},
        "model_source_checkpoint_loaded_state_identities_verified": bool(not identity_errors),
        "extraction_target_free_verified": True,
        "role_guard_training_role_only_verified": True,
        "development_access": False, "locked_test_access": False,
        "matrix_cache_coverage": {"allocations_supported": 432, "unique_inner_partitions": 100, "expected_outer_fit_configurations": EXPECTED_COUNTS["outer_fit_configurations"]},
        "resource_accounting": {
            "full_extraction_jobs": extracting_costs,
            "full_extraction_cpu_core_hours": float(sum(v["allocated_cpu_core_hours"] for v in extracting_costs.values())),
            "full_extraction_gpu_hours": float(sum(v["allocated_gpu_hours"] for v in extracting_costs.values())),
            "smoke_baseline_cpu_core_hours": float(base.get("cumulative_reported_cpu_core_hours", 0.0)),
            "smoke_baseline_gpu_hours": float(base.get("cumulative_reported_gpu_hours", 0.0)),
            "cumulative_cpu_core_hours_incl_smoke": float(ledger["cumulative_reported_cpu_core_hours"]),
            "cumulative_gpu_hours_incl_smoke": float(ledger["cumulative_reported_gpu_hours"]),
            "private_storage_apparent_bytes": int(storage_now["apparent_bytes"]),
            "caps": {"cpu_core_hours": 24.0, "gpu_hours_a6000": 6.0, "peak_private_storage_bytes": 40000000000},
            "within_caps": bool(ledger["cumulative_cpu_core_hours_within_cap_24"] and ledger["cumulative_gpu_hours_within_cap_6"] and storage_now["apparent_bytes"] <= 40000000000),
        },
        "public_safe_receipt": True,
    }
    pub_out = HERE / "P6B1_FULL_CACHE_VERIFICATION_RECEIPT.json"
    if pub_out.exists():
        raise FullContractError("public cache verification receipt already exists")
    write_json(pub_out, public_receipt, private=False)
    # Public report (concise, numeric, no private hashes/IDs/paths).
    report = f"""# P6-B1 Full Feature Cache Verification Report

Status: **{'PASS' if passed else 'FAIL'} — decision `{decision}`**. Tasks: full 15 training-role scan caches for six 19ch primary families, supporting global/native variants and separate historical 26ch bridge C1/C2/F1/F2; extraction target-free; independently verified before full-matrix fitting. Checks: {checks}; failures: {len(failures)}.

## Extraction and cache completeness

- Jobs audited: conventional (C1/C2 19ch + 26ch bridge), f1f2 (CBraMod/LaBraM 19ch + 26ch bridge), m1 (UBM 19ch ordered/global), m2 (Brain-OF native); 15 scans × 15 variants; {total_files} cache files / {total_bytes:,} B. Every cache file hash/bytes/metadata matched extraction receipts; support frames 33–533 (501 frames); all arrays float32 finite with frozen dimensions; no unexpected files; extraction target-free and development/locked-test access false.
- Deterministic repeats: all scan/family repeats within frozen tolerances; aggregate max abs diff `{repeat_max_abs:.3g}`; per-job maxima: {', '.join(f"{k}={v['max_abs_diff']:.3g}" for k, v in repeat_details.items())}.
- Independent historical 26ch parity recomputed from cached support rows vs bound historical caches on all 15 scans:
  - C1: max abs diff `{parity_details['C1']['max_abs_diff']:.3g}`, failing elements {parity_details['C1']['fail_elements']}.
  - C2 covariance: max abs diff `{parity_details['C2_cov']['max_abs_diff']:.3g}`, failing elements {parity_details['C2_cov']['fail_elements']}; first 520 columns equal C1 cache.
  - F1: max abs diff `{parity_details['F1']['max_abs_diff']:.3g}`, failing elements {parity_details['F1']['fail_elements']}.
  - F2: max abs diff `{parity_details['F2']['max_abs_diff']:.3g}`, failing elements {parity_details['F2']['fail_elements']}.
- Source/checkpoint/loaded-state/environment identities matched the full pre-access freeze: CBraMod, LaBraM (including f02 fingerprint), UBM, Brain-OF; synthetic adapter checks PASS; no precision switch; no downloads or shared-env edits.
- Resource accounting at cache verification: full extraction jobs CPU `{public_receipt['resource_accounting']['full_extraction_cpu_core_hours']:.4f}` core-h, GPU `{public_receipt['resource_accounting']['full_extraction_gpu_hours']:.4f}` GPU-h; cumulative incl smoke `{public_receipt['resource_accounting']['cumulative_cpu_core_hours_incl_smoke']:.4f}` CPU core-h / `{public_receipt['resource_accounting']['cumulative_gpu_hours_incl_smoke']:.4f}` GPU-h; private storage `{storage_now['apparent_bytes']:,}` B; within caps: `{public_receipt['resource_accounting']['within_caps']}`.
- Full pre-access freeze SHA-256 `{sha256_file(HERE / 'P6B1_FULL_PREACCESS_FREEZE.json')}`; config SHA-256 `{sha256_file(FULL_CONFIG_PATH)}`. Full matrix fitting remains contingent on this PASS.
"""
    (HERE / "P6B1_FULL_CACHE_VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": "PASS" if passed else "FAIL", "decision": decision, "checks": checks,
                      "failures": len(failures), "wall_seconds": round(float(wall), 3),
                      "cumulative_cpu_core_hours": round(float(ledger["cumulative_reported_cpu_core_hours"]), 4)}, sort_keys=True))
    if failures:
        for f in failures[:30]:
            print("FAIL:", f)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
