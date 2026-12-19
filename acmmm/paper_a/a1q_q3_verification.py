"""A1-Q Q3 formal adapter verification on synthetic stand-ins + independent A1-P replay."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from acmmm.paper_a.adapter import DiagnosticConfig, sha256_file
from acmmm.paper_a.benchmark_adapters import CremaDIronyAdapter, HatefulMemesAdapter
from acmmm.paper_a.q0_safeguards import run_q0_diagnostic, write_versioned_log
from acmmm.paper_a.q3_synthetic_standins import make_crema_standin, make_hm_standin

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
A1P_CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1P_DIAGNOSTIC_CONTRACT.md"
OFFICIAL_EMAP_SHA256 = "7596430f0e66883bde53310c8c85ca15809abfdaa5e2f99db638248ebc82014e"
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/q3_v1"
)
LOG_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/logs_v1"
)


def npz_manifest_sha256(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(str(a.dtype).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _write_a1p_compatible_root(
    root: Path,
    key: str,
    result: dict[str, Any],
    arrays: dict[str, np.ndarray],
    state_path: Path,
    seed: int,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    prefixed = {f"{key}__{k}": np.asarray(v) for k, v in arrays.items()}
    npz_path = root / "predictions_private_v1.npz"
    np.savez(npz_path, **prefixed)
    source_files = {
        "acmmm/paper_a/adapter.py": sha256_file(WORKTREE / "acmmm/paper_a/adapter.py"),
        "acmmm/paper_a/q0_safeguards.py": sha256_file(WORKTREE / "acmmm/paper_a/q0_safeguards.py"),
        "acmmm/paper_a/benchmark_adapters.py": sha256_file(WORKTREE / "acmmm/paper_a/benchmark_adapters.py"),
        "acmmm/til/baselines/models_v3p.py": sha256_file(WORKTREE / "acmmm/til/baselines/models_v3p.py"),
        "acmmm/til/baselines/models_v2.py": sha256_file(WORKTREE / "acmmm/til/baselines/models_v2.py"),
        "acmmm/til/baselines/models.py": sha256_file(WORKTREE / "acmmm/til/baselines/models.py"),
        "acmmm/til/diagnostics/interventions.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/interventions.py"),
        "acmmm/til/diagnostics/til1h_hac_runner.py": sha256_file(WORKTREE / "acmmm/til/diagnostics/til1h_hac_runner.py"),
    }
    results_top = {
        "schema_version": "paper_a_a1p_private_results_v1",
        "contract_schema": "paper_a_a1p_diagnostic_v1",
        "contract_sha256": sha256_file(A1P_CONTRACT_PATH),
        "official_emap_sha256": OFFICIAL_EMAP_SHA256,
        "source_files_sha256": source_files,
        "records": {
            key: {
                "case": key,
                "seed": int(seed),
                "fixture_source": "q3_synthetic_adapter_standin",
                "state_file": str(state_path),
                "state_sha256": result["state_sha256"],
                "result": result,
            }
        },
        "npz_manifest_sha256": npz_manifest_sha256(prefixed),
        "q3_adapter_schema": "paper_a_a1q_q3_adapter_v1",
        "q3_contract_sha256": sha256_file(CONTRACT_PATH),
    }
    results_path = root / "results_private_v1.json"
    results_path.write_text(json.dumps(results_top, indent=2), encoding="utf-8")
    return {
        "root": str(root),
        "results_sha256": sha256_file(results_path),
        "npz_sha256": sha256_file(npz_path),
    }


def _negative_checks() -> dict[str, Any]:
    checks: dict[str, bool] = {}

    def expect_raises(name: str, fn: Any, regex: str) -> None:
        try:
            fn()
        except ValueError as exc:
            checks[name] = bool(regex in str(exc))
            return
        checks[name] = False

    cm, cf = make_crema_standin(0)
    ca = CremaDIronyAdapter()
    # Duplicate sample_id.
    mm = copy.deepcopy(cm)
    mm["records"][1]["sample_id"] = mm["records"][0]["sample_id"]
    expect_raises("crema_duplicate_sample_id", lambda: ca.convert(mm, cf), "Duplicate CREMA sample_id")
    # Cross-role speaker leakage.
    mm = copy.deepcopy(cm)
    mm["records"][0]["video_speaker_id"] = mm["records"][-1]["video_speaker_id"]
    expect_raises("crema_group_leakage", lambda: ca.convert(mm, cf), "Role/group leakage")
    # Cross-role donor clip.
    mm = copy.deepcopy(cm)
    ironic = next(r for r in mm["records"] if r["label"] == 6)
    ironic["audio_source_clip_id"] = mm["records"][-1]["video_clip_id"]
    ironic["donor_clip"] = ironic["audio_source_clip_id"]
    expect_raises("crema_donor_cross_role", lambda: ca.convert(mm, cf), "audio donor clip")
    # Row identity drift.
    ff = copy.deepcopy(cf)
    ff["sample_id"][0], ff["sample_id"][1] = ff["sample_id"][1], ff["sample_id"][0]
    expect_raises("crema_row_identity_drift", lambda: ca.convert(cm, ff), "row identity mismatch")
    # Nonfinite/missing feature.
    ff = copy.deepcopy(cf)
    ff["modality_a"][0, 0] = np.nan
    expect_raises("crema_nonfinite_feature", lambda: ca.convert(cm, ff), "Non-finite")
    ff = copy.deepcopy(cf)
    ff.pop("modality_b")
    expect_raises("crema_missing_modality", lambda: ca.convert(cm, ff), "features must contain")
    # Missing class coverage.
    mm = copy.deepcopy(cm)
    for r in mm["records"]:
        if r["role"] == "development_assess" and r["label"] == 6:
            r["label"] = 0
            r["original_emotion"] = 0
            r["audio_source_clip_id"] = r["video_clip_id"]
            r["donor_clip"] = r["video_clip_id"]
            r["is_ironic"] = False
            r["audio_speaker_id"] = r["video_speaker_id"]
    expect_raises("crema_missing_class", lambda: ca.convert(mm, cf), "Missing required classes")

    hm, hf = make_hm_standin(0, n_per_role=8)
    ha = HatefulMemesAdapter()
    mm = copy.deepcopy(hm)
    mm["records"][1]["id"] = mm["records"][0]["id"]
    expect_raises("hm_duplicate_id", lambda: ha.convert(mm, hf), "Duplicate HM id")
    mm = copy.deepcopy(hm)
    mm["records"][0]["image_subdir"] = "img"
    expect_raises("hm_img_ocr_leak_rejected", lambda: ha.convert(mm, hf), "img_clean")
    mm = copy.deepcopy(hm)
    mm["records"][0]["group_id"] = mm["records"][-1]["group_id"]
    expect_raises("hm_group_leakage", lambda: ha.convert(mm, hf), "Role/group leakage")
    mm = copy.deepcopy(hm)
    mm["records"][0]["split"] = "test_unseen"
    expect_raises("hm_test_unseen_unlabelled_rejected", lambda: ha.convert(mm, hf), "test_unseen")
    ff = copy.deepcopy(hf)
    ff["sample_id"][0], ff["sample_id"][1] = ff["sample_id"][1], ff["sample_id"][0]
    expect_raises("hm_row_identity_drift", lambda: ha.convert(hm, ff), "row identity mismatch")
    ff = copy.deepcopy(hf)
    ff["modality_b"][0, 0] = np.inf
    expect_raises("hm_nonfinite_feature", lambda: ha.convert(hm, ff), "Non-finite")
    mm = copy.deepcopy(hm)
    for r in mm["records"]:
        if r["role"] == "confirmation_assess" and r["label"] == 1:
            r["label"] = 0
    expect_raises("hm_missing_class", lambda: ha.convert(mm, hf), "Missing required classes")
    return {"passed": bool(all(checks.values())), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1Q_Q3_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    private_root = Path(args.private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    contract_sha = sha256_file(CONTRACT_PATH)
    try:
        negative = _negative_checks()
        # Positive conversions + deterministic checks.
        cm, cf = make_crema_standin(0)
        hm, hf = make_hm_standin(0, n_per_role=8)
        ca, ha = CremaDIronyAdapter(), HatefulMemesAdapter()
        cb1, cmeta1 = ca.convert(cm, cf)
        cb2, cmeta2 = ca.convert(copy.deepcopy(cm), copy.deepcopy(cf))
        hb1, hmeta1 = ha.convert(hm, hf)
        hb2, hmeta2 = ha.convert(copy.deepcopy(hm), copy.deepcopy(hf))
        adapter_checks = {
            "crema_deterministic_hashes": bool(
                cmeta1["manifest_sha256"] == cmeta2["manifest_sha256"]
                and cmeta1["feature_sha256"] == cmeta2["feature_sha256"]
            ),
            "crema_group_families_disjoint": bool(
                all(v["pairwise_disjoint"] for v in cmeta1["role_family_summary"].values())
            ),
            "crema_donor_role_closed": bool(cmeta1["all_donor_role_closed"]),
            "crema_contradiction_map_verified": bool(cmeta1["contradiction_map_verified"]),
            "crema_all_roles_class_complete": bool(all(v["all_classes_present"] for v in cmeta1["coverage"]["per_role"].values())),
            "hm_deterministic_hashes": bool(
                hmeta1["manifest_sha256"] == hmeta2["manifest_sha256"]
                and hmeta1["feature_sha256"] == hmeta2["feature_sha256"]
            ),
            "hm_group_families_disjoint": bool(
                all(v["pairwise_disjoint"] for v in hmeta1["role_family_summary"].values())
            ),
            "hm_img_clean_frozen": bool(hmeta1["image_subdir"] == "img_clean"),
            "hm_all_roles_class_complete": bool(all(v["all_classes_present"] for v in hmeta1["coverage"]["per_role"].values())),
        }
        # Physical confirmation exclusion via development adapter view + Q0 diagnostics.
        cdev, cdmeta = ca.to_development_bundle(cb1)
        hdev, hdmeta = ha.to_development_bundle(hb1)
        exclusion_checks = {
            "crema_confirmation_absent_from_dev": bool(
                not np.any(cdev.split_role == "confirmation_assess")
                and cdmeta["excluded_row_count"] == 14
                and cdmeta["confirmation_physically_excluded"]
            ),
            "hm_confirmation_absent_from_dev": bool(
                not np.any(hdev.split_role == "confirmation_assess")
                and hdmeta["excluded_row_count"] == 8
                and hdmeta["confirmation_physically_excluded"]
            ),
        }
        # Tiny Q0 physical-exclusion diagnostics per adapter, then independent A1P replay.
        cfg = DiagnosticConfig(
            n_classes=2,
            seed=0,
            hidden_dim=32,
            epochs=2,
            lr=1e-3,
            weight_decay=0.0,
            capacity_tol=0.05,
            residual_rank=4,
            record_history=True,
            return_model_states=True,
            emap_max_n=32,
            run_emap=True,
            run_cc=True,
            run_gc=False,
            confirmation_authorized=False,
        )
        c_cfg = DiagnosticConfig(
            n_classes=7,
            seed=0,
            hidden_dim=32,
            epochs=2,
            lr=1e-3,
            weight_decay=0.0,
            capacity_tol=0.05,
            residual_rank=4,
            record_history=True,
            return_model_states=True,
            emap_max_n=32,
            run_emap=True,
            run_cc=True,
            run_gc=False,
            confirmation_authorized=False,
        )
        crema_root = private_root / "crema_replay_v1"
        hm_root = private_root / "hm_replay_v1"
        crema_root.mkdir(parents=True, exist_ok=True)
        hm_root.mkdir(parents=True, exist_ok=True)
        cres, carr = run_q0_diagnostic(
            cb1, c_cfg, state_path=crema_root / "crema_state_v1.pt"
        )
        hres, harr = run_q0_diagnostic(
            hb1, cfg, state_path=hm_root / "hm_state_v1.pt"
        )
        adapter_checks["crema_dev_artifact_no_confirmation"] = bool(
            "confirmation_assess" not in cres["outcome_roles"]
            and not np.any(carr["meta__split_role"] == "confirmation_assess")
            and len(carr["meta__split_role"]) == 56
        )
        adapter_checks["hm_dev_artifact_no_confirmation"] = bool(
            "confirmation_assess" not in hres["outcome_roles"]
            and not np.any(harr["meta__split_role"] == "confirmation_assess")
            and len(harr["meta__split_role"]) == 32
        )
        # Mutation of confirmation features/labels in converted bundles leaves development bundles hashes unchanged.
        cb_mut = copy.deepcopy(cb1)
        cidx = cb_mut.role_indices("confirmation_assess")
        cb_mut.modality_a[cidx] += 500.0
        cb_mut.modality_b[cidx] -= 400.0
        cdev_mut, cdm2 = ca.to_development_bundle(cb_mut)
        hb_mut = copy.deepcopy(hb1)
        hidx = hb_mut.role_indices("confirmation_assess")
        hb_mut.modality_a[hidx] += 700.0
        hb_mut.modality_b[hidx] -= 600.0
        hdev_mut, hdm2 = ha.to_development_bundle(hb_mut)
        exclusion_checks["crema_mutation_invariance"] = bool(
            cdmeta["kept_bundle_manifest_sha256"] == cdm2["kept_bundle_manifest_sha256"]
        )
        exclusion_checks["hm_mutation_invariance"] = bool(
            hdmeta["kept_bundle_manifest_sha256"] == hdm2["kept_bundle_manifest_sha256"]
        )
        crema_root_info = _write_a1p_compatible_root(
            crema_root, "crema_d_irony", cres, carr, crema_root / "crema_state_v1.pt", seed=int(c_cfg.seed)
        )
        hm_root_info = _write_a1p_compatible_root(
            hm_root, "hateful_memes", hres, harr, hm_root / "hm_state_v1.pt", seed=int(cfg.seed)
        )
        # Invoke independent A1-P replay CLI as separate processes.
        replay_results: dict[str, Any] = {}
        for name, root in (("crema", crema_root), ("hm", hm_root)):
            receipt_path = root / "A1Q_REPLAY_RECEIPT.json"
            cmd = [
                sys.executable, "-m", "acmmm.paper_a.independent_replay",
                "--private-root", str(root),
                "--public-receipt", str(receipt_path),
            ]
            env = dict(**__import__("os").environ)
            env.update({"PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1"})
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORKTREE), env=env, timeout=180)
            log_path = write_versioned_log(
                log_root,
                f"q3_{name}_independent_replay",
                f"CMD: {cmd}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            )
            replay_results[name] = {
                "returncode": int(proc.returncode),
                "log_path": str(log_path),
                "receipt_path": str(receipt_path) if receipt_path.exists() else None,
            }
            if proc.returncode == 0 and receipt_path.exists():
                rec = json.loads(receipt_path.read_text(encoding="utf-8"))
                replay_results[name].update(
                    {
                        "status": rec.get("status"),
                        "n_value_checks_core": rec.get("n_value_checks_core"),
                        "max_abs_diff_core": rec.get("max_abs_diff_core"),
                        "n_value_checks_provenance": rec.get("n_value_checks_provenance"),
                        "max_abs_diff_provenance": rec.get("max_abs_diff_provenance"),
                        "n_gate_checks": rec.get("n_gate_checks"),
                        "all_gates_passed": rec.get("all_gates_passed"),
                        "receipt_sha256": sha256_file(receipt_path),
                    }
                )
        replay_ok = bool(
            all(
                replay_results[k].get("returncode") == 0
                and replay_results[k].get("status") == "VERIFIED"
                and replay_results[k].get("all_gates_passed") is True
                for k in ("crema", "hm")
            )
        )
        all_passed = bool(
            negative["passed"]
            and all(adapter_checks.values())
            and all(exclusion_checks.values())
            and replay_ok
        )
        usage = resource.getrusage(resource.RUSAGE_SELF)
        public = {
            "schema_version": "paper_a_a1q_q3_receipt_v1",
            "contract_sha256": contract_sha,
            "all_q3_criteria_passed": all_passed,
            "negative_checks": negative,
            "adapter_checks": adapter_checks,
            "confirmation_exclusion_checks": exclusion_checks,
            "crema_adapter_summary": {
                "n_rows": cmeta1["n_rows"],
                "n_classes": cmeta1["n_classes"],
                "n_ironic": cmeta1["n_ironic"],
                "n_donors": cmeta1["n_donors"],
                "manifest_sha256": cmeta1["manifest_sha256"],
                "feature_sha256": cmeta1["feature_sha256"],
                "coverage": {
                    r: {"n_rows": v["n_rows"], "n_groups": v["n_groups"], "n_classes_present": v["n_classes_present"]}
                    for r, v in cmeta1["coverage"]["per_role"].items()
                },
                "role_family_summary": cmeta1["role_family_summary"],
            },
            "hm_adapter_summary": {
                "n_rows": hmeta1["n_rows"],
                "n_classes": hmeta1["n_classes"],
                "manifest_sha256": hmeta1["manifest_sha256"],
                "feature_sha256": hmeta1["feature_sha256"],
                "coverage": {
                    r: {"n_rows": v["n_rows"], "n_groups": v["n_groups"], "n_classes_present": v["n_classes_present"]}
                    for r, v in hmeta1["coverage"]["per_role"].items()
                },
                "role_family_summary": hmeta1["role_family_summary"],
            },
            "replay_results": replay_results,
            "private_roots": {"crema": crema_root_info, "hm": hm_root_info},
            "private_artifact_namespace": "acmmm-data/paper_a-a1q/q3_v1",
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": float(usage.ru_utime + usage.ru_stime),
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "q3_formal_verification",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "all_q3_criteria_passed": all_passed,
                    "negative_passed": negative["passed"],
                    "adapter_checks": adapter_checks,
                    "exclusion_checks": exclusion_checks,
                    "replay": {k: v.get("status") for k, v in replay_results.items()},
                    "cpu_seconds": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_q3_criteria_passed": all_passed, "log": str(log_path)}, indent=2))
        if not all_passed:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "q3_formal_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
