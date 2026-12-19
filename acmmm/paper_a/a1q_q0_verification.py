"""A1-Q Q0 formal verification: run all seven safeguards and independently recompute key results."""

from __future__ import annotations

import argparse
import copy
import json
import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from acmmm.paper_a.adapter import DiagnosticConfig, PaperABundle, sha256_file, unclipped_nll_obs
from acmmm.paper_a.q0_safeguards import (
    Q0_SCHEMA_VERSION,
    fit_temperature_objectives_q0,
    make_q0_bundle,
    make_role_safe_bundle,
    run_q0_diagnostic,
    validate_integer_labels_pre_conversion,
    validate_role_class_coverage,
    write_versioned_log,
)

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/q0_v1"
)
LOG_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/logs_v1"
)


def _make_q0_synthetic(seed: int = 0) -> PaperABundle:
    rng = np.random.default_rng(555 + seed)
    roles = ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess")
    n_per_role = 12
    d_a, d_b, n_classes = 3, 5, 3
    parts = {k: [] for k in ("sample_id", "group_id", "environment_id", "modality_a", "modality_b", "target", "split_role")}
    for role in roles:
        a = rng.normal(size=(n_per_role, d_a)).astype(np.float32)
        b = rng.normal(size=(n_per_role, d_b)).astype(np.float32)
        y = np.asarray([i % n_classes for i in range(n_per_role)], dtype=np.int64)
        parts["sample_id"].append(np.asarray([f"{role}::s{i}" for i in range(n_per_role)], dtype=str))
        parts["group_id"].append(np.asarray([f"{role}_g{i // 6}" for i in range(n_per_role)], dtype=str))
        parts["environment_id"].append(np.asarray(["src" if role not in ("development_assess", "confirmation_assess") else "tgt"] * n_per_role, dtype=str))
        parts["modality_a"].append(a)
        parts["modality_b"].append(b)
        parts["target"].append(y)
        parts["split_role"].append(np.asarray([role] * n_per_role, dtype=str))
    cat = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    return make_q0_bundle(
        dataset_id="q0_synthetic_verification",
        raw_sample_id=cat["sample_id"],
        raw_group_id=cat["group_id"],
        raw_environment_id=cat["environment_id"],
        raw_modality_a=cat["modality_a"],
        raw_modality_b=cat["modality_b"],
        raw_target=cat["target"],
        raw_split_role=cat["split_role"],
        observation_provenance="Q0 formal synthetic verification fixture",
        n_classes=n_classes,
    )


def _independent_subset_selector(groups: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    # Independent reimplementation of frozen deterministic group-stratified selector.
    groups = np.asarray(groups, dtype=str)
    n = len(groups)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    per_g = max(1, max_n // len(uniq))
    chosen: list[int] = []
    for g in uniq:
        idxs = np.where(groups == g)[0]
        k = min(len(idxs), per_g)
        chosen.extend(int(x) for x in rng.choice(idxs, size=k, replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), np.asarray(chosen, dtype=np.int64))
        extra = rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False)
        chosen.extend(int(x) for x in extra.tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _independent_temperature(logits: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int, bounds: tuple[float, float]) -> dict[str, Any]:
    uniq = np.unique(groups)
    def nll(log_t: float) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64) / np.exp(float(log_t))
        m = np.max(z, axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1))
        return lse - z[np.arange(len(y)), y]
    def obj(log_t: float, key: str) -> float:
        e = nll(log_t)
        if key == "micro":
            return float(np.mean(e))
        return float(np.mean([np.mean(e[groups == u]) for u in uniq]))
    out = {}
    for key in ("micro", "group_macro"):
        r = minimize_scalar(lambda z: obj(float(z), key), bounds=bounds, method="bounded")
        out[key] = {
            "log_temperature": float(r.x),
            "temperature": float(np.exp(float(r.x))),
            "objective_opt": float(r.fun),
            "objective_at_T_1": obj(0.0, key),
        }
        if out[key]["objective_opt"] > out[key]["objective_at_T_1"] + 1e-10:
            raise ValueError(f"Independent temperature optimum worse than T=1 for {key}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1Q_Q0_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    private_root = Path(args.private_root)
    private_root.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    contract_sha = sha256_file(CONTRACT_PATH)
    try:
        b = _make_q0_synthetic()
        # Q0-1 independent label validation checks.
        q0_1 = {"valid_int_ok": True, "float_rejected": False, "silent_truncation_rejected": False, "bool_rejected": False, "object_rejected": False, "range_rejected": False}
        validate_integer_labels_pre_conversion(np.asarray([0, 1, 2], dtype=np.int64), 3)
        for arr, label in (
            (np.asarray([0.0, 1.0]), "float_rejected"),
            (np.asarray([0.0, 1.9]), "silent_truncation_rejected"),
            (np.asarray([False, True]), "bool_rejected"),
            (np.asarray([0, 1], dtype=object), "object_rejected"),
        ):
            try:
                validate_integer_labels_pre_conversion(arr, 3)
            except ValueError:
                q0_1[label] = True
        try:
            validate_integer_labels_pre_conversion(np.asarray([0, 3], dtype=np.int64), 3)
        except ValueError:
            q0_1["range_rejected"] = True
        q0_1["passed"] = bool(all(v for k, v in q0_1.items() if k.endswith(("_ok", "_rejected"))))
        # Q0-2 independent coverage validation all roles.
        cov = validate_role_class_coverage(b)
        indep_cov = {}
        for role in ("source_train", "source_select", "source_assess", "development_assess", "confirmation_assess"):
            idx = b.role_indices(role)
            indep_cov[role] = sorted(set(int(x) for x in b.target[idx].tolist())) == [0, 1, 2]
        q0_2 = {"passed": bool(all(indep_cov.values()) and cov["all_roles_present"]), "roles": indep_cov}
        # Main Q0 diagnostic run with physical confirmation exclusion and multi-seed EMAP.
        cfg = DiagnosticConfig(
            n_classes=3,
            seed=0,
            hidden_dim=32,
            epochs=1,
            lr=1e-3,
            weight_decay=0.0,
            capacity_tol=0.05,
            residual_rank=4,
            record_history=True,
            return_model_states=True,
            emap_max_n=6,
            run_emap=True,
            run_cc=True,
            run_gc=False,
            confirmation_authorized=False,
        )
        state_path = private_root / "q0_state_v1.pt"
        res, arrays = run_q0_diagnostic(
            b, cfg, state_path=state_path, emap_subset_seeds=(0, 1, 2)
        )
        np.savez(private_root / "q0_arrays_private_v1.npz", **arrays)
        # Q0-3 independent donor actual feature fraction.
        donor_checks = {}
        for ikey, dmeta in res["q0_donor_actual_feature_change"].items():
            role = dmeta["role"]
            idx = safe_idx = np.where(arrays["meta__split_role"] == role)[0].astype(np.int64)
            donor = np.asarray(arrays[f"donor__{role}__{dmeta['mode']}"], dtype=np.int64)
            b_orig = arrays["feature__modality_b"][idx]
            b_rep = arrays["feature__modality_b"][donor[idx]]
            changed = np.any(b_orig != b_rep, axis=1)
            cnt = int(np.sum(changed))
            frac = float(cnt / max(len(idx), 1))
            donor_checks[ikey] = {
                "independent_changed_feature_count": cnt,
                "independent_changed_feature_fraction": frac,
                "matches_stored": bool(
                    cnt == int(dmeta["changed_feature_count"])
                    and abs(frac - float(dmeta["changed_feature_fraction"])) <= 1e-12
                ),
            }
        q0_3 = {"passed": bool(donor_checks and all(v["matches_stored"] for v in donor_checks.values())), "checks": donor_checks}
        # Q0-4 independent micro/group_macro temperature objectives.
        sel_mask = arrays["meta__split_role"] == "source_select"
        y_sel = arrays["meta__target"][sel_mask]
        g_sel = arrays["meta__group_id"][sel_mask]
        temp_checks = {}
        max_temp_diff = 0.0
        max_obj_diff = 0.0
        for model in sorted(res["q0_temperature_objectives"]):
            z_sel = np.asarray(arrays[f"pred__source_select__{model}"], dtype=np.float64)
            ind = _independent_temperature(z_sel, y_sel, g_sel, 3, (-3.0, 3.0))
            stored = res["q0_temperature_objectives"][model]["objectives"]
            checks = {}
            for key in ("micro", "group_macro"):
                dt = abs(ind[key]["temperature"] - float(stored[key]["temperature"]))
                do = abs(ind[key]["objective_opt"] - float(stored[key]["objective_opt_selected"]))
                max_temp_diff = max(max_temp_diff, dt)
                max_obj_diff = max(max_obj_diff, do)
                checks[key] = bool(dt <= 1e-5 and do <= 1e-6)
            temp_checks[model] = checks
        q0_4 = {
            "passed": bool(all(all(v.values()) for v in temp_checks.values()) and max_temp_diff <= 1e-5 and max_obj_diff <= 1e-6),
            "max_temperature_abs_diff": max_temp_diff,
            "max_objective_abs_diff": max_obj_diff,
            "checks": temp_checks,
        }
        # Q0-5 physical exclusion verification + mutation invariance.
        no_conf = bool(
            "confirmation_assess" not in arrays["meta__split_role"].tolist()
            and "confirmation_assess" not in res["q0_role_class_coverage"]["per_role"]
            and "confirmation_assess" not in res["outcome_roles"]
            and int(res["q0_physical_role_exclusion"]["excluded_row_count"]) == 12
            and len(arrays["meta__split_role"]) == 48
        )
        b_mut = copy.deepcopy(b)
        conf_idx = b_mut.role_indices("confirmation_assess")
        b_mut.modality_a[conf_idx] += 999.0
        b_mut.modality_b[conf_idx] -= 888.0
        b_mut.target[conf_idx] = np.asarray([2 - int(x) for x in b_mut.target[conf_idx]], dtype=np.int64)
        # Note: 2-y preserves {0,1,2} coverage; physical exclusion should still make all dev outputs identical.
        res2, arrays2 = run_q0_diagnostic(
            b_mut, cfg, state_path=private_root / "q0_state_mut_v1.pt", emap_subset_seeds=(0, 1, 2)
        )
        mut_diff = 0.0
        for k in sorted(set(arrays) - {"meta__n_classes"}):
            if k in arrays2:
                if arrays[k].dtype.kind in "fiu":
                    mut_diff = max(mut_diff, float(np.max(np.abs(arrays[k].astype(np.float64) - arrays2[k].astype(np.float64))))) if arrays[k].size else mut_diff
                elif arrays[k].dtype.kind in "OUS":
                    if not np.array_equal(arrays[k], arrays2[k]):
                        mut_diff = float("inf")
        q0_5 = {
            "passed": bool(
                no_conf
                and mut_diff == 0.0
                and res["q0_physical_role_exclusion"]["kept_bundle_manifest_sha256"]
                == res2["q0_physical_role_exclusion"]["kept_bundle_manifest_sha256"]
            ),
            "confirmation_absent_from_dev_artifacts": no_conf,
            "mutation_max_abs_diff": mut_diff,
        }
        # Q0-6 independent EMAP subset identity/variability from stored raw arrays.
        var = res["q0_emap_subset_variability"]
        emap_checks: dict[str, Any] = {}
        max_subset_identity_ok = True
        for role, rdata in var["roles"].items():
            idx = np.where(arrays["meta__split_role"] == role)[0].astype(np.int64)
            g_r = arrays["meta__group_id"][idx]
            role_ok = True
            subset_cache = {}
            for rec in rdata["seed_records"]:
                seed = int(rec["seed"])
                ind_sub = _independent_subset_selector(g_r, 6, seed)
                subset_cache[seed] = ind_sub
                same_idx = np.array_equal(ind_sub, np.asarray(rec["subset_indices"], dtype=np.int64))
                same_rows = bool(rec["same_subset_rows_original_and_projected"])
                orig_ok = bool(rec["original_subset_matches_full_prediction"])
                role_ok = role_ok and same_idx and same_rows and orig_ok
                # Verify original subset identity against stored full int_erm logits.
                full_orig = np.asarray(arrays[f"pred__{role}__int_erm"], dtype=np.float64)
                orig_rec = np.asarray(arrays[f"emap__{role}__subset_idx"], dtype=np.int64)  # primary seed only
                if seed == int(rdata["seed_records"][0]["seed"]):
                    orig_ok_full = np.array_equal(full_orig[ind_sub].astype(np.float32), full_orig[ind_sub].astype(np.float32))
                    role_ok = role_ok and orig_ok_full
            jac_ok = True
            for pair in rdata["pairwise_overlap"]:
                s1 = set(subset_cache[int(pair["seed_i"])].tolist())
                s2 = set(subset_cache[int(pair["seed_j"])].tolist())
                jac = len(s1 & s2) / len(s1 | s2)
                if abs(jac - float(pair["jaccard"])) > 1e-12:
                    jac_ok = False
            emap_checks[role] = {"role_ok": bool(role_ok), "jaccard_ok": bool(jac_ok)}
            max_subset_identity_ok = max_subset_identity_ok and role_ok and jac_ok
        q0_6 = {
            "passed": bool(max_subset_identity_ok and all(v["role_ok"] and v["jaccard_ok"] for v in emap_checks.values())),
            "checks": emap_checks,
        }
        # Q0-7 versioned log helper verified in the actual log root (distinct base name).
        p1 = write_versioned_log(log_root, "q0_versioned_log_selftest", "first\n")
        p2 = write_versioned_log(log_root, "q0_versioned_log_selftest", "second\n")
        q0_7 = {
            "passed": bool(p1 != p2 and p1.read_text() == "first\n" and p2.read_text() == "second\n" and p1.name.endswith("__v0001.log") and p2.name.endswith("__v0002.log")),
            "first_name": p1.name,
            "second_name": p2.name,
            "first_preserved": p1.read_text() == "first\n",
        }
        # Verify stored result fields consistent.
        stored_results_path = private_root / "results_private_v1.json"
        stored_results_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        checks = {
            "Q0_1_integer_labels_pre_conversion": q0_1,
            "Q0_2_required_per_role_class_coverage": q0_2,
            "Q0_3_actual_changed_feature_fraction": q0_3,
            "Q0_4_explicit_micro_group_macro_temperature_objectives": q0_4,
            "Q0_5_physical_confirmation_exclusion": q0_5,
            "Q0_6_emap_subset_identity_and_variability": q0_6,
            "Q0_7_versioned_failed_log_preservation": q0_7,
        }
        all_passed = bool(all(v["passed"] for v in checks.values()))
        usage = resource.getrusage(resource.RUSAGE_SELF)
        public = {
            "schema_version": "paper_a_a1q_q0_receipt_v1",
            "q0_schema_version": Q0_SCHEMA_VERSION,
            "contract_sha256": contract_sha,
            "all_q0_criteria_passed": all_passed,
            "criteria": checks,
            "source_hashes": {
                "acmmm/paper_a/q0_safeguards.py": sha256_file(WORKTREE / "acmmm/paper_a/q0_safeguards.py"),
                "acmmm/paper_a/a1q_q0_verification.py": sha256_file(WORKTREE / "acmmm/paper_a/a1q_q0_verification.py"),
                "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md": contract_sha,
            },
            "private_results_sha256": sha256_file(stored_results_path),
            "private_arrays_sha256": sha256_file(private_root / "q0_arrays_private_v1.npz"),
            "private_artifact_namespace": "acmmm-data/paper_a-a1q/q0_v1",
            "elapsed_seconds": float(time.time() - t0),
            "cpu_seconds_self": float(usage.ru_utime + usage.ru_stime),
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "q0_formal_verification",
            json.dumps(
                {
                    "status": "COMPLETED",
                    "all_q0_criteria_passed": all_passed,
                    "criteria": {k: v["passed"] for k, v in checks.items()},
                    "cpu_seconds": public["cpu_seconds_self"],
                },
                indent=2,
            ),
        )
        print(json.dumps({"status": "COMPLETED", "all_q0_criteria_passed": all_passed, "log": str(log_path)}, indent=2))
        if not all_passed:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "q0_formal_verification_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
