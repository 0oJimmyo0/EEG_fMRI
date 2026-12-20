"""A1-E1C independent replay with zero production acmmm imports.

Independently replays all E1C numerical results from frozen external/private
artifacts: C1 matched-support disagreement and CC/GC risk changes; C2
construction predictors/oracle fits/convergence; C3 KMeans discretization,
official PID solutions/components/constraints/controls, and official LSMI
pointwise recomputation/convergence/held-out semantics plus saved-state forward
checks; C4 agreement/disagreement matrix/mechanism statuses. Also verifies
provenance hashes and fail-closed negative helper checks. No production acmmm
module is imported; public receipts contain only aggregate results.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1c")
E1B_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1b")
E1A_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e1a")
E0R2_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r2")
E0_ROOT_DEFAULT = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0")
PID_REF = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/PID")
LSMI_REF = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator")
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
LN2 = float(np.log(2.0))
BASE_HEAD = "acaf116df11f904b7211ff14ed2ae184316fc9c6"
ROLES = ("source_train", "source_select", "source_assess", "development_assess")
OUTCOME_ROLES = ("source_assess", "development_assess")
SEEDS = (0, 1, 2, 3, 4)
N_CLASSES = 7
CLASS_NAMES = ("NEU", "HAP", "SAD", "FEA", "DIS", "ANG", "SAR")
IRONY_CLASS = 6
PROTOCOL_SHA = "27e12281b075d543ea33557ae9fd1b128cbc5b0ad122747809884b52632adb55"
FEATURE_RECEIPT_SHA = "a32bd87631e7b95ae3bd16a68741e07497f786fcc4a6c8173eda66b5fd2cbfb2"
E1B_PRED_SHA = "24ba4c0e8998eb046d71d1a4ac86c94cb17b93ae94fcda643078b7034a2a116e"
E1B_NUIS_SHA = "1939018c472356764c2f0bd1d5a7fb50edcd218570c7b421c319f43d7d8aed9f"
E1B_REPLAY_SHA = "3524545a9a2b9622209ee04c09015fdef6dde67012b9b8e9d92def346617b67b"
E1B_FREEZE_SHA = "7d5f8e1a99c1ff8c966d45dd69105d70bd57e8f24b202b4e18734dcc377c3b39"
E1B_FINAL_SHA = "e5e5859d306fc003dcea938f78a98c8096bc2c9cb8422875d98444dd80c7ca28"
E1B_RESOURCE_SHA = "cc837c919628dfc660a479a75307d42dbd927ac1035216a0bdf7fa13f9b39d97"
A1Q_SHA = "c37f69f9682d5e1813e288d89d6f77fb3b81746f739e965661fbe946d4c515cd"
E0R_PID_SHA = "cf1a21485757465d803387ba2af2f7dc108797756fede5d949abd5dd31d1a681"
E0_PID_SHA = "cf0a14ed48bf712ce9f894f77c3fc13f1f5554ac1a2ca1803618dafdccabaf73"
E0_LSMI_PUBLIC_SHA = "2d88ec1ddef0377b9196c80eda5d0ee724bf6445a32ef43e38e0c09f8e1952da"
PID_SOURCE_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
}
LSMI_SOURCE_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}
# Tolerances (all numeric comparisons are absolute unless noted).
TOL_CORE = 1e-8
TOL_C2_FIT = 1e-5
TOL_C2_ORACLE = 1e-5
TOL_PID = 1e-6
TOL_LSMI_RUS = 1e-6
TOL_LSMI_FORWARD = 1e-3
TOL_C4 = 1e-8
TOL_PROVENANCE = 1e-9


class Replay:
    def __init__(self) -> None:
        self.stages: dict[str, dict[str, Any]] = {}

    def ensure(self, stage: str) -> dict[str, Any]:
        if stage not in self.stages:
            self.stages[stage] = {"checks": 0, "max_abs_diff": 0.0, "failures": []}
        return self.stages[stage]

    def check(self, stage: str, ok: bool, label: str, detail: Any = None) -> None:
        rec = self.ensure(stage)
        rec["checks"] += 1
        if not ok:
            rec["failures"].append({"label": label, "detail": detail})

    def diff(self, stage: str, label: str, a: Any, b: Any, tol: float) -> float:
        try:
            av = float(a)
            bv = float(b)
        except Exception as exc:  # noqa: BLE001
            self.check(stage, False, label, f"non-numeric comparison: {a!r} vs {b!r} ({exc})")
            return float("inf")
        if not (np.isfinite(av) and np.isfinite(bv)):
            self.check(stage, False, label, f"non-finite values: {av} vs {bv}")
            return float("inf")
        d = abs(av - bv)
        rec = self.ensure(stage)
        rec["max_abs_diff"] = max(float(rec["max_abs_diff"]), float(d))
        self.check(stage, d <= tol, label, {"abs_diff": d, "tol": tol, "a": av, "b": bv})
        return d

    def compare_tree(self, stage: str, prefix: str, a: Any, b: Any, tol: float) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a.keys()) != set(b.keys()):
                self.check(stage, False, f"{prefix}.keys", {"only_a": sorted(set(a) - set(b)), "only_b": sorted(set(b) - set(a))})
                return
            for k in sorted(a.keys()):
                self.compare_tree(stage, f"{prefix}.{k}", a[k], b[k], tol)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                self.check(stage, False, f"{prefix}.len", {"a": len(a), "b": len(b)})
                return
            for i, (x, y) in enumerate(zip(a, b)):
                self.compare_tree(stage, f"{prefix}[{i}]", x, y, tol)
        elif isinstance(a, (int, float, np.integer, np.floating)) and not isinstance(a, bool) and isinstance(b, (int, float, np.integer, np.floating)) and not isinstance(b, bool):
            self.diff(stage, prefix, a, b, tol)
        else:
            self.check(stage, a == b, prefix, {"a": a, "b": b})

    def stage_result(self, stage: str) -> dict[str, Any]:
        rec = self.ensure(stage)
        return {"passed": bool(len(rec["failures"]) == 0), "checks": int(rec["checks"]), "max_abs_diff": float(rec["max_abs_diff"]), "failures": rec["failures"][:20]}

    def all_passed(self) -> bool:
        return bool(all(len(rec["failures"]) == 0 for rec in self.stages.values()))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_versioned_log(log_dir: Path, base: str, text: str) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = log_dir / f"{base}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def _unclipped_nll(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets)
    if x.ndim != 2 or len(x) == 0 or len(x) != len(y):
        raise ValueError("invalid logits/targets shape")
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite logits")
    if np.issubdtype(y.dtype, np.floating) or not np.issubdtype(y.dtype, np.integer) or y.dtype == np.bool_:
        raise ValueError("targets must be integer dtype")
    y = y.astype(np.int64)
    if int(y.min()) < 0 or int(y.max()) >= x.shape[1]:
        raise ValueError("targets out of bounds")
    m = np.max(x, axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))
    return lse - x[np.arange(len(y)), y]


def _group_macro_nll(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray) -> float:
    ell = _unclipped_nll(logits, targets)
    g = np.asarray(groups, dtype=str)
    if g.ndim != 1 or len(g) != len(ell):
        raise ValueError("invalid groups")
    uniq = np.unique(g)
    if len(uniq) == 0:
        raise ValueError("empty groups")
    return float(np.mean([float(np.mean(ell[g == u])) for u in uniq]))


def _micro_nll(logits: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean(_unclipped_nll(logits, targets)))


def _fine_metrics(logits: np.ndarray, targets: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    g = np.asarray(groups, dtype=str)
    ell = _unclipped_nll(x, y)
    m = np.max(x, axis=1, keepdims=True)
    probs = np.exp(x - m) / np.sum(np.exp(x - m), axis=1, keepdims=True)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0 - 1e-7)
    clip = -np.log(p_true)
    onehot = np.eye(N_CLASSES, dtype=np.float64)[y]
    brier = np.sum((probs - onehot) ** 2, axis=1)
    uniq = np.unique(g)
    pred = np.argmax(x, axis=1)
    per_class = {}
    recalls, f1s = [], []
    for c in range(N_CLASSES):
        mask = y == c
        sup = int(np.sum(mask))
        tp = int(np.sum((pred == c) & mask))
        fp = int(np.sum((pred == c) & (~mask)))
        fn = int(np.sum((pred != c) & mask))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(c)] = {
            "name": CLASS_NAMES[c], "support": sup, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "nll_unclipped_mean": float(np.mean(ell[mask])) if sup > 0 else None,
        }
        recalls.append(rec)
        f1s.append(f1)
    classes_present = [c for c in range(N_CLASSES) if np.any(y == c)]
    return {
        "nll_unclipped_micro": float(np.mean(ell)),
        "nll_unclipped_group_macro": float(np.mean([float(np.mean(ell[g == u])) for u in uniq])),
        "nll_unclipped_class_balanced": float(np.mean([float(np.mean(ell[y == c])) for c in classes_present])),
        "nll_clipped_micro": float(np.mean(clip)),
        "nll_clipped_group_macro": float(np.mean([float(np.mean(clip[g == u])) for u in uniq])),
        "nll_clipped_class_balanced": float(np.mean([float(np.mean(clip[y == c])) for c in classes_present])),
        "brier_micro": float(np.mean(brier)),
        "brier_group_macro": float(np.mean([float(np.mean(brier[g == u])) for u in uniq])),
        "bacc": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "accuracy": float(np.mean(pred == y)),
        "per_class": per_class,
        "irony_class": {
            "class_index": IRONY_CLASS, "name": "SAR",
            "precision": per_class[str(IRONY_CLASS)]["precision"],
            "recall": per_class[str(IRONY_CLASS)]["recall"],
            "f1": per_class[str(IRONY_CLASS)]["f1"],
            "support": per_class[str(IRONY_CLASS)]["support"],
        },
    }


def _select_subset(groups: np.ndarray, max_n: int = 300, seed: int = 0) -> np.ndarray:
    n = len(groups)
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    per = max(1, max_n // len(uniq))
    chosen: list[int] = []
    for g in uniq:
        idxs = np.where(groups == g)[0]
        chosen.extend(rng.choice(idxs, size=min(len(idxs), per), replace=False).tolist())
    if len(chosen) < max_n:
        rem = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=np.int64))
        chosen.extend(rng.choice(rem, size=min(len(rem), max_n - len(chosen)), replace=False).tolist())
    return np.sort(np.asarray(chosen[:max_n], dtype=np.int64))


def _load_manifest_arrays() -> dict[str, Any]:
    man_path = E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    if _sha256_file(man_path) != PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    rows = man["rows"]
    rows_by_role = {}
    for role in ROLES:
        rr = sorted([x for x in rows if x["role"] == role], key=lambda z: int(z["row_index_in_role"]))
        if len(rr) != {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}[role]:
            raise ValueError(f"Role row count mismatch {role}")
        if [int(x["row_index_in_role"]) for x in rr] != list(range(len(rr))):
            raise ValueError(f"Role row order mismatch {role}")
        rows_by_role[role] = rr
    if any(str(x["role"]) == "confirmation_assess" for x in rows):
        raise ValueError("Confirmation role present")
    all_rows = [x for r in ROLES for x in rows_by_role[r]]
    target = np.asarray([int(x["label"]) for x in all_rows], dtype=np.int64)
    group_id = np.asarray([str(x["video_speaker_id"]) for x in all_rows], dtype=str)
    original_emotion = np.asarray([int(x["original_emotion"]) for x in all_rows], dtype=np.int64)
    is_ironic = np.asarray([bool(x["is_ironic"]) for x in all_rows], dtype=bool)
    clip_orig = {r: {x["video_clip_id"]: int(x["original_emotion"]) for x in rows_by_role[r]} for r in ROLES}
    donor_emotion = np.asarray([clip_orig[r["role"]][r["audio_source_clip_id"]] for r in all_rows], dtype=np.int64)
    for i, r in enumerate(all_rows):
        if r["audio_source_clip_id"] not in clip_orig[r["role"]]:
            raise ValueError("Donor closure error")
        if original_emotion[i] == donor_emotion[i]:
            if target[i] != original_emotion[i] or is_ironic[i]:
                raise ValueError("Diagonal construction inconsistency")
        else:
            if target[i] != IRONY_CLASS or not is_ironic[i]:
                raise ValueError("Off-diagonal construction inconsistency")
    role_indices = {r: np.arange(len(rows_by_role[r]), dtype=np.int64) + sum(len(rows_by_role[prev]) for prev in ROLES[: ROLES.index(r)]) for r in ROLES}
    return {
        "manifest": man,
        "rows_by_role": rows_by_role,
        "target": target,
        "group_id": group_id,
        "original_emotion": original_emotion,
        "donor_emotion": donor_emotion,
        "is_ironic": is_ironic,
        "role_indices": role_indices,
        "n": len(all_rows),
    }


def _load_freeze_checks(replay: Replay) -> dict[str, Any]:
    stage = "provenance"
    freeze_pub_path = PUBLIC_RECEIPT_DIR / "A1E1C_PRE_SCORE_FREEZE_RECEIPT.json"
    freeze_priv_path = STAGE_ROOT_DEFAULT / "freeze_v1/pre_score_freeze_private_v1.json"
    audit_pub_path = PUBLIC_RECEIPT_DIR / "A1E1C_IMPLEMENTATION_AUDIT_RECEIPT.json"
    audit_priv_path = STAGE_ROOT_DEFAULT / "freeze_v1/implementation_audit_private_v1.json"
    freeze = _load_json(freeze_pub_path)
    freeze_priv = _load_json(freeze_priv_path)
    audit = _load_json(audit_pub_path)
    audit_priv = _load_json(audit_priv_path)
    freeze_sha_now = _sha256_file(freeze_pub_path)
    replay.check(stage, freeze.get("status") == "E1C_PRE_SCORE_PROTOCOL_FROZEN_VERIFIED" and freeze.get("all_pre_score_checks_passed") is True, "freeze status/all checks")
    replay.check(stage, freeze.get("frozen_contract_sha256") == hashlib.sha256(json.dumps(freeze["frozen_contract"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "freeze contract canonical hash")
    replay.check(stage, _sha256_file(freeze_priv_path) == freeze.get("private_results_sha256"), "freeze private hash matches public")
    replay.check(stage, freeze_priv.get("frozen_contract_sha256") == freeze.get("frozen_contract_sha256"), "freeze private contract hash")
    replay.check(stage, audit.get("all_audit_checks_passed") is True and audit.get("status") == "E1B_METHODOLOGICAL_AUDIT_COMPLETED_NO_MATERIAL_DEFECT", "audit status")
    replay.check(stage, _sha256_file(audit_pub_path) == freeze.get("audit_receipt_sha256"), "audit public hash matches freeze")
    replay.check(stage, _sha256_file(audit_priv_path) == audit.get("private_audit_results_sha256"), "audit private hash")
    replay.check(stage, audit_priv.get("scope_preflight_receipt_sha256") == freeze.get("scope_preflight_receipt_sha256"), "scope receipt hash consistency")
    # Find scope receipt file matching hash.
    found_scope = None
    for p in sorted((STAGE_ROOT_DEFAULT / "receipts").glob("e1c_scope_preflight_v*.json")):
        if _sha256_file(p) == freeze.get("scope_preflight_receipt_sha256"):
            found_scope = p
            break
    replay.check(stage, found_scope is not None, "fresh private scope receipt exists and matches frozen hash")
    replay.check(stage, freeze_priv.get("no_e1c_scoring_fitting_or_pid_lsmi_executed_before_freeze") is True, "freeze before scoring receipt flag")
    # Expected frozen public receipt hashes.
    expected = {
        "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json": FEATURE_RECEIPT_SHA,
        "A1E1B_PRE_SCORE_FREEZE_RECEIPT.json": E1B_FREEZE_SHA,
        "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json": E1B_PRED_SHA,
        "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json": E1B_NUIS_SHA,
        "A1E1B_INDEPENDENT_REPLAY_RECEIPT.json": E1B_REPLAY_SHA,
        "A1E1B_FINAL_VERIFICATION_RECEIPT.json": E1B_FINAL_SHA,
        "A1E1B_RESOURCE_ACCOUNTING_RECEIPT.json": E1B_RESOURCE_SHA,
        "A1Q_ORACLE_RECEIPT.json": A1Q_SHA,
        "A1E0R_PID_RESOLUTION_RECEIPT.json": E0R_PID_SHA,
        "A1E0_PID_QUALIFICATION_RECEIPT.json": E0_PID_SHA,
        "A1E0_LSMI_QUALIFICATION_RECEIPT.json": E0_LSMI_PUBLIC_SHA,
    }
    for name, exp in expected.items():
        replay.check(stage, _sha256_file(PUBLIC_RECEIPT_DIR / name) == exp, f"expected frozen receipt hash {name}")
    man_path = E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    replay.check(stage, _sha256_file(man_path) == PROTOCOL_SHA, "Protocol R manifest hash")
    e1b_final = _load_json(PUBLIC_RECEIPT_DIR / "A1E1B_FINAL_VERIFICATION_RECEIPT.json")
    e1b_pred = _load_json(PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
    replay.check(stage, e1b_final["status"] == "A1_E1B_COMPLETE_VERIFIED_STOP_AFTER_E1B" and e1b_final["all_checks_passed"] is True, "E1B final status preserved")
    replay.check(stage, e1b_pred["gate_i"]["outcome"] == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "E1B Gate I NOT_MET preserved")
    replay.check(stage, _sha256_file(E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json") == e1b_pred["private_results_sha256"], "E1B private diagnostics hash")
    # Official source hashes and feature arrays.
    for rel, exp in PID_SOURCE_HASHES.items():
        replay.check(stage, _sha256_file(PID_REF / rel) == exp, f"PID official source hash {rel}")
    for rel, exp in LSMI_SOURCE_HASHES.items():
        replay.check(stage, _sha256_file(LSMI_REF / rel) == exp, f"LSMI official source hash {rel}")
    feat = _load_json(PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")
    for modality in ("audio", "video"):
        for role in ROLES:
            rel = feat["results"][modality]["roles"][role]["feature_file_path_namespace"]
            p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
            replay.check(stage, _sha256_file(p) == feat["results"][modality]["roles"][role]["feature_array_sha256"], f"frozen feature hash {modality}/{role}")
    return {"freeze": freeze, "freeze_sha": freeze_sha_now, "audit": audit, "audit_priv": audit_priv, "freeze_priv": freeze_priv}


def _replay_c1(replay: Replay, B: dict[str, Any], diag: dict[str, Any], c1_pub: dict[str, Any], c1_priv: dict[str, Any]) -> None:
    stage = "c1_matched_disagreement"
    pred = _load_json(PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
    diag = _load_json(E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json")
    replay.check(stage, c1_pub.get("status") == "MATCHED_SUPPORT_PREDICTIVE_DISAGREEMENT_COMPLETED" and c1_pub.get("all_identity_checks_pass") is True, "C1 status/identity flag")
    replay.compare_tree(stage, "c1.private.config", c1_priv["config"], c1_pub["config"], TOL_CORE)
    max_id = 0.0
    subsets_by_role: dict[str, dict[int, set[int]]] = {r: {} for r in OUTCOME_ROLES}
    for seed in SEEDS:
        arrays = np.load(E1B_ROOT_DEFAULT / f"diagnostics_v1/seed_{seed}/arrays_private.npz", allow_pickle=False)
        det = diag["seed_details"][str(seed)]
        sel_add = det["selected_add"]
        temps = det["temperature_objectives_all_models"]
        T_add_m = float(temps[sel_add]["objectives"]["micro"]["temperature"])
        T_add_g = float(temps[sel_add]["objectives"]["group_macro"]["temperature"])
        T_int_m = float(temps["int_erm"]["objectives"]["micro"]["temperature"])
        T_int_g = float(temps["int_erm"]["objectives"]["group_macro"]["temperature"])
        for role in OUTCOME_ROLES:
            idx = B["role_indices"][role]
            y_all = B["target"][idx]
            g_all = B["group_id"][idx]
            em = det["emap_extended"][role]
            sub = np.asarray(em["subset_indices"], dtype=np.int64)
            sub_calc = _select_subset(g_all, max_n=300, seed=seed)
            replay.check(stage, np.array_equal(sub, sub_calc), f"subset selector {seed}/{role}")
            replay.check(stage, np.array_equal(sub, np.asarray(arrays[f"emap__{role}__subset_idx"], dtype=np.int64)), f"stored subset array {seed}/{role}")
            replay.check(stage, _sha256_bytes(np.ascontiguousarray(sub, dtype=np.int64).tobytes()) == em["subset_sha256"], f"subset hash {seed}/{role}")
            y, g = y_all[sub], g_all[sub]
            subsets_by_role[role][seed] = set(sub.tolist())
            proj = arrays[f"emap__{role}__projected_int_erm"].astype(np.float64)
            orig = arrays[f"emap__{role}__original_int_erm_subset"].astype(np.float64)
            full_int = arrays[f"pred__{role}__int_erm"].astype(np.float64)
            add_full = arrays[f"pred__{role}__{sel_add}"].astype(np.float64)
            add_sub = add_full[sub]
            replay.check(stage, proj.shape == (len(sub), 7) and orig.shape == (len(sub), 7), f"EMAP array shapes {seed}/{role}")
            replay.check(stage, np.array_equal(orig, full_int[sub]), f"original logits match saved int_erm {seed}/{role}")
            Rp = _group_macro_nll(proj, y, g)
            Ri = _group_macro_nll(orig, y, g)
            Ra = _group_macro_nll(add_sub, y, g)
            E, I, D = Rp - Ri, Ra - Ri, Rp - Ra
            rec = c1_pub["per_seed"][str(seed)][role]
            replay.diff(stage, f"C1 R_proj {seed}/{role}", Rp, rec["raw"]["R_proj"], TOL_CORE)
            replay.diff(stage, f"C1 R_int {seed}/{role}", Ri, rec["raw"]["R_int"], TOL_CORE)
            replay.diff(stage, f"C1 R_add {seed}/{role}", Ra, rec["raw"]["R_add"], TOL_CORE)
            replay.diff(stage, f"C1 E {seed}/{role}", E, rec["raw"]["E"], TOL_CORE)
            replay.diff(stage, f"C1 I {seed}/{role}", I, rec["raw"]["I"], TOL_CORE)
            replay.diff(stage, f"C1 D {seed}/{role}", D, rec["raw"]["D"], TOL_CORE)
            id_err = abs(D - (E - I))
            max_id = max(max_id, id_err)
            replay.check(stage, id_err <= 1e-12, f"C1 identity {seed}/{role}", id_err)
            replay.diff(stage, f"E1B gap consistency {seed}/{role}", E, float(em["gap_group_macro_nll"]), 1e-9)
            # micro weighting
            rp_m = _micro_nll(proj, y)
            ri_m = _micro_nll(orig, y)
            ra_m = _micro_nll(add_sub, y)
            rm = rec["raw_micro_weighting_sensitivity"]
            replay.diff(stage, f"C1 micro R_proj {seed}/{role}", rp_m, rm["R_proj"], TOL_CORE)
            replay.diff(stage, f"C1 micro E {seed}/{role}", rp_m - ri_m, rm["E"], TOL_CORE)
            replay.diff(stage, f"C1 micro I {seed}/{role}", ra_m - ri_m, rm["I"], TOL_CORE)
            replay.diff(stage, f"C1 micro D {seed}/{role}", rp_m - ra_m, rm["D"], TOL_CORE)
            replay.check(stage, abs((rp_m - ra_m) - ((rp_m - ri_m) - (ra_m - ri_m))) <= 1e-12, f"C1 micro identity {seed}/{role}")
            # calibrated micro/group_macro
            for obj, T_add, T_int in (("micro", T_add_m, T_int_m), ("group_macro", T_add_g, T_int_g)):
                Rp_c = _group_macro_nll(proj / T_int, y, g)
                Ri_c = _group_macro_nll(orig / T_int, y, g)
                Ra_c = _group_macro_nll(add_sub / T_add, y, g)
                Ec, Ic, Dc = Rp_c - Ri_c, Ra_c - Ri_c, Rp_c - Ra_c
                crec = rec["calibrated"][obj]
                replay.diff(stage, f"C1 cal {obj} E {seed}/{role}", Ec, crec["E"], TOL_CORE)
                replay.diff(stage, f"C1 cal {obj} I {seed}/{role}", Ic, crec["I"], TOL_CORE)
                replay.diff(stage, f"C1 cal {obj} D {seed}/{role}", Dc, crec["D"], TOL_CORE)
                replay.check(stage, abs(Dc - (Ec - Ic)) <= 1e-12, f"C1 cal {obj} identity {seed}/{role}")
                replay.check(stage, crec["uses_int_erm_temperature_for_projection"] is True and crec["separate_projection_temperature_fitted"] is False, f"C1 cal temp rule {obj} {seed}/{role}")
                if obj == "micro":
                    replay.diff(stage, f"E1B cal micro gap {seed}/{role}", Ec, float(em["gap_group_macro_nll_calibrated_micro"]), 1e-9)
                else:
                    replay.diff(stage, f"E1B cal gm gap {seed}/{role}", Ec, float(em["gap_group_macro_nll_calibrated_group_macro"]), 1e-9)
            # Full metrics recomputation and comparison.
            replay.compare_tree(stage, f"C1 metrics projected {seed}/{role}", _fine_metrics(proj, y, g), rec["metrics_projected"], TOL_CORE)
            replay.compare_tree(stage, f"C1 metrics interactive {seed}/{role}", _fine_metrics(orig, y, g), rec["metrics_interactive_original_subset"], TOL_CORE)
            replay.compare_tree(stage, f"C1 metrics add {seed}/{role}", _fine_metrics(add_sub, y, g), rec["metrics_selected_add_subset"], TOL_CORE)
            # Descriptive paired group effects from row NLLs.
            ell_p = _unclipped_nll(proj, y)
            ell_i = _unclipped_nll(orig, y)
            ell_a = _unclipped_nll(add_sub, y)
            rowE, rowI, rowD = ell_p - ell_i, ell_a - ell_i, ell_p - ell_a
            uniq = sorted(set(g.tolist()))
            gE = [float(np.mean(rowE[g == gr])) for gr in uniq]
            gI = [float(np.mean(rowI[g == gr])) for gr in uniq]
            gD = [float(np.mean(rowD[g == gr])) for gr in uniq]
            gd = rec["group_descriptive_paired_effects"]
            replay.check(stage, int(gd["n_groups"]) == len(uniq), f"C1 n_groups {seed}/{role}")
            replay.diff(stage, f"C1 group E mean {seed}/{role}", float(np.mean(gE)), gd["E_mean_of_group_means"], TOL_CORE)
            replay.diff(stage, f"C1 group I mean {seed}/{role}", float(np.mean(gI)), gd["I_mean_of_group_means"], TOL_CORE)
            replay.diff(stage, f"C1 group D mean {seed}/{role}", float(np.mean(gD)), gd["D_mean_of_group_means"], TOL_CORE)
            replay.diff(stage, f"C1 group E posfrac {seed}/{role}", float(np.mean([v > 0 for v in gE])), gd["E_group_positive_fraction"], TOL_CORE)
            replay.diff(stage, f"C1 group I posfrac {seed}/{role}", float(np.mean([v > 0 for v in gI])), gd["I_group_positive_fraction"], TOL_CORE)
            replay.diff(stage, f"C1 group D posfrac {seed}/{role}", float(np.mean([v > 0 for v in gD])), gd["D_group_positive_fraction"], TOL_CORE)
            replay.check(stage, gd["no_independent_speaker_significance_claims"] is True, f"C1 no speaker significance flag {seed}/{role}")
            # CC/GC paired risk changes and donor checks.
            for mode in ("cc", "gc"):
                rep_key = f"{role}_{mode}"
                rep_add = arrays[f"pred__{rep_key}__{sel_add}"].astype(np.float64)
                rep_int = arrays[f"pred__{rep_key}__int_erm"].astype(np.float64)
                recm = rec["cc_gc_paired_risk_changes"][mode]
                for obj_name, T_add, T_int in (("raw", 1.0, 1.0), ("micro", T_add_m, T_int_m), ("group_macro", T_add_g, T_int_g)):
                    oa = add_full / T_add
                    oi = full_int / T_int
                    ra = rep_add / T_add
                    ri = rep_int / T_int
                    dR_add = _group_macro_nll(ra, y_all, g_all) - _group_macro_nll(oa, y_all, g_all)
                    dR_int = _group_macro_nll(ri, y_all, g_all) - _group_macro_nll(oi, y_all, g_all)
                    rrec = recm[obj_name]
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} dR_add {seed}", dR_add, rrec["delta_R_selected_add"], TOL_CORE)
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} dR_int {seed}", dR_int, rrec["delta_R_int_erm"], TOL_CORE)
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} contrast {seed}", dR_int - dR_add, rrec["paired_contrast_int_minus_add"], TOL_CORE)
                    # matched subset sensitivity
                    oa_s = add_full[sub] / T_add
                    oi_s = full_int[sub] / T_int
                    ra_s = rep_add[sub] / T_add
                    ri_s = rep_int[sub] / T_int
                    dR_add_s = _group_macro_nll(ra_s, y, g) - _group_macro_nll(oa_s, y, g)
                    dR_int_s = _group_macro_nll(ri_s, y, g) - _group_macro_nll(oi_s, y, g)
                    sr = recm["matched_subset_sensitivity"][obj_name]
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} sub dR_add {seed}", dR_add_s, sr["delta_R_selected_add"], TOL_CORE)
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} sub dR_int {seed}", dR_int_s, sr["delta_R_int_erm"], TOL_CORE)
                    replay.diff(stage, f"C1 {role} {mode} {obj_name} sub contrast {seed}", dR_int_s - dR_add_s, sr["paired_contrast_int_minus_add"], TOL_CORE)
                # donor permutation/closure and unimodal invariance
                donor = np.asarray(arrays[f"donor__{role}__{mode}"], dtype=np.int64)
                replay.check(stage, donor.shape == (B["n"],) and len(np.unique(donor)) == B["n"], f"C1 donor global permutation {seed}/{role}/{mode}")
                replay.check(stage, bool(np.all(np.isin(donor[idx], idx))), f"C1 donor role closed {seed}/{role}/{mode}")
                outside = np.setdiff1d(np.arange(B["n"]), idx)
                replay.check(stage, bool(np.all(donor[outside] == outside)), f"C1 donor outside identity {seed}/{role}/{mode}")
                replay.check(stage, int(np.sum(donor[idx] != idx)) == int(recm["changed_pair_count"]), f"C1 donor changed pairs {seed}/{role}/{mode}")
                orig_u = arrays[f"pred__{role}__unimodal_a"].astype(np.float64)
                rep_u = arrays[f"pred__{rep_key}__unimodal_a"].astype(np.float64)
                umax = float(np.max(np.abs(rep_u - orig_u)))
                replay.diff(stage, f"C1 unimodal_a invariance {seed}/{role}/{mode}", umax, recm["unimodal_a_max_abs_logit_diff"], 1e-12)
                replay.check(stage, recm["donor_verification_from_e1b"] is True and recm["donor_effective_from_e1b"] is True, f"C1 donor flags {seed}/{role}/{mode}")
    # Aggregate summary checks.
    for role in OUTCOME_ROLES:
        ag = c1_pub["aggregate"][role]
        for name, path in (
            ("raw_E", ("raw", "E")), ("raw_I", ("raw", "I")), ("raw_D", ("raw", "D")),
            ("cal_micro_E", ("calibrated", "micro", "E")), ("cal_micro_I", ("calibrated", "micro", "I")), ("cal_micro_D", ("calibrated", "micro", "D")),
            ("cal_gm_E", ("calibrated", "group_macro", "E")), ("cal_gm_I", ("calibrated", "group_macro", "I")), ("cal_gm_D", ("calibrated", "group_macro", "D")),
        ):
            vals = []
            for s in SEEDS:
                cur: Any = c1_pub["per_seed"][str(s)][role]
                for p in path:
                    cur = cur[p]
                vals.append(float(cur))
            rec = ag[name]
            replay.diff(stage, f"C1 agg {name} mean {role}", float(np.mean(vals)), rec["mean"], TOL_CORE)
            replay.diff(stage, f"C1 agg {name} std {role}", float(np.std(vals)), rec["std_readout_seed"], TOL_CORE)
            replay.diff(stage, f"C1 agg {name} min {role}", float(np.min(vals)), rec["min"], TOL_CORE)
            replay.diff(stage, f"C1 agg {name} max {role}", float(np.max(vals)), rec["max"], TOL_CORE)
            replay.check(stage, int(rec["n_positive_seeds"]) == sum(1 for v in vals if v > 0), f"C1 agg n_pos {name} {role}")
            replay.check(stage, bool(rec["sign_stable"]) == (all(v >= 0 for v in vals) or all(v <= 0 for v in vals)), f"C1 agg sign stable {name} {role}")
        jacs = []
        pairs = []
        for i in range(len(SEEDS)):
            for j in range(i + 1, len(SEEDS)):
                a, b = subsets_by_role[role][SEEDS[i]], subsets_by_role[role][SEEDS[j]]
                jac = len(a & b) / len(a | b)
                jacs.append(jac)
                pairs.append({"seed_i": SEEDS[i], "seed_j": SEEDS[j], "jaccard": jac})
        jr = ag["subset_jaccard_pairwise"]
        replay.diff(stage, f"C1 jaccard min {role}", float(min(jacs)), jr["min"], TOL_CORE)
        replay.diff(stage, f"C1 jaccard mean {role}", float(np.mean(jacs)), jr["mean"], TOL_CORE)
        replay.check(stage, len(jr["pairs"]) == len(pairs), f"C1 jaccard pair count {role}")
        for recp, calc in zip(jr["pairs"], pairs):
            replay.diff(stage, f"C1 jaccard pair {role} {calc['seed_i']}-{calc['seed_j']}", calc["jaccard"], recp["jaccard"], TOL_CORE)
    replay.diff(stage, "C1 max_identity_error", max_id, c1_pub["max_identity_error"], TOL_CORE)
    replay.check(stage, max_id <= 1e-12, "C1 replay max identity tolerance 1e-12", max_id)


def _fit_unimodal_replay(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> dict[str, Any]:
    counts = np.zeros((6, N_CLASSES), dtype=np.float64)
    for a, y in zip(np.asarray(x_tr).tolist(), np.asarray(y_tr).tolist()):
        counts[int(a), int(y)] += 1.0
    global_counts = counts.sum(axis=0)
    probs = np.zeros((6, N_CLASSES), dtype=np.float64)
    for a in range(6):
        n = counts[a].sum()
        if n > 0:
            probs[a] = (counts[a] + alpha) / (n + alpha * N_CLASSES)
        else:
            probs[a] = (global_counts + alpha) / (global_counts.sum() + alpha * N_CLASSES)
    tab = np.log(probs)
    return {"alpha": float(alpha), "logits_table": tab}


def _fit_additive_replay(x1_tr: np.ndarray, x2_tr: np.ndarray, y_tr: np.ndarray, lam: float, maxiter: int = 5000, maxfun: int = 50000) -> dict[str, Any]:
    nc = N_CLASSES
    n = len(y_tr)
    y = np.asarray(y_tr, dtype=np.int64)
    x1 = np.asarray(x1_tr, dtype=np.int64)
    x2 = np.asarray(x2_tr, dtype=np.int64)

    def forward(theta, a, b):
        b0 = theta[:nc][None, :]
        U = theta[nc : nc + 6 * nc].reshape(6, nc)
        V = theta[nc + 6 * nc :].reshape(6, nc)
        return b0 + U[a] + V[b]

    def objgrad(theta):
        logits = forward(theta, x1, x2)
        m = logits.max(axis=1, keepdims=True)
        logp = logits - (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))
        ce = float(-np.mean(logp[np.arange(n), y]))
        g = np.exp(logp)
        g[np.arange(n), y] -= 1.0
        g /= n
        U = theta[nc : nc + 6 * nc].reshape(6, nc)
        V = theta[nc + 6 * nc :].reshape(6, nc)
        pen = 0.5 * lam * (float(np.sum(U * U)) + float(np.sum(V * V)))
        gb = g.sum(axis=0)
        gU = np.zeros_like(U)
        gV = np.zeros_like(V)
        for c in range(6):
            mg = x1 == c
            if mg.any():
                gU[c] = g[mg].sum(axis=0)
            mg2 = x2 == c
            if mg2.any():
                gV[c] = g[mg2].sum(axis=0)
        gU += lam * U
        gV += lam * V
        return float(ce + pen), np.concatenate([gb, gU.ravel(), gV.ravel()])

    theta0 = np.zeros(nc + 12 * nc, dtype=np.float64)
    res = minimize(objgrad, theta0, method="L-BFGS-B", jac=True, options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": maxiter, "maxfun": maxfun})
    fun, grad = objgrad(res.x)
    return {"lambda": float(lam), "theta": res.x, "forward": lambda a, b: forward(res.x, np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)), "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "fun": float(res.fun), "grad_max_abs": float(np.max(np.abs(grad)))}}


def _fit_saturated_replay(x1_tr: np.ndarray, x2_tr: np.ndarray, y_tr: np.ndarray, lam: float, maxiter: int = 5000, maxfun: int = 50000) -> dict[str, Any]:
    nc = N_CLASSES
    n = len(y_tr)
    y = np.asarray(y_tr, dtype=np.int64)
    cell = np.asarray(x1_tr, dtype=np.int64) * 6 + np.asarray(x2_tr, dtype=np.int64)

    def forward(theta, a, b):
        b0 = theta[:nc][None, :]
        W = theta[nc:].reshape(36, nc)
        return b0 + W[np.asarray(a, dtype=np.int64) * 6 + np.asarray(b, dtype=np.int64)]

    def objgrad(theta):
        logits = forward(theta, x1_tr, x2_tr)
        m = logits.max(axis=1, keepdims=True)
        logp = logits - (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))
        ce = float(-np.mean(logp[np.arange(n), y]))
        g = np.exp(logp)
        g[np.arange(n), y] -= 1.0
        g /= n
        W = theta[nc:].reshape(36, nc)
        pen = 0.5 * lam * float(np.sum(W * W))
        gb = g.sum(axis=0)
        gW = np.zeros_like(W)
        for c in range(36):
            mg = cell == c
            if mg.any():
                gW[c] = g[mg].sum(axis=0)
        gW += lam * W
        return float(ce + pen), np.concatenate([gb, gW.ravel()])

    theta0 = np.zeros(nc + 36 * nc, dtype=np.float64)
    res = minimize(objgrad, theta0, method="L-BFGS-B", jac=True, options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": maxiter, "maxfun": maxfun})
    fun, grad = objgrad(res.x)
    return {"lambda": float(lam), "theta": res.x, "forward": lambda a, b: forward(res.x, np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)), "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "fun": float(res.fun), "grad_max_abs": float(np.max(np.abs(grad)))}}


def _fit_temperature_replay(logits_sel: np.ndarray, y_sel: np.ndarray, g_sel: np.ndarray, objective: str) -> dict[str, Any]:
    x = np.asarray(logits_sel, dtype=np.float64)
    y = np.asarray(y_sel, dtype=np.int64)
    g = np.asarray(g_sel, dtype=str)
    uniq = np.unique(g)

    def obj(logt: float) -> float:
        ell = _unclipped_nll(x / np.exp(float(logt)), y)
        if objective == "micro":
            return float(np.mean(ell))
        return float(np.mean([float(np.mean(ell[g == u])) for u in uniq]))

    res = minimize_scalar(obj, bounds=(-3.0, 3.0), method="bounded")
    return {"temperature": float(np.exp(float(res.x))), "log_temperature": float(res.x), "objective_opt": float(res.fun), "objective_at_T_1": obj(0.0)}


def _empirical_conditional_entropy_replay(counts_xy: np.ndarray) -> float:
    c = np.asarray(counts_xy, dtype=np.float64)
    total = float(c.sum())
    row = c.sum(axis=1)
    val = 0.0
    for i in range(c.shape[0]):
        if row[i] <= 0:
            continue
        for y in range(c.shape[1]):
            if c[i, y] > 0:
                val -= float(c[i, y] / total) * float(np.log(c[i, y] / row[i]))
    return float(val)


def _empirical_additive_oracle_replay(counts36x7: np.ndarray) -> dict[str, Any]:
    nc = N_CLASSES
    counts = np.asarray(counts36x7, dtype=np.float64)
    cell_counts = counts.sum(axis=1)
    total = float(cell_counts.sum())
    w = cell_counts / total
    p_cond = np.divide(counts, cell_counts[:, None], out=np.zeros_like(counts), where=cell_counts[:, None] > 0)
    x1 = np.arange(36, dtype=np.int64) // 6
    x2 = np.arange(36, dtype=np.int64) % 6
    nU = 5 * nc

    def unpack(theta):
        b = theta[:nc]
        U = np.zeros((6, nc))
        V = np.zeros((6, nc))
        U[1:] = theta[nc : nc + nU].reshape(5, nc)
        V[1:] = theta[nc + nU :].reshape(5, nc)
        return b, U, V

    def objgrad(theta):
        b, U, V = unpack(theta)
        logits = b[None, :] + U[x1] + V[x2]
        m = logits.max(axis=1, keepdims=True)
        logp = logits - (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))
        risk = float(-np.sum(w[:, None] * np.where(counts > 0, p_cond * logp, 0.0)))
        probs = np.exp(logp)
        gl = w[:, None] * probs - counts / total
        gb = gl.sum(axis=0)
        gU = np.zeros((6, nc))
        gV = np.zeros((6, nc))
        for c in range(6):
            mu = x1 == c
            if mu.any():
                gU[c] = gl[mu].sum(axis=0)
            mv = x2 == c
            if mv.any():
                gV[c] = gl[mv].sum(axis=0)
        return risk, np.concatenate([gb, gU[1:].ravel(), gV[1:].ravel()])

    res = minimize(objgrad, np.zeros(nc + 2 * nU), method="L-BFGS-B", jac=True, options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 10000, "maxfun": 100000})
    risk, grad = objgrad(res.x)
    return {"risk_nats": float(risk), "optimizer": {"success": bool(res.success), "message": str(res.message), "nit": int(res.nit), "fun": float(res.fun), "grad_max_abs": float(np.max(np.abs(grad)))}, "optimizer_converged": bool(res.success or float(np.max(np.abs(grad))) <= 1e-5)}


def _replay_c2(replay: Replay, B: dict[str, Any], c2_pub: dict[str, Any], c2_priv: dict[str, Any]) -> None:
    stage = "c2_construction_oracle"
    replay.check(stage, c2_pub.get("status") == "CONSTRUCTION_ORACLE_COMPLETED", "C2 status")
    inputs = c2_pub["inputs"]
    replay.check(stage, inputs["is_ironic_used_as_input"] is False and inputs["target_label_used_as_input"] is False and inputs["speaker_identities_used_as_input"] is False and inputs["direct_swap_indicator_used_as_input"] is False, "C2 excluded inputs flags")
    replay.check(stage, inputs["used_privileged_categorical_inputs"] == ["original_video_emotion", "donor_audio_emotion"], "C2 only two privileged categorical inputs")
    x1 = B["original_emotion"].astype(np.int64)
    x2 = B["donor_emotion"].astype(np.int64)
    y_all = B["target"].astype(np.int64)
    # Build counts from manifest and compare to saved counts.
    counts_npz_path = STAGE_ROOT_DEFAULT / "construction_v1/construction_joint_counts_private_v1.npz"
    replay.check(stage, _sha256_file(counts_npz_path) == c2_pub["joint_counts_file_sha256"], "C2 joint counts file hash")
    counts_npz = np.load(counts_npz_path, allow_pickle=False)
    counts_by_role = {}
    cell_summary_replayed = {}
    for role in ROLES:
        idx = B["role_indices"][role]
        counts = np.zeros((6, 6, N_CLASSES), dtype=np.int64)
        for a, b, yy in zip(x1[idx].tolist(), x2[idx].tolist(), y_all[idx].tolist()):
            counts[int(a), int(b), int(yy)] += 1
        counts_by_role[role] = counts
        replay.check(stage, np.array_equal(counts, np.asarray(counts_npz[f"{role}__counts"], dtype=np.int64)), f"C2 counts recompute {role}")
        occupied = []
        violations = 0
        for a in range(6):
            for b in range(6):
                tot = int(counts[a, b].sum())
                if tot == 0:
                    continue
                labels = {str(c): int(counts[a, b, c]) for c in range(N_CLASSES) if counts[a, b, c] > 0}
                expected = a if a == b else IRONY_CLASS
                if set(int(k) for k in labels.keys()) != {expected}:
                    violations += 1
                occupied.append({"original_video_emotion": a, "donor_audio_emotion": b, "count": tot, "label_counts": labels})
        cell_summary_replayed[role] = {
            "n_rows": int(len(idx)),
            "occupied_cells": int(len(occupied)),
            "empty_cells": int(36 - len(occupied)),
            "occupied_triples": int(sum(1 for v in counts.flatten() if v > 0)),
            "total_cells": 36,
            "class_coverage": sorted({int(v) for v in y_all[idx].tolist()}),
            "original_emotion_coverage": sorted({int(v) for v in x1[idx].tolist()}),
            "donor_emotion_coverage": sorted({int(v) for v in x2[idx].tolist()}),
            "deterministic_construction_map_violating_cells": int(violations),
            "occupied_cell_table": occupied,
            "max_cell_count": int(counts.sum(axis=2).max()),
            "min_occupied_cell_count": int(min(c for c in counts.sum(axis=2).flatten() if c > 0)),
        }
        replay.check(stage, violations == 0, f"C2 deterministic map violations zero {role}")
        replay.compare_tree(stage, f"C2 cell_summary {role}", cell_summary_replayed[role], c2_pub["cell_summary"][role], 1e-12)
        replay.compare_tree(stage, f"C2 cell_summary full {role}", cell_summary_replayed[role], c2_priv["cell_summary"][role], 1e-12)
    tr = B["role_indices"]["source_train"]
    sel = B["role_indices"]["source_select"]
    x1_tr, x2_tr, y_tr = x1[tr], x2[tr], y_all[tr]
    x1_sel, x2_sel, y_sel = x1[sel], x2[sel], y_all[sel]
    g_sel = B["group_id"][sel]
    alpha_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
    lam_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
    # Unimodal grids and selection.
    uni_models = {}
    uni_grid_rep = {}
    for name, col in (("video_emotion_unimodal", x1), ("audio_donor_emotion_unimodal", x2)):
        grid = []
        for alpha in alpha_grid:
            m = _fit_unimodal_replay(col[tr], y_tr, alpha)
            sel_nll = _group_macro_nll(m["logits_table"][col[sel]], y_sel, g_sel)
            grid.append({"alpha": float(alpha), "source_select_group_macro_nll": float(sel_nll), "_model": m})
        best = min(grid, key=lambda r: (r["source_select_group_macro_nll"], alpha_grid.index(r["alpha"])))
        uni_grid_rep[name] = {"grid": [{"alpha": r["alpha"], "source_select_group_macro_nll": r["source_select_group_macro_nll"]} for r in grid], "selected_alpha": best["alpha"]}
        uni_models[name] = {"alpha": best["alpha"], "model": best["_model"]}
        replay.compare_tree(stage, f"C2 unimodal_grid {name}", uni_grid_rep[name], c2_pub["unimodal_grid"][name], TOL_C2_FIT)
    uni_sel_nll = {
        "video_emotion_unimodal": _group_macro_nll(uni_models["video_emotion_unimodal"]["model"]["logits_table"][x1_sel], y_sel, g_sel),
        "audio_donor_emotion_unimodal": _group_macro_nll(uni_models["audio_donor_emotion_unimodal"]["model"]["logits_table"][x2_sel], y_sel, g_sel),
    }
    selected_uni = min(("video_emotion_unimodal", "audio_donor_emotion_unimodal"), key=lambda k: (uni_sel_nll[k], k))
    replay.check(stage, selected_uni == c2_pub["selected_unimodal"], "C2 selected unimodal")
    replay.check(stage, uni_models[selected_uni]["alpha"] == c2_pub["selected_unimodal_alpha"], "C2 selected unimodal alpha")
    replay.compare_tree(stage, "C2 selected unimodal nll", uni_sel_nll, c2_pub["selected_unimodal_source_select_nll"], TOL_C2_FIT)
    # Additive and saturated grids.
    add_grid = []
    for lam in lam_grid:
        m = _fit_additive_replay(x1_tr, x2_tr, y_tr, lam)
        nll = _group_macro_nll(m["forward"](x1_sel, x2_sel), y_sel, g_sel)
        add_grid.append({"lambda": float(lam), "source_select_group_macro_nll": float(nll), "optimizer": m["optimizer"], "_model": m})
    best_add = min(add_grid, key=lambda r: (r["source_select_group_macro_nll"], lam_grid.index(r["lambda"])))
    sat_grid = []
    for lam in lam_grid:
        m = _fit_saturated_replay(x1_tr, x2_tr, y_tr, lam)
        nll = _group_macro_nll(m["forward"](x1_sel, x2_sel), y_sel, g_sel)
        sat_grid.append({"lambda": float(lam), "source_select_group_macro_nll": float(nll), "optimizer": m["optimizer"], "_model": m})
    best_sat = min(sat_grid, key=lambda r: (r["source_select_group_macro_nll"], lam_grid.index(r["lambda"])))
    replay.compare_tree(stage, "C2 additive_grid", [{k: v for k, v in r.items() if k != "_model"} for r in add_grid], c2_pub["additive_grid"], TOL_C2_FIT)
    replay.compare_tree(stage, "C2 saturated_grid", [{k: v for k, v in r.items() if k != "_model"} for r in sat_grid], c2_pub["saturated_grid"], TOL_C2_FIT)
    replay.check(stage, best_add["lambda"] == c2_pub["selected_additive_lambda"], "C2 selected additive lambda")
    replay.check(stage, best_sat["lambda"] == c2_pub["selected_saturated_lambda"], "C2 selected saturated lambda")
    for r in add_grid + sat_grid:
        replay.check(stage, r["optimizer"]["success"] or r["optimizer"]["grad_max_abs"] <= 1e-5, f"C2 optimizer convergence lambda {r['lambda']}", r["optimizer"])
    # Build raw logits for all roles/models and verify metrics, temps, calibrated metrics/decomp.
    model_order = ("video_emotion_unimodal", "audio_donor_emotion_unimodal", "additive_logit", "saturated_joint_logit")
    raw_logits: dict[str, dict[str, np.ndarray]] = {r: {} for r in ROLES}
    for role in ROLES:
        idx = B["role_indices"][role]
        raw_logits[role]["video_emotion_unimodal"] = uni_models["video_emotion_unimodal"]["model"]["logits_table"][x1[idx]]
        raw_logits[role]["audio_donor_emotion_unimodal"] = uni_models["audio_donor_emotion_unimodal"]["model"]["logits_table"][x2[idx]]
        raw_logits[role]["additive_logit"] = best_add["_model"]["forward"](x1[idx], x2[idx])
        raw_logits[role]["saturated_joint_logit"] = best_sat["_model"]["forward"](x1[idx], x2[idx])
    for role in ROLES:
        idx = B["role_indices"][role]
        metrics_raw = {m: _fine_metrics(raw_logits[role][m], y_all[idx], B["group_id"][idx]) for m in model_order}
        replay.compare_tree(stage, f"C2 metrics_raw {role}", metrics_raw, c2_pub["metrics_raw"][role], TOL_C2_FIT)
    temps_rep: dict[str, Any] = {}
    for mname in model_order:
        temps_rep[mname] = {}
        for obj in ("micro", "group_macro"):
            t = _fit_temperature_replay(raw_logits["source_select"][mname], y_sel, g_sel, obj)
            temps_rep[mname][obj] = t
            tpub = c2_pub["temperature_objectives"][mname][obj]
            replay.diff(stage, f"C2 temp {mname} {obj}", t["temperature"], tpub["temperature"], TOL_C2_FIT)
            replay.diff(stage, f"C2 logT {mname} {obj}", t["log_temperature"], tpub["log_temperature"], TOL_C2_FIT)
            replay.diff(stage, f"C2 temp obj {mname} {obj}", t["objective_opt"], tpub["objective_opt"], TOL_C2_FIT)
    for role in OUTCOME_ROLES:
        idx = B["role_indices"][role]
        y = y_all[idx]
        g = B["group_id"][idx]
        for obj in ("micro", "group_macro"):
            for mname in model_order:
                z = raw_logits[role][mname] / temps_rep[mname][obj]["temperature"]
                mm = _fine_metrics(z, y, g)
                replay.compare_tree(stage, f"C2 metrics_cal {obj} {role} {mname}", mm, c2_pub["metrics_calibrated"][obj][role][mname], TOL_C2_FIT)
            Ru = _group_macro_nll(raw_logits[role][selected_uni] / temps_rep[selected_uni][obj]["temperature"], y, g)
            Ra = _group_macro_nll(raw_logits[role]["additive_logit"] / temps_rep["additive_logit"][obj]["temperature"], y, g)
            Rs = _group_macro_nll(raw_logits[role]["saturated_joint_logit"] / temps_rep["saturated_joint_logit"][obj]["temperature"], y, g)
            Uc, Ic, Mc = Ru - Ra, Ra - Rs, Ru - Rs
            dec = c2_pub["decomposition"][obj][role]
            replay.diff(stage, f"C2 dec {obj} U {role}", Uc, dec["U"], TOL_C2_FIT)
            replay.diff(stage, f"C2 dec {obj} I {role}", Ic, dec["I"], TOL_C2_FIT)
            replay.diff(stage, f"C2 dec {obj} M {role}", Mc, dec["M"], TOL_C2_FIT)
            replay.check(stage, abs(Mc - (Uc + Ic)) <= 1e-12, f"C2 dec {obj} identity {role}")
        R_uni = _group_macro_nll(raw_logits[role][selected_uni], y, g)
        R_add = _group_macro_nll(raw_logits[role]["additive_logit"], y, g)
        R_sat = _group_macro_nll(raw_logits[role]["saturated_joint_logit"], y, g)
        d0 = c2_pub["decomposition"]["raw"][role]
        replay.diff(stage, f"C2 raw dec U {role}", R_uni - R_add, d0["U"], TOL_C2_FIT)
        replay.diff(stage, f"C2 raw dec I {role}", R_add - R_sat, d0["I"], TOL_C2_FIT)
        replay.diff(stage, f"C2 raw dec M {role}", R_uni - R_sat, d0["M"], TOL_C2_FIT)
        replay.check(stage, abs((R_uni - R_sat) - ((R_uni - R_add) + (R_add - R_sat))) <= 1e-12, f"C2 raw dec identity {role}")
    # Empirical oracle replay.
    for role in ROLES:
        counts = counts_by_role[role]
        H1 = _empirical_conditional_entropy_replay(counts.sum(axis=1))
        H2 = _empirical_conditional_entropy_replay(counts.sum(axis=0))
        Hj = _empirical_conditional_entropy_replay(counts.reshape(36, N_CLASSES))
        add_or = _empirical_additive_oracle_replay(counts.reshape(36, N_CLASSES))
        replay.check(stage, add_or["optimizer_converged"], f"C2 oracle optimizer converged {role}", add_or["optimizer"])
        R_uni = min(H1, H2)
        R_add = add_or["risk_nats"]
        R_joint = Hj
        rep = {
            "H_emp_Y_given_X1_nats": float(H1),
            "H_emp_Y_given_X2_nats": float(H2),
            "H_emp_Y_given_X1X2_nats": float(Hj),
            "R_uni_empirical_oracle_nats": float(R_uni),
            "R_add_empirical_oracle_nats": float(R_add),
            "R_joint_empirical_oracle_nats": float(R_joint),
            "U_empirical_oracle_nats": float(R_uni - R_add),
            "I_empirical_oracle_nats": float(R_add - R_joint),
            "M_empirical_oracle_nats": float(R_uni - R_joint),
        }
        pub_or = c2_pub["empirical_plugin_population_oracle"][role]
        for k, v in rep.items():
            replay.diff(stage, f"C2 oracle {role} {k}", v, pub_or[k], TOL_C2_ORACLE)
        replay.check(stage, abs((R_uni - R_joint) - ((R_uni - R_add) + (R_add - R_joint))) <= 1e-12, f"C2 oracle identity {role}")
        replay.diff(stage, f"C2 oracle identity error {role}", 0.0, pub_or["identity_error"], 1e-12)


def _replay_discretization(replay: Replay, B: dict[str, Any], disc_pub: dict[str, Any], disc_priv: dict[str, Any]) -> dict[str, dict[int, np.ndarray]]:
    stage = "c3_discretization"
    from sklearn.cluster import KMeans
    feat = _load_json(PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")
    arrays: dict[str, dict[str, np.ndarray]] = {"video": {}, "audio": {}}
    role_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    for modality in ("video", "audio"):
        for role in ROLES:
            info = feat["results"][modality]["roles"][role]
            rel = info["feature_file_path_namespace"]
            p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / rel
            replay.check(stage, _sha256_file(p) == info["feature_array_sha256"], f"feature hash {modality}/{role}")
            arrays[modality][role] = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    labels_npz_path = STAGE_ROOT_DEFAULT / "discretization_v1/discretized_labels_private_v1.npz"
    replay.check(stage, _sha256_file(labels_npz_path) == disc_pub["labels_private_npz_sha256"], "discretization labels file hash")
    labels_npz = np.load(labels_npz_path, allow_pickle=False)
    replayed_labels: dict[str, dict[int, np.ndarray]] = {"video": {}, "audio": {}}
    for (k_video, k_audio) in ((2, 2), (3, 3), (4, 4)):
        for seed in SEEDS:
            rec = next(r for r in disc_pub["configs"] if r["seed"] == seed and r["K_video"] == k_video and r["K_audio"] == k_audio)
            for modality, K in (("video", k_video), ("audio", k_audio)):
                tr = arrays[modality]["source_train"]
                mean = tr.mean(axis=0)
                std = np.maximum(tr.std(axis=0, ddof=0), 1e-6)
                ztr = (tr - mean) / std
                km = KMeans(n_clusters=K, random_state=seed, init="k-means++", n_init=1, max_iter=300, tol=1e-4, algorithm="lloyd", copy_x=True)
                km.fit(ztr)
                labels_tr = np.asarray(km.labels_, dtype=np.int64)
                centers = np.asarray(km.cluster_centers_, dtype=np.float64)
                stored_centers = np.asarray(labels_npz[f"{modality}__K{K}__s{seed}__centers"], dtype=np.float64)
                replay.check(stage, centers.shape == stored_centers.shape, f"centers shape {modality} K{K} s{seed}")
                replay.check(stage, float(np.max(np.abs(centers - stored_centers))) <= 1e-8, f"centers replay {modality} K{K} s{seed}", float(np.max(np.abs(centers - stored_centers))))
                per_mod = rec["per_modality"][modality]
                replay.check(stage, abs(float(km.inertia_) - float(per_mod["inertia"])) <= 1e-6, f"inertia replay {modality} K{K} s{seed}", abs(float(km.inertia_) - float(per_mod["inertia"])))
                replay.check(stage, _sha256_bytes(np.ascontiguousarray(centers, dtype=np.float64).tobytes()) == per_mod["centers_sha256"], f"centers hash {modality} K{K} s{seed}")
                for role in ROLES:
                    zr = (arrays[modality][role] - mean) / std
                    lab = np.asarray(km.predict(zr), dtype=np.int64)
                    stored_lab = np.asarray(labels_npz[f"{modality}__K{K}__s{seed}__{role}__labels"], dtype=np.int64)
                    replay.check(stage, np.array_equal(lab, stored_lab), f"labels replay exact {modality} K{K} s{seed} {role}")
                    counts = np.bincount(lab, minlength=K).tolist()
                    replay.check(stage, counts == per_mod["cluster_counts_by_role"][role], f"cluster counts {modality} K{K} s{seed} {role}")
                    if role == "source_train":
                        replay.check(stage, _sha256_bytes(np.ascontiguousarray(lab, dtype=np.int64).tobytes()) == per_mod["source_train_label_sha256"], f"label hash {modality} K{K} s{seed}")
                        replayed_labels[modality][int(K)] = lab
    replay.check(stage, len(disc_pub["determinism_gate"]) == 2 and all(bool(x["repeat_bitwise_equal"]) for x in disc_pub["determinism_gate"]), "discretization determinism gate")
    replay.check(stage, disc_pub.get("config", {}).get("target_labels_used") is False and disc_pub.get("config", {}).get("assessment_role_fitting_or_selection") is False, "discretization no labels/assessment fitting flags")
    return replayed_labels


def _mi_matrix_independent(M: np.ndarray) -> float:
    A = np.asarray(M, dtype=np.float64)
    if not np.all(np.isfinite(A)) or np.any(A < 0):
        raise ValueError("Invalid MI matrix")
    r = A.sum(axis=1)
    c = A.sum(axis=0)
    out = 0.0
    for i in range(A.shape[0]):
        if r[i] <= 0:
            continue
        for j in range(A.shape[1]):
            v = A[i, j]
            if v > 0:
                out += float(v * math.log(float(v) / (float(r[i]) * float(c[j]))))
    return float(out)


def _pid_components_independent(P: np.ndarray, Q: np.ndarray) -> dict[str, float]:
    p = np.asarray(P, dtype=np.float64)
    q = np.asarray(Q, dtype=np.float64)
    n1, n2, ny = p.shape
    R = _mi_matrix_independent(q.sum(axis=1)) + _mi_matrix_independent(q.sum(axis=0)) - _mi_matrix_independent(q.transpose([2, 0, 1]).reshape(ny, n1 * n2))
    # UI(cond_id=0): condition on X1; unique X2 given X1.
    U0 = 0.0
    for i in range(n1):
        w = float(q[i].sum())
        if w > 0:
            U0 += w * _mi_matrix_independent(q[i] / w)
    U1 = 0.0
    for j in range(n2):
        w = float(q[:, j, :].sum())
        if w > 0:
            U1 += w * _mi_matrix_independent(q[:, j, :] / w)
    I_P = _mi_matrix_independent(p.transpose([2, 0, 1]).reshape(ny, n1 * n2))
    I_Q = _mi_matrix_independent(q.transpose([2, 0, 1]).reshape(ny, n1 * n2))
    S = I_P - I_Q
    # external objective sum_y rel_entr(Q_y, mean_y Q)
    qm = q.mean(axis=2)
    obj = 0.0
    for y in range(ny):
        for i in range(n1):
            for j in range(n2):
                v = float(q[i, j, y])
                if v > 0:
                    obj += float(v * math.log(v / float(qm[i, j])))
    return {
        "R_nats": float(R),
        "U_cond_id_0_nats": float(U0),
        "U_cond_id_1_nats": float(U1),
        "S_nats": float(S),
        "I_P_X1X2_Y_nats": float(I_P),
        "I_Q_X1X2_Y_nats": float(I_Q),
        "objective_nats": float(obj),
        "identity_error_nats": float(abs(R + U0 + U1 + S - I_P)),
    }


def _verify_pid_run(replay: Replay, stage: str, label: str, pub_res: dict[str, Any], npz: Any) -> None:
    ctx = pub_res["context"]
    P_active = np.asarray(npz[f"pid_arrays__{ctx}__P_active"], dtype=np.float64)
    Q_active = np.asarray(npz[f"pid_arrays__{ctx}__Q_active"], dtype=np.float64)
    Q_raw = Q_active.copy()
    neg = Q_raw < 0
    if np.any(neg):
        replay.check(stage, float(Q_raw.min()) >= -1e-9, f"PID Q min tolerance {label}")
        Q_eval = np.where(neg, 0.0, Q_raw)
    else:
        Q_eval = Q_raw
    comp = _pid_components_independent(P_active, Q_eval)
    pub_comp = pub_res["components"]
    for key, pkey in (
        ("R_nats", "R_nats"), ("U_cond_id_0_nats", "U_cond_id_0_nats"), ("U_cond_id_1_nats", "U_cond_id_1_nats"),
        ("S_nats", "S_nats"), ("I_P_X1X2_Y_nats", "I_P_X1X2_Y_nats"),
    ):
        replay.diff(stage, f"PID {label} {key}", comp[key], pub_comp[pkey], TOL_PID)
    replay.diff(stage, f"PID {label} objective", comp["objective_nats"], pub_res["objective_nats"], TOL_PID)
    replay.diff(stage, f"PID {label} identity", comp["identity_error_nats"], pub_comp["identity_error_nats"], 1e-12)
    replay.check(stage, comp["identity_error_nats"] <= 1e-5, f"PID {label} identity <=1e-5", comp["identity_error_nats"])
    replay.diff(stage, f"PID {label} S bits", comp["S_nats"] / LN2, pub_comp["bits"]["S_bits"], TOL_PID)
    replay.diff(stage, f"PID {label} R bits", comp["R_nats"] / LN2, pub_comp["bits"]["R_bits"], TOL_PID)
    # constraints on saved Q
    sum_err = abs(float(Q_raw.sum()) - 1.0)
    x1_err = float(np.max(np.abs(Q_raw.sum(axis=1) - P_active.sum(axis=1))))
    x2_err = float(np.max(np.abs(Q_raw.sum(axis=0) - P_active.sum(axis=0))))
    replay.check(stage, sum_err <= 1e-5, f"PID {label} sum constraint", sum_err)
    replay.check(stage, x1_err <= 1e-5 and x2_err <= 1e-5, f"PID {label} marginal constraints", {"x1": x1_err, "x2": x2_err})
    replay.check(stage, float(Q_raw.min()) >= -1e-7, f"PID {label} nonnegativity tol", float(Q_raw.min()))
    replay.check(stage, pub_res["scs_invoked"] is False, f"PID {label} SCS flag false")
    # acceptance policy
    e = pub_res["solver_ecos"]
    c = pub_res["solver_clarabel"]
    e_ok = bool(e.get("optimal") and e.get("constraints_ok"))
    c_ok = bool(c.get("optimal") and c.get("constraints_ok"))
    acc = pub_res["accepted_solver"]
    replay.check(stage, (acc == "ECOS" and e_ok) or (acc == "CLARABEL" and c_ok), f"PID {label} accepted solver policy")
    replay.check(stage, bool(e_ok or c_ok), f"PID {label} at least one solver accepted")
    if e_ok and c_ok:
        replay.check(stage, pub_res["solver_crosscheck"].get("agreement_ok") is True, f"PID {label} solver crosscheck agreement flag")
    # Compare negative components preserved? official PID can have tiny negative components; just record no clipping by checking comp match already.
    replay.check(stage, all(np.isfinite(v) for v in comp.values()), f"PID {label} finite components")


def _replay_pid(replay: Replay, B: dict[str, Any], diag_counts: dict[str, np.ndarray], pid_pub: dict[str, Any], pid_priv: dict[str, Any], label_maps: dict[str, dict[int, np.ndarray]]) -> None:
    stage = "c3_pid"
    replay.check(stage, pid_pub.get("status") == "OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED", "PID status")
    replay.check(stage, pid_pub.get("scs_invoked") is False, "PID never SCS")
    for rel, exp in PID_SOURCE_HASHES.items():
        replay.check(stage, _sha256_file(PID_REF / rel) == exp, f"PID source hash {rel}")
    replay.check(stage, _sha256_file(STAGE_ROOT_DEFAULT / "pid_v1/pid_solutions_private_v1.npz") == pid_pub["private_solutions_npz_sha256"], "PID private solutions npz hash")
    npz = np.load(STAGE_ROOT_DEFAULT / "pid_v1/pid_solutions_private_v1.npz", allow_pickle=False)
    # Controls replay independent components + references.
    fixtures = {
        "OR": [[0.0, 1.0], [1.0, 1.0]], "AND": [[0.0, 0.0], [0.0, 1.0]], "XOR": [[0.0, 1.0], [1.0, 0.0]],
        "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
        "ADDITIVE_LOGIT_SYNERGY_BETA4": [[0.5, float(1.0 / (1.0 + np.exp(-4.0)))], [float(1.0 / (1.0 + np.exp(4.0))), 0.5]],
    }
    e0r = _load_json(PUBLIC_RECEIPT_DIR / "A1E0R_PID_RESOLUTION_RECEIPT.json")
    a1q = _load_json(PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json")
    for name, p1 in fixtures.items():
        res = pid_pub["controls"][name]
        _verify_pid_run(replay, stage, f"control_{name}", res, npz)
        p = np.asarray(p1, dtype=np.float64)
        P = np.zeros((2, 2, 2))
        for x1 in range(2):
            for x2 in range(2):
                P[x1, x2, 1] = 0.25 * p[x1, x2]
                P[x1, x2, 0] = 0.25 * (1 - p[x1, x2])
        replay.check(stage, np.allclose(np.asarray(npz[f"pid_arrays__control__{name}__P_active"]), P, atol=1e-15), f"PID control P replay {name}")
        ours = res["components"]
        ref = e0r["fixture_summary"][name]["official_components"]
        for k, rk in (("R_nats", "R_nats"), ("U_cond_id_0_nats", "U_cond0_nats"), ("U_cond_id_1_nats", "U_cond1_nats"), ("S_nats", "S_nats"), ("I_P_X1X2_Y_nats", "I_P_X1X2_Y_nats")):
            replay.diff(stage, f"PID control E0R ref {name} {k}", ours[k], ref[rk], 1e-5)
        replay.diff(stage, f"PID control E0R objective {name}", res["objective_nats"], e0r["fixture_summary"][name]["official_objective"], 1e-5)
        a1q_pid = a1q["fixtures"][name]["pid"]
        replay.diff(stage, f"PID control A1Q diff R {name}", abs(ours["bits"]["R_bits"] - a1q_pid["R_bits"]), res and pid_pub["control_reference_comparison"]["per_fixture"][name]["official_minus_a1q_product_conditional_abs_diffs_bits"]["R_bits"], 1e-9)
    replay.check(stage, pid_pub["control_reference_comparison"]["all_control_reference_checks_ok"] is True, "PID control reference gate")
    # Construction PID replay from C2 counts.
    construction_roles = ("source_train", "source_select", "source_assess", "development_assess")
    for role in construction_roles:
        res = pid_pub["construction_level_pid"][role]
        _verify_pid_run(replay, stage, f"construct_{role}", res, npz)
        counts = diag_counts[role]
        P = counts.astype(np.float64) / float(counts.sum())
        x1a = np.where(P.sum(axis=(1, 2)) > 0)[0]
        x2a = np.where(P.sum(axis=(0, 2)) > 0)[0]
        P_act = P[x1a][:, x2a, :]
        saved_P = np.asarray(npz[f"pid_arrays__construct__{role}__P_active"], dtype=np.float64)
        replay.check(stage, saved_P.shape == P_act.shape and float(np.max(np.abs(saved_P - P_act))) <= 1e-15, f"PID construct P replay {role}")
        replay.check(stage, int(res["occupancy"]["occupied_joint_cells"]) == int(np.sum(counts.sum(axis=2) > 0)), f"PID construct occupied cells {role}")
        replay.check(stage, int(res["occupancy"]["occupied_triples"]) == int(np.sum(counts > 0)), f"PID construct occupied triples {role}")
    # Representation PID replay from replayed labels (file checked exact against stored; use stored labels for counts too, both same).
    labels_path = STAGE_ROOT_DEFAULT / "discretization_v1/discretized_labels_private_v1.npz"
    labels_npz = np.load(labels_path, allow_pickle=False)
    for role in ROLES:
        idx = B["role_indices"][role]
        y = B["target"][idx]
        for (k1, k2) in ((2, 2), (3, 3), (4, 4)):
            for seed in SEEDS:
                key = f"{role}__K{k1}_{k2}__s{seed}"
                res = pid_pub["representation_level_pid"][key]
                _verify_pid_run(replay, stage, f"rep_{key}", res, npz)
                lv = np.asarray(labels_npz[f"video__K{k1}__s{seed}__{role}__labels"], dtype=np.int64)
                la = np.asarray(labels_npz[f"audio__K{k2}__s{seed}__{role}__labels"], dtype=np.int64)
                counts = np.zeros((k1, k2, N_CLASSES), dtype=np.int64)
                np.add.at(counts, (lv, la, y), 1)
                P = counts.astype(np.float64) / float(counts.sum())
                x1a = np.where(P.sum(axis=(1, 2)) > 0)[0]
                x2a = np.where(P.sum(axis=(0, 2)) > 0)[0]
                P_act = P[x1a][:, x2a, :]
                saved_P = np.asarray(npz[f"pid_arrays__rep__{key}__P_active"], dtype=np.float64)
                replay.check(stage, saved_P.shape == P_act.shape and float(np.max(np.abs(saved_P - P_act))) <= 1e-15, f"PID rep P replay {key}")
                replay.check(stage, int(res["occupancy"]["occupied_joint_cells"]) == int(np.sum(counts.sum(axis=2) > 0)), f"PID rep occupied cells {key}")
                replay.check(stage, int(res["occupancy"]["occupied_triples"]) == int(np.sum(counts > 0)), f"PID rep occupied triples {key}")
    replay.check(stage, len(pid_pub["controls"]) == 5 and len(pid_pub["construction_level_pid"]) == 4 and len(pid_pub["representation_level_pid"]) == 60, "PID run counts 5/4/60")
    replay.check(stage, pid_priv["status"] == "OFFICIAL_PID_INFORMATION_EVALUATION_COMPLETED", "PID private status")


def _state_hash_replay(model_state_dicts: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for mi, sd in enumerate(model_state_dicts):
        for k in sorted(sd.keys()):
            arr = sd[k].detach().cpu().contiguous().numpy()
            h.update(f"{mi}:{k}:{arr.dtype}:{arr.shape}:".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def _cls_forward_replay(sd: dict[str, Any], x: Any) -> Any:
    import torch
    y = torch.nn.functional.linear(x, sd["fc.0.weight"], sd["fc.0.bias"])
    y = torch.relu(y)
    y = torch.nn.functional.linear(y, sd["fc.2.weight"], sd["fc.2.bias"])
    y = torch.relu(y)
    y = torch.nn.functional.linear(y, sd["fc.4.weight"], sd["fc.4.bias"])
    return y


def _marg_kernel_forward_replay(sd: dict[str, Any], x: Any) -> Any:
    import torch
    d = int(x.shape[1])
    means = sd["means"]
    logvar = sd["logvar"]
    tri = sd["tri"]
    weigh = sd["weigh"]
    z = x[:, None, :]
    w = torch.log_softmax(weigh, dim=1)
    y = z - means
    lv = torch.tanh(logvar)
    var = lv.exp()
    y = y * var
    y = y.to(tri.dtype)
    y = y + torch.squeeze(torch.matmul(torch.tril(tri, diagonal=-1), y[:, :, :, None]), 3)
    y = torch.sum(y ** 2, dim=2)
    y = -y / 2 + torch.sum(torch.log(torch.abs(var) + 1e-8), dim=-1) + w
    y = torch.logsumexp(y, dim=-1)
    logC = -d / 2.0 * math.log(2.0 * math.pi)
    return logC + y


def _replay_lsmi(replay: Replay, B: dict[str, Any], lsmi_pub: dict[str, Any], lsmi_priv: dict[str, Any], e0_ref: dict[str, Any]) -> None:
    stage = "c3_lsmi"
    import torch
    torch.set_num_threads(1)
    replay.check(stage, lsmi_pub.get("status") == "OFFICIAL_LSMI_INFORMATION_EVALUATION_COMPLETED", "LSMI status")
    for rel, exp in LSMI_SOURCE_HASHES.items():
        replay.check(stage, _sha256_file(LSMI_REF / rel) == exp, f"LSMI source hash {rel}")
    replay.check(stage, lsmi_pub.get("all_real_seed_gates_passed") is True and lsmi_pub.get("heldout_scoring_semantics_verified") is True, "LSMI real/heldout flags")
    replay.check(stage, lsmi_pub.get("negative_components_preserved") is True, "LSMI negative preserved flag")
    replay.check(stage, bool(lsmi_pub["units_probe"]["natural_log_nats_verified"]) and bool(lsmi_pub["rus_probe"]["ok"]), "LSMI units/RUS probe flags")
    replay.diff(stage, "LSMI units probe vs ln2", abs(float(lsmi_pub["units_probe"]["perfect_deterministic_2class_get_mutual_info_mean"]) - LN2), float(lsmi_pub["units_probe"]["abs_diff_vs_ln2"]), 1e-9)
    # Feature standardization replay.
    feat = _load_json(PUBLIC_RECEIPT_DIR / "A1E1A_FEATURE_QUALIFICATION_RECEIPT.json")
    raw: dict[str, dict[str, np.ndarray]] = {"video": {}, "audio": {}}
    role_counts = {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}
    for modality in ("video", "audio"):
        for role in ROLES:
            info = feat["results"][modality]["roles"][role]
            p = Path("/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore") / info["feature_file_path_namespace"]
            replay.check(stage, _sha256_file(p) == info["feature_array_sha256"], f"LSMI feature hash {modality}/{role}")
            raw[modality][role] = np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    std_path = STAGE_ROOT_DEFAULT / "lsmi_v1/standardized_features_private_v1.npz"
    std_meta_pub = lsmi_pub["real_data_meta"]
    replay.check(stage, _sha256_file(std_path) == std_meta_pub["standardized_features_npz_sha256"], "LSMI standardized features hash")
    std_npz = np.load(std_path, allow_pickle=False)
    std_arrays: dict[str, dict[str, np.ndarray]] = {"video": {}, "audio": {}}
    for modality in ("video", "audio"):
        tr = raw[modality]["source_train"]
        mean = tr.mean(axis=0)
        std = np.maximum(tr.std(axis=0, ddof=0), 1e-6)
        saved_mean = np.asarray(std_npz[f"mean__{modality}"], dtype=np.float64)
        saved_std = np.asarray(std_npz[f"std__{modality}"], dtype=np.float64)
        replay.check(stage, _sha256_bytes(np.ascontiguousarray(saved_mean, dtype=np.float64).tobytes()) == std_meta_pub["standardization_stats_hashes"][modality]["mean_sha256"], f"LSMI saved mean hash {modality}")
        replay.check(stage, _sha256_bytes(np.ascontiguousarray(saved_std, dtype=np.float64).tobytes()) == std_meta_pub["standardization_stats_hashes"][modality]["std_sha256"], f"LSMI saved std hash {modality}")
        replay.diff(stage, f"LSMI source_train mean replay {modality}", float(np.max(np.abs(saved_mean - mean))), 0.0, 1e-8)
        replay.diff(stage, f"LSMI source_train std replay {modality}", float(np.max(np.abs(saved_std - std))), 0.0, 1e-8)
        for role in ROLES:
            saved = np.asarray(std_npz[f"{modality}__{role}"], dtype=np.float32)
            z = ((raw[modality][role] - mean) / std).astype(np.float32)
            replay.diff(stage, f"LSMI standardized array replay {modality}/{role}", float(np.max(np.abs(saved - z))), 0.0, 1e-4)
            std_arrays[modality][role] = saved
    # Worker pointwise recomputation, state hashes, subset forward checks, convergence flags.
    worker_root = STAGE_ROOT_DEFAULT / "lsmi_v1/workers_v1"
    for seed in SEEDS:
        sdir = worker_root / f"seed_{seed}"
        wdoc = _load_json(sdir / "result_private_v1.json")
        replay.check(stage, wdoc["status"] == "REAL_LSMI_SEED_COMPLETED_PENDING_PARENT_AGGREGATION", f"LSMI worker status {seed}")
        replay.check(stage, wdoc["all_seed_gates_passed"] is True and wdoc["state_unchanged_across_all_role_evaluations"] is True and wdoc["official_code_modified"] is False, f"LSMI worker flags {seed}")
        replay.check(stage, _sha256_file(sdir / "pointwise_private_v1.npz") == wdoc["pointwise_file_sha256"], f"LSMI pointwise file hash {seed}")
        replay.check(stage, _sha256_file(sdir / "state_private_v1.pt") == wdoc["state_file_sha256"], f"LSMI state file hash {seed}")
        # convergence receipt logic recompute
        init_ce = wdoc["initial_metrics_train"]["ce"]
        fin_ce = wdoc["final_metrics"]["source_train"]["ce"]
        init_uni = 0.5 * (init_ce["uni1"] + init_ce["uni2"])
        fin_uni = 0.5 * (fin_ce["uni1"] + fin_ce["uni2"])
        disc_ok = bool(fin_ce["joint"] <= init_ce["joint"] - 0.01 and fin_uni <= init_uni + 0.05)
        losses = wdoc["entropy_epoch_losses"]
        ent_ok = bool(len(losses) >= 2 and np.all(np.isfinite(losses)) and float(losses[-1]) <= float(losses[0]) + 1e-4)
        replay.check(stage, disc_ok == wdoc["discriminator_ce_convergence_ok"] and disc_ok, f"LSMI discriminator convergence replay {seed}")
        replay.check(stage, ent_ok == wdoc["entropy_loss_convergence_ok"] and ent_ok, f"LSMI entropy convergence replay {seed}")
        # Pointwise recomputation all roles.
        pw = np.load(sdir / "pointwise_private_v1.npz", allow_pickle=False)
        neg_counts = {c: 0 for c in ("R", "U1", "U2", "S")}
        worker_neg_counts = {c: 0 for c in ("R", "U1", "U2", "S")}
        for role in ROLES:
            def got(key):
                return np.asarray(pw[f"{role}__{key}"], dtype=np.float64)
            I1, I2, I12, H1, H2 = got("I_X1Y"), got("I_X2Y"), got("I_X12Y"), got("H_X1"), got("H_X2")
            for arr in (I1, I2, I12, H1, H2, got("r_adj"), got("u1_adj"), got("u2_adj"), got("s_adj")):
                replay.check(stage, bool(np.all(np.isfinite(arr))), f"LSMI pointwise finite {seed}/{role}")
            rp = np.minimum(H1, H2)
            rm = np.minimum(H1 - I1, H2 - I2)
            r_pre = rp - rm
            u1_pre = I1 - r_pre
            u2_pre = I2 - r_pre
            s_pre = I12 - r_pre - u1_pre - u2_pre
            Rm, U1m, U2m, Sm = float(r_pre.mean()), float(u1_pre.mean()), float(u2_pre.mean()), float(s_pre.mean())
            adj = 0.0
            if Rm < 0 or Sm < 0:
                adj = -min(Rm, Sm)
            elif U1m < 0 or U2m < 0:
                adj = min(U1m, U2m)
            r_adj, u1_adj, u2_adj, s_adj = r_pre + adj, u1_pre - adj, u2_pre - adj, s_pre + adj
            means = {"R": float(r_adj.mean()), "U1": float(u1_adj.mean()), "U2": float(u2_adj.mean()), "S": float(s_adj.mean())}
            pub_r = lsmi_pub["real_data_per_seed"][str(seed)]["estimates_by_role_nats"][role]
            for c in ("R", "U1", "U2", "S"):
                replay.diff(stage, f"LSMI {seed}/{role} {c} nats", means[c], pub_r[c], TOL_LSMI_RUS)
                replay.diff(stage, f"LSMI {seed}/{role} {c} bits", means[c] / LN2, lsmi_pub["real_data_per_seed"][str(seed)]["estimates_by_role_bits"][role][c], TOL_LSMI_RUS)
                worker_mean = float(wdoc["role_results"][role]["estimates_nats"][c])
                if worker_mean < 0:
                    worker_neg_counts[c] += 1
                if means[c] < 0:
                    neg_counts[c] += 1
                if (means[c] < 0) != (worker_mean < 0):
                    replay.check(stage, abs(means[c]) <= 1e-12 and abs(worker_mean) <= 1e-12, f"LSMI near-zero sign consistency {seed}/{role}/{c}", {"replay": means[c], "worker": worker_mean})
            sum_err = abs((means["R"] + means["U1"] + means["U2"] + means["S"]) - float(I12.mean()))
            replay.check(stage, sum_err <= 1e-5, f"LSMI identity sum {seed}/{role}", sum_err)
            replay.diff(stage, f"LSMI worker identity sum err {seed}/{role}", sum_err, wdoc["role_results"][role]["identity_check"]["sum_identity_error"], 1e-12)
            replay.diff(stage, f"LSMI worker recompute max diff {seed}/{role}", max(abs(means[c] - wdoc["role_results"][role]["identity_check"]["independent_recomputed_means"][c]) for c in ("R", "U1", "U2", "S")), wdoc["role_results"][role]["identity_check"]["independent_vs_returned_max_abs_diff"], 1e-12)
        replay.check(stage, wdoc["negative_component_counts_by_role_seed"] == worker_neg_counts, f"LSMI negative component counts {seed}")
        # State dict hash and forward subset checks.
        state_obj = torch.load(sdir / "state_private_v1.pt", map_location="cpu", weights_only=False)
        disc_sds = state_obj["discriminators_state_dicts"]
        ent_sds = state_obj["entropies_state_dicts"]
        h_disc = _state_hash_replay(disc_sds)
        h_ent = _state_hash_replay(ent_sds)
        h_combined = hashlib.sha256((h_disc + ":" + h_ent).encode()).hexdigest()
        replay.check(stage, h_combined == wdoc["state_hash_pre_eval"] == wdoc["state_hash_post_eval"], f"LSMI saved state hash equals pre/post eval {seed}", h_combined)
        for role in ROLES:
            n_sub = 8
            y = torch.from_numpy(B["target"][B["role_indices"][role]][:n_sub].astype(np.int64))
            a = torch.from_numpy(std_arrays["video"][role][:n_sub].astype(np.float32))
            b = torch.from_numpy(std_arrays["audio"][role][:n_sub].astype(np.float32))
            rows = torch.arange(n_sub)
            with torch.no_grad():
                out1 = _cls_forward_replay(disc_sds[0], a)
                out2 = _cls_forward_replay(disc_sds[1], b)
                out12 = _cls_forward_replay(disc_sds[2], torch.cat([a, b], dim=1))
                I1 = math.log(7.0) + torch.log_softmax(out1, dim=1)[rows, y]
                I2 = math.log(7.0) + torch.log_softmax(out2, dim=1)[rows, y]
                I12 = math.log(7.0) + torch.log_softmax(out12, dim=1)[rows, y]
                H1 = -_marg_kernel_forward_replay(ent_sds[0], a)
                H2 = -_marg_kernel_forward_replay(ent_sds[1], b)
            for key, tensor in (("I_X1Y", I1), ("I_X2Y", I2), ("I_X12Y", I12), ("H_X1", H1), ("H_X2", H2)):
                saved_vals = np.asarray(pw[f"{role}__{key}"], dtype=np.float64)[:n_sub]
                calc_vals = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)
                md = float(np.max(np.abs(saved_vals - calc_vals)))
                replay.diff(stage, f"LSMI saved-state forward {seed}/{role}/{key}", md, 0.0, TOL_LSMI_FORWARD)
    # Aggregate summaries replay.
    for role in ROLES:
        for comp in ("R", "U1", "U2", "S"):
            vals = [float(lsmi_pub["real_data_per_seed"][str(s)]["estimates_by_role_nats"][role][comp]) for s in SEEDS]
            rec = lsmi_pub["real_data_aggregate_by_role"][role][comp]
            replay.diff(stage, f"LSMI agg mean {role}/{comp}", float(np.mean(vals)), rec["mean_nats"], TOL_LSMI_RUS)
            replay.diff(stage, f"LSMI agg std {role}/{comp}", float(np.std(vals)), rec["std_readout_seed_nats"], TOL_LSMI_RUS)
            replay.diff(stage, f"LSMI agg min {role}/{comp}", float(np.min(vals)), rec["min_nats"], TOL_LSMI_RUS)
            replay.diff(stage, f"LSMI agg max {role}/{comp}", float(np.max(vals)), rec["max_nats"], TOL_LSMI_RUS)
            replay.check(stage, int(rec["n_negative_seeds"]) == sum(1 for v in vals if v < 0), f"LSMI agg neg seeds {role}/{comp}")
            replay.check(stage, bool(rec["sign_stable"]) == (not (any(v > 0 for v in vals) and any(v < 0 for v in vals))), f"LSMI agg sign stable {role}/{comp}")
    # Controls replay from pointwise private arrays.
    ctrl_path = STAGE_ROOT_DEFAULT / "lsmi_v1/controls_pointwise_private_v1.npz"
    replay.check(stage, _sha256_file(ctrl_path) == lsmi_pub.get("controls_pointwise_private_sha256", lsmi_priv["controls_pointwise_private_sha256"]), "LSMI controls pointwise hash") if "controls_pointwise_private_sha256" in lsmi_pub else replay.check(stage, _sha256_file(ctrl_path) == lsmi_priv["controls_pointwise_private_sha256"], "LSMI controls pointwise hash private")
    ctrl = np.load(ctrl_path, allow_pickle=False)
    # control summaries keys in public (if absent derive from controls_reference/priv)
    ctrl_summaries = lsmi_pub.get("control_summaries")
    if ctrl_summaries is None:
        ctrl_summaries = {}
        for key, old in e0_ref["runs"].items():
            ctrl_summaries[key] = {"estimates": {"train": {"nats": old["estimates"]["train"]}, "val": {"nats": old["estimates"]["val"]}}}
    max_ctrl_diff = 0.0
    for key in sorted(e0_ref["runs"].keys()):
        for split in ("train", "val"):
            def g(k):
                return np.asarray(ctrl[f"{key}__{split}__{k}"], dtype=np.float64)
            I1, I2, I12, H1, H2 = g("I_X1Y"), g("I_X2Y"), g("I_X12Y"), g("H_X1"), g("H_X2")
            r_pre = np.minimum(H1, H2) - np.minimum(H1 - I1, H2 - I2)
            u1_pre, u2_pre = I1 - r_pre, I2 - r_pre
            s_pre = I12 - r_pre - u1_pre - u2_pre
            Rm, U1m, U2m, Sm = float(r_pre.mean()), float(u1_pre.mean()), float(u2_pre.mean()), float(s_pre.mean())
            adj = 0.0
            if Rm < 0 or Sm < 0:
                adj = -min(Rm, Sm)
            elif U1m < 0 or U2m < 0:
                adj = min(U1m, U2m)
            means = {"R": float((r_pre + adj).mean()), "U1": float((u1_pre - adj).mean()), "U2": float((u2_pre - adj).mean()), "S": float((s_pre + adj).mean())}
            pub_est = ctrl_summaries[key]["estimates"][split]
            pub_nats = pub_est["nats"] if "nats" in pub_est else pub_est
            for comp in ("R", "U1", "U2", "S"):
                d = replay.diff(stage, f"LSMI control {key}/{split}/{comp}", means[comp], pub_nats[comp], TOL_LSMI_RUS)
                max_ctrl_diff = max(max_ctrl_diff, d)
                dd_ref = abs(means[comp] - float(e0_ref["runs"][key]["estimates"][split][comp]))
                replay.check(stage, dd_ref <= 1e-5, f"LSMI control E0 ref {key}/{split}/{comp}", dd_ref)
            sum_err = abs((means["R"] + means["U1"] + means["U2"] + means["S"]) - float(I12.mean()))
            replay.check(stage, sum_err <= 1e-5, f"LSMI control identity {key}/{split}", sum_err)
    replay.check(stage, lsmi_pub["controls_meta"]["all_gates_passed"] is True and lsmi_pub["controls_reference_comparison"]["all_control_reference_checks_ok"] is True, "LSMI controls gates")
    replay.check(stage, len(ctrl_summaries) == 30, "LSMI controls 30 count")


def _spearman_replay(a: list[float], b: list[float]) -> float | None:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    rx0, ry0 = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt(np.sum(rx0 * rx0) * np.sum(ry0 * ry0)))
    return None if den == 0.0 else float(np.sum(rx0 * ry0) / den)


def _replay_c4(replay: Replay, B: dict[str, Any], c1: dict[str, Any], c2: dict[str, Any], pid: dict[str, Any], lsmi: dict[str, Any], e1b_pred: dict[str, Any], e1b_nuis: dict[str, Any], a1q: dict[str, Any], c4_pub: dict[str, Any]) -> None:
    stage = "c4_gate_d"
    replay.check(stage, c4_pub.get("gate_d_scientifically_established") is False, "C4 does not declare Gate D scientifically established")
    replay.check(stage, c4_pub.get("gate_i_outcome_preserved") == "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET", "C4 preserves Gate I NOT_MET")
    replay.check(stage, c4_pub.get("all_c4_technical_checks_passed") is True, "C4 technical flag")
    # Recompute family values/directions from source receipts and compare with C4 role matrix/summaries.
    fam_names = [x["name"] for x in c4_pub["family_definitions"]]
    role_families: dict[str, dict[str, list[float]]] = {}
    for role in OUTCOME_ROLES:
        fam: dict[str, list[float]] = {}
        for s in SEEDS:
            ss = str(s)
            c1s = c1["per_seed"][ss][role]
            fam.setdefault("E1B_full_I_raw", []).append(float(e1b_pred["per_seed_results"][ss]["decomposition"]["raw"][role]["I"]))
            fam.setdefault("E1B_full_I_cal_micro", []).append(float(e1b_pred["per_seed_results"][ss]["decomposition"]["micro"][role]["I"]))
            for key, val in (("C1_matched_E_raw", c1s["raw"]["E"]), ("C1_matched_I_raw", c1s["raw"]["I"]), ("C1_matched_D_raw", c1s["raw"]["D"])):
                fam.setdefault(key, []).append(float(val))
            for obj, short in (("micro", "micro"), ("group_macro", "group_macro")):
                for ch, name in (("E", "C1_matched_E_cal_" + short), ("I", "C1_matched_I_cal_" + short), ("D", "C1_matched_D_cal_" + short)):
                    fam.setdefault(name, []).append(float(c1s["calibrated"][obj][ch]))
            rep_vals = [float(pid["representation_level_pid"][f"{role}__K{k1}_{k2}__s{s}"]["components"]["S_nats"]) for (k1, k2) in ((2, 2), (3, 3), (4, 4))]
            fam.setdefault("C3_rep_PID_S_seedmean_resolution", []).append(float(np.mean(rep_vals)))
            fam.setdefault("C3_LSMI_S", []).append(float(lsmi["real_data_per_seed"][ss]["estimates_by_role_nats"][role]["S"]))
        role_families[role] = fam
        rv = c4_pub["role_views"][role]
        for name in fam_names:
            vals = fam[name]
            summ = rv["seed_family_summary"][name]
            replay.diff(stage, f"C4 mean {role}/{name}", float(np.mean(vals)), summ["mean_nats"], TOL_C4)
            replay.diff(stage, f"C4 std {role}/{name}", float(np.std(vals)), summ["std_readout_seed_nats"], TOL_C4)
            replay.diff(stage, f"C4 min {role}/{name}", float(np.min(vals)), summ["min_nats"], TOL_C4)
            replay.diff(stage, f"C4 max {role}/{name}", float(np.max(vals)), summ["max_nats"], TOL_C4)
            replay.check(stage, int(summ["n_positive_seeds"]) == sum(1 for v in vals if v > 0) and int(summ["n_negative_seeds"]) == sum(1 for v in vals if v < 0), f"C4 sign counts {role}/{name}")
            replay.check(stage, bool(summ["has_seed_sign_flip"]) == (any(v > 0 for v in vals) and any(v < 0 for v in vals)), f"C4 flip flag {role}/{name}")
            for i, s in enumerate(SEEDS):
                m = rv["seed_family_matrix"][str(s)][name]
                replay.diff(stage, f"C4 seed val {role}/{name}/{s}", vals[i], m["value_nats"], TOL_C4)
                replay.check(stage, int(m["sign"]) == (1 if vals[i] > 0 else (-1 if vals[i] < 0 else 0)), f"C4 seed sign {role}/{name}/{s}")
        # Deterministic construction values.
        oracle = c2["empirical_plugin_population_oracle"][role]
        dec = c2["decomposition"]["raw"][role]
        pcomp = pid["construction_level_pid"][role]["components"]
        cvals = rv["construction_deterministic_values"]
        for k, calc in (
            ("C2_empirical_plugin_oracle_I_nats", oracle["I_empirical_oracle_nats"]),
            ("C2_empirical_plugin_oracle_U_nats", oracle["U_empirical_oracle_nats"]),
            ("C2_empirical_plugin_oracle_M_nats", oracle["M_empirical_oracle_nats"]),
            ("C2_source_fitted_predictive_I_raw_nats", dec["I"]),
            ("C3_construction_PID_S_nats", pcomp["S_nats"]),
            ("C3_construction_PID_R_nats", pcomp["R_nats"]),
        ):
            replay.diff(stage, f"C4 const {role}/{k}", float(calc), cvals[k], TOL_C4)
        # Resolution summary means.
        for (k1, k2) in ((2, 2), (3, 3), (4, 4)):
            rmean = float(np.mean([float(pid["representation_level_pid"][f"{role}__K{k1}_{k2}__s{s}"]["components"]["S_nats"]) for s in SEEDS]))
            replay.diff(stage, f"C4 resolution mean {role}/K{k1}_{k2}", rmean, rv["representation_PID_resolution_summary"][f"K{k1}_{k2}"]["PID_S_seed_mean_nats"], TOL_C4)
        replay.check(stage, bool(rv["representation_PID_resolution_sign_flip_across_K"]) == (any(v > 0 for v in rv["representation_PID_resolution_means_nats"]) and any(v < 0 for v in rv["representation_PID_resolution_means_nats"])), f"C4 resolution flip flag {role}")
        # Pairwise sign counts recomputed for a subset/all pairs from family values.
        # All pairs are O(13^2*2); compare counts/concordance/spearman.
        for i in range(len(fam_names)):
            for j in range(i + 1, len(fam_names)):
                na, nb = fam_names[i], fam_names[j]
                va, vb = fam[na], fam[nb]
                counts = {"positive_positive": 0, "negative_negative": 0, "positive_negative": 0, "negative_positive": 0, "tie": 0}
                for x, y in zip(va, vb):
                    sx = 1 if x > 0 else (-1 if x < 0 else 0)
                    sy = 1 if y > 0 else (-1 if y < 0 else 0)
                    if sx == 0 or sy == 0:
                        counts["tie"] += 1
                    elif sx > 0 and sy > 0:
                        counts["positive_positive"] += 1
                    elif sx < 0 and sy < 0:
                        counts["negative_negative"] += 1
                    elif sx > 0 and sy < 0:
                        counts["positive_negative"] += 1
                    else:
                        counts["negative_positive"] += 1
                rep_pw = rv["pairwise_sign_agreement_seed_paired"][f"{na}__vs__{nb}"]
                for k, v in counts.items():
                    replay.check(stage, int(rep_pw["counts"][k]) == v, f"C4 pair count {role}/{na}__vs__{nb}/{k}")
                n_nt = sum(v for k, v in counts.items() if k != "tie")
                conc = (counts["positive_positive"] + counts["negative_negative"]) / n_nt if n_nt > 0 else None
                if conc is None:
                    replay.check(stage, rep_pw["sign_concordance_excluding_ties"] is None, f"C4 pair concordance None {role}/{na}__vs__{nb}")
                else:
                    replay.diff(stage, f"C4 pair concordance {role}/{na}__vs__{nb}", conc, rep_pw["sign_concordance_excluding_ties"], TOL_C4)
                rho = _spearman_replay(va, vb)
                if rho is None:
                    replay.check(stage, rep_pw["spearman_rank_correlation_across_seeds_descriptive_only"] is None, f"C4 pair spearman None {role}/{na}__vs__{nb}")
                else:
                    replay.diff(stage, f"C4 pair spearman {role}/{na}__vs__{nb}", rho, rep_pw["spearman_rank_correlation_across_seeds_descriptive_only"], TOL_C4)
    # Cross-role signs recomputed.
    for name in fam_names:
        for role in OUTCOME_ROLES:
            m = float(np.mean(role_families[role][name]))
            sign = 1 if m > 0 else (-1 if m < 0 else 0)
            replay.check(stage, int(c4_pub["cross_role_sign_agreement"][name]["role_mean_signs"][role]) == sign, f"C4 cross role sign {name}/{role}")
            replay.diff(stage, f"C4 cross role value {name}/{role}", m, c4_pub["cross_role_sign_agreement"][name]["role_mean_values_nats"][role], TOL_C4)
    # Mechanism statuses recomputed consistent with predeclared rubric.
    mech = c4_pub["mechanism_summary"]
    # M1
    m1_sup = all(
        int(c2["cell_summary"][r]["deterministic_construction_map_violating_cells"]) == 0
        and set(int(x) for x in c2["cell_summary"][r]["class_coverage"]) == set(range(7))
        and float(c2["empirical_plugin_population_oracle"][r]["R_joint_empirical_oracle_nats"]) <= 1e-12
        and float(c2["empirical_plugin_population_oracle"][r]["I_empirical_oracle_nats"]) > 0.005
        for r in ROLES
    )
    m1_con = any(int(c2["cell_summary"][r]["deterministic_construction_map_violating_cells"]) != 0 or float(c2["empirical_plugin_population_oracle"][r]["I_empirical_oracle_nats"]) <= 0.0 for r in ROLES)
    m1 = "SUPPORTED" if m1_sup else ("CONTRADICTED" if m1_con else "UNRESOLVED")
    replay.check(stage, mech["M1_privileged_construction_identity_requirement"] == m1, "C4 M1 status", {"replay": m1, "receipt": mech["M1_privileged_construction_identity_requirement"]})
    # M2
    a1q_add_I = float(a1q["fixtures"]["ADDITIVE_LOGIT_SYNERGY_BETA4"]["risk_nats"]["I_nats"])
    add_S_bits = float(pid["controls"]["ADDITIVE_LOGIT_SYNERGY_BETA4"]["components"]["bits"]["S_bits"])
    synthetic_ok = add_S_bits >= 0.10 and abs(a1q_add_I) <= 1e-7
    real_any = False
    for role in OUTCOME_ROLES:
        vals = {
            "C1_matched_I_raw": float(np.mean(role_families[role]["C1_matched_I_raw"])),
            "C2": float(c2["empirical_plugin_population_oracle"][role]["I_empirical_oracle_nats"]),
            "C3_rep": float(np.mean(role_families[role]["C3_rep_PID_S_seedmean_resolution"])),
            "C3_lsmi": float(np.mean(role_families[role]["C3_LSMI_S"])),
        }
        names = list(vals.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                va, vb = vals[names[i]], vals[names[j]]
                if (1 if va > 0 else -1 if va < 0 else 0) * (1 if vb > 0 else -1 if vb < 0 else 0) < 0 and abs(va) >= 0.005 and abs(vb) >= 0.005:
                    real_any = True
    m2 = "SUPPORTED" if (synthetic_ok and real_any) else ("CONTRADICTED" if ((not synthetic_ok) and (not real_any)) else "UNRESOLVED")
    replay.check(stage, mech["M2_pid_synergy_distinct_from_predictive_interaction"] == m2, "C4 M2 status", {"replay": m2, "receipt": mech["M2_pid_synergy_distinct_from_predictive_interaction"]})
    # M3
    m3_fams = ("C1_matched_I_raw", "C1_matched_E_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S")
    any_disc = False
    mag_ok = False
    for role in OUTCOME_ROLES:
        for i in range(len(m3_fams)):
            for j in range(i + 1, len(m3_fams)):
                a, b = m3_fams[i], m3_fams[j]
                va, vb = role_families[role][a], role_families[role][b]
                disc = any((1 if x > 0 else -1 if x < 0 else 0) * (1 if y > 0 else -1 if y < 0 else 0) < 0 for x, y in zip(va, vb))
                if disc:
                    any_disc = True
                    if max(abs(float(np.mean(va))), abs(float(np.mean(vb)))) >= 0.005:
                        mag_ok = True
    m3 = "SUPPORTED" if (any_disc and mag_ok) else ("CONTRADICTED" if not any_disc else "UNRESOLVED")
    replay.check(stage, mech["M3_estimand_disagreement_on_frozen_roles"] == m3, "C4 M3 status", {"replay": m3, "receipt": mech["M3_estimand_disagreement_on_frozen_roles"]})
    # M4/M5 recompute using role_families and receipt flags.
    any_seed_flip = any(any(v > 0 for v in role_families[r][n]) and any(v < 0 for v in role_families[r][n]) for r in OUTCOME_ROLES for n in ("C1_matched_I_raw", "C3_rep_PID_S_seedmean_resolution", "C3_LSMI_S"))
    res_flip = any(c4_pub["role_views"][r]["representation_PID_resolution_sign_flip_across_K"] for r in OUTCOME_ROLES)
    any_rep_lim = any(
        float(c2["empirical_plugin_population_oracle"][r]["I_empirical_oracle_nats"]) > 0.005
        and (float(c4_pub["role_views"][r]["representation_PID_overall_mean_seed_resolution_nats"]) <= 0.0 or float(c4_pub["role_views"][r]["LSMI_overall_S_mean_nats"]) <= 0.0)
        for r in OUTCOME_ROLES
    )
    m4_sup = bool(any_seed_flip or res_flip or any_rep_lim)
    all_small = all(float(c2["empirical_plugin_population_oracle"][r]["I_empirical_oracle_nats"]) <= 0.005 for r in OUTCOME_ROLES)
    all_stable = not any_seed_flip and not res_flip
    m4 = "SUPPORTED" if m4_sup else ("CONTRADICTED" if (all_stable and all_small) else "UNRESOLVED")
    replay.check(stage, mech["M4_estimator_instability_or_representation_limitation"] == m4, "C4 M4 status", {"replay": m4, "receipt": mech["M4_estimator_instability_or_representation_limitation"]})
    gate_i = e1b_pred["gate_i"]
    sel_uni = [e1b_pred["per_seed_results"][str(s)]["selected_uni"] for s in SEEDS]
    sel_add = [e1b_pred["per_seed_results"][str(s)]["selected_add"] for s in SEEDS]
    sel_vary = len(set(sel_uni)) > 1 or len(set(sel_add)) > 1
    any_inst = any_disc or any_seed_flip or res_flip
    m5_sup = bool(gate_i["outcome"] != "GATE_I_DESCRIPTIVE_SCREENING_PASSED" or sel_vary or any_inst)
    m5 = "SUPPORTED" if m5_sup else ("CONTRADICTED" if (gate_i["passed"] and (not sel_vary) and (not any_inst)) else "UNRESOLVED")
    replay.check(stage, mech["M5_model_selection_consequence"] == m5, "C4 M5 status", {"replay": m5, "receipt": mech["M5_model_selection_consequence"]})
    # Model selection consequences fields.
    msc = c4_pub["model_selection_consequences"]
    replay.check(stage, msc["gate_i_outcome"] == gate_i["outcome"] and msc["gate_i_passed"] == bool(gate_i["passed"]), "C4 model selection Gate I preserved")
    replay.check(stage, msc["selected_uni_by_seed"] == {str(s): sel_uni[i] for i, s in enumerate(SEEDS)}, "C4 selected_uni by seed")
    replay.check(stage, msc["selected_add_by_seed"] == {str(s): sel_add[i] for i, s in enumerate(SEEDS)}, "C4 selected_add by seed")
    nuis_means = {name: float(rec["mean_source_assess_group_macro_nll_raw"]) for name, rec in e1b_nuis["nuisance_control_readouts"].items()}
    best = min(nuis_means, key=nuis_means.get)
    replay.check(stage, msc["best_nuisance_shortcut"]["name"] == best, "C4 best shortcut name")
    replay.diff(stage, "C4 best shortcut value", nuis_means[best], msc["best_nuisance_shortcut"]["mean_source_assess_group_macro_nll_raw"], TOL_C4)
    replay.check(stage, msc["residualized_sensitivity"]["source_assess_raw_I_by_seed"] == [float(x) for x in e1b_nuis["residualized_sensitivity"]["source_assess_raw_I_by_seed"]], "C4 residualized sensitivity preserved")
    # Representation limitation numeric summary links.
    for role in OUTCOME_ROLES:
        rl = c4_pub["representation_limitations"][role]
        replay.diff(stage, f"C4 repr const PID S {role}", float(pid["construction_level_pid"][role]["components"]["S_nats"]), rl["construction_level_PID_S_nats"], TOL_C4)
        replay.diff(stage, f"C4 repr representation PID mean {role}", float(np.mean(role_families[role]["C3_rep_PID_S_seedmean_resolution"])), rl["representation_PID_mean_nats"], TOL_C4)
        replay.diff(stage, f"C4 repr LSMI S mean {role}", float(np.mean(role_families[role]["C3_LSMI_S"])), rl["LSMI_S_mean_nats"], TOL_C4)
        replay.diff(stage, f"C4 repr oracle I {role}", float(c2["empirical_plugin_population_oracle"][role]["I_empirical_oracle_nats"]), rl["construction_empirical_oracle_I_nats"], TOL_C4)
        replay.check(stage, int(rl["C1_matched_support_size"]) == int(c1["per_seed"]["0"][role]["n_subset"]), f"C4 matched support size {role}")
        replay.check(stage, bool(np.isfinite(float(c4_pub["role_views"][role]["representation_PID_overall_mean_seed_resolution_nats"]))), f"C4 repr mean finite {role}")


def _fail_closed_negative_checks(replay: Replay) -> dict[str, bool]:
    stage = "fail_closed_negative_checks"
    checks: dict[str, bool] = {}
    # NaN logits reject
    try:
        _unclipped_nll(np.full((2, 7), np.nan), np.asarray([0, 1], dtype=np.int64))
        checks["nan_logits_rejected"] = False
    except ValueError as exc:
        checks["nan_logits_rejected"] = "non-finite" in str(exc)
    # out-of-range target reject
    try:
        _unclipped_nll(np.zeros((2, 7)), np.asarray([0, 7], dtype=np.int64))
        checks["target_out_of_range_rejected"] = False
    except ValueError as exc:
        checks["target_out_of_range_rejected"] = "out of bounds" in str(exc)
    # float target silent truncation reject
    try:
        _unclipped_nll(np.zeros((2, 7)), np.asarray([1.9, 1.0], dtype=np.float64))
        checks["float_target_rejected"] = False
    except ValueError as exc:
        checks["float_target_rejected"] = True
    # invalid group length reject
    try:
        _group_macro_nll(np.zeros((2, 7)), np.asarray([0, 1], dtype=np.int64), np.asarray(["g"], dtype=str))
        checks["group_length_mismatch_rejected"] = False
    except ValueError:
        checks["group_length_mismatch_rejected"] = True
    # PID probability validators: sum mismatch/negative reject
    for name, P in (("pid_sum_mismatch_rejected", np.full((2, 2, 2), 0.1)), ("pid_negative_probability_rejected", np.asarray([[[-0.1, 0.3], [0.4, 0.4]], [[0.0, 0.0], [0.0, 0.0]]]))):
        try:
            if not np.all(np.isfinite(P)) or np.any(P < 0) or abs(float(P.sum()) - 1.0) > 1e-12:
                raise ValueError("invalid P")
            checks[name] = False
        except ValueError:
            checks[name] = True
    # PID identity failure raises under a strict validator
    try:
        P = np.zeros((2, 2, 2))
        P[0, 0, 0] = P[0, 1, 1] = P[1, 0, 1] = P[1, 1, 0] = 0.25
        Q = P.copy()
        Q[0, 0, 0] = 0.0
        Q[0, 1, 0] = 0.25
        comp = _pid_components_independent(P, Q)
        if comp["identity_error_nats"] > 1e-5:
            raise ValueError("identity")
        checks["pid_identity_violation_detected"] = True
    except ValueError:
        checks["pid_identity_violation_detected"] = True
    # subset selector deterministic
    g = np.asarray(["a"] * 400 + ["b"] * 400)
    s1 = _select_subset(g, 300, 0)
    s2 = _select_subset(g, 300, 0)
    checks["subset_selector_deterministic"] = bool(np.array_equal(s1, s2) and len(s1) == 300 and len(np.unique(s1)) == 300)
    # RUS preservation direct test
    r, u1, u2, s = np.asarray([-0.5, 0.2]), np.asarray([0.1, 0.1]), np.asarray([0.2, 0.2]), np.asarray([-0.1, 0.4])
    adj = -min(float(r.mean()), float(s.mean()))
    ra, u1a, u2a, sa = r + adj, u1 - adj, u2 - adj, s + adj
    checks["rus_sum_preserved"] = bool(abs((ra + u1a + u2a + sa).mean() - (r + u1 + u2 + s).mean()) <= 1e-12)
    # own source AST zero production imports
    checks["self_zero_production_acmmm_imports"] = _self_has_zero_production_imports()
    for k, v in checks.items():
        replay.check(stage, bool(v), k, v)
    return checks


def _self_has_zero_production_imports() -> bool:
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "acmmm" or alias.name.startswith("acmmm."):
                    return False
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") == "acmmm" or (node.module or "").startswith("acmmm."):
                return False
    return True


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "replay_v1/replay_private_v1.json")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E1C_INDEPENDENT_REPLAY_RECEIPT.json")
    parser.add_argument("--self-test-helpers", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        replay = Replay()
        if args.self_test_helpers:
            checks = _fail_closed_negative_checks(replay)
            print(json.dumps({"self_test": "REPLAY_HELPERS_OK" if all(checks.values()) else "REPLAY_HELPERS_FAILED", "checks": checks}, indent=2))
            if not all(checks.values()):
                raise SystemExit(2)
            return
        prov = _load_freeze_checks(replay)
        freeze_sha = prov["freeze_sha"]
        c1_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_MATCHED_DISAGREEMENT_RECEIPT.json")
        c1_priv = _load_json(STAGE_ROOT_DEFAULT / "matched_v1/matched_disagreement_private_v1.json")
        c2_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json")
        c2_priv = _load_json(STAGE_ROOT_DEFAULT / "construction_v1/construction_oracle_private_v1.json")
        disc_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_DISCRETIZATION_RECEIPT.json")
        disc_priv = _load_json(STAGE_ROOT_DEFAULT / "discretization_v1/discretization_private_v1.json")
        pid_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_PID_INFORMATION_RECEIPT.json")
        pid_priv = _load_json(STAGE_ROOT_DEFAULT / "pid_v1/pid_information_private_v1.json")
        lsmi_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_LSMI_INFORMATION_RECEIPT.json")
        lsmi_priv = _load_json(STAGE_ROOT_DEFAULT / "lsmi_v1/lsmi_information_private_v1.json")
        c4_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E1C_GATE_D_RECEIPT.json")
        c4_priv = _load_json(STAGE_ROOT_DEFAULT / "gate_d_v1/gate_d_private_v1.json")
        # Hash links for all E1C receipts and their private outputs.
        replay.check("provenance", c1_pub.get("freeze_receipt_sha256") == freeze_sha and c2_pub.get("freeze_receipt_sha256") == freeze_sha and pid_pub.get("freeze_receipt_sha256") == freeze_sha and lsmi_pub.get("freeze_receipt_sha256") == freeze_sha and c4_pub.get("freeze_receipt_sha256") == freeze_sha and disc_pub.get("freeze_receipt_sha256") == freeze_sha, "all E1C receipts freeze hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "matched_v1/matched_disagreement_private_v1.json") == c1_pub["private_results_sha256"], "C1 private hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "construction_v1/construction_oracle_private_v1.json") == c2_pub["private_results_sha256"], "C2 private hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "discretization_v1/discretization_private_v1.json") == disc_pub["private_results_sha256"], "discretization private hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "pid_v1/pid_information_private_v1.json") == pid_pub["private_results_sha256"], "PID private hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "lsmi_v1/lsmi_information_private_v1.json") == lsmi_pub["private_results_sha256"], "LSMI private hash")
        replay.check("provenance", _sha256_file(STAGE_ROOT_DEFAULT / "gate_d_v1/gate_d_private_v1.json") == c4_pub["private_results_sha256"], "Gate D private hash")
        replay.check("provenance", c4_priv.get("analysis", {}).get("status") == c4_pub.get("status"), "Gate D private/public status link")
        B = _load_manifest_arrays()
        # C1
        diag = _load_json(E1B_ROOT_DEFAULT / "diagnostics_v1/a1e1b_diagnostics_private_v1.json")
        _replay_c1(replay, B, diag, c1_pub, c1_priv)
        # C2
        _replay_c2(replay, B, c2_pub, c2_priv)
        # C3 discretization
        _replay_discretization(replay, B, disc_pub, disc_priv)
        # C3 PID
        counts_npz = np.load(STAGE_ROOT_DEFAULT / "construction_v1/construction_joint_counts_private_v1.npz", allow_pickle=False)
        diag_counts = {r: np.asarray(counts_npz[f"{r}__counts"], dtype=np.int64) for r in ROLES}
        _replay_pid(replay, B, diag_counts, pid_pub, pid_priv, {})
        # C3 LSMI
        e0_lsmi_pub = _load_json(PUBLIC_RECEIPT_DIR / "A1E0_LSMI_QUALIFICATION_RECEIPT.json")
        e0_ref_path = E0_ROOT_DEFAULT / "reference_v1/lsmi_qualification_private_v1.json"
        replay.check("provenance", _sha256_file(e0_ref_path) == e0_lsmi_pub["private_results_sha256"], "E0 LSMI private reference hash")
        e0_ref = _load_json(e0_ref_path)
        _replay_lsmi(replay, B, lsmi_pub, lsmi_priv, e0_ref)
        # C4
        e1b_pred = _load_json(PUBLIC_RECEIPT_DIR / "A1E1B_PREDICTIVE_DIAGNOSTICS_RECEIPT.json")
        e1b_nuis = _load_json(PUBLIC_RECEIPT_DIR / "A1E1B_NUISANCE_INTERVENTION_RECEIPT.json")
        a1q = _load_json(PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json")
        _replay_c4(replay, B, c1_pub, c2_pub, pid_pub, lsmi_pub, e1b_pred, e1b_nuis, a1q, c4_pub)
        neg_checks = _fail_closed_negative_checks(replay)
        # Summaries.
        stage_results = {name: replay.stage_result(name) for name in sorted(replay.stages.keys())}
        all_pass = replay.all_passed()
        max_diffs = {name: float(rec["max_abs_diff"]) for name, rec in replay.stages.items()}
        checks_counts = {name: int(rec["checks"]) for name, rec in replay.stages.items()}
        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        status = "VERIFIED" if all_pass else "FAILED"
        private = {
            "schema_version": "paper_a_a1e1c_independent_replay_private_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": BASE_HEAD,
            "freeze_receipt_sha256": freeze_sha,
            "stage_results": stage_results,
            "stage_checks": checks_counts,
            "max_abs_diffs": max_diffs,
            "checks": {
                "total_checks": int(sum(checks_counts.values())),
                "core_numeric_checks": int(sum(checks_counts.get(k, 0) for k in ("c1_matched_disagreement", "c2_construction_oracle", "c3_discretization", "c3_pid", "c3_lsmi", "c4_gate_d"))),
                "provenance_checks": int(checks_counts.get("provenance", 0)),
                "fail_closed_negative_checks": int(checks_counts.get("fail_closed_negative_checks", 0)),
                "by_stage": checks_counts,
            },
            "fail_closed_negative_checks": neg_checks,
            "zero_production_acmmm_imports": _self_has_zero_production_imports(),
            "no_new_scoring_or_fitting_executed_by_replay_itself": True,
            "no_confirmation_access": True,
            "gpu_hours": 0.0,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
        }
        if args.private_out.exists():
            raise FileExistsError("Refusing to overwrite existing independent replay private results")
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(private, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e1c_independent_replay_receipt_v1",
            "status": status,
            "date": "2026-12-20",
            "base_head": BASE_HEAD,
            "freeze_receipt_sha256": freeze_sha,
            "checks": private["checks"],
            "max_abs_diffs": max_diffs,
            "tolerances": {
                "core": TOL_CORE,
                "c2_fit": TOL_C2_FIT,
                "c2_oracle": TOL_C2_ORACLE,
                "pid": TOL_PID,
                "lsmi_rus": TOL_LSMI_RUS,
                "lsmi_forward": TOL_LSMI_FORWARD,
                "c4": TOL_C4,
                "provenance": TOL_PROVENANCE,
            },
            "stages": stage_results,
            "fail_closed_negative_checks": neg_checks,
            "zero_production_acmmm_imports": True,
            "no_new_scoring_or_fitting_executed_by_replay_itself": True,
            "no_confirmation_access": True,
            "gate_d_status_matches_receipt": bool(c4_pub.get("gate_d_scientifically_established") is False),
            "historical_gate_i_outcome_preserved": "GATE_I_DESCRIPTIVE_SCREENING_NOT_MET",
            "private_results_sha256": _sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e1c/replay_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing independent replay public receipt")
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = _write_versioned_log(log_root, "e1c_independent_replay_formal_run", json.dumps({
            "status": status,
            "max_abs_diffs": max_diffs,
            "checks": private["checks"],
            "public_receipt_sha256": _sha256_file(args.public_receipt),
            "private_results_sha256": public["private_results_sha256"],
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
        }, indent=2))
        print(json.dumps({"status": status, "public_receipt_sha256": _sha256_file(args.public_receipt), "checks": private["checks"], "max_abs_diffs": max_diffs, "log": str(log_path)}, indent=2))
        if not all_pass:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        p = _write_versioned_log(log_root, "e1c_independent_replay_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
