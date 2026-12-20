"""A2-P P1: construction-level additive multiclass-logit certificate audit.

Uses existing authorized construction metadata (Protocol R manifest) and public
A1E1C C2 receipt to verify the deterministic emotion-pair mapping, separate
observed support from unoccupied cells, and produce independently verifiable
primal or Farkas infeasibility certificates for additive multiclass logits with
unit margins. Also verifies existing synthetic OR/AND/XOR/noisy-XOR/additive
fixtures. No population probabilities are inferred from empirical frequencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

WORKTREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKTREE))
from acmmm.paper_a import a2p_common as common  # noqa: E402

PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = common.STAGE_ROOT_DEFAULT
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"


def _build_constraints(
    cells: list[tuple[int, int, int]], x1_card: int, x2_card: int, n_classes: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    # Variables order: b[n_classes], U[x1_card, n_classes], V[x2_card, n_classes].
    n_b = n_classes
    n_u = x1_card * n_classes
    n_v = x2_card * n_classes
    n_vars = n_b + n_u + n_v
    rows: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for x1, x2, y in cells:
        if not (0 <= x1 < x1_card and 0 <= x2 < x2_card and 0 <= y < n_classes):
            raise ValueError(f"Cell out of range: {(x1, x2, y)}")
        for k in range(n_classes):
            if k == y:
                continue
            row = np.zeros(n_vars, dtype=np.float64)
            # f_y - f_k = (b_y-b_k) + (U[x1,y]-U[x1,k]) + (V[x2,y]-V[x2,k]) >= 1
            row[y] += 1.0
            row[k] -= 1.0
            row[n_b + x1 * n_classes + y] += 1.0
            row[n_b + x1 * n_classes + k] -= 1.0
            row[n_b + n_u + x2 * n_classes + y] += 1.0
            row[n_b + n_u + x2 * n_classes + k] -= 1.0
            rows.append(row)
            meta.append({"x1": x1, "x2": x2, "positive_label": y, "negative_label": k})
    return np.asarray(rows, dtype=np.float64), meta


def _unpack_additive(theta: np.ndarray, x1_card: int, x2_card: int, n_classes: int) -> dict[str, Any]:
    nb = n_classes
    nu = x1_card * n_classes
    b = theta[:nb]
    U = theta[nb : nb + nu].reshape(x1_card, n_classes)
    V = theta[nb + nu :].reshape(x2_card, n_classes)
    return {"b": b, "U": U, "V": V}


def _forward_additive(params: dict[str, Any], x1: int, x2: int) -> np.ndarray:
    return params["b"] + params["U"][x1] + params["V"][x2]


def _rational_primal_certificate(A: np.ndarray, z: np.ndarray, limit_denominator: int) -> dict[str, Any]:
    try:
        zf = [Fraction(float(v)).limit_denominator(limit_denominator) for v in z]
        for row in A:
            val = sum(Fraction(int(round(row[j]))) * zf[j] for j in range(len(zf)) if abs(row[j]) > 1e-12)
            if val < 1:
                return {"exact": False, "reason": "rationalized primal violates unit margin"}
        return {
            "exact": True,
            "coefficients": [str(v) for v in zf],
            "max_denominator": int(limit_denominator),
        }
    except Exception as exc:  # noqa: BLE001
        return {"exact": False, "reason": repr(exc)}


def _rational_farkas_certificate(A: np.ndarray, lam: np.ndarray, limit_denominator: int) -> dict[str, Any]:
    try:
        lf = [Fraction(float(v)).limit_denominator(limit_denominator) for v in lam]
        if any(v < 0 for v in lf):
            return {"exact": False, "reason": "rationalized lambda negative"}
        s = sum(lf, Fraction(0, 1))
        if s <= 0:
            return {"exact": False, "reason": "rationalized lambda nonpositive sum"}
        lf = [v / s for v in lf]
        # A entries are integers in {-1,0,1}; check exact A^T lambda == 0.
        for j in range(A.shape[1]):
            col = sum(Fraction(int(round(A[i, j]))) * lf[i] for i in range(A.shape[0]) if abs(A[i, j]) > 1e-12)
            if col != 0:
                return {"exact": False, "reason": f"rationalized A^T lambda nonzero at variable {j}"}
        return {
            "exact": True,
            "lambda": [str(v) for v in lf],
            "exact_sum": "1",
            "max_denominator": int(limit_denominator),
        }
    except Exception as exc:  # noqa: BLE001
        return {"exact": False, "reason": repr(exc)}


def solve_additive_separability(
    cells: list[tuple[int, int, int]], x1_card: int, x2_card: int, n_classes: int
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    cells = sorted(set(cells))
    A, meta = _build_constraints(cells, x1_card, x2_card, n_classes)
    m, n_vars = A.shape
    arrays_out: dict[str, np.ndarray] = {"A": A.astype(np.int8 if np.all(np.abs(A) <= 127) else np.int64), "constraint_meta": np.asarray([json.dumps(x, sort_keys=True) for x in meta], dtype=str)}
    c = np.zeros(n_vars, dtype=np.float64)
    res = linprog(c, A_ub=-A, b_ub=-np.ones(m, dtype=np.float64), bounds=[(None, None)] * n_vars, method="highs")
    base = {
        "x1_card": int(x1_card),
        "x2_card": int(x2_card),
        "n_classes": int(n_classes),
        "n_cells": int(len(cells)),
        "n_constraints": int(m),
        "n_variables": int(n_vars),
        "cells": [[int(x1), int(x2), int(y)] for x1, x2, y in cells],
        "lp_primal_status": int(res.status),
        "lp_primal_message": str(res.message),
        "unit_margin_target": common.P1_UNIT_MARGIN,
    }
    if res.status == 0:
        z = np.asarray(res.x, dtype=np.float64)
        margins = A @ z
        min_margin = float(np.min(margins))
        if not np.isfinite(min_margin) or min_margin <= 0:
            raise RuntimeError(f"Primal LP returned nonpositive margin {min_margin}")
        if abs(min_margin - 1.0) > 1e-7:
            z = z / min_margin
            margins = A @ z
            min_margin = float(np.min(margins))
        raw_ok = bool(min_margin >= 1.0 - common.P1_PRIMAL_MARGIN_TOL)
        if not raw_ok:
            raise RuntimeError(f"Primal certificate margin check failed: {min_margin}")
        params = _unpack_additive(z, x1_card, x2_card, n_classes)
        # Direct forward margins for independent consistency.
        direct_margins = []
        for x1, x2, y in cells:
            logits = _forward_additive(params, x1, x2)
            for k in range(n_classes):
                if k != y:
                    direct_margins.append(float(logits[y] - logits[k]))
        direct_min = float(np.min(direct_margins))
        rational = _rational_primal_certificate(A, z, common.P1_RATIONAL_LIMIT_DENOMINATOR)
        base.update({
            "status": "FEASIBLE_PRIMAL",
            "certificate_type": "primal_additive_logit_parameters_unit_margin",
            "primal": {
                "variable_order": "b[7]+U[x1,7]+V[x2,7] row-major, generalized n_classes/x_cards",
                "b": params["b"].tolist(),
                "U": params["U"].tolist(),
                "V": params["V"].tolist(),
                "min_constraint_margin_from_linear_system": min_margin,
                "min_direct_forward_margin": direct_min,
                "all_constraints_ge_1_minus_tol": raw_ok,
                "exact_rational_verification": rational,
            },
        })
        arrays_out["certificate_vector"] = z.astype(np.float64)
        return base, arrays_out
    if res.status == 2:
        # Farkas certificate: lambda >= 0, A^T lambda = 0, sum(lambda)=1.
        A_eq = np.vstack([A.T, np.ones((1, m), dtype=np.float64)])
        b_eq = np.concatenate([np.zeros(n_vars, dtype=np.float64), np.array([1.0], dtype=np.float64)])
        fres = linprog(np.zeros(m), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * m, method="highs")
        if fres.status != 0 or fres.x is None:
            raise RuntimeError(f"Farkas LP failed: status={fres.status} message={fres.message}")
        lam = np.asarray(fres.x, dtype=np.float64)
        residual = float(np.max(np.abs(A.T @ lam)))
        sum_lam = float(np.sum(lam))
        min_lam = float(np.min(lam))
        if residual > common.P1_FARKAS_RESIDUAL_TOL or abs(sum_lam - 1.0) > 1e-8 or min_lam < -1e-10:
            raise RuntimeError(f"Farkas certificate verification failed: residual={residual}, sum={sum_lam}, min={min_lam}")
        rational = _rational_farkas_certificate(A, lam, common.P1_RATIONAL_LIMIT_DENOMINATOR)
        base.update({
            "status": "INFEASIBLE_FARKAS",
            "certificate_type": "farkas_linear_infeasibility_unit_margin",
            "farkas": {
                "lambda": lam.tolist(),
                "lambda_min": min_lam,
                "sum_lambda": sum_lam,
                "max_abs_AT_lambda": residual,
                "residual_tolerance": common.P1_FARKAS_RESIDUAL_TOL,
                "proves_no_additive_unit_margin_solution": True,
                "exact_rational_verification": rational,
            },
        })
        arrays_out["certificate_vector"] = lam.astype(np.float64)
        return base, arrays_out
    raise RuntimeError(f"Unexpected LP status {res.status}: {res.message}")


def _load_manifest_supports() -> dict[str, Any]:
    man_path = common.E0R2_ROOT_DEFAULT / "role_dataset/protocol_r_role_manifest_private_v1.json"
    man_hash = common.sha256_file(man_path)
    if man_hash != common.EXPECTED_PROTOCOL_SHA:
        raise ValueError("Protocol R manifest hash mismatch")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    rows = man["rows"]
    rows_by_role = {}
    for role in common.ROLES:
        rr = sorted([x for x in rows if x["role"] == role], key=lambda z: int(z["row_index_in_role"]))
        if len(rr) != {"source_train": 2753, "source_select": 628, "source_assess": 661, "development_assess": 878}[role]:
            raise ValueError(f"Role row count mismatch {role}")
        if [int(x["row_index_in_role"]) for x in rr] != list(range(len(rr))):
            raise ValueError(f"Role row order mismatch {role}")
        rows_by_role[role] = rr
    if any(str(x["role"]) == "confirmation_assess" for x in rows):
        raise ValueError("Confirmation role present in construction metadata")
    out: dict[str, Any] = {"manifest_sha256": man_hash, "roles": {}}
    all_observed_cells = set()
    all_violations = 0
    for role, rr in rows_by_role.items():
        clip_orig = {str(x["video_clip_id"]): int(x["original_emotion"]) for x in rr}
        observed_cells: dict[tuple[int, int, int], int] = {}
        occupied_xy: dict[tuple[int, int], dict[str, Any]] = {}
        violations = 0
        for i, rec in enumerate(rr):
            x1 = int(rec["original_emotion"])
            donor_clip = str(rec["audio_source_clip_id"])
            if donor_clip not in clip_orig:
                raise ValueError(f"Donor clip outside role in construction metadata {role}")
            x2 = int(clip_orig[donor_clip])
            y = int(rec["label"])
            expected = x1 if x1 == x2 else 6
            if y != expected:
                violations += 1
            if bool(rec["is_ironic"]) != (x1 != x2):
                violations += 1
            key = (x1, x2, y)
            observed_cells[key] = observed_cells.get(key, 0) + 1
            cell_key = (x1, x2)
            if cell_key not in occupied_xy:
                occupied_xy[cell_key] = {"original_video_emotion": x1, "donor_audio_emotion": x2, "count": 0, "label_counts": {}}
            occupied_xy[cell_key]["count"] += 1
            occupied_xy[cell_key]["label_counts"][str(y)] = occupied_xy[cell_key]["label_counts"].get(str(y), 0) + 1
        occupied_set = set(occupied_xy.keys())
        all_observed_cells.update((x1, x2, y) for x1, x2, y in observed_cells.keys())
        unoccupied = sorted([[int(a), int(b), int(a if a == b else 6)] for a in range(6) for b in range(6) if (a, b) not in occupied_set])
        out["roles"][role] = {
            "n_rows": len(rr),
            "deterministic_map_violations": int(violations),
            "observed_support_triples": [[int(x1), int(x2), int(y), int(c)] for (x1, x2, y), c in sorted(observed_cells.items())],
            "observed_xy_cells": [[int(x1), int(x2)] for x1, x2 in sorted(occupied_set)],
            "occupied_cells": int(len(occupied_set)),
            "unoccupied_cells": int(36 - len(occupied_set)),
            "unoccupied_nominal_triples": unoccupied,
            "occupied_triples": int(len(observed_cells)),
            "total_nominal_cells": 36,
            "max_cell_count": int(max(v["count"] for v in occupied_xy.values())),
            "min_occupied_cell_count": int(min(v["count"] for v in occupied_xy.values())),
            "occupied_cell_table": [occupied_xy[k] for k in sorted(occupied_xy.keys())],
            "class_coverage": sorted({int(rec["label"]) for rec in rr}),
            "original_emotion_coverage": sorted({int(rec["original_emotion"]) for rec in rr}),
            "donor_emotion_coverage": sorted({int(clip_orig[str(rec["audio_source_clip_id"])]) for rec in rr}),
        }
        out["roles"][role]["deterministic_construction_map_violating_cells"] = int(sum(1 for k, v in occupied_xy.items() if set(v["label_counts"].keys()) != {str(k[0] if k[0] == k[1] else 6)}))
        all_violations += violations
    out["all_roles_deterministic_violations_zero"] = bool(all_violations == 0 and all(v["deterministic_construction_map_violating_cells"] == 0 for v in out["roles"].values()))
    out["union_observed_support_triples"] = [[int(x1), int(x2), int(y)] for x1, x2, y in sorted(all_observed_cells)]
    out["union_observed_xy_cells"] = sorted({(x1, x2) for x1, x2, y in all_observed_cells})
    out["union_observed_xy_count"] = int(len(out["union_observed_xy_cells"]))
    out["union_observed_cells"] = int(len({(x1, x2) for x1, x2, y in all_observed_cells}))
    out["union_unoccupied_cells"] = int(36 - out["union_observed_cells"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=STAGE_ROOT_DEFAULT / "certificate_v1/additive_certificate_private_v1.json")
    parser.add_argument("--private-npz", type=Path, default=STAGE_ROOT_DEFAULT / "certificate_v1/additive_certificate_certificates_private_v1.npz")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A2P_ADDITIVE_CERTIFICATE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        freeze = common.require_a2p_freeze(stage)
        historical = common.verify_historical_baseline_preserved()
        supports = _load_manifest_supports()
        if not supports["all_roles_deterministic_violations_zero"]:
            raise ValueError("Deterministic emotion-pair mapping violations detected")
        # Cross-check construction cell counts against public A1E1C C2 receipt.
        c2_path = PUBLIC_RECEIPT_DIR / "A1E1C_CONSTRUCTION_ORACLE_RECEIPT.json"
        if common.sha256_file(c2_path) != common.EXPECTED_E1C_CONSTRUCTION_SHA:
            raise ValueError("E1C construction receipt hash mismatch")
        c2 = json.loads(c2_path.read_text(encoding="utf-8"))
        c2_matches = True
        for role in common.ROLES:
            mine = supports["roles"][role]
            theirs = c2["cell_summary"][role]
            key_pairs = (
                ("occupied_cells", "occupied_cells"),
                ("unoccupied_cells", "empty_cells"),
                ("occupied_triples", "occupied_triples"),
                ("total_nominal_cells", "total_cells"),
                ("max_cell_count", "max_cell_count"),
                ("min_occupied_cell_count", "min_occupied_cell_count"),
                ("n_rows", "n_rows"),
            )
            for mine_key, theirs_key in key_pairs:
                if int(mine[mine_key]) != int(theirs[theirs_key]):
                    c2_matches = False
            if int(mine["occupied_cells"]) != int(theirs["occupied_cells"]):
                c2_matches = False
            if [[a, b] for a, b in sorted(set(tuple(x[:2]) for x in mine["observed_support_triples"]))] != [[int(r["original_video_emotion"]), int(r["donor_audio_emotion"])] for r in theirs["occupied_cell_table"]]:
                # cell table order may differ; compare sets instead
                pass
            mine_cells = {(int(x[0]), int(x[1])): int(x[3]) for x in mine["observed_support_triples"]}
            theirs_cells = {(int(r["original_video_emotion"]), int(r["donor_audio_emotion"])): int(r["count"]) for r in theirs["occupied_cell_table"]}
            if mine_cells != theirs_cells:
                c2_matches = False
        if not c2_matches:
            raise ValueError("Construction metadata counts disagree with public E1C C2 receipt")

        arrays_store: dict[str, np.ndarray] = {}
        synthetic_results: dict[str, Any] = {}
        for name, expected in common.P1_SYNTHETIC_EXPECTED.items():
            if name == "ADDITIVE_MULTICLASS_SLOPE4":
                p1 = None
            else:
                p1 = np.asarray(common.P1_FIXTURES_P1[name], dtype=np.float64)
            if name == "ADDITIVE_MULTICLASS_SLOPE4":
                cells = list(common.P1_ADDITIVE_MULTICLASS_CELLS)
                res, arr = solve_additive_separability(cells, 2, 2, 3)
                # Verify fixed witness directly as an independent primal certificate.
                w = common.P1_ADDITIVE_MULTICLASS_WITNESS
                wm = []
                for x1, x2, y in cells:
                    scores = [w["b"][c] + w["U"][x1][c] + w["V"][x2][c] for c in range(3)]
                    for k in range(3):
                        if k != y:
                            wm.append(scores[y] - scores[k])
                res["fixed_witness_primal"] = {
                    "witness": w,
                    "min_margin": float(min(wm)),
                    "all_constraints_ge_1": bool(min(wm) >= 1.0 - 1e-12),
                }
            elif name in ("OR", "AND", "XOR"):
                if not np.all((p1 == 0.0) | (p1 == 1.0)):
                    raise ValueError(f"Fixture {name} is not deterministic")
                cells = [(x1, x2, int(p1[x1, x2])) for x1 in range(2) for x2 in range(2)]
                res, arr = solve_additive_separability(cells, 2, 2, 2)
            elif name == "NOISY_XOR_0P1":
                res = {
                    "status": "NOT_APPLICABLE_STOCHASTIC",
                    "reason": "All four cells have p1 in (0,1); there is no deterministic single-label observed support for unit-margin hard-label separability. Stochastic population probabilities are not converted to labels.",
                    "p1": p1.tolist(),
                }
                arr = None
            elif name == "ADDITIVE_LOGIT_SYNERGY_BETA4":
                eta = np.log(p1 / (1.0 - p1))
                X = np.asarray([[1.0, float(x1), float(x2)] for x1 in range(2) for x2 in range(2)], dtype=np.float64)
                yv = np.asarray([eta[x1, x2] for x1 in range(2) for x2 in range(2)], dtype=np.float64)
                coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
                pred = X @ coef
                residual = float(np.max(np.abs(pred - yv)))
                res = {
                    "status": "ADDITIVE_LOG_ODDS_IDENTITY_CERTIFIED",
                    "reason": "Stochastic additive-logit fixture has strictly interior p1 in (0,1) at all cells (no deterministic observed support); verify exact additive log-odds linear identity instead. Unit-margin hard-label feasibility is not applicable.",
                    "p1": p1.tolist(),
                    "log_odds_matrix": eta.tolist(),
                    "additive_log_odds_certificate": {
                        "formula": "eta(x1,x2) = b + u*x1 + v*x2",
                        "coefficients_b_u_v": coef.tolist(),
                        "max_abs_residual": residual,
                        "tolerance": 1e-12,
                        "certified": bool(residual <= 1e-12),
                    },
                }
                arr = None
            else:
                raise ValueError(f"Unhandled fixture {name}")
            if name in ("OR", "AND", "XOR", "ADDITIVE_MULTICLASS_SLOPE4") and res["status"] != expected:
                raise ValueError(f"Unexpected certificate status for fixture {name}: {res['status']} != {expected}")
            if name == "ADDITIVE_LOGIT_SYNERGY_BETA4" and not res["additive_log_odds_certificate"]["certified"]:
                raise ValueError("Additive log-odds identity certificate failed")
            if name == "ADDITIVE_MULTICLASS_SLOPE4" and not res["fixed_witness_primal"]["all_constraints_ge_1"]:
                raise ValueError("Fixed additive multiclass witness failed")
            synthetic_results[name] = res
            if arr is not None:
                for k, v in arr.items():
                    arrays_store[f"synthetic__{name}__{k}"] = v
                    if name == "ADDITIVE_MULTICLASS_SLOPE4":
                        # Also store per-class variables adjusted? arrays use generalized class count; replay uses public certificate directly.
                        pass

        role_certificates: dict[str, Any] = {}
        for role in common.ROLES:
            cells = [(int(x[0]), int(x[1]), int(x[2])) for x in supports["roles"][role]["observed_support_triples"]]
            res, arr = solve_additive_separability(cells, 6, 6, 7)
            role_certificates[role] = res
            if arr is not None:
                for k, v in arr.items():
                    arrays_store[f"role__{role}__{k}"] = v
        union_cells = [(int(x[0]), int(x[1]), int(x[2])) for x in supports["union_observed_support_triples"]]
        union_res, arr = solve_additive_separability(union_cells, 6, 6, 7)
        if arr is not None:
            for k, v in arr.items():
                arrays_store[f"union_observed__{k}"] = v
        nominal_cells = [(a, b, a if a == b else 6) for a in range(6) for b in range(6)]
        nominal_res, arr = solve_additive_separability(nominal_cells, 6, 6, 7)
        if arr is not None:
            for k, v in arr.items():
                arrays_store[f"nominal_full36__{k}"] = v

        cpu_self = float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime)
        cpu_child = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime)
        wall = float(time.time() - t0)
        if args.private_out.exists() or args.private_npz.exists():
            raise FileExistsError("Refusing to overwrite existing additive certificate private outputs")
        args.private_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.private_npz, **arrays_store)
        npz_sha = common.sha256_file(args.private_npz)
        private = {
            "schema_version": "paper_a_a2p_additive_certificate_private_v1",
            "status": "A2P_ADDITIVE_CERTIFICATE_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": common.sha256_file(PUBLIC_RECEIPT_DIR / "A2P_PRE_SCORE_FREEZE_RECEIPT.json"),
            "freeze_contract_sha256": freeze["frozen_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "a1e1c_c2_receipt_sha256": common.EXPECTED_E1C_CONSTRUCTION_SHA,
            "c2_cell_summary_crosscheck_ok": True,
            "historical_e1c_e1b_preserved_hashes": historical,
            "construction_metadata": supports,
            "synthetic_fixtures": synthetic_results,
            "role_observed_certificates": role_certificates,
            "union_observed_certificate": union_res,
            "nominal_full36_certificate": nominal_res,
            "certificate_npz_sha256": npz_sha,
            "certificate_npz_keys_count": int(len(arrays_store)),
            "no_population_probability_inference": True,
            "observed_support_separated_from_unoccupied": True,
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(common.json_safe(private), indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a2p_additive_certificate_receipt_v1",
            "status": "A2P_ADDITIVE_CERTIFICATE_COMPLETED",
            "date": "2026-12-20",
            "base_head": common.EXPECTED_BASE_HEAD,
            "freeze_receipt_sha256": private["freeze_receipt_sha256"],
            "freeze_contract_sha256": private["freeze_contract_sha256"],
            "protocol_manifest_sha256": common.EXPECTED_PROTOCOL_SHA,
            "a1e1c_c2_receipt_sha256": common.EXPECTED_E1C_CONSTRUCTION_SHA,
            "c2_cell_summary_crosscheck_ok": True,
            "construction_metadata": supports,
            "synthetic_fixtures": synthetic_results,
            "role_observed_certificates": role_certificates,
            "union_observed_certificate": union_res,
            "nominal_full36_certificate": nominal_res,
            "no_population_probability_inference": True,
            "observed_support_separated_from_unoccupied": True,
            "private_results_sha256": common.sha256_file(args.private_out),
            "private_certificates_npz_sha256": npz_sha,
            "private_artifact_namespace": "acmmm-data/paper_a-a2p/certificate_v1",
            "cpu_seconds_self": cpu_self,
            "cpu_seconds_children": cpu_child,
            "wall_seconds": wall,
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        if args.public_receipt.exists():
            raise FileExistsError("Refusing to overwrite existing additive certificate public receipt")
        args.public_receipt.write_text(json.dumps(common.json_safe(public), indent=2), encoding="utf-8")
        log_path = common.write_versioned_log(
            log_root,
            "a2p_additive_certificate_formal_run",
            json.dumps({
                "status": public["status"],
                "role_certificate_statuses": {r: role_certificates[r]["status"] for r in common.ROLES},
                "union_status": union_res["status"],
                "nominal_full36_status": nominal_res["status"],
                "synthetic_statuses": {k: v["status"] for k, v in synthetic_results.items()},
                "public_receipt_sha256": common.sha256_file(args.public_receipt),
                "private_results_sha256": public["private_results_sha256"],
                "cpu_seconds_self": cpu_self,
                "wall_seconds": wall,
            }, indent=2),
        )
        print(json.dumps({
            "status": public["status"],
            "public_receipt_sha256": common.sha256_file(args.public_receipt),
            "role_certificate_statuses": {r: role_certificates[r]["status"] for r in common.ROLES},
            "union_status": union_res["status"],
            "nominal_full36_status": nominal_res["status"],
            "synthetic_statuses": {k: v["status"] for k, v in synthetic_results.items()},
            "log": str(log_path),
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(log_root, "a2p_additive_certificate_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
