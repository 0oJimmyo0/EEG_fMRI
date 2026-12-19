"""A1-E0 independent replay/verification. Imports no production acmmm modules.

Independently verifies:
- bounded acquisition identity/excluded files/license/receipt hashes;
- official PID Q constraints/objective/components/discrepancy vs A1-Q oracle;
- all LSMI run component identities from saved official pointwise arrays plus an
  independent re-execution of the representative OR/N64/seed0 official LSMI run;
- donor-graph metadata/CSV/graph/components/obstruction/sample-rate discrepancy;
- backbone smoke summary, checkpoint blocker, and independent re-forward output hashes.
Writes aggregate public-safe replay receipt; no production acmmm imports (AST-tested).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import math
import re
import struct
import sys
import time
import types
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

STAGE_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0"
)
PUBLIC_RECEIPT_DIR = Path(__file__).resolve().parents[2] / "acmmm/paper_a/receipts"
SYNIB_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/SynIB"
)
LSMI_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
A1Q_ORACLE_DEFAULT = PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
    return sha256_bytes(a.tobytes())


def write_versioned_log(log_dir: Path, base_name: str, text: str) -> Path:
    root = Path(log_dir)
    root.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        p = root / f"{base_name}__v{n:04d}.log"
        if not p.exists():
            with open(p, "x", encoding="utf-8") as f:
                f.write(text)
            return p
        n += 1


def _close_append(diffs: list[float], got: Any, stored: Any, tol: float, label: str) -> None:
    if isinstance(got, (str, bytes, bool)) or isinstance(stored, (str, bytes, bool)):
        if got != stored:
            diffs.append(float("inf"))
            raise ValueError(f"Mismatch {label}: {got!r} vs {stored!r}")
        diffs.append(0.0)
        return
    if not np.isfinite(float(got)) or not np.isfinite(float(stored)):
        raise ValueError(f"Non-finite replay value {label}")
    d = abs(float(got) - float(stored))
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Mismatch {label}: {got} vs {stored}, diff={d} tol={tol}")


def verify_acquisition(stage: Path, receipts_dir: Path, public_receipt_path: Path, checks: dict[str, Any], diffs: list[float]) -> None:
    pub = json.loads(public_receipt_path.read_text(encoding="utf-8"))
    pre_path = receipts_dir / "e0b_acquisition_preflight_v1.json"
    acq_path = receipts_dir / "e0b_acquisition_receipt_v1.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8"))
    acq = json.loads(acq_path.read_text(encoding="utf-8"))
    _close_append(diffs, sha256_file(pre_path), pub["preflight_receipt_sha256"], 0.0, "acq.preflight_sha")
    _close_append(diffs, sha256_file(acq_path), pub["acquisition_receipt_sha256"], 0.0, "acq.receipt_sha")
    if pub["status"] != "ACQUIRED_AND_IDENTITY_VERIFIED" or acq["status"] != "ACQUIRED_AND_IDENTITY_VERIFIED":
        raise ValueError("Acquisition status not verified")
    if pub["provider_pinned_revision"] != "1d4499518665cca57f93483d33f288614e040fdd":
        raise ValueError("Wrong provider revision")
    if "odbl" not in [t.lower() for t in pub["provider_license"].split()] and "ODbL" not in pub["provider_license"]:
        raise ValueError("ODbL license basis missing")
    if pub["test_parquet_acquired"] or pub["other_alpha_configs_acquired"]:
        raise ValueError("Excluded payload acquired")
    expected_files = {
        "alpha_1.0/train-00000-of-00002.parquet": (360_843_140, "bceadde2685db85ae7207c0ce2b8dda3633ead1a866001630f4a2487e986e332"),
        "alpha_1.0/train-00001-of-00002.parquet": (360_528_608, "325e605a6967b1d7a1557d73a944875b9fdf9dcd57d866ecc7026a8c4d8bc53e"),
        "alpha_1.0/validation-00000-of-00001.parquet": (162_546_448, "ee698b35aabc65647fb8d98201435b03e8cd41a0fd901e235e1a9d5a30a41c0f"),
    }
    total = 0
    dest = stage / "crema_d_irony_alpha_1.0"
    actual_files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    if actual_files != sorted(expected_files.keys()):
        raise ValueError(f"Destination files mismatch: {actual_files}")
    for rel, (exp_bytes, exp_sha) in expected_files.items():
        p = dest / rel
        if p.stat().st_size != exp_bytes or sha256_file(p) != exp_sha:
            raise ValueError(f"Acquired file identity mismatch {rel}")
        total += exp_bytes
    if total != 883_918_196 or pub["total_acquired_payload_bytes"] != total or pub["downloaded_this_run_bytes"] > 883_918_196:
        raise ValueError("Payload byte cap/total mismatch")
    checks["acquisition"] = {
        "passed": True,
        "n_files": len(expected_files),
        "total_bytes": total,
        "cap_bytes": 883_918_196,
        "test_excluded": True,
        "provider_revision": pub["provider_pinned_revision"],
        "license_basis": pub["provider_license"],
        "preflight_git_head": pre.get("git", {}).get("head"),
    }


def verify_pid(receipts_dir: Path, a1q_path: Path, checks: dict[str, Any], diffs: list[float]) -> None:
    pub = json.loads((receipts_dir / "A1E0_PID_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    a1q = json.loads(a1q_path.read_text(encoding="utf-8"))
    if not pub["core_qualification_passed"] or not all(pub["gates"][k] for k in (
        "source_hashes_verified", "official_solver_executed_all_fixtures", "constraints_ok_all",
        "component_identities_ok_all", "explicit_solver_status_and_objective_match",
        "independent_scipy_objective_matches_official_Q_within_1e-4",
    )):
        raise ValueError("PID core gates not passed")
    if not pub["gates"]["discrepancy_reported_not_repaired"] or pub["gates"]["a1q_oracle_agreement_within_1e-5"]:
        raise ValueError("PID discrepancy gate contract mismatch")

    def mi_nats(M: np.ndarray) -> float:
        M = np.asarray(M, dtype=np.float64)
        a = M.sum(axis=1)
        b = M.sum(axis=0)
        out = 0.0
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] > 0:
                    out += M[i, j] * np.log(M[i, j] / (a[i] * b[j]))
        return float(out)

    max_obj_diff = 0.0
    max_comp_diff = 0.0
    max_constraint = 0.0
    max_a1q_diff = 0.0
    for name, fx in pub["fixture_summary"].items():
        p1 = np.asarray([[0.0, 1.0], [1.0, 1.0]], dtype=np.float64)  # overwritten below from a1q
        # P is reconstructed from public fixture definition repeated here independently.
        FIX = {
            "OR": [[0.0, 1.0], [1.0, 1.0]],
            "AND": [[0.0, 0.0], [0.0, 1.0]],
            "XOR": [[0.0, 1.0], [1.0, 0.0]],
            "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
            "ADDITIVE_LOGIT_SYNERGY_BETA4": [[0.5, 1 / (1 + math.exp(-4.0))], [1 / (1 + math.exp(4.0)), 0.5]],
        }
        p = np.asarray(FIX[name], dtype=np.float64)
        P = np.zeros((2, 2, 2), dtype=np.float64)
        for x1 in range(2):
            for x2 in range(2):
                P[x1, x2, 1] = 0.25 * p[x1, x2]
                P[x1, x2, 0] = 0.25 * (1 - p[x1, x2])
        Q = np.asarray(fx["official_Q"], dtype=np.float64)
        if Q.shape != (2, 2, 2) or not np.all(np.isfinite(Q)):
            raise ValueError(f"Invalid official Q {name}")
        qavg = 0.5 * (Q[:, :, 0] + Q[:, :, 1])
        obj = 0.0
        for y in range(2):
            for a in range(2):
                for b in range(2):
                    qv = float(np.clip(Q[a, b, y], 1e-300, None))
                    obj += float(Q[a, b, y]) * math.log(qv / max(float(qavg[a, b]), 1e-300)) if Q[a, b, y] > 0 else 0.0
        _close_append(diffs, obj, fx["official_objective"], 1e-6, f"pid.{name}.objective")
        max_obj_diff = max(max_obj_diff, abs(obj - fx["official_objective"]))
        con_vals = {
            "sum": abs(float(Q.sum()) - 1.0),
            "min": float(Q.min()),
            "x1": float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1)))),
            "x2": float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0)))),
        }
        max_constraint = max(max_constraint, con_vals["sum"], con_vals["x1"], con_vals["x2"])
        if con_vals["sum"] > 1e-6 or con_vals["x1"] > 1e-6 or con_vals["x2"] > 1e-6 or con_vals["min"] < -1e-7:
            raise ValueError(f"PID constraint violation {name}: {con_vals}")
        ln2 = math.log(2.0)
        R = (mi_nats(Q.sum(axis=1)) + mi_nats(Q.sum(axis=0)) - mi_nats(Q.transpose([2, 0, 1]).reshape(2, 4))) / ln2
        # UI cond_id=0 conditions on x1; cond_id=1 on x2.
        def UI(cond_id: int) -> float:
            val = 0.0
            if cond_id == 0:
                J = Q.sum(axis=(1, 2))
                for i in range(2):
                    sl = Q[i, :, :]
                    if sl.sum() > 0:
                        val += mi_nats(sl / sl.sum()) * float(J[i])
            else:
                J = Q.sum(axis=(0, 2))
                for i in range(2):
                    sl = Q[:, i, :]
                    if sl.sum() > 0:
                        val += mi_nats(sl / sl.sum()) * float(J[i])
            return val / ln2

        U0 = UI(0)
        U1 = UI(1)
        S = (mi_nats(P.transpose([2, 0, 1]).reshape(2, 4)) - mi_nats(Q.transpose([2, 0, 1]).reshape(2, 4))) / ln2
        stored_comp = fx["component_identity"]["official_bits"]
        for key, got in (("R_bits", R), ("U_cond0_bits", U0), ("U_cond1_bits", U1), ("S_bits", S)):
            _close_append(diffs, got, stored_comp[key], 1e-5, f"pid.{name}.{key}")
            max_comp_diff = max(max_comp_diff, abs(got - stored_comp[key]))
        cfg = fx["component_identity"]
        _close_append(diffs, cfg["R_nats"] / ln2, stored_comp["R_bits"], 1e-4, f"pid.{name}.R_nats_bits")
        # A1-Q oracle agreement check must show preserved discrepancy.
        a1q_comp = fx["a1q_oracle_comparison"]
        if a1q_comp is not None:
            a1q_ref = a1q["fixtures"][name]["pid"]
            for key in ("R_bits", "U_cond0_bits", "U_cond1_bits", "S_bits"):
                _close_append(diffs, a1q_ref[key], a1q_comp["a1q_oracle_pid_bits"][key], 1e-12, f"pid.{name}.a1qref.{key}")
                _close_append(diffs, abs(stored_comp[key] - a1q_ref[key]), a1q_comp["abs_diffs_official_minus_a1q_bits"][key], 1e-9, f"pid.{name}.a1qdiff.{key}")
            max_a1q_diff = max(max_a1q_diff, max(a1q_comp["abs_diffs_official_minus_a1q_bits"].values()))
        assert fx["explicit_solver_cross_check"]["ECOS"]["optimal"]
        assert fx["explicit_solver_cross_check"]["CLARABEL"]["optimal"]
        assert fx["explicit_solver_cross_check"]["ECOS"]["objective_abs_diff_vs_official"] <= 1e-5
        assert fx["explicit_solver_cross_check"]["CLARABEL"]["objective_abs_diff_vs_official"] <= 1e-5
        assert fx["independent_scipy_objective"]["objective_ok"]
    if not pub["definition_discrepancy_detected"] or max_a1q_diff <= 1e-5:
        raise ValueError("PID A1-Q discrepancy not preserved")
    checks["pid_qualification"] = {
        "passed": True,
        "max_objective_abs_diff": max_obj_diff,
        "max_component_abs_diff_bits": max_comp_diff,
        "max_constraint_violation": max_constraint,
        "max_abs_diff_vs_a1q_oracle_bits": max_a1q_diff,
        "definition_discrepancy_detected": True,
    }


def _indep_rus(r: np.ndarray, u1: np.ndarray, u2: np.ndarray, s: np.ndarray):
    r = np.asarray(r, float); u1 = np.asarray(u1, float); u2 = np.asarray(u2, float); s = np.asarray(s, float)
    Rm, U1m, U2m, Sm = r.mean(), u1.mean(), u2.mean(), s.mean()
    adj = 0.0
    if Rm < 0 or Sm < 0:
        adj = -min(Rm, Sm)
    elif U1m < 0 or U2m < 0:
        adj = min(U1m, U2m)
    return r + adj, u1 - adj, u2 - adj, s + adj


def _independent_lsmi_pointwise(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    I1 = arrays["I_X1Y"]; I2 = arrays["I_X2Y"]; I12 = arrays["I_X12Y"]; H1 = arrays["H_X1"]; H2 = arrays["H_X2"]
    r = np.minimum(H1, H2) - np.minimum(H1 - I1, H2 - I2)
    u1 = I1 - r
    u2 = I2 - r
    s = I12 - r - u1 - u2
    ra, u1a, u2a, sa = _indep_rus(r, u1, u2, s)
    return {"R": float(ra.mean()), "U1": float(u1a.mean()), "U2": float(u2a.mean()), "S": float(sa.mean())}


def verify_lsmi(stage: Path, lsmi_root: Path, receipts_dir: Path, checks: dict[str, Any], diffs: list[float]) -> None:
    pub = json.loads((receipts_dir / "A1E0_LSMI_QUALIFICATION_RECEIPT.json").read_text(encoding="utf-8"))
    priv = json.loads((stage / "reference_v1/lsmi_qualification_private_v1.json").read_text(encoding="utf-8"))
    with np.load(stage / "reference_v1/lsmi_qualification_private_v1.npz") as z:
        npz = {k: z[k] for k in z.files}
    if not pub["all_gates_passed"] or not all(pub["gates"].values()):
        raise ValueError("LSMI receipt gates not passed")
    if not pub["environment"]["no_import_stub"] or not pub["environment"].get("hydra"):
        raise ValueError("LSMI real hydra not recorded")
    if priv["environment"]["hydra"] != pub["environment"]["hydra"]:
        raise ValueError("LSMI hydra provenance mismatch")
    _close_append(diffs, sha256_file(stage / "reference_v1/lsmi_qualification_private_v1.npz"), pub["private_npz_sha256"], 0.0, "lsmi.npz_sha")
    _close_append(diffs, sha256_file(stage / "reference_v1/lsmi_qualification_private_v1.json"), pub["private_results_sha256"], 0.0, "lsmi.json_sha")
    # Verify all 30 runs from saved pointwise official arrays.
    n_runs = 0
    max_comp_diff = 0.0
    max_sum_error = 0.0
    neg_count = 0
    for key, summary in pub["run_summaries"].items():
        n_runs += 1
        for split in ("train", "val"):
            arr = {p: npz[f"{key}__{split}__{p}"] for p in ("I_X1Y", "I_X2Y", "I_X12Y", "H_X1", "H_X2")}
            if any(not np.all(np.isfinite(v)) for v in arr.values()):
                raise ValueError(f"Non-finite pointwise arrays {key}.{split}")
            rec = _independent_lsmi_pointwise(arr)
            stored_est = summary["estimates"][split]
            for comp in ("R", "U1", "U2", "S"):
                _close_append(diffs, rec[comp], float(stored_est[comp]), 1e-5, f"lsmi.{key}.{split}.{comp}")
                max_comp_diff = max(max_comp_diff, abs(rec[comp] - float(stored_est[comp])))
                if float(rec[comp]) < 0.0:
                    neg_count += 1
            sum_err = abs(rec["R"] + rec["U1"] + rec["U2"] + rec["S"] - float(arr["I_X12Y"].mean()))
            max_sum_error = max(max_sum_error, sum_err)
            if sum_err > 1e-5:
                raise ValueError(f"LSMI sum identity error {key}.{split}: {sum_err}")
    if n_runs != 30:
        raise ValueError(f"Expected 30 LSMI runs, got {n_runs}")
    if neg_count != int(pub["negative_component_count"]):
        raise ValueError(f"Negative component count mismatch {neg_count} vs {pub['negative_component_count']}")
    det = pub["determinism"]
    if det["max_abs_diff"] > 1e-6 or not det["ok"]:
        raise ValueError("LSMI determinism failed")
    # Verify training convergence criteria conditions on stored per-run CE/training values.
    for key, s in pub["run_summaries"].items():
        init_joint = float(s["initial_joint_ce"]); final_joint = float(s["final_joint_ce"])
        init_uni = float(s["initial_unimodal_mean_ce"]); final_uni = float(s["final_unimodal_mean_ce"])
        losses = [float(x) for x in s["entropy_losses"]]
        if not (final_joint <= init_joint - 0.01 and final_uni <= init_uni + 0.05):
            raise ValueError(f"LSMI convergence gate failed {key}")
        if len(losses) < 2 or not np.all(np.isfinite(losses)) or losses[-1] > losses[0] + 1e-6:
            raise ValueError(f"LSMI entropy convergence failed {key}")
    # Independent representative official re-execution (OR, N=64, seed0) using installed real hydra.
    sys.path.insert(0, str(lsmi_root))
    import hydra  # noqa: F401
    import main_lsmi
    import utils
    if not hasattr(hydra, "__version__"):
        raise ValueError("Real hydra absent in replay env")
    if Path(main_lsmi.__file__).resolve() != (lsmi_root / "main_lsmi.py").resolve():
        raise ValueError("Wrong official main_lsmi module")
    torch.set_num_threads(1)
    p1 = [[0.0, 1.0], [1.0, 1.0]]
    def sample(n: int, seed: int):
        rng = np.random.default_rng(seed)
        x1 = rng.integers(0, 2, n); x2 = rng.integers(0, 2, n); u = rng.random(n)
        p = np.asarray(p1)[x1, x2]; y = (u < p).astype(np.int64)
        return np.stack([1 - x1, x1], 1).astype(np.float32), np.stack([1 - x2, x2], 1).astype(np.float32), y
    class CFG:
        pass
    cfg = CFG(); cfg.device = "cpu"; cfg.input_size_1 = 2; cfg.input_size_2 = 2; cfg.embed_size = 64
    cfg.n_classes = 2; cfg.batch_size = 32; cfg.num_epochs_discriminator = 30; cfg.num_epochs_entropy_estimator = 30; cfg.seed = 0
    def loader_for(a, b, y):
        ds = utils.feature_dataset(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(y))
        return torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    atr, btr, ytr = sample(64, 1000); av, bv, yv = sample(256, 2000)
    tr_loader = loader_for(atr, btr, ytr); va_loader = loader_for(av, bv, yv)
    # Use 0-epoch config.
    cfg0 = CFG(); cfg0.__dict__.update(cfg.__dict__); cfg0.num_epochs_discriminator = 0; cfg0.num_epochs_entropy_estimator = 0
    utils.setup_seed(0)
    init_models = main_lsmi.obtain_discriminator(cfg0, train_loader=tr_loader)
    crit = nn.CrossEntropyLoss()
    def ce_acc(models, loader):
        sums = {"uni1": 0.0, "uni2": 0.0, "joint": 0.0}; n = 0
        with torch.no_grad():
            for a, b, y in loader:
                y = y.long(); bs = len(y); n += bs
                outs = {"uni1": models[0](a), "uni2": models[1](b), "joint": models[2](torch.cat([a, b], 1))}
                for k, o in outs.items(): sums[k] += float(crit(o, y).item()) * bs
        return {k: v / n for k, v in sums.items()}
    init_ce = ce_acc(init_models, tr_loader)
    utils.setup_seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        disc = main_lsmi.obtain_discriminator(cfg, train_loader=tr_loader)
    final_ce = ce_acc(disc, tr_loader)
    # Production protocol also evaluated final train/val classification metrics before entropy estimator init;
    # DataLoader iterator creation consumes deterministic torch RNG, so replicate exact call order.
    _ = ce_acc(disc, va_loader)
    with contextlib.redirect_stdout(io.StringIO()):
        ent = main_lsmi.obtain_entropy_estimator(cfg, train_loader=tr_loader)
    for split, loader in (("train", tr_loader), ("val", va_loader)):
        with contextlib.redirect_stdout(io.StringIO()):
            R, U1, U2, S = main_lsmi.LSMI_estimation(loader, disc, ent, cfg=cfg)
        got = {"R": float(R.item()), "U1": float(U1.item()), "U2": float(U2.item()), "S": float(S.item())}
        stored = pub["run_summaries"]["OR__n64__s0"]["estimates"][split]
        for comp in ("R", "U1", "U2", "S"):
            _close_append(diffs, got[comp], float(stored[comp]), 1e-5, f"lsmi.reexec.OR__n64__s0.{split}.{comp}")
        # Also verify pointwise identity from saved NPZ matches public estimate; already done.
    summary0 = pub["run_summaries"]["OR__n64__s0"]
    _close_append(diffs, 0.5 * (init_ce["uni1"] + init_ce["uni2"]), float(summary0["initial_unimodal_mean_ce"]), 1e-5, "lsmi.reexec.init_unimodal_mean_ce")
    _close_append(diffs, init_ce["joint"], float(summary0["initial_joint_ce"]), 1e-5, "lsmi.reexec.init_joint_ce")
    _close_append(diffs, 0.5 * (final_ce["uni1"] + final_ce["uni2"]), float(summary0["final_unimodal_mean_ce"]), 1e-5, "lsmi.reexec.final_unimodal_mean_ce")
    _close_append(diffs, final_ce["joint"], float(summary0["final_joint_ce"]), 1e-5, "lsmi.reexec.final_joint_ce")
    checks["lsmi_qualification"] = {
        "passed": True,
        "n_runs": n_runs,
        "max_component_abs_diff": max_comp_diff,
        "max_sum_identity_error": max_sum_error,
        "negative_component_count": neg_count,
        "determinism_max_abs_diff": det["max_abs_diff"],
        "representative_reexecution": "OR__n64__s0 exact within 1e-5",
    }


def verify_donor_graph(stage: Path, receipts_dir: Path, checks: dict[str, Any], diffs: list[float]) -> None:
    pub = json.loads((receipts_dir / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json").read_text(encoding="utf-8"))
    csv_path = stage / "derived/authorized_development_metadata_private_v1.csv"
    _close_append(diffs, sha256_file(csv_path), pub["private_metadata_sha256"], 0.0, "donor.csv_sha")
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    if len(rows) != 4921:
        raise ValueError(f"CSV row count {len(rows)} != 4921")
    split_counts = Counter(r["file_split"] for r in rows)
    if split_counts["train"] != 4043 or split_counts["validation"] != 878:
        raise ValueError(f"Split counts mismatch: {split_counts}")
    if len({r["clip"] for r in rows}) != len(rows):
        raise ValueError("Duplicate clip in CSV")
    # Re-verify labels/donors/media metadata from CSV.
    clip_map = {r["clip"]: r for r in rows}
    label_errors = audio_rel_errors = donor_contradiction_errors = cross_split = 0
    sample_rate_set = {int(r["wav_sample_rate"]) for r in rows if r["wav_valid"].lower() == "true"}
    empty_frames = sum(1 for r in rows if int(r["frame_count"]) <= 0)
    for r in rows:
        orig = int(r["original_emotion"]); lab = int(r["label"]); ironic = int(r["is_ironic"])
        if ironic:
            if lab != 6 or r["donor_clip"] == "" or r["audio_clip"] != r["donor_clip"] or r["donor_clip"] == r["clip"]:
                audio_rel_errors += 1
            d = clip_map.get(r["donor_clip"])
            if d is None:
                audio_rel_errors += 1
            else:
                if d["file_split"] != r["file_split"]:
                    cross_split += 1
                allowed = {0: set(), 1: {2, 3, 4, 5}, 2: {1}, 3: {1}, 4: {1}, 5: {1}}[orig]
                if allowed and int(d["original_emotion"]) not in allowed:
                    donor_contradiction_errors += 1
                if not allowed and int(d["original_emotion"]) == orig:
                    donor_contradiction_errors += 1
        else:
            if lab != orig or r["audio_clip"] != r["clip"] or r["donor_clip"] != "":
                audio_rel_errors += 1
        if r["audio_path"] != r["audio_clip"]:
            audio_rel_errors += 1
    if label_errors or audio_rel_errors or donor_contradiction_errors or cross_split:
        raise ValueError(f"CSV metadata consistency failure: {label_errors},{audio_rel_errors},{donor_contradiction_errors},{cross_split}")
    if sample_rate_set != {16000} or pub["media_metadata"]["sample_rate_set"] != [16000]:
        raise ValueError("Sample rate discrepancy not preserved as 16000")
    if pub["media_metadata"]["metadata_declared_sampling_rate"] != 22050:
        raise ValueError("Metadata declared sample rate mismatch")
    if empty_frames != 1 or pub["media_metadata"]["missing_media"]["empty_frames"] != 1:
        raise ValueError("Empty-frame missingness count mismatch")
    # Reconstruct speaker-level components independently.
    graph_info = {}
    for split in ("train", "validation"):
        sub = [r for r in rows if r["file_split"] == split]
        nodes = sorted({r["video_speaker"] for r in sub})
        adj = {n: set() for n in nodes}
        for r in sub:
            a, b = r["video_speaker"], r["audio_speaker"]
            adj[a].add(b); adj[b].add(a)
        seen = set(); comps = []
        for n in nodes:
            if n in seen: continue
            q = deque([n]); seen.add(n); comp = []
            while q:
                u = q.popleft(); comp.append(u)
                for v in adj[u]:
                    if v not in seen: seen.add(v); q.append(v)
            comps.append(comp)
        graph_info[split] = {"n_speakers": len(nodes), "n_components": len(comps), "component_sizes": sorted([len(c) for c in comps], reverse=True)}
        if len(comps) != 1 or len(comps[0]) != len(nodes):
            raise ValueError(f"Expected single speaker component for {split}, got {graph_info[split]}")
    if graph_info["train"]["n_speakers"] != 63 or graph_info["validation"]["n_speakers"] != 14:
        raise ValueError("Speaker counts mismatch")
    if pub["partition_feasibility"]["partition_feasible_three_roles_7class_coverage"] is not False:
        raise ValueError("Partition obstruction not recorded")
    if not pub["partition_feasibility"]["obstruction_confirmed_single_component"]:
        raise ValueError("Single-component obstruction not confirmed")
    if pub["role_local_reconstruction_proposed_not_executed"]["executed"] is not False:
        raise ValueError("Role-local reconstruction must not be executed")
    if not all(k in pub["nuisance_control_specification"] for k in (
        "marginal_emotion_frequency", "speaker_donor_frequency", "duration", "frame_count", "audio_construction_artifacts"
    )):
        raise ValueError("Missing nuisance specification sections")
    checks["donor_graph_audit"] = {
        "passed": True,
        "rows": len(rows),
        "split_counts": dict(split_counts),
        "sample_rate_set": sorted(sample_rate_set),
        "metadata_declared_sampling_rate": 22050,
        "empty_frames_rows": empty_frames,
        "speaker_graph": graph_info,
        "partition_feasible": False,
        "obstruction_single_component_63_speakers": True,
        "role_local_reconstruction_executed": False,
    }


def verify_backbone(stage: Path, synib_root: Path, receipts_dir: Path, checks: dict[str, Any], diffs: list[float]) -> None:
    pub = json.loads((receipts_dir / "A1E0_BACKBONE_FIDELITY_RECEIPT.json").read_text(encoding="utf-8"))
    priv = json.loads((stage / "reference_v1/backbone_qualification_private_v1.json").read_text(encoding="utf-8"))
    _close_append(diffs, sha256_file(stage / "reference_v1/backbone_qualification_private_v1.json"), pub["private_results_sha256"], 0.0, "backbone.private_sha")
    for rel in (
        "src/synib/models/crema_d/crema_backbone_fusion_models.py",
        "src/synib/models/model_utils/backbone.py",
        "src/synib/models/model_utils/fusion_gates.py",
        "src/synib/models/vlm/synib_mask_model.py",
        "src/synib/mydatasets/Irony_Cremad/dataloader.py",
    ):
        _close_append(diffs, sha256_file(synib_root / rel), pub["source_hashes"][rel], 0.0, f"backbone.src.{rel}")
    if not pub["all_smoke_gates_passed"] or not all(pub["gates"].values()):
        raise ValueError("Backbone smoke gates not passed")
    ck = pub["pretrained_checkpoint_status"]
    if ck["status"] != "BLOCKED_MISSING_PRETRAINED_CHECKPOINTS" or ck["existing_compatible_weights_found"]:
        raise ValueError("Checkpoint blocker/absence mismatch")
    if ck["do_not_call_untrained_pretrained"] is not True or ck["source_only_training_protocol_proposal_not_executed"]["executed"] is not False:
        raise ValueError("Checkpoint block/untrained labeling violated")
    if pub["smoke_config"]["audio_sampling_rate_actual"] != [16000] or pub["smoke_config"]["target_sampling_rate_config"] != 22050:
        raise ValueError("Backbone smoke sample-rate discrepancy mismatch")
    if pub["weight_stats"]["Audio_ResNet"]["pretrained_weights_loaded"] or pub["weight_stats"]["Video_ResNet"]["pretrained_weights_loaded"]:
        raise ValueError("Untrained smoke claimed pretrained weights")
    # Independently reconstruct official preprocessing + untrained seed0 model forward and compare output hashes.
    import importlib
    # Install optional import stubs if absent (official logging/LoRA optional deps; no algorithm change).
    if importlib.util.find_spec("wandb") is None:
        m = types.ModuleType("wandb"); m.log = lambda *a, **k: None; m.init = lambda *a, **k: None; m.finish = lambda *a, **k: None; m.watch = lambda *a, **k: None
        sys.modules["wandb"] = m
    if importlib.util.find_spec("peft") is None:
        m = types.ModuleType("peft")
        class LoraConfig:
            def __init__(self, *a, **k): pass
        class TaskType: pass
        m.LoraConfig = LoraConfig; m.TaskType = TaskType; m.get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"] = m
    src = synib_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    base = src / "synib"
    for pkg, rel in (("synib", ""), ("synib.models", "models"), ("synib.models.model_utils", "models/model_utils"), ("synib.models.vlm", "models/vlm"), ("synib.models.crema_d", "models/crema_d")):
        p = base / rel if rel else base
        mod = types.ModuleType(pkg); mod.__path__ = [str(p)]; mod.__package__ = pkg
        sys.modules[pkg] = mod
    for mname in ("synib.models.model_utils.backbone", "synib.models.model_utils.fusion_gates", "synib.models.vlm.synib_mask_model", "synib.models.crema_d.crema_backbone_fusion_models"):
        sys.modules.pop(mname, None)
    crema = importlib.import_module("synib.models.crema_d.crema_backbone_fusion_models")
    if Path(crema.__file__).resolve() != (synib_root / "src/synib/models/crema_d/crema_backbone_fusion_models.py").resolve():
        raise ValueError("Wrong official crema model module")
    class Cfg(dict):
        __getattr__ = dict.__getitem__
    torch.set_num_threads(1)
    args_a = Cfg(d_model=512, num_classes=7, fc_inner=64, dropout=0.1, freeze_encoder=False)
    torch.manual_seed(0); model_a = crema.Audio_ResNet(args_a, []); model_a.eval()
    torch.manual_seed(0); model_v = crema.Video_ResNet(args_a, []); model_v.eval()
    # Verify actual initial state hashes match stored ones.
    def state_hash(model):
        h = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()):
            t = v.detach().cpu().contiguous(); h.update(k.encode()); h.update(str(tuple(t.shape)).encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
        return h.hexdigest()
    _close_append(diffs, state_hash(model_a), pub["init_state_hashes"]["audio_initial_sha256"], 0.0, "backbone.init.audio")
    _close_append(diffs, state_hash(model_v), pub["init_state_hashes"]["video_initial_sha256"], 0.0, "backbone.init.video")
    # Rebuild smoke inputs from private row list + parquet + official librosa/torchvision transforms.
    import pyarrow.parquet as pq
    from PIL import Image
    import torchvision.transforms as T
    from scipy.signal import resample_poly
    import librosa
    row_meta = priv["smoke_rows_private"]
    # Read metadata CSV for row values.
    meta_rows = {int(r["global_row_index"]): r for r in csv.DictReader(open(stage / "derived/authorized_development_metadata_private_v1.csv", newline="", encoding="utf-8"))}
    data_root = stage / "crema_d_irony_alpha_1.0"
    needed_by_file: dict[str, list[int]] = {}
    for rm in row_meta:
        needed_by_file.setdefault(rm["source_file"], []).append(int(rm["source_row_index"]))
    row_bytes: dict[str, dict[str, Any]] = {}
    for rel, needed_indices in needed_by_file.items():
        pf = pq.ParquetFile(data_root / rel); offset = 0; needed_set = set(needed_indices)
        for rg_idx in range(pf.metadata.num_row_groups):
            n_rg = pf.metadata.row_group(rg_idx).num_rows
            inter = sorted(i for i in needed_set if offset <= i < offset + n_rg)
            if inter:
                t = pf.read_row_group(rg_idx); pyd = t.to_pydict()
                for i in inter:
                    li = i - offset; clip = str(pyd["clip"][li])
                    row_bytes[clip] = {"audio": pyd["audio"][li]["bytes"], "frames": pyd["frames"][li]}
                del t, pyd
            offset += n_rg
    def parse_wav(wb):
        pos = 12; fmt = None; doff = dlen = None
        while pos + 8 <= len(wb):
            cid = wb[pos:pos+4]; clen = struct.unpack_from("<I", wb, pos+4)[0]; body = pos + 8
            if cid == b"fmt ":
                af, ch, sr, br, ba, bits = struct.unpack_from("<HHIIHH", wb, body); fmt = (af, ch, sr, bits, ba)
            elif cid == b"data":
                doff, dlen = body, clen; break
            pos = body + clen + (clen % 2)
        af, ch, sr, bits, ba = fmt
        usable = min(dlen, len(wb) - doff); n = usable // 2
        samples = np.frombuffer(wb[doff:doff+2*n], dtype="<i2").astype(np.float32) / 32768.0
        return samples, int(sr)
    val_tf = T.Compose([T.Resize((224, 224), antialias=True), T.ToTensor()])
    specs = []; videos = []
    for rm in row_meta:
        item = row_bytes[rm["clip"]]
        samples, sr_in = parse_wav(item["audio"])
        res = samples if sr_in == 22050 else resample_poly(samples, 22050, sr_in).astype(np.float32)
        tile = np.clip(np.tile(res, 3)[:22050 * 3].astype(np.float32), -1.0, 1.0)
        spec = np.log(np.abs(librosa.stft(tile, n_fft=512, hop_length=353)) + 1e-7).astype(np.float32)
        specs.append(torch.from_numpy(spec))
        images = torch.zeros((3, 3, 224, 224), dtype=torch.float32)
        for fi, fr in enumerate(item["frames"][:3]):
            with Image.open(io.BytesIO(fr["bytes"])) as im:
                images[fi] = val_tf(im.convert("RGB"))
        videos.append(torch.permute(images, (1, 0, 2, 3)))
    spec_batch = torch.stack(specs, 0); video_batch = torch.stack(videos, 0)
    with torch.no_grad():
        oa = model_a([spec_batch]); ov = model_v([spec_batch, video_batch])
    def flat(o):
        return {"preds": o["preds"]["combined"], "features": o["features"]["combined"], "nonaggr_features": o["nonaggr_features"]["combined"]}
    fa = flat(oa); fv = flat(ov)
    for k in ("preds", "features", "nonaggr_features"):
        _close_append(diffs, float(tensor_sha256(fa[k]) == pub["output_hashes"]["audio"][k]), 1.0, 0.0, f"backbone.reexec.audio.{k}_hash_match")
        _close_append(diffs, float(tensor_sha256(fv[k]) == pub["output_hashes"]["video"][k]), 1.0, 0.0, f"backbone.reexec.video.{k}_hash_match")
    if list(fa["features"].shape) != pub["expected_shapes"]["audio_features"] or list(fv["features"].shape) != pub["expected_shapes"]["video_features"]:
        raise ValueError("Backbone replay output shape mismatch")
    checks["backbone_qualification"] = {
        "passed": True,
        "checkpoint_blocked": True,
        "untrained_smoke_only": True,
        "source_parity_classification": pub["preprocessing"]["source_parity_classification"],
        "output_hash_reexecution_match": True,
        "initial_state_hash_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_DEFAULT)
    parser.add_argument("--receipts-dir", type=Path, default=PUBLIC_RECEIPT_DIR)
    parser.add_argument("--private-receipts", type=Path, default=None)
    parser.add_argument("--synib-root", type=Path, default=SYNIB_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_DEFAULT)
    parser.add_argument("--a1q-oracle-receipt", type=Path, default=A1Q_ORACLE_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=STAGE_DEFAULT / "logs_v1")
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_INDEPENDENT_REPLAY_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    private_receipts = Path(args.private_receipts) if args.private_receipts is not None else stage / "receipts"
    checks: dict[str, Any] = {}
    diffs: list[float] = []
    try:
        verify_acquisition(stage, private_receipts, Path(args.receipts_dir) / "A1E0_ACQUISITION_RECEIPT.json", checks, diffs)
        verify_pid(Path(args.receipts_dir), Path(args.a1q_oracle_receipt), checks, diffs)
        verify_lsmi(stage, Path(args.lsmi_root), Path(args.receipts_dir), checks, diffs)
        verify_donor_graph(stage, Path(args.receipts_dir), checks, diffs)
        verify_backbone(stage, Path(args.synib_root), Path(args.receipts_dir), checks, diffs)
        max_diff = float(max(diffs))
        if max_diff > 1e-4:
            raise ValueError(f"Independent replay tolerance exceeded: {max_diff}")
        receipt = {
            "schema_version": "paper_a_a1e0_independent_replay_receipt_v1",
            "status": "VERIFIED",
            "stages": checks,
            "n_value_checks": len(diffs),
            "max_abs_diff": max_diff,
            "all_stages_passed": bool(all(v["passed"] for v in checks.values())),
            "contract_sha256": sha256_file(Path(__file__).resolve().parents[2] / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
            "source_hashes": {
                "a1e0_acquisition_receipt": sha256_file(Path(args.receipts_dir) / "A1E0_ACQUISITION_RECEIPT.json"),
                "a1e0_pid_receipt": sha256_file(Path(args.receipts_dir) / "A1E0_PID_QUALIFICATION_RECEIPT.json"),
                "a1e0_lsmi_receipt": sha256_file(Path(args.receipts_dir) / "A1E0_LSMI_QUALIFICATION_RECEIPT.json"),
                "a1e0_donor_graph_receipt": sha256_file(Path(args.receipts_dir) / "A1E0_DONOR_GRAPH_AUDIT_RECEIPT.json"),
                "a1e0_backbone_receipt": sha256_file(Path(args.receipts_dir) / "A1E0_BACKBONE_FIDELITY_RECEIPT.json"),
            },
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            Path(args.log_root),
            "a1e0_independent_replay_formal_run",
            json.dumps({"status": "VERIFIED", "stages": {k: v["passed"] for k, v in checks.items()}, "n_value_checks": len(diffs), "max_abs_diff": max_diff, "elapsed_seconds": receipt["elapsed_seconds"]}, indent=2),
        )
        print(json.dumps({"status": "VERIFIED", "n_value_checks": len(diffs), "max_abs_diff": max_diff, "log": str(log_path)}, indent=2))
    except Exception:
        import traceback
        path = write_versioned_log(Path(args.log_root), "a1e0_independent_replay_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
