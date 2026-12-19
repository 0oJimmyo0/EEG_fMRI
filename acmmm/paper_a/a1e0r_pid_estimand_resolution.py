"""A1-E0R R0: official PID estimand resolution and objective derivation.

Run in isolated paper_a-a1e0/envs/pid_cvxpy environment. Calls pinned official
PID synthetic/rus.py unchanged on the five A1-Q fixtures, derives the official
mutual-information-minimization objective from source and numerically verifies
its algebraic equivalents, distinguishes it from the preserved A1-Q
conditional-independent maximum-joint-entropy coupling, independently verifies
component values, and verifies official PID/LSMI natural-log (nat) bases.
Does not overwrite A1-Q or A1-E0 receipts.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np
import scipy
import scs
from scipy.optimize import minimize
from scipy.special import rel_entr

WORKTREE = Path(__file__).resolve().parents[2]
PUBLIC_RECEIPT_DIR = WORKTREE / "acmmm/paper_a/receipts"
STAGE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0r"
)
LOG_ROOT_DEFAULT = STAGE_ROOT_DEFAULT / "logs_v1"
PRIVATE_OUT_DEFAULT = STAGE_ROOT_DEFAULT / "reference_v1/pid_resolution_private_v1.json"
PID_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/refs/PID"
)
LSMI_REF_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/til-refs/LSMI_Estimator"
)
LSMI_PYTHON_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1e0/envs/lsmi_hydra/bin/python"
)
PID_EXPECTED_HASHES = {
    "LICENSE": "f0c79bdaac2da9c99bb64c8662fb4b7f3e12aacc8e840f735a0a44e45a0357da",
    "README.md": "6974abecfe0ae4aa2b67a6a1ebf2195ca3185b0da7e86b1af855d7866988944d",
    "synthetic/rus.py": "03dc67829c8bca496370143d59459dc5cca9df1f5c7ee0e5b1e5d173e2d622d9",
    "bounds/bounds.py": "8b1865bb9915f77e10d69a07ea4979fef53507aa59c98dd50cf99e8b82418e82",
    "estimators/ce_alignment_information.py": "5b66e55dc4d1dea0f27144034afeef51b9217f2e1ebf74f9241130d6d84f7d36",
}
LSMI_EXPECTED_HASHES = {
    "README.md": "abe6acd718ffc048673b9bb6a519caf01b019c1ab751c2fa58241cb2717a2f9b",
    "requirements.txt": "9d0a4137e02fb61c5f240c8c62e6e4efafd8a6ba72b7590285f5cbfc7f69093c",
    "main_lsmi.py": "74218e5dffc6d1978ba1d267e7eb748da94e8f11e41cc05f9a22be3a20549431",
    "entropy_estimation.py": "c82de686a2d75a5546f1b92032edb7dbf61afe255a676252a6e6f0a8c2a3576b",
    "utils.py": "6dd7065cce443f325637b1419e5d03d92c646c650d0ec76b72ffd13328392ad4",
    "gaussian_data.py": "3431a08807a0d755fc9b65c26e493485a275b0c86e5e5f421aad509cbf0d3f5e",
}
FIXTURES = {
    "OR": [[0.0, 1.0], [1.0, 1.0]],
    "AND": [[0.0, 0.0], [0.0, 1.0]],
    "XOR": [[0.0, 1.0], [1.0, 0.0]],
    "NOISY_XOR_0P1": [[0.1, 0.9], [0.9, 0.1]],
    "ADDITIVE_LOGIT_SYNERGY_BETA4": [
        [0.5, float(1.0 / (1.0 + np.exp(-4.0)))],
        [float(1.0 / (1.0 + np.exp(4.0))), 0.5],
    ],
}
LN2 = float(np.log(2.0))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def distribution_from_p(p1: list[list[float]]) -> np.ndarray:
    p = np.asarray(p1, dtype=np.float64)
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in range(2):
        for x2 in range(2):
            P[x1, x2, 1] = 0.25 * p[x1, x2]
            P[x1, x2, 0] = 0.25 * (1.0 - p[x1, x2])
    return P


def mi_from_marginals(M: np.ndarray) -> float:
    """Independent natural-log mutual information of a 2-D joint matrix."""
    M = np.asarray(M, dtype=np.float64)
    a = M.sum(axis=1)
    b = M.sum(axis=0)
    out = 0.0
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0.0:
                out += float(M[i, j] * math.log(float(M[i, j]) / (float(a[i]) * float(b[j]))))
    return float(out)


def conditional_entropy_nats(M_cond: np.ndarray) -> float:
    """H(Y | C) from column/axis-last distribution shape (...,2) summing to 1 over y per context."""
    M = np.asarray(M_cond, dtype=np.float64)
    total = 0.0
    for idx in np.ndindex(M.shape[:-1]):
        p = M[idx]
        s = float(p.sum())
        if s <= 0.0:
            continue
        w = s  # joint weight of context
        q = p / s
        for py in q:
            if py > 0.0:
                total -= w * float(py) * math.log(float(py))
    return float(total)


def entropy_y_nats(M: np.ndarray) -> float:
    M = np.asarray(M, dtype=np.float64)
    py = M.sum(axis=(0, 1)) if M.ndim == 3 else M.sum()
    if M.ndim == 2:
        py = M.sum(axis=0)
    out = 0.0
    for p in np.atleast_1d(py):
        if p > 0.0:
            out -= float(p) * math.log(float(p))
    return float(out)


def official_implemented_objective(Q: np.ndarray) -> float:
    Qavg = 0.5 * (Q[:, :, 0] + Q[:, :, 1])
    return float(
        np.sum(rel_entr(Q[:, :, 0].reshape(-1), Qavg.reshape(-1)))
        + np.sum(rel_entr(Q[:, :, 1].reshape(-1), Qavg.reshape(-1)))
    )


def pid_components_from_Q(P: np.ndarray, Q: np.ndarray) -> dict[str, float]:
    R = mi_from_marginals(Q.sum(axis=1)) + mi_from_marginals(Q.sum(axis=0)) - mi_from_marginals(
        Q.transpose([2, 0, 1]).reshape(2, 4)
    )

    def ui(cond_id: int) -> float:
        val = 0.0
        if cond_id == 0:
            J = Q.sum(axis=(1, 2))
            for i in range(2):
                sl = Q[i, :, :]
                s = float(sl.sum())
                if s > 0.0:
                    val += mi_from_marginals(sl / s) * s
        else:
            J = Q.sum(axis=(0, 2))
            for i in range(2):
                sl = Q[:, i, :]
                s = float(sl.sum())
                if s > 0.0:
                    val += mi_from_marginals(sl / s) * s
        return float(val)

    U_cond0 = ui(0)  # condition on X1
    U_cond1 = ui(1)  # condition on X2
    I_P = mi_from_marginals(P.transpose([2, 0, 1]).reshape(2, 4))
    I_Q = mi_from_marginals(Q.transpose([2, 0, 1]).reshape(2, 4))
    S = I_P - I_Q
    return {
        "R_nats": float(R),
        "U_cond0_nats": float(U_cond0),
        "U_cond1_nats": float(U_cond1),
        "S_nats": float(S),
        "I_P_X1X2_Y_nats": float(I_P),
        "I_Q_X1X2_Y_nats": float(I_Q),
        "identity_error_nats": float(abs(R + U_cond0 + U_cond1 + S - I_P)),
    }


def conditional_independent_Q(P: np.ndarray) -> np.ndarray:
    """A1-Q preserved oracle Q: Q(x1,x2|y)=P(x1|y)P(x2|y), maxima of H(X1,X2,Y)."""
    Q = np.zeros_like(P)
    for y in range(2):
        py = float(P[:, :, y].sum())
        if py > 0.0:
            Q[:, :, y] = py * np.outer(P[:, :, y].sum(axis=1) / py, P[:, :, y].sum(axis=0) / py)
    return Q


def independent_scipy_solve(P: np.ndarray) -> dict[str, Any]:
    """Independent direct optimization of the official implemented objective."""
    Px1y = P.sum(axis=1)
    Px2y = P.sum(axis=0)

    def unpack(v: np.ndarray) -> np.ndarray:
        return v.reshape(2, 2, 2)

    def obj(v: np.ndarray) -> float:
        Q = unpack(v)
        qavg = 0.5 * (Q[:, :, 0] + Q[:, :, 1])
        val = 0.0
        for y in range(2):
            for x1 in range(2):
                for x2 in range(2):
                    q = max(float(Q[x1, x2, y]), 0.0)
                    avg = max(float(qavg[x1, x2]), 1e-300)
                    val += q * math.log(q / avg) if q > 0.0 else 0.0
        return float(val)

    cons = []
    for y in range(2):
        for x1 in range(2):
            cons.append({"type": "eq", "fun": (lambda v, y=y, x1=x1: float(np.sum(unpack(v)[x1, :, y]) - Px1y[x1, y]))})
    for y in range(2):
        cons.append({"type": "eq", "fun": (lambda v, y=y: float(np.sum(unpack(v)[:, 0, y]) - Px2y[0, y]))})
    Q0 = conditional_independent_Q(P)
    starts = [Q0.reshape(-1), np.full(8, 0.125)]
    best = None
    for s in starts:
        res = minimize(
            obj,
            s,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 8,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if np.isfinite(res.fun) and (best is None or float(res.fun) < float(best.fun)):
            best = res
    assert best is not None
    Q = unpack(best.x)
    return {
        "objective": float(best.fun),
        "success": bool(best.success),
        "message": str(best.message),
        "max_constraint_violation": float(max(abs(c["fun"](best.x)) for c in cons)),
        "Q": Q,
    }


def lsmi_log_base_probe(lsmi_root: Path, lsmi_python: Path) -> dict[str, Any]:
    """Run official LSMI get_mutual_info in its isolated env to verify natural-log base."""
    code = r'''
import sys, torch, numpy as np
sys.path.insert(0, %r)
import main_lsmi, utils
class C:
    pass
cfg = C(); cfg.device="cpu"; cfg.input_size_1=2; cfg.input_size_2=2; cfg.embed_size=8; cfg.n_classes=2; cfg.batch_size=2
class Perfect(torch.nn.Module):
    def forward(self, x):
        return torch.stack([100.0*x[:,0], 100.0*x[:,1]], dim=1)
class DS(torch.utils.data.Dataset):
    def __init__(self):
        self.a = torch.tensor([[1.0,0.0],[0.0,1.0]])
        self.b = self.a.clone()
        self.y = torch.tensor([0,1])
    def __len__(self): return 2
    def __getitem__(self, i): return self.a[i], self.b[i], self.y[i]
loader = torch.utils.data.DataLoader(DS(), batch_size=2, shuffle=False)
vals1 = main_lsmi.get_mutual_info(loader, Perfect(), modality="modality_1", cfg=cfg)
vals2 = main_lsmi.get_mutual_info(loader, Perfect(), modality="modality_2", cfg=cfg)
print(float(vals1[0].item()), float(vals2[0].item()))
''' % str(lsmi_root)
    env = dict(**__import__("os").environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    p = subprocess.run(
        [str(lsmi_python), "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    if p.returncode != 0:
        return {"ok": False, "returncode": p.returncode, "stderr": p.stderr[-2000:], "stdout": p.stdout[-1000:]}
    vals = [float(x) for x in p.stdout.strip().split()[-2:]]
    return {
        "ok": True,
        "values": vals,
        "expected_ln2": LN2,
        "max_abs_diff_vs_ln2": float(max(abs(v - LN2) for v in vals)),
        "not_one_bit": bool(all(abs(v - 1.0) > 0.1 for v in vals)),
        "log_base": "natural_log_nats",
        "source_evidence": "main_lsmi.get_mutual_info uses np.log(n_classes)+torch Softmax(...).log(); entropy_estimation.MargKernel uses np.log(2*pi) and exp/softmax; natural log => nats",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-root", type=Path, default=STAGE_ROOT_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=LOG_ROOT_DEFAULT)
    parser.add_argument("--pid-root", type=Path, default=PID_REF_DEFAULT)
    parser.add_argument("--lsmi-root", type=Path, default=LSMI_REF_DEFAULT)
    parser.add_argument("--lsmi-python", type=Path, default=LSMI_PYTHON_DEFAULT)
    parser.add_argument("--private-out", type=Path, default=PRIVATE_OUT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0R_PID_RESOLUTION_RECEIPT.json")
    parser.add_argument("--e0-pid-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1E0_PID_QUALIFICATION_RECEIPT.json")
    parser.add_argument("--a1q-oracle-receipt", type=Path, default=PUBLIC_RECEIPT_DIR / "A1Q_ORACLE_RECEIPT.json")
    args = parser.parse_args()
    t0 = time.time()
    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    try:
        pid_hashes = {}
        for rel, exp in PID_EXPECTED_HASHES.items():
            p = Path(args.pid_root) / rel
            got = sha256_file(p)
            pid_hashes[rel] = got
            if got != exp:
                raise ValueError(f"PID source hash mismatch {rel}: {got} != {exp}")
        lsmi_hashes = {}
        for rel, exp in LSMI_EXPECTED_HASHES.items():
            p = Path(args.lsmi_root) / rel
            got = sha256_file(p)
            lsmi_hashes[rel] = got
            if got != exp:
                raise ValueError(f"LSMI source hash mismatch {rel}: {got} != {exp}")
        sys.path.insert(0, str(Path(args.pid_root)))
        import synthetic.rus as rus  # official pinned code unchanged

        if Path(rus.__file__).resolve() != (Path(args.pid_root) / "synthetic/rus.py").resolve():
            raise RuntimeError(f"Wrong official rus module: {rus.__file__}")

        e0 = json.loads(Path(args.e0_pid_receipt).read_text(encoding="utf-8"))
        a1q = json.loads(Path(args.a1q_oracle_receipt).read_text(encoding="utf-8"))

        # Official PID log-base probe: deterministic binary uniform Y=X gives I=ln 2 nats.
        pid_probe_matrix = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float64)
        pid_probe_mi = float(rus.MI(pid_probe_matrix))
        pid_base_probe = {
            "square_mi_value": pid_probe_mi,
            "expected_ln2": LN2,
            "abs_diff_vs_ln2": float(abs(pid_probe_mi - LN2)),
            "not_one_bit": bool(abs(pid_probe_mi - 1.0) > 0.1),
            "log_base": "natural_log_nats",
            "source_evidence": "synthetic/rus.py MI uses scipy.special.rel_entr(P, outer) (natural log); get_measure returns nats without log2 conversion",
            "ok": bool(abs(pid_probe_mi - LN2) <= 1e-12 and abs(pid_probe_mi - 1.0) > 0.1),
        }
        lsmi_probe = lsmi_log_base_probe(Path(args.lsmi_root), Path(args.lsmi_python))
        if not lsmi_probe.get("ok") or lsmi_probe["max_abs_diff_vs_ln2"] > 1e-4 or not lsmi_probe["not_one_bit"]:
            raise ValueError(f"LSMI log-base probe failed: {lsmi_probe}")

        fixture_out: dict[str, Any] = {}
        all_obj_match = True
        all_equiv = True
        all_independent = True
        all_constraints = True
        all_a1q_preserved = True
        all_e0_preserved = True
        all_discrepancy = True
        for name, p1 in FIXTURES.items():
            P = distribution_from_p(p1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                Q = np.asarray(rus.solve_Q_new(P), dtype=np.float64)
                measure = rus.get_measure(P)
            if Q.shape != (2, 2, 2) or not np.all(np.isfinite(Q)):
                raise ValueError(f"Invalid official Q {name}")
            obj_q = official_implemented_objective(Q)
            # Independent components directly from Q/P.
            comp = pid_components_from_Q(P, Q)
            # Official get_measure values in nats (verify exact match).
            official_return_nats = {k: float(v) for k, v in measure.items()}
            # Official get_measure keys: redundancy, unique1 (UI cond_id=1 = U_cond1 on X2?), unique2 (cond_id=0), synergy
            # rus.UI(cond_id=0) conditions on X1 -> labels unique2; cond_id=1 -> unique1.
            official_map_match = bool(
                abs(official_return_nats["redundancy"] - comp["R_nats"]) <= 1e-6
                and abs(official_return_nats["unique2"] - comp["U_cond0_nats"]) <= 1e-6
                and abs(official_return_nats["unique1"] - comp["U_cond1_nats"]) <= 1e-6
                and abs(official_return_nats["synergy"] - comp["S_nats"]) <= 1e-6
            )
            all_obj_match = all_obj_match and official_map_match
            # Algebraic derivation checks.
            logY = float(np.log(2.0))
            H_Y_given_X_nats = conditional_entropy_nats(Q)  # Q[x1,x2,y] contexts (x1,x2), last y
            H_Y_nats = entropy_y_nats(Q)
            H_P_Y_nats = entropy_y_nats(P)
            I_Q_XY_nats = float(H_Y_nats - H_Y_given_X_nats)
            obj_identity_1 = float(logY - H_Y_given_X_nats)
            obj_identity_2 = float(I_Q_XY_nats + logY - H_P_Y_nats)
            deriv = {
                "final_entropy_log2": logY,
                "H_Q_Y_nats": H_Y_nats,
                "H_P_Y_nats": H_P_Y_nats,
                "H_Q_Y_given_X1X2_nats": H_Y_given_X_nats,
                "I_Q_X1X2_Y_nats": I_Q_XY_nats,
                "objective_logY_minus_H_Q_Y_given_X_nats": obj_identity_1,
                "objective_I_Q_plus_logY_minus_H_P_Y_nats": obj_identity_2,
                "abs_diff_identity_1": float(abs(obj_q - obj_identity_1)),
                "abs_diff_identity_2": float(abs(obj_q - obj_identity_2)),
                "H_Q_Y_equals_H_P_Y_abs_diff": float(abs(H_Y_nats - H_P_Y_nats)),
                "public_interpretation": "official code minimizes sum_y rel_entr(Q_y, mean_y Q_y) = log|Y| - H_Q(Y|X1,X2) = I_Q(X1,X2;Y) + (log|Y| - H_P(Y)); equivalent to mutual-information minimization over Q preserving P(X1,Y), P(X2,Y)",
            }
            equiv_ok = bool(
                deriv["abs_diff_identity_1"] <= 1e-6
                and deriv["abs_diff_identity_2"] <= 1e-6
                and deriv["H_Q_Y_equals_H_P_Y_abs_diff"] <= 1e-6
                and comp["identity_error_nats"] <= 1e-6
            )
            all_equiv = all_equiv and equiv_ok
            constraints = {
                "sum_error": float(abs(float(Q.sum()) - 1.0)),
                "min_entry": float(float(Q.min())),
                "x1_y_marginal_max_abs_error": float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1)))),
                "x2_y_marginal_max_abs_error": float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0)))),
            }
            c_ok = bool(
                constraints["sum_error"] <= 1e-6
                and constraints["min_entry"] >= -1e-7
                and constraints["x1_y_marginal_max_abs_error"] <= 1e-6
                and constraints["x2_y_marginal_max_abs_error"] <= 1e-6
            )
            all_constraints = all_constraints and c_ok
            # Independent direct solve of the official implemented objective.
            ind = independent_scipy_solve(P)
            ind_obj_diff = abs(float(ind["objective"]) - obj_q)
            ind_comp = pid_components_from_Q(P, ind["Q"])
            ind_comp_diff = max(
                abs(ind_comp[k] - comp[k])
                for k in ("R_nats", "U_cond0_nats", "U_cond1_nats", "S_nats")
            )
            ind_ok = bool(
                ind["max_constraint_violation"] <= 1e-5
                and ind_obj_diff <= 1e-4
                and ind_comp_diff <= 1e-4
            )
            all_independent = all_independent and ind_ok
            # A1-Q preserved conditional-independent Q and its official-objective value.
            Q_a1q = conditional_independent_Q(P)
            comp_a1q = pid_components_from_Q(P, Q_a1q)
            obj_a1q_under_official = official_implemented_objective(Q_a1q)
            a1q_receipt_pid = a1q["fixtures"][name]["pid"]
            a1q_bits = {k: comp_a1q[k] / LN2 for k in ("R_nats", "U_cond0_nats", "U_cond1_nats", "S_nats")}
            a1q_bits_receipt = {k: float(a1q_receipt_pid[k]) for k in ("R_bits", "U_cond0_bits", "U_cond1_bits", "S_bits")}
            a1q_diff = max(
                abs(a1q_bits["R_nats"] - a1q_bits_receipt["R_bits"]),
                abs(a1q_bits["U_cond0_nats"] - a1q_bits_receipt["U_cond0_bits"]),
                abs(a1q_bits["U_cond1_nats"] - a1q_bits_receipt["U_cond1_bits"]),
                abs(a1q_bits["S_nats"] - a1q_bits_receipt["S_bits"]),
            )
            a1q_ok = bool(a1q_diff <= 1e-6 and obj_a1q_under_official >= obj_q - 1e-6)
            all_a1q_preserved = all_a1q_preserved and a1q_ok
            # E0 preserved official bits values.
            e0_bits = e0["fixture_summary"][name]["component_identity"]["official_bits"]
            e0_diff = max(
                abs(comp["R_nats"] / LN2 - float(e0_bits["R_bits"])),
                abs(comp["U_cond0_nats"] / LN2 - float(e0_bits["U_cond0_bits"])),
                abs(comp["U_cond1_nats"] / LN2 - float(e0_bits["U_cond1_bits"])),
                abs(comp["S_nats"] / LN2 - float(e0_bits["S_bits"])),
            )
            e0_ok = bool(e0_diff <= 1e-5)
            all_e0_preserved = all_e0_preserved and e0_ok
            difference_official_minus_a1q_bits = {
                "R_bits": float(comp["R_nats"] / LN2 - a1q_bits_receipt["R_bits"]),
                "U_cond0_bits": float(comp["U_cond0_nats"] / LN2 - a1q_bits_receipt["U_cond0_bits"]),
                "U_cond1_bits": float(comp["U_cond1_nats"] / LN2 - a1q_bits_receipt["U_cond1_bits"]),
                "S_bits": float(comp["S_nats"] / LN2 - a1q_bits_receipt["S_bits"]),
            }
            max_abs_diff_bits = max(abs(v) for v in difference_official_minus_a1q_bits.values())
            # XOR/noisy-XOR agree; OR/AND/ADDITIVE differ (critical distinction).
            expected_distinct = name in ("OR", "AND", "ADDITIVE_LOGIT_SYNERGY_BETA4")
            if expected_distinct:
                distinct_ok = bool(max_abs_diff_bits > 1e-5 and (obj_a1q_under_official - obj_q) > 1e-5)
            else:
                distinct_ok = bool(max_abs_diff_bits <= 1e-5 and abs(obj_a1q_under_official - obj_q) <= 1e-5)
            all_discrepancy = all_discrepancy and distinct_ok
            fixture_out[name] = {
                "p1": p1,
                "official_Q": Q.tolist(),
                "official_objective": obj_q,
                "official_measure_returned_nats": official_return_nats,
                "official_measure_matches_independent_nats": official_map_match,
                "constraints": constraints,
                "constraints_ok": c_ok,
                "official_components": comp,
                "official_components_bits": {
                    "R_bits": comp["R_nats"] / LN2,
                    "U_cond0_bits": comp["U_cond0_nats"] / LN2,
                    "U_cond1_bits": comp["U_cond1_nats"] / LN2,
                    "S_bits": comp["S_nats"] / LN2,
                },
                "objective_derivation": deriv,
                "objective_derivation_ok": equiv_ok,
                "independent_scipy": {
                    "objective": float(ind["objective"]),
                    "objective_abs_diff_vs_official_Q": float(ind_obj_diff),
                    "success": ind["success"],
                    "message": ind["message"],
                    "max_constraint_violation": ind["max_constraint_violation"],
                    "component_max_abs_diff_nats": float(ind_comp_diff),
                    "objective_ok": ind_ok,
                },
                "a1q_product_conditional_oracle": {
                    "Q_a1q": Q_a1q.tolist(),
                    "components_nats": comp_a1q,
                    "official_objective_value_of_Q_a1q": float(obj_a1q_under_official),
                    "official_objective_gap_official_Q_minus_Q_a1q": float(obj_q - obj_a1q_under_official),
                    "receipt_bits": a1q_bits_receipt,
                    "recomputed_bits": a1q_bits,
                    "max_abs_diff_bits": float(a1q_diff),
                    "preserved_ok": a1q_ok,
                },
                "difference_official_minus_a1q_bits": difference_official_minus_a1q_bits,
                "max_abs_diff_official_minus_a1q_bits": float(max_abs_diff_bits),
                "e0_official_bits_max_abs_diff": float(e0_diff),
                "e0_preserved_ok": e0_ok,
            }
        # Verify positive official PID synergy with zero oracle non-additive predictive advantage remains supported.
        positive_zero_examples = {}
        for name in ("OR", "AND", "ADDITIVE_LOGIT_SYNERGY_BETA4"):
            fx = fixture_out[name]
            risk = a1q["fixtures"][name]["risk_nats"]
            s_bits = fx["official_components_bits"]["S_bits"]
            i_nats = float(risk["I_nats"])
            positive_zero_examples[name] = {
                "official_S_bits": s_bits,
                "oracle_I_nats": i_nats,
                "pid_synergy_positive_and_oracle_advantage_zero": bool(s_bits > 0.05 and abs(i_nats) <= 1e-6),
            }
        claim_supported = all(v["pid_synergy_positive_and_oracle_advantage_zero"] for v in positive_zero_examples.values())
        gates = {
            "source_hashes_verified": True,
            "official_pid_executed_all_fixtures": True,
            "official_outputs_match_independent_components": bool(all_obj_match),
            "objective_algebraic_derivation_verified": bool(all_equiv and all_constraints),
            "independent_scipy_verifies_official_results": bool(all_independent),
            "a1q_conditional_independent_solution_preserved_and_nonoptimal_under_official_objective": bool(all_a1q_preserved),
            "e0_official_receipt_values_preserved": bool(all_e0_preserved),
            "official_objective_explicitly_distinguished_from_a1q": bool(all_discrepancy),
            "official_pid_log_base_verified_nats": bool(pid_base_probe["ok"]),
            "official_lsmi_log_base_verified_nats": bool(lsmi_probe["ok"]),
            "positive_official_pid_synergy_with_zero_oracle_nonadditive_advantage_remains_supported": bool(claim_supported),
        }
        results = {
            "schema_version": "paper_a_a1e0r_pid_resolution_private_v1",
            "environment": {
                "python": sys.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "cvxpy": cp.__version__,
                "scs": scs.__version__,
                "installed_solvers": cp.installed_solvers(),
            },
            "source_hashes": {"pid": pid_hashes, "lsmi": lsmi_hashes},
            "log_base_verification": {"official_pid_probe": pid_base_probe, "official_lsmi_probe": lsmi_probe},
            "objective_derivation": {
                "official_definition": "min_Q sum_{y,x1,x2} Q(y,x1,x2) log[Q(y,x1,x2)/((1/|Y|) sum_{y'} Q(y',x1,x2))] subject to Q(X1,Y)=P(X1,Y), Q(X2,Y)=P(X2,Y), Q>=0, sum=1; equivalently min_Q I_Q(X1,X2;Y) up to fixed constant log|Y|-H_P(Y), because objective=log|Y|-H_Q(Y|X1,X2)=I_Q(X1,X2;Y)+log|Y|-H_P(Y), and minimizing maximizes H_Q(Y|X1,X2) given P(Y) fixed. Official code constructs Q_x1x2[i]=cp.sum(Q)/|Y| (elementwise mean over y), so objective matches sum_y rel_entr(Q_y, mean_y Q_y).",
                "a1q_definition": "A1-Q independent oracle Q_a1q(x1,x2|y)=P(x1|y)P(x2|y) (conditional independent maximum joint entropy H(X1,X2,Y) coupling preserving P(X1,Y),P(X2,Y)); different coupling, not minimizing official objective.",
                "distinction_verified": "Q_a1q preserves marginals but has strictly higher official objective (gap >0). XOR/noisy-XOR objectives coincide at Q_a1q; OR/AND/ADDITIVE differ.",
            },
            "fixtures": fixture_out,
            "positive_pid_synergy_zero_oracle_advantage": positive_zero_examples,
            "positive_pid_synergy_zero_oracle_advantage_supported": bool(claim_supported),
            "gates": gates,
            "all_gates_passed": bool(all(gates.values())),
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "elapsed_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.private_out.parent.mkdir(parents=True, exist_ok=True)
        args.private_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        public = {
            "schema_version": "paper_a_a1e0r_pid_resolution_receipt_v1",
            "environment": results["environment"],
            "source_hashes": results["source_hashes"],
            "log_base_verification": results["log_base_verification"],
            "objective_derivation": results["objective_derivation"],
            "fixture_summary": {
                name: {
                    "official_objective": fx["official_objective"],
                    "constraints": fx["constraints"],
                    "constraints_ok": fx["constraints_ok"],
                    "official_measure_returned_nats": fx["official_measure_returned_nats"],
                    "official_measure_matches_independent_nats": fx["official_measure_matches_independent_nats"],
                    "official_components": fx["official_components"],
                    "official_components_bits": fx["official_components_bits"],
                    "objective_derivation": fx["objective_derivation"],
                    "objective_derivation_ok": fx["objective_derivation_ok"],
                    "independent_scipy": fx["independent_scipy"],
                    "a1q_product_conditional_oracle": {
                        "official_objective_value_of_Q_a1q": fx["a1q_product_conditional_oracle"]["official_objective_value_of_Q_a1q"],
                        "official_objective_gap_official_Q_minus_Q_a1q": fx["a1q_product_conditional_oracle"]["official_objective_gap_official_Q_minus_Q_a1q"],
                        "receipt_bits": fx["a1q_product_conditional_oracle"]["receipt_bits"],
                        "recomputed_bits": fx["a1q_product_conditional_oracle"]["recomputed_bits"],
                        "preserved_ok": fx["a1q_product_conditional_oracle"]["preserved_ok"],
                    },
                    "difference_official_minus_a1q_bits": fx["difference_official_minus_a1q_bits"],
                    "max_abs_diff_official_minus_a1q_bits": fx["max_abs_diff_official_minus_a1q_bits"],
                    "e0_official_bits_max_abs_diff": fx["e0_official_bits_max_abs_diff"],
                    "e0_preserved_ok": fx["e0_preserved_ok"],
                }
                for name, fx in fixture_out.items()
            },
            "positive_pid_synergy_zero_oracle_advantage": positive_zero_examples,
            "positive_pid_synergy_zero_oracle_advantage_supported": bool(claim_supported),
            "gates": gates,
            "all_gates_passed": bool(all(gates.values())),
            "private_results_sha256": sha256_file(args.private_out),
            "private_artifact_namespace": "acmmm-data/paper_a-a1e0r/reference_v1",
            "cpu_seconds_self": results["cpu_seconds_self"],
            "elapsed_seconds": results["elapsed_seconds"],
            "gpu_hours": 0.0,
        }
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
        log_path = write_versioned_log(
            log_root,
            "e0r_r0_pid_resolution_formal_run",
            json.dumps({"status": "COMPLETED", "all_gates_passed": public["all_gates_passed"], "gates": gates, "cpu_seconds_self": public["cpu_seconds_self"], "elapsed_seconds": public["elapsed_seconds"]}, indent=2),
        )
        print(json.dumps({"status": "COMPLETED", "all_gates_passed": public["all_gates_passed"], "gates": gates, "log": str(log_path)}, indent=2))
        if not public["all_gates_passed"]:
            raise SystemExit(2)
    except SystemExit:
        raise
    except Exception:
        import traceback
        path = write_versioned_log(log_root, "e0r_r0_pid_resolution_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(path)}))
        raise


if __name__ == "__main__":
    main()
