"""A1-Q Q1 independent replay. Imports no production acmmm modules.

Reads public-safe probability tables plus private LSMI arrays/states, independently
recomputes exact discrete Shannon/PID/predictive-risk oracles, criteria, and LSMI
decomposition/MargKernel forward outputs, and emits an aggregate receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

WORKTREE = Path(__file__).resolve().parents[2]
CONTRACT_PATH = WORKTREE / "acmmm/paper_a/A1Q_REVISED_RESEARCH_CONTRACT.md"
PRIVATE_ROOT_DEFAULT = Path(
    "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper_a-a1q/oracle_v1"
)
CORE_TOL = 1e-6
IDENTITY_TOL = 1e-12
LSMI_TOL = 1e-6


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _mi_bits(M: np.ndarray) -> float:
    M = np.asarray(M, dtype=np.float64)
    a = M.sum(axis=1)
    b = M.sum(axis=0)
    total = 0.0
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v > 0.0:
                total += v * np.log2(v / (a[i] * b[j]))
    return float(total)


def _analytic_risk(p1: np.ndarray) -> dict[str, float]:
    p = np.asarray(p1, dtype=np.float64)
    # Joint table; entropy in nats.
    P = np.zeros((2, 2, 2), dtype=np.float64)
    for x1 in range(2):
        for x2 in range(2):
            P[x1, x2, 1] = 0.25 * p[x1, x2]
            P[x1, x2, 0] = 0.25 * (1.0 - p[x1, x2])
    def cond_H(M: np.ndarray) -> float:
        row = M.sum(axis=1)
        val = 0.0
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] > 0.0:
                    val -= M[i, j] * np.log(M[i, j] / row[i])
        return float(val)
    R_int = cond_H(P.reshape(4, 2))
    R_uni = min(cond_H(P.sum(axis=1)), cond_H(P.sum(axis=0)))
    # Independent additive-logit optimization via scipy SLSQP (parameters c,u1,u2).
    def objective(v: np.ndarray) -> float:
        c, u1, u2 = [float(x) for x in v]
        L = np.asarray([[c, c + u2], [c + u1, c + u1 + u2]])
        # exact Bernoulli NLL expectation
        return float(np.mean(np.logaddexp(0.0, L) - p * L))
    best = None
    for init in ([0.0, 0.0, 0.0], [0.0, 5.0, -5.0], [0.0, -5.0, 5.0], [-4.0, 4.0, 4.0]):
        res = minimize(
            objective,
            np.asarray(init, dtype=np.float64),
            method="Powell",
            options={"xtol": 1e-10, "ftol": 1e-12, "maxiter": 20000},
        )
        if np.isfinite(res.fun) and (best is None or float(res.fun) < float(best.fun)):
            best = res
    assert best is not None
    R_add = float(best.fun)
    U = float(R_uni - R_add)
    I = float(R_add - R_int)
    M = float(R_uni - R_int)
    return {
        "R_uni_nats": float(R_uni),
        "R_add_nats": R_add,
        "R_int_nats": float(R_int),
        "U_nats": U,
        "I_nats": I,
        "M_nats": M,
        "identity_error": float(abs(M - (U + I))),
        "additive_params": [float(x) for x in best.x],
    }


def _exact_pid(P: np.ndarray) -> dict[str, float]:
    # Conditional-independent maximum-entropy coupling preserving P(Xi,Y) constraints.
    Q = np.zeros_like(P)
    for y in range(2):
        py = float(P[:, :, y].sum())
        if py > 0.0:
            a = P[:, :, y].sum(axis=1) / py
            b = P[:, :, y].sum(axis=0) / py
            Q[:, :, y] = py * np.outer(a, b)
    # Verify constraints independently.
    con1 = float(np.max(np.abs(Q.sum(axis=1) - P.sum(axis=1))))
    con2 = float(np.max(np.abs(Q.sum(axis=0) - P.sum(axis=0))))
    if con1 > IDENTITY_TOL or con2 > IDENTITY_TOL:
        raise ValueError("Independent PID coupling constraints violated")
    R = _mi_bits(Q.sum(axis=1)) + _mi_bits(Q.sum(axis=0)) - _mi_bits(Q.reshape(4, 2))
    def slice_mi(sl: np.ndarray) -> float:
        s = float(sl.sum())
        if s <= 0.0:
            return 0.0
        sl = sl / s
        a = sl.sum(axis=1)
        b = sl.sum(axis=0)
        v = 0.0
        for i in range(sl.shape[0]):
            for j in range(sl.shape[1]):
                if sl[i, j] > 0.0:
                    v += sl[i, j] * np.log2(sl[i, j] / (a[i] * b[j]))
        return float(v)
    U0 = float(sum(float(Q[i, :, :].sum()) * slice_mi(Q[i, :, :]) for i in range(2)))
    U1 = float(sum(float(Q[:, i, :].sum()) * slice_mi(Q[:, i, :]) for i in range(2)))
    S = float(_mi_bits(P.reshape(4, 2)) - _mi_bits(Q.reshape(4, 2)))
    return {"R_bits": float(R), "U_cond0_bits": U0, "U_cond1_bits": U1, "S_bits": S}


def _close(got: float, stored: float, label: str, diffs: list[float], tol: float) -> None:
    if not np.isfinite(got) or not np.isfinite(stored):
        raise ValueError(f"Non-finite replay value {label}")
    d = abs(float(got) - float(stored))
    diffs.append(d)
    if d > tol:
        raise ValueError(f"Replay mismatch {label}: {got} vs {stored} diff={d} tol={tol}")


def _independent_rus_adjust(r: np.ndarray, u1: np.ndarray, u2: np.ndarray, s: np.ndarray):
    r = np.asarray(r, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    u2 = np.asarray(u2, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    Rm, U1m, U2m, Sm = float(r.mean()), float(u1.mean()), float(u2.mean()), float(s.mean())
    adj = 0.0
    if Rm < 0.0 or Sm < 0.0:
        adj = -min(Rm, Sm)
    elif U1m < 0.0 or U2m < 0.0:
        adj = min(U1m, U2m)
    return r + adj, u1 - adj, u2 - adj, s + adj


def _margkernel_forward(state: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    # Independent numpy implementation of official entropy_estimation.MargKernel.logpdf.
    x = np.asarray(x, dtype=np.float32)
    means = np.asarray(state["means"], dtype=np.float32)
    logvar_p = np.asarray(state["logvar"], dtype=np.float32)
    tri_p = np.asarray(state["tri"], dtype=np.float32)
    weigh = np.asarray(state["weigh"], dtype=np.float32)
    K, d = means.shape
    logC = np.asarray([-d / 2.0 * np.log(2.0 * np.pi)], dtype=np.float32)
    w = (weigh - np.max(weigh, axis=1, keepdims=True))
    w = w - np.log(np.sum(np.exp(w), axis=1, keepdims=True))
    # x [N,1,d] - means [K,d]
    xx = x[:, None, :] - means[None, :, :]
    logvar = np.tanh(logvar_p)
    var = np.exp(logvar)
    # y = xx * var ; broadcasts [N,K,d]*[1,K,d]
    y = xx * var
    tril_mat = np.tril(tri_p[0], k=-1)  # [K,d,d]
    # matmul tril [K,d,d] @ y[:, :, :, None] -> [N,K,d,1]
    y = y + np.einsum("kij,nkj->nki", tril_mat, y)
    sq = np.sum(y ** 2, axis=2)
    term = -sq / 2.0 + np.sum(np.log(np.abs(var) + np.float32(1e-8)), axis=2) + w
    mx = np.max(term, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(term - mx), axis=1))
    logpdf = logC[0] + lse
    return -logpdf.astype(np.float64)


def verify(private_root: Path, *, expected_contract_sha256: str | None = None) -> dict[str, Any]:
    private_root = Path(private_root)
    results_path = private_root / "results_private_v1.json"
    lsmi_json_path = private_root / "lsmi_results_private_v1.json"
    lsmi_npz_path = private_root / "lsmi_private_v1.npz"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    lsmi_meta = json.loads(lsmi_json_path.read_text(encoding="utf-8"))
    with np.load(lsmi_npz_path, allow_pickle=False) as z:
        npz = {k: z[k] for k in z.files}
    contract_sha = sha256_file(CONTRACT_PATH)
    if results.get("contract_sha256") != contract_sha:
        raise ValueError("Contract SHA mismatch")
    if expected_contract_sha256 is not None and contract_sha != expected_contract_sha256:
        raise ValueError("Expected contract SHA mismatch")
    for rel, expected in results.get("source_hashes", {}).items():
        p = Path(rel)
        if not p.is_absolute():
            p = WORKTREE / p
        if not p.exists() or sha256_file(p) != expected:
            raise ValueError(f"Source hash mismatch for {rel}")
    diffs: list[float] = []
    identity_diffs: list[float] = []
    summaries: dict[str, dict[str, Any]] = {}
    for name, stored in results["fixtures"].items():
        p1 = np.asarray(stored["p1"], dtype=np.float64)
        P = np.zeros((2, 2, 2), dtype=np.float64)
        for x1 in range(2):
            for x2 in range(2):
                P[x1, x2, 1] = 0.25 * p1[x1, x2]
                P[x1, x2, 0] = 0.25 * (1.0 - p1[x1, x2])
        shannon = {
            "I_x1y_bits": _mi_bits(P.sum(axis=1)),
            "I_x2y_bits": _mi_bits(P.sum(axis=0)),
            "I_x1x2_y_bits": _mi_bits(P.reshape(4, 2)),
            "I_x1_x2_bits": _mi_bits(P.sum(axis=2)),
            "H_y_bits": float(-sum(v * np.log2(v) for v in P.sum(axis=(0, 1)) if v > 0.0)),
        }
        for k, v in shannon.items():
            _close(v, stored["shannon"][k], f"{name}.shannon.{k}", diffs, CORE_TOL)
        pid = _exact_pid(P)
        for k, v in pid.items():
            _close(v, stored["pid"][k], f"{name}.pid.{k}", diffs, CORE_TOL)
        ident = abs((pid["R_bits"] + pid["U_cond0_bits"] + pid["U_cond1_bits"] + pid["S_bits"]) - shannon["I_x1x2_y_bits"])
        identity_diffs.append(ident)
        if ident > IDENTITY_TOL:
            raise ValueError(f"PID identity violated in replay {name}: {ident}")
        risk = _analytic_risk(p1)
        for k in ("R_uni_nats", "R_add_nats", "R_int_nats", "U_nats", "I_nats", "M_nats"):
            _close(risk[k], stored["risk_nats"][k], f"{name}.risk.{k}", diffs, CORE_TOL)
        ident2 = abs(risk["M_nats"] - (risk["U_nats"] + risk["I_nats"]))
        identity_diffs.append(ident2)
        if ident2 > IDENTITY_TOL:
            raise ValueError(f"Risk identity violated in replay {name}: {ident2}")
        summaries[name] = {"shannon": shannon, "pid": pid, "risk": risk}
    # Recompute frozen criteria independently from recomputed values.
    def sv(name: str, key: str) -> float:
        return float(summaries[name]["shannon"][key])
    def pv(name: str, key: str) -> float:
        return float(summaries[name]["pid"][key])
    def rv(name: str, key: str) -> float:
        return float(summaries[name]["risk"][key])
    crit = {
        "Q1_1_OR_AND_exact_oracle": bool(
            abs(sv("OR", "I_x1y_bits") - 0.311278124459) <= 1e-9
            and abs(sv("OR", "I_x2y_bits") - 0.311278124459) <= 1e-9
            and abs(sv("OR", "I_x1x2_y_bits") - 0.811278124459) <= 1e-9
            and abs(sv("AND", "I_x1y_bits") - 0.311278124459) <= 1e-9
            and abs(sv("AND", "I_x2y_bits") - 0.311278124459) <= 1e-9
            and abs(sv("AND", "I_x1x2_y_bits") - 0.811278124459) <= 1e-9
            and pv("OR", "S_bits") >= 0.25 and pv("AND", "S_bits") >= 0.25
            and abs(rv("OR", "I_nats")) <= 1e-6 and abs(rv("AND", "I_nats")) <= 1e-6
            and rv("OR", "R_add_nats") <= 1e-6 and rv("AND", "R_add_nats") <= 1e-6
            and abs(rv("OR", "R_int_nats")) <= 1e-12 and abs(rv("AND", "R_int_nats")) <= 1e-12
        ),
        "Q1_2_XOR_noisy_XOR_exact_oracle": bool(
            sv("XOR", "I_x1y_bits") == 0.0 == sv("XOR", "I_x2y_bits")
            and sv("XOR", "I_x1x2_y_bits") == 1.0 and pv("XOR", "S_bits") >= 0.95
            and rv("XOR", "I_nats") >= 0.65
            and sv("NOISY_XOR_0P1", "I_x1y_bits") == 0.0 == sv("NOISY_XOR_0P1", "I_x2y_bits")
            and abs(sv("NOISY_XOR_0P1", "I_x1x2_y_bits") - 0.531004406411) <= 1e-9
            and pv("NOISY_XOR_0P1", "S_bits") >= 0.50 and rv("NOISY_XOR_0P1", "I_nats") >= 0.35
        ),
        "Q1_3_positive_PID_not_positive_oracle_advantage": bool(
            pv("ADDITIVE_LOGIT_SYNERGY_BETA4", "S_bits") >= 0.10
            and abs(rv("ADDITIVE_LOGIT_SYNERGY_BETA4", "I_nats")) <= 1e-7
            and abs(rv("ADDITIVE_LOGIT_SYNERGY_BETA4", "R_add_nats") - rv("ADDITIVE_LOGIT_SYNERGY_BETA4", "R_int_nats")) <= 1e-7
            and pv("OR", "S_bits") >= 0.25 and abs(rv("OR", "I_nats")) <= 1e-6
            and pv("AND", "S_bits") >= 0.25 and abs(rv("AND", "I_nats")) <= 1e-6
        ),
    }
    # Verify stored criteria flags match independent recomputation.
    stored_crit = results.get("criteria", {})
    for k, v in crit.items():
        if bool(stored_crit.get(k, {}).get("passed")) != bool(v):
            raise ValueError(f"Stored criterion flag mismatch for {k}")
    # LSMI replay.
    for split in ("train", "val"):
        n_expected = 64 if split == "train" else 16
        keys = [f"pointwise__{split}__{k}" for k in ("I_X1Y", "I_X2Y", "I_X12Y", "H_X1", "H_X2")]
        for k in keys:
            if k not in npz or npz[k].shape != (n_expected,):
                raise ValueError(f"Missing/bad LSMI pointwise key {k}")
        I_X1Y = npz[f"pointwise__{split}__I_X1Y"]
        I_X2Y = npz[f"pointwise__{split}__I_X2Y"]
        I_X12Y = npz[f"pointwise__{split}__I_X12Y"]
        H_X1 = npz[f"pointwise__{split}__H_X1"]
        H_X2 = npz[f"pointwise__{split}__H_X2"]
        r_plus = np.minimum(H_X1, H_X2)
        r_minus = np.minimum(H_X1 - I_X1Y, H_X2 - I_X2Y)
        r = r_plus - r_minus
        u1 = I_X1Y - r
        u2 = I_X2Y - r
        s = I_X12Y - r - u1 - u2
        ra, u1a, u2a, sa = _independent_rus_adjust(r, u1, u2, s)
        for name_a, arr in (("R", ra), ("U1", u1a), ("U2", u2a), ("S", sa)):
            replay_val = float(arr.mean())
            for run_key in ("estimates_run_a", "estimates_run_b"):
                stored_val = float(lsmi_meta[run_key][split][name_a])
                _close(replay_val, stored_val, f"lsmi.{split}.{run_key}.{name_a}", diffs, LSMI_TOL)
        # Algebraic preservation checks on independent adjustment.
        identity_diffs.append(abs(float((ra + u1a + u2a + sa).mean()) - float(I_X12Y.mean())))
        identity_diffs.append(abs(float((ra + u1a).mean()) - float((r + u1).mean())))
        identity_diffs.append(abs(float((ra + u2a).mean()) - float((r + u2).mean())))
    # RUS_adjustment stored example.
    rr, u11, u22, ss = _independent_rus_adjust(
        npz["rus_input_r"], npz["rus_input_u1"], npz["rus_input_u2"], npz["rus_input_s"]
    )
    for k, arr in (("r", rr), ("u1", u11), ("u2", u22), ("s", ss)):
        for i, v in enumerate(arr.tolist()):
            _close(v, float(npz[f"rus_output_{k}"][i]), f"rus_example.{k}.{i}", diffs, LSMI_TOL)
    # MargKernel forward replay.
    marg_state = {
        k[len("marg_state__"):]: npz[k]
        for k in npz
        if k.startswith("marg_state__")
    }
    marg_replay = _margkernel_forward(marg_state, npz["marg_x"])
    if marg_replay.shape != npz["marg_out"].shape or not np.all(np.isfinite(marg_replay)):
        raise ValueError("MargKernel replay shape/finiteness failure")
    max_marg = float(np.max(np.abs(marg_replay - npz["marg_out"].astype(np.float64))))
    diffs.append(max_marg)
    if max_marg > LSMI_TOL:
        raise ValueError(f"MargKernel replay mismatch {max_marg}")
    max_determinism = float(
        max(
            abs(float(lsmi_meta["estimates_run_a"][s][k]) - float(lsmi_meta["estimates_run_b"][s][k]))
            for s in ("train", "val") for k in ("R", "U1", "U2", "S")
        )
    )
    if max_determinism > LSMI_TOL:
        raise ValueError("LSMI determinism diff exceeds tolerance")
    # Verify LSMI hash references.
    if lsmi_meta.get("npz_sha256") != sha256_file(lsmi_npz_path):
        raise ValueError("LSMI NPZ file hash mismatch")
    if results["lsmi_reference"].get("private_results_sha256") != sha256_file(lsmi_json_path):
        raise ValueError("LSMI results hash mismatch")
    if results["lsmi_reference"].get("private_npz_sha256") != sha256_file(lsmi_npz_path):
        raise ValueError("LSMI results NPZ hash mismatch in results")

    max_core = float(max(diffs))
    max_ident = float(max(identity_diffs))
    if max_core > CORE_TOL or max_ident > IDENTITY_TOL:
        raise ValueError(f"Replay tolerance exceeded core={max_core} identity={max_ident}")
    if max_marg > LSMI_TOL:
        raise ValueError("MargKernel replay tolerance exceeded")
    receipt = {
        "schema_version": "paper_a_a1q_oracle_replay_receipt_v1",
        "status": "VERIFIED",
        "n_fixtures": len(summaries),
        "n_value_checks_core": int(len(diffs)),
        "max_abs_diff_core": max_core,
        "tolerance_core": CORE_TOL,
        "max_identity_error": max_ident,
        "tolerance_identity": IDENTITY_TOL,
        "oracle_criteria": crit,
        "all_oracle_criteria_passed": bool(all(crit.values())),
        "lsmi_replay": {
            "estimates_replayed": True,
            "max_margkernel_forward_abs_diff": max_marg,
            "margkernel_tolerance": LSMI_TOL,
            "max_determinism_abs_diff": max_determinism,
            "determinism_tolerance": LSMI_TOL,
            "rus_example_replayed": True,
            "lsmi_meta_sha256": sha256_file(lsmi_json_path),
            "lsmi_npz_sha256": sha256_file(lsmi_npz_path),
        },
        "contract_sha256": contract_sha,
        "source_hashes": results.get("source_hashes", {}),
        "results_private_sha256": sha256_file(results_path),
        "lsmi_private_json_sha256": sha256_file(lsmi_json_path),
        "lsmi_private_npz_sha256": sha256_file(lsmi_npz_path),
    }
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-root", type=Path, default=PRIVATE_ROOT_DEFAULT)
    parser.add_argument("--public-receipt", type=Path, default=None)
    parser.add_argument("--expected-contract-sha256", type=str, default=None)
    args = parser.parse_args()
    receipt = verify(args.private_root, expected_contract_sha256=args.expected_contract_sha256)
    out = Path(args.private_root) / "replay_receipt_private_v1.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if args.public_receipt is not None:
        public = dict(receipt)
        args.public_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.public_receipt.write_text(json.dumps(public, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
