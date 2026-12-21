"""A2-S1 official PID worker (runs in existing pid_cvxpy environment).

Reuses pinned official pliang279/PID source (via existing E1C `measure_official_pid`)
and existing ECOS/CLARABEL solver policy. Never invokes SCS. Reads synthetic
distributions from JSON input and writes compact official results JSON + private
Q-array NPZ. Synthetic-only; no real data.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np

WORKTREE = Path(__file__).resolve().parents[2]
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from acmmm.paper_a import a1e1c_pid_information as e1c_pid  # noqa: E402
from acmmm.paper_a import a2s1_common as common  # noqa: E402


def compact_result(res: dict[str, Any]) -> dict[str, Any]:
    comp = res["components"]
    out = {
        "context": res["context"],
        "status": res["status"],
        "accepted_solver": res["accepted_solver"],
        "original_shape": res["original_shape"],
        "active_x1_categories_count": res["active_x1_categories_count"],
        "active_x2_categories_count": res["active_x2_categories_count"],
        "active_class_count": res["active_class_count"],
        "omitted_x1_categories": res["omitted_x1_categories"],
        "omitted_x2_categories": res["omitted_x2_categories"],
        "omitted_class_marginals": res["omitted_class_marginals"],
        "objective_nats": res["objective_nats"],
        "objective_definition": res["objective_definition"],
        "components": {
            "R_nats": comp["R_nats"],
            "U_cond_id_0_nats": comp["U_cond_id_0_nats"],
            "U_cond_id_1_nats": comp["U_cond_id_1_nats"],
            "S_nats": comp["S_nats"],
            "I_P_X1X2_Y_nats": comp["I_P_X1X2_Y_nats"],
            "I_Q_X1X2_Y_nats": comp["I_Q_X1X2_Y_nats"],
            "identity_error_nats": comp["identity_error_nats"],
            "bits": comp["bits"],
            "component_q_projection_info": comp["component_q_projection_info"],
            "official_ui_zero_mass_skip": comp["official_ui_zero_mass_skip"],
        },
        "solver_ecos": {k: v for k, v in res["solver_ecos"].items() if k != "Q_internal"},
        "solver_clarabel": {k: v for k, v in res["solver_clarabel"].items() if k != "Q_internal"},
        "solver_crosscheck": res["solver_crosscheck"],
        "scs_invoked": res["scs_invoked"],
        "units": res["units"],
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--pid-root", type=Path, default=common.PID_REF_DEFAULT)
    parser.add_argument("--log-root", type=Path, default=common.STAGE_ROOT_DEFAULT / "logs_v1")
    parser.add_argument("--stage-root", type=Path, default=common.STAGE_ROOT_DEFAULT)
    args = parser.parse_args()
    t0 = time.time()
    stage = Path(args.stage_root)
    try:
        scope = common.require_scope(stage)
        pid_meta = common.verify_pinned_pid_source(args.pid_root)
        inp = json.loads(args.input_json.read_text(encoding="utf-8"))
        if inp.get("synthetic_only") is not True:
            raise ValueError("Official PID worker only accepts synthetic_only distributions")
        if "ECOS" not in cp.installed_solvers() or "CLARABEL" not in cp.installed_solvers():
            raise RuntimeError(f"Required cvxpy solvers missing: {cp.installed_solvers()}")
        rus = e1c_pid._load_official_rus(args.pid_root)
        results = {}
        arrays: dict[str, np.ndarray] = {}
        for name, P_list in inp["distributions"].items():
            P = np.asarray(P_list, dtype=np.float64)
            if P.shape != (2, 2, 2) or abs(float(P.sum()) - 1.0) > 1e-12 or np.any(P <= 0.0):
                raise ValueError(f"Invalid synthetic distribution {name}")
            res, arr = e1c_pid.measure_official_pid(P, str(name), rus)
            results[str(name)] = compact_result(res)
            arrays.update(arr)
        meta = {
            "schema_version": "paper_a_a2s1_official_pid_results_v1",
            "status": "COMPLETED",
            "synthetic_only": True,
            "python": sys.version,
            "cvxpy_version": cp.__version__,
            "numpy_version": np.__version__,
            "installed_solvers": [str(s) for s in cp.installed_solvers()],
            "pid_metadata": pid_meta,
            "solver_policy": "existing E1C official PID ECOS max_iters=10000 primary; CLARABEL crosscheck/fallback; SCS never invoked; at least one accepted optimal/constraints_ok; both optimal agreement <=1e-4; constraints/identity existing E1C tolerances",
            "results": results,
            "cpu_seconds_self": float(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime),
            "cpu_seconds_children": float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime),
            "wall_seconds": float(time.time() - t0),
            "gpu_hours": 0.0,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        if args.output_json.exists() or args.output_npz.exists():
            raise FileExistsError("Refusing to overwrite official PID worker outputs")
        np.savez_compressed(args.output_npz, **arrays)
        args.output_json.write_text(json.dumps(common.json_safe(meta), indent=2), encoding="utf-8")
        common.write_versioned_log(args.log_root, "a2s1_official_pid_worker_formal_run", json.dumps({
            "status": "COMPLETED",
            "n_distributions": len(results),
            "synthetic_only": True,
            "output_json": str(args.output_json),
            "cpu_seconds_self": meta["cpu_seconds_self"],
            "wall_seconds": meta["wall_seconds"],
        }, indent=2))
        print(json.dumps({
            "status": "COMPLETED",
            "n_distributions": len(results),
            "names": sorted(results),
            "synthetic_only": True,
            "cpu_seconds_self": meta["cpu_seconds_self"],
            "wall_seconds": meta["wall_seconds"],
        }, indent=2))
    except Exception:
        p = common.write_versioned_log(args.log_root, "a2s1_official_pid_worker_failed", traceback.format_exc())
        print(json.dumps({"status": "FAILED", "failure_log": str(p)}))
        raise


if __name__ == "__main__":
    main()
