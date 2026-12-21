#!/usr/bin/env python3
"""PB-N1 production runner: synthetic primary/zero-info/hand/tiny fixtures -> production results JSON."""
from __future__ import annotations

import datetime
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pbn1_history import build_history
from pbn1_predictor import generate_fixture, predict_logits, sequence_loss
from pbn1_schedule import periodic_schedule, total_cost, modality_counts, enumerate_valid_exchanges, apply_exchange
from pbn1_utility import baseline_evaluation, evaluate_exchange, exhaustive_exchange_utilities

PRIMARY = dict(T=48, M=3, D=8, H=16, C=4, costs=[1.0, 4.0, 10.0], strides=[1, 4, 6], phases=[0, 0, 0])
SEEDS = [2027, 2028, 2029]
TINY = dict(T=6, M=3, D=2, H=3, C=3, costs=[1.0, 3.0, 7.0], strides=[1, 2, 3], phases=[0, 0, 0], seed=2027)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def arr_sha(a: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def main():
    cpu0 = time.process_time(); wall0 = time.perf_counter()
    spec_path = _HERE / "CMJ_PBN1_SPEC_FROZEN.json"
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != "cmj-pbn1-spec-v1" or spec.get("status") != "FROZEN_BEFORE_EXECUTION":
        raise RuntimeError("PB-N1 spec not frozen before execution")
    primary_cfg = spec["fixtures"]["primary"]
    assert primary_cfg["seeds"] == SEEDS and primary_cfg["T"] == 48 and primary_cfg["M"] == 3
    seeds_out = {}
    for seed in SEEDS:
        A = periodic_schedule(PRIMARY["T"], PRIMARY["M"], PRIMARY["strides"], PRIMARY["phases"])
        ref = periodic_schedule(PRIMARY["T"], PRIMARY["M"], PRIMARY["strides"], PRIMARY["phases"])
        fix = generate_fixture(seed, PRIMARY["T"], PRIMARY["M"], PRIMARY["D"], PRIMARY["H"], PRIMARY["C"])
        counts = modality_counts(A)
        cost = total_cost(A, PRIMARY["costs"])
        base = baseline_evaluation(fix["X"], A, fix["W"], fix["V"], fix["labels"])
        ex = exhaustive_exchange_utilities(fix["X"], A, PRIMARY["costs"], fix["W"], fix["V"], fix["labels"], reference_schedule=ref)
        hist = build_history(fix["X"], A, ref, PRIMARY["costs"], 10)
        # explicit cost/count/invariant round-trip over every exchange in production
        for rec in ex["exchanges"]:
            Ap = apply_exchange(A, rec["t"], rec["s"], rec["m"], PRIMARY["costs"])
            assert np.array_equal(np.sum(Ap, axis=0, dtype=np.int64), counts)
            assert abs(total_cost(Ap, PRIMARY["costs"]) - cost) <= 1e-12
        assert ex["exchange_count"] == len(enumerate_valid_exchanges(A, PRIMARY["costs"]))
        seeds_out[str(seed)] = {
            "schedule": A.tolist(),
            "modality_counts": counts.tolist(),
            "total_cost": cost,
            "fixture_hashes": {
                "X_sha256": arr_sha(fix["X"]), "labels_sha256": arr_sha(fix["labels"]),
                "W_sha256": arr_sha(fix["W"]), "V_sha256": arr_sha(fix["V"]),
            },
            "history_reference": {
                "t": 10,
                "obs_sha256": arr_sha(hist["obs"]),
                "obs_shape": list(hist["obs"].shape),
                "obs": hist["obs"].tolist(),
                "mask": hist["mask"].tolist(),
                "times": hist["times"].tolist(),
                "costs": hist["costs"].tolist(),
                "reference_schedule_sha256": arr_sha(hist["reference_schedule"]),
            },
            "baseline_output": {
                "logits": base["logits"].tolist(),
                "hidden": base["hidden"].tolist(),
                "loss": base["loss"],
                "logits_sha256": arr_sha(base["logits"]),
                "hidden_sha256": arr_sha(base["hidden"]),
            },
            "exchange_count": ex["exchange_count"],
            "exchanges": ex["exchanges"],
        }
    # Zero-information modality controls on seed 2027 fixture.
    A = periodic_schedule(PRIMARY["T"], PRIMARY["M"], PRIMARY["strides"], PRIMARY["phases"])
    fix = generate_fixture(2027, PRIMARY["T"], PRIMARY["M"], PRIMARY["D"], PRIMARY["H"], PRIMARY["C"])
    zero_out = {}
    for zero_m in (1, 2):
        Xz = fix["X"].copy(); Xz[:, zero_m, :] = 0.0
        ex = exhaustive_exchange_utilities(Xz, A, PRIMARY["costs"], fix["W"], fix["V"], fix["labels"])
        sub = [r for r in ex["exchanges"] if r["m"] == zero_m]
        zero_out[f"zero_modality_{zero_m}"] = {
            "modality": zero_m, "exchange_count": len(sub),
            "max_abs_delta": float(max(abs(r["delta"]) for r in sub)),
            "all_exchange_count": ex["exchange_count"],
        }
    # Hand-constructed beneficial/harmful fixture.
    hand_A = np.array([[1, 0], [1, 0], [1, 0], [1, 1]], dtype=np.int8)
    hand_X = np.zeros((4, 2, 1), dtype=np.float64); hand_X[:, 1, 0] = 1.0
    hand_W = np.zeros((2, 1, 1), dtype=np.float64); hand_W[1, 0, 0] = 1.0
    hand_V = np.array([[1.0, -1.0]], dtype=np.float64)
    hand_costs = [1.0, 4.0]
    res_b = evaluate_exchange(hand_X, hand_A, 1, 3, 1, hand_costs, hand_W, hand_V, np.zeros(4, dtype=np.int64))
    res_h = evaluate_exchange(hand_X, hand_A, 1, 3, 1, hand_costs, hand_W, hand_V, np.ones(4, dtype=np.int64))
    hand_out = {
        "beneficial": {"delta": res_b["delta"], "loss_original": res_b["loss_original"], "loss_candidate": res_b["loss_candidate"]},
        "harmful": {"delta": res_h["delta"], "loss_original": res_h["loss_original"], "loss_candidate": res_h["loss_candidate"]},
        "exchange": {"t": 1, "s": 3, "m": 1},
        "candidate_mask": res_b["candidate_mask"].tolist(),
    }
    # Tiny deterministic enumeration fixture.
    tiny_A = periodic_schedule(TINY["T"], TINY["M"], TINY["strides"], TINY["phases"])
    tiny_fix = generate_fixture(TINY["seed"], TINY["T"], TINY["M"], TINY["D"], TINY["H"], TINY["C"])
    tiny_base = baseline_evaluation(tiny_fix["X"], tiny_A, tiny_fix["W"], tiny_fix["V"], tiny_fix["labels"])
    tiny_ex = exhaustive_exchange_utilities(tiny_fix["X"], tiny_A, TINY["costs"], tiny_fix["W"], tiny_fix["V"], tiny_fix["labels"])
    tiny_out = {
        "schedule": tiny_A.tolist(), "modality_counts": modality_counts(tiny_A).tolist(),
        "total_cost": total_cost(tiny_A, TINY["costs"]),
        "fixture_hashes": {
            "X_sha256": arr_sha(tiny_fix["X"]), "labels_sha256": arr_sha(tiny_fix["labels"]),
            "W_sha256": arr_sha(tiny_fix["W"]), "V_sha256": arr_sha(tiny_fix["V"]),
        },
        "baseline_output": {"logits": tiny_base["logits"].tolist(), "hidden": tiny_base["hidden"].tolist(),
                            "loss": tiny_base["loss"], "logits_sha256": arr_sha(tiny_base["logits"]),
                            "hidden_sha256": arr_sha(tiny_base["hidden"])},
        "exchange_count": tiny_ex["exchange_count"],
        "exchanges": tiny_ex["exchanges"],
    }
    code_files = ["CMJ_PBN1_SPEC_FROZEN.json", "pbn1_schedule.py", "pbn1_history.py", "pbn1_predictor.py", "pbn1_utility.py", "run_pbn1_production.py"]
    result = {
        "schema": "cmj-pbn1-production-results-v1",
        "stage": "PB-N1 — Budget-Preserving Temporal Acquisition Engine",
        "status": "PRODUCTION_RUN_COMPLETE",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_sha256": sha_file(spec_path),
        "code_hashes": {f: sha_file(_HERE / f) for f in code_files},
        "primary_config": PRIMARY,
        "seeds": seeds_out,
        "zero_information_controls": zero_out,
        "hand_fixture": hand_out,
        "tiny_fixture": tiny_out,
        "resource_use": {
            "device": "cpu", "gpu_hours": 0.0, "dataset_checkpoint_acquisition_bytes": 0,
            "cpu_seconds_process_time": time.process_time() - cpu0,
            "cpu_core_hours": (time.process_time() - cpu0) / 3600.0,
            "wall_seconds": time.perf_counter() - wall0,
            "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        },
    }
    out_path = _HERE / "CMJ_PBN1_PRODUCTION_RESULTS.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "seeds": len(seeds_out), "exchanges_per_seed": [seeds_out[str(s)]["exchange_count"] for s in SEEDS],
                      "tiny_exchanges": tiny_out["exchange_count"], "zero_max_abs": [zero_out[k]["max_abs_delta"] for k in zero_out],
                      "hand_beneficial_delta": hand_out["beneficial"]["delta"], "hand_harmful_delta": hand_out["harmful"]["delta"],
                      "cpu_core_hours": result["resource_use"]["cpu_core_hours"], "results_sha256": sha_file(out_path)}, indent=2))


if __name__ == "__main__":
    main()
