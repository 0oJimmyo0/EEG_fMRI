#!/usr/bin/env python3
"""PB-ASY1 evaluation on original evaluation groups for all arms/regimes/seeds."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PBL = os.path.abspath(os.path.join(HERE, "..", "pbasy"))
for p in (HERE, PBL):
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    ATOL_F32_ASY1, PRIVATE_ROOT, PROTOCOL_SHA256, REGIME_NAMES, RTOL_F32_ASY1,
    SEEDS, evaluate_with_transition, evaluation_delay_trace, pnum,
    rotation_splits, save_json_atomic, set_determinism, trace_sha256,
    verify_protocol,
)
from pbn3b_data import EXPECTED_T, WearDevRepository, sha256_file  # noqa: E402
from pbasy1_core import checkpoint_path, load_checkpoint, load_features  # noqa: E402
from pbasy1_infer import compare_logits, infer_trajectory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotation", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--regimes", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    verify_protocol()
    if args.rotation not in (0, 1, 2, 3) or args.seed not in SEEDS:
        raise SystemExit("invalid rotation/seed")
    torch.set_num_threads(4)
    set_determinism()
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    repo = WearDevRepository()
    rot = rotation_splits(args.rotation)
    eval_ids = sorted(rot["evaluation"], key=pnum)
    regimes = [x for x in args.regimes.split(",") if x] if args.regimes else list(REGIME_NAMES)
    # Load checkpoints 1-5.
    models = {}
    ckpt_shas = {}
    for m in (1, 2, 3, 4, 5):
        model, ck = load_checkpoint(m, args.rotation, args.seed, device=device)
        model.eval()
        models[m] = model
        ckpt_shas[str(m)] = sha256_file(checkpoint_path(m, args.rotation, args.seed))
    model5 = models[5]
    # Load eval participant tensors on device and labels CPU.
    data = {}
    for p in eval_ids:
        d = load_features(args.rotation, p, repo, device)
        d["labels_cpu"] = d["labels"].detach().cpu().numpy().astype(np.int64)
        data[p] = d
    # Precompute delay-independent methods 1 and 2 per participant once.
    base_logits = {}
    with torch.no_grad():
        for p in eval_ids:
            d = data[p]
            l1 = infer_trajectory(1, model5, models, d["inertial"], d["visual"], None)["logits"].detach().cpu().numpy().astype(np.float32)
            l2 = infer_trajectory(2, model5, models, d["inertial"], d["visual"], None)["logits"].detach().cpu().numpy().astype(np.float32)
            base_logits[p] = {1: l1, 2: l2}
    for regime in regimes:
        cfg_dir = os.path.join(PRIVATE_ROOT, "eval", f"rotation{args.rotation}", f"seed{args.seed}")
        os.makedirs(cfg_dir, exist_ok=True)
        json_path = os.path.join(cfg_dir, f"regime_{regime}.json")
        npz_path = os.path.join(cfg_dir, f"logits_{regime}.npz")
        if os.path.isfile(json_path) and os.path.isfile(npz_path) and not args.overwrite:
            print(f"ASY1_EVAL_SKIP rot={args.rotation} seed={args.seed} regime={regime}", flush=True)
            continue
        t0 = time.perf_counter()
        per_participant = {}
        logits_store = {}
        parity_summary = {}
        ledger_summary = {}
        for p in eval_ids:
            d = data[p]; T = int(d["T"]); labels = d["labels_cpu"]
            delays = evaluation_delay_trace(regime, args.rotation, p, T)
            tsha = trace_sha256(delays)
            arm_logits = {1: base_logits[p][1], 2: base_logits[p][2]}
            arm_ledgers = {}
            with torch.no_grad():
                for method in (3, 4, 5, 6, 7):
                    out = infer_trajectory(method, model5, models, d["inertial"], d["visual"], delays)
                    arm_logits[method] = out["logits"].detach().cpu().numpy().astype(np.float32)
                    led = dict(out["ledger"])
                    led.pop("origins", None); led.pop("arrivals", None)
                    if "counts_by_row" in led:
                        counts = np.asarray(led.pop("counts_by_row"), dtype=np.int64)
                        led["counts_by_row_sum"] = int(counts.sum())
                        led["counts_by_row_sha256"] = hashlib.sha256(counts.tobytes()).hexdigest()
                    led.pop("ledger_chunks", None)
                    arm_ledgers[method] = led
            # Add method1/2 ledger semantics.
            arm_ledgers[1] = {"n_arrivals": 0, "n_never_arrived": 0, "visual_rows_read": 0,
                              "mode": "inertial_only"}
            arm_ledgers[2] = {"n_arrivals": T, "n_never_arrived": 0, "visual_rows_read": T,
                              "mode": "privileged_synchronous"}
            # Verify equal observation availability across methods 3-7 using trace hash/count.
            avail_ok = all(arm_ledgers[m].get("trace_sha256") == tsha for m in (3, 4, 5, 6, 7))
            counts_ok = len({arm_ledgers[m].get("counts_by_row_sha256") for m in (3, 4, 5, 6)}) <= 1
            n_arr = int(np.sum(delays < 0) * 0)
            # parity method7 vs5 and method6 vs5
            par75 = compare_logits(torch.as_tensor(arm_logits[7]), torch.as_tensor(arm_logits[5]),
                                   ATOL_F32_ASY1, RTOL_F32_ASY1)
            par65 = compare_logits(torch.as_tensor(arm_logits[6]), torch.as_tensor(arm_logits[5]),
                                   ATOL_F32_ASY1, RTOL_F32_ASY1)
            if par75["violations"] > 0:
                raise RuntimeError(f"method7 replay parity failed {p} {regime}: {par75}")
            parity_summary[p] = {"m7_vs_m5": par75, "m6_vs_m5": par65}
            ledger_summary[p] = {"trace_sha256": tsha, "T": T,
                                 "availability_equal_methods_3_to_7": bool(avail_ok),
                                 "counts_equal_methods_3_to_6": bool(counts_ok),
                                 "arms": arm_ledgers}
            pm = {}
            for method in range(1, 8):
                lg = arm_logits[method]
                logits_store[f"m{method}_{p}"] = lg
                met = evaluate_with_transition(lg, labels)
                pm[str(method)] = met
            per_participant[p] = pm
        tmp_npz = npz_path + ".tmp.npz"
        np.savez(tmp_npz, **logits_store)
        os.replace(tmp_npz, npz_path)
        doc = {
            "schema": "cmj-pbasy1-eval-private-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol_sha256": PROTOCOL_SHA256,
            "rotation": int(args.rotation), "seed": int(args.seed), "regime": regime,
            "evaluation_participants": eval_ids,
            "checkpoint_sha256": ckpt_shas,
            "per_participant": per_participant,
            "arrival_ledgers": ledger_summary,
            "parity": parity_summary,
            "logits_path": npz_path,
            "logits_sha256": sha256_file(npz_path),
            "elapsed_seconds": float(time.perf_counter() - t0),
        }
        save_json_atomic(json_path, doc)
        save_json_atomic(os.path.join(cfg_dir, f"DONE_{regime}.json"),
                         {"rotation": args.rotation, "seed": args.seed, "regime": regime,
                          "protocol_sha256": PROTOCOL_SHA256, "logits_sha256": doc["logits_sha256"]})
        parmax = max(max(v["m7_vs_m5"]["max_abs"], v["m6_vs_m5"]["max_abs"]) for v in parity_summary.values())
        print(f"ASY1_EVAL_DONE rot={args.rotation} seed={args.seed} regime={regime} "
              f"elapsed={doc['elapsed_seconds']:.1f}s max_parity_abs={parmax:.3e}", flush=True)


if __name__ == "__main__":
    main()
