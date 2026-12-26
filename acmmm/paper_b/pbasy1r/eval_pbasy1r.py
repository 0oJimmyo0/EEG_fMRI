#!/usr/bin/env python3
"""PB-ASY1R evaluation of new arms on original evaluation groups.

Eligible new arms: R1,R2,R3 on all 7 original regimes; R4,R5,R6 on fixed0 only.
Stores per-config logits npz + metrics/ledger JSON under new private root.
"""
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
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    REGIME_NAMES, SEEDS, arrival_schedule, evaluate_with_transition,
    evaluation_delay_trace, load_labels_and_features, pnum, rotation_splits,
    save_json_atomic, set_determinism, trace_sha256,
)
from pbn3b_data import WearDevRepository, sha256_file  # noqa: E402
from pbasy1_core import load_features  # noqa: E402
from pbasy1r_common import (  # noqa: E402
    NEW_ARMS, PRIVATE_ROOT, PROTOCOL_SHA256, verify_protocol,
)
from pbasy1r_core import (  # noqa: E402
    infer_new_arm, load_new_checkpoint, new_checkpoint_path,
)


def arms_for_regime(reg: str):
    return list(NEW_ARMS) if reg == "fixed0" else ["R1", "R2", "R3"]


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
    models = {}
    ckpt_shas = {}
    for arm in NEW_ARMS:
        model, _ck = load_new_checkpoint(arm, args.rotation, args.seed, device=device)
        model.eval()
        models[arm] = model
        ckpt_shas[arm] = sha256_file(new_checkpoint_path(arm, args.rotation, args.seed))
    data = {}
    for p in eval_ids:
        d = load_features(args.rotation, p, repo, device)
        d["labels_cpu"] = d["labels"].detach().cpu().numpy().astype(np.int64)
        data[p] = d
    for regime in regimes:
        cfg_dir = os.path.join(PRIVATE_ROOT, "eval", f"rotation{args.rotation}", f"seed{args.seed}")
        os.makedirs(cfg_dir, exist_ok=True)
        json_path = os.path.join(cfg_dir, f"regime_{regime}.json")
        npz_path = os.path.join(cfg_dir, f"logits_{regime}.npz")
        if os.path.isfile(json_path) and os.path.isfile(npz_path) and not args.overwrite:
            print(f"ASY1R_EVAL_SKIP rot={args.rotation} seed={args.seed} regime={regime}", flush=True)
            continue
        t0 = time.perf_counter()
        arms_reg = arms_for_regime(regime)
        per_participant = {}
        logits_store = {}
        ledger_summary = {}
        for p in eval_ids:
            d = data[p]
            T = int(d["T"])
            labels = d["labels_cpu"]
            delays = evaluation_delay_trace(regime, args.rotation, p, T)
            tsha = trace_sha256(delays)
            sched = arrival_schedule(delays)
            counts = np.asarray(sched["counts"], dtype=np.int64)
            csha = hashlib.sha256(counts.tobytes()).hexdigest()
            arm_logits = {}
            arm_ledgers = {}
            with torch.no_grad():
                for arm in arms_reg:
                    lg, out = infer_new_arm(arm, models[arm], d["inertial"], d["visual"],
                                            delays, chunk_size=128)
                    lg_np = lg.detach().cpu().numpy().astype(np.float32)
                    arm_logits[arm] = lg_np
                    key = f"{arm}_{p}"
                    logits_store[key] = lg_np
                    ls = out.get("ledger_summary", out.get("ledger", {}))
                    n_arr = int(ls.get("n_arrivals", sched["n_arrivals"]))
                    n_never = int(ls.get("n_never_arrived", sched["n_never"]))
                    if n_arr != int(sched["n_arrivals"]) or n_never != int(sched["n_never"]):
                        raise RuntimeError(f"ledger mismatch {arm} {regime} {p}")
                    led = {
                        "T": T, "n_arrivals": n_arr,
                        "n_never_arrived": n_never,
                        "visual_rows_read": int(n_arr),
                        "trace_sha256": tsha,
                        "counts_by_row_sum": int(counts.sum()),
                        "counts_by_row_sha256": csha,
                        "mode": "timestamp_correctable" if arm in ("R1", "R2", "R4", "R5") else "arrival_delay_conditioned",
                        "transport": True if arm in ("R1", "R2", "R4", "R5") else None,
                    }
                    arm_ledgers[arm] = led
            all_trace = {arm_ledgers[a]["trace_sha256"] for a in arms_reg}
            all_counts = {arm_ledgers[a]["counts_by_row_sha256"] for a in arms_reg}
            all_arr = {arm_ledgers[a]["n_arrivals"] for a in arms_reg}
            all_visual = {arm_ledgers[a]["visual_rows_read"] for a in arms_reg}
            avail_ok = (len(all_trace) == 1 and tsha in all_trace and len(all_counts) == 1
                        and csha in all_counts and len(all_arr) == 1 and len(all_visual) == 1
                        and all_arr == {int(sched["n_arrivals"])} and all_visual == {int(sched["n_arrivals"])})
            if not avail_ok:
                raise RuntimeError(f"availability/ledger inconsistency {regime} {p}")
            ledger_summary[p] = {
                "trace_sha256": tsha, "T": T,
                "availability_equal_across_eligible_arms": True,
                "counts_equal_across_eligible_arms": True,
                "n_arrivals": int(sched["n_arrivals"]),
                "n_never_arrived": int(sched["n_never"]),
                "arms": arm_ledgers,
            }
            pm = {}
            for arm in arms_reg:
                pm[arm] = evaluate_with_transition(arm_logits[arm], labels)
            per_participant[p] = pm
        tmp_npz = npz_path + ".tmp.npz"
        np.savez(tmp_npz, **logits_store)
        os.replace(tmp_npz, npz_path)
        doc = {
            "schema": "cmj-pbasy1r-eval-private-v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol_sha256": PROTOCOL_SHA256,
            "rotation": int(args.rotation), "seed": int(args.seed), "regime": regime,
            "eligible_arms": arms_reg,
            "evaluation_participants": eval_ids,
            "checkpoint_sha256": {a: ckpt_shas[a] for a in arms_reg},
            "per_participant": per_participant,
            "arrival_ledgers": ledger_summary,
            "logits_path": npz_path,
            "logits_sha256": sha256_file(npz_path),
            "elapsed_seconds": float(time.perf_counter() - t0),
        }
        save_json_atomic(json_path, doc)
        save_json_atomic(os.path.join(cfg_dir, f"DONE_{regime}.json"),
                         {"rotation": args.rotation, "seed": args.seed, "regime": regime,
                          "protocol_sha256": PROTOCOL_SHA256,
                          "logits_sha256": doc["logits_sha256"]})
        print(f"ASY1R_EVAL_DONE rot={args.rotation} seed={args.seed} regime={regime} "
              f"arms={len(arms_reg)} elapsed={doc['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
