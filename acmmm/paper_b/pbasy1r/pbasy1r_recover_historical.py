#!/usr/bin/env python3
"""PB-ASY1R historical M2-M5 recovery with read-only parity checks.

Reads old PB-ASY1 private checkpoints/eval JSON+logits read-only; never writes
under the old private root. Produces:
- private recovered participant metrics for M2-M5 (no logits copied),
- public parity receipt summary (counts/max errors/hashes, no participant IDs).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PB = os.path.abspath(os.path.join(HERE, ".."))
for rel in ("pbasy", "pbasy1"):
    p = os.path.abspath(os.path.join(PB, rel))
    if p not in sys.path:
        sys.path.insert(0, p)

from pbasy_common import (  # noqa: E402
    ATOL_F64_METRIC, EXPECTED_T, PROTOCOL_SHA256 as OLD_PROTOCOL_SHA,
    REGIME_NAMES, SEEDS, arrival_schedule, evaluate_with_transition,
    evaluation_delay_trace, pnum, rotation_splits, save_json_atomic,
)
from pbn3b_data import WearDevRepository, sha256_file  # noqa: E402
from pbasy1r_common import (  # noqa: E402
    OLD_PRIVATE_ROOT, PRIVATE_ROOT, verify_protocol,
)

OLD_PARAM_COUNTS = {2: 490387, 3: 490771, 4: 491155, 5: 476692}
OLD_ARM_NAMES = {2: "synchronous_multimodal_gru", 3: "arrival_time_gru",
                 4: "delay_conditioned_gru", 5: "timestamp_correctable"}


def expected_updates(rotation: int) -> int:
    rot = rotation_splits(rotation)
    ids = sorted(rot["backbone_train"], key=pnum)
    return int(20 * sum(int(math.ceil(EXPECTED_T[pnum(x)] / 128.0)) for x in ids))


def main():
    # remove accidental stub import if any (kept file self-contained)
    t0 = time.time()
    verify_protocol()
    old = OLD_PRIVATE_ROOT
    ck_ok = True
    ck_errors = []
    ck_max_abs_meta = 0.0
    n_ck = 0
    training_costs = {str(a): {"elapsed_seconds": [], "updates": [],
                               "parameter_count": OLD_PARAM_COUNTS[a]} for a in (2, 3, 4, 5)}
    for m in (2, 3, 4, 5):
        for r in range(4):
            exp_up = expected_updates(r)
            rot = rotation_splits(r)
            exp_train = sorted(rot["backbone_train"], key=pnum)
            for seed in SEEDS:
                p = os.path.join(old, "checkpoints", f"method{m}_rotation{r}_seed{seed}.pt")
                mp = os.path.join(old, "checkpoints", f"method{m}_rotation{r}_seed{seed}_meta.json")
                n_ck += 1
                if not (os.path.isfile(p) and os.path.isfile(mp)):
                    ck_ok = False; ck_errors.append(f"missing m{m} r{r} s{seed}"); continue
                meta = json.load(open(mp, encoding="utf-8"))
                sha = sha256_file(p)
                checks = [
                    (meta.get("schema") == "cmj-pbasy1-checkpoint-v1", "schema"),
                    (meta.get("protocol_sha256") == OLD_PROTOCOL_SHA, "protocol"),
                    (int(meta.get("method", -1)) == m, "method"),
                    (meta.get("method_name") == OLD_ARM_NAMES[m], "method_name"),
                    (int(meta.get("rotation", -1)) == r, "rotation"),
                    (int(meta.get("seed", -1)) == seed, "seed"),
                    (int(meta.get("parameter_count", -1)) == OLD_PARAM_COUNTS[m], "param_count"),
                    (int(meta.get("epochs", -1)) == 20, "epochs"),
                    (int(meta.get("updates", -1)) == exp_up, "updates"),
                    (meta.get("checkpoint_sha256") == sha, "sha256"),
                    (int(meta.get("checkpoint_bytes", -1)) == int(os.path.getsize(p)), "bytes"),
                    (sorted(meta.get("backbone_train_participants", []), key=pnum) == exp_train, "split"),
                    (int(meta.get("chunk_size", -1)) == 128, "chunk_size"),
                    (abs(float(meta.get("grad_clip_norm", -1)) - 1.0) <= 1e-12, "grad_clip"),
                    (meta.get("optimizer") == {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "foreach": False}, "optimizer"),
                    (len(meta.get("epoch_losses", [])) == 20 and all(math.isfinite(float(x)) for x in meta["epoch_losses"]), "epoch_losses"),
                ]
                if m in (3, 4, 5):
                    checks.append(("methods 3-5 identical IID uniform [0,8] key PCG64 SeedSequence([9100,seed,rotation,epoch,participant_num])" in str(meta.get("delay_schedule_scope", "")), "delay_scope"))
                else:
                    checks.append(("natural synchronous" in str(meta.get("delay_schedule_scope", "")), "delay_scope"))
                for ok, tag in checks:
                    if not ok:
                        ck_ok = False
                        if len(ck_errors) < 20:
                            ck_errors.append(f"m{m} r{r} s{seed}:{tag}")
                training_costs[str(m)]["elapsed_seconds"].append(float(meta.get("elapsed_seconds", 0.0)))
                training_costs[str(m)]["updates"].append(int(meta.get("updates", 0)))
    # Labels cache via repository; load once per participant.
    repo = WearDevRepository()
    labels_cache = {}
    recovered = {
        "schema": "cmj-pbasy1r-recovered-historical-m2-m5-v1",
        "protocol_sha256_old": OLD_PROTOCOL_SHA,
        "source_root_read_only": old,
        "parameter_counts": {str(k): v for k, v in OLD_PARAM_COUNTS.items()},
        "training_costs": {},
        "metrics": {},
    }
    for arm in (2, 3, 4, 5):
        e = training_costs[str(arm)]["elapsed_seconds"]
        u = training_costs[str(arm)]["updates"]
        recovered["training_costs"][str(arm)] = {
            "parameter_count": OLD_PARAM_COUNTS[arm], "n_runs": len(e),
            "elapsed_seconds_mean": float(np.mean(e)), "elapsed_seconds_min": float(np.min(e)),
            "elapsed_seconds_max": float(np.max(e)), "elapsed_seconds_total": float(np.sum(e)),
            "updates_total": int(np.sum(u)), "updates_per_run": int(u[0]) if u else 0,
        }
    metric_ok = True
    metric_max = 0.0
    metric_violations = 0
    n_metric_participant_arms = 0
    n_metric_fields = 0
    ledger_ok = True
    ledger_errors = []
    n_eval_configs = 0
    n_eval_entries = 0
    logit_sha_ok = True
    parity_ok = True
    parity_max = 0.0
    metric_fields = ["ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18",
                     "transition_f1", "transition_accuracy", "transition_ce"]
    metric_abs_fields = ["ce", "accuracy", "macro_f1_19", "foreground_macro_f1_18",
                         "transition_f1", "transition_accuracy", "transition_ce"]
    for r in range(4):
        rot = rotation_splits(r)
        eval_ids = sorted(rot["evaluation"], key=pnum)
        for seed in SEEDS:
            ck_shas = {}
            for m in (2, 3, 4, 5):
                p = os.path.join(old, "checkpoints", f"method{m}_rotation{r}_seed{seed}.pt")
                ck_shas[str(m)] = sha256_file(p)
            for reg in REGIME_NAMES:
                cfg_dir = os.path.join(old, "eval", f"rotation{r}", f"seed{seed}")
                jp = os.path.join(cfg_dir, f"regime_{reg}.json")
                npz_p = os.path.join(cfg_dir, f"logits_{reg}.npz")
                n_eval_configs += 1
                if not (os.path.isfile(jp) and os.path.isfile(npz_p)):
                    ledger_ok = False; metric_ok = False
                    ledger_errors.append(f"missing eval r{r} s{seed} {reg}")
                    continue
                doc = json.load(open(jp, encoding="utf-8"))
                if doc.get("protocol_sha256") != OLD_PROTOCOL_SHA:
                    ledger_ok = False; ledger_errors.append("old protocol sha mismatch")
                if doc.get("logits_sha256") != sha256_file(npz_p):
                    logit_sha_ok = False
                for m in (2, 3, 4, 5):
                    if doc.get("checkpoint_sha256", {}).get(str(m)) != ck_shas[str(m)]:
                        logit_sha_ok = False
                z = np.load(npz_p, allow_pickle=False)
                recovered["metrics"].setdefault(str(r), {}).setdefault(str(seed), {})[reg] = {}
                for p in eval_ids:
                    n_eval_entries += 1
                    T = int(EXPECTED_T[pnum(p)])
                    if p not in labels_cache:
                        labels_cache[p] = np.asarray(repo.get_labels(p), dtype=np.int64)
                    labels = labels_cache[p]
                    delays = evaluation_delay_trace(reg, r, p, T)
                    sched = arrival_schedule(delays)
                    counts = np.asarray(sched["counts"], dtype=np.int64)
                    csha = hashlib.sha256(counts.tobytes()).hexdigest()
                    tsha = hashlib.sha256(np.ascontiguousarray(delays).tobytes()).hexdigest()
                    led = doc.get("arrival_ledgers", {}).get(p)
                    if led is None:
                        ledger_ok = False; ledger_errors.append(f"ledger missing r{r} s{seed} {reg} {p}")
                    else:
                        if led.get("trace_sha256") != tsha or int(led.get("T", -1)) != T:
                            ledger_ok = False
                        if not led.get("availability_equal_methods_3_to_7", False):
                            ledger_ok = False
                        if not led.get("counts_equal_methods_3_to_6", False):
                            ledger_ok = False
                        arms_led = led.get("arms", {})
                        for m in (3, 4, 5, 6, 7):
                            la = arms_led.get(str(m))
                            if la is None:
                                ledger_ok = False; continue
                            if int(la.get("n_arrivals", -1)) != int(sched["n_arrivals"]):
                                ledger_ok = False
                            if int(la.get("visual_rows_read", -1)) != int(sched["n_arrivals"]):
                                ledger_ok = False
                            if int(la.get("n_never_arrived", -1)) != int(sched["n_never"]):
                                ledger_ok = False
                            if la.get("trace_sha256") != tsha:
                                ledger_ok = False
                            if la.get("counts_by_row_sha256") != csha:
                                ledger_ok = False
                            if int(la.get("counts_by_row_sum", -1)) != int(counts.sum()):
                                ledger_ok = False
                    par = doc.get("parity", {}).get(p, {})
                    p75 = par.get("m7_vs_m5", {})
                    if int(p75.get("violations", 1)) != 0:
                        parity_ok = False
                    parity_max = max(parity_max, float(p75.get("max_abs", 0.0)))
                    pm = doc.get("per_participant", {}).get(p, {})
                    recovered["metrics"][str(r)][str(seed)][reg][p] = {}
                    for arm in (2, 3, 4, 5):
                        key = f"m{arm}_{p}"
                        if key not in z.files:
                            metric_ok = False; continue
                        lg = z[key]
                        calc = evaluate_with_transition(lg, labels)
                        stored = pm.get(str(arm))
                        if stored is None:
                            metric_ok = False; continue
                        entry = {}
                        for f in metric_fields:
                            gv = calc.get(f); sv = stored.get(f)
                            entry[f] = gv
                            if gv is None or sv is None:
                                if gv is not None or sv is not None:
                                    metric_ok = False
                            else:
                                d = abs(float(gv) - float(sv))
                                metric_max = max(metric_max, d)
                                n_metric_fields += 1
                                if d > ATOL_F64_METRIC:
                                    metric_ok = False; metric_violations += 1
                        for cntf in ("n_rows", "transition_n_rows"):
                            if int(calc.get(cntf, -1)) != int(stored.get(cntf, -2)):
                                metric_ok = False
                            entry[cntf] = int(calc.get(cntf, 0))
                        recovered["metrics"][str(r)][str(seed)][reg][p][str(arm)] = entry
                        n_metric_participant_arms += 1
                del z
    for arm in (2, 3, 4, 5):
        z = np.asarray(training_costs[str(arm)]["elapsed_seconds"], dtype=np.float64)
        recovered["training_costs"][str(arm)] = {
            "parameter_count": OLD_PARAM_COUNTS[arm], "n_runs": int(z.size),
            "elapsed_seconds_mean": float(z.mean()), "elapsed_seconds_min": float(z.min()),
            "elapsed_seconds_max": float(z.max()), "elapsed_seconds_total": float(z.sum()),
            "updates_total": int(np.sum(training_costs[str(arm)]["updates"])),
            "updates_per_run": int(training_costs[str(arm)]["updates"][0]),
        }
    status = "VERIFIED" if (ck_ok and metric_ok and ledger_ok and logit_sha_ok and parity_ok) else "FAILED"
    receipt = {
        "schema": "cmj-pbasy1r-historical-parity-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": verify_protocol(),
        "old_protocol_sha256": OLD_PROTOCOL_SHA,
        "status": status,
        "old_private_root_read_only": old,
        "checks": {
            "old_m2_m5_checkpoints_meta_hash_recipe": {"passed": bool(ck_ok), "n_checkpoints": n_ck,
                                                      "errors": ck_errors[:20]},
            "old_logit_sha256_and_checkpoint_links": {"passed": bool(logit_sha_ok),
                                                      "n_eval_configs": n_eval_configs},
            "stored_logit_metric_reconstruction": {
                "passed": bool(metric_ok), "participant_arm_entries": n_metric_participant_arms,
                "metric_field_comparisons": n_metric_fields, "max_abs": metric_max,
                "violations_over_1e-10": int(metric_violations)},
            "arrival_ledgers_equal_availability_traces": {
                "passed": bool(ledger_ok), "config_participant_entries": n_eval_entries,
                "errors": ledger_errors[:10]},
            "old_m7_replay_parity_entries": {"passed": bool(parity_ok), "max_abs": parity_max},
        },
        "parameter_counts": {str(k): v for k, v in OLD_PARAM_COUNTS.items()},
        "training_costs": recovered["training_costs"],
        "elapsed_seconds": float(time.time() - t0),
    }
    os.makedirs(os.path.join(PRIVATE_ROOT, "recovery"), exist_ok=True)
    save_json_atomic(os.path.join(PRIVATE_ROOT, "recovery", "historical_M2_M5_metrics.json"), recovered)
    save_json_atomic(os.path.join(HERE, "CMJ_PBASY1R_HISTORICAL_PARITY_RECEIPT.json"), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    if status != "VERIFIED":
        sys.exit(1)


if __name__ == "__main__":
    main()
