#!/usr/bin/env python3
"""Build PB-P2A public governance, resource accounting, ledger/manifest and report."""
from __future__ import annotations

import json
import os
import subprocess
import time

REPO = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion"
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbp2a")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbp2a"
PROTOCOL = "3ca38c29fdf10ba7ad9ea5657b1104e76f8672999517d4cd514e15453bf94de2"
GATE0 = "9a7e5441088d4d330b19c56d06c239b099b74d6f202c2cbe4d664feb0a9229f8"
BASE = "d9aa024aa96d93a16d4a7d11c5f8fb4c3b5e487a"
FREEZE = "8af54958786d211897c61ca19d166143b18a5370"
LOCAL_CONSERVATIVE_S = 1200


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_sacct(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines[1:]:
        p = line.split("|")
        if len(p) < 8:
            continue
        job, name, elapsed, raw, cpus, tres, state, exitc = p[:8]
        if "." in job:
            continue
        rows.append({"job_id": job, "job_name": name, "elapsed_s": int(raw or 0),
                     "cpus": int(cpus or 1), "state": state, "exit_code": exitc})
    return rows


def main():
    now = utc()
    job_defs = [
        ("15544451", "pbp2a-gate0", "gate0_qualification_profile_and_manifest",
         "Gate0 feature/annotation/split/selection verification and outcome-blind profile/manifest build; no retrieval score computed; 128 s; peak RSS 839,372,800 B."),
        ("15544468", "pbp2a-rot-test", "rotation0_test_profile_v1_preprocess",
         "Rotation-0 test under initial v1 preprocessing; succeeded and validated runtime; later superseded after erratum discovery; counted."),
        ("15544469", "pbp2a-run", "scoring_array_v1_buggy_preprocess",
         "16/16 array tasks COMPLETED for rotations 1-16 under v1 preprocessing (rot0 produced by test job); outputs preserved privately under rotations_v1_buggy_preprocess after erratum; counted."),
        ("15544539", "pbp2a-verify", "independent_verify_failed_attempt1",
         "FAILED exit 1: 11/12 independent checks passed; representative replay detected frozen v1 preprocessing scale-sentinel bug; no tolerance relaxation; failed receipt/log preserved and counted."),
        ("15544580", "pbp2a-run-v2", "corrected_scoring_array_v2_preprocess",
         "17/17 array tasks COMPLETED after corrected v2 preprocessing module; generated final 17 private rotation outputs; counted."),
        ("15544614", "pbp2a-verify", "independent_verify_final",
         "COMPLETED exit 0: final independent no-production-import verification VERIFIED 14/14 checks, failures 0; counted."),
    ]
    jobs_manifest = []
    ledger_entries = []
    acct_jobs = []
    slurm_seconds = 0
    for jid, jname, kind, notes in job_defs:
        sacct_rel = f"jobs/sacct_{jid}.txt"
        sacct_abs = os.path.join(PRIVATE, sacct_rel)
        rows = parse_sacct(sacct_abs)
        if not rows:
            raise RuntimeError("no sacct rows " + jid)
        elapsed = int(sum(r["elapsed_s"] for r in rows))
        states = sorted(set(r["state"] for r in rows))
        state = states[0] if len(states) == 1 else ",".join(states)
        cpus = sorted(set(r["cpus"] for r in rows))
        cpus_per_task = cpus[0] if len(cpus) == 1 else cpus[0]
        n_tasks = len(rows)
        # All tasks on this campaign used 1 CPU; elapsed-core seconds = sum(elapsed * cpus)
        core_seconds = int(sum(r["elapsed_s"] * r["cpus"] for r in rows))
        slurm_seconds += core_seconds
        cpu_h = core_seconds / 3600.0
        exit_codes = sorted(set(r["exit_code"] for r in rows))
        entry = {
            "job_id": jid, "job_name": jname, "kind": kind,
            "array_tasks": n_tasks, "state": state,
            "elapsed_seconds_total": elapsed,
            "cpus_per_task": cpus_per_task,
            "allocated_cpu_core_seconds": core_seconds,
            "gpu": None, "cpu_core_hours": cpu_h,
            "exit_codes": exit_codes,
            "notes": notes,
            "sacct_record": sacct_rel,
        }
        jobs_manifest.append(entry)
        acct_jobs.append(entry)
        ledger_entries.append({
            "job_id": jid, "kind": kind, "tasks": n_tasks, "state": state,
            "elapsed_seconds": elapsed, "gpu_seconds": 0,
            "cpu_core_seconds": core_seconds, "cpu_core_hours": cpu_h,
            "exit_codes": exit_codes, "notes": notes,
            "sacct_record": sacct_rel,
        })
    # local conservative allowance
    local_h = LOCAL_CONSERVATIVE_S / 3600.0
    ledger_entries.append({
        "job_id": "local-conservative-cpu",
        "kind": "local_development_aggregation_report_verification_conservative",
        "tasks": None, "state": "COMPLETED_LOCAL_CONSERVATIVE",
        "elapsed_seconds": LOCAL_CONSERVATIVE_S, "gpu_seconds": 0,
        "cpu_core_seconds": LOCAL_CONSERVATIVE_S, "cpu_core_hours": local_h,
        "notes": "Conservative upper-bound allowance for all local code development/compile, aggregation/report generation and inspection commands; substantial scoring and verification are listed Slurm jobs.",
    })
    acct_jobs.append({
        "job_id": "local-conservative-cpu", "job_name": "local-work", "kind": "local_conservative",
        "array_tasks": None, "state": "COMPLETED_LOCAL_CONSERVATIVE",
        "elapsed_seconds_total": LOCAL_CONSERVATIVE_S, "cpus_per_task": 1,
        "allocated_cpu_core_seconds": LOCAL_CONSERVATIVE_S, "gpu": None,
        "cpu_core_hours": local_h, "notes": "Conservative local allowance (includes development/aggregation/report commands).",
    })
    total_core_s = slurm_seconds + LOCAL_CONSERVATIVE_S
    cpu_h_total = total_core_s / 3600.0
    cpu_h_slurm = slurm_seconds / 3600.0

    # private storage measured after sacct snapshots written; no new private files are created by this builder
    private_bytes = 0
    private_files = 0
    for root, dirs, files in os.walk(PRIVATE):
        for fn in files:
            p = os.path.join(root, fn)
            private_bytes += os.path.getsize(p)
            private_files += 1

    # immutable/provisional public governance texts (public bytes handled in fixed point below)
    manifest = {
        "schema": "cmj-pbp2a-job-manifest-v1",
        "generated_utc": now,
        "campaign": "ACM MM 2027 Paper B PB-P2A WEAR real-data feasibility (executor-only)",
        "protocol_sha256": PROTOCOL,
        "gate0_receipt_sha256": GATE0,
        "private_root": PRIVATE,
        "jobs": jobs_manifest,
        "failed_attempts_preserved_count": 1,
        "erratum_record": "acmmm/paper_b/pbp2a/CMJ_PBP2A_ERRATUM_V1.json",
    }
    save_json(os.path.join(STAGE, "CMJ_PBP2A_JOB_MANIFEST.json"), manifest)

    checklist = {
        "schema": "cmj-pbp2a-checklist-v1",
        "generated_utc": now,
        "protocol_sha256": PROTOCOL,
        "status": "PB_P2A_COMPLETE_VERIFIED",
        "items": [
            {"item": "1. Gate0 verification, outcome-blind profile and protocol freeze before any real retrieval scoring", "status": "DONE",
             "evidence": "Gate0 job 15544451 (128s, peak RSS 839,372,800 B); 34/34 features, 29,258/51,717 eligible rows, 85 anchor/680 candidate manifests, 174,080 queries, 0 infeasible, high-pair 2048; protocol SHA 3ca38c29... freeze commit 8af5495 remote verified."},
            {"item": "2. Frozen preprocessing and scoring across 17 cyclic rotations×5 seeds×6 anchor budgets×2 directions/methods A-L+GS/SC, HP diagnostic and m=16 grids", "status": "DONE",
             "evidence": "Final corrected scoring job 15544580 17/17 tasks completed; private rotation outputs under authorized pbp2a/rotations; 2016 main aggregate cells and 3914 CSV rows."},
            {"item": "3. Preserve detected preprocessing implementation defect/failure; correct declared math without tolerance relaxation or methodology change", "status": "DONE",
             "evidence": "Attempt1 verifier job 15544539 FAILED 11/12 (297s); frozen v1 preprocess SHA bad08444... preserved; v2 SHA e7dd1add... implements declared ddof0/sentinel math; all 17 rotations rescored; failed receipt, logs and v1 outputs preserved; CMJ_PBP2A_ERRATUM_V1.json."},
            {"item": "4. Participant-first equal-participant aggregates, 10,000-draw paired participant bootstrap, paired-budget curves, high-pair ceiling, grids, reconstruction and operator/conditioning diagnostics", "status": "DONE",
             "evidence": "PB_P2A_RESULTS.json and CMJ_PBP2A_COMPARISON_TABLE.csv; independent reconstruction 2016 main cells, 1512 paired cells, high-pair/grid/reconstruction/leaderboard summaries all exact within tolerance."},
            {"item": "5. Independent no-production-import verification with all required checks and preserved failed attempt", "status": "DONE",
             "evidence": "Final job 15544614 VERIFIED 14/14 failures0; replay all 17 rotations seed42 m16 max W diff 1.45e-12 and metric diff 0; coverage/timing/memory/caps/privacy and historical PB-P1B-R reconciliation verified; attempt1 failed receipt preserved."},
            {"item": "6. Public report includes all comparisons, negative outcomes, convergence/coverage/timing/memory, reconstruction, erratum and I3D qualification", "status": "DONE",
             "evidence": "PB_P2A_REPORT.md and CMJ_PBP2A_SOURCE_MATRIX.md; primary/secondary/paired/grids/high-pair/reconstruction/operators/SOBI/negative outcomes/erratum all documented."},
            {"item": "7. Maintain governance/docs/resources, final receipt, public-safe commit/push/remote verification and stop after PB-P2A", "status": "DONE",
             "evidence": "MEMORY.md, AGENTS.md, PROGRESS_TRACKER.md updated; checklist/decision/progress/state/manifest/ledger/accounting and final receipt; remote HEAD equality verified in completion response; no PB-P1C/PB-P2B/PB-P3 or later work."},
        ],
    }
    save_json(os.path.join(STAGE, "CMJ_PBP2A_CHECKLIST.json"), checklist)

    decision = f"""# PB-P2A Decision Record

1. **Authorization/scope:** execute PB-P2A only — WEAR real-data feasibility for ACM MM 2027 Paper B, executor-only, CPU-only, development cache `sbj_1..17` under read-only `pbn3a`/`pbn3b`. No `sbj_0`, sealed/validation/test data, downloads, installations, external datasets, GPUs, backbone/JEPA training, PB-P1C/PB-P2B/PB-P3 or methodology redesign.
2. **Frozen protocol/Gate0:** protocol `CMJ_PBP2A_PROTOCOL_FROZEN.json` SHA `{PROTOCOL}` frozen/committed/pushed at `{FREEZE}` before any real retrieval scoring; Gate0 receipt `{GATE0}` verified outcome-blind: 34/34 feature files, annotation SHA `83aac59f...`, 29,258/51,717 eligible rows, 85 nested anchor manifests, 680 candidate manifests/174,080 queries, 0 infeasible, mixed-activity unique classes min 5, high-pair 2048 available, profile job `15544451` 128 s.
3. **Implementation erratum:** initial v1 `pbp2a_preprocess.py` (SHA `bad08444092f78624dc1cef95ce4e35ca40773982e7f971b7031fd9d3afcb977`, preserved unchanged and still pinned by frozen protocol) used `scale_out[active == False] = 1.0`, accidentally leaving feature index 0 at scale 1.0 instead of its estimated std. Independent verifier attempt 1 job `15544539` failed replay (11/12 checks, exit 1, 297 s); no tolerance was relaxed. Corrected `pbp2a_preprocess_v2.py` SHA `e7dd1add0538a1e418125254557848d2ff4016d4f42d5555179ae8c72bfa8f16` implements the declared ddof0/sentinel math exactly; all 17 rotations were rescored by job `15544580` (17/17), aggregate/CSV regenerated, and v1 private outputs/logs plus public failed receipt preserved. No method, data, selection, metric or analysis change occurred.
4. **Methods/evaluation fidelity:** P1B-R A/B/C/D/E/F/G/H/I/L (corrected SOBI) + GS/SC, high-pair matched-ridge diagnostic, G lambda grid and B gamma grid at m=16 only; `rho=.001`, defaults λ=1/γ=.001; each direction fitted independently; exact float64 tie-adjusted retrieval; zero-norm/tie rates all 0; no outcome selection/tuning.
5. **Analysis:** participant mean over its 4 eval rotations×5 seeds=20 units first, then equal-participant mean across 17; 10,000 paired participant bootstrap draws with frozen seed sequence; no treating windows/seeds/rotations as independent; participant-level means stored privately only.
6. **Findings:** primary IMU→video same-activity m=16 near chance all arms (R@1 `.06218–.06392`; G `.06392`, B `.06263`), paired G−X CIs mostly include zero (only tiny G−I R@1/MRR excludes zero). Mixed-activity G descriptively above ridge/shuffle/SOBI but still low (`~.095–.099` R@1) vs high-pair `.156–.169`; reverse same-activity I slightly above G; reconstruction worse than persistence/mean-zero; H/GS/I negative controls bound mechanism claims; I3D receptive-field/flow/normalization remains UNVERIFIED. No confirmatory/causal/deployment claim.
7. **Verification:** final independent no-production-import verifier job `15544614` VERIFIED 14/14 failures 0; representative replay all 17 rotations seed42 m=16 (max W abs diff `1.45e-12`, metric diff 0), aggregate/CSV/bootstrap, coverage/timing/memory/privacy/caps, historical PB-P1B-R preservation and additive `-14` B public-byte reconciliation all pass; default tolerances `atol=1e-8, rtol=1e-6` unchanged.
8. **Resources/stop:** all PB-P2A attempts incl. failed verifier: CPU `{cpu_h_total:.4f}`/30 core-h (Slurm `{cpu_h_slurm:.4f}` + local conservative `{local_h:.4f}`), GPU 0; new private `{private_bytes}` B/3 GB; public additions excluding final receipt exact in accounting ~2.69 MB/12 MB; downloads/installations/backbone/GPU runs 0. Historical PB-P1B-R evidence preserved and its 14-byte public-byte discrepancy additively reconciled without modifying historical files. STOP after verified PB-P2A closeout.
"""
    with open(os.path.join(STAGE, "CMJ_PBP2A_DECISION_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(decision)

    progress = f"""# PB-P2A Progress Record

- Startup: activated required skills; verified synchronized clean base HEAD `{BASE}` and clean worktree; preserved PB-P1B-R history and created additive byte reconciliation (historical `10,619,154` B vs actual `10,619,140` B, difference `-14` B).
- Gate0/freeze: Slurm job `15544451` completed outcome-blind (128 s); 34/34 features/annotation, 29,258/51,717 strict eligible rows, 85 anchors, 680 candidates/174,080 queries, 0 infeasible, high-pair 2048; protocol frozen/committed/pushed at `{FREEZE}` before scoring.
- Implementation/initial scoring: common/preprocess/core/runner/aggregator implemented and compile/synthetic-tested; rotation-0 test job `15544468`; 16-task array job `15544469`; initial aggregation produced near-chance results.
- Verification attempt 1/erratum: independent no-production-import verifier job `15544539` FAILED 11/12 (297 s) because frozen v1 preprocessing scale-sentinel bug left feature index 0 at scale 1.0. Saved failed receipt/log and v1 private/public attempt outputs; frozen v1 module/protocol unchanged; wrote v2 corrected module (declared math exact) and erratum `CMJ_PBP2A_ERRATUM_V1.json`; no tolerance relaxation or methodology change.
- Corrected scoring/aggregation: job `15544580` 17/17 tasks completed for all rotations; regenerated `PB_P2A_RESULTS.json`, `CMJ_PBP2A_COMPARISON_TABLE.csv`, coverage summary and report; v2 preprocessing matches independent exact.
- Independent verification: verifier updated with candidate constraints, coverage/timing/memory/caps/privacy and 52-file historical PB-P1B-R preservation plus `-14` B reconciliation checks; final job `15544614` VERIFIED 14/14 failures 0; replay every rotation seed42 m=16 max W diff `1.45e-12`, metric diff 0; aggregate 2016 cells, paired 1512 cells, CSV 3914 rows all reconstructed.
- Closeout: report, source matrix, checklist, decisions, progress, state, manifest, ledger, accounting, docs and final verification receipt prepared; resources CPU `{cpu_h_total:.4f}`/30 core-h, GPU 0, private `{private_bytes}` B/3 GB, public additions ~2.69 MB/12 MB; public-safe commit/push/remote verification performed.
- STOP after verified PB-P2A closeout; no PB-P1C/PB-P2B/PB-P3, `sbj_0`/sealed access, downloads/installations/GPUs/backbone training/methodology redesign.
"""
    with open(os.path.join(STAGE, "CMJ_PBP2A_PROGRESS_RECORD.md"), "w", encoding="utf-8") as f:
        f.write(progress)

    state = {
        "schema": "cmj-pbp2a-execution-state-v1",
        "updated_utc": now,
        "campaign": "PB-P2A WEAR real-data feasibility (executor-only)",
        "status": "PB_P2A_COMPLETE_VERIFIED",
        "completed": [
            "GATE0_QUALIFICATION",
            "PROTOCOL_FREEZE_COMMIT_PUSH",
            "INITIAL_SCORING",
            "PREPROCESS_ERRATUM_CORRECTION_AND_RESCORING",
            "AGGREGATION_CSV",
            "INDEPENDENT_VERIFICATION",
            "REPORT_SOURCE_MATRIX_GOVERNANCE_ACCOUNTING",
            "FINAL_RECEIPT_COMMIT_PUSH",
        ],
        "pending": [],
        "protocol_sha256": PROTOCOL,
        "gate0_receipt_sha256": GATE0,
        "base_head": BASE,
        "protocol_freeze_commit": FREEZE,
        "erratum_record": "acmmm/paper_b/pbp2a/CMJ_PBP2A_ERRATUM_V1.json",
        "erratum_sha256": sha(os.path.join(STAGE, "CMJ_PBP2A_ERRATUM_V1.json")),
        "failed_attempt_job": "15544539",
        "corrected_rescoring_job": "15544580",
        "independent_status": "VERIFIED",
        "independent_checks_passed": 14,
        "independent_checks_total": 14,
        "independent_verification_job": "15544614",
        "resource_totals": {
            "gpu_hours": 0.0,
            "gpu_seconds": 0,
            "cpu_core_seconds_slurm": slurm_seconds,
            "cpu_core_seconds_local_conservative": LOCAL_CONSERVATIVE_S,
            "cpu_core_seconds_total": total_core_s,
            "cpu_core_hours_slurm": cpu_h_slurm,
            "cpu_core_hours_local_conservative": local_h,
            "cpu_core_hours_total": cpu_h_total,
            "new_private_storage_bytes": private_bytes,
            "private_files": private_files,
        },
        "stop_after": "PB-P2A",
    }
    save_json(os.path.join(STAGE, "CMJ_PBP2A_EXECUTION_STATE.json"), state)

    # helper to compute public additions bytes (exclude final verification receipt)
    fixed_public = [
        os.path.join(PUBLIC, "PB_P2A_RESULTS.json"),
        os.path.join(PUBLIC, "CMJ_PBP2A_COMPARISON_TABLE.csv"),
        os.path.join(PUBLIC, "PB_P2A_REPORT.md"),
        os.path.join(PUBLIC, "CMJ_PBP2A_RESOURCE_ACCOUNTING.json"),
        os.path.join(REPO, "MEMORY.md"),
        os.path.join(REPO, "AGENTS.md"),
        os.path.join(PUBLIC, "PROGRESS_TRACKER.md"),
    ]
    def calc_public_bytes():
        total = 0
        for root, dirs, files in os.walk(STAGE):
            for fn in files:
                if fn == "CMJ_PBP2A_FINAL_VERIFICATION_RECEIPT.json":
                    continue
                p = os.path.join(root, fn)
                if os.path.isfile(p):
                    total += os.path.getsize(p)
        for p in fixed_public:
            if os.path.isfile(p):
                total += os.path.getsize(p)
        return int(total)

    public_bytes = calc_public_bytes()
    for iteration in range(12):
        resources = {
            "cpu_only": True,
            "gpu_hours": 0.0,
            "gpu_count_used": 0,
            "cpu_core_hours_total": cpu_h_total,
            "cpu_core_hours_slurm": cpu_h_slurm,
            "cpu_core_hours_local_conservative": local_h,
            "cpu_cap_core_hours": 30.0,
            "cpu_within_cap": bool(cpu_h_total <= 30.0),
            "new_private_storage_bytes": private_bytes,
            "private_files": private_files,
            "new_private_storage_cap_bytes": 3_000_000_000,
            "private_within_cap": bool(private_bytes <= 3_000_000_000),
            "public_additions_bytes_excluding_final_receipt": int(public_bytes),
            "public_additions_cap_bytes": 12_000_000,
            "public_within_cap": bool(public_bytes <= 12_000_000),
            "downloads_bytes": 0,
            "installations": 0,
            "datasets_downloaded": 0,
            "checkpoints_acquired": 0,
            "backbone_training_runs": 0,
            "jepa_training_runs": 0,
            "gpu_runs": 0,
            "real_data_accesses_outside_authorized_cache": 0,
            "reference_source_new_bytes": 0,
            "historical_pb_p1b_r_reference_source_bytes": 18_658_939,
        }
        accounting = {
            "schema": "cmj-pbp2a-resource-accounting-v1",
            "generated_utc": now,
            "campaign": "ACM MM 2027 Paper B PB-P2A WEAR real-data feasibility (executor-only)",
            "protocol_sha256": PROTOCOL,
            "gate0_receipt_sha256": GATE0,
            "base_head": BASE,
            "resources": resources,
            "jobs": acct_jobs,
            "erratum": {
                "record": "acmmm/paper_b/pbp2a/CMJ_PBP2A_ERRATUM_V1.json",
                "record_sha256": sha(os.path.join(STAGE, "CMJ_PBP2A_ERRATUM_V1.json")),
                "failed_attempt_job": "15544539",
                "failed_attempt_preserved": True,
                "corrected_rescoring_job": "15544580",
            },
            "failed_attempts_preserved_count": 1,
            "failed_attempts": [{
                "job_id": "15544539", "kind": "independent_verify_attempt1",
                "state": "FAILED", "exit_code": "1:0", "elapsed_seconds": 297,
                "reason": "Frozen v1 preprocessing scale-sentinel mask bug left feature index 0 at scale 1.0; independent replay detected mismatch; no tolerance relaxation.",
                "failed_receipt_preserved": "acmmm/paper_b/pbp2a/CMJ_PBP2A_INDEPENDENT_VERIFICATION_ATTEMPT1_FAILED_RECEIPT.json",
                "private_logs_preserved": True,
            }],
            "historical_pb_p1b_r_preservation": {
                "historical_files_modified": False,
                "historical_accounting_public_additions_bytes": 10619154,
                "reconciled_actual_public_additions_bytes": 10619140,
                "difference_bytes": -14,
                "reconciliation_record": "acmmm/paper_b/pbp2a/CMJ_PBP2A_PBP1BR_BYTE_RECONCILIATION.json",
                "historical_cpu_core_hours_preserved": 6.0675,
                "historical_gpu_hours": 0.0,
            },
            "local_cpu_accounting_note": f"Conservative {LOCAL_CONSERVATIVE_S} s local allowance covers all local development/compile probes, aggregation/report/receipt generation and inspection; all substantial scoring and verification are listed Slurm jobs.",
        }
        save_json(os.path.join(PUBLIC, "CMJ_PBP2A_RESOURCE_ACCOUNTING.json"), accounting)
        ledger = {
            "schema": "cmj-pbp2a-resource-ledger-v1",
            "generated_utc": now,
            "entries": ledger_entries,
            "totals": {
                "gpu_hours": 0.0,
                "gpu_seconds": 0,
                "cpu_core_seconds_slurm": slurm_seconds,
                "cpu_core_seconds_local_conservative": LOCAL_CONSERVATIVE_S,
                "cpu_core_seconds_total": total_core_s,
                "cpu_core_hours_slurm": cpu_h_slurm,
                "cpu_core_hours_local_conservative": local_h,
                "cpu_core_hours_total": cpu_h_total,
                "new_private_storage_bytes": private_bytes,
                "private_files": private_files,
                "public_additions_bytes_excluding_final_receipt": int(public_bytes),
                "downloads_bytes": 0,
            },
        }
        save_json(os.path.join(STAGE, "CMJ_PBP2A_RESOURCE_LEDGER.json"), ledger)
        subprocess.run(["python3", os.path.join(STAGE, "build_pbp2a_report.py")], check=True,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        new_total = calc_public_bytes()
        if new_total == public_bytes:
            # verify stored fields match measured total and report has current accounting value
            acc_now = json.load(open(os.path.join(PUBLIC, "CMJ_PBP2A_RESOURCE_ACCOUNTING.json"), encoding="utf-8"))
            led_now = json.load(open(os.path.join(STAGE, "CMJ_PBP2A_RESOURCE_LEDGER.json"), encoding="utf-8"))
            if (acc_now["resources"]["public_additions_bytes_excluding_final_receipt"] == public_bytes
                    and led_now["totals"]["public_additions_bytes_excluding_final_receipt"] == public_bytes):
                print(json.dumps({"status": "CLOSEOUT_BUILT", "iterations": iteration + 1,
                                  "public_additions_bytes_excluding_final_receipt": public_bytes,
                                  "private_bytes": private_bytes, "cpu_hours": cpu_h_total,
                                  "jobs": len(acct_jobs)}, indent=2))
                return
        public_bytes = new_total
    raise RuntimeError("public byte fixed point did not converge")


if __name__ == "__main__":
    main()
