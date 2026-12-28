#!/usr/bin/env python3
"""Build PB-R1C report, resource accounting, governance and final receipt.

Reads cached PB-R1C artifacts and Slurm accounting only; no scoring/fitting.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr1c")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr1c"
PROTO = os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_FROZEN.json")
TEACHER_AUDIT = os.path.join(STAGE, "CMJ_PBR1C_TEACHER_AUDIT.json")
ERRATUM = os.path.join(STAGE, "CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json")
RESULTS = os.path.join(PUBLIC, "PB_R1C_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR1C_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R1C_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR1C_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR1C_FINAL_VERIFICATION_RECEIPT.json")
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_unscaled", "pca16_standardized", "pca32_standardized"]
TEACHERS3 = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
VARIANTS = ["original", "hard_pseudo_labels", "source_crossfit_temperature", "bidirectional_bg_logit_match"]


def sha256_file(path):
    h = __import__("hashlib").sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_elapsed(s):
    if not s or s in ("Unknown", "INVALID"):
        return 0.0
    parts = s.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    try:
        return float(parts[0])
    except Exception:
        return 0.0


def collect_jobs(spec_path):
    specs = load_json(spec_path)
    jobs = []; total_cpu_s = 0.0; failed_preserved = 0
    os.makedirs(os.path.join(PRIVATE, "jobs"), exist_ok=True)
    for sp in specs:
        jid = str(sp["job_id"])
        raw_path = os.path.join(PRIVATE, "jobs", f"sacct_{jid}.txt")
        cmd = f"sacct -j {jid} -o JobID,JobName,State,Elapsed,CPUTimeRAW,AllocCPUS,ExitCode -P"
        subprocess.run(cmd + f" > {raw_path}", shell=True, check=True)
        lines = open(raw_path, "r", encoding="utf-8").read().strip().splitlines()
        if not lines:
            continue
        header = lines[0].split("|")
        rows = [dict(zip(header, ln.split("|"))) for ln in lines[1:]]
        main_rows = [r for r in rows if re.fullmatch(re.escape(jid) + r"(_\d+)?", r.get("JobID", ""))]
        if not main_rows:
            main_rows = [r for r in rows if r.get("JobID") == jid]
        cpu_s = 0.0; elapsed_s = 0.0; states = []; exits = []; alloc = set()
        for r in main_rows:
            try:
                cpu_s += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            elapsed_s += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", "")); exits.append(r.get("ExitCode", ""))
            alloc.add(str(r.get("AllocCPUS", "")))
        if states and all(s == "COMPLETED" for s in states):
            state_summary = "COMPLETED"
        elif any("FAILED" in s for s in states):
            state_summary = "FAILED"
        else:
            state_summary = ",".join(sorted(set(states))) if states else "UNKNOWN"
        if state_summary != "COMPLETED" or "failed" in str(sp.get("kind", "")).lower():
            failed_preserved += 1
        total_cpu_s += cpu_s
        jobs.append({
            "job_id": jid, "job_name": sp.get("job_name", ""), "kind": sp.get("kind", ""),
            "array_tasks": len(main_rows), "state": state_summary,
            "elapsed_seconds_total": float(elapsed_s),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(cpu_s), "cpu_core_hours": float(cpu_s / 3600.0),
            "exit_codes": sorted(set(exits)), "gpu": None,
            "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr1c/jobs/sacct_{jid}.txt",
        })
    return jobs, total_cpu_s, failed_preserved


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def ci(entry, metric="macro_f1"):
    m = entry["metrics"][metric]
    return f"{m['diff_mean']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"


def mean(res, cond, trep, variant, srep, method, metric):
    return res["student_aggregate"][cond][trep][variant][srep][method]["metrics"][metric]["mean"]


def teacher_mean(res, cond, trep, variant, metric):
    return res["teacher_eval_video_aggregate"][cond][trep][variant]["metrics"][metric]["mean"]


def build_report(res, audit, erratum, receipts, freeze_commit, proto):
    lines = []
    lines.append("# PB-R1C — Teacher Transferability Diagnostics")
    lines.append("")
    lines.append("**Status:** `PB_R1C_COMPLETE_VERIFIED` — exploratory teacher representation, teacher probability-variant, scaling, and residual teacher-advantage diagnostics with participant-paired 95% CIs. No new methods, no target-label tuning, no retrospective gates; historical PB-R1A/PB-R1B/PB-R1B-R outputs preserved.")
    lines.append("")
    lines.append(f"- **Protocol:** `acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}`; freeze commit `{freeze_commit}`; base HEAD `{res['base_head']}`.")
    lines.append(f"- **Inherited provenance:** PB-R1A protocol `{res['pbr1a_protocol_sha256']}`; PB-R1B protocol `{res['pbr1b_protocol_sha256']}`; PB-R1B-R protocol `{res['pbr1br_protocol_sha256']}`; historical PB-R1B-R public outputs byte-preserved.")
    lines.append("- **Protocol history / preserved failures:** v1 SHA `6a9c62b0...`, v2 SHA `2a769b14...`, v3 SHA `87b3758e...`, v4 SHA `9b67d118...`, v5 SHA `4ad25f11...` preserved under `acmmm/paper_b/pbr1c/`; v6 current frozen protocol completes the numerical CPU-dispatch correction. Preserved failures: teacher attempt1 job `15550865` (strict inherited-map refit parity); teacher attempt2 job `15550931` (`pca16_unscaled` rotations 4/5 hit `max_iter=1000`, diagnostic converged at 1126/1231 with max_iter=3000); worker attempt1 job `15551142` (85-manifest master precheck bug, no outputs); stage1 verification attempt1 job `15551190` (new-teacher refit parity failure, 1/22 checks, max W diff `0.01498` / b diff `0.1740`) caused by cross-node OpenBLAS kernel dispatch; worker v5 attempt1 job `15552301` rotation16 failed strict Newton polish on Skylake AVX512/NumPy dispatch; v5 forced Haswell OpenBLAS kernels, and v6 additionally forced `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` (X86_V3/AVX2 NumPy features) before NumPy import in all teacher/worker/aggregate/verifier entry points; all teacher rotations rerun under v6, and rotation0 144 converged fits reused only after exact teacher-map/dependency and KKT parity. All attempts counted; no tolerance relaxation or solver-limit change.")
    lines.append("- **Scope:** development cohort `sbj_1..17`; CPU-only Slurm; no `sbj_0`/sealed/downloads/installations/GPU/new datasets/methods. Tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact; strict student solver acceptance `grad_inf<=1e-8`.")
    lines.append("")
    lines.append("## 0. Stage1 refit erratum and deterministic numerical correction (v5/v6)")
    lines.append("")
    lines.append(f"- **Erratum artifact:** `acmmm/paper_b/pbr1c/CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json` (SHA-256 `{sha256_file(ERRATUM)}`).")
    lines.append(f"- **Root cause:** {erratum['root_cause']['summary']}")
    lines.append("- **Not implementation/statistical defects:** inputs/X, labels, row ordering, class weights, PCA centering/scaling/sign convention, intercept handling, C=1 regularization and sklearn solver config matched exactly; same-node repeated refits were bit-identical. The failure was cross-node runtime CPU dispatch: OpenBLAS Haswell vs SkylakeX kernels, plus residual NumPy X86_V3/AVX2 vs X86_V4/AVX512 ufunc arithmetic; inherited teacher `tol=1e-4` and strict student Newton-CG polish exposed the last-bit differences.")
    lines.append("- **Correction:** forced `OPENBLAS_CORETYPE=Haswell`, `FLEXIBLAS=openblas`, single-thread BLAS and `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR` before NumPy import in teacher/worker/aggregate/verifier entry points (protocol v6); objective/C/tol/config and solver iteration limits unchanged; all teacher rotations rerun and rotation0 reuse re-audited under v6. Forced Haswell+numpy-X86_V3 mode was verified bit-identical across Haswell, Skylake and Cascade Lake nodes; the rotation16 failing fit converges in 9 Newton iterations (same as Haswell) once NumPy AVX512 features are disabled.")
    lines.append(f"- **Affected v4 teacher outputs:** rotations `{erratum['v4_vs_v6_teacher_map_reconciliation']['affected_rotations']}`, variants `{erratum['v4_vs_v6_teacher_map_reconciliation']['affected_variants']}` (changed max W `{erratum['v4_vs_v6_teacher_map_reconciliation']['max_abs_diff_W_among_changed']:.3e}`, max b `{erratum['v4_vs_v6_teacher_map_reconciliation']['max_abs_diff_b_among_changed']:.3e}`); rotations 0–7 maps identical; all v4 outputs preserved privately.")
    lines.append(f"- **Rotation0 reuse audit:** `{erratum['rotation0_reuse_audit']['status']}`; all checks `{erratum['rotation0_reuse_audit']['all_checks_passed']}`; max independent KKT gradient `{erratum['rotation0_reuse_audit']['details']['max_kkt_grad_inf']:.3e}`, max objective diff `{erratum['rotation0_reuse_audit']['details']['max_obj_err']:.3e}`, teacher eval/target/background metric diffs all `0.0`; 144 models/predictions byte-identical and hash-preserved.")
    lines.append("")
    lines.append("## 1. Task 1 — Teacher training, weighting, scaling, probabilities, calibration")
    lines.append("")
    lines.append("| Teacher representation | n_iter mean (min–max) | raw grad max | sklearn-scaled grad max | source macro-F1 | eval-video macro-F1 | eval-video FG-F1 | eval-video NLL | eval-video BG mass |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rep in TEACHERS:
        tr = audit["teachers"][rep]["training_summary"]
        src = audit["teachers"][rep]["source_labeled_pool_probability_summary"]
        ev = audit["teachers"][rep]["eval_video_probability_summary_participant_balanced"]
        ni = tr["n_iter_summary"]
        lines.append(
            f"| {rep} | {ni['mean']:.1f} ({ni['min']:.0f}–{ni['max']:.0f}) | "
            f"{tr['raw_objective_gradient_inf_norm_summary']['max']:.3e} | "
            f"{tr['sklearn_scaled_gradient_inf_norm_summary']['max']:.3e} | "
            f"{src['macro_f1']['mean']:.4f} | {ev['macro_f1']['mean']:.4f} | "
            f"{ev['foreground_macro_f1']['mean']:.4f} | {ev['nll']['mean']:.4f} | {ev['background_mass']['mean']:.4f} |"
        )
    lines.append("")
    lines.append("- **Training:** inherited sklearn multinomial logistic config `C=1.0`, `lbfgs`, `tol=1e-4`, `class_weight='balanced'`, `fit_intercept=True`, convergence budget `max_iter=3000`; all 4 representations ×17 rotations converged with all 19 classes. Inherited native/PCA16-standardized official maps are PB-R1A maps with exact PB-R1A map/prediction parity; their loose-tolerance refit difference is recorded as diagnostic. Raw teacher gradients are large because sklearn optimizes normalized objective with `tol=1e-4`; strict `grad_inf<=1e-8` is enforced only for soft-distillation student fits, as pre-specified.")
    lines.append(f"- **Weighting:** every rotation has all 19 classes; source rows summary mean `{audit['weighting']['source_rows_summary']['mean']:.0f}`; class-weight min/max means `{audit['weighting']['class_weight_min_summary']['mean']:.4f}` / `{audit['weighting']['class_weight_max_summary']['mean']:.4f}`; background weight mean `{audit['weighting']['background_weight_summary']['mean']:.4f}`, foreground weight mean `{audit['weighting']['foreground_weight_mean_summary']['mean']:.4f}`.")
    sc = audit["scaling"]
    lines.append(f"- **Scaling/PCA diagnostic:** visual active dims `{sc['active_dim_values']}`, valid rank `{sc['valid_rank_values']}`, kept top32 `{sc['kept_components_top32_values']}`; PCA16 explained variance ratio mean `{sc['pca16_explained_variance_ratio_summary']['mean']:.4f}`, PCA32 `{sc['pca32_explained_variance_ratio_summary']['mean']:.4f}`; PCA16-unscaled covariance condition median `{sc['pca16_unscaled_cov_condition_summary']['median']:.2e}`; PCA16 prefix parity vs PB-R1A all ok `{sc['pca16_prefix_parity_all_ok']}`.")
    lines.append("")
    lines.append("### Source-only cross-fitted temperature calibration (native / PCA16-standardized)")
    lines.append("")
    lines.append("| Teacher | target T mean (min–max) | OOF NLL calibrated | OOF NLL uncalibrated | OOF Brier calibrated | OOF Brier uncalibrated |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for rep in TEACHERS3:
        tc = audit["teachers"][rep]["source_crossfit_temperature_calibration_summary"]
        ts = tc["temperature_target_summary"]
        oc = tc["oof_calibrated_metrics_mean_std"]; un = tc["uncalibrated_metrics_mean_std"]
        lines.append(f"| {rep} | {ts['mean']:.4f} ({ts['min']:.4f}–{ts['max']:.4f}) | {oc['nll']['mean']:.4f} | {un['nll']['mean']:.4f} | {oc['brier']['mean']:.4f} | {un['brier']['mean']:.4f} |")
    lines.append("")
    lines.append("### Teacher selected-anchor target diagnostics (all_pair)")
    lines.append("")
    lines.append("| Teacher representation / variant | mean soft BG prob | mean normalized entropy | hard argmax BG frac | hard argmax FG classes present |")
    lines.append("|---|---:|---:|---:|---:|")
    td = res["teacher_target_diagnostics_selected_anchor"]["all_pair"]
    for trep in TEACHERS:
        d = td[trep]["original"]
        lines.append(f"| {trep} / original | {d['mean_soft_background_prob']['mean']:.4f} | {d['mean_normalized_entropy']['mean']:.4f} | {d['hard_argmax_background_fraction']['mean']:.4f} | {d['hard_argmax_foreground_classes_present']['mean']:.2f} |")
    for trep in TEACHERS3:
        for variant in VARIANTS[1:]:
            d = td[trep][variant]
            lines.append(f"| {trep} / {variant} | {d['mean_soft_background_prob']['mean']:.4f} | {d['mean_normalized_entropy']['mean']:.4f} | {d['hard_argmax_background_fraction']['mean']:.4f} | {d['hard_argmax_foreground_classes_present']['mean']:.2f} |")
    lines.append("")
    lines.append("## 2. Tasks 2–3 — Grid: paired vs shuffled, teacher variants, probability behavior")
    lines.append("")
    lines.append("All values below are participant-averaged means over 17 participants (student: 4 eval rotations ×5 seeds =20 units; teacher eval-video: 4 units). Full per-class metrics, diagnostics and all-condition contrasts are in JSON/CSV.")
    lines.append("")
    lines.append("### Task 2 teacher-representation grid (paired and matched shuffled)")
    lines.append("")
    lines.append("| Condition | Teacher | Student | Paired macro-F1 | Shuffled macro-F1 | Paired−shuffled [95% CI] | Paired FG-F1 | Paired NLL | Paired BG mass |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS:
            for srep in STUDENTS:
                pa = mean(res, cond, trep, "original", srep, "soft_distill_converged", "macro_f1")
                sh = mean(res, cond, trep, "original", srep, "soft_distill_converged_shuffled", "macro_f1")
                name = f"paired_minus_shuffled_{cond}_T{trep}_S{srep}"
                lines.append(
                    f"| {cond} | {trep} | {srep} | {pa:.4f} | {sh:.4f} | {ci(res['contrasts'][name])} | "
                    f"{mean(res, cond, trep, 'original', srep, 'soft_distill_converged', 'foreground_macro_f1'):.4f} | "
                    f"{mean(res, cond, trep, 'original', srep, 'soft_distill_converged', 'nll'):.4f} | "
                    f"{mean(res, cond, trep, 'original', srep, 'soft_distill_converged', 'background_mass'):.4f} |"
                )
    lines.append("")
    lines.append("### Task 3 teacher probability variants (native / PCA16-standardized teachers)")
    lines.append("")
    lines.append("| Condition | Teacher | Student | Variant | macro-F1 | FG-F1 | NLL | Brier | normalized entropy | BG mass |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for cond in CONDITIONS:
        for trep in TEACHERS3:
            for srep in STUDENTS:
                for variant in VARIANTS:
                    method = "soft_distill_converged"
                    lines.append(
                        f"| {cond} | {trep} | {srep} | {variant} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'macro_f1'):.4f} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'foreground_macro_f1'):.4f} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'nll'):.4f} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'brier'):.4f} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'entropy'):.4f} | "
                        f"{mean(res, cond, trep, variant, srep, method, 'background_mass'):.4f} |"
                    )
    lines.append("")
    lines.append("## 3. Participant-paired contrasts, residual teacher advantages and interactions (all_pair primary view)")
    lines.append("")
    lines.append("All values are participant-paired macro-F1 differences with 10,000-draw PCG64 bootstrap 95% CIs; all 4 conditions and all 7 bootstrap metrics are in JSON/CSV.")
    lines.append("")
    lines.append("### Teacher representation contrasts (all_pair)")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name, obj in res["contrasts"].items():
        if obj["category"] == "teacher_representation" and "all_pair" in name:
            lines.append(f"| {name} | {ci(obj)} |")
    lines.append("")
    lines.append("### Teacher variant effects, variant interactions and teacher×student interactions (all_pair)")
    lines.append("")
    lines.append("| Category | Contrast | Diff [95% CI] |")
    lines.append("|---|---|---:|")
    for cat in ("teacher_variant", "variant_teacher_interaction", "variant_student_interaction",
                "teacher_student_interaction", "student_representation", "paired_shuffled"):
        for name, obj in res["contrasts"].items():
            if obj["category"] == cat and "all_pair" in name:
                lines.append(f"| {cat} | {name} | {ci(obj)} |")
    lines.append("")
    lines.append("### Residual teacher advantage: privileged teacher eval-video minus paired student eval-IMU (all_pair)")
    lines.append("")
    lines.append("| Contrast | Diff [95% CI] |")
    lines.append("|---|---:|")
    for name, obj in res["contrasts"].items():
        if obj["category"] == "residual_teacher_advantage" and "all_pair" in name:
            lines.append(f"| {name} | {ci(obj)} |")
    lines.append("")
    lines.append("## 4. Conditioning, parity, computation, limitations and verification")
    lines.append("")
    sd = res["solver_diagnostics"]
    lines.append(f"- **Solver / strict convergence:** {sd['n_converged']}/{sd['n_new_fits']} new soft-distillation fits converged with `grad_inf<=1e-8`; max final grad-inf `{sd['max_grad_inf_norm']:.3e}`; silent iteration-limit acceptance `{sd['any_silent_iteration_limit_acceptance']}`; objective/gradient self-checks all passed `{sd['objective_gradient_self_check']['all_passed']}` (max central-FD diff `{sd['objective_gradient_self_check']['max_gradient_fd_diff']:.3e}`).")
    rt = res["runtime_summary"]
    lines.append(f"- **Reuse parity:** {res['reused_pbr1br_parity']['reused_cells_checked_total']} reused PB-R1B-R cells checked; predictions exact `{res['reused_pbr1br_parity']['all_rotations_predictions_exact']}`, metrics close `{res['reused_pbr1br_parity']['all_rotations_core_metrics_close']}`, max metric difference `{res['reused_pbr1br_parity']['max_core_metric_diff']:.3e}`. Total new fits `{rt['total_new_fits']}`, new cells `{rt['total_new_cells']}`, reused cells `{rt['total_reused_cells']}`; rotation worker CPU sum `{rt['rotation_cpu_s_sum']:.1f}` s.")
    lines.append("- **Failure patterns / limitations:** development-cohort processed WEAR features `sbj_1..17` only; processed I3D upstream receptive-field/flow/normalization remains UNVERIFIED; exploratory diagnostics without confirmatory gates; low absolute macro-F1 and background/foreground tradeoffs remain explicit. Teacher logistic training inherits loose sklearn `tol=1e-4` (raw equilibrium gradient not 1e-8), whereas every new soft-distillation student fit meets strict `grad_inf<=1e-8`. Student bootstrap treats 17 participant means as paired units despite repeated rotations/seeds and overlapping modality pools; CIs are descriptive. Teacher eval-video metrics are privileged references, not label-free transfer; anchor/eval target labels were never used for teacher fitting, scaling, calibration or variant construction.")
    lines.append("- **Independent verification:** standalone no-production-import `acmmm/paper_b/pbr1c/pbr1c_verify.py` stage receipts are hash-linked in the final receipt; discrete checks exact, float64 `atol=1e-8`, `rtol=1e-6`, all 2,448 new fits independently KKT-checked, representative independent reference solver replay, aggregate/CSV/bootstrap consistency, privacy and resource caps. Historical PB-R1B-R outputs verified byte-identical; no target-label tuning or retrospective gates.")
    lines.append("- **Preserved attempts counted in accounting:** teacher attempt1 job `15550865` (17 tasks, 7 failures, partial outputs discarded) and teacher attempt2 job `15550931` (17 tasks, 2 failures, partial outputs discarded); logs/attempt dirs preserved under private PB-R1C root and public protocol history.")
    lines.append("")
    lines.append("**STOP after PB-R1C** — no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze-commit", default="f48b3be0002d685769788afb999f371f0b78c03f")
    ap.add_argument("--local-cpu-hours", type=float, default=0.12)
    args = ap.parse_args()
    res = load_json(RESULTS)
    audit = load_json(TEACHER_AUDIT)
    erratum = load_json(ERRATUM)
    proto = load_json(PROTO)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR1C_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, start=1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"stage {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    hist_ok = True
    for rel, sha in proto["prerequisites"]["pbr1br_historical_outputs_sha256_preserved"].items():
        if not os.path.isfile(os.path.join(REPO, rel)) or sha256_file(os.path.join(REPO, rel)) != sha:
            hist_ok = False
    if not hist_ok:
        raise RuntimeError("historical PB-R1BR public outputs changed")
    spec_path = os.path.join(PRIVATE, "jobs", "job_registry.json")
    jobs, slurm_cpu_s, failed_preserved = collect_jobs(spec_path)
    cpu_hours_slurm = slurm_cpu_s / 3600.0
    cpu_hours_total = cpu_hours_slurm + float(args.local_cpu_hours)
    base = proto["base_head"]
    changed = subprocess.check_output(["git", "-C", REPO, "diff", "--name-only", base, "--"], text=True).splitlines()
    untracked = subprocess.check_output(["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
    all_pub = sorted(set([x for x in changed + untracked
                          if (x.startswith("acmmm/paper_b/") or x in ("AGENTS.md", "MEMORY.md", "acmmm/paper_b/PROGRESS_TRACKER.md"))
                          and not x.startswith("acmmm-data/")]))
    pub_bytes = sum(os.path.getsize(os.path.join(REPO, x)) for x in all_pub if os.path.isfile(os.path.join(REPO, x)))
    new_priv = private_bytes(PRIVATE)
    accounting = {
        "schema": "cmj-pbr1c-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "cpu_core_hours_cap": 25.0,
        "within_cpu_cap": bool(cpu_hours_total <= 25.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(new_priv),
        "new_private_bytes_cap": 3221225472,
        "within_private_cap": bool(new_priv <= 3221225472),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12000000,
        "within_public_cap": bool(pub_bytes <= 12000000),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "failed_attempts_preserved_count": int(failed_preserved),
        "job_manifest": "acmmm/paper_b/pbr1c/CMJ_PBR1C_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr1c/CMJ_PBR1C_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_pbr1br_preserved": True,
    }
    if not (accounting["within_cpu_cap"] and accounting["within_private_cap"] and accounting["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, accounting)
    save_json(os.path.join(STAGE, "CMJ_PBR1C_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr1c-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": res["protocol_sha256"],
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1C_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr1c-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs],
        "per_job": jobs, "cpu_core_seconds_slurm": float(slurm_cpu_s),
        "cpu_core_hours_slurm": cpu_hours_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_hours_total,
        "failed_attempts_preserved_count": int(failed_preserved),
        "new_private_bytes": int(new_priv),
    })
    sm = [
        "# PB-R1C Source Matrix",
        "",
        "- **Frozen protocol/code pins:** `acmmm/paper_b/pbr1c/CMJ_PBR1C_PROTOCOL_FROZEN.json` (v3); production `pbr1c_common_v2.py`, `pbr1c_teacher_audit_v3.py`, `pbr1c_worker_v3.py`, `pbr1c_aggregate_v2.py` pinned at freeze commit `5e2398f8...`; v1, v2 and v3 protocols preserved byte-identical.",
        "- **Reused verified inputs:** PB-R1A/PB-R1B/PB-R1B-R protocols, splits, seeds, preprocessing/teacher maps, and 96 verified PB-R1B-R original native/PCA16-standardized paired+shuffled cells per rotation; parity checked from stored maps/predictions before reuse.",
        "- **Historical preservation:** all PB-R1B-R public outputs hashed in protocol v3 and verified byte-identical; PB-R1A/PB-R1B historical files untouched.",
        "- **Information guards:** unpaired-pool-only preprocessing; teacher maps only from 5 labeled video-only participants; source-only participant-cross-fitted temperature calibration uses source labels only; bidirectional background-logit matching uses selected-anchor unlabeled logits only; anchor/eval labels never used for teacher fitting, scaling, calibration or target construction; eval labels only after predictions for metrics; no target-label tuning.",
        "- **Private storage:** teacher models, rotation JSON, student predictions/models, logs, failed attempts and private participant means only under `" + PRIVATE + "`. Public files are public-safe aggregate results/code/report/receipts only.",
    ]
    open(os.path.join(STAGE, "CMJ_PBR1C_SOURCE_MATRIX.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
    report = build_report(res, audit, erratum, receipts, args.freeze_commit, proto)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    save_json(os.path.join(STAGE, "CMJ_PBR1C_CHECKLIST.json"), {
        "schema": "cmj-pbr1c-checklist-v1", "campaign": "PB-R1C",
        "tasks": [
            {"task": "1 teacher training/weighting/scaling/probabilities/calibration audit", "status": "COMPLETE",
             "evidence": "CMJ_PBR1C_TEACHER_AUDIT.json; CMJ_PBR1C_STAGE1_REFIT_ERRATUM.json; CMJ_PBR1C_TASK1_VERIFICATION_RECEIPT.json"},
            {"task": "2 uniform 3/10/30 + all-pairs teacher-representation grid with native/PCA16 students and matched shuffled controls", "status": "COMPLETE",
             "evidence": "PB_R1C_RESULTS.json; CMJ_PBR1C_COMPARISON_TABLE.csv; CMJ_PBR1C_TASK2_VERIFICATION_RECEIPT.json"},
            {"task": "3 native/PCA16 teachers original/hard/source-crossfit-temperature/bidirectional-bg-match variants", "status": "COMPLETE",
             "evidence": "PB_R1C_RESULTS.json; CMJ_PBR1C_TASK3_VERIFICATION_RECEIPT.json"},
            {"task": "4 participant-paired macro/FG-F1, probability metrics, residual teacher advantages, interactions, 95% CIs, report/CSV/JSON", "status": "COMPLETE",
             "evidence": "PB_R1C_RESULTS.json; CMJ_PBR1C_COMPARISON_TABLE.csv; PB_R1C_REPORT.md; CMJ_PBR1C_TASK4_VERIFICATION_RECEIPT.json"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR1C_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr1c-execution-state-v1", "status": "PB_R1C_COMPLETE_VERIFIED",
        "protocol_sha256": res["protocol_sha256"], "freeze_commit": args.freeze_commit,
        "base_head": proto["base_head"], "independent_status": "VERIFIED",
        "no_new_gates": True,
        "next_action": "STOP after PB-R1C; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    final = {
        "schema": "cmj-pbr1c-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": res["protocol_sha256"],
        "freeze_commit": args.freeze_commit, "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO),
            "protocol_v1_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_V1_PRESERVED.json")),
            "protocol_v2_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_V2_PRESERVED.json")),
            "protocol_v3_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_V3_PRESERVED.json")),
            "protocol_v4_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_V4_PRESERVED.json")),
            "protocol_v5_preserved": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_PROTOCOL_V5_PRESERVED.json")),
            "teacher_audit": sha256_file(TEACHER_AUDIT),
            "stage1_refit_erratum": sha256_file(ERRATUM),
            "results_json": sha256_file(RESULTS),
            "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT),
            "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR1C_RESOURCE_LEDGER.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_hours_total, "cpu_core_hours_cap": 25.0,
            "gpu_hours": 0.0, "new_private_bytes": int(new_priv),
            "new_private_bytes_cap": 3221225472, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12000000, "downloads_datasets_packages_checkpoints": 0,
            "installations": 0, "failed_attempts_preserved_count": int(failed_preserved),
        },
        "historical_pbr1br_outputs_preserved": True, "no_retrospective_gate_changes": True,
        "target_labels_used_for_tuning": False, "stop_after": "PB-R1C",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report": REPORT, "report_bytes": os.path.getsize(REPORT),
                      "accounting": accounting, "final_receipt": FINAL_RECEIPT,
                      "receipts": receipts}, indent=2))


if __name__ == "__main__":
    main()
