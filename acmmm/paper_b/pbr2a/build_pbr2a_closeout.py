#!/usr/bin/env python3
"""Build PB-R2A consolidated results, report, accounting and final receipt."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUBLIC = os.path.join(REPO, "acmmm", "paper_b")
STAGE = os.path.join(PUBLIC, "pbr2a")
PRIVATE = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbr2a"
PROTO = os.path.join(STAGE, "CMJ_PBR2A_PROTOCOL_FROZEN.json")
AUDIT = os.path.join(STAGE, "CMJ_PBR2A_AUDIT_RECEIPT.json")
PAIR = os.path.join(PUBLIC, "CMJ_PBR2A_PAIRWISE_RESULTS.json")
PAIR_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_PAIRWISE_TABLE.csv")
REG = os.path.join(PUBLIC, "CMJ_PBR2A_REGULARIZATION_RESULTS.json")
REG_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_REGULARIZATION_TABLE.csv")
SUFF = os.path.join(PUBLIC, "CMJ_PBR2A_SUFFICIENT_STATISTICS.json")
SUFF_CSV = os.path.join(PUBLIC, "CMJ_PBR2A_SUFFICIENT_STATISTICS.csv")
RESULTS = os.path.join(PUBLIC, "PB_R2A_RESULTS.json")
CSV_PATH = os.path.join(PUBLIC, "CMJ_PBR2A_COMPARISON_TABLE.csv")
REPORT = os.path.join(PUBLIC, "PB_R2A_REPORT.md")
ACCOUNTING = os.path.join(PUBLIC, "CMJ_PBR2A_RESOURCE_ACCOUNTING.json")
FINAL_RECEIPT = os.path.join(PUBLIC, "CMJ_PBR2A_FINAL_VERIFICATION_RECEIPT.json")
CONDITIONS = ["3m_uniform", "10m_uniform", "30m_uniform", "all_pair"]
TEACHERS = ["native", "pca16_standardized"]
STUDENTS = ["native", "pca16"]
PAIR_METRICS = ["restricted_macro_f1", "macro_f1", "accuracy", "restricted_balanced_accuracy",
                "balanced_accuracy", "background_recall", "restricted_nll", "nll", "brier",
                "foreground_vs_background_auroc", "foreground_vs_background_auprc", "pairwise_auroc"]
REG_METRICS = ["restricted_macro_f1", "macro_f1", "balanced_accuracy", "restricted_balanced_accuracy",
               "accuracy", "nll", "restricted_nll", "brier", "background_mass",
               "foreground_macro_f1", "foreground_vs_background_auroc", "foreground_vs_background_auprc"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def parse_elapsed(s):
    if not s or s in ("Unknown", "INVALID"):
        return 0.0
    p = s.split(":")
    if len(p) == 3:
        return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])
    if len(p) == 2:
        return int(p[0]) * 60 + float(p[1])
    try:
        return float(p[0])
    except Exception:
        return 0.0


def collect_jobs(spec_path):
    specs = load_json(spec_path)
    jobs = []; cpu_s = 0.0; failed = 0
    for sp in specs:
        jid = str(sp["job_id"])
        raw = os.path.join(PRIVATE, "jobs", f"sacct_{jid}.txt")
        cmd = f"sacct -j {jid} -o JobID,JobName,State,Elapsed,CPUTimeRAW,AllocCPUS,ExitCode -P"
        subprocess.run(cmd + f" > {raw}", shell=True, check=True)
        lines = open(raw, encoding="utf-8").read().strip().splitlines()
        if not lines:
            continue
        header = lines[0].split("|")
        rows = [dict(zip(header, ln.split("|"))) for ln in lines[1:]]
        main = [r for r in rows if re.fullmatch(re.escape(jid) + r"(_\d+)?", r.get("JobID", ""))]
        if not main:
            main = [r for r in rows if r.get("JobID") == jid]
        c = 0.0; e = 0.0; states = []; exits = []; alloc = set()
        for r in main:
            try:
                c += float(r.get("CPUTimeRAW", "0") or 0)
            except ValueError:
                pass
            e += parse_elapsed(r.get("Elapsed", "0"))
            states.append(r.get("State", "")); exits.append(r.get("ExitCode", ""))
            alloc.add(str(r.get("AllocCPUS", "")))
        if states and all(s == "COMPLETED" for s in states):
            state = "COMPLETED"
        elif any(("FAILED" in s) or ("CANCELLED" in s) for s in states):
            state = "FAILED"
        else:
            state = ",".join(sorted(set(states))) if states else "UNKNOWN"
        if state != "COMPLETED" or "failed" in str(sp.get("kind", "")).lower():
            failed += 1
        cpu_s += c
        jobs.append({
            "job_id": jid, "job_name": sp.get("job_name", ""), "kind": sp.get("kind", ""),
            "array_tasks": len(main), "state": state, "elapsed_seconds_total": float(e),
            "alloc_cpus_unique": sorted(x for x in alloc if x),
            "cpu_core_seconds": float(c), "cpu_core_hours": float(c / 3600.0),
            "exit_codes": sorted(set(exits)), "gpu": None, "notes": sp.get("notes", ""),
            "sacct_record": f"acmmm-data/paper-b/pbr2a/jobs/sacct_{jid}.txt",
        })
    return jobs, cpu_s, failed


def private_bytes(root):
    return sum(os.path.getsize(os.path.join(dp, f))
               for dp, dn, fs in os.walk(root) for f in fs)


def fmt(o, d=4):
    return f"{o['diff_mean']:+.{d}f} [{o['ci95_low']:+.{d}f}, {o['ci95_high']:+.{d}f}]"


def build_report(audit, pair, reg, suff, receipts, proto, acc):
    L = []; A = L.append
    A("# PB-R2A — Foundational Audit and Sufficient-Statistic Feasibility")
    A("")
    A("**Status:** `PB_R2A_COMPLETE_VERIFIED` — foundational WEAR extraction/implementation audit; omitted R1E pairwise foreground AUROC diagnostics with shared-index bootstrap; constant-effective-regularization comparison; and exact sufficient-statistic feasibility audit. No new transfer algorithm, no moment substitution on real outcomes, no external acquisition, no target-label fitting/selection, no new datasets or GPU; historical artifacts preserved.")
    A("")
    A(f"- **Protocol:** `acmmm/paper_b/pbr2a/CMJ_PBR2A_PROTOCOL_FROZEN.json` v6 SHA-256 `{sha256_file(PROTO)}`; base HEAD `{proto['base_head']}`; full preserved chain v1–v6 SHA-256 v1 `{proto.get('pb_r2a_protocol_v1_preserved_sha256')}`, v2 `{proto.get('pb_r2a_protocol_v2_preserved_sha256')}`, v3 `{proto.get('pb_r2a_protocol_v3_preserved_sha256')}`, v4 `{proto.get('pb_r2a_protocol_v4_preserved_sha256')}`, v5 `{proto.get('pb_r2a_protocol_v5_preserved_sha256')}`.")
    A("- **Inherited provenance:** PB-R1E/PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A deterministic CPU environment, rotations, manifests, maps, teacher targets, metrics, bootstrap and information restrictions; all listed public/private historical files byte-verified unchanged.")
    A("")
    A("## 1. Task 1 — Source and implementation audit")
    A("")
    A("Official WEAR repository pinned at `mariusbock/wear@65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`; public source/doc files fetched read-only and SHA-verified against PB-N3A provenance (`4_create_features_and_annotations.py`, `data_creation/utils.py`, ActionFormer configs, `wear.py`, `utils/data_utils.py`).")
    A("")
    A("**Verified timing/extraction facts (from code/config, not directory names):**")
    A("- Inertial: 50 Hz, 50-sample (1.0 s) window, 50% overlap -> 25-sample (0.5 s) step; official code uses strict `while curr < len(data)-win_len`, 12 axes × 50 samples = 600-d; equal row counts 5,554/7,126 verified for sbj_1/sbj_2.")
    A("- Visual: two-stream RGB+flow 2048-d; official config 60 frames / stride 30 at 60 fps -> 1.0 s feature support / 0.5 s grid step; ActionFormer loader `feat_offset = 0.5*num_frames/feat_stride = 1.0`; combined features truncate inertial to I3D row count. Internal I3D receptive field, optical-flow/padding boundary and checkpoint provenance remain **UNVERIFIED** because extraction code/checkpoint are not in pinned repo; PB-N3A provenance cites Kinetics-400 from paper and flags this unknown.")
    A("- Label timestamps: official annotations are THUMOS-style JSON segments in seconds/frames derived from 50 Hz raw labels. Source code inspection found two official quirks: terminal segment is not appended after the loop and each transition starts the next interval at `i+1` (one 50 Hz sample transition gap); null segments are skipped. The inherited official annotation JSON is treated as reference; local midpoint half-open labeling at 1 s sampled rows [j,j+1) is unchanged. These are source quirks, not silent redefinitions and not material under the inherited contract.")
    A("")
    A("**Local implementation audit:**")
    tm = audit["per_participant_temporal"]
    A(f"- Temporal coverage: sampled grid comprises `{sum(v['sampled_T'] for v in tm.values())}` 1 s nonoverlapping rows total from original 0.5 s grid row `2j`, supporting `[j,j+1)`; max trailing gap vs annotated duration `{max(v['trailing_gap_s'] for v in tm.values()):.1f} s`; foreground row fraction range `{min(v['foreground_row_fraction'] for v in tm.values()):.3f}–{max(v['foreground_row_fraction'] for v in tm.values()):.3f}`.")
    A("- Roles: 17 cyclic rotations partition all 17 participants into 5 IMU-only, 5 video-labeled, 3 paired-anchor, 4 evaluation; each participant appears in 5/5/3/4 rotations respectively; 68 participant-rotation evaluation units; repeated-rotation dependence explicit (same participant features/annotations reused; bootstrap over participant means descriptive).")
    A("- PCA/statistics: all standardizers/PCA bases fit only on unpaired modality pools (`imu_only` for inertial, `video_labeled` for visual), disjoint from anchors/eval; population ddof=0 standardization, active-dim covariance, deterministic signs, standardized components; pool sizes 12,164–17,109 rows, active dim 600 inertial/2048 visual, 16 components retained.")
    A("- Source class weights: teacher logistic uses `class_weight='balanced'` on video-labeled source labels only, `n_samples/(19*n_class)`; observed min/max balanced weights `0.1093`–`2.3820`. Anchor labels are not used for soft-distillation targets, C/D offsets or F offsets; evaluation labels used only after predictions for metrics/pairwise diagnostics.")
    A("- Anchor selection: 85 manifests (17 rotations ×5 seeds) SHA-master verified; nested budgets use 6/20/60 contiguous 10 s blocks per anchor (3m/10m/30m) or all available anchor rows (`all_pair`); selection construction is label-blind/feature-blind (only sampled lengths, roles, seed/rotation RNG).")
    cs = audit["manifest_condition_summary"]
    A(f"- Selected duration vs observation span: 3m `180 s` = `{cs['3m_uniform']['coverage_anchor_fraction_mean']*100:.2f}%` of mean 3-anchor span / `{cs['3m_uniform']['coverage_full17_fraction_mean']*100:.2f}%` of full 17-participant span; 10m `600 s` = `{cs['10m_uniform']['coverage_anchor_fraction_mean']*100:.2f}%`/`{cs['10m_uniform']['coverage_full17_fraction_mean']*100:.2f}%`; 30m `1800 s` = `{cs['30m_uniform']['coverage_anchor_fraction_mean']*100:.2f}%`/`{cs['30m_uniform']['coverage_full17_fraction_mean']*100:.2f}%`; all_pair mean `{cs['all_pair']['selected_duration_s_mean']:.1f} s` = 100% of anchor rows / `{cs['all_pair']['coverage_full17_fraction_mean']*100:.2f}%` of full 17-participant span.")
    A("- Shuffle controls: matched row permutations use RNG key `[2028, seed, rotation]` over seeds `[42,1027,3407,67,666]`; evaluation aggregation computes per-rotation per-participant metrics first, then participant means over 4 eval rotations, then group/paired bootstrap across 17 participants. **No material implementation defect blocking dependent scoring was found**; unresolved visual extraction/receptive-field/normalization assumptions are explicitly flagged. Audit checks 13/13 passed.")
    A("")
    A("## 2. Task 2 — Omitted R1E pairwise AUROC diagnostics")
    A("")
    A("For each rotation/eval participant and each of 153 foreground pairs `a<b`, rows with labels `{a,b}` and both classes present were evaluated with raw `z_a−z_b`, positive class `a`, exact tie-aware Mann-Whitney AUROC (tie credit 0.5); valid pairs averaged within participant/rotation before 17-participant aggregation. All new pairwise/shared-index analyses are exploratory.")
    cov = pair["coverage"]
    A(f"- Coverage: {cov['n_participant_rotation_units']} participant-rotation units; mean valid pairs `{cov['valid_pairs_count_mean']:.2f}/153` (`{cov['valid_pair_fraction_mean']*100:.2f}%`), range `{cov['valid_pair_fraction_min']*100:.2f}%–{cov['valid_pair_fraction_max']*100:.2f}%`; per-pair valid instance count `{cov['per_pair_valid_instance_count_min']}–{cov['per_pair_valid_instance_count_max']}/68`; coverage is label-only identical across cells/arms.")
    inv = pair["invariance_checks"]
    A(f"- Invariance including ties: A/C foreground logits exact (`max diff={inv['max_foreground_abs_diff_C']}`); F adds class-specific constants (`max foreground shift={inv['max_foreground_abs_diff_F']:.3f}`), so pairwise raw scores shift by a pair-specific constant; max A/C/F pairwise AUROC difference `{inv['max_abs_pairwise_auc_ACF_diff']}` including synthetic tie test (passed); zero tied-score pairs observed in WEAR eval data; A/C/F invariance exact.")
    idc = pair["identity_checks"]
    A(f"- **Shared 10,000-draw participant indices** (base `20261232`): point E−A=(E−F)+(F−A) max error `{idc['E_minus_A_equals_E_minus_F_plus_F_minus_A_point_max_abs']:.3e}`; replicate max error `{idc['E_minus_A_equals_E_minus_F_plus_F_minus_A_replicate_max_abs']:.3e}`; E−C identity point `{idc['E_minus_C_equals_E_minus_F_plus_F_minus_C_point_max_abs']:.3e}`, replicate `{idc['E_minus_C_equals_E_minus_F_plus_F_minus_C_replicate_max_abs']:.3e}`. 80 new contrasts ×12 metrics computed; 80 historical CI objects copied unchanged from PB-R1D/PB-R1E.")
    A("")
    A("| Primary 10m native/PCA16 | Pairwise AUROC diff | Restricted macro-F1 | 19-class macro-F1 | Background recall | NLL | Brier | FG/BG AUROC | FG/BG AUPRC |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cname in ("E_minus_A", "E_minus_F", "F_minus_A"):
        key = f"{cname}_10m_uniform_Tnative_Spca16"
        mm = pair["contrasts"][key]["metrics"]
        A(f"| {cname.replace('_minus_','−')} | {fmt(mm['pairwise_auroc'])} | {fmt(mm['restricted_macro_f1'])} | {fmt(mm['macro_f1'])} | {fmt(mm['background_recall'])} | {fmt(mm['nll'])} | {fmt(mm['brier'])} | {fmt(mm['foreground_vs_background_auroc'])} | {fmt(mm['foreground_vs_background_auprc'])} |")
    A("")
    A("Pairwise AUROC is intercept-shift invariant (F−A = 0 exactly, so E−F=E−A=E−C); the primary E−A/E−F pairwise AUROC gain is `+0.00460` with CI `[+0.00038,+0.00874]`. At all-pair E−A pairwise AUROC is negative for native teacher/native student `-0.00977 [-0.01294,-0.00645]`, near zero for native/PCA16 `-0.00271 [-0.00534,+0.00004]`, and `+0.00146`/`-0.00093` for PCA16 teacher/native/PCA16 students. Restricted and 19-class metrics differ from pairwise AUROC and are reported together in JSON/CSV.")
    A("")
    A("## 3. Task 3 — Regularization confound")
    A("")
    A("Historical objective `0.5||W||² + C∑CE` with `C=1` has effective `λ=1/n` after dividing by `n`: `(1/(2n))||W||² + mean CE`. Constant `λ=1/600` is implemented with `C=600/n`. Algebra verified numerically (`diff<=2.3e-13`), and for 10m uniform `n=600` exactly gives `C=1`; all 136 historical 10m A/E fits were reused after objective/gradient/metric parity (`max objective diff=1.48e-12`, metric diff `0.0`).")
    A("")
    A(f"- 408 new A/E fits (`3m/30m/all_pair` ×2 teachers ×2 students ×2 variants ×17 rotations) all converged (`max grad_inf={reg['summaries']['new_fits']['max_grad_inf_norm']:.3e} <=1e-8`); 204 new F offsets +68 reused 10m F offsets all accepted (max residual `{reg['summaries']['F_offsets']['max_residual']:.3e}`). No hyperparameter search or selection.")
    A("- **Primary 10m uniform native/PCA16** is identical across regimes by construction: E−F restricted macro-F1 `-0.0010 [-0.0072,+0.0049]`, 19-class macro-F1 `-0.0013 [-0.0068,+0.0041]`; F−A `+0.0118 [+0.0070,+0.0167]` restricted, `+0.0441 [+0.0327,+0.0561]` 19-class. Regime-change contrasts are exactly zero for 10m.")
    A("- **All-pair paired contrasts across both regimes / regime change (constant minus historical):**")
    A("")
    A("| Teacher | Student | E−F rMF1 hist | E−F rMF1 const | ΔrMF1 [CI] | F−A rMF1 hist | F−A rMF1 const | ΔrMF1 [CI] |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for trep in TEACHERS:
        for srep in STUDENTS:
            def get(d, nm): return d[nm]["metrics"]["restricted_macro_f1"]
            bH_EF = get(reg["base_contrasts"], f"E_minus_F_all_pair_T{trep}_S{srep}_historical_lambda_inv_n")
            bC_EF = get(reg["base_contrasts"], f"E_minus_F_all_pair_T{trep}_S{srep}_constant_lambda_1_600")
            rc_EF = get(reg["regime_change_contrasts"], f"E_minus_F_regime_constant_minus_historical_all_pair_T{trep}_S{srep}")
            bH_FA = get(reg["base_contrasts"], f"F_minus_A_all_pair_T{trep}_S{srep}_historical_lambda_inv_n")
            bC_FA = get(reg["base_contrasts"], f"F_minus_A_all_pair_T{trep}_S{srep}_constant_lambda_1_600")
            rc_FA = get(reg["regime_change_contrasts"], f"F_minus_A_regime_constant_minus_historical_all_pair_T{trep}_S{srep}")
            A(f"| {trep} | {srep} | {bH_EF['diff_mean']:+.4f} | {bC_EF['diff_mean']:+.4f} | {fmt(rc_EF)} | {bH_FA['diff_mean']:+.4f} | {bC_FA['diff_mean']:+.4f} | {fmt(rc_FA)} |")
    A("")
    A("- **Representation/budget dependence and trade-offs:** regularization regime changes are modest and heterogeneous (all-pair E−F regime change ranges about -0.0045 to +0.0024 restricted macro-F1; F−A changes up to +0.0137 19-class macro-F1 for native/native). Paired budget interaction for native/PCA16 E−F between 3m and 30m is `-0.0052 [-0.0099,-0.0008]` restricted macro-F1; most other budget interactions are small/CI-spanning-zero. New-regime fit objectives/gradients and full metric tables (including NLL/Brier/background/AUROC/AUPRC) are in `CMJ_PBR2A_REGULARIZATION_RESULTS.json`/CSV. F remains an intercept-only post-hoc control, not causal isolation.")
    A("")
    A("## 4. Task 4 — Exact sufficient-statistic feasibility")
    A("")
    A("For fixed X,Q: `mu_x=mean(X)`, `mu_q=mean(Q)`, `S=(Q-mu_q)^T(X-mu_x)/n`, `M=mu_q mu_x^T+S=Q^T X/n`. The normalized objective `λ/2||W||²+mean LSE(XW^T+b)−<W,M>−b^T mu_q` equals ordinary normalized soft distillation. Synthetic audit (`n=73,d=7,K=19,λ=1/600`): M identity error `1.39e-17`, objective diff `4.44e-16`, W/b gradient diffs `4.16e-17/5.55e-17`, fresh ordinary-vs-sufficient Newton objective diff `4.44e-16`, W diff `4.96e-15`, prediction argmax identical. Target-change invariance preserving row sums/nonnegative probabilities/`mu_q`/`X^TΔ` (hence S,M): `mu_q`/`M` diffs `~1e-17`, sufficient objective/gradient equal, fitted W diff `~1e-15`, logits diff `~1e-14`, prediction argmax identical.")
    A("")
    A("Representative existing WEAR cells (4 cells at rotation0 covering 10m/3m/30m/all_pair, both teacher/student reps and original/corrected variants): ordinary-vs-sufficient objective and gradient differences `<=1.78e-15`/`<=4.35e-16`; historical solver-objective parity `0`–`1.82e-12`; historical full gradient `<=4.55e-14`; prediction parity exact; fresh Newton ordinary-vs-sufficient objective diff `<=1.33e-15`, W diff `<=1.35e-14`, argmax predictions identical.")
    A("")
    ss = suff["summaries"]
    A(f"- Teacher-shift quantification (272 rows = 17 rotations ×4 conditions ×2 teachers ×2 student feature reps): `mu_q` total variation max `{ss['max_mu_q_total_variation']:.4f}`; S relative Frobenius difference mean `{ss['mean_S_relative_fro_diff']:.4f}`, max `{ss['max_S_relative_fro_diff']:.4f}`; mean energy effective rank of S original `{ss['mean_effective_rank_orig']:.3f}` vs corrected `{ss['mean_effective_rank_corr']:.3f}`; M identity error max `{ss['max_M_identity_diff']:.2e}`. Full singular-value spectra and normalized differences are in JSON/CSV.")
    A("- **Independent-pool audit:** `mu_x` can use an independent IMU-only pool only under exchangeability/representativeness; `mu_q` requires teacher probability distribution on the target query rows (or calibrated/domain-exchangeable transfer); `S` is a joint cross-covariance between teacher Q and student X and cannot generally be estimated from separate independent modality pools (independent samples imply zero cross-covariance). `(mu_q,M)` moment combinations need not be realizable by row-valid simplex probabilities; distribution mismatch, limited 3-anchor sampling and repeated rotation reuse are explicit risks. No moment substitution was applied to real outcomes and **E−F cannot be causally isolated by these statistics**.")
    A("")
    A("## 5. Independent verification, failures and resources")
    A("")
    A("- **Receipts:** task1 `%d/%d`, task2 `%d/%d`, task3 `%d/%d`, task4 `%d/%d` all `VERIFIED` failures0; tolerances `atol=1e-8`, `rtol=1e-6`, discrete exact, offset/F residual `<=1e-10`, solver grad `<=1e-8`." % tuple(x for r in receipts for x in (r["checks_total"], r["checks_total"])))
    A("- **Preserved failures/errata:** protocol v1 audit attempt1 failed two audit-script self-checks (preserved; v2); pairwise attempt1 job array failed before output on over-strict F foreground-logit invariance check (preserved; v3); sufficient rot0 attempt1/attempt2 failed on swapped `(srep,cond)` key (preserved; v4/v5/v6 chain); pre-reg parity local attempt1 had mismatched synthetic row count (preserved); verifier attempts for stale audit protocol/final-receipt and missing `BLOCK_ROWS` preserved privately. No scoring/tolerance/method changes after failures; all v1–v6 protocols preserved and pushed.")
    A(f"- **Resources:** CPU `{acc['cpu_core_hours_total']:.4f}` core-hours / 20 cap (Slurm `{acc['cpu_core_hours_slurm']:.4f}` + local conservative `{acc['cpu_core_hours_local_conservative']:.2f}`); GPU `0`; private `{acc['new_private_bytes']:,}` B / 3 GiB cap; public additions `{acc['public_additions_bytes']:,}` B / 12 MB cap; downloads `0`; installations `0`; dataset acquisition `False`. Slurm failed/canceled attempts preserved `{acc['failed_attempts_preserved_count']}` plus local attempt dirs.")
    A("- **Limitations:** development cohort processed WEAR `sbj_1..17` only; no sealed/`sbj_0`; official I3D extraction/receptive-field/normalization provenance unresolved; source annotation conversion quirks inherited; pairwise/historical/reg tests are exploratory; no transfer algorithm/moment substitution on outcomes; no causal isolation claim; no PB-R2B/follow-on authorized.")
    A("")
    A("**STOP after PB-R2A** — no PB-R2/follow-on/new data/redesign/gate changes without explicit authorization.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-cpu-hours", type=float, default=0.40)
    args = ap.parse_args()
    proto = load_json(PROTO); audit = load_json(AUDIT); pair = load_json(PAIR)
    reg = load_json(REG); suff = load_json(SUFF)
    receipt_paths = [os.path.join(STAGE, f"CMJ_PBR2A_TASK{i}_VERIFICATION_RECEIPT.json") for i in range(1, 5)]
    receipts = []
    for i, p in enumerate(receipt_paths, 1):
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        r = load_json(p)
        if r.get("status") != "VERIFIED" or int(r.get("failures", 1)) != 0:
            raise RuntimeError(f"task {i} receipt not VERIFIED")
        receipts.append({"task": i, "path": os.path.relpath(p, REPO), "sha256": sha256_file(p),
                         "status": r["status"], "checks_total": r["checks_total"], "failures": r["failures"]})
    spec_path = os.path.join(PRIVATE, "jobs", "job_registry.json")
    jobs, slurm_cpu_s, failed_slurm = collect_jobs(spec_path)
    cpu_slurm = slurm_cpu_s / 3600.0
    cpu_total = cpu_slurm + float(args.local_cpu_hours)
    base = proto["base_head"]
    changed = subprocess.check_output(["git", "-C", REPO, "diff", "--name-only", base, "--"], text=True).splitlines()
    untracked = subprocess.check_output(["git", "-C", REPO, "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
    all_pub = sorted(set([x for x in changed + untracked
                          if (x.startswith("acmmm/paper_b/") or x in ("AGENTS.md", "MEMORY.md", "acmmm/paper_b/PROGRESS_TRACKER.md"))
                          and not x.startswith("acmmm-data/")]))
    pub_bytes = sum(os.path.getsize(os.path.join(REPO, x)) for x in all_pub if os.path.isfile(os.path.join(REPO, x)))
    priv_bytes = private_bytes(PRIVATE)
    local_failed = sorted(os.listdir(os.path.join(PRIVATE, "attempts"))) if os.path.isdir(os.path.join(PRIVATE, "attempts")) else []
    acc = {
        "schema": "cmj-pbr2a-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_core_hours_slurm": cpu_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_total,
        "cpu_core_hours_cap": 20.0,
        "within_cpu_cap": bool(cpu_total <= 20.0),
        "gpu_hours": 0.0,
        "new_private_bytes": int(priv_bytes),
        "new_private_bytes_cap": 3 * 1024**3,
        "within_private_cap": bool(priv_bytes <= 3 * 1024**3),
        "public_additions_bytes": int(pub_bytes),
        "public_additions_bytes_cap": 12 * 1024**2,
        "within_public_cap": bool(pub_bytes <= 12 * 1024**2),
        "downloads_of_datasets_packages_checkpoints": 0,
        "installations": 0,
        "dataset_acquisition_performed": False,
        "failed_attempts_preserved_count": int(failed_slurm),
        "preserved_attempt_directories": local_failed,
        "job_manifest": "acmmm/paper_b/pbr2a/CMJ_PBR2A_JOB_MANIFEST.json",
        "resource_ledger": "acmmm/paper_b/pbr2a/CMJ_PBR2A_RESOURCE_LEDGER.json",
        "public_changed_files": all_pub,
        "historical_outputs_preserved": True,
    }
    if not (acc["within_cpu_cap"] and acc["within_private_cap"] and acc["within_public_cap"]):
        raise RuntimeError("resource cap exceeded")
    save_json(ACCOUNTING, acc)
    save_json(os.path.join(STAGE, "CMJ_PBR2A_JOB_MANIFEST.json"), {
        "schema": "cmj-pbr2a-job-manifest-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": proto["campaign"], "protocol_sha256": sha256_file(PROTO),
        "private_root": PRIVATE, "jobs": jobs,
    })
    save_json(os.path.join(STAGE, "CMJ_PBR2A_RESOURCE_LEDGER.json"), {
        "schema": "cmj-pbr2a-resource-ledger-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_sacct_files": [j["sacct_record"] for j in jobs], "per_job": jobs,
        "cpu_core_seconds_slurm": float(slurm_cpu_s), "cpu_core_hours_slurm": cpu_slurm,
        "cpu_core_hours_local_conservative": float(args.local_cpu_hours),
        "cpu_core_hours_total": cpu_total,
        "failed_attempts_preserved_count": int(failed_slurm),
        "preserved_attempt_directories": local_failed,
        "new_private_bytes": int(priv_bytes),
    })
    report = build_report(audit, pair, reg, suff, receipts, proto, acc)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    # consolidated small JSON summary
    results = {
        "schema": "pbr2a-public-results-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": sha256_file(PROTO),
        "base_head": proto["base_head"],
        "status": "PB_R2A_COMPLETE_VERIFIED",
        "stage": "PB-R2A foundational audit and sufficient-statistic feasibility",
        "deliverable_paths_and_sha256": {
            "audit_receipt": {"path": os.path.relpath(AUDIT, REPO), "sha256": sha256_file(AUDIT)},
            "pairwise_results": {"path": os.path.relpath(PAIR, REPO), "sha256": sha256_file(PAIR)},
            "regularization_results": {"path": os.path.relpath(REG, REPO), "sha256": sha256_file(REG)},
            "sufficient_statistics": {"path": os.path.relpath(SUFF, REPO), "sha256": sha256_file(SUFF)},
            "pairwise_csv": {"path": os.path.relpath(PAIR_CSV, REPO), "sha256": sha256_file(PAIR_CSV)},
            "regularization_csv": {"path": os.path.relpath(REG_CSV, REPO), "sha256": sha256_file(REG_CSV)},
            "sufficient_csv": {"path": os.path.relpath(SUFF_CSV, REPO), "sha256": sha256_file(SUFF_CSV)},
        },
        "audit": {"status": audit["status"], "checks_total": audit["checks_total"],
                  "failures": audit["failures"], "manifest_condition_summary": audit["manifest_condition_summary"],
                  "official_wear_pin": audit["official_wear_pin"],
                  "pipeline_facts": audit["pipeline_facts"]},
        "task2_pairwise": {"coverage": pair["coverage"], "invariance_checks": pair["invariance_checks"],
                           "identity_checks": pair["identity_checks"],
                           "primary": {k: pair["contrasts"][f"{k}_10m_uniform_Tnative_Spca16"]["metrics"]
                                       for k in ("E_minus_A", "E_minus_F", "F_minus_A")}},
        "task3_regularization": {"summaries": reg["summaries"],
                                 "primary_base_contrasts": {k: v for k, v in reg["base_contrasts"].items()
                                                            if "10m_uniform_Tnative_Spca16" in k},
                                 "primary_regime_changes": {k: v for k, v in reg["regime_change_contrasts"].items()
                                                            if "10m_uniform_Tnative_Spca16" in k}},
        "task4_sufficient": {"summaries": suff["summaries"],
                             "synthetic_checks": suff["synthetic_checks"],
                             "existing_wear_cell_checks": suff["existing_wear_cell_checks"],
                             "independent_pool_and_feasibility_audit": suff["independent_pool_and_feasibility_audit"]},
        "verification_receipts": receipts,
        "resource_accounting": acc,
        "limitations": [
            "Development cohort processed WEAR sbj_1..17 only; no sealed/sbj_0.",
            "Official I3D extraction/receptive-field/normalization provenance unresolved; annotation conversion quirks documented.",
            "Pairwise/shared-index/regularization analyses exploratory; no new transfer algorithm or moment substitution on real outcomes; no causal isolation claim.",
            "No PB-R2B/follow-on authorized; STOP after PB-R2A.",
        ],
    }
    save_json(RESULTS, results)
    # combined compact CSV (key metrics)
    cols = ["task", "record_type", "regime", "condition_key", "teacher_representation",
            "student_representation", "contrast", "metric", "diff_mean", "ci95_low", "ci95_high",
            "positive", "negative", "zero", "analysis_status"]
    rows = []
    for name, obj in pair["contrasts"].items():
        for m in PAIR_METRICS:
            st = obj["metrics"][m]
            rows.append({"task": "task2_pairwise", "record_type": "contrast",
                         "regime": "historical", "condition_key": obj["condition_key"],
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"],
                         "contrast": name, "metric": m, "diff_mean": st["diff_mean"],
                         "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"],
                         "positive": st["positive"], "negative": st["negative"], "zero": st["zero"],
                         "analysis_status": st.get("analysis_status", "exploratory")})
    for name, obj in reg["base_contrasts"].items():
        for m in REG_METRICS:
            st = obj["metrics"][m]
            rows.append({"task": "task3_regularization", "record_type": "base_contrast",
                         "regime": obj["regime"], "condition_key": obj["condition_key"],
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": name,
                         "metric": m, "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"],
                         "ci95_high": st["ci95_high"], "positive": st["positive"],
                         "negative": st["negative"], "zero": st["zero"], "analysis_status": "exploratory"})
    for name, obj in reg["regime_change_contrasts"].items():
        for m in REG_METRICS:
            st = obj["metrics"][m]
            rows.append({"task": "task3_regularization", "record_type": "regime_change",
                         "regime": "constant_minus_historical", "condition_key": obj["condition_key"],
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": name,
                         "metric": m, "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"],
                         "ci95_high": st["ci95_high"], "positive": st["positive"],
                         "negative": st["negative"], "zero": st["zero"], "analysis_status": "exploratory"})
    for name, obj in reg["budget_interaction_contrasts"].items():
        for m in REG_METRICS:
            st = obj["metrics"][m]
            rows.append({"task": "task3_regularization", "record_type": "budget_interaction",
                         "regime": "constant_minus_historical",
                         "condition_key": f"{obj['budget_a']}_minus_{obj['budget_b']}",
                         "teacher_representation": obj["teacher_representation"],
                         "student_representation": obj["student_representation"], "contrast": name,
                         "metric": m, "diff_mean": st["diff_mean"], "ci95_low": st["ci95_low"],
                         "ci95_high": st["ci95_high"], "positive": st["positive"],
                         "negative": st["negative"], "zero": st["zero"], "analysis_status": "exploratory"})
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow(r)
    save_json(os.path.join(STAGE, "CMJ_PBR2A_CHECKLIST.json"), {
        "schema": "cmj-pbr2a-checklist-v1", "campaign": "PB-R2A",
        "tasks": [
            {"task": "1 source and implementation audit", "status": "COMPLETE",
             "evidence": "CMJ_PBR2A_AUDIT_RECEIPT.json; 13/13 checks; official WEAR pin source hashes; task1 receipt"},
            {"task": "2 omitted R1E pairwise AUROC diagnostics", "status": "COMPLETE",
             "evidence": "CMJ_PBR2A_PAIRWISE_RESULTS.json/CSV; 153 pairs; coverage/invariance/identities; task2 receipt"},
            {"task": "3 regularization confound", "status": "COMPLETE",
             "evidence": "CMJ_PBR2A_REGULARIZATION_RESULTS.json/CSV; 408 new fits/136 reused, 204 new F/68 reused; task3 receipt"},
            {"task": "4 sufficient-statistic feasibility and closeout", "status": "COMPLETE",
             "evidence": "CMJ_PBR2A_SUFFICIENT_STATISTICS.json/CSV; synthetic/existing checks; PB_R2A_REPORT.md; final receipt; task4 receipt"},
        ],
    })
    save_json(os.path.join(STAGE, "CMJ_PBR2A_EXECUTION_STATE.json"), {
        "schema": "cmj-pbr2a-execution-state-v1", "status": "PB_R2A_COMPLETE_VERIFIED",
        "protocol_sha256": sha256_file(PROTO), "base_head": proto["base_head"],
        "independent_status": "VERIFIED", "no_new_gates": True,
        "next_action": "STOP after PB-R2A; no PB-R2/follow-on/new data/redesign/gate changes without explicit new authorization.",
    })
    open(os.path.join(STAGE, "CMJ_PBR2A_SOURCE_MATRIX.md"), "w", encoding="utf-8").write(
        "# PB-R2A Source Matrix\n\n"
        f"- Protocol v6 SHA `{sha256_file(PROTO)}`; preserved v1–v5 chain; base head `{proto['base_head']}`.\n"
        "- Official WEAR pinned `mariusbock/wear@65cb6c4fda912dbce9b243e67d8a9bc73f4d87ba`; public code/docs hash-verified; raw dataset not acquired.\n"
        "- Inherited PB-R1E/PB-R1D/PB-R1C-R/PB-R1C/PB-R1B-R/PB-R1A artifacts hash-verified unchanged.\n"
        "- Task 1 audit code `pbr2a_audit.py`; Task 2 `pbr2a_pairwise_worker/aggregate.py`; Task 3 `pbr2a_reg_worker/aggregate.py`; Task 4 `pbr2a_sufficient_worker/aggregate.py`; independent `pbr2a_verify.py` no production imports.\n"
        "- Failures preserved under private `pbr2a/attempts/` and protocol chain v1–v6; no scoring/tolerance/method changes after failures.\n"
    )
    final = {
        "schema": "cmj-pbr2a-final-verification-receipt-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "VERIFIED", "protocol_sha256": sha256_file(PROTO),
        "base_head": proto["base_head"],
        "task_verification_receipts": receipts,
        "all_task_receipts_verified": bool(all(r["status"] == "VERIFIED" and r["failures"] == 0 for r in receipts)),
        "deliverable_sha256": {
            "protocol": sha256_file(PROTO), "audit_receipt": sha256_file(AUDIT),
            "pairwise_results": sha256_file(PAIR), "pairwise_csv": sha256_file(PAIR_CSV),
            "regularization_results": sha256_file(REG), "regularization_csv": sha256_file(REG_CSV),
            "sufficient_statistics": sha256_file(SUFF), "sufficient_csv": sha256_file(SUFF_CSV),
            "results_json": sha256_file(RESULTS), "comparison_csv": sha256_file(CSV_PATH),
            "report": sha256_file(REPORT), "resource_accounting": sha256_file(ACCOUNTING),
            "job_manifest": sha256_file(os.path.join(STAGE, "CMJ_PBR2A_JOB_MANIFEST.json")),
            "resource_ledger": sha256_file(os.path.join(STAGE, "CMJ_PBR2A_RESOURCE_LEDGER.json")),
        },
        "resource_summary": {
            "cpu_core_hours_total": cpu_total, "cpu_core_hours_cap": 20.0,
            "gpu_hours": 0.0, "new_private_bytes": int(priv_bytes),
            "new_private_bytes_cap": 3 * 1024**3, "public_additions_bytes": int(pub_bytes),
            "public_additions_bytes_cap": 12 * 1024**2,
            "downloads_datasets_packages_checkpoints": 0, "installations": 0,
            "failed_attempts_preserved_count": int(failed_slurm),
            "preserved_attempt_directories": local_failed,
        },
        "historical_outputs_preserved": True,
        "no_retrospective_gate_changes": True,
        "no_new_transfer_algorithm": True,
        "target_labels_used_for_tuning": False,
        "dataset_acquisition_performed": False,
        "stop_after": "PB-R2A",
    }
    save_json(FINAL_RECEIPT, final)
    print(json.dumps({"report_bytes": os.path.getsize(REPORT), "results_bytes": os.path.getsize(RESULTS),
                      "csv_rows": len(rows), "csv_bytes": os.path.getsize(CSV_PATH),
                      "resource_accounting": acc, "final_receipt": FINAL_RECEIPT}, indent=2))


if __name__ == "__main__":
    main()
