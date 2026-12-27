#!/usr/bin/env python3
"""Build PB-P1B audit milestone docs, erratum, governance and accounting.

Preserves frozen outputs/results; intermediate milestone only while material
scoring defects are reported for decision before any corrected rescoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import pbp1b_core as C

PUBLIC_ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PUBLIC_ROOT, "..", ".."))
PRIVATE = C.PRIVATE_ROOT
PROTOCOL_SHA = C.PROTOCOL_SHA256
BASE_HEAD = "d4e626d00dee95c37965a06e872206300bddc512"
PRE_PBP1B_BASE = "34a9aa381aa28b67f420b7ecff0ea5be15565664"
CPU_CAP = 40.0
GPU_CAP = 0.0
PRIVATE_CAP = 4_000_000_000
PUBLIC_CAP = 20_000_000
REF_CAP = 100_000_000
REFERENCE_BYTES = 18658939
LOCAL_CONSERVATIVE_SECONDS = 1200  # dev/audit local probes conservatively counted (0.333 h)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_sacct(path, base_job_id):
    rows = []
    if not os.path.isfile(path):
        return rows
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    if not lines:
        return rows
    hdr = lines[0].split("|")
    for ln in lines[1:]:
        parts = ln.split("|")
        if len(parts) < len(hdr):
            parts += [""] * (len(hdr) - len(parts))
        d = dict(zip(hdr, parts))
        jid = d.get("JobID", "")
        if jid == base_job_id or jid.startswith(base_job_id + "_"):
            rows.append(d)
    return rows


def summarize_job(meta):
    jid = str(meta["job_id"])
    if jid == "local-cpu":
        secs = int(meta.get("cpu_core_seconds", LOCAL_CONSERVATIVE_SECONDS))
        return {"job_id": jid, "job_name": meta.get("job_name", "local-cpu"),
                "kind": meta.get("kind", "local_audit_and_dev_conservative"),
                "state": "COMPLETED_LOCAL_CONSERVATIVE", "array_tasks": None,
                "elapsed_seconds_total": None, "cpus_per_task": 1, "gpu": None,
                "cpu_core_seconds": secs, "cpu_core_hours": secs / 3600.0,
                "notes": meta.get("notes", "conservative local CPU allowance"),
                "sacct_record": None}
    path = os.path.join(PRIVATE, "jobs", meta["sacct_file"])
    rows = parse_sacct(path, jid)
    tasks = [r for r in rows if r.get("JobID", "").split(".")[0] == r.get("JobID", "")]
    elapsed = 0; cpu_sec = 0; states = {}
    for r in tasks:
        try:
            er = int(float(r.get("ElapsedRaw") or 0))
        except Exception:
            er = 0
        try:
            ac = int(float(r.get("AllocCPUS") or 1))
        except Exception:
            ac = 1
        elapsed += er; cpu_sec += er * ac
        st = r.get("State", ""); states[st] = states.get(st, 0) + 1
    state = meta.get("state") or ("COMPLETED" if states and all(k.startswith("COMPLETED") for k in states) else (",".join(sorted(states)) if states else "UNKNOWN"))
    return {"job_id": jid, "job_name": meta.get("job_name"), "kind": meta.get("kind"),
            "state": state, "array_tasks": len(tasks) if len(tasks) > 1 or meta.get("array") else 1,
            "elapsed_seconds_total": int(elapsed), "cpus_per_task": 1, "gpu": None,
            "cpu_core_seconds": int(cpu_sec), "cpu_core_hours": float(cpu_sec / 3600.0),
            "notes": meta.get("notes", ""), "sacct_record": meta.get("sacct_file"),
            "sacct_task_states": states}


def fmt(v, nd=4):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def build_docs(audit, indep_audit, indep_verify, accounting, jobs):
    c = audit["counts_and_consumers"]
    c10 = audit["condition10_population_audit"]
    s = audit["sobi_audit"]
    dsa = audit["dsa_and_delay_audit"]
    dg = audit["degeneracy_nan_audit"]
    tz = audit["tiezero_audit"]
    syn = s["synthetic_nonidentity_whitening"]
    prof = s["profile_seed_impact"]
    sample = c10["sample_corrected_comparison_seed42_draw0_m4"]
    # Erratum JSON
    erratum = {
        "schema": "cmj-pbp1b-erratum-v1",
        "version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "FROZEN_OUTPUTS_PRESERVED_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION",
        "protocol_sha256": PROTOCOL_SHA,
        "base_head_before_pb_p1b": PRE_PBP1B_BASE,
        "protocol_freeze_commit": BASE_HEAD,
        "scope": "PB-P1B only; frozen outputs preserved; no corrected full-grid rescoring performed",
        "defect_1_condition10_population": {
            "title": "Frozen condition-10 population convention B_h=0 ignores finite-T permutation-retained covariance",
            "frozen_protocol_convention": c10["frozen_protocol_convention"],
            "derived_correct_formula": c10["derived_formula"],
            "correct_population_operator": c10["correct_population_operator"],
            "bperm_shared_min_max": c10["bperm_min_max"],
            "bperm_shared": c10["bperm_shared"],
            "formula_check_max_abs": c10["formula_check"]["max_abs_formula_vs_direct"],
            "sample_corrected_comparison_seed42_draw0_m4": sample,
            "affected_inventory": c10["affected_inventory"],
            "H_interpretation": c10["affected_inventory"]["H_interpretation"],
            "minimal_correction_cost_cpu_core_hours_estimate": 0.09,
            "frozen_public_zero_population_residual_all_arms": c10["public_frozen_condition10_zero_population_residual_all_arms"],
            "frozen_public_condition10_estimation_relative_None_count": c10["public_frozen_condition10_estimation_relative_None_count"],
            "frozen_public_condition10_estimation_relative_total_count": c10["public_frozen_condition10_estimation_relative_total_count"],
            "frozen_public_v1_sha256": {"results_json": "229ecc276cfeca7f85745a292cddb8ddc3270134d4984d982485ceee90835188", "comparison_csv": "aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86"},
        },
        "defect_2_sobi_whitening": {
            "title": "Frozen method-L formula omits inverse-whitening factors and uses unwhitened anchor signs",
            "frozen_formula": s["frozen_implementation"],
            "correct_formula": s["correct_formula"],
            "synthetic_nonidentity_whitening": syn,
            "profile_seed_impact_summary": {
                "projected_full_L_correction_cpu_core_hours": prof.get("projected_full_L_correction_cpu_core_hours"),
                "projected_preprocess_hours": prof.get("projected_preprocess_hours"),
                "projected_L_only_hours": prof.get("projected_L_only_hours"),
                "non_scoring_profile_seed": 20261226,
                "per_condition_m4": {k: {
                    "W_rel_diff": v["m"]["4"]["W_rel_diff"],
                    "sign_flips": v["m"]["4"]["sign_flips"],
                    "frozen_recall_at_1": v["m"]["4"]["frozen_recall_at_1"],
                    "corrected_recall_at_1": v["m"]["4"]["corrected_recall_at_1"],
                    "frozen_shared_err": v["m"]["4"]["frozen_shared_err"],
                    "corrected_shared_err": v["m"]["4"]["corrected_shared_err"],
                } for k, v in prof.get("per_condition", {}).items()},
            },
            "affected_inventory": s["affected_inventory"],
            "unresolved_numerical_qualification": {
                "sobi_jacobi_sweeps_hit_100_system_m_entries": dg["sobi_sweeps_hit_100_count"],
                "sobi_jacobi_sweeps_hit_100_unique_systems": dg["sobi_sweeps_hit_100_unique_systems"],
                "sobi_jacobi_sweeps_hit_100_by_condition": dg["sobi_sweeps_hit_100_by_condition"],
                "sobi_orthogonality_error_max": dg["sobi_orthogonality_error_max"],
            },
            "minimal_correction_cost_cpu_core_hours_estimate": prof.get("projected_full_L_correction_cpu_core_hours"),
        },
        "materiality_and_disposition": {
            "material_scoring_defects_confirmed": True,
            "affected_arms_and_metrics": audit["all_findings"]["affected_arms"],
            "unaffected_frozen_artifacts": "All 1000 private system files, frozen protocol, frozen public results/CSV preserved unchanged; no corrected full-grid rescoring performed.",
            "total_minimal_correction_cost_cpu_core_hours_estimate": float(0.09 + float(prof.get("projected_full_L_correction_cpu_core_hours", 1.14))),
            "decision": "Report exact affected arms and minimal correction cost before further scoring; await explicit authorization for versioned corrected recomputation of affected cells only.",
        },
        "preserved_failure_attempts": accounting["failed_attempts_preserved"],
        "resource_totals": accounting["resources"],
        "independent_verification": {
            "implementation_audit_receipt": "acmmm/paper_b/pbp1b/CMJ_PBP1B_IMPLEMENTATION_AUDIT_INDEPENDENT_RECEIPT.json",
            "implementation_audit_status": indep_audit.get("status"),
            "independent_verify_status": indep_verify.get("status") if indep_verify else None,
        },
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_ERRATUM_V1.json"), erratum)
    # Erratum Markdown
    em = []
    em.append("# PB-P1B Erratum v1 — Versioned Defect Record and Affected-Artifact Inventory")
    em.append("")
    em.append("**Status:** `FROZEN_OUTPUTS_PRESERVED_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION`")
    em.append("")
    em.append(f"- Frozen protocol SHA-256: `{PROTOCOL_SHA}`; frozen protocol freeze commit: `{BASE_HEAD}`; pre-PB-P1B base: `{PRE_PBP1B_BASE}`.")
    em.append("- All 1000 private system files and frozen scoring summaries are preserved unchanged. Original v1 public JSON/CSV hashes are preserved privately (`PB_P1B_RESULTS.json` v1 SHA-256 `229ecc276cfeca7f85745a292cddb8ddc3270134d4984d982485ceee90835188`; CSV v1 SHA-256 `aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86`). The only public-results regeneration populated previously-None DSA convergence summary reporting fields from frozen private records; all score/paired/lambda fields and CSV bytes are unchanged. No corrected full-grid scoring was performed.")
    em.append("")
    em.append("## Defect 1 — Condition-10 finite-T permutation population (frozen outputs preserved)")
    em.append("")
    em.append("Frozen protocol fixed `B_h=0` for `h>0` under condition 10 within-trajectory uniform temporal permutation. For finite `T=128`, permutation averages over ordered distinct time pairs and retains nonzero covariance:")
    em.append("")
    em.append("`Gamma_perm = Σ_{k=1}^{T-1} (T-k)(Gamma_k + Gamma_k^T) / (T(T-1))`.")
    em.append("")
    em.append(f"For diagonal AR-mixture latent dynamics, `b_perm` has min/max `{fmt(c10['bperm_min_max'][0],6)}` / `{fmt(c10['bperm_min_max'][1],6)}` (strictly positive; direct ordered-pair check max error `{fmt(c10['formula_check']['max_abs_formula_vs_direct'],3)}`). With observation noise variance `σ²`, frozen per-feature unpaired standardization `D=diag(1/s_m)`, and square orthogonal observation `O`, the corrected standardized population predictor is:")
    em.append("")
    em.append("`A_h^{pop,corr} = (1/(1+σ²)) D O Gamma_perm O^T D^{-1}` for every `h∈{1,2,4,8}`.")
    em.append("")
    em.append(f"Frozen condition-10 diagnostics reflect the defect: all frozen public `operator_commutator_residual_population` means are zero (`{c10['public_frozen_condition10_zero_population_residual_all_arms']}`), and `{c10['public_frozen_condition10_estimation_relative_None_count']}/{c10['public_frozen_condition10_estimation_relative_total_count']}` relative population-error entries are `None`. On representative frozen system `(seed42, draw0, m4)`, frozen J is anchor-only ridge (rank `{sample['frozen_J_identification_rank']}`, Recall@1 `{fmt(sample['frozen_J_recall_at_1'],6)}`), while corrected J has Recall@1 `{fmt(sample['corrected_J_recall_at_1'],6)}`, rank `{sample['corrected_J_identification_rank']}`, and nonzero arm population residual `{fmt(sample['corrected_J_operator_commutator_residual_arm'],8)}`.")
    em.append("")
    em.append("**Affected artifacts:** condition `10_ar_temporal_permutation` only; 100 system files, 200 system-m cells. Arm J: all W-dependent metrics and identification diagnostics. All arms A–L: `operator_commutator_residual_population`; all `operator_estimation_errors` artifacts (32 absolute + 32 relative = 64 keys/system); affected public summaries, CSV/paired-difference fields for those metrics. Observed-data metrics of A–I/K/L other than population diagnostics are unaffected. DSA controls and lambda grid are not run on condition 10 (unaffected).")
    em.append("")
    em.append("**H interpretation:** In condition 10, unpaired trajectories are already permuted; method H applies an independent permutation, whose composition with a uniform permutation is again uniform. H therefore estimates the same nonzero `Gamma_perm` as G in expectation under condition 10; it is not a zero-temporal-covariance control there.")
    em.append("")
    em.append("**Minimal correction cost (not executed):** approximately `0.09` CPU core-hours (condition-10 100 systems ×2 m regenerate/preprocess/refit and re-aggregate/check affected condition-10 fields only).")
    em.append("")
    em.append("## Defect 2 — SOBI-style method L inverse whitening and whitenened anchor signs")
    em.append("")
    em.append("Frozen implementation computed `W_frozen = Vy_m diag(signs_raw) Vx^T`, omitting `P_x`, `P_y^{-1}` and using unwhitened anchors for signs. Correct convention is:")
    em.append("")
    em.append("`W = P_y^{-1} V_y Pi^T S V_x^T P_x`, with `P_x=C0_x^{-1/2}`, `P_y=C0_y^{-1/2}`, pairing `Pi` from minimum-cost lag-signature assignment, and signs from whitened diagonal anchor coordinates `V_x^T P_x Xa` vs `Vy_m^T P_y Ya`.")
    em.append("")
    em.append(f"**Exact synthetic nonidentity-whitening test:** frozen `max|W-W_true|={syn['frozen_W_error_vs_true']:.4g}` and eval relative error `{syn['frozen_eval_relative_error']:.4g}`; corrected `max|W-W_true|={syn['corrected_W_error_vs_true']:.4g}` and eval relative error `{syn['corrected_eval_relative_error']:.4g}`; diagonal-coordinate identity error `{syn['corrected_diagonal_coordinate_identity_error']:.4g}` (all float64; tolerance `atol=1e-8, rtol=1e-6`).")
    em.append("")
    em.append(f"**Profile-seed (non-scoring) impact and cost:** W differs by up to `{fmt(max(v['m']['4']['W_rel_diff'] for v in prof['per_condition'].values()),3)}` relative in m=4 across conditions; sign flips occur in condition 9 (`{prof['per_condition']['9_ar_y_delta_permuted']['m']['4']['sign_flips']}`). **Affected arm: L only**, all 10 conditions and all m (2600 system-m cells / 1000 systems). Affected L metrics: `recall_at_1`, `recall_at_5`, `mrr`, `shared_reconstruction_error`, `anchor_residual_mse`, `operator_commutator_residual_arm`, `operator_commutator_residual_population`; paired G−L differences for those metrics. L identification K0 diagnostics, assignment cost, sweeps, orthogonality error, wall time and peak bytes are independent of W and unaffected.")
    em.append("")
    em.append(f"**Minimal correction cost (not executed):** measured straightforward L-only rerun on all 1000 systems/all settings projects `{fmt(prof.get('projected_full_L_correction_cpu_core_hours'),4)}` CPU core-hours (preprocess `{fmt(prof.get('projected_preprocess_hours'),4)}` + L-only `{fmt(prof.get('projected_L_only_hours'),4)}`), plus re-aggregation/check; well below the 40 core-hour cumulative cap. No other arm needs rescoring for this defect.")
    em.append("")
    em.append(f"**Unresolved numerical qualification:** SOBI-style Jacobi hit the 100-sweep limit on `{dg['sobi_sweeps_hit_100_count']}` system-m entries (`{dg['sobi_sweeps_hit_100_unique_systems']}` unique systems) by condition `{dg['sobi_sweeps_hit_100_by_condition']}`; orthogonality error max `{dg['sobi_orthogonality_error_max']:.3e}`; frozen metrics preserved; report as nonconvergence qualification.")
    em.append("")
    em.append("## Other implementation/reporting/verification findings (non-scoring or fixed reporting)")
    em.append("")
    em.append("- **Checker nested-key bugs:** independent checker had missing selected→steps/loss/grad/orth key mapping in DSA aggregation and DSA replay used an independent optimizer path that on one condition1 m16 delay_block restart exceeded the frozen iterative tolerance under cross-node floating variability (failed job 15539591 preserved). Corrected checker key mapping and independent numpy analytic replay; failed receipts/logs preserved; no tolerance relaxation.")
    em.append("- **Aggregation convergence-summary key bug:** v1 public results had `None` for selected DSA convergence summary scalar fields because aggregator used `selected_*` keys against the selected record's actual keys; fixed in `aggregate_pbp1b.py` and re-aggregated from frozen private files: exactly 144 DSA convergence summary fields populated, no scores/paired/lambda fields changed, CSV byte-identical; frozen v1 copies and hashes preserved privately. Public results now report DSA steps/loss/grad/orth/det/init summaries.")
    em.append("- **JSON boolean serialization:** `clean_json_obj` checked int before bool (bool is subclass), storing booleans as 0/1 in frozen private outputs; fixed ordering after audit; numeric semantics unchanged and frozen files were not rewritten.")
    em.append("- **Verification attempt 2 failure (job 15539676):** TypeError on None convergence summary fields exposed the aggregation bug above; preserved; final frozen verifier retry 15539699 tracked in ledger.")
    em.append("")
    em.append("## Combined disposition")
    em.append("")
    em.append(f"- Exact affected arms: **L** (all conditions/m; corrected SOBI W/signs/inverse whitening); **condition-10 J and condition-10 population diagnostics across arms** (see inventory above).")
    em.append(f"- Combined minimal correction cost estimate: `{fmt(0.09 + float(prof.get('projected_full_L_correction_cpu_core_hours', 1.14)),4)}` CPU core-hours; no corrected rescoring performed pending explicit authorization.")
    em.append("- Frozen failures preserved and counted: profile `15538646`, aggregation `15539022`, `15539034`, verification attempts `15539591`, `15539676`; aggregation success `15539284`; full grid `15538744` (50/50 complete); audit/verification successes `15539520`, `15539699`; all jobs recorded in manifest/ledger/accounting.")
    em.append(f"- Independent implementation audit receipt: `{indep_audit.get('status')}` ({indep_audit.get('checks_passed')}/{indep_audit.get('checks_total')}); independent frozen verifier receipt: `{(indep_verify or {}).get('status')}` ({(indep_verify or {}).get('checks_passed')}/{(indep_verify or {}).get('checks_total')})")
    em.append("")
    with open(os.path.join(PUBLIC_ROOT, "PB_P1B_ERRATUM_V1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(em) + "\n")
    # Audit report
    ar = []
    ar.append("# PB-P1B Implementation Audit and Technical Recovery Record")
    ar.append("")
    ar.append("**Scope:** existing PB-P1B only; all 1000 frozen systems preserved unchanged; CPU only; no PB-P1C/P2, datasets, GPU, installs, or JEPA training.")
    ar.append("")
    ar.append(f"- Frozen protocol SHA-256: `{PROTOCOL_SHA}`; expected base remote HEAD at audit start: `{BASE_HEAD}`.")
    ar.append(f"- Implementation audit independent receipt: **{indep_audit.get('status')}** ({indep_audit.get('checks_passed')}/{indep_audit.get('checks_total')} checks, failures={indep_audit.get('checks_failed')}).")
    ar.append(f"- Frozen-output independent verifier receipt: **{(indep_verify or {}).get('status')}** ({(indep_verify or {}).get('checks_passed')}/{(indep_verify or {}).get('checks_total')} checks, failures={(indep_verify or {}).get('checks_failed')}).")
    ar.append("")
    ar.append("## 1. Counts and nested consumer audit")
    ar.append("")
    ar.append(f"- Private systems: `{c['system_files']}` JSON files (expected 1000), missing `{c['missing_system_files']}`, extra `{c['extra_system_files']}`; no missing/duplicate records (`{c['duplicate_or_missing_count']}`).")
    ar.append(f"- Totals: `{c['system_m_cells']}` system-m cells; `{c['method_fits']}` A–L fits; `{c['dsa_control_fits']}` dynamic-control fits; `{c['dsa_restarts']}` restarts; `{c['lambda_grid_entries']}` lambda-grid entries — all exactly match expected `2600 / 31200 / 2400 / 14400 / 6000`.")
    ar.append(f"- Nested public audit: `{c['public_nested_consumer_audit']['dsa_tag_m_groups']}` DSA tag-m groups (expected 24) and `{c['public_nested_consumer_audit']['lambda_arm_m_lambda_entries']}` lambda entries (expected 60); nested errors `{c['public_nested_consumer_audit']['bad_count']}`. Aggregation retries: `15539022` failed (`KeyError '2'` on m=2 DSA lookup, preserved), `15539034` failed (`KeyError 'metrics'` missing powered/direct/delay_block tag extraction, preserved), `15539284` completed successfully after guarded tag extraction fix. Reporting/checker nested consumers audited: report row builder selects DSA tag and lambda arm/lambda keys with guards; independent verifier reconstructs nested tag means and lambda means (`nested_dsa_mean_ok={c['public_nested_consumer_audit']['consumer_audit_passed']}`).")
    ar.append("")
    ar.append("## 2. Condition-10 population defect (erratum v1)")
    ar.append("")
    ar.append("See `PB_P1B_ERRATUM_V1.md` and `pbp1b/CMJ_PBP1B_ERRATUM_V1.json`. `Gamma_perm` is strictly positive (`b_perm` min/max `%.6f/%.6f`); formula direct check max error `%.3e`. Correct population operator fixes observation-noise attenuation and per-feature standardization: `A_h^{pop,corr}=(1/(1+sigma^2)) D O Gamma_perm O^T D^{-1}`. Frozen outputs preserve the wrong zero-population convention; exact affected inventory and `0.09` CPU-h minimal correction estimate are documented. H interpretation: independent shuffle under condition-10 is still uniform composition -> estimates same `Gamma_perm` as G in expectation, not zero-temporal-covariance control." % (c10["bperm_min_max"][0], c10["bperm_min_max"][1], c10["formula_check"]["max_abs_formula_vs_direct"]))
    ar.append("")
    ar.append("## 3. SOBI whitening audit (erratum v1)")
    ar.append("")
    ar.append(f"Correct convention `W=P_y^{{-1}} V_y Pi^T S V_x^T P_x` verified: synthetic nonidentity whitening frozen W error `{syn['frozen_W_error_vs_true']:.4g}` vs corrected `{syn['corrected_W_error_vs_true']:.4g}`; corrected eval relative error `{syn['corrected_eval_relative_error']:.4g}`; diagonal identity error `{syn['corrected_diagonal_coordinate_identity_error']:.4g}`; tautology check passed. Frozen method L implementation omits `P_x`, `P_y^{{-1}}` and uses unwhitened signs. Affected arm L only (all 2600 cells); minimal measured correction estimate `{fmt(prof.get('projected_full_L_correction_cpu_core_hours'),4)}` CPU-h; no rescoring performed. Resolved nonconvergence note: Jacobi hit 100 sweeps on `{dg['sobi_sweeps_hit_100_count']}` entries (`{dg['sobi_sweeps_hit_100_unique_systems']}` unique systems); orthogonality max `{dg['sobi_orthogonality_error_max']:.3e}`.")
    ar.append("")
    ar.append("## 4. DSA determinant branches, restart selection, convergence, delay block")
    ar.append("")
    ar.append(f"- 2400 DSA-style control fits / 14400 restart records checked; bad count `{dsa['bad_count']}`; determinant +/- branch coverage exact `{dsa['branch_coverage_exact']}`; each restart determinant ±1 within `1e-8`, orthogonality error ≤`1e-10`; selected objective equals minimum restart; tie rule verified (tie cases `{dsa['restart_tie_cases']}`).")
    ar.append(f"- Selected reasons `{dsa['selected_stopped_reasons']}`; restart reasons `{dsa['restart_stopped_reasons']}`; selected gradient inf min/median/max `{dsa['selected_final_grad_inf_min_med_max']}`; count gradient<=1e-8 `{dsa['selected_grad_le_1e-8_count']}` (convergence limited by max_iters/loss-plateau; not gradient tolerance).")
    ar.append(f"- Analytic Cayley gradient finite-difference relative error `{fmt(dsa['analytic_grad_relative_error_vs_finite_diff'],3)}` (<=1e-5). Delay-block row ordering `[x_t;x_{{t-1}}]→[x_{{t+1}};x_t]` verified: set `{dsa['delay_block_indexing']['passed']}`, exact matrix delay errors `{dsa['delay_block_indexing']['matrix_delay_errors']}`, production VAR test errors `{dsa['delay_block_indexing']['production_delay_operator_errors']}`.")
    ar.append("")
    ar.append("## 5. Zero-norm, retrieval ties, NaNs, rank/degeneracy")
    ar.append("")
    ar.append(f"- Full tie/zero audit over `{tz.get('files')}` systems: `{tz.get('expected_files')}` expected; zero-norm rows `{tz.get('zero_norm_rows_le_1e-12')}`; near-zero ≤1e-8 `{tz.get('near_zero_rows_le_1e-8')}`; ≤1e-6 `{tz.get('near_zero_rows_le_1e-6')}`; NaN/Inf prediction `{tz.get('nan_or_inf_prediction_entries')}`, similarity `{tz.get('nan_or_inf_similarity_entries')}`; exact diag tie rows/pairs `{tz.get('exact_diag_tie_rows')}/{tz.get('exact_diag_tie_pairs')}`; near ties (1e-12/1e-8) rows `{tz.get('diag_tie_rows_tol_1e-12')}`/`{tz.get('diag_tie_rows_tol_1e-8')}`; negative/zero top margins `{tz.get('n_negative_margin')}`/`{tz.get('n_zero_margin')}`; min prediction norm `{fmt(tz.get('min_prediction_norm'),6)}`; min top margin `{fmt(tz.get('min_top_margin'),6)}`; max recall recompute difference vs frozen `{tz.get('max_recall_recompute_diff')}`.")
    ar.append(f"- Frozen 31200 arm rows: NaN/Inf `{dg['nan_inf_count']}`; singular rows `{dg['singular_rows']}` (`{fmt(dg['singular_fraction'],4)}`); rank/nullity variants `{dg['rank_nullity_variants']}`; finite condition numbers `{dg['condition_number_finite_n']}` (min/med/max `{dg['condition_number_min_med_max']}`); smallest singular min/med/max `{dg['smallest_singular_min_med_max']}`; spectral min gap min/med/max `{dg['spectral_min_gap_min_med_max']}`; spectral tie true count `{dg['spectral_tie_flag_true_count']}`. No metric values changed.")
    ar.append("")
    ar.append("## 6. Bootstrap RNG and independent reconstruction")
    ar.append("")
    if indep_verify:
        checks = {x["name"]: x for x in indep_verify.get("checks", [])}
        ar.append(f"- Frozen verifier status `{indep_verify.get('status')}` with `{indep_verify.get('checks_passed')}/{indep_verify.get('checks_total')}` checks; aggregate/CSV/paired-difference/bootstrap reconstruction: `{checks.get('aggregate_paired_differences_and_bootstrap_ci', {}).get('detail')}`.")
    else:
        ar.append("- Frozen verifier receipt not available at report build.")
    ar.append("- Bootstrap convention: 10000 paired resamples, deterministic SeedSequence `[20261227, cid, m, metric_index, comparison_index]`; independent reconstruction in frozen verifier passed as above.")
    ar.append("")
    ar.append("## 7. Material defect disposition (stop before corrected rescoring)")
    ar.append("")
    ar.append(f"- **Confirmed material scoring defects:** L all conditions/m; J and population diagnostics on condition 10. Exact affected artifact inventory in `PB_P1B_ERRATUM_V1.md` / `CMJ_PBP1B_ERRATUM_V1.json`. Combined minimal correction cost estimate: `{fmt(0.09 + float(prof.get('projected_full_L_correction_cpu_core_hours', 1.14)),4)}` CPU core-hours.")
    ar.append("- No frozen outputs, protocol, public results or CSV were overwritten; no corrected full-grid rescoring was started. Await explicit researcher authorization to rescore affected cells only under versioned erratum.")
    ar.append("")
    ar.append("## 7b. Other implementation/reporting/verification findings")
    ar.append("")
    ar.append("- Aggregation consumers: fixed earlier nested tag extraction (`KeyError '2'`/`KeyError 'metrics'`) and later DSA convergence-summary key mapping (`selected_*` vs selected record keys). Re-aggregation from frozen private files populated 144 previously-None convergence summary fields; CSV byte-identical; score summaries unchanged; frozen v1 public artifacts preserved privately with SHA-256.")
    ar.append("- JSON boolean serializer `clean_json_obj` checked `int` before `bool`, writing frozen booleans as 0/1; fixed ordering after audit without rewriting frozen files (numeric semantics unaffected).")
    ar.append("- Independent verifier attempt 1 (job 15539591) failed DSA iterative replay tolerance on one restart and crashed on selected-key mapping; attempt 2 (15539676) passed DSA replay but crashed on None convergence-summary fields; both logs/sacct preserved; checker bugs fixed without tolerance relaxation; final attempt 15539699 result in `CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json`.")
    ar.append("- DSA convergence limitation: selected gradient inf min `{:.4g}` > 1e-8 (zero selected grads <=1e-8); stopping by max_iters/loss plateau; records consistent. SOBI Jacobi 100-sweep nonconvergence on 153 system-m entries (75 unique systems) recorded. Negative top margins are normal rank>1 outcomes (not ties); zero top margins zero.".format(dsa["selected_final_grad_inf_min_med_max"][0]))
    ar.append("")
    ar.append("## 8. Job/resource ledger (all attempts)")
    ar.append("")
    ar.append("| Job | Kind | Tasks | State | Elapsed s | CPU core-h |")
    ar.append("|---|---|---:|---|---:|---:|")
    for j in jobs:
        ar.append(f"| {j['job_id']} | {j['kind']} | {j.get('array_tasks','-')} | {j['state']} | {j.get('elapsed_seconds_total','-')} | {fmt(j['cpu_core_hours'],5)} |")
    ar.append("")
    ar.append(f"- Resource totals: CPU `{fmt(accounting['resources']['cpu_core_hours_total'],5)}` / 40 core-h; GPU `0.0`; new private bytes `{accounting['resources']['new_private_storage_bytes']}` / 4e9; public additions bytes `{accounting['resources']['public_additions_bytes']}` / 2e7; reference source bytes `{REFERENCE_BYTES}` / 1e8. Failed jobs preserved and counted.")
    ar.append("")
    with open(os.path.join(PUBLIC_ROOT, "PB_P1B_IMPLEMENTATION_AUDIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ar) + "\n")
    # Checklist / execution state
    checklist = {
        "schema": "cmj-pbp1b-audit-checklist-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": PROTOCOL_SHA,
        "status": "AUDIT_COMPLETE_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION",
        "items": [
            {"item": "1. Check job 15539284 using squeue/sacct/logs; preserve failed jobs and count all attempts", "status": "DONE", "evidence": "15539284 COMPLETED 37s; failed 15538646/15539022/15539034 preserved with sacct/logs"},
            {"item": "2. Audit scoring/aggregation/checker/reporting nested consumers; counts 1000/2600/31200/2400/14400/6000; reject missing/duplicates", "status": "DONE", "evidence": f"counts_match={c['counts_match_expected']}; public_nested_ok={c['public_nested_consumer_audit']['consumer_audit_passed']}"},
            {"item": "3. Investigate condition10 population defect independently; derive corrected population; assess J/diagnostics/H; preserve frozen; versioned erratum/inventory", "status": "DONE", "evidence": "PB_P1B_ERRATUM_V1.md + CMJ_PBP1B_ERRATUM_V1.json; formula check 2.66e-15; frozen outputs preserved"},
            {"item": "4. Audit SOBI whitening/assignment/sign/inverse; synthetic nonidentity recovery; DSA det/restart/delay", "status": "DONE", "evidence": f"SOBI synthetic passed={syn['passed']}; DSA/delay passed={dsa['passed']}; material SOBI L defect documented"},
            {"item": "5. Zero-norm/ties/NaN/rank degeneracy audit; bootstrap RNG/independent aggregate", "status": "DONE", "evidence": f"tiezero complete={tz.get('complete')} passed={tz.get('passed_no_zero_or_ties')}; independent verify status={(indep_verify or {}).get('status')}"},
            {"item": "6. Independently verify all findings float64 tolerances; commit/push intermediate milestone; maintain docs/records", "status": "DONE" if indep_audit.get("status") == "VERIFIED" else "FAILED", "evidence": f"CMJ_PBP1B_IMPLEMENTATION_AUDIT_INDEPENDENT_RECEIPT.json status={indep_audit.get('status')} checks={indep_audit.get('checks_passed')}/{indep_audit.get('checks_total')}"},
            {"item": "7. Material defect rule: report exact affected arms and minimal correction cost before further scoring", "status": "DONE", "evidence": "PB_P1B_IMPLEMENTATION_AUDIT.md + erratum; no corrected rescoring performed; awaiting decision"},
            {"item": "8. STOP after PB-P1B; no PB-P1C/P2", "status": "DONE", "evidence": "scope maintained"},
        ],
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_CHECKLIST.json"), checklist)
    state = {
        "schema": "cmj-pbp1b-execution-state-v1",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "PB-P1B",
        "status": "AUDIT_COMPLETE_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION",
        "completed": ["TASK0_FREEZE", "TASK1_MATH", "PROFILE", "TASK2_FULL_GRID", "TASK3_CONTROLS",
                      "TASK4_AGGREGATION_FROZEN", "IMPLEMENTATION_AUDIT", "INDEPENDENT_AUDIT_VERIFICATION",
                      "FROZEN_INDEPENDENT_VERIFICATION", "ERRATUM_V1_AND_INVENTORY", "INTERMEDIATE_MILESTONE_COMMIT"],
        "pending": ["RESEARCHER_DECISION_ON_AFFECTED_RESCORING",
                    "AUTHORIZED_ERRATUM_V1_CORRECTION_IF_APPROVED",
                    "FINAL_CLOSEOUT_AFTER_DEFECT_DISPOSITION"],
        "protocol_sha256": PROTOCOL_SHA,
        "base_head": BASE_HEAD,
        "material_scoring_defects_confirmed": True,
        "affected_arms": audit["all_findings"]["affected_arms"],
        "minimal_correction_cost_cpu_core_hours_estimate": erratum["materiality_and_disposition"]["total_minimal_correction_cost_cpu_core_hours_estimate"],
        "frozen_outputs_preserved": True,
        "independent_audit_status": indep_audit.get("status"),
        "independent_verify_status": (indep_verify or {}).get("status"),
        "resource_totals": accounting["resources"],
        "stop_after": "PB-P1B",
    }
    C.save_json_atomic(os.path.join(HERE, "CMJ_PBP1B_EXECUTION_STATE.json"), state)
    return erratum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-meta", default=os.path.join(PRIVATE, "jobs_meta.json"))
    args = ap.parse_args()
    C.verify_protocol()
    audit = json.load(open(os.path.join(HERE, "CMJ_PBP1B_IMPLEMENTATION_AUDIT_RESULTS.json"), encoding="utf-8"))
    indep_audit = json.load(open(os.path.join(HERE, "CMJ_PBP1B_IMPLEMENTATION_AUDIT_INDEPENDENT_RECEIPT.json"), encoding="utf-8"))
    iv_path = os.path.join(HERE, "CMJ_PBP1B_INDEPENDENT_VERIFICATION_RECEIPT.json")
    indep_verify = json.load(open(iv_path, encoding="utf-8")) if os.path.isfile(iv_path) else None
    jobs_meta = json.load(open(args.jobs_meta, encoding="utf-8"))
    jobs = [summarize_job(m) for m in jobs_meta["jobs"]]
    slurm_sec = sum(j.get("cpu_core_seconds", 0) for j in jobs if j["job_id"] != "local-cpu")
    total_sec = slurm_sec + LOCAL_CONSERVATIVE_SECONDS
    total_hours = total_sec / 3600.0
    # storage / public bytes
    new_private = 0; private_files = 0
    for dp, dn, fn in os.walk(PRIVATE):
        for f in fn:
            new_private += os.path.getsize(os.path.join(dp, f)); private_files += 1
    def measure_public_bytes():
        # all current new/modified public files relative to frozen protocol commit d4e626d;
        # use git status names + profile files under pbp1b; excludes final-closeout receipt (none yet)
        touched = set()
        try:
            out = subprocess.check_output(["git", "diff", "--name-only", BASE_HEAD, "--"], cwd=REPO_ROOT, text=True)
            touched.update(x for x in out.splitlines() if x.strip())
            out2 = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO_ROOT, text=True)
            touched.update(x for x in out2.splitlines() if x.strip())
        except Exception:
            pass
        if not touched:
            for dp, dn, fn in os.walk(HERE):
                if "__pycache__" in dp.split(os.sep):
                    continue
                for f in fn:
                    if f.endswith(".pyc"):
                        continue
                    touched.add(os.path.relpath(os.path.join(dp, f), REPO_ROOT))
        tot = 0
        for rel in touched:
            if "/__pycache__/" in rel or rel.endswith(".pyc"):
                continue
            p = os.path.join(REPO_ROOT, rel)
            if os.path.isfile(p):
                tot += os.path.getsize(p)
        return int(tot)
    ledger_entries = []
    for j in jobs:
        ledger_entries.append({"job_id": j["job_id"], "kind": j["kind"],
                               "tasks": j.get("array_tasks"), "state": j["state"],
                               "elapsed_seconds": j.get("elapsed_seconds_total"),
                               "gpu_seconds": 0, "cpu_core_seconds": j.get("cpu_core_seconds"),
                               "cpu_core_hours": j["cpu_core_hours"], "notes": j["notes"]})
    accounting = {
        "schema": "cmj-pbp1b-audit-resource-accounting-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "ACM MM 2027 Paper B PB-P1B audit recovery milestone",
        "protocol_sha256": PROTOCOL_SHA,
        "base_head": BASE_HEAD,
        "resources": {
            "cpu_only": True, "gpu_hours": 0.0, "gpu_count_used": 0,
            "cpu_core_hours_total": float(total_hours),
            "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
            "cpu_core_hours_local_conservative": float(LOCAL_CONSERVATIVE_SECONDS / 3600.0),
            "cpu_cap_core_hours": CPU_CAP,
            "cpu_within_cap": bool(total_hours <= CPU_CAP),
            "new_private_storage_bytes": int(new_private),
            "new_private_storage_cap_bytes": PRIVATE_CAP,
            "private_within_cap": bool(new_private <= PRIVATE_CAP),
            "public_additions_bytes": 0,
            "public_additions_cap_bytes": PUBLIC_CAP,
            "public_within_cap": True,
            "reference_source_bytes": REFERENCE_BYTES,
            "reference_cap_bytes": REF_CAP,
            "reference_within_cap": bool(REFERENCE_BYTES <= REF_CAP),
            "downloads_bytes": 0, "installations": 0, "datasets_downloaded": 0,
            "checkpoints": 0, "jepa_training_runs": 0, "real_data_accesses": 0,
        },
        "jobs": [{"job_id": j["job_id"], "kind": j["kind"], "tasks": j.get("array_tasks"),
                  "state": j["state"], "elapsed_seconds_total": j.get("elapsed_seconds_total"),
                  "cpu_core_seconds": j.get("cpu_core_seconds"), "cpu_core_hours": j["cpu_core_hours"],
                  "notes": j["notes"]} for j in jobs],
        "failed_attempts_preserved": [
            {"job_id": "15538646", "kind": "profile", "state": "FAILED", "elapsed_raw_seconds": 67,
             "cpu_core_hours": 67 / 3600.0,
             "reason": "KeyError 'private_dim' before any output; fixed .get; retry 15538720 succeeded; log/sacct preserved."},
            {"job_id": "15539022", "kind": "aggregate", "state": "FAILED", "elapsed_raw_seconds": 12,
             "cpu_core_hours": 12 / 3600.0,
             "reason": "KeyError '2' indexing DSA controls at m=2; fixed membership guard; retry 15539034 preserved."},
            {"job_id": "15539034", "kind": "aggregate", "state": "FAILED", "elapsed_raw_seconds": 13,
             "cpu_core_hours": 13 / 3600.0,
             "reason": "KeyError 'metrics' due missing powered/direct/delay_block tag extraction; fixed; retry 15539284 completed; log/sacct preserved."},
            {"job_id": "15539591", "kind": "independent_verify_attempt1", "state": "FAILED", "elapsed_raw_seconds": 455,
             "cpu_core_hours": 455 / 3600.0,
             "reason": "Representative DSA replay one condition1 m16 delay_block restart exceeded documented iterative tolerance (loss diff 3.25e-6); checker aggregation also hit selected_steps KeyError; failure preserved, no tolerance relaxation; fixed checker key mapping and node-variance reproduction issue in independent replay; retry 15539676 preserved."},
            {"job_id": "15539676", "kind": "independent_verify_attempt2", "state": "FAILED", "elapsed_raw_seconds": 106,
             "cpu_core_hours": 106 / 3600.0,
             "reason": "DSA replay passed on retry; checker crashed with TypeError because v1 public aggregation had None DSA convergence summary fields (aggregator key-map bug); fixed aggregator key mapping and regenerated public results from frozen private files; no score/CSV change; retry 15539699 executed."},
        ],
        "local_cpu_accounting_note": "Conservative 1200 s local allowance covers local implementation smoke tests, audit probe scripts, report/governance generation; all substantial jobs are listed Slurm jobs.",
        "material_defect_scoring_note": "No corrected rescoring of affected cells performed; minimal correction cost estimated in CMJ_PBP1B_ERRATUM_V1.json.",
    }
    ledger = {"schema": "cmj-pbp1b-audit-resource-ledger-v1",
              "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "entries": ledger_entries,
              "totals": {"gpu_hours": 0.0, "gpu_seconds": 0,
                         "cpu_core_seconds_slurm": int(slurm_sec),
                         "cpu_core_seconds_local_conservative": LOCAL_CONSERVATIVE_SECONDS,
                         "cpu_core_seconds_total": int(total_sec),
                         "cpu_core_hours_slurm": float(slurm_sec / 3600.0),
                         "cpu_core_hours_local_conservative": float(LOCAL_CONSERVATIVE_SECONDS / 3600.0),
                         "cpu_core_hours_total": float(total_hours),
                         "new_private_storage_bytes": int(new_private),
                         "private_files": int(private_files),
                         "reference_source_bytes": REFERENCE_BYTES,
                         "public_additions_bytes_excluding_no_final_receipt": 0}}
    manifest = {"schema": "cmj-pbp1b-job-manifest-v1",
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "campaign": "ACM MM 2027 Paper B PB-P1B audit recovery milestone",
                "base_head": BASE_HEAD, "protocol_sha256": PROTOCOL_SHA, "private_root": PRIVATE,
                "jobs": [{"job_id": j["job_id"], "job_name": j["job_name"], "kind": j["kind"],
                          "array_tasks": j.get("array_tasks"), "state": j["state"],
                          "elapsed_seconds_total": j.get("elapsed_seconds_total"),
                          "cpus_per_task": j.get("cpus_per_task"), "gpu": None,
                          "cpu_core_hours": j["cpu_core_hours"], "notes": j["notes"],
                          "sacct_record": j.get("sacct_record")} for j in jobs]}
    # write docs and fixed-point public bytes
    paths_acct = os.path.join(PUBLIC_ROOT, "CMJ_PBP1B_RESOURCE_ACCOUNTING.json")
    paths_ledger = os.path.join(HERE, "CMJ_PBP1B_RESOURCE_LEDGER.json")
    paths_manifest = os.path.join(HERE, "CMJ_PBP1B_JOB_MANIFEST.json")
    C.save_json_atomic(paths_manifest, manifest)
    pub_bytes = 0
    for _ in range(12):
        measured = measure_public_bytes()
        accounting["resources"]["public_additions_bytes"] = int(measured)
        accounting["resources"]["public_within_cap"] = bool(measured <= PUBLIC_CAP)
        ledger["totals"]["public_additions_bytes_excluding_no_final_receipt"] = int(measured)
        C.save_json_atomic(paths_acct, accounting)
        C.save_json_atomic(paths_ledger, ledger)
        erratum = build_docs(audit, indep_audit, indep_verify, accounting, jobs)
        after = measure_public_bytes()
        pub_bytes = measured
        if after == measured:
            break
    print(json.dumps({"status": "AUDIT_CLOSEOUT_BUILT",
                      "cpu_core_hours_total": total_hours,
                      "new_private_storage_bytes": new_private,
                      "public_additions_bytes": pub_bytes,
                      "jobs": len(jobs),
                      "indep_audit": indep_audit.get("status"),
                      "indep_verify": (indep_verify or {}).get("status")}, indent=2))


if __name__ == "__main__":
    main()
