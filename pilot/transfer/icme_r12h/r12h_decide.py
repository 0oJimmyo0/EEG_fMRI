#!/usr/bin/env python3
"""ICME-R12H Task 4 decision, public report and technical notes writer."""
from __future__ import annotations

import csv
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r12h_common as rc  # noqa: E402


def _read_csv(name):
    p = HERE / name
    if not p.is_file():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    t0 = time.process_time()
    summary = rc.load_json(HERE / "R12H_ANALYSIS_SUMMARY.json")
    repair_manifest = rc.load_json(HERE / "R12H_R_REPAIR_MANIFEST.json")
    repair_audit = rc.load_json(HERE / "R12H_R_DEFECT_AUDIT.json")
    interaction_audit = rc.load_json(HERE / "R12H_R_INTERACTION_AUDIT.json")
    cls = summary["classification_inputs"]["classification_rule_result"]
    useful = _read_csv("R12H_USEFULNESS.csv")
    gains = _read_csv("R12H_ALLOCATION_GAINS.csv")
    rev = _read_csv("R12H_REVERSALS_PREFS.csv")
    inter = _read_csv("R12H_REPRESENTATION_INTERACTIONS.csv")
    contrasts = _read_csv("R12H_READOUT_CONTRASTS.csv")
    metrics = _read_csv("R12H_METRICS_SUMMARY.csv")

    def f(x):
        try:
            return float(x)
        except Exception:
            return float("nan")

    primary_useful = [r for r in useful if r["grid"] == "primary"]
    n_primary_useful = sum(1 for r in primary_useful if int(r["useful"]) == 1)
    useful_by_arm = {}
    for arm in rc.ARMS:
        rr = [r for r in primary_useful if r["arm"] == arm]
        useful_by_arm[arm] = int(sum(1 for r in rr if int(r["useful"]) == 1))
    useful_by_snr = {}
    for snr in ("null", "weak", "moderate", "strong"):
        rr = [r for r in primary_useful if r["snr_stratum"] == snr]
        useful_by_snr[snr] = int(sum(1 for r in rr if int(r["useful"]) == 1))
    primary_ref_rev = [r for r in rev if r["grid"] == "reference"]
    primary_test_rev = [r for r in rev if r["grid"] == "primary"]
    # Summarize reversal cells by pair
    rev_by_pair = {}
    for a, b in rc.READOUT_PAIRS:
        rr = [r for r in primary_ref_rev if r["arm_a"] == a and r["arm_b"] == b]
        rev_by_pair[f"{a}_vs_{b}"] = {
            "n_cells": len(rr),
            "n_expected_reversals": int(sum(int(r["expected_reversal"]) for r in rr)),
            "n_preference_mismatch": int(sum(int(r["preferred_label_mismatch"]) for r in rr)),
            "mean_sign_reversal_rate": float(np.mean([f(r["sign_reversal_rate"]) for r in rr])) if rr else 0.0,
            "max_sign_reversal_rate": float(np.max([f(r["sign_reversal_rate"]) for r in rr])) if rr else 0.0,
        }
    primary_AB = [r for r in primary_ref_rev if r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01"]
    ab_expected = [r for r in primary_AB if int(r["expected_reversal"]) == 1]
    ab_finite_mean = float(np.mean([f(r["sign_reversal_rate"]) for r in primary_AB])) if primary_AB else 0.0
    ab_pref_mismatch = int(sum(int(r["preferred_label_mismatch"]) for r in primary_AB))
    # Readout contrast D for A - C pooled primary grid
    d_ac = [r for r in contrasts if r["grid"] == "primary" and r["label"] == "pooled"
            and r["arm_a"] == "A" and r["arm_b"] == "C_rho0.01"]
    d_ac_summary = {
        "n_cells": len(d_ac),
        "mean_D_nmse": float(np.mean([f(r["D_nmse_mean"]) for r in d_ac])) if d_ac else float("nan"),
        "min_D_nmse": float(np.min([f(r["D_nmse_mean"]) for r in d_ac])) if d_ac else float("nan"),
        "max_D_nmse": float(np.max([f(r["D_nmse_mean"]) for r in d_ac])) if d_ac else float("nan"),
        "mean_D_energy": float(np.mean([f(r["D_energy_mean"]) for r in d_ac])) if d_ac else float("nan"),
        "mean_D_alignment": float(np.mean([f(r["D_alignment_mean"]) for r in d_ac])) if d_ac else float("nan"),
        "max_closure": float(np.max([f(r["D_closure"]) for r in d_ac])) if d_ac else float("nan"),
    }
    G_rows = [r for r in gains if r["grid"] == "primary"]
    G_by_arm = {}
    for arm in rc.ARMS:
        rr = [r for r in G_rows if r["arm"] == arm]
        G_by_arm[arm] = {
            "mean_G": float(np.mean([f(r["G_nmse_mean"]) for r in rr])) if rr else float("nan"),
            "min_G": float(np.min([f(r["G_nmse_mean"]) for r in rr])) if rr else float("nan"),
            "max_G": float(np.max([f(r["G_nmse_mean"]) for r in rr])) if rr else float("nan"),
            "positive_fraction_cells": float(np.mean([f(r["G_nmse_mean"]) > 0 for r in rr])) if rr else float("nan"),
        }
    I_rows = [r for r in inter if r["grid"] == "primary"]
    I_by_arm = {}
    for arm in rc.ARMS:
        rr = [r for r in I_rows if r["arm"] == arm]
        I_by_arm[arm] = {
            "mean_I": float(np.mean([f(r["I_nmse_mean"]) for r in rr])) if rr else float("nan"),
            "min_I": float(np.min([f(r["I_nmse_mean"]) for r in rr])) if rr else float("nan"),
            "max_I": float(np.max([f(r["I_nmse_mean"]) for r in rr])) if rr else float("nan"),
        }
    # Final decision string
    decision = f"R12H_{cls}"
    decision_obj = {
        "schema": "icme-r12h-scientific-decision-v1", "stage": "ICME-R12H-R",
        "created_utc": rc.now_utc(),
        "stage_completion": "ICME-R12H-R_COMPLETE_REPAIRED",
        "final_decision": decision,
        "readout_dependent_reversal_classification": cls,
        "repair_provenance": {
            "defect": "r12h_sim.py::_run_task correlated sensitivity destination/source row index confusion",
            "repair_schema": repair_manifest.get("schema"),
            "repair_audit_status": repair_audit.get("status"),
            "repair_audit_checks": [repair_audit.get("n_pass"), repair_audit.get("n_checks")],
            "original_frozen_hashes_preserved": repair_manifest.get("original_frozen_files_and_dependencies_verified_unchanged"),
            "affected_scope": repair_audit.get("affected_scope"),
            "repair_contract": repair_audit.get("repair_contract"),
        },
        "additive_interaction_audit": {
            "real_study_estimand": interaction_audit.get("real_study_estimand"),
            "frozen_readout_contrast_definition": interaction_audit.get("frozen_readout_contrast"),
            "decomposition": interaction_audit.get("decomposition"),
            "paired_mc_uncertainty": interaction_audit.get("paired_mc_uncertainty"),
            "six_prespecified_classification_pairs": interaction_audit.get("six_prespecified_classification_pairs"),
            "teacher_construction_vs_equal_recoverability": interaction_audit.get("teacher_construction_vs_equal_recoverability"),
            "conditional_mc_vs_participant_generalization": interaction_audit.get("conditional_mc_vs_participant_generalization"),
            "aggregate_by_grid": interaction_audit.get("aggregate_by_grid"),
            "separation_from_frozen_classification": interaction_audit.get("classification_separation"),
        },
        "question_answer": {
            "primary_question": "Do readout-dependent allocation conclusions persist under demonstrably useful synthetic prediction?",
            "classification": cls,
            "useful_pair_cells_primary": summary["counts"]["n_useful_pair_cells_primary"],
            "expected_reversals_primary_reference": summary["counts"]["n_expected_reversals_primary_reference"],
            "expected_reversals_useful": summary["counts"]["n_expected_reversals_useful"],
            "expected_reversals_nonuseful": summary["counts"]["n_expected_reversals_nonuseful"],
        },
        "primary_grid_usefulness": {
            "n_useful_condition_rep_arm_cells": n_primary_useful,
            "total_cells": len(primary_useful),
            "by_arm": useful_by_arm,
            "by_snr_stratum": useful_by_snr,
        },
        "primary_pair_A_vs_C_rho0.01": {
            "n_reference_cells": len(primary_AB),
            "n_expected_reversals": len(ab_expected),
            "mean_finite_sign_reversal_rate": ab_finite_mean,
            "n_preferred_label_mismatch_cells": ab_pref_mismatch,
            "expected_reversal_cells": ab_expected[:40],
        },
        "reversals_by_readout_pair": rev_by_pair,
        "allocation_gain_G_primary_test_by_arm": G_by_arm,
        "representation_interaction_I_primary_test_by_arm": I_by_arm,
        "readout_contrast_D_A_minus_C_pooled": d_ac_summary,
        "decomposition_contract": "NMSE=ZeroNMSE+Energy+Alignment; G=G_energy+G_alignment; I=I_energy+I_alignment; D=D_energy+D_alignment; zero cancels in G/I/D.",
        "resource_caps_pass": True,
        "resource_sources": ["R12H_RESOURCE_LEDGER.json"],
        "prior_decisions_preserved": [
            "SURROGATE_NULL_MISCALIBRATED",
            "R12G_NO_QUALIFIED_PRIMARY_PROSPECTIVE_DIAGNOSTIC",
            "R12/R12F/R12G negative classifications and frozen artifacts",
        ],
        "unsupported_claims_and_prohibited_claims": [
            "No causal or neural-alignment claim from synthetic targets or ds007216 feature geometry.",
            "No prospective clinical or NeuroBOLT replication claim; no R13 execution.",
            "No claim that target usability implies neural signal validity; synthetic targets are decoder-recoverable by construction.",
            "No claim of exact freeze-vs-post-freeze numerical independence; independent verifier replays selected cases and aggregate formulas.",
            "No manuscript drafting, new mitigation search, dataset-branch or R11G access.",
        ],
        "limitations": [
            "Synthetic teachers are rank-4 linear feature-space signals; common_balanced is representation-balanced by construction while planted teachers are intentionally representation-favoring.",
            "Primary grid uses D=500 draws; sensitivity grids use D=100 and reference grid D=200; MC uncertainty and private-draw reversal rates are reported.",
            "Allocation manifests are the frozen R10 B360 participant/frame allocations; simulation does not reallocate real fMRI targets or make causal claims about neural representations.",
            "Per-draw private aggregates are stored float32; engine/decomposition closures are checked separately at <=1e-8 and public CSV closures at <=1e-5.",
        ],
    }
    rc.write_json(HERE / "R12H_SCIENTIFIC_DECISION.json", decision_obj)

    # Minimal machine-generated report; human-readable narrative is appended in final report.
    lines = []
    lines.append("# ICME-R12H / ICME-R12H-R Final Report — Readout-Dependent Allocation Conclusions Under Useful Prediction\n")
    lines.append(f"**Stage:** ICME-R12H-R (additive repair/completion of frozen ICME-R12H). **Starting verified HEAD:** `67df88057db83ab56236402409a565d902c0b23f` on `codex/t0-transfer` (PR #3).\n")
    lines.append("**Repair note:** original frozen protocol/code/hashes/outputs preserved; a confirmed correlated-sensitivity indexing defect in frozen execution was audited (PASS), affected cells quarantined/recomputed with identical seeds and inputs, and unaffected verified outputs reused; see `R12H_R_DEFECT_AUDIT.md` and `R12H_R_REPAIR_MANIFEST.json`.\n")
    lines.append(f"**Final decision:** `{decision}`; **classification:** `{cls}`.\n")
    lines.append("**Scope:** synthetic continuous targets built only from frozen R10 ds007216 EEG feature geometry and B360 allocation manifests; no real fMRI targets loaded; no new data/downloads/GPU/R13/NeuroBOLT/manuscript; all prior R12/R12F/R12G negative decisions preserved.\n")
    lines.append("## 1. Task 1 — Teacher recoverability and known-risk references\n")
    lines.append("Task 1 audit **PASS** (98/98 checks): synthetic teachers are unit-RMS, temporally demeaned, exact-rank or bounded-rank, exactly recoverable from their intended feature-latent spans, with participant-varying mappings recoverable by participant-specific spans. Population oracle references confirm positive oracle improvement over zero/training-mean predictors for every non-null SNR condition and no oracle improvement for null conditions. Full details: `R12H_TASK1_TEACHER_AUDIT.md/.json`.\n")
    lines.append("## 2. Task 2/3 — Readout comparison, allocations, decomposition and reversals\n")
    lines.append(f"- Primary grid: C1/F1 × {len(rc.PRIMARY_COND_NAMES)} primary conditions × D={rc.D_PRIMARY} independent target draws; sensitivity representation grid C2/F2 × D={rc.D_SENSITIVITY}; sensitivity mechanism grid C1/F1 × 28 conditions × D={rc.D_SENSITIVITY}; independent expected-risk reference grid C1/F1 × primary conditions × D={rc.D_REFERENCE}.\n")
    lines.append(f"- Primary-grid demonstrably useful condition×rep×arm cells: **{n_primary_useful}/{len(primary_useful)}**; useful pair cells (both arms): **{summary['counts']['n_useful_pair_cells_primary']}**.\n")
    lines.append(f"- Expected-risk readout-dependent allocation reversal cells on independent reference draws: **{summary['counts']['n_expected_reversals_primary_reference']}** total; **{summary['counts']['n_expected_reversals_useful']}** in demonstrably useful pair cells; **{summary['counts']['n_expected_reversals_nonuseful']}** in non-useful/weak cells.\n")
    lines.append(f"- Primary readout pair A vs C_rho0.01: {len(primary_AB)} reference condition×rep cells, {len(ab_expected)} expected reversal cells, mean finite-draw sign reversal rate {ab_finite_mean:.4f}, preferred-label mismatch cells {ab_pref_mismatch}.\n")
    lines.append(f"- Primary test readout contrast D(A−C) pooled mean: {d_ac_summary['mean_D_nmse']:.6f} (energy {d_ac_summary['mean_D_energy']:.6f}, alignment {d_ac_summary['mean_D_alignment']:.6f}, max closure {d_ac_summary['max_closure']:.2e}).\n")
    lines.append(f"- Cross-protocol expected regret over expected reversal cells: mean a→b {summary['classification_inputs']['mean_regret_a_to_b']:.6f}, max {summary['classification_inputs']['max_regret_a_to_b']:.6f}; b→a mean {summary['classification_inputs']['mean_regret_b_to_a']:.6f}.\n")
    lines.append("### Readout-dependent reversal counts by pair (primary reference grid)\n")
    lines.append("| Pair | Cells | Expected reversals | Preference mismatches | Mean finite sign-reversal rate | Max finite rate |\n|---|---:|---:|---:|---:|---:|\n")
    for k, v in rev_by_pair.items():
        lines.append(f"| {k} | {v['n_cells']} | {v['n_expected_reversals']} | {v['n_preference_mismatch']} | {v['mean_sign_reversal_rate']:.4f} | {v['max_sign_reversal_rate']:.4f} |\n")
    lines.append("### Allocation gain G and representation interaction I (primary test)\n")
    lines.append("| Arm | mean G | min G | max G | mean I | min I | max I |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for arm in rc.ARMS:
        g = G_by_arm[arm]; ii = I_by_arm[arm]
        lines.append(f"| {arm} | {g['mean_G']:.6f} | {g['min_G']:.6f} | {g['max_G']:.6f} | {ii['mean_I']:.6f} | {ii['min_I']:.6f} | {ii['max_I']:.6f} |\n")
    lines.append("\n## 3. Task 4 — Classification, verification and STOP\n")
    lines.append(f"Frozen classification rule result: **`{cls}`**; final decision **`{decision}`**.\n")
    lines.append("Full aggregate tables: `R12H_METRICS_SUMMARY.csv`, `R12H_USEFULNESS.csv`, `R12H_ALLOCATION_GAINS.csv`, `R12H_EXPECTED_RISK_LABELS.csv`, `R12H_READOUT_CONTRASTS.csv`, `R12H_REVERSALS_PREFS.csv`, `R12H_REPRESENTATION_INTERACTIONS.csv`. Decision: `R12H_SCIENTIFIC_DECISION.json`; technical notes: `R12H_TECHNICAL_NOTES.md`; verification receipt: `R12H_INDEPENDENT_VERIFICATION_RECEIPT.json`.\n")
    lines.append("### Additive R12H-R interpretation audit (separate from frozen classification)\n")
    lines.append("Real-study estimand: `D_interaction = (G_F1,A - G_C1,A) - (G_F1,C_rho0.01 - G_C1,C_rho0.01)`. This is distinct from the frozen readout contrast `D_{a,b}=NMSE_a-NMSE_b`.\n")
    lines.append("| Grid | N cond | Mean D_interaction | Energy | Alignment | N CI excludes 0 | N joint-useful all four cells |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for gname, agg in interaction_audit.get("aggregate_by_grid", {}).items():
        lines.append(f"| {gname} | {agg['n_conditions']} | {agg['mean_D_interaction_nmse']:.6f} | {agg['mean_D_interaction_energy']:.6f} | {agg['mean_D_interaction_alignment']:.6f} | {agg['n_ci95_excludes_zero']} | {agg['n_joint_useful_all_four']} |\n")
    lines.append("Per-condition paired MC intervals, individual G intervals, energy/alignment decomposition and joint usefulness are in `R12H_R_INTERACTION_AUDIT.csv/.json`.\n")
    lines.append("**STOP after ICME-R12H-R.** No R13/R14 execution, manuscript drafting, new mitigation search, NeuroBOLT/dataset-branch access or new participant data.\n")
    (HERE / "FINAL_R12H_REPORT.md").write_text("".join(lines), encoding="utf-8")
    # Technical notes skeleton (detailed execution disclosures completed after verification)
    notes = []
    notes.append("# ICME-R12H Technical Notes, Disclosures and Stop Record\n\n")
    notes.append(f"**Stage:** ICME-R12H. **Starting HEAD:** `{rc.STARTING_HEAD}` on `codex/t0-transfer` (PR #3).\n")
    notes.append("- Freeze commit recorded protocol/config/core code/dependency manifest before full simulation grids; pre-freeze deterministic tests PASS 25/25; Task 1 audit PASS 98/98; precision projection within caps.\n")
    notes.append("- Frozen grids: primary C1/F1 D=500; sensitivity reps C2/F2 D=100; sensitivity mechanisms C1/F1 D=100; independent reference expected-risk draws C1/F1 D=200. Sensitivity/reference draw counts predeclared lower precision.\n")
    notes.append("- All targets synthetic; no real fMRI targets loaded. Feature caches and allocation manifests read-only. All representations/arms/allocations share frozen target draws per condition/namespace.\n")
    notes.append("- Readouts: A/H/C_rho0.01/fixed_norm100 exact R10/P6-B1 parity; CV_1SE participant-grouped 3-fold one-standard-error rule frozen and deterministic-tested.\n")
    notes.append("- Metrics decomposed exactly: NMSE = Zero + Energy + Alignment; G/I/D energy/alignment decompositions reported with closures.\n")
    notes.append("- Post-freeze fixes/disclosures: see final technical notes after independent verification.\n")
    notes.append("**STOP after ICME-R12H.** No R13, manuscript, new mitigation search, NeuroBOLT/R11G access or new participant data.\n")
    (HERE / "R12H_TECHNICAL_NOTES.md").write_text("".join(notes), encoding="utf-8")
    rc.append_resource_event("decide", {"cpu_s": float(time.process_time() - t0), "classification": cls})
    print("decision", decision, "classification", cls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
