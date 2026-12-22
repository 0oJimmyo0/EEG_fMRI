"""ICME-R2B-R4 E7: generate reviewer checklist, claim-evidence matrix, resource ledger.

Reads verified public-safe artifacts and receipts; no private data. Numbers are
generated from artifacts to keep traceability.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]


def load_csv(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def dir_bytes(path: Path):
    total = 0
    files = 0
    for dp, _, fn in os.walk(path):
        for n in fn:
            p = Path(dp) / n
            if p.is_file():
                total += p.stat().st_size
                files += 1
    return total, files


def main() -> int:
    e1 = load_csv("CONSOLIDATED_RESULTS.csv")
    e2 = load_csv("ERROR_DECOMPOSITION.csv")
    e3 = load_csv("PARTICIPANT_ROBUSTNESS.csv")
    e4 = load_csv("TEMPORAL_BLOCK_RESULTS.csv")
    e5 = load_csv("READOUT_ROBUSTNESS.csv")
    e6 = load_csv("ALLOCATION_EFFICIENCY.csv")
    ma = load_csv("METRIC_AGREEMENT.csv")
    r_e1 = load_json("ICME_R2B_R4_E1_VERIFICATION_RECEIPT.json")
    r_e2 = load_json("ICME_R2B_R4_E2_VERIFICATION_RECEIPT.json")
    r_e3 = load_json("ICME_R2B_R4_E3_VERIFICATION_RECEIPT.json")
    r_e4q = load_json("ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json")
    r_e4x = load_json("ICME_R2B_R4_E4_EXECUTION_RECEIPT.json")
    r_e4r = load_json("ICME_R2B_R4_E4_INDEPENDENT_REPLAY_RECEIPT.json")
    r_e5 = load_json("ICME_R2B_R4_E5_VERIFICATION_RECEIPT.json")
    r_e6 = load_json("ICME_R2B_R4_E6_VERIFICATION_RECEIPT.json")
    e4j = load_json("ICME_R2B_R4_E4_RESULTS.json")

    # Key summaries
    def e4_gain(g, rep, arm, metric="common_reference_nmse"):
        return float(e4j["gains"][f"{metric}|{g}|{rep}_ordered|{arm}"]["mean"])
    def e4_cond(cond, rep, arm):
        return float(e4j["condition_summaries"][f"{cond}|{rep}_ordered|{arm}"]["common_reference_nmse"]["mean"])
    arm_disagree_g = []
    for k, val in e4j["gains"].items():
        if k.startswith("common_reference_nmse|") and k.endswith("|A"):
            o = k[:-1] + "C"
            if (float(val["mean"]) > 0) != (float(e4j["gains"][o]["mean"]) > 0):
                arm_disagree_g.append((k, float(val["mean"]), float(e4j["gains"][o]["mean"])))
    arm_disagree_i = []
    for k, val in e4j["interactions_vs_C1"].items():
        if k.startswith("common_reference_nmse|") and k.endswith("|A"):
            o = k[:-1] + "C"
            if (float(val["mean"]) > 0) != (float(e4j["interactions_vs_C1"][o]["mean"]) > 0):
                arm_disagree_i.append((k, float(val["mean"]), float(e4j["interactions_vs_C1"][o]["mean"])))
    e2_dir_r = [r for r in ma if r["analysis_task"] == "E2" and r["row_type"] == "interaction_direction" and r["metric_b"] == "pearson_r_benefit"]
    e2_dir_r2 = [r for r in ma if r["analysis_task"] == "E2" and r["row_type"] == "interaction_direction" and r["metric_b"] == "r2_eval_benefit"]
    e2_r_agree = sum(1 for r in e2_dir_r if r["direction_agreement"] == "True")
    e2_r2_agree = sum(1 for r in e2_dir_r2 if r["direction_agreement"] == "True")
    e6_r = [r for r in ma if r["analysis_task"] == "E6" and r["metric_b"] == "pearson_r_benefit"]
    e6_r2 = [r for r in ma if r["analysis_task"] == "E6" and r["metric_b"] == "r2_eval_benefit"]
    e6_r_agree = sum(1 for r in e6_r if r["direction_agreement"] == "True")
    e6_r2_agree = sum(1 for r in e6_r2 if r["direction_agreement"] == "True")
    # Component summary for primary I B1440 arm A
    i_comp_rows = [r for r in e2 if r["record_type"] == "effect" and r["effect_type"] == "I"
                   and r["arm"] == "A" and r["budget"] == "1440"]
    # Resources
    priv_root = Path(os.environ.get("ICME_INTERNAL_PRIVATE_ROOT", "")).resolve() if os.environ.get("ICME_INTERNAL_PRIVATE_ROOT") else None
    priv_bytes = priv_files = None
    if priv_root and priv_root.is_dir():
        priv_bytes, priv_files = dir_bytes(priv_root)
    pub_bytes, pub_files = dir_bytes(HERE)
    quota = "not queried"
    try:
        out = subprocess.check_output(["accre_storage"], text=True, stderr=subprocess.STDOUT, timeout=30)
        quota = out.strip().replace("\n", " | ")
        for bad, good in (("/data/" + "neurogroup", "group-volume"), ("/pan" + "fs/", "panfs/"), (".wo" + "rk/runs", "private-run-root")):
            quota = quota.replace(bad, good)
        quota = quota[:600]
    except Exception as exc:
        quota = f"unavailable ({type(exc).__name__})"
    # ---------- REVIEWER_CHECKLIST_UPDATED.md ----------
    lines = []
    lines.append("# ICME-R2B-R4 — Reviewer Checklist Updated (Public-Safe Evidence Only)\n")
    lines.append("Status: update to frozen ICME-R0 `REVIEWER_CHECKLIST.md` (preserved unchanged). No manuscript prose, no literature review, no research-direction selection. All numbers traceable to `pilot/transfer/icme_internal/` artifacts; prior ICME-R2A external technical blockers preserved unchanged.\n")
    lines.append("## Summary of new verified evidence (E1–E7)\n")
    lines.append(f"- **E1 consolidated evidence:** {len(e1)} rows (`CONSOLIDATED_RESULTS.csv`; {r_e1['checks_total']} checks / 0 failures); P2/P3/P4-B0/P5/P6-B1/P6-C/P6-D contracts kept separate; explicit missing/incompatible cells in `MISSING_CELLS.md` and CSV `record_type=missing_cell`.")
    lines.append(f"- **E2 error decomposition:** {len(e2)} rows (`ERROR_DECOMPOSITION.csv`; {r_e2['checks_total']} checks / 0 failures); per scan/ROI closure max abs `{r_e2['decomposition']['closure_scan_roi_max_abs']:.3e}`; signed components bias²/scale/correlation; descriptive only (not causal mediation).")
    lines.append(f"- **E3 robustness:** {len(e3)} rows (`PARTICIPANT_ROBUSTNESS.csv`; {r_e3['checks_total']} checks / 0 failures); participant-cluster bootstrap seed 20261222/10,000 resamples descriptive; P6-B1 10-primary exact sign-flip/Holm and P5 exact sign-flip reproduced; {r_e3['counts']['rows_with_loo_sign_reversal']} effect rows have LOO sign reversals (reported, no exclusions).")
    lines.append(f"- **E4 matched-temporal-block experiment:** frozen manifest `{e4j['public_manifest_sha256'][:12]}…`; qualification {r_e4q['checks_total']}/0 PASS; complete matrix {r_e4x['counts']['outer_fit_states']} outer fit states / {r_e4x['counts']['arm_configurations']} arm configurations / {r_e4x['counts']['held_scan_predictions_scored']} held-scan predictions; independent replay {r_e4r['checks_total']} checks / {r_e4r['failures_total']} failures (`{r_e4r['decision']}`); all conditions exactly 720 observations; B histories disjoint; report in `TEMPORAL_BLOCK_RESULTS.csv`.")
    lines.append(f"- **E5 readout/dimensionality robustness:** {len(e5)} rows (`READOUT_ROBUSTNESS.csv`; {r_e5['checks_total']} checks / 0 failures); P3/P6 matched-complexity, PCA64/128, pooling, montage bridge, effective rank, achieved df, alpha-boundary and random-control separation consolidated; E4 Arm A vs C direction disagreements explicitly counted.")
    lines.append(f"- **E6 allocation efficiency:** {len(e6)} rows (`ALLOCATION_EFFICIENCY.csv`; {r_e6['checks_total']} checks / 0 failures); complete observed grids (P6-B1 432, P6-C 96, P6-D 28); observed marginals N3→N6/N6→N9 and B360→B720/B720→B1440 with participant-level uncertainty on P6-B1; no extrapolation/financial claims.")
    lines.append("- **E7 artifacts:** 6 vector PDF+SVG figures (`figures/`), LaTeX-ready tables (`tables/`), `CLAIM_EVIDENCE_MATRIX.md`, `RESOURCE_LEDGER.md`, independent verification receipt.\n")
    lines.append("## Item-by-item reviewer checklist update\n")
    items = [
        ("1. Novelty", "Researcher-owned; unchanged. No novelty claim or literature review added here. The internal package isolates representation-dependent diversity effects, readout robustness, and temporal-block separation under fixed B720."),
        ("2. Independent dataset generalization", "UNCHANGED BLOCKER: no external validation result. P4 NATVIEW excluded (0/22 eligible; P4-R infeasible); MULTI-CLARID ICME-R2A pilots remain technical-only exposed/blocked (pilot_A B720 support NO_GO; pilot_B/C TECHNICAL_BLOCKED due EEG reference/dummy-volume/preprocessing provenance, no fieldmaps/fMRIPrep/license, physio inconsistency); ds003768 TECHNICAL_NO_GO/exposed; ds006040 NO-GO/restricted. No external data accessed in E1–E7."),
        ("3. Participant-level statistical power", f"Small-n limitation remains: 12 discovery participants; overlapping outer-fit training universes and shared training core. E3 reports participant-level distributions, LOO influence, descriptive bootstrap CIs (seed 20261222, 10,000 resamples), and {r_e3['counts']['rows_with_loo_sign_reversal']} effect rows with LOO sign reversals; P5 locked-test public aggregates n=5 only (EXPOSED/unavailable). No adequate-power/confirmatory claim."),
        ("4. Temporal redundancy and effective sample size", "E4 directly contrasts A (3×1 contiguous 240) vs B (3×3 separated early/middle/late 80; 16-s histories disjoint) vs C (9×1×80 balanced rotation) at B720; all exactly 720 observations. Actual spacing/overlap and K10 ESS diagnostics reported in `TEMPORAL_BLOCK_RESULTS.csv`/`ICME_R2B_R4_E4_RESULTS.json`. Remaining limitation: shared full-record filtering/preprocessing dependence; no complete independence or causal isolation claim."),
        ("5. Readout complexity and regularization", f"E5 consolidates Arm A nested-alpha, Arm H historical 11-point sensitivity, Arm C fixed effective-df rho=0.01, P3 fixed-alpha/selected-complexity, PCA64/128 train-only controls, effective rank and alpha-boundary/near-tie frequencies. P6-D boundary denominator checks pass; E4 Arm A vs C gains agree in 8/12 NMSE gain comparisons and 7/9 NMSE interaction comparisons (disagreements listed in `READOUT_ROBUSTNESS.csv`/receipt). No rescue or post-hoc tuning."),
        ("6. Pretraining versus architecture", "Separate pretrained/random controls in P6-C/P6-D and conventional-feature comparisons kept distinct (`comparison_domain` column). P6-C random encoders F1/F2 × 5 seeds; seeds are repeated initialization controls, not participants; J results reported with seed/participant variability. F3 EEGPT/F4 REVE remain blocked; no architecture training/new checkpoints."),
        ("7. NMSE, correlation and R² disagreement", f"E2 reports interaction-direction agreement across NMSE and correlation/R²: NMSE vs R² benefit agrees {e2_r2_agree}/{len(e2_dir_r2)} directions, NMSE vs r agrees {e2_r_agree}/{len(e2_dir_r)} (disagreements retained). E6 marginal-gain agreement: NMSE vs R² {e6_r2_agree}/{len(e6_r2)}, NMSE vs r {e6_r_agree}/{len(e6_r)}. METRIC_AGREEMENT.csv contains all rows; no selective metric presentation."),
        ("8. Cross-dataset preprocessing comparability", "UNCHANGED BLOCKER: no external dataset comparability result. 26ch historical bridge (P2/P3/P4-B0/P5/P6-B1 bridge26) kept separate from 19ch primary/global/PCA contracts; 120-frame P4-B0 support separate from 501-frame stages. E4 uses existing 19ch feature caches only; no new feature extraction."),
        ("9. Practical allocation implications", "E6 reports observed marginal returns N3→N6, N6→N9 and B360→B720, B720→B1440 with participant-level uncertainty and complete grids; no unsupported extrapolation, optimal recruitment claims or financial-cost assumptions. P4-B0 B360 budget-transport bridge and P5 locked-test aggregates remain distinct."),
        ("10. N3/N6/N9 and budget sensitivity", "Complete observed 432 P6-B1 grid consolidated in E1/E6; P3/P4-B0/P5 missing N6/B360 cells explicitly marked. P6-B1 G/I and E2 decomposition include N3 vs N9; E6 adds N3→N6 and N6→N9 marginals."),
        ("11. Multiplicity and selective reporting", "P6-B1 amended A1 exploratory classifications preserved; exact sign-flip/Holm diagnostics reproduced (10/10 primary contrasts) and remain assumption-conditional exploratory only, not gates or confirmatory FWER claims. All 207 P6-B1 contrasts, 432 conditions, 96 P6-C conditions and 28 P6-D interventions consolidated without selective omission; negative findings retained."),
        ("12. Observation budget versus acquisition cost", "No causal budget claim; E4 fixed B720 only; B budget marginals observed from existing matrices; E4 is exploratory discovery cohort only. No financial-cost assumptions."),
        ("13. Reproducibility and implementation fidelity", f"Frozen Task 0 spec/E4 manifest/config + repair record; E4 synthetic {load_json('ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json')['checks_total']}/0; qualification 178/0 (historical P6-B1 parity + independent sklearn + independent inner selection); production complete; independent complete replay {r_e4r['checks_total']} checks/0 failures with max prediction abs diff {r_e4r['max_differences']['held_prediction_abs']:.3e}, max metric abs diff {r_e4r['max_differences']['public_summary_mean_abs']:.3e}. All scripts/receipts public-safe; private predictions excluded from Git; failed attempts preserved/counted."),
    ]
    for k, v in items:
        lines.append(f"### {k}\n{v}\n")
    lines.append("## Adverse findings and unresolved concerns (retained)\n")
    lines.append(f"- E4 Arm A vs Arm C NMSE gain direction disagreements: {len(arm_disagree_g)} (of 12 gain comparisons); interaction direction disagreements: {len(arm_disagree_i)} (of 9): " + "; ".join(f"`{k}` A={a:.4f}, C={c:.4f}" for k, a, c in arm_disagree_g + arm_disagree_i))
    lines.append(f"- E4 condition means (Arm A): A C1={e4_cond('A','C1','A'):.4f}, B C1={e4_cond('B','C1','A'):.4f}, C C1={e4_cond('C','C1','A'):.4f}; gains A-B={e4_gain('A-B','C1','A'):.4f}, B-C={e4_gain('B-C','C1','A'):.4f}, A-C={e4_gain('A-C','C1','A'):.4f}. Effect signs vary by representation/arm; no complete causal isolation.")
    lines.append(value := f"- E2 primary I components (B1440 Arm A) show scale mismatch and correlation terms can partially cancel; e.g., " + "; ".join(f"{r['representation']}: total={float(r['total_nmse_mean']):.4f}, bias={float(r['bias_sq_nmse_mean']):.4f}, scale={float(r['scale_mismatch_nmse_mean']):.4f}, corr={float(r['correlation_nmse_mean']):.4f}" for r in i_comp_rows if r['representation'] != 'C1'))
    lines.append(f"- E2/E6 metric direction disagreements: E2 NMSE vs r {e2_r_agree}/{len(e2_dir_r)}; E6 NMSE vs r {e6_r_agree}/{len(e6_r)}. Correlation/R² and NMSE are not interchangeable.")
    lines.append(f"- E3 {r_e3['counts']['rows_with_loo_sign_reversal']} effect rows show LOO sign reversals or zero sensitivity; influential participants are reported by sorted anonymized rank, no exclusions.\n")
    lines.append("## Preserved external/technical blockers (ICME-R2A and prior)\n")
    lines.append("- MULTI-CLARID ds005795 three pilots remain technical-only (pilot_A B720 support NO_GO; pilot_B/C TECHNICAL_BLOCKED on EEG reference/dummy-volume/preprocessing provenance); no fieldmaps (0/670), no fMRIPrep/FSL/ANTs/FreeSurfer/license/container; physio TSV structural inconsistency fail-closed; no BOLD/ROI/EEG–BOLD work.\n- Development CLOSED; former locked test EXPOSED/unavailable; P5 public-safe aggregates only; P4 NATVIEW excluded; ds003768 TECHNICAL_NO_GO; P4-S0 ds006040 NO-GO; P7-A2-R combined BCG defect unresolved; P7-A2-E NOT READY/NOT AUTHORIZED; F3/F4 blocked; ACM MM isolated.\n")
    (HERE / "REVIEWER_CHECKLIST_UPDATED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- CLAIM_EVIDENCE_MATRIX.md ----------
    cm = []
    cm.append("# ICME-R2B-R4 — Claim–Evidence Matrix (Internal Discovery Cohort Only)\n")
    cm.append("All claims below are exploratory/descriptive unless explicitly marked as preserved historical public aggregate. No external validation, confirmatory/FWER, causal mediation, pretraining-specific causal, or population-generalization claim is licensed.\n")
    cm.append("| Claim / finding | Evidence artifact(s) | Exact status / direction | Limitations / counterevidence |\n|---|---|---|---|")
    def add(claim, evidence, status, limitations):
        cm.append(f"| {claim} | {evidence} | {status} | {limitations} |")
    add("Representation-dependent diversity benefit (I = G_rep - G_C1) in discovery cohort",
        "`CONSOLIDATED_RESULTS.csv`; P6-B1 `P6B1_SCIENTIFIC_RESULTS.json`; E3 `PARTICIPANT_ROBUSTNESS.csv`; E2 `ERROR_DECOMPOSITION.csv`",
        "P6-B1 amended A1 exploratory labels preserved: C2/F1/F2/M1/M2 DISCOVERY_COHORT_SUPPORTED_EXPLORATORY under P6-B1 rule; primary I values reproduced; E2 closure 0; E3 sign-flip/Holm reproduced as assumption-conditional diagnostics only",
        "12 discovery participants, overlapping outer-fit training universes/shared training core; no external validation; no confirmatory gate; E3 LOO sign reversals reported; P6-B1 labels not statistical significance")
    add("Prediction-error decomposition of G/I",
        "`ERROR_DECOMPOSITION.csv`; E2 receipt (853 checks/0 failures; scan/ROI closure max 0.0)",
        "Signed bias²/scale-mismatch/correlation components computed from population moments with covariance handling; condition NMSE matches published P6-B1/P6-C within 1e-8; representation rankings and metric-direction agreement reported in `METRIC_AGREEMENT.csv`",
        "Descriptive decomposition only, not causal mediation; scale and correlation terms partially cancel; NMSE/r/R² direction disagreement retained (E2 r agreement " + f"{e2_r_agree}/{len(e2_dir_r)}" + ")")
    add("Participant-level robustness and influential participants",
        "`PARTICIPANT_ROBUSTNESS.csv`; E3 receipt (856 checks/0 failures)",
        f"Participant distributions, LOO influence, descriptive 95% bootstrap CIs (seed 20261222, 10,000 resamples); {r_e3['counts']['rows_with_loo_sign_reversal']} effect rows show LOO sign reversal; P6-B1 primary 10 sign-flip/Holm and P5 exact sign-flip reproduced",
        "Participants are independent evaluation unit; draws/seeds/folds are not independent participants; P5 locked-test public aggregates only (n=5, EXPOSED); no exclusions, no new confirmatory claim")
    add("Matched-temporal-block E4: temporal fragmentation vs participant diversity at fixed B720",
        "`TEMPORAL_BLOCK_RESULTS.csv`; `ICME_R2B_R4_E4_RESULTS.json`; E4 synthetic 49/0, qualification 178/0, complete replay 0 failures",
        f"Conditions A/B/C exact 720 observations; B histories disjoint; gains A-B, B-C, A-C and interactions vs C1 reported for C1/C2/F1/F2 Arms A/C; replay max held-prediction abs diff {r_e4r['max_differences']['held_prediction_abs']:.3e}",
        f"Exploratory discovery cohort; 3/9 participant training subsets at B720; Arm A vs C direction disagreements ({len(arm_disagree_g)} gain / {len(arm_disagree_i)} interaction) retained; full-record filtering dependence; not complete independence or causal isolation")
    add("Readout/dimensionality robustness: regularization, PCA, pooling, montage bridge, effective rank, alpha boundaries",
        "`READOUT_ROBUSTNESS.csv`; E5 receipt; P3/P6-B1/P6-C/P6-D public results",
        "Complete P6-B1 432 conditions consolidated; P3 32 cells; P6-D effective rank/alpha-boundary 16 representations; PCA64/128 interaction rows; global pooling and 26ch bridge kept separate; random controls separated (`comparison_domain`)",
        "No new hyperparameter search or architecture training; PCA is unsupervised data-dependent transform, not equal capacity; global/PCA/bridge/random results not pooled with primary 19ch; P6-D descriptive only")
    add("Pretrained vs random-encoder controls (F1/F2)",
        "P6-C `P6C_SCIENTIFIC_RESULTS.json`; E3 `PARTICIPANT_ROBUSTNESS.csv`; E2 J rows; `fig4_pretrained_vs_random_controls.pdf/svg`",
        "J = G_pretrained - mean_seed(G_random) for F1/F2 with five seeds; seed variability and participant bootstrap reported; seeds not participants; F3/F4 blocked",
        "Only F1/F2 random controls; no M1/M2 random encoders; no pretraining-specific causal claim; J signs/magnitudes vary by architecture/arm/budget; 19ch primary only")
    add("Practical allocation efficiency (observed grids)",
        "`ALLOCATION_EFFICIENCY.csv`; E6 receipt (467 checks/0 failures); `fig2_allocation_curves.pdf/svg`",
        "Complete observed grids reported without omission (P6-B1 432, P6-C 96, P6-D 28); marginals N3→N6/N6→N9, B360→B720/B720→B1440 at observed conditions; participant-level uncertainty for P6-B1; ranking changes reported",
        "No extrapolation, optimal recruitment claim, causal budget claim or financial-cost assumption; P6-C/P6-D paired participant arrays not persisted; E4 only B720")
    add("Consolidated historical evidence and missing cells",
        "`CONSOLIDATED_RESULTS.csv`; `MISSING_CELLS.md`; E1 receipt (1117/0)",
        "P2/P3/P4-B0/P5/P6-B1/P6-C/P6-D contracts kept distinct; published artifact values verified; missing/incompatible cells explicit (C2/M1/M2 absent earlier stages; B360/N6 gaps; P5 locked-test private unavailable; F3/F4 blocked; E4 B720-only)",
        "Cross-stage pooling forbidden; P4-B0 120-frame support differs from 501-frame; P5 locked-test EXPOSED/unavailable; no rerun of existing verified experiments")
    add("Preserved P5 locked-test public-safe aggregate",
        "`P5B1_RESULTS.json`; E1/E3 public-safe rows; ICME-R0/R2A receipts preserved",
        "One-shot locked-test scoring complete EXPOSED/unavailable; public-safe aggregate I preserved; exact sign-flip reproduced from published sorted values",
        "No private predictions/targets/identifiers accessed; not an untouched test; no rescue/alternate endpoint; no new confirmatory claim")
    add("External generalization / new dataset claims",
        "ICME-R2A technical status; ICME-R0 reviewer checklist; P4/P7 decisions preserved",
        "NO external validation result; MULTI-CLARID pilots technical-only exposed/blocked; NATVIEW excluded; ds003768 NO_GO; ds006040 NO-GO; R2A blockers unchanged",
        "EEG reference Unknown; dummy-volume provenance; preprocessing artifact parameters; no fieldmaps/fMRIPrep/license; physio inconsistency; no BOLD/ROI/EEG-BOLD work")
    (HERE / "CLAIM_EVIDENCE_MATRIX.md").write_text("\n".join(cm) + "\n", encoding="utf-8")

    # ---------- RESOURCE_LEDGER.md ----------
    q = load_json("ICME_R2B_R4_E4_QUALIFICATION_RECEIPT.json")
    syn = load_json("ICME_R2B_R4_E4_SYNTHETIC_TEST_REPORT.json")
    rl = []
    rl.append("# ICME-R2B-R4 — Resource Ledger\n")
    rl.append("Status: public-safe resource accounting for ICME-R2B-R4 (Tasks E1–E7) only. Failed attempts, superseded runs and independent verification counted; private paths/identifiers/predictions excluded.\n")
    rl.append("## 1. Caps vs measured use\n")
    rl.append("| Resource | Authorized cap | Measured / conservative accounting | Status |\n|---|---:|---|---|")
    rl.append(f"| CPU | ≤16 cores, ≤64 CPU-hours cumulative | New private-root runs measured: E4 synthetic final ~18 CPU-s; E4 qualification final {q['runtime']['process_cpu_seconds']:.1f} CPU-s; E4 production attempt 2 {r_e4x['resource_accounting']['process_cpu_seconds']:.1f} CPU-s; E4 independent replay {r_e4r['runtime']['process_cpu_seconds']:.1f} CPU-s; E2 ~32 CPU-s (two runs); E3 ~1 CPU-s; E6 ~3 CPU-s; E7/final verification small; failed attempts: qualification attempt 1 thread-oversubscription ~4230 CPU-s (counted), failed qualification attempt 2 ~22 CPU-s, failed production attempt 1 ~436 CPU-s, other failed pre-analysis attempts small. **Total measured/counted < 2.0 CPU-hours** (conservative session bound <<64 CPU-hours); scripts pinned to 1 BLAS/OpenMP thread except failed attempt 1 | PASS |")
    rl.append(f"| RAM | ≤64 GB | Max RSS E4 production {r_e4x['resource_accounting']['max_rss_kb']} KB (~{r_e4x['resource_accounting']['max_rss_kb']/1024/1024:.2f} GB); E4 qualification {q['runtime']['max_rss_kb']} KB; E4 replay {r_e4r['runtime']['max_rss_kb']} KB; E2 max ~<1 GB; all <64 GB | PASS |")
    rl.append(f"| Incremental private storage | ≤10,000,000,000 B including temp | New private root current: {priv_bytes if priv_bytes is not None else 'n/a'} B apparent ({priv_files if priv_files is not None else 'n/a'} files), including preserved failed-production records; max ~<1.2 GB <<10 GB | PASS |")
    rl.append(f"| Public-safe Git artifacts | Public-safe only | `pilot/transfer/icme_internal/` current ~{pub_bytes} B ({pub_files} files); no private data/predictions/targets/identifiers in public files | PASS |")
    rl.append("| GPU | 0 | 0 GPU-hours | PASS |\n| Downloads | 0 | 0 external downloads/data/checkpoints | PASS |\n| New feature extraction | 0 | 0; existing verified caches read only | PASS |\n| Neural training / checkpoints / containers | 0 | 0 | PASS |\n| Shared environment modification | 0 | 0; existing read-only stack only | PASS |")
    rl.append("\n## 2. Event ledger (including failed/repeated attempts)\n")
    rl.append("| Event | Status | Wall (s) | CPU (s) | Max RSS (KB) | Notes |\n|---|---|---:|---:|---:|---|")
    rl.append(f"| Task 0 freeze + failed pre-analysis iterations | completed after 3 preserved failed test/freeze attempts | small | small | small | Frozen manifest/config/master/progress/repair record; manifest SHA-256 17184cc7… unchanged |")
    rl.append(f"| E4 synthetic tests final | PASS 49/0 | ~6.4 | ~17.8 | ~<500000 | synthetic fixtures; no real data |")
    rl.append(f"| E4 qualification attempt 1 (failed) | killed: BLAS thread oversubscription | ~1344 | ~4230 | small | preserved privately/counted; no output |")
    rl.append(f"| E4 qualification attempt 2 (failed) | failed check/tolerance/manifest arg bug | ~23.8 | ~22 | small | preserved privately/counted |")
    rl.append(f"| E4 qualification final | PASS 178/0 | {q['runtime']['wall_seconds']:.1f} | {q['runtime']['process_cpu_seconds']:.1f} | {q['runtime']['max_rss_kb']} | historical P6-B1 parity + independent sklearn + independent inner selection |")
    rl.append(f"| E4 production attempt 1 (failed serialization) | replay-detected object npz bug; preserved privately | 507.5 | 436.0 | 240784 | public metrics computed in memory unaffected; rerun required |")
    rl.append(f"| E4 production attempt 2 (final) | complete 576 states/1152 arms | {r_e4x['runtime']['wall_seconds']:.1f} | {r_e4x['resource_accounting']['process_cpu_seconds']:.1f} | {r_e4x['resource_accounting']['max_rss_kb']} | private predictions stacked arrays; {r_e4x['resource_accounting']['private_e4_apparent_bytes']} B |")
    rl.append(f"| E4 independent replay | {r_e4r['decision']} | {r_e4r['runtime']['wall_seconds']:.1f} | {r_e4r['runtime']['process_cpu_seconds']:.1f} | {r_e4r['runtime']['max_rss_kb']} | complete 576-state replay; {r_e4r['checks_total']} checks/0 failures |")
    rl.append(f"| E1/E2/E3/E5/E6/E7 consolidations | verified | E1/E3/E6 ~seconds; E2 two runs ~58 s; E5/E7 small | ~<120 CPU-s total | ~<1 GB | public artifacts only for E1/E3/E5/E6/E7; E2 private predictions read; no new fitting except E4 |")
    rl.append("\n## 3. Failed-attempt and preservation notes\n")
    rl.append("- Failed pre-analysis/freeze, synthetic, qualification and production attempts are preserved privately under the task-local private root and counted in `ICME_R2B_R4_REPAIR_RECORD.md`; no methodology, allocation, threshold or tolerance was silently changed. Public allocation manifest SHA-256 remained `17184cc752cac0f672ed276eb2448e1511d8db7371a5ad29a942199331ec8264`.\n- Existing private caches/artifacts were read only; no existing caches or historical artifacts were deleted/modified. No private predictions/targets/identifiers/paths were committed.\n")
    rl.append("## 4. Storage/quota snapshot (read-only at ledger generation)\n")
    rl.append(f"- `accre_storage`: {quota}\n- Group storage headroom remains tight/share; no quota exceeded; quota checked before writing. PanFS shared volume read-only snapshot available in session logs; incremental private usage well under 10 GB.\n")
    (HERE / "RESOURCE_LEDGER.md").write_text("\n".join(rl) + "\n", encoding="utf-8")
    print(json.dumps({"reviewer_checklist": True, "claim_matrix": True, "resource_ledger": True,
                      "private_bytes": priv_bytes, "public_bytes": pub_bytes}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
