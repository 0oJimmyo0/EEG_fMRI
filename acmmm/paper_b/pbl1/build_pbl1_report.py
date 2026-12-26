#!/usr/bin/env python3
"""Build PB-L1 consolidated public report from public results and receipts."""
from __future__ import annotations
import json, os, time

ROOT = "/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion/acmmm/paper_b"
RES = os.path.join(ROOT, "PB_L1_RESULTS.json")
VER = os.path.join(ROOT, "pbl1c", "CMJ_PBL1C_INDEPENDENT_VERIFICATION_RECEIPT.json")
OUT = os.path.join(ROOT, "PB_L1_CONSOLIDATED_FINAL_REPORT.md")


def fnum(x, nd=6, sign=False):
    if x is None:
        return "NA"
    if isinstance(x, int):
        return str(x)
    if not isinstance(x, (int, float)):
        return str(x)
    fmt = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return fmt.format(x)


def get_ci_pair(block, metric="macro_f1_19"):
    st = block.get(metric, {})
    pr = st.get("paired_vs_always_plus") or {}
    return (st.get("mean"), pr.get("mean_difference"), pr.get("ci95_low"),
            pr.get("ci95_high"), pr.get("positive_count"), pr.get("n_pairs"))


def main():
    res = json.load(open(RES, encoding="utf-8"))
    ver = json.load(open(VER, encoding="utf-8")) if os.path.isfile(VER) else None
    L = []
    L.append("# ACM MM 2027 Paper B — PB-L1 Evidence Lifetime Feasibility Consolidated Final Report")
    L.append("")
    L.append("**Status:** PB-L1A/L1B/L1C executor implementation and verification report (descriptive only; no research decision, recommendation, literature review or PB-L2 execution).")
    L.append("")
    L.append("**Repository/branch/base:** `https://github.com/0oJimmyo0/EEG_fMRI`, branch `codex/acmmm-robust-fusion`, base HEAD `d286488207781ac8354f17acdaf7fadfcdccd27e`.")
    L.append("")
    L.append(f"**Frozen protocol:** `acmmm/paper_b/pbl1/CMJ_PBL1_PROTOCOL_FROZEN.json` SHA-256 `{res['protocol_sha256']}` (`FROZEN_BEFORE_SCORING`, committed/pushed before scoring).")
    L.append("")
    L.append("**Scope:** WEAR development participants `sbj_1..17` only; all four original rotations, 12 frozen PB-N3C GRU checkpoints (seeds 2027/2028/2029), PB-N3D optimized periodic schedules K={10 primary, 5 secondary}. No new backbone training, no test/`sbj_0` access, no external datasets/downloads, no acquisition-policy tuning, no PB-L2.")
    L.append("")
    L.append("**Interpretation limits:** L1A measures the total observation intervention including historical mask/age semantics; it does **not** isolate visual content. The diagnostic dual-branch replay is not an efficient final architecture. Development-only shared-training dependence across rotations and seeds is acknowledged; all results are descriptive with no confirmatory significance claim. Provenance flags preserved: I3D internal receptive field, optical-flow support and upstream normalization fit remain `UNVERIFIED`; nominal window-end availability used; no physical sensing/energy-saving/strict end-to-end causality/publication-success claim.")
    L.append("")
    # L1A
    L.append("## L1A — Matched counterfactual replay")
    L.append("")
    L.append("Delta(s,t) = CE_nats(y_t, P-_t) - CE_nats(y_t, P+_t); positive means retaining the scheduled observation helps, negative means it harms. P+ reproduces the historical optimized periodic trajectory (verified max absolute parity 0.0 in production and independent checks; tolerance float32 atol=1e-6 rtol=1e-5).")
    L.append("")
    for K in ("10", "5"):
        A = res["L1A"][K]
        L.append(f"### L1A K={K} (primary={str(K=='10')})")
        L.append(f"- Counts: {A['counts']}")
        for sec in ("all_rows", "acquisition_rows", "subsequent_rows", "transition_episodes", "nontransition_episodes"):
            g = A[sec]
            pa = g["participant_averaged"]
            pr = g["pooled_rows_raw"]
            L.append(f"- **{sec}**: participant-averaged mean Delta `{fnum(pa.get('mean_delta'))}`, harmful frequency `{fnum(pa.get('harmful_freq'))}`, harmful magnitude `{fnum(pa.get('harmful_magnitude'))}`, helpful frequency `{fnum(pa.get('helpful_freq'))}`; pooled raw mean `{fnum(pr.get('mean_delta'))}`, harmful freq `{fnum(pr.get('harmful_freq'))}`, harmful magnitude `{fnum(pr.get('harmful_magnitude'))}`, n=`{pr.get('n')}`.")
        L.append("")
        L.append("| Elapsed age d | n rows (pooled) | Participant mean Delta | Harmful freq | Harmful magnitude |")
        L.append("|---:|---:|---:|---:|---:|")
        for d in range(int(K)):
            b = A["by_elapsed_age"][str(d)]
            pa = b["participant_averaged"]; pr = b["pooled_rows_raw"]
            L.append(f"| {d} | {pr.get('n')} | {fnum(pa.get('mean_delta'))} | {fnum(pa.get('harmful_freq'))} | {fnum(pa.get('harmful_magnitude'))} |")
        L.append("")
        sc = A["sign_changes"]
        L.append(f"- Sign changes: adjacent-row count `{sc['sign_change_count']}/{sc['total_adjacent_pairs']}` rate `{fnum(sc['sign_change_rate_pooled'])}`; episodes with >=1 change `{sc['episodes_with_sign_change']}/{sc['n_episodes']}` fraction `{fnum(sc['episode_sign_change_fraction_pooled'])}`; acquisition-vs-subsequent change rate `{fnum(sc['acquisition_vs_subsequent_change_rate_pooled'])}`.")
        L.append("")
        L.append("Participant-level distribution quantiles (across 17 participants) for all-rows mean Delta/harmful frequency/harmful magnitude:")
        for fld in ("mean_delta", "harmful_freq", "harmful_magnitude"):
            q = A["all_rows"]["participant_distribution"][fld]
            L.append(f"- `{fld}`: mean `{fnum(q.get('mean'))}`, median `{fnum(q.get('median'))}`, min `{fnum(q.get('min'))}`, max `{fnum(q.get('max'))}`, q05 `{fnum(q.get('q05'))}`, q95 `{fnum(q.get('q95'))}`.")
        L.append("")
        L.append("P- age channel and source-block transition descriptive strata are included in `PB_L1_RESULTS.json`.")
        L.append("")
    # L1B
    L.append("## L1B — Predictability and practical retention")
    L.append("")
    L.append("Fit only on original policy-fit groups; evaluate on disjoint original evaluation groups. Participant metrics average all backbone seeds (2027–2029) and stochastic fits/seeds within participant first; paired differences and descriptive 95% participant-bootstrap intervals use 10,000 draws with shared PCG64 SeedSequence([42]) indices. Primary contrast: `C_ridge - always_plus` at K=10 on participant-mean 19-class Macro-F1.")
    L.append("")
    arms_primary = ["always_plus", "always_minus_after_acquisition", "fixed_expiration", "lower_entropy",
                    "A_ridge", "B_ridge", "C_ridge", "A_mlp", "B_mlp", "C_mlp",
                    "C_ridge_shuffled", "pointwise_ce_oracle"]
    for K in ("10", "5"):
        B = res["L1B"][K]
        L.append(f"### L1B K={K} comparison table")
        L.append("")
        L.append("| Arm | Macro-F1 | Δ vs always P+ | 95% CI | positive / pairs | CE | Accuracy | Transition F1 | Harmful AUROC (all) | Realized CE gain | Oracle recovery | Switch rate | Controller latency ms/row | Controller FLOPs/row | Total diagnostic FLOPs/row | Controller param bytes | Peak CUDA delta bytes |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in arms_primary:
            if arm not in B["arm_summary"]:
                continue
            S = B["arm_summary"][arm]
            def gv(m):
                st = S.get(m)
                if st is None:
                    return None
                return st.get("mean")
            def gp(m):
                st = S.get(m)
                if st is None:
                    return (None, None, None, None)
                pr = st.get("paired_vs_always_plus") or {}
                return (pr.get("mean_difference"), pr.get("ci95_low"), pr.get("ci95_high"),
                        pr.get("positive_count"))
            mf = gv("macro_f1_19"); dd, lo, hi, pc = gp("macro_f1_19")
            npair = ((S.get("macro_f1_19") or {}).get("paired_vs_always_plus") or {}).get("n_pairs")
            L.append("| " + " | ".join([
                f"`{arm}`", fnum(mf), fnum(dd, 6, True),
                (f"[{fnum(lo, 6, False)}, {fnum(hi, 6, False)}]" if lo is not None else "NA"),
                f"{pc}/{npair}",
                fnum(gv("ce")), fnum(gv("accuracy")), fnum(gv("transition_f1")),
                fnum(gv("harmful_auroc_all")), fnum(gv("realized_ce_gain")),
                fnum(gv("oracle_recovery")), fnum(gv("switch_rate_per_subsequent_row")),
                fnum(gv("controller_latency_ms_per_row")), fnum(gv("controller_total_flops_per_row"), 1),
                fnum(gv("total_diagnostic_flops_per_row"), 1),
                fnum(gv("controller_parameter_bytes"), 0), fnum(gv("peak_cuda_delta_bytes"), 0),
            ]) + " |")
        L.append("")
        pc_block = B["primary_contrast"]
        L.append(f"- **Primary contrast entry**: `{pc_block['contrast']}` on `{pc_block['metric']}` -> {json.dumps(pc_block['result'], sort_keys=True)}")
        L.append("- All-arm CE/accuracy/transition/AUROC/CE-gain/oracle-recovery/switch/latency/FLOPs/memory paired summaries, anonymous sorted paired deltas, rotation-level aggregates and both K tables are in `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv` and `acmmm/paper_b/PB_L1_RESULTS.json`.")
        L.append("")
    # L1C verification
    L.append("## L1C — Independent verification")
    L.append("")
    if ver:
        L.append(f"- **Status:** `{ver.get('status')}`; checks passed **{ver.get('checks_passed')}/{ver.get('checks_total')}**; failure count **{ver.get('failure_count')}**; no production policy/replay/metrics imports in checker.")
        L.append(f"- Coverage: {ver.get('coverage')}")
        L.append(f"- Tolerances: {ver.get('tolerances')}")
        L.append(f"- Max errors: `{json.dumps(ver.get('max_errors'), sort_keys=True)}`")
        if ver.get("failures"):
            L.append(f"- Failures: `{ver.get('failures')}`")
    else:
        L.append("- Verification receipt not yet generated.")
    L.append("")
    # Failure record and key descriptive notes
    fail_rec_path = os.path.join(ROOT, "pbl1c", "CMJ_PBL1C_CHECKER_FAILURE_RECORD.json")
    if os.path.isfile(fail_rec_path):
        fr = json.load(open(fail_rec_path, encoding="utf-8"))
        L.append("### Checker failure history (preserved; final checker VERIFIED)")
        L.append(f"- First checker attempt: `{fr.get('status')}`, checks passed {fr.get('checks_passed')}/{fr.get('checks_total')}, failure_count {fr.get('failure_count')}.")
        L.append(f"- Root cause: {fr.get('root_cause')}")
        L.append(f"- Resolution: {fr.get('resolution')} No tolerance relaxation; failure record `acmmm/paper_b/pbl1c/CMJ_PBL1C_CHECKER_FAILURE_RECORD.json`.")
        L.append("")
    L.append("### Key descriptive findings and negative findings")
    c10 = res["L1B"]["10"]["arm_summary"]
    prim = c10["C_ridge"]["macro_f1_19"]
    pr = prim.get("paired_vs_always_plus") or {}
    L.append(f"- **Primary K10 contrast is negative:** C ridge minus always P+ Macro-F1 = `{fnum(pr.get('mean_difference'), 6, True)}` (95% participant-bootstrap CI `[{fnum(pr.get('ci95_low'), 6)}, {fnum(pr.get('ci95_high'), 6)}]`; positive participants `{pr.get('positive_count')}/17`). C ridge CE is lower than always P+ (realized CE gain `{fnum((c10['C_ridge'].get('realized_ce_gain') or {}).get('mean'))}`; oracle recovery `{fnum((c10['C_ridge'].get('oracle_recovery') or {}).get('mean'))}`) but Macro-F1 does not improve.")
    L.append(f"- **Harmful-observation AUROC below 0.5 for learned predictors** (e.g., K10 C ridge `{fnum((c10['C_ridge'].get('harmful_auroc_all') or {}).get('mean'))}`, C MLP `{fnum((c10['C_mlp'].get('harmful_auroc_all') or {}).get('mean'))}`; score=-predicted Delta): predictors do not separate harmful rows above chance in this diagnostic.")
    L.append("- Always P- after acquisition and lower-entropy branch reduce Macro-F1 and worsen CE; fixed expiration selected tau=K (always P+) on policy-fit for every rotation/seed/K and therefore coincides with the periodic baseline; label-informed pointwise CE oracle improves all metrics (diagnostic only, not deployable).")
    L.append("- L1A shows positive mean Delta but a substantial harmful-frequency minority (about one third of rows) across both K settings, with larger harmful magnitude on acquisition rows; sign changes and transition/nontransition strata are tabulated in `PB_L1_RESULTS.json`.")
    L.append("")
    # Receipts/resources/deliverables
    L.append("## Governance, resources, and deliverables")
    L.append("")
    L.append("- Private evidence root: `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/pbl1/` (not committed).")
    L.append("- Public deliverables: `acmmm/paper_b/PB_L1_RESULTS.json`; `acmmm/paper_b/CMJ_PBL1_COMPARISON_TABLE.csv`; `acmmm/paper_b/pbl1/CMJ_PBL1_PROTOCOL_FROZEN.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_CHECKLIST.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_EXECUTION_STATE.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_JOB_MANIFEST.json`; `acmmm/paper_b/pbl1/CMJ_PBL1_RESOURCE_LEDGER.json`; `acmmm/paper_b/CMJ_PBL1_RESOURCE_ACCOUNTING.json`; `acmmm/paper_b/CMJ_PBL1_FINAL_VERIFICATION_RECEIPT.json`; stage reports/results/receipts under `pbl1a/`, `pbl1b/`, `pbl1c/`.")
    L.append("- Final resource accounting is in `CMJ_PBL1_RESOURCE_ACCOUNTING.json` and ledger; all Slurm attempts including failed/retried and local CPU are counted, with all private arrays/labels/logits/embeddings/weights/checkpoints/logs kept out of Git and public aggregate results containing no participant IDs.")
    L.append("- **STOP after PB-L1C**; no PB-L2, no recommendations/research decisions, no subsequent experiments.")
    L.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
